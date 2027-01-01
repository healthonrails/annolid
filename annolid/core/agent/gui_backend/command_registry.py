from __future__ import annotations

from dataclasses import dataclass
import shlex
import re
from typing import Any, Callable, Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class SlashCommandSpec:
    name: str
    aliases: Tuple[str, ...]
    display: str
    description: str
    insert: str
    kind: str = "command"
    action: str = ""
    examples: Tuple[str, ...] = ()
    prompt_examples: Tuple[str, ...] = ()
    required_tools: Tuple[str, ...] = ()
    parser: Callable[[str], Dict[str, Any]] = lambda _text: {}

    @property
    def primary_alias(self) -> str:
        return self.aliases[0] if self.aliases else self.name


_ROOT_SLASH_SELECTION_ENTRIES: Tuple[Dict[str, str], ...] = (
    {
        "display": "Select a skill",
        "search": "/skill",
        "insert": "/skill ",
        "kind": "command",
        "action": "",
        "description": "Choose one or more skills to guide the answer",
    },
    {
        "display": "Select skills",
        "search": "/skills",
        "insert": "/skills ",
        "kind": "command",
        "action": "",
        "description": "Choose one or more skills to guide the answer",
    },
    {
        "display": "Select a tool",
        "search": "/tool",
        "insert": "/tool ",
        "kind": "command",
        "action": "",
        "description": "Choose one or more tools to bias the runtime",
    },
    {
        "display": "Select tools",
        "search": "/tools",
        "insert": "/tools ",
        "kind": "command",
        "action": "",
        "description": "Choose one or more tools to bias the runtime",
    },
    {
        "display": "Open capabilities",
        "search": "/capabilities",
        "insert": "",
        "kind": "action",
        "action": "open_capabilities",
        "description": "Open the combined tools and skills panel",
    },
)


def _strip_wrapping_quotes(text: str) -> str:
    value = str(text or "").strip()
    if len(value) >= 2 and (
        (value[0] == "'" and value[-1] == "'")
        or (value[0] == '"' and value[-1] == '"')
        or (value[0] == "`" and value[-1] == "`")
    ):
        return value[1:-1].strip()
    return value


def _extract_command_identifier(text: str) -> str:
    match = re.search(r"\b([a-zA-Z0-9_-]{3,128})\b", str(text or ""))
    return str(match.group(1) if match else "").strip()


def _looks_like_video_path_token(value: str) -> bool:
    token = str(value or "").strip().strip("\"'`")
    if not token:
        return False
    return bool(
        re.search(
            r"\.(?:mp4|avi|mov|mkv|m4v|wmv|flv)\b",
            token,
            flags=re.IGNORECASE,
        )
        or token.startswith(("~", "/", "./", "../"))
        or "/" in token
        or "\\" in token
    )


def _matches_slash_prefix(trimmed: str, slash: str) -> bool:
    lowered = trimmed.lower()
    slash_lower = str(slash or "").strip().lower()
    if not slash_lower or not lowered.startswith(slash_lower):
        return False
    if len(lowered) == len(slash_lower):
        return True
    return lowered[len(slash_lower)].isspace()


def _parse_track_command(text: str) -> Dict[str, Any]:
    """Parse the structured `/track` shortcut into the existing GUI workflow."""
    trimmed = str(text or "").strip()
    if not _matches_slash_prefix(trimmed, "/track"):
        return {}

    payload: Dict[str, Any] = {
        "path": "",
        "text_prompt": "",
        "mode": "track",
        "use_countgd": False,
        "model_name": "",
        "to_frame": None,
    }
    raw_args = trimmed[len("/track") :].strip()
    if not raw_args:
        return {"name": "open_track_dialog", "args": {}}

    try:
        tokens = shlex.split(raw_args) if raw_args else []
    except ValueError:
        tokens = raw_args.split() if raw_args else []
    positional: list[str] = []
    key_values: dict[str, str] = {}
    for token in tokens:
        if "=" in token:
            key, value = token.split("=", 1)
            key_values[str(key).strip().lower()] = str(value).strip()
        else:
            positional.append(token)

    prompt_candidates: list[str] = []
    path_candidates: list[str] = []
    for token in positional:
        if not token:
            continue
        if _looks_like_video_path_token(token):
            path_candidates.append(token)
        else:
            prompt_candidates.append(token)

    payload["path"] = str(
        key_values.get("video")
        or key_values.get("video_path")
        or key_values.get("video_file")
        or key_values.get("path")
        or key_values.get("file")
        or key_values.get("source")
        or (path_candidates[0] if path_candidates else "")
    ).strip()

    payload["text_prompt"] = str(
        key_values.get("prompt")
        or key_values.get("text_prompt")
        or key_values.get("text")
        or key_values.get("query")
        or key_values.get("label")
        or (" ".join(prompt_candidates).strip())
    ).strip()

    payload["model_name"] = str(
        key_values.get("model")
        or key_values.get("model_name")
        or key_values.get("modelname")
        or ""
    ).strip()
    payload["mode"] = str(key_values.get("mode") or "track").strip().lower()
    if payload["mode"] not in {"track", "segment"}:
        payload["mode"] = "track"

    model_name_lower = payload["model_name"].strip().lower()
    if payload["mode"] == "track" and model_name_lower == "sam3":
        return {
            "name": "sam3_agent_video_track",
            "args": {
                "video_path": payload["path"],
                "agent_prompt": payload["text_prompt"],
            },
        }

    target_frame = key_values.get("to") or key_values.get("to_frame")
    if target_frame is None:
        target_frame = key_values.get("frame") or key_values.get("target_frame")
    if target_frame is not None:
        try:
            payload["to_frame"] = int(str(target_frame).strip())
        except Exception:
            payload["to_frame"] = None

    use_countgd_raw = (
        str(
            key_values.get("countgd")
            or key_values.get("use_countgd")
            or key_values.get("with_countgd")
            or ""
        )
        .strip()
        .lower()
    )
    if use_countgd_raw:
        payload["use_countgd"] = use_countgd_raw not in {"0", "false", "no", "off"}
    elif "countgd" in str(text).lower():
        payload["use_countgd"] = True

    return {"name": "segment_track_video", "args": payload}


def _parse_behavior_command(text: str) -> Dict[str, Any]:
    trimmed = str(text or "").strip()
    lowered = trimmed.lower()
    if lowered != "/behavior" and not lowered.startswith("/behavior "):
        return {}
    return {"name": "open_behavior_dialog", "args": {}}


def _parse_sim2real_command(text: str) -> Dict[str, Any]:
    trimmed = str(text or "").strip()
    if not _matches_slash_prefix(trimmed, "/sim2real"):
        return {}
    raw_args = trimmed[len("/sim2real") :].strip()
    if not raw_args:
        return {"name": "open_sim2real_studio", "args": {}}
    try:
        tokens = shlex.split(raw_args)
    except ValueError:
        tokens = raw_args.split()
    project_dir = ""
    example_videos: list[str] = []
    for token in tokens:
        if "=" in token:
            key, val = token.split("=", 1)
            k = str(key).strip().lower()
            v = _strip_wrapping_quotes(val)
            if k in {"project", "project_dir", "dir"} and v:
                project_dir = v
            elif k in {"video", "videos", "example_video", "example_videos"} and v:
                example_videos.extend(
                    part.strip() for part in v.split(",") if part.strip()
                )
        else:
            cleaned = _strip_wrapping_quotes(token)
            if not cleaned:
                continue
            if _looks_like_video_path_token(cleaned) and re.search(
                r"\.(?:mp4|avi|mov|mkv|m4v|wmv|flv|webm)\b",
                cleaned,
                flags=re.IGNORECASE,
            ):
                example_videos.append(cleaned)
            elif not project_dir:
                project_dir = cleaned
    args: Dict[str, Any] = {}
    if project_dir:
        args["project_dir"] = project_dir
    if example_videos:
        args["example_videos"] = example_videos
    return {"name": "open_sim2real_studio", "args": args}


def _parse_slash_command_action_args(raw: str, slash: str) -> Dict[str, str]:
    trimmed = str(raw or "").strip()
    if not _matches_slash_prefix(trimmed, slash):
        return {"kind": "no-match", "action": "", "args": ""}
    rest = trimmed[len(slash) :].strip()
    if not rest:
        return {"kind": "empty", "action": "", "args": ""}
    match = re.match(r"^(\S+)(?:\s+([\s\S]+))?$", rest)
    if not match:
        return {"kind": "invalid", "action": "", "args": ""}
    action = str(match.group(1) or "").strip().lower()
    args = str(match.group(2) or "").strip()
    return {"kind": "parsed", "action": action, "args": args}


def _parse_cron_command(text: str) -> Dict[str, Any]:
    cron = _parse_slash_command_action_args(text, "/cron")
    if cron["kind"] not in {"empty", "parsed"}:
        return {}
    action = "status"
    job_id = ""
    if cron["kind"] == "parsed":
        raw_action = cron["action"]
        args = cron["args"]
        if raw_action in {"list", "ls", "show"}:
            action = "list"
        elif raw_action in {"status"}:
            action = "status"
        elif raw_action in {"check"}:
            action = "check"
            job_id = _extract_command_identifier(args)
        elif raw_action in {"remove", "delete", "cancel"}:
            action = "remove"
            job_id = _extract_command_identifier(args)
        elif raw_action in {"run", "enable", "disable"}:
            action = raw_action
            job_id = _extract_command_identifier(args)
        else:
            return {}
    payload: Dict[str, Any] = {"action": action}
    if job_id:
        payload["job_id"] = job_id
    return {"name": "cron", "args": payload}


def _parse_automation_command(text: str) -> Dict[str, Any]:
    automation = _parse_slash_command_action_args(text, "/automation")
    if automation["kind"] not in {"empty", "parsed"}:
        return {}
    if automation["kind"] == "empty":
        return {"name": "automation_schedule", "args": {"action": "status"}}
    raw_action = automation["action"]
    args = automation["args"]
    if raw_action in {"list", "ls", "show"}:
        return {"name": "automation_schedule", "args": {"action": "list"}}
    if raw_action in {"status"}:
        return {"name": "automation_schedule", "args": {"action": "status"}}
    if raw_action in {"run", "remove", "delete", "cancel"}:
        task_id = _extract_command_identifier(args)
        if not task_id:
            return {}
        action = "run" if raw_action == "run" else "remove"
        return {
            "name": "automation_schedule",
            "args": {"action": action, "task_id": task_id},
        }
    return {}


def _parse_session_command(text: str) -> Dict[str, Any]:
    session = _parse_slash_command_action_args(text, "/session")
    if session["kind"] not in {"empty", "parsed"}:
        return {}
    if session["kind"] == "empty":
        return {"name": "exec_process", "args": {"action": "list"}}
    raw_action = session["action"]
    args = session["args"]
    session_id = _extract_command_identifier(args)
    if raw_action in {"list", "ls", "show"}:
        return {"name": "exec_process", "args": {"action": "list"}}
    if raw_action in {"poll", "status", "check"} and session_id:
        return {
            "name": "exec_process",
            "args": {"action": "poll", "session_id": session_id, "wait_ms": 1500},
        }
    if raw_action in {"log", "logs", "tail", "output"} and session_id:
        return {
            "name": "exec_process",
            "args": {"action": "log", "session_id": session_id, "tail_lines": 200},
        }
    if raw_action in {"kill", "stop", "terminate", "cancel"} and session_id:
        return {
            "name": "exec_process",
            "args": {"action": "kill", "session_id": session_id},
        }
    return {}


def _parse_git_command(text: str) -> Dict[str, Any]:
    git = _parse_slash_command_action_args(text, "/git")
    if git["kind"] not in {"empty", "parsed"}:
        return {}
    if git["kind"] == "empty" or git["action"] == "status":
        return {"name": "git_status", "args": {"short": True}}
    if git["action"] in {"diff"}:
        return {"name": "git_diff", "args": {}}
    if git["action"] in {"log"}:
        return {"name": "git_log", "args": {"max_count": 20, "oneline": True}}
    return {}


def _parse_github_command(text: str) -> Dict[str, Any]:
    gh = _parse_slash_command_action_args(text, "/gh")
    if gh["kind"] not in {"empty", "parsed"}:
        return {}
    if gh["kind"] == "empty":
        return {"name": "github_pr_status", "args": {}}
    if gh["action"] in {"status", "pr-status", "pr_status"}:
        return {"name": "github_pr_status", "args": {}}
    if gh["action"] in {"checks", "pr-checks", "pr_checks"}:
        return {"name": "github_pr_checks", "args": {}}
    return {}


def _parse_capabilities_command(text: str) -> Dict[str, Any]:
    for alias in ("/capabilities", "/caps"):
        capabilities = _parse_slash_command_action_args(text, alias)
        if capabilities["kind"] in {"empty", "parsed"}:
            return {"name": "open_agent_capabilities", "args": {}}
    return {}


def _parse_dream_command(text: str) -> Dict[str, Any]:
    dream = _parse_slash_command_action_args(text, "/dream")
    if dream["kind"] not in {"empty", "parsed"}:
        return {}
    if dream["kind"] == "empty":
        return {"name": "dream_memory", "args": {"action": "run"}}
    action = str(dream["action"] or "").strip().lower()
    args_text = str(dream["args"] or "").strip()
    if action in {"status", "state"}:
        return {"name": "dream_memory", "args": {"action": "status"}}
    if action in {"help"}:
        return {"name": "dream_memory", "args": {"action": "help"}}
    if action in {"dry-run", "dry_run", "preview", "--dry-run"}:
        return {"name": "dream_memory", "args": {"action": "dry_run"}}
    if action in {"run", "start", "sweep"}:
        if "--dry-run" in args_text.lower() or "dry-run" in args_text.lower():
            return {"name": "dream_memory", "args": {"action": "dry_run"}}
        return {"name": "dream_memory", "args": {"action": "run"}}
    if action in {"log", "history"}:
        run_id = _extract_command_identifier(args_text)
        return {"name": "dream_memory", "args": {"action": "log", "run_id": run_id}}
    if action in {"restore", "rollback", "revert"}:
        run_id = _extract_command_identifier(args_text)
        return {"name": "dream_memory", "args": {"action": "restore", "run_id": run_id}}
    return {"name": "dream_memory", "args": {"action": "run"}}


def _parse_remember_command(text: str) -> Dict[str, Any]:
    trimmed = str(text or "").strip()
    if not _matches_slash_prefix(trimmed, "/remember"):
        return {}
    note = trimmed[len("/remember") :].strip()
    return {"name": "remember_slash", "args": {"note": note}}


def _parse_memory_command(text: str) -> Dict[str, Any]:
    for alias in ("/memory", "/mem"):
        parsed = _parse_slash_command_action_args(text, alias)
        if parsed["kind"] == "empty":
            return {"name": "memory_slash", "args": {"action": "show"}}
        if parsed["kind"] == "parsed":
            action = str(parsed["action"] or "").strip().lower()
            rest = str(parsed["args"] or "").strip()
            if action in {"show", "list", "view"}:
                return {
                    "name": "memory_slash",
                    "args": {"action": "show", "target": rest or "MEMORY.md"},
                }
            if action in {"search", "find", "grep"}:
                return {
                    "name": "memory_slash",
                    "args": {"action": "search", "query": rest},
                }
            if action in {"forget", "delete", "remove", "rm"}:
                return {
                    "name": "memory_slash",
                    "args": {"action": "forget", "query": rest},
                }
            if action in {"budget", "audit", "help"}:
                return {"name": "memory_slash", "args": {"action": action}}
            return {
                "name": "memory_slash",
                "args": {
                    "action": "search",
                    "query": f"{parsed['action']} {rest}".strip(),
                },
            }
    return {}


def _parse_think_command(text: str) -> Dict[str, Any]:
    parsed = _parse_slash_command_action_args(text, "/think")
    if parsed["kind"] == "empty":
        return {"name": "think_slash", "args": {"level": ""}}
    if parsed["kind"] == "parsed":
        raw_level = f"{parsed['action']} {parsed['args']}".strip().lower()
        return {"name": "think_slash", "args": {"level": raw_level}}
    return {}


def _split_slash_positional_and_kv(
    raw_rest: str,
) -> Tuple[List[str], Dict[str, str]]:
    try:
        tokens = shlex.split(raw_rest) if raw_rest else []
    except ValueError:
        tokens = raw_rest.split() if raw_rest else []
    positional: List[str] = []
    kv: Dict[str, str] = {}
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            key = str(k).strip().lower()
            if key:
                kv[key] = _strip_wrapping_quotes(v)
        else:
            positional.append(_strip_wrapping_quotes(tok))
    return positional, kv


def _parse_routine_command(text: str) -> Dict[str, Any]:
    parsed = _parse_slash_command_action_args(text, "/routine")
    if parsed["kind"] == "empty":
        return {"name": "routine_slash", "args": {"action": "list"}}
    if parsed["kind"] != "parsed":
        return {}
    action = str(parsed["action"] or "").strip().lower()
    rest = str(parsed["args"] or "").strip()
    if action in {"list", "stop", "help"}:
        return {"name": "routine_slash", "args": {"action": action, "name": rest}}
    if action in {"record", "start"}:
        return {"name": "routine_slash", "args": {"action": "record", "name": rest}}
    if action in {"show", "delete", "remove", "rm"}:
        return {
            "name": "routine_slash",
            "args": {"action": action, "name": _strip_wrapping_quotes(rest)},
        }
    if action in {"run", "dry-run", "dry_run", "preview"}:
        pos, kv = _split_slash_positional_and_kv(rest)
        name = _strip_wrapping_quotes(pos[0]) if pos else ""
        return {
            "name": "routine_slash",
            "args": {
                "action": "dry_run"
                if action in {"dry-run", "dry_run", "preview"}
                else "run",
                "name": name,
                "params": kv,
            },
        }
    return {"name": "routine_slash", "args": {"action": "help"}}


def _parse_swarm_command(text: str) -> Dict[str, Any]:
    parsed = _parse_slash_command_action_args(text, "/swarm")
    if parsed["kind"] == "empty":
        return {"name": "swarm_slash", "args": {"action": "status"}}
    if parsed["kind"] != "parsed":
        return {}
    action = str(parsed["action"] or "").strip().lower()
    rest = str(parsed["args"] or "").strip()
    if action in {"status", "help", "view"}:
        return {"name": "swarm_slash", "args": {"action": action}}
    if action in {"stop", "cancel"}:
        return {
            "name": "swarm_slash",
            "args": {
                "action": "stop",
                "swarm_id": _extract_command_identifier(rest),
            },
        }
    raw_full = f"{parsed['action']} {rest}".strip()
    pos, kv = _split_slash_positional_and_kv(raw_full)
    task_text = " ".join(pos).strip()
    mode = str(kv.get("mode") or "chief_of_staff").strip().lower()
    raw_agents = str(kv.get("agents") or "").strip()
    agents = (
        [a.strip() for a in raw_agents.split(",") if a.strip()] if raw_agents else None
    )
    max_turns = 8
    if "turns" in kv or "max_turns" in kv:
        try:
            max_turns = max(
                1, min(14, int(kv.get("turns") or kv.get("max_turns") or 8))
            )
        except ValueError:
            max_turns = 8
    return {
        "name": "swarm_slash",
        "args": {
            "action": "run",
            "task": task_text or raw_full,
            "mode": mode,
            "max_turns": max_turns,
            "agents": agents,
        },
    }


def _parse_approve_command(text: str) -> Dict[str, Any]:
    parsed = _parse_slash_command_action_args(text, "/approve")
    if parsed["kind"] == "empty":
        return {"name": "approve_slash", "args": {"action": "status"}}
    if parsed["kind"] != "parsed":
        return {}
    action = str(parsed["action"] or "").strip().lower()
    rest = str(parsed["args"] or "").strip()
    if action in {"status", "list", "help"}:
        return {"name": "approve_slash", "args": {"action": action}}
    if action == "mode":
        return {
            "name": "approve_slash",
            "args": {"action": "mode", "value": rest.lower()},
        }
    if action in {"revoke", "clear", "reset"}:
        return {
            "name": "approve_slash",
            "args": {"action": "revoke", "value": rest or "all"},
        }
    return {"name": "approve_slash", "args": {"action": "mode", "value": action}}


def _parse_dreaming_command(text: str) -> Dict[str, Any]:
    dreaming = _parse_slash_command_action_args(text, "/dreaming")
    if dreaming["kind"] not in {"empty", "parsed"}:
        return {}
    if dreaming["kind"] == "empty":
        return {"name": "dream_memory", "args": {"action": "status"}}
    action = str(dreaming["action"] or "").strip().lower()
    args_text = str(dreaming["args"] or "").strip()
    if action in {"status", "state"}:
        return {"name": "dream_memory", "args": {"action": "status"}}
    if action in {"help"}:
        return {"name": "dream_memory", "args": {"action": "help"}}
    if action in {"run", "start", "sweep"}:
        return {"name": "dream_memory", "args": {"action": "run"}}
    if action in {"log", "history"}:
        run_id = _extract_command_identifier(args_text)
        return {"name": "dream_memory", "args": {"action": "log", "run_id": run_id}}
    if action in {"restore", "rollback", "revert"}:
        run_id = _extract_command_identifier(args_text)
        return {"name": "dream_memory", "args": {"action": "restore", "run_id": run_id}}
    return {}


def _parse_dream_log_command(text: str) -> Dict[str, Any]:
    dream_log = _parse_slash_command_action_args(text, "/dream-log")
    if dream_log["kind"] not in {"empty", "parsed"}:
        return {}
    run_id = ""
    if dream_log["kind"] == "parsed":
        run_id = _extract_command_identifier(
            dream_log["action"] + " " + dream_log["args"]
        )
    return {"name": "dream_memory", "args": {"action": "log", "run_id": run_id}}


def _parse_dream_restore_command(text: str) -> Dict[str, Any]:
    dream_restore = _parse_slash_command_action_args(text, "/dream-restore")
    if dream_restore["kind"] not in {"empty", "parsed"}:
        return {}
    run_id = ""
    if dream_restore["kind"] == "parsed":
        run_id = _extract_command_identifier(
            dream_restore["action"] + " " + dream_restore["args"]
        )
    return {"name": "dream_memory", "args": {"action": "restore", "run_id": run_id}}


def _parse_kv_and_path_args(raw_rest: str) -> Dict[str, Any]:
    try:
        tokens = shlex.split(raw_rest) if raw_rest else []
    except ValueError:
        tokens = raw_rest.split() if raw_rest else []
    positional: list[str] = []
    kv: dict[str, str] = {}
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[str(k).strip().lower()] = _strip_wrapping_quotes(v)
        else:
            positional.append(_strip_wrapping_quotes(tok))
    out: Dict[str, Any] = {
        "path": kv.get("path")
        or kv.get("source")
        or kv.get("video")
        or kv.get("file")
        or (positional[0] if positional else ""),
    }
    if "output_dir" in kv or "out" in kv:
        out["output_dir"] = kv.get("output_dir") or kv.get("out") or ""
    if "events_csv" in kv or "events" in kv:
        out["events_csv"] = kv.get("events_csv") or kv.get("events") or ""
    if "zone_file" in kv or "zones" in kv:
        out["zone_file"] = kv.get("zone_file") or kv.get("zones") or ""
    if "calibration" in kv or "calibration_json" in kv:
        out["calibration"] = kv.get("calibration") or kv.get("calibration_json") or ""
    if "schema" in kv or "schema_path" in kv:
        out["schema_path"] = kv.get("schema") or kv.get("schema_path") or ""
    for num_key in ("fps", "px_per_cm"):
        if kv.get(num_key):
            try:
                out[num_key] = float(kv[num_key])
            except ValueError:
                pass
    return out


def _parse_stats_command(text: str) -> Dict[str, Any]:
    trimmed = str(text or "").strip()
    lowered = trimmed.lower()
    if lowered != "/stats" and not lowered.startswith("/stats "):
        return {}
    rest = trimmed[len("/stats") :].strip()
    return {"name": "stats_slash", "args": _parse_kv_and_path_args(rest)}


def _parse_qc_command(text: str) -> Dict[str, Any]:
    trimmed = str(text or "").strip()
    lowered = trimmed.lower()
    if lowered != "/qc" and not lowered.startswith("/qc "):
        return {}
    rest = trimmed[len("/qc") :].strip()
    return {"name": "qc_slash", "args": _parse_kv_and_path_args(rest)}


def _parse_report_command(text: str) -> Dict[str, Any]:
    trimmed = str(text or "").strip()
    lowered = trimmed.lower()
    if lowered != "/report" and not lowered.startswith("/report "):
        return {}
    rest = trimmed[len("/report") :].strip()
    return {"name": "report_slash", "args": _parse_kv_and_path_args(rest)}


def _parse_bool_flag(raw: Any, default: bool = False) -> bool:
    if isinstance(raw, bool):
        return raw
    txt = str(raw or "").strip().lower()
    if txt in {"1", "true", "yes", "on"}:
        return True
    if txt in {"0", "false", "no", "off"}:
        return False
    return default


def _tokenize_slash_args(rest: str) -> tuple[List[str], Dict[str, str], set[str]]:
    import shlex

    try:
        tokens = shlex.split(rest)
    except ValueError:
        tokens = rest.split()
    positionals: List[str] = []
    kv: Dict[str, str] = {}
    flags: set[str] = set()
    for tok in tokens:
        if tok.startswith("--"):
            flags.add(tok.lower())
        elif "=" in tok and not tok.startswith("-"):
            k, v = tok.split("=", 1)
            kv[k.strip().lower()] = v.strip()
        elif not tok.startswith("-"):
            positionals.append(tok)
    return positionals, kv, flags


def _parse_doctor_command(text: str) -> Dict[str, Any]:
    trimmed = str(text or "").strip()
    lowered = trimmed.lower()
    if lowered != "/doctor" and not lowered.startswith("/doctor "):
        return {}
    rest = trimmed[len("/doctor") :].strip()
    positionals, kv, flags = _tokenize_slash_args(rest)
    fix = _parse_bool_flag(kv.get("fix"), default="--fix" in flags)
    compact = _parse_bool_flag(kv.get("compact"), default="--compact" in flags)
    dry_run = _parse_bool_flag(
        kv.get("dry_run") or kv.get("dry-run"), default="--dry-run" in flags
    )
    training_ready = _parse_bool_flag(
        kv.get("training_ready") or kv.get("training-ready"),
        default="--training-ready" in flags,
    )
    path_val = str(kv.get("path") or (positionals[0] if positionals else "")).strip()
    args: Dict[str, Any] = {"path": path_val, "fix": fix, "compact": compact}
    if dry_run:
        args["dry_run"] = True
    if training_ready:
        args["training_ready"] = True
    return {"name": "doctor_slash", "args": args}


def _parse_compact_command(text: str) -> Dict[str, Any]:
    trimmed = str(text or "").strip()
    lowered = trimmed.lower()
    if lowered != "/compact" and not lowered.startswith("/compact "):
        return {}
    rest = trimmed[len("/compact") :].strip()
    positionals, kv, flags = _tokenize_slash_args(rest)
    apply_flag = _parse_bool_flag(kv.get("apply"), default="--apply" in flags)
    if "dry_run" in kv:
        dry_run = _parse_bool_flag(kv.get("dry_run"), default=not apply_flag)
    else:
        dry_run = not apply_flag
    salvage = _parse_bool_flag(
        kv.get("salvage_corrupt"),
        default="--salvage-corrupt" in flags,
    )
    path_val = str(kv.get("path") or (positionals[0] if positionals else "")).strip()
    return {
        "name": "compact_slash",
        "args": {
            "path": path_val,
            "dry_run": dry_run,
            "salvage_corrupt": salvage,
        },
    }


def _parse_diff_command(text: str) -> Dict[str, Any]:
    import shlex

    trimmed = str(text or "").strip()
    lowered = trimmed.lower()
    if lowered != "/diff" and not lowered.startswith("/diff "):
        return {}
    rest = trimmed[len("/diff") :].strip()
    try:
        tokens = shlex.split(rest)
    except ValueError:
        tokens = rest.split()
    positionals: List[str] = []
    kv: Dict[str, str] = {}
    for tok in tokens:
        if "=" in tok and not tok.startswith("-"):
            k, v = tok.split("=", 1)
            kv[k.strip().lower()] = v.strip()
        elif not tok.startswith("-"):
            positionals.append(tok)
    run_a = kv.get("run_a") or (positionals[0] if len(positionals) >= 2 else "")
    run_b = kv.get("run_b") or (
        positionals[1]
        if len(positionals) >= 2
        else (positionals[0] if len(positionals) == 1 else "")
    )
    args: Dict[str, Any] = {
        "run_a": run_a,
        "run_b": run_b,
        "labels": kv.get("labels", ""),
    }
    raw_iou = kv.get("iou") or kv.get("iou_threshold")
    if raw_iou:
        try:
            args["iou_threshold"] = float(raw_iou)
        except ValueError:
            pass
    raw_top_k = kv.get("top_k") or kv.get("topk")
    if raw_top_k:
        try:
            args["top_k"] = int(raw_top_k)
        except ValueError:
            pass
    return {"name": "diff_slash", "args": args}


def _parse_materialize_command(text: str) -> Dict[str, Any]:
    trimmed = str(text or "").strip()
    lowered = trimmed.lower()
    if lowered != "/materialize" and not lowered.startswith("/materialize "):
        return {}
    rest = trimmed[len("/materialize") :].strip()
    positionals, kv, flags = _tokenize_slash_args(rest)
    direction = str(kv.get("direction") or "").strip().lower()
    if not direction:
        if "--to-ndjson" in flags:
            direction = "to-ndjson"
        else:
            direction = "to-json"
    apply_flag = _parse_bool_flag(kv.get("apply"), default="--apply" in flags)
    if "dry_run" in kv or "dry-run" in kv:
        dry_run = _parse_bool_flag(kv.get("dry_run") or kv.get("dry-run"), default=True)
    elif "--dry-run" in flags:
        dry_run = True
    else:
        dry_run = not apply_flag
    overwrite = _parse_bool_flag(kv.get("overwrite"), default="--overwrite" in flags)
    source = str(
        kv.get("source") or kv.get("path") or (positionals[0] if positionals else "")
    ).strip()
    output = str(
        kv.get("output")
        or kv.get("out")
        or (positionals[1] if len(positionals) >= 2 else "")
    ).strip()
    return {
        "name": "materialize_slash",
        "args": {
            "source": source,
            "direction": direction,
            "output": output,
            "overwrite": overwrite,
            "dry_run": dry_run,
        },
    }


def _parse_merge_command(text: str) -> Dict[str, Any]:
    trimmed = str(text or "").strip()
    lowered = trimmed.lower()
    if lowered != "/merge" and not lowered.startswith("/merge "):
        return {}
    rest = trimmed[len("/merge") :].strip()
    positionals, kv, flags = _tokenize_slash_args(rest)
    run_a = str(
        kv.get("run_a") or (positionals[0] if len(positionals) >= 1 else "")
    ).strip()
    run_b = str(
        kv.get("run_b") or (positionals[1] if len(positionals) >= 2 else "")
    ).strip()
    output = str(
        kv.get("output")
        or kv.get("out")
        or (positionals[2] if len(positionals) >= 3 else "")
    ).strip()
    merge_strategy = str(kv.get("strategy") or "prefer-a").strip().lower()
    output_format = (
        str(kv.get("format") or kv.get("output_format") or "auto").strip().lower()
    )
    apply_flag = _parse_bool_flag(kv.get("apply"), default="--apply" in flags)
    if "dry_run" in kv or "dry-run" in kv:
        dry_run = _parse_bool_flag(kv.get("dry_run") or kv.get("dry-run"), default=True)
    elif "--dry-run" in flags:
        dry_run = True
    else:
        dry_run = not apply_flag
    return {
        "name": "merge_slash",
        "args": {
            "run_a": run_a,
            "run_b": run_b,
            "output": output,
            "strategy": merge_strategy,
            "output_format": output_format,
            "labels": str(kv.get("labels") or "").strip(),
            "dry_run": dry_run,
        },
    }


def _parse_snapshot_command(text: str) -> Dict[str, Any]:
    trimmed = str(text or "").strip()
    lowered = trimmed.lower()
    if lowered != "/snapshot" and not lowered.startswith("/snapshot "):
        return {}
    rest = trimmed[len("/snapshot") :].strip()
    positionals, kv, flags = _tokenize_slash_args(rest)
    action = str(kv.get("action") or "").strip().lower()
    if (
        not action
        and positionals
        and positionals[0].strip().lower()
        in {
            "create",
            "restore",
        }
    ):
        action = positionals[0].strip().lower()
        positionals = positionals[1:]
    if not action:
        action = "create"
    apply_flag = _parse_bool_flag(kv.get("apply"), default="--apply" in flags)
    if "dry_run" in kv or "dry-run" in kv:
        dry_run = _parse_bool_flag(kv.get("dry_run") or kv.get("dry-run"), default=True)
    elif "--dry-run" in flags:
        dry_run = True
    else:
        dry_run = not apply_flag
    recursive = _parse_bool_flag(
        kv.get("recursive"), default="--no-recursive" not in flags
    )
    overwrite = _parse_bool_flag(kv.get("overwrite"), default="--overwrite" in flags)
    source = str(
        kv.get("source")
        or kv.get("archive")
        or kv.get("path")
        or (positionals[0] if len(positionals) >= 1 else "")
    ).strip()
    output = str(
        kv.get("output")
        or kv.get("out")
        or kv.get("output_dir")
        or (positionals[1] if len(positionals) >= 2 else "")
    ).strip()
    return {
        "name": "snapshot_slash",
        "args": {
            "action": action,
            "source": source,
            "output": output,
            "recursive": recursive,
            "overwrite": overwrite,
            "dry_run": dry_run,
        },
    }


def _parse_split_command(text: str) -> Dict[str, Any]:
    trimmed = str(text or "").strip()
    lowered = trimmed.lower()
    if lowered != "/split" and not lowered.startswith("/split "):
        return {}
    rest = trimmed[len("/split") :].strip()
    positionals, kv, flags = _tokenize_slash_args(rest)
    source = str(
        kv.get("source") or kv.get("path") or (positionals[0] if positionals else "")
    ).strip()
    output = str(
        kv.get("output")
        or kv.get("out")
        or kv.get("output_dir")
        or (positionals[1] if len(positionals) >= 2 else "")
    ).strip()
    val_ratio = 0.2
    raw_val = kv.get("val_ratio") or kv.get("val-ratio") or kv.get("val")
    if raw_val is not None:
        try:
            val_ratio = float(raw_val)
        except ValueError:
            val_ratio = 0.2
    test_ratio = 0.0
    raw_test = kv.get("test_ratio") or kv.get("test-ratio") or kv.get("test")
    if raw_test is not None:
        try:
            test_ratio = float(raw_test)
        except ValueError:
            test_ratio = 0.0
    seed = 42
    if kv.get("seed") is not None:
        try:
            seed = int(kv["seed"])
        except ValueError:
            seed = 42
    link_mode = str(kv.get("link_mode") or kv.get("mode") or "copy").strip().lower()
    group_regex = str(kv.get("group_regex") or kv.get("group-regex") or "").strip()
    apply_flag = _parse_bool_flag(kv.get("apply"), default="--apply" in flags)
    if "dry_run" in kv or "dry-run" in kv:
        dry_run = _parse_bool_flag(kv.get("dry_run") or kv.get("dry-run"), default=True)
    elif "--dry-run" in flags:
        dry_run = True
    else:
        dry_run = not apply_flag
    args_dict: Dict[str, Any] = {
        "source": source,
        "output": output,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "seed": seed,
        "link_mode": link_mode,
        "dry_run": dry_run,
    }
    if group_regex:
        args_dict["group_regex"] = group_regex
    return {
        "name": "split_slash",
        "args": args_dict,
    }


DIRECT_SLASH_COMMAND_SPECS: Tuple[SlashCommandSpec, ...] = (
    SlashCommandSpec(
        name="behavior",
        aliases=("behavior",),
        display="/behavior",
        description="Open guided behavior labeling & description",
        insert="",
        kind="action",
        action="open_behavior_dialog",
        examples=("'/behavior'",),
        parser=_parse_behavior_command,
    ),
    SlashCommandSpec(
        name="sim2real",
        aliases=("sim2real",),
        display="/sim2real",
        description="Open Sim-to-Real Studio (sample videos -> 3D mouse sim -> train pose/body parts)",
        insert="",
        kind="action",
        action="open_sim2real_studio",
        examples=(
            "'/sim2real'",
            "'/sim2real project=/path/to/sim2real_project'",
        ),
        prompt_examples=(
            "'open sim-to-real studio'",
            "'sample my mouse videos, generate a 3D mouse dataset, and train a pose model'",
        ),
        required_tools=("sim2real_workflow", "gui_open_sim2real_studio"),
        parser=_parse_sim2real_command,
    ),
    SlashCommandSpec(
        name="dreaming",
        aliases=("dreaming",),
        display="/dreaming",
        description="Check Dreaming status, help, or run a sweep",
        insert="/dreaming ",
        required_tools=("dream_memory",),
        examples=(
            "'/dreaming status'",
            "'/dreaming run'",
            "'/dreaming help'",
        ),
        parser=_parse_dreaming_command,
    ),
    SlashCommandSpec(
        name="dream-log",
        aliases=("dream-log",),
        display="/dream-log",
        description="Show latest Dream run or a specific run",
        insert="/dream-log ",
        required_tools=("dream_memory",),
        examples=(
            "'/dream-log'",
            "'/dream-log <run_id>'",
        ),
        parser=_parse_dream_log_command,
    ),
    SlashCommandSpec(
        name="dream-restore",
        aliases=("dream-restore",),
        display="/dream-restore",
        description="List Dream runs or restore one snapshot",
        insert="/dream-restore ",
        required_tools=("dream_memory",),
        examples=(
            "'/dream-restore'",
            "'/dream-restore <run_id>'",
        ),
        parser=_parse_dream_restore_command,
    ),
    SlashCommandSpec(
        name="dream",
        aliases=("dream",),
        display="/dream",
        description="Run Dream memory consolidation now",
        insert="/dream",
        required_tools=("dream_memory",),
        examples=("'/dream'",),
        parser=_parse_dream_command,
    ),
    SlashCommandSpec(
        name="track",
        aliases=("track",),
        display="/track",
        description="Open the guided video tracking form",
        insert="/track ",
        examples=(
            "'/track video=/path/to/video.mp4 prompt=\"mouse\" model=Cutie'",
            "'/track video=/path/to/video.mp4 text_prompt=\"mouse\" model=Cutie to_frame=400'",
            "'/track /path/to/video.mp4 mouse model=Cutie'",
        ),
        prompt_examples=(
            "'track the mouse in /path/to/video.mp4 using model=Cutie'",
            "'track /path/to/video.mp4 mouse'",
        ),
        required_tools=("segment_track_video",),
        kind="action",
        action="open_track_dialog",
        parser=_parse_track_command,
    ),
    SlashCommandSpec(
        name="cron",
        aliases=("cron",),
        display="/cron",
        description="Cron scheduler commands",
        insert="/cron ",
        examples=(
            "'/cron status'",
            "'/cron list'",
            "'/cron check <job_id>'",
        ),
        prompt_examples=(
            "'schedule camera check every 5 minutes'",
            "'list cron jobs'",
            "'check cron job <job_id>'",
        ),
        required_tools=("cron",),
        parser=_parse_cron_command,
    ),
    SlashCommandSpec(
        name="automation",
        aliases=("automation",),
        display="/automation",
        description="Automation scheduler commands",
        insert="/automation ",
        examples=(
            "'/automation status'",
            "'/automation list'",
            "'/automation run <task_id>'",
        ),
        prompt_examples=("'list automation tasks'",),
        required_tools=("automation_schedule",),
        parser=_parse_automation_command,
    ),
    SlashCommandSpec(
        name="session",
        aliases=("session",),
        display="/session",
        description="Shell session commands",
        insert="/session ",
        examples=(
            "'/session list'",
            "'/session poll <session_id>'",
            "'/session logs <session_id>'",
        ),
        required_tools=("exec_start", "exec_process"),
        parser=_parse_session_command,
    ),
    SlashCommandSpec(
        name="git",
        aliases=("git",),
        display="/git",
        description="Git status / diff / log",
        insert="/git ",
        examples=("'/git status'", "'/git diff'", "'/git log'"),
        parser=_parse_git_command,
    ),
    SlashCommandSpec(
        name="github",
        aliases=("gh",),
        display="/gh",
        description="GitHub PR commands",
        insert="/gh ",
        examples=("'/gh status'", "'/gh checks'"),
        parser=_parse_github_command,
    ),
    SlashCommandSpec(
        name="stats",
        aliases=("stats",),
        display="/stats",
        description="Compute kinematics or tracking telemetry stats",
        insert="/stats ",
        examples=(
            "'/stats'",
            "'/stats /path/to/video_tracking.csv px_per_cm=12.5'",
        ),
        parser=_parse_stats_command,
    ),
    SlashCommandSpec(
        name="qc",
        aliases=("qc",),
        display="/qc",
        description="Audit multi-animal tracks or behavior event CSV quality",
        insert="/qc ",
        examples=(
            "'/qc'",
            "'/qc /path/to/video_tracking.csv'",
            "'/qc /path/to/events.csv'",
        ),
        parser=_parse_qc_command,
    ),
    SlashCommandSpec(
        name="report",
        aliases=("report",),
        display="/report",
        description="Generate unified HTML5 + SVG + Markdown + JSON scientific report",
        insert="/report ",
        examples=(
            "'/report'",
            "'/report /path/to/video.mp4 px_per_cm=12.5'",
        ),
        parser=_parse_report_command,
    ),
    SlashCommandSpec(
        name="doctor",
        aliases=("doctor",),
        display="/doctor",
        description="Audit project/results dual-storage integrity (.json + *_annotations.ndjson) with optional safe fix",
        insert="/doctor ",
        examples=(
            "'/doctor'",
            "'/doctor /path/to/project --fix --compact'",
        ),
        parser=_parse_doctor_command,
    ),
    SlashCommandSpec(
        name="compact",
        aliases=("compact",),
        display="/compact",
        description="Preview or atomically compact superseded rows in *_annotations.ndjson stores",
        insert="/compact ",
        examples=(
            "'/compact'",
            "'/compact /path/to/results --apply'",
        ),
        parser=_parse_compact_command,
    ),
    SlashCommandSpec(
        name="diff",
        aliases=("diff",),
        display="/diff",
        description="Compare two dual-storage annotation/tracking runs (IoU, OKS, top divergent frames)",
        insert="/diff ",
        examples=(
            "'/diff /path/to/run_a /path/to/run_b'",
            "'/diff /path/to/candidate iou=0.5 top_k=10'",
        ),
        parser=_parse_diff_command,
    ),
    SlashCommandSpec(
        name="materialize",
        aliases=("materialize",),
        display="/materialize",
        description="Losslessly sync between *_annotations.ndjson and per-frame LabelMe .json files",
        insert="/materialize ",
        examples=(
            "'/materialize /path/to/results --to-json --apply'",
            "'/materialize /path/to/json_dir --to-ndjson --apply'",
        ),
        parser=_parse_materialize_command,
    ),
    SlashCommandSpec(
        name="merge",
        aliases=("merge",),
        display="/merge",
        description="Merge two dual-storage annotation runs with conflict resolution (prefer-a/prefer-b/union)",
        insert="/merge ",
        examples=(
            "'/merge /path/to/run_a /path/to/run_b output=/path/to/merged strategy=union'",
            "'/merge /path/to/run_a /path/to/run_b output=/path/to/merged --apply'",
        ),
        parser=_parse_merge_command,
    ),
    SlashCommandSpec(
        name="snapshot",
        aliases=("snapshot",),
        display="/snapshot",
        description="Create or restore a SHA-256 checksummed annotation snapshot (.zip)",
        insert="/snapshot ",
        examples=(
            "'/snapshot /path/to/project output=/path/to/backup.zip --apply'",
            "'/snapshot restore /path/to/backup.zip output=/path/to/project'",
        ),
        parser=_parse_snapshot_command,
    ),
    SlashCommandSpec(
        name="split",
        aliases=("split",),
        display="/split",
        description="Create a reproducible, leakage-free group-aware train/val[/test] split (YOLO/COCO/LabelMe)",
        insert="/split ",
        examples=(
            "'/split /path/to/data.yaml output=/path/to/clean_split val_ratio=0.2'",
            "'/split /path/to/data.yaml output=/path/to/clean_split --apply'",
        ),
        parser=_parse_split_command,
    ),
    SlashCommandSpec(
        name="remember",
        aliases=("remember",),
        display="/remember",
        description="Save a durable fact to MEMORY.md (Vault-safe: blocks raw secrets)",
        insert="/remember ",
        examples=(
            "'/remember prefer_model=grok-4'",
            "'/remember Always export YOLO pose datasets with 5 keypoints'",
        ),
        parser=_parse_remember_command,
    ),
    SlashCommandSpec(
        name="memory",
        aliases=("memory", "mem"),
        display="/memory",
        description="Inspect, search, forget, audit, or check budget of workspace memory",
        insert="/memory ",
        examples=(
            "'/memory'",
            "'/memory search tracking'",
            "'/memory forget old_note'",
            "'/memory audit'",
        ),
        parser=_parse_memory_command,
    ),
    SlashCommandSpec(
        name="think",
        aliases=("think",),
        display="/think",
        description="Inspect or set model reasoning/thinking effort (off|low|medium|high|xhigh)",
        insert="/think ",
        examples=(
            "'/think'",
            "'/think high'",
            "'/think off'",
        ),
        parser=_parse_think_command,
    ),
    SlashCommandSpec(
        name="swarm",
        aliases=("swarm",),
        display="/swarm",
        description="Run a Chief-of-Staff multi-agent swarm, check status, stop, or open 3D view",
        insert="/swarm ",
        examples=(
            "'/swarm status'",
            "'/swarm stop'",
            "'/swarm view'",
            "'/swarm Audit tracking pipeline mode=chief_of_staff'",
        ),
        parser=_parse_swarm_command,
    ),
    SlashCommandSpec(
        name="routine",
        aliases=("routine",),
        display="/routine",
        description="Learn by Watching: record, compile to SKILL.md, dry-run, and replay routines",
        insert="/routine ",
        examples=(
            "'/routine list'",
            "'/routine record mouse_qc'",
            "'/routine stop'",
            "'/routine dry-run mouse_qc'",
        ),
        parser=_parse_routine_command,
    ),
    SlashCommandSpec(
        name="approve",
        aliases=("approve",),
        display="/approve",
        description="Inspect or change destructive-tool approval policy (ask|auto-safe|read-only)",
        insert="/approve ",
        examples=(
            "'/approve'",
            "'/approve mode ask'",
            "'/approve mode read-only'",
            "'/approve revoke all'",
        ),
        parser=_parse_approve_command,
    ),
    SlashCommandSpec(
        name="capabilities",
        aliases=("capabilities", "caps"),
        display="/capabilities",
        description="Open the combined tools and skills panel",
        insert="",
        kind="action",
        action="open_capabilities",
        parser=_parse_capabilities_command,
    ),
)


def iter_direct_slash_command_specs() -> Tuple[SlashCommandSpec, ...]:
    return DIRECT_SLASH_COMMAND_SPECS


def build_root_slash_completion_entries() -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
    seen_searches: set[str] = set()
    for row in _ROOT_SLASH_SELECTION_ENTRIES:
        search = str(row.get("search") or "").strip().lower()
        if search and search in seen_searches:
            continue
        if search:
            seen_searches.add(search)
        entries.append(dict(row))
    for spec in DIRECT_SLASH_COMMAND_SPECS:
        search = f"/{spec.primary_alias}".strip().lower()
        if search in seen_searches:
            continue
        seen_searches.add(search)
        entries.append(
            {
                "display": spec.display,
                "search": f"/{spec.primary_alias}",
                "insert": spec.insert,
                "kind": spec.kind,
                "action": spec.action,
                "description": spec.description,
            }
        )
    return entries


def matches_slash_completion_search(search: str, query: str) -> bool:
    normalized_search = str(search or "").strip().lower().lstrip("/")
    normalized_query = str(query or "").strip().lower().lstrip("/@")
    if not normalized_query:
        return True
    if normalized_search.startswith(normalized_query):
        return True
    return normalized_query in normalized_search


def parse_direct_slash_command(prompt: str) -> Dict[str, Any]:
    text = str(prompt or "").strip()
    if not text.startswith("/"):
        return {}
    for spec in DIRECT_SLASH_COMMAND_SPECS:
        command = spec.parser(text)
        if command:
            return command
    return {}


def build_direct_command_alias_line(tool_names: Sequence[str]) -> str:
    tool_set = {
        str(name or "").strip().lower()
        for name in tool_names
        if str(name or "").strip()
    }
    examples: List[str] = []
    for spec in DIRECT_SLASH_COMMAND_SPECS:
        required_tools = {name.lower() for name in spec.required_tools if name}
        if tool_set and required_tools and not (tool_set & required_tools):
            continue
        examples.extend(spec.examples)
        examples.extend(spec.prompt_examples)
    if not examples:
        return ""
    return (
        "Direct command aliases are supported for video workflows, automation scheduling, and shell sessions. "
        "Use these forms when helpful: " + ", ".join(examples) + "."
    )
