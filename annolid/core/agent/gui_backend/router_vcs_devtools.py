"""VCS, filesystem, shell execution, and self-update handlers for the direct GUI router."""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict

RunCallable = Callable[..., Awaitable[Any]]
HandlerMap = Dict[str, Callable[..., Any] | None]
CommandHandler = Callable[
    [Dict[str, Any], HandlerMap, RunCallable], Awaitable[str | Dict[str, Any]]
]


async def _handle_git_status(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["git_status"],
        repo_path=str(args.get("repo_path") or "."),
        short=bool(args.get("short", True)),
    )
    if payload.get("ok"):
        return (
            str(payload.get("result") or "").strip() or "Git status returned no output."
        )
    return str(payload.get("error") or "Failed to get git status.")


async def _handle_git_diff(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["git_diff"],
        repo_path=str(args.get("repo_path") or "."),
        cached=bool(args.get("cached", False)),
        target=(
            str(args.get("target")).strip()
            if args.get("target") not in (None, "")
            else None
        ),
        name_only=bool(args.get("name_only", False)),
    )
    if payload.get("ok"):
        return (
            str(payload.get("result") or "").strip() or "Git diff returned no output."
        )
    return str(payload.get("error") or "Failed to get git diff.")


async def _handle_git_log(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["git_log"],
        repo_path=str(args.get("repo_path") or "."),
        max_count=int(args.get("max_count") or 20),
        oneline=bool(args.get("oneline", True)),
    )
    if payload.get("ok"):
        return str(payload.get("result") or "").strip() or "Git log returned no output."
    return str(payload.get("error") or "Failed to get git log.")


async def _handle_github_pr_status(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["github_pr_status"],
        repo_path=str(args.get("repo_path") or "."),
    )
    if payload.get("ok"):
        return (
            str(payload.get("result") or "").strip()
            or "GitHub PR status returned no output."
        )
    return str(payload.get("error") or "Failed to get GitHub PR status.")


async def _handle_github_pr_checks(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["github_pr_checks"],
        repo_path=str(args.get("repo_path") or "."),
    )
    if payload.get("ok"):
        return (
            str(payload.get("result") or "").strip()
            or "GitHub PR checks returned no output."
        )
    return str(payload.get("error") or "Failed to get GitHub PR checks.")


async def _handle_list_dir(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(handlers["list_dir"], str(args.get("path") or ""))
    if payload.get("ok"):
        res = str(payload.get("result") or "").strip()
        return f"Directory contents:\n{res}" if res else "Directory is empty."
    return str(payload.get("error") or "Failed to list directory.")


async def _handle_read_file(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(handlers["read_file"], str(args.get("path") or ""))
    if payload.get("ok"):
        res = str(payload.get("result") or "").strip()
        if len(res) > 2000:
            res = res[:2000] + "\n...[truncated]"
        return f"File contents:\n{res}" if res else "File is empty."
    return str(payload.get("error") or "Failed to read file.")


async def _handle_exec_command(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(handlers["exec_command"], str(args.get("command") or ""))
    if payload.get("ok"):
        res = str(payload.get("result") or "").strip()
        return f"Command output:\n{res}" if res else "Command executed with no output."
    return str(payload.get("error") or "Failed to execute command.")


async def _handle_annolid_run(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["annolid_run"],
        command=str(args.get("command") or ""),
        working_dir=str(args.get("working_dir") or ""),
        allow_mutation=bool(args.get("allow_mutation", False)),
    )
    if payload.get("ok"):
        stdout_text = str(payload.get("stdout") or "").strip()
        stderr_text = str(payload.get("stderr") or "").strip()
        if stdout_text:
            return f"annolid-run output:\n{stdout_text}"
        if stderr_text:
            return f"annolid-run stderr:\n{stderr_text}"
        return "annolid-run completed."
    error_text = str(payload.get("error") or "Failed to run annolid-run command.")
    if "allow_mutation=true" in error_text:
        return (
            f"{error_text}\n\n"
            "For direct chat commands, review the exact `annolid-run` arguments first. "
            "Then run the typed `annolid_run` tool with `allow_mutation=true` only when needed."
        )
    return error_text


async def _handle_self_update(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    self_update = handlers.get("self_update")
    if self_update is None:
        return "Direct self-update command is not available in this runtime."
    payload = await run(
        self_update,
        channel=str(args.get("channel") or "stable"),
        timeout_s=float(args.get("timeout_s") or 4.0),
        require_signature=bool(args.get("require_signature", False)),
        execute=bool(args.get("execute", False)),
        run_post_check=bool(args.get("run_post_check", True)),
        operator_consent=str(args.get("operator_consent") or ""),
    )
    if payload.get("ok"):
        status = str(payload.get("status") or "").strip().lower()
        channel = str(payload.get("channel") or args.get("channel") or "stable")
        install_mode = str(payload.get("install_mode") or "").strip()
        update_available = payload.get("update_available")
        target_version = str(payload.get("target_version") or "").strip()
        if bool(args.get("execute", False)):
            suffix = ""
            if install_mode:
                suffix += f" Install mode: {install_mode}."
            if bool(payload.get("restart_required", False)):
                suffix += " Restart Annolid to finish applying the update."
            return f"Annolid update completed ({status or 'updated'}) on channel {channel}.{suffix}".strip()
        detail_bits = []
        if update_available is not None:
            detail_bits.append(f"update_available={bool(update_available)}")
        if target_version:
            detail_bits.append(f"target={target_version}")
        detail = f" ({', '.join(detail_bits)})" if detail_bits else ""
        return f"Checked Annolid updates on channel {channel}{detail}."
    reason = str(payload.get("reason") or payload.get("error") or "").strip()
    required_phrase = str(payload.get("required_phrase") or "").strip()
    if required_phrase:
        return (
            "Update is blocked until operator consent is provided. "
            f"Required phrase: {required_phrase}"
        )
    return reason or "Annolid self-update failed."


async def _handle_exec_start(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["exec_start"],
        command=str(args.get("command") or ""),
        working_dir=str(args.get("working_dir") or ""),
        background=bool(args.get("background", True)),
        timeout_s=float(args.get("timeout_s") or 0.0),
        pty=bool(args.get("pty", False)),
    )
    if not payload.get("ok"):
        return str(payload.get("error") or "Failed to start shell session.")
    sid = str(payload.get("session_id") or "").strip()
    if bool(args.get("background", True)):
        if sid:
            return f"Started shell session: {sid}"
        return "Started shell session."
    out = str(payload.get("output") or "").strip()
    return f"Command output:\n{out}" if out else "Command completed."


async def _handle_exec_process(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["exec_process"],
        action=str(args.get("action") or ""),
        session_id=str(args.get("session_id") or ""),
        wait_ms=int(args.get("wait_ms") or 0),
        tail_lines=int(args.get("tail_lines") or 200),
        text=str(args.get("text") or ""),
        submit=bool(args.get("submit", False)),
    )
    if not payload.get("ok"):
        return str(payload.get("error") or "Failed to manage shell session.")
    action = str(args.get("action") or "").strip().lower()
    if action == "list":
        sessions = payload.get("sessions") or []
        if not sessions:
            return "No shell sessions found."
        lines = ["Shell sessions:"]
        for row in sessions[:20]:
            lines.append(f"- {row.get('session_id')} [{row.get('status')}]")
        return "\n".join(lines)
    if action == "poll":
        return (
            f"Session {payload.get('session_id')}: "
            f"{payload.get('status')} (return_code={payload.get('return_code')})"
        )
    if action == "log":
        text_out = str(payload.get("text") or "").strip()
        sid = str(payload.get("session_id") or "").strip()
        return (
            f"Session log ({sid}):\n{text_out}"
            if text_out
            else f"Session log ({sid}) is empty."
        )
    if action in {"write", "submit"}:
        return (
            f"Sent input to session {payload.get('session_id')}"
            if payload.get("ok")
            else "Failed to write to session."
        )
    if action == "kill":
        return f"Killed session {payload.get('session_id')}"
    return "Shell session command completed."


VCS_DEVTOOLS_HANDLERS: Dict[str, CommandHandler] = {
    "git_status": _handle_git_status,
    "git_diff": _handle_git_diff,
    "git_log": _handle_git_log,
    "github_pr_status": _handle_github_pr_status,
    "github_pr_checks": _handle_github_pr_checks,
    "list_dir": _handle_list_dir,
    "read_file": _handle_read_file,
    "exec_command": _handle_exec_command,
    "annolid_run": _handle_annolid_run,
    "self_update": _handle_self_update,
    "exec_start": _handle_exec_start,
    "exec_process": _handle_exec_process,
}
