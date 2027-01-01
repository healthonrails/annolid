from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from threading import Event as ThreadEvent, Lock
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse
import urllib.error
import urllib.request

from annolid.core.agent.providers.background_chat import run_codex_cli_chat
from annolid.core.agent.providers.codex_cli_provider import (
    DEFAULT_CODEX_CLI_SANDBOX,
    _communicate_with_cancel,
    _normalize_sandbox,
    _terminate_process_tree,
)
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.logger import logger

MAX_EXTERNAL_AGENT_OUTPUT_BYTES = 2 * 1024 * 1024
_MAX_PERSISTED_EXTERNAL_SESSIONS = 256
_SESSION_STATE_LOCK = Lock()


def _session_file_path() -> Path:
    return Path.home() / ".annolid" / "external_agent_sessions.json"


DEFAULT_EXTERNAL_AGENT_ORDER: tuple[str, ...] = (
    "antigravity",
    "codex_cli",
    "claude_code",
    "gemini_cli",
    "opencode",
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_UNRECOGNIZED_FLAG_RE = re.compile(
    r"(?:unknown|unrecognized|invalid|unexpected)\s+(?:option|flag|argument)",
    re.IGNORECASE,
)
_COSMETIC_FLAGS_WITH_VALUE: tuple[str, ...] = (
    "--output-format",
    "--format",
    "--print-timeout",
)

_STANDARD_USER_BIN_DIRS: tuple[str, ...] = (
    "~/.gemini/antigravity/bin",
    "~/.antigravity/antigravity/bin",
    "~/Library/Application Support/Antigravity/bin",
    "~/.local/bin",
    "~/.npm-global/bin",
    "/opt/homebrew/bin",
    "/usr/local/bin",
)


@dataclass(frozen=True)
class ExternalAgentSpec:
    name: str
    display_name: str
    aliases: tuple[str, ...]
    executable_candidates: tuple[str, ...]
    default_model: str
    supports_resume: bool
    install_hint: str
    sandbox_modes: tuple[str, ...] = ("read-only", "workspace-write")
    description: str = ""


BUILTIN_EXTERNAL_AGENTS: dict[str, ExternalAgentSpec] = {
    "codex_cli": ExternalAgentSpec(
        name="codex_cli",
        display_name="OpenAI Codex CLI",
        aliases=("codex", "codex_cli", "codex-cli", "openai_codex_cli"),
        executable_candidates=("codex",),
        default_model="codex-cli/gpt-5.1-codex",
        supports_resume=True,
        install_hint="Install OpenAI Codex CLI (`npm i -g @openai/codex`) and ensure `codex` is on PATH.",
        description="Delegate coding, review, and debugging tasks via `codex exec` / `codex exec resume`.",
    ),
    "antigravity": ExternalAgentSpec(
        name="antigravity",
        display_name="Google Antigravity (agy)",
        aliases=(
            "antigravity",
            "agy",
            "antigravity_cli",
            "antigravity-cli",
            "google_antigravity",
            "google-antigravity",
        ),
        executable_candidates=("agy", "antigravity"),
        default_model="",
        supports_resume=False,
        install_hint=(
            "Install Google Antigravity CLI (`agy`) and ensure it is on PATH, or run inside an "
            "Antigravity environment exposing `ANTIGRAVITY_LS_ADDRESS` and `ANTIGRAVITY_CSRF_TOKEN`."
        ),
        description=(
            "Delegate tasks to Google Antigravity via headless `agy -p --output-format json` "
            "or local Antigravity ConversationService HTTP+JSON when available."
        ),
    ),
    "claude_code": ExternalAgentSpec(
        name="claude_code",
        display_name="Claude Code CLI",
        aliases=("claude_code", "claude-code", "claude", "anthropic_claude_code"),
        executable_candidates=("claude",),
        default_model="",
        supports_resume=True,
        install_hint="Install Claude Code (`npm i -g @anthropic-ai/claude-code`) and ensure `claude` is on PATH.",
        description="Delegate tasks to Claude Code via headless `claude -p --output-format json` with session resume.",
    ),
    "gemini_cli": ExternalAgentSpec(
        name="gemini_cli",
        display_name="Gemini CLI",
        aliases=("gemini_cli", "gemini-cli", "gemini"),
        executable_candidates=("gemini",),
        default_model="",
        supports_resume=False,
        install_hint="Install Gemini CLI (`npm i -g @google/gemini-cli`) and ensure `gemini` is on PATH.",
        description="Delegate tasks to Gemini CLI via headless `gemini -p`.",
    ),
    "opencode": ExternalAgentSpec(
        name="opencode",
        display_name="OpenCode CLI",
        aliases=("opencode", "open-code", "opencode_cli"),
        executable_candidates=("opencode",),
        default_model="",
        supports_resume=False,
        install_hint="Install OpenCode (`opencode`) and ensure it is on PATH.",
        description="Delegate tasks to OpenCode via headless `opencode run --format json`.",
    ),
}

_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _spec in BUILTIN_EXTERNAL_AGENTS.values():
    _ALIAS_TO_CANONICAL[_spec.name] = _spec.name
    for _alias in _spec.aliases:
        _ALIAS_TO_CANONICAL[_alias.lower()] = _spec.name


@dataclass
class CustomExternalAgentOverride:
    name: str
    cli_path: str = ""
    default_model: str = ""
    args_template: list[str] = field(default_factory=list)
    enabled: bool = True
    extra_args: list[str] = field(default_factory=list)


def canonicalize_external_agent_name(
    raw_name: str,
    *,
    custom_configs: Mapping[str, Any] | None = None,
) -> str:
    cleaned = str(raw_name or "").strip().lower().replace(" ", "_")
    if not cleaned:
        return "codex_cli"
    if cleaned == "auto":
        return "auto"
    if cleaned in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[cleaned]
    hyphen_norm = cleaned.replace("_", "-")
    if hyphen_norm in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[hyphen_norm]
    if custom_configs:
        for key in custom_configs:
            key_norm = str(key or "").strip().lower()
            if key_norm and key_norm in {cleaned, hyphen_norm}:
                return key_norm
    return cleaned


def default_model_for_external_agent(
    agent_name: str,
    *,
    custom_configs: Mapping[str, Any] | None = None,
) -> str:
    canonical = canonicalize_external_agent_name(
        agent_name, custom_configs=custom_configs
    )
    override = _override_for_agent(canonical, custom_configs)
    if override:
        configured_model = str(
            override.get("default_model") or override.get("model") or ""
        ).strip()
        if configured_model:
            return configured_model
    spec = BUILTIN_EXTERNAL_AGENTS.get(canonical)
    return spec.default_model if spec is not None else ""


def is_allowed_external_agent(
    agent_name: str,
    *,
    custom_configs: Mapping[str, Any] | None = None,
) -> bool:
    """Return True only for built-in agents or agents explicitly configured in tools.external_agents."""
    canonical = canonicalize_external_agent_name(
        agent_name, custom_configs=custom_configs
    )
    if canonical in BUILTIN_EXTERNAL_AGENTS:
        return True
    return bool(_override_for_agent(canonical, custom_configs))


def _resolve_executable(
    candidates: Sequence[str],
    *,
    explicit_path: str = "",
) -> str:
    ordered: list[str] = []
    if str(explicit_path or "").strip():
        ordered.append(str(explicit_path).strip())
    ordered.extend(str(item).strip() for item in candidates if str(item).strip())

    for cand in ordered:
        expanded = Path(cand).expanduser()
        if expanded.is_absolute() or "/" in cand or "\\" in cand:
            if expanded.is_file() and os.access(expanded, os.X_OK):
                return str(expanded.resolve())
            continue
        found = shutil.which(cand)
        if found:
            return str(Path(found).resolve())
        for raw_dir in _STANDARD_USER_BIN_DIRS:
            try:
                probe = Path(raw_dir).expanduser() / cand
                if probe.is_file() and os.access(probe, os.X_OK):
                    return str(probe.resolve())
            except OSError:
                continue
    return ""


def _parse_loopback_antigravity_server() -> tuple[str, str]:
    raw_addr = str(os.environ.get("ANTIGRAVITY_LS_ADDRESS") or "").strip()
    csrf_token = str(os.environ.get("ANTIGRAVITY_CSRF_TOKEN") or "").strip()
    if not raw_addr or not csrf_token:
        return "", ""
    target = raw_addr if "://" in raw_addr else f"http://{raw_addr}"
    parsed = urlparse(target)
    host = (parsed.hostname or "").strip().lower()
    if parsed.scheme not in {"http", "https"} or host not in _LOOPBACK_HOSTS:
        return "", ""
    try:
        port = parsed.port
    except ValueError:
        return "", ""
    if port is None:
        return "", ""
    formatted_host = f"[{host}]" if ":" in host else host
    return f"{parsed.scheme}://{formatted_host}:{port}", csrf_token


def _override_for_agent(
    name: str,
    custom_configs: Mapping[str, Any] | None = None,
) -> Mapping[str, Any]:
    if not custom_configs:
        return {}
    raw = custom_configs.get(name)
    if raw is None:
        target = canonicalize_external_agent_name(name, custom_configs=custom_configs)
        for key, value in custom_configs.items():
            key_canon = canonicalize_external_agent_name(
                str(key or ""), custom_configs=custom_configs
            )
            if key_canon == target:
                raw = value
                break
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return raw
    if hasattr(raw, "to_dict"):
        return dict(raw.to_dict())
    return {
        "cli_path": getattr(raw, "cli_path", ""),
        "default_model": getattr(raw, "default_model", ""),
        "args_template": list(getattr(raw, "args_template", []) or []),
        "extra_args": list(getattr(raw, "extra_args", []) or []),
        "enabled": bool(getattr(raw, "enabled", True)),
    }


_AGENT_AUTH_ENV_ALLOWLIST: dict[str, tuple[str, ...]] = {
    "codex_cli": ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID", "CODEX_"),
    "claude_code": (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDE_",
    ),
    "gemini_cli": (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_GENAI_USE_VERTEXAI",
    ),
    "antigravity": (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ANTIGRAVITY_LS_ADDRESS",
        "ANTIGRAVITY_CSRF_TOKEN",
    ),
    "opencode": (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENCODE_",
    ),
}


def _build_scoped_external_agent_env(
    *,
    agent: str,
    env_extra: Mapping[str, str] | None = None,
    override: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Sanitize host env while preserving only the target agent's own auth env vars."""
    from annolid.core.agent.tools.shell_guard import build_sanitized_env

    env = build_sanitized_env(base_env=os.environ)
    allow_patterns: list[str] = list(_AGENT_AUTH_ENV_ALLOWLIST.get(agent, ()))
    if isinstance(override, Mapping):
        custom_allow = override.get("env_allowlist")
        if isinstance(custom_allow, (list, tuple)):
            allow_patterns.extend(
                str(item).strip().upper() for item in custom_allow if str(item).strip()
            )
    if allow_patterns:
        for key, val in os.environ.items():
            upper = key.upper()
            for pat in allow_patterns:
                if (pat.endswith("_") and upper.startswith(pat)) or upper == pat:
                    env[key] = val
                    break
    if env_extra:
        env.update({str(k): str(v) for k, v in env_extra.items()})
    return env


def _probe_cli_version(executable: str, timeout_s: float = 2.0) -> str:
    if not executable:
        return ""
    try:
        proc = subprocess.run(  # noqa: S603 - pinned resolved executable, shell=False
            [executable, "--version"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        out = (proc.stdout or proc.stderr or "").strip().splitlines()
        return out[0][:120] if out else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def discover_external_agents(
    *,
    custom_configs: Mapping[str, Any] | None = None,
    preferred_order: Sequence[str] | None = None,
    check_health: bool = False,
) -> list[dict[str, Any]]:
    """Inspect all built-in and configured external coding agents on this machine."""
    order: list[str] = []
    seen: set[str] = set()
    for candidate in list(preferred_order or []) + list(DEFAULT_EXTERNAL_AGENT_ORDER):
        canon = canonicalize_external_agent_name(
            candidate, custom_configs=custom_configs
        )
        if canon and canon != "auto" and canon not in seen:
            seen.add(canon)
            order.append(canon)
    for key in custom_configs or {}:
        canon = canonicalize_external_agent_name(key, custom_configs=custom_configs)
        if canon and canon != "auto" and canon not in seen:
            seen.add(canon)
            order.append(canon)

    ls_url, _ls_token = _parse_loopback_antigravity_server()
    rows: list[dict[str, Any]] = []
    for name in order:
        override = _override_for_agent(name, custom_configs)
        if override and not bool(override.get("enabled", True)):
            continue
        spec = BUILTIN_EXTERNAL_AGENTS.get(name)
        explicit_cli = str(
            override.get("cli_path") or override.get("command") or ""
        ).strip()
        auth_patterns = _AGENT_AUTH_ENV_ALLOWLIST.get(name, ())
        auth_env_present = [
            k
            for k in os.environ
            if any(
                (p.endswith("_") and k.upper().startswith(p)) or k.upper() == p
                for p in auth_patterns
            )
            and str(os.environ.get(k) or "").strip()
        ]
        if spec is not None:
            exe = _resolve_executable(
                spec.executable_candidates, explicit_path=explicit_cli
            )
            transport = "cli" if exe else ""
            available = bool(exe)
            if name == "antigravity" and not available and ls_url:
                transport = "conversation_service"
                available = True
            row: dict[str, Any] = {
                "name": spec.name,
                "display_name": spec.display_name,
                "aliases": list(spec.aliases),
                "available": available,
                "transport": transport or "unavailable",
                "executable": exe,
                "endpoint": (ls_url if transport == "conversation_service" else ""),
                "default_model": str(
                    override.get("default_model") or spec.default_model
                ),
                "supports_resume": spec.supports_resume,
                "sandbox_modes": list(spec.sandbox_modes),
                "description": spec.description,
                "install_hint": "" if available else spec.install_hint,
            }
            if check_health:
                row["version"] = _probe_cli_version(exe) if (available and exe) else ""
                row["auth_env_configured"] = bool(auth_env_present)
            rows.append(row)
        else:
            exe = _resolve_executable((), explicit_path=explicit_cli or name)
            row = {
                "name": name,
                "display_name": f"Custom Agent ({name})",
                "aliases": [name],
                "available": bool(exe),
                "transport": "cli" if exe else "unavailable",
                "executable": exe,
                "endpoint": "",
                "default_model": str(override.get("default_model") or ""),
                "supports_resume": False,
                "sandbox_modes": ["read-only", "workspace-write"],
                "description": "User-configured external coding CLI agent.",
                "install_hint": (
                    ""
                    if exe
                    else f"Configure `tools.external_agents.{name}.cli_path` or install `{name}` on PATH."
                ),
            }
            if check_health:
                row["version"] = _probe_cli_version(exe) if exe else ""
            rows.append(row)
    return rows


def pick_default_external_agent(
    *,
    custom_configs: Mapping[str, Any] | None = None,
    preferred_order: Sequence[str] | None = None,
) -> Optional[dict[str, Any]]:
    agents = discover_external_agents(
        custom_configs=custom_configs,
        preferred_order=preferred_order,
    )
    for row in agents:
        if row.get("available"):
            return row
    return None


def _session_key(agent: str, session_id: str, workdir: str) -> str:
    return f"{agent}::{session_id}::{Path(workdir).expanduser().resolve()}"


def _load_external_session_id(*, agent: str, session_id: str, workdir: str) -> str:
    if not session_id:
        return ""
    session_file = _session_file_path()
    with _SESSION_STATE_LOCK:
        try:
            raw = session_file.read_text(encoding="utf-8")
            data = json.loads(raw)
        except Exception:
            return ""
    if not isinstance(data, dict):
        return ""
    return str(data.get(_session_key(agent, session_id, workdir)) or "").strip()


def _save_external_session_id(
    *, agent: str, session_id: str, workdir: str, remote_id: str
) -> None:
    if not session_id or not remote_id:
        return
    session_file = _session_file_path()
    with _SESSION_STATE_LOCK:
        try:
            raw = session_file.read_text(encoding="utf-8")
            data = json.loads(raw)
            if not isinstance(data, dict):
                data = {}
        except Exception:
            data = {}
        key = _session_key(agent, session_id, workdir)
        data.pop(key, None)
        data[key] = str(remote_id).strip()
        while len(data) > _MAX_PERSISTED_EXTERNAL_SESSIONS:
            oldest_key = next(iter(data))
            data.pop(oldest_key, None)
        try:
            atomic_write_json(session_file, data, mode=0o600)
        except Exception:
            logger.debug("Failed to persist external agent session mapping.")


def delete_external_session_id(*, agent: str, session_id: str, workdir: str) -> None:
    """Remove a persisted remote session ID mapping when a coding session closes."""
    _delete_external_session_id(agent=agent, session_id=session_id, workdir=workdir)


def _delete_external_session_id(*, agent: str, session_id: str, workdir: str) -> None:
    if not session_id:
        return
    session_file = _session_file_path()
    with _SESSION_STATE_LOCK:
        try:
            raw = session_file.read_text(encoding="utf-8")
            data = json.loads(raw)
            if not isinstance(data, dict):
                return
        except Exception:
            return
        if data.pop(_session_key(agent, session_id, workdir), None) is not None:
            try:
                atomic_write_json(session_file, data, mode=0o600)
            except (OSError, TypeError, ValueError):
                logger.debug(
                    "Failed to persist external agent session deletion to %s",
                    session_file,
                    exc_info=True,
                )


def _compose_delegated_prompt(
    *,
    prompt: str,
    agent_display_name: str,
    sandbox: str,
    history: Sequence[Mapping[str, Any]],
    has_remote_session: bool,
) -> str:
    sections: list[str] = [
        f"You are executing a delegated task from Annolid Bot via {agent_display_name}.",
    ]
    if sandbox == "workspace-write":
        sections.append(
            "Sandbox mode: workspace-write. You may inspect and modify files inside the assigned workspace "
            "when needed, keep changes scoped, avoid committing or leaking secrets, and report exact validation run."
        )
    else:
        sections.append(
            "Sandbox mode: read-only. Inspect and analyze only; do not modify files or run mutating commands."
        )
    if not has_remote_session and history:
        prior_lines: list[str] = []
        # Include concise prior turns (excluding the current prompt if already appended)
        trimmed = list(history)[-8:]
        if (
            trimmed
            and str(trimmed[-1].get("role") or "").lower() == "user"
            and str(trimmed[-1].get("content") or "").strip()
            == str(prompt or "").strip()
        ):
            trimmed = trimmed[:-1]
        for msg in trimmed:
            role = str(msg.get("role") or "user").strip().upper()
            content = str(msg.get("content") or "").strip()
            if content:
                prior_lines.append(f"{role}: {content[:2000]}")
        if prior_lines:
            sections.append("Prior delegated session turns:\n" + "\n".join(prior_lines))
    sections.append(f"Task:\n{str(prompt or '').strip()}")
    return "\n\n".join(sections).strip()


def _parse_cli_json_response(stdout: str) -> tuple[str, str]:
    """Extract (response_text, remote_session_id) from JSON, NDJSON, or plain text stdout."""
    raw = str(stdout or "").strip()
    if not raw:
        return "", ""

    def _extract_from_obj(
        obj: Any, *, preserve_whitespace: bool = False
    ) -> tuple[str, str]:
        if not isinstance(obj, Mapping):
            return "", ""
        remote_id = str(
            obj.get("session_id")
            or obj.get("sessionId")
            or obj.get("conversation_id")
            or obj.get("conversationId")
            or obj.get("thread_id")
            or obj.get("threadId")
            or ""
        ).strip()
        for key in (
            "result",
            "response",
            "text",
            "output",
            "content",
            "message",
            "part",
        ):
            val = obj.get(key)
            if isinstance(val, str):
                cleaned = val if preserve_whitespace else val.strip()
                if cleaned:
                    return cleaned, remote_id
            if isinstance(val, Mapping):
                nested_text, nested_id = _extract_from_obj(
                    val, preserve_whitespace=preserve_whitespace
                )
                if nested_text:
                    return nested_text, remote_id or nested_id
        structured = obj.get("structured_output")
        if isinstance(structured, (dict, list)) and structured:
            return json.dumps(structured, ensure_ascii=False), remote_id
        return "", remote_id

    try:
        parsed = json.loads(raw)
        text, sid = _extract_from_obj(parsed)
        if text or sid:
            return text or raw, sid
    except json.JSONDecodeError:
        pass

    # Fallback: parse NDJSON stream lines (e.g., stream-json / opencode --format json)
    last_text = ""
    found_sid = ""
    chunks: list[str] = []
    for line in raw.splitlines():
        line_s = line.strip()
        if not line_s.startswith("{"):
            continue
        try:
            item = json.loads(line_s)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, Mapping):
            continue
        item_type = str(item.get("type") or "").strip().lower()
        is_delta = "delta" in item_type or "chunk" in item_type
        t, sid = _extract_from_obj(item, preserve_whitespace=is_delta)
        if sid:
            found_sid = sid
        if t:
            if is_delta:
                chunks.append(t)
            else:
                last_text = t
    if last_text:
        return last_text.strip(), found_sid
    if chunks:
        return "".join(chunks).strip(), found_sid
    return raw, found_sid


def _extract_cli_json_error(stdout: str) -> str:
    """Detect structured CLI error envelopes (Claude is_error / Antigravity ERROR) even on exit 0."""
    raw = str(stdout or "").strip()
    if not raw or not raw.startswith("{"):
        return ""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return ""
    if not isinstance(parsed, Mapping):
        return ""
    status = str(parsed.get("status") or "").strip().upper()
    if parsed.get("is_error") is True or status in {"ERROR", "FAILED"}:
        detail = str(
            parsed.get("error") or parsed.get("result") or parsed.get("message") or ""
        ).strip()
        return detail or "External agent reported an error."
    return ""


def _run_subprocess_argv(
    cmd: Sequence[str],
    *,
    workdir: str,
    timeout_seconds: float,
    cancel_event: Optional[ThreadEvent],
    stdin_text: str = "",
    env_extra: Mapping[str, str] | None = None,
    agent: str = "",
    agent_label: str = "External agent",
    override: Mapping[str, Any] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = _build_scoped_external_agent_env(
        agent=agent,
        env_extra=env_extra,
        override=override,
    )
    argv = [str(part) for part in cmd]
    popen_kwargs: Dict[str, Any] = {}
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(  # noqa: S603 - pinned resolved executable, shell=False
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=workdir,
        env=env,
        **popen_kwargs,
    )
    try:
        stdout, stderr = _communicate_with_cancel(
            proc,
            prompt=stdin_text,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
            agent_label=agent_label,
            max_stdout_chars=MAX_EXTERNAL_AGENT_OUTPUT_BYTES,
            max_stderr_chars=256 * 1024,
        )
    except Exception:
        if proc.poll() is None:
            _terminate_process_tree(proc, force=True)
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
        raise
    return subprocess.CompletedProcess(
        argv, proc.returncode, stdout=stdout, stderr=stderr
    )


def _post_antigravity_rpc(
    *,
    opener: urllib.request.OpenerDirector,
    endpoint: str,
    method: str,
    csrf_token: str,
    body: Mapping[str, Any],
    timeout_seconds: float,
) -> dict[str, Any]:
    url = f"{endpoint}/product.v1.ConversationService/{method}"
    req = urllib.request.Request(
        url,
        data=json.dumps(dict(body)).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": csrf_token,
        },
        method="POST",
    )
    with opener.open(req, timeout=min(60.0, max(5.0, timeout_seconds))) as resp:
        raw = resp.read(MAX_EXTERNAL_AGENT_OUTPUT_BYTES).decode(
            "utf-8", errors="replace"
        )
    parsed = json.loads(raw) if raw.strip() else {}
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def _run_antigravity_conversation_service(
    *,
    endpoint: str,
    csrf_token: str,
    prompt: str,
    model: str,
    label: str,
    workdir: str,
    sandbox: str,
    timeout_seconds: float,
    cancel_event: Optional[ThreadEvent] = None,
    poll_interval_seconds: float = 0.5,
) -> str:
    scoped_prompt = f"Workspace: {workdir}\n\n{prompt}" if workdir else prompt
    body: dict[str, Any] = {
        "title": (label or prompt[:60] or "Annolid Delegated Task").strip(),
        "tags": ["annolid-bot", "delegated"],
        "prompt": [{"text": scoped_prompt}],
    }
    if model:
        body["model"] = model
    project_id = str(os.environ.get("ANTIGRAVITY_PROJECT_ID") or "").strip()
    if project_id:
        body["projectId"] = project_id

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        parsed = _post_antigravity_rpc(
            opener=opener,
            endpoint=endpoint,
            method="CreateConversation",
            csrf_token=csrf_token,
            body=body,
            timeout_seconds=timeout_seconds,
        )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(
            f"Antigravity ConversationService returned HTTP {exc.code}: {detail}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Failed to contact local Antigravity ConversationService at {endpoint}: {exc}"
        ) from exc

    conv = parsed.get("conversation") if isinstance(parsed, Mapping) else None
    if not isinstance(conv, Mapping):
        conv = parsed if isinstance(parsed, Mapping) else {}
    conv_id = str(conv.get("conversationId") or conv.get("id") or "").strip()
    state = conv.get("state") if isinstance(conv.get("state"), Mapping) else {}
    run_state = str(state.get("runState") or "").strip()
    summary = str(state.get("summary") or "").strip()
    status = "submitted"

    if conv_id and timeout_seconds > 0:
        deadline = time.monotonic() + min(float(timeout_seconds), 600.0)
        sleep_s = max(0.05, min(2.0, float(poll_interval_seconds)))
        while True:
            if cancel_event is not None and cancel_event.is_set():
                status = "cancelled"
                break
            try:
                polled = _post_antigravity_rpc(
                    opener=opener,
                    endpoint=endpoint,
                    method="GetConversation",
                    csrf_token=csrf_token,
                    body={"conversationId": conv_id},
                    timeout_seconds=min(15.0, timeout_seconds),
                )
            except Exception:
                # GetConversation may be absent or transiently unavailable; fall back to submitted status.
                break
            polled_conv = (
                polled.get("conversation")
                if isinstance(polled.get("conversation"), Mapping)
                else polled
            )
            polled_state = (
                polled_conv.get("state")
                if isinstance(polled_conv, Mapping)
                and isinstance(polled_conv.get("state"), Mapping)
                else {}
            )
            new_run_state = str(polled_state.get("runState") or "").strip()
            new_summary = str(polled_state.get("summary") or "").strip()
            if new_run_state:
                run_state = new_run_state
            if new_summary:
                summary = new_summary
            if run_state == "RUN_STATE_IDLE":
                status = "completed"
                break
            if time.monotonic() >= deadline:
                status = "running" if run_state == "RUN_STATE_RUNNING" else "submitted"
                break
            if cancel_event is not None:
                if cancel_event.wait(timeout=sleep_s):
                    status = "cancelled"
                    break
            else:
                time.sleep(sleep_s)
            sleep_s = min(2.0, sleep_s * 1.5)

    sandbox_note = (
        f"ConversationService runs under Antigravity's workspace and approval policy "
        f"(requested sandbox={sandbox}); install the `agy` CLI for strict CLI sandbox flags."
    )
    if status == "completed":
        message = f"Local Antigravity conversation {conv_id} finished" + (
            f": {summary}" if summary else "."
        )
    elif conv_id:
        message = (
            f"Submitted delegated task to local Antigravity conversation {conv_id} "
            f"(status={status}"
            + (f", run_state={run_state}" if run_state else "")
            + ")."
        )
    else:
        message = "Submitted delegated task to local Antigravity ConversationService."

    return json.dumps(
        {
            "ok": True,
            "agent": "antigravity",
            "transport": "conversation_service",
            "conversation_id": conv_id,
            "status": status,
            "run_state": run_state,
            "summary": summary,
            "sandbox_note": sandbox_note,
            "message": message,
        },
        ensure_ascii=False,
    )


def _build_cli_command(
    *,
    agent: str,
    executable: str,
    prompt: str,
    model: str,
    workdir: str,
    sandbox: str,
    timeout_seconds: float,
    remote_session_id: str,
    override: Mapping[str, Any],
    extra_read_dirs: Sequence[str] = (),
) -> tuple[list[str], str]:
    """Build (argv, stdin_text) for a non-Codex external agent CLI."""
    extra_args = [
        str(tok).strip()
        for tok in (override.get("extra_args") or [])
        if str(tok).strip()
    ]
    args_template = [
        str(tok) for tok in (override.get("args_template") or []) if str(tok).strip()
    ]
    clean_extra_dirs = [
        str(Path(d).expanduser().resolve())
        for d in (extra_read_dirs or ())
        if str(d or "").strip()
        and str(Path(d).expanduser().resolve())
        != str(Path(workdir).expanduser().resolve())
    ]
    if args_template:
        subs = {
            "{prompt}": prompt,
            "{workspace}": workdir,
            "{model}": model,
            "{sandbox}": sandbox,
            "{session_id}": remote_session_id,
        }
        template_re = re.compile("|".join(re.escape(k) for k in subs))
        cmd = [executable]
        for tok in args_template:
            cmd.append(template_re.sub(lambda match: subs[match.group(0)], tok))
        cmd.extend(extra_args)
        return cmd, ""

    if agent == "antigravity":
        cmd = [
            executable,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--add-dir",
            workdir,
        ]
        for extra_dir in clean_extra_dirs:
            cmd.extend(["--add-dir", extra_dir])
        if sandbox == "workspace-write":
            cmd.append("--dangerously-skip-permissions")
        else:
            cmd.append("--sandbox")
        if model:
            cmd.extend(["--model", model])
        if timeout_seconds > 0:
            cmd.extend(["--print-timeout", f"{int(max(10, timeout_seconds))}s"])
        cmd.extend(extra_args)
        return cmd, ""

    if agent == "claude_code":
        cmd = [executable, "-p", prompt, "--output-format", "json"]
        for extra_dir in clean_extra_dirs:
            cmd.extend(["--add-dir", extra_dir])
        if remote_session_id:
            cmd.extend(["--resume", remote_session_id])
        if sandbox == "workspace-write":
            cmd.extend(["--permission-mode", "acceptEdits"])
        else:
            cmd.extend(["--permission-mode", "plan"])
        if model:
            cmd.extend(["--model", model])
        cmd.extend(extra_args)
        return cmd, ""

    if agent == "gemini_cli":
        cmd = [executable, "-p", prompt, "--output-format", "json"]
        if sandbox == "workspace-write":
            cmd.extend(["--approval-mode", "auto_edit"])
        else:
            cmd.append("--sandbox")
        if model:
            cmd.extend(["-m", model])
        cmd.extend(extra_args)
        return cmd, ""

    if agent == "opencode":
        cmd = [executable, "run", prompt, "--format", "json"]
        if model:
            cmd.extend(["--model", model])
        cmd.extend(extra_args)
        return cmd, ""

    # Fallback custom CLI shape: <exe> -p <prompt>
    cmd = [executable, "-p", prompt, *extra_args]
    return cmd, ""


def _strip_rejected_cosmetic_flags(
    cmd: Sequence[str], error_text: str
) -> list[str] | None:
    """Remove only rejected cosmetic flags (--output-format/--format/--print-timeout), never sandbox flags."""
    lowered = str(error_text or "").lower()
    if not _UNRECOGNIZED_FLAG_RE.search(lowered):
        return None
    rejected = [flag for flag in _COSMETIC_FLAGS_WITH_VALUE if flag in lowered]
    if not rejected:
        return None
    cleaned: list[str] = []
    i = 0
    items = list(cmd)
    removed = False
    while i < len(items):
        tok = str(items[i])
        if tok in rejected:
            removed = True
            i += 2  # skip flag and its value
            continue
        if any(tok.startswith(f"{flag}=") for flag in rejected):
            removed = True
            i += 1
            continue
        cleaned.append(tok)
        i += 1
    return cleaned if removed else None


def run_external_agent_turn(
    *,
    prompt: str,
    image_path: str = "",
    model: str = "",
    provider_name: str = "codex_cli",
    settings: Optional[Dict[str, Any]] = None,
    load_history_messages: Optional[Callable[[], List[Dict[str, Any]]]] = None,
    session_id: str = "",
    runtime: str = "acp",
    workdir: str = "",
    extra_read_dirs: Sequence[str] = (),
    cancel_event: Optional[ThreadEvent] = None,
    max_tokens: int = 4096,
    timeout_s: Optional[float] = 600.0,
) -> Tuple[str, str]:
    """Execute one delegated turn against Codex, Antigravity, Claude Code, Gemini CLI, OpenCode, or a custom CLI."""
    cfg_settings = dict(settings or {})
    custom_configs = dict(cfg_settings.get("external_agents") or {})
    agent = canonicalize_external_agent_name(
        provider_name, custom_configs=custom_configs
    )
    if agent == "auto":
        picked = pick_default_external_agent(custom_configs=custom_configs)
        if picked is None:
            raise RuntimeError(
                "No external coding agent CLI (`agy`, `codex`, `claude`, `gemini`, `opencode`) "
                "was found on PATH. Install one or run `delegate_to_agent(action='list_agents')`."
            )
        agent = str(picked["name"])

    provider_block = dict(
        cfg_settings.get(agent) or cfg_settings.get(provider_name) or {}
    )
    resolved_workdir = str(
        Path(workdir or provider_block.get("workdir") or os.getcwd())
        .expanduser()
        .resolve()
    )
    sandbox = _normalize_sandbox(
        provider_block.get("sandbox") or DEFAULT_CODEX_CLI_SANDBOX
    )
    timeout_seconds = float(timeout_s) if timeout_s and float(timeout_s) > 0 else 600.0
    override = _override_for_agent(agent, custom_configs)
    if override and not bool(override.get("enabled", True)):
        raise RuntimeError(
            f"External agent `{agent}` is disabled in `tools.external_agents` configuration."
        )
    if not is_allowed_external_agent(agent, custom_configs=custom_configs):
        supported = ", ".join(sorted(BUILTIN_EXTERNAL_AGENTS.keys()))
        raise ValueError(
            f"Unknown external agent `{agent}`. Supported built-in agents: {supported} "
            "(or explicitly configure a custom agent under `tools.external_agents`)."
        )

    # Codex CLI reuses Annolid's existing battle-tested CodexCLIProvider implementation.
    if agent == "codex_cli":
        codex_settings = dict(cfg_settings)
        codex_block = dict(codex_settings.get("codex_cli") or {})
        codex_block["workdir"] = resolved_workdir
        codex_block["sandbox"] = sandbox
        if override.get("cli_path") and not codex_block.get("cli_path"):
            codex_block["cli_path"] = str(override["cli_path"])
        codex_settings["codex_cli"] = codex_block
        resolved_model = str(model or "").strip() or default_model_for_external_agent(
            "codex_cli", custom_configs=custom_configs
        )

        def _deduped_codex_history() -> List[Dict[str, Any]]:
            rows = list(
                load_history_messages() if callable(load_history_messages) else []
            )
            if (
                rows
                and str(rows[-1].get("role") or "").strip().lower() == "user"
                and str(rows[-1].get("content") or "").strip()
                == str(prompt or "").strip()
            ):
                rows = rows[:-1]
            return rows

        return run_codex_cli_chat(
            prompt=prompt,
            image_path=image_path,
            model=resolved_model,
            provider_name="codex_cli",
            settings=codex_settings,
            load_history_messages=_deduped_codex_history,
            session_id=session_id,
            runtime=runtime or "acp",
            cancel_event=cancel_event,
            max_tokens=max_tokens,
            timeout_s=timeout_seconds,
        )

    spec = BUILTIN_EXTERNAL_AGENTS.get(agent)
    explicit_cli = str(
        provider_block.get("cli_path")
        or override.get("cli_path")
        or override.get("command")
        or ""
    ).strip()
    candidates = spec.executable_candidates if spec is not None else (agent,)
    executable = _resolve_executable(candidates, explicit_path=explicit_cli)

    history = list(load_history_messages() if callable(load_history_messages) else [])
    remote_sid = (
        _load_external_session_id(
            agent=agent, session_id=session_id, workdir=resolved_workdir
        )
        if (spec is not None and spec.supports_resume and session_id)
        else ""
    )
    display_name = spec.display_name if spec is not None else agent
    composed_prompt = _compose_delegated_prompt(
        prompt=prompt,
        agent_display_name=display_name,
        sandbox=sandbox,
        history=history,
        has_remote_session=bool(remote_sid),
    )
    resolved_model = str(model or "").strip() or default_model_for_external_agent(
        agent, custom_configs=custom_configs
    )

    if not executable:
        if agent == "antigravity":
            ls_url, ls_token = _parse_loopback_antigravity_server()
            if ls_url and ls_token:
                reply = _run_antigravity_conversation_service(
                    endpoint=ls_url,
                    csrf_token=ls_token,
                    prompt=composed_prompt,
                    model=resolved_model,
                    label=str(prompt or "")[:60],
                    workdir=resolved_workdir,
                    sandbox=sandbox,
                    timeout_seconds=timeout_seconds,
                    cancel_event=cancel_event,
                )
                return str(prompt or ""), reply
        hint = (
            spec.install_hint
            if spec is not None
            else f"Configure `tools.external_agents.{agent}.cli_path` or install `{agent}` on PATH."
        )
        raise RuntimeError(
            f"External agent `{agent}` ({display_name}) is unavailable. {hint}"
        )

    env_extra = {
        "ANNOLID_AGENT_RUNTIME": runtime or "acp",
        "ANNOLID_DELEGATED_AGENT": agent,
    }
    if session_id:
        env_extra["ANNOLID_ACP_SESSION_ID"] = session_id

    cmd, stdin_text = _build_cli_command(
        agent=agent,
        executable=executable,
        prompt=composed_prompt,
        model=resolved_model,
        workdir=resolved_workdir,
        sandbox=sandbox,
        timeout_seconds=timeout_seconds,
        remote_session_id=remote_sid,
        override=override,
        extra_read_dirs=extra_read_dirs,
    )
    completed = _run_subprocess_argv(
        cmd,
        workdir=resolved_workdir,
        timeout_seconds=timeout_seconds,
        cancel_event=cancel_event,
        stdin_text=stdin_text,
        env_extra=env_extra,
        agent=agent,
        agent_label=display_name,
        override=override,
    )

    # If resuming an expired remote session failed, retry once fresh.
    if completed.returncode != 0 and remote_sid:
        _delete_external_session_id(
            agent=agent, session_id=session_id, workdir=resolved_workdir
        )
        composed_fresh = _compose_delegated_prompt(
            prompt=prompt,
            agent_display_name=display_name,
            sandbox=sandbox,
            history=history,
            has_remote_session=False,
        )
        cmd, stdin_text = _build_cli_command(
            agent=agent,
            executable=executable,
            prompt=composed_fresh,
            model=resolved_model,
            workdir=resolved_workdir,
            sandbox=sandbox,
            timeout_seconds=timeout_seconds,
            remote_session_id="",
            override=override,
            extra_read_dirs=extra_read_dirs,
        )
        completed = _run_subprocess_argv(
            cmd,
            workdir=resolved_workdir,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
            stdin_text=stdin_text,
            env_extra=env_extra,
            agent=agent,
            agent_label=display_name,
            override=override,
        )

    # If a built-in CLI rejects a cosmetic formatting/timeout flag across CLI versions,
    # retry once without that cosmetic flag (never weakening sandbox/permission flags).
    if completed.returncode != 0 and not override.get("args_template"):
        combined_err = f"{completed.stderr or ''}\n{completed.stdout or ''}"
        fallback_cmd = _strip_rejected_cosmetic_flags(cmd, combined_err)
        if fallback_cmd is not None:
            completed = _run_subprocess_argv(
                fallback_cmd,
                workdir=resolved_workdir,
                timeout_seconds=timeout_seconds,
                cancel_event=cancel_event,
                stdin_text=stdin_text,
                env_extra=env_extra,
                agent=agent,
                agent_label=display_name,
                override=override,
            )

    stdout_capped = str(completed.stdout or "")[:MAX_EXTERNAL_AGENT_OUTPUT_BYTES]
    stderr_capped = str(completed.stderr or "")[:65536]
    text, new_remote_sid = _parse_cli_json_response(stdout_capped)
    json_error = _extract_cli_json_error(stdout_capped)
    if spec is not None and spec.supports_resume and session_id and new_remote_sid:
        _save_external_session_id(
            agent=agent,
            session_id=session_id,
            workdir=resolved_workdir,
            remote_id=new_remote_sid,
        )

    if completed.returncode != 0 or json_error:
        detail = json_error or text or stderr_capped.strip() or stdout_capped.strip()
        if _UNRECOGNIZED_FLAG_RE.search(f"{stderr_capped}\n{stdout_capped}"):
            guidance = (
                f" Tip: customize flags for `{agent}` via "
                f"`tools.external_agents.{agent}.args_template` in `~/.annolid/agent_config.json`."
            )
            detail = f"{detail}{guidance}" if detail else guidance.strip()
        raise RuntimeError(
            detail
            or f"External agent `{agent}` exited with code {completed.returncode}."
        )
    if text:
        return str(prompt or ""), text
    raise RuntimeError(f"External agent `{agent}` returned an empty response.")


__all__ = [
    "BUILTIN_EXTERNAL_AGENTS",
    "CustomExternalAgentOverride",
    "DEFAULT_EXTERNAL_AGENT_ORDER",
    "ExternalAgentSpec",
    "canonicalize_external_agent_name",
    "default_model_for_external_agent",
    "delete_external_session_id",
    "discover_external_agents",
    "is_allowed_external_agent",
    "pick_default_external_agent",
    "run_external_agent_turn",
]
