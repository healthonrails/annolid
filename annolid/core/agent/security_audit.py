from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List

from annolid.core.agent.config import load_config
from annolid.core.agent.config.secrets import (
    SecretsConfig,
    get_secret_store_path,
    inspect_secret_posture,
    load_secret_store,
    read_raw_agent_config,
)
from annolid.core.agent.security_policy import (
    is_digest_pinned_container_image,
    require_signed_skills,
    require_signed_updates,
)
from annolid.core.agent.tools.policy import TOOL_GROUPS, resolve_allowed_tools
from annolid.infrastructure.docker_runtime import (
    validate_docker_cpus_limit,
    validate_docker_memory_limit,
    validate_docker_pids_limit,
    validate_docker_tmpfs_size,
)
from annolid.utils.safe_http import is_loopback_host


_RUNTIME_EXEC_TOOLS = frozenset({"exec", "exec_start", "exec_process"})
_MESSAGING_TOOLS = frozenset({"email", "list_emails", "read_email", "message"})
_AUTOMATION_TOOLS = frozenset({"cron", "automation_schedule", "spawn"})
_WEB_TOOLS = frozenset(
    {
        "web_search",
        "web_fetch",
        "mcp_browser",
        "mcp_browser_navigate",
        "mcp_browser_click",
        "mcp_browser_type",
        "mcp_browser_snapshot",
        "mcp_browser_screenshot",
        "mcp_browser_scroll",
        "mcp_browser_wait",
        "download_url",
        "download_pdf",
        "box",
        "gui_open_in_browser",
    }
)


def _coerce_group_values(values: Iterable[Iterable[str]]) -> list[set[str]]:
    return [set(value) for value in values]


_AUDIT_TOOL_NAMES = sorted(
    set().union(
        *_coerce_group_values(TOOL_GROUPS.values()),
        _RUNTIME_EXEC_TOOLS,
        _MESSAGING_TOOLS,
        _AUTOMATION_TOOLS,
        _WEB_TOOLS,
    )
)


@dataclass(frozen=True)
class SecurityFinding:
    check_id: str
    severity: str
    summary: str
    details: str
    recommendation: str
    fixable: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "check_id": self.check_id,
            "severity": self.severity,
            "summary": self.summary,
            "details": self.details,
            "recommendation": self.recommendation,
            "fixable": self.fixable,
        }


def _is_private_dir_mode(path: Path) -> bool:
    try:
        mode = path.stat().st_mode & 0o777
    except OSError:
        return False
    return mode == 0o700


def _is_private_file_mode(path: Path) -> bool:
    try:
        mode = path.stat().st_mode & 0o777
    except OSError:
        return False
    return mode == 0o600


def _mode_octal(path: Path) -> str | None:
    try:
        return oct(path.stat().st_mode & 0o777)
    except OSError:
        return None


def _chmod_if_exists(path: Path, mode: int) -> bool:
    if not path.exists():
        return False
    try:
        path.chmod(mode)
        return True
    except OSError:
        return False


def _enabled_external_channels(agent_cfg: Any) -> list[tuple[str, Any]]:
    tools = getattr(agent_cfg, "tools", None)
    if tools is None:
        return []
    channels: list[tuple[str, Any]] = []
    for name in ("email", "whatsapp", "zulip"):
        cfg = getattr(tools, name, None)
        if cfg is not None and bool(getattr(cfg, "enabled", False)):
            channels.append((name, cfg))
    return channels


def _audit_secret_posture(
    posture: Dict[str, Any], findings: List[SecurityFinding]
) -> None:
    """Append findings for plaintext config secrets and unresolved secret refs."""
    if posture["plaintext_paths"]:
        findings.append(
            SecurityFinding(
                check_id="plaintext-config-secrets",
                severity="high",
                summary="Plaintext agent secrets are still stored in config.json.",
                details=", ".join(posture["plaintext_paths"]),
                recommendation=(
                    "Run `annolid-run agent-secrets-migrate --apply` or attach "
                    "explicit secret refs with `agent-secrets-set`."
                ),
            )
        )
    if posture.get("shadowed_plaintext_paths"):
        findings.append(
            SecurityFinding(
                check_id="shadowed-plaintext-config-secrets",
                severity="high",
                summary=(
                    "Plaintext secrets remain in config.json alongside secret refs."
                ),
                details=", ".join(posture["shadowed_plaintext_paths"]),
                recommendation=(
                    "Remove residual plaintext secret values from config.json and "
                    "rely solely on explicit secret refs."
                ),
            )
        )
    if posture["unresolved_ref_paths"]:
        findings.append(
            SecurityFinding(
                check_id="unresolved-secret-refs",
                severity="high",
                summary="Some configured secret refs cannot be resolved.",
                details=", ".join(posture["unresolved_ref_paths"]),
                recommendation=(
                    "Set the required environment variables or populate the local "
                    "secret store before enabling the affected integrations."
                ),
            )
        )


def _audit_private_filesystem_permissions(
    *,
    config_path: Path,
    secret_store_path: Path,
    sessions_dir: Path,
    raw_payload: Any,
    fix: bool,
    findings: List[SecurityFinding],
    fixes_applied: list[str],
) -> None:
    """Check and optionally tighten permissions on config, session, and OAuth files."""
    config_dir = config_path.parent
    if not _is_private_dir_mode(config_dir):
        observed_mode = _mode_octal(config_dir)
        if fix and _chmod_if_exists(config_dir, 0o700):
            fixes_applied.append(f"chmod 700 {config_dir}")
        findings.append(
            SecurityFinding(
                check_id="config-dir-permissions",
                severity="medium",
                summary="Agent config directory is not private.",
                details=f"{config_dir} mode={observed_mode}",
                recommendation="Restrict the directory to mode 700.",
                fixable=True,
            )
        )
    if config_path.exists() and not _is_private_file_mode(config_path):
        observed_mode = _mode_octal(config_path)
        if fix and _chmod_if_exists(config_path, 0o600):
            fixes_applied.append(f"chmod 600 {config_path}")
        findings.append(
            SecurityFinding(
                check_id="config-file-permissions",
                severity="medium",
                summary="Agent config file is not private.",
                details=f"{config_path} mode={observed_mode}",
                recommendation="Restrict the file to mode 600.",
                fixable=True,
            )
        )
    if secret_store_path.exists() and not _is_private_file_mode(secret_store_path):
        observed_mode = _mode_octal(secret_store_path)
        if fix and _chmod_if_exists(secret_store_path, 0o600):
            fixes_applied.append(f"chmod 600 {secret_store_path}")
        findings.append(
            SecurityFinding(
                check_id="secret-store-permissions",
                severity="medium",
                summary="Local secret store is not private.",
                details=f"{secret_store_path} mode={observed_mode}",
                recommendation="Restrict the file to mode 600.",
                fixable=True,
            )
        )
    if sessions_dir.exists() and not _is_private_dir_mode(sessions_dir):
        observed_mode = _mode_octal(sessions_dir)
        if fix and _chmod_if_exists(sessions_dir, 0o700):
            fixes_applied.append(f"chmod 700 {sessions_dir}")
        findings.append(
            SecurityFinding(
                check_id="sessions-dir-permissions",
                severity="medium",
                summary="Agent sessions directory is not private.",
                details=f"{sessions_dir} mode={observed_mode}",
                recommendation="Restrict the directory to mode 700.",
                fixable=True,
            )
        )

    private_state_candidates: list[tuple[str, str, Path]] = []
    state_root = config_dir.parent if config_dir.name == "agent" else config_dir
    for check_id, label, candidate in (
        (
            "external-agent-sessions-permissions",
            "External agent session mapping file",
            state_root / "external_agent_sessions.json",
        ),
        (
            "codex-cli-sessions-permissions",
            "Codex CLI session mapping file",
            state_root / "codex_cli_sessions.json",
        ),
    ):
        private_state_candidates.append((check_id, label, candidate))

    raw_tools = raw_payload.get("tools") if isinstance(raw_payload, dict) else None
    raw_tools_dict = raw_tools if isinstance(raw_tools, dict) else {}
    oauth_paths_seen: set[Path] = set()
    for section_key in ("google_auth", "googleAuth", "calendar"):
        section = raw_tools_dict.get(section_key)
        if not isinstance(section, dict):
            continue
        for field_key in (
            "credentials_file",
            "credentialsFile",
            "token_file",
            "tokenFile",
        ):
            raw_file = str(section.get(field_key) or "").strip()
            if not raw_file:
                continue
            resolved_oauth = Path(raw_file).expanduser()
            if resolved_oauth in oauth_paths_seen:
                continue
            oauth_paths_seen.add(resolved_oauth)
            private_state_candidates.append(
                (
                    "google-oauth-file-permissions",
                    "Google OAuth credentials/token file",
                    resolved_oauth,
                )
            )
    for default_oauth_name in (
        "google_oauth_credentials.json",
        "google_oauth_token.json",
    ):
        oauth_candidates = [config_dir / default_oauth_name]
        if config_dir.name != "agent":
            oauth_candidates.append(config_dir / "agent" / default_oauth_name)
        for default_oauth_path in oauth_candidates:
            if default_oauth_path not in oauth_paths_seen:
                oauth_paths_seen.add(default_oauth_path)
                private_state_candidates.append(
                    (
                        "google-oauth-file-permissions",
                        "Google OAuth credentials/token file",
                        default_oauth_path,
                    )
                )

    for check_id, label, file_path in private_state_candidates:
        if (
            file_path.exists()
            and file_path.is_file()
            and not _is_private_file_mode(file_path)
        ):
            observed_mode = _mode_octal(file_path)
            if fix and _chmod_if_exists(file_path, 0o600):
                fixes_applied.append(f"chmod 600 {file_path}")
            findings.append(
                SecurityFinding(
                    check_id=check_id,
                    severity="medium",
                    summary=f"{label} is not private.",
                    details=f"{file_path} mode={observed_mode}",
                    recommendation="Restrict the file to mode 600.",
                    fixable=True,
                )
            )


def _audit_channel_security(
    agent_cfg: Any,
    *,
    enabled_channels: list[tuple[str, Any]],
    dm_scope: str,
    findings: List[SecurityFinding],
) -> None:
    """Audit messaging channel isolation, allowlists, bridge auth, and transport security."""
    if enabled_channels and dm_scope == "main":
        findings.append(
            SecurityFinding(
                check_id="dm-scope-main",
                severity="high",
                summary="Direct-message session scope is set to `main`.",
                details=(
                    "Enabled channels: "
                    + ", ".join(name for name, _ in enabled_channels)
                ),
                recommendation=(
                    "Use `per-peer`, `per-channel-peer`, or preferably "
                    "`per-account-channel-peer` for shared messaging channels."
                ),
            )
        )
    for name, cfg in enabled_channels:
        allow_from = list(getattr(cfg, "allow_from", []) or [])
        if not allow_from:
            findings.append(
                SecurityFinding(
                    check_id=f"channel-allowlist-{name}",
                    severity="medium",
                    summary=f"{name} channel accepts messages from any sender.",
                    details=f"{name}.allow_from is empty.",
                    recommendation=(
                        "Set `allow_from` to trusted senders or channels before "
                        "enabling the integration in production."
                    ),
                )
            )

    whatsapp_cfg = getattr(agent_cfg.tools, "whatsapp", None)
    whatsapp_bridge_mode = (
        str(getattr(whatsapp_cfg, "bridge_mode", "") or "").strip().lower()
    )
    whatsapp_bridge_url = str(getattr(whatsapp_cfg, "bridge_url", "") or "").strip()
    if (
        whatsapp_cfg is not None
        and bool(getattr(whatsapp_cfg, "enabled", False))
        and whatsapp_bridge_mode == "python"
        and not is_loopback_host(
            str(getattr(whatsapp_cfg, "bridge_host", "127.0.0.1") or "127.0.0.1")
        )
        and not str(getattr(whatsapp_cfg, "bridge_token", "") or "").strip()
    ):
        findings.append(
            SecurityFinding(
                check_id="unauthenticated-whatsapp-bridge",
                severity="high",
                summary="Embedded WhatsApp Python bridge binds a non-loopback host without an auth token.",
                details=(
                    f"tools.whatsapp.bridge_host={getattr(whatsapp_cfg, 'bridge_host', '')!r}, "
                    "tools.whatsapp.bridge_token is empty."
                ),
                recommendation=(
                    "Bind tools.whatsapp.bridge_host to 127.0.0.1 or configure a "
                    "strong tools.whatsapp.bridge_token via secret refs."
                ),
            )
        )
    if (
        whatsapp_cfg is not None
        and bool(getattr(whatsapp_cfg, "enabled", False))
        and bool(getattr(whatsapp_cfg, "webhook_enabled", False))
        and whatsapp_bridge_mode != "python"
        and not whatsapp_bridge_url
        and not str(getattr(whatsapp_cfg, "app_secret", "") or "").strip()
    ):
        findings.append(
            SecurityFinding(
                check_id="unsigned-whatsapp-webhook",
                severity="high",
                summary="WhatsApp webhook POST authentication is not configured.",
                details="tools.whatsapp.app_secret is empty.",
                recommendation=(
                    "Store the Meta app secret through a secret ref before exposing "
                    "or tunneling the webhook listener."
                ),
            )
        )

    zulip_cfg = getattr(agent_cfg.tools, "zulip", None)
    zulip_server_url = str(getattr(zulip_cfg, "server_url", "") or "").strip()
    if (
        zulip_cfg is not None
        and bool(getattr(zulip_cfg, "enabled", False))
        and zulip_server_url.lower().startswith("http://")
    ):
        from urllib.parse import urlparse

        zulip_host = str(urlparse(zulip_server_url).hostname or "").strip().lower()
        if zulip_host and not is_loopback_host(zulip_host):
            findings.append(
                SecurityFinding(
                    check_id="zulip-plaintext-http",
                    severity="medium",
                    summary="Zulip channel is configured with plaintext HTTP on a non-loopback host.",
                    details=f"tools.zulip.server_url={zulip_server_url}",
                    recommendation=(
                        "Use https:// for Zulip server URLs so Basic Auth API keys "
                        "are encrypted in transit."
                    ),
                )
            )


def _audit_docker_sandbox_hardening(
    exec_cfg: Any, findings: List[SecurityFinding]
) -> None:
    """Audit Docker sandbox image pinning, fail-closed host fallback, and container limits."""
    if not is_digest_pinned_container_image(getattr(exec_cfg, "container_image", "")):
        findings.append(
            SecurityFinding(
                check_id="sandbox-image-unpinned",
                severity="high",
                summary="The runtime sandbox image is not digest-pinned.",
                details=str(getattr(exec_cfg, "container_image", "") or ""),
                recommendation=(
                    "Use a reviewed image reference ending in an immutable "
                    "@sha256:<64-hex-digest> value."
                ),
            )
        )
    if bool(getattr(exec_cfg, "allow_host_fallback", False)):
        findings.append(
            SecurityFinding(
                check_id="sandbox-host-fallback-enabled",
                severity="high",
                summary="Sandboxed shell allows falling back to unsandboxed host execution.",
                details="tools.exec.allow_host_fallback = true",
                recommendation=(
                    "Set tools.exec.allow_host_fallback=false so shell execution "
                    "fails closed when Docker is unavailable."
                ),
            )
        )

    weakened_high: list[str] = []
    weakened_medium: list[str] = []
    if not bool(getattr(exec_cfg, "drop_all_caps", True)):
        weakened_high.append("drop_all_caps=false")
    if not bool(getattr(exec_cfg, "no_new_privileges", True)):
        weakened_high.append("no_new_privileges=false")
    if not bool(getattr(exec_cfg, "network_none", True)):
        weakened_medium.append("network_none=false")
    if not bool(getattr(exec_cfg, "host_mount_read_only", True)):
        weakened_medium.append("host_mount_read_only=false")
    if not bool(getattr(exec_cfg, "read_only_rootfs", True)):
        weakened_medium.append("read_only_rootfs=false")
    if not bool(getattr(exec_cfg, "ipc_none", True)):
        weakened_medium.append("ipc_none=false")
    if not bool(getattr(exec_cfg, "run_as_host_user", True)):
        weakened_medium.append("run_as_host_user=false")

    raw_pids = getattr(exec_cfg, "pids_limit", 256)
    try:
        if validate_docker_pids_limit(raw_pids) <= 0:
            weakened_medium.append("pids_limit=0 (unbounded)")
    except ValueError as exc:
        weakened_medium.append(f"pids_limit invalid ({exc})")

    raw_memory = getattr(exec_cfg, "memory_limit", "512m")
    try:
        if not validate_docker_memory_limit(raw_memory):
            weakened_medium.append("memory_limit unset")
    except ValueError as exc:
        weakened_medium.append(f"memory_limit invalid ({exc})")

    raw_cpus = getattr(exec_cfg, "cpus_limit", "1.0")
    try:
        if not validate_docker_cpus_limit(raw_cpus):
            weakened_medium.append("cpus_limit unset")
    except ValueError as exc:
        weakened_medium.append(f"cpus_limit invalid ({exc})")

    if bool(getattr(exec_cfg, "tmpfs_tmp", True)):
        raw_tmpfs = getattr(exec_cfg, "tmpfs_size", "128m")
        try:
            validate_docker_tmpfs_size(raw_tmpfs)
        except ValueError as exc:
            weakened_medium.append(f"tmpfs_size invalid ({exc})")

    if weakened_high or weakened_medium:
        findings.append(
            SecurityFinding(
                check_id="sandbox-hardening-weakened",
                severity="high" if weakened_high else "medium",
                summary="Docker sandbox hardening settings are weakened or invalid.",
                details=", ".join(weakened_high + weakened_medium),
                recommendation=(
                    "Keep container capabilities dropped, no-new-privileges enabled, "
                    "network/IPC isolated, rootfs and workspace mounts read-only, "
                    "and explicit CPU, memory, and PID limits configured."
                ),
            )
        )


def _audit_tool_policy_and_updates(
    agent_cfg: Any,
    *,
    allowed: set[str],
    findings: List[SecurityFinding],
) -> None:
    """Audit runtime tool guardrails, sandbox settings, skill signing, and auto-updates."""
    if not bool(agent_cfg.agents.defaults.strict_runtime_tool_guard):
        findings.append(
            SecurityFinding(
                check_id="strict-runtime-tool-guard-disabled",
                severity="high",
                summary="Strict runtime tool guard is disabled.",
                details="agents.defaults.strict_runtime_tool_guard = false",
                recommendation="Re-enable the runtime tool guard unless you have a narrow, reviewed exception.",
            )
        )

    allow_patterns = {
        str(item or "").strip() for item in list(agent_cfg.tools.allow or [])
    }
    requested_runtime = (
        str(agent_cfg.tools.profile or "").strip().lower() in {"full", "coding"}
        or "group:runtime" in allow_patterns
        or bool(_RUNTIME_EXEC_TOOLS.intersection(allow_patterns))
    )
    requested_messaging_or_automation = (
        str(agent_cfg.tools.profile or "").strip().lower() in {"coding", "messaging"}
        or "group:automation" in allow_patterns
        or "group:messaging" in allow_patterns
        or bool((_MESSAGING_TOOLS | _AUTOMATION_TOOLS).intersection(allow_patterns))
    )
    emitted_runtime_messaging_finding = False
    if (
        not bool(agent_cfg.agents.defaults.strict_runtime_tool_guard)
        and requested_runtime
        and requested_messaging_or_automation
    ):
        emitted_runtime_messaging_finding = True
        findings.append(
            SecurityFinding(
                check_id="runtime-with-messaging-or-automation",
                severity="high",
                summary="Configured policy requests runtime execution together with messaging or automation while guard rails are disabled.",
                details=(
                    f"profile={agent_cfg.tools.profile}; allow={sorted(allow_patterns)}"
                ),
                recommendation="Split runtime execution away from messaging/automation or re-enable strict_runtime_tool_guard.",
            )
        )

    if allowed & _RUNTIME_EXEC_TOOLS and not bool(
        agent_cfg.tools.restrict_to_workspace
    ):
        findings.append(
            SecurityFinding(
                check_id="runtime-workspace-unrestricted",
                severity="high",
                summary="Runtime shell tools are allowed outside the agent workspace.",
                details=", ".join(sorted(allowed & _RUNTIME_EXEC_TOOLS)),
                recommendation=(
                    "Set tools.restrict_to_workspace=true. This also disables "
                    "host-backed managed shell sessions."
                ),
            )
        )
    if allowed & _RUNTIME_EXEC_TOOLS:
        _audit_docker_sandbox_hardening(
            getattr(agent_cfg.tools, "exec", None), findings
        )

    if (
        not emitted_runtime_messaging_finding
        and allowed & _RUNTIME_EXEC_TOOLS
        and allowed & (_MESSAGING_TOOLS | _AUTOMATION_TOOLS)
    ):
        findings.append(
            SecurityFinding(
                check_id="runtime-with-messaging-or-automation",
                severity="high",
                summary="Tool policy allows process execution alongside messaging or automation primitives.",
                details=", ".join(
                    sorted(
                        allowed
                        & (_RUNTIME_EXEC_TOOLS | _MESSAGING_TOOLS | _AUTOMATION_TOOLS)
                    )
                ),
                recommendation="Split runtime execution away from messaging/automation profiles unless the workflow is explicitly reviewed.",
            )
        )
    elif allowed & _RUNTIME_EXEC_TOOLS and allowed & _WEB_TOOLS:
        findings.append(
            SecurityFinding(
                check_id="runtime-with-web-tools",
                severity="medium",
                summary="Tool policy allows process execution alongside web/browser tools.",
                details=", ".join(sorted(allowed & (_RUNTIME_EXEC_TOOLS | _WEB_TOOLS))),
                recommendation="Prefer a narrower tool profile or deny runtime execution for browsing-focused agents.",
            )
        )

    if "clawhub_install_skill" in allowed and not require_signed_skills():
        findings.append(
            SecurityFinding(
                check_id="unsigned-skill-install",
                severity="medium",
                summary="Skill installation is allowed without signed-skill enforcement.",
                details="clawhub_install_skill is enabled and ANNOLID_REQUIRE_SIGNED_SKILLS is not enforced.",
                recommendation="Set ANNOLID_REQUIRE_SIGNED_SKILLS=1 in production or remove skill-install capabilities.",
            )
        )

    if bool(agent_cfg.update.auto.enabled):
        if (
            not bool(agent_cfg.update.auto.require_signature)
            or not require_signed_updates()
        ):
            findings.append(
                SecurityFinding(
                    check_id="unsigned-auto-update",
                    severity="medium",
                    summary="Automatic agent updates are enabled without strict signature requirements.",
                    details=(
                        f"config.require_signature={bool(agent_cfg.update.auto.require_signature)} "
                        f"env.require_signed_updates={bool(require_signed_updates())}"
                    ),
                    recommendation="Enable signature enforcement in config and environment before using automatic updates in production.",
                )
            )


def _audit_mcp_servers(agent_cfg: Any, findings: List[SecurityFinding]) -> None:
    """Audit configured MCP server transports and basic configuration hygiene."""
    tools_cfg = getattr(agent_cfg, "tools", None)
    mcp_servers = getattr(tools_cfg, "mcp_servers", None)
    if not isinstance(mcp_servers, dict) or not mcp_servers:
        return

    from urllib.parse import urlparse

    for name, cfg in sorted(mcp_servers.items()):
        if not bool(getattr(cfg, "enabled", True)):
            continue
        command = str(getattr(cfg, "command", "") or "").strip()
        url = str(getattr(cfg, "url", "") or "").strip()
        if not command and not url:
            findings.append(
                SecurityFinding(
                    check_id=f"mcp-misconfigured-{name}",
                    severity="low",
                    summary=f"MCP server '{name}' has neither command nor url configured.",
                    details=f"tools.mcp_servers.{name} defines no transport.",
                    recommendation=(
                        "Configure either `command` or `url`, or set `enabled: false`."
                    ),
                )
            )
            continue
        if url:
            parsed = urlparse(url)
            scheme = str(parsed.scheme or "").strip().lower()
            host = str(parsed.hostname or "").strip().lower()
            if scheme not in {"http", "https"} or not host:
                findings.append(
                    SecurityFinding(
                        check_id=f"mcp-invalid-url-{name}",
                        severity="high",
                        summary=f"MCP server '{name}' uses an unsupported or invalid URL.",
                        details=f"tools.mcp_servers.{name}.url={url!r}",
                        recommendation="Use a valid https:// (or loopback http://) URL for remote MCP servers.",
                    )
                )
            elif scheme == "http" and not is_loopback_host(host):
                findings.append(
                    SecurityFinding(
                        check_id=f"mcp-plaintext-http-{name}",
                        severity="medium",
                        summary=f"MCP server '{name}' uses plaintext HTTP on a non-loopback host.",
                        details=f"tools.mcp_servers.{name}.url={url}",
                        recommendation="Use https:// for non-loopback MCP endpoints so tool calls and credentials stay encrypted in transit.",
                    )
                )


def _audit_provider_transports(agent_cfg: Any, findings: List[SecurityFinding]) -> None:
    """Flag non-loopback plaintext HTTP endpoints for configured LLM providers."""
    providers_cfg = getattr(agent_cfg, "providers", None)
    if providers_cfg is None:
        return
    from dataclasses import fields, is_dataclass
    from urllib.parse import urlparse

    if isinstance(providers_cfg, dict):
        items = sorted(providers_cfg.items(), key=lambda kv: str(kv[0]))
    elif is_dataclass(providers_cfg):
        items = sorted(
            (
                (f.name, getattr(providers_cfg, f.name, None))
                for f in fields(providers_cfg)
            ),
            key=lambda kv: kv[0],
        )
    elif hasattr(providers_cfg, "__dict__"):
        items = sorted(
            (
                (name, val)
                for name, val in vars(providers_cfg).items()
                if not str(name).startswith("_")
            ),
            key=lambda kv: kv[0],
        )
    else:
        return

    for name, p_cfg in items:
        api_base = str(getattr(p_cfg, "api_base", "") or "").strip()
        if not api_base or not api_base.lower().startswith("http://"):
            continue
        host = str(urlparse(api_base).hostname or "").strip().lower()
        if host and not is_loopback_host(host):
            findings.append(
                SecurityFinding(
                    check_id=f"provider-plaintext-http-{name}",
                    severity="medium",
                    summary=f"LLM provider '{name}' uses plaintext HTTP on a non-loopback host.",
                    details=f"providers.{name}.api_base={api_base}",
                    recommendation=(
                        "Use https:// for remote LLM API endpoints so API keys and "
                        "prompts stay encrypted in transit."
                    ),
                )
            )


def run_agent_security_audit(
    *,
    config_path: Path,
    fix: bool = False,
) -> Dict[str, Any]:
    config_path = Path(config_path).expanduser()
    agent_cfg = load_config(config_path)
    raw_payload = read_raw_agent_config(config_path)
    secrets_cfg = SecretsConfig.from_dict(raw_payload.get("secrets"))
    default_store_path = get_secret_store_path()
    local_candidate = config_path.parent / "agent_secrets.json"
    secret_store_path = (
        local_candidate if local_candidate.exists() else default_store_path
    )
    secret_store = load_secret_store(secret_store_path)
    sessions_dir = config_path.parent / "sessions"
    posture = inspect_secret_posture(
        raw_payload,
        secrets_cfg.refs,
        store=secret_store,
    )
    findings: List[SecurityFinding] = []
    fixes_applied: list[str] = []

    _audit_secret_posture(posture, findings)
    _audit_private_filesystem_permissions(
        config_path=config_path,
        secret_store_path=secret_store_path,
        sessions_dir=sessions_dir,
        raw_payload=raw_payload,
        fix=fix,
        findings=findings,
        fixes_applied=fixes_applied,
    )

    enabled_channels = _enabled_external_channels(agent_cfg)
    dm_scope = str(
        getattr(getattr(agent_cfg.agents.defaults, "session", None), "dm_scope", "main")
        or "main"
    ).strip()
    _audit_channel_security(
        agent_cfg,
        enabled_channels=enabled_channels,
        dm_scope=dm_scope,
        findings=findings,
    )

    resolved_policy = resolve_allowed_tools(
        all_tool_names=_AUDIT_TOOL_NAMES,
        tools_cfg=agent_cfg.tools,
        provider="audit",
        model="audit",
    )
    allowed = set(resolved_policy.allowed_tools)
    _audit_tool_policy_and_updates(agent_cfg, allowed=allowed, findings=findings)
    _audit_mcp_servers(agent_cfg, findings)
    _audit_provider_transports(agent_cfg, findings)

    severity_rank = {"high": 3, "medium": 2, "low": 1}
    findings_sorted = sorted(
        findings,
        key=lambda item: severity_rank.get(item.severity, 0),
        reverse=True,
    )
    status = "ok" if not findings_sorted else "warning"
    return {
        "status": status,
        "config_path": str(config_path),
        "secret_store_path": str(secret_store_path),
        "sessions_dir": str(sessions_dir),
        "dm_scope": dm_scope,
        "enabled_channels": [name for name, _cfg in enabled_channels],
        "resolved_tool_policy": {
            "profile": resolved_policy.profile,
            "source": resolved_policy.source,
            "allowed_tools": sorted(allowed),
        },
        "findings": [item.to_dict() for item in findings_sorted],
        "fixes_applied": fixes_applied,
    }
