from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .secrets import SecretsConfig
from annolid.core.agent.providers.registry import PROVIDERS
from annolid.core.agent.security_policy import DEFAULT_SANDBOX_CONTAINER_IMAGE


@dataclass
class SessionRoutingConfig:
    dm_scope: str = "main"
    main_session_key: str = "main"

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "SessionRoutingConfig":
        payload = data or {}
        dm_scope = str(payload.get("dm_scope", payload.get("dmScope", "main"))).strip()
        if not dm_scope:
            dm_scope = "main"
        main_key = str(
            payload.get(
                "main_session_key",
                payload.get("mainSessionKey", payload.get("main_key", "main")),
            )
        ).strip()
        if not main_key:
            main_key = "main"
        return cls(dm_scope=dm_scope, main_session_key=main_key)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dm_scope": self.dm_scope,
            "main_session_key": self.main_session_key,
        }


@dataclass
class EmailChannelConfig:
    enabled: bool = False
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    imap_host: str = "imap.gmail.com"
    imap_port: int = 993
    user: str = ""
    password: str = ""
    polling_interval: int = 300
    allow_from: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "EmailChannelConfig":
        payload = data or {}
        return cls(
            enabled=bool(payload.get("enabled", False)),
            smtp_host=str(
                payload.get("smtp_host") or payload.get("smtpHost", "smtp.gmail.com")
            ),
            smtp_port=int(payload.get("smtp_port") or payload.get("smtpPort", 587)),
            imap_host=str(
                payload.get("imap_host") or payload.get("imapHost", "imap.gmail.com")
            ),
            imap_port=int(payload.get("imap_port") or payload.get("imapPort", 993)),
            user=str(payload.get("user") or ""),
            password=str(payload.get("password") or ""),
            polling_interval=int(
                payload.get("polling_interval") or payload.get("pollingInterval", 300)
            ),
            allow_from=list(payload.get("allow_from") or payload.get("allowFrom", [])),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "smtp_host": self.smtp_host,
            "smtp_port": self.smtp_port,
            "imap_host": self.imap_host,
            "imap_port": self.imap_port,
            "user": self.user,
            "password": self.password,
            "polling_interval": self.polling_interval,
            "allow_from": list(self.allow_from),
        }


@dataclass
class WhatsAppChannelConfig:
    enabled: bool = False
    auto_start: bool = True
    bridge_mode: str = "python"
    bridge_url: str = ""
    bridge_host: str = "127.0.0.1"
    bridge_port: int = 3001
    bridge_token: str = ""
    bridge_session_dir: str = "~/.annolid/whatsapp-web-session"
    bridge_headless: bool = False
    access_token: str = ""
    phone_number_id: str = ""
    verify_token: str = ""
    app_secret: str = ""
    api_version: str = "v22.0"
    api_base: str = "https://graph.facebook.com"
    preview_url: bool = False
    webhook_enabled: bool = False
    webhook_host: str = "127.0.0.1"
    webhook_port: int = 0
    webhook_path: str = "/whatsapp/webhook"
    ingest_outgoing_messages: bool = False
    allow_from: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "WhatsAppChannelConfig":
        payload = data or {}
        return cls(
            enabled=bool(payload.get("enabled", False)),
            auto_start=bool(payload.get("auto_start", payload.get("autoStart", True))),
            bridge_mode=str(
                payload.get("bridge_mode") or payload.get("bridgeMode") or "python"
            ),
            bridge_url=str(payload.get("bridge_url") or payload.get("bridgeUrl") or ""),
            bridge_host=str(
                payload.get("bridge_host") or payload.get("bridgeHost") or "127.0.0.1"
            ),
            bridge_port=int(
                payload.get("bridge_port", payload.get("bridgePort", 3001)) or 3001
            ),
            bridge_token=str(
                payload.get("bridge_token") or payload.get("bridgeToken") or ""
            ),
            bridge_session_dir=str(
                payload.get("bridge_session_dir")
                or payload.get("bridgeSessionDir")
                or "~/.annolid/whatsapp-web-session"
            ),
            bridge_headless=bool(
                payload.get("bridge_headless", payload.get("bridgeHeadless", False))
            ),
            access_token=str(
                payload.get("access_token") or payload.get("accessToken") or ""
            ),
            phone_number_id=str(
                payload.get("phone_number_id") or payload.get("phoneNumberId") or ""
            ),
            verify_token=str(
                payload.get("verify_token") or payload.get("verifyToken") or ""
            ),
            app_secret=str(payload.get("app_secret") or payload.get("appSecret") or ""),
            api_version=str(
                payload.get("api_version") or payload.get("apiVersion") or "v22.0"
            ),
            api_base=str(
                payload.get("api_base")
                or payload.get("apiBase")
                or "https://graph.facebook.com"
            ),
            preview_url=bool(
                payload.get("preview_url", payload.get("previewUrl", False))
            ),
            webhook_enabled=bool(
                payload.get("webhook_enabled", payload.get("webhookEnabled", False))
            ),
            webhook_host=str(
                payload.get("webhook_host") or payload.get("webhookHost") or "127.0.0.1"
            ),
            webhook_port=int(
                payload.get("webhook_port", payload.get("webhookPort", 0)) or 0
            ),
            webhook_path=str(
                payload.get("webhook_path")
                or payload.get("webhookPath")
                or "/whatsapp/webhook"
            ),
            ingest_outgoing_messages=bool(
                payload.get(
                    "ingest_outgoing_messages",
                    payload.get("ingestOutgoingMessages", False),
                )
            ),
            allow_from=list(payload.get("allow_from") or payload.get("allowFrom", [])),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "auto_start": self.auto_start,
            "bridge_mode": self.bridge_mode,
            "bridge_url": self.bridge_url,
            "bridge_host": self.bridge_host,
            "bridge_port": self.bridge_port,
            "bridge_token": self.bridge_token,
            "bridge_session_dir": self.bridge_session_dir,
            "bridge_headless": self.bridge_headless,
            "access_token": self.access_token,
            "phone_number_id": self.phone_number_id,
            "verify_token": self.verify_token,
            "app_secret": self.app_secret,
            "api_version": self.api_version,
            "api_base": self.api_base,
            "preview_url": self.preview_url,
            "webhook_enabled": self.webhook_enabled,
            "webhook_host": self.webhook_host,
            "webhook_port": self.webhook_port,
            "webhook_path": self.webhook_path,
            "ingest_outgoing_messages": self.ingest_outgoing_messages,
            "allow_from": list(self.allow_from),
        }


@dataclass
class ZulipChannelConfig:
    enabled: bool = False
    server_url: str = ""
    user: str = ""
    api_key: str = ""
    stream: str = ""
    topic: str = ""
    polling_interval: int = 30
    allow_from: list[str] = field(default_factory=list)
    cursor_state_path: str = ""
    max_processed_ids: int = 4096
    log_skip_reasons: bool = False
    bot_name: str = ""
    unread_backfill_enabled: bool = True
    unread_backfill_on_empty_only: bool = True
    unread_backfill_limit: int = 50
    unread_backfill_cooldown_s: int = 300
    allow_private_network: bool = False

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ZulipChannelConfig":
        payload = data or {}
        return cls(
            enabled=bool(payload.get("enabled", False)),
            server_url=str(payload.get("server_url") or payload.get("serverUrl") or ""),
            user=str(payload.get("user") or ""),
            api_key=str(payload.get("api_key") or payload.get("apiKey") or ""),
            stream=str(payload.get("stream") or ""),
            topic=str(payload.get("topic") or ""),
            polling_interval=max(
                5,
                int(
                    payload.get("polling_interval")
                    or payload.get("pollingInterval")
                    or 30
                ),
            ),
            allow_from=list(payload.get("allow_from") or payload.get("allowFrom", [])),
            cursor_state_path=str(
                payload.get("cursor_state_path") or payload.get("cursorStatePath") or ""
            ),
            max_processed_ids=max(
                256,
                int(
                    payload.get("max_processed_ids")
                    or payload.get("maxProcessedIds")
                    or 4096
                ),
            ),
            log_skip_reasons=bool(
                payload.get("log_skip_reasons")
                if "log_skip_reasons" in payload
                else payload.get("logSkipReasons", False)
            ),
            bot_name=str(payload.get("bot_name") or payload.get("botName") or ""),
            unread_backfill_enabled=bool(
                payload.get("unread_backfill_enabled")
                if "unread_backfill_enabled" in payload
                else payload.get("unreadBackfillEnabled", True)
            ),
            unread_backfill_on_empty_only=bool(
                payload.get("unread_backfill_on_empty_only")
                if "unread_backfill_on_empty_only" in payload
                else payload.get("unreadBackfillOnEmptyOnly", True)
            ),
            unread_backfill_limit=max(
                1,
                min(
                    200,
                    int(
                        payload.get("unread_backfill_limit")
                        or payload.get("unreadBackfillLimit")
                        or 50
                    ),
                ),
            ),
            unread_backfill_cooldown_s=max(
                0,
                int(
                    payload.get("unread_backfill_cooldown_s")
                    or payload.get("unreadBackfillCooldownS")
                    or 300
                ),
            ),
            allow_private_network=bool(
                payload.get("allow_private_network")
                if "allow_private_network" in payload
                else payload.get("allowPrivateNetwork", False)
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "server_url": self.server_url,
            "user": self.user,
            "api_key": self.api_key,
            "stream": self.stream,
            "topic": self.topic,
            "polling_interval": self.polling_interval,
            "allow_from": list(self.allow_from),
            "cursor_state_path": self.cursor_state_path,
            "max_processed_ids": self.max_processed_ids,
            "log_skip_reasons": self.log_skip_reasons,
            "bot_name": self.bot_name,
            "unread_backfill_enabled": self.unread_backfill_enabled,
            "unread_backfill_on_empty_only": self.unread_backfill_on_empty_only,
            "unread_backfill_limit": self.unread_backfill_limit,
            "unread_backfill_cooldown_s": self.unread_backfill_cooldown_s,
            "allow_private_network": self.allow_private_network,
        }


@dataclass
class CalendarToolConfig:
    enabled: bool = False
    provider: str = "google"
    credentials_file: str = "~/.annolid/agent/google_oauth_credentials.json"
    token_file: str = "~/.annolid/agent/google_oauth_token.json"
    allow_interactive_auth: bool = False
    calendar_id: str = "primary"
    timezone: str = ""
    default_event_duration_minutes: int = 30

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "CalendarToolConfig":
        payload = data or {}
        return cls(
            enabled=bool(payload.get("enabled", False)),
            provider=str(payload.get("provider", "google") or "google"),
            credentials_file=str(
                payload.get("credentials_file")
                or payload.get("credentialsFile")
                or "~/.annolid/agent/google_oauth_credentials.json"
            ),
            token_file=str(
                payload.get("token_file")
                or payload.get("tokenFile")
                or "~/.annolid/agent/google_oauth_token.json"
            ),
            allow_interactive_auth=bool(
                payload.get(
                    "allow_interactive_auth",
                    payload.get("allowInteractiveAuth", False),
                )
            ),
            calendar_id=str(
                payload.get("calendar_id") or payload.get("calendarId") or "primary"
            ),
            timezone=str(payload.get("timezone", "") or ""),
            default_event_duration_minutes=int(
                payload.get(
                    "default_event_duration_minutes",
                    payload.get("defaultEventDurationMinutes", 30),
                )
                or 30
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "provider": self.provider,
            "credentials_file": self.credentials_file,
            "token_file": self.token_file,
            "allow_interactive_auth": self.allow_interactive_auth,
            "calendar_id": self.calendar_id,
            "timezone": self.timezone,
            "default_event_duration_minutes": self.default_event_duration_minutes,
        }


@dataclass
class BoxToolConfig:
    enabled: bool = False
    access_token: str = ""
    client_id: str = ""
    client_secret: str = ""
    refresh_token: str = ""
    authorize_base_url: str = "https://account.box.com"
    redirect_uri: str = ""
    token_url: str = "https://api.box.com/oauth2/token"
    api_base: str = "https://api.box.com/2.0"
    upload_api_base: str = "https://upload.box.com/api/2.0"
    enterprise_id: str = ""
    auto_refresh: bool = True

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "BoxToolConfig":
        payload = data or {}
        return cls(
            enabled=bool(payload.get("enabled", False)),
            access_token=str(
                payload.get("access_token") or payload.get("accessToken") or ""
            ),
            client_id=str(payload.get("client_id") or payload.get("clientId") or ""),
            client_secret=str(
                payload.get("client_secret") or payload.get("clientSecret") or ""
            ),
            refresh_token=str(
                payload.get("refresh_token") or payload.get("refreshToken") or ""
            ),
            authorize_base_url=str(
                payload.get("authorize_base_url")
                or payload.get("authorizeBaseUrl")
                or "https://account.box.com"
            ),
            redirect_uri=str(
                payload.get("redirect_uri") or payload.get("redirectUri") or ""
            ),
            token_url=str(
                payload.get("token_url")
                or payload.get("tokenUrl")
                or "https://api.box.com/oauth2/token"
            ),
            api_base=str(
                payload.get("api_base")
                or payload.get("apiBase")
                or "https://api.box.com/2.0"
            ),
            upload_api_base=str(
                payload.get("upload_api_base")
                or payload.get("uploadApiBase")
                or "https://upload.box.com/api/2.0"
            ),
            enterprise_id=str(
                payload.get("enterprise_id") or payload.get("enterpriseId") or ""
            ),
            auto_refresh=bool(
                payload.get("auto_refresh", payload.get("autoRefresh", True))
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "access_token": self.access_token,
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "refresh_token": self.refresh_token,
            "authorize_base_url": self.authorize_base_url,
            "redirect_uri": self.redirect_uri,
            "token_url": self.token_url,
            "api_base": self.api_base,
            "upload_api_base": self.upload_api_base,
            "enterprise_id": self.enterprise_id,
            "auto_refresh": self.auto_refresh,
        }


@dataclass
class ProviderConfig:
    api_key: str = ""
    api_base: str = ""
    extra_headers: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ProviderConfig":
        payload = data or {}
        headers = payload.get("extra_headers") or payload.get("extraHeaders") or {}
        if not isinstance(headers, dict):
            headers = {}
        return cls(
            api_key=str(payload.get("api_key") or payload.get("apiKey") or ""),
            api_base=str(payload.get("api_base") or payload.get("apiBase") or ""),
            extra_headers={str(k): str(v) for k, v in headers.items()},
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "api_key": self.api_key,
            "api_base": self.api_base,
            "extra_headers": dict(self.extra_headers),
        }


@dataclass
class DreamConfig:
    enabled: bool = False
    interval_hours: int = 6
    max_batch_entries: int = 50
    initialize_cursor_to_end: bool = True

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "DreamConfig":
        payload = data or {}
        return cls(
            enabled=bool(payload.get("enabled", False)),
            interval_hours=max(
                1,
                int(
                    payload.get(
                        "interval_hours",
                        payload.get("intervalHours", payload.get("intervalH", 6)),
                    )
                ),
            ),
            max_batch_entries=max(
                1,
                int(
                    payload.get(
                        "max_batch_entries",
                        payload.get("maxBatchEntries", payload.get("maxBatchSize", 50)),
                    )
                ),
            ),
            initialize_cursor_to_end=bool(
                payload.get(
                    "initialize_cursor_to_end",
                    payload.get("initializeCursorToEnd", True),
                )
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "interval_hours": self.interval_hours,
            "max_batch_entries": self.max_batch_entries,
            "initialize_cursor_to_end": self.initialize_cursor_to_end,
        }


@dataclass
class AgentDefaults:
    workspace: str = "~/.annolid/workspace"
    model: str = "qwen3-vl"
    max_tokens: int = 8192
    temperature: float = 0.7
    max_tool_iterations: int = 12
    memory_window: int = 50
    session: SessionRoutingConfig = field(default_factory=SessionRoutingConfig)
    max_parallel_sessions: int = 1
    max_pending_messages: int = 2048
    collapse_superseded_pending: bool = True
    transient_retry_attempts: int = 2
    transient_retry_initial_backoff_s: float = 0.5
    transient_retry_max_backoff_s: float = 4.0
    strict_runtime_tool_guard: bool = True
    dream: DreamConfig = field(default_factory=DreamConfig)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "AgentDefaults":
        payload = data or {}
        session_payload = payload.get("session")
        if not isinstance(session_payload, dict):
            session_payload = {
                "dm_scope": payload.get(
                    "session_dm_scope",
                    payload.get("sessionDmScope"),
                ),
                "main_session_key": payload.get(
                    "main_session_key",
                    payload.get("mainSessionKey", payload.get("session_main_key")),
                ),
            }
        return cls(
            workspace=str(payload.get("workspace") or "~/.annolid/workspace"),
            model=str(payload.get("model") or "qwen3-vl"),
            max_tokens=int(payload.get("max_tokens", payload.get("maxTokens", 8192))),
            temperature=float(payload.get("temperature", 0.7)),
            max_tool_iterations=int(
                payload.get(
                    "max_tool_iterations",
                    payload.get("maxToolIterations", payload.get("max_iterations", 12)),
                )
            ),
            memory_window=int(
                payload.get(
                    "memory_window",
                    payload.get("memoryWindow", 50),
                )
            ),
            session=SessionRoutingConfig.from_dict(session_payload),
            max_parallel_sessions=max(
                1,
                int(
                    payload.get(
                        "max_parallel_sessions",
                        payload.get("maxParallelSessions", 1),
                    )
                ),
            ),
            max_pending_messages=max(
                1,
                int(
                    payload.get(
                        "max_pending_messages",
                        payload.get("maxPendingMessages", 2048),
                    )
                ),
            ),
            collapse_superseded_pending=bool(
                payload.get(
                    "collapse_superseded_pending",
                    payload.get("collapseSupersededPending", True),
                )
            ),
            transient_retry_attempts=max(
                0,
                int(
                    payload.get(
                        "transient_retry_attempts",
                        payload.get("transientRetryAttempts", 2),
                    )
                ),
            ),
            transient_retry_initial_backoff_s=max(
                0.0,
                float(
                    payload.get(
                        "transient_retry_initial_backoff_s",
                        payload.get("transientRetryInitialBackoffS", 0.5),
                    )
                ),
            ),
            transient_retry_max_backoff_s=max(
                0.0,
                float(
                    payload.get(
                        "transient_retry_max_backoff_s",
                        payload.get("transientRetryMaxBackoffS", 4.0),
                    )
                ),
            ),
            strict_runtime_tool_guard=bool(
                payload.get(
                    "strict_runtime_tool_guard",
                    payload.get("strictRuntimeToolGuard", True),
                )
            ),
            dream=DreamConfig.from_dict(payload.get("dream")),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "workspace": self.workspace,
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "max_tool_iterations": self.max_tool_iterations,
            "memory_window": self.memory_window,
            "session": self.session.to_dict(),
            "max_parallel_sessions": self.max_parallel_sessions,
            "max_pending_messages": self.max_pending_messages,
            "collapse_superseded_pending": self.collapse_superseded_pending,
            "transient_retry_attempts": self.transient_retry_attempts,
            "transient_retry_initial_backoff_s": self.transient_retry_initial_backoff_s,
            "transient_retry_max_backoff_s": self.transient_retry_max_backoff_s,
            "strict_runtime_tool_guard": self.strict_runtime_tool_guard,
            "dream": self.dream.to_dict(),
        }


@dataclass
class AgentsConfig:
    defaults: AgentDefaults = field(default_factory=AgentDefaults)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "AgentsConfig":
        payload = data or {}
        return cls(defaults=AgentDefaults.from_dict(payload.get("defaults")))

    def to_dict(self) -> Dict[str, Any]:
        return {"defaults": self.defaults.to_dict()}


@dataclass
class ExecToolConfig:
    timeout: int = 60
    container_image: str = DEFAULT_SANDBOX_CONTAINER_IMAGE
    network_none: bool = True
    drop_all_caps: bool = True
    no_new_privileges: bool = True
    run_as_host_user: bool = True
    pids_limit: int = 256
    tmpfs_tmp: bool = True
    tmpfs_size: str = "128m"
    host_mount_read_only: bool = True
    read_only_rootfs: bool = True
    memory_limit: str = "512m"
    cpus_limit: str = "1.0"
    ipc_none: bool = True
    allow_host_fallback: bool = False

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ExecToolConfig":
        payload = data or {}

        def _get_bool(*keys: str, default: bool) -> bool:
            for key in keys:
                if key in payload and payload[key] is not None:
                    return bool(payload[key])
            return default

        def _get_str(*keys: str, default: str) -> str:
            for key in keys:
                if key in payload and payload[key] is not None:
                    return str(payload[key]).strip()
            return default

        raw_timeout = payload.get("timeout", 60)
        try:
            timeout = max(1, int(raw_timeout))
        except (TypeError, ValueError):
            timeout = 60

        raw_pids = payload.get(
            "pids_limit",
            payload.get(
                "pidsLimit",
                payload.get(
                    "docker_pids_limit",
                    payload.get("dockerPidsLimit", 256),
                ),
            ),
        )
        try:
            pids_limit = 256 if isinstance(raw_pids, bool) else max(0, int(raw_pids))
        except (TypeError, ValueError):
            pids_limit = 256

        image = (
            _get_str("container_image", "containerImage", default="")
            or DEFAULT_SANDBOX_CONTAINER_IMAGE
        )
        tmpfs_size = (
            _get_str(
                "tmpfs_size",
                "tmpfsSize",
                "docker_tmpfs_size",
                "dockerTmpfsSize",
                default="128m",
            )
            or "128m"
        )

        return cls(
            timeout=timeout,
            container_image=image,
            network_none=_get_bool(
                "network_none",
                "networkNone",
                "docker_network_none",
                "dockerNetworkNone",
                default=True,
            ),
            drop_all_caps=_get_bool(
                "drop_all_caps",
                "dropAllCaps",
                "docker_drop_all_caps",
                "dockerDropAllCaps",
                default=True,
            ),
            no_new_privileges=_get_bool(
                "no_new_privileges",
                "noNewPrivileges",
                "docker_no_new_privileges",
                "dockerNoNewPrivileges",
                default=True,
            ),
            run_as_host_user=_get_bool(
                "run_as_host_user",
                "runAsHostUser",
                "docker_run_as_host_user",
                "dockerRunAsHostUser",
                default=True,
            ),
            pids_limit=pids_limit,
            tmpfs_tmp=_get_bool(
                "tmpfs_tmp",
                "tmpfsTmp",
                "docker_tmpfs_tmp",
                "dockerTmpfsTmp",
                default=True,
            ),
            tmpfs_size=tmpfs_size,
            host_mount_read_only=_get_bool(
                "host_mount_read_only",
                "hostMountReadOnly",
                "docker_host_mount_read_only",
                "dockerHostMountReadOnly",
                default=True,
            ),
            read_only_rootfs=_get_bool(
                "read_only_rootfs",
                "readOnlyRootfs",
                "docker_read_only_rootfs",
                "dockerReadOnlyRootfs",
                default=True,
            ),
            memory_limit=_get_str(
                "memory_limit",
                "memoryLimit",
                "docker_memory_limit",
                "dockerMemoryLimit",
                default="512m",
            ),
            cpus_limit=_get_str(
                "cpus_limit",
                "cpusLimit",
                "docker_cpus_limit",
                "dockerCpusLimit",
                default="1.0",
            ),
            ipc_none=_get_bool(
                "ipc_none",
                "ipcNone",
                "docker_ipc_none",
                "dockerIpcNone",
                default=True,
            ),
            allow_host_fallback=_get_bool(
                "allow_host_fallback",
                "allowHostFallback",
                default=False,
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timeout": self.timeout,
            "container_image": self.container_image,
            "network_none": self.network_none,
            "drop_all_caps": self.drop_all_caps,
            "no_new_privileges": self.no_new_privileges,
            "run_as_host_user": self.run_as_host_user,
            "pids_limit": self.pids_limit,
            "tmpfs_tmp": self.tmpfs_tmp,
            "tmpfs_size": self.tmpfs_size,
            "host_mount_read_only": self.host_mount_read_only,
            "read_only_rootfs": self.read_only_rootfs,
            "memory_limit": self.memory_limit,
            "cpus_limit": self.cpus_limit,
            "ipc_none": self.ipc_none,
            "allow_host_fallback": self.allow_host_fallback,
        }


@dataclass
class MCPServerConfig:
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    url: str = ""
    enabled: bool = True
    allow_tools: list[str] = field(default_factory=list)
    deny_tools: list[str] = field(default_factory=list)
    max_tools: int = 0
    read_only: bool = False
    connect_timeout_seconds: float = 0.0
    call_timeout_seconds: float = 0.0

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "MCPServerConfig":
        payload = data or {}

        def _parse_str_list(*keys: str) -> list[str]:
            for key in keys:
                raw = payload.get(key)
                if isinstance(raw, (list, tuple)):
                    return [str(item).strip() for item in raw if str(item).strip()]
            return []

        raw_max_tools = payload.get("max_tools", payload.get("maxTools", 0))
        try:
            max_tools = (
                0 if isinstance(raw_max_tools, bool) else max(0, int(raw_max_tools))
            )
        except (TypeError, ValueError):
            max_tools = 0

        raw_connect_timeout = payload.get(
            "connect_timeout_seconds", payload.get("connectTimeoutSeconds", 0.0)
        )
        try:
            connect_timeout_seconds = (
                0.0
                if isinstance(raw_connect_timeout, bool)
                else max(0.0, float(raw_connect_timeout))
            )
        except (TypeError, ValueError):
            connect_timeout_seconds = 0.0

        raw_call_timeout = payload.get(
            "call_timeout_seconds", payload.get("callTimeoutSeconds", 0.0)
        )
        try:
            call_timeout_seconds = (
                0.0
                if isinstance(raw_call_timeout, bool)
                else max(0.0, float(raw_call_timeout))
            )
        except (TypeError, ValueError):
            call_timeout_seconds = 0.0

        return cls(
            command=str(payload.get("command", "")),
            args=list(payload.get("args", [])),
            env=dict(payload.get("env", {})),
            url=str(payload.get("url", "")),
            enabled=bool(payload.get("enabled", True)),
            allow_tools=_parse_str_list("allow_tools", "allowTools"),
            deny_tools=_parse_str_list("deny_tools", "denyTools"),
            max_tools=max_tools,
            read_only=bool(payload.get("read_only", payload.get("readOnly", False))),
            connect_timeout_seconds=connect_timeout_seconds,
            call_timeout_seconds=call_timeout_seconds,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "command": self.command,
            "args": list(self.args),
            "env": dict(self.env),
            "url": self.url,
            "enabled": bool(self.enabled),
            "allow_tools": list(self.allow_tools),
            "deny_tools": list(self.deny_tools),
            "max_tools": int(self.max_tools),
            "read_only": bool(self.read_only),
            "connect_timeout_seconds": float(self.connect_timeout_seconds),
            "call_timeout_seconds": float(self.call_timeout_seconds),
        }


@dataclass
class ToolPolicyConfig:
    profile: str = ""
    allow: list[str] = field(default_factory=list)
    deny: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ToolPolicyConfig":
        payload = data or {}
        allow_raw = payload.get("allow", [])
        deny_raw = payload.get("deny", [])
        allow = (
            [str(item).strip() for item in allow_raw if str(item).strip()]
            if isinstance(allow_raw, (list, tuple))
            else []
        )
        deny = (
            [str(item).strip() for item in deny_raw if str(item).strip()]
            if isinstance(deny_raw, (list, tuple))
            else []
        )
        return cls(
            profile=str(payload.get("profile") or "").strip().lower(),
            allow=allow,
            deny=deny,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile": self.profile,
            "allow": list(self.allow),
            "deny": list(self.deny),
        }


@dataclass
class GoogleAuthConfig:
    credentials_file: str = "~/.annolid/agent/google_oauth_credentials.json"
    token_file: str = "~/.annolid/agent/google_oauth_token.json"
    allow_interactive_auth: bool = False

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "GoogleAuthConfig":
        payload = data or {}
        return cls(
            credentials_file=str(
                payload.get("credentials_file")
                or payload.get("credentialsFile")
                or "~/.annolid/agent/google_oauth_credentials.json"
            ),
            token_file=str(
                payload.get("token_file")
                or payload.get("tokenFile")
                or "~/.annolid/agent/google_oauth_token.json"
            ),
            allow_interactive_auth=bool(
                payload.get(
                    "allow_interactive_auth",
                    payload.get("allowInteractiveAuth", False),
                )
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "credentials_file": self.credentials_file,
            "token_file": self.token_file,
            "allow_interactive_auth": self.allow_interactive_auth,
        }


@dataclass
class GoogleColabConfig:
    enabled: bool = False
    backend: str = "auto"
    default_accelerator: str = "T4"
    drive_folder: str = "Annolid/colab"

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "GoogleColabConfig":
        if isinstance(data, bool):
            return cls(enabled=data)
        payload = data or {}
        return cls(
            enabled=bool(payload.get("enabled", False)),
            backend=str(payload.get("backend") or "auto").strip().lower() or "auto",
            default_accelerator=str(
                payload.get("default_accelerator")
                or payload.get("defaultAccelerator")
                or "T4"
            )
            .strip()
            .upper()
            or "T4",
            drive_folder=str(
                payload.get("drive_folder")
                or payload.get("driveFolder")
                or "Annolid/colab"
            ).strip()
            or "Annolid/colab",
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "backend": self.backend,
            "default_accelerator": self.default_accelerator,
            "drive_folder": self.drive_folder,
        }


@dataclass
class ExternalAgentConfig:
    enabled: bool = True
    cli_path: str = ""
    default_model: str = ""
    args_template: list[str] = field(default_factory=list)
    extra_args: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ExternalAgentConfig":
        if isinstance(data, bool):
            return cls(enabled=data)
        payload = data or {}
        args_raw = payload.get("args_template", payload.get("argsTemplate", []))
        extra_raw = payload.get("extra_args", payload.get("extraArgs", []))
        return cls(
            enabled=bool(payload.get("enabled", True)),
            cli_path=str(
                payload.get("cli_path")
                or payload.get("cliPath")
                or payload.get("command")
                or ""
            ).strip(),
            default_model=str(
                payload.get("default_model")
                or payload.get("defaultModel")
                or payload.get("model")
                or ""
            ).strip(),
            args_template=(
                [str(item) for item in args_raw if str(item).strip()]
                if isinstance(args_raw, (list, tuple))
                else []
            ),
            extra_args=(
                [str(item).strip() for item in extra_raw if str(item).strip()]
                if isinstance(extra_raw, (list, tuple))
                else []
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "cli_path": self.cli_path,
            "default_model": self.default_model,
            "args_template": list(self.args_template),
            "extra_args": list(self.extra_args),
        }


@dataclass
class ToolsConfig:
    exec: ExecToolConfig = field(default_factory=ExecToolConfig)
    restrict_to_workspace: bool = True
    allowed_read_roots: list[str] = field(default_factory=list)
    profile: str = "full"
    allow: list[str] = field(default_factory=list)
    deny: list[str] = field(default_factory=list)
    mcp_servers: Dict[str, MCPServerConfig] = field(default_factory=dict)
    email: EmailChannelConfig = field(default_factory=EmailChannelConfig)
    whatsapp: WhatsAppChannelConfig = field(default_factory=WhatsAppChannelConfig)
    zulip: ZulipChannelConfig = field(default_factory=ZulipChannelConfig)
    calendar: CalendarToolConfig = field(default_factory=CalendarToolConfig)
    google_auth: GoogleAuthConfig = field(default_factory=GoogleAuthConfig)
    google_drive_enabled: bool = False
    google_colab: GoogleColabConfig = field(default_factory=GoogleColabConfig)
    box: BoxToolConfig = field(default_factory=BoxToolConfig)
    external_agents: Dict[str, ExternalAgentConfig] = field(default_factory=dict)
    by_provider: Dict[str, ToolPolicyConfig] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ToolsConfig":
        payload = data or {}
        restrict_value = payload.get(
            "restrict_to_workspace",
            payload.get("restrictToWorkspace", True),
        )
        roots_raw = payload.get(
            "allowed_read_roots", payload.get("allowedReadRoots", [])
        )
        if isinstance(roots_raw, (list, tuple)):
            allowed_read_roots = [
                str(item).strip() for item in roots_raw if str(item).strip()
            ]
        else:
            allowed_read_roots = []
        allow_raw = payload.get("allow", [])
        deny_raw = payload.get("deny", [])
        allow = (
            [str(item).strip() for item in allow_raw if str(item).strip()]
            if isinstance(allow_raw, (list, tuple))
            else []
        )
        deny = (
            [str(item).strip() for item in deny_raw if str(item).strip()]
            if isinstance(deny_raw, (list, tuple))
            else []
        )
        mcp_raw = payload.get("mcp_servers", payload.get("mcpServers", {}))
        mcp_servers: Dict[str, MCPServerConfig] = {}
        if isinstance(mcp_raw, dict):
            for name, value in mcp_raw.items():
                mcp_servers[str(name)] = MCPServerConfig.from_dict(
                    value if isinstance(value, dict) else None
                )
        by_provider_raw = payload.get("by_provider", payload.get("byProvider", {}))
        by_provider: Dict[str, ToolPolicyConfig] = {}
        if isinstance(by_provider_raw, dict):
            for key, value in by_provider_raw.items():
                by_provider[str(key)] = ToolPolicyConfig.from_dict(
                    value if isinstance(value, dict) else None
                )
        email_cfg = EmailChannelConfig.from_dict(payload.get("email"))
        whatsapp_cfg = WhatsAppChannelConfig.from_dict(payload.get("whatsapp"))
        zulip_cfg = ZulipChannelConfig.from_dict(payload.get("zulip"))
        calendar_cfg = CalendarToolConfig.from_dict(payload.get("calendar"))
        google_auth_cfg = GoogleAuthConfig.from_dict(payload.get("google_auth"))
        box_cfg = BoxToolConfig.from_dict(payload.get("box"))
        exec_cfg = ExecToolConfig.from_dict(payload.get("exec"))
        drive_raw = payload.get("google_drive", {})
        drive_enabled = False
        if isinstance(drive_raw, dict):
            drive_enabled = bool(drive_raw.get("enabled", False))
        elif isinstance(drive_raw, bool):
            drive_enabled = drive_raw
        google_colab_cfg = GoogleColabConfig.from_dict(
            payload.get("google_colab", payload.get("googleColab"))
        )
        ext_raw = payload.get("external_agents", payload.get("externalAgents", {}))
        external_agents: Dict[str, ExternalAgentConfig] = {}
        if isinstance(ext_raw, dict):
            for key, value in ext_raw.items():
                norm_key = str(key or "").strip().lower()
                if norm_key:
                    external_agents[norm_key] = ExternalAgentConfig.from_dict(
                        value if isinstance(value, (dict, bool)) else None
                    )
        return cls(
            exec=exec_cfg,
            restrict_to_workspace=bool(restrict_value),
            allowed_read_roots=allowed_read_roots,
            profile=str(payload.get("profile") or "full").strip().lower() or "full",
            allow=allow,
            deny=deny,
            mcp_servers=mcp_servers,
            email=email_cfg,
            whatsapp=whatsapp_cfg,
            zulip=zulip_cfg,
            calendar=calendar_cfg,
            google_auth=google_auth_cfg,
            google_drive_enabled=drive_enabled,
            google_colab=google_colab_cfg,
            box=box_cfg,
            external_agents=external_agents,
            by_provider=by_provider,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "exec": self.exec.to_dict(),
            "restrict_to_workspace": self.restrict_to_workspace,
            "allowed_read_roots": list(self.allowed_read_roots),
            "profile": self.profile,
            "allow": list(self.allow),
            "deny": list(self.deny),
            "email": self.email.to_dict(),
            "whatsapp": self.whatsapp.to_dict(),
            "zulip": self.zulip.to_dict(),
            "calendar": self.calendar.to_dict(),
            "google_auth": self.google_auth.to_dict(),
            "google_drive": {"enabled": self.google_drive_enabled},
            "google_colab": self.google_colab.to_dict(),
            "box": self.box.to_dict(),
            "external_agents": {
                key: value.to_dict() for key, value in self.external_agents.items()
            },
            "mcp_servers": {
                name: cfg.to_dict() for name, cfg in self.mcp_servers.items()
            },
            "by_provider": {
                key: value.to_dict() for key, value in self.by_provider.items()
            },
        }


@dataclass
class SkillsLoadConfig:
    watch: bool = False
    poll_seconds: float = 1.0
    extra_dirs: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "SkillsLoadConfig":
        payload = data or {}
        dirs_raw = payload.get("extra_dirs", payload.get("extraDirs", []))
        if isinstance(dirs_raw, (list, tuple)):
            extra_dirs = [str(item).strip() for item in dirs_raw if str(item).strip()]
        else:
            extra_dirs = []
        poll_seconds = payload.get("poll_seconds", payload.get("pollSeconds", 1.0))
        try:
            poll_value = max(0.0, float(poll_seconds))
        except (TypeError, ValueError):
            poll_value = 1.0
        return cls(
            watch=bool(payload.get("watch", False)),
            poll_seconds=poll_value,
            extra_dirs=extra_dirs,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "watch": bool(self.watch),
            "poll_seconds": float(self.poll_seconds),
            "extra_dirs": list(self.extra_dirs),
        }


@dataclass
class SkillsConfig:
    load: SkillsLoadConfig = field(default_factory=SkillsLoadConfig)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "SkillsConfig":
        payload = data or {}
        return cls(load=SkillsLoadConfig.from_dict(payload.get("load")))

    def to_dict(self) -> Dict[str, Any]:
        return {"load": self.load.to_dict()}


@dataclass
class MemoryConfig:
    mode: str = "semantic_keyword"

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "MemoryConfig":
        payload = data or {}
        mode = str(payload.get("mode") or "semantic_keyword").strip().lower()
        if mode not in {"semantic_keyword", "lexical"}:
            mode = "semantic_keyword"
        return cls(mode=mode)

    def to_dict(self) -> Dict[str, Any]:
        return {"mode": self.mode}


@dataclass
class AutoUpdateConfig:
    enabled: bool = False
    channel: str = "stable"
    interval_seconds: int = 24 * 3600
    jitter_seconds: int = 15 * 60
    timeout_s: float = 4.0
    require_signature: bool = False

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "AutoUpdateConfig":
        payload = data or {}
        channel = str(payload.get("channel") or "stable").strip().lower()
        if channel not in {"stable", "beta", "dev"}:
            channel = "stable"
        try:
            interval_seconds = max(
                300,
                int(
                    payload.get(
                        "interval_seconds", payload.get("intervalSeconds", 86400)
                    )
                ),
            )
        except (TypeError, ValueError):
            interval_seconds = 86400
        try:
            jitter_seconds = max(
                0, int(payload.get("jitter_seconds", payload.get("jitterSeconds", 900)))
            )
        except (TypeError, ValueError):
            jitter_seconds = 900
        try:
            timeout_s = max(
                1.0, float(payload.get("timeout_s", payload.get("timeoutS", 4.0)))
            )
        except (TypeError, ValueError):
            timeout_s = 4.0
        return cls(
            enabled=bool(payload.get("enabled", False)),
            channel=channel,
            interval_seconds=interval_seconds,
            jitter_seconds=jitter_seconds,
            timeout_s=timeout_s,
            require_signature=bool(
                payload.get("require_signature", payload.get("requireSignature", False))
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "channel": self.channel,
            "interval_seconds": int(self.interval_seconds),
            "jitter_seconds": int(self.jitter_seconds),
            "timeout_s": float(self.timeout_s),
            "require_signature": bool(self.require_signature),
        }


@dataclass
class UpdateConfig:
    auto: AutoUpdateConfig = field(default_factory=AutoUpdateConfig)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "UpdateConfig":
        payload = data or {}
        auto_payload = payload.get("auto", payload.get("auto_update"))
        return cls(auto=AutoUpdateConfig.from_dict(auto_payload))

    def to_dict(self) -> Dict[str, Any]:
        return {"auto": self.auto.to_dict()}


@dataclass
class AgentConfig:
    agents: AgentsConfig = field(default_factory=AgentsConfig)
    providers: Dict[str, ProviderConfig] = field(default_factory=dict)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    skills: SkillsConfig = field(default_factory=SkillsConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    update: UpdateConfig = field(default_factory=UpdateConfig)
    secrets: SecretsConfig = field(default_factory=SecretsConfig)

    @property
    def workspace_path(self) -> Path:
        return Path(self.agents.defaults.workspace).expanduser()

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "AgentConfig":
        payload = data or {}
        provider_data = payload.get("providers") or {}
        providers: Dict[str, ProviderConfig] = {}
        if isinstance(provider_data, dict):
            for name, value in provider_data.items():
                providers[str(name)] = ProviderConfig.from_dict(
                    value if isinstance(value, dict) else None
                )
        return cls(
            agents=AgentsConfig.from_dict(payload.get("agents")),
            providers=providers,
            tools=ToolsConfig.from_dict(payload.get("tools")),
            skills=SkillsConfig.from_dict(payload.get("skills")),
            memory=MemoryConfig.from_dict(payload.get("memory")),
            update=UpdateConfig.from_dict(payload.get("update")),
            secrets=SecretsConfig.from_dict(payload.get("secrets")),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agents": self.agents.to_dict(),
            "providers": {name: cfg.to_dict() for name, cfg in self.providers.items()},
            "tools": self.tools.to_dict(),
            "skills": self.skills.to_dict(),
            "memory": self.memory.to_dict(),
            "update": self.update.to_dict(),
            "secrets": self.secrets.to_dict(),
        }

    def _provider_candidates(self) -> Tuple[str, ...]:
        return tuple(spec.name for spec in PROVIDERS)

    def get_provider_name(self, model: Optional[str] = None) -> Optional[str]:
        model_lower = str(model or self.agents.defaults.model or "").lower()
        for spec in PROVIDERS:
            cfg = self.providers.get(spec.name)
            if not cfg or not cfg.api_key:
                continue
            if spec.is_gateway:
                continue
            if any(keyword in model_lower for keyword in spec.keywords):
                return spec.name
        for spec in PROVIDERS:
            cfg = self.providers.get(spec.name)
            if cfg and cfg.api_key:
                return spec.name
        return None

    def get_provider(self, model: Optional[str] = None) -> Optional[ProviderConfig]:
        name = self.get_provider_name(model=model)
        if name is None:
            return None
        return self.providers.get(name)
