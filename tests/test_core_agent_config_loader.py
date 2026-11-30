from __future__ import annotations

import json
from pathlib import Path

from annolid.core.agent.config import (
    AgentConfig,
    ProviderConfig,
    SecretRefConfig,
    SessionRoutingConfig,
    ToolPolicyConfig,
    load_config,
    save_config,
)
from annolid.core.agent.security_policy import DEFAULT_SANDBOX_CONTAINER_IMAGE


def test_agent_config_load_creates_default_template(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    loaded = load_config(cfg_path)
    assert cfg_path.exists()
    assert loaded.tools.calendar.enabled is False
    payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    tools = payload.get("tools") or {}
    exec_config = tools.get("exec") or {}
    skills = payload.get("skills") or {}
    memory = payload.get("memory") or {}
    update = payload.get("update") or {}
    calendar = tools.get("calendar") or {}
    google_auth = tools.get("googleAuth") or tools.get("google_auth") or {}
    google_drive = tools.get("googleDrive") or tools.get("google_drive") or {}
    box = tools.get("box") or {}
    email = tools.get("email") or {}
    zulip = tools.get("zulip") or {}
    skill_load = skills.get("load") or {}
    update_auto = update.get("auto") or {}
    assert "enabled" in calendar
    assert "provider" in calendar
    assert "credentialsFile" in google_auth or "credentials_file" in google_auth
    assert "tokenFile" in google_auth or "token_file" in google_auth
    assert "enabled" in google_drive
    assert box.get("enabled") is False
    assert email.get("polling_interval", email.get("pollingInterval")) == 300
    assert zulip.get("polling_interval", zulip.get("pollingInterval")) == 30
    assert "watch" in skill_load
    assert loaded.tools.restrict_to_workspace is True
    assert (
        exec_config.get("containerImage") or exec_config.get("container_image")
    ) == DEFAULT_SANDBOX_CONTAINER_IMAGE
    assert memory.get("mode") in {"semantic_keyword", "lexical"}
    assert update_auto.get("channel") in {"stable", "beta", "dev"}


def test_agent_config_load_save_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AgentConfig()
    cfg.agents.defaults.workspace = str(tmp_path / "workspace")
    cfg.agents.defaults.model = "gemini-1.5-flash"
    cfg.agents.defaults.max_parallel_sessions = 3
    cfg.agents.defaults.max_pending_messages = 512
    cfg.agents.defaults.collapse_superseded_pending = False
    cfg.agents.defaults.transient_retry_attempts = 4
    cfg.agents.defaults.transient_retry_initial_backoff_s = 0.2
    cfg.agents.defaults.transient_retry_max_backoff_s = 2.0
    cfg.agents.defaults.strict_runtime_tool_guard = False
    cfg.agents.defaults.session = SessionRoutingConfig(
        dm_scope="per-account-channel-peer",
        main_session_key="main",
    )
    cfg.providers["gemini"] = ProviderConfig(api_key="secret", api_base="")
    cfg.tools.restrict_to_workspace = True
    cfg.tools.exec.container_image = (
        "example.invalid/annolid-sandbox@"
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    )
    cfg.tools.allowed_read_roots = [
        str(tmp_path / "videos"),
        str(tmp_path / "datasets"),
    ]
    cfg.tools.profile = "coding"
    cfg.tools.allow = ["group:ui", "web_search"]
    cfg.tools.deny = ["exec"]
    cfg.tools.by_provider["ollama:glm-5:cloud"] = ToolPolicyConfig(
        profile="minimal",
        allow=["gui_open_video"],
        deny=["gui_set_chat_model"],
    )
    cfg.tools.whatsapp.enabled = True
    cfg.tools.whatsapp.auto_start = False
    cfg.tools.whatsapp.bridge_mode = "python"
    cfg.tools.whatsapp.bridge_url = "ws://127.0.0.1:3001"
    cfg.tools.whatsapp.bridge_host = "127.0.0.1"
    cfg.tools.whatsapp.bridge_port = 3001
    cfg.tools.whatsapp.bridge_token = "bridge-secret"
    cfg.tools.whatsapp.bridge_session_dir = "~/.annolid/whatsapp-web-session"
    cfg.tools.whatsapp.bridge_headless = False
    cfg.tools.whatsapp.phone_number_id = "123456"
    cfg.tools.whatsapp.verify_token = "verify"
    cfg.tools.whatsapp.app_secret = "meta-app-secret"
    cfg.tools.whatsapp.preview_url = True
    cfg.tools.whatsapp.webhook_enabled = True
    cfg.tools.whatsapp.webhook_host = "127.0.0.1"
    cfg.tools.whatsapp.webhook_port = 18081
    cfg.tools.whatsapp.webhook_path = "/whatsapp/webhook"
    cfg.tools.whatsapp.ingest_outgoing_messages = True
    cfg.tools.zulip.enabled = True
    cfg.tools.zulip.server_url = "https://zulip.example.com"
    cfg.tools.zulip.user = "annolid-bot@zulip.example.com"
    cfg.tools.zulip.api_key = "zulip-key"
    cfg.tools.zulip.stream = "annolid"
    cfg.tools.zulip.topic = "bot"
    cfg.tools.zulip.polling_interval = 20
    cfg.tools.zulip.allow_from = ["alice@example.com"]
    cfg.tools.calendar.enabled = True
    cfg.tools.calendar.provider = "google"
    cfg.tools.calendar.credentials_file = "~/calendar_credentials.json"
    cfg.tools.calendar.token_file = "~/calendar_token.json"
    cfg.tools.calendar.allow_interactive_auth = True
    cfg.tools.calendar.calendar_id = "primary"
    cfg.tools.calendar.timezone = "America/Los_Angeles"
    cfg.tools.calendar.default_event_duration_minutes = 45
    cfg.tools.box.enabled = True
    cfg.tools.box.access_token = "box-token"
    cfg.tools.box.client_id = "box-client-id"
    cfg.tools.box.client_secret = "box-client-secret"
    cfg.tools.box.refresh_token = "box-refresh-token"
    cfg.tools.box.authorize_base_url = "https://my_org_xxx.account.box.com"
    cfg.tools.box.redirect_uri = "https://localhost:8765/oauth/callback"
    cfg.tools.box.token_url = "https://api.box.com/oauth2/token"
    cfg.tools.box.api_base = "https://api.box.com/2.0"
    cfg.tools.box.upload_api_base = "https://upload.box.com/api/2.0"
    cfg.tools.box.enterprise_id = "ent_123"
    cfg.tools.box.auto_refresh = False
    cfg.skills.load.watch = True
    cfg.skills.load.extra_dirs = [str(tmp_path / "extra-skills")]
    cfg.memory.mode = "lexical"
    cfg.update.auto.enabled = True
    cfg.update.auto.channel = "beta"
    cfg.update.auto.interval_seconds = 1800
    cfg.update.auto.jitter_seconds = 120
    cfg.update.auto.timeout_s = 7.5
    cfg.update.auto.require_signature = True

    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)

    assert loaded.agents.defaults.workspace == str(tmp_path / "workspace")
    assert loaded.agents.defaults.model == "gemini-1.5-flash"
    assert loaded.agents.defaults.max_parallel_sessions == 3
    assert loaded.agents.defaults.max_pending_messages == 512
    assert loaded.agents.defaults.collapse_superseded_pending is False
    assert loaded.agents.defaults.transient_retry_attempts == 4
    assert loaded.agents.defaults.transient_retry_initial_backoff_s == 0.2
    assert loaded.agents.defaults.transient_retry_max_backoff_s == 2.0
    assert loaded.agents.defaults.strict_runtime_tool_guard is False
    assert loaded.agents.defaults.session.dm_scope == "per-account-channel-peer"
    assert loaded.agents.defaults.session.main_session_key == "main"
    assert loaded.providers["gemini"].api_key == "secret"
    assert loaded.tools.restrict_to_workspace is True
    assert loaded.tools.exec.container_image == cfg.tools.exec.container_image
    assert loaded.tools.allowed_read_roots == [
        str(tmp_path / "videos"),
        str(tmp_path / "datasets"),
    ]
    assert loaded.tools.profile == "coding"
    assert loaded.tools.allow == ["group:ui", "web_search"]
    assert loaded.tools.deny == ["exec"]
    assert "ollama:glm-5:cloud" in loaded.tools.by_provider
    assert loaded.tools.by_provider["ollama:glm-5:cloud"].profile == "minimal"
    assert loaded.tools.whatsapp.enabled is True
    assert loaded.tools.whatsapp.auto_start is False
    assert loaded.tools.whatsapp.bridge_mode == "python"
    assert loaded.tools.whatsapp.bridge_url == "ws://127.0.0.1:3001"
    assert loaded.tools.whatsapp.bridge_host == "127.0.0.1"
    assert loaded.tools.whatsapp.bridge_port == 3001
    assert loaded.tools.whatsapp.bridge_token == "bridge-secret"
    assert loaded.tools.whatsapp.bridge_session_dir == "~/.annolid/whatsapp-web-session"
    assert loaded.tools.whatsapp.bridge_headless is False
    assert loaded.tools.whatsapp.phone_number_id == "123456"
    assert loaded.tools.whatsapp.verify_token == "verify"
    assert loaded.tools.whatsapp.app_secret == "meta-app-secret"
    assert loaded.tools.whatsapp.preview_url is True
    assert loaded.tools.whatsapp.webhook_enabled is True
    assert loaded.tools.whatsapp.webhook_host == "127.0.0.1"
    assert loaded.tools.whatsapp.webhook_port == 18081
    assert loaded.tools.whatsapp.webhook_path == "/whatsapp/webhook"
    assert loaded.tools.whatsapp.ingest_outgoing_messages is True
    assert loaded.tools.zulip.enabled is True
    assert loaded.tools.zulip.server_url == "https://zulip.example.com"
    assert loaded.tools.zulip.user == "annolid-bot@zulip.example.com"
    assert loaded.tools.zulip.api_key == "zulip-key"
    assert loaded.tools.zulip.stream == "annolid"
    assert loaded.tools.zulip.topic == "bot"
    assert loaded.tools.zulip.polling_interval == 20
    assert loaded.tools.zulip.allow_from == ["alice@example.com"]
    assert loaded.tools.calendar.enabled is True
    assert loaded.tools.calendar.provider == "google"
    assert loaded.tools.calendar.credentials_file == "~/calendar_credentials.json"
    assert loaded.tools.calendar.token_file == "~/calendar_token.json"
    assert loaded.tools.calendar.allow_interactive_auth is True
    assert loaded.tools.calendar.calendar_id == "primary"
    assert loaded.tools.calendar.timezone == "America/Los_Angeles"
    assert loaded.tools.calendar.default_event_duration_minutes == 45
    assert loaded.tools.box.enabled is True
    assert loaded.tools.box.access_token == "box-token"
    assert loaded.tools.box.client_id == "box-client-id"
    assert loaded.tools.box.client_secret == "box-client-secret"
    assert loaded.tools.box.refresh_token == "box-refresh-token"
    assert loaded.tools.box.authorize_base_url == "https://my_org_xxx.account.box.com"
    assert loaded.tools.box.redirect_uri == "https://localhost:8765/oauth/callback"
    assert loaded.tools.box.token_url == "https://api.box.com/oauth2/token"
    assert loaded.tools.box.api_base == "https://api.box.com/2.0"
    assert loaded.tools.box.upload_api_base == "https://upload.box.com/api/2.0"
    assert loaded.tools.box.enterprise_id == "ent_123"
    assert loaded.tools.box.auto_refresh is False
    assert loaded.skills.load.watch is True
    assert loaded.skills.load.extra_dirs == [str(tmp_path / "extra-skills")]
    assert loaded.memory.mode == "lexical"
    assert loaded.update.auto.enabled is True
    assert loaded.update.auto.channel == "beta"
    assert loaded.update.auto.interval_seconds == 1800
    assert loaded.update.auto.jitter_seconds == 120
    assert loaded.update.auto.timeout_s == 7.5
    assert loaded.update.auto.require_signature is True


def test_agent_config_migrates_legacy_restrict_to_workspace(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    legacy_payload = {
        "tools": {
            "exec": {"timeout": 10, "restrictToWorkspace": True},
        }
    }
    cfg_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

    loaded = load_config(cfg_path)
    assert loaded.tools.exec.timeout == 10
    assert loaded.tools.restrict_to_workspace is True


def test_agent_config_migrates_legacy_gws_to_google_integrations(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.json"
    legacy_payload = {
        "tools": {
            "gws": {
                "enabled": True,
                "services": ["drive", "gmail", "calendar"],
                "autoInstall": True,
            },
            "calendar": {
                "credentialsFile": "~/legacy_google_credentials.json",
                "tokenFile": "~/legacy_google_token.json",
                "allowInteractiveAuth": True,
            },
        }
    }
    cfg_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

    loaded = load_config(cfg_path)
    assert loaded.tools.google_drive_enabled is True
    assert (
        loaded.tools.google_auth.credentials_file == "~/legacy_google_credentials.json"
    )
    assert loaded.tools.google_auth.token_file == "~/legacy_google_token.json"
    assert loaded.tools.google_auth.allow_interactive_auth is True

    save_config(loaded, cfg_path)
    persisted = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert "gws" not in (persisted.get("tools") or {})
    assert persisted["tools"]["googleDrive"]["enabled"] is True


def test_agent_config_loads_legacy_session_defaults(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    payload = {
        "agents": {
            "defaults": {
                "sessionDmScope": "per-peer",
                "mainSessionKey": "main",
            }
        }
    }
    cfg_path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_config(cfg_path)
    assert loaded.agents.defaults.session.dm_scope == "per-peer"
    assert loaded.agents.defaults.session.main_session_key == "main"


def test_agent_config_resolves_env_secret_refs_without_persisting_plaintext(
    tmp_path: Path, monkeypatch
) -> None:
    cfg_path = tmp_path / "config.json"
    payload = {
        "providers": {
            "gemini": {
                "api_key": "",
            }
        },
        "tools": {
            "zulip": {
                "enabled": True,
                "server_url": "https://zulip.example.com",
                "user": "annolid@example.com",
                "api_key": "",
            }
        },
        "secrets": {
            "refs": {
                "providers.gemini.api_key": {"source": "env", "name": "GEMINI_API_KEY"},
                "tools.zulip.api_key": {"source": "env", "name": "ZULIP_API_KEY"},
            }
        },
    }
    cfg_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")
    monkeypatch.setenv("ZULIP_API_KEY", "zulip-secret")

    loaded = load_config(cfg_path)

    assert loaded.providers["gemini"].api_key == "gemini-secret"
    assert loaded.tools.zulip.api_key == "zulip-secret"

    save_config(loaded, cfg_path)
    persisted = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert persisted["providers"]["gemini"]["apiKey"] == ""
    assert persisted["tools"]["zulip"]["apiKey"] == ""
    assert persisted["secrets"]["refs"]["providers.gemini.api_key"]["source"] == "env"


def test_agent_config_saves_local_secret_refs_without_plaintext(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AgentConfig()
    cfg.tools.whatsapp.access_token = "live-token"
    cfg.secrets.refs["tools.whatsapp.access_token"] = SecretRefConfig(
        source="local",
        name="tools.whatsapp.access_token",
    )

    save_config(cfg, cfg_path)

    persisted = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert persisted["tools"]["whatsapp"]["accessToken"] == ""
    assert (
        persisted["secrets"]["refs"]["tools.whatsapp.access_token"]["name"]
        == "tools.whatsapp.access_token"
    )


def test_secret_refs_scrub_and_resolve_across_camel_and_snake_paths(
    tmp_path: Path, monkeypatch
) -> None:
    from annolid.core.agent.config.secrets import (
        apply_secret_ref,
        inspect_secret_posture,
        remove_secret_ref,
        save_secret_store,
    )
    from annolid.infrastructure.agent_config import (
        load_agent_config,
        save_agent_config,
    )
    from annolid.services.agent_admin import (
        migrate_agent_secrets,
        remove_agent_secret,
        set_agent_secret,
    )

    # 1. snake_case ref against camelCase raw payload clears plaintext in place.
    raw_camel = {
        "tools": {
            "zulip": {
                "enabled": True,
                "serverUrl": "https://zulip.example.com",
                "user": "bot@example.com",
                "apiKey": "leaked-plain",
            }
        }
    }
    updated = apply_secret_ref(
        raw_camel,
        path="tools.zulip.api_key",
        ref=SecretRefConfig(source="env", name="ZULIP_API_KEY"),
    )
    assert updated["tools"]["zulip"]["apiKey"] == ""
    assert "api_key" not in updated["tools"]["zulip"]

    # 2. Posture recognizes camelCase plaintext shadowed by snake_case ref.
    posture = inspect_secret_posture(
        raw_camel,
        {"tools.zulip.api_key": SecretRefConfig(source="env", name="ZULIP_API_KEY")},
        environ={"ZULIP_API_KEY": "resolved-secret"},
    )
    assert posture["plaintext_paths"] == []
    assert posture["shadowed_plaintext_paths"] == ["tools.zulip.apiKey"]

    # 3. camelCase ref (e.g. written by agent-secrets-migrate) resolves on load
    #    and is scrubbed on save_config without leaking plaintext.
    cfg_path = tmp_path / "config.json"
    store_path = tmp_path / "agent_secrets.json"
    save_secret_store({"tools.zulip.apiKey": "stored-zulip-secret"}, store_path)
    monkeypatch.setattr(
        "annolid.core.agent.config.secrets.get_secret_store_path",
        lambda: store_path,
    )
    cfg_path.write_text(
        json.dumps(
            {
                "tools": {
                    "zulip": {
                        "enabled": True,
                        "serverUrl": "https://zulip.example.com",
                        "user": "bot@example.com",
                        "apiKey": "",
                    }
                },
                "secrets": {
                    "refs": {
                        "tools.zulip.apiKey": {
                            "source": "local",
                            "name": "tools.zulip.apiKey",
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = load_agent_config(cfg_path)
    assert loaded.tools.zulip.api_key == "stored-zulip-secret"
    save_agent_config(loaded, cfg_path)
    persisted = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert persisted["tools"]["zulip"]["apiKey"] == ""
    assert (cfg_path.stat().st_mode & 0o777) == 0o600

    # 4. remove_secret_ref matches across snake_case / camelCase.
    stripped = remove_secret_ref(persisted, path="tools.zulip.api_key")
    assert "secrets" not in stripped

    # 5. agent_admin secret commands write config.json atomically with 0o600 mode.
    admin_cfg = tmp_path / "admin" / "config.json"
    set_agent_secret(
        path="tools.zulip.api_key",
        env="ZULIP_API_KEY",
        config_path=admin_cfg,
    )
    assert (admin_cfg.stat().st_mode & 0o777) == 0o600
    assert (admin_cfg.parent.stat().st_mode & 0o777) == 0o700
    remove_agent_secret(path="tools.zulip.apiKey", config_path=admin_cfg)
    assert (admin_cfg.stat().st_mode & 0o777) == 0o600

    admin_cfg.write_text(
        json.dumps({"tools": {"zulip": {"apiKey": "plain-again"}}}),
        encoding="utf-8",
    )
    admin_cfg.chmod(0o644)
    _, rc = migrate_agent_secrets(config_path=admin_cfg, apply=True)
    assert rc == 0
    assert (admin_cfg.stat().st_mode & 0o777) == 0o600


def test_load_config_custom_path_does_not_require_home_secret_store(
    tmp_path: Path, monkeypatch
) -> None:
    def _deny_home_store() -> Path:
        raise PermissionError("home dir is read-only")

    monkeypatch.setattr(
        "annolid.core.agent.config.secrets.get_secret_store_path",
        _deny_home_store,
    )
    cfg_path = tmp_path / "custom_config.json"
    cfg_path.write_text(
        json.dumps({"tools": {"exec": {"timeout": 19}}}),
        encoding="utf-8",
    )
    loaded = load_config(cfg_path)
    assert loaded.tools.exec.timeout == 19
