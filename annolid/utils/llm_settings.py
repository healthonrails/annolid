from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from annolid.utils.atomic_io import atomic_write_private_text
from annolid.utils.llm_provider_catalog import (
    extract_ollama_model_names,
    get_provider_presets,
    inspect_provider_credential_status,
)


_SETTINGS_DIR = Path.home() / ".annolid"
_DEFAULT_SETTINGS_DIR = _SETTINGS_DIR
_SETTINGS_FILE = _SETTINGS_DIR / "llm_settings.json"
_GLOBAL_DOTENV_FILE = _SETTINGS_DIR / ".env"
_SETTINGS_DIR_MODE = 0o700
_SETTINGS_FILE_MODE = 0o600
_SESSION_CLEARED_ENV_KEYS: set[str] = set()
_SECRET_KEY_NAMES = {
    "api_key",
    "apikey",
    "access_token",
    "token",
    "secret",
    "password",
}
_SECRET_KEY_MARKERS = ("api_key", "token", "secret", "password", "access_key")
_SAFE_METADATA_KEYS = {"api_key_env"}
OPENAI_CODEX_DEFAULT_MODEL = "openai-codex/gpt-5.4"
CODEX_CLI_DEFAULT_MODEL = "codex-cli/gpt-5.1-codex"
ANTIGRAVITY_CLI_DEFAULT_MODEL = "gemini-4-neon-xhigh"
DEFAULT_GEMINI_OPENAI_BASE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/openai/"
)
_OPENAI_CODEX_DEFAULT_TRANSPORT = "auto"

SUPPORTED_REASONING_EFFORTS: Tuple[str, ...] = (
    "",
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
)

_REASONING_EFFORT_ALIASES: Dict[str, str] = {
    "": "",
    "default": "",
    "auto": "",
    "none": "none",
    "off": "none",
    "minimal": "minimal",
    "min": "minimal",
    "low": "low",
    "medium": "medium",
    "med": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "x-high": "xhigh",
    "x_high": "xhigh",
    "extra high": "xhigh",
    "extra_high": "xhigh",
    "extra-high": "xhigh",
    "extrahigh": "xhigh",
}


def normalize_reasoning_effort(value: Any) -> str:
    """Normalize a reasoning/thinking effort label to a canonical API string."""
    raw = str(value or "").strip().lower()
    if not raw:
        return ""
    compact = " ".join(raw.split())
    return _REASONING_EFFORT_ALIASES.get(compact, "")


_DEFAULT_MODEL_FALLBACKS: Dict[str, str] = {
    "ollama": "qwen3-vl",  # prefer a tool-friendly local VLM
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-5",
    "openai_codex": OPENAI_CODEX_DEFAULT_MODEL,
    "codex_cli": CODEX_CLI_DEFAULT_MODEL,
    "antigravity_cli": ANTIGRAVITY_CLI_DEFAULT_MODEL,
    "openrouter": "openai/gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
    "xai": "grok-4",
}

_VALID_PROVIDER_KINDS = frozenset(
    {
        "ollama",
        "openai_compat",
        "anthropic",
        "gemini",
        "openai_codex",
        "codex_cli",
        "antigravity_cli",
    }
)

_DEFAULT_PROVIDER_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    "ollama": {
        "label": "Ollama (local)",
        "kind": "ollama",
        "env_keys": ["OLLAMA_HOST"],
        "host_default": "http://localhost:11434",
        "model_placeholder": "Type model name (e.g. qwen3-vl) and press Add",
    },
    "openai": {
        "label": "OpenAI GPT",
        "kind": "openai_compat",
        "env_keys": ["OPENAI_API_KEY"],
        "api_key_env": ["OPENAI_API_KEY"],
        "base_url_default": "https://api.openai.com/v1",
        "base_url_env": "OPENAI_BASE_URL",
        "model_placeholder": "Type model name (e.g. gpt-4o-mini) and press Add",
    },
    "anthropic": {
        "label": "Anthropic Claude",
        "kind": "anthropic",
        "env_keys": ["ANTHROPIC_API_KEY"],
        "api_key_env": ["ANTHROPIC_API_KEY"],
        "base_url_default": "https://api.anthropic.com",
        "base_url_env": "ANTHROPIC_BASE_URL",
        "model_placeholder": "Type model name (e.g. claude-sonnet-4-5) and press Add",
    },
    "openai_codex": {
        "label": "OpenAI Codex (OAuth)",
        "kind": "openai_codex",
        "env_keys": [],
        "api_key_env": [],
        "base_url_default": "https://chatgpt.com/backend-api/codex/responses",
        "base_url_env": "",
        "transport_default": _OPENAI_CODEX_DEFAULT_TRANSPORT,
        "model_placeholder": (
            "Type model name (e.g. openai-codex/gpt-5.4) and press Add"
        ),
    },
    "codex_cli": {
        "label": "Codex CLI (local)",
        "kind": "codex_cli",
        "env_keys": [],
        "api_key_env": [],
        "model_placeholder": (
            "Type model name (e.g. codex-cli/gpt-5.1-codex) and press Add"
        ),
    },
    "antigravity_cli": {
        "label": "Antigravity CLI (agy)",
        "kind": "antigravity_cli",
        "env_keys": [],
        "api_key_env": [],
        "model_placeholder": (
            "Type model slug (e.g. gemini-4-neon-xhigh, gemini-4-neon-high) and press Add"
        ),
    },
    "openrouter": {
        "label": "OpenRouter",
        "kind": "openai_compat",
        "env_keys": ["OPENROUTER_API_KEY"],
        "api_key_env": ["OPENROUTER_API_KEY"],
        "base_url_default": "https://openrouter.ai/api/v1",
        "base_url_env": "",
        "model_placeholder": (
            "Type model name (e.g. openai/gpt-4o-mini) and press Add"
        ),
    },
    "gemini": {
        "label": "Google Gemini",
        "kind": "gemini",
        "env_keys": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "api_key_env": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "base_url_default": DEFAULT_GEMINI_OPENAI_BASE_URL,
        "base_url_env": "GEMINI_BASE_URL",
        "model_placeholder": "Type model name (e.g. gemini-4-neon, gemini-flash-latest) and press Add",
    },
}


def _build_default_settings() -> Dict[str, Any]:
    return {
        "provider": "ollama",
        "provider_definitions": deepcopy(_DEFAULT_PROVIDER_DEFINITIONS),
        "env": {"vars": {}},
        "ollama": {
            "host": os.getenv("OLLAMA_HOST", "http://localhost:11434"),
            "preferred_models": ["qwen3-vl", "llama3.2-vision:latest"],
        },
        "openai": {
            "api_key": os.getenv("OPENAI_API_KEY", ""),
            "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            "preferred_models": [
                "gpt-4o-mini",
                "gpt-4o",
                "gpt-4.1-mini",
                "gpt-3.5-turbo",
            ],
        },
        "anthropic": {
            "api_key": os.getenv("ANTHROPIC_API_KEY", ""),
            "base_url": os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
            "preferred_models": [
                "claude-sonnet-4-5",
                "claude-3-7-sonnet-latest",
                "claude-3-5-haiku-latest",
            ],
        },
        "openai_codex": {
            "base_url": "https://chatgpt.com/backend-api/codex/responses",
            "transport": _OPENAI_CODEX_DEFAULT_TRANSPORT,
            "preferred_models": [
                OPENAI_CODEX_DEFAULT_MODEL,
            ],
        },
        "codex_cli": {
            "preferred_models": [
                CODEX_CLI_DEFAULT_MODEL,
            ],
        },
        "antigravity_cli": {
            "cli_path": "agy",
            "reasoning_effort": "xhigh",
            "preferred_models": [
                ANTIGRAVITY_CLI_DEFAULT_MODEL,
                "gemini-4-neon-high",
                "gemini-4-neon-medium",
                "gemini-4-hydrogen-xhigh",
                "gemini-4-carbon-high",
            ],
        },
        "openrouter": {
            "api_key": os.getenv("OPENROUTER_API_KEY", ""),
            "base_url": "https://openrouter.ai/api/v1",
            "preferred_models": [
                "openai/gpt-4o-mini",
                "anthropic/claude-3.5-sonnet",
                "google/gemini-2.0-flash-001",
            ],
        },
        "gemini": {
            "api_key": os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", ""),
            "preferred_models": [
                "gemini-2.5-flash",
                "gemini-2.5-pro",
            ],
        },
        "last_models": {},
        "agent": {
            "temperature": 0.7,
            "max_tool_iterations": 24,
            "max_history_messages": 24,
            "memory_window": 50,
            "enable_progress_stream": True,
            "browser_first_for_web": True,
            "fast_mode_timeout_seconds": 60,
            "fallback_retry_timeout_seconds": 20,
            "loop_llm_timeout_seconds": 600,
            "loop_llm_timeout_seconds_no_tools": 180,
            "loop_tool_timeout_seconds": 900,
            "ollama_tool_timeout_seconds": 360,
            "ollama_plain_timeout_seconds": 90,
            "ollama_plain_recovery_timeout_seconds": 45,
            "ollama_plain_recovery_nudge_timeout_seconds": 20,
        },
        "profiles": {
            "caption": {"provider": "ollama"},
            "behavior_agent": {
                "provider": "gemini",
                "model": "gemini-2.5-flash",
            },
            "polygon_agent": {
                "provider": "gemini",
                "model": "gemini-2.5-flash",
            },
            "frame_agent": {"provider": "ollama", "model": "llama3.2"},
            "research_agent": {"provider": "ollama", "model": "llama3.2"},
            "playground": {"provider": "openai", "model": "gpt-4o"},
            "sam3_agent": {"provider": "ollama", "model": "qwen3-vl"},
        },
    }


@dataclass
class LLMConfig:
    """Resolved configuration describing the target LLM provider and model."""

    provider: str
    model: str
    profile: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.params = dict(self.params or {})

    @property
    def host(self) -> Optional[str]:
        return self.params.get("host")

    @property
    def api_key(self) -> Optional[str]:
        return self.params.get("api_key")

    @property
    def base_url(self) -> Optional[str]:
        return self.params.get("base_url")

    @property
    def preferred_models(self) -> List[str]:
        return list(self.params.get("preferred_models", []) or [])


@dataclass(frozen=True)
class AgentRuntimeConfig:
    """Resolved defaults used by the Annolid tool-calling agent loop."""

    temperature: float = 0.7
    max_tool_iterations: int = 24
    max_history_messages: int = 24
    memory_window: int = 50


def _deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _deep_update(deepcopy(base[key]), value)
        else:
            base[key] = value
    return base


def _normalize_provider_id(value: Any) -> str:
    provider = str(value or "").strip().lower()
    if not provider:
        return ""
    out: List[str] = []
    for ch in provider:
        if ch.isalnum() or ch in {"_", "-"}:
            out.append(ch)
        else:
            out.append("_")
    return "".join(out).strip("_")


def _normalize_provider_definitions(
    settings: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {
        key: dict(value) for key, value in _DEFAULT_PROVIDER_DEFINITIONS.items()
    }
    raw_defs = settings.get("provider_definitions")
    if isinstance(raw_defs, dict):
        for raw_key, raw_value in raw_defs.items():
            provider_id = _normalize_provider_id(raw_key)
            if not provider_id:
                continue
            block = dict(raw_value) if isinstance(raw_value, dict) else {}
            base = dict(merged.get(provider_id, {}))
            base.update(block)
            base["label"] = str(base.get("label") or provider_id.title()).strip()
            kind = str(base.get("kind") or "openai_compat").strip().lower()
            if kind not in _VALID_PROVIDER_KINDS:
                kind = "openai_compat"
            base["kind"] = kind

            env_keys = base.get("env_keys", [])
            if isinstance(env_keys, str):
                env_keys = [env_keys]
            if not isinstance(env_keys, list):
                env_keys = []
            base["env_keys"] = [str(k).strip() for k in env_keys if str(k).strip()]

            api_key_env = base.get("api_key_env", [])
            if isinstance(api_key_env, str):
                api_key_env = [api_key_env]
            if not isinstance(api_key_env, list):
                api_key_env = []
            base["api_key_env"] = [
                str(k).strip() for k in api_key_env if str(k).strip()
            ]
            if (
                kind not in {"ollama", "openai_codex", "codex_cli", "antigravity_cli"}
                and not base["api_key_env"]
            ):
                base["api_key_env"] = list(base["env_keys"])
            base["base_url_default"] = str(base.get("base_url_default") or "").strip()
            base["base_url_env"] = str(base.get("base_url_env") or "").strip()
            if kind == "gemini" and not base["base_url_default"]:
                base["base_url_default"] = DEFAULT_GEMINI_OPENAI_BASE_URL
            if kind == "gemini" and not base["base_url_env"]:
                base["base_url_env"] = "GEMINI_BASE_URL"
            if kind == "openai_codex":
                base["transport_default"] = _normalize_openai_codex_transport(
                    base.get("transport_default"),
                    fallback=_OPENAI_CODEX_DEFAULT_TRANSPORT,
                )
            base["model_placeholder"] = str(
                base.get("model_placeholder") or "Type model name and press Add"
            ).strip()
            if kind == "ollama" and not str(base.get("host_default") or "").strip():
                base["host_default"] = "http://localhost:11434"
            merged[provider_id] = base

    for provider_id, spec in list(merged.items()):
        if provider_id not in settings or not isinstance(
            settings.get(provider_id), dict
        ):
            settings[provider_id] = {}
        if provider_id == "ollama":
            settings[provider_id].setdefault(
                "host",
                str(spec.get("host_default") or "http://localhost:11434"),
            )
    return merged


def _normalise_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    settings.setdefault("last_models", {})
    settings.setdefault("profiles", {})
    settings.setdefault("agent", {})
    provider_definitions = _normalize_provider_definitions(settings)
    settings["provider_definitions"] = provider_definitions
    settings.setdefault("env", {})
    env_block = settings.get("env")
    if not isinstance(env_block, dict):
        env_block = {}
        settings["env"] = env_block
    vars_block = env_block.get("vars")
    if not isinstance(vars_block, dict):
        env_block["vars"] = {}

    for key in provider_definitions:
        settings.setdefault(key, {})
        block = settings.get(key)
        if not isinstance(block, dict):
            settings[key] = {}
            block = settings[key]
        preferred = block.get("preferred_models", [])
        if isinstance(preferred, str):
            block["preferred_models"] = [preferred]
        elif isinstance(preferred, list):
            block["preferred_models"] = [
                str(item).strip() for item in preferred if str(item).strip()
            ]
        else:
            block["preferred_models"] = []
    if not isinstance(settings.get("profiles"), dict):
        settings["profiles"] = {}
    if not isinstance(settings.get("last_models"), dict):
        settings["last_models"] = {}
    if not isinstance(settings.get("agent"), dict):
        settings["agent"] = {}
    return settings


def _camel_to_snake(name: str) -> str:
    result: List[str] = []
    for i, char in enumerate(str(name)):
        if char.isupper() and i > 0:
            result.append("_")
        result.append(char.lower())
    return "".join(result)


def _convert_keys_to_snake(data: Any) -> Any:
    if isinstance(data, dict):
        return {_camel_to_snake(k): _convert_keys_to_snake(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_convert_keys_to_snake(item) for item in data]
    return data


def _migrate_settings(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply backward-compatible migrations for persisted llm_settings.

    Known migrations:
    - camelCase keys to snake_case
    - `agent.max_iterations` -> `agent.max_tool_iterations`
    - profile-level `max_iterations` -> `max_tool_iterations`
    """
    original_env = data.get("env") if isinstance(data.get("env"), dict) else None
    migrated = _convert_keys_to_snake(data)
    if isinstance(original_env, dict):
        restored_env: Dict[str, Any] = {}
        for key, value in original_env.items():
            if str(key) == "vars" and isinstance(value, dict):
                restored_env["vars"] = {str(k): v for k, v in value.items()}
            else:
                restored_env[str(key)] = value
        migrated["env"] = restored_env

    agent_cfg = migrated.get("agent")
    if isinstance(agent_cfg, dict):
        if "max_iterations" in agent_cfg and "max_tool_iterations" not in agent_cfg:
            agent_cfg["max_tool_iterations"] = agent_cfg.pop("max_iterations")

    profiles = migrated.get("profiles")
    if isinstance(profiles, dict):
        for _, profile_cfg in profiles.items():
            if not isinstance(profile_cfg, dict):
                continue
            if (
                "max_iterations" in profile_cfg
                and "max_tool_iterations" not in profile_cfg
            ):
                profile_cfg["max_tool_iterations"] = profile_cfg.pop("max_iterations")
    return migrated


def _fallback_model_for(provider: str) -> str:
    return _DEFAULT_MODEL_FALLBACKS.get(provider, "")


def _normalize_openai_codex_transport(
    value: Any, *, fallback: str = _OPENAI_CODEX_DEFAULT_TRANSPORT
) -> str:
    transport = str(value or "").strip().lower()
    if transport in {"auto", "sse", "websocket"}:
        return transport
    return fallback


def _normalize_resolved_model(provider: str, model: Any) -> str:
    raw = str(model or "").strip()
    provider_name = str(provider or "").strip().lower()
    if provider_name == "openai_codex":
        lowered = raw.lower()
        if not raw or lowered.startswith("openai/") or lowered in {"gpt", "gpt-mini"}:
            return OPENAI_CODEX_DEFAULT_MODEL
        return raw
    if provider_name == "codex_cli":
        return raw or CODEX_CLI_DEFAULT_MODEL
    if provider_name == "antigravity_cli":
        return raw or ANTIGRAVITY_CLI_DEFAULT_MODEL
    return raw


def provider_definitions(settings: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return dict(_normalise_settings(settings).get("provider_definitions", {}) or {})


def list_providers(settings: Dict[str, Any]) -> List[str]:
    defs = provider_definitions(settings)
    return list(defs.keys())


def provider_label(settings: Dict[str, Any], provider: str) -> str:
    defs = provider_definitions(settings)
    spec = defs.get(str(provider or "").strip().lower(), {})
    return str(spec.get("label") or str(provider or "").strip() or "Provider")


def provider_kind(settings: Dict[str, Any], provider: str) -> str:
    defs = provider_definitions(settings)
    spec = defs.get(str(provider or "").strip().lower(), {})
    kind = str(spec.get("kind") or "").strip().lower()
    if kind in _VALID_PROVIDER_KINDS:
        return kind
    return "openai_compat"


def _provider_block(settings: Dict[str, Any], provider: str) -> Dict[str, Any]:
    block = settings.get(provider)
    if isinstance(block, dict):
        return dict(block)
    return {}


def _provider_api_key_env_names(spec: Dict[str, Any]) -> List[str]:
    """Return ordered API-key env var names, preferring explicit `api_key_env`."""
    raw = spec.get("api_key_env")
    if isinstance(raw, str):
        raw = [raw]
    names = [str(k).strip() for k in (raw or []) if str(k).strip()]
    if names:
        return names
    fallback = spec.get("env_keys")
    if isinstance(fallback, str):
        fallback = [fallback]
    return [str(k).strip() for k in (fallback or []) if str(k).strip()]


def _resolve_agent_vault_dir() -> Path:
    """Resolve the agent config/secret-store directory (~/.annolid), honoring test overrides."""
    if _SETTINGS_DIR != _DEFAULT_SETTINGS_DIR:
        return Path(_SETTINGS_DIR)
    if _SETTINGS_FILE.parent != _DEFAULT_SETTINGS_DIR:
        return _SETTINGS_FILE.parent
    return Path.home() / ".annolid"


def _camel_to_snake_segment(segment: str) -> str:
    text = str(segment or "").strip()
    if not text:
        return ""
    out: List[str] = []
    for idx, ch in enumerate(text):
        if ch.isupper() and idx > 0 and text[idx - 1] != "_":
            out.append("_")
        out.append(ch.lower())
    return "".join(out)


def _agent_vault_provider_candidates(provider: str) -> Tuple[str, ...]:
    norm = str(provider or "").strip().lower()
    if not norm:
        return ()
    alias_map: Dict[str, Tuple[str, ...]] = {
        "xai": ("xai", "grok"),
        "grok": ("grok", "xai"),
        "gemini": ("gemini", "google"),
        "google": ("google", "gemini"),
        "openai_compat": ("openai_compat", "custom"),
    }
    return alias_map.get(norm, (norm,))


def resolve_agent_vault_provider_defaults(
    provider: str,
    *,
    vault_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Resolve provider credentials/base_url/headers from agent config + Secret Vault.

    Reads ``config.json`` and (only when local secret refs exist for ``provider``)
    ``agent_secrets.json`` using pure stdlib without mutating ``os.environ``.
    """
    candidates = _agent_vault_provider_candidates(provider)
    if not candidates:
        return {}

    data_dir = Path(vault_dir) if vault_dir is not None else _resolve_agent_vault_dir()
    config_path = data_dir / "config.json"
    try:
        if not config_path.exists():
            return {}
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}

    providers_raw = raw.get("providers")
    matched_block: Dict[str, Any] = {}
    if isinstance(providers_raw, dict):
        by_snake = {
            _camel_to_snake_segment(str(k)): v
            for k, v in providers_raw.items()
            if isinstance(v, dict)
        }
        for cand in candidates:
            candidate_block = by_snake.get(cand)
            if isinstance(candidate_block, dict):
                matched_block = candidate_block
                break

    api_key = str(
        matched_block.get("api_key") or matched_block.get("apiKey") or ""
    ).strip()
    base_url = str(
        matched_block.get("api_base")
        or matched_block.get("apiBase")
        or matched_block.get("base_url")
        or matched_block.get("baseUrl")
        or ""
    ).strip()
    extra_headers: Dict[str, str] = {}
    raw_headers = (
        matched_block.get("extra_headers") or matched_block.get("extraHeaders") or {}
    )
    if isinstance(raw_headers, dict):
        for h_key, h_val in raw_headers.items():
            hk = str(h_key or "").strip()
            hv = str(h_val or "").strip()
            if hk and hv:
                extra_headers[hk] = hv

    # Resolve any secrets.refs targeting providers.<candidate>.*
    secrets_raw = raw.get("secrets")
    refs_raw = secrets_raw.get("refs") if isinstance(secrets_raw, dict) else None
    if isinstance(refs_raw, dict) and refs_raw:
        candidate_set = set(candidates)
        matching_refs: List[Tuple[List[str], Dict[str, Any]]] = []
        needs_local_store = False
        for ref_path, ref_spec in refs_raw.items():
            if not isinstance(ref_spec, dict):
                continue
            parts = [p for p in str(ref_path or "").split(".") if p]
            if len(parts) < 3:
                continue
            if _camel_to_snake_segment(parts[0]) != "providers":
                continue
            if _camel_to_snake_segment(parts[1]) not in candidate_set:
                continue
            src = str(ref_spec.get("source") or "env").strip().lower() or "env"
            if src in {"local", "store", "file"}:
                needs_local_store = True
            matching_refs.append((parts, ref_spec))

        secret_store: Dict[str, str] = {}
        if needs_local_store:
            store_path = data_dir / "agent_secrets.json"
            try:
                if store_path.exists():
                    loaded_store = json.loads(store_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_store, dict):
                        secret_store = {
                            str(k): str(v)
                            for k, v in loaded_store.items()
                            if str(k or "").strip() and v is not None
                        }
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                secret_store = {}

        for parts, ref_spec in matching_refs:
            src = str(ref_spec.get("source") or "env").strip().lower() or "env"
            ref_name = str(
                ref_spec.get("name")
                or ref_spec.get("key")
                or ref_spec.get("id")
                or ref_spec.get("secret_name")
                or ""
            ).strip()
            if not ref_name:
                continue
            resolved_val = ""
            if src == "env":
                if ref_name not in _SESSION_CLEARED_ENV_KEYS:
                    resolved_val = str(os.getenv(ref_name) or "").strip()
            elif src in {"local", "store", "file"}:
                resolved_val = str(secret_store.get(ref_name) or "").strip()
            if not resolved_val:
                continue

            field_key = _camel_to_snake_segment(parts[2])
            if field_key == "api_key":
                api_key = resolved_val
            elif field_key in {"api_base", "base_url"}:
                base_url = resolved_val
            elif field_key == "extra_headers" and len(parts) >= 4:
                header_name = ".".join(parts[3:]).strip()
                if header_name:
                    extra_headers[header_name] = resolved_val

    result: Dict[str, Any] = {}
    if api_key:
        result["api_key"] = api_key
    if base_url:
        result["base_url"] = base_url
    if extra_headers:
        result["extra_headers"] = extra_headers
    return result


def _inject_env_defaults(
    settings: Dict[str, Any], provider: str, params: Dict[str, Any]
) -> Dict[str, Any]:
    params = {k: v for k, v in params.items() if v not in (None, "")}
    p_kind = provider_kind(settings, provider)
    defs = provider_definitions(settings)
    spec = defs.get(provider, {})
    if p_kind == "ollama":
        if not params.get("host"):
            env_host = os.getenv("OLLAMA_HOST")
            if env_host:
                params["host"] = env_host
        return params

    if not params.get("api_key"):
        for env_name in _provider_api_key_env_names(spec):
            value = str(os.getenv(env_name) or "").strip()
            if value:
                params["api_key"] = value
                break
    if (
        provider == "openai"
        and not params.get("api_key")
        and "openrouter" in str(params.get("base_url") or "").lower()
    ):
        openrouter_key = str(os.getenv("OPENROUTER_API_KEY") or "").strip()
        if openrouter_key:
            params["api_key"] = openrouter_key
    if p_kind == "anthropic" and not params.get("api_key"):
        env_key = str(os.getenv("ANTHROPIC_API_KEY") or "").strip()
        if env_key:
            params["api_key"] = env_key
    if p_kind == "gemini" and not params.get("api_key"):
        env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if env_key:
            params["api_key"] = env_key

    if p_kind in {
        "openai_compat",
        "openai_codex",
        "anthropic",
        "gemini",
    } and not params.get("base_url"):
        env_base_url = str(spec.get("base_url_env") or "").strip()
        if env_base_url:
            value = str(os.getenv(env_base_url) or "").strip()
            if value:
                params["base_url"] = value

    # Consult unified Agent Config + Secret Vault when api_key, explicit base_url,
    # or extra_headers are missing from llm_settings.json and environment variables.
    vault_defaults = resolve_agent_vault_provider_defaults(provider)
    if vault_defaults:
        if not params.get("api_key") and vault_defaults.get("api_key"):
            params["api_key"] = str(vault_defaults["api_key"])
        if not params.get("base_url") and vault_defaults.get("base_url"):
            params["base_url"] = str(vault_defaults["base_url"])
        vault_headers = vault_defaults.get("extra_headers")
        if isinstance(vault_headers, dict) and vault_headers:
            existing_headers = (
                dict(params.get("extra_headers") or {})
                if isinstance(params.get("extra_headers"), dict)
                else {}
            )
            merged_headers = dict(vault_headers)
            merged_headers.update(existing_headers)
            params["extra_headers"] = merged_headers

    if p_kind in {
        "openai_compat",
        "openai_codex",
        "anthropic",
        "gemini",
    } and not params.get("base_url"):
        default_base = str(spec.get("base_url_default") or "").strip()
        if default_base:
            params["base_url"] = default_base
        elif p_kind == "gemini":
            params["base_url"] = DEFAULT_GEMINI_OPENAI_BASE_URL
    if p_kind == "openai_codex":
        params["transport"] = _normalize_openai_codex_transport(
            params.get("transport"),
            fallback=str(
                spec.get("transport_default") or _OPENAI_CODEX_DEFAULT_TRANSPORT
            ),
        )
    return params


def _parse_dotenv_file(path: Path) -> Dict[str, str]:
    try:
        if not path.exists():
            return {}
    except OSError:
        return {}
    out: Dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for raw_line in lines:
        line = str(raw_line or "").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export ") and len(line) > 7:
            line = line[7:].strip()
        key, value = line.split("=", 1)
        env_name = str(key).strip()
        if not env_name:
            continue
        parsed = str(value).strip()
        if len(parsed) >= 2 and parsed[0] == '"' and parsed[-1] == '"':
            try:
                decoded = json.loads(parsed)
                parsed = decoded if isinstance(decoded, str) else parsed[1:-1]
            except json.JSONDecodeError:
                parsed = parsed[1:-1]
        elif len(parsed) >= 2 and parsed[0] == "'" and parsed[-1] == "'":
            parsed = parsed[1:-1]
        out[env_name] = parsed
    return out


def clear_session_env_vars(keys: Iterable[str]) -> None:
    """Remove env vars for this process and suppress dotenv re-hydration."""
    for raw_key in keys:
        key = str(raw_key or "").strip()
        if not key:
            continue
        os.environ.pop(key, None)
        _SESSION_CLEARED_ENV_KEYS.add(key)


def mark_session_env_var_active(key: str) -> None:
    """Allow a previously session-cleared env var to be used again."""
    clean = str(key or "").strip()
    if clean:
        _SESSION_CLEARED_ENV_KEYS.discard(clean)


_CWD_DOTENV_ALLOWED_EXACT: frozenset[str] = frozenset(
    {
        "HF_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "OLLAMA_MODEL",
        "OPENAI_MODEL",
        "ANTHROPIC_MODEL",
        "GEMINI_MODEL",
    }
)


def _is_safe_cwd_dotenv_key(key: str) -> bool:
    upper = str(key or "").strip().upper()
    if not upper or upper.startswith("ANNOLID_"):
        return False
    if upper in _CWD_DOTENV_ALLOWED_EXACT:
        return True
    # Only allow standard provider API-key variables from untrusted CWD .env files;
    # block base URLs, proxies, linker/Python vars, and security toggles.
    return upper.endswith("_API_KEY") and not upper.startswith(
        ("AWS_", "AZURE_", "GCP_", "GOOGLE_CLOUD_")
    )


def _apply_env_files() -> None:
    # Global user ~/.annolid/.env always takes precedence over untrusted CWD .env.
    for key, value in _parse_dotenv_file(_GLOBAL_DOTENV_FILE).items():
        if key in _SESSION_CLEARED_ENV_KEYS:
            continue
        if key not in os.environ:
            os.environ[key] = value

    for key, value in _parse_dotenv_file(Path.cwd() / ".env").items():
        if key in _SESSION_CLEARED_ENV_KEYS:
            continue
        if not _is_safe_cwd_dotenv_key(key):
            continue
        if key not in os.environ:
            os.environ[key] = value


def _iter_inline_env(settings: Dict[str, Any]) -> List[Tuple[str, str]]:
    env_cfg = settings.get("env")
    if not isinstance(env_cfg, dict):
        return []
    pairs: List[Tuple[str, str]] = []
    for key, value in env_cfg.items():
        if key == "vars":
            continue
        env_name = str(key or "").strip()
        if env_name:
            pairs.append((env_name, str(value or "")))
    vars_cfg = env_cfg.get("vars")
    if isinstance(vars_cfg, dict):
        for key, value in vars_cfg.items():
            env_name = str(key or "").strip()
            if env_name:
                pairs.append((env_name, str(value or "")))
    return pairs


def _apply_inline_env(settings: Dict[str, Any]) -> None:
    for env_name, env_value in _iter_inline_env(settings):
        if env_name in _SESSION_CLEARED_ENV_KEYS or env_name in os.environ:
            continue
        if env_value:
            os.environ[env_name] = env_value


def _format_dotenv_value(value: str) -> str:
    text = str(value or "")
    if not text:
        return '""'
    if any(ch.isspace() for ch in text) or "#" in text or '"' in text or "\\" in text:
        return json.dumps(text)
    return text


def _atomic_write_private_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to `path` with mode 0o600 before replace."""
    atomic_write_private_text(
        path,
        text,
        encoding="utf-8",
        file_mode=_SETTINGS_FILE_MODE,
        dir_mode=_SETTINGS_DIR_MODE,
    )


def global_env_path() -> Path:
    """Return the global dotenv path used by Annolid for env fallbacks."""
    return _GLOBAL_DOTENV_FILE


def load_global_env_vars() -> Dict[str, str]:
    """Read key-value pairs persisted in ~/.annolid/.env."""
    return _parse_dotenv_file(_GLOBAL_DOTENV_FILE)


def persist_global_env_vars(values: Dict[str, str]) -> None:
    """
    Upsert environment variables into ~/.annolid/.env atomically with 0o600 mode.

    Existing keys are updated, unknown keys are appended, and empty keys/values
    are ignored.
    """
    filtered: Dict[str, str] = {}
    for raw_key, raw_value in dict(values or {}).items():
        key = str(raw_key or "").strip()
        value = str(raw_value or "").strip()
        if not key or not value:
            continue
        filtered[key] = value
    if not filtered:
        return

    for key in filtered:
        _SESSION_CLEARED_ENV_KEYS.discard(key)

    _ensure_secure_storage_permissions()
    existing = _parse_dotenv_file(_GLOBAL_DOTENV_FILE)
    merged = dict(existing)
    merged.update(filtered)
    lines = [f"{key}={_format_dotenv_value(merged[key])}" for key in sorted(merged)]
    _atomic_write_private_text(_GLOBAL_DOTENV_FILE, "\n".join(lines) + "\n")


def remove_global_env_vars(keys: Iterable[str]) -> bool:
    """Atomically remove one or more keys from ~/.annolid/.env if present."""
    targets = {str(key or "").strip() for key in keys if str(key or "").strip()}
    if not targets:
        return False
    existing = _parse_dotenv_file(_GLOBAL_DOTENV_FILE)
    if not any(key in existing for key in targets):
        return False
    remaining = {k: v for k, v in existing.items() if k not in targets}
    if not remaining:
        _atomic_write_private_text(_GLOBAL_DOTENV_FILE, "")
        return True
    lines = [
        f"{key}={_format_dotenv_value(remaining[key])}" for key in sorted(remaining)
    ]
    _atomic_write_private_text(_GLOBAL_DOTENV_FILE, "\n".join(lines) + "\n")
    return True


def load_llm_settings() -> Dict[str, Any]:
    """Load saved LLM settings, falling back to defaults when unavailable."""
    _apply_env_files()
    settings = deepcopy(_build_default_settings())
    try:
        _ensure_secure_storage_permissions()
        settings_exists = _SETTINGS_FILE.exists()
    except OSError:
        normalized = _normalise_settings(settings)
        _apply_inline_env(normalized)
        return deepcopy(normalized)
    if not settings_exists:
        normalized = _normalise_settings(settings)
        _apply_inline_env(normalized)
        return deepcopy(normalized)

    try:
        with _SETTINGS_FILE.open("r", encoding="utf-8") as fh:
            persisted = json.load(fh)
    except (json.JSONDecodeError, OSError):
        normalized = _normalise_settings(settings)
        _apply_inline_env(normalized)
        return deepcopy(normalized)

    if not isinstance(persisted, dict):
        normalized = _normalise_settings(settings)
        _apply_inline_env(normalized)
        return deepcopy(normalized)
    persisted = _migrate_settings(persisted)
    merged = _deep_update(settings, persisted)
    normalized = _normalise_settings(merged)
    _apply_inline_env(normalized)
    return normalized


def save_llm_settings(settings: Dict[str, Any]) -> None:
    """Persist LLM settings to disk atomically with secrets scrubbed."""

    sanitized = scrub_secrets_for_persistence(settings)
    _ensure_secure_storage_permissions()
    serialized = json.dumps(sanitized, indent=2) + "\n"
    _atomic_write_private_text(_SETTINGS_FILE, serialized)


def settings_path() -> Path:
    """Return the absolute path to the stored settings file."""
    return _SETTINGS_FILE


def _secure_path_permissions(path: Path, mode: int) -> None:
    try:
        if path.exists():
            os.chmod(path, mode)
    except OSError:
        return


def _ensure_secure_storage_permissions() -> None:
    _SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    _secure_path_permissions(_SETTINGS_DIR, _SETTINGS_DIR_MODE)
    _secure_path_permissions(_SETTINGS_FILE, _SETTINGS_FILE_MODE)


def _scrub_secrets_recursive(data: Any) -> Any:
    if isinstance(data, dict):
        cleaned: Dict[str, Any] = {}
        for key, value in data.items():
            key_text = str(key or "").strip().lower()
            if key_text in _SAFE_METADATA_KEYS:
                cleaned[key] = _scrub_secrets_recursive(value)
                continue
            if key_text in _SECRET_KEY_NAMES or any(
                marker in key_text for marker in _SECRET_KEY_MARKERS
            ):
                continue
            cleaned[key] = _scrub_secrets_recursive(value)
        return cleaned
    if isinstance(data, list):
        return [_scrub_secrets_recursive(item) for item in data]
    return data


def scrub_secrets_for_persistence(settings: Dict[str, Any]) -> Dict[str, Any]:
    """Return a deep-copied settings payload with secret/token fields removed."""
    payload = deepcopy(settings)
    cleaned = _scrub_secrets_recursive(payload)
    if isinstance(cleaned, dict):
        return cleaned
    return {}


def has_provider_api_key(
    settings: Dict[str, Any],
    provider: str,
    *,
    include_agent_vault: bool = False,
) -> bool:
    provider_key = str(provider or "").strip().lower()
    block = _provider_block(settings, provider_key)
    if isinstance(block, dict):
        value = str(block.get("api_key") or "").strip()
        if value:
            return True
    defs = provider_definitions(settings)
    spec = defs.get(provider_key, {})
    for env_name in _provider_api_key_env_names(spec):
        if bool(str(os.getenv(env_name) or "").strip()):
            return True
    p_kind = provider_kind(settings, provider_key)
    if p_kind == "anthropic" and str(os.getenv("ANTHROPIC_API_KEY") or "").strip():
        return True
    if p_kind == "gemini" and (
        str(os.getenv("GEMINI_API_KEY") or "").strip()
        or str(os.getenv("GOOGLE_API_KEY") or "").strip()
    ):
        return True
    if provider_key == "openai":
        base_url = str(block.get("base_url") or "").lower()
        if "openrouter" in base_url:
            return bool(str(os.getenv("OPENROUTER_API_KEY") or "").strip())
    if include_agent_vault:
        vault_defaults = resolve_agent_vault_provider_defaults(provider_key)
        if str(vault_defaults.get("api_key") or "").strip():
            return True
    return False


def default_settings() -> Dict[str, Any]:
    """Return a copy of the default settings."""
    _apply_env_files()
    defaults = _normalise_settings(_build_default_settings())
    _apply_inline_env(defaults)
    return deepcopy(defaults)


def detect_openai_codex_auth_state(
    token_getter: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """Return non-secret local Codex auth metadata for UI/status use."""
    checked_at = datetime.now(timezone.utc).isoformat()
    if token_getter is None:
        if importlib.util.find_spec("oauth_cli_kit") is None:
            return {
                "authenticated": False,
                "mode": "oauth_cli_kit",
                "checked_at": checked_at,
                "error": "oauth_cli_kit_not_installed",
            }
        try:
            from oauth_cli_kit import get_token as get_codex_token  # type: ignore
        except Exception:
            return {
                "authenticated": False,
                "mode": "oauth_cli_kit",
                "checked_at": checked_at,
                "error": "oauth_cli_kit_unavailable",
            }
        token_getter = get_codex_token

    try:
        token = token_getter()
    except Exception as exc:
        return {
            "authenticated": False,
            "mode": "oauth_cli_kit",
            "checked_at": checked_at,
            "error": str(exc).strip() or "token_lookup_failed",
        }

    account_id = str(getattr(token, "account_id", "") or "").strip()
    has_access = bool(str(getattr(token, "access", "") or "").strip())
    state: Dict[str, Any] = {
        "authenticated": bool(account_id and has_access),
        "mode": "oauth_cli_kit",
        "checked_at": checked_at,
    }
    if account_id:
        state["account_id_suffix"] = account_id[-6:]
    return state


def resolve_llm_config(
    profile: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    persist: bool = True,
    reasoning_effort: Optional[str] = None,
) -> LLMConfig:
    """
    Resolve the effective LLM configuration for a given profile/provider/model triple.

    If a model is not supplied, the resolution order is:
        1. A profile-specific override (if a profile is provided).
        2. The last used model for the resolved provider.
        3. The provider's preferred_models list.
        4. A global fallback for the provider.
    """
    settings = load_llm_settings()
    profiles = settings.get("profiles", {})
    profile_settings = profiles.get(profile or "", {})
    agent_defaults = dict(settings.get("agent") or {})

    resolved_provider = (
        provider
        or profile_settings.get("provider")
        or settings.get("provider")
        or "ollama"
    )

    provider_block = _provider_block(settings, resolved_provider)
    provider_block = _inject_env_defaults(settings, resolved_provider, provider_block)

    resolved_effort = ""
    for candidate in (
        reasoning_effort,
        profile_settings.get("reasoning_effort"),
        provider_block.get("reasoning_effort"),
        agent_defaults.get("reasoning_effort"),
    ):
        normalized = normalize_reasoning_effort(candidate)
        if normalized:
            resolved_effort = normalized
            break
    if resolved_effort:
        provider_block["reasoning_effort"] = resolved_effort
    else:
        provider_block.pop("reasoning_effort", None)

    last_models = settings.get("last_models", {})
    resolved_model = (
        model or last_models.get(resolved_provider) or profile_settings.get("model")
    )

    if not resolved_model:
        preferred = provider_block.get("preferred_models") or []
        if preferred:
            resolved_model = preferred[0]

    if not resolved_model:
        resolved_model = _fallback_model_for(resolved_provider)
    resolved_model = _normalize_resolved_model(resolved_provider, resolved_model)

    if not resolved_model:
        raise ValueError(
            f"No model configured for provider '{resolved_provider}'. "
            "Update the AI Model Settings dialog to continue."
        )

    if persist:
        last_models = settings.setdefault("last_models", {})
        if last_models.get(resolved_provider) != resolved_model:
            last_models[resolved_provider] = resolved_model
            save_llm_settings(settings)

    return LLMConfig(
        provider=resolved_provider,
        model=resolved_model,
        profile=profile,
        params=provider_block,
    )


def resolve_agent_runtime_config(profile: Optional[str] = None) -> AgentRuntimeConfig:
    """
    Resolve agent runtime defaults, allowing profile-level overrides.

    This keeps settings backward-compatible while exposing a typed view for loop code.
    """
    settings = load_llm_settings()
    agent_defaults = dict(settings.get("agent") or {})
    profile_cfg = dict((settings.get("profiles") or {}).get(profile or "", {}) or {})

    def _as_int(value: Any, fallback: int, minimum: int) -> int:
        if isinstance(value, bool):
            return max(minimum, fallback)
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = fallback
        return max(minimum, parsed)

    def _as_float(value: Any, fallback: float, minimum: float, maximum: float) -> float:
        if isinstance(value, bool):
            return min(maximum, max(minimum, fallback))
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            parsed = fallback
        if not math.isfinite(parsed):
            parsed = fallback
        return min(maximum, max(minimum, parsed))

    temperature = _as_float(
        profile_cfg.get("temperature", agent_defaults.get("temperature", 0.7)),
        0.7,
        0.0,
        2.0,
    )
    max_tool_iterations = _as_int(
        profile_cfg.get(
            "max_tool_iterations",
            profile_cfg.get(
                "max_iterations", agent_defaults.get("max_tool_iterations", 24)
            ),
        ),
        24,
        1,
    )
    max_history_messages = _as_int(
        profile_cfg.get(
            "max_history_messages", agent_defaults.get("max_history_messages", 24)
        ),
        24,
        2,
    )
    memory_window = _as_int(
        profile_cfg.get("memory_window", agent_defaults.get("memory_window", 50)),
        50,
        4,
    )
    return AgentRuntimeConfig(
        temperature=temperature,
        max_tool_iterations=max_tool_iterations,
        max_history_messages=max_history_messages,
        memory_window=memory_window,
    )


def update_last_model(provider: str, model: str) -> None:
    """Record the most recently used model for a provider."""
    settings = load_llm_settings()
    last_models = settings.setdefault("last_models", {})
    if last_models.get(provider) == model:
        return
    last_models[provider] = model
    save_llm_settings(settings)


def ensure_provider_env(config: LLMConfig) -> None:
    """Apply environment variables required by third-party SDKs."""
    settings = load_llm_settings()
    p_kind = provider_kind(settings, config.provider)
    defs = provider_definitions(settings)
    spec = defs.get(config.provider, {})
    if p_kind == "ollama":
        host = config.params.get("host")
        if host:
            mark_session_env_var_active("OLLAMA_HOST")
            os.environ["OLLAMA_HOST"] = host
    elif p_kind in {"openai_compat", "openai_codex"}:
        api_key = config.params.get("api_key")
        env_vars = spec.get("api_key_env", [])
        if isinstance(env_vars, str):
            env_vars = [env_vars]
        if not isinstance(env_vars, list):
            env_vars = []
        if api_key:
            for env_name in env_vars:
                env_key = str(env_name or "").strip()
                if env_key:
                    mark_session_env_var_active(env_key)
                    os.environ[env_key] = str(api_key)
        base_url = config.params.get("base_url")
        base_env = str(spec.get("base_url_env") or "").strip()
        if base_url and base_env:
            mark_session_env_var_active(base_env)
            os.environ[base_env] = str(base_url)
        if base_url and config.provider == "openai":
            mark_session_env_var_active("OPENAI_BASE_URL")
            os.environ["OPENAI_BASE_URL"] = str(base_url)
    elif p_kind == "anthropic":
        api_key = config.params.get("api_key")
        if api_key:
            mark_session_env_var_active("ANTHROPIC_API_KEY")
            os.environ["ANTHROPIC_API_KEY"] = str(api_key)
        base_url = config.params.get("base_url")
        if base_url:
            mark_session_env_var_active("ANTHROPIC_BASE_URL")
            os.environ["ANTHROPIC_BASE_URL"] = str(base_url)
    elif p_kind == "gemini":
        api_key = config.params.get("api_key")
        if api_key:
            mark_session_env_var_active("GOOGLE_API_KEY")
            mark_session_env_var_active("GEMINI_API_KEY")
            os.environ["GOOGLE_API_KEY"] = api_key
            os.environ["GEMINI_API_KEY"] = api_key


def fetch_available_models(provider: str) -> List[str]:
    """
    Fetch available models for the provider using local/system settings.

    Ollama queries the local server, while other providers return preferred presets.
    """
    settings = load_llm_settings()
    provider_block = _provider_block(settings, provider)
    kind = provider_kind(settings, provider)

    if kind == "ollama":
        host = str(provider_block.get("host") or "").strip()
        try:
            import ollama  # type: ignore

            client_factory = getattr(ollama, "Client", None)
            if host and callable(client_factory):
                response = client_factory(host=host).list()
            else:
                prev_host = os.environ.get("OLLAMA_HOST")
                if host:
                    os.environ["OLLAMA_HOST"] = host
                try:
                    response = ollama.list()
                finally:
                    if host and prev_host is not None:
                        os.environ["OLLAMA_HOST"] = prev_host
                    elif host:
                        os.environ.pop("OLLAMA_HOST", None)
        except Exception:
            fallback = _fallback_model_for(provider) or _fallback_model_for("ollama")
            return provider_block.get("preferred_models", []) or [fallback]

        models = extract_ollama_model_names(response)
        return models or provider_block.get("preferred_models", [])

    return provider_block.get("preferred_models", [])


__all__ = [
    "ANTIGRAVITY_CLI_DEFAULT_MODEL",
    "AgentRuntimeConfig",
    "CODEX_CLI_DEFAULT_MODEL",
    "DEFAULT_GEMINI_OPENAI_BASE_URL",
    "LLMConfig",
    "OPENAI_CODEX_DEFAULT_MODEL",
    "SUPPORTED_REASONING_EFFORTS",
    "clear_session_env_vars",
    "default_settings",
    "detect_openai_codex_auth_state",
    "ensure_provider_env",
    "extract_ollama_model_names",
    "fetch_available_models",
    "get_provider_presets",
    "global_env_path",
    "has_provider_api_key",
    "inspect_provider_credential_status",
    "list_providers",
    "load_global_env_vars",
    "load_llm_settings",
    "mark_session_env_var_active",
    "normalize_reasoning_effort",
    "persist_global_env_vars",
    "provider_definitions",
    "provider_kind",
    "provider_label",
    "remove_global_env_vars",
    "resolve_agent_runtime_config",
    "resolve_agent_vault_provider_defaults",
    "resolve_llm_config",
    "save_llm_settings",
    "scrub_secrets_for_persistence",
    "settings_path",
    "update_last_model",
]
