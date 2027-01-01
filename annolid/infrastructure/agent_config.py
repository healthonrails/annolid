"""Infrastructure wrappers for agent config persistence."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from annolid.core.agent.config import (
    get_config_path as _get_config_path,
    load_config as _load_config,
    save_config as _save_config,
)


def get_agent_config_path() -> Path:
    return _get_config_path()


def load_agent_config(config_path: Path | None = None) -> Any:
    return _load_config(config_path)


def save_agent_config(config: Any, config_path: Path | None = None) -> None:
    _save_config(config, config_path)


def save_agent_secret_ref_on_config(
    config: Any,
    *,
    path: str,
    value: str,
    store_path: Path | None = None,
) -> None:
    """Persist a secret value in the local Secret Vault and attach its config ref.

    Keeps the secret out of plaintext ``config.json`` (since ``save_config``
    automatically scrubs ref-backed paths) while ensuring GUI edits to
    already-referenced secrets update the local secret store instead of being
    silently dropped on save.
    """
    from annolid.core.agent.config.secrets import (
        SecretRefConfig,
        SecretsConfig,
        canonical_secret_path,
        load_secret_store,
        save_secret_store,
    )

    if config is None:
        return
    clean_path = canonical_secret_path(path)
    if not clean_path:
        return

    secrets_cfg = getattr(config, "secrets", None)
    if secrets_cfg is None:
        if not hasattr(config, "to_dict"):
            return
        secrets_cfg = SecretsConfig()
        setattr(config, "secrets", secrets_cfg)
    refs = getattr(secrets_cfg, "refs", None)
    if not isinstance(refs, dict):
        refs = {}
        setattr(secrets_cfg, "refs", refs)

    matched_keys = [
        key
        for key in list(refs.keys())
        if str(key) == path or canonical_secret_path(str(key)) == clean_path
    ]
    existing_ref = refs.get(matched_keys[0]) if matched_keys else None

    clean_value = str(value or "").strip()
    if not clean_value:
        if existing_ref is not None:
            existing_src = (
                str(getattr(existing_ref, "source", "") or "").strip().lower()
            )
            existing_name = str(getattr(existing_ref, "name", "") or "").strip()
            if existing_src in {"local", "store", "file"} and existing_name:
                store = load_secret_store(store_path)
                if existing_name in store:
                    store.pop(existing_name, None)
                    save_secret_store(store, store_path)
        for key in matched_keys:
            refs.pop(key, None)
        return

    # If already env-backed and unchanged from the live environment variable,
    # preserve the env reference cleanly without copying the value to disk.
    if existing_ref is not None:
        existing_src = str(getattr(existing_ref, "source", "") or "").strip().lower()
        existing_name = str(getattr(existing_ref, "name", "") or "").strip()
        if (
            existing_src == "env"
            and existing_name
            and str(os.getenv(existing_name) or "").strip() == clean_value
        ):
            return

    secret_name = clean_path
    if existing_ref is not None:
        existing_src = str(getattr(existing_ref, "source", "") or "").strip().lower()
        existing_name = str(getattr(existing_ref, "name", "") or "").strip()
        if existing_src in {"local", "store", "file"} and existing_name:
            secret_name = existing_name

    store = load_secret_store(store_path)
    store[secret_name] = clean_value
    save_secret_store(store, store_path)

    for key in matched_keys:
        if key != clean_path:
            refs.pop(key, None)
    refs[clean_path] = SecretRefConfig(source="local", name=secret_name)


__all__ = [
    "get_agent_config_path",
    "load_agent_config",
    "save_agent_config",
    "save_agent_secret_ref_on_config",
]
