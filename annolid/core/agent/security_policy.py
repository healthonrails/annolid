from __future__ import annotations

import hmac
import os

from annolid.infrastructure.docker_runtime import (
    DEFAULT_SANDBOX_CONTAINER_IMAGE,
    is_digest_pinned_container_image,
)


def _read_bool_env(name: str) -> bool | None:
    raw = str(os.getenv(name, "")).strip().lower()
    if not raw:
        return None
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return None


def is_production_mode() -> bool:
    explicit = _read_bool_env("ANNOLID_PRODUCTION_MODE")
    if explicit is not None:
        return bool(explicit)
    env_name = str(os.getenv("ANNOLID_ENV", "")).strip().lower()
    return env_name in {"prod", "production"}


def require_signed_updates() -> bool:
    explicit = _read_bool_env("ANNOLID_REQUIRE_SIGNED_UPDATES")
    if explicit is not None:
        return bool(explicit)
    return is_production_mode()


def require_signed_skills() -> bool:
    explicit = _read_bool_env("ANNOLID_REQUIRE_SIGNED_SKILLS")
    if explicit is not None:
        return bool(explicit)
    return is_production_mode()


def bot_update_requires_operator_consent() -> bool:
    explicit = _read_bool_env("ANNOLID_BOT_UPDATE_REQUIRE_CONSENT")
    if explicit is not None:
        return bool(explicit)
    return True


def operator_consent_phrase() -> str:
    return (
        str(os.getenv("ANNOLID_OPERATOR_UPDATE_CONSENT_PHRASE", "")).strip()
        or "APPROVE_ANNOLID_CORE_UPDATE"
    )


def has_operator_consent(value: str) -> bool:
    return hmac.compare_digest(str(value or "").strip(), operator_consent_phrase())


__all__ = [
    "DEFAULT_SANDBOX_CONTAINER_IMAGE",
    "bot_update_requires_operator_consent",
    "has_operator_consent",
    "is_digest_pinned_container_image",
    "is_production_mode",
    "operator_consent_phrase",
    "require_signed_skills",
    "require_signed_updates",
]
