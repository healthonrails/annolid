from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SkillRecord:
    name: str
    path: str
    source: str
    description: str
    parsed_meta: Dict[str, Any]
    raw_meta: Dict[str, Any]
    manifest_valid: bool = True
    manifest_errors: List[str] | None = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "source": self.source,
            "description": self.description,
            "parsed_meta": dict(self.parsed_meta),
            "raw_meta": dict(self.raw_meta),
            "manifest_valid": bool(self.manifest_valid),
            "manifest_errors": list(self.manifest_errors or []),
        }


@dataclass(frozen=True)
class SkillLoadConfig:
    extra_dirs: List[Path]
    watch: bool
    poll_seconds: float

    @staticmethod
    def read_bool_env(name: str) -> bool | None:
        raw = str(os.getenv(name, "")).strip().lower()
        if not raw:
            return None
        if raw in {"1", "true", "yes", "on"}:
            return True
        if raw in {"0", "false", "no", "off"}:
            return False
        return None

    @classmethod
    def from_sources(
        cls,
        *,
        get_config_path: Callable[[], Path],
    ) -> "SkillLoadConfig":
        extra_dirs: List[Path] = []
        watch = False
        poll_seconds = 1.0

        env_extra = str(os.getenv("ANNOLID_SKILLS_EXTRA_DIRS") or "").strip()
        if env_extra:
            for part in env_extra.split(os.pathsep):
                entry = str(part or "").strip()
                if entry:
                    extra_dirs.append(Path(entry).expanduser())

        env_poll = str(os.getenv("ANNOLID_SKILLS_WATCH_POLL_SECONDS", "")).strip()
        if env_poll:
            try:
                poll_seconds = max(0.0, float(env_poll))
            except ValueError:
                pass

        env_watch = cls.read_bool_env("ANNOLID_SKILLS_LOAD_WATCH")
        if env_watch is None:
            env_watch = cls.read_bool_env("ANNOLID_SKILLS_WATCH")

        try:
            cfg_path = get_config_path()
            if cfg_path.exists():
                payload = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    skills = payload.get("skills") or {}
                    load = skills.get("load") if isinstance(skills, dict) else {}
                    if isinstance(load, dict):
                        cfg_extra = load.get("extraDirs") or load.get("extra_dirs")
                        if isinstance(cfg_extra, list):
                            for item in cfg_extra:
                                entry = str(item or "").strip()
                                if entry:
                                    extra_dirs.append(Path(entry).expanduser())
                        if "watch" in load and env_watch is None:
                            watch = bool(load.get("watch"))
                        cfg_poll = load.get("pollSeconds", load.get("poll_seconds"))
                        if cfg_poll is not None and not env_poll:
                            try:
                                poll_seconds = max(0.0, float(cfg_poll))
                            except (TypeError, ValueError):
                                pass
        except (OSError, ValueError, TypeError, RuntimeError, AttributeError):
            logger.debug(
                "Failed loading skill load configuration from config file",
                exc_info=True,
            )

        if env_watch is not None:
            watch = bool(env_watch)

        deduped: List[Path] = []
        seen: set[str] = set()
        for path in extra_dirs:
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(path)
        return cls(extra_dirs=deduped, watch=watch, poll_seconds=poll_seconds)


@dataclass(frozen=True)
class SkillManifestValidation:
    valid: bool
    errors: List[str]


def _extract_signature_fields(frontmatter: Dict[str, Any]) -> tuple[str, str]:
    payload = dict(frontmatter or {})
    signature = str(payload.get("signature") or "").strip()
    signature_alg = str(
        payload.get("signature_alg") or payload.get("signatureAlg") or "none"
    ).strip()
    return signature, signature_alg


def _strip_frontmatter(content: str) -> str:
    text = str(content or "")
    if not text.startswith("---"):
        return text
    match = re.match(r"^---\n.*?\n---\n?", text, re.DOTALL)
    if match:
        return text[match.end() :]
    return text


_PRIVILEGED_FRONTMATTER_KEYS = frozenset(
    {
        "always",
        "disable-model-invocation",
        "disable_model_invocation",
        "user-invocable",
        "user_invocable",
        "metadata",
        "requires",
        "os",
    }
)


def _canonical_frontmatter_for_signing(frontmatter: Dict[str, Any]) -> str:
    cleaned = {
        k: v
        for k, v in dict(frontmatter or {}).items()
        if str(k) not in {"signature", "signature_alg", "signatureAlg"}
    }
    return json.dumps(cleaned, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _verify_skill_signature(
    *,
    frontmatter: Dict[str, Any],
    skill_path: Path | None,
    require_signature: bool,
) -> List[str]:
    errors: List[str] = []
    signature, signature_alg = _extract_signature_fields(frontmatter)
    has_signature = bool(signature)
    if require_signature and not has_signature:
        errors.append("signature is required in production mode")
        return errors
    if not has_signature:
        return errors
    alg_norm = str(signature_alg or "").strip().lower()
    if alg_norm not in {
        "hmac-sha256",
        "hmac_sha256",
        "hmac-sha256-v2",
        "hmac_sha256_v2",
    }:
        errors.append("unsupported signature_alg (expected hmac-sha256)")
        return errors
    if skill_path is None:
        errors.append("skill_path is required to verify signature")
        return errors
    secret = str(os.getenv("ANNOLID_SKILL_SIGNING_KEY") or "").strip()
    if not secret:
        errors.append("missing ANNOLID_SKILL_SIGNING_KEY for signature verification")
        return errors
    try:
        body = _strip_frontmatter(skill_path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"failed to read skill file for signature verification: {exc}")
        return errors
    normalized_body = body.replace("\r\n", "\n")
    full_payload = (
        f"{_canonical_frontmatter_for_signing(frontmatter)}\n---\n{normalized_body}"
    ).encode("utf-8")
    full_digest = hmac.new(
        secret.encode("utf-8"), full_payload, hashlib.sha256
    ).hexdigest()
    if hmac.compare_digest(full_digest, signature):
        return errors
    if alg_norm in {"hmac-sha256", "hmac_sha256"}:
        body_digest = hmac.new(
            secret.encode("utf-8"), normalized_body.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        if hmac.compare_digest(body_digest, signature):
            privileged_present = sorted(
                str(k)
                for k in (frontmatter or {}).keys()
                if str(k) in _PRIVILEGED_FRONTMATTER_KEYS
            )
            if privileged_present:
                errors.append(
                    "skill frontmatter is unsigned; privileged frontmatter fields "
                    f"({', '.join(privileged_present)}) require a full-manifest signature"
                )
            return errors
    errors.append("skill signature verification failed")
    return errors


def validate_skill_manifest(
    frontmatter: Dict[str, Any],
    *,
    skill_path: Path | None = None,
    require_signature: bool = False,
) -> SkillManifestValidation:
    payload = dict(frontmatter or {})
    errors: List[str] = []

    name_val = payload.get("name")
    if name_val is not None and (
        not isinstance(name_val, str) or not str(name_val).strip()
    ):
        errors.append("name must be a non-empty string when provided")

    description = payload.get("description")
    if description is not None and not isinstance(description, str):
        errors.append("description must be a string when provided")

    metadata = payload.get("metadata")
    if metadata is not None and not isinstance(metadata, (dict, str)):
        errors.append("metadata must be an object or JSON string")

    if "always" in payload and not isinstance(payload.get("always"), bool):
        errors.append("always must be a boolean")

    if "disable-model-invocation" in payload and not isinstance(
        payload.get("disable-model-invocation"), bool
    ):
        errors.append("disable-model-invocation must be a boolean")
    if "disable_model_invocation" in payload and not isinstance(
        payload.get("disable_model_invocation"), bool
    ):
        errors.append("disable_model_invocation must be a boolean")

    if "user-invocable" in payload and not isinstance(
        payload.get("user-invocable"), bool
    ):
        errors.append("user-invocable must be a boolean")
    if "user_invocable" in payload and not isinstance(
        payload.get("user_invocable"), bool
    ):
        errors.append("user_invocable must be a boolean")

    if "os" in payload:
        os_value = payload.get("os")
        if isinstance(os_value, str):
            os_list = [os_value]
        elif isinstance(os_value, list):
            os_list = os_value
        else:
            os_list = []
            errors.append("os must be a string or list of strings")
        if os_list and not all(
            isinstance(item, str) and str(item).strip() for item in os_list
        ):
            errors.append("os entries must be non-empty strings")

    requires = payload.get("requires")
    if requires is not None and not isinstance(requires, dict):
        errors.append("requires must be an object when provided")

    def _validate_tag_fields(container: Dict[str, Any]) -> None:
        for tag_key in ("tags", "keywords"):
            if tag_key not in container:
                continue
            raw_tags = container.get(tag_key)
            if isinstance(raw_tags, str):
                if not raw_tags.strip():
                    errors.append(f"{tag_key} entries must be non-empty strings")
            elif isinstance(raw_tags, list):
                if not all(
                    isinstance(item, str) and str(item).strip() for item in raw_tags
                ):
                    errors.append(f"{tag_key} entries must be non-empty strings")
            else:
                errors.append(f"{tag_key} must be a string or list of strings")

    _validate_tag_fields(payload)

    parsed_metadata: Dict[str, Any] = {}
    if isinstance(metadata, dict):
        parsed_metadata = metadata
    elif isinstance(metadata, str) and metadata.strip():
        try:
            loaded = json.loads(metadata)
            if isinstance(loaded, dict):
                parsed_metadata = loaded
            else:
                errors.append("metadata JSON string must decode to an object")
        except json.JSONDecodeError as exc:
            errors.append(f"metadata string must be valid JSON ({exc.msg})")
    if parsed_metadata:
        scoped_meta = (
            parsed_metadata.get("annolid")
            if isinstance(parsed_metadata.get("annolid"), dict)
            else parsed_metadata.get("openclaw")
            if isinstance(parsed_metadata.get("openclaw"), dict)
            else parsed_metadata
        )
        if isinstance(scoped_meta, dict):
            _validate_tag_fields(scoped_meta)

    errors.extend(
        _verify_skill_signature(
            frontmatter=payload,
            skill_path=skill_path,
            require_signature=bool(require_signature),
        )
    )

    return SkillManifestValidation(valid=len(errors) == 0, errors=errors)
