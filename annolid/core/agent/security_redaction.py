"""Unified stdlib-only secret detection and redaction guard for Annolid Bot.

Enforces a strict Vault-vs-Memory boundary so API keys, bearer tokens, private
keys, basic-auth URLs, sensitive URL query parameters, and known Secret Vault
values never leak into logs, session transcripts, MEMORY.md, HISTORY.md,
DREAMS.md, routines, or generated skills.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

__all__ = [
    "SecretRedactionFilter",
    "contains_secret",
    "detect_secret_categories",
    "redact_secrets",
    "redact_url_query_secrets",
    "redact_with_vault_secrets",
]

_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "auth",
        "auth_token",
        "client_secret",
        "key",
        "passwd",
        "password",
        "refresh_token",
        "secret",
        "sig",
        "signature",
        "token",
    }
)

# Each entry is (category, compiled_pattern, template_with_{repl}).
_SECRET_RULES: Tuple[Tuple[str, re.Pattern[str], str], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?"
            r"-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "{repl}",
    ),
    (
        "private_key",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
        "{repl}",
    ),
    (
        "authorization_header",
        re.compile(
            r"(?i)\b(authorization)\b(\s*[:=]\s*)(?:(?:bearer|basic)\s+)?"
            r"([^\s,;\"']+)"
        ),
        r"\1\2{repl}",
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\b(bearer\s+)([A-Za-z0-9._~+/=-]{8,})"),
        r"\1{repl}",
    ),
    (
        "provider_api_key",
        re.compile(
            r"(?i)\b(?:sk-(?:ant-|proj-|svcacct-|or-)?|nvapi-|gsk_|xai-)"
            r"[a-z0-9_-]{12,}\b"
        ),
        "{repl}",
    ),
    (
        "github_token",
        re.compile(
            r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}|"
            r"github_pat_[A-Za-z0-9_]{20,})\b"
        ),
        "{repl}",
    ),
    (
        "google_api_key",
        re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
        "{repl}",
    ),
    (
        "aws_access_key",
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "{repl}",
    ),
    (
        "slack_token",
        re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{12,}\b"),
        "{repl}",
    ),
    (
        "url_query_secret",
        re.compile(
            r"(?i)([?&](?:api[_-]?key|access[_-]?token|refresh[_-]?token|"
            r"client[_-]?secret|auth[_-]?token|token|key|secret|password|auth)=)"
            r"([^&#\s]+)"
        ),
        r"\1{repl}",
    ),
    (
        "url_userinfo",
        re.compile(
            r"(?i)((?:https?|rtsp|rtsps|postgres(?:ql)?|mysql|redis|mongodb)://"
            r"[^:/\s@]+:)([^@\s/]+)(@)"
        ),
        r"\1{repl}\3",
    ),
    (
        "credential_assignment",
        re.compile(
            r"(?i)\b([A-Z0-9_]*(?:api[_ -]?key(?:\s+provided)?|"
            r"access[_ -]?token|refresh[_ -]?token|client[_ -]?secret|"
            r"app[_ -]?secret|private[_ -]?key|signing[_ -]?key|"
            r"password|passwd|secret))\b"
            r"(\s*[:=]\s*)[\"']?([^\s,;\"'&#]+)"
        ),
        r"\1\2{repl}",
    ),
)

_ALREADY_REDACTED_MARKERS = frozenset(
    {
        "<redacted>",
        "[redacted]",
        "[redacted_api_key]",
        "[redacted_token]",
        "[redacted_pass]",
        "[redacted_gh_token]",
        "[redacted_google_key]",
        "[redacted_aws_key]",
        "***",
    }
)


def _normalize_extra_secrets(extra_secrets: Optional[Iterable[str]]) -> List[str]:
    if not extra_secrets:
        return []
    unique = {
        str(val).strip()
        for val in extra_secrets
        if val is not None and len(str(val).strip()) >= 8
    }
    return sorted(unique, key=len, reverse=True)


def detect_secret_categories(
    text: Any,
    *,
    extra_secrets: Optional[Iterable[str]] = None,
) -> List[str]:
    """Return sorted secret categories detected in *text*."""
    raw = str(text or "")
    if not raw:
        return []
    categories: set[str] = set()
    for category, pattern, _tmpl in _SECRET_RULES:
        for match in pattern.finditer(raw):
            groups = match.groups()
            candidate = groups[-1] if groups else match.group(0)
            if str(candidate or "").strip().lower() in _ALREADY_REDACTED_MARKERS:
                continue
            categories.add(category)
            break
    for secret_val in _normalize_extra_secrets(extra_secrets):
        if secret_val in raw:
            categories.add("vault_secret")
            break
    return sorted(categories)


def contains_secret(
    text: Any,
    *,
    extra_secrets: Optional[Iterable[str]] = None,
) -> bool:
    """Return True if *text* contains a recognized credential or vault secret."""
    return bool(detect_secret_categories(text, extra_secrets=extra_secrets))


def redact_secrets(
    text: Any,
    *,
    replacement: str = "<redacted>",
    extra_secrets: Optional[Iterable[str]] = None,
) -> str:
    """Scrub recognized credentials and optional exact vault values from *text*."""
    cleaned = str(text or "")
    if not cleaned:
        return ""
    repl = str(replacement or "<redacted>")
    for _category, pattern, tmpl in _SECRET_RULES:
        # Use a replacement function so literal backslashes in `repl` never fail.
        target = tmpl.format(repl=repl)
        if r"\1" in tmpl:
            cleaned = pattern.sub(target, cleaned)
        else:
            cleaned = pattern.sub(lambda _m, r=target: r, cleaned)
    for secret_val in _normalize_extra_secrets(extra_secrets):
        if secret_val in cleaned:
            cleaned = cleaned.replace(secret_val, repl)
    return cleaned


def redact_url_query_secrets(
    url: str,
    *,
    replacement: str = "<redacted>",
) -> str:
    """Redact sensitive query parameter values in a URL while preserving structure."""
    raw = str(url or "").strip()
    if not raw or "?" not in raw:
        return raw
    try:
        parts = urlsplit(raw)
    except ValueError:
        return redact_secrets(raw, replacement=replacement)
    if not parts.query:
        return raw
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    if not pairs:
        return raw
    changed = False
    safe_pairs: List[Tuple[str, str]] = []
    for k, v in pairs:
        key_norm = str(k or "").strip().lower().replace("-", "_")
        if key_norm in _SENSITIVE_QUERY_KEYS or any(
            marker in key_norm
            for marker in ("token", "secret", "apikey", "api_key", "password")
        ):
            safe_pairs.append((k, replacement))
            changed = True
        else:
            safe_pairs.append((k, v))
    if not changed:
        return raw
    return urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            parts.path,
            urlencode(safe_pairs, doseq=True),
            parts.fragment,
        )
    )


def _load_known_vault_secrets(store_path: Optional[Path] = None) -> Sequence[str]:
    try:
        from annolid.core.agent.config.secrets import load_secret_store

        return list(load_secret_store(store_path).values())
    except (ImportError, OSError, TypeError, ValueError):
        return ()


def redact_with_vault_secrets(
    text: Any,
    *,
    store_path: Optional[Path] = None,
    replacement: str = "<redacted>",
) -> str:
    """Scrub pattern-matched credentials AND any values present in the local Secret Vault."""
    raw = str(text or "")
    if not raw:
        return ""
    vault_values = _load_known_vault_secrets(store_path)
    return redact_secrets(
        raw,
        replacement=replacement,
        extra_secrets=vault_values,
    )


class SecretRedactionFilter(logging.Filter):
    """Logging filter that scrubs credentials from log messages and args."""

    def __init__(
        self,
        *,
        replacement: str = "<redacted>",
        extra_secrets: Optional[Iterable[str]] = None,
    ) -> None:
        super().__init__()
        self._replacement = replacement
        self._extra_secrets = tuple(_normalize_extra_secrets(extra_secrets))

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except (TypeError, ValueError):
            return True
        redacted = redact_secrets(
            rendered,
            replacement=self._replacement,
            extra_secrets=self._extra_secrets,
        )
        if redacted != rendered:
            record.msg = redacted
            record.args = ()
        return True
