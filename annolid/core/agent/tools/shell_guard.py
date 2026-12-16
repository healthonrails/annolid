"""Shared shell command safety guards and environment sanitization helpers."""

from __future__ import annotations

import os
import re
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

DEFAULT_DENY_PATTERNS: tuple[str, ...] = (
    r"(?:^|[\s;&|(`])rm\s+(?:[^\n;&|]*\s)?(?:-[a-z]*[rf][a-z]*|--recursive|--force)\b",
    r"\bdel\s+/[fq]\b",
    r"\brmdir\s+/s\b",
    r"\b(format|mkfs|diskpart)\b",
    r"\bdd\s+if=",
    r">\s*/dev/sd",
    r"\b(shutdown|reboot|poweroff)\b",
    r":\(\)\s*\{.*\};\s*:",
)

BENIGN_DEVICE_PATHS: frozenset[str] = frozenset(
    {
        "/dev/null",
        "/dev/zero",
        "/dev/full",
        "/dev/random",
        "/dev/urandom",
        "/dev/stdin",
        "/dev/stdout",
        "/dev/stderr",
        "/dev/tty",
    }
)

SENSITIVE_ENV_EXACT: frozenset[str] = frozenset(
    {
        "ANNOLID_SKILL_SIGNING_KEY",
        "ANNOLID_UPDATE_SIGNING_KEY",
        "ANTIGRAVITY_CSRF_TOKEN",
        "ANTIGRAVITY_LS_ADDRESS",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "GH_TOKEN",
        "GITHUB_TOKEN",
    }
)

SENSITIVE_ENV_SUBSTRINGS: tuple[str, ...] = (
    "_API_KEY",
    "_SECRET",
    "_SIGNING_KEY",
    "_TOKEN",
    "_PASSWORD",
    "_PASSWD",
    "_PRIVATE_KEY",
    "_CREDENTIAL",
    "_AUTH",
)

ENV_PATH_VARS: tuple[str, ...] = (
    "HOME",
    "OLDPWD",
    "TMPDIR",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
    "USERPROFILE",
)


def normalize_for_deny_scan(command: str) -> str:
    """Strip shell quotes and non-whitespace backslash escapes for deny matching."""
    text = re.sub(r"\\([^\s])", r"\1", command)
    text = re.sub(r"['\"]", "", text)
    return text


def normalize_for_path_scan(command: str) -> str:
    """De-obfuscate quote-split and backslash-escaped shell path tokens."""
    # Remove empty/adjacent quote pairs (e.g. /e''tc/passwd, /e"t"c/passwd, ..""/a)
    text = re.sub(r"''|\"\"", "", command)
    # Collapse quote boundaries embedded inside a single path token (e.g. /e"t"c -> /etc)
    text = re.sub(r"(?<=[^\s])['\"](?=[^\s])", "", text)
    # Collapse non-whitespace backslash escapes (e.g. /etc/\passwd -> /etc/passwd)
    text = re.sub(r"\\([^\s])", r"\1", text)
    return text


def extract_absolute_paths(command: str) -> list[str]:
    """Extract absolute and home-relative paths from shell arguments.

    The delimiter set includes option separators, redirections, brace
    expansions, and shell parameter-expansion operators (such as
    ``--output=/tmp/result``, ``cat</etc/passwd``, ``${X:-/etc/passwd}``,
    ``{a,/etc/passwd}``, and ``${IFS}/etc/passwd``) so they cannot bypass the
    workspace guard, while avoiding false matches on URL schemes (``://``).
    """
    posix_paths = re.findall(
        r"(?:^|[\s|><&;=(\'\",+?{}\-]|:(?!//))(/[^\s\"'>;|<&}),]+)",
        command,
    )
    home_paths = re.findall(
        r"(?:^|[\s|><&;=(\'\",+?{}\-]|:(?!//))(~[^\s\"'>;|<&}),]*)",
        command,
    )
    return posix_paths + home_paths


def matches_deny_pattern(
    command: str,
    deny_patterns: Sequence[str] = DEFAULT_DENY_PATTERNS,
    *,
    normalized_command: str | None = None,
) -> bool:
    """Return True if ``command`` (raw or de-obfuscated) matches any deny pattern."""
    raw_lower = str(command or "").lower()
    norm_lower = (
        normalize_for_deny_scan(str(command or ""))
        if normalized_command is None
        else str(normalized_command)
    ).lower()
    return any(
        re.search(pattern, raw_lower) or re.search(pattern, norm_lower)
        for pattern in deny_patterns
    )


def is_sensitive_env_var(
    key: str,
    *,
    exact: Collection[str] = SENSITIVE_ENV_EXACT,
    substrings: Sequence[str] = SENSITIVE_ENV_SUBSTRINGS,
) -> bool:
    """Return True if environment variable ``key`` looks like a secret or token."""
    upper = str(key).upper()
    if upper in exact:
        return True
    return any(marker in upper for marker in substrings)


def build_sanitized_env(
    workspace_root: Path | None = None,
    *,
    base_env: Mapping[str, str] | None = None,
    exact: Collection[str] = SENSITIVE_ENV_EXACT,
    substrings: Sequence[str] = SENSITIVE_ENV_SUBSTRINGS,
) -> dict[str, str]:
    """Strip sensitive tokens/keys and optionally anchor ``HOME`` to workspace."""
    source = os.environ if base_env is None else base_env
    sanitized: dict[str, str] = {}
    for key, value in source.items():
        if is_sensitive_env_var(key, exact=exact, substrings=substrings):
            continue
        sanitized[key] = value
    if workspace_root is not None:
        sanitized["HOME"] = str(workspace_root)
    return sanitized


def is_within_root(path: Path, root: Path) -> bool:
    """Return True if ``path`` is equal to or nested inside ``root``."""
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


__all__ = [
    "BENIGN_DEVICE_PATHS",
    "DEFAULT_DENY_PATTERNS",
    "ENV_PATH_VARS",
    "SENSITIVE_ENV_EXACT",
    "SENSITIVE_ENV_SUBSTRINGS",
    "build_sanitized_env",
    "extract_absolute_paths",
    "is_sensitive_env_var",
    "is_within_root",
    "matches_deny_pattern",
    "normalize_for_deny_scan",
    "normalize_for_path_scan",
]
