"""Shared shell command safety guards and environment sanitization helpers."""

from __future__ import annotations

import os
import re
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from annolid.core.agent.security_network import contains_private_url_target
from annolid.utils.safe_http import (
    is_blocked_internal_hostname,
    is_blocked_ip,
    parse_ip_literal,
)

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
        "APIKEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "DATABASE_URL",
        "DOCKER_HOST",
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "KUBECONFIG",
        "PGPASSWORD",
        "SSH_AUTH_SOCK",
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
    "PWD",
    "TMPDIR",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
    "USERPROFILE",
)

_FILE_URI_RE = re.compile(r"(?:^|[\s'\"=;(,`<>])file://", re.IGNORECASE)
_SCHEMELESS_IPV4_RE = re.compile(
    r"(?:^|[\s'\"=;(,@])((?:\d{1,3}\.){3}\d{1,3})(?::\d{1,5})?(?:/[^\s\"'`;|<>]*)?(?=$|[\s'\"`;|<>)])"
)
_SCHEMELESS_IPV6_RE = re.compile(
    r"\[([0-9a-fA-F:.]+)\](?::\d{1,5})?(?:/[^\s\"'`;|<>]*)?"
)
_SCHEMELESS_HOST_TARGET_RE = re.compile(
    r"(?:^|[\s'\"=;(,@])([a-z0-9](?:[a-z0-9.-]*[a-z0-9])?)(?::\d{1,5}(?:/[^\s\"'`;|<>]*)?|/[^\s\"'`;|<>]*)",
    re.IGNORECASE,
)
_NETWORK_CLIENT_RE = re.compile(
    r"(?:^|[;&|\r\n(`]\s*)(?:curl|wget|nc|ncat|netcat|telnet|fetch|lynx|w3m|http|https)\b([^\n;&|]*)",
    re.IGNORECASE | re.MULTILINE,
)
_METADATA_HOST_RE = re.compile(r"\bmetadata\.google\.internal\b", re.IGNORECASE)
_PATH_PREFIX_PATTERN = (
    r"(?:^|[\s|><&;=(\'\",+?{}\-`]|:(?!//)|"
    r"\$(?:[A-Za-z_][A-Za-z0-9_]*|[0-9@*#?$!-]|\([^)\n]*\)))"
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
    expansions, command substitutions, and shell parameter-expansion operators
    (such as ``--output=/tmp/result``, ``cat</etc/passwd``, ``$x/etc/passwd``,
    ``${X:-/etc/passwd}``, ``{a,/etc/passwd}``, and ``${IFS}/etc/passwd``) so
    they cannot bypass the workspace guard, while avoiding false matches on
    URL schemes (``://``).
    """
    posix_paths = re.findall(
        rf"{_PATH_PREFIX_PATTERN}(/[^\s\"'>;|<&}}),]+)",
        command,
        flags=re.MULTILINE,
    )
    home_paths = re.findall(
        rf"{_PATH_PREFIX_PATTERN}(~[^\s\"'>;|<&}}),]*)",
        command,
        flags=re.MULTILINE,
    )
    return posix_paths + home_paths


def contains_unsafe_network_or_file_target(command: str) -> tuple[bool, str]:
    """Return whether ``command`` targets a ``file://`` URI or private/internal network host.

    Checks both raw and quote/escape-normalized forms so obfuscated URLs
    (``h't'tp://127.0.0.1:8080/``, ``f'i'le:///etc/passwd``) and schemeless
    private/loopback/link-local targets (``curl 169.254.169.254/latest/meta-data/``)
    cannot bypass SSRF/file-scheme guards.
    """
    raw = str(command or "")
    if not raw.strip():
        return False, ""
    candidates: list[str] = []
    for text in (raw, normalize_for_deny_scan(raw), normalize_for_path_scan(raw)):
        if text and text not in candidates:
            candidates.append(text)

    for candidate in candidates:
        if _FILE_URI_RE.search(candidate):
            return True, "Blocked file:// URI target"
        blocked, error = contains_private_url_target(candidate)
        if blocked:
            return True, error
        if _METADATA_HOST_RE.search(candidate):
            return (
                True,
                "Blocked private or internal hostname: metadata.google.internal",
            )
        for match in _SCHEMELESS_IPV4_RE.finditer(candidate):
            ip_str = match.group(1)
            addr = parse_ip_literal(ip_str)
            if addr is not None and is_blocked_ip(addr, allow_loopback=False):
                return True, f"Blocked private or internal address: {addr}"
        for match in _SCHEMELESS_IPV6_RE.finditer(candidate):
            inner = match.group(1)
            addr = parse_ip_literal(inner)
            if addr is not None and is_blocked_ip(addr, allow_loopback=False):
                return True, f"Blocked private or internal address: {addr}"
        for match in _SCHEMELESS_HOST_TARGET_RE.finditer(candidate):
            host = match.group(1)
            if is_blocked_internal_hostname(host, allow_loopback=False):
                return True, f"Blocked private or internal hostname: {host}"
        for net_match in _NETWORK_CLIENT_RE.finditer(candidate):
            tail = net_match.group(1) or ""
            for raw_tok in tail.split():
                tok = raw_tok.strip("'\"`,;()<>")
                if not tok or tok.startswith("-"):
                    continue
                host_part = tok.split("/", 1)[0]
                if "@" in host_part:
                    host_part = host_part.rsplit("@", 1)[-1]
                if host_part.startswith("[") and "]" in host_part:
                    host_part = host_part[1 : host_part.index("]")]
                elif ":" in host_part:
                    host_part = host_part.split(":", 1)[0]
                if not host_part:
                    continue
                if is_blocked_internal_hostname(host_part, allow_loopback=False):
                    return True, f"Blocked private or internal hostname: {host_part}"
    return False, ""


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
        re.search(pattern, raw_lower, flags=re.MULTILINE)
        or re.search(pattern, norm_lower, flags=re.MULTILINE)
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
        ws_resolved = Path(workspace_root).expanduser().resolve()
        sanitized["HOME"] = str(workspace_root)
        raw_runs_root = sanitized.get("ANNOLID_RUNS_ROOT")
        if raw_runs_root:
            try:
                rr = Path(raw_runs_root).expanduser().resolve()
                if not is_within_root(rr, ws_resolved):
                    sanitized.pop("ANNOLID_RUNS_ROOT", None)
            except OSError:
                sanitized.pop("ANNOLID_RUNS_ROOT", None)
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
    "contains_unsafe_network_or_file_target",
    "extract_absolute_paths",
    "is_sensitive_env_var",
    "is_within_root",
    "matches_deny_pattern",
    "normalize_for_deny_scan",
    "normalize_for_path_scan",
]
