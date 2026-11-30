"""Pure-stdlib Docker runtime probing, validation, and sandbox command helpers.

This module intentionally avoids optional third-party imports so it remains safe
to import from lean ``annolid[gui]`` installs, CLI diagnostics, and agent tools.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Mapping
import uuid

# Docker Hub's multi-architecture index for the official Ubuntu 24.04 image,
# verified on 2026-07-24. Updating the sandbox base is an explicit, reviewable
# dependency change instead of an implicit mutation of a floating tag.
DEFAULT_SANDBOX_CONTAINER_IMAGE = (
    "ubuntu:24.04@"
    "sha256:4fbb8e6a8395de5a7550b33509421a2bafbc0aab6c06ba2cef9ebffbc7092d90"
)
SANDBOX_CONTAINER_LABEL_KEY = "annolid.sandbox"
SANDBOX_CONTAINER_NAME_PREFIX = "annolid-sbx-"

# Strict OCI image reference ending in an immutable lowercase SHA-256 digest.
# Uses \A and \Z (not ^/$) so trailing newlines cannot bypass validation.
_DIGEST_PINNED_IMAGE_RE = re.compile(
    r"\A"
    r"(?:"
    r"(?:localhost|(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)(?::[0-9]{1,5})?/"
    r"|[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?:[0-9]{1,5}/"
    r")?"
    r"[a-z0-9]+(?:(?:[._]|__|[-]+)[a-z0-9]+)*"
    r"(?:/[a-z0-9]+(?:(?:[._]|__|[-]+)[a-z0-9]+)*)*"
    r"(?::[A-Za-z0-9_][A-Za-z0-9._-]{0,127})?"
    r"@sha256:[0-9a-f]{64}\Z"
)
_MEMORY_LIMIT_RE = re.compile(r"\A[0-9]+(?:\.[0-9]+)?[bkmgBKMG]?\Z")
_CPUS_LIMIT_RE = re.compile(r"\A[0-9]+(?:\.[0-9]+)?\Z")
_TMPFS_SIZE_RE = re.compile(r"\A[1-9][0-9]*[bkmgBKMG]?\Z")
_CONTAINER_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_LABEL_KEY_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


def is_digest_pinned_container_image(value: object) -> bool:
    """Return whether ``value`` is a valid OCI image reference pinned by SHA-256 digest."""
    raw = str(value or "").strip()
    if not raw or raw.startswith("-"):
        return False
    if any(ch.isspace() or ord(ch) < 32 for ch in raw):
        return False
    return bool(_DIGEST_PINNED_IMAGE_RE.match(raw))


def validate_docker_memory_limit(value: object) -> str:
    """Validate a Docker ``--memory`` value (empty string disables the flag)."""
    text = str(value or "").strip()
    if not text:
        return ""
    if not _MEMORY_LIMIT_RE.match(text):
        raise ValueError(
            f"Invalid Docker memory limit {text!r}; expected positive size such as '512m' or '1g'."
        )
    numeric = text[:-1] if text[-1].isalpha() else text
    if float(numeric) <= 0.0:
        raise ValueError(f"Docker memory limit must be > 0, got {text!r}.")
    return text


def validate_docker_cpus_limit(value: object) -> str:
    """Validate a Docker ``--cpus`` value (empty string disables the flag)."""
    text = str(value or "").strip()
    if not text:
        return ""
    if not _CPUS_LIMIT_RE.match(text):
        raise ValueError(
            f"Invalid Docker CPU limit {text!r}; expected positive number such as '1.0' or '0.5'."
        )
    parsed = float(text)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"Docker CPU limit must be finite and > 0, got {text!r}.")
    return text


def validate_docker_pids_limit(value: object) -> int:
    """Validate a Docker ``--pids-limit`` integer (0 disables the flag)."""
    if isinstance(value, bool):
        raise ValueError("Docker pids limit must be an integer, not a boolean.")
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Docker pids limit {value!r}.") from exc
    if parsed < 0:
        raise ValueError(f"Docker pids limit must be >= 0, got {parsed}.")
    return parsed


def validate_docker_tmpfs_size(value: object) -> str:
    """Validate a Docker ``--tmpfs`` ``size=...`` value."""
    text = str(value or "").strip()
    if not _TMPFS_SIZE_RE.match(text):
        raise ValueError(
            f"Invalid Docker tmpfs size {text!r}; expected positive integer with optional unit such as '128m'."
        )
    return text


def validate_docker_container_name(value: object) -> str:
    """Validate a Docker container name for ``--name`` and ``docker rm -f``."""
    text = str(value or "").strip()
    if not _CONTAINER_NAME_RE.match(text):
        raise ValueError(f"Invalid Docker container name {text!r}.")
    return text


def validate_docker_bind_mount_path(path: Path) -> str:
    """Validate a host directory path before embedding it in a Docker ``-v`` spec."""
    text = str(path)
    if not text:
        raise ValueError("Docker bind mount path must not be empty.")
    if any(ch in text for ch in ("\x00", "\r", "\n")):
        raise ValueError(
            "Docker bind mount path contains forbidden control characters."
        )
    # Allow a Windows drive letter prefix (e.g. C:\workspace), but reject other colons
    # because Docker `-v src:dst[:opts]` uses `:` as its field delimiter.
    remainder = (
        text[2:] if len(text) >= 2 and text[0].isalpha() and text[1] == ":" else text
    )
    if ":" in remainder:
        raise ValueError(
            f"Docker bind mount path cannot contain ':' delimiter: {text!r}"
        )
    return text


def generate_sandbox_container_name() -> str:
    """Return a unique, DNS-safe container name for a transient sandbox run."""
    return f"{SANDBOX_CONTAINER_NAME_PREFIX}{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True)
class DockerRuntimeStatus:
    """Structured availability snapshot for the local Docker CLI and daemon."""

    available: bool
    cli_path: str | None
    daemon_reachable: bool
    server_version: str = ""
    reason: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "cli_path": self.cli_path,
            "daemon_reachable": self.daemon_reachable,
            "server_version": self.server_version,
            "reason": self.reason,
        }


def _first_nonempty_line(text: str, *, max_len: int = 200) -> str:
    for line in str(text or "").splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:max_len]
    return ""


def probe_docker_runtime(*, timeout_s: float = 5.0) -> DockerRuntimeStatus:
    """Synchronously verify Docker CLI presence and daemon reachability."""
    cli_path = shutil.which("docker")
    if not cli_path:
        return DockerRuntimeStatus(
            available=False,
            cli_path=None,
            daemon_reachable=False,
            server_version="",
            reason="docker CLI not found in PATH",
        )
    bounded_timeout = max(0.5, float(timeout_s))
    try:
        proc = subprocess.run(
            [cli_path, "info", "--format", "{{.ServerVersion}}"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=bounded_timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return DockerRuntimeStatus(
            available=False,
            cli_path=cli_path,
            daemon_reachable=False,
            server_version="",
            reason=f"docker info timed out after {bounded_timeout:g}s",
        )
    except OSError as exc:
        return DockerRuntimeStatus(
            available=False,
            cli_path=cli_path,
            daemon_reachable=False,
            server_version="",
            reason=f"failed to invoke docker CLI: {exc}",
        )

    if proc.returncode == 0:
        version = _first_nonempty_line(proc.stdout, max_len=64)
        return DockerRuntimeStatus(
            available=True,
            cli_path=cli_path,
            daemon_reachable=True,
            server_version=version,
            reason="ok",
        )
    detail = _first_nonempty_line(proc.stderr or proc.stdout)
    reason = (
        f"docker daemon unavailable: {detail}"
        if detail
        else f"docker info exited with code {proc.returncode}"
    )
    return DockerRuntimeStatus(
        available=False,
        cli_path=cli_path,
        daemon_reachable=False,
        server_version="",
        reason=reason,
    )


async def async_probe_docker_runtime(*, timeout_s: float = 5.0) -> DockerRuntimeStatus:
    """Asynchronously verify Docker CLI presence and daemon reachability."""
    cli_path = shutil.which("docker")
    if not cli_path:
        return DockerRuntimeStatus(
            available=False,
            cli_path=None,
            daemon_reachable=False,
            server_version="",
            reason="docker CLI not found in PATH",
        )
    bounded_timeout = max(0.5, float(timeout_s))
    try:
        proc = await asyncio.create_subprocess_exec(
            cli_path,
            "info",
            "--format",
            "{{.ServerVersion}}",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        return DockerRuntimeStatus(
            available=False,
            cli_path=cli_path,
            daemon_reachable=False,
            server_version="",
            reason=f"failed to invoke docker CLI: {exc}",
        )

    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(),
            timeout=bounded_timeout,
        )
    except asyncio.TimeoutError:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()
        return DockerRuntimeStatus(
            available=False,
            cli_path=cli_path,
            daemon_reachable=False,
            server_version="",
            reason=f"docker info timed out after {bounded_timeout:g}s",
        )
    except asyncio.CancelledError:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()
        raise

    stdout_text = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""
    stderr_text = stderr_bytes.decode("utf-8", errors="replace") if stderr_bytes else ""
    if proc.returncode == 0:
        version = _first_nonempty_line(stdout_text, max_len=64)
        return DockerRuntimeStatus(
            available=True,
            cli_path=cli_path,
            daemon_reachable=True,
            server_version=version,
            reason="ok",
        )
    detail = _first_nonempty_line(stderr_text or stdout_text)
    reason = (
        f"docker daemon unavailable: {detail}"
        if detail
        else f"docker info exited with code {proc.returncode}"
    )
    return DockerRuntimeStatus(
        available=False,
        cli_path=cli_path,
        daemon_reachable=False,
        server_version="",
        reason=reason,
    )


async def async_remove_container(
    container_name: str,
    *,
    timeout_s: float = 5.0,
) -> bool:
    """Forcefully stop and remove a transient sandbox container by name."""
    try:
        safe_name = validate_docker_container_name(container_name)
    except ValueError:
        return False
    cli_path = shutil.which("docker") or "docker"
    bounded_timeout = max(0.5, float(timeout_s))
    try:
        proc = await asyncio.create_subprocess_exec(
            cli_path,
            "rm",
            "-f",
            safe_name,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError:
        return False

    try:
        await asyncio.wait_for(proc.wait(), timeout=bounded_timeout)
        return proc.returncode == 0
    except asyncio.TimeoutError:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()
        return False
    except asyncio.CancelledError:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()
        raise


@dataclass(frozen=True)
class DockerSandboxPolicy:
    """Hardened container policy used to construct ``docker run`` invocations."""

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
    init: bool = True
    allow_host_fallback: bool = False

    def build_run_command(
        self,
        *,
        command: str,
        cwd_path: Path,
        container_name: str | None = None,
        labels: Mapping[str, str] | None = None,
    ) -> list[str]:
        """Validate policy inputs and assemble a hardened ``docker run`` argv list."""
        image = str(self.container_image or "").strip()
        if not is_digest_pinned_container_image(image):
            raise ValueError(
                "Sandbox image must be pinned with an immutable SHA-256 digest."
            )
        mount_path = validate_docker_bind_mount_path(cwd_path)
        pids_limit = validate_docker_pids_limit(self.pids_limit)
        memory_limit = validate_docker_memory_limit(self.memory_limit)
        cpus_limit = validate_docker_cpus_limit(self.cpus_limit)
        tmpfs_size = (
            validate_docker_tmpfs_size(self.tmpfs_size) if self.tmpfs_tmp else ""
        )

        mount_spec = f"{mount_path}:{mount_path}"
        if self.host_mount_read_only:
            mount_spec += ":ro"

        docker_cmd: list[str] = ["docker", "run", "--rm"]
        if self.init:
            docker_cmd.append("--init")
        if container_name:
            docker_cmd.extend(
                ["--name", validate_docker_container_name(container_name)]
            )
        if labels:
            for key, raw_val in sorted(labels.items()):
                key_str = str(key or "").strip()
                val_str = str(raw_val or "").strip()
                if not _LABEL_KEY_RE.match(key_str) or any(
                    ch in val_str for ch in ("\x00", "\r", "\n")
                ):
                    raise ValueError(f"Invalid Docker label {key_str!r}={val_str!r}.")
                docker_cmd.extend(["--label", f"{key_str}={val_str}"])

        docker_cmd.extend(["-v", mount_spec, "-w", mount_path])

        if self.network_none:
            docker_cmd.extend(["--network", "none"])
        if self.drop_all_caps:
            docker_cmd.extend(["--cap-drop", "ALL"])
        if self.no_new_privileges:
            docker_cmd.extend(["--security-opt", "no-new-privileges"])
        if pids_limit > 0:
            docker_cmd.extend(["--pids-limit", str(pids_limit)])
        if self.read_only_rootfs:
            docker_cmd.append("--read-only")
        if memory_limit:
            docker_cmd.extend(["--memory", memory_limit])
        if cpus_limit:
            docker_cmd.extend(["--cpus", cpus_limit])
        if self.ipc_none:
            docker_cmd.extend(["--ipc", "none"])
        if self.tmpfs_tmp:
            docker_cmd.extend(
                [
                    "--tmpfs",
                    f"/tmp:rw,noexec,nosuid,nodev,size={tmpfs_size}",  # noqa: S108
                    "-e",
                    "HOME=/tmp",
                ]
            )
        if self.run_as_host_user and hasattr(os, "getuid") and hasattr(os, "getgid"):
            docker_cmd.extend(["--user", f"{os.getuid()}:{os.getgid()}"])

        docker_cmd.extend([image, "bash", "-c", command])
        return docker_cmd


__all__ = [
    "DEFAULT_SANDBOX_CONTAINER_IMAGE",
    "DockerRuntimeStatus",
    "DockerSandboxPolicy",
    "SANDBOX_CONTAINER_LABEL_KEY",
    "SANDBOX_CONTAINER_NAME_PREFIX",
    "async_probe_docker_runtime",
    "async_remove_container",
    "generate_sandbox_container_name",
    "is_digest_pinned_container_image",
    "probe_docker_runtime",
    "validate_docker_bind_mount_path",
    "validate_docker_container_name",
    "validate_docker_cpus_limit",
    "validate_docker_memory_limit",
    "validate_docker_pids_limit",
    "validate_docker_tmpfs_size",
]
