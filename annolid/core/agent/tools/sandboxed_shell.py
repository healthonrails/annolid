from __future__ import annotations

import asyncio
from pathlib import Path
import time
from typing import Any

from annolid.core.agent.security_policy import (
    DEFAULT_SANDBOX_CONTAINER_IMAGE,
    is_digest_pinned_container_image,
)
from annolid.infrastructure.docker_runtime import (
    DockerRuntimeStatus,
    DockerSandboxPolicy,
    SANDBOX_CONTAINER_LABEL_KEY,
    async_probe_docker_runtime,
    async_remove_container,
    generate_sandbox_container_name,
)
from annolid.utils.logger import logger

from .shell import ExecTool


class SandboxedExecTool(ExecTool):
    """
    ExecTool that runs commands within a hardened Docker container.

    Host execution is disabled by default. Callers that deliberately accept the
    weaker boundary must opt in with ``allow_host_fallback=True``.
    """

    _DOCKER_PROBE_CACHE_TTL_S = 30.0

    def __init__(
        self,
        timeout: int = 60,
        working_dir: str | None = None,
        deny_patterns: list[str] | None = None,
        allow_patterns: list[str] | None = None,
        restrict_to_workspace: bool = True,
        container_image: str = DEFAULT_SANDBOX_CONTAINER_IMAGE,
        docker_network_none: bool = True,
        docker_drop_all_caps: bool = True,
        docker_no_new_privileges: bool = True,
        docker_run_as_host_user: bool = True,
        docker_pids_limit: int = 256,
        docker_tmpfs_tmp: bool = True,
        docker_tmpfs_size: str = "128m",
        docker_host_mount_read_only: bool = True,
        docker_read_only_rootfs: bool = True,
        docker_memory_limit: str = "512m",
        docker_cpus_limit: str = "1.0",
        docker_ipc_none: bool = True,
        docker_init: bool = True,
        allow_host_fallback: bool = False,
        docker_probe_timeout: float = 5.0,
    ):
        super().__init__(
            timeout=max(1, int(timeout)),
            working_dir=working_dir,
            deny_patterns=deny_patterns,
            allow_patterns=allow_patterns,
            restrict_to_workspace=restrict_to_workspace,
        )
        self.container_image = str(container_image or "").strip()
        self.docker_network_none = bool(docker_network_none)
        self.docker_drop_all_caps = bool(docker_drop_all_caps)
        self.docker_no_new_privileges = bool(docker_no_new_privileges)
        self.docker_run_as_host_user = bool(docker_run_as_host_user)
        self.docker_pids_limit = docker_pids_limit
        self.docker_tmpfs_tmp = bool(docker_tmpfs_tmp)
        self.docker_tmpfs_size = str(docker_tmpfs_size or "128m").strip()
        self.docker_host_mount_read_only = bool(docker_host_mount_read_only)
        self.docker_read_only_rootfs = bool(docker_read_only_rootfs)
        self.docker_memory_limit = str(docker_memory_limit or "").strip()
        self.docker_cpus_limit = str(docker_cpus_limit or "").strip()
        self.docker_ipc_none = bool(docker_ipc_none)
        self.docker_init = bool(docker_init)
        self.allow_host_fallback = bool(allow_host_fallback)
        self.docker_probe_timeout = max(0.5, float(docker_probe_timeout))
        self._has_docker: bool | None = None
        self._docker_checked_at: float | None = None
        self._last_docker_status: DockerRuntimeStatus | None = None

    @classmethod
    def from_config(
        cls,
        exec_cfg: Any | None = None,
        *,
        working_dir: str | None = None,
        deny_patterns: list[str] | None = None,
        allow_patterns: list[str] | None = None,
        restrict_to_workspace: bool = True,
        timeout_override: int | None = None,
        container_image_override: str | None = None,
    ) -> "SandboxedExecTool":
        """Construct a ``SandboxedExecTool`` from an ``ExecToolConfig``-like object."""
        cfg = exec_cfg
        raw_timeout = (
            timeout_override
            if timeout_override is not None
            else getattr(cfg, "timeout", 60)
        )
        try:
            timeout = max(1, int(raw_timeout))
        except (TypeError, ValueError):
            timeout = 60

        if container_image_override is not None:
            raw_image = str(container_image_override).strip()
        else:
            raw_image = str(getattr(cfg, "container_image", "") or "").strip()
        container_image = raw_image or DEFAULT_SANDBOX_CONTAINER_IMAGE

        return cls(
            timeout=timeout,
            working_dir=working_dir,
            deny_patterns=deny_patterns,
            allow_patterns=allow_patterns,
            restrict_to_workspace=bool(restrict_to_workspace),
            container_image=container_image,
            docker_network_none=bool(getattr(cfg, "network_none", True)),
            docker_drop_all_caps=bool(getattr(cfg, "drop_all_caps", True)),
            docker_no_new_privileges=bool(getattr(cfg, "no_new_privileges", True)),
            docker_run_as_host_user=bool(getattr(cfg, "run_as_host_user", True)),
            docker_pids_limit=getattr(cfg, "pids_limit", 256),
            docker_tmpfs_tmp=bool(getattr(cfg, "tmpfs_tmp", True)),
            docker_tmpfs_size=str(getattr(cfg, "tmpfs_size", "128m") or "128m"),
            docker_host_mount_read_only=bool(
                getattr(cfg, "host_mount_read_only", True)
            ),
            docker_read_only_rootfs=bool(getattr(cfg, "read_only_rootfs", True)),
            docker_memory_limit=str(getattr(cfg, "memory_limit", "512m") or ""),
            docker_cpus_limit=str(getattr(cfg, "cpus_limit", "1.0") or ""),
            docker_ipc_none=bool(getattr(cfg, "ipc_none", True)),
            docker_init=bool(getattr(cfg, "init", True)),
            allow_host_fallback=bool(getattr(cfg, "allow_host_fallback", False)),
            docker_probe_timeout=float(getattr(cfg, "docker_probe_timeout", 5.0)),
        )

    @property
    def policy(self) -> DockerSandboxPolicy:
        return DockerSandboxPolicy(
            container_image=self.container_image,
            network_none=self.docker_network_none,
            drop_all_caps=self.docker_drop_all_caps,
            no_new_privileges=self.docker_no_new_privileges,
            run_as_host_user=self.docker_run_as_host_user,
            pids_limit=self.docker_pids_limit,
            tmpfs_tmp=self.docker_tmpfs_tmp,
            tmpfs_size=self.docker_tmpfs_size,
            host_mount_read_only=self.docker_host_mount_read_only,
            read_only_rootfs=self.docker_read_only_rootfs,
            memory_limit=self.docker_memory_limit,
            cpus_limit=self.docker_cpus_limit,
            ipc_none=self.docker_ipc_none,
            init=self.docker_init,
            allow_host_fallback=self.allow_host_fallback,
        )

    @property
    def name(self) -> str:
        return "exec"

    @property
    def description(self) -> str:
        return "Execute a shell command inside a hardened Docker sandbox."

    async def _check_docker(self) -> bool:
        now = time.monotonic()
        if (
            self._has_docker is True
            and self._docker_checked_at is not None
            and (now - self._docker_checked_at) < self._DOCKER_PROBE_CACHE_TTL_S
        ):
            return True
        status = await async_probe_docker_runtime(timeout_s=self.docker_probe_timeout)
        self._last_docker_status = status
        self._has_docker = status.available
        self._docker_checked_at = now
        return status.available

    async def execute(
        self, command: str, working_dir: str | None = None, **kwargs: Any
    ) -> str:
        cwd = self._resolve_effective_cwd(working_dir)
        guard_error = self._guard_command(
            command,
            cwd,
            allow_container_tmp=bool(self.docker_tmpfs_tmp),
        )
        if guard_error:
            return guard_error
        if not is_digest_pinned_container_image(self.container_image):
            return (
                "Error: Sandbox image must be pinned with an immutable "
                "@sha256:<64-hex-digest> reference."
            )

        cwd_path = Path(cwd).resolve()
        if not cwd_path.exists() or not cwd_path.is_dir():
            return f"Error: Working directory does not exist: {cwd_path}"

        container_name = generate_sandbox_container_name()
        try:
            docker_cmd = self._build_docker_command(
                command=command,
                cwd_path=cwd_path,
                container_name=container_name,
                labels={SANDBOX_CONTAINER_LABEL_KEY: "true"},
            )
        except ValueError as exc:
            return f"Error: Invalid Docker sandbox configuration: {exc}"

        use_docker = await self._check_docker()
        if not use_docker:
            reason = (
                self._last_docker_status.reason
                if self._last_docker_status is not None
                and self._last_docker_status.reason
                and self._last_docker_status.reason != "ok"
                else ""
            )
            if not self.allow_host_fallback:
                logger.warning(
                    "SandboxedExecTool: Docker is unavailable (%s); refusing host execution.",
                    reason or "unavailable",
                )
                detail_suffix = f" ({reason})" if reason else ""
                return (
                    "Error: Sandbox unavailable. Docker is required and host "
                    f"execution was refused.{detail_suffix}"
                )
            logger.warning(
                "SandboxedExecTool: Docker is unavailable (%s); using explicitly "
                "enabled host fallback.",
                reason or "unavailable",
            )
            return await super().execute(command, working_dir, **kwargs)

        try:
            proc = await asyncio.create_subprocess_exec(
                *docker_cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(cwd_path),
            )
            collected = await self._collect_process_output(
                proc,
                timeout=self.timeout,
                on_abort=lambda: async_remove_container(container_name),
            )
            if isinstance(collected, str):
                return collected
            stdout, stderr, out_overflow, err_overflow, returncode = collected
            return self._format_process_output(
                stdout=stdout,
                stderr=stderr,
                returncode=returncode,
                stdout_overflow_bytes=out_overflow,
                stderr_overflow_bytes=err_overflow,
            )
        except Exception as exc:
            return f"Error executing sandboxed command: {exc}"

    def _build_docker_command(
        self,
        *,
        command: str,
        cwd_path: Path,
        container_name: str | None = None,
        labels: dict[str, str] | None = None,
    ) -> list[str]:
        return self.policy.build_run_command(
            command=command,
            cwd_path=cwd_path,
            container_name=container_name,
            labels=labels,
        )


__all__ = ["DEFAULT_SANDBOX_CONTAINER_IMAGE", "SandboxedExecTool"]
