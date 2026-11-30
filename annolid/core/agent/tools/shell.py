from __future__ import annotations

import asyncio
import contextlib
import os
import re
from pathlib import Path
from typing import Any, Awaitable, Callable

from annolid.core.agent.security_network import contains_private_url_target

from .function_base import FunctionTool


class ExecTool(FunctionTool):
    _MAX_CAPTURE_BYTES = 256 * 1024
    _MAX_OUTPUT_CHARS = 10000
    _READ_CHUNK_BYTES = 8192

    _BENIGN_DEVICE_PATHS = frozenset(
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

    _SENSITIVE_ENV_EXACT = frozenset(
        {
            "ANNOLID_SKILL_SIGNING_KEY",
            "ANTIGRAVITY_CSRF_TOKEN",
            "ANTIGRAVITY_LS_ADDRESS",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "GH_TOKEN",
            "GITHUB_TOKEN",
        }
    )
    _SENSITIVE_ENV_SUBSTRINGS = (
        "_API_KEY",
        "_SECRET",
        "_TOKEN",
        "_PASSWORD",
        "_PASSWD",
        "_PRIVATE_KEY",
        "_CREDENTIAL",
        "_AUTH",
    )
    _ENV_PATH_VARS = (
        "HOME",
        "OLDPWD",
        "TMPDIR",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "USERPROFILE",
    )

    def __init__(
        self,
        timeout: int = 60,
        working_dir: str | None = None,
        deny_patterns: list[str] | None = None,
        allow_patterns: list[str] | None = None,
        restrict_to_workspace: bool = True,
    ):
        self.timeout = timeout
        self.working_dir = working_dir
        self.deny_patterns = deny_patterns or [
            r"(?:^|[\s;&|(`])rm\s+(?:[^\n;&|]*\s)?(?:-[a-z]*[rf][a-z]*|--recursive|--force)\b",
            r"\bdel\s+/[fq]\b",
            r"\brmdir\s+/s\b",
            r"\b(format|mkfs|diskpart)\b",
            r"\bdd\s+if=",
            r">\s*/dev/sd",
            r"\b(shutdown|reboot|poweroff)\b",
            r":\(\)\s*\{.*\};\s*:",
        ]
        self.allow_patterns = allow_patterns or []
        self.restrict_to_workspace = restrict_to_workspace
        self._workspace_root = (
            Path(working_dir).expanduser().resolve() if working_dir else None
        )

    def _resolve_effective_cwd(self, working_dir: str | None) -> str:
        if not working_dir:
            if self._workspace_root is not None:
                return str(self._workspace_root)
            return self.working_dir or os.getcwd()
        candidate = Path(working_dir).expanduser()
        if not candidate.is_absolute() and self._workspace_root is not None:
            return str((self._workspace_root / candidate).resolve())
        return str(candidate.resolve())

    @property
    def name(self) -> str:
        return "exec"

    @property
    def description(self) -> str:
        return "Execute a shell command and return stdout/stderr."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "working_dir": {"type": "string"},
            },
            "required": ["command"],
        }

    @classmethod
    async def _read_stream_bounded(
        cls,
        stream: asyncio.StreamReader | None,
        *,
        max_bytes: int | None = None,
    ) -> tuple[bytes, int]:
        """Read a stream completely while retaining at most ``max_bytes`` in memory."""
        if stream is None:
            return b"", 0
        cap = cls._MAX_CAPTURE_BYTES if max_bytes is None else max(0, int(max_bytes))
        captured = bytearray()
        overflow_bytes = 0
        while True:
            chunk = await stream.read(cls._READ_CHUNK_BYTES)
            if not chunk:
                break
            remaining = cap - len(captured)
            if remaining > 0:
                captured.extend(chunk[:remaining])
                if len(chunk) > remaining:
                    overflow_bytes += len(chunk) - remaining
            else:
                overflow_bytes += len(chunk)
        return bytes(captured), overflow_bytes

    @classmethod
    async def _terminate_process(
        cls,
        proc: asyncio.subprocess.Process,
        *,
        on_abort: Callable[[], Awaitable[Any]] | None = None,
    ) -> None:
        if on_abort is not None:
            with contextlib.suppress(Exception):
                await on_abort()
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()

    @classmethod
    async def _collect_process_output(
        cls,
        proc: asyncio.subprocess.Process,
        *,
        timeout: int | float,
        on_abort: Callable[[], Awaitable[Any]] | None = None,
    ) -> tuple[bytes, bytes, int, int, int] | str:
        """Wait for ``proc`` with bounded stream capture and abort cleanup."""
        has_stream_readers = isinstance(
            proc.stdout, asyncio.StreamReader
        ) or isinstance(proc.stderr, asyncio.StreamReader)
        if not has_stream_readers:
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout
                )
            except asyncio.TimeoutError:
                await cls._terminate_process(proc, on_abort=on_abort)
                return f"Error: Command timed out after {timeout} seconds"
            except asyncio.CancelledError:
                await cls._terminate_process(proc, on_abort=on_abort)
                raise
            return (
                stdout or b"",
                stderr or b"",
                0,
                0,
                int(proc.returncode or 0),
            )

        stdout_task = asyncio.create_task(cls._read_stream_bounded(proc.stdout))
        stderr_task = asyncio.create_task(cls._read_stream_bounded(proc.stderr))
        wait_task = asyncio.create_task(proc.wait())
        try:
            (
                (stdout, out_overflow),
                (stderr, err_overflow),
                returncode,
            ) = await asyncio.wait_for(
                asyncio.gather(stdout_task, stderr_task, wait_task),
                timeout=timeout,
            )
            return stdout, stderr, out_overflow, err_overflow, int(returncode or 0)
        except asyncio.TimeoutError:
            await cls._terminate_process(proc, on_abort=on_abort)
            for task in (stdout_task, stderr_task, wait_task):
                if not task.done():
                    task.cancel()
            with contextlib.suppress(Exception):
                await asyncio.gather(
                    stdout_task, stderr_task, wait_task, return_exceptions=True
                )
            return f"Error: Command timed out after {timeout} seconds"
        except asyncio.CancelledError:
            await cls._terminate_process(proc, on_abort=on_abort)
            for task in (stdout_task, stderr_task, wait_task):
                if not task.done():
                    task.cancel()
            with contextlib.suppress(Exception):
                await asyncio.gather(
                    stdout_task, stderr_task, wait_task, return_exceptions=True
                )
            raise

    @classmethod
    def _format_process_output(
        cls,
        *,
        stdout: bytes,
        stderr: bytes,
        returncode: int,
        stdout_overflow_bytes: int = 0,
        stderr_overflow_bytes: int = 0,
    ) -> str:
        parts: list[str] = []
        if stdout:
            text = stdout.decode("utf-8", errors="replace")
            if stdout_overflow_bytes > 0:
                text += f"\n... (stdout truncated, {stdout_overflow_bytes} more bytes)"
            parts.append(text)
        if stderr:
            stderr_text = stderr.decode("utf-8", errors="replace")
            if stderr_overflow_bytes > 0:
                stderr_text += (
                    f"\n... (stderr truncated, {stderr_overflow_bytes} more bytes)"
                )
            if stderr_text.strip():
                parts.append(f"STDERR:\n{stderr_text}")
        if returncode != 0:
            parts.append(f"\nExit code: {returncode}")
        result = "\n".join(parts) if parts else "(no output)"
        if len(result) > cls._MAX_OUTPUT_CHARS:
            result = (
                result[: cls._MAX_OUTPUT_CHARS]
                + f"\n... (truncated, {len(result) - cls._MAX_OUTPUT_CHARS} more chars)"
            )
        return result

    async def execute(
        self, command: str, working_dir: str | None = None, **kwargs: Any
    ) -> str:
        del kwargs
        cwd = self._resolve_effective_cwd(working_dir)
        guard_error = self._guard_command(command, cwd)
        if guard_error:
            return guard_error

        env: dict[str, str] | None = None
        if self.restrict_to_workspace:
            workspace_root = self._workspace_root or Path(cwd).expanduser().resolve()
            env = self._build_sanitized_env(workspace_root)

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                env=env,
            )
            collected = await self._collect_process_output(proc, timeout=self.timeout)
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
            return f"Error executing command: {exc}"

    def _guard_command(self, command: str, cwd: str) -> str | None:
        cmd = command.strip()
        lower = cmd.lower()
        blocked_url, url_error = contains_private_url_target(cmd)
        if blocked_url:
            return (
                "Error: Command blocked by safety guard "
                f"(private or internal URL target: {url_error})"
            )
        for pattern in self.deny_patterns:
            if re.search(pattern, lower):
                return "Error: Command blocked by safety guard (dangerous pattern detected)"
        if self.allow_patterns and not any(
            re.search(p, lower) for p in self.allow_patterns
        ):
            return "Error: Command blocked by safety guard (not in allowlist)"
        if self.restrict_to_workspace:
            normalized_cmd = self._normalize_for_path_scan(cmd)
            candidates = (cmd, normalized_cmd)
            if any(
                "..\\" in candidate
                or "../" in candidate
                or re.search(r"(?:^|[\s'\"/\\;=])\.\.(?:$|[\s'\"/\\;|&])", candidate)
                for candidate in candidates
            ):
                return (
                    "Error: Command blocked by safety guard (path traversal detected)"
                )
            if re.search(
                r"(?:^|[;&|]\s*)eval(?:\s|$)|\bbase64\b[^\n;&|]*(?:-d|--decode)[^\n]*\|\s*(?:ba|z|da|a)?sh\b",
                lower,
            ):
                return (
                    "Error: Command blocked by safety guard "
                    "(dynamic shell evaluation blocked in workspace mode)"
                )
            cwd_path = Path(cwd).expanduser().resolve()
            workspace_root = self._workspace_root or cwd_path
            if not self._is_within_root(cwd_path, workspace_root):
                return (
                    "Error: Command blocked by safety guard "
                    "(working_dir outside the configured workspace)"
                )
            seen_paths: list[str] = []
            for candidate in candidates:
                for raw in self._extract_absolute_paths(candidate):
                    if raw not in seen_paths:
                        seen_paths.append(raw)
            for raw in seen_paths:
                stripped = raw.strip()
                # Reject `~otheruser` home lookups outside the workspace.
                if (
                    stripped.startswith("~")
                    and stripped != "~"
                    and not stripped.startswith("~/")
                ):
                    return (
                        "Error: Command blocked by safety guard "
                        "(home directory expansion outside working dir)"
                    )
                try:
                    p = Path(stripped).expanduser().resolve()
                except (OSError, RuntimeError):
                    return (
                        "Error: Command blocked by safety guard "
                        "(path could not be validated)"
                    )
                if str(p) in self._BENIGN_DEVICE_PATHS or str(p).startswith("/dev/fd/"):
                    continue
                if not self._is_within_root(p, workspace_root):
                    return (
                        "Error: Command blocked by safety guard "
                        "(path outside working dir)"
                    )
            for candidate in candidates:
                env_path_error = self._check_env_path_escapes(candidate, workspace_root)
                if env_path_error:
                    return env_path_error
            if any(
                re.search(
                    r"(?:^|[;&|]\s*)cd(?:\s*(?:[;&|]|$)|\s+-(?:\s|$|[;&|]))",
                    candidate,
                )
                for candidate in candidates
            ) and not self._is_within_root(Path.home().resolve(), workspace_root):
                return (
                    "Error: Command blocked by safety guard "
                    "(directory change outside working dir)"
                )
        return None

    @staticmethod
    def _normalize_for_path_scan(command: str) -> str:
        """De-obfuscate quote-split and backslash-escaped shell path tokens."""
        # Remove empty/adjacent quote pairs (e.g. /e''tc/passwd, /e"t"c/passwd, ..""/a)
        text = re.sub(r"''|\"\"", "", command)
        # Collapse quote boundaries embedded inside a single path token (e.g. /e"t"c -> /etc)
        text = re.sub(r"(?<=[^\s])['\"](?=[^\s])", "", text)
        # Collapse non-whitespace backslash escapes (e.g. /etc/\passwd -> /etc/passwd)
        text = re.sub(r"\\([^\s])", r"\1", text)
        return text

    @classmethod
    def _build_sanitized_env(cls, workspace_root: Path) -> dict[str, str]:
        """Strip sensitive tokens/keys and anchor HOME to workspace for host exec."""
        sanitized: dict[str, str] = {}
        for key, value in os.environ.items():
            upper = str(key).upper()
            if upper in cls._SENSITIVE_ENV_EXACT:
                continue
            if any(marker in upper for marker in cls._SENSITIVE_ENV_SUBSTRINGS):
                continue
            sanitized[key] = value
        sanitized["HOME"] = str(workspace_root)
        return sanitized

    @classmethod
    def _check_env_path_escapes(cls, command: str, workspace_root: Path) -> str | None:
        """Block shell environment-variable expansions (e.g. $HOME, ${HOME}) escaping workspace."""
        var_union = "|".join(cls._ENV_PATH_VARS)
        # Complex parameter expansions such as ${HOME:-/etc} cannot be statically validated.
        if re.search(rf"\$\{{(?:{var_union})[^}}]*[^A-Za-z0-9_}}][^}}]*\}}", command):
            return (
                "Error: Command blocked by safety guard "
                "(environment path expansion outside working dir)"
            )
        pattern = re.compile(
            rf"(?:\$\{{(?P<bvar>{var_union})\}}|\$(?P<svar>{var_union})(?![A-Za-z0-9_]))(?P<rest>[^\s\"'>;|<&]*)"
        )
        for match in pattern.finditer(command):
            var_name = match.group("bvar") or match.group("svar") or ""
            rest = str(match.group("rest") or "")
            if var_name == "HOME":
                base = str(Path.home())
            elif var_name == "OLDPWD":
                return (
                    "Error: Command blocked by safety guard "
                    "(environment path expansion outside working dir)"
                )
            else:
                base = str(os.environ.get(var_name) or "").strip()
                if not base:
                    return (
                        "Error: Command blocked by safety guard "
                        "(environment path expansion outside working dir)"
                    )
            try:
                resolved = Path(f"{base}{rest}").expanduser().resolve()
            except (OSError, RuntimeError):
                return (
                    "Error: Command blocked by safety guard "
                    "(environment path could not be validated)"
                )
            if not cls._is_within_root(resolved, workspace_root):
                return (
                    "Error: Command blocked by safety guard "
                    "(environment path expansion outside working dir)"
                )
        return None

    @staticmethod
    def _extract_absolute_paths(command: str) -> list[str]:
        """Extract absolute and home-relative paths from shell arguments.

        The delimiter set includes ``=`` so paths in options such as
        ``--output=/tmp/result`` cannot bypass the workspace guard.
        """
        posix_paths = re.findall(
            r"(?:^|[\s|>&;=('\"])(/[^\s\"'>;|<&]+)",
            command,
        )
        home_paths = re.findall(
            r"(?:^|[\s|>&;=('\"])(~[^\s\"'>;|<&]*)",
            command,
        )
        return posix_paths + home_paths

    @staticmethod
    def _is_within_root(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False


__all__ = ["ExecTool"]
