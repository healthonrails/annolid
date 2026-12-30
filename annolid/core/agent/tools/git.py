from __future__ import annotations

import asyncio
import json
import logging
import shlex
from pathlib import Path
from typing import Any, ClassVar, Sequence

from annolid.utils.safe_http import validate_http_url

from .function_base import FunctionTool
from .common import _resolve_read_path

logger = logging.getLogger(__name__)


class _RepoCliTool(FunctionTool):
    def __init__(
        self,
        *,
        allowed_dir: Path | None = None,
        allowed_read_roots: Sequence[str | Path] | None = None,
        timeout: int = 20,
        max_chars: int = 20000,
    ):
        self._allowed_dir = allowed_dir
        self._allowed_read_roots = tuple(allowed_read_roots or ())
        self._timeout = int(timeout)
        self._max_chars = int(max_chars)

    def _resolve_repo_path(self, repo_path: str | None) -> Path:
        candidate = str(repo_path or ".")
        return _resolve_read_path(
            candidate,
            allowed_dir=self._allowed_dir,
            allowed_read_roots=self._allowed_read_roots,
        )

    async def _run_command(self, args: Sequence[str], *, repo_path: Path) -> str:
        payload: dict[str, Any] = {
            "command": list(args),
            "repo_path": str(repo_path),
        }
        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                cwd=str(repo_path),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=self._timeout
                )
            except asyncio.TimeoutError:
                proc.kill()
                try:
                    await proc.wait()
                except (OSError, RuntimeError):
                    logger.debug(
                        "Failed waiting for timed-out subprocess %s",
                        args[0],
                        exc_info=True,
                    )
                payload["error"] = (
                    f"Command timed out after {self._timeout} seconds: {' '.join(args)}"
                )
                return json.dumps(payload)
            except asyncio.CancelledError:
                proc.kill()
                try:
                    await proc.wait()
                except (OSError, RuntimeError):
                    logger.debug(
                        "Failed waiting for cancelled subprocess %s",
                        args[0],
                        exc_info=True,
                    )
                raise
        except FileNotFoundError:
            payload["error"] = f"Command not found: {args[0]}"
            return json.dumps(payload)
        except Exception as exc:
            payload["error"] = str(exc)
            return json.dumps(payload)

        stdout_text = (stdout or b"").decode("utf-8", errors="replace")
        stderr_text = (stderr or b"").decode("utf-8", errors="replace")
        combined = stdout_text
        if stderr_text.strip():
            combined = (
                f"{stdout_text}\nSTDERR:\n{stderr_text}" if stdout_text else stderr_text
            )
        truncated = False
        if len(combined) > self._max_chars:
            combined = combined[: self._max_chars]
            truncated = True

        payload.update(
            {
                "exit_code": int(proc.returncode or 0),
                "truncated": truncated,
                "output": combined,
            }
        )
        return json.dumps(payload)


class GitCliTool(_RepoCliTool):
    _READ_ONLY_PREFIXES: tuple[tuple[str, ...], ...] = (
        ("status",),
        ("diff",),
        ("log",),
        ("show",),
        ("rev-parse",),
    )
    _READ_ONLY_EXACT: frozenset[tuple[str, ...]] = frozenset(
        {
            ("branch", "--show-current"),
            ("remote", "-v"),
            ("remote", "--verbose"),
        }
    )
    _SAFE_ZERO_ARG_GLOBAL_FLAGS: frozenset[str] = frozenset(
        {
            "--no-pager",
            "-p",
            "--no-replace-objects",
            "--bare",
            "--literal-pathspecs",
            "--glob-pathspecs",
            "--noglob-pathspecs",
            "--icase-pathspecs",
            "--no-optional-locks",
            "--no-advice",
            "--version",
            "-v",
            "--help",
            "-h",
        }
    )
    _VALUE_TAKING_GLOBAL_FLAGS: frozenset[str] = frozenset(
        {
            "-c",
            "--config",
            "--config-env",
            "--exec-path",
            "--git-dir",
            "--work-tree",
            "--namespace",
            "--super-prefix",
            "--attr-source",
        }
    )
    _MUTATING_SUBCOMMANDS: ClassVar[set[str]] = {
        "add",
        "commit",
        "push",
        "pull",
        "merge",
        "rebase",
        "reset",
        "clean",
        "checkout",
        "switch",
        "cherry-pick",
        "revert",
        "tag",
        "fetch",
        "stash",
    }

    @property
    def name(self) -> str:
        return "git_cli"

    @property
    def description(self) -> str:
        return (
            "Run git CLI arguments in a repository. "
            "Mutating operations require allow_mutation=true. "
            "Accepts either args=[...] or command='git ...'."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "repo_path": {"type": "string"},
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 32,
                },
                "command": {"type": "string", "minLength": 1},
                "allow_mutation": {"type": "boolean"},
            },
            "required": [],
        }

    @staticmethod
    def _normalize_args(
        *,
        args: list[str] | None,
        command: str | None,
    ) -> list[str]:
        normalized = [
            str(a or "").strip() for a in list(args or []) if str(a or "").strip()
        ]
        if normalized:
            return normalized
        cmd_text = str(command or "").strip()
        if not cmd_text:
            return []
        parsed = [
            str(a or "").strip() for a in shlex.split(cmd_text) if str(a or "").strip()
        ]
        if parsed and parsed[0].lower() == "git":
            parsed = parsed[1:]
        return parsed

    _READ_ONLY_SUBCOMMANDS: ClassVar[set[str]] = {
        "status",
        "diff",
        "log",
        "show",
        "rev-parse",
        "rev-list",
        "ls-files",
        "ls-tree",
        "blame",
        "describe",
        "shortlog",
        "grep",
        "cat-file",
        "merge-base",
        "name-rev",
        "for-each-ref",
        "version",
        "--version",
    }
    _BLOCKED_OPTION_PREFIXES: tuple[str, ...] = (
        "-c",
        "--config",
        "--config-env",
        "--exec",
        "--exec-path",
        "--git-dir",
        "--work-tree",
        "--namespace",
        "--super-prefix",
        "--attr-source",
        "--upload-pack",
        "--receive-pack",
        "--ext-diff",
        "--textconv",
        "--open-files-in-pager",
        "--paginate",
        "--output",
        "--no-index",
        "--file",
        "--orderfile",
        "--exclude-from",
        "--exclude-per-directory",
        "--mailmap",
        "--pathspec-from-file",
        "--batch-command",
        "--contents",
        "--ignore-revs-file",
    )

    @classmethod
    def _has_dangerous_option(cls, args: Sequence[str]) -> bool:
        subcommand = ""
        for raw in args:
            token = str(raw or "").strip()
            if not token:
                continue
            if token == "--":
                break
            lowered = token.lower()
            for prefix in cls._BLOCKED_OPTION_PREFIXES:
                if lowered == prefix or lowered.startswith(prefix + "="):
                    return True
            # Also catch attached short -c / -C forms like -ccore.pager=... or -C/outside/repo
            if lowered.startswith("-c") and len(token) > 2:
                return True
            if not subcommand:
                if token.startswith("-"):
                    # Fail closed on unknown global flags before the subcommand so
                    # value-taking flags (e.g. `--namespace foo grep -O ...`) cannot
                    # spoof the parsed subcommand.
                    if lowered not in cls._SAFE_ZERO_ARG_GLOBAL_FLAGS:
                        return True
                    continue
                subcommand = lowered
            # Block `git grep -O<pager>` (short --open-files-in-pager) and `-f<file>` (short --file).
            if (
                subcommand == "grep"
                and token.startswith("-")
                and not token.startswith("--")
            ):
                if token == "-O" or token.startswith("-O") or "f" in token[1:]:
                    return True
            # Block `git diff/show/log -O<orderfile>` (reads arbitrary local files).
            if subcommand in {"diff", "show", "log"} and (
                token == "-O" or token.startswith("-O")
            ):
                return True
            # Block `git ls-files -X<file>` (short --exclude-from).
            if subcommand == "ls-files" and (token == "-X" or token.startswith("-X")):
                return True
            # Block `git blame -S<revs-file>` (short --ignore-revs-file / revs file).
            if subcommand == "blame" and (token == "-S" or token.startswith("-S")):
                return True
            # Block local file:// protocol targets in remote transfer subcommands.
            if subcommand in {"clone", "fetch", "pull", "push", "ls-remote"} and (
                lowered.startswith("file://")
            ):
                return True
        return False

    @staticmethod
    def _is_read_only_symbolic_ref(norm: Sequence[str]) -> bool:
        """Allow strictly read-only `git symbolic-ref [--short] [-q|--quiet] [--no-recurse] <name>`."""
        allowed_opts = frozenset({"-q", "--quiet", "--short", "--no-recurse"})
        positional: list[str] = []
        after_double_dash = False
        for raw in norm[1:]:
            tok = str(raw or "").strip()
            if not tok:
                continue
            if not after_double_dash and tok == "--":
                after_double_dash = True
                continue
            if not after_double_dash and tok.startswith("-"):
                if tok.lower() not in allowed_opts:
                    return False
                continue
            positional.append(tok)
        return len(positional) == 1

    @classmethod
    def _is_read_only(cls, args: Sequence[str]) -> bool:
        norm = tuple(str(a or "").strip() for a in args if str(a or "").strip())
        if not norm:
            return False
        if cls._has_dangerous_option(norm):
            return False
        lowered_norm = tuple(tok.lower() for tok in norm)
        if lowered_norm in cls._READ_ONLY_EXACT:
            return True
        for prefix in cls._READ_ONLY_PREFIXES:
            if len(norm) >= len(prefix) and lowered_norm[: len(prefix)] == prefix:
                return True
        sub = lowered_norm[0]
        if sub in cls._MUTATING_SUBCOMMANDS:
            return False
        if sub == "symbolic-ref":
            return cls._is_read_only_symbolic_ref(norm)
        # Fail closed: only explicitly vetted read-only subcommands are allowed
        # without allow_mutation=True.
        return sub in cls._READ_ONLY_SUBCOMMANDS

    async def execute(
        self,
        args: list[str] | None = None,
        command: str | None = None,
        repo_path: str = ".",
        allow_mutation: bool = False,
        **kwargs: Any,
    ) -> str:
        del kwargs
        try:
            repo = self._resolve_repo_path(repo_path)
        except PermissionError as exc:
            return json.dumps({"error": str(exc), "repo_path": str(repo_path)})
        try:
            normalized = self._normalize_args(args=args, command=command)
        except ValueError as exc:
            return json.dumps(
                {
                    "error": f"Invalid git command syntax: {exc}",
                    "repo_path": str(repo),
                }
            )
        if not normalized:
            return json.dumps(
                {
                    "error": "Provide non-empty git args or command.",
                    "repo_path": str(repo),
                }
            )
        if self._has_dangerous_option(normalized):
            return json.dumps(
                {
                    "error": (
                        "Blocked unsafe git option (-c/--config-env/--exec-path/"
                        "--git-dir/--work-tree/--upload-pack/--receive-pack/--ext-diff/--output)."
                    ),
                    "repo_path": str(repo),
                    "command": ["git", *normalized],
                }
            )
        if not self._is_read_only(normalized) and not bool(allow_mutation):
            return json.dumps(
                {
                    "error": (
                        "Blocked mutating git command. "
                        "Set allow_mutation=true for explicit operator-approved writes."
                    ),
                    "repo_path": str(repo),
                    "command": ["git", *normalized],
                }
            )
        return await self._run_command(["git", *normalized], repo_path=repo)


class GitHubCliTool(_RepoCliTool):
    _READ_ONLY_PREFIXES: tuple[tuple[str, ...], ...] = (
        ("auth", "status"),
        ("pr", "status"),
        ("pr", "checks"),
        ("pr", "view"),
        ("pr", "list"),
        ("issue", "view"),
        ("issue", "list"),
        ("repo", "view"),
        ("run", "list"),
        ("run", "view"),
    )
    _MUTATING_PREFIXES: tuple[tuple[str, ...], ...] = (
        ("pr", "create"),
        ("pr", "merge"),
        ("pr", "close"),
        ("pr", "comment"),
        ("issue", "create"),
        ("issue", "edit"),
        ("issue", "comment"),
        ("release", "create"),
        ("release", "delete"),
        ("workflow", "run"),
    )

    @property
    def name(self) -> str:
        return "gh_cli"

    @property
    def description(self) -> str:
        return (
            "Run gh CLI arguments in a repository. "
            "Mutating operations require allow_mutation=true. "
            "Accepts either args=[...] or command='gh ...'."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "repo_path": {"type": "string"},
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 40,
                },
                "command": {"type": "string", "minLength": 1},
                "allow_mutation": {"type": "boolean"},
            },
            "required": [],
        }

    @staticmethod
    def _normalize_args(
        *,
        args: list[str] | None,
        command: str | None,
    ) -> list[str]:
        normalized = [
            str(a or "").strip() for a in list(args or []) if str(a or "").strip()
        ]
        if normalized:
            return normalized
        cmd_text = str(command or "").strip()
        if not cmd_text:
            return []
        parsed = [
            str(a or "").strip() for a in shlex.split(cmd_text) if str(a or "").strip()
        ]
        if parsed and parsed[0].lower() == "gh":
            parsed = parsed[1:]
        return parsed

    _BLOCKED_HOST_SUFFIXES: tuple[str, ...] = (
        ".localhost",
        ".local",
        ".internal",
        ".localdomain",
    )

    @classmethod
    def _validate_gh_hostname(
        cls,
        host_val: str,
        *,
        flag_label: str = "--hostname",
    ) -> str | None:
        raw_host = str(host_val or "").strip()
        if not raw_host:
            return f"Blocked unsafe gh option: {flag_label} requires a public hostname."
        host_low = raw_host.lower().rstrip(".")
        if host_low in {
            "localhost",
            "metadata",
            "metadata.google.internal",
        } or any(host_low.endswith(suffix) for suffix in cls._BLOCKED_HOST_SUFFIXES):
            return f"Blocked unsafe gh {flag_label} target: {raw_host!r}"
        target_url = raw_host if "://" in raw_host else f"https://{raw_host}"
        try:
            validate_http_url(
                target_url,
                allowed_schemes=("https",),
                allow_private=False,
                allow_loopback=False,
                resolve_dns=True,
            )
        except ValueError as exc:
            # Allow offline/unresolvable public hostnames if static host/IP/scheme
            # checks pass, while still blocking any DNS resolution to private IPs.
            if "Cannot resolve hostname:" in str(exc):
                try:
                    validate_http_url(
                        target_url,
                        allowed_schemes=("https",),
                        allow_private=False,
                        allow_loopback=False,
                        resolve_dns=False,
                    )
                except ValueError as shape_exc:
                    return f"Blocked unsafe gh {flag_label} target: {shape_exc}"
                return None
            return f"Blocked unsafe gh {flag_label} target: {exc}"
        return None

    @classmethod
    def _validate_gh_repo_arg(cls, repo_val: str) -> str | None:
        raw = str(repo_val or "").strip()
        if not raw:
            return None
        if "://" in raw:
            return cls._validate_gh_hostname(raw, flag_label="-R/--repo")
        parts = [part for part in raw.split("/") if part != ""]
        if len(parts) >= 3:
            return cls._validate_gh_hostname(parts[0], flag_label="-R/--repo")
        return None

    @classmethod
    def _dangerous_option_error(
        cls,
        args: Sequence[str],
        *,
        allow_mutation: bool,
    ) -> str | None:
        tokens = [str(a or "").strip() for a in args if str(a or "").strip()]
        non_flag_lower = [tok.lower() for tok in tokens if not tok.startswith("-")]
        is_auth_status = len(non_flag_lower) >= 2 and non_flag_lower[:2] == [
            "auth",
            "status",
        ]
        idx = 0
        while idx < len(tokens):
            token = tokens[idx]
            if token == "--":
                break
            lowered = token.lower()
            if is_auth_status and (
                lowered == "--show-token"
                or lowered.startswith("--show-token=")
                or (
                    token.startswith("-")
                    and not token.startswith("--")
                    and "t" in token[1:]
                )
            ):
                return (
                    "Blocked unsafe gh option (--show-token/-t exposes "
                    "authentication tokens)."
                )
            if not allow_mutation and lowered in {"--web", "-w"}:
                return (
                    "Blocked unsafe gh option (--web/-w launches a browser and is "
                    "not permitted in read-only mode)."
                )
            if lowered == "--hostname" or lowered.startswith("--hostname="):
                host_val = (
                    token.split("=", 1)[1].strip()
                    if "=" in token
                    else (tokens[idx + 1].strip() if idx + 1 < len(tokens) else "")
                )
                host_err = cls._validate_gh_hostname(host_val, flag_label="--hostname")
                if host_err:
                    return host_err
                if "=" not in token:
                    idx += 1
            elif (
                lowered == "--repo"
                or lowered.startswith("--repo=")
                or token == "-R"
                or token.startswith("-R=")
                or (token.startswith("-R") and len(token) > 2)
            ):
                if "=" in token:
                    repo_val = token.split("=", 1)[1].strip()
                elif token.startswith("-R") and len(token) > 2:
                    repo_val = token[2:].strip()
                else:
                    repo_val = tokens[idx + 1].strip() if idx + 1 < len(tokens) else ""
                repo_err = cls._validate_gh_repo_arg(repo_val)
                if repo_err:
                    return repo_err
                if token in {"-R", "--repo"}:
                    idx += 1
            idx += 1
        return None

    @classmethod
    def _is_read_only(cls, args: Sequence[str]) -> bool:
        norm = tuple(str(a or "").strip() for a in args if str(a or "").strip())
        if not norm:
            return False
        if cls._dangerous_option_error(norm, allow_mutation=False):
            return False
        for prefix in cls._READ_ONLY_PREFIXES:
            if len(norm) >= len(prefix) and norm[: len(prefix)] == prefix:
                return True
        for prefix in cls._MUTATING_PREFIXES:
            if len(norm) >= len(prefix) and norm[: len(prefix)] == prefix:
                return False
        # Conservative default for unknown gh command groups.
        return False

    async def execute(
        self,
        args: list[str] | None = None,
        command: str | None = None,
        repo_path: str = ".",
        allow_mutation: bool = False,
        **kwargs: Any,
    ) -> str:
        del kwargs
        try:
            repo = self._resolve_repo_path(repo_path)
        except PermissionError as exc:
            return json.dumps({"error": str(exc), "repo_path": str(repo_path)})
        try:
            normalized = self._normalize_args(args=args, command=command)
        except ValueError as exc:
            return json.dumps(
                {
                    "error": f"Invalid gh command syntax: {exc}",
                    "repo_path": str(repo),
                }
            )
        if not normalized:
            return json.dumps(
                {
                    "error": "Provide non-empty gh args or command.",
                    "repo_path": str(repo),
                }
            )
        option_error = self._dangerous_option_error(
            normalized, allow_mutation=bool(allow_mutation)
        )
        if option_error:
            return json.dumps(
                {
                    "error": option_error,
                    "repo_path": str(repo),
                    "command": ["gh", *normalized],
                }
            )
        if not self._is_read_only(normalized) and not bool(allow_mutation):
            return json.dumps(
                {
                    "error": (
                        "Blocked mutating gh command. "
                        "Set allow_mutation=true for explicit operator-approved writes."
                    ),
                    "repo_path": str(repo),
                    "command": ["gh", *normalized],
                }
            )
        return await self._run_command(["gh", *normalized], repo_path=repo)


class GitStatusTool(_RepoCliTool):
    @property
    def name(self) -> str:
        return "git_status"

    @property
    def read_only(self) -> bool:
        return True

    @property
    def description(self) -> str:
        return "Show git working tree status for a local repository."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "repo_path": {"type": "string"},
                "short": {"type": "boolean"},
            },
            "required": [],
        }

    async def execute(
        self, repo_path: str = ".", short: bool = True, **kwargs: Any
    ) -> str:
        del kwargs
        try:
            repo = self._resolve_repo_path(repo_path)
        except PermissionError as exc:
            return json.dumps({"error": str(exc), "repo_path": str(repo_path)})
        args = ["git", "status"]
        if bool(short):
            args.extend(["--short", "--branch"])
        return await self._run_command(args, repo_path=repo)


class GitDiffTool(_RepoCliTool):
    @property
    def name(self) -> str:
        return "git_diff"

    @property
    def read_only(self) -> bool:
        return True

    @property
    def description(self) -> str:
        return "Show git diff for local changes or a target revision/range."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "repo_path": {"type": "string"},
                "cached": {"type": "boolean"},
                "target": {"type": "string"},
                "name_only": {"type": "boolean"},
            },
            "required": [],
        }

    async def execute(
        self,
        repo_path: str = ".",
        cached: bool = False,
        target: str | None = None,
        name_only: bool = False,
        **kwargs: Any,
    ) -> str:
        del kwargs
        try:
            repo = self._resolve_repo_path(repo_path)
        except PermissionError as exc:
            return json.dumps({"error": str(exc), "repo_path": str(repo_path)})
        args = ["git", "diff"]
        if bool(cached):
            args.append("--cached")
        if bool(name_only):
            args.append("--name-only")
        target_text = str(target or "").strip()
        if target_text:
            if target_text.startswith("-"):
                return json.dumps(
                    {
                        "error": "Invalid git diff target: option-like values starting with '-' are not allowed.",
                        "repo_path": str(repo),
                        "target": target_text,
                    }
                )
            args.append(target_text)
        return await self._run_command(args, repo_path=repo)


class GitLogTool(_RepoCliTool):
    @property
    def name(self) -> str:
        return "git_log"

    @property
    def read_only(self) -> bool:
        return True

    @property
    def description(self) -> str:
        return "Show recent git commit history."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "repo_path": {"type": "string"},
                "max_count": {"type": "integer", "minimum": 1, "maximum": 200},
                "oneline": {"type": "boolean"},
            },
            "required": [],
        }

    async def execute(
        self,
        repo_path: str = ".",
        max_count: int = 10,
        oneline: bool = True,
        **kwargs: Any,
    ) -> str:
        del kwargs
        try:
            repo = self._resolve_repo_path(repo_path)
        except PermissionError as exc:
            return json.dumps({"error": str(exc), "repo_path": str(repo_path)})
        count = max(1, min(int(max_count), 200))
        args = ["git", "log", f"--max-count={count}"]
        if bool(oneline):
            args.append("--oneline")
        return await self._run_command(args, repo_path=repo)


class GitHubPrStatusTool(_RepoCliTool):
    @property
    def name(self) -> str:
        return "github_pr_status"

    @property
    def read_only(self) -> bool:
        return True

    @property
    def description(self) -> str:
        return "Show GitHub pull request status for the current branch using gh CLI."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"repo_path": {"type": "string"}},
            "required": [],
        }

    async def execute(self, repo_path: str = ".", **kwargs: Any) -> str:
        del kwargs
        try:
            repo = self._resolve_repo_path(repo_path)
        except PermissionError as exc:
            return json.dumps({"error": str(exc), "repo_path": str(repo_path)})
        return await self._run_command(["gh", "pr", "status"], repo_path=repo)


class GitHubPrChecksTool(_RepoCliTool):
    @property
    def name(self) -> str:
        return "github_pr_checks"

    @property
    def read_only(self) -> bool:
        return True

    @property
    def description(self) -> str:
        return "Show GitHub pull request checks for the current branch using gh CLI."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"repo_path": {"type": "string"}},
            "required": [],
        }

    async def execute(self, repo_path: str = ".", **kwargs: Any) -> str:
        del kwargs
        try:
            repo = self._resolve_repo_path(repo_path)
        except PermissionError as exc:
            return json.dumps({"error": str(exc), "repo_path": str(repo_path)})
        return await self._run_command(["gh", "pr", "checks"], repo_path=repo)


__all__ = [
    "_RepoCliTool",
    "GitCliTool",
    "GitHubCliTool",
    "GitStatusTool",
    "GitDiffTool",
    "GitLogTool",
    "GitHubPrStatusTool",
    "GitHubPrChecksTool",
]
