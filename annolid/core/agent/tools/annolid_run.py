"""In-process ``annolid-run`` CLI tool wrapper with policy and path sandboxing."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import shlex
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from threading import Lock
from typing import Any, Sequence

from annolid.engine.cli import main as annolid_run_main

from .annolid_run_policy import AnnolidRunPolicyMixin
from .annolid_run_sandbox import AnnolidRunSandboxMixin
from .common import (
    _normalize_allowed_read_roots,
    _resolve_read_path,
    _resolve_write_path,
)
from .function_base import FunctionTool

__all__ = ["AnnolidRunTool"]


class AnnolidRunTool(AnnolidRunSandboxMixin, AnnolidRunPolicyMixin, FunctionTool):
    """Run `annolid-run` commands through the in-process CLI entrypoint."""

    _CLI_LOCK = Lock()

    def __init__(
        self,
        *,
        allowed_dir: Path | None = None,
        allowed_read_roots: Sequence[str | Path] | None = None,
    ) -> None:
        self._allowed_dir = (
            Path(allowed_dir).expanduser().resolve()
            if allowed_dir is not None
            else None
        )
        self._allowed_read_roots = _normalize_allowed_read_roots(
            self._allowed_dir, allowed_read_roots
        )

    @property
    def name(self) -> str:
        return "annolid_run"

    @property
    def description(self) -> str:
        return (
            "Run an `annolid-run` CLI command through Annolid's in-process engine "
            "entrypoint. Use this for agent, memory, update, predict, train, and "
            "other supported `annolid-run` subcommands. Mutating commands require "
            "`allow_mutation=true`."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {"type": "string", "minLength": 1},
                "argv": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                },
                "working_dir": {"type": "string"},
                "allow_mutation": {"type": "boolean"},
            },
        }

    async def execute(self, **kwargs: Any) -> str:
        try:
            argv = self._normalize_argv(kwargs.get("command"), kwargs.get("argv"))
        except ValueError as exc:
            return json.dumps(
                {
                    "ok": False,
                    "argv": [],
                    "error": str(exc),
                },
                ensure_ascii=False,
            )
        allow_mutation = bool(kwargs.get("allow_mutation", False))
        is_mutating = self._is_mutating(argv)
        if is_mutating and not allow_mutation:
            return json.dumps(
                {
                    "ok": False,
                    "argv": argv,
                    "error": (
                        "This `annolid-run` command may modify state. "
                        "Retry with allow_mutation=true only when that is intended."
                    ),
                },
                ensure_ascii=False,
            )
        try:
            working_dir = self._resolve_working_dir(
                kwargs.get("working_dir"),
                require_write=bool(allow_mutation or is_mutating),
            )
            self._validate_argv_paths(
                argv, working_dir=working_dir, allow_mutation=allow_mutation
            )
        except (PermissionError, ValueError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "argv": argv,
                    "error": str(exc),
                },
                ensure_ascii=False,
            )
        return await asyncio.to_thread(
            self._run_cli,
            argv,
            working_dir,
            allow_mutation,
            allowed_dir=self._allowed_dir,
        )

    def _normalize_argv(self, command: Any, argv: Any) -> list[str]:
        parsed: list[str]
        if isinstance(argv, list) and argv:
            parsed = [str(item) for item in argv if str(item).strip()]
        else:
            parsed = shlex.split(str(command or "").strip())
        if not parsed:
            raise ValueError("Provide `command` or `argv` for annolid_run.")
        lowered = [part.strip() for part in parsed]
        for prefix in self._PREFIXES:
            if len(lowered) >= len(prefix) and tuple(lowered[: len(prefix)]) == prefix:
                parsed = parsed[len(prefix) :]
                break
        if parsed and str(parsed[0] or "").strip().lower() == "help":
            topic = [str(part) for part in parsed[1:] if str(part).strip()]
            if topic and topic[0].lower() in {"annolid-run", "annolid", "cli"}:
                topic = topic[1:]
            if len(topic) >= 2 and str(topic[0]).strip().lower() in {
                "train",
                "predict",
            }:
                parsed = [topic[0], topic[1], "--help-model"]
            else:
                parsed = [*topic, "--help"] if topic else ["--help"]
        if not parsed:
            raise ValueError("No annolid-run subcommand was provided.")
        return parsed

    def _resolve_working_dir(
        self, raw_path: Any, *, require_write: bool = False
    ) -> Path | None:
        text = str(raw_path or "").strip()
        if not text:
            return self._allowed_dir
        if require_write and self._allowed_dir is not None:
            return _resolve_write_path(text, allowed_dir=self._allowed_dir)
        return _resolve_read_path(
            text,
            allowed_dir=self._allowed_dir,
            allowed_read_roots=self._allowed_read_roots,
        )

    @classmethod
    def _run_cli(
        cls,
        argv: Sequence[str],
        working_dir: Path | None,
        allow_mutation: bool,
        *,
        allowed_dir: Path | None = None,
    ) -> str:
        stdout_buffer = io.StringIO()
        stderr_buffer = io.StringIO()
        exit_code: Any = 0
        with cls._CLI_LOCK:
            try:
                prev_cwd: Path | None = Path.cwd()
            except OSError:
                prev_cwd = None
            prev_runs_root = os.environ.get("ANNOLID_RUNS_ROOT")
            overrode_runs_root = False
            try:
                if allowed_dir is not None:
                    allowed_resolved = allowed_dir.expanduser().resolve()
                    keep_existing = False
                    if prev_runs_root:
                        try:
                            existing_runs = Path(prev_runs_root).expanduser().resolve()
                            keep_existing = existing_runs == allowed_resolved or (
                                allowed_resolved in existing_runs.parents
                            )
                        except OSError:
                            keep_existing = False
                    if not keep_existing:
                        os.environ["ANNOLID_RUNS_ROOT"] = str(
                            allowed_resolved / ".annolid" / "logs" / "runs"
                        )
                        overrode_runs_root = True
                if working_dir is not None:
                    os.chdir(working_dir)
                with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
                    try:
                        exit_code = annolid_run_main(list(argv))
                    except SystemExit as exc:
                        if exc.code is None:
                            exit_code = 0
                        elif isinstance(exc.code, int):
                            exit_code = exc.code
                        else:
                            stderr_buffer.write(f"{exc.code}\n")
                            exit_code = 1
            except OSError as exc:
                stderr_buffer.write(f"{exc}\n")
                exit_code = 1
            finally:
                if overrode_runs_root:
                    if prev_runs_root is None:
                        os.environ.pop("ANNOLID_RUNS_ROOT", None)
                    else:
                        os.environ["ANNOLID_RUNS_ROOT"] = prev_runs_root
                if prev_cwd is not None:
                    with contextlib.suppress(OSError):
                        os.chdir(prev_cwd)
        stdout_text = stdout_buffer.getvalue()
        stderr_text = stderr_buffer.getvalue()
        return json.dumps(
            {
                "ok": int(exit_code or 0) == 0,
                "exit_code": int(exit_code or 0),
                "argv": list(argv),
                "working_dir": str(working_dir) if working_dir is not None else "",
                "allow_mutation": bool(allow_mutation),
                "stdout": stdout_text,
                "stderr": stderr_text,
            },
            ensure_ascii=False,
        )
