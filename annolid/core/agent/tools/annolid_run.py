from __future__ import annotations

import asyncio
import io
import json
import os
import shlex
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from threading import Lock
from typing import Any, Sequence

from annolid.engine.cli import main as annolid_run_main

from .common import (
    _is_within_root,
    _normalize_allowed_read_roots,
    _resolve_read_path,
    _resolve_write_path,
)
from .function_base import FunctionTool


class AnnolidRunTool(FunctionTool):
    """Run `annolid-run` commands through the in-process CLI entrypoint."""

    _CLI_LOCK = Lock()

    _MUTATING_SUBCOMMANDS = frozenset(
        {
            "agent",
            "agent-behavior",
            "agent-config-migrate",
            "agent-cron-add",
            "agent-cron-enable",
            "agent-cron-remove",
            "agent-cron-run",
            "agent-eval",
            "agent-meta-learning-maintenance-run",
            "agent-onboard",
            "agent-secrets-migrate",
            "agent-secrets-remove",
            "agent-secrets-set",
            "agent-skills-import",
            "agent-update",
            "citations-format",
            "citations-remove",
            "citations-upsert",
            "collect-labels",
            "dino-kpseg-embeddings",
            "dino-kpseg-precompute",
            "dino-kpseg-split",
            "export-pose",
            "glitter2-export",
            "import-deeplabcut-training-data",
            "import-pose",
            "index-to-yolo",
            "predict",
            "repair-tracks",
            "report",
            "segment-body-parts",
            "sim2real",
            "tracking-stats",
            "train",
            "zone-analysis",
        }
    )
    _MUTATING_OPERATOR_VERBS = frozenset(
        {
            "add",
            "analyze",
            "build-regression",
            "bundle",
            "delete",
            "download",
            "eval",
            "evaluate",
            "export",
            "flush",
            "gate",
            "generate",
            "import",
            "install",
            "iterate",
            "login",
            "logout",
            "migrate",
            "narrate",
            "new",
            "notebook",
            "predict",
            "publish",
            "pull",
            "refresh",
            "remove",
            "render",
            "rollback",
            "run",
            "sample",
            "save",
            "scaffold",
            "set",
            "shadow",
            "speak",
            "stop",
            "train",
            "upsert",
            "use",
            "write",
        }
    )
    _MUTATING_FLAGS = frozenset(
        {
            "-o",
            "--apply",
            "--comparisons-csv",
            "--create",
            "--csv-out",
            "--disagreements-csv",
            "--events-csv",
            "--execute",
            "--fix",
            "--issues-csv",
            "--json-out",
            "--out",
            "--out-dir",
            "--out-json",
            "--output",
            "--output-dir",
            "--output-prefix",
            "--output-root",
            "--output-video",
            "--overwrite",
            "--persist",
            "--persist-json",
            "--report-out",
            "--review-csv",
            "--subjects-csv",
            "--summary-csv",
            "--transitions-csv",
            "--update",
        }
    )
    _WRITE_PATH_FLAGS = frozenset(
        {
            "-o",
            "--colab-home",
            "--comparisons-csv",
            "--csv-out",
            "--disagreements-csv",
            "--issues-csv",
            "--json-out",
            "--models-dir",
            "--out",
            "--out-dir",
            "--out-json",
            "--output",
            "--output-dir",
            "--output-prefix",
            "--output-root",
            "--output-video",
            "--project",
            "--report-out",
            "--review-csv",
            "--store-path",
            "--subjects-csv",
            "--summary-csv",
            "--transitions-csv",
        }
    )
    _READ_PATH_FLAGS = frozenset(
        {
            "--base-weights",
            "--bib-file",
            "--calibration",
            "--checkpoint",
            "--config",
            "--connectome",
            "--credentials",
            "--data",
            "--dataset-dir",
            "--env-file",
            "--events-csv",
            "--file",
            "--from-doc",
            "--gt-labelme-dir",
            "--input",
            "--manifest",
            "--metadata-csv",
            "--ndjson",
            "--pose-schema",
            "--pretrained-model",
            "--preview",
            "--prompt",
            "--real-labeled-dir",
            "--run-config",
            "--schema",
            "--script",
            "--secret-file",
            "--source",
            "--source-dir",
            "--spec",
            "--token",
            "--video",
            "--video-dir",
            "--weights",
            "--workspace",
            "--zone-file",
        }
    )
    _PREFIXES = (
        ("annolid-run",),
        ("python", "-m", "annolid.engine.cli"),
        ("python3", "-m", "annolid.engine.cli"),
        ("py", "-m", "annolid.engine.cli"),
    )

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
        argv = self._normalize_argv(kwargs.get("command"), kwargs.get("argv"))
        allow_mutation = bool(kwargs.get("allow_mutation", False))
        if self._is_mutating(argv) and not allow_mutation:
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
        working_dir = self._resolve_working_dir(kwargs.get("working_dir"))
        try:
            self._validate_argv_paths(
                argv, working_dir=working_dir, allow_mutation=allow_mutation
            )
        except PermissionError as exc:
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

    def _resolve_working_dir(self, raw_path: Any) -> Path | None:
        text = str(raw_path or "").strip()
        if not text:
            return self._allowed_dir
        return _resolve_read_path(
            text,
            allowed_dir=self._allowed_dir,
            allowed_read_roots=self._allowed_read_roots,
        )

    @classmethod
    def _has_help_flag(cls, argv: Sequence[str]) -> bool:
        """Return True only for pure help invocations without extra option flags.

        Prevent callers from bypassing mutation guards by embedding ``-h`` or
        ``--help`` alongside mutating/path flags or as an option argument value
        (for example ``--name -h`` or ``--out-dir /tmp/x --help``).
        """
        found_help = False
        for tok in argv:
            token = str(tok or "").strip().lower()
            if not token:
                continue
            if token == "--":
                break
            if token in {"-h", "--help", "--help-model"}:
                found_help = True
                continue
            if token.startswith("-"):
                return False
        return found_help

    def _validate_argv_paths(
        self,
        argv: Sequence[str],
        *,
        working_dir: Path | None,
        allow_mutation: bool,
    ) -> None:
        if self._allowed_dir is None:
            return
        base_dir = (working_dir or self._allowed_dir).resolve()

        def _check_candidate(raw_val: str, *, write_target: bool) -> None:
            val = str(raw_val or "").strip()
            if not val:
                return
            cand = Path(val).expanduser()
            resolved = (cand if cand.is_absolute() else (base_dir / cand)).resolve()
            if write_target:
                _resolve_write_path(str(resolved), allowed_dir=self._allowed_dir)
                return
            if not any(
                _is_within_root(resolved, root) for root in self._allowed_read_roots
            ):
                allowed_text = ", ".join(str(r) for r in self._allowed_read_roots)
                raise PermissionError(
                    f"Path {val} resolves outside allowed roots ({allowed_text})"
                )

        idx = 0
        tokens = [str(part or "").strip() for part in argv if str(part or "").strip()]
        subcommand = next(
            (tok.lower() for tok in tokens if not tok.startswith("-")),
            "",
        )
        _sim2real_pose_presets = frozenset({"mouse13", "calms7", "topdown6"})
        while idx < len(tokens):
            tok = tokens[idx]
            if tok.startswith("-"):
                flag_name, has_eq, inline_val = tok.partition("=")
                flag_low = flag_name.lower()
                if flag_low in self._WRITE_PATH_FLAGS:
                    if has_eq:
                        _check_candidate(inline_val, write_target=True)
                    elif idx + 1 < len(tokens) and not tokens[idx + 1].startswith("-"):
                        _check_candidate(tokens[idx + 1], write_target=True)
                        idx += 1
                elif flag_low in self._READ_PATH_FLAGS or (
                    subcommand == "glitter2-export"
                    and flag_low in {"-v", "--zone-info"}
                ):
                    write_ws = flag_low == "--workspace" and allow_mutation
                    if has_eq:
                        val_to_check = inline_val
                    elif idx + 1 < len(tokens) and not tokens[idx + 1].startswith("-"):
                        val_to_check = tokens[idx + 1]
                        idx += 1
                    else:
                        val_to_check = ""
                    if (
                        flag_low == "--pose-schema"
                        and subcommand == "sim2real"
                        and val_to_check.strip().lower() in _sim2real_pose_presets
                    ):
                        idx += 1
                        continue
                    if flag_low == "--zone-info" and val_to_check:
                        # Allow raw comma-separated polygon coordinate strings while
                        # still enforcing read-root boundaries for JSON/path inputs.
                        is_path_like = (
                            val_to_check.lower().endswith(".json")
                            or val_to_check.startswith(("/", "~", "./", "../"))
                            or "/" in val_to_check
                            or "\\" in val_to_check
                        )
                        if not is_path_like:
                            idx += 1
                            continue
                    if val_to_check:
                        _check_candidate(val_to_check, write_target=write_ws)
                elif has_eq and (
                    inline_val.startswith(("/", "~", "./", "../"))
                    or "/" in inline_val
                    or "\\" in inline_val
                ):
                    _check_candidate(inline_val, write_target=False)
                idx += 1
                continue

            if (
                tok.startswith(("/", "~", "./", "../"))
                or "/" in tok
                or "\\" in tok
                or tok in {".", ".."}
            ):
                _check_candidate(tok, write_target=False)
            idx += 1

        # Enforce indirect & host-global boundaries for new subcommands when sandboxed.
        non_flag = [tok for tok in tokens if not tok.startswith("-")]
        flag_lows = {
            tok.split("=", 1)[0].lower() for tok in tokens if tok.startswith("-")
        }

        if subcommand == "model-zoo":
            zoo_action = non_flag[1].lower() if len(non_flag) >= 2 else ""
            zoo_mutates = zoo_action in {
                "download",
                "install",
                "remove",
                "export",
            } or (zoo_action == "folder" and "--create" in flag_lows)
            if zoo_mutates and "--models-dir" not in flag_lows:
                from annolid.utils.model_assets import pretrained_models_dir

                default_models = pretrained_models_dir().resolve()
                _resolve_write_path(str(default_models), allowed_dir=self._allowed_dir)

        if subcommand == "voice":
            voice_action = non_flag[1].lower() if len(non_flag) >= 2 else ""
            profile_action = non_flag[2].lower() if len(non_flag) >= 3 else ""
            if voice_action == "profile" and profile_action == "export":
                # Positional output path: `voice profile export <name> <output>`
                if len(non_flag) >= 5:
                    _check_candidate(non_flag[4], write_target=True)
            elif voice_action == "set" or (
                voice_action == "profile"
                and profile_action in {"save", "use", "delete", "import"}
            ):
                from annolid.utils.tts_settings import settings_file_path

                store_dir = settings_file_path().parent.resolve()
                _resolve_write_path(str(store_dir), allowed_dir=self._allowed_dir)

        if subcommand == "tutorial-video":
            spec_raw = ""
            out_dir_raw = ""
            reuse_vo = "--reuse-voiceover" in flag_lows
            for i, tok in enumerate(tokens):
                low = tok.lower()
                if low == "--spec" and i + 1 < len(tokens):
                    spec_raw = tokens[i + 1]
                elif low.startswith("--spec="):
                    spec_raw = tok.split("=", 1)[1]
                elif low == "--out-dir" and i + 1 < len(tokens):
                    out_dir_raw = tokens[i + 1]
                elif low.startswith("--out-dir="):
                    out_dir_raw = tok.split("=", 1)[1]
            if spec_raw:
                from annolid.domain.tutorial_video import load_tutorial_spec
                from .tutorial_video import AnnolidTutorialVideoTool

                spec_cand = Path(spec_raw).expanduser()
                spec_resolved = (
                    spec_cand if spec_cand.is_absolute() else (base_dir / spec_cand)
                ).resolve()
                _check_candidate(str(spec_resolved), write_target=False)
                if spec_resolved.is_file():
                    validator = AnnolidTutorialVideoTool(
                        allowed_dir=self._allowed_dir,
                        allowed_read_roots=self._allowed_read_roots,
                    )
                    spec_obj = load_tutorial_spec(spec_resolved)
                    validator._validate_spec_read_boundaries(
                        spec_obj, base_dir=spec_resolved.parent
                    )
                    if reuse_vo and out_dir_raw:
                        out_cand = Path(out_dir_raw).expanduser()
                        out_resolved = (
                            out_cand
                            if out_cand.is_absolute()
                            else (base_dir / out_cand)
                        ).resolve()
                        vo_manifest = (
                            out_resolved / "voiceover" / "voiceover_manifest.json"
                        )
                        if vo_manifest.is_file():
                            validator._validate_voiceover_manifest_boundaries(
                                vo_manifest
                            )

    @classmethod
    def _is_mutating(cls, argv: Sequence[str]) -> bool:
        cleaned = [str(part or "").strip() for part in argv if str(part or "").strip()]
        if not cleaned:
            return False
        lowered = [part.lower() for part in cleaned]
        if cls._has_help_flag(lowered):
            return False

        non_flag_tokens = [tok for tok in lowered if not tok.startswith("-")]
        subcmd = non_flag_tokens[0] if non_flag_tokens else ""
        if subcmd in cls._MUTATING_SUBCOMMANDS:
            return True
        if subcmd == "gap-report" and "--no-write-reports" not in lowered:
            return True

        # Check multi-word operator verbs (e.g. `update run`, `agent skills refresh`, `memory flush`)
        # among leading non-flag command tokens that are not file paths.
        seen_cmd_tokens = 0
        for token in lowered:
            if token.startswith("-"):
                if seen_cmd_tokens > 0:
                    break
                continue
            seen_cmd_tokens += 1
            if seen_cmd_tokens > 4:
                break
            if "/" in token or "\\" in token or "." in token:
                continue
            if token in cls._MUTATING_OPERATOR_VERBS:
                return True

        for token in lowered:
            if not token.startswith("-"):
                continue
            flag_name = token.split("=", 1)[0]
            if flag_name in cls._MUTATING_FLAGS:
                return True
        return False

    @classmethod
    def _run_cli(
        cls,
        argv: Sequence[str],
        working_dir: Path | None,
        allow_mutation: bool,
    ) -> str:
        stdout_buffer = io.StringIO()
        stderr_buffer = io.StringIO()
        exit_code: Any = 0
        with cls._CLI_LOCK:
            prev_cwd = Path.cwd()
            try:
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
            finally:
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
