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
            "burn-captions",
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
            "merge",
            "migrate",
            "mount-drive",
            "narrate",
            "new",
            "notebook",
            "predict",
            "publish",
            "pull",
            "receipt-approve",
            "refresh",
            "remove",
            "render",
            "repurpose",
            "repurpose-chapters",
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
            "trim-silence",
            "upsert",
            "use",
            "write",
        }
    )
    _MUTATING_FLAGS = frozenset(
        {
            "-o",
            "--aggregated-csv",
            "--apply",
            "--binary-table-csv",
            "--checkpoint-dir",
            "--comparisons-csv",
            "--cooccurrence-csv",
            "--create",
            "--csv-out",
            "--csv-report",
            "--disagreements-csv",
            "--ethogram-svg",
            "--events-csv",
            "--execute",
            "--export-csv",
            "--export-onnx",
            "--export-out",
            "--external-data-svg",
            "--fix",
            "--fix-out",
            "--group-bars-svg",
            "--html-report",
            "--issues-csv",
            "--json-out",
            "--json-report",
            "--key-out",
            "--latency-csv",
            "--markdown-report",
            "--mask-out",
            "--merged-out",
            "--ndjson-out",
            "--out",
            "--out-csv",
            "--out-dir",
            "--out-html",
            "--out-json",
            "--out-md",
            "--out-pdf",
            "--out-svg",
            "--out-video",
            "--output",
            "--output-csv",
            "--output-dir",
            "--output-prefix",
            "--output-root",
            "--output-video",
            "--overwrite",
            "--persist",
            "--persist-json",
            "--peth-csv",
            "--peth-svg",
            "--plot-dir",
            "--report-dir",
            "--report-html",
            "--report-out",
            "--review-csv",
            "--runs-root",
            "--save-dir",
            "--sdis-out",
            "--sequences-out",
            "--srt-out",
            "--subjects-csv",
            "--summary-csv",
            "--synthetic-budget-csv",
            "--synthetic-csv",
            "--tabular-csv",
            "--tensorboard-log-dir",
            "--textgrid-out",
            "--time-budget-svg",
            "--transitions-csv",
            "--transitions-dot",
            "--transitions-sig-csv",
            "--transitions-svg",
            "--update",
            "--video-out",
            "--xlsx-out",
            "--yaml-out",
        }
    )
    _WRITE_PATH_FLAGS = frozenset(
        {
            "-o",
            "--aggregated-csv",
            "--binary-table-csv",
            "--checkpoint-dir",
            "--colab-home",
            "--comparisons-csv",
            "--cooccurrence-csv",
            "--csv-out",
            "--csv-report",
            "--disagreements-csv",
            "--ethogram-svg",
            "--export-csv",
            "--export-onnx",
            "--export-out",
            "--external-data-svg",
            "--fix-out",
            "--group-bars-svg",
            "--html-report",
            "--issues-csv",
            "--json-out",
            "--json-report",
            "--key-out",
            "--latency-csv",
            "--markdown-report",
            "--mask-out",
            "--merged-out",
            "--models-dir",
            "--ndjson-out",
            "--out",
            "--out-csv",
            "--out-dir",
            "--out-html",
            "--out-json",
            "--out-md",
            "--out-pdf",
            "--out-svg",
            "--out-video",
            "--output",
            "--output-csv",
            "--output-dir",
            "--output-prefix",
            "--output-root",
            "--output-video",
            "--peth-csv",
            "--peth-svg",
            "--plot-dir",
            "--project",
            "--report-dir",
            "--report-html",
            "--report-out",
            "--review-csv",
            "--runs-root",
            "--save-dir",
            "--sdis-out",
            "--sequences-out",
            "--srt-out",
            "--store-path",
            "--subjects-csv",
            "--summary-csv",
            "--synthetic-budget-csv",
            "--synthetic-csv",
            "--tabular-csv",
            "--tensorboard-log-dir",
            "--textgrid-out",
            "--time-budget-svg",
            "--transitions-csv",
            "--transitions-dot",
            "--transitions-sig-csv",
            "--transitions-svg",
            "--video-out",
            "--xlsx-out",
            "--yaml-out",
        }
    )
    _READ_PATH_FLAGS = frozenset(
        {
            "--base-weights",
            "--bib-file",
            "--bundle-dir",
            "--calibration",
            "--captions",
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
            "--inputs",
            "--manifest",
            "--metadata-csv",
            "--ndjson",
            "--pose-schema",
            "--pretrained-model",
            "--preview",
            "--prompt",
            "--real-labeled-dir",
            "--receipt",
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
    _EXACT_SAFE_MUTATING_PREFIXES = frozenset(
        {
            "--comparison",
            "--csv",
            "--json",
            "--key",
            "--plot",
            "--report",
            "--run",
            "--save",
            "--subject",
            "--summary",
        }
    )
    _EXACT_SAFE_WRITE_PREFIXES = frozenset(
        {
            "--comparison",
            "--csv",
            "--json",
            "--key",
            "--mode",
            "--model",
            "--plot",
            "--report",
            "--run",
            "--save",
            "--subject",
            "--summary",
        }
    )
    _EXACT_SAFE_READ_PREFIXES = frozenset(
        {
            "--conf",
            "--env",
            "--pretrained",
            "--to",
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

    @classmethod
    def _match_flag(
        cls,
        flag_low: str,
        candidates: frozenset[str],
        *,
        exact_exclusions: frozenset[str] = frozenset(),
        has_eq: bool = False,
    ) -> str | None:
        if flag_low in candidates:
            return flag_low
        if not flag_low.startswith("--") or len(flag_low) < 3:
            return None
        if not has_eq and flag_low in exact_exclusions:
            return None
        for candidate in candidates:
            if candidate.startswith(flag_low):
                return candidate
        return None

    @staticmethod
    def _matches_specific_long_flag(
        flag_low: str,
        target: str,
        *,
        exact_exclusions: frozenset[str] = frozenset(),
        has_eq: bool = False,
    ) -> bool:
        if flag_low == target:
            return True
        if not flag_low.startswith("--") or len(flag_low) < 3:
            return False
        if not has_eq and flag_low in exact_exclusions:
            return False
        return target.startswith(flag_low)

    @staticmethod
    def _is_path_like_value(val: str) -> bool:
        return (
            val.startswith(("/", "~", "./", "../"))
            or "/" in val
            or "\\" in val
            or val in {".", ".."}
        )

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
        read_flags_for_subcommand = (
            self._READ_PATH_FLAGS | {"-v", "--zone-info"}
            if subcommand == "glitter2-export"
            else self._READ_PATH_FLAGS
        )
        after_double_dash = False
        while idx < len(tokens):
            tok = tokens[idx]
            if not after_double_dash and tok == "--":
                after_double_dash = True
                idx += 1
                continue
            if not after_double_dash and tok.startswith("-"):
                flag_name, has_eq, inline_val = tok.partition("=")
                flag_low = flag_name.lower()

                # Handle glued short flags such as `-o/tmp/outside.json` or `-v/etc/passwd`.
                if (
                    not has_eq
                    and tok.startswith("-")
                    and not tok.startswith("--")
                    and len(tok) > 2
                ):
                    short_flag = tok[:2].lower()
                    glued_val = tok[2:]
                    if short_flag in self._WRITE_PATH_FLAGS:
                        _check_candidate(glued_val, write_target=True)
                    elif short_flag in read_flags_for_subcommand:
                        _check_candidate(glued_val, write_target=False)
                    elif self._is_path_like_value(glued_val):
                        _check_candidate(glued_val, write_target=False)
                    idx += 1
                    continue

                matched_write = self._match_flag(
                    flag_low,
                    self._WRITE_PATH_FLAGS,
                    exact_exclusions=self._EXACT_SAFE_WRITE_PREFIXES,
                    has_eq=has_eq,
                )
                matched_read = (
                    None
                    if matched_write is not None
                    else self._match_flag(
                        flag_low,
                        read_flags_for_subcommand,
                        exact_exclusions=self._EXACT_SAFE_READ_PREFIXES,
                        has_eq=has_eq,
                    )
                )
                if matched_write is not None:
                    if has_eq:
                        _check_candidate(inline_val, write_target=True)
                    elif idx + 1 < len(tokens) and not tokens[idx + 1].startswith("-"):
                        _check_candidate(tokens[idx + 1], write_target=True)
                        idx += 1
                elif matched_read is not None:
                    write_ws = (
                        self._matches_specific_long_flag(
                            flag_low, "--workspace", has_eq=has_eq
                        )
                        and allow_mutation
                    )
                    if has_eq:
                        val_to_check = inline_val
                    elif idx + 1 < len(tokens) and not tokens[idx + 1].startswith("-"):
                        val_to_check = tokens[idx + 1]
                        idx += 1
                    else:
                        val_to_check = ""
                    if (
                        self._matches_specific_long_flag(
                            flag_low, "--pose-schema", has_eq=has_eq
                        )
                        and subcommand == "sim2real"
                        and val_to_check.strip().lower() in _sim2real_pose_presets
                    ):
                        idx += 1
                        continue
                    if (
                        self._matches_specific_long_flag(
                            flag_low, "--zone-info", has_eq=has_eq
                        )
                        and val_to_check
                    ):
                        # Allow raw comma-separated polygon coordinate strings while
                        # still enforcing read-root boundaries for JSON/path inputs.
                        is_path_like = val_to_check.lower().endswith(
                            ".json"
                        ) or self._is_path_like_value(val_to_check)
                        if not is_path_like:
                            idx += 1
                            continue
                    if val_to_check:
                        _check_candidate(val_to_check, write_target=write_ws)
                        if self._matches_specific_long_flag(
                            flag_low, "--run-config", has_eq=has_eq
                        ):
                            self._validate_run_config_yaml_paths(
                                val_to_check,
                                base_dir=base_dir,
                                check_candidate=_check_candidate,
                            )
                elif has_eq and self._is_path_like_value(inline_val):
                    _check_candidate(inline_val, write_target=False)
                idx += 1
                continue

            if self._is_path_like_value(tok):
                _check_candidate(tok, write_target=False)
            idx += 1

        # Enforce indirect & host-global boundaries for new subcommands when sandboxed.
        non_flag = [tok for tok in tokens if not tok.startswith("-")]
        flag_pairs = [
            (tok.partition("=")[0].lower(), "=" in tok)
            for tok in tokens
            if tok.startswith("-") and tok != "--"
        ]

        if subcommand == "model-zoo":
            zoo_action = non_flag[1].lower() if len(non_flag) >= 2 else ""
            has_create = any(
                self._matches_specific_long_flag(flag, "--create", has_eq=has_eq)
                for flag, has_eq in flag_pairs
            )
            has_models_dir = any(
                self._matches_specific_long_flag(
                    flag,
                    "--models-dir",
                    exact_exclusions=frozenset({"--mode", "--model"}),
                    has_eq=has_eq,
                )
                for flag, has_eq in flag_pairs
            )
            zoo_mutates = zoo_action in {
                "download",
                "install",
                "remove",
                "export",
            } or (zoo_action == "folder" and has_create)
            if zoo_mutates and not has_models_dir:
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
            reuse_vo = any(
                self._matches_specific_long_flag(
                    flag, "--reuse-voiceover", has_eq=has_eq
                )
                for flag, has_eq in flag_pairs
            )
            for i, tok in enumerate(tokens):
                if tok == "--":
                    break
                if not tok.startswith("-"):
                    continue
                flag_part, has_eq, inline_val = tok.partition("=")
                flag_low = flag_part.lower()
                if self._matches_specific_long_flag(flag_low, "--spec", has_eq=has_eq):
                    if has_eq:
                        spec_raw = inline_val
                    elif i + 1 < len(tokens):
                        spec_raw = tokens[i + 1]
                elif self._matches_specific_long_flag(
                    flag_low, "--out-dir", has_eq=has_eq
                ):
                    if has_eq:
                        out_dir_raw = inline_val
                    elif i + 1 < len(tokens):
                        out_dir_raw = tokens[i + 1]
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

        if subcommand == "explainer-video":
            spec_raw = ""
            out_raw = ""
            write_script = any(
                self._matches_specific_long_flag(flag, "--write-script", has_eq=has_eq)
                for flag, has_eq in flag_pairs
            )
            for i, tok in enumerate(tokens):
                if tok == "--":
                    break
                if not tok.startswith("-"):
                    continue
                flag_part, has_eq, inline_val = tok.partition("=")
                flag_low = flag_part.lower()
                val = (
                    inline_val
                    if has_eq
                    else (tokens[i + 1] if i + 1 < len(tokens) else "")
                )
                if not val:
                    continue
                if self._matches_specific_long_flag(flag_low, "--spec", has_eq=has_eq):
                    spec_raw = val
                    _check_candidate(val, write_target=False)
                elif self._matches_specific_long_flag(
                    flag_low, "--prompt", has_eq=has_eq
                ):
                    _check_candidate(val, write_target=False)
                elif self._matches_specific_long_flag(flag_low, "--out", has_eq=has_eq):
                    out_raw = val
                    _check_candidate(val, write_target=True)
                elif self._matches_specific_long_flag(
                    flag_low, "--out-dir", has_eq=has_eq
                ):
                    _check_candidate(val, write_target=True)
            if write_script and out_raw:
                out_cand = Path(out_raw).expanduser()
                out_resolved = (
                    out_cand if out_cand.is_absolute() else (base_dir / out_cand)
                ).resolve()
                _check_candidate(
                    str(out_resolved.parent / "build_video.py"), write_target=True
                )
            if spec_raw:
                from annolid.domain.explainer_video import load_explainer_storyboard
                from .explainer_video import AnnolidExplainerVideoTool

                spec_cand = Path(spec_raw).expanduser()
                spec_resolved = (
                    spec_cand if spec_cand.is_absolute() else (base_dir / spec_cand)
                ).resolve()
                _check_candidate(str(spec_resolved), write_target=False)
                if spec_resolved.is_file():
                    validator = AnnolidExplainerVideoTool(
                        allowed_dir=self._allowed_dir,
                        allowed_read_roots=self._allowed_read_roots,
                    )
                    spec_obj = load_explainer_storyboard(spec_resolved)
                    validator._validate_spec_read_boundaries(
                        spec_obj, base_dir=spec_resolved.parent
                    )

        if subcommand == "video-studio":
            verb = str(tokens[1] if len(tokens) > 1 else "").strip().lower()
            bundle_raw = ""
            out_dir_raw = ""
            receipt_raw = ""
            check_inputs_flag = any(
                self._matches_specific_long_flag(flag, "--check-inputs", has_eq=has_eq)
                for flag, has_eq in flag_pairs
            )
            i = 1
            while i < len(tokens):
                tok = tokens[i]
                if tok == "--":
                    break
                if not tok.startswith("-"):
                    i += 1
                    continue
                flag_part, has_eq, inline_val = tok.partition("=")
                flag_low = flag_part.lower()
                if self._matches_specific_long_flag(
                    flag_low, "--inputs", has_eq=has_eq
                ):
                    if has_eq:
                        _check_candidate(inline_val, write_target=False)
                        i += 1
                    else:
                        j = i + 1
                        while j < len(tokens) and not tokens[j].startswith("-"):
                            _check_candidate(tokens[j], write_target=False)
                            j += 1
                        i = j
                    continue
                val = (
                    inline_val
                    if has_eq
                    else (tokens[i + 1] if i + 1 < len(tokens) else "")
                )
                if self._matches_specific_long_flag(
                    flag_low, "--bundle-dir", has_eq=has_eq
                ):
                    bundle_raw = val
                    if val:
                        _check_candidate(val, write_target=False)
                elif self._matches_specific_long_flag(
                    flag_low, "--out-dir", has_eq=has_eq
                ):
                    out_dir_raw = val
                    if val:
                        _check_candidate(val, write_target=True)
                elif self._matches_specific_long_flag(
                    flag_low, "--receipt", has_eq=has_eq
                ):
                    receipt_raw = val
                    if val:
                        _check_candidate(val, write_target=(verb == "receipt-approve"))
                i += 1 if has_eq else (2 if val else 1)

            if verb == "repurpose-chapters" and bundle_raw:
                bundle_cand = Path(bundle_raw).expanduser()
                bundle_resolved = (
                    bundle_cand
                    if bundle_cand.is_absolute()
                    else (base_dir / bundle_cand)
                ).resolve()
                if bundle_resolved.is_dir():
                    for cand in (
                        bundle_resolved / "voiceover" / "timeline.json",
                        bundle_resolved / "voiceover" / "voiceover_manifest.json",
                        bundle_resolved / "captions.srt",
                        bundle_resolved / "voiceover" / "captions.srt",
                        *(
                            p
                            for p in sorted(bundle_resolved.glob("*.mp4"))
                            if not p.name.startswith(".")
                        ),
                    ):
                        if cand.exists() or cand.is_symlink():
                            _check_candidate(str(cand), write_target=False)
                if not out_dir_raw:
                    _check_candidate(
                        str(bundle_resolved / "repurposed"), write_target=True
                    )
            if verb == "receipt-verify" and receipt_raw:
                rec_cand = Path(receipt_raw).expanduser()
                rec_resolved = (
                    rec_cand if rec_cand.is_absolute() else (base_dir / rec_cand)
                ).resolve()
                if rec_resolved.is_file():
                    try:
                        rec_data = json.loads(rec_resolved.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        rec_data = {}
                    groups = (
                        ("outputs", "inputs") if check_inputs_flag else ("outputs",)
                    )
                    for group in groups:
                        for entry in rec_data.get(group) or ():
                            ep = str((entry or {}).get("path") or "").strip()
                            if not ep:
                                continue
                            cand = Path(ep).expanduser()
                            full = (
                                cand.resolve()
                                if cand.is_absolute()
                                else (rec_resolved.parent / cand).resolve()
                            )
                            _check_candidate(str(full), write_target=False)

    _RUN_CONFIG_WRITE_KEYS = frozenset(
        {
            "output",
            "output_dir",
            "out",
            "out_dir",
            "out_json",
            "project",
            "runs_root",
            "checkpoint_dir",
            "tensorboard_log_dir",
            "save_dir",
            "report_out",
            "report_dir",
            "plot_dir",
            "output_video",
            "output_root",
            "output_prefix",
            "output_csv",
            "json_out",
            "csv_out",
            "store_path",
            "models_dir",
        }
    )
    _RUN_CONFIG_READ_KEYS = frozenset(
        {
            "data",
            "dataset",
            "dataset_dir",
            "video_folder",
            "video_dir",
            "video",
            "source",
            "source_dir",
            "input",
            "weights",
            "base_weights",
            "pretrained_model",
            "checkpoint",
            "checkpoint_path",
            "pose_schema",
            "schema",
            "config",
            "manifest",
            "metadata_csv",
            "events_csv",
            "zone_file",
            "bib_file",
            "gt_labelme_dir",
            "real_labeled_dir",
            "calibration",
            "ndjson",
            "script",
            "spec",
            "file",
            "path",
            "train",
            "val",
            "test",
            "train_csv",
            "val_csv",
            "test_csv",
            "label_dir",
            "images_dir",
        }
    )

    def _validate_run_config_yaml_paths(
        self,
        raw_cfg_path: str,
        *,
        base_dir: Path,
        check_candidate: Any,
    ) -> None:
        cfg_cand = Path(str(raw_cfg_path or "").strip()).expanduser()
        cfg_resolved = (
            cfg_cand if cfg_cand.is_absolute() else (base_dir / cfg_cand)
        ).resolve()
        if not cfg_resolved.is_file():
            return
        try:
            import yaml

            payload = yaml.safe_load(cfg_resolved.read_text(encoding="utf-8"))
        except Exception:
            return

        def _check_nested(node: Any, key_hint: str = "") -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    _check_nested(v, str(k or "").strip().lower().replace("-", "_"))
                return
            if isinstance(node, list):
                for item in node:
                    _check_nested(item, key_hint)
                return
            if not isinstance(node, str):
                return
            val = node.strip()
            if not val:
                return
            is_write = key_hint in self._RUN_CONFIG_WRITE_KEYS
            is_read = key_hint in self._RUN_CONFIG_READ_KEYS
            if not (is_write or is_read or self._is_path_like_value(val)):
                return
            # Relative paths in run_config YAML may be resolved against either
            # the working directory or the YAML file's parent directory.
            cand = Path(val).expanduser()
            if cand.is_absolute():
                check_candidate(val, write_target=is_write)
                return
            check_candidate(str((base_dir / cand).resolve()), write_target=is_write)
            check_candidate(
                str((cfg_resolved.parent / cand).resolve()), write_target=is_write
            )

        _check_nested(payload)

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

        # Check multi-word operator verbs (e.g. `update run`, `agent skills refresh`,
        # `colab --no-prompt auth logout --all`, `memory flush`) across leading non-flag
        # command tokens without short-circuiting on pre-verb option flags.
        value_taking_flags = (
            cls._WRITE_PATH_FLAGS
            | cls._READ_PATH_FLAGS
            | frozenset(
                {
                    "--auth",
                    "--backend",
                    "--channel",
                    "--format",
                    "--method",
                    "--profile",
                    "--session",
                    "-s",
                }
            )
        )
        seen_cmd_tokens = 0
        idx = 0
        while idx < len(lowered):
            token = lowered[idx]
            if token == "--":
                break
            if token.startswith("-"):
                flag_name, has_eq, _inline = token.partition("=")
                if not has_eq and flag_name in value_taking_flags:
                    idx += 2
                    continue
                idx += 1
                continue
            seen_cmd_tokens += 1
            if seen_cmd_tokens > 4:
                break
            if "/" in token or "\\" in token or "." in token:
                idx += 1
                continue
            if token in cls._MUTATING_OPERATOR_VERBS:
                return True
            idx += 1

        for token in lowered:
            if token == "--":
                break
            if not token.startswith("-"):
                continue
            flag_name, has_eq, _inline = token.partition("=")
            if (
                not has_eq
                and token.startswith("-")
                and not token.startswith("--")
                and len(token) > 2
            ):
                if token[:2] in cls._MUTATING_FLAGS:
                    return True
            if (
                cls._match_flag(
                    flag_name,
                    cls._MUTATING_FLAGS,
                    exact_exclusions=cls._EXACT_SAFE_MUTATING_PREFIXES,
                    has_eq=has_eq,
                )
                is not None
            ):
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
