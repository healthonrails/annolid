"""Declarative mutation-classification and flag-matching policy for ``annolid_run``."""

from __future__ import annotations

from typing import ClassVar, Sequence

__all__ = [
    "AnnolidRunPolicyMixin",
    "extract_positional_args",
    "has_help_flag",
    "is_mutating_argv",
]


class AnnolidRunPolicyMixin:
    """Declarative CLI subcommand/flag tables and stateless mutation classification."""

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
            "extract-frames",
            "extract-outliers",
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
    _READ_ONLY_STANDALONE_SUBCOMMANDS = frozenset(
        {
            "agent-capabilities",
            "agent-cron-list",
            "agent-meta-learning-history",
            "agent-meta-learning-maintenance-next-window",
            "agent-meta-learning-maintenance-status",
            "agent-meta-learning-status",
            "agent-secrets-audit",
            "agent-security-audit",
            "agent-security-check",
            "agent-skill-pool",
            "agent-status",
            "agent-tool-pool",
            "agent-turn-snapshots",
            "behavior-cohort",
            "behavior-irr",
            "behavior-qc",
            "behavior-search",
            "check-timing",
            "citations-list",
            "dino-kpseg-audit",
            "doctor",
            "kinematics",
            "list-models",
            "pose-kinematics",
            "pose-qc",
            "social-hierarchy",
            "time-budget",
            "track-qc",
            "validate-agent-output",
            "validate-agent-tools",
            "verify-bidirectional",
        }
    )
    _READ_ONLY_GROUP_VERBS: ClassVar[dict[str, tuple[tuple[str, ...], ...]]] = {
        "agent": (
            ("agent", "skills", "inspect"),
            ("agent", "memory", "inspect"),
            ("agent", "meta-learning", "status"),
            ("agent", "meta-learning", "history"),
            ("agent", "meta-learning", "maintenance", "status"),
            ("agent", "meta-learning", "maintenance", "next-window"),
            ("agent", "secrets", "audit"),
            ("agent", "security", "audit"),
        ),
        "annotations": (("annotations", "diff"),),
        "colab": (
            ("colab", "status"),
            ("colab", "templates"),
            ("colab", "doctor"),
            ("colab", "sessions"),
            ("colab", "list"),
            ("colab", "auth", "status"),
            ("colab", "auth", "info"),
            ("colab", "drive", "status"),
            ("colab", "drive", "ls"),
            ("colab", "drive", "list"),
        ),
        "digital-twins": (
            ("digital-twins", "list"),
            ("digital-twins", "verify"),
            ("digital-twins", "path"),
        ),
        "explainer-video": (
            ("explainer-video", "list"),
            ("explainer-video", "presets"),
            ("explainer-video", "info"),
            ("explainer-video", "validate"),
        ),
        "memory": (
            ("memory", "status"),
            ("memory", "search"),
            ("memory", "list"),
            ("memory", "inspect"),
            ("memory", "get"),
            ("memory", "stats"),
        ),
        "model-zoo": (
            ("model-zoo", "list"),
            ("model-zoo", "info"),
            ("model-zoo", "show"),
            ("model-zoo", "search"),
            ("model-zoo", "folder"),
        ),
        "ocr": (
            ("ocr", "status"),
            ("ocr", "engines"),
            ("ocr", "info"),
        ),
        "runs": (
            ("runs", "list"),
            ("runs", "show"),
            ("runs", "logs"),
            ("runs", "status"),
            ("runs", "summary"),
            ("runs", "metrics"),
            ("runs", "tail"),
        ),
        "runtime": (
            ("runtime", "status"),
            ("runtime", "profiles"),
            ("runtime", "check"),
            ("runtime", "verify-bundle"),
        ),
        "tutorial-video": (
            ("tutorial-video", "list"),
            ("tutorial-video", "presets"),
            ("tutorial-video", "info"),
            ("tutorial-video", "validate"),
        ),
        "update": (("update", "check"),),
        "video-studio": (
            ("video-studio", "presets"),
            ("video-studio", "receipt-verify"),
            ("video-studio", "inspect"),
            ("video-studio", "status"),
            ("video-studio", "list"),
        ),
        "voice": (
            ("voice", "list"),
            ("voice", "status"),
            ("voice", "engines"),
            ("voice", "info"),
            ("voice", "profile", "list"),
            ("voice", "profile", "show"),
            ("voice", "profile", "info"),
        ),
    }
    _MUTATING_FLAGS = frozenset(
        {
            "-o",
            "--aggregated-csv",
            "--apply",
            "--auto-download",
            "--binary-table-csv",
            "--checkpoint-dir",
            "--compact",
            "--comparisons-csv",
            "--cooccurrence-csv",
            "--create",
            "--csv-out",
            "--csv-output-dir",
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
            "--labeled-data",
            "--latency-csv",
            "--markdown-report",
            "--mask-out",
            "--merged-out",
            "--metrics-json",
            "--ndjson-out",
            "--out",
            "--out-csv",
            "--out-dir",
            "--out-html",
            "--out-json",
            "--out-md",
            "--out-ndjson",
            "--out-pdf",
            "--out-svg",
            "--out-video",
            "--output",
            "--output-csv",
            "--output-dir",
            "--output-json",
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
            "--save-csv",
            "--save-dir",
            "--save-video",
            "--sdis-out",
            "--sequences-out",
            "--split-dir",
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
            "--write-mapping-template",
            "--write-pose-schema",
            "--write-spec",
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
            "--csv-output-dir",
            "--csv-report",
            "--dataset-root",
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
            "--labeled-data",
            "--latency-csv",
            "--markdown-report",
            "--mask-out",
            "--merged-out",
            "--metrics-json",
            "--models-dir",
            "--ndjson-out",
            "--out",
            "--out-csv",
            "--out-dir",
            "--out-html",
            "--out-json",
            "--out-md",
            "--out-ndjson",
            "--out-pdf",
            "--out-svg",
            "--out-video",
            "--output",
            "--output-csv",
            "--output-dir",
            "--output-json",
            "--output-prefix",
            "--output-root",
            "--output-video",
            "--peth-csv",
            "--peth-svg",
            "--plot-dir",
            "--pose-schema-out",
            "--project",
            "--report-dir",
            "--report-html",
            "--report-out",
            "--results-dir",
            "--review-csv",
            "--runs-root",
            "--save-csv",
            "--save-dir",
            "--save-video",
            "--sdis-out",
            "--sequences-out",
            "--spec-path",
            "--split-dir",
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
            "--write-mapping-template",
            "--xlsx-out",
            "--yaml-out",
        }
    )
    _READ_PATH_FLAGS = frozenset(
        {
            "--annotation-dir",
            "--base-weights",
            "--bib-file",
            "--bundle-dir",
            "--cache-dir",
            "--calibration",
            "--captions",
            "--checkpoint",
            "--checkpoint-path",
            "--config",
            "--connectome",
            "--credentials",
            "--data",
            "--dataset-dir",
            "--embedding-index",
            "--env-file",
            "--events-csv",
            "--file",
            "--from-doc",
            "--gt-labelme-dir",
            "--image",
            "--index-file",
            "--init-weights",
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
            "--teacher-weights",
            "--token",
            "--tracker",
            "--train-csv",
            "--train-video",
            "--video",
            "--video-dir",
            "--video-folder",
            "--visual-prompts",
            "--visual-prompts-labelme",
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

    _NON_PATH_VALUE_FLAGS = frozenset(
        {
            "--auth",
            "--backend",
            "--batch",
            "--batch-size",
            "--channel",
            "--conf",
            "--device",
            "--direction",
            "--epochs",
            "--format",
            "--fps",
            "--from",
            "--group-regex",
            "--imgsz",
            "--iou",
            "--iou-threshold",
            "--keypoint-sigma",
            "--labels",
            "--link-mode",
            "--max-gap",
            "--max-issues",
            "--method",
            "--min-class-examples",
            "--min-gap",
            "--min-redundant-lines",
            "--model",
            "--name",
            "--output-format",
            "--profile",
            "--seed",
            "--session",
            "--strategy",
            "--test-ratio",
            "--to",
            "--top-k",
            "--val-ratio",
            "--workers",
            "-s",
        }
    )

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
            "output_json",
            "json_out",
            "csv_out",
            "csv_output_dir",
            "labeled_data",
            "metrics_json",
            "out_ndjson",
            "save_csv",
            "split_dir",
            "store_path",
            "models_dir",
            "write_mapping_template",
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
            "image_root",
            "images",
            "cfg",
            "model",
            "tracker",
            "visual_prompts",
            "visual_prompts_labelme",
        }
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

    @classmethod
    def _extract_positional_args(
        cls,
        tokens: Sequence[str],
        *,
        read_flags: frozenset[str] | None = None,
    ) -> list[str]:
        """Extract positional arguments while skipping option flags and their values."""
        all_value_flags = (
            cls._WRITE_PATH_FLAGS
            | (read_flags if read_flags is not None else cls._READ_PATH_FLAGS)
            | cls._NON_PATH_VALUE_FLAGS
        )
        positional: list[str] = []
        after_double_dash = False
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            if not after_double_dash and tok == "--":
                after_double_dash = True
                idx += 1
                continue
            if not after_double_dash and tok.startswith("-"):
                flag_name, has_eq, _inline = tok.partition("=")
                flag_low = flag_name.lower()
                if (
                    not has_eq
                    and tok.startswith("-")
                    and not tok.startswith("--")
                    and len(tok) > 2
                ):
                    idx += 1
                    continue
                if not has_eq and (
                    flag_low in all_value_flags
                    or cls._match_flag(
                        flag_low,
                        cls._WRITE_PATH_FLAGS,
                        exact_exclusions=cls._EXACT_SAFE_WRITE_PREFIXES,
                        has_eq=False,
                    )
                    is not None
                    or cls._match_flag(
                        flag_low,
                        read_flags if read_flags is not None else cls._READ_PATH_FLAGS,
                        exact_exclusions=cls._EXACT_SAFE_READ_PREFIXES,
                        has_eq=False,
                    )
                    is not None
                ):
                    if idx + 1 < len(tokens) and not tokens[idx + 1].startswith("-"):
                        idx += 2
                        continue
                idx += 1
                continue
            positional.append(tok)
            idx += 1
        return positional

    @classmethod
    def _is_mutating(cls, argv: Sequence[str]) -> bool:
        cleaned = [str(part or "").strip() for part in argv if str(part or "").strip()]
        if not cleaned:
            return False
        lowered = [part.lower() for part in cleaned]
        if cls._has_help_flag(lowered):
            return False

        # Any mutating/output flag immediately marks the command as mutating.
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

        # Extract leading non-flag command tokens (skipping values of value-taking flags).
        positional = cls._extract_positional_args(lowered)
        if not positional:
            return True
        subcmd = positional[0]
        if subcmd in cls._MUTATING_SUBCOMMANDS:
            return True

        # Special-cased conditional read-only subcommands.
        if subcmd == "dinov3-models":
            has_list = any(
                tok == "--list"
                or cls._matches_specific_long_flag(
                    tok.partition("=")[0], "--list", has_eq=("=" in tok)
                )
                for tok in lowered
                if tok.startswith("-") and tok != "--"
            )
            return not has_list
        if subcmd == "gap-report":
            return "--no-write-reports" not in lowered

        # Allowlisted standalone read-only commands (already cleared of mutating flags).
        if subcmd in cls._READ_ONLY_STANDALONE_SUBCOMMANDS:
            return False

        # Allowlisted multi-word command groups with explicit read-only sub-verbs.
        allowed_verb_paths = cls._READ_ONLY_GROUP_VERBS.get(subcmd)
        if allowed_verb_paths is not None:
            cmd_words = [
                tok
                for tok in positional[:4]
                if "/" not in tok and "\\" not in tok and "." not in tok
            ]
            for prefix in allowed_verb_paths:
                if (
                    len(cmd_words) >= len(prefix)
                    and tuple(cmd_words[: len(prefix)]) == prefix
                ):
                    return False
            return True

        # Fail closed: unknown subcommands/verbs default to mutating.
        return True


def has_help_flag(argv: Sequence[str]) -> bool:
    """Return True only for pure help invocations without extra option flags."""
    return AnnolidRunPolicyMixin._has_help_flag(argv)


def extract_positional_args(argv: Sequence[str]) -> list[str]:
    """Extract non-flag positional command tokens from ``argv``."""
    return AnnolidRunPolicyMixin._extract_positional_args(argv)


def is_mutating_argv(argv: Sequence[str]) -> bool:
    """Classify whether an ``annolid-run`` argv sequence may mutate state."""
    return AnnolidRunPolicyMixin._is_mutating(argv)
