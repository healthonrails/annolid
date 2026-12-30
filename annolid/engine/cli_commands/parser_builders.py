"""Root argparse builders and grouped help formatting for ``annolid.engine.cli``."""

from __future__ import annotations

import argparse
from typing import Any, Callable, Optional

from annolid.engine.cli_commands.parsers_agent_runtime import (
    register_agent_runtime_subparsers,
)
from annolid.engine.cli_commands.parsers_behavior import (
    register_behavior_subparsers,
)
from annolid.engine.cli_commands.parsers_data_io import (
    register_data_io_subparsers,
)
from annolid.engine.cli_commands.parsers_tracking_pose import (
    register_tracking_pose_subparsers,
)

__all__ = [
    "_AnnolidHelpFormatter",
    "_PLUGIN_HELP_GROUPS",
    "_ROOT_COMMAND_GROUPS",
    "_action_option_strings",
    "_build_plugin_help_summary",
    "_collect_root_command_help",
    "_format_root_help",
    "_mode_help_epilog",
    "_plugin_examples",
    "_plugin_help_description",
    "_root_help_epilog",
    "_summarize_action_help",
    "build_root_parser",
    "register_agent_runtime_subparsers",
    "register_behavior_subparsers",
    "register_data_io_subparsers",
    "register_model_subparsers",
    "register_tracking_pose_subparsers",
    "register_utility_subparsers",
]


class _AnnolidHelpFormatter(
    argparse.ArgumentDefaultsHelpFormatter,
    argparse.RawDescriptionHelpFormatter,
):
    pass


_ROOT_COMMAND_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Models",
        (
            "list-models",
            "model-zoo",
            "dinov3-models",
            "train",
            "predict",
            "runs",
            "colab",
            "sim2real",
        ),
    ),
    (
        "Tracking",
        (
            "track-qc",
            "track-bgsub",
            "repair-tracks",
            "verify-bidirectional",
            "split-arenas",
            "export-movement",
            "export-nwb",
            "gap-report",
            "tracking-stats",
            "kinematics",
            "zone-analysis",
            "segment-body-parts",
            "register-mouse-parts",
            "train-mouse-part-net",
            "benchmark-body-parts",
            "body-part-ethogram",
            "pose-qc",
            "filter-pose",
            "swap-pose",
            "correct-pose-ids",
            "pose-kinematics",
            "render-pose-video",
            "eval-pose",
            "benchmark-pose",
            "quantize-pose",
            "triangulate-3d",
            "vlm-keypoint-draft",
            "vlm-keypoint-audit",
        ),
    ),
    (
        "Behavior",
        (
            "time-budget",
            "calibrate-freezing",
            "pixel-freezing",
            "optical-flow",
            "behavior-qc",
            "behavior-irr",
            "behavior-cohort",
            "assay-cohort",
            "power-analysis",
            "behavior-search",
            "boris-import",
            "boris-export",
            "glitter2-export",
            "social-hierarchy",
            "discover-motifs",
            "discover-paradigm",
            "discover-morphology-states",
            "refine-timeline",
            "keypoint-moseq",
            "sync-led",
            "usv-coupling",
            "study",
            "check-timing",
            "blind",
            "report",
        ),
    ),
    (
        "Agent",
        (
            "agent",
            "agent-onboard",
            "agent-status",
            "agent-behavior",
            "agent-capabilities",
            "agent-skill-pool",
            "agent-tool-pool",
            "agent-turn-snapshots",
            "agent-security-check",
            "agent-security-audit",
            "agent-secrets-audit",
            "agent-secrets-set",
            "agent-secrets-remove",
            "agent-secrets-migrate",
            "agent-config-migrate",
            "agent-box-auth-url",
            "agent-box-auth-exchange",
            "agent-box-token-refresh",
            "agent-update",
            "agent-eval",
            "agent-meta-learning-status",
            "agent-meta-learning-history",
            "agent-meta-learning-maintenance-status",
            "agent-meta-learning-maintenance-next-window",
            "agent-meta-learning-maintenance-run",
            "agent-skills-import",
            "agent-cron-list",
            "agent-cron-add",
            "agent-cron-remove",
            "agent-cron-enable",
            "agent-cron-run",
        ),
    ),
    (
        "Data",
        (
            "annotations",
            "collect-labels",
            "extract-frames",
            "extract-outliers",
            "index-to-yolo",
            "import-deeplabcut-training-data",
            "import-pose",
            "export-pose",
            "dino-kpseg-embeddings",
            "dino-kpseg-audit",
            "dino-kpseg-split",
            "dino-kpseg-precompute",
        ),
    ),
    (
        "Utilities",
        (
            "doctor",
            "diagnostics",
            "runtime",
            "digital-twins",
            "validate-agent-output",
            "validate-agent-tools",
            "citations-list",
            "citations-upsert",
            "citations-remove",
            "citations-format",
            "memory",
            "ocr",
            "voice",
            "tutorial-video",
            "explainer-video",
            "video-studio",
            "update",
        ),
    ),
)


def _root_help_epilog() -> str:
    return (
        "Quick start:\n"
        "  annolid-run list-models\n"
        "  annolid-run dinov3-models --list\n"
        "  annolid-run dinov3-models --model facebook/dinov3-vits16-pretrain-lvd1689m\n"
        "  annolid-run train <model> --help-model\n"
        "  annolid-run predict <model> --help-model\n"
        "  annolid-run agent-status\n"
        "  annolid-run agent-behavior --video /path/to/video.mp4\n"
        "  annolid-run agent-capabilities\n"
        "  annolid-run help train\n\n"
        "Common areas:\n"
        "  Models: train, predict, list-models, dinov3-models\n"
        "  Tracking: track-qc, repair-tracks, gap-report, tracking-stats, kinematics, zone-analysis, segment-body-parts, register-mouse-parts, train-mouse-part-net, body-part-ethogram\n"
        "  Behavior: time-budget, behavior-qc, behavior-irr, behavior-cohort, behavior-search, boris-import, boris-export, glitter2-export, report\n"
        "  Agent: agent, agent-behavior, agent-status, agent-capabilities, agent-security-*, agent-cron-*\n"
        "  Data: collect-labels, index-to-yolo, import-deeplabcut-training-data, import-pose, export-pose\n"
        "  Utilities: citations-*, validate-agent-output, validate-agent-tools"
    )


def _mode_help_epilog(mode: str) -> str:
    label = str(mode or "").strip().lower()
    if label == "train":
        return (
            "Examples:\n"
            "  annolid-run train dino_kpseg --help-model\n"
            "  annolid-run help train dino_kpseg\n"
            "  annolid-run list-models"
        )
    return (
        "Examples:\n"
        "  annolid-run predict dino_kpseg --help-model\n"
        "  annolid-run help predict dino_kpseg\n"
        "  annolid-run list-models"
    )


_PLUGIN_HELP_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Required inputs",
        (
            "--data",
            "--source",
            "--weights",
            "--run-config",
        ),
    ),
    (
        "Outputs and run location",
        (
            "--output",
            "--runs-root",
            "--run-name",
            "--project",
            "--name",
        ),
    ),
    (
        "Model and runtime",
        (
            "--model-name",
            "--device",
            "--imgsz",
            "--short-side",
            "--layers",
        ),
    ),
    (
        "Training controls",
        (
            "--epochs",
            "--batch",
            "--lr",
            "--accumulate",
            "--grad-clip",
            "--threshold",
            "--conf",
            "--iou",
        ),
    ),
    (
        "Data and augmentation",
        (
            "--data-format",
            "--instance-mode",
            "--bbox-scale",
            "--augment",
            "--no-augment",
            "--hflip",
            "--degrees",
            "--translate",
            "--scale",
        ),
    ),
    (
        "Saving and reporting",
        (
            "--save",
            "--save-txt",
            "--plots",
            "--log-every-steps",
            "--tb-projector",
            "--tb-add-graph",
        ),
    ),
)


def _summarize_action_help(action: argparse.Action) -> str:
    help_text = str(getattr(action, "help", "") or "").strip()
    if not help_text:
        return "See full flag list below."
    return help_text.rstrip(".")


def _action_option_strings(action: argparse.Action) -> tuple[str, ...]:
    return tuple(str(token) for token in getattr(action, "option_strings", ()) if token)


def _build_plugin_help_summary(
    parser: argparse.ArgumentParser,
    *,
    mode: str,
    help_sections: tuple[tuple[str, tuple[str, ...]], ...] = (),
) -> str:
    optional_actions = [
        action
        for action in getattr(parser, "_actions", [])
        if getattr(action, "option_strings", None)
        and "--help" not in set(action.option_strings)
    ]
    lines: list[str] = []
    seen_dests: set[str] = set()
    section_groups = help_sections or _PLUGIN_HELP_GROUPS
    for group_name, preferred_options in section_groups:
        matched: list[argparse.Action] = []
        for option in preferred_options:
            for action in optional_actions:
                if action.dest in seen_dests:
                    continue
                if option in _action_option_strings(action):
                    matched.append(action)
                    seen_dests.add(str(action.dest))
                    break
        if not matched:
            continue
        lines.append(f"{group_name}:")
        for action in matched:
            primary = next(
                (opt for opt in _action_option_strings(action) if opt.startswith("--")),
                _action_option_strings(action)[0],
            )
            lines.append(f"  {primary:<24} {_summarize_action_help(action)}")
        lines.append("")
    if not lines:
        return ""
    header = (
        "Quick reference:\n"
        "  Start with the flags in these groups, then use the full flag list below for advanced tuning.\n\n"
    )
    return header + "\n".join(lines).rstrip()


def _plugin_help_description(
    *,
    mode: str,
    model_name: str,
    plugin_description: str,
    parser: argparse.ArgumentParser,
    help_sections: tuple[tuple[str, tuple[str, ...]], ...] = (),
) -> str:
    mode_label = "training" if mode == "train" else "inference"
    lines = [
        f"Model-specific {mode_label} help for `{model_name}`.",
    ]
    detail = str(plugin_description or "").strip()
    if detail:
        lines.append(detail)
    lines.append("Flags below are provided by the plugin.")
    summary = _build_plugin_help_summary(
        parser,
        mode=mode,
        help_sections=help_sections,
    )
    if summary:
        lines.extend(["", summary])
    return "\n".join(lines)


def _plugin_examples(
    plugin: object,
    *,
    mode: str,
    model_name: str,
) -> str:
    if mode == "train":
        examples = tuple(
            str(item)
            for item in getattr(plugin, "train_examples", ())
            if str(item).strip()
        )
        if examples:
            return "Examples:\n" + "\n".join(f"  {item}" for item in examples)
        return (
            "Examples:\n"
            f"  annolid-run train {model_name} --help-model\n"
            f"  annolid-run help train {model_name}\n"
            f"  annolid-run train {model_name} --run-config <path>"
        )
    examples = tuple(
        str(item)
        for item in getattr(plugin, "predict_examples", ())
        if str(item).strip()
    )
    if examples:
        return "Examples:\n" + "\n".join(f"  {item}" for item in examples)
    return (
        "Examples:\n"
        f"  annolid-run predict {model_name} --help-model\n"
        f"  annolid-run help predict {model_name}\n"
        f"  annolid-run predict {model_name} --source <video-or-image>"
    )


def _collect_root_command_help(
    parser: argparse.ArgumentParser,
) -> dict[str, str]:
    command_help: dict[str, str] = {}
    for action in getattr(parser, "_actions", []):
        if not isinstance(action, argparse._SubParsersAction):
            continue
        for choice_action in getattr(action, "_choices_actions", []):
            command_help[str(choice_action.dest)] = str(
                choice_action.help or ""
            ).strip()
    command_help.setdefault(
        "runtime",
        "Inspect and install optional on-demand runtime packages and profiles.",
    )
    command_help.setdefault(
        "model-zoo",
        "Browse, download, install, and share pretrained models in ~/.annolid/models/.",
    )
    command_help.setdefault(
        "runs",
        "Discover, inspect, diff hyperparameters, and check health of training runs.",
    )
    command_help.setdefault(
        "colab",
        "Authenticate with Google Colab and run remote GPU/TPU training or inference.",
    )
    command_help.setdefault(
        "sim2real",
        "Match example videos to Mouse/Fly 3D simulations, generate datasets, iterate on Colab, and write reports.",
    )
    command_help.setdefault("memory", "Memory inspection and maintenance commands.")
    command_help.setdefault(
        "ocr",
        "Run local CPU OCR (llamaindex/OCRia-nano-1) on images, video frames, and PDFs.",
    )
    command_help.setdefault(
        "voice",
        "Voice synthesis, multi-scene narration, and shareable TTS voice profiles.",
    )
    command_help.setdefault(
        "tutorial-video",
        "Scaffold, narrate, compose, verify, and publish 1080p step-by-step tutorial videos.",
    )
    command_help.setdefault(
        "explainer-video",
        "Create 3Blue1Brown / Andrew Ng style animated concept explainer videos with equation anatomy and live dynamics.",
    )
    command_help.setdefault(
        "video-studio",
        "Guardrailed video post-production: FFmpeg quality gates, verifiable receipts, Shorts/Reels/Square repurposing, safe-area captions, silence trimming, and clip merges.",
    )
    command_help.setdefault(
        "update",
        "Check, run, or roll back Annolid updates.",
    )
    return command_help


def _format_root_help(parser: argparse.ArgumentParser) -> str:
    command_help = _collect_root_command_help(parser)
    lines = [
        "usage: annolid-run <command> [options]",
        "",
        "Annolid command-line interface for models, agent workflows, datasets, validation, and maintenance tasks.",
        "",
        "Quick start:",
        "  annolid-run list-models",
        "  annolid-run runtime status",
        "  annolid-run dinov3-models --list",
        "  annolid-run train <model> --help-model",
        "  annolid-run predict <model> --help-model",
        "  annolid-run agent-status",
        "  annolid-run agent-capabilities",
        "  annolid-run help train",
        "",
    ]
    for group_name, commands in _ROOT_COMMAND_GROUPS:
        lines.append(f"{group_name}:")
        for command in commands:
            help_text = command_help.get(command, "")
            lines.append(f"  {command:<34} {help_text}")
        lines.append("")
    lines.extend(
        [
            "Options:",
            "  -h, --help                         Show this grouped root help.",
            "",
            "Examples:",
            "  annolid-run help",
            "  annolid-run help predict",
            "  annolid-run memory stats --scope global",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _make_handler_resolver(
    cli_module: Any = None,
) -> Callable[[str], Callable[..., Any]]:
    def _resolve(name: str) -> Callable[..., Any]:
        target = cli_module
        if target is None:
            from annolid.engine import cli as target
        handler = getattr(target, name)
        if not callable(handler):
            raise TypeError(f"CLI handler {name!r} is not callable")
        return handler

    return _resolve


def register_model_subparsers(
    sub: Any,
    resolve_handler: Optional[Callable[[str], Callable[..., Any]]] = None,
) -> None:
    """Register model catalog, train, and predict subparsers."""
    resolve = resolve_handler or _make_handler_resolver()

    list_p = sub.add_parser("list-models", help="List available model plugins.")
    list_p.set_defaults(_handler=resolve("_cmd_list_models"))

    dinov3_p = sub.add_parser(
        "dinov3-models",
        help="List or pre-download DINOv3 feature backbones.",
    )
    dinov3_p.add_argument(
        "--list",
        action="store_true",
        help="List supported DINO-family feature backbones as JSON.",
    )
    dinov3_p.add_argument(
        "--dinov3-only",
        action="store_true",
        help="With --list, hide compatible non-DINOv3 backbones.",
    )
    dinov3_p.add_argument(
        "--model",
        action="append",
        help=(
            "Model id, display name, or alias to download. May be repeated. "
            "Defaults to the recommended DINOv3 ViT-S/16 checkpoint."
        ),
    )
    dinov3_p.add_argument(
        "--cache-dir",
        default=None,
        help="Optional Hugging Face cache directory. DINOV3_LOCATION is also honored.",
    )
    dinov3_p.add_argument(
        "--local-files-only",
        action="store_true",
        help="Verify the model is already cached without network access.",
    )
    dinov3_p.set_defaults(_handler=resolve("_cmd_dinov3_models"))

    train_p = sub.add_parser("train", help="Train a model.")
    train_p.description = (
        "Train an Annolid model plugin. Use `list-models` to discover model names, "
        "then use `--help-model` for plugin-specific arguments."
    )
    train_p.epilog = _mode_help_epilog("train")
    train_p.formatter_class = _AnnolidHelpFormatter
    train_p.add_argument("model", help="Model plugin name (see list-models).")
    train_p.add_argument(
        "--help-model", action="store_true", help="Show model-specific help."
    )
    train_p.set_defaults(_handler="train")

    pred_p = sub.add_parser("predict", help="Run inference.")
    pred_p.description = (
        "Run inference with an Annolid model plugin. Use `list-models` to discover "
        "model names, then use `--help-model` for plugin-specific arguments."
    )
    pred_p.epilog = _mode_help_epilog("predict")
    pred_p.formatter_class = _AnnolidHelpFormatter
    pred_p.add_argument("model", help="Model plugin name (see list-models).")
    pred_p.add_argument(
        "--help-model", action="store_true", help="Show model-specific help."
    )
    pred_p.set_defaults(_handler="predict")


def register_utility_subparsers(
    sub: Any,
    resolve_handler: Optional[Callable[[str], Callable[..., Any]]] = None,
) -> None:
    """Register agent validation and BibTeX citation subparsers."""
    resolve = resolve_handler or _make_handler_resolver()

    dt_p = sub.add_parser(
        "digital-twins",
        help="List, download, verify, or manage cached Digital Twin release asset packs.",
    )
    dt_sub = dt_p.add_subparsers(dest="dt_action", required=True)

    dt_list = dt_sub.add_parser(
        "list",
        help="List Digital Twin asset packs and their bundled/cached status.",
    )
    dt_list.add_argument(
        "--cache-dir", default=None, help="Override cache root directory."
    )
    dt_list.add_argument(
        "--verify",
        action="store_true",
        help="Re-hash cached files against pinned SHA-256 receipts.",
    )
    dt_list.add_argument("--json", action="store_true", help="Emit JSON output.")
    dt_list.set_defaults(_handler=resolve("_cmd_digital_twins"))

    dt_dl = dt_sub.add_parser(
        "download",
        help="Download, SHA-256 verify, and cache Digital Twin release asset pack(s).",
    )
    dt_dl.add_argument(
        "pack_id",
        nargs="?",
        default=None,
        help="Pack id (e.g. mouse_blender_studio or mouse_mujoco_runtime).",
    )
    dt_dl.add_argument(
        "--all", action="store_true", help="Download all cataloged digital twin packs."
    )
    dt_dl.add_argument(
        "--force",
        action="store_true",
        help="Force re-download and re-verify even if already cached.",
    )
    dt_dl.add_argument(
        "--verify",
        action="store_true",
        help="Verify every existing cached file hash before reusing.",
    )
    dt_dl.add_argument(
        "--cache-dir", default=None, help="Override cache root directory."
    )
    dt_dl.add_argument("--json", action="store_true", help="Emit JSON output.")
    dt_dl.set_defaults(_handler=resolve("_cmd_digital_twins"))

    dt_verify = dt_sub.add_parser(
        "verify",
        help="Re-hash and verify cached Digital Twin asset pack integrity.",
    )
    dt_verify.add_argument(
        "pack_id", nargs="?", default=None, help="Optional pack id to verify."
    )
    dt_verify.add_argument(
        "--cache-dir", default=None, help="Override cache root directory."
    )
    dt_verify.add_argument("--json", action="store_true", help="Emit JSON output.")
    dt_verify.set_defaults(_handler=resolve("_cmd_digital_twins"))

    dt_path = dt_sub.add_parser(
        "path",
        help="Print the local bundled or cached path for a Digital Twin pack.",
    )
    dt_path.add_argument("pack_id", help="Pack id to resolve.")
    dt_path.add_argument(
        "--auto-download",
        action="store_true",
        help="Automatically download and verify if not present locally.",
    )
    dt_path.add_argument(
        "--cache-dir", default=None, help="Override cache root directory."
    )
    dt_path.add_argument("--json", action="store_true", help="Emit JSON output.")
    dt_path.set_defaults(_handler=resolve("_cmd_digital_twins"))

    dt_clear = dt_sub.add_parser(
        "clear",
        help="Remove cached Digital Twin asset pack(s) from the local cache.",
    )
    dt_clear.add_argument("pack_id", nargs="?", default=None, help="Pack id to remove.")
    dt_clear.add_argument(
        "--all", action="store_true", help="Remove all cached digital twin packs."
    )
    dt_clear.add_argument(
        "--cache-dir", default=None, help="Override cache root directory."
    )
    dt_clear.add_argument("--json", action="store_true", help="Emit JSON output.")
    dt_clear.set_defaults(_handler=resolve("_cmd_digital_twins"))

    val_p = sub.add_parser(
        "validate-agent-output",
        help="Validate agent NDJSON output against the canonical JSON Schema.",
    )
    val_p.add_argument("--ndjson", required=True, help="Path to the NDJSON file.")
    val_p.add_argument(
        "--max-errors",
        type=int,
        default=1,
        help="Stop after this many errors (default: 1).",
    )
    val_p.set_defaults(_handler=resolve("_cmd_validate_agent_output"))

    validate_tools_p = sub.add_parser(
        "validate-agent-tools",
        help="Run lightweight validation checks for agent tool modules.",
    )
    validate_tools_p.set_defaults(_handler=resolve("_cmd_agent_validate_tools"))

    citations_list_p = sub.add_parser(
        "citations-list",
        help="List/search BibTeX entries from a .bib file.",
    )
    citations_list_p.add_argument(
        "--bib-file", required=True, help="Path to a BibTeX .bib file."
    )
    citations_list_p.add_argument(
        "--query",
        default=None,
        help="Optional case-insensitive substring query.",
    )
    citations_list_p.add_argument(
        "--field",
        default=None,
        help="Optional field name to constrain query, e.g. title or author.",
    )
    citations_list_p.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum number of entries returned (default: 50).",
    )
    citations_list_p.add_argument(
        "--verbose",
        action="store_true",
        help="Include complete entry fields in output.",
    )
    citations_list_p.set_defaults(_handler=resolve("_cmd_citations_list"))

    citations_upsert_p = sub.add_parser(
        "citations-upsert",
        help="Create or update a BibTeX entry by key.",
    )
    citations_upsert_p.add_argument(
        "--bib-file", required=True, help="Path to a BibTeX .bib file."
    )
    citations_upsert_p.add_argument("--key", required=True, help="Citation key.")
    citations_upsert_p.add_argument(
        "--entry-type", default="article", help="BibTeX entry type (default: article)."
    )
    citations_upsert_p.add_argument(
        "--field",
        action="append",
        default=[],
        help="Field assignment in name=value format (repeatable).",
    )
    citations_upsert_p.add_argument("--title", default=None)
    citations_upsert_p.add_argument("--author", default=None)
    citations_upsert_p.add_argument("--year", default=None)
    citations_upsert_p.add_argument("--journal", default=None)
    citations_upsert_p.add_argument("--booktitle", default=None)
    citations_upsert_p.add_argument("--doi", default=None)
    citations_upsert_p.add_argument("--url", default=None)
    citations_upsert_p.add_argument(
        "--no-sort",
        action="store_true",
        help="Do not sort entries by key when writing output.",
    )
    citations_upsert_p.set_defaults(_handler=resolve("_cmd_citations_upsert"))

    citations_remove_p = sub.add_parser(
        "citations-remove",
        help="Remove a BibTeX entry by key.",
    )
    citations_remove_p.add_argument(
        "--bib-file", required=True, help="Path to a BibTeX .bib file."
    )
    citations_remove_p.add_argument("--key", required=True, help="Citation key.")
    citations_remove_p.add_argument(
        "--no-sort",
        action="store_true",
        help="Do not sort entries by key when writing output.",
    )
    citations_remove_p.set_defaults(_handler=resolve("_cmd_citations_remove"))

    citations_format_p = sub.add_parser(
        "citations-format",
        help="Rewrite a BibTeX file using canonical formatting.",
    )
    citations_format_p.add_argument(
        "--bib-file", required=True, help="Path to a BibTeX .bib file."
    )
    citations_format_p.add_argument(
        "--no-sort",
        action="store_true",
        help="Preserve original order instead of sorting by key.",
    )
    citations_format_p.set_defaults(_handler=resolve("_cmd_citations_format"))

    doctor_p = sub.add_parser(
        "doctor",
        help="Audit project/results dual-storage health (.json + *_annotations.ndjson) with optional safe repair.",
    )
    doctor_p.add_argument(
        "path",
        help="Project directory, results directory, LabelMe JSON, or *_annotations.ndjson store.",
    )
    doctor_p.add_argument(
        "--fix",
        action="store_true",
        help="Apply safe atomic repairs (salvage corrupt NDJSON lines, migrate frameless rows, compact duplicates).",
    )
    doctor_p.add_argument(
        "--compact",
        action="store_true",
        help="Compact redundant rows in *_annotations.ndjson stores atomically.",
    )
    doctor_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview repairs when combined with --fix or --compact without modifying files.",
    )
    doctor_p.add_argument(
        "--training-ready",
        action="store_true",
        help="Run pre-training dataset readiness checks (class counts, imbalance, source-group leakage).",
    )
    doctor_p.add_argument(
        "--min-class-examples",
        type=int,
        default=5,
        help="Minimum valid examples per class for --training-ready warnings (default: 5).",
    )
    doctor_p.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not create timestamped .bak backups before modifying NDJSON stores.",
    )
    doctor_p.add_argument(
        "--no-recursive",
        action="store_true",
        help="Only inspect the top-level directory without recursing.",
    )
    doctor_p.add_argument(
        "--skip-image-check",
        action="store_true",
        help="Skip verifying referenced imagePath files on disk.",
    )
    doctor_p.add_argument(
        "--max-issues",
        type=int,
        default=500,
        help="Maximum number of individual issues to keep in the report (default: 500).",
    )
    doctor_p.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero on warnings as well as errors.",
    )
    doctor_p.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON report to stdout.",
    )
    doctor_p.add_argument(
        "--output",
        default=None,
        help="Optional path to write the JSON report atomically.",
    )
    doctor_p.set_defaults(_handler=resolve("_cmd_doctor"))

    diag_p = sub.add_parser(
        "diagnostics",
        help="Collect a secret-redacted runtime diagnostics summary or export a ZIP support bundle.",
    )
    diag_p.add_argument(
        "--bundle",
        default=None,
        help="Optional path to write a secret-redacted ZIP support bundle.",
    )
    diag_p.add_argument(
        "--no-logs",
        action="store_true",
        help="Exclude recent log tails from the report and bundle.",
    )
    diag_p.add_argument(
        "--max-log-lines",
        type=int,
        default=200,
        help="Maximum trailing lines per recent log file (default: 200).",
    )
    diag_p.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON diagnostics report to stdout.",
    )
    diag_p.set_defaults(_handler=resolve("_cmd_diagnostics"))


def build_root_parser(*, cli_module: Any = None) -> argparse.ArgumentParser:
    """Build the top-level ``annolid-run`` ArgumentParser across all domains."""
    p = argparse.ArgumentParser(
        prog="annolid-run",
        description=(
            "Annolid command-line interface for models, agent workflows, datasets, "
            "validation, and maintenance tasks."
        ),
        epilog=_root_help_epilog(),
        formatter_class=_AnnolidHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)
    resolve = _make_handler_resolver(cli_module)

    register_model_subparsers(sub, resolve)
    register_utility_subparsers(sub, resolve)
    register_behavior_subparsers(sub, resolve)
    register_tracking_pose_subparsers(sub, resolve)
    register_data_io_subparsers(sub, resolve)
    register_agent_runtime_subparsers(sub, resolve)
    return p
