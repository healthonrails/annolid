"""Headless CLI for Annolid's Pretrained Model Zoo and local models folder.

Invoked via ``annolid-run model-zoo <subcommand> ...``.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from annolid.services.model_zoo import (
    download_zoo_model,
    export_model_bundle,
    format_model_usage_commands,
    get_catalog_links,
    get_pretrained_models_dir,
    get_zoo_model,
    install_local_model,
    list_zoo_models,
    remove_local_model,
)


def _add_models_dir_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--models-dir",
        default=None,
        help="Override local pretrained models folder (default: $ANNOLID_MODELS_DIR or ~/.annolid/models).",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annolid-run model-zoo",
        description=(
            "Browse, download, install, and share pretrained Annolid models "
            "organized by behavioral paradigm in ~/.annolid/models/."
        ),
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # dir
    dir_p = sub.add_parser(
        "dir",
        help="Print (and optionally create) the local pretrained models folder path.",
    )
    _add_models_dir_arg(dir_p)
    dir_p.add_argument(
        "--create",
        action="store_true",
        help="Create the local models folder if it does not exist yet.",
    )
    dir_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    # list
    list_p = sub.add_parser(
        "list",
        help="List curated and local pretrained models by behavioral paradigm.",
    )
    _add_models_dir_arg(list_p)
    list_p.add_argument("--query", "-q", default=None, help="Free-text search query.")
    list_p.add_argument(
        "--paradigm", default=None, help="Filter by behavioral paradigm."
    )
    list_p.add_argument(
        "--species", default=None, help="Filter by species (e.g. mouse, rat, fly)."
    )
    list_p.add_argument(
        "--task",
        default=None,
        help="Filter by task (e.g. instance_segmentation, pose_estimation).",
    )
    list_p.add_argument(
        "--backend",
        default=None,
        help="Filter by backend (e.g. cutie, yolo, detectron2).",
    )
    list_p.add_argument(
        "--installed",
        action="store_true",
        help="Show only models currently installed on disk.",
    )
    list_p.add_argument(
        "--verify",
        action="store_true",
        help="Verify pinned checksums of locally installed models.",
    )
    list_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    # info
    info_p = sub.add_parser(
        "info",
        help="Show full model card, links, and inference/fine-tuning commands for an entry.",
    )
    info_p.add_argument(
        "id", help="Model Zoo entry ID (see `annolid-run model-zoo list`)."
    )
    _add_models_dir_arg(info_p)
    info_p.add_argument(
        "--verify",
        action="store_true",
        help="Verify pinned checksum if installed locally.",
    )
    info_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    # download
    dl_p = sub.add_parser(
        "download",
        help="Download a pretrained model into the shared local models folder.",
    )
    dl_p.add_argument("id", help="Model Zoo entry ID to download.")
    _add_models_dir_arg(dl_p)
    dl_p.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if weights already exist locally.",
    )
    dl_p.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip checksum verification (not recommended).",
    )
    dl_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    # install
    inst_p = sub.add_parser(
        "install",
        help="Install a local trained checkpoint or run directory into ~/.annolid/models/.",
    )
    inst_p.add_argument(
        "source",
        help="Path to a weight file (.pt/.pth/.onnx/...) or a training run directory.",
    )
    _add_models_dir_arg(inst_p)
    inst_p.add_argument("--id", default=None, help="Optional Model Zoo slug ID.")
    inst_p.add_argument("--name", default=None, help="Human-readable model name.")
    inst_p.add_argument(
        "--paradigm",
        default="Custom Lab Paradigm",
        help="Behavioral paradigm (e.g. 'Open Field', 'Elevated Plus Maze').",
    )
    inst_p.add_argument(
        "--species",
        default="mouse",
        help="Comma-separated species list (e.g. 'mouse,rat').",
    )
    inst_p.add_argument(
        "--camera-view",
        default="any",
        help="Camera perspective (e.g. 'top-down', 'side-view', 'microscopy').",
    )
    inst_p.add_argument("--task", default=None, help="Override inferred task.")
    inst_p.add_argument("--backend", default=None, help="Override inferred backend.")
    inst_p.add_argument(
        "--classes",
        default=None,
        help="Comma-separated class or keypoint names (auto-detected from data.yaml/args.yaml when omitted).",
    )
    inst_p.add_argument(
        "--summary", default="", help="Short description of the model and setup."
    )
    inst_p.add_argument(
        "--fine-tune-guide", default="", help="Few-shot fine-tuning note."
    )
    inst_p.add_argument(
        "--imgsz", type=int, default=None, help="Recommended inference image size."
    )
    inst_p.add_argument(
        "--preview", default=None, help="Optional path to an example frame image."
    )
    inst_p.add_argument(
        "--license", default="", help="License identifier (e.g. CC-BY-NC-4.0)."
    )
    inst_p.add_argument("--citation", default="", help="Paper or lab citation.")
    inst_p.add_argument("--tags", default="", help="Comma-separated searchable tags.")
    inst_p.add_argument(
        "--link",
        action="store_true",
        help="Symlink instead of copying the checkpoint into the models folder.",
    )
    inst_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    # export
    exp_p = sub.add_parser(
        "export",
        help="Package a trained checkpoint into a shareable Model Zoo bundle (model_card.json + README.md).",
    )
    exp_p.add_argument(
        "source",
        help="Path to a weight file (.pt/.pth/.onnx/...) or training run directory.",
    )
    exp_p.add_argument(
        "--output",
        "-o",
        required=True,
        help="Destination folder for the shareable Model Zoo bundle.",
    )
    exp_p.add_argument("--id", default=None, help="Optional Model Zoo slug ID.")
    exp_p.add_argument("--name", default=None, help="Human-readable model name.")
    exp_p.add_argument("--paradigm", default="Open Field", help="Behavioral paradigm.")
    exp_p.add_argument(
        "--species", default="mouse", help="Comma-separated species list."
    )
    exp_p.add_argument("--camera-view", default="top-down", help="Camera perspective.")
    exp_p.add_argument("--task", default=None, help="Override inferred task.")
    exp_p.add_argument("--backend", default=None, help="Override inferred backend.")
    exp_p.add_argument(
        "--classes", default=None, help="Comma-separated class or keypoint names."
    )
    exp_p.add_argument("--summary", default="", help="Model summary.")
    exp_p.add_argument(
        "--fine-tune-guide", default="", help="Few-shot fine-tuning instructions."
    )
    exp_p.add_argument(
        "--imgsz", type=int, default=None, help="Recommended image size."
    )
    exp_p.add_argument(
        "--preview", default=None, help="Optional example image to include."
    )
    exp_p.add_argument(
        "--dataset-url", default="", help="Optional link to sample dataset."
    )
    exp_p.add_argument(
        "--video-demo-url", default="", help="Optional link to demo video."
    )
    exp_p.add_argument("--license", default="CC-BY-NC-4.0", help="License identifier.")
    exp_p.add_argument("--citation", default="", help="Citation text.")
    exp_p.add_argument("--tags", default="", help="Comma-separated tags.")
    exp_p.add_argument(
        "--no-weights",
        action="store_true",
        help="Export only model_card.json, README.md, and SHA-256 without copying the binary weights.",
    )
    exp_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    # remove
    rm_p = sub.add_parser(
        "remove",
        help="Remove a locally installed model from the shared models folder.",
    )
    rm_p.add_argument("id", help="Installed Model Zoo entry ID to remove.")
    _add_models_dir_arg(rm_p)
    rm_p.add_argument("--json", action="store_true", help="Emit JSON output.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cmd = str(args.subcommand)

    if cmd == "dir":
        path = get_pretrained_models_dir(args.models_dir, create=bool(args.create))
        payload = {
            "models_dir": str(path),
            "exists": path.is_dir(),
            **get_catalog_links(),
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(str(path))
        return 0

    if cmd == "list":
        statuses = list_zoo_models(
            models_dir=args.models_dir,
            query=args.query,
            paradigm=args.paradigm,
            species=args.species,
            task=args.task,
            backend=args.backend,
            installed_only=bool(args.installed),
            verify_checksums=bool(args.verify),
        )
        if args.json:
            print(json.dumps([st.to_dict() for st in statuses], indent=2))
            return 0
        if not statuses:
            print("No matching Model Zoo entries found.")
            return 0
        models_root = get_pretrained_models_dir(args.models_dir, create=False)
        print(
            f"Annolid Model Zoo ({len(statuses)} entries) — local folder: {models_root}"
        )
        print("-" * 88)
        for st in statuses:
            e = st.entry
            badge = "[INSTALLED]" if st.installed else "[AVAILABLE]"
            sp = ", ".join(e.species) if e.species else "-"
            print(f"{badge:<12} {e.id:<36} {e.backend:<18} {e.paradigm}")
            print(f"             {e.name} | species={sp} | task={e.task}")
            if st.primary_weight_path is not None:
                print(f"             local: {st.primary_weight_path}")
        return 0

    if cmd == "info":
        try:
            st = get_zoo_model(
                args.id,
                models_dir=args.models_dir,
                verify_checksums=bool(args.verify),
            )
        except KeyError as exc:
            print(f"[annolid-run model-zoo] {exc}", file=sys.stderr)
            return 1
        commands = format_model_usage_commands(st)
        payload = {**st.to_dict(), "commands": commands}
        if args.json:
            print(json.dumps(payload, indent=2))
            return 0
        e = st.entry
        print(f"{e.name} ({e.id})")
        print(
            f"  Status:      {'Installed' if st.installed else 'Available'} ({st.location_hint})"
        )
        print(f"  Paradigm:    {e.paradigm}")
        print(f"  Species:     {', '.join(e.species) or '-'}")
        print(f"  Camera view: {e.camera_view}")
        print(
            f"  Task:        {e.task} | Backend: {e.backend} | Mode: {e.training_mode}"
        )
        if e.classes:
            print(f"  Classes:     {', '.join(e.classes)}")
        if e.summary:
            print(f"  Summary:     {e.summary}")
        if e.fine_tune_guide:
            print(f"  Fine-tune:   {e.fine_tune_guide}")
        if e.artifacts:
            print("  Artifacts:")
            for art in e.artifacts:
                digest = (
                    f"sha256={art.sha256[:12]}…"
                    if art.sha256
                    else (f"md5={art.md5[:12]}…" if art.md5 else "unpinned")
                )
                print(f"    - {art.file_name} ({art.source_type}, {digest}) {art.url}")
        if e.dataset_url:
            print(f"  Dataset:     {e.dataset_url}")
        if e.video_demo_url:
            print(f"  Video demo:  {e.video_demo_url}")
        if commands:
            print("  Commands:")
            for label, cmd_str in commands.items():
                print(f"    {label}: {cmd_str}")
        return 0

    if cmd == "download":
        try:
            res = download_zoo_model(
                args.id,
                models_dir=args.models_dir,
                force=bool(args.force),
                verify_checksum=not bool(args.no_verify),
            )
        except Exception as exc:
            print(f"[annolid-run model-zoo] {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
            return 0
        verb = "Reused cached" if res.reused_existing else "Downloaded"
        print(f"{verb} '{res.entry_id}' -> {res.target_dir}")
        for fpath in res.files:
            print(f"  - {fpath}")
        for warn in res.warnings:
            print(f"  Note: {warn}")
        return 0

    if cmd == "install":
        try:
            st = install_local_model(
                args.source,
                entry_id=args.id,
                name=args.name,
                paradigm=args.paradigm,
                species=args.species,
                camera_view=args.camera_view,
                task=args.task,
                backend=args.backend,
                classes=args.classes,
                summary=args.summary,
                fine_tune_guide=args.fine_tune_guide,
                recommended_imgsz=args.imgsz,
                preview_image=args.preview,
                license_name=args.license,
                citation=args.citation,
                tags=args.tags,
                copy=not bool(args.link),
                models_dir=args.models_dir,
            )
        except Exception as exc:
            print(f"[annolid-run model-zoo] {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(st.to_dict(), indent=2))
            return 0
        print(
            f"Installed '{st.entry.id}' ({st.entry.name}) -> {st.primary_weight_path}"
        )
        return 0

    if cmd == "export":
        try:
            res = export_model_bundle(
                args.source,
                args.output,
                entry_id=args.id,
                name=args.name,
                paradigm=args.paradigm,
                species=args.species,
                camera_view=args.camera_view,
                task=args.task,
                backend=args.backend,
                classes=args.classes,
                summary=args.summary,
                fine_tune_guide=args.fine_tune_guide,
                recommended_imgsz=args.imgsz,
                preview_image=args.preview,
                dataset_url=args.dataset_url,
                video_demo_url=args.video_demo_url,
                license_name=args.license,
                citation=args.citation,
                tags=args.tags,
                include_weights=not bool(args.no_weights),
            )
        except Exception as exc:
            print(f"[annolid-run model-zoo] {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(res, indent=2))
            return 0
        print(
            f"Exported shareable Model Zoo bundle '{res['entry_id']}' -> {res['bundle_dir']}"
        )
        print(f"  Model card: {res['model_card']}")
        print(f"  README:     {res['readme']}")
        if res.get("weight_path"):
            print(f"  Weights:    {res['weight_path']}")
        return 0

    if cmd == "remove":
        try:
            res = remove_local_model(args.id, models_dir=args.models_dir)
        except Exception as exc:
            print(f"[annolid-run model-zoo] {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(res, indent=2))
            return 0
        print(f"Removed local Model Zoo entry '{res['entry_id']}': {res['removed']}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
