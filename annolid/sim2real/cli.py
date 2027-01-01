from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from annolid.colab.auth import ColabAuthRequiredError

from .models import (
    FLY_BEHAVIORS,
    MOUSE_ARENAS,
    MOUSE_COAT_PAIRS,
    MOUSE_EXPORT_LEVELS,
    MOUSE_HEADSTAGES,
    MOUSE_LIGHTING_PRESETS,
    MOUSE_OCCLUDERS,
    MOUSE_POSE_SCHEMAS,
    MOUSE_SCENARIOS,
    RAT_ARENAS,
    RAT_COAT_PATTERNS,
    RAT_INTERFACES,
    RAT_SCENARIOS,
    SAMPLING_STRATEGIES,
    SIM_TRAIN_MODELS,
    SimDatasetConfig,
)
from .service import Sim2RealWorkflowService


def _print_json_or_text(payload: object, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    if isinstance(payload, dict):
        for k, v in payload.items():
            if isinstance(v, (dict, list)):
                print(f"{k}: {json.dumps(v, ensure_ascii=False)}")
            else:
                print(f"{k}: {v}")
    else:
        print(payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annolid-run sim2real",
        description=(
            "Match real example videos to Annolid's 3D Mouse or FlyBody simulation, "
            "generate synthetic training datasets, train/fine-tune on Google Colab (or locally), "
            "evaluate on example videos, iterate to improve, and generate reports."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_video_sampling_args(
        subparser: argparse.ArgumentParser, *, default_species: str, default_task: str
    ) -> None:
        subparser.add_argument(
            "--video",
            action="append",
            required=True,
            help="Example video path or image folder (repeat --video for multiple examples).",
        )
        subparser.add_argument(
            "--project",
            required=True,
            help="Project directory to store environment profile, sampled frames, datasets, iterations, and reports.",
        )
        subparser.add_argument(
            "--species",
            choices=("auto", "mouse", "rat", "fly"),
            default=default_species,
            help="Target simulation species (auto infers from video cues).",
        )
        subparser.add_argument(
            "--task",
            choices=("yolo_seg", "yolo_pose", "yolo_detect"),
            default=default_task,
        )
        subparser.add_argument(
            "--export-level",
            choices=MOUSE_EXPORT_LEVELS,
            default="instances",
            help="Annotation granularity: instances, parts (coarse 4), semantic_parts (5), fine_parts (11), or hierarchical_parts.",
        )
        subparser.add_argument(
            "--pose-schema",
            choices=MOUSE_POSE_SCHEMAS,
            default="mouse13",
            help="Mouse pose keypoint schema (mouse13, calms7, or topdown6).",
        )
        subparser.add_argument(
            "--sampling-strategy",
            choices=SAMPLING_STRATEGIES,
            default="diverse",
            help="Frame sampling method for user videos (diverse K-Means+Coreset or uniform).",
        )
        subparser.add_argument(
            "--samples-per-video",
            type=int,
            default=24,
            help="Number of frames to sample per user video.",
        )
        subparser.add_argument("--frames-per-scenario", type=int, default=24)
        subparser.add_argument(
            "--mouse-subjects",
            type=int,
            default=None,
            help="Override number of simulated 3D mice (1-6).",
        )
        subparser.add_argument(
            "--body-scale",
            type=float,
            default=None,
            help="Override 3D mouse body scale multiplier (0.75-1.35).",
        )
        subparser.add_argument(
            "--export-coco",
            action="store_true",
            default=None,
            help="Export COCO Keypoints / COCO-Seg datasets alongside YOLO datasets.",
        )

    # sample (user-friendly entry point focused on sampling user videos -> matching 3D mouse sim)
    p_samp = sub.add_parser(
        "sample",
        help="Sample diverse frames from user videos, save sampled frame manifest, and match 3D simulation settings.",
    )
    _add_video_sampling_args(p_samp, default_species="mouse", default_task="yolo_pose")

    # analyze
    p_an = sub.add_parser(
        "analyze",
        help="Analyze example video(s) and infer matching 3D simulation environment parameters.",
    )
    _add_video_sampling_args(p_an, default_species="auto", default_task="yolo_seg")

    # generate
    p_gen = sub.add_parser(
        "generate",
        help="Generate an environment-matched Mouse 3D, Rat 3D, or FlyBody synthetic dataset.",
    )
    p_gen.add_argument(
        "--project", required=True, help="Sim-to-Real project directory."
    )
    p_gen.add_argument(
        "--output", default=None, help="Optional custom dataset output dir."
    )
    p_gen.add_argument("--species", choices=("mouse", "rat", "fly"), default=None)
    p_gen.add_argument(
        "--task", choices=("yolo_seg", "yolo_pose", "yolo_detect"), default=None
    )
    p_gen.add_argument("--export-level", choices=MOUSE_EXPORT_LEVELS, default=None)
    p_gen.add_argument("--pose-schema", choices=MOUSE_POSE_SCHEMAS, default=None)
    p_gen.add_argument(
        "--arena",
        choices=tuple(dict.fromkeys(MOUSE_ARENAS + RAT_ARENAS)),
        default=None,
    )
    p_gen.add_argument("--camera", default=None, help="Camera view override.")
    p_gen.add_argument("--lighting", choices=MOUSE_LIGHTING_PRESETS, default=None)
    p_gen.add_argument("--coat-pair", choices=MOUSE_COAT_PAIRS, default=None)
    p_gen.add_argument("--mouse-subjects", type=int, default=None)
    p_gen.add_argument("--body-scale", type=float, default=None)
    p_gen.add_argument("--rat-coat", choices=RAT_COAT_PATTERNS, default=None)
    p_gen.add_argument("--rat-interface", choices=RAT_INTERFACES, default=None)
    p_gen.add_argument("--rat-ablation", default=None)
    p_gen.add_argument("--rat-terrain-bump-cm", type=float, default=None)
    p_gen.add_argument("--occluder", choices=MOUSE_OCCLUDERS, default=None)
    p_gen.add_argument("--headstage", choices=MOUSE_HEADSTAGES, default=None)
    p_gen.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help=(
            f"Mouse scenarios ({', '.join(MOUSE_SCENARIOS)}), "
            f"Rat scenarios ({', '.join(RAT_SCENARIOS)}), "
            f"or FlyBody behaviors ({', '.join(FLY_BEHAVIORS)})."
        ),
    )
    p_gen.add_argument("--frames-per-scenario", type=int, default=None)
    p_gen.add_argument("--width", type=int, default=None)
    p_gen.add_argument("--height", type=int, default=None)
    p_gen.add_argument("--seed", type=int, default=None)
    p_gen.add_argument("--photometry-strength", type=float, default=None)
    p_gen.add_argument("--domain-randomization", type=float, default=None)
    p_gen.add_argument("--composite-bg", action="store_true", default=None)
    p_gen.add_argument("--export-coco", action="store_true", default=None)
    p_gen.add_argument("--real-labeled-dir", default=None)
    p_gen.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Allow explicit procedural fallback if Playwright/FlyBody runtime is unavailable.",
    )

    # iterate
    p_it = sub.add_parser(
        "iterate",
        help="Run closed-loop Generate -> Train/Fine-Tune (Colab/local) -> Evaluate -> Refine -> Report.",
    )
    p_it.add_argument("--project", required=True, help="Sim-to-Real project directory.")
    p_it.add_argument(
        "--iterations", type=int, default=2, help="Number of iterations to run."
    )
    p_it.add_argument(
        "--train-backend",
        choices=("colab", "local"),
        default="colab",
        help="Where to run training & evaluation inference.",
    )
    p_it.add_argument(
        "--colab-backend",
        choices=("auto", "cli", "api", "notebook"),
        default="auto",
    )
    p_it.add_argument("--gpu", "--accelerator", dest="accelerator", default="T4")
    p_it.add_argument("--high-mem", action="store_true")
    p_it.add_argument("--session", default=None, help="Reuse or name a Colab session.")
    p_it.add_argument("--keep-runtime", action="store_true")
    p_it.add_argument("--annolid-spec", default="annolid")
    p_it.add_argument(
        "--model",
        choices=SIM_TRAIN_MODELS,
        default="yolo",
        help="Model family to train (yolo for body-part seg/pose/detect, dino_kpseg or keypoint_rcnn for pose).",
    )
    p_it.add_argument(
        "--weights", default=None, help="Initial checkpoint to fine-tune from."
    )
    p_it.add_argument("--epochs", type=int, default=20)
    p_it.add_argument("--imgsz", type=int, default=640)
    p_it.add_argument("--batch", type=int, default=None)
    p_it.add_argument("--conf", type=float, default=0.25)
    p_it.add_argument("--eval-max-frames", type=int, default=24)
    p_it.add_argument("--gt-labelme-dir", default=None)
    p_it.add_argument("--target-score", type=float, default=0.88)
    p_it.add_argument(
        "--no-auto-adjust",
        action="store_true",
        help="Do not automatically apply advisor adjustments between iterations.",
    )
    p_it.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Allow explicit procedural fallback renderer if Playwright/FlyBody is unavailable.",
    )

    # evaluate
    p_ev = sub.add_parser(
        "evaluate",
        help="Evaluate a trained checkpoint directly on the project's example videos.",
    )
    p_ev.add_argument("--project", required=True)
    p_ev.add_argument(
        "--weights", required=True, help="Path to trained .pt or .pth checkpoint."
    )
    p_ev.add_argument("--model", choices=SIM_TRAIN_MODELS, default="yolo")
    p_ev.add_argument("--train-backend", choices=("colab", "local"), default="colab")
    p_ev.add_argument(
        "--colab-backend", choices=("auto", "cli", "api", "notebook"), default="auto"
    )
    p_ev.add_argument("--gpu", "--accelerator", dest="accelerator", default="T4")
    p_ev.add_argument("--session", default=None)
    p_ev.add_argument("--keep-runtime", action="store_true")
    p_ev.add_argument("--conf", type=float, default=0.25)
    p_ev.add_argument("--eval-max-frames", type=int, default=24)
    p_ev.add_argument("--gt-labelme-dir", default=None)

    # report
    p_rep = sub.add_parser(
        "report",
        help="Write Markdown, JSON, and HTML reports with visual contact sheets.",
    )
    p_rep.add_argument("--project", required=True)
    p_rep.add_argument("--output", default=None)

    # status
    p_st = sub.add_parser(
        "status",
        help="Inspect project state, environment profile, iterations, and best checkpoint.",
    )
    p_st.add_argument("--project", required=True)

    return parser


def _apply_generate_overrides(
    cfg: SimDatasetConfig, args: argparse.Namespace
) -> SimDatasetConfig:
    if getattr(args, "species", None):
        cfg.species = str(args.species)
    if getattr(args, "task", None):
        cfg.task = str(args.task)
    if getattr(args, "export_level", None):
        cfg.export_level = str(args.export_level)
    if getattr(args, "pose_schema", None):
        cfg.pose_schema = str(args.pose_schema)
    if getattr(args, "arena", None):
        cfg.arena = str(args.arena)
    if getattr(args, "camera", None):
        cfg.camera_view = str(args.camera)
    if getattr(args, "lighting", None):
        cfg.lighting = str(args.lighting)
    if getattr(args, "coat_pair", None):
        cfg.coat_pair = str(args.coat_pair)
    if getattr(args, "mouse_subjects", None) is not None:
        cfg.mouse_subject_count = max(1, min(6, int(args.mouse_subjects)))
    if getattr(args, "body_scale", None) is not None:
        cfg.mouse_body_scale = max(0.75, min(1.35, float(args.body_scale)))
    if getattr(args, "rat_coat", None):
        cfg.rat_coat = str(args.rat_coat)
    if getattr(args, "rat_interface", None):
        cfg.rat_interface = str(args.rat_interface)
    if getattr(args, "rat_ablation", None):
        cfg.rat_ablation = str(args.rat_ablation)
    if getattr(args, "rat_terrain_bump_cm", None) is not None:
        cfg.rat_terrain_bump_cm = float(args.rat_terrain_bump_cm)
    if getattr(args, "occluder", None):
        cfg.occluder = str(args.occluder)
    if getattr(args, "headstage", None):
        cfg.headstage = str(args.headstage)
    if getattr(args, "scenarios", None):
        cfg.scenarios = list(args.scenarios)
    if getattr(args, "frames_per_scenario", None) is not None:
        n_frames = int(args.frames_per_scenario)
        if n_frames <= 0:
            raise ValueError(f"--frames-per-scenario must be positive, got {n_frames}")
        cfg.frames_per_scenario = n_frames
    if getattr(args, "width", None) is not None:
        width = int(args.width)
        if width < 64:
            raise ValueError(f"--width must be >= 64, got {width}")
        cfg.width = width
    if getattr(args, "height", None) is not None:
        height = int(args.height)
        if height < 64:
            raise ValueError(f"--height must be >= 64, got {height}")
        cfg.height = height
    if getattr(args, "seed", None) is not None:
        cfg.seed = int(args.seed)
    if getattr(args, "photometry_strength", None) is not None:
        cfg.photometry_strength = float(args.photometry_strength)
    if getattr(args, "domain_randomization", None) is not None:
        cfg.domain_randomization = float(args.domain_randomization)
    if getattr(args, "composite_bg", None):
        cfg.composite_on_real_background = True
    if getattr(args, "export_coco", None):
        cfg.export_coco = True
    if getattr(args, "real_labeled_dir", None):
        cfg.real_labeled_dir = str(args.real_labeled_dir)
    if getattr(args, "allow_fallback", False):
        cfg.allow_fallback = True
    return cfg


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    as_json = bool(args.json)
    log_cb = (lambda m: print(m, file=sys.stderr)) if as_json else print

    try:
        svc = Sim2RealWorkflowService(Path(args.project))

        if args.command in {"analyze", "sample"}:
            profile, sim_cfg = svc.analyze_videos(
                args.video,
                species_hint=args.species,
                task=args.task,
                export_level=args.export_level,
                pose_schema=args.pose_schema,
                frames_per_scenario=args.frames_per_scenario,
                max_samples_per_video=args.samples_per_video,
                sampling_strategy=args.sampling_strategy,
                save_sampled_frames=True,
                export_coco=args.export_coco,
                mouse_subject_count=args.mouse_subjects,
                mouse_body_scale=args.body_scale,
                log_callback=log_cb,
            )
            _print_json_or_text(
                {
                    "project_dir": str(svc.project_dir),
                    "profile": profile.to_dict(),
                    "sim_config": sim_cfg.to_dict(),
                },
                as_json=as_json,
            )
            return 0

        if args.command == "generate":
            state = svc.load_state()
            base_cfg = (
                SimDatasetConfig.from_dict(state.current_sim_config)
                if isinstance(state.current_sim_config, dict)
                else SimDatasetConfig()
            )
            cfg = _apply_generate_overrides(base_cfg, args)
            artifact = svc.generate_dataset(
                cfg,
                output_dir=args.output,
                log_callback=log_cb,
            )
            _print_json_or_text(artifact.to_dict(), as_json=as_json)
            return 0

        if args.command == "iterate":
            state = svc.load_state()
            cfg = (
                SimDatasetConfig.from_dict(state.current_sim_config)
                if isinstance(state.current_sim_config, dict)
                else SimDatasetConfig()
            )
            if args.allow_fallback:
                cfg.allow_fallback = True
            records = svc.run_loop(
                iterations=args.iterations,
                auto_apply_recommendations=not bool(args.no_auto_adjust),
                sim_config=cfg,
                train_backend=args.train_backend,
                colab_backend=args.colab_backend,
                accelerator=args.accelerator,
                high_mem=args.high_mem,
                session_name=args.session,
                keep_runtime=args.keep_runtime,
                annolid_install_spec=args.annolid_spec,
                model=args.model,
                weights=args.weights,
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=args.batch,
                conf=args.conf,
                eval_max_frames=args.eval_max_frames,
                ground_truth_labelme_dir=args.gt_labelme_dir,
                target_score=args.target_score,
                log_callback=log_cb,
            )
            final_state = svc.load_state()
            _print_json_or_text(
                {
                    "project_dir": str(svc.project_dir),
                    "completed_iterations": [r.to_dict() for r in records],
                    "best_iteration": final_state.best_iteration,
                    "best_score": final_state.best_score,
                    "best_weights_path": final_state.best_weights_path,
                    "report_paths": final_state.report_paths,
                },
                as_json=as_json,
            )
            return 0

        if args.command == "evaluate":
            ev = svc.evaluate_existing_weights(
                weights_path=args.weights,
                model=args.model,
                train_backend=args.train_backend,
                colab_backend=args.colab_backend,
                accelerator=args.accelerator,
                session_name=args.session,
                keep_runtime=args.keep_runtime,
                conf=args.conf,
                eval_max_frames=args.eval_max_frames,
                ground_truth_labelme_dir=args.gt_labelme_dir,
                log_callback=log_cb,
            )
            _print_json_or_text(ev.to_dict(), as_json=as_json)
            return 0

        if args.command == "report":
            paths = svc.write_report(output_dir=args.output)
            _print_json_or_text(paths, as_json=as_json)
            return 0

        if args.command == "status":
            state = svc.load_state()
            _print_json_or_text(state.to_dict(), as_json=as_json)
            return 0

        parser.error(f"Unknown sim2real command: {args.command}")
        return 2
    except ColabAuthRequiredError as exc:
        print(
            f"Google Colab authentication required: {exc}\n"
            "Sign in with your personal Google account via:\n"
            "  annolid-run colab auth login --method personal",
            file=sys.stderr,
        )
        return 3
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
