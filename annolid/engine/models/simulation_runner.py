from __future__ import annotations

import argparse
import math

from annolid.engine.registry import ModelPluginBase, register_model


def _validate_finite_float(name: str, value: float) -> float:
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return out


def _add_simulation_predict_args(
    parser: argparse.ArgumentParser,
    *,
    include_backend: bool = True,
    include_rat_ncap_args: bool = True,
) -> None:
    if include_backend:
        parser.add_argument(
            "--backend",
            choices=("identity", "flybody", "rat_ncap", "mouse_mujoco"),
            required=True,
            help="Simulation backend to run.",
        )
    parser.add_argument(
        "--input",
        default=None,
        help="Input LabelMe JSON or Annolid NDJSON containing point keypoints.",
    )
    parser.add_argument(
        "--mapping",
        default=None,
        help="JSON/YAML mapping from Annolid keypoints to simulator sites.",
    )
    parser.add_argument(
        "--out-ndjson",
        default=None,
        help="Output NDJSON path for simulation-enriched Annolid records.",
    )
    parser.add_argument(
        "--pose-schema",
        default=None,
        help="Optional pose schema file for instance-prefixed keypoints.",
    )
    parser.add_argument(
        "--depth-ndjson",
        default=None,
        help="Optional Annolid depth sidecar NDJSON used to lift 2D keypoints into 3D.",
    )
    parser.add_argument(
        "--depth-sample-mode",
        choices=("nearest", "bilinear", "median_patch"),
        default="nearest",
        help="Depth sampling mode when lifting 2D keypoints from --depth-ndjson.",
    )
    parser.add_argument(
        "--video-name",
        default=None,
        help="Optional video name override when the input file is LabelMe JSON.",
    )
    parser.add_argument(
        "--write-mapping-template",
        default=None,
        help="Write a backend-specific mapping template to this JSON/YAML path and exit.",
    )
    parser.add_argument(
        "--template-keypoints",
        default="",
        help="Comma-separated keypoints used when generating a mapping template without reading pose input.",
    )
    parser.add_argument(
        "--default-z",
        type=float,
        default=0.0,
        help="Default Z value when lifting 2D keypoints into 3D backend targets.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate mapping and emit target sites without invoking the backend runtime.",
    )
    parser.add_argument(
        "--env-factory",
        default=None,
        help="Optional dotted callable override for FlyBody environment creation.",
    )
    parser.add_argument(
        "--ik-function",
        default=None,
        help="Optional dotted callable override for FlyBody IK solving.",
    )
    parser.add_argument(
        "--ik-max-steps",
        type=int,
        default=2000,
        help="Backend IK iteration cap when the adapter supports it.",
    )
    parser.add_argument(
        "--smooth-mode",
        choices=("none", "ema", "one_euro", "kalman"),
        default="none",
        help="Temporal smoothing mode for per-keypoint trajectories before lifting/fitting.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Frame rate used by temporal smoothing filters.",
    )
    parser.add_argument(
        "--max-gap-frames",
        type=int,
        default=0,
        help="Linearly fill missing keypoints across gaps up to this many frames.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.0,
        help="Minimum score used by temporal smoothing gates.",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.7,
        help="EMA alpha when --smooth-mode ema.",
    )
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=0,
        help="Optional closed-loop connectome rollout step count (>0 enables behavioral rollout).",
    )
    parser.add_argument(
        "--behavior",
        default="walk_imitation",
        help="Behavioral task when running --rollout-steps (e.g. walk_imitation, grooming, flight_imitation).",
    )
    parser.add_argument(
        "--dynamics",
        choices=("spiking", "rate"),
        default="spiking",
        help="Neural dynamics mode for FlyBrainController ('spiking' LIF or 'rate').",
    )
    parser.add_argument(
        "--connectome-path",
        default=None,
        help="Optional custom MaleCNS/FlyWire connectome file (.json, .csv, .tsv, .parquet, .feather, or .npz).",
    )
    if include_rat_ncap_args:
        parser.add_argument(
            "--interface",
            choices=("flexor_extensor", "position_stiffness", "position", "torque"),
            default="flexor_extensor",
            help="Neuromechanical interface for rat_ncap backend.",
        )
        parser.add_argument(
            "--coat",
            choices=("black_hooded", "cinnamon", "gray"),
            default="black_hooded",
            help="Long-Evans rat coat pattern for rat_ncap backend.",
        )
        parser.add_argument(
            "--target-speed",
            type=float,
            default=None,
            help="Target locomotion speed (m/s, 0.0-1.0) for rat_ncap rollouts.",
        )
        parser.add_argument(
            "--ablation",
            choices=("none", "v0v_v0d", "v0d", "v0v", "v3f_v3a", "v3f", "v3a"),
            default="none",
            help="In-silico spinal interneuron ablation preset for rat_ncap.",
        )
        parser.add_argument(
            "--ablation-scale",
            type=float,
            default=0.0,
            help="Activity scaling factor k in [0, 1] for the ablated rat_ncap population.",
        )
        parser.add_argument(
            "--rg-noise-std",
            type=float,
            default=0.0,
            help="Multiplicative RG synaptic weight noise standard deviation (sigma) for rat_ncap.",
        )
        parser.add_argument(
            "--terrain-bump-cm",
            type=float,
            default=0.0,
            help="Bumpy terrain amplitude in centimeters (0-4 cm) for rat_ncap.",
        )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Deterministic RNG seed for connectome or spinal rollout.",
    )


@register_model
class SimulationRunnerPlugin(ModelPluginBase):
    name = "simulation_runner"
    description = "Run backend-neutral simulation fitting against Annolid LabelMe/NDJSON pose data."
    predict_examples = (
        "annolid-run predict simulation_runner --help-model",
        "annolid-run predict simulation_runner --backend identity --input pose.json --mapping sim.json --out-ndjson sim.ndjson",
        "annolid-run predict simulation_runner --backend flybody --input pose.ndjson --mapping flybody.yaml --out-ndjson flybody.ndjson --dry-run",
        "annolid-run predict simulation_runner --backend rat_ncap --rollout-steps 180 --behavior trot --interface flexor_extensor --out-ndjson rat_trot.ndjson",
    )
    predict_help_sections = (
        (
            "Required inputs",
            (
                "--backend",
                "--input",
                "--mapping",
                "--out-ndjson",
                "--write-mapping-template",
            ),
        ),
        (
            "Schema and labeling",
            (
                "--pose-schema",
                "--depth-ndjson",
                "--depth-sample-mode",
                "--video-name",
                "--template-keypoints",
            ),
        ),
        (
            "Backend controls",
            (
                "--default-z",
                "--dry-run",
                "--env-factory",
                "--ik-function",
                "--ik-max-steps",
                "--rollout-steps",
                "--behavior",
                "--dynamics",
                "--connectome-path",
                "--interface",
                "--coat",
                "--target-speed",
                "--ablation",
                "--ablation-scale",
                "--rg-noise-std",
                "--terrain-bump-cm",
                "--seed",
                "--smooth-mode",
                "--fps",
                "--max-gap-frames",
                "--min-score",
                "--ema-alpha",
            ),
        ),
    )

    def add_predict_args(self, parser: argparse.ArgumentParser) -> None:
        _add_simulation_predict_args(
            parser, include_backend=True, include_rat_ncap_args=True
        )

    def predict(self, args: argparse.Namespace) -> int:
        from annolid.simulation import (
            SimulationRunRequest,
            build_default_output_path,
            generate_flybody_mapping_template,
            generate_mouse_mujoco_mapping_template,
            generate_rat_ncap_mapping_template,
            read_pose_frames,
            run_simulation_workflow,
            save_simulation_mapping_template,
        )

        pose_frames = []
        if args.input:
            pose_frames = read_pose_frames(
                args.input,
                pose_schema=args.pose_schema,
                video_name=args.video_name,
            )
        if args.write_mapping_template:
            if args.backend not in {"flybody", "rat_ncap", "mouse_mujoco"}:
                raise RuntimeError(
                    "Mapping template generation is implemented for flybody, rat_ncap, and mouse_mujoco backends."
                )
            keypoints = []
            if args.pose_schema:
                from annolid.annotation.pose_schema import PoseSchema

                keypoints = list(PoseSchema.load(args.pose_schema).keypoints)
            if not keypoints and args.template_keypoints:
                keypoints = [
                    str(part).strip()
                    for part in str(args.template_keypoints).split(",")
                    if str(part).strip()
                ]
            if not keypoints and pose_frames:
                seen = set()
                for frame in pose_frames:
                    for label in frame.points:
                        if label not in seen:
                            seen.add(label)
                            keypoints.append(label)
            if not keypoints:
                raise RuntimeError(
                    "Cannot generate a mapping template without keypoints. "
                    "Provide --pose-schema, --template-keypoints, or --input."
                )
            if args.backend == "rat_ncap":
                template = generate_rat_ncap_mapping_template(keypoints=keypoints)
            elif args.backend == "mouse_mujoco":
                template = generate_mouse_mujoco_mapping_template(keypoints=keypoints)
            else:
                template = generate_flybody_mapping_template(keypoints=keypoints)
            save_simulation_mapping_template(template, args.write_mapping_template)
            return 0

        rollout_steps = int(getattr(args, "rollout_steps", 0) or 0)
        if rollout_steps < 0:
            raise ValueError(f"--rollout-steps must be >= 0, got {rollout_steps}.")
        fps = _validate_finite_float("--fps", float(args.fps))
        if fps <= 0.0:
            raise ValueError(f"--fps must be positive, got {fps}.")
        ik_max_steps = int(args.ik_max_steps)
        if ik_max_steps <= 0:
            raise ValueError(f"--ik-max-steps must be > 0, got {ik_max_steps}.")
        max_gap_frames = int(args.max_gap_frames)
        if max_gap_frames < 0:
            raise ValueError(f"--max-gap-frames must be >= 0, got {max_gap_frames}.")
        default_z = _validate_finite_float("--default-z", float(args.default_z))
        min_score = _validate_finite_float("--min-score", float(args.min_score))
        ema_alpha = _validate_finite_float("--ema-alpha", float(args.ema_alpha))
        if not (0.0 <= ema_alpha <= 1.0):
            raise ValueError(f"--ema-alpha must be in [0, 1], got {ema_alpha}.")
        ablation_scale = _validate_finite_float(
            "--ablation-scale", float(getattr(args, "ablation_scale", 0.0) or 0.0)
        )
        if not (0.0 <= ablation_scale <= 1.0):
            raise ValueError(
                f"--ablation-scale must be in [0, 1], got {ablation_scale}."
            )
        rg_noise_std = _validate_finite_float(
            "--rg-noise-std", float(getattr(args, "rg_noise_std", 0.0) or 0.0)
        )
        if rg_noise_std < 0.0:
            raise ValueError(f"--rg-noise-std must be >= 0, got {rg_noise_std}.")
        terrain_bump_cm = _validate_finite_float(
            "--terrain-bump-cm", float(getattr(args, "terrain_bump_cm", 0.0) or 0.0)
        )
        if not (0.0 <= terrain_bump_cm <= 10.0):
            raise ValueError(
                f"--terrain-bump-cm must be in [0, 10], got {terrain_bump_cm}."
            )
        raw_target_speed = getattr(args, "target_speed", None)
        target_speed = None
        if raw_target_speed is not None:
            target_speed = _validate_finite_float(
                "--target-speed", float(raw_target_speed)
            )
            if target_speed < 0.0:
                raise ValueError(f"--target-speed must be >= 0, got {target_speed}.")

        if rollout_steps > 0:
            if not args.out_ndjson:
                raise RuntimeError(
                    "--out-ndjson is required when running --rollout-steps."
                )
        elif not args.mapping or not args.input:
            raise RuntimeError(
                "--input and --mapping are required unless running --rollout-steps or generating a mapping template."
            )

        request = SimulationRunRequest(
            backend=str(args.backend),
            input_path=str(args.input or ""),
            mapping_path=str(args.mapping or ""),
            out_ndjson=str(
                args.out_ndjson
                or build_default_output_path(args.input, backend=str(args.backend))
            ),
            pose_schema=args.pose_schema,
            depth_ndjson=args.depth_ndjson,
            depth_sample_mode=str(
                getattr(args, "depth_sample_mode", "nearest") or "nearest"
            ),
            video_name=args.video_name,
            default_z=default_z,
            dry_run=bool(args.dry_run),
            env_factory=args.env_factory,
            ik_function=args.ik_function,
            ik_max_steps=ik_max_steps,
            smooth_mode=str(args.smooth_mode),
            fps=fps,
            max_gap_frames=max_gap_frames,
            min_score=min_score,
            ema_alpha=ema_alpha,
            rollout_steps=rollout_steps,
            behavior=str(
                getattr(args, "behavior", "walk_imitation") or "walk_imitation"
            ),
            dynamics=str(getattr(args, "dynamics", "spiking") or "spiking"),
            connectome_path=getattr(args, "connectome_path", None),
            seed=int(getattr(args, "seed", 7)),
            interface=str(
                getattr(args, "interface", "flexor_extensor") or "flexor_extensor"
            ),
            coat=str(getattr(args, "coat", "black_hooded") or "black_hooded"),
            target_speed=target_speed,
            ablation=str(getattr(args, "ablation", "none") or "none"),
            ablation_scale=ablation_scale,
            rg_noise_std=rg_noise_std,
            terrain_bump_cm=terrain_bump_cm,
        )
        run_simulation_workflow(request)
        return 0
