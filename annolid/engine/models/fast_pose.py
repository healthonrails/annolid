"""Import-light `annolid-run` model plugin for Annolid FastPose."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from annolid.engine.registry import ModelPluginBase, register_model
from annolid.utils.runs import allocate_run_dir, shared_runs_root


@register_model
class FastPosePlugin(ModelPluginBase):
    name = "fast_pose"
    description = (
        "Annolid FastPose: single-pass sub-pixel pose estimation (SimCC/DSNT + "
        "single-stage CenterPose) with fused PyTorch & ONNX Runtime inference."
    )
    required_capabilities = ("ml",)
    train_required_capabilities = ("training",)
    train_help_sections = (
        (
            "Required inputs",
            ("--data",),
        ),
        (
            "Outputs and run location",
            (
                "--output",
                "--runs-root",
                "--run-name",
            ),
        ),
        (
            "Model and features",
            (
                "--pose-schema",
                "--variant",
                "--backbone",
                "--pretrained",
                "--init-weights",
                "--init-mode",
                "--memory-replay",
                "--replay-threshold",
                "--balanced-groups",
                "--mode",
                "--input-size",
                "--preprocess-mode",
                "--anisotropic-scale-jitter",
                "--local-contrast-prob",
            ),
        ),
        (
            "Training controls",
            (
                "--epochs",
                "--batch",
                "--lr",
                "--device",
                "--seed",
            ),
        ),
        (
            "Export and reporting",
            (
                "--no-onnx",
                "--json",
            ),
        ),
    )
    predict_help_sections = (
        (
            "Required inputs",
            (
                "--weights",
                "--input",
            ),
        ),
        (
            "Outputs and run location",
            ("--out",),
        ),
        (
            "Model and runtime",
            (
                "--backend",
                "--device",
                "--batch",
            ),
        ),
        (
            "Inference controls",
            (
                "--score-threshold",
                "--center-threshold",
                "--flip-tta",
                "--spatial-pyramid",
                "--temporal-smooth",
                "--appearance-reid",
                "--max-animals",
                "--max-frames",
            ),
        ),
        (
            "Saving and reporting",
            ("--json",),
        ),
    )
    train_examples = (
        "annolid-run train fast_pose --data ./dataset --output ./run_fastpose --backbone resnet18 --pretrained --epochs 35",
    )
    predict_examples = (
        "annolid-run predict fast_pose --weights ./run_fastpose/best.pt --input ./video.mp4 --out ./preds --temporal-smooth",
    )

    def add_train_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--data",
            required=True,
            help="Pose dataset path (LabelMe dir, SLEAP .slp/.h5, DLC CSV/H5, or COCO JSON).",
        )
        parser.add_argument(
            "--pose-schema",
            default=None,
            help="Optional PoseSchema JSON/YAML (auto-discovered by default).",
        )
        parser.add_argument(
            "--output",
            "-o",
            default=None,
            help="Output directory for checkpoints, pose_schema.json, and ONNX export.",
        )
        parser.add_argument(
            "--runs-root", default=None, help="Shared runs root directory."
        )
        parser.add_argument(
            "--run-name", default=None, help="Optional run folder name."
        )
        parser.add_argument(
            "--variant",
            choices=("nano", "small", "base"),
            default="small",
            help="Backbone size preset (default: small).",
        )
        parser.add_argument(
            "--backbone",
            choices=(
                "repres",
                "resnet18",
                "shufflenet_v2",
                "mobilenet_v3_small",
                "hrnet_w18_small_v2",
                "hrnet_w32",
            ),
            default="repres",
            help=(
                "Encoder backbone: 'repres', 'resnet18', 'shufflenet_v2' (CPU-fast), "
                "'mobilenet_v3_small', 'hrnet_w18_small_v2', or 'hrnet_w32' (default: repres)."
            ),
        )
        parser.add_argument(
            "--pretrained",
            action="store_true",
            help="Initialize supported backbones (e.g. resnet18) from ImageNet weights.",
        )
        parser.add_argument(
            "--init-weights",
            default=None,
            help="Optional pretrained FastPose (.pt) checkpoint for task-aware fine-tuning or transfer learning.",
        )
        parser.add_argument(
            "--init-mode",
            choices=("finetune", "transfer"),
            default="finetune",
            help="Weight init mode with --init-weights: 'finetune' (encoder+FPN+head) or 'transfer' (encoder+FPN only).",
        )
        parser.add_argument(
            "--memory-replay",
            action="store_true",
            help="Enable SuperAnimal-style frozen zero-shot memory replay on undefined superset keypoints.",
        )
        parser.add_argument(
            "--replay-threshold",
            type=float,
            default=0.65,
            help="Confidence threshold for memory-replay pseudo-labels (default: 0.65).",
        )
        parser.add_argument(
            "--balanced-groups",
            action="store_true",
            help="Balance sampling across heterogeneous source_group sub-datasets during panoptic training.",
        )
        parser.add_argument(
            "--mode",
            choices=("auto", "single", "multi"),
            default="auto",
            help="Single-animal or multi-animal mode (default: auto-detected from data).",
        )
        parser.add_argument(
            "--input-size",
            type=str,
            default="256",
            help="Input resolution divisible by 16: integer (e.g. '256') or 'HxW' (e.g. '192x320').",
        )
        parser.add_argument(
            "--preprocess-mode",
            choices=("standard", "clahe", "clahe_blend"),
            default="standard",
            help=(
                "Contrast-adaptive RGB preprocessing persisted in model config/ONNX metadata: "
                "'standard' (default), 'clahe', or 'clahe_blend'."
            ),
        )
        parser.add_argument(
            "--anisotropic-scale-jitter",
            type=float,
            default=0.0,
            help=(
                "Opt-in chirality-preserving anisotropic x/y scale jitter fraction for curled/hunched "
                "postures (e.g. 0.18; default: 0.0)."
            ),
        )
        parser.add_argument(
            "--local-contrast-prob",
            type=float,
            default=0.0,
            help=(
                "Opt-in probability of coat-contrast augmentation during training (e.g. 0.35; default: 0.0)."
            ),
        )
        parser.add_argument(
            "--epochs", type=int, default=40, help="Training epochs (default: 40)."
        )
        parser.add_argument(
            "--batch", type=int, default=16, help="Batch size (default: 16)."
        )
        parser.add_argument(
            "--lr", type=float, default=2.5e-3, help="Peak learning rate."
        )
        parser.add_argument(
            "--device", default="auto", help="Device: auto, cpu, cuda, mps."
        )
        parser.add_argument(
            "--seed", type=int, default=42, help="Deterministic random seed."
        )
        parser.add_argument(
            "--no-onnx",
            action="store_true",
            help="Skip automatic fused ONNX export after training.",
        )
        parser.add_argument("--json", action="store_true", help="Emit JSON summary.")

    def add_predict_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--weights",
            required=True,
            help="Path to FastPose checkpoint (.pt) or standalone ONNX model (.onnx).",
        )
        parser.add_argument(
            "--input",
            required=True,
            help="Input image file, folder of images, or video file.",
        )
        parser.add_argument(
            "--out",
            "-o",
            required=True,
            help="Output directory for LabelMe JSON predictions and pose_schema.json.",
        )
        parser.add_argument(
            "--backend",
            choices=("auto", "torch", "onnx"),
            default="auto",
            help="Inference runtime backend (default: auto).",
        )
        parser.add_argument(
            "--device", default="auto", help="Device: auto, cpu, cuda, mps."
        )
        parser.add_argument(
            "--batch", type=int, default=8, help="Batch size (default: 8)."
        )
        parser.add_argument(
            "--score-threshold",
            type=float,
            default=0.25,
            help="Single-animal keypoint confidence threshold (default: 0.25).",
        )
        parser.add_argument(
            "--center-threshold",
            type=float,
            default=0.35,
            help="Multi-animal center detection threshold (default: 0.35).",
        )
        parser.add_argument(
            "--flip-tta",
            action="store_true",
            help="Enable symmetry-safe horizontal-flip Test-Time Augmentation.",
        )
        parser.add_argument(
            "--spatial-pyramid",
            type=str,
            default=None,
            help="Comma-separated test-time spatial-pyramid scales (e.g. '0.75,1.0,1.25').",
        )
        parser.add_argument(
            "--temporal-smooth",
            action="store_true",
            help="Enable Hungarian track linking + One-Euro temporal smoothing on video inference.",
        )
        parser.add_argument(
            "--appearance-reid",
            action="store_true",
            help=(
                "Enable mask-free pose-corridor appearance Re-ID + Fisher SNR gating on video "
                "inference (eliminates motion-only fragmentation on distinct coats without Cutie masks)."
            ),
        )
        parser.add_argument(
            "--max-animals",
            type=int,
            default=None,
            help="Optional expected maximum animal count for Re-ID track slot reuse on video inference.",
        )
        parser.add_argument(
            "--max-frames",
            type=int,
            default=None,
            help="Optional max video frames to process.",
        )
        parser.add_argument("--json", action="store_true", help="Emit JSON summary.")

    def train(self, args: argparse.Namespace) -> int:
        from annolid.pose.dataset import PoseAugmentConfig
        from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose

        if args.output:
            out_dir = Path(args.output).expanduser().resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
        else:
            runs_root = (
                Path(args.runs_root).expanduser().resolve()
                if args.runs_root
                else shared_runs_root()
            )
            backbone = str(getattr(args, "backbone", "repres") or "repres")
            out_dir = allocate_run_dir(
                task="fast_pose",
                model=f"{backbone}_{args.variant}",
                runs_root=runs_root,
                run_name=args.run_name,
            )

        raw_sz = str(args.input_size or "256").strip().lower()
        if "x" in raw_sz:
            sh, sw = raw_sz.split("x", 1)
            in_hw = (
                max(64, (int(sh) // 16) * 16),
                max(64, (int(sw) // 16) * 16),
            )
        else:
            sz = max(64, (int(raw_sz) // 16) * 16)
            in_hw = (sz, sz)
        aniso = float(getattr(args, "anisotropic_scale_jitter", 0.0) or 0.0)
        lc_prob = float(getattr(args, "local_contrast_prob", 0.0) or 0.0)
        aug_cfg = PoseAugmentConfig(
            anisotropic_scale_jitter=aniso,
            local_contrast_prob=lc_prob,
        )
        cfg = FastPoseTrainConfig(
            variant=str(args.variant),
            backbone=str(getattr(args, "backbone", "repres")),
            pretrained=bool(getattr(args, "pretrained", False)),
            mode=str(args.mode),
            input_size=in_hw,
            epochs=int(args.epochs),
            batch_size=int(args.batch),
            lr=float(args.lr),
            device=str(args.device or "auto"),
            seed=int(args.seed),
            augment=aug_cfg,
            export_onnx=not bool(args.no_onnx),
            init_weights=getattr(args, "init_weights", None),
            init_mode=str(getattr(args, "init_mode", "finetune") or "finetune"),
            memory_replay=bool(getattr(args, "memory_replay", False)),
            replay_threshold=float(getattr(args, "replay_threshold", 0.65)),
            balanced_group_sampling=bool(getattr(args, "balanced_groups", False)),
            preprocess_mode=str(
                getattr(args, "preprocess_mode", "standard") or "standard"
            ),
        )

        data_path = Path(str(args.data)).expanduser().resolve()
        video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
        if data_path.is_file() and data_path.suffix.lower() in video_exts:
            from annolid.pose.dataset import (
                load_video_pose_samples,
                split_pose_samples_temporal,
            )

            all_samples, schema, _gt = load_video_pose_samples(
                data_path,
                pose_schema=args.pose_schema,
            )
            if not all_samples:
                raise ValueError(f"No valid pose samples found in video: {data_path}")
            tr_samples, va_samples = split_pose_samples_temporal(
                all_samples, val_fraction=float(cfg.val_fraction)
            )
            res = train_fastpose(
                None,
                out_dir,
                config=cfg,
                pose_schema=schema,
                train_samples=tr_samples,
                val_samples=va_samples,
            )
        else:
            resolved_data: Path = data_path
            if data_path.is_dir():
                coco_train = data_path / "train" / "annotations.json"
                if (
                    coco_train.is_file()
                    and not any(data_path.glob("*.json"))
                    and not any(data_path.glob("*_annotations.ndjson"))
                ):
                    resolved_data = coco_train
            elif data_path.is_file() and data_path.suffix.lower() in {".yaml", ".yml"}:
                try:
                    import yaml

                    spec = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
                    if isinstance(spec, dict) and spec.get("train"):
                        train_entry = spec["train"]
                        if isinstance(train_entry, list) and train_entry:
                            train_entry = train_entry[0]
                        cand = Path(str(train_entry)).expanduser()
                        if not cand.is_absolute():
                            cand = (data_path.parent / cand).resolve()
                        if cand.exists():
                            resolved_data = cand
                except Exception:
                    resolved_data = data_path

            res = train_fastpose(
                resolved_data,
                out_dir,
                config=cfg,
                pose_schema=args.pose_schema,
            )
        if bool(getattr(args, "json", False)):
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(
                f"FastPose-{res.config.variant} ({res.config.mode}) trained in "
                f"{res.train_seconds:.1f}s ({res.num_parameters / 1e6:.2f}M params, "
                f"best_epoch={res.best_epoch}, val_loss={res.best_val_loss:.4f}) -> {res.best_checkpoint}"
            )
            if res.onnx_path is not None:
                print(f"Fused ONNX exported -> {res.onnx_path}")
        return 0

    def predict(self, args: argparse.Namespace) -> int:
        from annolid.pose.predictor import FastPosePredictor

        raw_pyr = getattr(args, "spatial_pyramid", None)
        pyr_scales = (
            tuple(float(x.strip()) for x in str(raw_pyr).split(",") if x.strip())
            if raw_pyr
            else None
        )
        predictor = FastPosePredictor(
            args.weights,
            backend=str(args.backend or "auto"),
            device=str(args.device or "auto"),
            flip_tta=bool(getattr(args, "flip_tta", False)),
            score_threshold=float(args.score_threshold),
            center_threshold=float(args.center_threshold),
            spatial_pyramid_scales=pyr_scales,
        )
        in_path = Path(args.input).expanduser().resolve()
        out_dir = Path(args.out).expanduser().resolve()
        video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
        if in_path.is_dir():
            summary = predictor.predict_directory(
                in_path, out_dir, batch_size=int(args.batch)
            )
        elif in_path.is_file() and in_path.suffix.lower() in video_exts:
            summary = predictor.predict_video(
                in_path,
                out_dir,
                batch_size=int(args.batch),
                max_frames=args.max_frames,
                temporal_smooth=bool(getattr(args, "temporal_smooth", False)),
                appearance_reid=bool(getattr(args, "appearance_reid", False)),
                max_animals=getattr(args, "max_animals", None),
            )
        elif in_path.is_file():
            out_dir.mkdir(parents=True, exist_ok=True)
            predictor.schema.save(out_dir / "pose_schema.json")
            import cv2

            bgr = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Unable to read image: {in_path}")
            insts = predictor.predict_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            predictor._write_labelme_frame(
                out_dir / f"{in_path.stem}.json",
                image_name=in_path.name,
                width=int(bgr.shape[1]),
                height=int(bgr.shape[0]),
                instances=insts,
            )
            summary = {
                "input": str(in_path),
                "output_dir": str(out_dir),
                "instances_detected": len(insts),
                "backend": predictor.backend,
            }
        else:
            raise FileNotFoundError(f"Input path not found: {in_path}")

        if bool(getattr(args, "json", False)):
            print(json.dumps(summary, indent=2))
        else:
            fps = summary.get("fps")
            fps_str = f" ({fps:.1f} FPS)" if isinstance(fps, (int, float)) else ""
            print(
                f"FastPose ({summary.get('backend')}) inference complete{fps_str} -> {out_dir}"
            )
        return 0
