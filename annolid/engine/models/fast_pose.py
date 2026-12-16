"""Import-light `annolid-run` model plugin for Annolid FastPose."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Tuple

from annolid.engine.registry import ModelPluginBase, register_model
from annolid.utils.runs import allocate_run_dir, shared_runs_root


@register_model
class FastPosePlugin(ModelPluginBase):
    name = "fast_pose"
    description = (
        "Annolid FastPose v4: single-pass sub-pixel pose estimation (DARK + SimCC/CenterPose, "
        "TrueRepConv3x3, adaptive EMA, Flip-TTA KD) with fused PyTorch & P-core CPU INT8 ONNX."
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
                "--preset",
                "--pose-schema",
                "--variant",
                "--backbone",
                "--pretrained",
                "--no-pretrained",
                "--mode",
                "--input-size",
                "--kp-stride",
                "--no-sppf",
                "--fuse-hrnet-s32",
                "--head-act",
                "--repvgg-heads",
                "--compact-heads",
                "--subpixel-mode",
                "--predict-scale",
                "--kp-offset-max",
            ),
        ),
        (
            "Transfer, replay and distillation",
            (
                "--init-weights",
                "--init-mode",
                "--memory-replay",
                "--replay-threshold",
                "--balanced-groups",
                "--teacher-weights",
                "--distill-weight",
                "--distill-cwd-weight",
                "--no-distill-flip-tta",
            ),
        ),
        (
            "Preprocessing, augmentation and loss",
            (
                "--preprocess-mode",
                "--anisotropic-scale-jitter",
                "--local-contrast-prob",
                "--polarity-invert-prob",
                "--bg-washout-prob",
                "--unbiased-gaussian",
                "--center-mode",
                "--scale-normalized-loss",
                "--oks-weight",
                "--scale-weight",
                "--single-v4-loss",
            ),
        ),
        (
            "Training controls",
            (
                "--epochs",
                "--batch",
                "--lr",
                "--no-adaptive-ema",
                "--no-val-best",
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
                "--ort-provider",
                "--ort-threads",
                "--batch",
            ),
        ),
        (
            "Inference controls",
            (
                "--score-threshold",
                "--center-threshold",
                "--pose-rescore-alpha",
                "--flip-tta",
                "--spatial-pyramid",
                "--temporal-smooth",
                "--confidence-weighted",
                "--viterbi-heading",
                "--appearance-reid",
                "--max-animals",
                "--max-frames",
            ),
        ),
        (
            "Saving and reporting",
            (
                "--no-ndjson",
                "--no-tracking-csv",
                "--json",
            ),
        ),
    )
    train_examples = (
        "annolid-run train fast_pose --data ./dataset --output ./run_fastpose --preset multi_v4_hrnet --device auto",
        "annolid-run train fast_pose --data ./oft_dataset --output ./run_oft_v4 --preset single_v4_accuracy --device auto",
    )
    predict_examples = (
        "annolid-run predict fast_pose --weights ./run_fastpose/best_int8.onnx --input ./video.mp4 --out ./preds --backend onnx --temporal-smooth --appearance-reid --max-animals 2",
    )

    def add_train_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--data",
            required=True,
            help="Pose dataset path (LabelMe dir, SLEAP .slp/.h5, DLC CSV/H5, or COCO JSON).",
        )
        parser.add_argument(
            "--preset",
            choices=(
                "single_cpu_fast",
                "single_v4_accuracy",
                "multi_v4_hrnet",
                "multi_peak_accuracy",
                "insect_compact",
                "offline_scratch",
            ),
            default=None,
            help=(
                "Optional FastPose v4 Deployment Regime preset (explicit CLI flags override preset values)."
            ),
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
            default=None,
            help="Backbone size preset (default: small, or preset value).",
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
            default=None,
            help=(
                "Encoder backbone: 'repres', 'resnet18', 'shufflenet_v2' (CPU-fast), "
                "'mobilenet_v3_small', 'hrnet_w18_small_v2', or 'hrnet_w32' (default: repres, or preset value)."
            ),
        )
        parser.add_argument(
            "--pretrained",
            action="store_true",
            help="Initialize supported backbones (e.g. resnet18, hrnet_w18_small_v2) from ImageNet weights.",
        )
        parser.add_argument(
            "--no-pretrained",
            action="store_true",
            help="Explicitly disable ImageNet pretraining even when --preset enables it.",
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
            default=None,
            help="Single-animal or multi-animal mode (default: auto-detected from data).",
        )
        parser.add_argument(
            "--input-size",
            type=str,
            default=None,
            help="Input resolution divisible by 16: 'auto', integer (e.g. '256'), or 'HxW' (e.g. '192x320').",
        )
        parser.add_argument(
            "--kp-stride",
            type=int,
            choices=(2, 4),
            default=None,
            help="Keypoint heatmap stride: 2 (single-animal default) or 4 (v3/v4 multi-animal).",
        )
        parser.add_argument(
            "--no-sppf",
            action="store_true",
            help="Disable stride-16 SPPF block (recommended for v3/v4 HRNet and compact edge heads).",
        )
        parser.add_argument(
            "--fuse-hrnet-s32",
            action="store_true",
            help="Fuse HRNet-W18s stage-4 stride-32 branch into s16 (+3.4 pp OKS@0.10 on MARS).",
        )
        parser.add_argument(
            "--head-act",
            choices=("silu", "relu"),
            default=None,
            help="Head activation function: 'silu' (default) or 'relu' (v4 compact single-animal INT8).",
        )
        parser.add_argument(
            "--repvgg-heads",
            action="store_true",
            help="Enable v4 TrueRepConv3x3 (3x3+1x1+IdBN) head blocks fused into single 3x3 Conv at export.",
        )
        parser.add_argument(
            "--compact-heads",
            action="store_true",
            help="Enable leaner v4 compact edge heads (eliminates global DSNT overhead in single-animal mode).",
        )
        parser.add_argument(
            "--single-v4-loss",
            action="store_true",
            help="Enable conflict-free v4 single-animal supervision (heatmap + SimCC + chirality).",
        )
        parser.add_argument(
            "--subpixel-mode",
            choices=("centroid", "dark"),
            default=None,
            help="Sub-pixel decoding convention persisted in checkpoint: 'centroid' (v2) or 'dark' (v3/v4).",
        )
        parser.add_argument(
            "--unbiased-gaussian",
            action="store_true",
            help="Use unbiased continuous-coordinate DARK Gaussian heatmap targets.",
        )
        parser.add_argument(
            "--predict-scale",
            action="store_true",
            help="Enable v3 2-channel instance scale prediction head for scale-adaptive snapping.",
        )
        parser.add_argument(
            "--kp-offset-max",
            type=float,
            default=None,
            help="Maximum local keypoint offset radius in stride units (0.75 legacy, 1.55 v3/v4).",
        )
        parser.add_argument(
            "--center-mode",
            choices=("bbox", "anatomical_centroid"),
            default=None,
            help="Multi-animal center target definition: 'bbox' or 'anatomical_centroid' (v3/v4).",
        )
        parser.add_argument(
            "--scale-normalized-loss",
            action="store_true",
            help="Enable v3 scale-normalized multi-animal center/offset regression loss.",
        )
        parser.add_argument(
            "--oks-weight",
            type=float,
            default=None,
            help="Weight for v3 soft-OKS pose regression loss (e.g. 1.0).",
        )
        parser.add_argument(
            "--scale-weight",
            type=float,
            default=None,
            help="Weight for v3 instance scale regression loss (e.g. 0.25).",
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
            "--polarity-invert-prob",
            type=float,
            default=None,
            help=(
                "Training-time figure-ground polarity inversion probability for white-coat rescue "
                "(0 inference cost; e.g. 0.15 multi, 0.25 single)."
            ),
        )
        parser.add_argument(
            "--bg-washout-prob",
            type=float,
            default=None,
            help="Training-time bright-coat IR background washout probability (e.g. 0.08).",
        )
        parser.add_argument(
            "--teacher-weights",
            default=None,
            help="Optional frozen FastPose (.pt) teacher checkpoint for v4 Flip-TTA / CWD distillation.",
        )
        parser.add_argument(
            "--distill-weight",
            type=float,
            default=None,
            help="Distillation KL/MSE loss weight when --teacher-weights is set (default: 0.5).",
        )
        parser.add_argument(
            "--distill-cwd-weight",
            type=float,
            default=None,
            help="Channel-wise spatial distillation (CWD) weight when --teacher-weights is set (default: 0.5).",
        )
        parser.add_argument(
            "--no-distill-flip-tta",
            action="store_true",
            help="Disable horizontal-flip UDP TTA on the frozen teacher during distillation.",
        )
        parser.add_argument(
            "--epochs",
            type=int,
            default=None,
            help="Training epochs (default: 40, or preset value).",
        )
        parser.add_argument(
            "--batch",
            type=int,
            default=None,
            help="Batch size (default: 16, or preset value).",
        )
        parser.add_argument(
            "--lr",
            type=float,
            default=None,
            help="Peak learning rate (default: 2.5e-3, or preset value).",
        )
        parser.add_argument(
            "--no-adaptive-ema",
            action="store_true",
            help="Disable v4 adaptive small-dataset EMA decay scaling (reverts to fixed gamma=0.99).",
        )
        parser.add_argument(
            "--no-val-best",
            action="store_true",
            help="Save deterministic last.pt as best.pt (zero validation-leakage protocol).",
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
            "--ort-provider",
            choices=("auto", "cpu", "coreml", "cuda"),
            default="auto",
            help="ONNX Runtime execution provider: auto, cpu (P-core pinned), coreml, or cuda (default: auto).",
        )
        parser.add_argument(
            "--ort-threads",
            type=int,
            default=None,
            help="Optional ONNX Runtime intra-op CPU thread cap (default: auto P-core count).",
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
            "--pose-rescore-alpha",
            type=float,
            default=0.25,
            help="v4 pose-quality confidence rescoring exponent alpha in [0, 1] (default: 0.25; 0 disables).",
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
            "--confidence-weighted",
            action="store_true",
            help="Weight One-Euro temporal smoothing by per-keypoint confidence score.",
        )
        parser.add_argument(
            "--viterbi-heading",
            action="store_true",
            help="Enable 2-state Viterbi heading smoothing (recommended for solitary open-field assays only).",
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
        parser.add_argument(
            "--no-ndjson",
            action="store_true",
            help="Disable streaming *_annotations.ndjson output during video inference.",
        )
        parser.add_argument(
            "--no-tracking-csv",
            action="store_true",
            help="Disable *_tracking.csv output during video inference.",
        )
        parser.add_argument("--json", action="store_true", help="Emit JSON summary.")

    def _probe_auto_input_hw(self, data_path: Path, *, mode: str) -> Tuple[int, int]:
        """Probe native frame dimensions for ``--input-size auto`` (parity with Studio)."""
        import cv2
        from annolid.pose.dataset import recommend_input_size

        native_hw: Optional[Tuple[int, int]] = None
        video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
        img_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        try:
            if data_path.is_file() and data_path.suffix.lower() in video_exts:
                cap = cv2.VideoCapture(str(data_path))
                try:
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        native_hw = (int(frame.shape[0]), int(frame.shape[1]))
                finally:
                    cap.release()
            elif data_path.is_dir():
                for candidate in sorted(data_path.rglob("*")):
                    if candidate.is_file() and candidate.suffix.lower() in img_exts:
                        img = cv2.imread(str(candidate), cv2.IMREAD_COLOR)
                        if img is not None:
                            native_hw = (int(img.shape[0]), int(img.shape[1]))
                            break
        except Exception:
            native_hw = None
        if native_hw is not None:
            target_long = 384 if (mode == "multi" and max(native_hw) >= 640) else 256
            return recommend_input_size(native_hw, target_long_side=target_long)
        return (192, 320) if mode == "multi" else (256, 256)

    def train(self, args: argparse.Namespace) -> int:
        from annolid.pose.dataset import PoseAugmentConfig
        from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose
        from annolid.services.fastpose_studio import FASTPOSE_PRESETS

        preset_key = getattr(args, "preset", None)
        preset: dict = dict(FASTPOSE_PRESETS[preset_key]) if preset_key else {}

        def _val(attr: str, fallback, preset_name: str | None = None):
            v = getattr(args, attr, None)
            if v is not None:
                return v
            pkey = preset_name or attr
            if pkey in preset:
                return preset[pkey]
            return fallback

        def _flag(
            attr: str, fallback: bool = False, preset_name: str | None = None
        ) -> bool:
            if bool(getattr(args, attr, False)):
                return True
            pkey = preset_name or attr
            if pkey in preset:
                return bool(preset[pkey])
            return bool(fallback)

        backbone = str(_val("backbone", "repres"))
        variant = str(_val("variant", "small"))
        mode = str(_val("mode", "auto"))
        if bool(getattr(args, "no_pretrained", False)):
            pretrained = False
        else:
            pretrained = _flag("pretrained", False)

        if args.output:
            out_dir = Path(args.output).expanduser().resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
        else:
            runs_root = (
                Path(args.runs_root).expanduser().resolve()
                if args.runs_root
                else shared_runs_root()
            )
            out_dir = allocate_run_dir(
                task="fast_pose",
                model=f"{backbone}_{variant}",
                runs_root=runs_root,
                run_name=args.run_name,
            )

        data_path = Path(str(args.data)).expanduser().resolve()
        raw_sz = str(_val("input_size", "256") or "256").strip().lower()
        if raw_sz == "auto":
            in_hw = self._probe_auto_input_hw(data_path, mode=mode)
        elif "x" in raw_sz:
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
        pol_prob = float(_val("polarity_invert_prob", 0.0) or 0.0)
        wash_prob = float(_val("bg_washout_prob", 0.0) or 0.0)
        aug_cfg = PoseAugmentConfig(
            anisotropic_scale_jitter=aniso,
            local_contrast_prob=lc_prob,
            polarity_invert_prob=pol_prob,
            bg_washout_prob=wash_prob,
        )
        use_sppf = (
            False
            if bool(getattr(args, "no_sppf", False))
            else bool(preset.get("use_sppf", True))
        )
        adaptive_ema = (
            False
            if bool(getattr(args, "no_adaptive_ema", False))
            else bool(preset.get("adaptive_ema", True))
        )
        is_explicit_single = mode == "single"
        is_explicit_multi = mode == "multi"
        raw_kp_stride = getattr(args, "kp_stride", None)
        eff_kp_stride = (
            int(raw_kp_stride)
            if raw_kp_stride is not None
            else (2 if is_explicit_single else int(preset.get("kp_stride", 2)))
        )
        eff_fuse_s32 = (
            _flag("fuse_hrnet_s32", False) and backbone == "hrnet_w18_small_v2"
        )
        eff_predict_scale = (
            False if is_explicit_single else _flag("predict_scale", False)
        )
        eff_scale_norm = (
            False if is_explicit_single else _flag("scale_normalized_loss", False)
        )
        eff_oks_weight = 0.0 if is_explicit_single else float(_val("oks_weight", 0.0))
        eff_scale_weight = (
            0.0 if is_explicit_single else float(_val("scale_weight", 0.0))
        )
        eff_single_v4 = False if is_explicit_multi else _flag("single_v4_loss", False)
        eff_compact = (
            bool(getattr(args, "compact_heads", False))
            if is_explicit_multi
            else _flag("compact_heads", False)
        )
        cfg = FastPoseTrainConfig(
            variant=variant,
            backbone=backbone,
            pretrained=pretrained,
            mode=mode,
            input_size=in_hw,
            kp_stride=eff_kp_stride,
            use_sppf=use_sppf,
            epochs=int(_val("epochs", 40)),
            batch_size=int(_val("batch", 16, preset_name="batch_size")),
            lr=float(_val("lr", 2.5e-3)),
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
            kp_offset_max=float(_val("kp_offset_max", 0.75)),
            predict_scale=eff_predict_scale,
            fuse_hrnet_s32=eff_fuse_s32,
            subpixel_mode=str(_val("subpixel_mode", "centroid")),
            unbiased_gaussian=_flag("unbiased_gaussian", False),
            center_mode=(
                "bbox" if is_explicit_single else str(_val("center_mode", "bbox"))
            ),
            scale_normalized_loss=eff_scale_norm,
            oks_weight=eff_oks_weight,
            scale_weight=eff_scale_weight,
            select_best_on_val=not bool(getattr(args, "no_val_best", False)),
            head_act=str(_val("head_act", "silu")),
            use_repvgg_heads=_flag(
                "repvgg_heads", False, preset_name="use_repvgg_heads"
            ),
            compact_heads=eff_compact,
            single_v4_loss=eff_single_v4,
            adaptive_ema=adaptive_ema,
            teacher_weights=getattr(args, "teacher_weights", None),
            distill_weight=float(_val("distill_weight", 0.5)),
            distill_cwd_weight=float(_val("distill_cwd_weight", 0.5)),
            distill_flip_tta=not bool(getattr(args, "no_distill_flip_tta", False)),
        )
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
        ort_threads_raw = getattr(args, "ort_threads", None)
        predictor = FastPosePredictor(
            args.weights,
            backend=str(args.backend or "auto"),
            device=str(args.device or "auto"),
            ort_provider=str(getattr(args, "ort_provider", "auto") or "auto"),
            ort_num_threads=(
                int(ort_threads_raw)
                if ort_threads_raw is not None and int(ort_threads_raw) > 0
                else None
            ),
            flip_tta=bool(getattr(args, "flip_tta", False)),
            score_threshold=float(args.score_threshold),
            center_threshold=float(args.center_threshold),
            pose_rescore_alpha=float(
                getattr(args, "pose_rescore_alpha", 0.25)
                if getattr(args, "pose_rescore_alpha", None) is not None
                else 0.25
            ),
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
                confidence_weighted=bool(getattr(args, "confidence_weighted", False)),
                viterbi_heading=bool(getattr(args, "viterbi_heading", False)),
                appearance_reid=bool(getattr(args, "appearance_reid", False)),
                max_animals=getattr(args, "max_animals", None),
                save_ndjson=not bool(getattr(args, "no_ndjson", False)),
                save_tracking_csv=not bool(getattr(args, "no_tracking_csv", False)),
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
