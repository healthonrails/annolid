"""Command-line argument parsing and entrypoint for DinoKPSEG training.

Centralizes CLI argument construction, YAML config defaults merging,
schedule-profile resolution, output run-directory allocation, and ``train()``
argument assembly for :mod:`annolid.segmentation.dino_kpseg.train`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional

from annolid.segmentation.dino_kpseg import defaults as dino_defaults
from annolid.segmentation.dino_kpseg.cli_utils import parse_layers
from annolid.segmentation.dino_kpseg.data import DinoKPSEGAugmentConfig
from annolid.segmentation.dino_kpseg.data_setup import ensure_dir
from annolid.segmentation.dino_kpseg.losses import parse_weight_list
from annolid.segmentation.dino_kpseg.schedules import (
    apply_schedule_profile_defaults,
    load_train_config_defaults,
)
from annolid.utils.logger import logger
from annolid.utils.runs import allocate_run_dir, shared_runs_root

__all__ = [
    "build_arg_parser",
    "build_train_kwargs_from_args",
    "main",
    "parse_train_args",
    "resolve_output_dir",
]


def _add_dataset_and_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--config",
        default=None,
        help="Optional YAML config file; CLI flags override config values.",
    )
    p.add_argument(
        "--data",
        required=True,
        help="Path to dataset YAML (YOLO pose data.yaml, LabelMe spec.yaml, or COCO spec.yaml)",
    )
    p.add_argument(
        "--data-format",
        choices=("auto", "yolo", "labelme", "coco"),
        default="auto",
        help="Dataset annotation format (default: auto-detect from YAML).",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Run output directory (if omitted, creates a new run under ANNOLID_RUNS_ROOT/<annolid-data>/logs/runs).",
    )
    p.add_argument(
        "--runs-root",
        default=None,
        help="Runs root (overrides ANNOLID_RUNS_ROOT/<annolid-data>/logs/runs)",
    )
    p.add_argument(
        "--run-name", default=None, help="Optional run name (default: timestamp)"
    )
    p.add_argument(
        "--model-name",
        default=dino_defaults.MODEL_NAME,
        help="Hugging Face model id or dinov3 alias",
    )
    p.add_argument("--short-side", type=int, default=dino_defaults.SHORT_SIDE)
    p.add_argument(
        "--layers",
        type=str,
        default=dino_defaults.LAYERS,
        help="Comma-separated transformer block indices",
    )
    p.add_argument(
        "--feature-merge",
        choices=("concat", "mean", "max"),
        default=dino_defaults.FEATURE_MERGE,
        help="How to merge multi-layer DINO features.",
    )
    p.add_argument(
        "--feature-align-dim",
        default=str(dino_defaults.FEATURE_ALIGN_DIM),
        help="Optional trainable 1x1 feature alignment dim before the kp head (0=off, or 'auto').",
    )
    p.add_argument("--radius-px", type=float, default=dino_defaults.RADIUS_PX)
    p.add_argument(
        "--mask-type",
        choices=("disk", "gaussian"),
        default=dino_defaults.MASK_TYPE,
        help="Keypoint supervision mask type",
    )
    p.add_argument(
        "--heatmap-sigma",
        type=float,
        default=None,
        help="Gaussian sigma in pixels (original image space). Defaults to radius_px/2.",
    )
    p.add_argument(
        "--instance-mode",
        choices=("auto", "union", "per_instance"),
        default=dino_defaults.INSTANCE_MODE,
        help="How to handle multiple pose instances per image.",
    )
    p.add_argument(
        "--bbox-scale",
        type=float,
        default=dino_defaults.BBOX_SCALE,
        help="Scale factor for per-instance bounding box crops.",
    )
    p.add_argument("--hidden-dim", type=int, default=dino_defaults.HIDDEN_DIM)
    p.add_argument("--lr", type=float, default=dino_defaults.LR)
    p.add_argument("--epochs", type=int, default=dino_defaults.EPOCHS)
    p.add_argument(
        "--overfit-n",
        type=int,
        default=0,
        help="Overfit mode: train/val on N images (0=off).",
    )


def _add_optimization_and_schedule_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--batch",
        "--batch-size",
        dest="batch",
        type=int,
        default=dino_defaults.BATCH,
        help="Batch size (uses padded collation for variable feature sizes).",
    )
    p.add_argument(
        "--accumulate",
        type=int,
        default=1,
        help="Gradient accumulation steps (effective batch = batch * accumulate).",
    )
    p.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Gradient clipping max norm (0=off).",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=0,
        help="DataLoader workers (0 keeps loading in the main process; safer default).",
    )
    p.add_argument(
        "--max-cpu-threads",
        type=int,
        default=8,
        help="Upper bound for torch intra-op CPU threads to keep host responsive.",
    )
    p.add_argument(
        "--max-interop-threads",
        type=int,
        default=1,
        help="Upper bound for torch inter-op CPU threads.",
    )
    p.add_argument(
        "--auto-safe-mode",
        action="store_true",
        help="Apply conservative safety caps for batch/resolution/workers/CPU threads and disable expensive TensorBoard features.",
    )
    p.add_argument(
        "--log-every-steps",
        type=int,
        default=100,
        help="Emit step-level progress logs every N train/val batches (0=off).",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--balanced-bce",
        dest="balanced_bce",
        action="store_true",
        help="Enable per-batch positive class reweighting for BCE (recommended).",
    )
    group.add_argument(
        "--no-balanced-bce",
        dest="balanced_bce",
        action="store_false",
        help="Disable positive class reweighting for BCE.",
    )
    p.set_defaults(balanced_bce=True)
    p.add_argument(
        "--max-pos-weight",
        type=float,
        default=50.0,
        help="Clamp for balanced BCE pos_weight (prevents instability).",
    )
    p.add_argument(
        "--bce-type",
        choices=("bce", "focal"),
        default=dino_defaults.BCE_TYPE,
        help="Loss type for mask supervision (default: bce).",
    )
    p.add_argument(
        "--focal-alpha",
        type=float,
        default=dino_defaults.FOCAL_ALPHA,
        help="Alpha for focal BCE.",
    )
    p.add_argument(
        "--focal-gamma",
        type=float,
        default=dino_defaults.FOCAL_GAMMA,
        help="Gamma for focal BCE.",
    )
    sched_group = p.add_mutually_exclusive_group()
    sched_group.add_argument(
        "--cos-lr",
        dest="cos_lr",
        action="store_true",
        help="Use cosine LR decay (recommended).",
    )
    sched_group.add_argument(
        "--no-cos-lr",
        dest="cos_lr",
        action="store_false",
        help="Disable cosine LR decay.",
    )
    p.set_defaults(cos_lr=True)
    p.add_argument(
        "--warmup-epochs",
        type=int,
        default=3,
        help="Linear LR warmup epochs (0=off).",
    )
    p.add_argument(
        "--lrf",
        "--lr-final-frac",
        dest="lr_final_frac",
        type=float,
        default=0.01,
        help="Final LR fraction for cosine schedule.",
    )
    p.add_argument(
        "--flat-epoch",
        type=int,
        default=dino_defaults.FLAT_EPOCH,
        help="Hold base LR through this epoch before cosine decay starts (0=off).",
    )
    p.add_argument(
        "--coord-warmup-epochs",
        type=int,
        default=dino_defaults.COORD_WARMUP_EPOCHS,
        help="Warm up coordinate loss over N epochs (0=off).",
    )
    p.add_argument(
        "--multitask-aux-warmup-epochs",
        type=int,
        default=dino_defaults.MULTITASK_AUX_WARMUP_EPOCHS,
        help="Warm up multitask auxiliary losses over N epochs (0=off).",
    )
    p.add_argument(
        "--schedule-profile",
        choices=("baseline", "aggressive_s"),
        default=dino_defaults.SCHEDULE_PROFILE,
        help="Optional schedule preset. aggressive_s sets epoch windows to [4,64,120] with 12 no-aug tail.",
    )
    p.add_argument("--threshold", type=float, default=dino_defaults.THRESHOLD)
    p.add_argument(
        "--radius-schedule",
        choices=("none", "linear"),
        default=dino_defaults.RADIUS_SCHEDULE,
        help="Schedule radius_px across epochs.",
    )
    p.add_argument(
        "--radius-start-px",
        type=float,
        default=dino_defaults.RADIUS_START_PX,
    )
    p.add_argument(
        "--radius-end-px",
        type=float,
        default=dino_defaults.RADIUS_END_PX,
    )
    p.add_argument("--device", default=None)
    p.add_argument("--no-cache", action="store_true", help="Disable feature caching")


def _add_head_and_loss_args(p: argparse.ArgumentParser) -> None:
    ema_group = p.add_mutually_exclusive_group()
    ema_group.add_argument(
        "--ema",
        dest="use_ema",
        action="store_true",
        help="Enable EMA model for validation/checkpoints.",
    )
    ema_group.add_argument(
        "--no-ema",
        dest="use_ema",
        action="store_false",
        help="Disable EMA model.",
    )
    p.set_defaults(use_ema=bool(dino_defaults.USE_EMA))
    p.add_argument(
        "--ema-decay",
        type=float,
        default=dino_defaults.EMA_DECAY,
        help="EMA decay factor (0..1).",
    )
    p.add_argument(
        "--head-type",
        choices=("conv", "relational", "multitask"),
        default=dino_defaults.HEAD_TYPE,
        help="Head architecture.",
    )
    bn_group = p.add_mutually_exclusive_group()
    bn_group.add_argument(
        "--freeze-bn",
        dest="freeze_bn",
        action="store_true",
        help="Freeze BatchNorm running statistics during training.",
    )
    bn_group.add_argument(
        "--no-freeze-bn",
        dest="freeze_bn",
        action="store_false",
        help="Do not freeze BatchNorm running statistics.",
    )
    p.set_defaults(freeze_bn=None)
    p.add_argument(
        "--relational-heads",
        "--attn-heads",
        dest="attn_heads",
        type=int,
        default=dino_defaults.ATTN_HEADS,
        help="Relational attention heads (legacy alias: --attn-heads).",
    )
    p.add_argument(
        "--relational-layers",
        "--attn-layers",
        dest="attn_layers",
        type=int,
        default=dino_defaults.ATTN_LAYERS,
        help="Relational attention layers (legacy alias: --attn-layers).",
    )
    p.add_argument(
        "--lr-pair-loss-weight",
        type=float,
        default=dino_defaults.LR_PAIR_LOSS_WEIGHT,
        help="Optional symmetric-pair regularizer weight (0=off).",
    )
    p.add_argument(
        "--lr-pair-margin-px",
        type=float,
        default=dino_defaults.LR_PAIR_MARGIN_PX,
        help="Optional minimum separation margin in pixels for symmetric pairs (0=off).",
    )
    p.add_argument(
        "--lr-side-loss-weight",
        type=float,
        default=dino_defaults.LR_SIDE_LOSS_WEIGHT,
        help="Optional left/right side-consistency loss weight (0=off). Uses orientation anchors when available.",
    )
    p.add_argument(
        "--lr-side-loss-margin",
        type=float,
        default=dino_defaults.LR_SIDE_LOSS_MARGIN,
        help="Margin for side-consistency in [0,1] (0=enforce opposite sign).",
    )
    lr_canon_group = p.add_mutually_exclusive_group()
    lr_canon_group.add_argument(
        "--lr-canonicalize",
        dest="lr_canonicalize",
        action="store_true",
        help="Canonicalize left/right keypoint supervision using orientation anchors.",
    )
    lr_canon_group.add_argument(
        "--no-lr-canonicalize",
        dest="lr_canonicalize",
        action="store_false",
        help="Disable left/right supervision canonicalization.",
    )
    p.set_defaults(lr_canonicalize=None)
    p.add_argument(
        "--dice-loss-weight",
        type=float,
        default=dino_defaults.DICE_LOSS_WEIGHT,
        help="Dice loss weight (0=off).",
    )
    p.add_argument(
        "--coord-loss-weight",
        type=float,
        default=dino_defaults.COORD_LOSS_WEIGHT,
        help="Coordinate regression loss weight (0=off).",
    )
    p.add_argument(
        "--coord-loss-type",
        choices=("smooth_l1", "l1", "l2"),
        default=dino_defaults.COORD_LOSS_TYPE,
        help="Coordinate regression loss type.",
    )
    p.add_argument(
        "--obj-loss-weight",
        type=float,
        default=dino_defaults.OBJ_LOSS_WEIGHT,
        help="Auxiliary objectness loss weight (multitask head).",
    )
    p.add_argument(
        "--box-loss-weight",
        type=float,
        default=dino_defaults.BOX_LOSS_WEIGHT,
        help="Auxiliary box regression loss weight (multitask head).",
    )
    p.add_argument(
        "--inst-loss-weight",
        type=float,
        default=dino_defaults.INST_LOSS_WEIGHT,
        help="Auxiliary instance-mask loss weight (multitask head).",
    )


def _add_early_stop_and_tensorboard_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--early-stop-patience",
        type=int,
        default=dino_defaults.EARLY_STOP_PATIENCE,
        help="Early stop patience (0=off)",
    )
    p.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=dino_defaults.EARLY_STOP_MIN_DELTA,
        help="Min metric improvement to reset patience",
    )
    p.add_argument(
        "--early-stop-min-epochs",
        type=int,
        default=dino_defaults.EARLY_STOP_MIN_EPOCHS,
        help="Do not early-stop before this epoch",
    )
    p.add_argument(
        "--best-metric",
        choices=("pck@8px", "pck_weighted", "val_loss", "train_loss"),
        default=dino_defaults.BEST_METRIC,
        help="Metric for best checkpoint selection (default: pck@8px).",
    )
    p.add_argument(
        "--early-stop-metric",
        choices=("auto", "pck@8px", "pck_weighted", "val_loss", "train_loss"),
        default=dino_defaults.EARLY_STOP_METRIC,
        help="Metric for early stopping (default: auto -> same as best-metric).",
    )
    p.add_argument(
        "--pck-weighted-weights",
        type=str,
        default=dino_defaults.PCK_WEIGHTED_WEIGHTS,
        help="Comma-separated weights for pck_weighted over thresholds [2,4,8,16] px (default: 1,1,1,1).",
    )
    p.add_argument(
        "--tb-add-graph",
        action="store_true",
        help="Export model graph to TensorBoard (can be slow)",
    )
    p.add_argument(
        "--tb-projector",
        action="store_true",
        help="Write a TensorBoard Projector embedding view for DinoKPSEG patch features.",
    )
    p.add_argument(
        "--tb-projector-split",
        choices=("train", "val", "both"),
        default=dino_defaults.TB_PROJECTOR_SPLIT,
        help="Which dataset split(s) to sample for the projector (default: val).",
    )
    p.add_argument(
        "--tb-projector-max-images",
        type=int,
        default=dino_defaults.TB_PROJECTOR_MAX_IMAGES,
    )
    p.add_argument(
        "--tb-projector-max-patches",
        type=int,
        default=dino_defaults.TB_PROJECTOR_MAX_PATCHES,
    )
    p.add_argument(
        "--tb-projector-per-image-per-keypoint",
        type=int,
        default=dino_defaults.TB_PROJECTOR_PER_IMAGE_PER_KEYPOINT,
    )
    p.add_argument(
        "--tb-projector-pos-threshold",
        type=float,
        default=dino_defaults.TB_PROJECTOR_POS_THRESHOLD,
    )
    p.add_argument(
        "--tb-projector-crop-px",
        type=int,
        default=dino_defaults.TB_PROJECTOR_CROP_PX,
    )
    p.add_argument(
        "--tb-projector-sprite-border-px",
        type=int,
        default=dino_defaults.TB_PROJECTOR_SPRITE_BORDER_PX,
    )
    p.add_argument("--tb-projector-add-negatives", action="store_true")
    p.add_argument(
        "--tb-projector-neg-threshold",
        type=float,
        default=dino_defaults.TB_PROJECTOR_NEG_THRESHOLD,
    )
    p.add_argument(
        "--tb-projector-negatives-per-image",
        type=int,
        default=dino_defaults.TB_PROJECTOR_NEGATIVES_PER_IMAGE,
    )
    p.set_defaults(
        tb_projector_add_negatives=bool(dino_defaults.TB_PROJECTOR_ADD_NEGATIVES)
    )


def _add_augmentation_and_compat_args(p: argparse.ArgumentParser) -> None:
    aug_group = p.add_mutually_exclusive_group()
    aug_group.add_argument(
        "--augment", dest="augment", action="store_true", help="Enable augmentations"
    )
    aug_group.add_argument(
        "--no-augment",
        dest="augment",
        action="store_false",
        help="Disable augmentations",
    )
    p.set_defaults(
        augment=bool(dino_defaults.AUGMENT_ENABLED),
        tb_projector=bool(dino_defaults.TB_PROJECTOR),
    )
    p.add_argument(
        "--hflip",
        type=float,
        default=dino_defaults.HFLIP,
        help="Horizontal flip probability",
    )
    p.add_argument(
        "--degrees",
        type=float,
        default=dino_defaults.DEGREES,
        help="Random rotation degrees (+/-)",
    )
    p.add_argument(
        "--translate",
        type=float,
        default=dino_defaults.TRANSLATE,
        help="Random translate fraction (+/-)",
    )
    p.add_argument(
        "--scale",
        type=float,
        default=dino_defaults.SCALE,
        help="Random scale fraction (+/-)",
    )
    p.add_argument(
        "--brightness",
        type=float,
        default=dino_defaults.BRIGHTNESS,
        help="Brightness jitter (+/-)",
    )
    p.add_argument(
        "--contrast",
        type=float,
        default=dino_defaults.CONTRAST,
        help="Contrast jitter (+/-)",
    )
    p.add_argument(
        "--saturation",
        type=float,
        default=dino_defaults.SATURATION,
        help="Saturation jitter (+/-)",
    )
    p.add_argument(
        "--aug-start-epoch",
        type=int,
        default=dino_defaults.AUG_START_EPOCH,
        help="First epoch where train augmentations are active.",
    )
    p.add_argument(
        "--aug-stop-epoch",
        type=int,
        default=dino_defaults.AUG_STOP_EPOCH,
        help="Last epoch where train augmentations are active (0=until training end/no-aug tail).",
    )
    p.add_argument(
        "--no-aug-epoch",
        type=int,
        default=dino_defaults.NO_AUG_EPOCH,
        help="Disable train augmentations for the final N epochs (0=off).",
    )
    p.add_argument(
        "--change-matcher",
        action="store_true",
        default=bool(dino_defaults.AGGRESSIVE_S_CHANGE_MATCHER),
        help="Record matcher-switch metadata for experiment parity (not applied by DinoKPSEG trainer).",
    )
    p.add_argument(
        "--matcher-change-epoch",
        type=int,
        default=dino_defaults.AGGRESSIVE_S_MATCHER_CHANGE_EPOCH,
        help="Epoch for matcher switch metadata (compatibility knob).",
    )
    p.add_argument(
        "--iou-order-alpha",
        type=float,
        default=dino_defaults.AGGRESSIVE_S_IOU_ORDER_ALPHA,
        help="IOU order alpha metadata for matcher switch compatibility.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed (also used for augmentations)",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the full CLI ArgumentParser for DinoKPSEG training."""
    p = argparse.ArgumentParser(
        description="Train a DINOv3 keypoint mask segmentation head."
    )
    _add_dataset_and_model_args(p)
    _add_optimization_and_schedule_args(p)
    _add_head_and_loss_args(p)
    _add_early_stop_and_tensorboard_args(p)
    _add_augmentation_and_compat_args(p)
    return p


def parse_train_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments with optional ``--config`` YAML defaults and schedule profile."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    pre_args, _ = pre.parse_known_args(argv)
    config_defaults: Dict[str, object] = {}
    if pre_args.config:
        config_defaults = load_train_config_defaults(Path(pre_args.config))

    parser = build_arg_parser()
    if config_defaults:
        valid_dests = {a.dest for a in parser._actions if getattr(a, "dest", None)}
        filtered = {k: v for k, v in config_defaults.items() if k in valid_dests}
        parser.set_defaults(**filtered)
    args = parser.parse_args(argv)
    apply_schedule_profile_defaults(args)
    return args


def resolve_output_dir(args: argparse.Namespace) -> Path:
    """Resolve and create the training run output directory from parsed CLI args."""
    if args.output:
        out_dir = Path(args.output).expanduser().resolve()
    else:
        runs_root = (
            Path(args.runs_root).expanduser().resolve()
            if args.runs_root
            else shared_runs_root()
        )
        out_dir = allocate_run_dir(
            task="dino_kpseg",
            model="train",
            runs_root=runs_root,
            run_name=args.run_name,
        )
    ensure_dir(out_dir)
    return out_dir


def build_train_kwargs_from_args(
    args: argparse.Namespace,
    *,
    output_dir: Path,
) -> Dict[str, Any]:
    """Build keyword arguments for :func:`annolid.segmentation.dino_kpseg.train.train`."""
    layers = parse_layers(args.layers)
    return {
        "data_yaml": Path(args.data).expanduser().resolve(),
        "data_format": str(args.data_format),
        "output_dir": output_dir,
        "model_name": str(args.model_name),
        "short_side": int(args.short_side),
        "layers": layers,
        "feature_merge": str(args.feature_merge),
        "feature_align_dim": args.feature_align_dim,
        "radius_px": float(args.radius_px),
        "mask_type": str(args.mask_type),
        "heatmap_sigma_px": (
            float(args.heatmap_sigma) if args.heatmap_sigma is not None else None
        ),
        "instance_mode": str(args.instance_mode),
        "bbox_scale": float(args.bbox_scale),
        "hidden_dim": int(args.hidden_dim),
        "lr": float(args.lr),
        "epochs": int(args.epochs),
        "threshold": float(args.threshold),
        "batch_size": int(args.batch),
        "accumulate": int(args.accumulate),
        "grad_clip": float(args.grad_clip),
        "dataloader_workers": int(args.workers),
        "max_cpu_threads": int(args.max_cpu_threads),
        "max_interop_threads": int(args.max_interop_threads),
        "auto_safe_mode": bool(args.auto_safe_mode),
        "balanced_bce": bool(args.balanced_bce),
        "max_pos_weight": float(args.max_pos_weight),
        "bce_type": str(args.bce_type),
        "focal_alpha": float(args.focal_alpha),
        "focal_gamma": float(args.focal_gamma),
        "cos_lr": bool(args.cos_lr),
        "warmup_epochs": int(args.warmup_epochs),
        "lr_final_frac": float(args.lr_final_frac),
        "flat_epoch": int(args.flat_epoch),
        "coord_warmup_epochs": int(args.coord_warmup_epochs),
        "multitask_aux_warmup_epochs": int(args.multitask_aux_warmup_epochs),
        "schedule_profile": str(args.schedule_profile),
        "device": args.device,
        "cache_features": not bool(args.no_cache),
        "use_ema": bool(args.use_ema),
        "ema_decay": float(args.ema_decay),
        "head_type": str(args.head_type),
        "attn_heads": int(args.attn_heads),
        "attn_layers": int(args.attn_layers),
        "lr_pair_loss_weight": float(args.lr_pair_loss_weight),
        "lr_pair_margin_px": float(args.lr_pair_margin_px),
        "lr_side_loss_weight": float(args.lr_side_loss_weight),
        "lr_side_loss_margin": float(args.lr_side_loss_margin),
        "lr_canonicalize": args.lr_canonicalize,
        "change_matcher": bool(args.change_matcher),
        "matcher_change_epoch": int(args.matcher_change_epoch),
        "iou_order_alpha": float(args.iou_order_alpha),
        "log_every_steps": int(args.log_every_steps),
        "dice_loss_weight": float(args.dice_loss_weight),
        "coord_loss_weight": float(args.coord_loss_weight),
        "coord_loss_type": str(args.coord_loss_type),
        "obj_loss_weight": float(args.obj_loss_weight),
        "box_loss_weight": float(args.box_loss_weight),
        "inst_loss_weight": float(args.inst_loss_weight),
        "early_stop_patience": int(args.early_stop_patience),
        "early_stop_min_delta": float(args.early_stop_min_delta),
        "early_stop_min_epochs": int(args.early_stop_min_epochs),
        "best_metric": str(args.best_metric),
        "early_stop_metric": str(args.early_stop_metric),
        "pck_weighted_weights": parse_weight_list(args.pck_weighted_weights, n=4),
        "tb_add_graph": bool(args.tb_add_graph),
        "radius_schedule": str(args.radius_schedule),
        "radius_start_px": (
            float(args.radius_start_px) if args.radius_start_px is not None else None
        ),
        "radius_end_px": (
            float(args.radius_end_px) if args.radius_end_px is not None else None
        ),
        "overfit_n": int(args.overfit_n),
        "seed": (int(args.seed) if args.seed is not None else None),
        "tb_projector": bool(args.tb_projector),
        "tb_projector_split": str(args.tb_projector_split),
        "tb_projector_max_images": int(args.tb_projector_max_images),
        "tb_projector_max_patches": int(args.tb_projector_max_patches),
        "tb_projector_per_image_per_keypoint": int(
            args.tb_projector_per_image_per_keypoint
        ),
        "tb_projector_pos_threshold": float(args.tb_projector_pos_threshold),
        "tb_projector_crop_px": int(args.tb_projector_crop_px),
        "tb_projector_sprite_border_px": int(args.tb_projector_sprite_border_px),
        "tb_projector_add_negatives": bool(args.tb_projector_add_negatives),
        "tb_projector_neg_threshold": float(args.tb_projector_neg_threshold),
        "tb_projector_negatives_per_image": int(args.tb_projector_negatives_per_image),
        "augment": DinoKPSEGAugmentConfig(
            enabled=bool(args.augment),
            hflip_prob=float(args.hflip),
            degrees=float(args.degrees),
            translate=float(args.translate),
            scale=float(args.scale),
            brightness=float(args.brightness),
            contrast=float(args.contrast),
            saturation=float(args.saturation),
            seed=(int(args.seed) if args.seed is not None else None),
        ),
        "aug_start_epoch": int(args.aug_start_epoch),
        "aug_stop_epoch": int(args.aug_stop_epoch),
        "no_aug_epoch": int(args.no_aug_epoch),
        "freeze_bn": args.freeze_bn,
    }


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for DinoKPSEG head training."""
    args = parse_train_args(argv)
    out_dir = resolve_output_dir(args)
    train_kwargs = build_train_kwargs_from_args(args, output_dir=out_dir)

    from annolid.segmentation.dino_kpseg import train as train_mod

    best = train_mod.train(**train_kwargs)
    logger.info("Training complete. Best checkpoint: %s", best)
    logger.info("Run directory: %s", out_dir)
    return 0
