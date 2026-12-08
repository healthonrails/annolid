"""Training profiles, HRNet protocol, LR/radius/augmentation schedules, and DataLoader policy.

Centralizes schedule presets, data-aware profile adjustments, HRNet fine-tuning
defaults, epoch-level curriculum/radius/augmentation computations, LR scheduler
construction, and DataLoader worker persistence rules used by
:mod:`annolid.segmentation.dino_kpseg.train`.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from annolid.segmentation.dino_kpseg import defaults as dino_defaults
from annolid.segmentation.dino_kpseg.cli_utils import normalize_device
from annolid.segmentation.dino_kpseg.data import DinoKPSEGAugmentConfig
from annolid.utils.logger import logger

__all__ = [
    "apply_auto_safe_mode_caps",
    "apply_data_aware_augmentation_defaults",
    "apply_data_aware_lr_regularizer_defaults",
    "apply_data_aware_small_data_profile",
    "apply_schedule_profile_defaults",
    "build_lr_scheduler",
    "canonicalize_head_type",
    "compute_epoch_schedule_state",
    "compute_no_aug_start_epoch",
    "estimate_swap_ambiguity_frac",
    "is_epoch_augment_enabled",
    "is_hrnet_protocol_head",
    "load_train_config_defaults",
    "resolve_dataloader_persistence",
    "resolve_dataloader_workers",
    "resolve_feature_align_dim",
    "resolve_hrnet_protocol_params",
    "should_enable_lr_canonicalize",
]


def compute_no_aug_start_epoch(*, epochs: int, no_aug_epoch: int) -> Optional[int]:
    total = max(1, int(epochs))
    tail = max(0, int(no_aug_epoch))
    if tail <= 0:
        return None
    start = total - tail + 1
    return max(1, int(start))


def is_epoch_augment_enabled(
    *,
    epoch: int,
    epochs: int,
    augment_enabled: bool,
    aug_start_epoch: int,
    aug_stop_epoch: int,
    no_aug_epoch: int,
) -> bool:
    if not bool(augment_enabled):
        return False
    ep = max(1, int(epoch))
    start = max(1, int(aug_start_epoch))
    stop = int(aug_stop_epoch)
    if ep < start:
        return False
    if stop > 0 and ep > stop:
        return False
    no_aug_start = compute_no_aug_start_epoch(
        epochs=int(epochs), no_aug_epoch=int(no_aug_epoch)
    )
    if no_aug_start is not None and ep >= int(no_aug_start):
        return False
    return True


def apply_schedule_profile_defaults(args: argparse.Namespace) -> None:
    profile = (
        str(getattr(args, "schedule_profile", "baseline") or "baseline").strip().lower()
    )
    if profile == "aggressive_s":
        args.epochs = 132
        args.warmup_epochs = 4
        args.flat_epoch = 64
        args.aug_start_epoch = 4
        args.aug_stop_epoch = 120
        args.no_aug_epoch = 12
        args.change_matcher = True
        args.matcher_change_epoch = 100
        args.iou_order_alpha = 4.0


def resolve_feature_align_dim(
    value: object,
    *,
    in_dim: int,
    hidden_dim: int,
) -> int:
    """Resolve feature alignment dim from int/str value.

    Supports:
      - 0 or negative: disable adapter
      - positive int: explicit adapter dim
      - "auto": use hidden_dim (capped by in_dim when compressing)
    """
    in_ch = max(1, int(in_dim))
    hid = max(1, int(hidden_dim))
    if value is None:
        return 0
    if isinstance(value, str):
        token = value.strip().lower()
        if not token:
            return 0
        if token in {"0", "off", "none", "false", "no"}:
            return 0
        if token == "auto":
            return int(min(in_ch, hid))
        try:
            parsed = int(token)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Unsupported feature_align_dim value: {value!r} (expected int or 'auto')"
            ) from exc
        return max(0, int(parsed))
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Unsupported feature_align_dim value: {value!r} (expected int or 'auto')"
        ) from exc
    return max(0, int(parsed))


def load_train_config_defaults(config_path: Path) -> Dict[str, object]:
    path = Path(config_path).expanduser().resolve()
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid training config YAML: {path}")
    out: Dict[str, object] = {}
    for key, value in payload.items():
        k = str(key).strip().replace("-", "_")
        if not k:
            continue
        out[k] = value
    return out


def resolve_dataloader_persistence(
    *,
    radius_schedule: str,
    augment_enabled: bool,
    aug_start_epoch: int,
    aug_stop_epoch: int,
    no_aug_epoch: int,
) -> tuple[bool, bool]:
    """Return ``(train_persistent_workers, val_persistent_workers)``.

    Disable persistent workers whenever epoch-level dataset mutations
    (radius schedules or augmentation toggles/reseeding) are active so
    worker copies observe updated dataset state on every epoch.
    """
    radius_active = str(radius_schedule or "none").strip().lower() not in {
        "",
        "none",
    }
    aug_schedule_active = bool(augment_enabled) and (
        int(aug_start_epoch) > 1 or int(aug_stop_epoch) > 0 or int(no_aug_epoch) > 0
    )
    train_persistent = not (
        radius_active or aug_schedule_active or bool(augment_enabled)
    )
    val_persistent = not radius_active
    return train_persistent, val_persistent


def resolve_dataloader_workers(
    *,
    requested_workers: int,
    dataset_len: int,
    cpu_threads: int,
) -> int:
    req = int(requested_workers)
    if req <= 0:
        return 0
    if int(dataset_len) <= 1:
        return 0
    # Keep a conservative cap by default to avoid making the host unresponsive.
    return int(max(0, min(req, max(1, int(cpu_threads) - 1), 8)))


def should_enable_lr_canonicalize(
    *,
    requested: Optional[bool],
    swap_ambiguity_frac: Optional[float],
    num_train_images: int,
    lr_pairs: Sequence[Tuple[int, int]],
    orientation_anchor_idx: Sequence[int],
) -> bool:
    if requested is not None:
        return bool(requested)
    if not lr_pairs or len(orientation_anchor_idx) < 2:
        return False
    if int(num_train_images) > 128:
        return False
    if swap_ambiguity_frac is None:
        return False
    try:
        amb = float(swap_ambiguity_frac)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(amb):
        return False
    return bool(amb >= 0.50)


def estimate_swap_ambiguity_frac(
    *,
    source_yaml: Path,
    label_format: str,
    flip_idx: Optional[Sequence[int]],
    instance_mode: str,
    bbox_scale: float,
) -> Optional[float]:
    if str(label_format).strip().lower() != "yolo":
        return None
    if not flip_idx:
        return None
    try:
        from annolid.segmentation.dino_kpseg.dataset_tools import (
            audit_yolo_pose_dataset,
        )
    except ImportError:
        logger.debug(
            "Unable to import audit_yolo_pose_dataset; skipping swap ambiguity audit",
            exc_info=True,
        )
        return None
    try:
        report = audit_yolo_pose_dataset(
            source_yaml,
            split="train",
            instance_mode=str(instance_mode),
            bbox_scale=float(bbox_scale),
        )
        ambiguous_frac = float(
            (((report or {}).get("splits") or {}).get("train") or {})
            .get("swap_ambiguity", {})
            .get("ambiguous_frac", 0.0)
        )
    except (OSError, RuntimeError, TypeError, ValueError):
        logger.debug(
            "Failed to audit YOLO pose swap ambiguity for %s",
            source_yaml,
            exc_info=True,
        )
        return None
    if not math.isfinite(ambiguous_frac):
        return None
    return float(max(0.0, min(1.0, ambiguous_frac)))


def apply_data_aware_lr_regularizer_defaults(
    *,
    ambiguous_frac: Optional[float],
    lr_pair_loss_weight: float,
    lr_side_loss_weight: float,
) -> tuple[float, float]:
    pair_w = float(lr_pair_loss_weight)
    side_w = float(lr_side_loss_weight)
    amb = (
        float(ambiguous_frac)
        if (ambiguous_frac is not None and math.isfinite(float(ambiguous_frac)))
        else None
    )
    if amb is None:
        return pair_w, side_w
    if pair_w <= 0.0 and side_w <= 0.0:
        return pair_w, side_w
    if amb < 0.40:
        return pair_w, side_w

    changed: List[str] = []
    if math.isclose(
        pair_w,
        float(dino_defaults.LR_PAIR_LOSS_WEIGHT),
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        pair_w = 0.0
        changed.append("lr_pair_loss_weight")
    if math.isclose(
        side_w,
        float(dino_defaults.LR_SIDE_LOSS_WEIGHT),
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        side_w = 0.0
        changed.append("lr_side_loss_weight")

    if changed:
        logger.warning(
            "High left/right ambiguity detected in train split (ambiguous_frac=%.3f). "
            "Auto-disabled default LR regularizers: %s. "
            "You can re-enable by explicitly setting non-default values.",
            float(amb),
            ", ".join(changed),
        )
    return pair_w, side_w


def apply_data_aware_augmentation_defaults(
    *,
    ambiguous_frac: Optional[float],
    augment_cfg: DinoKPSEGAugmentConfig,
    num_train_images: int,
) -> DinoKPSEGAugmentConfig:
    if not bool(getattr(augment_cfg, "enabled", False)):
        return augment_cfg
    amb = (
        float(ambiguous_frac)
        if (ambiguous_frac is not None and math.isfinite(float(ambiguous_frac)))
        else None
    )
    if amb is None or amb < 0.40:
        return augment_cfg

    out = DinoKPSEGAugmentConfig(
        enabled=bool(augment_cfg.enabled),
        hflip_prob=float(augment_cfg.hflip_prob),
        degrees=float(augment_cfg.degrees),
        translate=float(augment_cfg.translate),
        scale=float(augment_cfg.scale),
        brightness=float(augment_cfg.brightness),
        contrast=float(augment_cfg.contrast),
        saturation=float(augment_cfg.saturation),
        seed=augment_cfg.seed,
    )
    changed: List[str] = []
    if float(out.hflip_prob) > 0.0:
        out = DinoKPSEGAugmentConfig(
            enabled=out.enabled,
            hflip_prob=0.0,
            degrees=out.degrees,
            translate=out.translate,
            scale=out.scale,
            brightness=out.brightness,
            contrast=out.contrast,
            saturation=out.saturation,
            seed=out.seed,
        )
        changed.append("hflip_prob=0")

    # NOTE: Only hflip is suppressed for ambiguous datasets.
    # Rotation/translate/scale augmentation is preserved even for
    # high-ambiguity small datasets -- these geometric augmentations
    # are essential to prevent overfitting when training data is scarce.

    # For small datasets, BOOST augmentation strength to combat overfitting.
    n_train = max(0, int(num_train_images))
    if n_train <= 64:
        min_degrees = 15.0
        min_translate = 0.05
        min_scale = 0.10
        min_brightness = 0.10
        min_contrast = 0.10
        min_saturation = 0.05
        boosted = False
        new_degrees = max(float(out.degrees), min_degrees)
        new_translate = max(float(out.translate), min_translate)
        new_scale = max(float(out.scale), min_scale)
        new_brightness = max(float(out.brightness), min_brightness)
        new_contrast = max(float(out.contrast), min_contrast)
        new_saturation = max(float(out.saturation), min_saturation)
        if (
            new_degrees != float(out.degrees)
            or new_translate != float(out.translate)
            or new_scale != float(out.scale)
            or new_brightness != float(out.brightness)
            or new_contrast != float(out.contrast)
            or new_saturation != float(out.saturation)
        ):
            boosted = True
        if boosted:
            out = DinoKPSEGAugmentConfig(
                enabled=out.enabled,
                hflip_prob=float(out.hflip_prob),
                degrees=new_degrees,
                translate=new_translate,
                scale=new_scale,
                brightness=new_brightness,
                contrast=new_contrast,
                saturation=new_saturation,
                seed=out.seed,
            )
            changed.append(
                f"degrees={new_degrees:.0f}/translate={new_translate:.2f}"
                f"/scale={new_scale:.2f}/brightness={new_brightness:.2f}"
                f"/contrast={new_contrast:.2f}/saturation={new_saturation:.2f}"
            )

    if changed:
        logger.warning(
            "High left/right ambiguity detected (ambiguous_frac=%.3f). "
            "Auto-adjusted augmentations: %s.",
            float(amb),
            ", ".join(changed),
        )
    return out


def apply_data_aware_small_data_profile(
    *,
    num_train_images: int,
    ambiguous_frac: Optional[float],
    head_type: str,
    feature_align_dim: object,
    lr: float,
    early_stop_patience: int,
) -> tuple[str, object, float, int, Optional[int]]:
    train_n = max(0, int(num_train_images))
    amb = (
        float(ambiguous_frac)
        if (ambiguous_frac is not None and math.isfinite(float(ambiguous_frac)))
        else None
    )
    head_out = str(head_type or dino_defaults.HEAD_TYPE).strip().lower()
    feat_align_out: object = feature_align_dim
    lr_out = float(lr)
    patience_out = int(early_stop_patience)

    if train_n > 64:
        return head_out, feat_align_out, lr_out, patience_out, None

    changed: List[str] = []
    # NOTE: The relational head is intentionally kept for small datasets.
    # It models inter-keypoint structure, which acts as an inductive bias
    # that reduces sample complexity -- more important with fewer images.

    token = (
        str(feature_align_dim).strip().lower() if feature_align_dim is not None else "0"
    )
    if token in {"", "0", "off", "none", "false", "no"}:
        feat_align_out = "auto"
        changed.append("feature_align_dim=auto")

    # NOTE: LR is no longer reduced for small datasets -- with proper
    # augmentation and the relational head, the default LR works well.

    if int(patience_out) >= int(dino_defaults.EARLY_STOP_PATIENCE):
        patience_out = min(int(patience_out), 12)
        changed.append(f"early_stop_patience={int(patience_out)}")

    if changed:
        suffix = ""
        if amb is not None:
            suffix = f" (swap_ambiguity_frac={float(amb):.3f})"
        logger.warning(
            "Small-data profile activated (train_images=%d)%s. Auto-adjusted: %s.",
            int(train_n),
            suffix,
            ", ".join(changed),
        )

    return head_out, feat_align_out, float(lr_out), int(patience_out), 0


def canonicalize_head_type(head_type: str) -> str:
    return str(head_type or "conv").strip().lower()


def is_hrnet_protocol_head(head_type_norm: str) -> bool:
    # In DinoKPSEG, "conv" selects the HRNet-style pose head.
    return str(head_type_norm or "").strip().lower() == "conv"


def resolve_hrnet_protocol_params(
    *,
    head_type_norm: str,
    num_train_images: int,
    requested_lr: float,
    requested_epochs: int,
    freeze_bn: Optional[bool],
) -> Tuple[float, int, bool]:
    lr = float(requested_lr)
    epochs = int(requested_epochs)
    use_freeze_bn = bool(freeze_bn) if freeze_bn is not None else False

    if not is_hrnet_protocol_head(head_type_norm):
        return float(lr), int(epochs), bool(use_freeze_bn)

    # HRNet protocol defaults: 210 epochs, AdamW lr=5e-4.
    if int(epochs) == int(dino_defaults.EPOCHS):
        epochs = 210
    if abs(float(lr) - float(dino_defaults.LR)) < 1e-12:
        lr = 5e-4

    small_data = int(num_train_images) < 64
    if freeze_bn is None and small_data:
        use_freeze_bn = True
    if bool(use_freeze_bn) and small_data:
        # Paper guidance for low-data fine-tuning.
        lr = min(float(lr), 5e-5)
    return float(lr), int(epochs), bool(use_freeze_bn)


def apply_auto_safe_mode_caps(
    *,
    device: Optional[str],
    batch_size: int,
    short_side: int,
    dataloader_workers: int,
    max_cpu_threads: int,
    max_interop_threads: int,
) -> Tuple[int, int, int, int, int]:
    """Clamp batch/resolution/workers/threads conservatively by target device."""
    device_hint = normalize_device(device)
    prev_batch = int(batch_size)
    prev_short_side = int(short_side)
    prev_workers = int(dataloader_workers)
    prev_threads = int(max_cpu_threads)
    prev_interop = int(max_interop_threads)
    if device_hint == "cpu":
        batch_size = min(max(1, int(batch_size)), 2)
        short_side = min(max(224, int(short_side)), 640)
        dataloader_workers = min(max(0, int(dataloader_workers)), 0)
        max_cpu_threads = min(max(1, int(max_cpu_threads)), 4)
    elif device_hint == "mps":
        batch_size = min(max(1, int(batch_size)), 4)
        short_side = min(max(224, int(short_side)), 768)
        dataloader_workers = min(max(0, int(dataloader_workers)), 2)
        max_cpu_threads = min(max(1, int(max_cpu_threads)), 6)
    else:
        batch_size = min(max(1, int(batch_size)), 8)
        short_side = min(max(224, int(short_side)), 1024)
        dataloader_workers = min(max(0, int(dataloader_workers)), 4)
        max_cpu_threads = min(max(1, int(max_cpu_threads)), 8)
    max_interop_threads = min(max(1, int(max_interop_threads)), 1)
    logger.info(
        "Auto-safe mode enabled: device=%s batch %d->%d short_side %d->%d "
        "workers %d->%d cpu_threads %d->%d interop %d->%d (tb graph/projector disabled).",
        str(device_hint),
        prev_batch,
        int(batch_size),
        prev_short_side,
        int(short_side),
        prev_workers,
        int(dataloader_workers),
        prev_threads,
        int(max_cpu_threads),
        prev_interop,
        int(max_interop_threads),
    )
    return (
        int(batch_size),
        int(short_side),
        int(dataloader_workers),
        int(max_cpu_threads),
        int(max_interop_threads),
    )


def build_lr_scheduler(
    opt: Any,
    *,
    head_type_norm: str,
    cos_lr: bool,
    base_lr: float,
    epochs: int,
    warmup_epochs: int,
    flat_epoch: int,
    lr_final_frac: float,
) -> Tuple[Optional[Any], str, int, int, float]:
    """Construct the PyTorch LR scheduler and return resolved schedule metadata."""
    scheduler: Optional[Any] = None
    scheduler_name = "none"
    warmup_ep = max(0, int(warmup_epochs))
    lr_decay_start_epoch = max(int(warmup_ep) + 1, int(flat_epoch) + 1)
    final_frac = float(lr_final_frac)
    if final_frac <= 0:
        final_frac = 0.01

    if is_hrnet_protocol_head(head_type_norm):
        try:
            from torch.optim.lr_scheduler import MultiStepLR  # type: ignore

            total_ep = max(1, int(epochs))
            if total_ep == 210:
                milestones = [170, 200]
            else:
                m1 = max(1, min(total_ep - 1, int(round(total_ep * (170.0 / 210.0)))))
                m2 = max(
                    m1 + 1 if total_ep > 2 else m1,
                    min(total_ep - 1, int(round(total_ep * (200.0 / 210.0)))),
                )
                milestones = sorted(set(m for m in (m1, m2) if 1 <= m < total_ep)) or [
                    max(1, total_ep)
                ]
            scheduler = MultiStepLR(
                opt,
                milestones=milestones,
                gamma=0.1,
            )
            scheduler_name = (
                f"multistep_{'_'.join(str(m) for m in milestones)}_gamma0.1"
            )
            lr_decay_start_epoch = int(milestones[0])
        except (ImportError, RuntimeError, TypeError, ValueError):
            logger.debug(
                "Failed to initialize MultiStepLR scheduler; continuing without LR decay",
                exc_info=True,
            )
            scheduler = None
            scheduler_name = "none"
    elif bool(cos_lr):
        try:
            from torch.optim.lr_scheduler import CosineAnnealingLR  # type: ignore

            t_max = max(1, int(epochs) - int(lr_decay_start_epoch) + 1)
            scheduler = CosineAnnealingLR(
                opt,
                T_max=int(t_max),
                eta_min=float(base_lr) * float(final_frac),
            )
            scheduler_name = "cosine"
        except (ImportError, RuntimeError, TypeError, ValueError):
            logger.debug(
                "Failed to initialize CosineAnnealingLR scheduler; continuing without LR decay",
                exc_info=True,
            )
            scheduler = None
            scheduler_name = "none"

    return (
        scheduler,
        scheduler_name,
        int(warmup_ep),
        int(lr_decay_start_epoch),
        float(final_frac),
    )


def compute_epoch_schedule_state(
    *,
    epoch: int,
    epochs: int,
    radius_px: float,
    radius_schedule: str,
    radius_start_px: Optional[float],
    radius_end_px: Optional[float],
    coord_loss_weight: float,
    coord_warmup_epochs: int,
    multitask_aux_warmup_epochs: int,
    lr_pair_loss_weight: float,
    lr_side_loss_weight: float,
    augment_enabled: bool,
    aug_start_epoch: int,
    aug_stop_epoch: int,
    no_aug_epoch: int,
    base_lr: float,
    warmup_epochs: int,
) -> Dict[str, Any]:
    """Compute per-epoch radius, curriculum weights, augmentation toggle, and warmup LR."""
    radius_epoch = float(radius_px)
    schedule = str(radius_schedule or "none").strip().lower()
    radius_updated = False
    if schedule != "none":
        start_px = (
            float(radius_start_px) if radius_start_px is not None else float(radius_px)
        )
        end_px = float(radius_end_px) if radius_end_px is not None else float(radius_px)
        if int(epochs) > 1:
            t = float(epoch - 1) / float(int(epochs) - 1)
        else:
            t = 1.0
        if schedule == "linear":
            radius_epoch = start_px + (end_px - start_px) * float(t)
        else:
            radius_epoch = float(radius_px)
        radius_updated = True

    coord_weight_train = float(coord_loss_weight)
    if int(coord_warmup_epochs) > 0:
        coord_weight_train = float(coord_loss_weight) * min(
            1.0, float(epoch) / float(coord_warmup_epochs)
        )

    aux_scale_train = 1.0
    if int(multitask_aux_warmup_epochs) > 0:
        aux_scale_train = min(
            1.0,
            float(epoch) / float(max(1, int(multitask_aux_warmup_epochs))),
        )

    lr_regularizer_scale_train = min(
        1.0, float(epoch) / float(max(1, int(coord_warmup_epochs)))
    )
    pair_loss_weight_train = float(lr_pair_loss_weight) * float(
        lr_regularizer_scale_train
    )
    side_loss_weight_train = float(lr_side_loss_weight) * float(
        lr_regularizer_scale_train
    )

    epoch_aug_enabled = is_epoch_augment_enabled(
        epoch=int(epoch),
        epochs=int(epochs),
        augment_enabled=bool(augment_enabled),
        aug_start_epoch=int(aug_start_epoch),
        aug_stop_epoch=int(aug_stop_epoch),
        no_aug_epoch=int(no_aug_epoch),
    )

    warmup_lr: Optional[float] = None
    if int(warmup_epochs) > 0 and int(epoch) <= int(warmup_epochs):
        warmup_lr = float(base_lr) * float(epoch) / float(max(1, int(warmup_epochs)))

    return {
        "radius_epoch": float(radius_epoch),
        "radius_updated": bool(radius_updated),
        "coord_weight_train": float(coord_weight_train),
        "aux_scale_train": float(aux_scale_train),
        "lr_regularizer_scale_train": float(lr_regularizer_scale_train),
        "pair_loss_weight_train": float(pair_loss_weight_train),
        "side_loss_weight_train": float(side_loss_weight_train),
        "epoch_aug_enabled": bool(epoch_aug_enabled),
        "warmup_lr": warmup_lr,
    }


# Backward-compatible underscore aliases used by train.py and callers/tests.
_compute_no_aug_start_epoch = compute_no_aug_start_epoch
_is_epoch_augment_enabled = is_epoch_augment_enabled
_apply_schedule_profile_defaults = apply_schedule_profile_defaults
_resolve_feature_align_dim = resolve_feature_align_dim
_load_train_config_defaults = load_train_config_defaults
_resolve_dataloader_persistence = resolve_dataloader_persistence
_resolve_dataloader_workers = resolve_dataloader_workers
_should_enable_lr_canonicalize = should_enable_lr_canonicalize
_estimate_swap_ambiguity_frac = estimate_swap_ambiguity_frac
_apply_data_aware_lr_regularizer_defaults = apply_data_aware_lr_regularizer_defaults
_apply_data_aware_augmentation_defaults = apply_data_aware_augmentation_defaults
_apply_data_aware_small_data_profile = apply_data_aware_small_data_profile
_canonicalize_head_type = canonicalize_head_type
_is_hrnet_protocol_head = is_hrnet_protocol_head
_resolve_hrnet_protocol_params = resolve_hrnet_protocol_params
