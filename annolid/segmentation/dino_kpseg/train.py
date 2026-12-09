from __future__ import annotations

import gc
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from annolid.segmentation.dino_kpseg import defaults as dino_defaults
from annolid.segmentation.dino_kpseg.cli import (
    build_arg_parser as build_arg_parser,
    build_train_kwargs_from_args as build_train_kwargs_from_args,
    main as main,
    parse_train_args as parse_train_args,
    resolve_output_dir as resolve_output_dir,
)
from annolid.segmentation.dino_kpseg.data import (
    DinoKPSEGAugmentConfig,
)
from annolid.segmentation.dino_kpseg.data_setup import (
    _clear_device_cache,
    _configure_torch_threads as _configure_torch_threads,
    _default_device as _default_device,
    _dinokpseg_worker_init_fn as _dinokpseg_worker_init_fn,
    _ensure_dir,
    _is_oom_error,
    _pad_collate as _pad_collate,
    _set_global_seed,
    build_feature_cache_dir as build_feature_cache_dir,
    build_kpseg_head_and_ema as build_kpseg_head_and_ema,
    build_pose_dataloaders,
    build_training_args_yaml_text,
    write_run_config_and_dataset_snapshot,
)
from annolid.segmentation.dino_kpseg.eval import default_oks_sigmas
from annolid.segmentation.dino_kpseg.eval_checkpoint import (
    RESULTS_CSV_FIELDNAMES as RESULTS_CSV_FIELDNAMES,
    CheckpointManager as CheckpointManager,
    ValidationResult as ValidationResult,
    create_checkpoint_manager,
    evaluate_validation_epoch as evaluate_validation_epoch,
    format_results_csv_row as format_results_csv_row,
    load_checkpoint_safe as load_checkpoint_safe,
    resume_head_from_checkpoint as resume_head_from_checkpoint,
    save_checkpoint_atomic as save_checkpoint_atomic,
    update_checkpoints_and_early_stopping as update_checkpoints_and_early_stopping,
)
from annolid.segmentation.dino_kpseg.losses import (
    _AP_IOU_THRESHOLDS as _AP_IOU_THRESHOLDS,
    _PCK_DEFAULT_THRESHOLDS as _PCK_DEFAULT_THRESHOLDS,
    _argmax_coords_batched as _argmax_coords_batched,
    _average_precision as _average_precision,
    _canonicalize_lr_gt_instances as _canonicalize_lr_gt_instances,
    _canonicalize_lr_supervision_tensors,
    _compute_lr_regularizer_losses,
    _compute_supervised_losses,
    _coord_loss as _coord_loss,
    _dice_loss as _dice_loss,
    _dice_loss_masked as _dice_loss_masked,
    _ema_update_,
    _forward_kpt_logits,
    _instance_box_targets_from_masks as _instance_box_targets_from_masks,
    _masked_bce_with_logits as _masked_bce_with_logits,
    _masked_focal_bce_with_logits as _masked_focal_bce_with_logits,
    _metric_higher_is_better as _metric_higher_is_better,
    _normalize_metric_name as _normalize_metric_name,
    _oks_from_distance as _oks_from_distance,
    _parse_weight_list as _parse_weight_list,
    _pck_from_summary as _pck_from_summary,
    _resolve_selection_metric as _resolve_selection_metric,
    _soft_argmax_coords as _soft_argmax_coords,
    _soft_argmax_coords_batched as _soft_argmax_coords_batched,
    _soft_argmax_coords_from_logits_batched as _soft_argmax_coords_from_logits_batched,
    _spatial_softmax_from_logits as _spatial_softmax_from_logits,
    _weighted_pck as _weighted_pck,
)
from annolid.segmentation.dino_kpseg.model import (
    DinoKPSEGCheckpointMeta as DinoKPSEGCheckpointMeta,
    freeze_batchnorm_running_stats,
)
from annolid.segmentation.dino_kpseg.schedules import (
    _apply_data_aware_augmentation_defaults as _apply_data_aware_augmentation_defaults,
    _apply_data_aware_lr_regularizer_defaults as _apply_data_aware_lr_regularizer_defaults,
    _apply_data_aware_small_data_profile as _apply_data_aware_small_data_profile,
    _apply_schedule_profile_defaults as _apply_schedule_profile_defaults,
    _canonicalize_head_type as _canonicalize_head_type,
    _compute_no_aug_start_epoch as _compute_no_aug_start_epoch,
    _estimate_swap_ambiguity_frac as _estimate_swap_ambiguity_frac,
    _is_epoch_augment_enabled as _is_epoch_augment_enabled,
    _is_hrnet_protocol_head as _is_hrnet_protocol_head,
    _load_train_config_defaults as _load_train_config_defaults,
    _resolve_dataloader_persistence as _resolve_dataloader_persistence,
    _resolve_dataloader_workers as _resolve_dataloader_workers,
    _resolve_feature_align_dim as _resolve_feature_align_dim,
    _resolve_hrnet_protocol_params as _resolve_hrnet_protocol_params,
    _should_enable_lr_canonicalize as _should_enable_lr_canonicalize,
    apply_auto_safe_mode_caps,
    build_lr_scheduler as build_lr_scheduler,
)
from annolid.segmentation.dino_kpseg.tb_logging import (
    _compute_resize_hw as _compute_resize_hw,
    _draw_loss_curve_image,
    _grid_images as _grid_images,
    _log_example_images as _log_example_images,
    _overlay_keypoints as _overlay_keypoints,
    _pil_to_tensor_rgb as _pil_to_tensor_rgb,
    _sanitize_tb_image_tensor as _sanitize_tb_image_tensor,
    _stack_chw_images_with_padding as _stack_chw_images_with_padding,
    _tb_add_image,
    _tb_add_images as _tb_add_images,
    log_train_batch0_qualitative,
)
from annolid.segmentation.dino_kpseg.train_phases import (
    _PreparedTrainingData as _PreparedTrainingData,
    _TrainingModelBundle as _TrainingModelBundle,
    _log_initial_tensorboard_run_artifacts,
    _prepare_training_dataset,
    _run_training_epoch_loop,
    _setup_training_model_bundle,
)
from annolid.utils.logger import logger


def _prepare_train_batch_tensors(
    batch: Dict[str, Any], device_str: str
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
]:
    feats = batch["feats"].to(device_str, non_blocking=True)
    masks = batch["masks"].to(device_str, non_blocking=True)
    coords = batch.get("coords")
    coord_mask = batch.get("coord_mask")
    valid_mask = batch.get("valid_mask")
    key_padding_mask = batch.get("key_padding_mask")

    if not isinstance(coords, torch.Tensor):
        coords = torch.zeros(
            (int(masks.shape[0]), int(masks.shape[1]), 2),
            dtype=torch.float32,
            device=device_str,
        )
    else:
        coords = coords.to(device_str, non_blocking=True)
    if not isinstance(coord_mask, torch.Tensor):
        coord_mask = torch.zeros(
            (int(masks.shape[0]), int(masks.shape[1])),
            dtype=torch.float32,
            device=device_str,
        )
    else:
        coord_mask = coord_mask.to(device_str, non_blocking=True)
    if not isinstance(valid_mask, torch.Tensor):
        valid_mask = torch.ones(
            (int(masks.shape[0]), 1, int(masks.shape[2]), int(masks.shape[3])),
            dtype=torch.bool,
            device=device_str,
        )
    else:
        valid_mask = valid_mask.to(device_str, non_blocking=True)
    if isinstance(key_padding_mask, torch.Tensor):
        key_padding_mask = key_padding_mask.to(device_str, non_blocking=True)
    else:
        key_padding_mask = None
    return feats, masks, coords, coord_mask, valid_mask, key_padding_mask


def _clip_and_step_optimizer(
    *,
    head: torch.nn.Module,
    opt: torch.optim.Optimizer,
    ema_head: Optional[torch.nn.Module],
    ema_decay: float,
    grad_clip: float,
    epoch: int,
    step_label: str,
) -> Optional[float]:
    grad_norm_val: Optional[float] = None
    if float(grad_clip) > 0.0:
        try:
            gn = torch.nn.utils.clip_grad_norm_(
                head.parameters(), max_norm=float(grad_clip)
            )
            grad_norm_val = float(gn.detach().cpu().item())
        except (RuntimeError, TypeError, ValueError):
            logger.debug(
                "Failed to clip/record gradient norm at epoch=%d (%s)",
                int(epoch),
                step_label,
                exc_info=True,
            )
    opt.step()
    if ema_head is not None:
        _ema_update_(ema_head, head, decay=float(ema_decay))
    opt.zero_grad(set_to_none=True)
    return grad_norm_val


def _sync_epoch_dataset_schedule(
    *,
    epoch: int,
    epochs: int,
    epoch_sched: Dict[str, Any],
    prev_aug_enabled: Optional[bool],
    lr_decay_start_epoch: int,
    train_ds: Any,
    val_ds: Any,
    augment_cfg: DinoKPSEGAugmentConfig,
    tb_writer: SummaryWriter,
) -> bool:
    radius_epoch = float(epoch_sched["radius_epoch"])
    if bool(epoch_sched["radius_updated"]):
        train_ds.radius_px = float(radius_epoch)
        if val_ds is not None:
            val_ds.radius_px = float(radius_epoch)
    tb_writer.add_scalar("train/radius_px", float(radius_epoch), epoch)
    tb_writer.add_scalar(
        "train/coord_loss_weight", float(epoch_sched["coord_weight_train"]), epoch
    )
    tb_writer.add_scalar(
        "train/aux_loss_scale", float(epoch_sched["aux_scale_train"]), epoch
    )
    tb_writer.add_scalar(
        "train/lr_regularizer_scale",
        float(epoch_sched["lr_regularizer_scale_train"]),
        epoch,
    )

    epoch_aug_enabled = bool(epoch_sched["epoch_aug_enabled"])
    if prev_aug_enabled is None or bool(prev_aug_enabled) != bool(epoch_aug_enabled):
        logger.info(
            "Epoch %d/%d schedule phase: augment=%s lr_decay_started=%s",
            epoch,
            int(epochs),
            "on" if epoch_aug_enabled else "off",
            "yes" if int(epoch) >= int(lr_decay_start_epoch) else "no",
        )
    if bool(train_ds.augment.enabled) != bool(epoch_aug_enabled):
        train_ds.augment = DinoKPSEGAugmentConfig(
            enabled=bool(epoch_aug_enabled),
            hflip_prob=float(augment_cfg.hflip_prob),
            degrees=float(augment_cfg.degrees),
            translate=float(augment_cfg.translate),
            scale=float(augment_cfg.scale),
            brightness=float(augment_cfg.brightness),
            contrast=float(augment_cfg.contrast),
            saturation=float(augment_cfg.saturation),
            seed=augment_cfg.seed,
        )
        if augment_cfg.seed is not None:
            train_ds.rng = np.random.default_rng(int(augment_cfg.seed) + int(epoch))
    tb_writer.add_scalar(
        "train/augment_enabled_epoch",
        1.0 if bool(epoch_aug_enabled) else 0.0,
        epoch,
    )
    return bool(epoch_aug_enabled)


def _run_single_train_epoch(
    *,
    epoch: int,
    epochs: int,
    head: torch.nn.Module,
    ema_head: Optional[torch.nn.Module],
    ema_decay: float,
    opt: torch.optim.Optimizer,
    train_loader: Any,
    device_str: str,
    freeze_bn_enabled: bool,
    epoch_sched: Dict[str, Any],
    accumulate: int,
    grad_clip: float,
    patch_size: int,
    kpt_count: int,
    bce_type: str,
    balanced_bce: bool,
    max_pos_weight: float,
    focal_alpha: float,
    focal_gamma: float,
    dice_loss_weight: float,
    coord_loss_type: str,
    inst_loss_weight: float,
    obj_loss_weight: float,
    box_loss_weight: float,
    symmetric_pairs: List[Tuple[int, int]],
    lr_pairs: List[Tuple[int, int]],
    orientation_anchor_idx: List[int],
    lr_pair_margin_px: float,
    lr_side_loss_margin: float,
    lr_canonicalize_enabled: bool,
    log_interval: int,
    tb_writer: SummaryWriter,
) -> Dict[str, Any]:
    train_steps_total = int(len(train_loader))
    coord_weight_train = float(epoch_sched["coord_weight_train"])
    aux_scale_train = float(epoch_sched["aux_scale_train"])
    pair_loss_weight_train = float(epoch_sched["pair_loss_weight_train"])
    side_loss_weight_train = float(epoch_sched["side_loss_weight_train"])

    head.train()
    if bool(freeze_bn_enabled):
        freeze_batchnorm_running_stats(head)
    if epoch_sched["warmup_lr"] is not None:
        warm_lr = float(epoch_sched["warmup_lr"])
        for pg in opt.param_groups:
            pg["lr"] = float(warm_lr)

    t0 = time.time()
    train_loss = 0.0
    train_loss_total = 0.0
    n_train = 0
    batch_dice_sum = 0.0
    batch_dice_count = 0
    dice_loss_sum = 0.0
    dice_terms_count = 0
    coord_loss_sum = 0.0
    coord_terms_count = 0
    pair_overlap_sum = 0.0
    pair_margin_sum = 0.0
    pair_terms_count = 0
    side_loss_sum = 0.0
    side_terms_count = 0
    lr_canonical_swaps_train = 0
    grad_norm_sum = 0.0
    grad_norm_steps = 0
    oom_train_batches = 0
    opt.zero_grad(set_to_none=True)

    for batch in train_loader:
        try:
            feats, masks, coords, coord_mask, valid_mask, key_padding_mask = (
                _prepare_train_batch_tensors(batch, device_str)
            )
        except RuntimeError as exc:
            if _is_oom_error(exc):
                oom_train_batches += 1
                _clear_device_cache(device_str)
                opt.zero_grad(set_to_none=True)
                logger.warning(
                    "OOM while moving train batch to %s at epoch=%d step=%d; "
                    "skipping batch (count=%d).",
                    str(device_str),
                    int(epoch),
                    int(n_train + 1),
                    int(oom_train_batches),
                )
                continue
            raise

        if lr_canonicalize_enabled:
            masks, coords, coord_mask, n_swaps_batch = (
                _canonicalize_lr_supervision_tensors(
                    masks=masks,
                    coords=coords,
                    coord_mask=coord_mask,
                    lr_pairs=lr_pairs,
                    orientation_anchor_idx=orientation_anchor_idx,
                    min_side_diff_px=1.0,
                )
            )
            lr_canonical_swaps_train += int(n_swaps_batch)

        try:
            logits_raw, pred_all = _forward_kpt_logits(
                head=head,
                feats=feats,
                key_padding_mask=key_padding_mask,
            )
            loss_outputs = _compute_supervised_losses(
                logits=logits_raw,
                pred_all=pred_all,
                masks=masks,
                valid_mask=valid_mask,
                coords=coords,
                coord_mask=coord_mask,
                patch_size=int(patch_size),
                bce_type=str(bce_type),
                balanced_bce=bool(balanced_bce),
                max_pos_weight=float(max_pos_weight),
                focal_alpha=float(focal_alpha),
                focal_gamma=float(focal_gamma),
                dice_loss_weight=float(dice_loss_weight),
                coord_weight=float(coord_weight_train),
                coord_loss_type=str(coord_loss_type),
                aux_scale=float(aux_scale_train),
                inst_loss_weight=float(inst_loss_weight),
                obj_loss_weight=float(obj_loss_weight),
                box_loss_weight=float(box_loss_weight),
            )
            logits = loss_outputs["logits"]
            probs = loss_outputs["probs"]
            loss_base = loss_outputs["loss_base"]
            loss = loss_outputs["loss_total"]
            dice_loss = loss_outputs["dice_loss"]
            coord_loss = loss_outputs["coord_loss"]
        except RuntimeError as exc:
            if _is_oom_error(exc):
                oom_train_batches += 1
                _clear_device_cache(device_str)
                opt.zero_grad(set_to_none=True)
                logger.warning(
                    "OOM in train forward/loss at epoch=%d step=%d; "
                    "skipping batch (count=%d).",
                    int(epoch),
                    int(n_train + 1),
                    int(oom_train_batches),
                )
                continue
            raise

        pair_overlap, pair_margin, side_loss = _compute_lr_regularizer_losses(
            logits=logits,
            valid_mask=valid_mask,
            coord_mask=coord_mask,
            patch_size=int(patch_size),
            kpt_count=int(kpt_count),
            symmetric_pairs=symmetric_pairs,
            pair_loss_weight=float(pair_loss_weight_train),
            lr_pair_margin_px=float(lr_pair_margin_px),
            lr_pairs=lr_pairs,
            orientation_anchor_idx=orientation_anchor_idx,
            side_loss_weight=float(side_loss_weight_train),
            lr_side_loss_margin=float(lr_side_loss_margin),
        )
        if pair_overlap is not None and pair_margin is not None:
            loss = loss + float(pair_loss_weight_train) * (pair_overlap + pair_margin)
        if side_loss is not None:
            loss = loss + float(side_loss_weight_train) * side_loss

        if not torch.isfinite(loss.detach()).item():
            logger.warning(
                "Skipping non-finite loss at epoch=%d step=%d",
                int(epoch),
                int(n_train + 1),
            )
            opt.zero_grad(set_to_none=True)
            continue
        try:
            (loss / float(accumulate)).backward()
        except RuntimeError as exc:
            if _is_oom_error(exc):
                oom_train_batches += 1
                _clear_device_cache(device_str)
                opt.zero_grad(set_to_none=True)
                logger.warning(
                    "OOM in train backward at epoch=%d step=%d; "
                    "skipping batch (count=%d).",
                    int(epoch),
                    int(n_train + 1),
                    int(oom_train_batches),
                )
                continue
            raise

        n_train += 1
        if (n_train % int(accumulate)) == 0:
            gn_val = _clip_and_step_optimizer(
                head=head,
                opt=opt,
                ema_head=ema_head,
                ema_decay=ema_decay,
                grad_clip=grad_clip,
                epoch=epoch,
                step_label=f"step={n_train}",
            )
            if gn_val is not None:
                grad_norm_sum += gn_val
                grad_norm_steps += 1

        train_loss += float(loss_base.detach().cpu().item())
        train_loss_total += float(loss.detach().cpu().item())
        if dice_loss is not None:
            dice_loss_sum += float(dice_loss.detach().cpu().item())
            dice_terms_count += 1
        if coord_loss is not None:
            coord_loss_sum += float(coord_loss.detach().cpu().item())
            coord_terms_count += 1
        if pair_overlap is not None:
            pair_overlap_sum += float(pair_overlap.detach().cpu().item())
            pair_margin_sum += (
                float(pair_margin.detach().cpu().item())
                if pair_margin is not None
                else 0.0
            )
            pair_terms_count += 1
        if side_loss is not None:
            side_loss_sum += float(side_loss.detach().cpu().item())
            side_terms_count += 1

        if n_train == 1:
            image_batch = batch.get("image") if isinstance(batch, dict) else None
            batch_dice_sum += log_train_batch0_qualitative(
                tb_writer,
                epoch=int(epoch),
                logits=logits,
                probs=probs,
                masks=masks,
                image_batch=image_batch,
            )
            batch_dice_count += 1
        if log_interval > 0 and (
            (n_train % int(log_interval)) == 0 or int(n_train) == int(train_steps_total)
        ):
            elapsed_train = max(1e-6, float(time.time() - t0))
            steps_per_s = float(n_train) / elapsed_train
            logger.info(
                "Epoch %d/%d - train step %d/%d (%.1f%%) "
                "base_loss=%.6f total_loss=%.6f speed=%.2f steps/s",
                epoch,
                epochs,
                n_train,
                train_steps_total,
                (100.0 * float(n_train) / max(1.0, float(train_steps_total))),
                (train_loss / max(1, n_train)),
                (train_loss_total / max(1, n_train)),
                steps_per_s,
            )

    if int(n_train) % int(accumulate) != 0:
        gn_val = _clip_and_step_optimizer(
            head=head,
            opt=opt,
            ema_head=ema_head,
            ema_decay=ema_decay,
            grad_clip=grad_clip,
            epoch=epoch,
            step_label="leftover",
        )
        if gn_val is not None:
            grad_norm_sum += gn_val
            grad_norm_steps += 1

    if int(n_train) <= 0:
        raise RuntimeError(
            "No train batches completed in this epoch. "
            "This often indicates OOM or malformed samples; "
            "try reducing --batch, --short-side, or --workers."
        )
    train_loss /= max(1, n_train)
    train_loss_total /= max(1, n_train)
    tb_writer.add_scalar("train/oom_batches_skipped", float(oom_train_batches), epoch)
    tb_writer.add_scalar(
        "train/lr_canonical_swaps", float(lr_canonical_swaps_train), epoch
    )
    if grad_norm_steps:
        tb_writer.add_scalar(
            "train/grad_norm", grad_norm_sum / max(1, grad_norm_steps), epoch
        )
    try:
        tb_writer.add_scalar(
            "train/lr", float(opt.param_groups[0].get("lr", 0.0)), epoch
        )
    except (IndexError, KeyError, RuntimeError, TypeError, ValueError):
        logger.debug(
            "Failed to log train/lr scalar at epoch=%d",
            int(epoch),
            exc_info=True,
        )
    return {
        "t0": t0,
        "train_loss": train_loss,
        "train_loss_total": train_loss_total,
        "batch_dice_sum": batch_dice_sum,
        "batch_dice_count": batch_dice_count,
        "dice_loss_sum": dice_loss_sum,
        "dice_terms_count": dice_terms_count,
        "coord_loss_sum": coord_loss_sum,
        "coord_terms_count": coord_terms_count,
        "pair_overlap_sum": pair_overlap_sum,
        "pair_margin_sum": pair_margin_sum,
        "pair_terms_count": pair_terms_count,
        "side_loss_sum": side_loss_sum,
        "side_terms_count": side_terms_count,
    }


def _log_epoch_train_loss_scalars(
    tb_writer: SummaryWriter, *, epoch: int, train_metrics: Dict[str, Any]
) -> None:
    tb_writer.add_scalar("loss/train_base", float(train_metrics["train_loss"]), epoch)
    tb_writer.add_scalar("loss/train", float(train_metrics["train_loss_total"]), epoch)
    if train_metrics["dice_terms_count"]:
        tb_writer.add_scalar(
            "loss/dice",
            float(train_metrics["dice_loss_sum"])
            / max(1, int(train_metrics["dice_terms_count"])),
            epoch,
        )
    if train_metrics["coord_terms_count"]:
        tb_writer.add_scalar(
            "loss/coord",
            float(train_metrics["coord_loss_sum"])
            / max(1, int(train_metrics["coord_terms_count"])),
            epoch,
        )
    if train_metrics["pair_terms_count"]:
        denom = max(1, int(train_metrics["pair_terms_count"]))
        tb_writer.add_scalar(
            "loss/pair_overlap", float(train_metrics["pair_overlap_sum"]) / denom, epoch
        )
        tb_writer.add_scalar(
            "loss/pair_margin", float(train_metrics["pair_margin_sum"]) / denom, epoch
        )
    if train_metrics["side_terms_count"]:
        tb_writer.add_scalar(
            "loss/lr_side",
            float(train_metrics["side_loss_sum"])
            / max(1, int(train_metrics["side_terms_count"])),
            epoch,
        )


def _advance_scheduler_and_cleanup_mps(
    *,
    scheduler: Any,
    epoch: int,
    lr_decay_start_epoch: int,
    device_str: str,
) -> None:
    if scheduler is not None and int(epoch) >= int(lr_decay_start_epoch):
        try:
            scheduler.step()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            logger.debug(
                "Failed to step LR scheduler at epoch=%d",
                int(epoch),
                exc_info=True,
            )
    if device_str == "mps":
        try:
            torch.mps.synchronize()
            torch.mps.empty_cache()
        except (AttributeError, RuntimeError):
            logger.debug(
                "Failed to clear MPS cache after epoch=%d",
                int(epoch),
                exc_info=True,
            )
        try:
            gc.collect()
        except (OSError, RuntimeError):
            logger.debug(
                "gc.collect() failed after MPS epoch=%d",
                int(epoch),
                exc_info=True,
            )


def train(
    *,
    data_yaml: Path,
    data_format: str = "auto",
    output_dir: Path,
    model_name: str,
    short_side: int,
    layers: Tuple[int, ...],
    feature_merge: str = dino_defaults.FEATURE_MERGE,
    feature_align_dim: object = dino_defaults.FEATURE_ALIGN_DIM,
    radius_px: float,
    mask_type: str = dino_defaults.MASK_TYPE,
    heatmap_sigma_px: Optional[float] = None,
    instance_mode: str = dino_defaults.INSTANCE_MODE,
    bbox_scale: float = dino_defaults.BBOX_SCALE,
    hidden_dim: int,
    lr: float,
    epochs: int,
    threshold: float,
    batch_size: int = dino_defaults.BATCH,
    accumulate: int = 1,
    grad_clip: float = 1.0,
    balanced_bce: bool = True,
    max_pos_weight: float = 50.0,
    cos_lr: bool = True,
    warmup_epochs: int = 3,
    lr_final_frac: float = 0.01,
    flat_epoch: int = dino_defaults.FLAT_EPOCH,
    device: Optional[str] = None,
    cache_features: bool = True,
    augment: Optional[DinoKPSEGAugmentConfig] = None,
    aug_start_epoch: int = dino_defaults.AUG_START_EPOCH,
    aug_stop_epoch: int = dino_defaults.AUG_STOP_EPOCH,
    no_aug_epoch: int = dino_defaults.NO_AUG_EPOCH,
    schedule_profile: str = dino_defaults.SCHEDULE_PROFILE,
    early_stop_patience: int = dino_defaults.EARLY_STOP_PATIENCE,
    early_stop_min_delta: float = dino_defaults.EARLY_STOP_MIN_DELTA,
    early_stop_min_epochs: int = dino_defaults.EARLY_STOP_MIN_EPOCHS,
    best_metric: str = dino_defaults.BEST_METRIC,
    early_stop_metric: Optional[str] = None,
    pck_weighted_weights: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    tb_add_graph: bool = False,
    bce_type: str = dino_defaults.BCE_TYPE,
    focal_alpha: float = dino_defaults.FOCAL_ALPHA,
    focal_gamma: float = dino_defaults.FOCAL_GAMMA,
    coord_warmup_epochs: int = dino_defaults.COORD_WARMUP_EPOCHS,
    radius_schedule: str = dino_defaults.RADIUS_SCHEDULE,
    radius_start_px: Optional[float] = dino_defaults.RADIUS_START_PX,
    radius_end_px: Optional[float] = dino_defaults.RADIUS_END_PX,
    overfit_n: int = 0,
    seed: Optional[int] = None,
    tb_projector: bool = dino_defaults.TB_PROJECTOR,
    tb_projector_split: str = dino_defaults.TB_PROJECTOR_SPLIT,
    tb_projector_max_images: int = dino_defaults.TB_PROJECTOR_MAX_IMAGES,
    tb_projector_max_patches: int = dino_defaults.TB_PROJECTOR_MAX_PATCHES,
    tb_projector_per_image_per_keypoint: int = dino_defaults.TB_PROJECTOR_PER_IMAGE_PER_KEYPOINT,
    tb_projector_pos_threshold: float = dino_defaults.TB_PROJECTOR_POS_THRESHOLD,
    tb_projector_crop_px: int = dino_defaults.TB_PROJECTOR_CROP_PX,
    tb_projector_sprite_border_px: int = dino_defaults.TB_PROJECTOR_SPRITE_BORDER_PX,
    tb_projector_add_negatives: bool = dino_defaults.TB_PROJECTOR_ADD_NEGATIVES,
    tb_projector_neg_threshold: float = dino_defaults.TB_PROJECTOR_NEG_THRESHOLD,
    tb_projector_negatives_per_image: int = dino_defaults.TB_PROJECTOR_NEGATIVES_PER_IMAGE,
    head_type: str = dino_defaults.HEAD_TYPE,
    attn_heads: int = dino_defaults.ATTN_HEADS,
    attn_layers: int = dino_defaults.ATTN_LAYERS,
    dice_loss_weight: float = dino_defaults.DICE_LOSS_WEIGHT,
    coord_loss_weight: float = dino_defaults.COORD_LOSS_WEIGHT,
    coord_loss_type: str = dino_defaults.COORD_LOSS_TYPE,
    obj_loss_weight: float = dino_defaults.OBJ_LOSS_WEIGHT,
    box_loss_weight: float = dino_defaults.BOX_LOSS_WEIGHT,
    inst_loss_weight: float = dino_defaults.INST_LOSS_WEIGHT,
    multitask_aux_warmup_epochs: int = dino_defaults.MULTITASK_AUX_WARMUP_EPOCHS,
    use_ema: bool = dino_defaults.USE_EMA,
    ema_decay: float = dino_defaults.EMA_DECAY,
    lr_pair_loss_weight: float = dino_defaults.LR_PAIR_LOSS_WEIGHT,
    lr_pair_margin_px: float = dino_defaults.LR_PAIR_MARGIN_PX,
    lr_side_loss_weight: float = dino_defaults.LR_SIDE_LOSS_WEIGHT,
    lr_side_loss_margin: float = dino_defaults.LR_SIDE_LOSS_MARGIN,
    lr_canonicalize: Optional[bool] = None,
    change_matcher: bool = dino_defaults.AGGRESSIVE_S_CHANGE_MATCHER,
    matcher_change_epoch: int = dino_defaults.AGGRESSIVE_S_MATCHER_CHANGE_EPOCH,
    iou_order_alpha: float = dino_defaults.AGGRESSIVE_S_IOU_ORDER_ALPHA,
    log_every_steps: int = 100,
    dataloader_workers: int = 0,
    max_cpu_threads: int = 8,
    max_interop_threads: int = 1,
    auto_safe_mode: bool = False,
    freeze_bn: Optional[bool] = None,
) -> Path:
    if seed is not None:
        _set_global_seed(int(seed))

    feature_merge = str(feature_merge or "concat").strip().lower()
    if feature_merge not in {"concat", "mean", "max"}:
        raise ValueError(
            f"Unsupported feature_merge: {feature_merge!r} (expected concat/mean/max)"
        )

    auto_safe_mode = bool(auto_safe_mode)
    if auto_safe_mode:
        (
            batch_size,
            short_side,
            dataloader_workers,
            max_cpu_threads,
            max_interop_threads,
        ) = apply_auto_safe_mode_caps(
            device=device,
            batch_size=int(batch_size),
            short_side=int(short_side),
            dataloader_workers=int(dataloader_workers),
            max_cpu_threads=int(max_cpu_threads),
            max_interop_threads=int(max_interop_threads),
        )
        tb_add_graph = False
        tb_projector = False

    schedule_profile_norm = str(schedule_profile or "baseline").strip().lower()
    flat_epoch = max(0, int(flat_epoch))
    aug_start_epoch = max(1, int(aug_start_epoch))
    aug_stop_epoch = max(0, int(aug_stop_epoch))
    no_aug_epoch = max(0, int(no_aug_epoch))
    matcher_change_epoch = max(0, int(matcher_change_epoch))
    iou_order_alpha = float(iou_order_alpha)
    if iou_order_alpha <= 0:
        iou_order_alpha = float(dino_defaults.AGGRESSIVE_S_IOU_ORDER_ALPHA)
    if bool(change_matcher):
        logger.info(
            "DinoKPSEG matcher knobs are recorded as metadata only "
            "(change_matcher=%s, matcher_change_epoch=%d, iou_order_alpha=%.3f). "
            "They are currently not applied by this head-only trainer.",
            bool(change_matcher),
            int(matcher_change_epoch),
            float(iou_order_alpha),
        )
    overfit_n = max(0, int(overfit_n))

    prep = _prepare_training_dataset(
        data_yaml=Path(data_yaml),
        data_format=str(data_format or "auto"),
        output_dir=output_dir,
        model_name=model_name,
        short_side=short_side,
        layers=layers,
        feature_merge=feature_merge,
        feature_align_dim=feature_align_dim,
        radius_px=radius_px,
        mask_type=mask_type,
        heatmap_sigma_px=heatmap_sigma_px,
        instance_mode=instance_mode,
        bbox_scale=bbox_scale,
        hidden_dim=hidden_dim,
        lr=float(lr),
        head_type=str(head_type),
        early_stop_patience=int(early_stop_patience),
        coord_warmup_epochs=int(coord_warmup_epochs),
        lr_pair_loss_weight=float(lr_pair_loss_weight),
        lr_side_loss_weight=float(lr_side_loss_weight),
        device=device,
        cache_features=bool(cache_features),
        augment=augment,
        overfit_n=overfit_n,
        seed=seed,
        dataloader_workers=int(dataloader_workers),
        max_cpu_threads=int(max_cpu_threads),
        max_interop_threads=int(max_interop_threads),
    )

    bundle = _setup_training_model_bundle(
        prep=prep,
        model_name=model_name,
        short_side=short_side,
        layers=layers,
        feature_merge=feature_merge,
        radius_px=radius_px,
        threshold=threshold,
        hidden_dim=hidden_dim,
        epochs=int(epochs),
        cos_lr=bool(cos_lr),
        warmup_epochs=int(warmup_epochs),
        flat_epoch=int(flat_epoch),
        lr_final_frac=float(lr_final_frac),
        attn_heads=int(attn_heads),
        attn_layers=int(attn_layers),
        use_ema=bool(use_ema),
        ema_decay=float(ema_decay),
        lr_canonicalize=lr_canonicalize,
        freeze_bn=freeze_bn,
    )

    weights_dir = output_dir / "weights"
    _ensure_dir(weights_dir)
    csv_path = output_dir / "results.csv"
    tb_dir = output_dir / "tensorboard"
    _ensure_dir(tb_dir)

    args_text = build_training_args_yaml_text(
        data_yaml=Path(data_yaml),
        source_yaml=prep.source_yaml,
        output_dir=output_dir,
        data_format_norm=prep.data_format_norm,
        swap_ambiguity_frac=prep.swap_ambiguity_frac,
        model_name=model_name,
        short_side=short_side,
        layers=layers,
        feature_merge=feature_merge,
        feature_align_dim=int(prep.feature_align_dim),
        radius_px=radius_px,
        radius_schedule=radius_schedule,
        radius_start_px=radius_start_px,
        radius_end_px=radius_end_px,
        mask_type=mask_type,
        heatmap_sigma_px=heatmap_sigma_px,
        instance_mode=instance_mode,
        bbox_scale=bbox_scale,
        head_type_norm=bundle.head_type_norm,
        attn_heads=attn_heads,
        attn_layers=attn_layers,
        hidden_dim=hidden_dim,
        bce_type=bce_type,
        focal_alpha=focal_alpha,
        focal_gamma=focal_gamma,
        lr=bundle.lr,
        batch_size=batch_size,
        accumulate=accumulate,
        grad_clip=grad_clip,
        balanced_bce=balanced_bce,
        max_pos_weight=max_pos_weight,
        cos_lr=cos_lr,
        warmup_epochs=bundle.warmup_epochs,
        flat_epoch=flat_epoch,
        lr_decay_start_epoch=bundle.lr_decay_start_epoch,
        scheduler_name=bundle.scheduler_name,
        lr_final_frac=bundle.lr_final_frac,
        epochs=bundle.epochs,
        schedule_profile_norm=schedule_profile_norm,
        threshold=threshold,
        early_stop_patience=prep.early_stop_patience,
        early_stop_min_delta=early_stop_min_delta,
        early_stop_min_epochs=early_stop_min_epochs,
        best_metric=best_metric,
        early_stop_metric=early_stop_metric,
        pck_weighted_weights=pck_weighted_weights,
        coord_warmup_epochs=prep.coord_warmup_epochs,
        overfit_n=overfit_n,
        seed=seed,
        tb_add_graph=tb_add_graph,
        tb_projector=tb_projector,
        tb_projector_split=tb_projector_split,
        tb_projector_max_images=tb_projector_max_images,
        tb_projector_max_patches=tb_projector_max_patches,
        tb_projector_per_image_per_keypoint=tb_projector_per_image_per_keypoint,
        tb_projector_pos_threshold=tb_projector_pos_threshold,
        tb_projector_crop_px=tb_projector_crop_px,
        tb_projector_sprite_border_px=tb_projector_sprite_border_px,
        tb_projector_add_negatives=tb_projector_add_negatives,
        tb_projector_neg_threshold=tb_projector_neg_threshold,
        tb_projector_negatives_per_image=tb_projector_negatives_per_image,
        dice_loss_weight=dice_loss_weight,
        coord_loss_weight=coord_loss_weight,
        coord_loss_type=coord_loss_type,
        obj_loss_weight=obj_loss_weight,
        box_loss_weight=box_loss_weight,
        inst_loss_weight=inst_loss_weight,
        multitask_aux_warmup_epochs=multitask_aux_warmup_epochs,
        ema_enabled=bundle.ema_enabled,
        ema_decay=bundle.ema_decay,
        lr_pair_loss_weight=prep.lr_pair_loss_weight,
        lr_pair_margin_px=lr_pair_margin_px,
        lr_side_loss_weight=prep.lr_side_loss_weight,
        lr_side_loss_margin=lr_side_loss_margin,
        lr_canonicalize_enabled=bundle.lr_canonicalize_enabled,
        log_every_steps=log_every_steps,
        dataloader_workers=dataloader_workers,
        max_cpu_threads=max_cpu_threads,
        max_interop_threads=max_interop_threads,
        auto_safe_mode=auto_safe_mode,
        freeze_bn_enabled=bundle.freeze_bn_enabled,
        augment_cfg=prep.augment_cfg,
        aug_start_epoch=aug_start_epoch,
        aug_stop_epoch=aug_stop_epoch,
        no_aug_epoch=no_aug_epoch,
        change_matcher=change_matcher,
        matcher_change_epoch=matcher_change_epoch,
        iou_order_alpha=iou_order_alpha,
    )
    write_run_config_and_dataset_snapshot(
        output_dir=output_dir,
        source_yaml=prep.source_yaml,
        args_text=args_text,
    )

    pck_thresholds = (2.0, 4.0, 8.0, 16.0)
    kpt_oks_sigmas = default_oks_sigmas(
        kpt_count=int(prep.kpt_count),
        keypoint_names=list(prep.keypoint_names) if prep.keypoint_names else None,
    )

    batch_size = max(1, int(batch_size))
    accumulate = max(1, int(accumulate))
    log_interval = max(0, int(log_every_steps))
    patch_size = int(prep.extractor.patch_size)

    train_loader, val_loader, train_workers, val_workers, pin_memory = (
        build_pose_dataloaders(
            train_ds=prep.train_ds,
            val_ds=prep.val_ds,
            batch_size=batch_size,
            patch_size=patch_size,
            dataloader_workers=int(dataloader_workers),
            configured_threads=int(prep.configured_threads),
            radius_schedule=str(radius_schedule or "none"),
            augment_enabled=bool(prep.augment_cfg.enabled),
            aug_start_epoch=int(aug_start_epoch),
            aug_stop_epoch=int(aug_stop_epoch),
            no_aug_epoch=int(no_aug_epoch),
            device_str=prep.device_str,
        )
    )
    logger.info(
        "DataLoader runtime: train_workers=%d val_workers=%d pin_memory=%s",
        int(train_workers),
        int(val_workers),
        bool(pin_memory),
    )

    ckpt_manager = create_checkpoint_manager(
        weights_dir=weights_dir,
        best_metric=best_metric,
        early_stop_metric=early_stop_metric,
        has_val_split=(val_loader is not None),
        early_stop_patience=prep.early_stop_patience,
        early_stop_min_delta=early_stop_min_delta,
        early_stop_min_epochs=early_stop_min_epochs,
    )

    tb_writer = SummaryWriter(str(tb_dir))
    try:
        tb_seed = _log_initial_tensorboard_run_artifacts(
            tb_writer,
            prep=prep,
            bundle=bundle,
            ckpt_manager=ckpt_manager,
            data_yaml=Path(data_yaml),
            output_dir=output_dir,
            tb_dir=tb_dir,
            model_name=model_name,
            short_side=short_side,
            patch_size=patch_size,
            layers=layers,
            feature_merge=feature_merge,
            radius_px=radius_px,
            mask_type=mask_type,
            bce_type=bce_type,
            focal_alpha=focal_alpha,
            focal_gamma=focal_gamma,
            radius_schedule=radius_schedule,
            radius_start_px=radius_start_px,
            radius_end_px=radius_end_px,
            schedule_profile_norm=schedule_profile_norm,
            flat_epoch=flat_epoch,
            aug_start_epoch=aug_start_epoch,
            aug_stop_epoch=aug_stop_epoch,
            no_aug_epoch=no_aug_epoch,
            change_matcher=change_matcher,
            matcher_change_epoch=matcher_change_epoch,
            iou_order_alpha=iou_order_alpha,
            overfit_n=overfit_n,
            seed=seed,
            heatmap_sigma_px=heatmap_sigma_px,
            instance_mode=instance_mode,
            bbox_scale=bbox_scale,
            pck_thresholds=pck_thresholds,
            pck_weighted_weights=pck_weighted_weights,
            tb_add_graph=tb_add_graph,
            tb_projector=tb_projector,
            tb_projector_split=tb_projector_split,
            tb_projector_max_images=tb_projector_max_images,
            tb_projector_max_patches=tb_projector_max_patches,
            tb_projector_per_image_per_keypoint=tb_projector_per_image_per_keypoint,
            tb_projector_pos_threshold=tb_projector_pos_threshold,
            tb_projector_add_negatives=tb_projector_add_negatives,
            tb_projector_neg_threshold=tb_projector_neg_threshold,
            tb_projector_negatives_per_image=tb_projector_negatives_per_image,
            tb_projector_crop_px=tb_projector_crop_px,
            tb_projector_sprite_border_px=tb_projector_sprite_border_px,
            dataloader_workers=dataloader_workers,
            max_cpu_threads=max_cpu_threads,
            max_interop_threads=max_interop_threads,
            auto_safe_mode=auto_safe_mode,
            attn_heads=attn_heads,
            attn_layers=attn_layers,
            dice_loss_weight=dice_loss_weight,
            coord_loss_weight=coord_loss_weight,
            coord_loss_type=coord_loss_type,
            obj_loss_weight=obj_loss_weight,
            box_loss_weight=box_loss_weight,
            inst_loss_weight=inst_loss_weight,
            multitask_aux_warmup_epochs=multitask_aux_warmup_epochs,
            lr_pair_margin_px=lr_pair_margin_px,
            lr_side_loss_margin=lr_side_loss_margin,
        )
        _run_training_epoch_loop(
            prep=prep,
            bundle=bundle,
            ckpt_manager=ckpt_manager,
            train_loader=train_loader,
            val_loader=val_loader,
            csv_path=csv_path,
            tb_dir=tb_dir,
            tb_writer=tb_writer,
            tb_seed=tb_seed,
            patch_size=patch_size,
            radius_px=radius_px,
            radius_schedule=radius_schedule,
            radius_start_px=radius_start_px,
            radius_end_px=radius_end_px,
            threshold=threshold,
            accumulate=accumulate,
            grad_clip=grad_clip,
            bce_type=bce_type,
            balanced_bce=balanced_bce,
            max_pos_weight=max_pos_weight,
            focal_alpha=focal_alpha,
            focal_gamma=focal_gamma,
            dice_loss_weight=dice_loss_weight,
            coord_loss_weight=coord_loss_weight,
            coord_loss_type=coord_loss_type,
            inst_loss_weight=inst_loss_weight,
            obj_loss_weight=obj_loss_weight,
            box_loss_weight=box_loss_weight,
            multitask_aux_warmup_epochs=multitask_aux_warmup_epochs,
            lr_pair_margin_px=lr_pair_margin_px,
            lr_side_loss_margin=lr_side_loss_margin,
            aug_start_epoch=aug_start_epoch,
            aug_stop_epoch=aug_stop_epoch,
            no_aug_epoch=no_aug_epoch,
            pck_thresholds=pck_thresholds,
            pck_weighted_weights=pck_weighted_weights,
            kpt_oks_sigmas=kpt_oks_sigmas,
            log_interval=log_interval,
            tb_projector=tb_projector,
            tb_projector_max_images=tb_projector_max_images,
            tb_projector_max_patches=tb_projector_max_patches,
            tb_projector_per_image_per_keypoint=tb_projector_per_image_per_keypoint,
            tb_projector_pos_threshold=tb_projector_pos_threshold,
            tb_projector_add_negatives=tb_projector_add_negatives,
            tb_projector_neg_threshold=tb_projector_neg_threshold,
            tb_projector_negatives_per_image=tb_projector_negatives_per_image,
            tb_projector_crop_px=tb_projector_crop_px,
            tb_projector_sprite_border_px=tb_projector_sprite_border_px,
            sync_epoch_schedule_fn=_sync_epoch_dataset_schedule,
            run_single_epoch_fn=_run_single_train_epoch,
            log_epoch_train_scalars_fn=_log_epoch_train_loss_scalars,
            advance_scheduler_fn=_advance_scheduler_and_cleanup_mps,
        )

        # Persist a "YOLO-like" loss curve image in TensorBoard (no matplotlib).
        curve = _draw_loss_curve_image(csv_path)
        if curve is not None:
            _tb_add_image(tb_writer, "plots/loss_curve", curve, int(bundle.epochs))
    finally:
        tb_writer.flush()
        tb_writer.close()

    return ckpt_manager.best_path


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
