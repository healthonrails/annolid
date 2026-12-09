"""Validation evaluation loop, pose metric aggregation, and safe checkpoint management.

Centralizes epoch validation under ``torch.inference_mode()``, OKS/AP/PCK/IoU
metric aggregation, results CSV formatting, atomic checkpoint saving, safe
checkpoint loading/resuming via :func:`annolid.utils.safe_torch_load.safe_torch_load`,
and best-model / early-stopping state tracking for
:mod:`annolid.segmentation.dino_kpseg.train`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from annolid.segmentation.dino_kpseg.data_setup import (
    clear_device_cache,
    is_oom_error,
)
from annolid.segmentation.dino_kpseg.eval import (
    DinoKPSEGEvalAccumulator,
    _collect_gt_candidates,
    _min_error_and_scale_px,
    _min_error_px,
    oks_from_error,
)
from annolid.segmentation.dino_kpseg.losses import (
    AP_IOU_THRESHOLDS,
    argmax_coords_batched,
    average_precision,
    canonicalize_lr_gt_instances,
    canonicalize_lr_supervision_tensors,
    compute_supervised_losses,
    forward_kpt_logits,
    metric_higher_is_better,
    normalize_metric_name,
    oks_from_distance,
    resolve_selection_metric,
)
from annolid.segmentation.dino_kpseg.model import (
    DinoKPSEGCheckpointMeta,
    checkpoint_pack,
)
from annolid.segmentation.dino_kpseg.tb_logging import overlay_keypoints
from annolid.utils.logger import logger
from annolid.utils.safe_torch_load import safe_torch_load

__all__ = [
    "CheckpointManager",
    "RESULTS_CSV_FIELDNAMES",
    "ValidationResult",
    "aggregate_pose_ap_metrics",
    "create_checkpoint_manager",
    "evaluate_validation_epoch",
    "extract_image_hw",
    "format_results_csv_row",
    "load_checkpoint_safe",
    "resume_head_from_checkpoint",
    "save_checkpoint_atomic",
    "update_checkpoints_and_early_stopping",
]

RESULTS_CSV_FIELDNAMES: Tuple[str, ...] = (
    "epoch",
    "train_loss",
    "val_loss",
    "metrics/precision(P)",
    "metrics/recall(P)",
    "metrics/mAP50(P)",
    "metrics/mAP50-95(P)",
    "metrics/pck@2px",
    "metrics/pck@4px",
    "metrics/pck@8px",
    "metrics/pck@16px",
    "metrics/swap_rate",
    "seconds",
)


@dataclass
class ValidationResult:
    """Aggregated outputs of a single DinoKPSEG validation epoch."""

    val_loss: Optional[float]
    dice: torch.Tensor
    iou: torch.Tensor
    dice_mean: float
    iou_mean: float
    precision_mean: float
    recall_mean: float
    peak_dist_px_mean: float
    valid_kpt: torch.Tensor
    coord_err_sum: torch.Tensor
    coord_err_count: torch.Tensor
    map50: float
    map5095: float
    precision_pose_mean: float
    recall_pose_mean: float
    pck_summary: Optional[Dict[str, Any]]
    pck_vals: Dict[str, Any]
    swap_rate: Optional[float]
    error_samples: List[Tuple[float, torch.Tensor]]
    pred_overlays: List[torch.Tensor]
    oom_val_batches: int
    lr_canonical_swaps_val: int
    lr_canonical_swaps_gt: int


@dataclass
class CheckpointManager:
    """Tracks best-checkpoint selection and early-stopping patience across epochs."""

    best_path: Path
    last_path: Path
    desired_best_metric: str
    best_higher_is_better: bool
    best_metric_value: float
    desired_early_stop_metric: str
    early_stop_higher_is_better: bool
    early_stop_enabled: bool
    patience: int
    min_epochs: int
    min_delta: float
    best_metric_for_stop: float
    bad_epochs: int = 0

    def update_epoch(
        self,
        *,
        epoch: int,
        head: torch.nn.Module,
        ema_head: Optional[torch.nn.Module],
        meta: DinoKPSEGCheckpointMeta,
        train_loss_total: float,
        val_loss: Optional[float],
        pck_vals: Dict[str, object],
        pck_weighted_weights: Sequence[float],
        tb_writer: Optional[Any] = None,
    ) -> Tuple[bool, Optional[str], float, float]:
        """Persist epoch checkpoints and evaluate early-stopping state."""
        return update_checkpoints_and_early_stopping(
            self,
            epoch=epoch,
            head=head,
            ema_head=ema_head,
            meta=meta,
            train_loss_total=train_loss_total,
            val_loss=val_loss,
            pck_vals=pck_vals,
            pck_weighted_weights=pck_weighted_weights,
            tb_writer=tb_writer,
        )


def extract_image_hw(value: object, batch_index: int) -> Optional[Tuple[int, int]]:
    """Extract ``(height, width)`` for ``batch_index`` from collated ``image_hw`` metadata."""
    bi = int(batch_index)
    if isinstance(value, list):
        if bi < 0 or bi >= len(value):
            return None
        item = value[bi]
        if isinstance(item, (list, tuple)) and len(item) == 2:
            return int(item[0]), int(item[1])
        return None
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and all(isinstance(v, torch.Tensor) for v in value)
    ):
        h_t, w_t = value
        if bi < 0 or bi >= int(h_t.shape[0]) or bi >= int(w_t.shape[0]):
            return None
        return int(h_t[bi].item()), int(w_t[bi].item())
    if isinstance(value, torch.Tensor):
        if value.ndim == 2 and int(value.shape[1]) == 2:
            if bi < 0 or bi >= int(value.shape[0]):
                return None
            return int(value[bi, 0].item()), int(value[bi, 1].item())
        if value.ndim == 2 and int(value.shape[0]) == 2:
            if bi < 0 or bi >= int(value.shape[1]):
                return None
            return int(value[0, bi].item()), int(value[1, bi].item())
    return None


def aggregate_pose_ap_metrics(
    det_scores: Sequence[Sequence[float]],
    det_oks: Sequence[Sequence[float]],
    gt_counts: Sequence[int],
    *,
    kpt_count: int,
    conf_gate: float = 0.01,
) -> Tuple[float, float, float, float]:
    """Compute COCO-style ``(mAP50, mAP50-95, precision, recall)`` across keypoints."""
    ap50_list: List[float] = []
    ap5095_list: List[float] = []
    prec_list: List[float] = []
    rec_list: List[float] = []
    for i in range(int(kpt_count)):
        n_gt = int(gt_counts[i])
        if n_gt <= 0:
            continue
        scores_i = det_scores[i]
        oks_i = det_oks[i]
        ap_by_thr = []
        for thr in AP_IOU_THRESHOLDS:
            tp_flags = [float(v) >= float(thr) for v in oks_i]
            ap_by_thr.append(average_precision(scores_i, tp_flags, num_gt=n_gt))
        ap50_list.append(float(ap_by_thr[0] if ap_by_thr else 0.0))
        ap5095_list.append(float(sum(ap_by_thr) / max(1, len(ap_by_thr))))

        tp_i = 0
        fp_i = 0
        for score, oks_v in zip(scores_i, oks_i):
            if float(score) < float(conf_gate):
                continue
            if float(oks_v) >= 0.50:
                tp_i += 1
            else:
                fp_i += 1
        prec_list.append(float(tp_i / max(1, (tp_i + fp_i))))
        rec_list.append(float(tp_i / max(1, n_gt)))

    map50 = float(sum(ap50_list) / len(ap50_list)) if ap50_list else 0.0
    map5095 = float(sum(ap5095_list) / len(ap5095_list)) if ap5095_list else 0.0
    recall_pose_mean = float(sum(rec_list) / len(rec_list)) if rec_list else 0.0
    precision_pose_mean = float(sum(prec_list) / len(prec_list)) if prec_list else 0.0
    return map50, map5095, precision_pose_mean, recall_pose_mean


def _prepare_val_batch_tensors(
    batch: Mapping[str, Any],
    *,
    device_str: str,
    masks: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Normalize and move optional validation batch supervision tensors onto ``device_str``."""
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
            (
                int(masks.shape[0]),
                1,
                int(masks.shape[2]),
                int(masks.shape[3]),
            ),
            dtype=torch.bool,
            device=device_str,
        )
    else:
        valid_mask = valid_mask.to(device_str, non_blocking=True)
    if isinstance(key_padding_mask, torch.Tensor):
        key_padding_mask = key_padding_mask.to(device_str, non_blocking=True)
    else:
        key_padding_mask = None
    return coords, coord_mask, valid_mask, key_padding_mask


def _accumulate_patch_oks_fallback(
    *,
    bsz: int,
    kpt_count: int,
    gt_present: torch.Tensor,
    conf: torch.Tensor,
    dist_xy: torch.Tensor,
    patch_size: int,
    gt_counts: List[int],
    det_scores: List[List[float]],
    det_oks: List[List[float]],
) -> None:
    """Accumulate patch-space OKS proxy detections when instance metadata is unavailable."""
    oks = oks_from_distance(
        dist_xy,
        sigma_px=float(patch_size) * 2.0,
    )
    oks = oks * gt_present.to(dtype=oks.dtype)
    for kp in range(int(kpt_count)):
        gt_counts[kp] += int(gt_present[:, kp].sum().item())
        gt_mask_kp = gt_present[:, kp].detach().cpu()
        conf_kp = conf[:, kp].detach().cpu()
        oks_kp = oks[:, kp].detach().cpu()
        for bi in range(int(bsz)):
            if bool(gt_mask_kp[bi].item()):
                det_scores[kp].append(float(conf_kp[bi].item()))
                det_oks[kp].append(float(oks_kp[bi].item()))


def _evaluate_batch_gt_instances(
    *,
    bsz: int,
    kpt_count: int,
    patch_size: int,
    pred_xy_cpu: torch.Tensor,
    valid_mask_cpu: torch.Tensor,
    conf: torch.Tensor,
    gt_instances_batch: Sequence[Any],
    image_hw_batch: Any,
    image_batch: Any,
    lr_canonicalize_enabled: bool,
    lr_pairs: Sequence[Tuple[int, int]],
    orientation_anchor_idx: Sequence[int],
    kpt_oks_sigmas: Sequence[float],
    pck_acc: DinoKPSEGEvalAccumulator,
    gt_counts: List[int],
    det_scores: List[List[float]],
    det_oks: List[List[float]],
    pred_overlays: List[torch.Tensor],
    pred_max: int,
    error_samples: List[Tuple[float, torch.Tensor]],
    error_max: int,
) -> int:
    """Evaluate per-sample GT instances for PCK, OKS/AP, prediction overlays, and worst-error samples."""
    lr_canonical_swaps_gt = 0
    for bi in range(int(bsz)):
        if bi >= len(gt_instances_batch):
            continue
        gt_instances = gt_instances_batch[bi]
        image_hw = extract_image_hw(image_hw_batch, bi)
        if not isinstance(gt_instances, list) or image_hw is None:
            continue
        orig_h, orig_w = int(image_hw[0]), int(image_hw[1])
        if orig_h <= 0 or orig_w <= 0:
            continue
        gt_instances_eval = gt_instances
        if lr_canonicalize_enabled:
            gt_instances_eval, n_swaps_gt = canonicalize_lr_gt_instances(
                gt_instances=gt_instances,
                image_hw=(orig_h, orig_w),
                lr_pairs=list(lr_pairs),
                orientation_anchor_idx=list(orientation_anchor_idx),
                min_side_diff_px=1.0,
            )
            lr_canonical_swaps_gt += int(n_swaps_gt)
        valid_rows = valid_mask_cpu[bi, 0].any(dim=1)
        valid_cols = valid_mask_cpu[bi, 0].any(dim=0)
        h_i = int(valid_rows.sum().item())
        w_i = int(valid_cols.sum().item())
        if h_i <= 0 or w_i <= 0:
            continue
        resized_h = int(h_i) * int(patch_size)
        resized_w = int(w_i) * int(patch_size)
        if resized_h <= 0 or resized_w <= 0:
            continue

        pred_xy_resized = [(float(x), float(y)) for x, y in pred_xy_cpu[bi].tolist()]
        pred_xy_orig = [
            (
                float(x) * (float(orig_w) / float(resized_w)),
                float(y) * (float(orig_h) / float(resized_h)),
            )
            for x, y in pred_xy_resized
        ]
        overlay_pred_resized: List[Tuple[int, float, float]] = []
        overlay_gt_resized: List[Tuple[int, float, float]] = []
        for kpt_idx in range(int(kpt_count)):
            if kpt_idx >= len(pred_xy_orig):
                break
            pred_x_o, pred_y_o = pred_xy_orig[kpt_idx]
            overlay_pred_resized.append(
                (
                    int(kpt_idx),
                    float(pred_x_o) * (float(resized_w) / float(orig_w)),
                    float(pred_y_o) * (float(resized_h) / float(orig_h)),
                )
            )
            candidates = _collect_gt_candidates(
                gt_instances_eval,
                kpt_idx=kpt_idx,
                image_hw=(orig_h, orig_w),
            )
            if not candidates:
                continue
            gt_x_o, gt_y_o = min(
                candidates,
                key=lambda pt: (
                    (float(pt[0]) - float(pred_x_o)) ** 2
                    + (float(pt[1]) - float(pred_y_o)) ** 2
                ),
            )
            overlay_gt_resized.append(
                (
                    int(kpt_idx),
                    float(gt_x_o) * (float(resized_w) / float(orig_w)),
                    float(gt_y_o) * (float(resized_h) / float(orig_h)),
                )
            )
        if (
            image_batch is not None
            and isinstance(image_batch, torch.Tensor)
            and len(pred_overlays) < int(pred_max)
        ):
            img = image_batch[bi, :, :resized_h, :resized_w].detach().cpu()
            pred_overlays.append(
                overlay_keypoints(
                    img,
                    pred_idx_xy=overlay_pred_resized,
                    gt_idx_xy=overlay_gt_resized,
                )
            )
        if gt_instances_eval:
            pck_acc.update(
                pred_xy=pred_xy_orig,
                gt_instances=gt_instances_eval,
                image_hw=(orig_h, orig_w),
                lr_pairs=list(lr_pairs),
            )
        conf_bi = conf[bi].detach().cpu()
        for kpt_idx in range(int(kpt_count)):
            if kpt_idx >= len(pred_xy_orig):
                break
            matched = _min_error_and_scale_px(
                pred_xy_orig[kpt_idx],
                gt_instances_eval,
                kpt_idx=int(kpt_idx),
                image_hw=(orig_h, orig_w),
            )
            if matched is None:
                continue
            err_px, scale_px = matched
            gt_counts[kpt_idx] += 1
            sigma = (
                float(kpt_oks_sigmas[kpt_idx])
                if kpt_idx < len(kpt_oks_sigmas)
                else 0.067
            )
            det_scores[kpt_idx].append(float(conf_bi[kpt_idx].item()))
            det_oks[kpt_idx].append(
                float(
                    oks_from_error(
                        error_px=float(err_px),
                        scale_px=float(scale_px),
                        sigma=float(sigma),
                    )
                )
            )

        errors = []
        for kpt_idx in range(int(kpt_count)):
            candidates = _collect_gt_candidates(
                gt_instances_eval,
                kpt_idx=kpt_idx,
                image_hw=(orig_h, orig_w),
            )
            if not candidates:
                continue
            err = _min_error_px(pred_xy_orig[kpt_idx], candidates)
            if err is not None:
                errors.append(float(err))
        if not errors:
            continue
        mean_err = float(sum(errors) / len(errors))
        if image_batch is not None and isinstance(image_batch, torch.Tensor):
            img = image_batch[bi, :, :resized_h, :resized_w].detach().cpu()
            overlay = overlay_keypoints(
                img,
                pred_idx_xy=overlay_pred_resized,
                gt_idx_xy=overlay_gt_resized,
            )
            if len(error_samples) < int(error_max):
                error_samples.append((mean_err, overlay))
            else:
                error_samples.sort(key=lambda x: x[0])
                if mean_err > error_samples[0][0]:
                    error_samples[0] = (mean_err, overlay)
    return lr_canonical_swaps_gt


def _summarize_mask_metrics(
    *,
    tp: torch.Tensor,
    fp: torch.Tensor,
    fn: torch.Tensor,
    peak_dist_sum: torch.Tensor,
    peak_dist_count: torch.Tensor,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    float,
    float,
    float,
    float,
    float,
]:
    """Compute per-keypoint and macro-averaged mask segmentation and peak-distance metrics."""
    denom_dice = (2.0 * tp + fp + fn).clamp(min=1e-8)
    dice_inf = (2.0 * tp) / denom_dice
    iou_inf = tp / (tp + fp + fn).clamp(min=1e-8)
    precision_inf = tp / (tp + fp).clamp(min=1e-8)
    recall_inf = tp / (tp + fn).clamp(min=1e-8)
    valid_kpt_inf = (tp + fn) > 0
    if bool(valid_kpt_inf.any().item()):
        dice_mean = float(dice_inf[valid_kpt_inf].mean().item())
        iou_mean = float(iou_inf[valid_kpt_inf].mean().item())
        precision_mean = float(precision_inf[valid_kpt_inf].mean().item())
        recall_mean = float(recall_inf[valid_kpt_inf].mean().item())
        peak_dist_px = (peak_dist_sum / peak_dist_count.clamp(min=1.0))[valid_kpt_inf]
        peak_dist_px_mean = float(peak_dist_px.mean().item())
    else:
        dice_mean = float(dice_inf.mean().item())
        iou_mean = float(iou_inf.mean().item())
        precision_mean = float(precision_inf.mean().item())
        recall_mean = float(recall_inf.mean().item())
        peak_dist_px_mean = float(
            (peak_dist_sum / peak_dist_count.clamp(min=1.0)).mean().item()
        )
    return (
        dice_inf,
        iou_inf,
        valid_kpt_inf,
        dice_mean,
        iou_mean,
        precision_mean,
        recall_mean,
        peak_dist_px_mean,
    )


def evaluate_validation_epoch(
    *,
    eval_head: torch.nn.Module,
    val_loader: Any,
    device_str: str,
    epoch: int,
    epochs: int,
    kpt_count: int,
    patch_size: int,
    threshold: float,
    pck_thresholds: Sequence[float],
    keypoint_names: Optional[Sequence[str]],
    kpt_oks_sigmas: Sequence[float],
    bce_type: str,
    balanced_bce: bool,
    max_pos_weight: float,
    focal_alpha: float,
    focal_gamma: float,
    dice_loss_weight: float,
    coord_loss_weight: float,
    coord_loss_type: str,
    inst_loss_weight: float,
    obj_loss_weight: float,
    box_loss_weight: float,
    lr_canonicalize_enabled: bool,
    lr_pairs: Sequence[Tuple[int, int]],
    orientation_anchor_idx: Sequence[int],
    log_interval: int = 0,
    val_steps_total: Optional[int] = None,
    error_max: int = 4,
    pred_max: int = 4,
) -> ValidationResult:
    """Run one validation epoch under ``torch.inference_mode()`` and aggregate metrics."""
    # Validation should reflect a fixed objective, not the training curriculum schedule,
    # otherwise val_loss inflates during warmup.
    coord_weight_eval = float(coord_loss_weight)
    aux_scale_eval = 1.0
    eval_head.eval()

    losses: List[float] = []
    det_scores: List[List[float]] = [[] for _ in range(int(kpt_count))]
    det_oks: List[List[float]] = [[] for _ in range(int(kpt_count))]
    gt_counts = [0 for _ in range(int(kpt_count))]
    pck_acc = DinoKPSEGEvalAccumulator(
        kpt_count=int(kpt_count),
        thresholds_px=tuple(float(t) for t in pck_thresholds),
        keypoint_names=list(keypoint_names) if keypoint_names else None,
    )
    error_samples: List[Tuple[float, torch.Tensor]] = []
    pred_overlays: List[torch.Tensor] = []
    oom_val_batches = 0
    lr_canonical_swaps_val = 0
    lr_canonical_swaps_gt = 0
    resolved_val_steps_total = (
        int(val_steps_total)
        if val_steps_total is not None
        else (int(len(val_loader)) if hasattr(val_loader, "__len__") else 0)
    )

    with torch.inference_mode():
        tp = torch.zeros(int(kpt_count), device=device_str, dtype=torch.float32)
        fp = torch.zeros(int(kpt_count), device=device_str, dtype=torch.float32)
        fn = torch.zeros(int(kpt_count), device=device_str, dtype=torch.float32)
        peak_dist_sum = torch.zeros(
            int(kpt_count), device=device_str, dtype=torch.float32
        )
        peak_dist_count = torch.zeros(
            int(kpt_count), device=device_str, dtype=torch.float32
        )
        coord_err_sum_inf = torch.zeros(
            int(kpt_count), device=device_str, dtype=torch.float32
        )
        coord_err_count_inf = torch.zeros(
            int(kpt_count), device=device_str, dtype=torch.float32
        )

        n_val = 0
        for batch in val_loader:
            n_val += 1
            try:
                feats = batch["feats"].to(device_str, non_blocking=True)
                masks = batch["masks"].to(device_str, non_blocking=True)
            except RuntimeError as exc:
                if is_oom_error(exc):
                    oom_val_batches += 1
                    clear_device_cache(device_str)
                    logger.warning(
                        "OOM while moving val batch to %s at epoch=%d step=%d; "
                        "skipping batch (count=%d).",
                        str(device_str),
                        int(epoch),
                        int(n_val),
                        int(oom_val_batches),
                    )
                    continue
                raise

            coords, coord_mask, valid_mask, key_padding_mask = (
                _prepare_val_batch_tensors(batch, device_str=device_str, masks=masks)
            )

            if lr_canonicalize_enabled:
                masks, coords, coord_mask, n_swaps_batch = (
                    canonicalize_lr_supervision_tensors(
                        masks=masks,
                        coords=coords,
                        coord_mask=coord_mask,
                        lr_pairs=list(lr_pairs),
                        orientation_anchor_idx=list(orientation_anchor_idx),
                        min_side_diff_px=1.0,
                    )
                )
                lr_canonical_swaps_val += int(n_swaps_batch)

            try:
                logits_raw, pred_all = forward_kpt_logits(
                    head=eval_head,
                    feats=feats,
                    key_padding_mask=key_padding_mask,
                )
                loss_outputs = compute_supervised_losses(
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
                    coord_weight=float(coord_weight_eval),
                    coord_loss_type=str(coord_loss_type),
                    aux_scale=float(aux_scale_eval),
                    inst_loss_weight=float(inst_loss_weight),
                    obj_loss_weight=float(obj_loss_weight),
                    box_loss_weight=float(box_loss_weight),
                )
                probs = loss_outputs["probs"]
                loss_val = loss_outputs["loss_total"]
            except RuntimeError as exc:
                if is_oom_error(exc):
                    oom_val_batches += 1
                    clear_device_cache(device_str)
                    logger.warning(
                        "OOM in val forward at epoch=%d step=%d; "
                        "skipping batch (count=%d).",
                        int(epoch),
                        int(n_val),
                        int(oom_val_batches),
                    )
                    continue
                raise

            losses.append(float(loss_val.detach().cpu().item()))

            gt = (masks > 0.5) & valid_mask
            pred = (probs >= float(threshold)) & valid_mask
            tp += (pred & gt).sum(dim=(0, 2, 3)).to(dtype=torch.float32)
            fp += (pred & ~gt).sum(dim=(0, 2, 3)).to(dtype=torch.float32)
            fn += (~pred & gt).sum(dim=(0, 2, 3)).to(dtype=torch.float32)

            bsz, k, _h_p, w_p = probs.shape
            flat_gt = masks.view(bsz, k, -1)
            gt_present = flat_gt.sum(dim=2) > 0

            probs_valid = probs.masked_fill(~valid_mask, -1.0)
            pred_idx = probs_valid.view(bsz, k, -1).argmax(dim=2)
            gt_idx = flat_gt.argmax(dim=2)
            pred_y = (pred_idx // w_p).to(dtype=torch.float32)
            pred_x = (pred_idx % w_p).to(dtype=torch.float32)
            gt_y = (gt_idx // w_p).to(dtype=torch.float32)
            gt_x = (gt_idx % w_p).to(dtype=torch.float32)

            dist = torch.sqrt((pred_y - gt_y) ** 2 + (pred_x - gt_x) ** 2) * float(
                patch_size
            )
            peak_dist_sum += (dist * gt_present.to(dtype=torch.float32)).sum(dim=0)
            peak_dist_count += gt_present.to(dtype=torch.float32).sum(dim=0)

            conf = (
                probs_valid.view(bsz, k, -1)
                .max(dim=2)
                .values.clamp(min=0.0)
                .to(dtype=torch.float32)
            )
            pred_xy = argmax_coords_batched(
                probs.to(dtype=torch.float32),
                patch_size=int(patch_size),
                valid_mask_b1hw=valid_mask,
            )  # B,K,2
            peak_xy = torch.stack(
                [
                    (gt_x + 0.5) * float(patch_size),
                    (gt_y + 0.5) * float(patch_size),
                ],
                dim=2,
            )
            gt_xy_eval = peak_xy
            use_coords = None
            if coords.numel() == peak_xy.numel():
                use_coords = (coord_mask > 0.5) & gt_present
                gt_xy_eval = torch.where(
                    use_coords[:, :, None],
                    coords.to(dtype=torch.float32),
                    peak_xy,
                )

            dist_xy = torch.sqrt(((pred_xy - gt_xy_eval) ** 2).sum(dim=2))
            if isinstance(use_coords, torch.Tensor):
                coord_err_sum_inf += (dist_xy * use_coords.to(dtype=dist_xy.dtype)).sum(
                    dim=0
                )
                coord_err_count_inf += use_coords.to(dtype=dist_xy.dtype).sum(dim=0)

            gt_instances_batch = batch.get("gt_instances")
            image_hw_batch = batch.get("image_hw")
            image_batch = batch.get("image")
            have_gt_meta = (
                isinstance(gt_instances_batch, list) and image_hw_batch is not None
            )

            if not have_gt_meta:
                _accumulate_patch_oks_fallback(
                    bsz=int(bsz),
                    kpt_count=int(kpt_count),
                    gt_present=gt_present,
                    conf=conf,
                    dist_xy=dist_xy,
                    patch_size=int(patch_size),
                    gt_counts=gt_counts,
                    det_scores=det_scores,
                    det_oks=det_oks,
                )
            else:
                lr_canonical_swaps_gt += _evaluate_batch_gt_instances(
                    bsz=int(bsz),
                    kpt_count=int(kpt_count),
                    patch_size=int(patch_size),
                    pred_xy_cpu=pred_xy.detach().cpu(),
                    valid_mask_cpu=valid_mask.detach().cpu(),
                    conf=conf,
                    gt_instances_batch=gt_instances_batch,
                    image_hw_batch=image_hw_batch,
                    image_batch=image_batch,
                    lr_canonicalize_enabled=lr_canonicalize_enabled,
                    lr_pairs=lr_pairs,
                    orientation_anchor_idx=orientation_anchor_idx,
                    kpt_oks_sigmas=kpt_oks_sigmas,
                    pck_acc=pck_acc,
                    gt_counts=gt_counts,
                    det_scores=det_scores,
                    det_oks=det_oks,
                    pred_overlays=pred_overlays,
                    pred_max=int(pred_max),
                    error_samples=error_samples,
                    error_max=int(error_max),
                )

            if log_interval > 0 and (
                (n_val % int(log_interval)) == 0
                or (
                    resolved_val_steps_total > 0
                    and int(n_val) == int(resolved_val_steps_total)
                )
            ):
                logger.info(
                    "Epoch %d/%d - val step %d/%d (%.1f%%)",
                    epoch,
                    epochs,
                    n_val,
                    resolved_val_steps_total,
                    (100.0 * float(n_val) / max(1.0, float(resolved_val_steps_total))),
                )

        (
            dice_inf,
            iou_inf,
            valid_kpt_inf,
            dice_mean,
            iou_mean,
            precision_mean,
            recall_mean,
            peak_dist_px_mean,
        ) = _summarize_mask_metrics(
            tp=tp,
            fp=fp,
            fn=fn,
            peak_dist_sum=peak_dist_sum,
            peak_dist_count=peak_dist_count,
        )

    # Materialize standard (non-inference) tensors outside torch.inference_mode().
    dice = dice_inf.detach().clone()
    iou = iou_inf.detach().clone()
    valid_kpt = valid_kpt_inf.detach().clone()
    coord_err_sum = coord_err_sum_inf.detach().clone()
    coord_err_count = coord_err_count_inf.detach().clone()
    error_samples = [(err, tensor.detach().clone()) for err, tensor in error_samples]
    pred_overlays = [tensor.detach().clone() for tensor in pred_overlays]

    val_loss = float(sum(losses) / len(losses)) if losses else None
    pck_summary = pck_acc.summary(include_per_keypoint=True)
    swap_rate = pck_summary.get("swap_rate") if isinstance(pck_summary, dict) else None
    raw_pck_vals = (
        pck_summary.get("pck") if isinstance(pck_summary, dict) else None
    ) or {}
    pck_vals: Dict[str, Any] = (
        dict(raw_pck_vals) if isinstance(raw_pck_vals, Mapping) else {}
    )

    map50, map5095, precision_pose_mean, recall_pose_mean = aggregate_pose_ap_metrics(
        det_scores,
        det_oks,
        gt_counts,
        kpt_count=int(kpt_count),
    )

    return ValidationResult(
        val_loss=val_loss,
        dice=dice,
        iou=iou,
        dice_mean=dice_mean,
        iou_mean=iou_mean,
        precision_mean=precision_mean,
        recall_mean=recall_mean,
        peak_dist_px_mean=peak_dist_px_mean,
        valid_kpt=valid_kpt,
        coord_err_sum=coord_err_sum,
        coord_err_count=coord_err_count,
        map50=map50,
        map5095=map5095,
        precision_pose_mean=precision_pose_mean,
        recall_pose_mean=recall_pose_mean,
        pck_summary=pck_summary,
        pck_vals=pck_vals,
        swap_rate=float(swap_rate) if swap_rate is not None else None,
        error_samples=error_samples,
        pred_overlays=pred_overlays,
        oom_val_batches=oom_val_batches,
        lr_canonical_swaps_val=lr_canonical_swaps_val,
        lr_canonical_swaps_gt=lr_canonical_swaps_gt,
    )


def format_results_csv_row(
    *,
    epoch: int,
    train_loss_total: float,
    val_loss: Optional[float],
    precision_pose_mean: Optional[float],
    recall_pose_mean: Optional[float],
    map50: Optional[float],
    map5095: Optional[float],
    pck_vals: Mapping[str, Any],
    swap_rate: Optional[float],
    elapsed: float,
) -> Dict[str, object]:
    """Format one epoch metrics row for ``results.csv``."""

    def _pck_str(thr: float) -> str:
        value = pck_vals.get(str(float(thr)))
        if value is None:
            return ""
        try:
            return f"{float(value):.6f}"
        except (TypeError, ValueError):
            return ""

    return {
        "epoch": epoch,
        "train_loss": f"{train_loss_total:.6f}",
        "val_loss": f"{val_loss:.6f}" if val_loss is not None else "",
        "metrics/precision(P)": (
            "" if precision_pose_mean is None else f"{precision_pose_mean:.6f}"
        ),
        "metrics/recall(P)": (
            "" if recall_pose_mean is None else f"{recall_pose_mean:.6f}"
        ),
        "metrics/mAP50(P)": "" if map50 is None else f"{map50:.6f}",
        "metrics/mAP50-95(P)": "" if map5095 is None else f"{map5095:.6f}",
        "metrics/pck@2px": _pck_str(2.0),
        "metrics/pck@4px": _pck_str(4.0),
        "metrics/pck@8px": _pck_str(8.0),
        "metrics/pck@16px": _pck_str(16.0),
        "metrics/swap_rate": "" if swap_rate is None else f"{float(swap_rate):.6f}",
        "seconds": f"{elapsed:.2f}",
    }


def save_checkpoint_atomic(payload: Mapping[str, Any], path: Path) -> Path:
    """Atomically save a PyTorch checkpoint via a sibling temp file + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            torch.save(dict(payload), fh)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                logger.debug(
                    "fsync unavailable while saving checkpoint %s",
                    target,
                    exc_info=True,
                )
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                logger.debug(
                    "Failed to remove temporary checkpoint file %s",
                    tmp_path,
                    exc_info=True,
                )
    return target


def load_checkpoint_safe(
    path: Path,
    *,
    map_location: object = "cpu",
) -> Dict[str, Any]:
    """Load a DinoKPSEG checkpoint using :func:`safe_torch_load` (never raw ``torch.load``)."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
    payload = safe_torch_load(ckpt_path, map_location=map_location)
    if not isinstance(payload, dict):
        raise ValueError(
            f"Expected dict checkpoint payload at {ckpt_path}, got {type(payload).__name__}"
        )
    return payload


def resume_head_from_checkpoint(
    path: Path,
    head: torch.nn.Module,
    *,
    device: str = "cpu",
    ema_head: Optional[torch.nn.Module] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Load head weights safely onto ``device`` (honoring explicit ``device='cpu'``)."""
    payload = load_checkpoint_safe(Path(path), map_location=device)
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint at {path} is missing a valid 'state_dict'")
    head.load_state_dict(state_dict, strict=bool(strict))
    head.to(device)
    if ema_head is not None:
        ema_head.load_state_dict(state_dict, strict=bool(strict))
        ema_head.to(device)
        ema_head.eval()
    return payload


def create_checkpoint_manager(
    *,
    weights_dir: Path,
    best_metric: str,
    early_stop_metric: Optional[str],
    has_val_split: bool,
    early_stop_patience: int,
    early_stop_min_delta: float,
    early_stop_min_epochs: int,
) -> CheckpointManager:
    """Create a :class:`CheckpointManager` with normalized metric directions and patience."""
    desired_best_metric = normalize_metric_name(best_metric)
    desired_early_stop_metric = normalize_metric_name(early_stop_metric)
    if not desired_early_stop_metric or desired_early_stop_metric in {
        "auto",
        "same",
        "same_as_best",
    }:
        desired_early_stop_metric = desired_best_metric

    best_higher_is_better = metric_higher_is_better(desired_best_metric)
    early_stop_higher_is_better = metric_higher_is_better(desired_early_stop_metric)

    if not has_val_split:
        if desired_best_metric not in {"train_loss", "loss/train", "train"}:
            logger.warning(
                "No validation split detected; overriding best_metric=%r -> train_loss",
                desired_best_metric,
            )
            desired_best_metric = "train_loss"
            best_higher_is_better = False
        if desired_early_stop_metric not in {"train_loss", "loss/train", "train"}:
            logger.warning(
                "No validation split detected; overriding early_stop_metric=%r -> train_loss",
                desired_early_stop_metric,
            )
            desired_early_stop_metric = "train_loss"
            early_stop_higher_is_better = False

    patience = max(0, int(early_stop_patience))
    min_epochs = max(0, int(early_stop_min_epochs))
    min_delta = max(0.0, float(early_stop_min_delta))

    return CheckpointManager(
        best_path=Path(weights_dir) / "best.pt",
        last_path=Path(weights_dir) / "last.pt",
        desired_best_metric=desired_best_metric,
        best_higher_is_better=best_higher_is_better,
        best_metric_value=(-float("inf") if best_higher_is_better else float("inf")),
        desired_early_stop_metric=desired_early_stop_metric,
        early_stop_higher_is_better=early_stop_higher_is_better,
        early_stop_enabled=patience > 0,
        patience=patience,
        min_epochs=min_epochs,
        min_delta=min_delta,
        best_metric_for_stop=(
            -float("inf") if early_stop_higher_is_better else float("inf")
        ),
        bad_epochs=0,
    )


def update_checkpoints_and_early_stopping(
    manager: CheckpointManager,
    *,
    epoch: int,
    head: torch.nn.Module,
    ema_head: Optional[torch.nn.Module],
    meta: DinoKPSEGCheckpointMeta,
    train_loss_total: float,
    val_loss: Optional[float],
    pck_vals: Dict[str, object],
    pck_weighted_weights: Sequence[float],
    tb_writer: Optional[Any] = None,
) -> Tuple[bool, Optional[str], float, float]:
    """Save ``last.pt``, update ``best.pt`` on improvement, and evaluate early stopping.

    Returns:
        ``(should_stop, stop_reason, selected_best, metric_for_stop)``
    """
    head_for_ckpt = ema_head if ema_head is not None else head
    payload = checkpoint_pack(head=head_for_ckpt, meta=meta)
    save_checkpoint_atomic(payload, manager.last_path)

    selected_best = resolve_selection_metric(
        manager.desired_best_metric,
        train_loss=float(train_loss_total),
        val_loss=(float(val_loss) if val_loss is not None else None),
        pck_vals=pck_vals,
        pck_weighted_weights=pck_weighted_weights,
    )
    if selected_best is None or not math.isfinite(float(selected_best)):
        selected_best = (
            float(val_loss) if val_loss is not None else float(train_loss_total)
        )

    improved_best = (
        float(selected_best) > float(manager.best_metric_value)
        if manager.best_higher_is_better
        else float(selected_best) < float(manager.best_metric_value)
    )
    if improved_best:
        manager.best_metric_value = float(selected_best)
        save_checkpoint_atomic(payload, manager.best_path)

    if tb_writer is not None:
        tb_writer.add_scalar(
            "checkpoint/best_metric", float(manager.best_metric_value), epoch
        )
        tb_writer.add_scalar("checkpoint/current_metric", float(selected_best), epoch)

    metric_for_stop = resolve_selection_metric(
        manager.desired_early_stop_metric,
        train_loss=float(train_loss_total),
        val_loss=(float(val_loss) if val_loss is not None else None),
        pck_vals=pck_vals,
        pck_weighted_weights=pck_weighted_weights,
    )
    if metric_for_stop is None or not math.isfinite(float(metric_for_stop)):
        metric_for_stop = (
            float(val_loss) if val_loss is not None else float(train_loss_total)
        )

    should_stop = False
    stop_reason: Optional[str] = None
    if manager.early_stop_enabled and math.isfinite(float(metric_for_stop)):
        improved = (
            float(metric_for_stop)
            > (float(manager.best_metric_for_stop) + float(manager.min_delta))
            if manager.early_stop_higher_is_better
            else float(metric_for_stop)
            < (float(manager.best_metric_for_stop) - float(manager.min_delta))
        )
        if improved:
            manager.best_metric_for_stop = float(metric_for_stop)
            manager.bad_epochs = 0
        else:
            manager.bad_epochs += 1
        if tb_writer is not None:
            tb_writer.add_scalar(
                "early_stop/current_metric", float(metric_for_stop), epoch
            )
            tb_writer.add_scalar(
                "early_stop/best_metric", float(manager.best_metric_for_stop), epoch
            )
            tb_writer.add_scalar(
                "early_stop/bad_epochs", int(manager.bad_epochs), epoch
            )

        if int(epoch) >= int(manager.min_epochs) and int(manager.bad_epochs) >= int(
            manager.patience
        ):
            stop_reason = (
                f"Early stopping triggered at epoch {epoch}: "
                f"metric({manager.desired_early_stop_metric})={float(metric_for_stop):.6f} "
                f"best={float(manager.best_metric_for_stop):.6f} "
                f"min_delta={float(manager.min_delta)} patience={int(manager.patience)}"
            )
            logger.info(stop_reason)
            if tb_writer is not None:
                tb_writer.add_text("early_stop/stop_reason", stop_reason, epoch)
                tb_writer.flush()
            should_stop = True

    return should_stop, stop_reason, float(selected_best), float(metric_for_stop)
