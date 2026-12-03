"""Loss functions, coordinate decoding, EMA updates, and selection metrics for DinoKPSEG.

Provides pure tensor loss/decoding utilities, left/right supervision
canonicalization, EMA parameter updates, OKS/AP evaluation helpers, and
checkpoint model-selection metric resolvers shared by
:mod:`annolid.segmentation.dino_kpseg.train`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

__all__ = [
    "AP_IOU_THRESHOLDS",
    "PCK_DEFAULT_THRESHOLDS",
    "argmax_coords_batched",
    "average_precision",
    "canonicalize_lr_gt_instances",
    "canonicalize_lr_supervision_tensors",
    "compute_lr_regularizer_losses",
    "compute_supervised_losses",
    "coord_loss",
    "dice_loss",
    "dice_loss_masked",
    "ema_update_",
    "forward_kpt_logits",
    "instance_box_targets_from_masks",
    "masked_bce_with_logits",
    "masked_focal_bce_with_logits",
    "metric_higher_is_better",
    "normalize_metric_name",
    "oks_from_distance",
    "parse_weight_list",
    "pck_from_summary",
    "resolve_selection_metric",
    "soft_argmax_coords",
    "soft_argmax_coords_batched",
    "soft_argmax_coords_from_logits_batched",
    "spatial_softmax_from_logits",
    "weighted_pck",
]

AP_IOU_THRESHOLDS: Tuple[float, ...] = tuple(0.50 + 0.05 * i for i in range(10))

PCK_DEFAULT_THRESHOLDS: Tuple[float, ...] = (2.0, 4.0, 8.0, 16.0)


def normalize_metric_name(name: Optional[str]) -> str:
    return str(name or "").strip().lower().replace(" ", "_")


def metric_higher_is_better(metric_name: str) -> bool:
    name = normalize_metric_name(metric_name)
    if not name:
        return False
    if "loss" in name:
        return False
    return True


def parse_weight_list(text: Optional[str], *, n: int) -> Tuple[float, ...]:
    raw = str(text or "").strip()
    if not raw:
        return tuple(1.0 for _ in range(int(n)))
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != int(n):
        raise ValueError(f"Expected {int(n)} comma-separated floats, got {len(parts)}")
    out: List[float] = []
    for p in parts:
        out.append(float(p))
    return tuple(out)


def pck_from_summary(
    pck_vals: Dict[str, object],
    *,
    thr_px: float,
) -> Optional[float]:
    key = str(float(thr_px))
    value = pck_vals.get(key)
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v


def weighted_pck(
    pck_vals: Dict[str, object],
    *,
    thresholds_px: Sequence[float],
    weights: Sequence[float],
) -> Optional[float]:
    if len(thresholds_px) != len(weights):
        raise ValueError("thresholds_px and weights must have the same length")
    num = 0.0
    denom = 0.0
    for thr, w in zip(thresholds_px, weights):
        w = float(w)
        if w <= 0:
            continue
        v = pck_from_summary(pck_vals, thr_px=float(thr))
        if v is None:
            continue
        num += w * float(v)
        denom += w
    if denom <= 0:
        return None
    return float(num / denom)


def resolve_selection_metric(
    metric_name: str,
    *,
    train_loss: float,
    val_loss: Optional[float],
    pck_vals: Dict[str, object],
    pck_weighted_weights: Sequence[float],
) -> Optional[float]:
    name = normalize_metric_name(metric_name)
    if name in {"val_loss", "loss/val", "val"}:
        if val_loss is None:
            return None
        return float(val_loss)
    if name in {"train_loss", "loss/train", "train"}:
        return float(train_loss)
    if name in {"pck@2px", "pck2", "pck_2"}:
        return pck_from_summary(pck_vals, thr_px=2.0)
    if name in {"pck@4px", "pck4", "pck_4"}:
        return pck_from_summary(pck_vals, thr_px=4.0)
    if name in {"pck@8px", "pck8", "pck_8"}:
        return pck_from_summary(pck_vals, thr_px=8.0)
    if name in {"pck@16px", "pck16", "pck_16"}:
        return pck_from_summary(pck_vals, thr_px=16.0)
    if name in {"pck_weighted", "weighted_pck"}:
        return weighted_pck(
            pck_vals,
            thresholds_px=PCK_DEFAULT_THRESHOLDS,
            weights=pck_weighted_weights,
        )
    return None


def average_precision(
    scores: Sequence[float],
    is_true_positive: Sequence[bool],
    *,
    num_gt: int,
) -> float:
    """Compute COCO-style AP (area under interpolated precision-recall curve).

    This assumes one-to-one matching is already enforced (for DinoKPSEG it's
    naturally 1 prediction per keypoint per image at most).
    """
    n = len(scores)
    if num_gt <= 0:
        return 0.0
    if n == 0:
        return 0.0

    order = sorted(range(n), key=lambda i: float(scores[i]), reverse=True)
    tp = [1.0 if bool(is_true_positive[i]) else 0.0 for i in order]
    fp = [0.0 if bool(is_true_positive[i]) else 1.0 for i in order]

    tp_cum: List[float] = []
    fp_cum: List[float] = []
    t, f = 0.0, 0.0
    for i in range(n):
        t += tp[i]
        f += fp[i]
        tp_cum.append(t)
        fp_cum.append(f)

    recalls = [tpi / float(num_gt) for tpi in tp_cum]
    precisions = [tpi / max(1e-12, (tpi + fpi)) for tpi, fpi in zip(tp_cum, fp_cum)]

    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    ap = 0.0
    for i in range(len(mrec) - 1):
        if mrec[i + 1] != mrec[i]:
            ap += (mrec[i + 1] - mrec[i]) * mpre[i + 1]
    return float(ap)


def oks_from_distance(dist_px: torch.Tensor, *, sigma_px: float) -> torch.Tensor:
    """OKS-like similarity in [0,1] from pixel distance."""
    sigma = max(1e-6, float(sigma_px))
    return torch.exp(-(dist_px**2) / (2.0 * sigma * sigma))


def dice_loss(
    probs: torch.Tensor, targets: torch.Tensor, *, eps: float = 1e-6
) -> torch.Tensor:
    if probs.shape != targets.shape:
        raise ValueError("Dice loss requires probs and targets with the same shape")
    dims = tuple(range(1, probs.ndim))
    inter = (probs * targets).sum(dim=dims)
    denom = probs.sum(dim=dims) + targets.sum(dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def soft_argmax_coords(
    probs: torch.Tensor,
    *,
    patch_size: int,
) -> torch.Tensor:
    if probs.ndim != 3:
        raise ValueError("Expected probs in KHW format")
    h_p, w_p = int(probs.shape[1]), int(probs.shape[2])
    norm = probs.sum(dim=(1, 2), keepdim=False).clamp(min=1e-6)
    xs = (torch.arange(w_p, device=probs.device, dtype=probs.dtype) + 0.5) * float(
        patch_size
    )
    ys = (torch.arange(h_p, device=probs.device, dtype=probs.dtype) + 0.5) * float(
        patch_size
    )
    x_exp = (probs.sum(dim=1) * xs[None, :]).sum(dim=1) / norm
    y_exp = (probs.sum(dim=2) * ys[None, :]).sum(dim=1) / norm
    return torch.stack([x_exp, y_exp], dim=1)


def soft_argmax_coords_batched(
    probs_bkhw: torch.Tensor,
    *,
    patch_size: int,
) -> torch.Tensor:
    if probs_bkhw.ndim != 4:
        raise ValueError("Expected probs in BKHW format")
    b, k, h_p, w_p = (
        int(probs_bkhw.shape[0]),
        int(probs_bkhw.shape[1]),
        int(probs_bkhw.shape[2]),
        int(probs_bkhw.shape[3]),
    )
    norm = probs_bkhw.sum(dim=(2, 3), keepdim=False).clamp(min=1e-6)  # [B,K]
    xs = (
        torch.arange(w_p, device=probs_bkhw.device, dtype=probs_bkhw.dtype) + 0.5
    ) * float(patch_size)
    ys = (
        torch.arange(h_p, device=probs_bkhw.device, dtype=probs_bkhw.dtype) + 0.5
    ) * float(patch_size)
    x_exp = (probs_bkhw.sum(dim=2) * xs[None, None, :]).sum(dim=2) / norm
    y_exp = (probs_bkhw.sum(dim=3) * ys[None, None, :]).sum(dim=2) / norm
    out = torch.stack([x_exp, y_exp], dim=2)
    if out.shape != (b, k, 2):
        raise RuntimeError("Unexpected soft-argmax output shape")
    return out


def spatial_softmax_from_logits(
    logits_bkhw: torch.Tensor,
    *,
    temperature: float = 1.0,
    valid_mask_b1hw: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Stable per-keypoint spatial softmax over logits."""
    if logits_bkhw.ndim != 4:
        raise ValueError("Expected logits in BKHW format")
    b, k, h_p, w_p = (
        int(logits_bkhw.shape[0]),
        int(logits_bkhw.shape[1]),
        int(logits_bkhw.shape[2]),
        int(logits_bkhw.shape[3]),
    )
    t = max(1e-4, float(temperature))
    flat = logits_bkhw.view(b, k, -1) / t
    valid_flat: Optional[torch.Tensor] = None
    has_valid: Optional[torch.Tensor] = None
    if isinstance(valid_mask_b1hw, torch.Tensor):
        if valid_mask_b1hw.ndim != 4 or int(valid_mask_b1hw.shape[1]) != 1:
            raise ValueError("valid_mask_b1hw must be shaped B1HW")
        if (
            valid_mask_b1hw.shape[0] != logits_bkhw.shape[0]
            or valid_mask_b1hw.shape[2:] != logits_bkhw.shape[2:]
        ):
            raise ValueError("valid_mask_b1hw shape must match logits spatial shape")
        valid_flat = valid_mask_b1hw.to(dtype=torch.bool).view(b, 1, -1)
        has_valid = valid_flat.any(dim=2, keepdim=True)
        flat = flat.masked_fill((~valid_flat) & has_valid, float("-inf"))
    flat = flat - flat.amax(dim=2, keepdim=True)
    dist = torch.softmax(flat, dim=2)
    if valid_flat is not None and has_valid is not None:
        dist = torch.where(has_valid, dist, torch.zeros_like(dist))
    return dist.view(b, k, h_p, w_p)


def soft_argmax_coords_from_logits_batched(
    logits_bkhw: torch.Tensor,
    *,
    patch_size: int,
    temperature: float = 1.0,
    valid_mask_b1hw: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    dist = spatial_softmax_from_logits(
        logits_bkhw,
        temperature=float(temperature),
        valid_mask_b1hw=valid_mask_b1hw,
    )
    return soft_argmax_coords_batched(dist, patch_size=int(patch_size))


def argmax_coords_batched(
    probs_bkhw: torch.Tensor,
    *,
    patch_size: int,
    valid_mask_b1hw: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if probs_bkhw.ndim != 4:
        raise ValueError("Expected probs in BKHW format")
    b, k, h_p, w_p = (
        int(probs_bkhw.shape[0]),
        int(probs_bkhw.shape[1]),
        int(probs_bkhw.shape[2]),
        int(probs_bkhw.shape[3]),
    )
    probs = probs_bkhw
    if isinstance(valid_mask_b1hw, torch.Tensor):
        if valid_mask_b1hw.ndim != 4 or int(valid_mask_b1hw.shape[1]) != 1:
            raise ValueError("valid_mask_b1hw must be shaped B1HW")
        if (
            valid_mask_b1hw.shape[0] != probs_bkhw.shape[0]
            or valid_mask_b1hw.shape[2:] != probs_bkhw.shape[2:]
        ):
            raise ValueError("valid_mask_b1hw shape must match probs spatial shape")
        probs = probs_bkhw.masked_fill(~valid_mask_b1hw.to(dtype=torch.bool), -1.0)
    flat_idx = probs.view(b, k, -1).argmax(dim=2)
    yi = (flat_idx // max(1, int(w_p))).to(dtype=probs_bkhw.dtype)
    xi = (flat_idx % max(1, int(w_p))).to(dtype=probs_bkhw.dtype)

    # Sub-pixel parabolic refinement using 3-point Taylor expansion.
    # For each keypoint, fit a parabola along x and y through the peak
    # and its two neighbours to get a sub-pixel offset in [-0.5, +0.5].
    dx = torch.zeros_like(xi)
    dy = torch.zeros_like(yi)
    for bi in range(b):
        for ki in range(k):
            yc = int(yi[bi, ki].item())
            xc = int(xi[bi, ki].item())
            p = probs[bi, ki]  # [H, W]
            # X-axis refinement (guard against padded -1.0 or zero neighbors)
            if 0 < xc < w_p - 1:
                left = float(p[yc, xc - 1].item())
                center = float(p[yc, xc].item())
                right = float(p[yc, xc + 1].item())
                if left > 0.0 and right > 0.0 and max(left, right) >= 0.01 * center:
                    denom_x = 2.0 * (2.0 * center - left - right)
                    if abs(denom_x) > 1e-6:
                        offset_x = (right - left) / denom_x
                        dx[bi, ki] = max(-0.5, min(0.5, offset_x))
            # Y-axis refinement (guard against padded -1.0 or zero neighbors)
            if 0 < yc < h_p - 1:
                top = float(p[yc - 1, xc].item())
                center = float(p[yc, xc].item())
                bottom = float(p[yc + 1, xc].item())
                if top > 0.0 and bottom > 0.0 and max(top, bottom) >= 0.01 * center:
                    denom_y = 2.0 * (2.0 * center - top - bottom)
                    if abs(denom_y) > 1e-6:
                        offset_y = (bottom - top) / denom_y
                        dy[bi, ki] = max(-0.5, min(0.5, offset_y))

    scale = float(patch_size)
    out = torch.stack([(xi + dx + 0.5) * scale, (yi + dy + 0.5) * scale], dim=2)
    if out.shape != (b, k, 2):
        raise RuntimeError("Unexpected argmax decode output shape")
    return out


def masked_bce_with_logits(
    logits_bkhw: torch.Tensor,
    targets_bkhw: torch.Tensor,
    valid_mask_b1hw: torch.Tensor,
    *,
    balanced: bool,
    max_pos_weight: float,
) -> torch.Tensor:
    if logits_bkhw.shape != targets_bkhw.shape:
        raise ValueError("Logits and targets must have the same shape")
    if valid_mask_b1hw.ndim != 4:
        raise ValueError("valid_mask must be B1HW")
    valid = valid_mask_b1hw.to(dtype=logits_bkhw.dtype)
    denom = (valid.sum() * float(logits_bkhw.shape[1])).clamp(min=1.0)

    pos_weight = None
    if balanced:
        with torch.no_grad():
            pos = (targets_bkhw * valid).sum(dim=(0, 2, 3))
            neg = ((1.0 - targets_bkhw) * valid).sum(dim=(0, 2, 3))
            pos_weight = neg / pos.clamp(min=1e-6)
            # If a keypoint has no positives in this batch, don't upweight it.
            pos_weight = torch.where(
                pos >= 1.0, pos_weight, torch.ones_like(pos_weight)
            )
            pos_weight = pos_weight.clamp(1.0, float(max_pos_weight))
            # Ensure broadcasting targets the channel dimension for BKHW.
            pos_weight = pos_weight.view(1, -1, 1, 1).to(
                dtype=logits_bkhw.dtype, device=logits_bkhw.device
            )

    bce = F.binary_cross_entropy_with_logits(
        logits_bkhw,
        targets_bkhw,
        reduction="none",
        pos_weight=pos_weight,
    )
    return (bce * valid).sum() / denom


def masked_focal_bce_with_logits(
    logits_bkhw: torch.Tensor,
    targets_bkhw: torch.Tensor,
    valid_mask_b1hw: torch.Tensor,
    *,
    alpha: float,
    gamma: float,
) -> torch.Tensor:
    if logits_bkhw.shape != targets_bkhw.shape:
        raise ValueError("Logits and targets must have the same shape")
    if valid_mask_b1hw.ndim != 4:
        raise ValueError("valid_mask must be B1HW")
    valid = valid_mask_b1hw.to(dtype=logits_bkhw.dtype)
    denom = (valid.sum() * float(logits_bkhw.shape[1])).clamp(min=1.0)
    probs = torch.sigmoid(logits_bkhw)
    bce = F.binary_cross_entropy_with_logits(
        logits_bkhw, targets_bkhw, reduction="none"
    )
    alpha_t = float(alpha) * targets_bkhw + (1.0 - float(alpha)) * (1.0 - targets_bkhw)
    p_t = probs * targets_bkhw + (1.0 - probs) * (1.0 - targets_bkhw)
    loss = alpha_t * ((1.0 - p_t) ** float(gamma)) * bce
    return (loss * valid).sum() / denom


def dice_loss_masked(
    probs_bkhw: torch.Tensor,
    targets_bkhw: torch.Tensor,
    valid_mask_b1hw: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    if probs_bkhw.shape != targets_bkhw.shape:
        raise ValueError("Dice loss requires probs and targets with the same shape")
    valid = valid_mask_b1hw.to(dtype=probs_bkhw.dtype)
    dims = (0, 2, 3)
    inter = (probs_bkhw * targets_bkhw * valid).sum(dim=dims)
    denom = (probs_bkhw * valid).sum(dim=dims) + (targets_bkhw * valid).sum(dim=dims)
    dice = (2.0 * inter + float(eps)) / (denom + float(eps))
    return 1.0 - dice.mean()


def instance_box_targets_from_masks(
    instance_mask_b1hw: torch.Tensor,
    *,
    valid_mask_b1hw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build normalized xyxy box targets from instance masks.

    Returns:
      boxes_b4 in [0,1], has_box_b bool
    """
    if instance_mask_b1hw.ndim != 4 or int(instance_mask_b1hw.shape[1]) != 1:
        raise ValueError("instance_mask_b1hw must be B1HW")
    b, _, _h, _w = instance_mask_b1hw.shape
    valid = valid_mask_b1hw.to(dtype=torch.bool)
    present = (instance_mask_b1hw > 0.5) & valid
    boxes = torch.zeros((b, 4), dtype=torch.float32, device=instance_mask_b1hw.device)
    has_box = torch.zeros((b,), dtype=torch.bool, device=instance_mask_b1hw.device)
    for i in range(int(b)):
        ys, xs = torch.where(present[i, 0])
        if int(xs.numel()) <= 0:
            continue
        valid_ys, valid_xs = torch.where(valid[i, 0])
        if int(valid_xs.numel()) <= 0:
            continue
        h_i = int(valid_ys.max().item()) + 1
        w_i = int(valid_xs.max().item()) + 1
        x1 = float(xs.min().item()) / max(1.0, float(w_i - 1))
        y1 = float(ys.min().item()) / max(1.0, float(h_i - 1))
        x2 = float(xs.max().item()) / max(1.0, float(w_i - 1))
        y2 = float(ys.max().item()) / max(1.0, float(h_i - 1))
        boxes[i] = torch.tensor(
            [x1, y1, x2, y2], dtype=torch.float32, device=boxes.device
        )
        has_box[i] = True
    return boxes, has_box


def forward_kpt_logits(
    *,
    head: torch.nn.Module,
    feats: torch.Tensor,
    key_padding_mask: Optional[torch.Tensor],
) -> tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
    pred_all: Optional[Dict[str, torch.Tensor]] = None
    if hasattr(head, "forward_all"):
        try:
            pred_all = head.forward_all(feats, key_padding_mask=key_padding_mask)
        except TypeError:
            pred_all = head.forward_all(feats)
    if isinstance(pred_all, dict) and isinstance(
        pred_all.get("kpt_logits"), torch.Tensor
    ):
        logits = pred_all["kpt_logits"]
    else:
        try:
            logits = head(feats, key_padding_mask=key_padding_mask)
        except TypeError:
            logits = head(feats)
    return logits, pred_all


def coord_loss(
    pred_xy: torch.Tensor,
    target_xy: torch.Tensor,
    mask: torch.Tensor,
    *,
    mode: str,
    normalizer_px: float = 1.0,
    clip_delta_px: float = 0.0,
) -> torch.Tensor:
    if pred_xy.shape != target_xy.shape:
        raise ValueError("coord loss expects pred_xy and target_xy with same shape")
    mask = mask.to(dtype=pred_xy.dtype)
    if mask.ndim == 1:
        mask = mask[:, None]
    valid = mask.sum()
    if valid <= 0:
        return torch.zeros((), dtype=pred_xy.dtype, device=pred_xy.device)

    norm = max(1e-6, float(normalizer_px))
    delta = pred_xy - target_xy
    if float(clip_delta_px) > 0.0:
        clip = float(abs(float(clip_delta_px)))
        delta = delta.clamp(min=-clip, max=clip)
    delta = delta / float(norm)

    mode_norm = str(mode or "smooth_l1").strip().lower()
    if mode_norm == "l2":
        per = delta**2
        per = per.sum(dim=1, keepdim=True)
    elif mode_norm == "l1":
        per = torch.abs(delta).sum(dim=1, keepdim=True)
    else:
        per = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none").sum(
            dim=1, keepdim=True
        )
    return (per * mask).sum() / valid


def compute_supervised_losses(
    *,
    logits: torch.Tensor,
    pred_all: Optional[Dict[str, torch.Tensor]],
    masks: torch.Tensor,
    valid_mask: torch.Tensor,
    coords: torch.Tensor,
    coord_mask: torch.Tensor,
    patch_size: int,
    bce_type: str,
    balanced_bce: bool,
    max_pos_weight: float,
    focal_alpha: float,
    focal_gamma: float,
    dice_loss_weight: float,
    coord_weight: float,
    coord_loss_type: str,
    aux_scale: float,
    inst_loss_weight: float,
    obj_loss_weight: float,
    box_loss_weight: float,
) -> Dict[str, Optional[torch.Tensor]]:
    logits = logits.masked_fill(~valid_mask, -20.0)
    logits = torch.nan_to_num(logits, nan=-20.0, posinf=20.0, neginf=-20.0)
    probs = torch.sigmoid(logits)

    loss_base = masked_bce_with_logits(
        logits,
        masks,
        valid_mask,
        balanced=bool(balanced_bce),
        max_pos_weight=float(max_pos_weight),
    )
    if str(bce_type or "bce").strip().lower() == "focal":
        loss_base = masked_focal_bce_with_logits(
            logits,
            masks,
            valid_mask,
            alpha=float(focal_alpha),
            gamma=float(focal_gamma),
        )
    loss_total = loss_base

    dice_term = None
    if float(dice_loss_weight) > 0.0:
        dice_term = dice_loss_masked(probs, masks, valid_mask)
        loss_total = loss_total + float(dice_loss_weight) * dice_term

    coord_term = None
    have_coord_supervision = bool(
        coords.numel() > 0
        and coord_mask.numel() > 0
        and bool((coord_mask > 0.5).any().item())
    )
    if float(coord_weight) > 0.0 and have_coord_supervision:
        pred_xy = soft_argmax_coords_from_logits_batched(
            logits,
            patch_size=int(patch_size),
            valid_mask_b1hw=valid_mask,
        )
        coord_term = coord_loss(
            pred_xy.reshape(-1, 2),
            coords.reshape(-1, 2),
            coord_mask.reshape(-1),
            mode=coord_loss_type,
            normalizer_px=float(max(1, int(patch_size))),
            clip_delta_px=float(max(1, int(patch_size) * 8)),
        )
        loss_total = loss_total + float(coord_weight) * coord_term

    if isinstance(pred_all, dict):
        inst_logits = pred_all.get("inst_logits")
        obj_logits = pred_all.get("obj_logits")
        box_logits = pred_all.get("box_logits")
        instance_target = masks.max(dim=1, keepdim=True).values
        if isinstance(inst_logits, torch.Tensor) and float(inst_loss_weight) > 0.0:
            inst_loss = masked_bce_with_logits(
                inst_logits,
                instance_target,
                valid_mask,
                balanced=False,
                max_pos_weight=1.0,
            )
            loss_total = (
                loss_total + float(inst_loss_weight) * float(aux_scale) * inst_loss
            )
        if isinstance(obj_logits, torch.Tensor) and float(obj_loss_weight) > 0.0:
            obj_target = (
                (instance_target > 0.5)
                .any(dim=(2, 3), keepdim=True)
                .to(dtype=torch.float32)
            )
            obj_target_map = obj_target.expand_as(obj_logits)
            obj_loss = masked_bce_with_logits(
                obj_logits,
                obj_target_map,
                valid_mask,
                balanced=False,
                max_pos_weight=1.0,
            )
            loss_total = (
                loss_total + float(obj_loss_weight) * float(aux_scale) * obj_loss
            )
        if isinstance(box_logits, torch.Tensor) and float(box_loss_weight) > 0.0:
            box_tgt, has_box = instance_box_targets_from_masks(
                instance_target, valid_mask_b1hw=valid_mask
            )
            box_probs = torch.sigmoid(box_logits)
            valid_f = valid_mask.to(dtype=box_probs.dtype, device=box_probs.device)
            valid_denom = valid_f.sum(dim=(2, 3)).clamp(min=1.0)
            box_pred = (box_probs * valid_f).sum(dim=(2, 3)) / valid_denom
            if bool(has_box.any()):
                box_l1 = torch.abs(box_pred[has_box] - box_tgt[has_box]).mean()
                loss_total = (
                    loss_total + float(box_loss_weight) * float(aux_scale) * box_l1
                )

    return {
        "logits": logits,
        "probs": probs,
        "loss_base": loss_base,
        "loss_total": loss_total,
        "dice_loss": dice_term,
        "coord_loss": coord_term,
    }


def compute_lr_regularizer_losses(
    *,
    logits: torch.Tensor,
    valid_mask: Optional[torch.Tensor],
    coord_mask: Optional[torch.Tensor],
    patch_size: int,
    kpt_count: int,
    symmetric_pairs: Sequence[Tuple[int, int]],
    pair_loss_weight: float,
    lr_pair_margin_px: float,
    lr_pairs: Sequence[Tuple[int, int]],
    orientation_anchor_idx: Sequence[int],
    side_loss_weight: float,
    lr_side_loss_margin: float,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Compute masked pair-separation and L/R side regularizer losses.

    Masks padded spatial pixels before spatial softmax and excludes invisible
    keypoints (``coord_mask <= 0.5``) so absent/occluded keypoints are not penalized.
    """
    pair_overlap: Optional[torch.Tensor] = None
    pair_margin: Optional[torch.Tensor] = None
    side_loss: Optional[torch.Tensor] = None

    want_pair = (
        float(pair_loss_weight) > 0.0
        and bool(symmetric_pairs)
        and int(logits.shape[1]) == int(kpt_count)
    )
    want_side = (
        float(side_loss_weight) > 0.0
        and bool(lr_pairs)
        and len(orientation_anchor_idx) >= 2
        and int(logits.shape[1]) == int(kpt_count)
    )
    if not want_pair and not want_side:
        return pair_overlap, pair_margin, side_loss

    dist_bkhw = spatial_softmax_from_logits(logits, valid_mask_b1hw=valid_mask)
    bsz, k, h_p, w_p = dist_bkhw.shape
    has_coord_mask = (
        isinstance(coord_mask, torch.Tensor)
        and coord_mask.ndim == 2
        and int(coord_mask.shape[0]) == int(bsz)
        and int(coord_mask.shape[1]) == int(k)
    )

    if want_pair:
        overlap_acc = torch.zeros((), dtype=dist_bkhw.dtype, device=dist_bkhw.device)
        margin_acc = torch.zeros((), dtype=dist_bkhw.dtype, device=dist_bkhw.device)
        patch = float(patch_size)
        xs = (
            torch.arange(w_p, device=dist_bkhw.device, dtype=dist_bkhw.dtype) + 0.5
        ) * patch
        ys = (
            torch.arange(h_p, device=dist_bkhw.device, dtype=dist_bkhw.dtype) + 0.5
        ) * patch
        active_pairs = 0
        for b_i in range(int(bsz)):
            dist = dist_bkhw[b_i].reshape(k, -1)  # [K, HW]
            for i, j in symmetric_pairs:
                ii, jj = int(i), int(j)
                if has_coord_mask and coord_mask is not None:
                    if (
                        float(coord_mask[b_i, ii].item()) <= 0.5
                        or float(coord_mask[b_i, jj].item()) <= 0.5
                    ):
                        continue
                active_pairs += 1
                overlap_acc = overlap_acc + (dist[ii] * dist[jj]).sum()
                if float(lr_pair_margin_px) > 0.0:
                    pi = dist[ii].view(h_p, w_p)
                    pj = dist[jj].view(h_p, w_p)
                    mux_i = (pi.sum(dim=0) * xs).sum()
                    muy_i = (pi.sum(dim=1) * ys).sum()
                    mux_j = (pj.sum(dim=0) * xs).sum()
                    muy_j = (pj.sum(dim=1) * ys).sum()
                    d = torch.sqrt((mux_i - mux_j) ** 2 + (muy_i - muy_j) ** 2 + 1e-8)
                    margin_acc = margin_acc + F.relu(float(lr_pair_margin_px) - d)
        if active_pairs > 0:
            denom_pairs = float(active_pairs)
            pair_overlap = overlap_acc / denom_pairs
            pair_margin = margin_acc / denom_pairs

    if want_side:
        xs = torch.arange(w_p, device=dist_bkhw.device, dtype=dist_bkhw.dtype) + 0.5
        ys = torch.arange(h_p, device=dist_bkhw.device, dtype=dist_bkhw.dtype) + 0.5
        margin = float(lr_side_loss_margin)
        loss_acc = torch.zeros((), dtype=dist_bkhw.dtype, device=dist_bkhw.device)
        a0 = int(orientation_anchor_idx[0])
        a1 = int(orientation_anchor_idx[1])
        active_lr = 0
        for b_i in range(int(bsz)):
            if has_coord_mask and coord_mask is not None:
                if (
                    float(coord_mask[b_i, a0].item()) <= 0.5
                    or float(coord_mask[b_i, a1].item()) <= 0.5
                ):
                    continue
            dist = dist_bkhw[b_i]
            px = (dist.sum(dim=1) * xs[None, :]).sum(dim=1)
            py = (dist.sum(dim=2) * ys[None, :]).sum(dim=1)
            ax = px[a1] - px[a0]
            ay = py[a1] - py[a0]
            an = torch.sqrt(ax * ax + ay * ay + 1e-8)
            for li, ri in lr_pairs:
                li_i = int(li)
                ri_i = int(ri)
                if has_coord_mask and coord_mask is not None:
                    if (
                        float(coord_mask[b_i, li_i].item()) <= 0.5
                        or float(coord_mask[b_i, ri_i].item()) <= 0.5
                    ):
                        continue
                active_lr += 1
                vx_l = px[li_i] - px[a0]
                vy_l = py[li_i] - py[a0]
                vx_r = px[ri_i] - px[a0]
                vy_r = py[ri_i] - py[a0]
                vn_l = torch.sqrt(vx_l * vx_l + vy_l * vy_l + 1e-8)
                vn_r = torch.sqrt(vx_r * vx_r + vy_r * vy_r + 1e-8)
                s_l = (ax * vy_l - ay * vx_l) / (an * vn_l + 1e-8)
                s_r = (ax * vy_r - ay * vx_r) / (an * vn_r + 1e-8)
                loss_acc = loss_acc + F.relu(s_l * s_r + margin)
        if active_lr > 0:
            side_loss = loss_acc / float(active_lr)

    return pair_overlap, pair_margin, side_loss


def ema_update_(
    ema_model: torch.nn.Module, model: torch.nn.Module, *, decay: float
) -> None:
    d = float(min(max(float(decay), 0.0), 0.999999))
    with torch.no_grad():
        msd = model.state_dict()
        for k, v_ema in ema_model.state_dict().items():
            v = msd.get(k)
            if v is None:
                continue
            if not torch.is_floating_point(v_ema):
                v_ema.copy_(v)
                continue
            v_ema.mul_(d).add_(v.detach(), alpha=(1.0 - d))


def canonicalize_lr_supervision_tensors(
    *,
    masks: torch.Tensor,
    coords: torch.Tensor,
    coord_mask: torch.Tensor,
    lr_pairs: Sequence[Tuple[int, int]],
    orientation_anchor_idx: Sequence[int],
    min_side_diff_px: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    if (
        not lr_pairs
        or len(orientation_anchor_idx) < 2
        or masks.ndim != 4
        or coords.ndim != 3
        or coord_mask.ndim != 2
    ):
        return masks, coords, coord_mask, 0

    out_masks = masks.clone()
    out_coords = coords.clone()
    out_coord_mask = coord_mask.clone()
    swaps = 0

    a0 = int(orientation_anchor_idx[0])
    a1 = int(orientation_anchor_idx[1])
    bsz = int(out_masks.shape[0])
    kpt_n = int(out_masks.shape[1])
    side_eps = float(max(0.0, min_side_diff_px))

    if a0 >= kpt_n or a1 >= kpt_n:
        return masks, coords, coord_mask, 0

    for b_i in range(bsz):
        if (
            float(out_coord_mask[b_i, a0].item()) <= 0.5
            or float(out_coord_mask[b_i, a1].item()) <= 0.5
        ):
            continue
        anchor0 = out_coords[b_i, a0]
        anchor1 = out_coords[b_i, a1]
        axis = anchor1 - anchor0
        ax = float(axis[0].item())
        ay = float(axis[1].item())
        if (ax * ax + ay * ay) <= 1e-6:
            continue
        for li_raw, ri_raw in lr_pairs:
            li = int(li_raw)
            ri = int(ri_raw)
            if li >= kpt_n or ri >= kpt_n:
                continue
            if (
                float(out_coord_mask[b_i, li].item()) <= 0.5
                or float(out_coord_mask[b_i, ri].item()) <= 0.5
            ):
                continue
            vec_l = out_coords[b_i, li] - anchor0
            vec_r = out_coords[b_i, ri] - anchor0
            side_l = ax * float(vec_l[1].item()) - ay * float(vec_l[0].item())
            side_r = ax * float(vec_r[1].item()) - ay * float(vec_r[0].item())
            if abs(side_l - side_r) <= side_eps:
                continue
            # Canonical orientation rule: left stays on the larger signed side.
            if side_l < side_r:
                tmp = out_masks[b_i, li].clone()
                out_masks[b_i, li] = out_masks[b_i, ri]
                out_masks[b_i, ri] = tmp

                tmpc = out_coords[b_i, li].clone()
                out_coords[b_i, li] = out_coords[b_i, ri]
                out_coords[b_i, ri] = tmpc

                tmpm = out_coord_mask[b_i, li].clone()
                out_coord_mask[b_i, li] = out_coord_mask[b_i, ri]
                out_coord_mask[b_i, ri] = tmpm
                swaps += 1

    return out_masks, out_coords, out_coord_mask, int(swaps)


def canonicalize_lr_gt_instances(
    *,
    gt_instances: Sequence[np.ndarray],
    image_hw: Tuple[int, int],
    lr_pairs: Sequence[Tuple[int, int]],
    orientation_anchor_idx: Sequence[int],
    min_side_diff_px: float = 1.0,
) -> tuple[List[np.ndarray], int]:
    if not gt_instances or not lr_pairs or len(orientation_anchor_idx) < 2:
        return list(gt_instances), 0
    h, w = int(image_hw[0]), int(image_hw[1])
    if h <= 0 or w <= 0:
        return list(gt_instances), 0

    a0 = int(orientation_anchor_idx[0])
    a1 = int(orientation_anchor_idx[1])
    side_eps = float(max(0.0, min_side_diff_px))
    out_instances: List[np.ndarray] = []
    swaps = 0

    for inst in gt_instances:
        arr = np.asarray(inst, dtype=np.float32).copy()
        if arr.ndim != 2 or arr.shape[1] < 2:
            out_instances.append(arr)
            continue
        if a0 >= int(arr.shape[0]) or a1 >= int(arr.shape[0]):
            out_instances.append(arr)
            continue

        a0v = float(arr[a0, 2]) if arr.shape[1] >= 3 else 2.0
        a1v = float(arr[a1, 2]) if arr.shape[1] >= 3 else 2.0
        if a0v <= 0.0 or a1v <= 0.0:
            out_instances.append(arr)
            continue

        anchor0 = np.asarray(
            [float(arr[a0, 0]) * float(w), float(arr[a0, 1]) * float(h)],
            dtype=np.float32,
        )
        anchor1 = np.asarray(
            [float(arr[a1, 0]) * float(w), float(arr[a1, 1]) * float(h)],
            dtype=np.float32,
        )
        axis = anchor1 - anchor0
        ax = float(axis[0])
        ay = float(axis[1])
        if (ax * ax + ay * ay) <= 1e-6:
            out_instances.append(arr)
            continue

        for li_raw, ri_raw in lr_pairs:
            li = int(li_raw)
            ri = int(ri_raw)
            if li >= int(arr.shape[0]) or ri >= int(arr.shape[0]):
                continue
            lv = float(arr[li, 2]) if arr.shape[1] >= 3 else 2.0
            rv = float(arr[ri, 2]) if arr.shape[1] >= 3 else 2.0
            if lv <= 0.0 or rv <= 0.0:
                continue

            pt_l = np.asarray(
                [float(arr[li, 0]) * float(w), float(arr[li, 1]) * float(h)],
                dtype=np.float32,
            )
            pt_r = np.asarray(
                [float(arr[ri, 0]) * float(w), float(arr[ri, 1]) * float(h)],
                dtype=np.float32,
            )
            vec_l = pt_l - anchor0
            vec_r = pt_r - anchor0
            side_l = ax * float(vec_l[1]) - ay * float(vec_l[0])
            side_r = ax * float(vec_r[1]) - ay * float(vec_r[0])
            if abs(side_l - side_r) <= side_eps:
                continue
            if side_l < side_r:
                tmp = arr[li].copy()
                arr[li] = arr[ri]
                arr[ri] = tmp
                swaps += 1

        out_instances.append(arr)

    return out_instances, int(swaps)


# Backward-compatible underscore aliases used by train.py and callers/tests.
_AP_IOU_THRESHOLDS = AP_IOU_THRESHOLDS
_PCK_DEFAULT_THRESHOLDS = PCK_DEFAULT_THRESHOLDS
_normalize_metric_name = normalize_metric_name
_metric_higher_is_better = metric_higher_is_better
_parse_weight_list = parse_weight_list
_pck_from_summary = pck_from_summary
_weighted_pck = weighted_pck
_resolve_selection_metric = resolve_selection_metric
_average_precision = average_precision
_oks_from_distance = oks_from_distance
_dice_loss = dice_loss
_soft_argmax_coords = soft_argmax_coords
_soft_argmax_coords_batched = soft_argmax_coords_batched
_spatial_softmax_from_logits = spatial_softmax_from_logits
_soft_argmax_coords_from_logits_batched = soft_argmax_coords_from_logits_batched
_argmax_coords_batched = argmax_coords_batched
_masked_bce_with_logits = masked_bce_with_logits
_masked_focal_bce_with_logits = masked_focal_bce_with_logits
_dice_loss_masked = dice_loss_masked
_instance_box_targets_from_masks = instance_box_targets_from_masks
_forward_kpt_logits = forward_kpt_logits
_compute_supervised_losses = compute_supervised_losses
_compute_lr_regularizer_losses = compute_lr_regularizer_losses
_ema_update_ = ema_update_
_coord_loss = coord_loss
_canonicalize_lr_supervision_tensors = canonicalize_lr_supervision_tensors
_canonicalize_lr_gt_instances = canonicalize_lr_gt_instances
