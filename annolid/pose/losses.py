"""Loss functions for FastPoseNet (Focal Heatmap, 1D SimCC KL-Div, Wing/SmoothL1, Bone Vector)."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "penalty_reduced_focal_loss",
    "simcc_kl_loss",
    "bone_vector_loss",
    "FastPoseLoss",
]


def penalty_reduced_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    alpha: float = 2.0,
    beta: float = 4.0,
) -> torch.Tensor:
    """CornerNet / CenterNet penalty-reduced focal loss over Gaussian heatmaps in [0, 1].

    Unlike plain MSE (used by classic UNet/SLEAP), focal loss prevents the 99%
    zero-background pixels from overwhelming positive peaks AND sharply suppresses
    false positives on negative (empty background) frames.
    """
    probs = torch.clamp(torch.sigmoid(logits), min=1e-6, max=1.0 - 1e-6)
    pos_mask = targets.ge(0.999).to(probs.dtype)
    neg_mask = 1.0 - pos_mask
    neg_weights = torch.pow(1.0 - targets, beta)

    pos_loss = -torch.log(probs) * torch.pow(1.0 - probs, alpha) * pos_mask
    neg_loss = (
        -torch.log(1.0 - probs) * torch.pow(probs, alpha) * neg_weights * neg_mask
    )

    num_pos = pos_mask.sum()
    denom = torch.clamp(num_pos, min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / denom


def simcc_kl_loss(
    logits_x: torch.Tensor,
    logits_y: torch.Tensor,
    target_x: torch.Tensor,
    target_y: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """1D Gaussian KL-Divergence loss for SimCC coordinate distributions."""
    # logits_x: (B, K, W), target_x: (B, K, W) normalized probability distributions
    log_px = F.log_softmax(logits_x, dim=-1)
    log_py = F.log_softmax(logits_y, dim=-1)
    # Cross-entropy term H(target, pred) — equivalent to KL up to constant entropy.
    loss_x = -(target_x * log_px).sum(dim=-1)  # (B, K)
    loss_y = -(target_y * log_py).sum(dim=-1)  # (B, K)
    mask = valid_mask.to(loss_x.dtype)
    denom = torch.clamp(mask.sum(), min=1.0)
    return ((loss_x + loss_y) * mask).sum() / denom


def bone_vector_loss(
    pred_coords: torch.Tensor,
    gt_coords: torch.Tensor,
    valid_mask: torch.Tensor,
    edges: Sequence[Tuple[int, int]],
    *,
    norm_scale: float = 1.0,
) -> torch.Tensor:
    """Skeleton bone-vector consistency loss: enforces accurate relative limb vectors."""
    if not edges:
        return pred_coords.new_tensor(0.0)
    losses = []
    denom_sum = pred_coords.new_tensor(0.0)
    scale = max(float(norm_scale), 1.0)
    for a, b in edges:
        if a >= pred_coords.shape[-2] or b >= pred_coords.shape[-2]:
            continue
        pair_valid = (valid_mask[..., a] * valid_mask[..., b]).to(pred_coords.dtype)
        if pair_valid.sum() <= 0:
            continue
        pred_vec = (pred_coords[..., b, :] - pred_coords[..., a, :]) / scale
        gt_vec = (gt_coords[..., b, :] - gt_coords[..., a, :]) / scale
        diff = F.smooth_l1_loss(pred_vec, gt_vec, beta=0.05, reduction="none").sum(
            dim=-1
        )
        losses.append((diff * pair_valid).sum())
        denom_sum = denom_sum + pair_valid.sum()
    if not losses or float(denom_sum.item()) <= 0.0:
        return pred_coords.new_tensor(0.0)
    return sum(losses) / torch.clamp(denom_sum, min=1.0)


class FastPoseLoss(nn.Module):
    """Unified composite loss for ``single`` and ``multi`` FastPoseNet modes."""

    def __init__(
        self,
        *,
        mode: str = "single",
        skeleton_edges: Sequence[Tuple[int, int]] = (),
        input_hw: Tuple[int, int] = (256, 256),
        stride: int = 4,
    ) -> None:
        super().__init__()
        self.mode = str(mode).strip().lower()
        self.skeleton_edges = tuple((int(a), int(b)) for a, b in skeleton_edges)
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.stride = int(stride)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if self.mode == "single":
            return self._forward_single(outputs, targets)
        return self._forward_multi(outputs, targets)

    def _forward_single(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        hm_loss = penalty_reduced_focal_loss(outputs["hm_logits"], targets["hm"])
        simcc_loss = simcc_kl_loss(
            outputs["simcc_x"],
            outputs["simcc_y"],
            targets["simcc_x"],
            targets["simcc_y"],
            targets["valid"],
        )

        # Direct continuous coordinate loss (normalized by input size) on DSNT + SimCC.
        h_in, w_in = self.input_hw
        scale = float(max(h_in, w_in))
        valid = targets["valid"].to(outputs["coords_dsnt"].dtype)  # (B, K)
        denom = torch.clamp(valid.sum(), min=1.0)

        coord_dsnt_loss = (
            F.smooth_l1_loss(
                outputs["coords_dsnt"] / scale,
                targets["coords"] / scale,
                beta=0.02,
                reduction="none",
            ).sum(dim=-1)
            * valid
        ).sum() / denom

        # Soft-argmax coordinate supervision on SimCC predictions as well.
        px = F.softmax(outputs["simcc_x"], dim=-1)
        py = F.softmax(outputs["simcc_y"], dim=-1)
        xs = torch.arange(w_in, device=px.device, dtype=px.dtype) + 0.5
        ys = torch.arange(h_in, device=py.device, dtype=py.dtype) + 0.5
        sim_coords = torch.stack(
            [
                (px * xs.view(1, 1, w_in)).sum(dim=-1),
                (py * ys.view(1, 1, h_in)).sum(dim=-1),
            ],
            dim=-1,
        )
        coord_sim_loss = (
            F.smooth_l1_loss(
                sim_coords / scale,
                targets["coords"] / scale,
                beta=0.02,
                reduction="none",
            ).sum(dim=-1)
            * valid
        ).sum() / denom

        b_loss = bone_vector_loss(
            0.6 * sim_coords + 0.4 * outputs["coords_dsnt"],
            targets["coords"],
            valid,
            self.skeleton_edges,
            norm_scale=scale,
        )

        vis_loss = F.binary_cross_entropy_with_logits(
            outputs["vis_logits"], targets["valid"].to(outputs["vis_logits"].dtype)
        )

        total = (
            1.0 * hm_loss
            + 0.5 * simcc_loss
            + 8.0 * coord_dsnt_loss
            + 8.0 * coord_sim_loss
            + 4.0 * b_loss
            + 0.5 * vis_loss
        )
        metrics = {
            "loss": float(total.detach().item()),
            "hm": float(hm_loss.detach().item()),
            "simcc": float(simcc_loss.detach().item()),
            "coord": float((coord_dsnt_loss + coord_sim_loss).detach().item()),
            "bone": float(b_loss.detach().item()),
            "vis": float(vis_loss.detach().item()),
        }
        return total, metrics

    def _forward_multi(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        c_hm_loss = penalty_reduced_focal_loss(
            outputs["center_logits"], targets["center_hm"]
        )
        k_hm_loss = penalty_reduced_focal_loss(outputs["kp_logits"], targets["kp_hm"])

        # Center-to-keypoint displacement & visibility at GT instance center pixels.
        # center_mask: (B, 1, H4, W4), center_kp_valid: (B, K, H4, W4)
        c_valid = targets["center_kp_valid"].to(outputs["center_offsets"].dtype)
        b, k, h4, w4 = c_valid.shape
        pred_coff = outputs["center_offsets"].reshape(b, k, 2, h4, w4)
        gt_coff = targets["center_offsets"].reshape(b, k, 2, h4, w4)
        # Scale by grid size so smooth_l1 beta is scale-invariant.
        grid_scale = float(max(h4, w4))
        c_denom = torch.clamp(c_valid.sum(), min=1.0)
        coff_loss = (
            F.smooth_l1_loss(
                pred_coff / grid_scale,
                gt_coff / grid_scale,
                beta=0.04,
                reduction="none",
            ).sum(dim=2)
            * c_valid
        ).sum() / c_denom

        # Bone vector consistency across center-to-keypoint displacements at GT centers!
        # Permute to (B, H4, W4, K, 2) for bone_vector_loss.
        b_loss = bone_vector_loss(
            pred_coff.permute(0, 3, 4, 1, 2),
            gt_coff.permute(0, 3, 4, 1, 2),
            c_valid.permute(0, 2, 3, 1),
            self.skeleton_edges,
            norm_scale=grid_scale,
        )

        # Per-keypoint visibility at GT center locations.
        c_mask = targets["center_mask"].to(
            outputs["center_kp_vis"].dtype
        )  # (B, 1, H4, W4)
        c_mask_exp = c_mask.expand(-1, k, -1, -1)
        vis_bce = F.binary_cross_entropy_with_logits(
            outputs["center_kp_vis"], c_valid, reduction="none"
        )
        c_vis_loss = (vis_bce * c_mask_exp).sum() / torch.clamp(
            c_mask_exp.sum(), min=1.0
        )

        # Local keypoint sub-pixel offsets at GT keypoint pixels.
        k_mask = targets["kp_off_mask"].to(
            outputs["kp_offsets"].dtype
        )  # (B, K, H4, W4)
        pred_koff = outputs["kp_offsets"].reshape(b, k, 2, h4, w4)
        gt_koff = targets["kp_offsets"].reshape(b, k, 2, h4, w4)
        koff_loss = (
            F.smooth_l1_loss(pred_koff, gt_koff, beta=0.1, reduction="none").sum(dim=2)
            * k_mask
        ).sum() / torch.clamp(k_mask.sum(), min=1.0)

        total = (
            1.5 * c_hm_loss
            + 1.5 * k_hm_loss
            + 36.0 * coff_loss
            + 16.0 * b_loss
            + 0.8 * c_vis_loss
            + 3.0 * koff_loss
        )
        metrics = {
            "loss": float(total.detach().item()),
            "center_hm": float(c_hm_loss.detach().item()),
            "kp_hm": float(k_hm_loss.detach().item()),
            "center_off": float(coff_loss.detach().item()),
            "bone": float(b_loss.detach().item()),
            "kp_off": float(koff_loss.detach().item()),
        }
        return total, metrics
