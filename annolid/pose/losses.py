"""Vectorized, zero-sync loss functions for FastPoseNet v2."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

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
    channel_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """CornerNet / CenterNet penalty-reduced focal loss over Gaussian heatmaps in [0, 1].

    When ``channel_mask`` is provided (shape ``(B, C)`` or broadcastable to ``logits``),
    channels with mask value ``0`` (undefined keypoints in panoptic multi-dataset
    training) contribute zero loss and zero gradient while defined-but-absent channels
    (mask value ``1``) retain full negative supervision.
    """
    logits_f = logits.float()
    targets_f = targets.float()
    probs = torch.clamp(torch.sigmoid(logits_f), min=1e-6, max=1.0 - 1e-6)
    pos_mask = targets_f.ge(0.999).to(probs.dtype)
    neg_mask = 1.0 - pos_mask
    neg_weights = torch.pow(torch.clamp(1.0 - targets_f, min=0.0), beta)

    pos_loss = -torch.log(probs) * torch.pow(1.0 - probs, alpha) * pos_mask
    neg_loss = (
        -torch.log(1.0 - probs) * torch.pow(probs, alpha) * neg_weights * neg_mask
    )

    if channel_mask is not None:
        cm = channel_mask.to(probs.dtype)
        if cm.ndim == 2:
            cm = cm.unsqueeze(-1).unsqueeze(-1)
        elif cm.ndim == 1:
            cm = cm.view(1, -1, 1, 1)
        pos_loss = pos_loss * cm
        neg_loss = neg_loss * cm
        pos_mask = pos_mask * cm

    denom = torch.clamp(pos_mask.sum(), min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / denom


def simcc_kl_loss(
    logits_x: torch.Tensor,
    logits_y: torch.Tensor,
    target_x: torch.Tensor,
    target_y: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """1D Gaussian KL-Divergence loss for SimCC coordinate distributions."""
    log_px = F.log_softmax(logits_x, dim=-1)
    log_py = F.log_softmax(logits_y, dim=-1)
    loss_x = -(target_x * log_px).sum(dim=-1)
    loss_y = -(target_y * log_py).sum(dim=-1)
    mask = valid_mask.to(loss_x.dtype)
    denom = torch.clamp(mask.sum(), min=1.0)
    return ((loss_x + loss_y) * mask).sum() / denom


def bone_vector_loss(
    pred_coords: torch.Tensor,
    gt_coords: torch.Tensor,
    valid_mask: torch.Tensor,
    edges: Sequence[Tuple[int, int]],
    *,
    norm_scale: float | torch.Tensor = 1.0,
) -> torch.Tensor:
    """Fully vectorized skeleton bone-vector consistency loss (zero GPU-CPU syncs).

    ``norm_scale`` may be a scalar float (frame-level normalization) or a per-instance
    tensor broadcastable to ``pred_coords[..., :1, :1]`` (instance-scale normalization).
    """
    k = int(pred_coords.shape[-2])
    valid_edges = [
        (int(a), int(b)) for a, b in edges if 0 <= int(a) < k and 0 <= int(b) < k
    ]
    if not valid_edges:
        return pred_coords.new_tensor(0.0)
    src = torch.tensor(
        [e[0] for e in valid_edges], device=pred_coords.device, dtype=torch.long
    )
    dst = torch.tensor(
        [e[1] for e in valid_edges], device=pred_coords.device, dtype=torch.long
    )
    if isinstance(norm_scale, torch.Tensor):
        scale: float | torch.Tensor = torch.clamp(
            norm_scale.to(device=pred_coords.device, dtype=pred_coords.dtype), min=1.0
        )
    else:
        scale = max(float(norm_scale), 1.0)
    pair_valid = (
        valid_mask.index_select(-1, src) * valid_mask.index_select(-1, dst)
    ).to(pred_coords.dtype)
    pred_vec = (
        pred_coords.index_select(-2, dst) - pred_coords.index_select(-2, src)
    ) / scale
    gt_vec = (gt_coords.index_select(-2, dst) - gt_coords.index_select(-2, src)) / scale
    diff = F.smooth_l1_loss(pred_vec, gt_vec, beta=0.05, reduction="none").sum(dim=-1)
    denom = torch.clamp(pair_valid.sum(), min=1.0)
    return (diff * pair_valid).sum() / denom


class FastPoseLoss(nn.Module):
    """Unified composite loss for ``single`` and ``multi`` FastPoseNet v2/v3 modes."""

    def __init__(
        self,
        *,
        mode: str = "single",
        skeleton_edges: Sequence[Tuple[int, int]] = (),
        input_hw: Tuple[int, int] = (256, 256),
        stride: int = 4,
        bone_weight: Optional[float] = None,
        center_offset_beta: float = 0.012,
        scale_normalized_loss: bool = False,
        oks_weight: float = 0.0,
        oks_sigma: float = 0.10,
        scale_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.mode = str(mode).strip().lower()
        self.skeleton_edges = tuple((int(a), int(b)) for a, b in skeleton_edges)
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.stride = int(stride)
        self.bone_weight = None if bone_weight is None else float(bone_weight)
        self.center_offset_beta = float(center_offset_beta)
        self.scale_normalized_loss = bool(scale_normalized_loss)
        self.oks_weight = float(oks_weight)
        self.oks_sigma = float(oks_sigma)
        self.scale_weight = float(scale_weight)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        first_tensor = next(
            (v for v in outputs.values() if isinstance(v, torch.Tensor)), None
        )
        dev_type = first_tensor.device.type if first_tensor is not None else "cpu"
        amp_dev = dev_type if dev_type in {"cuda", "cpu", "mps"} else "cpu"
        outputs_fp32 = {
            k: (
                v.float()
                if isinstance(v, torch.Tensor) and v.is_floating_point()
                else v
            )
            for k, v in outputs.items()
        }
        targets_fp32 = {
            k: (
                v.float()
                if isinstance(v, torch.Tensor) and v.is_floating_point()
                else v
            )
            for k, v in targets.items()
        }
        with torch.amp.autocast(device_type=amp_dev, enabled=False):
            if self.mode == "single":
                return self._forward_single(outputs_fp32, targets_fp32)
            return self._forward_multi(outputs_fp32, targets_fp32)

    def _forward_single(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        def_mask = targets.get("defined_mask")
        hm_loss = penalty_reduced_focal_loss(
            outputs["hm_logits"], targets["hm"], channel_mask=def_mask
        )

        h_in, w_in = self.input_hw
        scale = float(max(h_in, w_in))
        valid = targets["valid"].to(outputs["coords_dsnt"].dtype)
        if def_mask is not None:
            valid = valid * def_mask.to(valid.dtype)

        simcc_loss = simcc_kl_loss(
            outputs["simcc_x"],
            outputs["simcc_y"],
            targets["simcc_x"],
            targets["simcc_y"],
            valid,
        )

        denom = torch.clamp(valid.sum(), min=1.0)

        coord_dsnt_loss = (
            F.smooth_l1_loss(
                outputs["coords_dsnt"] / scale,
                targets["coords"] / scale,
                beta=0.015,
                reduction="none",
            ).sum(dim=-1)
            * valid
        ).sum() / denom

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
                beta=0.015,
                reduction="none",
            ).sum(dim=-1)
            * valid
        ).sum() / denom

        b_loss = bone_vector_loss(
            0.45 * sim_coords + 0.55 * outputs["coords_dsnt"],
            targets["coords"],
            valid,
            self.skeleton_edges,
            norm_scale=scale,
        )

        vis_raw = F.binary_cross_entropy_with_logits(
            outputs["vis_logits"],
            valid.to(outputs["vis_logits"].dtype),
            reduction="none",
        )
        if def_mask is not None:
            dm_v = def_mask.to(vis_raw.dtype)
            vis_loss = (vis_raw * dm_v).sum() / torch.clamp(dm_v.sum(), min=1.0)
        else:
            vis_loss = vis_raw.mean()

        bw_single = 5.0 if self.bone_weight is None else self.bone_weight
        total = (
            1.2 * hm_loss
            + 0.6 * simcc_loss
            + 12.0 * coord_dsnt_loss
            + 10.0 * coord_sim_loss
            + bw_single * b_loss
            + 0.5 * vis_loss
        )
        return total, {}

    def _forward_multi(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        def_mask = targets.get("kp_defined_mask")
        c_hm_loss = penalty_reduced_focal_loss(
            outputs["center_logits"], targets["center_hm"]
        )
        k_hm_loss = penalty_reduced_focal_loss(
            outputs["kp_logits"], targets["kp_hm"], channel_mask=def_mask
        )

        c_valid = targets["center_kp_valid"].to(outputs["center_offsets"].dtype)
        b, k, hc, wc = c_valid.shape
        if def_mask is not None:
            dm4 = def_mask.to(c_valid.dtype).view(b, k, 1, 1)
            c_valid = c_valid * dm4
        else:
            dm4 = None
        pred_coff = outputs["center_offsets"].reshape(b, k, 2, hc, wc)
        gt_coff = targets["center_offsets"].reshape(b, k, 2, hc, wc)
        grid_scale = float(max(hc, wc))
        c_denom = torch.clamp(c_valid.sum(), min=1.0)

        c_area = targets.get("center_area")
        if self.scale_normalized_loss and c_area is not None:
            # Per-instance characteristic scale s_i = sqrt(max(A_i, 16)) in stride-4 grid cells,
            # giving small animals (Openfield/TriMouse) identical relative gradient strength to MARS.
            inst_scale = torch.sqrt(
                torch.clamp(c_area.to(pred_coff.dtype), min=16.0)
            ).unsqueeze(2)  # (B, 1, 1, H_c, W_c)
            eff_beta = max(float(self.center_offset_beta), 0.04)
            coff_loss = (
                F.smooth_l1_loss(
                    pred_coff / inst_scale,
                    gt_coff / inst_scale,
                    beta=eff_beta,
                    reduction="none",
                ).sum(dim=2)
                * c_valid
            ).sum() / c_denom
        else:
            coff_loss = (
                F.smooth_l1_loss(
                    pred_coff / grid_scale,
                    gt_coff / grid_scale,
                    beta=self.center_offset_beta,
                    reduction="none",
                ).sum(dim=2)
                * c_valid
            ).sum() / c_denom

        # Optional direct differentiable COCO OKS loss on active center proposals.
        if self.oks_weight > 0.0 and c_area is not None:
            area_b = torch.clamp(
                c_area.to(pred_coff.dtype), min=16.0
            )  # (B, 1, H_c, W_c)
            d2 = ((pred_coff - gt_coff) ** 2).sum(dim=2)  # (B, K, H_c, W_c)
            oks_denom = 2.0 * area_b * ((2.0 * self.oks_sigma) ** 2)
            oks_sim = torch.exp(-d2 / torch.clamp(oks_denom, min=1e-4))
            oks_loss = ((1.0 - oks_sim) * c_valid).sum() / c_denom
        else:
            oks_loss = pred_coff.new_tensor(0.0)

        active_cells = c_valid.sum(dim=1) > 0.5
        p_act = pred_coff.permute(0, 3, 4, 1, 2)[active_cells]
        if p_act.shape[0] > 0:
            g_act = gt_coff.permute(0, 3, 4, 1, 2)[active_cells]
            v_act = c_valid.permute(0, 2, 3, 1)[active_cells]
            if self.scale_normalized_loss and c_area is not None:
                s_act = (
                    torch.sqrt(
                        torch.clamp(
                            c_area[:, 0].to(pred_coff.dtype)[active_cells], min=16.0
                        )
                    )
                    .unsqueeze(-1)
                    .unsqueeze(-1)
                )
                b_norm: float | torch.Tensor = s_act
            else:
                b_norm = grid_scale
            b_loss = bone_vector_loss(
                p_act,
                g_act,
                v_act,
                self.skeleton_edges,
                norm_scale=b_norm,
            )
        else:
            b_loss = pred_coff.new_tensor(0.0)

        c_mask = targets["center_mask"].to(outputs["center_kp_vis"].dtype)
        c_mask_exp = c_mask.expand(-1, k, -1, -1)
        if dm4 is not None:
            c_mask_exp = c_mask_exp * dm4.to(c_mask_exp.dtype)
        vis_bce = F.binary_cross_entropy_with_logits(
            outputs["center_kp_vis"], c_valid, reduction="none"
        )
        c_vis_loss = (vis_bce * c_mask_exp).sum() / torch.clamp(
            c_mask_exp.sum(), min=1.0
        )

        # Optional per-instance (w_grid, h_grid) log-scale regression at active centers.
        if (
            self.scale_weight > 0.0
            and "center_scale" in outputs
            and "center_scale" in targets
        ):
            pred_sc = torch.log(torch.clamp(outputs["center_scale"], min=1.0))
            gt_sc = torch.log(
                torch.clamp(targets["center_scale"].to(pred_sc.dtype), min=1.0)
            )
            sc_mask = c_mask.expand(-1, 2, -1, -1)
            scale_loss = (
                F.smooth_l1_loss(pred_sc, gt_sc, beta=0.1, reduction="none") * sc_mask
            ).sum() / torch.clamp(sc_mask.sum(), min=1.0)
        else:
            scale_loss = pred_coff.new_tensor(0.0)

        # High-resolution (stride-2/4) local keypoint sub-pixel offsets.
        k_mask = targets["kp_off_mask"].to(outputs["kp_offsets"].dtype)
        if dm4 is not None:
            k_mask = k_mask * dm4.to(k_mask.dtype)
        _b, _k, hk, wk = k_mask.shape
        pred_koff = outputs["kp_offsets"].reshape(b, k, 2, hk, wk)
        gt_koff = targets["kp_offsets"].reshape(b, k, 2, hk, wk)
        koff_loss = (
            F.smooth_l1_loss(pred_koff, gt_koff, beta=0.1, reduction="none").sum(dim=2)
            * k_mask
        ).sum() / torch.clamp(k_mask.sum(), min=1.0)

        coff_w = 5.5 if (self.scale_normalized_loss and c_area is not None) else 40.0
        default_bw = (
            2.5 if (self.scale_normalized_loss and c_area is not None) else 18.0
        )
        bw_multi = default_bw if self.bone_weight is None else self.bone_weight
        total = (
            1.5 * c_hm_loss
            + 2.5 * k_hm_loss
            + coff_w * coff_loss
            + bw_multi * b_loss
            + 0.8 * c_vis_loss
            + 5.0 * koff_loss
            + self.oks_weight * oks_loss
            + self.scale_weight * scale_loss
        )
        return total, {}
