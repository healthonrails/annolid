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
    "teacher_udp_flip_tta_forward",
    "compute_fastpose_kd_loss",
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
        symmetry_pairs: Sequence[Tuple[int, int]] = (),
        single_v4_loss: bool = False,
    ) -> None:
        super().__init__()
        self.mode = str(mode).strip().lower()
        self.skeleton_edges = tuple((int(a), int(b)) for a, b in skeleton_edges)
        self.symmetry_pairs = tuple((int(a), int(b)) for a, b in symmetry_pairs)
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.stride = int(stride)
        self.bone_weight = None if bone_weight is None else float(bone_weight)
        self.center_offset_beta = float(center_offset_beta)
        self.scale_normalized_loss = bool(scale_normalized_loss)
        self.oks_weight = float(oks_weight)
        self.oks_sigma = float(oks_sigma)
        self.scale_weight = float(scale_weight)
        self.single_v4_loss = bool(single_v4_loss)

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
        valid = targets["valid"].to(outputs["hm_logits"].dtype)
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

        # FastPose v4 single-animal loss: removes global-2D-DSNT background tail-pull
        # conflict with focal heatmaps and normalizes coordinates/bones/OKS/chirality
        # by per-instance animal scale instead of full-frame dimensions.
        if self.single_v4_loss or "coords_dsnt" not in outputs:
            coords = targets["coords"].to(outputs["simcc_x"].dtype)
            b = int(coords.shape[0])
            inst_scales = []
            for bi in range(b):
                vm = valid[bi] > 0.5
                if int(vm.sum().item()) >= 2:
                    pts = coords[bi, vm]
                    bw = torch.clamp(pts[:, 0].max() - pts[:, 0].min(), min=12.0)
                    bh = torch.clamp(pts[:, 1].max() - pts[:, 1].min(), min=12.0)
                    inst_scales.append(torch.sqrt(torch.clamp(bw * bh, min=256.0)))
                else:
                    inst_scales.append(coords.new_tensor(64.0))
            inst_s = torch.stack(inst_scales).view(b, 1, 1)

            px = F.softmax(outputs["simcc_x"] * 2.0, dim=-1)
            py = F.softmax(outputs["simcc_y"] * 2.0, dim=-1)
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
                    sim_coords / inst_s,
                    coords / inst_s,
                    beta=0.04,
                    reduction="none",
                ).sum(dim=-1)
                * valid
            ).sum() / denom
            b_loss = bone_vector_loss(
                sim_coords,
                coords,
                valid,
                self.skeleton_edges,
                norm_scale=inst_s,
            )
            area_i = inst_s.squeeze(-1) ** 2  # (B, 1)
            d2 = ((sim_coords - coords) ** 2).sum(dim=-1)
            oks_denom = 2.0 * area_i * ((2.0 * self.oks_sigma) ** 2)
            oks_loss = (
                (1.0 - torch.exp(-d2 / torch.clamp(oks_denom, min=1e-4))) * valid
            ).sum() / denom

            chiral_loss = sim_coords.new_tensor(0.0)
            k = int(coords.shape[1])
            valid_syms = [
                (int(a), int(b_idx))
                for a, b_idx in self.symmetry_pairs
                if 0 <= int(a) < k and 0 <= int(b_idx) < k
            ]
            if valid_syms:
                c_cnt = torch.clamp(valid.sum(dim=1, keepdim=True), min=1.0).unsqueeze(
                    -1
                )
                gt_ctr = (coords * valid.unsqueeze(-1)).sum(dim=1, keepdim=True) / c_cnt
                pr_ctr = (sim_coords * valid.unsqueeze(-1)).sum(
                    dim=1, keepdim=True
                ) / c_cnt
                li = torch.tensor(
                    [p[0] for p in valid_syms], device=coords.device, dtype=torch.long
                )
                ri = torch.tensor(
                    [p[1] for p in valid_syms], device=coords.device, dtype=torch.long
                )
                sv = valid.index_select(1, li) * valid.index_select(1, ri)
                pl = (sim_coords - pr_ctr).index_select(1, li)
                pr = (sim_coords - pr_ctr).index_select(1, ri)
                gl = (coords - gt_ctr).index_select(1, li)
                gr = (coords - gt_ctr).index_select(1, ri)
                pc = (pl[:, :, 0] * pr[:, :, 1] - pl[:, :, 1] * pr[:, :, 0]) / area_i
                gc = (gl[:, :, 0] * gr[:, :, 1] - gl[:, :, 1] * gr[:, :, 0]) / area_i
                chiral_loss = (
                    F.smooth_l1_loss(pc, gc, beta=0.05, reduction="none") * sv
                ).sum() / torch.clamp(sv.sum(), min=1.0)

            bw_v4 = 2.5 if self.bone_weight is None else self.bone_weight
            total = (
                2.5 * hm_loss
                + 2.5 * simcc_loss
                + 4.0 * coord_sim_loss
                + bw_v4 * b_loss
                + 1.0 * oks_loss
                + 0.8 * chiral_loss
                + 0.5 * vis_loss
            )
            return total, {}

        scale = float(max(h_in, w_in))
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


def _shift_x_left_torch(t: torch.Tensor, delta: float) -> torch.Tensor:
    """Linear shift left by ``delta`` grid cells along the last axis (UDP flip alignment).

    Evaluating ``f(x + delta)`` shifts a peak located at ``g + delta`` left to ``g``.
    """
    if delta <= 0.0 or t.shape[-1] <= 1:
        return t
    right = torch.cat([t[..., 1:], t[..., -1:]], dim=-1)
    return (1.0 - delta) * t + delta * right


def _blend_prob_logits_torch(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """Blend two heatmap logit maps in probability space and return equivalent logits."""
    p = 0.5 * (torch.sigmoid(z1.float()) + torch.sigmoid(z2.float()))
    p = torch.clamp(p, 1e-6, 1.0 - 1e-6)
    return torch.log(p / (1.0 - p))


@torch.no_grad()
def teacher_udp_flip_tta_forward(
    teacher: nn.Module,
    imgs: torch.Tensor,
    symmetry_pairs: Sequence[Tuple[int, int]] = (),
    *,
    use_flip_tta: bool = True,
    teacher_hw: Optional[Tuple[int, int]] = None,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Run a frozen FastPoseNet teacher (with optional exact UDP-aligned Flip-TTA).

    Produces denoised teacher logits, offsets, and FPN context features aligned to the
    student's input resolution so edge students inherit Flip-TTA precision at zero test-time cost.
    """
    t_in = imgs
    if teacher_hw is not None and (int(imgs.shape[2]), int(imgs.shape[3])) != (
        int(teacher_hw[0]),
        int(teacher_hw[1]),
    ):
        t_in = F.interpolate(
            imgs,
            size=(int(teacher_hw[0]), int(teacher_hw[1])),
            mode="bilinear",
            align_corners=False,
        )

    fkp1, fctx1 = teacher.forward_features(t_in)
    t_mode = str(getattr(teacher, "mode", "multi")).strip().lower()
    if t_mode == "single":
        o1 = teacher.head(
            fkp1, fctx1, input_hw=(int(t_in.shape[2]), int(t_in.shape[3]))
        )
    else:
        o1 = teacher.head(fkp1, fctx1)

    if not use_flip_tta:
        blended = dict(o1)
        t_ctx = fctx1
    else:
        t_in_f = torch.flip(t_in, dims=[3])
        fkp2, fctx2 = teacher.forward_features(t_in_f)
        if t_mode == "single":
            o2 = teacher.head(
                fkp2, fctx2, input_hw=(int(t_in.shape[2]), int(t_in.shape[3]))
            )
            k = int(o1["hm_logits"].shape[1])
        else:
            o2 = teacher.head(fkp2, fctx2)
            k = int(o1["kp_logits"].shape[1])

        perm = list(range(k))
        for a, b_idx in symmetry_pairs:
            if 0 <= int(a) < k and 0 <= int(b_idx) < k:
                perm[int(a)] = int(b_idx)
                perm[int(b_idx)] = int(a)
        perm_t = torch.tensor(perm, device=imgs.device, dtype=torch.long)

        if t_mode == "single":
            hm_delta = float(o1["hm_logits"].shape[-1]) / float(t_in.shape[3])
            hm_f = _shift_x_left_torch(
                torch.flip(o2["hm_logits"], dims=[3]).index_select(1, perm_t), hm_delta
            )
            sx_f = torch.flip(o2["simcc_x"], dims=[2]).index_select(1, perm_t)
            if sx_f.shape[-1] > 1:
                sx_f = torch.cat([sx_f[:, :, 1:], sx_f[:, :, -1:]], dim=-1)
            sy_f = o2["simcc_y"].index_select(1, perm_t)
            vis_f = o2["vis_logits"].index_select(1, perm_t)
            blended = {
                "hm_logits": _blend_prob_logits_torch(o1["hm_logits"], hm_f),
                "simcc_x": 0.5 * (o1["simcc_x"] + sx_f),
                "simcc_y": 0.5 * (o1["simcc_y"] + sy_f),
                "vis_logits": 0.5 * (o1["vis_logits"] + vis_f),
            }
            ctx_delta = float(fctx1.shape[-1]) / float(t_in.shape[3])
            t_ctx = 0.5 * (
                fctx1 + _shift_x_left_torch(torch.flip(fctx2, dims=[3]), ctx_delta)
            )
        else:
            b, _k, hk, wk = o1["kp_logits"].shape
            _, _, hc, wc = o1["center_logits"].shape
            c_delta = float(wc) / float(t_in.shape[3])
            k_delta = float(wk) / float(t_in.shape[3])

            c_hm_f = _shift_x_left_torch(
                torch.flip(o2["center_logits"], dims=[3]), c_delta
            )
            k_hm_f = _shift_x_left_torch(
                torch.flip(o2["kp_logits"], dims=[3]).index_select(1, perm_t), k_delta
            )
            c_vis_f = _shift_x_left_torch(
                torch.flip(o2["center_kp_vis"], dims=[3]).index_select(1, perm_t),
                c_delta,
            )
            c_off_f = _shift_x_left_torch(
                torch.flip(o2["center_offsets"], dims=[3])
                .reshape(b, k, 2, hc, wc)
                .index_select(1, perm_t),
                c_delta,
            ).clone()
            c_off_f[:, :, 0] = -c_off_f[:, :, 0]
            c_off_f = c_off_f.reshape(b, 2 * k, hc, wc)

            k_off_f = _shift_x_left_torch(
                torch.flip(o2["kp_offsets"], dims=[3])
                .reshape(b, k, 2, hk, wk)
                .index_select(1, perm_t),
                k_delta,
            ).clone()
            k_off_f[:, :, 0] = -k_off_f[:, :, 0]
            k_off_f = k_off_f.reshape(b, 2 * k, hk, wk)

            blended = {
                "center_logits": _blend_prob_logits_torch(o1["center_logits"], c_hm_f),
                "center_offsets": 0.5 * (o1["center_offsets"] + c_off_f),
                "center_kp_vis": 0.5 * (o1["center_kp_vis"] + c_vis_f),
                "kp_logits": _blend_prob_logits_torch(o1["kp_logits"], k_hm_f),
                "kp_offsets": 0.5 * (o1["kp_offsets"] + k_off_f),
            }
            if "center_scale" in o1 and "center_scale" in o2:
                sc_f = _shift_x_left_torch(
                    torch.flip(o2["center_scale"], dims=[3]), c_delta
                )
                blended["center_scale"] = 0.5 * (o1["center_scale"] + sc_f)
            t_ctx = 0.5 * (
                fctx1 + _shift_x_left_torch(torch.flip(fctx2, dims=[3]), c_delta)
            )

    # Align teacher spatial maps if student trains at a different input resolution.
    if t_mode == "multi":
        sh = max(1, int(imgs.shape[2]) // 4)
        sw = max(1, int(imgs.shape[3]) // 4)
        hc, wc = (
            int(blended["center_logits"].shape[2]),
            int(blended["center_logits"].shape[3]),
        )
        if (hc, wc) != (sh, sw):
            b = int(blended["center_logits"].shape[0])
            k = int(blended["kp_logits"].shape[1])
            sx_r = float(sw) / float(wc)
            sy_r = float(sh) / float(hc)
            blended["center_logits"] = F.interpolate(
                blended["center_logits"],
                size=(sh, sw),
                mode="bilinear",
                align_corners=False,
            )
            blended["kp_logits"] = F.interpolate(
                blended["kp_logits"],
                size=(sh, sw),
                mode="bilinear",
                align_corners=False,
            )
            blended["center_kp_vis"] = F.interpolate(
                blended["center_kp_vis"],
                size=(sh, sw),
                mode="bilinear",
                align_corners=False,
            )
            co = F.interpolate(
                blended["center_offsets"],
                size=(sh, sw),
                mode="bilinear",
                align_corners=False,
            ).reshape(b, k, 2, sh, sw)
            co[:, :, 0] *= sx_r
            co[:, :, 1] *= sy_r
            blended["center_offsets"] = co.reshape(b, 2 * k, sh, sw)
            t_ctx = F.interpolate(
                t_ctx, size=(sh, sw), mode="bilinear", align_corners=False
            )
    return blended, t_ctx


def compute_fastpose_kd_loss(
    student_out: Dict[str, torch.Tensor],
    teacher_out: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    *,
    mode: str = "multi",
    student_ctx: Optional[torch.Tensor] = None,
    teacher_ctx: Optional[torch.Tensor] = None,
    cwd_proj: Optional[nn.Module] = None,
    cwd_weight: float = 1.5,
    cwd_temp: float = 4.0,
) -> torch.Tensor:
    """Foreground-weighted DWPose/CWD teacher-student distillation loss (zero inference cost)."""
    if str(mode).strip().lower() == "single":
        s_hm = student_out["hm_logits"].float()
        t_hm_raw = teacher_out["hm_logits"].float().detach()
        if t_hm_raw.shape[-2:] != s_hm.shape[-2:]:
            t_hm_p = F.interpolate(
                torch.sigmoid(t_hm_raw),
                size=s_hm.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        else:
            t_hm_p = torch.sigmoid(t_hm_raw)
        w_fg = 1.0 + 12.0 * torch.maximum(targets["hm"].float(), t_hm_p)
        l_hm = (
            F.binary_cross_entropy_with_logits(s_hm, t_hm_p, reduction="none") * w_fg
        ).mean()
        k = max(1, int(s_hm.shape[1]))
        t_sx = teacher_out["simcc_x"].float().detach()
        t_sy = teacher_out["simcc_y"].float().detach()
        s_sx = student_out["simcc_x"].float()
        s_sy = student_out["simcc_y"].float()
        if t_sx.shape[-1] != s_sx.shape[-1]:
            t_sx = F.interpolate(
                t_sx, size=s_sx.shape[-1], mode="linear", align_corners=False
            )
        if t_sy.shape[-1] != s_sy.shape[-1]:
            t_sy = F.interpolate(
                t_sy, size=s_sy.shape[-1], mode="linear", align_corners=False
            )
        l_sx = F.kl_div(
            F.log_softmax(s_sx, dim=-1),
            F.softmax(t_sx, dim=-1),
            reduction="batchmean",
        ) / float(k)
        l_sy = F.kl_div(
            F.log_softmax(s_sy, dim=-1),
            F.softmax(t_sy, dim=-1),
            reduction="batchmean",
        ) / float(k)
        total = 2.0 * l_hm + 1.5 * (l_sx + l_sy)
    else:
        tc_p = torch.sigmoid(teacher_out["center_logits"].float()).detach()
        wc_fg = 1.0 + 12.0 * torch.maximum(targets["center_hm"].float(), tc_p)
        l_chm = (
            F.binary_cross_entropy_with_logits(
                student_out["center_logits"].float(), tc_p, reduction="none"
            )
            * wc_fg
        ).mean()

        s_klog = student_out["kp_logits"].float()
        t_klog = teacher_out["kp_logits"].float().detach()
        if t_klog.shape[-2:] != s_klog.shape[-2:]:
            tk_p = F.interpolate(
                torch.sigmoid(t_klog),
                size=s_klog.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        else:
            tk_p = torch.sigmoid(t_klog)
        wk_fg = 1.0 + 12.0 * torch.maximum(targets["kp_hm"].float(), tk_p)
        l_khm_map = (
            F.binary_cross_entropy_with_logits(s_klog, tk_p, reduction="none") * wk_fg
        )
        def_mask = targets.get("kp_defined_mask")
        if def_mask is not None:
            dm4 = def_mask.float().unsqueeze(-1).unsqueeze(-1)
            l_khm = (l_khm_map * dm4).sum() / torch.clamp(
                dm4.sum() * float(s_klog.shape[2] * s_klog.shape[3]), min=1.0
            )
        else:
            l_khm = l_khm_map.mean()

        c_valid = targets["center_kp_valid"].float()
        b, k, hc, wc = c_valid.shape
        if def_mask is not None:
            c_valid = c_valid * def_mask.float().view(b, k, 1, 1)
        c_area = targets.get("center_area")
        if c_area is not None:
            inst_sc = torch.sqrt(torch.clamp(c_area.float(), min=16.0)).unsqueeze(2)
        else:
            inst_sc = c_valid.new_tensor(float(max(hc, wc)))
        s_co = student_out["center_offsets"].float().reshape(b, k, 2, hc, wc)
        t_co = teacher_out["center_offsets"].float().detach().reshape(b, k, 2, hc, wc)
        l_coff = (
            F.smooth_l1_loss(
                s_co / inst_sc, t_co / inst_sc, beta=0.05, reduction="none"
            ).sum(dim=2)
            * c_valid
        ).sum() / torch.clamp(c_valid.sum(), min=1.0)

        c_mask = targets["center_mask"].float().expand(-1, k, -1, -1)
        if def_mask is not None:
            c_mask = c_mask * def_mask.float().view(b, k, 1, 1)
        t_vp = torch.sigmoid(teacher_out["center_kp_vis"].float()).detach()
        l_vis = (
            F.binary_cross_entropy_with_logits(
                student_out["center_kp_vis"].float(), t_vp, reduction="none"
            )
            * c_mask
        ).sum() / torch.clamp(c_mask.sum(), min=1.0)

        total = 2.0 * l_chm + 2.5 * l_khm + 4.0 * l_coff + 0.5 * l_vis

    if (
        float(cwd_weight) > 0.0
        and student_ctx is not None
        and teacher_ctx is not None
        and cwd_proj is not None
    ):
        sp = cwd_proj(student_ctx.float())
        tp = teacher_ctx.float().detach()
        if sp.shape[-2:] != tp.shape[-2:]:
            tp = F.interpolate(
                tp, size=sp.shape[-2:], mode="bilinear", align_corners=False
            )
        b_, c_, h_, w_ = tp.shape
        t_prob = F.softmax((tp / float(cwd_temp)).reshape(b_, c_, h_ * w_), dim=-1)
        s_logp = F.log_softmax((sp / float(cwd_temp)).reshape(b_, c_, h_ * w_), dim=-1)
        l_cwd = (
            F.kl_div(s_logp, t_prob, reduction="batchmean")
            * (float(cwd_temp) ** 2)
            / float(max(1, c_))
        )
        total = total + float(cwd_weight) * l_cwd
    return total
