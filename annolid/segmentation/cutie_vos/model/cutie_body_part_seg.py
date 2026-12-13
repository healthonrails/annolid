"""Lightweight Tucker-2 temporal semantic body-part segmentation head for Compressed CUTIE.

Branches off Compressed CUTIE's per-object decoder features (``p4`` stride 4,
``p8`` stride 8, tracked object mask) + canonical object-centered ROI crop and
recurrent previous-frame body-part probability memory to predict dense 6-class
anatomical part masks: ``{0: background, 1: head, 2: snout, 3: ear, 4: torso, 5: tail}``.

Predicted part probability maps feed directly into
:func:`annolid.postprocessing.body_part_to_pose.extract_pose_from_part_masks`
for segmentation-driven pose estimation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from annolid.data.body_part_dataset import SEMANTIC_PART_NAMES
from annolid.segmentation.cutie_vos.model.cutie_pose import _TuckerResBlock


@dataclass(frozen=True)
class CutieBodyPartSegConfig:
    """Configuration for :class:`CutieBodyPartSegHead`.

    Default values match ``v1`` checkpoints for strict backward compatibility.
    Use :meth:`v2_default` for coat-contrast-invariant foreground RGB
    normalization and explicit multi-scale mask geometry channels.
    """

    num_classes: int = len(SEMANTIC_PART_NAMES)  # 6: bg, head, snout, ear, torso, tail
    class_names: Tuple[str, ...] = SEMANTIC_PART_NAMES
    c_p4: int = 128
    c_p8: int = 128
    hidden_dim: int = 96
    tucker_rank: int = 48
    roi_size: int = 64
    feat_size: int = 32
    roi_pad_scale: float = 1.50
    min_roi_px: float = 64.0
    img_dropout_p: float = 0.20
    use_fg_norm_rgb: bool = False
    use_mask_geometry: bool = False

    @classmethod
    def v2_default(cls) -> "CutieBodyPartSegConfig":
        """Coat-invariant + mask-geometry v2 preset (~284K params, ~581 KB fp16)."""
        return cls(
            use_fg_norm_rgb=True,
            use_mask_geometry=True,
        )


def normalize_roi_foreground_rgb(
    img_roi: torch.Tensor,
    mask_roi: torch.Tensor,
    *,
    mask_thresh: float = 0.35,
    bg_attenuation: float = 0.25,
) -> torch.Tensor:
    """Apply per-instance foreground z-score normalization for coat/lighting invariance.

    Normalizes RGB intensities relative to each animal's foreground mean and
    standard deviation inside ``mask_roi`` while softly attenuating distant
    background bedding outside a dilated contour halo. Eliminates black-vs-white
    coat contrast shift and dark-corner illumination bias with zero parameters.
    """
    fg = (mask_roi > mask_thresh).to(img_roi.dtype)
    fg_sum = fg.sum(dim=(-2, -1), keepdim=True)
    has_fg = fg_sum >= 4.0
    denom = fg_sum.clamp(min=1.0)

    fg_mean = (img_roi * fg).sum(dim=(-2, -1), keepdim=True) / denom
    fg_var = (((img_roi - fg_mean) ** 2) * fg).sum(dim=(-2, -1), keepdim=True) / denom
    fg_std = torch.sqrt(fg_var + 1e-6).clamp(min=0.02)

    glob_mean = img_roi.mean(dim=(-2, -1), keepdim=True)
    glob_std = img_roi.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp(min=0.02)

    mu = torch.where(has_fg, fg_mean, glob_mean)
    sigma = torch.where(has_fg, fg_std, glob_std)
    normed = ((img_roi - mu) / sigma).clamp(-3.5, 3.5) / 3.5

    halo = F.max_pool2d(mask_roi.clamp(0.0, 1.0), kernel_size=7, stride=1, padding=3)
    weight = bg_attenuation + (1.0 - bg_attenuation) * halo
    return normed * weight


def compute_mask_geometry_channels(mask_roi: torch.Tensor) -> torch.Tensor:
    """Compute 2 deterministic geometric shape channels ``(B, 2, R, R)`` from ``mask_roi``.

    - Channel 0: multi-scale soft interior erosion depth (approximating normalized
      Euclidean Distance Transform so thin snouts/tails separate from thick torsos).
    - Channel 1: multi-scale signed boundary context field in ``[-1, 1]``.
    """
    m = mask_roi.clamp(0.0, 1.0)
    # Multi-scale soft interior depth (pure tensor ops, CPU/MPS/CUDA compatible)
    erode_terms = []
    for k in (3, 7, 11, 15):
        # Soft erosion via negated max-pooling on (1 - m)
        e = 1.0 - F.max_pool2d(1.0 - m, kernel_size=k, stride=1, padding=k // 2)
        erode_terms.append(e)
    edt_approx = torch.stack(erode_terms, dim=0).mean(dim=0) * m

    signed = 2.0 * m - 1.0
    sdf_approx = 0.5 * (
        F.avg_pool2d(signed, kernel_size=5, stride=1, padding=2)
        + F.avg_pool2d(signed, kernel_size=11, stride=1, padding=5)
    )
    return torch.cat([edt_approx, sdf_approx], dim=1)


class CutieBodyPartSegHead(nn.Module):
    """Tucker-2 factorized temporal semantic body-part decoder (~284K params)."""

    def __init__(self, cfg: Optional[CutieBodyPartSegConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or CutieBodyPartSegConfig()
        c_hid = int(self.cfg.hidden_dim)
        rank = int(self.cfg.tucker_rank)
        n_cls = int(self.cfg.num_classes)
        prior_in_ch = (3 if self.cfg.use_mask_geometry else 1) + n_cls

        self.cutie_proj = nn.Sequential(
            nn.Conv2d(self.cfg.c_p4 + self.cfg.c_p8, c_hid, kernel_size=1, bias=False),
            nn.GroupNorm(8, c_hid),
            nn.SiLU(inplace=True),
        )
        self.cutie_blocks = nn.Sequential(
            _TuckerResBlock(c_hid, rank, dilation=1),
            _TuckerResBlock(c_hid, rank, dilation=2),
        )
        self.img_stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(inplace=True),
        )
        self.prior_stem = nn.Sequential(
            nn.Conv2d(prior_in_ch, 24, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(c_hid + 48, c_hid, kernel_size=1, bias=False),
            nn.GroupNorm(8, c_hid),
            nn.SiLU(inplace=True),
        )
        self.refine = nn.Sequential(
            _TuckerResBlock(c_hid, rank, dilation=1),
            _TuckerResBlock(c_hid, rank, dilation=2),
        )
        self.seg_head = nn.Conv2d(c_hid, n_cls, kernel_size=1)

    def forward(
        self,
        p4_roi: torch.Tensor,
        p8_roi: torch.Tensor,
        mask_roi: torch.Tensor,
        img_roi: torch.Tensor,
        prev_part_probs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return per-pixel class logits ``(B, num_classes, roi_size, roi_size)``."""
        bsz = p4_roi.shape[0]
        r = int(self.cfg.roi_size)
        n_cls = int(self.cfg.num_classes)

        if p8_roi.shape[-2:] != p4_roi.shape[-2:]:
            p8_roi = F.interpolate(
                p8_roi, size=p4_roi.shape[-2:], mode="bilinear", align_corners=False
            )

        c_feat = self.cutie_proj(torch.cat([p4_roi, p8_roi], dim=1))
        c_feat = self.cutie_blocks(c_feat)
        if c_feat.shape[-2:] != (r, r):
            c_feat = F.interpolate(
                c_feat, size=(r, r), mode="bilinear", align_corners=False
            )

        if mask_roi.shape[-2:] != (r, r):
            mask_roi = F.interpolate(
                mask_roi, size=(r, r), mode="bilinear", align_corners=False
            )
        if img_roi.shape[-2:] != (r, r):
            img_roi = F.interpolate(
                img_roi, size=(r, r), mode="bilinear", align_corners=False
            )
        if prev_part_probs is None:
            prev_part_probs = torch.zeros(
                (bsz, n_cls, r, r), device=p4_roi.device, dtype=p4_roi.dtype
            )
        elif prev_part_probs.shape[-2:] != (r, r):
            prev_part_probs = F.interpolate(
                prev_part_probs, size=(r, r), mode="bilinear", align_corners=False
            )

        img_in = (
            normalize_roi_foreground_rgb(img_roi, mask_roi)
            if self.cfg.use_fg_norm_rgb
            else img_roi
        )
        img_feat = self.img_stem(img_in)
        if self.training and self.cfg.img_dropout_p > 0.0:
            keep = (
                torch.rand((bsz, 1, 1, 1), device=img_feat.device)
                >= self.cfg.img_dropout_p
            ).to(img_feat.dtype)
            img_feat = img_feat * keep / max(1e-6, 1.0 - self.cfg.img_dropout_p)

        if self.cfg.use_mask_geometry:
            geom = compute_mask_geometry_channels(mask_roi)
            prior_in = torch.cat([mask_roi, geom, prev_part_probs], dim=1)
        else:
            prior_in = torch.cat([mask_roi, prev_part_probs], dim=1)
        prior_feat = self.prior_stem(prior_in)
        fused = self.fuse(torch.cat([c_feat, img_feat, prior_feat], dim=1))
        return self.seg_head(self.refine(fused))


def _apply_d4_transform(x: torch.Tensor, rot_k: int, flip_h: bool) -> torch.Tensor:
    out = x
    if flip_h:
        out = torch.flip(out, dims=(-1,))
    if rot_k % 4 != 0:
        out = torch.rot90(out, k=rot_k % 4, dims=(-2, -1))
    return out


def _invert_d4_transform(x: torch.Tensor, rot_k: int, flip_h: bool) -> torch.Tensor:
    out = x
    if rot_k % 4 != 0:
        out = torch.rot90(out, k=(-rot_k) % 4, dims=(-2, -1))
    if flip_h:
        out = torch.flip(out, dims=(-1,))
    return out


def predict_cutie_body_part_probs(
    head: CutieBodyPartSegHead,
    p4_roi: torch.Tensor,
    p8_roi: torch.Tensor,
    mask_roi: torch.Tensor,
    img_roi: torch.Tensor,
    prev_part_probs: Optional[torch.Tensor] = None,
    *,
    d4_tta: bool = False,
    d4_include_flips: bool = True,
    clamp_to_mask: bool = True,
    mask_thresh: float = 0.35,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Predict calibrated 6-class part probabilities and Active-QC uncertainty.

    Because the semantic body-part taxonomy (``head``, ``snout``, ``ear``,
    ``torso``, ``tail``) is strictly chirality-free, ``d4_tta=True`` averages
    head predictions over the dihedral symmetry group :math:`D_4` (4 rotations x 2
    reflections) applied to the cropped ROI feature tensors (head-level
    augmentation rather than end-to-end frozen-backbone equivariance). Setting
    ``clamp_to_mask=True`` enforces
    strict parent-mask containment (0 px leakage) and complete foreground
    support (preventing low-contrast foreground pixels from collapsing to class 0).

    Returns
    -------
    probs : ``(B, C, R, R)`` probability maps
    uncertainty : ``(B,)`` foreground mean normalized predictive entropy in ``[0, 1]``
    """
    transforms: Sequence[Tuple[int, bool]]
    if d4_tta:
        if d4_include_flips:
            transforms = [
                (0, False),
                (1, False),
                (2, False),
                (3, False),
                (0, True),
                (1, True),
                (2, True),
                (3, True),
            ]
        else:
            transforms = [(0, False), (1, False), (2, False), (3, False)]
    else:
        transforms = [(0, False)]

    with torch.inference_mode():
        acc: Optional[torch.Tensor] = None
        for rot_k, flip_h in transforms:
            p4_t = _apply_d4_transform(p4_roi, rot_k, flip_h)
            p8_t = _apply_d4_transform(p8_roi, rot_k, flip_h)
            m_t = _apply_d4_transform(mask_roi, rot_k, flip_h)
            i_t = _apply_d4_transform(img_roi, rot_k, flip_h)
            prev_t = (
                _apply_d4_transform(prev_part_probs, rot_k, flip_h)
                if prev_part_probs is not None
                else None
            )
            logits = head(p4_t, p8_t, m_t, i_t, prev_t)
            pr = F.softmax(logits.float(), dim=1)
            pr = _invert_d4_transform(pr, rot_k, flip_h)
            acc = pr if acc is None else (acc + pr)
        assert acc is not None
        probs = acc / float(len(transforms))

        r = int(head.cfg.roi_size)
        m_ref = mask_roi.float()
        if m_ref.shape[-2:] != (r, r):
            m_ref = F.interpolate(
                m_ref, size=(r, r), mode="bilinear", align_corners=False
            )
        fg = (m_ref > mask_thresh).float()  # (B, 1, R, R)

        if clamp_to_mask and probs.shape[1] > 1:
            fg_probs = probs[:, 1:]
            fg_sum = fg_probs.sum(dim=1, keepdim=True).clamp(min=1e-6)
            fg_cond = (fg_probs / fg_sum) * fg
            bg_prob = 1.0 - fg
            probs = torch.cat([bg_prob, fg_cond], dim=1)

        # Active-QC uncertainty: foreground mean normalized Shannon entropy over FG parts
        n_fg = max(2, probs.shape[1] - 1)
        fg_p = probs[:, 1:]
        fg_p = fg_p / fg_p.sum(dim=1, keepdim=True).clamp(min=1e-6)
        ent = -(fg_p * torch.log(fg_p.clamp(min=1e-6))).sum(
            dim=1, keepdim=True
        ) / float(np.log(float(n_fg)))
        fg_cnt = fg.sum(dim=(-2, -1)).clamp(min=1.0)
        unc = ((ent * fg).sum(dim=(-2, -1)) / fg_cnt).squeeze(1).clamp(0.0, 1.0)
    return probs, unc


def compute_body_part_seg_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    class_weights: Optional[torch.Tensor] = None,
    use_boundary_tversky: bool = False,
    tversky_alpha: float = 0.35,
    tversky_beta: float = 0.65,
    boundary_weight: float = 1.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Weighted Cross-Entropy + Multi-Class Soft Dice (and optional Boundary + Tversky) Loss."""
    n_cls = logits.shape[1]
    if class_weights is None:
        # Upweight small high-value pose landmarks: snout (2), ear (3), tail (5)
        w = torch.tensor(
            [0.35, 1.2, 2.6, 2.8, 1.0, 2.2], device=logits.device, dtype=torch.float32
        )
        if n_cls != w.numel():
            w = torch.ones(n_cls, device=logits.device, dtype=torch.float32)
        class_weights = w

    tgt_long = target_ids.long()
    if use_boundary_tversky:
        ce_map = F.cross_entropy(
            logits, tgt_long, weight=class_weights, reduction="none"
        )
        # Morphological 3x3 class-transition boundary map
        tgt_f = tgt_long.unsqueeze(1).float()
        dil = F.max_pool2d(tgt_f, kernel_size=3, stride=1, padding=1)
        ero = -F.max_pool2d(-tgt_f, kernel_size=3, stride=1, padding=1)
        bnd = (dil != ero).squeeze(1).float()
        pix_w = 1.0 + float(boundary_weight) * bnd
        loss_ce = (ce_map * pix_w).sum() / pix_w.sum().clamp(min=1.0)
    else:
        loss_ce = F.cross_entropy(logits, tgt_long, weight=class_weights)

    probs = F.softmax(logits, dim=1)
    tgt_oh = (
        F.one_hot(tgt_long.clamp(0, n_cls - 1), num_classes=n_cls)
        .permute(0, 3, 1, 2)
        .float()
    )
    # Soft Dice over foreground body-part classes (1..n_cls-1)
    p_fg = probs[:, 1:]
    t_fg = tgt_oh[:, 1:]
    inter = (p_fg * t_fg).sum(dim=(0, 2, 3))
    denom = p_fg.sum(dim=(0, 2, 3)) + t_fg.sum(dim=(0, 2, 3))
    dice = (2.0 * inter + 1.0) / (denom + 1.0)
    loss_dice = (1.0 - dice).mean()

    if use_boundary_tversky:
        fp = (p_fg * (1.0 - t_fg)).sum(dim=(0, 2, 3))
        fn = ((1.0 - p_fg) * t_fg).sum(dim=(0, 2, 3))
        tversky = (inter + 1.0) / (
            inter + float(tversky_alpha) * fp + float(tversky_beta) * fn + 1.0
        )
        loss_tversky = (1.0 - tversky).mean()
        total = loss_ce + 0.8 * loss_dice + 0.8 * loss_tversky
        return total, {
            "total": float(total.detach().item()),
            "ce": float(loss_ce.detach().item()),
            "dice": float(loss_dice.detach().item()),
            "tversky": float(loss_tversky.detach().item()),
            "fg_dice": float(dice.mean().detach().item()),
        }

    total = loss_ce + 1.2 * loss_dice
    return total, {
        "total": float(total.detach().item()),
        "ce": float(loss_ce.detach().item()),
        "dice": float(loss_dice.detach().item()),
        "fg_dice": float(dice.mean().detach().item()),
    }


def save_cutie_body_part_seg_checkpoint(
    head: CutieBodyPartSegHead,
    path: str | Path,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    fp16: bool = True,
) -> Path:
    """Atomically save compact fp16 Cutie-BodyPartSeg head checkpoint."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state: Dict[str, torch.Tensor] = {}
    for k, v in head.state_dict().items():
        t = v.detach().cpu()
        if fp16 and t.is_floating_point() and t.ndim >= 2:
            t = t.half()
        state[k] = t
    payload = {
        "format": (
            "annolid_cutie_body_part_seg_v2"
            if (head.cfg.use_fg_norm_rgb or head.cfg.use_mask_geometry)
            else "annolid_cutie_body_part_seg_v1"
        ),
        "config": asdict(head.cfg),
        "state_dict": state,
        "metadata": dict(metadata or {}),
    }
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent), prefix=".tmp_cutie_bps_", suffix=".pt"
    )
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        os.replace(tmp_name, str(out_path))
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out_path


def load_cutie_body_part_seg_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> Tuple[CutieBodyPartSegHead, Dict[str, Any]]:
    """Load a saved :class:`CutieBodyPartSegHead` checkpoint."""
    from annolid.utils.safe_torch_load import safe_torch_load

    raw = safe_torch_load(str(path), map_location="cpu")
    cfg_dict = dict(raw.get("config") or {})
    if "class_names" in cfg_dict:
        cfg_dict["class_names"] = tuple(cfg_dict["class_names"])
    cfg = CutieBodyPartSegConfig(**cfg_dict)
    head = CutieBodyPartSegHead(cfg)
    sd = {
        k: v.float() if v.is_floating_point() else v
        for k, v in raw["state_dict"].items()
    }
    head.load_state_dict(sd, strict=True)
    head.to(device)
    head.eval()
    return head, dict(raw.get("metadata") or {})
