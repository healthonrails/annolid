#!/usr/bin/env python3
"""Multi-lab, multi-seed Digital Twin v4 & Active Digital Twin Synthesis (ADTS) benchmark.

Evaluates controlled, iso-budget (480 train instances) Digital Twin fidelity tiers,
few-shot label efficiency (N in {0, 10, 25, 50, 200}), dual-architecture transfer
(Cutie-BodyPartSeg v2 581 KB + MorphNet-v3 234K params + Hybrid Fusion), bidirectional
temporal polarity locking, and downstream neuroscience ethology classification across:
  1. Caltech MARS Top-View (mars_eval_400: 400 real mice, 4 hard regimes)
  2. SuperAnimal TopViewMouse-5K held-out test (263 images / ~285 real mice, 13 real labs)
  3. maDLC Tri-Mouse (112 frames / ~336 identical-coat crowded real mice, 8 videos)
  4. CalMS21 Continuous Video (3 videos x 60 frames = 360 continuous trajectories)
  5. Sturman Open-Field Test (8 real videos, Leave-One-Video-Out ethogram classification)
  6. Independent 9-Scenario 3D OOD Suite (200 instances, dense pixel mIoU)
  7. Held-Out Digital Twin v4 OOD Val (unseen arenas/strains/occluders, dense pixel mIoU)

Writes complete JSON-verified results to
``output/digital_twin_v4_benchmark/digital_twin_v4_benchmark_results.json``.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")

import cv2
import numpy as np
from scipy.stats import binomtest, wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
import torch
import torch.nn.functional as F

from annolid.postprocessing.body_part_to_pose import (
    BodyPartPoseConfig,
    extract_pose_from_part_masks,
)
from annolid.segmentation.body_part_benchmark_metrics import (
    bootstrap_ci,
    compute_failure_detection_auroc,
    semantic5_to_coarse3,
)
from annolid.segmentation.cutie_vos.model.cutie_body_part_seg import (
    CutieBodyPartSegConfig,
    CutieBodyPartSegHead,
    compute_body_part_seg_loss,
    load_cutie_body_part_seg_checkpoint,
    predict_cutie_body_part_probs,
    save_cutie_body_part_seg_checkpoint,
)
from annolid.segmentation.mouse_part_network import MousePartMorphNetPredictor
from annolid.segmentation.mouse_part_network_training import (
    fine_tune_mouse_part_morph_net,
)
from annolid.sim2real import (
    apply_bidirectional_temporal_polarity_lock,
    extract_unlabeled_silhouette_features,
)
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.safe_torch_load import safe_torch_load

REPO_ROOT = Path(__file__).resolve().parents[1]
MARS_STUDY_DIR = REPO_ROOT / "output" / "caltech_mars_top" / "cutie_bps_study"
BENCH_ROOT = REPO_ROOT / "output" / "digital_twin_v4_benchmark"
CACHE_ROOT = BENCH_ROOT / "caches"
CKPT_ROOT = BENCH_ROOT / "checkpoints"
MORPHNET_ZS_PT = (
    REPO_ROOT
    / "output"
    / "mouse_3d_body_part_paper_benchmark"
    / "checkpoints"
    / "morphnet_v3_zs.pt"
)

KP_NAMES: Tuple[str, ...] = (
    "nose",
    "left_ear",
    "right_ear",
    "neck",
    "left_hip",
    "right_hip",
    "tail_base",
)
MARS_REGIMES: Tuple[str, ...] = (
    "standard_separated",
    "close_social",
    "head_implant",
    "curled_compact",
)
THREEJS_INDOMAIN = {"arena_explore", "calms_resident_intruder"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    n = len(pvals)
    order = sorted(range(n), key=lambda i: float(pvals[i]))
    adj = [1.0] * n
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * float(n - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def _paired_wilcoxon_p(a: Sequence[float], b: Sequence[float]) -> float:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    if diff.size == 0 or np.all(np.abs(diff) < 1e-12):
        return 1.0
    _, pval = wilcoxon(arr_a, arr_b, zero_method="wilcox")
    return float(pval)


def _mcnemar_exact_p(a: Sequence[bool], b: Sequence[bool]) -> float:
    aa = np.asarray(a, dtype=bool)
    bb = np.asarray(b, dtype=bool)
    n01 = int(np.sum((~aa) & bb))
    n10 = int(np.sum(aa & (~bb)))
    if (n01 + n10) == 0:
        return 1.0
    return float(
        binomtest(min(n01, n10), n01 + n10, 0.5, alternative="two-sided").pvalue
    )


def _stratified_iso_sample(
    samples: Sequence[Mapping[str, Any]], n_target: int, *, seed: int = 42
) -> List[Mapping[str, Any]]:
    """Deterministically sample exactly ``n_target`` instances stratified across scenarios."""
    if len(samples) <= n_target:
        return list(samples)
    rng = np.random.default_rng(seed)
    by_sc: Dict[str, List[int]] = {}
    for i, s in enumerate(samples):
        sc = str((s.get("meta") or {}).get("scenario", "default"))
        by_sc.setdefault(sc, []).append(i)
    for idxs in by_sc.values():
        rng.shuffle(idxs)
    chosen: List[int] = []
    keys = sorted(by_sc.keys())
    cursors = {k: 0 for k in keys}
    while len(chosen) < n_target:
        progressed = False
        for k in keys:
            if len(chosen) >= n_target:
                break
            c = cursors[k]
            if c < len(by_sc[k]):
                chosen.append(by_sc[k][c])
                cursors[k] = c + 1
                progressed = True
        if not progressed:
            break
    return [samples[i] for i in chosen]


def _resample_single_roi(
    p4_1: torch.Tensor,
    p8_1: torch.Tensor,
    mk_1: torch.Tensor,
    im_1: torch.Tensor,
    sm_1: torch.Tensor,
    *,
    cx_norm: float,
    cy_norm: float,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable/exact affine re-framing of one ROI sample in normalized [-1, 1] coords."""
    theta = torch.tensor(
        [[[scale, 0.0, cx_norm], [0.0, scale, cy_norm]]], dtype=torch.float32
    )
    g64 = F.affine_grid(theta, (1, 1, 64, 64), align_corners=False)
    g32 = F.affine_grid(theta, (1, 1, 32, 32), align_corners=False)
    g16 = F.affine_grid(theta, (1, 1, 16, 16), align_corners=False)
    p4_o = F.grid_sample(
        p4_1.unsqueeze(0),
        g32,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[0]
    p8_o = F.grid_sample(
        p8_1.unsqueeze(0),
        g16,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[0]
    mk_o = F.grid_sample(
        mk_1.unsqueeze(0),
        g64,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[0]
    im_o = F.grid_sample(
        im_1.unsqueeze(0),
        g64,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )[0]
    sm_o = (
        F.grid_sample(
            sm_1.float().view(1, 1, 64, 64),
            g64,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        )[0, 0]
        .round()
        .long()
    )
    return p4_o, p8_o, mk_o, im_o, sm_o


def _augment_cutie_batch(
    p4: torch.Tensor,
    p8: torch.Tensor,
    msk: torch.Tensor,
    img: torch.Tensor,
    sem: torch.Tensor,
    *,
    has_tl: Optional[torch.Tensor] = None,
    p4_tl: Optional[torch.Tensor] = None,
    p8_tl: Optional[torch.Tensor] = None,
    msk_tl: Optional[torch.Tensor] = None,
    img_tl: Optional[torch.Tensor] = None,
    sem_tl: Optional[torch.Tensor] = None,
    use_d4: bool = True,
    tail_drop_p: float = 0.50,
    scale_jitter_p: float = 0.55,
    coat_invert_p: float = 0.25,
    gray_p: float = 0.50,
    prev_prior_p: float = 0.45,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    bsz, _, r, _ = img.shape
    p4 = p4.clone()
    p8 = p8.clone()
    msk = msk.clone()
    img = img.clone()
    sem = sem.clone()
    prev = torch.zeros((bsz, 6, r, r), dtype=torch.float32, device=img.device)

    for b in range(bsz):
        # 1. Dual-scale tailless ROI re-framing: native high-res tailless view when cached
        # (DT-v4), or exact affine re-zoom onto the tailless body bbox (Sim v3).
        if random.random() < tail_drop_p:
            if (
                has_tl is not None
                and bool(has_tl[b].item())
                and p4_tl is not None
                and p8_tl is not None
                and msk_tl is not None
                and img_tl is not None
                and sem_tl is not None
            ):
                p4[b] = p4_tl[b]
                p8[b] = p8_tl[b]
                msk[b] = msk_tl[b]
                img[b] = img_tl[b]
                sem[b] = sem_tl[b]
            else:
                tail_px = sem[b] == 5
                if int(tail_px.sum().item()) > 0:
                    msk[b, 0][tail_px] = 0.0
                    sem[b][tail_px] = 0
                    fg_ys, fg_xs = torch.nonzero(msk[b, 0] > 0.35, as_tuple=True)
                    if fg_xs.numel() >= 24:
                        x0_f, x1_f = float(fg_xs.min()), float(fg_xs.max())
                        y0_f, y1_f = float(fg_ys.min()), float(fg_ys.max())
                        span = max(
                            16.0, max(x1_f - x0_f + 1.0, y1_f - y0_f + 1.0) * 1.50
                        )
                        if span < 56.0:
                            cx_n = ((x0_f + x1_f) * 0.5 / 63.0) * 2.0 - 1.0
                            cy_n = ((y0_f + y1_f) * 0.5 / 63.0) * 2.0 - 1.0
                            sc = float(np.clip(span / 64.0, 0.40, 1.0))
                            p4[b], p8[b], msk[b], img[b], sem[b] = _resample_single_roi(
                                p4[b],
                                p8[b],
                                msk[b],
                                img[b],
                                sem[b],
                                cx_norm=cx_n,
                                cy_norm=cy_n,
                                scale=sc,
                            )

        # 2. Mild random zoom-scale jitter for cross-lab camera-height invariance
        if random.random() < scale_jitter_p:
            sc_j = random.uniform(0.82, 1.25)
            dx_j = random.uniform(-0.08, 0.08)
            dy_j = random.uniform(-0.08, 0.08)
            p4[b], p8[b], msk[b], img[b], sem[b] = _resample_single_roi(
                p4[b],
                p8[b],
                msk[b],
                img[b],
                sem[b],
                cx_norm=dx_j,
                cy_norm=dy_j,
                scale=sc_j,
            )

        if use_d4:
            rot_k = random.randint(0, 3)
            if random.random() < 0.5:
                p4[b] = torch.flip(p4[b], dims=(-1,))
                p8[b] = torch.flip(p8[b], dims=(-1,))
                msk[b] = torch.flip(msk[b], dims=(-1,))
                img[b] = torch.flip(img[b], dims=(-1,))
                sem[b] = torch.flip(sem[b], dims=(-1,))
            if rot_k > 0:
                p4[b] = torch.rot90(p4[b], k=rot_k, dims=(-2, -1))
                p8[b] = torch.rot90(p8[b], k=rot_k, dims=(-2, -1))
                msk[b] = torch.rot90(msk[b], k=rot_k, dims=(-2, -1))
                img[b] = torch.rot90(img[b], k=rot_k, dims=(-2, -1))
                sem[b] = torch.rot90(sem[b], k=rot_k, dims=(-2, -1))

        im = img[b]
        if random.random() < gray_p:
            g = 0.299 * im[0] + 0.587 * im[1] + 0.114 * im[2]
            im = g.unsqueeze(0).repeat(3, 1, 1)
        if random.random() < coat_invert_p:
            im = 1.0 - im
        gain = random.uniform(0.55, 1.45)
        bias = random.uniform(-0.18, 0.18)
        gamma = random.uniform(0.65, 1.55)
        im = torch.clamp(im, 0.0, 1.0).pow(gamma) * gain + bias
        if random.random() < 0.5:
            im = im + torch.randn_like(im) * random.uniform(0.01, 0.045)
        img[b] = torch.clamp(im, 0.0, 1.0)

        if random.random() < prev_prior_p:
            oh = (
                F.one_hot(sem[b].long().clamp(0, 5), num_classes=6)
                .permute(2, 0, 1)
                .float()
            )
            oh = torch.roll(
                oh, shifts=(random.randint(-3, 3), random.randint(-3, 3)), dims=(-2, -1)
            )
            oh = F.avg_pool2d(oh.unsqueeze(0), kernel_size=5, stride=1, padding=2)[0]
            oh = oh * random.uniform(0.55, 0.90) + (1.0 / 6.0) * 0.10
            prev[b] = oh / oh.sum(dim=0, keepdim=True).clamp(min=1e-6)

    return p4, p8, msk, img, prev, sem


def resolve_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_cutie_v2_head(
    train_samples: Sequence[Mapping[str, Any]],
    val_samples: Sequence[Mapping[str, Any]],
    *,
    init_state_dict: Optional[Mapping[str, torch.Tensor]] = None,
    epochs: int = 28,
    batch_size: int = 32,
    lr: float = 2.2e-3,
    anchor_lambda: float = 0.0,
    seed: int = 42,
    device: str = "cpu",
) -> Tuple[CutieBodyPartSegHead, Dict[str, Any]]:
    set_seed(seed)
    cfg = CutieBodyPartSegConfig(
        roi_size=64,
        feat_size=32,
        use_fg_norm_rgb=True,
        use_mask_geometry=True,
    )
    head = CutieBodyPartSegHead(cfg).to(device)
    anchor_params: Dict[str, torch.Tensor] = {}
    if init_state_dict is not None:
        head.load_state_dict(
            {
                k: (v.float() if v.is_floating_point() else v).to(device)
                for k, v in init_state_dict.items()
            },
            strict=True,
        )
        if anchor_lambda > 0.0:
            anchor_params = {
                k: p.detach().clone()
                for k, p in head.named_parameters()
                if p.requires_grad
            }

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    if not train_samples:
        raise ValueError("train_samples must be non-empty.")
    if not val_samples:
        raise ValueError("val_samples must be non-empty.")
    p4_tr = torch.stack([s["p4"].float() for s in train_samples], dim=0)
    p8_tr = torch.stack([s["p8"].float() for s in train_samples], dim=0)
    mk_tr = torch.stack([s["mask"].float() for s in train_samples], dim=0)
    im_tr = torch.stack([s["img"].float() for s in train_samples], dim=0)
    sm_tr = torch.stack([s["sem"].long() for s in train_samples], dim=0)
    has_tl_tr = torch.tensor(
        [bool("tailless_view" in s) for s in train_samples], dtype=torch.bool
    )
    if bool(has_tl_tr.any().item()):
        p4_tl_tr = torch.stack(
            [
                (s["tailless_view"]["p4"] if "tailless_view" in s else s["p4"]).float()
                for s in train_samples
            ],
            dim=0,
        )
        p8_tl_tr = torch.stack(
            [
                (s["tailless_view"]["p8"] if "tailless_view" in s else s["p8"]).float()
                for s in train_samples
            ],
            dim=0,
        )
        mk_tl_tr = torch.stack(
            [
                (
                    s["tailless_view"]["mask"] if "tailless_view" in s else s["mask"]
                ).float()
                for s in train_samples
            ],
            dim=0,
        )
        im_tl_tr = torch.stack(
            [
                (
                    s["tailless_view"]["img"] if "tailless_view" in s else s["img"]
                ).float()
                for s in train_samples
            ],
            dim=0,
        )
        sm_tl_tr = torch.stack(
            [
                (s["tailless_view"]["sem"] if "tailless_view" in s else s["sem"]).long()
                for s in train_samples
            ],
            dim=0,
        )
    else:
        p4_tl_tr = p8_tl_tr = mk_tl_tr = im_tl_tr = sm_tl_tr = None

    p4_va = torch.stack([s["p4"].float() for s in val_samples], dim=0)
    p8_va = torch.stack([s["p8"].float() for s in val_samples], dim=0)
    mk_va = torch.stack([s["mask"].float() for s in val_samples], dim=0)
    im_va = torch.stack([s["img"].float() for s in val_samples], dim=0)
    sm_va = torch.stack([s["sem"].long() for s in val_samples], dim=0)

    n_tr = p4_tr.shape[0]
    best_dice = -1.0
    best_sd: Optional[Dict[str, torch.Tensor]] = None
    t0 = time.perf_counter()

    for ep in range(epochs):
        head.train()
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            if idx.numel() < 2:
                continue
            bp4, bp8, bmk, bim, bpr, bsm = _augment_cutie_batch(
                p4_tr[idx],
                p8_tr[idx],
                mk_tr[idx],
                im_tr[idx],
                sm_tr[idx],
                has_tl=has_tl_tr[idx],
                p4_tl=p4_tl_tr[idx] if p4_tl_tr is not None else None,
                p8_tl=p8_tl_tr[idx] if p8_tl_tr is not None else None,
                msk_tl=mk_tl_tr[idx] if mk_tl_tr is not None else None,
                img_tl=im_tl_tr[idx] if im_tl_tr is not None else None,
                sem_tl=sm_tl_tr[idx] if sm_tl_tr is not None else None,
            )
            bp4 = bp4.to(device)
            bp8 = bp8.to(device)
            bmk = bmk.to(device)
            bim = bim.to(device)
            bpr = bpr.to(device)
            bsm = bsm.to(device)
            opt.zero_grad(set_to_none=True)
            logits = head(bp4, bp8, bmk, bim, bpr)
            loss, _ = compute_body_part_seg_loss(logits, bsm, use_boundary_tversky=True)
            if anchor_lambda > 0.0 and anchor_params:
                reg = logits.new_tensor(0.0)
                for pname, p in head.named_parameters():
                    if pname in anchor_params:
                        reg = reg + ((p - anchor_params[pname]) ** 2).mean()
                loss = loss + float(anchor_lambda) * reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
        sched.step()

        if (ep + 1) % 4 == 0 or (ep + 1) == epochs:
            head.eval()
            val_dices: List[float] = []
            with torch.inference_mode():
                for vs in range(0, p4_va.shape[0], 64):
                    ve = min(p4_va.shape[0], vs + 64)
                    vl = head(
                        p4_va[vs:ve].to(device),
                        p8_va[vs:ve].to(device),
                        mk_va[vs:ve].to(device),
                        im_va[vs:ve].to(device),
                        None,
                    )
                    _, vm = compute_body_part_seg_loss(
                        vl, sm_va[vs:ve].to(device), use_boundary_tversky=True
                    )
                    val_dices.append(float(vm["fg_dice"]))
            mean_vd = float(np.mean(val_dices)) if val_dices else 0.0
            if mean_vd > best_dice:
                best_dice = mean_vd
                best_sd = {
                    k: v.detach().cpu().clone() for k, v in head.state_dict().items()
                }

    head = head.to("cpu")
    if best_sd is not None:
        head.load_state_dict(best_sd)
    head.eval()
    return head, {
        "train_n": int(n_tr),
        "val_n": int(len(val_samples)),
        "epochs": int(epochs),
        "best_val_fg_dice": round(best_dice, 4),
        "train_sec": round(time.perf_counter() - t0, 2),
        "params": int(sum(p.numel() for p in head.parameters())),
        "device": device,
    }


def _score_visible_keypoints(
    pred_kps: Mapping[str, Tuple[float, float]],
    gt_kps: Mapping[str, Sequence[float]],
    body_len: float,
) -> Dict[str, Any]:
    vis_names = [k for k in KP_NAMES if k in gt_kps and k in pred_kps]
    errs_px = np.array(
        [
            float(
                np.hypot(
                    float(pred_kps[k][0]) - float(gt_kps[k][0]),
                    float(pred_kps[k][1]) - float(gt_kps[k][1]),
                )
            )
            for k in vis_names
        ],
        dtype=np.float64,
    )
    bl = max(1.0, float(body_len))
    errs_norm = errs_px / bl
    pol = True
    if "nose" in gt_kps and "tail_base" in gt_kps:
        gt_v = np.array(gt_kps["nose"], dtype=np.float64) - np.array(
            gt_kps["tail_base"], dtype=np.float64
        )
        pr_v = np.array(pred_kps["nose"], dtype=np.float64) - np.array(
            pred_kps["tail_base"], dtype=np.float64
        )
        pol = bool(float(np.dot(gt_v, pr_v)) > 0.0)
    swap = False
    if "left_ear" in gt_kps and "right_ear" in gt_kps:

        def _d(pk: str, gk: str) -> float:
            return float(
                np.hypot(
                    pred_kps[pk][0] - gt_kps[gk][0], pred_kps[pk][1] - gt_kps[gk][1]
                )
            )

        eu = _d("left_ear", "left_ear") + _d("right_ear", "right_ear")
        es = _d("right_ear", "left_ear") + _d("left_ear", "right_ear")
        if "left_hip" in gt_kps and "right_hip" in gt_kps:
            eu += _d("left_hip", "left_hip") + _d("right_hip", "right_hip")
            es += _d("right_hip", "left_hip") + _d("left_hip", "right_hip")
        swap = bool(es + 2.0 < eu)
    return {
        "pck020": float((errs_norm <= 0.20).mean()) if errs_norm.size else 0.0,
        "pck010": float((errs_norm <= 0.10).mean()) if errs_norm.size else 0.0,
        "p50_norm": float(np.median(errs_norm)) if errs_norm.size else 1.0,
        "p50_px": float(np.median(errs_px)) if errs_px.size else 999.0,
        "pol": pol,
        "swap": swap,
        "n_kps": int(len(vis_names)),
    }


def _aggregate_pose_eval(
    rows: Sequence[Dict[str, Any]],
    groups: Sequence[str],
    *,
    strains: Optional[Sequence[str]] = None,
    keep_raw: bool = True,
) -> Dict[str, Any]:
    if not rows:
        out_empty: Dict[str, Any] = {
            "n": 0,
            "pck020": 0.0,
            "pck020_ci95": [0.0, 0.0],
            "pck010": 0.0,
            "p50_norm": 1.0,
            "p50_px": 0.0,
            "polarity": 0.0,
            "swap": 0.0,
            "auroc": 0.5,
            "pck020_at_80cov": 0.0,
            "by_group": {},
        }
        if keep_raw:
            out_empty["_raw_pck020"] = []
            out_empty["_raw_pol"] = []
        return out_empty
    pck20 = np.array([float(r["pck020"]) for r in rows], dtype=np.float64)
    pck10 = np.array([float(r["pck010"]) for r in rows], dtype=np.float64)
    p50_n = np.array([float(r["p50_norm"]) for r in rows], dtype=np.float64)
    p50_px = np.array([float(r["p50_px"]) for r in rows], dtype=np.float64)
    pols = [bool(r["pol"]) for r in rows]
    swaps = [bool(r["swap"]) for r in rows]
    uncs = np.array([float(r.get("unc", 0.0)) for r in rows], dtype=np.float64)

    ci = bootstrap_ci(pck20, seed=42)
    auroc_v = compute_failure_detection_auroc(uncs.tolist(), pck20.tolist())
    auroc = float(auroc_v) if auroc_v is not None else 0.5
    # Auto-accepted PCK at 80% coverage (lowest 80% entropy)
    k_keep = max(1, int(round(0.80 * len(rows))))
    keep_idx = np.argsort(uncs)[:k_keep]
    pck20_80 = float(np.mean(pck20[keep_idx]))

    by_group: Dict[str, Dict[str, Any]] = {}
    for g in sorted(set(groups)):
        gi = [i for i, x in enumerate(groups) if x == g]
        if gi:
            by_group[g] = {
                "n": len(gi),
                "pck020": round(float(np.mean(pck20[gi])) * 100.0, 2),
                "p50_norm": round(float(np.median(p50_n[gi])), 4),
                "polarity": round(float(np.mean([pols[i] for i in gi])) * 100.0, 2),
            }

    by_strain: Dict[str, float] = {}
    if strains is not None:
        for st in sorted(set(strains)):
            si = [i for i, x in enumerate(strains) if x == st]
            if si:
                by_strain[st] = round(float(np.mean(pck20[si])) * 100.0, 2)

    out: Dict[str, Any] = {
        "n": len(rows),
        "pck020": round(float(np.mean(pck20)) * 100.0, 2),
        "pck020_ci95": [round(float(ci[1]) * 100.0, 2), round(float(ci[2]) * 100.0, 2)],
        "pck010": round(float(np.mean(pck10)) * 100.0, 2),
        "p50_norm": round(float(np.median(p50_n)), 4),
        "p50_px": round(float(np.median(p50_px)), 2),
        "polarity": round(float(np.mean(pols)) * 100.0, 2),
        "swap": round(float(np.mean(swaps)) * 100.0, 2),
        "auroc": round(auroc, 4),
        "pck020_at_80cov": round(pck20_80 * 100.0, 2),
        "by_group": by_group,
    }
    if by_strain:
        out["by_strain"] = by_strain
    if keep_raw:
        out["_raw_pck020"] = pck20.tolist()
        out["_raw_pol"] = pols
    return out


def _batched_predict_probs(
    head: CutieBodyPartSegHead,
    samples: Sequence[Mapping[str, Any]],
    *,
    device: str = "cpu",
    batch_size: int = 64,
    d4_tta: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    if not samples:
        return np.zeros((0, 6, 64, 64), dtype=np.float32), np.zeros(
            (0,), dtype=np.float32
        )
    head_dev = head.to(device).eval()
    probs_chunks: List[np.ndarray] = []
    uncs_chunks: List[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            p4 = torch.stack([s["p4"].float() for s in chunk], dim=0).to(device)
            p8 = torch.stack([s["p8"].float() for s in chunk], dim=0).to(device)
            mk = torch.stack([s["mask"].float() for s in chunk], dim=0).to(device)
            im = torch.stack([s["img"].float() for s in chunk], dim=0).to(device)
            pr_t, un_t = predict_cutie_body_part_probs(
                head_dev, p4, p8, mk, im, None, d4_tta=d4_tta, clamp_to_mask=True
            )
            probs_chunks.append(pr_t.cpu().numpy())
            uncs_chunks.append(un_t.cpu().numpy())
    head_dev.to("cpu")
    return np.concatenate(probs_chunks, axis=0), np.concatenate(uncs_chunks, axis=0)


def eval_cutie_head_on_pose_cache(
    head: CutieBodyPartSegHead,
    samples: Sequence[Mapping[str, Any]],
    *,
    group_key: str,
    strain_key: Optional[str] = None,
    kp_field: str = "gt_kps",
    bl_field: str = "body_len",
    d4_tta: bool = False,
    morphnet_blend: Optional[MousePartMorphNetPredictor] = None,
    keep_raw: bool = True,
    device: str = "cpu",
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    groups: List[str] = []
    strains: List[str] = []
    all_probs, all_uncs = _batched_predict_probs(
        head, samples, device=device, batch_size=64, d4_tta=d4_tta
    )
    for idx_s, s in enumerate(samples):
        mk = s["mask"].float().unsqueeze(0)
        probs = all_probs[idx_s].copy()  # (6, 64, 64)
        unc = float(all_uncs[idx_s])

        if morphnet_blend is not None:
            morphnet_blend.reset_temporal_state()
            if "rgb_crop" in s and "mask_crop" in s:
                m_rgb = s["rgb_crop"]
                m_msk = np.asarray(s["mask_crop"], dtype=bool)
                ox0, oy0 = float(s["crop_bbox"][0]), float(s["crop_bbox"][1])
                sx_m, sy_m = 1.0, 1.0
            else:
                m_rgb = np.clip(
                    s["img"].float().permute(1, 2, 0).numpy() * 255.0, 0, 255
                ).astype(np.uint8)
                m_msk = mk[0, 0].numpy() > 0.35
                rx0_0, ry0_0, rx1_0, ry1_0 = s["roi"]
                ox0, oy0 = float(rx0_0), float(ry0_0)
                sx_m = (rx1_0 - rx0_0) / float(m_rgb.shape[1] - 1)
                sy_m = (ry1_0 - ry0_0) / float(m_rgb.shape[0] - 1)
            m_out = morphnet_blend.predict_instance(m_rgb, m_msk, camera_view="top")
            if m_out is not None:
                crop_obj, res_obj = m_out
                cx0, cy0, cx1, cy1 = [int(v) for v in crop_obj.crop_bbox]
                wp = res_obj.work_part_probs.astype(np.float32)  # (5, wh, ww)
                ch, cw = cy1 - cy0, cx1 - cx0
                if wp.shape[1:] != (ch, cw):
                    wp = np.stack(
                        [
                            cv2.resize(wp[c], (cw, ch), interpolation=cv2.INTER_LINEAR)
                            for c in range(5)
                        ],
                        axis=0,
                    )
                rx0, ry0, rx1, ry1 = s["roi"]
                xs = (
                    np.linspace(rx0, rx1, head.cfg.roi_size, dtype=np.float32) - ox0
                ) / max(1e-6, sx_m) - float(cx0)
                ys = (
                    np.linspace(ry0, ry1, head.cfg.roi_size, dtype=np.float32) - oy0
                ) / max(1e-6, sy_m) - float(cy0)
                gx, gy = np.meshgrid(xs, ys)
                mp_roi = np.stack(
                    [
                        cv2.remap(
                            wp[c],
                            gx,
                            gy,
                            interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=0.0,
                        )
                        for c in range(5)
                    ],
                    axis=0,
                )
                fg_m = mk[0, 0].numpy() > 0.35
                mp_sum = np.sum(mp_roi, axis=0, keepdims=True)
                valid = (mp_sum[0] > 0.05) & fg_m
                if np.any(valid):
                    mp_norm = mp_roi / np.maximum(mp_sum, 1e-6)
                    fused = probs[1:].copy()
                    fused[:, valid] = 0.60 * probs[1:, valid] + 0.40 * mp_norm[:, valid]
                    fused[:, valid] /= np.maximum(
                        np.sum(fused[:, valid], axis=0, keepdims=True), 1e-6
                    )
                    probs[1:] = fused
                    fg_p = np.clip(probs[1:, fg_m], 1e-6, 1.0)
                    unc = float(
                        np.mean(-np.sum(fg_p * np.log(fg_p), axis=0) / math.log(5.0))
                    )

        x0, y0, x1, y1 = s["roi"]
        scale = (x1 - x0) / float(head.cfg.roi_size - 1)
        part_masks = {
            "head": probs[1] + probs[2] + probs[3],
            "snout": probs[2],
            "ear": probs[3],
            "torso": probs[4],
            "tail": probs[5],
        }
        kps_roi, _ = extract_pose_from_part_masks(
            part_masks,
            instance_mask=mk[0, 0].numpy(),
            config=BodyPartPoseConfig(chirality="anatomical", min_part_area_px=2),
        )
        pred_d = {
            k: (x0 + float(kps_roi[k].x) * scale, y0 + float(kps_roi[k].y) * scale)
            for k in KP_NAMES
        }
        meta = s["meta"]
        sc = _score_visible_keypoints(pred_d, meta[kp_field], float(meta[bl_field]))
        sc["unc"] = unc
        rows.append(sc)
        groups.append(str(meta.get(group_key, "all")))
        if strain_key is not None:
            strains.append(str(meta.get(strain_key, "unknown")))

    return _aggregate_pose_eval(
        rows,
        groups,
        strains=strains if strain_key is not None else None,
        keep_raw=keep_raw,
    )


def eval_morphnet_on_pose_cache(
    predictor: MousePartMorphNetPredictor,
    samples: Sequence[Mapping[str, Any]],
    *,
    group_key: str,
    strain_key: Optional[str] = None,
    kp_field: str = "gt_kps",
    bl_field: str = "body_len",
    keep_raw: bool = True,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    groups: List[str] = []
    strains: List[str] = []
    folds: List[float] = []

    for s in samples:
        if "rgb_crop" in s and "mask_crop" in s:
            rgb_c = s["rgb_crop"]
            msk_c = np.asarray(s["mask_crop"], dtype=bool)
            ox0, oy0, ox1, oy1 = [int(v) for v in s["crop_bbox"]]
            scale_x, scale_y = 1.0, 1.0
        else:
            # Fallback for caches storing only 64x64 ROI tensors (e.g. mars_eval_400)
            rgb_c = np.clip(
                s["img"].float().permute(1, 2, 0).numpy() * 255.0, 0, 255
            ).astype(np.uint8)
            msk_c = s["mask"].float()[0].numpy() > 0.35
            rx0, ry0, rx1, ry1 = s["roi"]
            ox0, oy0 = rx0, ry0
            scale_x = (rx1 - rx0) / float(rgb_c.shape[1] - 1)
            scale_y = (ry1 - ry0) / float(rgb_c.shape[0] - 1)

        predictor.reset_temporal_state()
        out = predictor.predict_instance(rgb_c, msk_c, camera_view="top")
        if out is None:
            meta = s["meta"]
            rows.append(
                {
                    "pck020": 0.0,
                    "pck010": 0.0,
                    "p50_norm": 1.0,
                    "p50_px": float(meta[bl_field]),
                    "pol": False,
                    "swap": False,
                    "n_kps": 0,
                    "unc": 1.0,
                }
            )
            groups.append(str(meta.get(group_key, "all")))
            if strain_key is not None:
                strains.append(str(meta.get(strain_key, "unknown")))
            continue
        crop_obj, res_obj = out
        folds.append(float(res_obj.metrics.folded_pixel_ratio))
        cx0, cy0, cx1, cy1 = [int(v) for v in crop_obj.crop_bbox]
        wp = res_obj.work_part_probs.astype(np.float32)  # (5, wh, ww)
        ch, cw = cy1 - cy0, cx1 - cx0
        if wp.shape[1:] != (ch, cw):
            wp = np.stack(
                [
                    cv2.resize(wp[c], (cw, ch), interpolation=cv2.INTER_LINEAR)
                    for c in range(5)
                ],
                axis=0,
            )
        fg_sub = msk_c[cy0:cy1, cx0:cx1]
        part_masks = {
            "head": wp[0] + wp[1] + wp[2],
            "snout": wp[1],
            "ear": wp[2],
            "torso": wp[3],
            "tail": wp[4],
        }
        kps_sub, _ = extract_pose_from_part_masks(
            part_masks,
            instance_mask=fg_sub.astype(np.float32),
            config=BodyPartPoseConfig(chirality="anatomical", min_part_area_px=2),
        )
        pred_d = {
            k: (
                float(ox0) + (float(cx0) + float(kps_sub[k].x)) * scale_x,
                float(oy0) + (float(cy0) + float(kps_sub[k].y)) * scale_y,
            )
            for k in KP_NAMES
        }
        # Predictive entropy over foreground
        if np.any(fg_sub):
            fg_p = np.clip(wp[:, fg_sub], 1e-6, 1.0)
            fg_p = fg_p / np.maximum(np.sum(fg_p, axis=0, keepdims=True), 1e-6)
            unc = float(np.mean(-np.sum(fg_p * np.log(fg_p), axis=0) / math.log(5.0)))
        else:
            unc = 0.0
        meta = s["meta"]
        sc = _score_visible_keypoints(pred_d, meta[kp_field], float(meta[bl_field]))
        sc["unc"] = unc
        rows.append(sc)
        groups.append(str(meta.get(group_key, "all")))
        if strain_key is not None:
            strains.append(str(meta.get(strain_key, "unknown")))

    agg = _aggregate_pose_eval(
        rows,
        groups,
        strains=strains if strain_key is not None else None,
        keep_raw=keep_raw,
    )
    agg["folding_pct"] = round(float(np.mean(folds)) * 100.0, 4) if folds else 0.0
    return agg


def eval_cutie_head_on_dense(
    head: CutieBodyPartSegHead,
    samples: Sequence[Mapping[str, Any]],
    *,
    d4_tta: bool = False,
    device: str = "cpu",
) -> Dict[str, Any]:
    sem5_list, c3_list, unc_list = [], [], []
    by_sc: Dict[str, List[float]] = {}
    per_part: Dict[str, List[float]] = {
        k: [] for k in ("head", "snout", "ear", "torso", "tail")
    }
    part_names = ("head", "snout", "ear", "torso", "tail")
    all_probs, all_uncs = _batched_predict_probs(
        head, samples, device=device, batch_size=64, d4_tta=d4_tta
    )

    for idx_s, s in enumerate(samples):
        mk = s["mask"].float().unsqueeze(0)
        gt = s["sem"].numpy().astype(np.uint8)
        probs = all_probs[idx_s]
        fg = mk[0, 0].numpy() > 0.35
        pred = np.zeros_like(gt)
        if np.any(fg):
            pred[fg] = (np.argmax(probs[1:, fg], axis=0) + 1).astype(np.uint8)

        ious = []
        for cid, pname in enumerate(part_names, start=1):
            g_m = gt == cid
            p_m = pred == cid
            union = int(np.count_nonzero(g_m | p_m))
            if union > 0:
                iou = float(np.count_nonzero(g_m & p_m)) / float(union)
                ious.append(iou)
                per_part[pname].append(iou)
        miou5 = float(np.mean(ious)) if ious else 0.0
        sem5_list.append(miou5)

        gt3 = semantic5_to_coarse3(gt)
        pr3 = semantic5_to_coarse3(pred)
        c3_ious = []
        for cid in (1, 2, 3):
            u3 = int(np.count_nonzero((gt3 == cid) | (pr3 == cid)))
            if u3 > 0:
                c3_ious.append(
                    float(np.count_nonzero((gt3 == cid) & (pr3 == cid))) / float(u3)
                )
        c3_list.append(float(np.mean(c3_ious)) if c3_ious else 0.0)
        unc_list.append(float(all_uncs[idx_s]))

        sc = str((s.get("meta") or {}).get("scenario", "default"))
        by_sc.setdefault(sc, []).append(miou5)

    ood_vals = [
        float(np.mean(v)) for k, v in by_sc.items() if k not in THREEJS_INDOMAIN
    ]
    auroc_d = compute_failure_detection_auroc(unc_list, sem5_list)
    return {
        "n": len(sem5_list),
        "sem5_miou": round(float(np.mean(sem5_list)), 4),
        "coarse3_miou": round(float(np.mean(c3_list)), 4),
        "ood_macro_miou": round(
            float(np.mean(ood_vals)) if ood_vals else float(np.mean(sem5_list)), 4
        ),
        "auroc": round(float(auroc_d) if auroc_d is not None else 0.5, 4),
        "per_part_iou": {
            k: round(float(np.mean(v)), 4) if v else 0.0 for k, v in per_part.items()
        },
        "by_scenario": {
            k: round(float(np.mean(v)), 4) for k, v in sorted(by_sc.items())
        },
    }


def eval_temporal_polarity_lock_calms21(
    head: CutieBodyPartSegHead,
    episodes: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Evaluate Single-Frame vs. Bidirectional Uncertainty-Weighted Temporal Polarity Lock."""
    head.eval()
    sf_rows, lock_rows = [], []
    curled_flags: List[bool] = []
    total_corrected = 0
    total_anchors = 0

    with torch.inference_mode():
        for ep in episodes:
            # Group continuous trajectories by track_id (1=resident black, 2=intruder white)
            by_tid: Dict[int, List[Dict[str, Any]]] = {}
            for fr in ep["frames"]:
                for m in fr["mice"]:
                    tid = int(m["meta"]["track_id"])
                    by_tid.setdefault(tid, []).append(m)

            for tid, traj in sorted(by_tid.items()):
                if len(traj) < 6:
                    continue
                probs_seq, masks_seq, ents_seq = [], [], []
                for s in traj:
                    p4 = s["p4"].float().unsqueeze(0)
                    p8 = s["p8"].float().unsqueeze(0)
                    mk = s["mask"].float().unsqueeze(0)
                    im = s["img"].float().unsqueeze(0)
                    probs_t, unc_t = predict_cutie_body_part_probs(
                        head, p4, p8, mk, im, None, d4_tta=False, clamp_to_mask=True
                    )
                    probs_seq.append(probs_t[0].numpy())
                    masks_seq.append(mk[0, 0].numpy() > 0.35)
                    ents_seq.append(float(unc_t[0].item()))

                # Use adaptive 75th percentile entropy for anchors vs top-25% uncertain frames
                ent_arr = np.asarray(ents_seq, dtype=np.float64)
                anchor_max = float(np.percentile(ent_arr, 65.0))
                unc_min = float(np.percentile(ent_arr, 70.0))
                locked = apply_bidirectional_temporal_polarity_lock(
                    probs_seq,
                    masks_seq,
                    ents_seq,
                    anchor_entropy_max=max(0.11, anchor_max),
                    uncertain_entropy_min=max(0.12, unc_min),
                    max_temporal_gap=18,
                    decay_frames=6.0,
                    flip_cos_threshold=-0.20,
                )
                total_corrected += len(locked["corrected_indices"])
                total_anchors += int(locked["anchor_count"])

                for idx, s in enumerate(traj):
                    x0, y0, x1, y1 = s["roi"]
                    scale = (x1 - x0) / float(head.cfg.roi_size - 1)
                    mk_np = masks_seq[idx].astype(np.float32)
                    meta = s["meta"]
                    curled_flags.append(bool(meta.get("is_curled", False)))

                    for probs_cur, target_list in (
                        (probs_seq[idx], sf_rows),
                        (locked["part_probs_seq"][idx], lock_rows),
                    ):
                        part_masks = {
                            "head": probs_cur[1] + probs_cur[2] + probs_cur[3],
                            "snout": probs_cur[2],
                            "ear": probs_cur[3],
                            "torso": probs_cur[4],
                            "tail": probs_cur[5],
                        }
                        kps_roi, _ = extract_pose_from_part_masks(
                            part_masks,
                            instance_mask=mk_np,
                            config=BodyPartPoseConfig(
                                chirality="anatomical", min_part_area_px=2
                            ),
                        )
                        pred_d = {
                            k: (
                                x0 + float(kps_roi[k].x) * scale,
                                y0 + float(kps_roi[k].y) * scale,
                            )
                            for k in KP_NAMES
                        }
                        target_list.append(
                            _score_visible_keypoints(
                                pred_d, meta["gt_kps"], float(meta["body_len"])
                            )
                        )

    def _summarize(
        rlist: Sequence[Dict[str, Any]], mask_idx: Optional[Sequence[int]] = None
    ) -> Dict[str, Any]:
        sub = [rlist[i] for i in mask_idx] if mask_idx is not None else list(rlist)
        if not sub:
            return {"n": 0, "pck020": 0.0, "polarity": 0.0, "swap": 0.0}
        return {
            "n": len(sub),
            "pck020": round(float(np.mean([r["pck020"] for r in sub])) * 100.0, 2),
            "polarity": round(
                float(np.mean([1.0 if r["pol"] else 0.0 for r in sub])) * 100.0, 2
            ),
            "swap": round(
                float(np.mean([1.0 if r["swap"] else 0.0 for r in sub])) * 100.0, 2
            ),
        }

    curled_idx = [i for i, fl in enumerate(curled_flags) if fl]
    p_all_pck = _paired_wilcoxon_p(
        [r["pck020"] for r in lock_rows], [r["pck020"] for r in sf_rows]
    )
    p_all_pol = _mcnemar_exact_p(
        [bool(r["pol"]) for r in sf_rows], [bool(r["pol"]) for r in lock_rows]
    )
    return {
        "n_instances": len(sf_rows),
        "n_curled": len(curled_idx),
        "corrected_flips": total_corrected,
        "anchor_frames": total_anchors,
        "single_frame_all": _summarize(sf_rows),
        "temporal_lock_all": _summarize(lock_rows),
        "single_frame_curled": _summarize(sf_rows, curled_idx),
        "temporal_lock_curled": _summarize(lock_rows, curled_idx),
        "p_wilcoxon_pck_all": p_all_pck,
        "p_mcnemar_pol_all": p_all_pol,
    }


def eval_sturman_oft_downstream_ethology(
    head: CutieBodyPartSegHead,
    samples: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Leave-One-Video-Out 4-class behavior classification (Grooming, Supported, Unsupported, Exploring)."""
    head.eval()
    class_names = ["Exploring", "Grooming", "Supported", "Unsupported"]
    cls_to_id = {c: i for i, c in enumerate(class_names)}

    x_sil: List[List[float]] = []
    x_parts: List[List[float]] = []
    x_dlc: List[List[float]] = []
    y_all: List[int] = []
    vids: List[str] = []

    with torch.inference_mode():
        for s in samples:
            meta = s["meta"]
            beh = str(meta.get("behavior", ""))
            if beh not in cls_to_id:
                continue
            p4 = s["p4"].float().unsqueeze(0)
            p8 = s["p8"].float().unsqueeze(0)
            mk = s["mask"].float().unsqueeze(0)
            im = s["img"].float().unsqueeze(0)
            probs_t, unc_t = predict_cutie_body_part_probs(
                head, p4, p8, mk, im, None, d4_tta=False, clamp_to_mask=True
            )
            probs = probs_t[0].numpy()
            unc = float(unc_t[0].item())
            mk_bool = mk[0, 0].numpy() > 0.35
            fg_area = max(1.0, float(np.count_nonzero(mk_bool)))
            x0, y0, x1, y1 = s["roi"]
            h_f, w_f = s["frame_hw"]
            scale = (x1 - x0) / float(head.cfg.roi_size - 1)

            # Arena-wall normalized distance using DLC arena corners
            corners = meta.get("arena_corners") or {}
            cx_full = (x0 + x1) * 0.5
            cy_full = (y0 + y1) * 0.5
            if all(c in corners for c in ("tl", "tr", "bl", "br")):
                ax0 = 0.5 * (corners["tl"][0] + corners["bl"][0])
                ax1 = 0.5 * (corners["tr"][0] + corners["br"][0])
                ay0 = 0.5 * (corners["tl"][1] + corners["tr"][1])
                ay1 = 0.5 * (corners["bl"][1] + corners["br"][1])
                aw = max(40.0, abs(ax1 - ax0))
                ah = max(40.0, abs(ay1 - ay0))
                wall_d = min(
                    abs(cx_full - ax0) / aw,
                    abs(ax1 - cx_full) / aw,
                    abs(cy_full - ay0) / ah,
                    abs(ay1 - cy_full) / ah,
                )
            else:
                wall_d = min(
                    cx_full / w_f,
                    (w_f - cx_full) / w_f,
                    cy_full / h_f,
                    (h_f - cy_full) / h_f,
                )

            sil_feats = extract_unlabeled_silhouette_features(mk_bool)
            sil_vec = [
                sil_feats["compactness"],
                sil_feats["aspect_ratio"],
                fg_area / float(head.cfg.roi_size * head.cfg.roi_size),
                float(x1 - x0) / float(max(w_f, h_f)),
                float(wall_d),
            ]

            # Zero-shot Digital Twin body-part features (0 Sturman OFT labels!)
            p_mass = [float(np.sum(probs[c, mk_bool])) / fg_area for c in range(1, 6)]
            part_masks = {
                "head": probs[1] + probs[2] + probs[3],
                "snout": probs[2],
                "ear": probs[3],
                "torso": probs[4],
                "tail": probs[5],
            }
            kps_roi, _ = extract_pose_from_part_masks(
                part_masks,
                instance_mask=mk_bool.astype(np.float32),
                config=BodyPartPoseConfig(chirality="anatomical", min_part_area_px=2),
            )
            nose_x = x0 + float(kps_roi["nose"].x) * scale
            nose_y = y0 + float(kps_roi["nose"].y) * scale
            tb_x = x0 + float(kps_roi["tail_base"].x) * scale
            tb_y = y0 + float(kps_roi["tail_base"].y) * scale
            neck_x = x0 + float(kps_roi["neck"].x) * scale
            neck_y = y0 + float(kps_roi["neck"].y) * scale
            le_x = x0 + float(kps_roi["left_ear"].x) * scale
            le_y = y0 + float(kps_roi["left_ear"].y) * scale
            re_x = x0 + float(kps_roi["right_ear"].x) * scale
            re_y = y0 + float(kps_roi["right_ear"].y) * scale
            bl_part = math.hypot(nose_x - tb_x, nose_y - tb_y)
            head_len = math.hypot(nose_x - neck_x, nose_y - neck_y)
            ear_span = math.hypot(le_x - re_x, le_y - re_y)
            if all(c in corners for c in ("tl", "tr", "bl", "br")):
                nose_wall = min(
                    abs(nose_x - ax0) / aw,
                    abs(ax1 - nose_x) / aw,
                    abs(nose_y - ay0) / ah,
                    abs(ay1 - nose_y) / ah,
                )
            else:
                nose_wall = wall_d
            parts_vec = (
                sil_vec
                + p_mass
                + [
                    p_mass[0]
                    / max(
                        0.05, p_mass[3]
                    ),  # head/torso ratio (spikes during rearing/grooming)
                    p_mass[1]
                    / max(
                        0.05, p_mass[0]
                    ),  # snout/head ratio (drops when nose tucked in grooming)
                    p_mass[2] / max(0.05, p_mass[0]),  # ear/head ratio
                    bl_part / max(20.0, float(x1 - x0)),
                    head_len / max(10.0, bl_part),
                    ear_span / max(10.0, bl_part),
                    float(nose_wall),
                    float(nose_wall - wall_d),
                    unc,
                ]
            )

            # Supervised DLC sparse keypoints feature vector (oracle comparison)
            dk = meta["dlc_kps"]
            d_bl = math.hypot(
                dk["nose"][0] - dk["tailbase"][0], dk["nose"][1] - dk["tailbase"][1]
            )
            d_hl = math.hypot(
                dk["nose"][0] - dk["neck"][0], dk["nose"][1] - dk["neck"][1]
            )
            d_es = math.hypot(
                dk["earl"][0] - dk["earr"][0], dk["earl"][1] - dk["earr"][1]
            )
            d_hw = math.hypot(
                dk["hipl"][0] - dk["hipr"][0], dk["hipl"][1] - dk["hipr"][1]
            )
            d_tl = math.hypot(
                dk["tailbase"][0] - dk["tailtip"][0],
                dk["tailbase"][1] - dk["tailtip"][1],
            )
            if all(c in corners for c in ("tl", "tr", "bl", "br")):
                d_nw = min(
                    abs(dk["nose"][0] - ax0) / aw,
                    abs(ax1 - dk["nose"][0]) / aw,
                    abs(dk["nose"][1] - ay0) / ah,
                    abs(ay1 - dk["nose"][1]) / ah,
                )
                d_bw = min(
                    abs(dk["bodycentre"][0] - ax0) / aw,
                    abs(ax1 - dk["bodycentre"][0]) / aw,
                    abs(dk["bodycentre"][1] - ay0) / ah,
                    abs(ay1 - dk["bodycentre"][1]) / ah,
                )
            else:
                d_nw, d_bw = wall_d, wall_d
            dlc_vec = [
                d_bl,
                d_hl,
                d_hl / max(10.0, d_bl),
                d_es / max(10.0, d_bl),
                d_hw / max(10.0, d_bl),
                d_tl / max(10.0, d_bl),
                d_nw,
                d_bw,
                d_nw - d_bw,
                dk["nose"][2],
                dk["earl"][2],
                dk["earr"][2],
            ]

            x_sil.append(sil_vec)
            x_parts.append(parts_vec)
            x_dlc.append(dlc_vec)
            y_all.append(cls_to_id[beh])
            vids.append(str(meta["video"]))

    arr_y = np.asarray(y_all, dtype=np.int64)
    arr_v = np.asarray(vids)
    unique_vids = sorted(set(vids))

    def _lovo_score(X: np.ndarray) -> Dict[str, Any]:
        preds = np.zeros_like(arr_y)
        for v in unique_vids:
            test_mask = arr_v == v
            train_mask = ~test_mask
            clf = HistGradientBoostingClassifier(
                max_iter=120, max_depth=4, learning_rate=0.06, random_state=42
            )
            clf.fit(X[train_mask], arr_y[train_mask])
            preds[test_mask] = clf.predict(X[test_mask])
        macro_f1 = float(f1_score(arr_y, preds, average="macro"))
        bal_acc = float(balanced_accuracy_score(arr_y, preds))
        per_cls = f1_score(
            arr_y, preds, average=None, labels=list(range(len(class_names)))
        )
        return {
            "macro_f1": round(macro_f1 * 100.0, 2),
            "balanced_acc": round(bal_acc * 100.0, 2),
            "per_class_f1": {
                c: round(float(per_cls[i]) * 100.0, 2)
                for i, c in enumerate(class_names)
            },
        }

    xs_arr = np.asarray(x_sil, dtype=np.float32)
    xp_arr = np.asarray(x_parts, dtype=np.float32)
    xd_arr = np.asarray(x_dlc, dtype=np.float32)
    return {
        "n_frames": int(len(arr_y)),
        "n_videos": int(len(unique_vids)),
        "silhouette_only": _lovo_score(xs_arr),
        "dt_v4_body_parts_zeroshot": _lovo_score(xp_arr),
        "supervised_dlc_keypoints": _lovo_score(xd_arr),
        "fusion_parts_plus_dlc": _lovo_score(np.concatenate([xp_arr, xd_arr], axis=1)),
    }


def _strip_raw(d: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not str(k).startswith("_raw_")}


def _aggregate_seeds(seed_runs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Summarize mean ± SD across multi-seed runs for every scalar metric."""
    if not seed_runs:
        raise ValueError("seed_runs must be non-empty.")

    def _mean_sd(vals: Sequence[float]) -> Dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 2),
            "sd": round(float(np.std(arr, ddof=0)), 2),
        }

    out: Dict[str, Any] = {
        "n_seeds": len(seed_runs),
        "seeds": [int(r["seed"]) for r in seed_runs],
    }
    for bench_key in ("mars_400", "tvm5k_13labs", "trimouse_3mice"):
        if bench_key in seed_runs[0]:
            out[bench_key] = {
                "pck020": _mean_sd([r[bench_key]["pck020"] for r in seed_runs]),
                "p50_norm": {
                    "mean": round(
                        float(np.mean([r[bench_key]["p50_norm"] for r in seed_runs])), 4
                    ),
                    "sd": round(
                        float(
                            np.std(
                                [r[bench_key]["p50_norm"] for r in seed_runs], ddof=0
                            )
                        ),
                        4,
                    ),
                },
                "polarity": _mean_sd([r[bench_key]["polarity"] for r in seed_runs]),
                "swap": _mean_sd([r[bench_key]["swap"] for r in seed_runs]),
                "auroc": {
                    "mean": round(
                        float(np.mean([r[bench_key]["auroc"] for r in seed_runs])), 4
                    ),
                    "sd": round(
                        float(
                            np.std([r[bench_key]["auroc"] for r in seed_runs], ddof=0)
                        ),
                        4,
                    ),
                },
                "pck020_at_80cov": _mean_sd(
                    [r[bench_key]["pck020_at_80cov"] for r in seed_runs]
                ),
                "seed0_detail": _strip_raw(seed_runs[0][bench_key]),
            }
    for dense_key in ("threejs_9scen", "dt_v4_val"):
        if dense_key in seed_runs[0]:
            out[dense_key] = {
                "sem5_miou": {
                    "mean": round(
                        float(np.mean([r[dense_key]["sem5_miou"] for r in seed_runs])),
                        4,
                    ),
                    "sd": round(
                        float(
                            np.std(
                                [r[dense_key]["sem5_miou"] for r in seed_runs], ddof=0
                            )
                        ),
                        4,
                    ),
                },
                "ood_macro_miou": {
                    "mean": round(
                        float(
                            np.mean([r[dense_key]["ood_macro_miou"] for r in seed_runs])
                        ),
                        4,
                    ),
                    "sd": round(
                        float(
                            np.std(
                                [r[dense_key]["ood_macro_miou"] for r in seed_runs],
                                ddof=0,
                            )
                        ),
                        4,
                    ),
                },
                "seed0_detail": seed_runs[0][dense_key],
            }
    return out


def eval_entropy_routed_hybrid(
    head: CutieBodyPartSegHead,
    predictor: MousePartMorphNetPredictor,
    samples: Sequence[Mapping[str, Any]],
    *,
    group_key: str,
    strain_key: Optional[str] = None,
    kp_field: str = "gt_kps",
    bl_field: str = "body_len",
    device: str = "cpu",
    beta: float = 6.0,
) -> Dict[str, Any]:
    """Zero-tuning inverse-entropy precision fusion + Active-QC routing between Cutie-v2 and MorphNet-v3."""
    all_probs, all_uncs = _batched_predict_probs(
        head, samples, device=device, batch_size=64, d4_tta=False
    )
    rows_blend: List[Dict[str, Any]] = []
    rows_route: List[Dict[str, Any]] = []
    groups: List[str] = []
    strains: List[str] = []
    routed_to_morph = 0

    for idx_s, s in enumerate(samples):
        mk = s["mask"].float().unsqueeze(0)
        fg_m = mk[0, 0].numpy() > 0.35
        p_c = all_probs[idx_s].copy()  # (6, 64, 64)
        h_c = float(all_uncs[idx_s])

        if "rgb_crop" in s and "mask_crop" in s:
            m_rgb = s["rgb_crop"]
            m_msk = np.asarray(s["mask_crop"], dtype=bool)
            ox0, oy0 = float(s["crop_bbox"][0]), float(s["crop_bbox"][1])
            sx_m, sy_m = 1.0, 1.0
        else:
            m_rgb = np.clip(
                s["img"].float().permute(1, 2, 0).numpy() * 255.0, 0, 255
            ).astype(np.uint8)
            m_msk = fg_m.copy()
            rx0_0, ry0_0, rx1_0, ry1_0 = s["roi"]
            ox0, oy0 = float(rx0_0), float(ry0_0)
            sx_m = (rx1_0 - rx0_0) / float(m_rgb.shape[1] - 1)
            sy_m = (ry1_0 - ry0_0) / float(m_rgb.shape[0] - 1)

        predictor.reset_temporal_state()
        m_out = predictor.predict_instance(m_rgb, m_msk, camera_view="top")

        p_blend = p_c.copy()
        u_blend = h_c
        p_route = p_c.copy()
        u_route = h_c
        if m_out is not None:
            crop_obj, res_obj = m_out
            cx0, cy0, cx1, cy1 = [int(v) for v in crop_obj.crop_bbox]
            wp = res_obj.work_part_probs.astype(np.float32)
            ch, cw = cy1 - cy0, cx1 - cx0
            if wp.shape[1:] != (ch, cw):
                wp = np.stack(
                    [
                        cv2.resize(wp[c], (cw, ch), interpolation=cv2.INTER_LINEAR)
                        for c in range(5)
                    ],
                    axis=0,
                )
            rx0, ry0, rx1, ry1 = s["roi"]
            xs = (
                np.linspace(rx0, rx1, head.cfg.roi_size, dtype=np.float32) - ox0
            ) / max(1e-6, sx_m) - float(cx0)
            ys = (
                np.linspace(ry0, ry1, head.cfg.roi_size, dtype=np.float32) - oy0
            ) / max(1e-6, sy_m) - float(cy0)
            gx, gy = np.meshgrid(xs, ys)
            mp_roi = np.stack(
                [
                    cv2.remap(
                        wp[c],
                        gx,
                        gy,
                        interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0.0,
                    )
                    for c in range(5)
                ],
                axis=0,
            )
            mp_sum = np.sum(mp_roi, axis=0, keepdims=True)
            valid = (mp_sum[0] > 0.05) & fg_m
            if np.any(valid):
                mp_norm = np.zeros_like(mp_roi)
                mp_norm[:, valid] = mp_roi[:, valid] / np.maximum(
                    mp_sum[:, valid], 1e-6
                )
                fg_pm = np.clip(mp_norm[:, valid], 1e-6, 1.0)
                h_m = float(
                    np.mean(-np.sum(fg_pm * np.log(fg_pm), axis=0) / math.log(5.0))
                )
                # Inverse-entropy precision weighting
                wc = math.exp(-beta * h_c)
                wm = math.exp(-beta * h_m)
                alpha_c = wc / max(1e-9, wc + wm)
                p_blend[1:, valid] = (
                    alpha_c * p_c[1:, valid] + (1.0 - alpha_c) * mp_norm[:, valid]
                )
                p_blend[1:, valid] /= np.maximum(
                    np.sum(p_blend[1:, valid], axis=0, keepdims=True), 1e-6
                )
                fg_pb = np.clip(p_blend[1:, fg_m], 1e-6, 1.0)
                u_blend = float(
                    np.mean(-np.sum(fg_pb * np.log(fg_pb), axis=0) / math.log(5.0))
                )
                # Active-QC routing: trust MorphNet when Cutie has high foreground entropy (>0.22)
                if h_m < h_c:
                    routed_to_morph += 1
                    p_route = np.zeros_like(p_c)
                    p_route[0, ~fg_m] = 1.0
                    p_route[1:, valid] = mp_norm[:, valid]
                    missing = fg_m & (~valid)
                    if np.any(missing):
                        p_route[1:, missing] = p_c[1:, missing]
                    u_route = h_m

        x0, y0, x1, y1 = s["roi"]
        scale = (x1 - x0) / float(head.cfg.roi_size - 1)
        meta = s["meta"]
        for pr_cur, u_cur, tgt in (
            (p_blend, u_blend, rows_blend),
            (p_route, u_route, rows_route),
        ):
            pm = {
                "head": pr_cur[1] + pr_cur[2] + pr_cur[3],
                "snout": pr_cur[2],
                "ear": pr_cur[3],
                "torso": pr_cur[4],
                "tail": pr_cur[5],
            }
            kps_r, _ = extract_pose_from_part_masks(
                pm,
                instance_mask=mk[0, 0].numpy(),
                config=BodyPartPoseConfig(chirality="anatomical", min_part_area_px=2),
            )
            pred_d = {
                k: (x0 + float(kps_r[k].x) * scale, y0 + float(kps_r[k].y) * scale)
                for k in KP_NAMES
            }
            sc = _score_visible_keypoints(pred_d, meta[kp_field], float(meta[bl_field]))
            sc["unc"] = u_cur
            tgt.append(sc)
        groups.append(str(meta.get(group_key, "all")))
        if strain_key is not None:
            strains.append(str(meta.get(strain_key, "unknown")))

    return {
        "precision_blend": _aggregate_pose_eval(
            rows_blend,
            groups,
            strains=strains if strain_key is not None else None,
            keep_raw=True,
        ),
        "min_entropy_router": _aggregate_pose_eval(
            rows_route,
            groups,
            strains=strains if strain_key is not None else None,
            keep_raw=True,
        ),
        "routed_to_morph_frac": round(routed_to_morph / max(1, len(samples)), 4),
    }


def _ensure_calms_chirality(calms_temp: Sequence[Mapping[str, Any]]) -> None:
    """Dataset-level chirality check: swap left/right ONLY if an entire dataset/episode
    majority uses reversed CalMS21/MARS ear-hip convention (det > 0), never mutating
    isolated noisy or rolled frames individually.
    """
    for ep in calms_temp:
        dets: List[float] = []
        for fr in ep.get("frames", ()):
            for m in fr.get("mice", ()):
                gk = m["meta"]["gt_kps"]
                if all(k in gk for k in ("nose", "neck", "left_ear", "right_ear")):
                    hv = np.array(gk["nose"]) - np.array(gk["neck"])
                    lr = np.array(gk["left_ear"]) - np.array(gk["right_ear"])
                    dets.append(float(hv[0] * lr[1] - hv[1] * lr[0]))
        if dets and float(np.median(dets)) > 0.0:
            for fr in ep.get("frames", ()):
                for m in fr.get("mice", ()):
                    gk = dict(m["meta"]["gt_kps"])
                    if "left_ear" in gk and "right_ear" in gk:
                        gk["left_ear"], gk["right_ear"] = (
                            gk["right_ear"],
                            gk["left_ear"],
                        )
                    if "left_hip" in gk and "right_hip" in gk:
                        gk["left_hip"], gk["right_hip"] = (
                            gk["right_hip"],
                            gk["left_hip"],
                        )
                    m["meta"]["gt_kps"] = gk


def _run_refresh_e3_e4_e5(device: str) -> None:
    """Fast checkpoint-based refresh for E3 (MorphNet + adaptive hybrid), E4 (clean CalMS21), and E5."""
    import json

    out_json = BENCH_ROOT / "digital_twin_v4_benchmark_results.json"
    master = json.loads(out_json.read_text(encoding="utf-8"))

    mars_eval = safe_torch_load(
        MARS_STUDY_DIR / "cache_mars_eval_400.pt", map_location="cpu"
    )["samples"]
    tvm5k_eval = safe_torch_load(
        CACHE_ROOT / "cache_tvm5k_test.pt", map_location="cpu"
    )["samples"]
    trimouse_eval = safe_torch_load(
        CACHE_ROOT / "cache_trimouse_eval.pt", map_location="cpu"
    )["samples"]
    calms_temp = safe_torch_load(
        CACHE_ROOT / "cache_calms21_temporal.pt", map_location="cpu"
    )["episodes"]
    _ensure_calms_chirality(calms_temp)
    sturman_oft = safe_torch_load(
        CACHE_ROOT / "cache_sturman_oft_ethology.pt", map_location="cpu"
    )["samples"]

    heads: Dict[str, CutieBodyPartSegHead] = {}
    for name in (
        "sim_v3",
        "dt_v4_all_iso",
        "dt_v4_multilab",
        "dt_v4_full",
        "dt_v4_full_distill0",
    ):
        hd, _ = load_cutie_body_part_seg_checkpoint(
            CKPT_ROOT / f"cutie_v2_{name}_s42.pt", device="cpu"
        )
        heads[name] = hd

    # ── E3: MorphNet-v3 paired stats + Adaptive Entropy-Weighted Hybrid ──
    print(
        "\n=== Refresh E3: MorphNet-v3 Paired Tests + Adaptive Hybrid ===", flush=True
    )
    mn_zs = MousePartMorphNetPredictor.from_checkpoint(MORPHNET_ZS_PT, device="cpu")
    mn_dt = MousePartMorphNetPredictor.from_checkpoint(
        CKPT_ROOT / "morphnet_v3_dt_v4_0shot.pt", device="cpu"
    )
    mn_raw_zs, mn_raw_dt = {}, {}
    hyb_blend_out, hyb_route_out = {}, {}
    e3_stats: Dict[str, Any] = {}
    for bk, ss, gk, sk, kf, bf in (
        (
            "mars_400",
            mars_eval,
            "regime",
            "mouse_strain",
            "gt_keypoints",
            "body_len_px",
        ),
        ("tvm5k_13labs", tvm5k_eval, "source_dataset", None, "gt_kps", "body_len"),
        ("trimouse_3mice", trimouse_eval, "video", None, "gt_kps", "body_len"),
    ):
        r_zs = eval_morphnet_on_pose_cache(
            mn_zs,
            ss,
            group_key=gk,
            strain_key=sk,
            kp_field=kf,
            bl_field=bf,
            keep_raw=True,
        )
        r_dt = eval_morphnet_on_pose_cache(
            mn_dt,
            ss,
            group_key=gk,
            strain_key=sk,
            kp_field=kf,
            bl_field=bf,
            keep_raw=True,
        )
        mn_raw_zs[bk] = r_zs
        mn_raw_dt[bk] = r_dt
        h_res = eval_entropy_routed_hybrid(
            heads["dt_v4_full_distill0"],
            mn_dt,
            ss,
            group_key=gk,
            strain_key=sk,
            kp_field=kf,
            bl_field=bf,
            device=device,
        )
        hyb_blend_out[bk] = _strip_raw(h_res["precision_blend"])
        hyb_route_out[bk] = _strip_raw(h_res["min_entropy_router"])
        hyb_route_out[bk]["routed_to_morph_frac"] = h_res["routed_to_morph_frac"]
        e3_stats[bk] = {
            "morphnet_dt_v4_vs_atlas": {
                "delta_pck020_pts": round(r_dt["pck020"] - r_zs["pck020"], 2),
                "delta_polarity_pts": round(r_dt["polarity"] - r_zs["polarity"], 2),
                "p_wilcoxon": _paired_wilcoxon_p(
                    r_dt["_raw_pck020"], r_zs["_raw_pck020"]
                ),
                "p_mcnemar": _mcnemar_exact_p(r_zs["_raw_pol"], r_dt["_raw_pol"]),
            },
            "entropy_router_vs_morphnet_atlas": {
                "delta_pck020_pts": round(
                    h_res["min_entropy_router"]["pck020"] - r_zs["pck020"], 2
                ),
                "p_wilcoxon": _paired_wilcoxon_p(
                    h_res["min_entropy_router"]["_raw_pck020"], r_zs["_raw_pck020"]
                ),
            },
        }
        print(
            f"  [{bk}] MorphNet Atlas={r_zs['pck020']:.1f}% -> DT-v4={r_dt['pck020']:.1f}% "
            f"(p_W={e3_stats[bk]['morphnet_dt_v4_vs_atlas']['p_wilcoxon']:.2e}) | "
            f"PrecBlend={hyb_blend_out[bk]['pck020']:.1f}% | "
            f"MinEntRouter={hyb_route_out[bk]['pck020']:.1f}% (morph%={h_res['routed_to_morph_frac'] * 100:.0f}%)",
            flush=True,
        )

    # Add 3-benchmark Holm-Bonferroni correction across [mars_400, tvm5k_13labs, trimouse_3mice]
    e3_bks = ["mars_400", "tvm5k_13labs", "trimouse_3mice"]
    mn_holm = _holm_bonferroni(
        [e3_stats[bk]["morphnet_dt_v4_vs_atlas"]["p_wilcoxon"] for bk in e3_bks]
    )
    rt_holm = _holm_bonferroni(
        [
            e3_stats[bk]["entropy_router_vs_morphnet_atlas"]["p_wilcoxon"]
            for bk in e3_bks
        ]
    )
    for bk, ph_mn, ph_rt in zip(e3_bks, mn_holm, rt_holm):
        e3_stats[bk]["morphnet_dt_v4_vs_atlas"]["p_wilcoxon_holm"] = ph_mn
        e3_stats[bk]["entropy_router_vs_morphnet_atlas"]["p_wilcoxon_holm"] = ph_rt

    master["experiment_3_morphnet_and_hybrid"]["hybrid_precision_blend_0label"] = (
        hyb_blend_out
    )
    master["experiment_3_morphnet_and_hybrid"]["hybrid_min_entropy_router_0label"] = (
        hyb_route_out
    )
    master["experiment_3_morphnet_and_hybrid"]["paired_stat_tests"] = e3_stats

    # ── E4: Clean CalMS21 Continuous Temporal Polarity Lock ──
    print("\n=== Refresh E4: Clean CalMS21 Temporal Polarity Lock ===", flush=True)
    temporal_results = {
        k: eval_temporal_polarity_lock_calms21(heads[k], calms_temp)
        for k in ("sim_v3", "dt_v4_all_iso", "dt_v4_full", "dt_v4_full_distill0")
    }
    for k, v in temporal_results.items():
        print(
            f"  {k:22s}: all {v['single_frame_all']['pck020']:.1f}% -> {v['temporal_lock_all']['pck020']:.1f}% "
            f"(pol {v['single_frame_all']['polarity']:.1f}% -> {v['temporal_lock_all']['polarity']:.1f}%) | "
            f"curled {v['single_frame_curled']['pck020']:.1f}% -> {v['temporal_lock_curled']['pck020']:.1f}% "
            f"(fixes={v['corrected_flips']}, p_pol={v['p_mcnemar_pol_all']:.2e})",
            flush=True,
        )
    master["experiment_4_temporal_polarity_lock"] = temporal_results

    # ── E5: Sturman OFT Ethology (add dt_v4_full + dt_v4_full_distill0) ──
    print("\n=== Refresh E5: Sturman OFT Ethology (all tiers) ===", flush=True)
    for k in ("dt_v4_full", "dt_v4_full_distill0"):
        res_e5 = eval_sturman_oft_downstream_ethology(heads[k], sturman_oft)
        master["experiment_5_sturman_oft_ethology"][k] = res_e5
        print(
            f"  {k:22s}: SilOnly={res_e5['silhouette_only']['macro_f1']:.1f}% | "
            f"DT-Parts(0-OFT)={res_e5['dt_v4_body_parts_zeroshot']['macro_f1']:.1f}% "
            f"(Groom={res_e5['dt_v4_body_parts_zeroshot']['per_class_f1']['Grooming']:.1f}%, "
            f"Unsup={res_e5['dt_v4_body_parts_zeroshot']['per_class_f1']['Unsupported']:.1f}%) | "
            f"SupDLC={res_e5['supervised_dlc_keypoints']['macro_f1']:.1f}% | "
            f"Fusion={res_e5['fusion_parts_plus_dlc']['macro_f1']:.1f}%",
            flush=True,
        )

    atomic_write_json(out_json, master)
    print(f"\n[DONE] Updated master JSON -> {out_json}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 777])
    parser.add_argument("--iso-budget", type=int, default=450)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--refresh-e3-e4-e5", action="store_true")
    args = parser.parse_args()

    BENCH_ROOT.mkdir(parents=True, exist_ok=True)
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    device = resolve_device()
    if args.refresh_e3_e4_e5:
        _run_refresh_e3_e4_e5(device)
        return
    print(
        f"[bench] Using device={device}, seeds={args.seeds}, iso_budget={args.iso_budget}, epochs={args.epochs}",
        flush=True,
    )

    print("[load] Loading all real & Digital Twin v4 caches...", flush=True)
    sim_v3 = safe_torch_load(MARS_STUDY_DIR / "cache_sim_v3.pt", map_location="cpu")
    mars_eval = safe_torch_load(
        MARS_STUDY_DIR / "cache_mars_eval_400.pt", map_location="cpu"
    )["samples"]
    mars_unlab = safe_torch_load(
        MARS_STUDY_DIR / "cache_mars_unlabeled_distill.pt", map_location="cpu"
    )["samples"]
    mars_weak = safe_torch_load(
        MARS_STUDY_DIR / "cache_mars_weak_kp_600.pt", map_location="cpu"
    )["samples"]
    threejs_9 = safe_torch_load(
        MARS_STUDY_DIR / "cache_threejs_9scen.pt", map_location="cpu"
    )["samples"]

    tvm5k_eval = safe_torch_load(
        CACHE_ROOT / "cache_tvm5k_test.pt", map_location="cpu"
    )["samples"]
    trimouse_eval = safe_torch_load(
        CACHE_ROOT / "cache_trimouse_eval.pt", map_location="cpu"
    )["samples"]
    calms_temp = safe_torch_load(
        CACHE_ROOT / "cache_calms21_temporal.pt", map_location="cpu"
    )["episodes"]
    _ensure_calms_chirality(calms_temp)
    sturman_oft = safe_torch_load(
        CACHE_ROOT / "cache_sturman_oft_ethology.pt", map_location="cpu"
    )["samples"]

    dt_core = safe_torch_load(CACHE_ROOT / "cache_dt_v4_core.pt", map_location="cpu")[
        "samples"
    ]
    dt_val = safe_torch_load(CACHE_ROOT / "cache_dt_v4_val.pt", map_location="cpu")[
        "samples"
    ]
    dt_adts = safe_torch_load(
        CACHE_ROOT / "cache_dt_v4_adts_mars.pt", map_location="cpu"
    )["samples"]
    dt_multi = safe_torch_load(
        CACHE_ROOT / "cache_dt_v4_multilab.pt", map_location="cpu"
    )["samples"]

    budget = int(args.iso_budget)
    dt_val_tl = [
        {**s["tailless_view"], "meta": s.get("meta", {})}
        for s in dt_val
        if "tailless_view" in s
    ]
    val_pool = list(sim_v3["val"]) + list(dt_val) + dt_val_tl
    print(
        f"[load] Pools: sim_v3={len(sim_v3['train'])}, dt_core={len(dt_core)}, "
        f"dt_adts={len(dt_adts)}, dt_multi={len(dt_multi)}, val={len(val_pool)}",
        flush=True,
    )
    print(
        f"[load] Real Eval: MARS={len(mars_eval)}, TVM5K={len(tvm5k_eval)}, "
        f"TriMouse={len(trimouse_eval)}, SturmanOFT={len(sturman_oft)}, 3D-9Scen={len(threejs_9)}",
        flush=True,
    )

    def _eval_all_for_head(
        head: CutieBodyPartSegHead,
        *,
        morphnet_blend: Optional[MousePartMorphNetPredictor] = None,
    ) -> Dict[str, Any]:
        return {
            "mars_400": eval_cutie_head_on_pose_cache(
                head,
                mars_eval,
                group_key="regime",
                strain_key="mouse_strain",
                kp_field="gt_keypoints",
                bl_field="body_len_px",
                morphnet_blend=morphnet_blend,
                device=device,
            ),
            "tvm5k_13labs": eval_cutie_head_on_pose_cache(
                head,
                tvm5k_eval,
                group_key="source_dataset",
                morphnet_blend=morphnet_blend,
                device=device,
            ),
            "trimouse_3mice": eval_cutie_head_on_pose_cache(
                head,
                trimouse_eval,
                group_key="video",
                morphnet_blend=morphnet_blend,
                device=device,
            ),
            "threejs_9scen": eval_cutie_head_on_dense(head, threejs_9, device=device),
            "dt_v4_val": eval_cutie_head_on_dense(head, dt_val, device=device),
        }

    # ── EXPERIMENT 1: ISO-BUDGET DIGITAL TWIN FIDELITY LADDER (3 SEEDS) ──
    ladder_pools: Dict[str, List[Mapping[str, Any]]] = {
        "sim_v3": _stratified_iso_sample(sim_v3["train"], budget, seed=42),
        "dt_v4_core": _stratified_iso_sample(dt_core, budget, seed=42),
        "dt_v4_adts_mars": _stratified_iso_sample(dt_adts, budget, seed=42),
        "dt_v4_multilab": _stratified_iso_sample(dt_multi, budget, seed=42),
        "dt_v4_all_iso": _stratified_iso_sample(
            _stratified_iso_sample(dt_core, budget // 3, seed=42)
            + _stratified_iso_sample(dt_adts, budget // 3, seed=43)
            + _stratified_iso_sample(dt_multi, budget - 2 * (budget // 3), seed=44),
            budget,
            seed=45,
        ),
        "dt_v4_full": list(dt_core) + list(dt_adts) + list(dt_multi),
    }

    ladder_results: Dict[str, Any] = {}
    seed0_raw: Dict[str, Dict[str, Any]] = {}
    seed0_heads: Dict[str, CutieBodyPartSegHead] = {}

    for tier_name, pool in ladder_pools.items():
        print(
            f"\n=== E1 Fidelity Ladder: {tier_name} (N={len(pool)}, seeds={args.seeds}) ===",
            flush=True,
        )
        seed_runs = []
        for s_i, seed in enumerate(args.seeds):
            head, tr_info = train_cutie_v2_head(
                pool,
                val_pool,
                epochs=args.epochs,
                batch_size=48,
                lr=2.4e-3,
                seed=seed,
                device=device,
            )
            ev = _eval_all_for_head(head)
            ev["seed"] = seed
            ev["train_info"] = tr_info
            seed_runs.append(ev)
            print(
                f"  seed={seed}: MARS={ev['mars_400']['pck020']:.1f}% "
                f"(W={ev['mars_400']['by_strain'].get('white_balbc', 0):.1f}%, "
                f"Curl={ev['mars_400']['by_group'].get('curled_compact', {}).get('pck020', 0):.1f}%) | "
                f"TVM5K={ev['tvm5k_13labs']['pck020']:.1f}% | "
                f"TriMouse={ev['trimouse_3mice']['pck020']:.1f}% | "
                f"3D-OOD={ev['threejs_9scen']['ood_macro_miou']:.3f} | "
                f"DTv4-Val={ev['dt_v4_val']['sem5_miou']:.3f}",
                flush=True,
            )
            if s_i == 0:
                seed0_heads[tier_name] = head
                seed0_raw[tier_name] = {
                    k: ev[k] for k in ("mars_400", "tvm5k_13labs", "trimouse_3mice")
                }
                save_cutie_body_part_seg_checkpoint(
                    head, CKPT_ROOT / f"cutie_v2_{tier_name}_s{seed}.pt"
                )
        ladder_results[tier_name] = _aggregate_seeds(seed_runs)

    # ── ZERO-LABEL UNLABELED REAL CONSENSUS DISTILLATION ON TOP OF DT-v4 ──
    print(
        "\n=== E1b: Zero-Label Unlabeled MARS Consensus Distillation (0 real labels!) ===",
        flush=True,
    )
    distill_results: Dict[str, Any] = {}
    for base_name, replay_pool in (
        ("sim_v3", ladder_pools["sim_v3"]),
        ("dt_v4_adts_mars", ladder_pools["dt_v4_adts_mars"]),
        ("dt_v4_all_iso", ladder_pools["dt_v4_all_iso"]),
        ("dt_v4_full", ladder_pools["dt_v4_full"]),
    ):
        seed_runs = []
        replay_sub = _stratified_iso_sample(replay_pool, 300, seed=99)
        comb_pool = list(mars_unlab) + replay_sub
        init_sd = {
            k: v.detach().cpu().clone()
            for k, v in seed0_heads[base_name].state_dict().items()
        }
        for s_i, seed in enumerate(args.seeds):
            head, tr_info = train_cutie_v2_head(
                comb_pool,
                val_pool,
                init_state_dict=init_sd,
                epochs=20,
                batch_size=48,
                lr=1.2e-3,
                anchor_lambda=5e-4,
                seed=seed,
                device=device,
            )
            ev = _eval_all_for_head(head)
            ev["seed"] = seed
            ev["train_info"] = tr_info
            seed_runs.append(ev)
            print(
                f"  {base_name}+0LblDistill s={seed}: MARS={ev['mars_400']['pck020']:.1f}% "
                f"(W={ev['mars_400']['by_strain'].get('white_balbc', 0):.1f}%, "
                f"Curl={ev['mars_400']['by_group'].get('curled_compact', {}).get('pck020', 0):.1f}%) | "
                f"TVM5K={ev['tvm5k_13labs']['pck020']:.1f}% | TriMouse={ev['trimouse_3mice']['pck020']:.1f}% | "
                f"3D-OOD={ev['threejs_9scen']['ood_macro_miou']:.3f}",
                flush=True,
            )
            if s_i == 0:
                seed0_heads[f"{base_name}_distill0"] = head
                seed0_raw[f"{base_name}_distill0"] = {
                    k: ev[k] for k in ("mars_400", "tvm5k_13labs", "trimouse_3mice")
                }
                save_cutie_body_part_seg_checkpoint(
                    head, CKPT_ROOT / f"cutie_v2_{base_name}_distill0_s{seed}.pt"
                )
        distill_results[f"{base_name}_distill0"] = _aggregate_seeds(seed_runs)

    # ── EXPERIMENT 2: FEW-SHOT LABEL-EFFICIENCY CURVE (N_real in {10, 25, 50, 200}) ──
    print(
        "\n=== E2: Few-Shot Real Label-Efficiency Curve (0 dense polygons, Weak-KP) ===",
        flush=True,
    )
    fewshot_results: Dict[str, Any] = {}
    rng_fs = np.random.default_rng(2026)
    weak_idx = np.arange(len(mars_weak))
    rng_fs.shuffle(weak_idx)
    weak_shuffled = [mars_weak[int(i)] for i in weak_idx]

    for regime in ("real_only_scratch", "sim_v3_replay", "dt_v4_all_replay"):
        fewshot_results[regime] = {}
        for n_real in (10, 25, 50, 200):
            real_sub = weak_shuffled[:n_real]
            # Oversample tiny N so epochs have enough gradient steps
            rep = max(1, min(6, int(math.ceil(60.0 / n_real))))
            if regime == "real_only_scratch":
                tr_pool = real_sub * rep
                init_sd = None
                anch = 0.0
                lr_fs = 2.0e-3
            elif regime == "sim_v3_replay":
                n_rep_syn = max(60, n_real)
                tr_pool = real_sub * rep + _stratified_iso_sample(
                    ladder_pools["sim_v3"], n_rep_syn, seed=42
                )
                init_sd = {
                    k: v.detach().cpu().clone()
                    for k, v in seed0_heads["sim_v3"].state_dict().items()
                }
                anch = 5e-4
                lr_fs = 1.0e-3
            else:
                n_rep_syn = max(60, n_real)
                tr_pool = real_sub * rep + _stratified_iso_sample(
                    ladder_pools["dt_v4_all_iso"], n_rep_syn, seed=42
                )
                init_sd = {
                    k: v.detach().cpu().clone()
                    for k, v in seed0_heads["dt_v4_all_iso"].state_dict().items()
                }
                anch = 5e-4
                lr_fs = 1.0e-3

            head, tr_info = train_cutie_v2_head(
                tr_pool,
                val_pool,
                init_state_dict=init_sd,
                epochs=20,
                batch_size=48,
                lr=lr_fs,
                anchor_lambda=anch,
                seed=42,
                device=device,
            )
            ev = _eval_all_for_head(head)
            fewshot_results[regime][f"N={n_real}"] = {
                "mars_400": _strip_raw(ev["mars_400"]),
                "tvm5k_13labs": _strip_raw(ev["tvm5k_13labs"]),
                "trimouse_3mice": _strip_raw(ev["trimouse_3mice"]),
                "threejs_9scen": ev["threejs_9scen"],
                "dt_v4_val": ev["dt_v4_val"],
            }
            print(
                f"  {regime:18s} N={n_real:3d}: MARS={ev['mars_400']['pck020']:.1f}% | "
                f"TVM5K={ev['tvm5k_13labs']['pck020']:.1f}% | "
                f"TriMouse={ev['trimouse_3mice']['pck020']:.1f}% | "
                f"3D-OOD={ev['threejs_9scen']['ood_macro_miou']:.3f}",
                flush=True,
            )

    # ── EXPERIMENT 3: DUAL-ARCHITECTURE VALIDATION (MorphNet-v3 + Hybrid Fusion) ──
    print(
        "\n=== E3: MorphNet-v3 (234K params, 0.000% folding) + DT-v4 Transfer & Hybrid ===",
        flush=True,
    )
    morphnet_results: Dict[str, Any] = {}
    if MORPHNET_ZS_PT.is_file():
        mn_zs = MousePartMorphNetPredictor.from_checkpoint(MORPHNET_ZS_PT, device="cpu")
        morphnet_results["morphnet_v3_atlas_0shot"] = {
            "mars_400": _strip_raw(
                eval_morphnet_on_pose_cache(
                    mn_zs,
                    mars_eval,
                    group_key="regime",
                    strain_key="mouse_strain",
                    kp_field="gt_keypoints",
                    bl_field="body_len_px",
                    keep_raw=False,
                )
            ),
            "tvm5k_13labs": _strip_raw(
                eval_morphnet_on_pose_cache(
                    mn_zs, tvm5k_eval, group_key="source_dataset", keep_raw=False
                )
            ),
            "trimouse_3mice": _strip_raw(
                eval_morphnet_on_pose_cache(
                    mn_zs, trimouse_eval, group_key="video", keep_raw=False
                )
            ),
        }
        print(
            f"  MorphNet-v3 (0-shot Atlas): MARS={morphnet_results['morphnet_v3_atlas_0shot']['mars_400']['pck020']:.1f}% | "
            f"TVM5K={morphnet_results['morphnet_v3_atlas_0shot']['tvm5k_13labs']['pck020']:.1f}% | "
            f"TriMouse={morphnet_results['morphnet_v3_atlas_0shot']['trimouse_3mice']['pck020']:.1f}% | "
            f"fold={morphnet_results['morphnet_v3_atlas_0shot']['tvm5k_13labs']['folding_pct']:.3f}%",
            flush=True,
        )

        # Adapt MorphNet-v3 purely on DT-v4 (0 real labels!) with proportional 3D-Atlas replay
        dt_morph_samples = [
            (s["rgb_crop"], s["mask_crop"], s["sem_crop"])
            for s in ladder_pools["dt_v4_all_iso"]
            if "rgb_crop" in s and "mask_crop" in s and "sem_crop" in s
        ][:240]
        dt_morph_val = [
            (s["rgb_crop"], s["mask_crop"], s["sem_crop"])
            for s in dt_val
            if "rgb_crop" in s and "mask_crop" in s and "sem_crop" in s
        ][:48]
        mn_dt_path = CKPT_ROOT / "morphnet_v3_dt_v4_0shot.pt"
        fine_tune_mouse_part_morph_net(
            dt_morph_samples,
            val_samples=dt_morph_val,
            base_checkpoint=MORPHNET_ZS_PT,
            epochs=16,
            batch_size=16,
            learning_rate=1.0e-3,
            atlas_replay_samples=96,
            anchor_weight=1e-3,
            device="cpu",
            seed=42,
            save_path=mn_dt_path,
        )
        mn_dt = MousePartMorphNetPredictor.from_checkpoint(mn_dt_path, device="cpu")
        morphnet_results["morphnet_v3_dt_v4_0shot"] = {
            "mars_400": _strip_raw(
                eval_morphnet_on_pose_cache(
                    mn_dt,
                    mars_eval,
                    group_key="regime",
                    strain_key="mouse_strain",
                    kp_field="gt_keypoints",
                    bl_field="body_len_px",
                    keep_raw=False,
                )
            ),
            "tvm5k_13labs": _strip_raw(
                eval_morphnet_on_pose_cache(
                    mn_dt, tvm5k_eval, group_key="source_dataset", keep_raw=False
                )
            ),
            "trimouse_3mice": _strip_raw(
                eval_morphnet_on_pose_cache(
                    mn_dt, trimouse_eval, group_key="video", keep_raw=False
                )
            ),
        }
        print(
            f"  MorphNet-v3 (DT-v4 0-shot): MARS={morphnet_results['morphnet_v3_dt_v4_0shot']['mars_400']['pck020']:.1f}% | "
            f"TVM5K={morphnet_results['morphnet_v3_dt_v4_0shot']['tvm5k_13labs']['pck020']:.1f}% | "
            f"TriMouse={morphnet_results['morphnet_v3_dt_v4_0shot']['trimouse_3mice']['pck020']:.1f}% | "
            f"fold={morphnet_results['morphnet_v3_dt_v4_0shot']['tvm5k_13labs']['folding_pct']:.3f}%",
            flush=True,
        )

        # Adaptive precision-blend & min-entropy router + paired Wilcoxon/McNemar stats
        mn_raw_zs: Dict[str, Any] = {}
        mn_raw_dt: Dict[str, Any] = {}
        hyb_blend_out: Dict[str, Any] = {}
        hyb_route_out: Dict[str, Any] = {}
        e3_stats: Dict[str, Any] = {}
        for bk, ss, gk, sk, kf, bf in (
            (
                "mars_400",
                mars_eval,
                "regime",
                "mouse_strain",
                "gt_keypoints",
                "body_len_px",
            ),
            ("tvm5k_13labs", tvm5k_eval, "source_dataset", None, "gt_kps", "body_len"),
            ("trimouse_3mice", trimouse_eval, "video", None, "gt_kps", "body_len"),
        ):
            r_zs = eval_morphnet_on_pose_cache(
                mn_zs,
                ss,
                group_key=gk,
                strain_key=sk,
                kp_field=kf,
                bl_field=bf,
                keep_raw=True,
            )
            r_dt = eval_morphnet_on_pose_cache(
                mn_dt,
                ss,
                group_key=gk,
                strain_key=sk,
                kp_field=kf,
                bl_field=bf,
                keep_raw=True,
            )
            mn_raw_zs[bk] = r_zs
            mn_raw_dt[bk] = r_dt
            h_res = eval_entropy_routed_hybrid(
                seed0_heads["dt_v4_full_distill0"],
                mn_dt,
                ss,
                group_key=gk,
                strain_key=sk,
                kp_field=kf,
                bl_field=bf,
                device=device,
            )
            hyb_blend_out[bk] = _strip_raw(h_res["precision_blend"])
            hyb_route_out[bk] = _strip_raw(h_res["min_entropy_router"])
            hyb_route_out[bk]["routed_to_morph_frac"] = h_res["routed_to_morph_frac"]
            e3_stats[bk] = {
                "morphnet_dt_v4_vs_atlas": {
                    "delta_pck020_pts": round(r_dt["pck020"] - r_zs["pck020"], 2),
                    "delta_polarity_pts": round(r_dt["polarity"] - r_zs["polarity"], 2),
                    "p_wilcoxon": _paired_wilcoxon_p(
                        r_dt["_raw_pck020"], r_zs["_raw_pck020"]
                    ),
                    "p_mcnemar": _mcnemar_exact_p(r_zs["_raw_pol"], r_dt["_raw_pol"]),
                },
                "entropy_router_vs_morphnet_atlas": {
                    "delta_pck020_pts": round(
                        h_res["min_entropy_router"]["pck020"] - r_zs["pck020"], 2
                    ),
                    "p_wilcoxon": _paired_wilcoxon_p(
                        h_res["min_entropy_router"]["_raw_pck020"], r_zs["_raw_pck020"]
                    ),
                },
            }
        e3_bks = ["mars_400", "tvm5k_13labs", "trimouse_3mice"]
        for bk, ph_mn, ph_rt in zip(
            e3_bks,
            _holm_bonferroni(
                [e3_stats[b]["morphnet_dt_v4_vs_atlas"]["p_wilcoxon"] for b in e3_bks]
            ),
            _holm_bonferroni(
                [
                    e3_stats[b]["entropy_router_vs_morphnet_atlas"]["p_wilcoxon"]
                    for b in e3_bks
                ]
            ),
        ):
            e3_stats[bk]["morphnet_dt_v4_vs_atlas"]["p_wilcoxon_holm"] = ph_mn
            e3_stats[bk]["entropy_router_vs_morphnet_atlas"]["p_wilcoxon_holm"] = ph_rt
        morphnet_results["hybrid_precision_blend_0label"] = hyb_blend_out
        morphnet_results["hybrid_min_entropy_router_0label"] = hyb_route_out
        morphnet_results["paired_stat_tests"] = e3_stats

    # ── EXPERIMENT 4: CONTINUOUS VIDEO TEMPORAL POLARITY LOCK (CalMS21) ──
    print(
        "\n=== E4: Bidirectional Temporal Polarity Lock on Continuous CalMS21 Videos ===",
        flush=True,
    )
    temporal_results = {
        k: eval_temporal_polarity_lock_calms21(seed0_heads[k], calms_temp)
        for k in ("sim_v3", "dt_v4_all_iso", "dt_v4_full", "dt_v4_full_distill0")
    }
    for k, v in temporal_results.items():
        print(
            f"  {k}: all {v['single_frame_all']['pck020']:.1f}% -> {v['temporal_lock_all']['pck020']:.1f}% "
            f"(pol {v['single_frame_all']['polarity']:.1f}% -> {v['temporal_lock_all']['polarity']:.1f}%) | "
            f"curled {v['single_frame_curled']['pck020']:.1f}% -> {v['temporal_lock_curled']['pck020']:.1f}% "
            f"(fixes={v['corrected_flips']})",
            flush=True,
        )

    # ── EXPERIMENT 5: DOWNSTREAM NEUROSCIENCE ETHOLOGY (Sturman OFT, 8-Video LOVO CV) ──
    print(
        "\n=== E5: Downstream Ethology (Sturman OFT 8-Video Leave-One-Video-Out CV) ===",
        flush=True,
    )
    ethology_results = {
        k: eval_sturman_oft_downstream_ethology(seed0_heads[k], sturman_oft)
        for k in (
            "sim_v3",
            "dt_v4_all_iso",
            "dt_v4_multilab",
            "dt_v4_full",
            "dt_v4_full_distill0",
        )
    }
    for k, v in ethology_results.items():
        print(
            f"  {k}: SilOnly={v['silhouette_only']['macro_f1']:.1f}% | "
            f"DT-Parts(0-OFT)={v['dt_v4_body_parts_zeroshot']['macro_f1']:.1f}% | "
            f"SupDLC={v['supervised_dlc_keypoints']['macro_f1']:.1f}% | "
            f"Fusion={v['fusion_parts_plus_dlc']['macro_f1']:.1f}%",
            flush=True,
        )

    # ── STATISTICAL HYPOTHESIS TESTS (Holm-Bonferroni Wilcoxon & Exact McNemar) ──
    stat_tests: Dict[str, Any] = {}
    for bench_key in ("mars_400", "tvm5k_13labs", "trimouse_3mice"):
        comps = [
            ("dt_v4_core", "sim_v3"),
            ("dt_v4_adts_mars", "sim_v3"),
            ("dt_v4_multilab", "sim_v3"),
            ("dt_v4_all_iso", "sim_v3"),
            ("dt_v4_full", "sim_v3"),
            ("dt_v4_all_iso_distill0", "sim_v3_distill0"),
            ("dt_v4_full_distill0", "sim_v3_distill0"),
            ("dt_v4_full_distill0", "sim_v3"),
        ]
        raw_p_w, raw_p_m, entries = [], [], []
        for a_name, b_name in comps:
            ra = seed0_raw[a_name][bench_key]
            rb = seed0_raw[b_name][bench_key]
            pw = _paired_wilcoxon_p(ra["_raw_pck020"], rb["_raw_pck020"])
            pm = _mcnemar_exact_p(rb["_raw_pol"], ra["_raw_pol"])
            delta_pck = round(
                float(np.mean(ra["_raw_pck020"]) - np.mean(rb["_raw_pck020"])) * 100.0,
                2,
            )
            delta_pol = round(
                float(np.mean(ra["_raw_pol"]) - np.mean(rb["_raw_pol"])) * 100.0, 2
            )
            raw_p_w.append(pw)
            raw_p_m.append(pm)
            entries.append(
                {
                    "comparison": f"{a_name} vs {b_name}",
                    "delta_pck020_pts": delta_pck,
                    "delta_polarity_pts": delta_pol,
                    "p_wilcoxon_raw": pw,
                    "p_mcnemar_raw": pm,
                }
            )
        adj_w = _holm_bonferroni(raw_p_w)
        adj_m = _holm_bonferroni(raw_p_m)
        for e, aw, am in zip(entries, adj_w, adj_m):
            e["p_wilcoxon_holm"] = aw
            e["p_mcnemar_holm"] = am
        stat_tests[bench_key] = entries

    master = {
        "iso_budget_train_instances": budget,
        "seeds": list(args.seeds),
        "epochs": int(args.epochs),
        "experiment_1_fidelity_ladder": ladder_results,
        "experiment_1b_zero_label_distill": distill_results,
        "experiment_2_few_shot_efficiency": fewshot_results,
        "experiment_3_morphnet_and_hybrid": morphnet_results,
        "experiment_4_temporal_polarity_lock": temporal_results,
        "experiment_5_sturman_oft_ethology": ethology_results,
        "statistical_tests": stat_tests,
    }
    out_json = BENCH_ROOT / "digital_twin_v4_benchmark_results.json"
    atomic_write_json(out_json, master)
    print(f"\n[DONE] Saved master benchmark JSON -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
