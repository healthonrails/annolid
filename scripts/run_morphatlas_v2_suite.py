#!/usr/bin/env python3
"""Reproducible multi-seed, multi-digital-twin, and 15+-lab real benchmark suite
for MorphAtlas v2 (ANTs SyN+ v2 with Discrete Diffeomorphic Barrier + MorphNet-v4
with Dual-Scale Trunk-Locked Zoom, Coat-Polarity Invariance & Physics-Grounded
Digital Twins).

Outputs per-stage caches under ``output/morphatlas_v2_suite/`` and writes the
single canonical results archive to ``paper/morphatlas/morphatlas_v2_eval_suite.json``.

Stages:
  1. ``stage1``: 3-seed pure-synthetic iso-budget Digital Twin hierarchy
     (Ellipsoid, Ellipsoid+PolInv+Zoom, MuJoCo+Blender 6-Assay, DT-v4 3DGS,
     Unified Multi-Twin, 11-Part Fine), de-confounded architecture ablations,
     Matched 8-Ch Canonical U-Net & Raw 4-Ch U-Net controls, and Few-Shot
     Replay vs No-Replay ablations (zero validation leakage).
  2. ``stage2``: Zero-inverse-crime 3D benchmarks: MuJoCo+Blender 6-Assay
     (216 inst, 5-part & 11-part fine, exact 3D-projected keypoints, view-tag
     ablation), Held-Out DT-v4 OOD Val (104 inst), Legacy 9-Scenario Three.js
     (200 inst, strictly causal single-frame i.i.d.), and Sim-v3 Val (96 inst).
  3. ``stage3``: External real-laboratory transfer across 15+ labs (0 real labels):
     Caltech MARS (400 mice / 200 frames + 32-frame visually audited implants),
     SuperAnimal TopViewMouse-5K (245 mice / 13 labs), and maDLC Tri-Mouse
     (328 coat-identical crowded mice / 8 videos), with frame/video-cluster CIs,
     Holm-Bonferroni tests, Dual-Scale Trunk Zoom, and Orientation-Aware Active QC.
  4. ``stage4``: Continuous video tracking & Bidirectional Polarity Lock on
     CalMS21 (3 videos / 359 instances), LOVO real downstream ethology on
     Sturman OFT (8 videos / 446 frames, HGB + LogReg), Zero-Shot Cross-Species
     transfer to 41-bone Long-Evans Rat v2 (72 instances), and pure-CPU
     ONNX latency / threading / memory profiling.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import resource
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")

import cv2
import numpy as np
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from annolid.postprocessing.body_part_to_pose import (  # noqa: E402
    BodyPartPoseConfig,
    extract_pose_from_part_masks,
)
from annolid.segmentation.ants_registration import (  # noqa: E402
    ANTsMouseAtlasRegistrar,
    ANTsRegistrationConfig,
    _build_square_mapping,
    _crop_mask_to_square_area_preserving,
    _crop_to_square,
    _fill_uncovered_work_probs,
    _square_to_crop,
)
from annolid.segmentation.body_part_benchmark import (  # noqa: E402
    _build_supervised_roi_unet,
    train_supervised_roi_unet_baseline,
)
from annolid.segmentation.body_part_benchmark_metrics import (  # noqa: E402
    BodyPartEvalSample,
    IN_DOMAIN_SCENARIOS,
    OOD_SCENARIOS,
    compute_binary_j_and_f,
    compute_failure_detection_auroc,
    compute_fixed_threshold_failure_auroc,
    compute_foreground_entropy_uncertainty,
    compute_orientation_aware_uncertainty,
    compute_risk_coverage_aurc,
    compute_selective_miou_curve,
    fuse_body_part_posteriors_bayesian,
    holm_bonferroni_adjust,
    load_dataset_v3_bodypart_crops,
    load_threejs_two_mice_eval_suite,
    normalize_camera_view_hint,
    paired_wilcoxon_p,
    semantic5_to_coarse3,
)
from annolid.segmentation.body_parts_geometry import _prepare_instance_crop  # noqa: E402
from annolid.segmentation.body_parts_pose import estimate_body_frame_pose  # noqa: E402
from annolid.segmentation.mouse_3d_atlas import (  # noqa: E402
    ATLAS_GRANULARITY_SPECS,
    Mouse3DAtlas,
)
from annolid.segmentation.mouse_part_network import (  # noqa: E402
    MorphNetTrainConfig,
    MousePartMorphNetConfig,
    MousePartMorphNetPredictor,
    _rotate_square_array,
    build_morph_input_tensor,
    count_model_parameters,
    export_morph_net_onnx,
    load_morph_net_checkpoint,
    load_morph_net_onnx_metadata,
    load_morph_net_onnx_session,
    resolve_morph_device,
    verify_morph_net_onnx_parity,
)
from annolid.segmentation.mouse_part_network_training import (  # noqa: E402
    _augment_photometric_domain,
    _estimate_gt_anterior_yaw_deg,
    _maybe_strip_tail_for_trunk_zoom,
    _prepare_training_sample,
    fine_tune_mouse_part_morph_net,
    train_mouse_part_morph_net,
)
from annolid.simulation.mouse_mujoco_atlas import (  # noqa: E402
    MuJoCoSkinnedMouseRenderer,
    RatV2SkinnedRenderer,
    RenderedDigitalTwinCrop,
)
from annolid.utils.atomic_io import atomic_write_json  # noqa: E402
from annolid.utils.safe_torch_load import safe_torch_load  # noqa: E402

OUT_ROOT = REPO_ROOT / "output" / "morphatlas_v2_suite"
CKPT_DIR = OUT_ROOT / "checkpoints"
PAPER_JSON = REPO_ROOT / "paper" / "morphatlas" / "morphatlas_v2_eval_suite.json"
CACHE_ROOT = REPO_ROOT / "output" / "digital_twin_v4_benchmark" / "caches"
MARS_ROOT = REPO_ROOT / "output" / "caltech_mars_top" / "mars_eval_400"
MARS_32F_AUDIT = (
    REPO_ROOT
    / "output"
    / "beyond_point_clicking_bench"
    / "mars_32f_visual_audit_gt.json"
)
THREEJS_DIR = REPO_ROOT / "output" / "two_mice_body_part_eval"
SIM_V3_DIR = REPO_ROOT / "output" / "sim2real_mouse083_pose" / "dataset_v3_bodyparts"

SEEDS: Tuple[int, ...] = (42, 137, 2026)
SEM_NAMES: Tuple[str, ...] = ("head", "snout", "ear", "torso", "tail")
FINE_NAMES: Tuple[str, ...] = ATLAS_GRANULARITY_SPECS["fine"][1:]
KP7_NAMES: Tuple[str, ...] = (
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


# ---------------------------------------------------------------------------
# Cluster-level Statistical & Summary Utilities
# ---------------------------------------------------------------------------


def cluster_bootstrap_ci(
    values: Sequence[float],
    cluster_ids: Sequence[Any],
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Non-parametric cluster-level bootstrap 95% CI (resampling whole frames/videos/labs)."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.size == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n_items": 0, "n_clusters": 0}
    c_map: Dict[Any, List[float]] = {}
    for v, cid in zip(vals.tolist(), cluster_ids):
        c_map.setdefault(cid, []).append(float(v))
    c_arrays = [np.asarray(vs, dtype=np.float64) for vs in c_map.values()]
    n_c = len(c_arrays)
    pt = float(np.mean(vals))
    if n_c < 2:
        return {
            "mean": pt,
            "ci_lo": pt,
            "ci_hi": pt,
            "n_items": int(vals.size),
            "n_clusters": n_c,
        }
    rng = np.random.default_rng(int(seed))
    boot = np.empty(n_boot, dtype=np.float64)
    c_sums = np.array([float(a.sum()) for a in c_arrays], dtype=np.float64)
    c_cnts = np.array([float(a.size) for a in c_arrays], dtype=np.float64)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    boot = np.sum(c_sums[idx], axis=1) / np.maximum(1.0, np.sum(c_cnts[idx], axis=1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "mean": round(pt, 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "n_items": int(vals.size),
        "n_clusters": int(n_c),
    }


def paired_cluster_wilcoxon(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    cluster_ids: Sequence[Any],
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Paired cluster-level Wilcoxon (Pratt zero-handling) + aligned cluster bootstrap CI/p."""
    ca: Dict[Any, List[float]] = {}
    cb: Dict[Any, List[float]] = {}
    for a, b, cid in zip(vals_a, vals_b, cluster_ids):
        ca.setdefault(cid, []).append(float(a))
        cb.setdefault(cid, []).append(float(b))
    common = sorted(set(ca) & set(cb))
    ma = np.array([float(np.mean(ca[c])) for c in common], dtype=np.float64)
    mb = np.array([float(np.mean(cb[c])) for c in common], dtype=np.float64)
    c_diffs = ma - mb
    diffs = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    ci = cluster_bootstrap_ci(diffs, cluster_ids, n_boot=n_boot, seed=seed)

    # Aligned macro (equal-cluster-weighted) bootstrap CI + two-sided bootstrap p on c_diffs
    n_c = int(c_diffs.size)
    macro_pt = float(np.mean(c_diffs)) if n_c > 0 else 0.0
    if n_c >= 2:
        rng = np.random.default_rng(int(seed) + 77)
        b_idx = rng.integers(0, n_c, size=(n_boot, n_c))
        b_macro = np.mean(c_diffs[b_idx], axis=1)
        m_lo, m_hi = np.percentile(b_macro, [2.5, 97.5])
        # Centered cluster-level bootstrap p-value (two-sided, same estimand as CI)
        c_sums = np.array(
            [float(np.sum(np.asarray(ca[c]) - np.asarray(cb[c]))) for c in common]
        )
        c_cnts = np.array([float(len(ca[c])) for c in common])
        b_inst = np.sum(c_sums[b_idx], axis=1) / np.maximum(
            1.0, np.sum(c_cnts[b_idx], axis=1)
        )
        b_centered = b_inst - float(ci["mean"])
        p_boot = float(
            1 + np.sum(np.abs(b_centered) >= abs(float(ci["mean"])))
        ) / float(n_boot + 1)
    else:
        m_lo, m_hi, p_boot = macro_pt, macro_pt, 1.0

    n_nz = int(np.sum(np.abs(c_diffs) > 1e-12))
    if n_c < 2 or n_nz == 0:
        p_val = 1.0
    else:
        try:
            p_val = float(wilcoxon(c_diffs, zero_method="pratt").pvalue)
        except Exception:
            try:
                p_val = float(wilcoxon(c_diffs, zero_method="wilcox").pvalue)
            except Exception:
                p_val = 1.0
    return {
        "delta": ci["mean"],
        "ci_lo": ci["ci_lo"],
        "ci_hi": ci["ci_hi"],
        "macro_delta": round(macro_pt, 6),
        "macro_ci_lo": round(float(m_lo), 6),
        "macro_ci_hi": round(float(m_hi), 6),
        "p_unadj": p_val,
        "p_boot": round(float(p_boot), 6),
        "n_clusters": n_c,
        "n_nonzero_clusters": n_nz,
        "cluster_wins_a": int(np.sum(c_diffs > 1e-9)),
        "cluster_losses_a": int(np.sum(c_diffs < -1e-9)),
        "cluster_ties": int(np.sum(np.abs(c_diffs) <= 1e-9)),
    }


def paired_cluster_polarity_test(
    pol_a: Sequence[float],
    pol_b: Sequence[float],
    cluster_ids: Sequence[Any],
) -> Dict[str, Any]:
    """Cluster-level paired Wilcoxon (Pratt) on per-cluster polarity rates."""
    ca: Dict[Any, List[float]] = {}
    cb: Dict[Any, List[float]] = {}
    for a, b, cid in zip(pol_a, pol_b, cluster_ids):
        ca.setdefault(cid, []).append(float(a))
        cb.setdefault(cid, []).append(float(b))
    common = sorted(set(ca) & set(cb))
    if len(common) < 2:
        return {"pol_delta": 0.0, "p_pol_unadj": 1.0, "n_pol_clusters": len(common)}
    ma = np.array([float(np.mean(ca[c])) for c in common], dtype=np.float64)
    mb = np.array([float(np.mean(cb[c])) for c in common], dtype=np.float64)
    c_diffs = ma - mb
    delta = float(np.mean(pol_a) - np.mean(pol_b)) if pol_a else 0.0
    if np.all(np.abs(c_diffs) < 1e-12):
        p_val = 1.0
    else:
        try:
            p_val = float(wilcoxon(c_diffs, zero_method="pratt").pvalue)
        except Exception:
            p_val = 1.0
    return {
        "pol_delta": round(delta, 6),
        "p_pol_unadj": p_val,
        "n_pol_clusters": int(len(common)),
    }


def average_raw_across_seeds(
    seed_raw_lists: Sequence[Sequence[Dict[str, Any]]],
    score_key: str,
) -> List[Dict[str, Any]]:
    """Average per-instance score & polarity across 3 training seeds for unbiased cluster tests."""
    n_seeds = len(seed_raw_lists)
    assert n_seeds >= 1
    n_items = len(seed_raw_lists[0])
    merged: List[Dict[str, Any]] = []
    for i in range(n_items):
        base = dict(seed_raw_lists[0][i])
        base[score_key] = float(
            np.mean([float(sr[i][score_key]) for sr in seed_raw_lists])
        )
        base["seed_scores"] = [float(sr[i][score_key]) for sr in seed_raw_lists]
        pol_vals = [
            1.0 if sr[i]["pol_ok"] else 0.0
            for sr in seed_raw_lists
            if sr[i].get("pol_checked")
        ]
        base["pol_checked"] = len(pol_vals) == n_seeds
        base["pol_rate"] = float(np.mean(pol_vals)) if pol_vals else 0.0
        base["pol_ok"] = bool(base["pol_rate"] >= 0.5)
        merged.append(base)
    return merged


def mean_sd_ddof1(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "sd": 0.0}
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return {"mean": round(float(np.mean(arr)), 6), "sd": round(sd, 6)}


# ---------------------------------------------------------------------------
# Matched 8-Channel Canonical Supervised ROI U-Net (Fair Causal Control)
# ---------------------------------------------------------------------------


class Matched8ChCanonicalUNetPredictor:
    """Fair matched-input canonical U-Net baseline (8-ch [M,SDF,EDT,gx,gy,Z-RGB],
    PCA alignment, boundary+Dice+Tversky loss, NO SVF atlas warp, NO COV head)."""

    def __init__(
        self,
        model: Any,
        *,
        input_size: int = 64,
        device: str = "cpu",
        num_classes: int = 6,
        use_orientation_cues: bool = False,
    ) -> None:
        self.model = model.to(device).eval()
        self.input_size = int(input_size)
        self.device = str(device)
        self.num_classes = int(num_classes)
        self.use_orientation_cues = bool(use_orientation_cues)
        self.num_parameters = count_model_parameters(self.model)

    def reset_temporal_state(self) -> None:
        pass

    def predict_probs_on_crop(
        self,
        rgb_crop: np.ndarray,
        mask_crop: np.ndarray,
        *,
        crop_size: int = 224,
        camera_view: str = "top",
    ) -> Tuple[Any, np.ndarray, float, float]:
        """Return ``(crop_obj, work_probs[K, wh, ww], fold=0.0, polarity_margin)``."""
        crop = _prepare_instance_crop(
            rgb_crop, mask_crop, crop_size=crop_size, padding_ratio=0.12
        )
        if crop is None:
            return None, np.zeros((5, 1, 1), dtype=np.float32), 0.0, 0.0
        S = self.input_size
        work_mask = np.asarray(crop.work_mask, dtype=bool)
        mapping = _build_square_mapping(work_mask, square_size=S, pad_ratio=0.24)
        sq_m = _crop_mask_to_square_area_preserving(work_mask, mapping, threshold=0.15)
        sq_rgb = _crop_to_square(
            crop.work_rgb, mapping, interpolation=cv2.INTER_LINEAR, border_value=0
        ).astype(np.uint8)
        pose_f = estimate_body_frame_pose(sq_m)
        ax_x, ax_y = pose_f.axial_vec
        rot_deg = math.degrees(math.atan2(ax_y, ax_x))

        def _fwd(ang: float) -> Tuple[np.ndarray, float]:
            m_r = (
                _rotate_square_array(
                    sq_m.astype(np.float32), ang, interpolation=cv2.INTER_LINEAR
                )
                > 0.35
                if abs(ang) > 1e-3
                else sq_m
            )
            rgb_r = (
                _rotate_square_array(
                    sq_rgb, ang, interpolation=cv2.INTER_LINEAR, border_value=(0, 0, 0)
                )
                if abs(ang) > 1e-3
                else sq_rgb
            )
            x_np = build_morph_input_tensor(m_r, square_rgb=rgb_r, use_rgb=True)
            with torch.inference_mode():
                logits = self.model(torch.from_numpy(x_np[None]).to(self.device))
                probs = F.softmax(logits, dim=1)[0].cpu().numpy()
            fg_p = probs[1:]
            peak = float(np.max(fg_p, axis=0)[m_r].mean()) if np.any(m_r) else 0.0
            return fg_p, peak

        if self.use_orientation_cues:
            from annolid.segmentation.ants_registration import (
                _estimate_tail_and_polarity_cues,
            )

            cues = _estimate_tail_and_polarity_cues(sq_m, pose_f, square_rgb=sq_rgb)
            tail_vec = cues.get("tail_to_core_vec")
            taper_vec = cues.get("taper_vec")
            rgb_vec = cues.get("rgb_anterior_vec")
            is_deg = bool(
                cues.get("is_foreshortened_or_huddled")
                or float(pose_f.aspect_ratio) < 1.38
            )
            is_obl = str(camera_view or "top").strip().lower() in {"oblique", "side"}
            cand_angs = [rot_deg, rot_deg + 180.0]
            if is_deg:
                cand_angs.extend([rot_deg + 90.0, rot_deg - 90.0])
            cands = []
            for ang in cand_angs:
                p_c, pk_c = _fwd(ang)
                rad = math.radians(ang)
                hx, hy = math.cos(rad), math.sin(rad)
                sc = pk_c
                if tail_vec is not None:
                    sc += 0.35 * (hx * tail_vec[0] + hy * tail_vec[1])
                if is_obl and (abs(hy) > 0.45 or is_deg):
                    sc += 0.30 * (-hy)
                if tail_vec is None and taper_vec is not None:
                    sc += 0.10 * (hx * taper_vec[0] + hy * taper_vec[1])
                if tail_vec is None and rgb_vec is not None:
                    sc += 0.09 * (hx * rgb_vec[0] + hy * rgb_vec[1])
                cands.append((sc, ang, p_c))
            best_i = 0
            best_sc = cands[0][0]
            for ci_i in range(1, len(cands)):
                if cands[ci_i][0] > best_sc + 0.015:
                    best_sc = cands[ci_i][0]
                    best_i = ci_i
            sec_sc = max(
                (cands[j][0] for j in range(len(cands)) if j != best_i), default=best_sc
            )
            best_ang, best_p = cands[best_i][1], cands[best_i][2]
            pol_margin = float(max(0.0, best_sc - sec_sc))
        else:
            p0, sc0 = _fwd(rot_deg)
            p1, sc1 = _fwd(rot_deg + 180.0)
            if sc1 > sc0 + 0.015:
                best_ang, best_p = rot_deg + 180.0, p1
                pol_margin = float(sc1 - sc0)
            else:
                best_ang, best_p = rot_deg, p0
                pol_margin = float(max(0.0, sc0 - sc1))

        K = best_p.shape[0]
        if abs(best_ang) > 1e-3:
            sq_p = np.stack(
                [
                    _rotate_square_array(
                        best_p[k], -best_ang, interpolation=cv2.INTER_LINEAR
                    )
                    for k in range(K)
                ],
                axis=0,
            )
        else:
            sq_p = best_p
        wp = np.stack(
            [
                _square_to_crop(
                    sq_p[k], mapping, interpolation=cv2.INTER_LINEAR, border_value=0.0
                )
                for k in range(K)
            ],
            axis=0,
        )
        wp = _fill_uncovered_work_probs(wp, work_mask)
        return crop, wp, 0.0, pol_margin


def train_matched_8ch_canonical_unet(
    labeled_samples: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    channels: Tuple[int, int, int, int] = (24, 48, 72, 96),
    input_size: int = 64,
    epochs: int = 18,
    batch_size: int = 16,
    lr: float = 2.5e-3,
    polarity_invert_prob: float = 0.25,
    bg_washout_prob: float = 0.20,
    dual_scale_tailless_prob: float = 0.40,
    seed: int = 42,
    device: str = "cpu",
    save_path: Optional[Path] = None,
) -> Matched8ChCanonicalUNetPredictor:
    """Train matched-capacity 8-ch canonical U-Net with boundary+Dice+Tversky loss (0 val leakage)."""
    dev = resolve_morph_device(device)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    rng = np.random.default_rng(int(seed))

    cfg_dummy = MousePartMorphNetConfig.from_preset("balanced", camera_view="auto")
    copies = (
        1
        if len(labeled_samples) >= 400
        else max(2, min(16, int(math.ceil(64.0 / max(1, len(labeled_samples))))))
    )
    xs, ys, ms = [], [], []
    for rgb_r, msk_r, pmap_r in labeled_samples:
        mb = np.asarray(msk_r, dtype=bool)
        pu = np.where(mb, np.asarray(pmap_r, dtype=np.uint8), 0)
        for rep_i in range(copies):
            apply_aug = bool(rep_i > 0 or copies == 1)
            m_tr, p_tr = _maybe_strip_tail_for_trunk_zoom(
                mb,
                pu,
                SEM_NAMES,
                rng,
                prob=float(dual_scale_tailless_prob) if apply_aug else 0.0,
            )
            yaw_gt = _estimate_gt_anterior_yaw_deg(p_tr, SEM_NAMES)
            rgb_a = (
                _augment_photometric_domain(
                    rgb_r,
                    rng,
                    polarity_invert_prob=polarity_invert_prob,
                    bg_washout_prob=bg_washout_prob,
                )
                if apply_aug
                else rgb_r
            )
            xf, yf, mf = _prepare_training_sample(
                m_tr,
                p_tr,
                rgb_a,
                cfg_dummy,
                rng,
                is_train=True,
                rgb_dropout_prob=0.25,
                true_yaw_deg=yaw_gt,
            )
            xs.append(xf)
            ys.append(yf)
            ms.append(mf)

    X = torch.from_numpy(np.stack(xs, axis=0))
    Y = torch.from_numpy(np.stack(ys, axis=0)).long()
    M = torch.from_numpy(np.stack(ms, axis=0)).float().unsqueeze(1)

    model = _build_supervised_roi_unet(
        in_channels=8, num_classes=6, channels=channels
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)))
    w_cls = torch.tensor([0.35, 1.35, 2.80, 2.90, 1.00, 2.30], device=dev)

    n = int(X.shape[0])
    bs = max(2, min(int(batch_size), n))
    model.train()
    for _ep in range(int(epochs)):
        perm = torch.randperm(n)
        for start in range(0, n, bs):
            idx = perm[start : start + bs]
            xb = X[idx].to(dev)
            yb = Y[idx].to(dev)
            mb = M[idx].to(dev)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            ce_map = F.cross_entropy(logits, yb, weight=w_cls, reduction="none")
            yf_t = yb.unsqueeze(1).float()
            bnd = (
                (F.max_pool2d(yf_t, 3, 1, 1) != -F.max_pool2d(-yf_t, 3, 1, 1)).float()
                * mb
            ).squeeze(1)
            loss_ce = (ce_map * (1.0 + 0.65 * bnd)).mean()
            probs = F.softmax(logits, dim=1)
            oh = F.one_hot(yb.clamp(0, 5), num_classes=6).permute(0, 3, 1, 2).float()
            fg_p = probs[:, 1:] * mb
            fg_t = oh[:, 1:] * mb
            tp = (fg_p * fg_t).sum(dim=(0, 2, 3))
            fp = (fg_p * (1.0 - fg_t)).sum(dim=(0, 2, 3))
            fn = ((1.0 - fg_p) * fg_t).sum(dim=(0, 2, 3))
            dice = ((2.0 * tp + 1.0) / (2.0 * tp + fp + fn + 1.0)).mean()
            tversky = ((tp + 1.0) / (tp + 0.35 * fp + 0.65 * fn + 1.0)).mean()
            loss = loss_ce + (1.0 - dice) + 0.55 * (1.0 - tversky)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            opt.step()
        sched.step()

    model.eval()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": {
                    k: v.detach().cpu() for k, v in model.state_dict().items()
                },
                "channels": list(channels),
                "input_size": int(input_size),
                "param_count": count_model_parameters(model),
            },
            str(save_path),
        )
    return Matched8ChCanonicalUNetPredictor(model, input_size=input_size, device="cpu")


def load_matched_8ch_canonical_unet(
    path: Path, *, device: str = "cpu", use_orientation_cues: bool = False
) -> Matched8ChCanonicalUNetPredictor:
    payload = safe_torch_load(path, map_location="cpu")
    ch = tuple(int(c) for c in payload["channels"])
    model = _build_supervised_roi_unet(in_channels=8, num_classes=6, channels=ch)
    model.load_state_dict(payload["state_dict"], strict=True)
    return Matched8ChCanonicalUNetPredictor(
        model,
        input_size=int(payload.get("input_size", 64)),
        device=device,
        use_orientation_cues=use_orientation_cues,
    )


# ---------------------------------------------------------------------------
# Raw 4-Channel Supervised ROI U-Net Wrapper (Save/Load cleanly)
# ---------------------------------------------------------------------------


def train_or_load_raw4_unet(
    labeled_samples: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    save_path: Path,
    *,
    channels: Tuple[int, int, int, int],
    photometric_aug: bool,
    epochs: int = 18,
    seed: int = 42,
    device: str = "cpu",
) -> Any:
    from annolid.segmentation.body_part_benchmark import SupervisedROIUNetPredictor

    if save_path.is_file():
        payload = safe_torch_load(save_path, map_location="cpu")
        ch = tuple(int(c) for c in payload["channels"])
        m = _build_supervised_roi_unet(in_channels=4, num_classes=6, channels=ch)
        m.load_state_dict(payload["state_dict"], strict=True)
        return SupervisedROIUNetPredictor(m, input_size=64, device="cpu")

    # Convert (rgb, mask, sem) to BodyPartEvalSample for train_supervised_roi_unet_baseline
    eval_samples = [
        BodyPartEvalSample(
            scenario="sim_v3",
            frame_id=int(i),
            instance_id=f"m{i:04d}",
            camera_view="top",
            rgb=rgb,
            inst_mask=np.asarray(msk, dtype=bool),
            gt_semantic=np.asarray(sem, dtype=np.uint8),
        )
        for i, (rgb, msk, sem) in enumerate(labeled_samples)
    ]
    pred = train_supervised_roi_unet_baseline(
        eval_samples,
        channels=channels,
        input_size=64,
        epochs=epochs,
        batch_size=16,
        use_domain_aug=photometric_aug,
        device=device,
        seed=seed,
        select_best_on_val=False,
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {
                k: v.detach().cpu() for k, v in pred.model.state_dict().items()
            },
            "channels": list(channels),
            "param_count": count_model_parameters(pred.model),
        },
        str(save_path),
    )
    return SupervisedROIUNetPredictor(pred.model.cpu(), input_size=64, device="cpu")


# ---------------------------------------------------------------------------
# Dataset Loaders (MuJoCo+Blender, DT-v4, Three.js, MARS, TVM5K, TriMouse)
# ---------------------------------------------------------------------------


def get_or_build_mujoco_pool(
    cache_path: Path,
    *,
    frames_per_combo: int,
    seed: int,
    episodes_per_assay: int = 1,
    randomize_episodes: bool = False,
    morph_jitter: float = 0.0,
    include_tail_prob: float = 0.78,
    ir_prob: float = 0.18,
    wire_bar_prob: float = 0.08,
) -> List[RenderedDigitalTwinCrop]:
    if cache_path.is_file():
        raw = safe_torch_load(cache_path, map_location="cpu")
        return [RenderedDigitalTwinCrop(**item) for item in raw]
    print(
        f"  [MuJoCo+Blender] Generating pure-CPU physics dataset "
        f"(seed={seed}, episodes_per_assay={episodes_per_assay})...",
        flush=True,
    )
    ren = MuJoCoSkinnedMouseRenderer()
    crops = ren.generate_mujoco_physics_dataset(
        tasks=(
            "open_field",
            "novel_object",
            "foraging",
            "elevated_plus_maze",
            "t_maze",
            "social_dyad",
        ),
        strains=("agouti", "c57bl6", "balbc"),
        camera_views=("top", "oblique", "bottom"),
        frames_per_combo=frames_per_combo,
        episodes_per_assay=episodes_per_assay,
        randomize_episodes=randomize_episodes,
        morph_jitter=morph_jitter,
        image_size=(224, 224),
        include_tail_prob=include_tail_prob,
        ir_prob=ir_prob,
        wire_bar_prob=wire_bar_prob,
        seed=seed,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = [
        {
            "rgb": c.rgb,
            "binary_mask": c.binary_mask,
            "fine_part_map": c.fine_part_map,
            "semantic_part_map": c.semantic_part_map,
            "keypoints_2d": c.keypoints_2d,
            "keypoints_3d": c.keypoints_3d,
            "camera_view": c.camera_view,
            "strain": c.strain,
            "species": c.species,
            "scenario": c.scenario,
            "behavior_state": c.behavior_state,
            "metadata": c.metadata,
        }
        for c in crops
    ]
    torch.save(serialized, str(cache_path))
    return crops


def load_dtv4_labeled_crops(
    cache_name: str, max_n: Optional[int] = None
) -> List[Dict[str, Any]]:
    d = safe_torch_load(CACHE_ROOT / cache_name, map_location="cpu")
    samples = d["samples"]
    if max_n is not None and len(samples) > max_n:
        idx = np.linspace(0, len(samples) - 1, int(max_n)).astype(int)
        samples = [samples[i] for i in idx]
    return samples


def load_mars_eval_400_samples() -> List[Dict[str, Any]]:
    manifest = json.loads((MARS_ROOT / "manifest.json").read_text(encoding="utf-8"))
    visual_audit = (
        json.loads(MARS_32F_AUDIT.read_text(encoding="utf-8"))
        if MARS_32F_AUDIT.is_file()
        else {}
    )
    samples: List[Dict[str, Any]] = []
    img_cache: Dict[str, np.ndarray] = {}
    msk_cache: Dict[str, Dict[str, np.ndarray]] = {}
    for inst in manifest["instances"]:
        fname = str(inst["filename"])
        stem = Path(fname).stem
        if fname not in img_cache:
            bgr = cv2.imread(str(MARS_ROOT / "images" / fname), cv2.IMREAD_COLOR)
            img_cache[fname] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if stem not in msk_cache:
            z = np.load(MARS_ROOT / "masks" / f"{stem}.npz")
            msk_cache[stem] = {k: (z[k] > 0) for k in z.files}
        full_rgb = img_cache[fname]
        full_msk = msk_cache[stem][str(inst["mouse_key"])]
        ys, xs = np.nonzero(full_msk)
        if xs.size < 20:
            continue
        H, W = full_msk.shape
        x0 = max(0, int(xs.min()) - 18)
        y0 = max(0, int(ys.min()) - 18)
        x1 = min(W, int(xs.max()) + 19)
        y1 = min(H, int(ys.max()) + 19)
        gt_kps = {
            k: (float(v[0]), float(v[1])) for k, v in inst["gt_keypoints"].items()
        }
        audit_entry = visual_audit.get(fname, {})
        frame_imp = bool(
            int(audit_entry) == 1
            if isinstance(audit_entry, (int, float, bool))
            else audit_entry.get("has_head_implant", False)
            if isinstance(audit_entry, dict)
            else False
        )
        m_strain = str(inst["mouse_strain"])
        samples.append(
            {
                "rgb_crop": full_rgb[y0:y1, x0:x1].copy(),
                "mask_crop": full_msk[y0:y1, x0:x1].copy(),
                "crop_bbox": (x0, y0, x1, y1),
                "meta": {
                    "frame_id": fname,
                    "frame_index": int(inst["frame_index"]),
                    "instance_id": str(inst["instance_id"]),
                    "regime": str(inst["regime"]),
                    "mouse_strain": m_strain,
                    "body_len": float(inst["body_len_px"]),
                    "gt_kps": gt_kps,
                    "visual_implant_frame_positive": frame_imp,
                    "implanted_resident_verified": bool(
                        frame_imp and m_strain == "black_c57"
                    ),
                    "unimplanted_intruder_paired": bool(
                        frame_imp and m_strain == "white_balbc"
                    ),
                },
            }
        )
    return samples


# ---------------------------------------------------------------------------
# Unified Dense-Mask & Pose Evaluators
# ---------------------------------------------------------------------------


def _eval_dense_prediction(
    pred_probs_khw: np.ndarray,
    gt_map: np.ndarray,
    inst_mask: np.ndarray,
    *,
    num_fg_classes: int,
    gt_kps_2d: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """Compute pixel-exact mIoU, Coarse-3, DAVIS J&F, per-part IoUs, polarity, & pose."""
    fg = np.asarray(inst_mask, dtype=bool)
    pred_id = np.where(fg, np.argmax(pred_probs_khw, axis=0) + 1, 0).astype(np.uint8)
    gt_clean = np.where(fg, np.asarray(gt_map, dtype=np.uint8), 0).astype(np.uint8)
    leak_px = int(np.count_nonzero(pred_id[~fg]))

    ious: List[float] = []
    jfs: List[float] = []
    per_part: Dict[int, float] = {}
    for cid in range(1, num_fg_classes + 1):
        pm = pred_id == cid
        gm = gt_clean == cid
        inter = int(np.count_nonzero(pm & gm))
        union = int(np.count_nonzero(pm | gm))
        if union > 0:
            iou = float(inter) / float(union)
            ious.append(iou)
            per_part[cid] = iou
            j_v, f_v = compute_binary_j_and_f(pm, gm)
            jfs.append(0.5 * (j_v + f_v))

    miou = float(np.mean(ious)) if ious else 0.0
    jf = float(np.mean(jfs)) if jfs else 0.0

    # Coarse-3 (when num_fg_classes == 5)
    c3 = 0.0
    if num_fg_classes == 5:
        pc3 = semantic5_to_coarse3(pred_id)
        gc3 = semantic5_to_coarse3(gt_clean)
        c_ious = []
        for cid in (1, 2, 3):
            u = int(np.count_nonzero((pc3 == cid) | (gc3 == cid)))
            if u > 0:
                c_ious.append(
                    float(np.count_nonzero((pc3 == cid) & (gc3 == cid))) / float(u)
                )
        c3 = float(np.mean(c_ious)) if c_ious else 0.0

    # Polarity accuracy (anterior vs posterior centroid alignment)
    if num_fg_classes == 5:
        ant_ids, post_ids = (1, 2, 3), (4, 5)
    else:
        ant_ids, post_ids = (1, 2, 3, 4), (6, 11)
    ga = np.isin(gt_clean, ant_ids)
    gp = np.isin(gt_clean, post_ids)
    pa = np.isin(pred_id, ant_ids)
    pp = np.isin(pred_id, post_ids)
    pol_checked = False
    pol_ok = False
    if np.any(ga) and np.any(gp):
        gy_a, gx_a = np.nonzero(ga)
        gy_p, gx_p = np.nonzero(gp)
        gvx = float(gx_a.mean() - gx_p.mean())
        gvy = float(gy_a.mean() - gy_p.mean())
        if math.hypot(gvx, gvy) >= 2.0:
            pol_checked = True
            if np.any(pa) and np.any(pp):
                py_a, px_a = np.nonzero(pa)
                py_p, px_p = np.nonzero(pp)
                pvx = float(px_a.mean() - px_p.mean())
                pvy = float(py_a.mean() - py_p.mean())
                pol_ok = (gvx * pvx + gvy * pvy) > 0.0

    # Optional true 3D-projected 7-keypoint evaluation (when num_fg_classes == 5 & gt_kps_2d given)
    pck020 = None
    p50_norm = None
    if (
        num_fg_classes == 5
        and gt_kps_2d
        and "nose" in gt_kps_2d
        and "tail_base" in gt_kps_2d
    ):
        blen = math.hypot(
            gt_kps_2d["nose"][0] - gt_kps_2d["tail_base"][0],
            gt_kps_2d["nose"][1] - gt_kps_2d["tail_base"][1],
        )
        if blen >= 10.0:
            wp = pred_probs_khw.astype(np.float32)
            pm_dict = {
                "head": wp[0] + wp[1] + wp[2],
                "snout": wp[1],
                "ear": wp[2],
                "torso": wp[3],
                "tail": wp[4],
            }
            kps_p, _ = extract_pose_from_part_masks(
                pm_dict,
                instance_mask=fg.astype(np.float32),
                config=BodyPartPoseConfig(chirality="anatomical", min_part_area_px=2),
            )
            errs = []
            for kn in KP7_NAMES:
                if kn in gt_kps_2d and kn in kps_p and kps_p[kn] is not None:
                    gx, gy = gt_kps_2d[kn]
                    errs.append(
                        math.hypot(float(kps_p[kn].x) - gx, float(kps_p[kn].y) - gy)
                        / blen
                    )
            if errs:
                pck020 = float(np.mean([1.0 if e <= 0.20 else 0.0 for e in errs]))
                p50_norm = float(np.median(errs))

    return {
        "miou": miou,
        "coarse3": c3,
        "jf": jf,
        "per_part": per_part,
        "pol_checked": pol_checked,
        "pol_ok": pol_ok,
        "leak_px": leak_px,
        "pck020": pck020,
        "p50_norm": p50_norm,
    }


def _score_real_pose_instance(
    pred_probs_5hw: np.ndarray,
    fg_sub: np.ndarray,
    offset_xy: Tuple[float, float],
    gt_kps: Mapping[str, Tuple[float, float]],
    body_len: float,
    *,
    chirality: str = "anatomical",
) -> Dict[str, Any]:
    """Score 5-part continuous probabilities against human-annotated real 2D keypoints."""
    ox, oy = float(offset_xy[0]), float(offset_xy[1])
    blen = max(12.0, float(body_len))
    wp = pred_probs_5hw.astype(np.float32)
    pm_dict = {
        "head": wp[0] + wp[1] + wp[2],
        "snout": wp[1],
        "ear": wp[2],
        "torso": wp[3],
        "tail": wp[4],
    }
    kps_sub, _ = extract_pose_from_part_masks(
        pm_dict,
        instance_mask=fg_sub.astype(np.float32),
        config=BodyPartPoseConfig(chirality=chirality, min_part_area_px=2),
    )
    pred_d = {
        k: (ox + float(kps_sub[k].x), oy + float(kps_sub[k].y))
        for k in KP7_NAMES
        if k in kps_sub and kps_sub[k] is not None
    }
    errs_norm: List[float] = []
    errs_px: List[float] = []
    kp_err_norm: Dict[str, float] = {}
    for k, (gx, gy) in gt_kps.items():
        if not (math.isfinite(gx) and math.isfinite(gy)):
            continue
        if k in pred_d:
            d = math.hypot(pred_d[k][0] - gx, pred_d[k][1] - gy)
            errs_px.append(d)
            en = d / blen
            errs_norm.append(en)
            kp_err_norm[k] = en
        else:
            errs_px.append(blen)
            errs_norm.append(1.0)
            kp_err_norm[k] = 1.0
    pck020 = (
        float(np.mean([1.0 if e <= 0.20 else 0.0 for e in errs_norm]))
        if errs_norm
        else 0.0
    )
    pck010 = (
        float(np.mean([1.0 if e <= 0.10 else 0.0 for e in errs_norm]))
        if errs_norm
        else 0.0
    )
    p50_n = float(np.median(errs_norm)) if errs_norm else 1.0
    p50_px = float(np.median(errs_px)) if errs_px else blen

    # Anterior-posterior polarity accuracy
    pol_checked = False
    pol_ok = False
    if (
        "nose" in gt_kps
        and "tail_base" in gt_kps
        and "nose" in pred_d
        and "tail_base" in pred_d
    ):
        gvx = gt_kps["nose"][0] - gt_kps["tail_base"][0]
        gvy = gt_kps["nose"][1] - gt_kps["tail_base"][1]
        pvx = pred_d["nose"][0] - pred_d["tail_base"][0]
        pvy = pred_d["nose"][1] - pred_d["tail_base"][1]
        if math.hypot(gvx, gvy) >= 6.0 and math.hypot(pvx, pvy) >= 2.0:
            pol_checked = True
            pol_ok = (gvx * pvx + gvy * pvy) > 0.0

    # Left/right ear chirality accuracy
    chir_checked = False
    chir_ok = False
    if (
        pol_ok
        and "left_ear" in gt_kps
        and "right_ear" in gt_kps
        and "left_ear" in pred_d
        and "right_ear" in pred_d
    ):
        chir_checked = True
        d_same = math.hypot(
            pred_d["left_ear"][0] - gt_kps["left_ear"][0],
            pred_d["left_ear"][1] - gt_kps["left_ear"][1],
        ) + math.hypot(
            pred_d["right_ear"][0] - gt_kps["right_ear"][0],
            pred_d["right_ear"][1] - gt_kps["right_ear"][1],
        )
        d_swap = math.hypot(
            pred_d["left_ear"][0] - gt_kps["right_ear"][0],
            pred_d["left_ear"][1] - gt_kps["right_ear"][1],
        ) + math.hypot(
            pred_d["right_ear"][0] - gt_kps["left_ear"][0],
            pred_d["right_ear"][1] - gt_kps["left_ear"][1],
        )
        chir_ok = d_same <= d_swap

    return {
        "pck020": pck020,
        "pck010": pck010,
        "p50_norm": p50_n,
        "p50_px": p50_px,
        "pol_checked": pol_checked,
        "pol_ok": pol_ok,
        "chir_checked": chir_checked,
        "chir_ok": chir_ok,
        "pred_kps": pred_d,
        "kp_err_norm": kp_err_norm,
    }


def _resize_probs_to_bbox(
    work_probs: np.ndarray,
    crop_bbox: Tuple[int, int, int, int],
    full_mask: np.ndarray,
) -> np.ndarray:
    """Resize ``(K, wh, ww)`` probabilities back onto ``full_mask`` with 0 px leakage."""
    H, W = full_mask.shape
    cx0, cy0, cx1, cy1 = [int(v) for v in crop_bbox]
    ch, cw = max(1, cy1 - cy0), max(1, cx1 - cx0)
    K = work_probs.shape[0]
    out = np.zeros((K, H, W), dtype=np.float32)
    for k in range(K):
        sub = cv2.resize(work_probs[k], (cw, ch), interpolation=cv2.INTER_LINEAR)
        out[k, cy0:cy1, cx0:cx1] = sub
    out[:, ~full_mask] = 0.0
    denom = np.sum(out, axis=0, keepdims=True)
    out = np.where(denom > 1e-6, out / np.maximum(denom, 1e-6), 0.0).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Unified Predictor Dispatchers (ANTs SyN+ v2, MorphNet-v4, Hybrid, U-Nets)
# ---------------------------------------------------------------------------


def make_predictor_fn(
    kind: str,
    *,
    ckpt_path: Optional[Path] = None,
    camera_view_override: Optional[str] = None,
    dual_scale_trunk_zoom: bool = False,
    syn_barrier: bool = True,
    species: str = "mouse",
    granularity: str = "semantic",
    hybrid_pool: str = "moe",
    use_orientation_cues: bool = False,
    intra_op_num_threads: Optional[int] = None,
    compute_diagnostics: bool = True,
) -> Tuple[Callable[[np.ndarray, np.ndarray, str], Dict[str, Any]], Callable[[], None]]:
    """Create a uniform single-instance predictor returning probs, fold, uncertainties & runtime."""
    syn_reg: Optional[ANTsMouseAtlasRegistrar] = None
    nn_pred: Optional[Any] = None

    if kind in ("ants_syn", "hybrid"):
        syn_reg = ANTsMouseAtlasRegistrar(
            ANTsRegistrationConfig(
                camera_view="auto",
                granularity=granularity,
                work_size=96,
                pyramid_sizes=(48, 96),
                syn_iterations=(16, 10),
                enforce_diffeomorphic_barrier=syn_barrier,
                min_jacobian_det=0.05,
            ),
            atlas=Mouse3DAtlas(species=species),
        )
    if kind in ("morphnet", "hybrid"):
        assert ckpt_path is not None
        nn_pred = MousePartMorphNetPredictor.from_checkpoint(
            ckpt_path,
            device="cpu",
            dual_scale_trunk_zoom=dual_scale_trunk_zoom,
            intra_op_num_threads=intra_op_num_threads,
            compute_diagnostics=compute_diagnostics,
        )
    elif kind == "matched8_unet":
        assert ckpt_path is not None
        nn_pred = load_matched_8ch_canonical_unet(
            ckpt_path, device="cpu", use_orientation_cues=use_orientation_cues
        )
    elif kind == "raw4_unet":
        assert ckpt_path is not None
        from annolid.segmentation.body_part_benchmark import SupervisedROIUNetPredictor

        payload = safe_torch_load(ckpt_path, map_location="cpu")
        ch = tuple(int(c) for c in payload["channels"])
        m = _build_supervised_roi_unet(in_channels=4, num_classes=6, channels=ch)
        m.load_state_dict(payload["state_dict"], strict=True)
        nn_pred = SupervisedROIUNetPredictor(m, input_size=64, device="cpu")

    def _reset() -> None:
        if syn_reg is not None:
            syn_reg.reset_temporal_state()
        if nn_pred is not None and hasattr(nn_pred, "reset_temporal_state"):
            nn_pred.reset_temporal_state()

    def _predict(rgb: np.ndarray, mask: np.ndarray, view_hint: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        eff_view = normalize_camera_view_hint(
            camera_view_override if camera_view_override is not None else view_hint
        )
        m_bool = np.asarray(mask, dtype=bool)
        if kind == "ants_syn":
            assert syn_reg is not None
            syn_reg.config.camera_view = eff_view
            out = syn_reg.register_instance(rgb, m_bool, crop_size=224)
            assert out is not None
            crop, res = out
            full_p = _resize_probs_to_bbox(res.work_part_probs, crop.crop_bbox, m_bool)
            u_raw = compute_foreground_entropy_uncertainty(
                res.work_part_probs, crop.work_mask
            )
            u_ori = compute_orientation_aware_uncertainty(
                res.work_part_probs,
                crop.work_mask,
                polarity_margin=res.metrics.polarity_margin,
                sil_dice=res.metrics.dice_final,
            )
            return {
                "probs": full_p,
                "fold": float(res.metrics.folded_pixel_ratio),
                "u_raw": u_raw,
                "u_ori": u_ori,
                "pol_margin": float(res.metrics.polarity_margin),
                "sil_dice": float(res.metrics.dice_final),
                "ms": (time.perf_counter() - t0) * 1000.0,
            }

        if kind == "morphnet":
            assert nn_pred is not None
            out = nn_pred.predict_instance(
                rgb, m_bool, crop_size=224, camera_view=eff_view
            )
            assert out is not None
            crop, res = out
            full_p = _resize_probs_to_bbox(res.work_part_probs, crop.crop_bbox, m_bool)
            u_raw = compute_foreground_entropy_uncertainty(
                res.work_part_probs, crop.work_mask
            )
            is_no_svf = bool(nn_pred.cfg.head_mode == "direct_no_svf")
            u_ori = compute_orientation_aware_uncertainty(
                res.work_part_probs,
                crop.work_mask,
                polarity_margin=res.metrics.polarity_margin,
                sil_dice=None if is_no_svf else res.metrics.dice_final,
            )
            return {
                "probs": full_p,
                "fold": None if is_no_svf else float(res.metrics.folded_pixel_ratio),
                "min_jac_fg": None if is_no_svf else float(res.metrics.min_jacobian),
                "min_jac_grid": None if is_no_svf else float(np.min(res.jacobian_det)),
                "u_raw": u_raw,
                "u_ori": u_ori,
                "pol_margin": float(res.metrics.polarity_margin),
                "sil_dice": None if is_no_svf else float(res.metrics.dice_final),
                "ms": (time.perf_counter() - t0) * 1000.0,
            }

        if kind == "hybrid":
            assert syn_reg is not None and nn_pred is not None
            syn_reg.config.camera_view = eff_view
            crop = _prepare_instance_crop(
                rgb, m_bool, crop_size=224, padding_ratio=0.12
            )
            assert crop is not None
            syn_res = syn_reg.register_crop(crop)
            nn_res = nn_pred.predict_crop(crop, camera_view=eff_view)
            if hybrid_pool == "linear":
                fused = (
                    0.55 * nn_res.work_part_probs + 0.45 * syn_res.work_part_probs
                ).astype(np.float32)
                fused[:, ~crop.work_mask] = 0.0
                den = np.sum(fused, axis=0, keepdims=True)
                fused = np.where(den > 1e-6, fused / np.maximum(den, 1e-6), 0.0).astype(
                    np.float32
                )
                u_raw = compute_foreground_entropy_uncertainty(fused, crop.work_mask)
            elif hybrid_pool == "log_opinion":
                # Matched beta=0.45 (identical entropy-confidence gates to Bayesian MoE!)
                fused, u_raw = fuse_body_part_posteriors_bayesian(
                    nn_res.work_part_probs,
                    syn_res.work_part_probs,
                    crop.work_mask,
                    beta=0.45,
                    pool_mode="log_opinion",
                )
            else:
                fused, u_raw = fuse_body_part_posteriors_bayesian(
                    nn_res.work_part_probs,
                    syn_res.work_part_probs,
                    crop.work_mask,
                    beta=0.45,
                    pool_mode="moe",
                )
            full_p = _resize_probs_to_bbox(fused, crop.crop_bbox, m_bool)
            pol_m = 0.5 * (
                float(nn_res.metrics.polarity_margin)
                + float(syn_res.metrics.polarity_margin)
            )
            sil_d = 0.5 * (
                float(nn_res.metrics.dice_final) + float(syn_res.metrics.dice_final)
            )
            u_ori = compute_orientation_aware_uncertainty(
                fused, crop.work_mask, polarity_margin=pol_m, sil_dice=sil_d
            )
            fold = max(
                float(syn_res.metrics.folded_pixel_ratio),
                float(nn_res.metrics.folded_pixel_ratio),
            )
            return {
                "probs": full_p,
                "fold": fold,
                "u_raw": u_raw,
                "u_ori": u_ori,
                "pol_margin": pol_m,
                "sil_dice": sil_d,
                "ms": (time.perf_counter() - t0) * 1000.0,
            }

        if kind == "matched8_unet":
            assert nn_pred is not None
            crop, wp, fold, pol_m = nn_pred.predict_probs_on_crop(
                rgb, m_bool, crop_size=224, camera_view=eff_view
            )
            full_p = _resize_probs_to_bbox(wp, crop.crop_bbox, m_bool)
            u_raw = compute_foreground_entropy_uncertainty(wp, crop.work_mask)
            u_ori = compute_orientation_aware_uncertainty(
                wp, crop.work_mask, polarity_margin=pol_m
            )
            return {
                "probs": full_p,
                "fold": None,
                "u_raw": u_raw,
                "u_ori": u_ori,
                "pol_margin": pol_m,
                "sil_dice": None,
                "ms": (time.perf_counter() - t0) * 1000.0,
            }

        # raw4_unet (exact pad_ratio=0.22 matching train_supervised_roi_unet_baseline)
        assert nn_pred is not None
        crop = _prepare_instance_crop(rgb, m_bool, crop_size=224, padding_ratio=0.12)
        assert crop is not None
        S = int(nn_pred.input_size)
        mapping = _build_square_mapping(crop.work_mask, square_size=S, pad_ratio=0.22)
        sq_m = _crop_mask_to_square_area_preserving(
            crop.work_mask, mapping, threshold=0.15
        )
        sq_rgb = (
            _crop_to_square(
                crop.work_rgb, mapping, interpolation=cv2.INTER_LINEAR, border_value=0
            ).astype(np.float32)
            / 255.0
        )
        x = np.concatenate(
            [sq_rgb.transpose(2, 0, 1), sq_m.astype(np.float32)[None]], axis=0
        )
        with torch.inference_mode():
            probs_sq = (
                F.softmax(
                    nn_pred.model(torch.from_numpy(x[None]).to(nn_pred.device)), dim=1
                )[0]
                .cpu()
                .numpy()[1:]
            )
        wp = np.stack(
            [
                _square_to_crop(
                    probs_sq[k],
                    mapping,
                    interpolation=cv2.INTER_LINEAR,
                    border_value=0.0,
                )
                for k in range(5)
            ],
            axis=0,
        )
        wp = _fill_uncovered_work_probs(wp, crop.work_mask)
        full_p = _resize_probs_to_bbox(wp, crop.crop_bbox, m_bool)
        u_raw = compute_foreground_entropy_uncertainty(wp, crop.work_mask)
        return {
            "probs": full_p,
            "fold": None,
            "u_raw": u_raw,
            "u_ori": u_raw,
            "pol_margin": None,
            "sil_dice": None,
            "ms": (time.perf_counter() - t0) * 1000.0,
        }

    return _predict, _reset


# ---------------------------------------------------------------------------
# Stage 1: Train 3-Seed Digital-Twin Hierarchy, Ablations & Controls
# ---------------------------------------------------------------------------

_STAGE1_WORKER_CACHE: Dict[str, Any] = {}


def _init_single_thread_worker() -> None:
    """Keep each spawned worker single-threaded so 6 workers scale linearly."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass


def _get_stage1_pools() -> Dict[str, Any]:
    if _STAGE1_WORKER_CACHE:
        return _STAGE1_WORKER_CACHE
    mj_train_crops = get_or_build_mujoco_pool(
        OUT_ROOT / "mujoco_train_480.pt",
        frames_per_combo=9,
        seed=101,
        episodes_per_assay=6,
        randomize_episodes=True,
        morph_jitter=0.08,
        include_tail_prob=0.78,
        ir_prob=0.18,
        wire_bar_prob=0.08,
    )
    rng_sub = np.random.default_rng(101)
    if len(mj_train_crops) > 480:
        pick = rng_sub.choice(len(mj_train_crops), size=480, replace=False)
        mj_train_crops = [mj_train_crops[int(i)] for i in sorted(pick)]
    mj_sem_480 = [(c.rgb, c.binary_mask, c.semantic_part_map) for c in mj_train_crops]
    mj_fine_480 = [(c.rgb, c.binary_mask, c.fine_part_map) for c in mj_train_crops]

    dtv4_raw = load_dtv4_labeled_crops("cache_dt_v4_core.pt", max_n=480)
    dtv4_sem_480 = [
        (
            np.asarray(s["rgb_crop"], dtype=np.uint8),
            np.asarray(s["mask_crop"], dtype=bool),
            np.asarray(s["sem_crop"], dtype=np.uint8),
        )
        for s in dtv4_raw
    ]
    dtv4_fine_480 = []
    for s in dtv4_raw:
        rgb_c = np.asarray(s["rgb_crop"], dtype=np.uint8)
        msk_c = np.asarray(s["mask_crop"], dtype=bool)
        if "fine" in s and s["fine"] is not None:
            # Exact inverse affine coordinate remap from square s["roi"] -> non-square s["crop_bbox"]
            f64 = np.asarray(s["fine"], dtype=np.uint8)
            rx0, ry0, rx1, ry1 = [float(v) for v in s["roi"]]
            cx0, cy0, _cx1, _cy1 = [int(v) for v in s["crop_bbox"]]
            ch, cw = msk_c.shape
            xs = (
                (np.arange(cw, dtype=np.float32) + cx0 - rx0)
                * (f64.shape[1] - 1.0)
                / max(1e-6, rx1 - rx0)
            )
            ys = (
                (np.arange(ch, dtype=np.float32) + cy0 - ry0)
                * (f64.shape[0] - 1.0)
                / max(1e-6, ry1 - ry0)
            )
            gx, gy = np.meshgrid(xs, ys)
            f_up = cv2.remap(
                f64,
                gx,
                gy,
                interpolation=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            f_up = np.where(msk_c, f_up, 0).astype(np.uint8)
            # Voronoi-repair 64x64 boundary quantization edges (0% foreground wiped to class 0)
            valid = msk_c & (f_up > 0)
            miss = msk_c & (~valid)
            if np.any(miss) and np.any(valid):
                _d, lbl = cv2.distanceTransformWithLabels(
                    (~valid).astype(np.uint8),
                    cv2.DIST_L2,
                    3,
                    labelType=cv2.DIST_LABEL_PIXEL,
                )
                vy, vx = np.nonzero(valid)
                if vy.size > 0:
                    idx_v = np.clip(lbl[miss] - 1, 0, vy.size - 1)
                    f_up[miss] = f_up[vy[idx_v], vx[idx_v]]
            dtv4_fine_480.append((rgb_c, msk_c, f_up))

    sim_v3_tr = load_dataset_v3_bodypart_crops(
        SIM_V3_DIR, split="train", max_samples=240, seed=42
    )
    sim_v3_labeled = [(s.rgb, s.inst_mask, s.gt_semantic) for s in sim_v3_tr]
    _STAGE1_WORKER_CACHE.update(
        {
            "mj_sem_480": mj_sem_480,
            "mj_fine_480": mj_fine_480,
            "dtv4_sem_480": dtv4_sem_480,
            "dtv4_fine_480": dtv4_fine_480,
            "sim_v3_labeled": sim_v3_labeled,
        }
    )
    return _STAGE1_WORKER_CACHE


def _run_stage1_job(job: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Execute one cached Stage 1 training job inside a worker process."""
    _init_single_thread_worker()
    pools = _get_stage1_pools()
    jtype = str(job["jtype"])
    key = str(job["key"])
    seed = int(job["seed"])
    train_dev = str(job["device"])

    if jtype == "morphnet":
        tag = str(job["tag"])
        ckpt = CKPT_DIR / f"{tag}_s{seed}.pt"
        onnx_p = CKPT_DIR / f"{tag}_s{seed}.onnx" if job.get("export_onnx") else None
        if ckpt.is_file() and (onnx_p is None or onnx_p.is_file()):
            return key, {
                "ckpt": str(ckpt),
                "onnx": str(onnx_p) if onnx_p else None,
                "cached": True,
            }
        pool_mode = str(job["pool_mode"])
        extra: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if pool_mode == "none":
            extra = []
        elif pool_mode == "mujoco_sem":
            extra = pools["mj_sem_480"]
        elif pool_mode == "dtv4_sem":
            extra = pools["dtv4_sem_480"]
        elif pool_mode == "mujoco_dtv4_sem":
            rng_m = np.random.default_rng(seed + 709)
            mj_240 = [
                pools["mj_sem_480"][int(i)]
                for i in rng_m.choice(len(pools["mj_sem_480"]), size=240, replace=False)
            ]
            dt_240 = [
                pools["dtv4_sem_480"][int(i)]
                for i in rng_m.choice(
                    len(pools["dtv4_sem_480"]), size=240, replace=False
                )
            ]
            extra = mj_240 + dt_240
        elif pool_mode == "unified_sem":
            rng_m = np.random.default_rng(seed + 505)
            mj_160 = [
                pools["mj_sem_480"][int(i)]
                for i in rng_m.choice(len(pools["mj_sem_480"]), size=160, replace=False)
            ]
            dt_160 = [
                pools["dtv4_sem_480"][int(i)]
                for i in rng_m.choice(
                    len(pools["dtv4_sem_480"]), size=160, replace=False
                )
            ]
            extra = mj_160 + dt_160
        elif pool_mode == "unified_fine":
            rng_m = np.random.default_rng(seed + 505)
            mj_f160 = [
                pools["mj_fine_480"][int(i)]
                for i in rng_m.choice(
                    len(pools["mj_fine_480"]), size=160, replace=False
                )
            ]
            dt_f160 = [
                pools["dtv4_fine_480"][int(i)]
                for i in rng_m.choice(
                    len(pools["dtv4_fine_480"]),
                    size=min(160, len(pools["dtv4_fine_480"])),
                    replace=False,
                )
            ]
            extra = mj_f160 + dt_f160
        mcfg = MousePartMorphNetConfig.from_preset(
            "balanced",
            granularity=str(job.get("granularity", "semantic")),
            camera_view="auto",
        )
        mcfg.head_mode = str(job.get("head_mode", "dual_gated"))
        mcfg.smooth_svf = bool(job.get("smooth_svf", True))
        mcfg.use_polarity_head = bool(job.get("use_polarity_head", True))
        tcfg = MorphNetTrainConfig(
            model_config=mcfg,
            num_train_samples=int(job["num_ellipsoid"]),
            num_val_samples=48,
            epochs=int(job.get("epochs", 18)),
            batch_size=16,
            learning_rate=2.5e-3,
            rgb_dropout_prob=0.25,
            smoothness_loss_weight=0.08,
            jacobian_loss_weight=float(job.get("jacobian_w", 1.5)),
            polarity_loss_weight=float(job.get("polarity_w", 0.18)),
            seed=seed,
            device=train_dev,
            include_tail_prob=0.72,
            polarity_invert_prob=float(job.get("pol_inv", 0.25)),
            bg_washout_prob=float(job.get("wash_p", 0.20)),
            dual_scale_tailless_prob=float(job.get("tailless_p", 0.40)),
            select_best_on_val=False,
            extra_labeled_samples=extra,
            save_path=ckpt,
            export_onnx_path=onnx_p,
        )
        rep = train_mouse_part_morph_net(tcfg)
        return key, {
            "ckpt": str(ckpt),
            "onnx": rep.onnx_path,
            "param_count": int(rep.param_count),
            "ckpt_kb": float(rep.checkpoint_size_kb),
            "onnx_max_abs_diff": rep.onnx_max_abs_diff,
            "elapsed_sec": float(rep.elapsed_sec),
        }

    if jtype == "matched8":
        m8_p = Path(
            job.get("ckpt", str(CKPT_DIR / f"sup_matched8_canon_262k_n200_s{seed}.pt"))
        )
        if not m8_p.is_file():
            src_mode = str(job.get("source", "sim_v3_n200"))
            if src_mode == "unified_n480":
                # Exact iso-data N=480 Unified Multi-Twin pool matching v4_unified 1-to-1:
                # draw identical mj_160 & dt_160 indices from default_rng(seed + 505) FIRST,
                # and sample ell_160 via atlas.sample_random_training_example (exact same
                # coat palettes, arena backgrounds, and views as train_mouse_part_morph_net).
                rng_m = np.random.default_rng(seed + 505)
                mj_160 = [
                    pools["mj_sem_480"][int(i)]
                    for i in rng_m.choice(
                        len(pools["mj_sem_480"]), size=160, replace=False
                    )
                ]
                dt_160 = [
                    pools["dtv4_sem_480"][int(i)]
                    for i in rng_m.choice(
                        len(pools["dtv4_sem_480"]), size=160, replace=False
                    )
                ]
                rng_ell = np.random.default_rng(seed)
                atlas_u = Mouse3DAtlas()
                ell_160 = []
                for _ in range(160):
                    rendered_u, syn_rgb_u = atlas_u.sample_random_training_example(
                        rng_ell,
                        image_size=(64, 64),
                        granularity="semantic",
                        camera_view="auto",
                        include_tail_prob=0.72,
                    )
                    ell_160.append(
                        (syn_rgb_u, rendered_u.binary_mask, rendered_u.part_map)
                    )
                samples_m8 = ell_160 + mj_160 + dt_160
            else:
                samples_m8 = pools["sim_v3_labeled"][:200]
            train_matched_8ch_canonical_unet(
                samples_m8,
                channels=(24, 48, 72, 96),
                epochs=int(job.get("epochs", 16)),
                seed=seed,
                device=train_dev,
                save_path=m8_p,
            )
        return key, {"ckpt": str(m8_p)}

    if jtype == "raw4":
        p = Path(job["ckpt"])
        train_or_load_raw4_unet(
            pools["sim_v3_labeled"][:200],
            p,
            channels=tuple(int(c) for c in job["channels"]),
            photometric_aug=bool(job["photometric_aug"]),
            epochs=16,
            seed=seed,
            device=train_dev,
        )
        return key, {"ckpt": str(p)}

    if jtype == "finetune":
        ft_p = Path(job["ckpt"])
        base_uni = CKPT_DIR / f"v4_unified_s{seed}.pt"
        n_lbl = int(job["n_lbl"])
        replay = int(job["atlas_replay_samples"])
        anchor = float(job["anchor_weight"])
        expected_sha = hashlib.sha256(base_uni.read_bytes()).hexdigest()[:16]
        need_ft = not ft_p.is_file()
        if not need_ft:
            try:
                _p_chk = safe_torch_load(ft_p, map_location="cpu")
                saved_sha = (_p_chk.get("metadata") or {}).get("base_checkpoint_sha256")
                need_ft = saved_sha != expected_sha
            except Exception:
                need_ft = True
        if need_ft:
            fine_tune_mouse_part_morph_net(
                pools["sim_v3_labeled"][:n_lbl],
                base_checkpoint=base_uni,
                epochs=14,
                batch_size=16,
                learning_rate=1.5e-3,
                photometric_aug=True,
                polarity_invert_prob=0.25,
                bg_washout_prob=0.20,
                dual_scale_tailless_prob=0.35,
                select_best_on_val=False,
                atlas_replay_samples=replay,
                anchor_weight=anchor,
                device=train_dev,
                seed=seed,
                save_path=ft_p,
            )
        return key, {"ckpt": str(ft_p)}

    raise ValueError(f"Unknown Stage 1 job type: {jtype}")


def run_stage1(device: str, workers: int = 6) -> Dict[str, Any]:
    stage_json = OUT_ROOT / "stage1_models.json"
    if stage_json.is_file():
        print("[Stage 1] Using cached stage1_models.json", flush=True)
        return json.loads(stage_json.read_text(encoding="utf-8"))

    print(
        f"=== STAGE 1: 3-Seed Digital-Twin Hierarchy, Ablations & Controls (workers={workers}) ===",
        flush=True,
    )
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    train_dev = resolve_morph_device(device)

    # Pre-build & cache shared MuJoCo training pool in main process BEFORE spawning workers
    pools = _get_stage1_pools()
    sim_v3_tr = load_dataset_v3_bodypart_crops(
        SIM_V3_DIR, split="train", max_samples=240, seed=42
    )
    sim_v3_ep_counts: Dict[str, int] = {}
    for s in sim_v3_tr[:200]:
        k_ep = str(s.group_key or s.scenario)
        sim_v3_ep_counts[k_ep] = sim_v3_ep_counts.get(k_ep, 0) + 1

    records: Dict[str, Any] = {
        "device_train": train_dev,
        "seeds": list(SEEDS),
        "n_mujoco_train": len(pools["mj_sem_480"]),
        "n_dtv4_train": len(pools["dtv4_sem_480"]),
        "sim_v3_n200_episode_prefixes": sim_v3_ep_counts,
        "models": {},
    }

    wave_a: List[Dict[str, Any]] = []
    wave_b: List[Dict[str, Any]] = []

    for seed in SEEDS:
        wave_a.extend(
            [
                {
                    "jtype": "morphnet",
                    "key": f"v3_ellipsoid_s{seed}",
                    "tag": "v3_ellipsoid",
                    "seed": seed,
                    "device": train_dev,
                    "num_ellipsoid": 480,
                    "pool_mode": "none",
                    "pol_inv": 0.0,
                    "wash_p": 0.0,
                    "tailless_p": 0.0,
                },
                {
                    "jtype": "morphnet",
                    "key": f"v4_ellipsoid_inv_s{seed}",
                    "tag": "v4_ellipsoid_inv",
                    "seed": seed,
                    "device": train_dev,
                    "num_ellipsoid": 480,
                    "pool_mode": "none",
                },
                {
                    "jtype": "morphnet",
                    "key": f"v4_mujoco_blender_s{seed}",
                    "tag": "v4_mujoco_blender",
                    "seed": seed,
                    "device": train_dev,
                    "num_ellipsoid": 0,
                    "pool_mode": "mujoco_sem",
                },
                {
                    "jtype": "morphnet",
                    "key": f"v4_dtv4_s{seed}",
                    "tag": "v4_dtv4",
                    "seed": seed,
                    "device": train_dev,
                    "num_ellipsoid": 0,
                    "pool_mode": "dtv4_sem",
                },
                {
                    "jtype": "morphnet",
                    "key": f"v4_mujoco_dtv4_s{seed}",
                    "tag": "v4_mujoco_dtv4",
                    "seed": seed,
                    "device": train_dev,
                    "num_ellipsoid": 0,
                    "pool_mode": "mujoco_dtv4_sem",
                },
                {
                    "jtype": "morphnet",
                    "key": f"v4_unified_s{seed}",
                    "tag": "v4_unified",
                    "seed": seed,
                    "device": train_dev,
                    "num_ellipsoid": 160,
                    "pool_mode": "unified_sem",
                    "export_onnx": True,
                },
                {
                    "jtype": "morphnet",
                    "key": f"v4_fine11_s{seed}",
                    "tag": "v4_fine11",
                    "seed": seed,
                    "device": train_dev,
                    "num_ellipsoid": 160,
                    "pool_mode": "unified_fine",
                    "granularity": "fine",
                    "tailless_p": 0.35,
                },
                {
                    "jtype": "morphnet",
                    "key": f"v4_abl_svf_only_s{seed}",
                    "tag": "v4_abl_svf_only",
                    "seed": seed,
                    "device": train_dev,
                    "num_ellipsoid": 160,
                    "pool_mode": "unified_sem",
                    "head_mode": "svf_only",
                },
                {
                    "jtype": "morphnet",
                    "key": f"v4_abl_direct_only_s{seed}",
                    "tag": "v4_abl_direct_only",
                    "seed": seed,
                    "device": train_dev,
                    "num_ellipsoid": 160,
                    "pool_mode": "unified_sem",
                    "head_mode": "direct_only",
                },
                {
                    "jtype": "morphnet",
                    "key": f"v4_abl_direct_no_svf_s{seed}",
                    "tag": "v4_abl_direct_no_svf",
                    "seed": seed,
                    "device": train_dev,
                    "num_ellipsoid": 160,
                    "pool_mode": "unified_sem",
                    "head_mode": "direct_no_svf",
                    "export_onnx": (seed == 42),
                },
                {
                    "jtype": "morphnet",
                    "key": f"v4_abl_no_jac_s{seed}",
                    "tag": "v4_abl_no_jac",
                    "seed": seed,
                    "device": train_dev,
                    "num_ellipsoid": 160,
                    "pool_mode": "unified_sem",
                    "jacobian_w": 0.0,
                },
                {
                    "jtype": "morphnet",
                    "key": f"v4_abl_no_cov_s{seed}",
                    "tag": "v4_abl_no_cov",
                    "seed": seed,
                    "device": train_dev,
                    "num_ellipsoid": 160,
                    "pool_mode": "unified_sem",
                    "use_polarity_head": False,
                    "polarity_w": 0.0,
                },
                {
                    "jtype": "morphnet",
                    "key": f"v4_abl_no_diffeo_cov_s{seed}",
                    "tag": "v4_abl_no_diffeo_cov",
                    "seed": seed,
                    "device": train_dev,
                    "num_ellipsoid": 160,
                    "pool_mode": "unified_sem",
                    "smooth_svf": False,
                    "use_polarity_head": False,
                    "jacobian_w": 0.0,
                    "polarity_w": 0.0,
                },
                {
                    "jtype": "matched8",
                    "key": f"sup_matched8_n200_s{seed}",
                    "seed": seed,
                    "device": train_dev,
                    "source": "sim_v3_n200",
                    "ckpt": str(CKPT_DIR / f"sup_matched8_canon_262k_n200_s{seed}.pt"),
                },
                {
                    "jtype": "matched8",
                    "key": f"sup_matched8_unified_n480_s{seed}",
                    "seed": seed,
                    "device": train_dev,
                    "source": "unified_n480",
                    "epochs": 18,
                    "ckpt": str(CKPT_DIR / f"sup_matched8_unified_n480_s{seed}.pt"),
                },
                {
                    "jtype": "raw4",
                    "key": f"sup_raw4_262k_n200_s{seed}",
                    "seed": seed,
                    "device": train_dev,
                    "ckpt": str(CKPT_DIR / f"sup_raw4_262k_n200_s{seed}.pt"),
                    "channels": (16, 32, 48, 64),
                    "photometric_aug": False,
                },
                {
                    "jtype": "raw4",
                    "key": f"sup_raw4_149m_aug_n200_s{seed}",
                    "seed": seed,
                    "device": train_dev,
                    "ckpt": str(CKPT_DIR / f"sup_raw4_149m_aug_n200_s{seed}.pt"),
                    "channels": (24, 48, 96, 160),
                    "photometric_aug": True,
                },
            ]
        )
        for n_lbl in (5, 10, 25, 50, 200):
            wave_b.append(
                {
                    "jtype": "finetune",
                    "key": f"v4_ft_replay_n{n_lbl}_s{seed}",
                    "seed": seed,
                    "device": train_dev,
                    "ckpt": str(CKPT_DIR / f"v4_ft_replay_n{n_lbl}_s{seed}.pt"),
                    "n_lbl": n_lbl,
                    "atlas_replay_samples": max(32, int(math.floor(0.40 * n_lbl))),
                    "anchor_weight": 1e-3,
                }
            )
        for n_lbl in (25, 200):
            wave_b.append(
                {
                    "jtype": "finetune",
                    "key": f"v4_ft_noreplay_n{n_lbl}_s{seed}",
                    "seed": seed,
                    "device": train_dev,
                    "ckpt": str(CKPT_DIR / f"v4_ft_noreplay_n{n_lbl}_s{seed}.pt"),
                    "n_lbl": n_lbl,
                    "atlas_replay_samples": 0,
                    "anchor_weight": 0.0,
                }
            )

    def _run_wave(name: str, jobs: List[Dict[str, Any]]) -> None:
        n_w = max(1, int(workers))
        t_w = time.perf_counter()
        if n_w == 1 or train_dev != "cpu":
            for idx, jb in enumerate(jobs, 1):
                k, res = _run_stage1_job(jb)
                records["models"][k] = res
                print(
                    f"  [{name} {idx}/{len(jobs)}] {k} done ({time.perf_counter() - t_w:.1f}s)",
                    flush=True,
                )
            return
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_w, mp_context=ctx) as ex:
            futs = {ex.submit(_run_stage1_job, jb): jb["key"] for jb in jobs}
            done_n = 0
            for fut in as_completed(futs):
                k, res = fut.result()
                done_n += 1
                records["models"][k] = res
                print(
                    f"  [{name} {done_n}/{len(jobs)}] {k} done ({time.perf_counter() - t_w:.1f}s)",
                    flush=True,
                )

    _run_wave("WaveA", wave_a)
    _run_wave("WaveB", wave_b)
    gc.collect()

    # Export stripped ONNX for all 3 seeds of v4_unified + v4_abl_direct_no_svf_s42 and audit exact param counts
    onnx_audits: Dict[str, Any] = {}
    for onnx_tag, onnx_seed in (
        ("v4_unified", 42),
        ("v4_unified", 137),
        ("v4_unified", 2026),
        ("v4_abl_direct_no_svf", 42),
    ):
        pt_p = CKPT_DIR / f"{onnx_tag}_s{onnx_seed}.pt"
        ox_p = CKPT_DIR / f"{onnx_tag}_s{onnx_seed}.onnx"
        m_obj, meta_obj = load_morph_net_checkpoint(pt_p, device="cpu")
        need_export = not ox_p.is_file()
        if not need_export:
            try:
                need_export = float(verify_morph_net_onnx_parity(m_obj, ox_p)) > 5e-3
            except Exception:
                need_export = True
        if need_export:
            export_morph_net_onnx(m_obj, ox_p, metadata=meta_obj, verify_parity=True)
        onnx_audits[f"{onnx_tag}_s{onnx_seed}"] = {
            "param_count": count_model_parameters(m_obj),
            "pt_fp16_kb": round(pt_p.stat().st_size / 1024.0, 2),
            "onnx_fp32_mb": round(ox_p.stat().st_size / (1024.0 * 1024.0), 3),
            "onnx_max_abs_diff": round(
                float(verify_morph_net_onnx_parity(m_obj, ox_p)), 8
            ),
        }
    records["v4_unified_s42_audit"] = onnx_audits["v4_unified_s42"]
    records["onnx_audits"] = onnx_audits

    # Exact parameter counts across every trained architecture (seed 42)
    param_counts: Dict[str, int] = {}
    for p_tag, p_kind, p_file in (
        ("v4_unified", "morphnet", "v4_unified_s42.pt"),
        ("v4_fine11", "morphnet", "v4_fine11_s42.pt"),
        ("v4_abl_no_cov", "morphnet", "v4_abl_no_cov_s42.pt"),
        ("v4_abl_direct_no_svf", "morphnet", "v4_abl_direct_no_svf_s42.pt"),
        ("sup_matched8_n200", "matched8", "sup_matched8_canon_262k_n200_s42.pt"),
        ("sup_matched8_unified_n480", "matched8", "sup_matched8_unified_n480_s42.pt"),
        ("sup_raw4_262k_n200", "raw4", "sup_raw4_262k_n200_s42.pt"),
        ("sup_raw4_149m_aug_n200", "raw4", "sup_raw4_149m_aug_n200_s42.pt"),
    ):
        cp_f = CKPT_DIR / p_file
        if cp_f.is_file():
            if p_kind == "morphnet":
                mm, _ = load_morph_net_checkpoint(cp_f, device="cpu")
                param_counts[p_tag] = count_model_parameters(mm)
            else:
                pl = safe_torch_load(cp_f, map_location="cpu")
                in_c = 8 if p_kind == "matched8" else 4
                mm = _build_supervised_roi_unet(
                    in_channels=in_c,
                    num_classes=6,
                    channels=tuple(int(c) for c in pl["channels"]),
                )
                param_counts[p_tag] = count_model_parameters(mm)
    records["param_counts"] = param_counts
    atomic_write_json(stage_json, records, indent=2)
    print(f"[Stage 1] Complete -> {stage_json}", flush=True)
    return records


# ---------------------------------------------------------------------------
# Stage 2: Zero-Inverse-Crime 3D Benchmarks (MuJoCo+Blender, DT-v4, Three.js)
# ---------------------------------------------------------------------------


def _eval_method_on_dense_items(
    items: Sequence[Dict[str, Any]],
    pred_fn: Callable[[np.ndarray, np.ndarray, str], Dict[str, Any]],
    reset_fn: Callable[[], None],
    *,
    num_fg_classes: int = 5,
    part_names: Sequence[str] = SEM_NAMES,
) -> Dict[str, Any]:
    mious, c3s, jfs, pols, folds, u_raws, u_oris, pcks, p50s, mss = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    min_j_fg_list, min_j_grid_list = [], []
    clusters = []
    per_part_acc: Dict[str, List[float]] = {nm: [] for nm in part_names}
    by_group: Dict[str, List[float]] = {}
    by_view: Dict[str, List[float]] = {}
    by_strain: Dict[str, List[float]] = {}
    max_leak = 0
    raw_items: List[Dict[str, Any]] = []

    for it in items:
        reset_fn()
        res = pred_fn(it["rgb"], it["mask"], str(it.get("camera_view", "top")))
        ev = _eval_dense_prediction(
            res["probs"],
            it["gt_map"],
            it["mask"],
            num_fg_classes=num_fg_classes,
            gt_kps_2d=it.get("gt_kps_2d"),
        )
        mious.append(ev["miou"])
        c3s.append(ev["coarse3"])
        jfs.append(ev["jf"])
        if ev["pol_checked"]:
            pols.append(1.0 if ev["pol_ok"] else 0.0)
        if res["fold"] is not None:
            folds.append(float(res["fold"]))
        if res.get("min_jac_fg") is not None:
            min_j_fg_list.append(float(res["min_jac_fg"]))
        if res.get("min_jac_grid") is not None:
            min_j_grid_list.append(float(res["min_jac_grid"]))
        u_raws.append(float(res["u_raw"]))
        u_oris.append(float(res["u_ori"]))
        if ev["pck020"] is not None:
            pcks.append(float(ev["pck020"]))
        if ev["p50_norm"] is not None:
            p50s.append(float(ev["p50_norm"]))
        mss.append(float(res["ms"]))
        max_leak = max(max_leak, int(ev["leak_px"]))
        clusters.append(it["cluster_id"])

        for cid, val in ev["per_part"].items():
            if 1 <= cid <= len(part_names):
                per_part_acc[part_names[cid - 1]].append(float(val))
        if "group" in it:
            by_group.setdefault(str(it["group"]), []).append(ev["miou"])
        if "camera_view" in it:
            by_view.setdefault(str(it["camera_view"]), []).append(ev["miou"])
        if "strain" in it:
            by_strain.setdefault(str(it["strain"]), []).append(ev["miou"])
        raw_items.append(
            {
                "id": it["id"],
                "cluster_id": it["cluster_id"],
                "group_cluster_id": it.get(
                    "group_cluster_id", it.get("group", it["cluster_id"])
                ),
                "miou": round(ev["miou"], 5),
                "pol_checked": ev["pol_checked"],
                "pol_ok": ev["pol_ok"],
            }
        )

    ci = cluster_bootstrap_ci(mious, clusters, n_boot=2000, seed=2026)
    sel_raw = compute_selective_miou_curve(u_raws, mious)
    sel_ori = compute_selective_miou_curve(u_oris, mious)
    return {
        "miou": round(float(np.mean(mious)), 4),
        "miou_ci95": [round(ci["ci_lo"], 4), round(ci["ci_hi"], 4)],
        "n_items": len(mious),
        "n_clusters": ci["n_clusters"],
        "coarse3": round(float(np.mean(c3s)), 4) if num_fg_classes == 5 else None,
        "jf": round(float(np.mean(jfs)), 4),
        "polarity": round(float(np.mean(pols)), 4) if pols else None,
        "polarity_n": len(pols),
        "fold_pct": round(float(np.mean(folds)) * 100.0, 4) if folds else None,
        "min_jac_fg": round(float(np.min(min_j_fg_list)), 4) if min_j_fg_list else None,
        "min_jac_grid": round(float(np.min(min_j_grid_list)), 4)
        if min_j_grid_list
        else None,
        "frac_jac_le_005_fg": round(
            float(np.mean([1.0 if v <= 0.05 else 0.0 for v in min_j_fg_list])), 4
        )
        if min_j_fg_list
        else None,
        "max_leak_px": max_leak,
        "pck020": round(float(np.mean(pcks)), 4) if pcks else None,
        "pose_p50": round(float(np.median(p50s)), 4) if p50s else None,
        "auroc_raw": round(float(a), 4)
        if (a := compute_failure_detection_auroc(u_raws, mious)) is not None
        else None,
        "auroc_ori": round(float(a), 4)
        if (a := compute_failure_detection_auroc(u_oris, mious)) is not None
        else None,
        "auroc_fixed050_raw": round(float(a), 4)
        if (
            a := compute_fixed_threshold_failure_auroc(
                u_raws, mious, failure_threshold=0.50
            )
        )
        is not None
        else None,
        "auroc_fixed050_ori": round(float(a), 4)
        if (
            a := compute_fixed_threshold_failure_auroc(
                u_oris, mious, failure_threshold=0.50
            )
        )
        is not None
        else None,
        "aurc_raw": round(float(a), 4)
        if (a := compute_risk_coverage_aurc(u_raws, mious)) is not None
        else None,
        "aurc_ori": round(float(a), 4)
        if (a := compute_risk_coverage_aurc(u_oris, mious)) is not None
        else None,
        "selective_raw": {str(k): round(v, 4) for k, v in sel_raw.items()},
        "selective_ori": {str(k): round(v, 4) for k, v in sel_ori.items()},
        "ms_per_inst": round(float(np.mean(mss)), 2),
        "per_part": {
            nm: round(float(np.mean(vs)), 4) if vs else 0.0
            for nm, vs in per_part_acc.items()
        },
        "by_group": {
            k: round(float(np.mean(v)), 4) for k, v in sorted(by_group.items())
        },
        "by_view": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_view.items())},
        "by_strain": {
            k: round(float(np.mean(v)), 4) for k, v in sorted(by_strain.items())
        },
        "_raw": raw_items,
    }


def _precompute_syn_cache(
    items: Sequence[Dict[str, Any]],
    *,
    species: str = "mouse",
    granularity: str = "semantic",
    syn_barrier: bool = True,
    is_real_pose: bool = False,
) -> List[Dict[str, Any]]:
    """Run deterministic ANTs SyN+ v2 once per item so all hybrid pooling modes reuse exact outputs."""
    syn_reg = ANTsMouseAtlasRegistrar(
        ANTsRegistrationConfig(
            camera_view="auto",
            granularity=granularity,
            work_size=96,
            pyramid_sizes=(48, 96),
            syn_iterations=(16, 10),
            enforce_diffeomorphic_barrier=syn_barrier,
            min_jacobian_det=0.05,
        ),
        atlas=Mouse3DAtlas(species=species),
    )
    cache: List[Dict[str, Any]] = []
    for it in items:
        rgb = np.asarray(it["rgb_crop" if is_real_pose else "rgb"], dtype=np.uint8)
        msk = np.asarray(it["mask_crop" if is_real_pose else "mask"], dtype=bool)
        eff_view = normalize_camera_view_hint(
            "top" if is_real_pose else str(it.get("camera_view", "top"))
        )
        syn_reg.reset_temporal_state()
        syn_reg.config.camera_view = eff_view
        t0 = time.perf_counter()
        crop = _prepare_instance_crop(rgb, msk, crop_size=224, padding_ratio=0.12)
        assert crop is not None
        syn_res = syn_reg.register_crop(crop)
        ms_syn = (time.perf_counter() - t0) * 1000.0
        cache.append(
            {
                "crop": crop,
                "work_probs": syn_res.work_part_probs.copy(),
                "fold": float(syn_res.metrics.folded_pixel_ratio),
                "pol_margin": float(syn_res.metrics.polarity_margin),
                "sil_dice": float(syn_res.metrics.dice_final),
                "ms": ms_syn,
            }
        )
    return cache


def _make_cached_hybrid_fn(
    syn_cache: Sequence[Dict[str, Any]],
    ckpt_path: Path,
    *,
    hybrid_pool: str = "moe",
    dual_scale_trunk_zoom: bool = False,
) -> Tuple[Callable[[np.ndarray, np.ndarray, str], Dict[str, Any]], Callable[[], None]]:
    """Exact bit-identical Hybrid-v2 predictor reusing precomputed deterministic ANTs SyN+ v2."""
    nn_pred = MousePartMorphNetPredictor.from_checkpoint(
        ckpt_path, device="cpu", dual_scale_trunk_zoom=dual_scale_trunk_zoom
    )
    cursor = {"idx": 0}

    def _reset() -> None:
        nn_pred.reset_temporal_state()

    def _predict(rgb: np.ndarray, mask: np.ndarray, view_hint: str) -> Dict[str, Any]:
        idx = cursor["idx"]
        cursor["idx"] = idx + 1
        sc = syn_cache[idx]
        crop = sc["crop"]
        m_bool = np.asarray(mask, dtype=bool)
        eff_view = normalize_camera_view_hint(view_hint)
        t0 = time.perf_counter()
        nn_res = nn_pred.predict_crop(crop, camera_view=eff_view)
        if hybrid_pool == "linear":
            fused = (0.55 * nn_res.work_part_probs + 0.45 * sc["work_probs"]).astype(
                np.float32
            )
            fused[:, ~crop.work_mask] = 0.0
            den = np.sum(fused, axis=0, keepdims=True)
            fused = np.where(den > 1e-6, fused / np.maximum(den, 1e-6), 0.0).astype(
                np.float32
            )
            u_raw = compute_foreground_entropy_uncertainty(fused, crop.work_mask)
        elif hybrid_pool == "log_opinion":
            # Matched beta=0.45 (identical entropy-confidence gates to Bayesian MoE!)
            fused, u_raw = fuse_body_part_posteriors_bayesian(
                nn_res.work_part_probs,
                sc["work_probs"],
                crop.work_mask,
                beta=0.45,
                pool_mode="log_opinion",
            )
        else:
            fused, u_raw = fuse_body_part_posteriors_bayesian(
                nn_res.work_part_probs,
                sc["work_probs"],
                crop.work_mask,
                beta=0.45,
                pool_mode="moe",
            )
        full_p = _resize_probs_to_bbox(fused, crop.crop_bbox, m_bool)
        pol_m = 0.5 * (float(nn_res.metrics.polarity_margin) + float(sc["pol_margin"]))
        sil_d = 0.5 * (float(nn_res.metrics.dice_final) + float(sc["sil_dice"]))
        u_ori = compute_orientation_aware_uncertainty(
            fused, crop.work_mask, polarity_margin=pol_m, sil_dice=sil_d
        )
        fold = max(float(sc["fold"]), float(nn_res.metrics.folded_pixel_ratio))
        ms_tot = float(sc["ms"]) + (time.perf_counter() - t0) * 1000.0
        return {
            "probs": full_p,
            "fold": fold,
            "u_raw": u_raw,
            "u_ori": u_ori,
            "pol_margin": pol_m,
            "sil_dice": sil_d,
            "ms": ms_tot,
        }

    return _predict, _reset


def _aggregate_seed_dense(seed_dicts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate 3-seed dense evaluation summaries with ddof=1 SDs and 3-seed averaged cluster CI."""
    base = {k: v for k, v in seed_dicts[0].items() if k != "_raw"}
    # Compute 3-seed-averaged per-instance cluster CI (eliminating seed-42 CI bias)
    if all("_raw" in d for d in seed_dicts):
        avg_raw = average_raw_across_seeds([d["_raw"] for d in seed_dicts], "miou")
        ci3 = cluster_bootstrap_ci(
            [r["miou"] for r in avg_raw],
            [r["cluster_id"] for r in avg_raw],
            n_boot=2000,
            seed=2026,
        )
        base["miou_ci95"] = [round(ci3["ci_lo"], 4), round(ci3["ci_hi"], 4)]
    for mk in (
        "miou",
        "coarse3",
        "jf",
        "polarity",
        "fold_pct",
        "pck020",
        "pose_p50",
        "auroc_raw",
        "auroc_ori",
        "auroc_fixed050_raw",
        "auroc_fixed050_ori",
        "aurc_raw",
        "aurc_ori",
    ):
        vals = [d[mk] for d in seed_dicts if d.get(mk) is not None]
        if vals:
            s = mean_sd_ddof1(vals)
            base[f"{mk}_mean"] = round(s["mean"], 4)
            base[f"{mk}_sd"] = round(s["sd"], 4)
            if mk in base:
                base[mk] = base[f"{mk}_mean"]
    if any(d.get("min_jac_fg") is not None for d in seed_dicts):
        base["min_jac_fg"] = round(
            float(
                min(
                    d["min_jac_fg"]
                    for d in seed_dicts
                    if d.get("min_jac_fg") is not None
                )
            ),
            4,
        )
    if any(d.get("min_jac_grid") is not None for d in seed_dicts):
        base["min_jac_grid"] = round(
            float(
                min(
                    d["min_jac_grid"]
                    for d in seed_dicts
                    if d.get("min_jac_grid") is not None
                )
            ),
            4,
        )
    if any(d.get("frac_jac_le_005_fg") is not None for d in seed_dicts):
        base["frac_jac_le_005_fg"] = round(
            float(
                np.mean(
                    [
                        d["frac_jac_le_005_fg"]
                        for d in seed_dicts
                        if d.get("frac_jac_le_005_fg") is not None
                    ]
                )
            ),
            4,
        )
    for dict_key in ("per_part", "by_group", "by_view", "by_strain"):
        keys = list(seed_dicts[0].get(dict_key, {}).keys())
        base[dict_key] = {
            k: round(
                float(
                    np.mean([d[dict_key][k] for d in seed_dicts if k in d[dict_key]])
                ),
                4,
            )
            for k in keys
        }
    base["seed_mious"] = [round(d["miou"], 4) for d in seed_dicts]
    return base


def _compute_mujoco_train_test_separation(
    train_crops: Sequence[RenderedDigitalTwinCrop],
    test_crops: Sequence[RenderedDigitalTwinCrop],
) -> Dict[str, Any]:
    """Measure nearest-neighbor 3D world & root-centered pose separation (mm) train vs test."""
    knames = sorted(
        set(train_crops[0].keypoints_3d.keys()) & set(test_crops[0].keypoints_3d.keys())
    )
    by_assay: Dict[str, Any] = {}
    all_w, all_p = [], []
    for assay in sorted({c.scenario for c in test_crops}):
        tr_pts = [
            np.array([c.keypoints_3d[k] for k in knames], dtype=np.float64)
            for c in train_crops
            if c.scenario == assay
        ]
        te_pts = [
            np.array([c.keypoints_3d[k] for k in knames], dtype=np.float64)
            for c in test_crops
            if c.scenario == assay
        ]
        if not tr_pts or not te_pts:
            continue
        tr_w = np.stack(tr_pts, axis=0)  # (Ntr, K, 3)
        te_w = np.stack(te_pts, axis=0)  # (Nte, K, 3)
        tr_c = tr_w - tr_w.mean(axis=1, keepdims=True)
        te_c = te_w - te_w.mean(axis=1, keepdims=True)
        d_w_min, d_p_min = [], []
        for i in range(te_w.shape[0]):
            dw = np.linalg.norm(tr_w - te_w[i : i + 1], axis=2).mean(axis=1) * 1000.0
            dp = np.linalg.norm(tr_c - te_c[i : i + 1], axis=2).mean(axis=1) * 1000.0
            d_w_min.append(float(np.min(dw)))
            d_p_min.append(float(np.min(dp)))
        all_w.extend(d_w_min)
        all_p.extend(d_p_min)
        by_assay[assay] = {
            "world_nn_mean_mm": round(float(np.mean(d_w_min)), 2),
            "world_nn_min_mm": round(float(np.min(d_w_min)), 2),
            "pose_nn_mean_mm": round(float(np.mean(d_p_min)), 2),
            "pose_nn_min_mm": round(float(np.min(d_p_min)), 2),
        }
    return {
        "overall_world_nn_mean_mm": round(float(np.mean(all_w)), 2) if all_w else 0.0,
        "overall_pose_nn_mean_mm": round(float(np.mean(all_p)), 2) if all_p else 0.0,
        "by_assay": by_assay,
    }


def run_stage2() -> Dict[str, Any]:
    stage_json = OUT_ROOT / "stage2_3d_benchmarks.json"
    if stage_json.is_file():
        print("[Stage 2] Using cached stage2_3d_benchmarks.json", flush=True)
        return json.loads(stage_json.read_text(encoding="utf-8"))

    print("=== STAGE 2: Zero-Inverse-Crime 3D Digital Twin Benchmarks ===", flush=True)

    # 1. MuJoCo+Blender 6-Assay Independent Multi-Episode Test Set (36 independent episodes, 216 inst)
    mj_train_crops = get_or_build_mujoco_pool(
        OUT_ROOT / "mujoco_train_480.pt",
        frames_per_combo=9,
        seed=101,
        episodes_per_assay=6,
        randomize_episodes=True,
        morph_jitter=0.08,
        include_tail_prob=0.78,
        ir_prob=0.18,
        wire_bar_prob=0.08,
    )
    mj_test_crops = get_or_build_mujoco_pool(
        OUT_ROOT / "mujoco_test_episodes_216.pt",
        frames_per_combo=4,
        episodes_per_assay=6,
        randomize_episodes=True,
        morph_jitter=0.08,
        seed=999,
        include_tail_prob=0.78,
        ir_prob=0.15,
        wire_bar_prob=0.08,
    )
    mj_sep = _compute_mujoco_train_test_separation(mj_train_crops, mj_test_crops)
    mj_sem_items = [
        {
            "id": f"mj_{i:03d}",
            "cluster_id": str(
                (c.metadata or {}).get("episode_id", f"{c.scenario}_ep{i // 6}")
            ),
            "group_cluster_id": str(
                (c.metadata or {}).get("episode_id", f"{c.scenario}_ep{i // 6}")
            ),
            "rgb": c.rgb,
            "mask": c.binary_mask,
            "gt_map": c.semantic_part_map,
            "gt_kps_2d": c.keypoints_2d,
            "camera_view": c.camera_view,
            "strain": c.strain,
            "group": c.scenario,
        }
        for i, c in enumerate(mj_test_crops)
    ]
    mj_fine_items = [
        {**it, "gt_map": mj_test_crops[i].fine_part_map}
        for i, it in enumerate(mj_sem_items)
    ]

    # 2. Held-Out DT-v4 OOD Val (104 inst, 6 episodes / 48 stems)
    dtv4_val_raw = load_dtv4_labeled_crops("cache_dt_v4_val.pt")
    dtv4_val_items = [
        {
            "id": f"dtv4v_{i:03d}",
            "cluster_id": str(s["meta"].get("stem", f"f{i}")),
            "group_cluster_id": str(s["meta"].get("scenario", f"ep{i}")),
            "rgb": np.asarray(s["rgb_crop"], dtype=np.uint8),
            "mask": np.asarray(s["mask_crop"], dtype=bool),
            "gt_map": np.asarray(s["sem_crop"], dtype=np.uint8),
            "camera_view": normalize_camera_view_hint(
                s["meta"].get("camera_view", "top")
            ),
            "strain": str(s["meta"].get("coat_pair", "unknown")),
            "group": str(s["meta"].get("scenario", "unknown")),
        }
        for i, s in enumerate(dtv4_val_raw)
    ]

    # 3. Legacy 9-Scenario Three.js Suite (200 inst, 9 scenarios / 100 frames, strictly single-frame i.i.d.)
    threejs_raw = load_threejs_two_mice_eval_suite(THREEJS_DIR)
    threejs_items = [
        {
            "id": f"tj_{s.scenario}_{s.frame_id}_{s.instance_id}",
            "cluster_id": f"{s.scenario}_{s.frame_id}",
            "group_cluster_id": str(s.scenario),
            "rgb": s.rgb,
            "mask": s.inst_mask,
            "gt_map": s.gt_semantic,
            "camera_view": normalize_camera_view_hint(s.camera_view),
            "group": str(s.scenario),
        }
        for s in threejs_raw
    ]

    # 4. Clip-Disjoint Sim-v3 Val (96 inst, 4 clips, same Three.js two_mice engine family)
    simv3_val_raw = load_dataset_v3_bodypart_crops(
        SIM_V3_DIR, split="val", max_samples=96, seed=42
    )
    simv3_val_items = [
        {
            "id": f"sv3_{s.frame_id}_{s.instance_id}",
            "cluster_id": str(s.group_key or s.scenario),
            "group_cluster_id": str(s.group_key or s.scenario),
            "rgb": s.rgb,
            "mask": s.inst_mask,
            "gt_map": s.gt_semantic,
            "camera_view": "top",
            "group": str(s.group_key or s.scenario),
        }
        for s in simv3_val_raw
    ]

    out: Dict[str, Any] = {
        "counts": {
            "mujoco_6assay_test": len(mj_sem_items),
            "mujoco_6assay_episodes": len({it["cluster_id"] for it in mj_sem_items}),
            "dt_v4_val": len(dtv4_val_items),
            "dt_v4_val_episodes": len(
                {it["group_cluster_id"] for it in dtv4_val_items}
            ),
            "threejs_9scen": len(threejs_items),
            "threejs_9scen_scenarios": len(
                {it["group_cluster_id"] for it in threejs_items}
            ),
            "sim_v3_val": len(simv3_val_items),
        },
        "mujoco_train_test_separation": mj_sep,
        "mujoco_6assay_sem5": {},
        "mujoco_6assay_fine11": {},
        "dt_v4_val": {},
        "threejs_9scen": {},
        "sim_v3_val": {},
        "fewshot_scaling": {},
        "view_tag_ablation": {},
        "paired_tests": {},
    }

    # --- Precompute deterministic ANTs SyN+ v2 caches once per 3D benchmark ---
    print(
        "  [Stage 2] Caching deterministic ANTs SyN+ v2 across all 3D benchmarks...",
        flush=True,
    )
    syn_cache_mj = _precompute_syn_cache(mj_sem_items, granularity="semantic")
    syn_cache_dt = _precompute_syn_cache(dtv4_val_items, granularity="semantic")
    syn_cache_tj = _precompute_syn_cache(threejs_items, granularity="semantic")
    syn_cache_v3 = _precompute_syn_cache(simv3_val_items, granularity="semantic")
    syn_cache_mj_f = _precompute_syn_cache(mj_fine_items, granularity="fine")

    def _eval_syn_from_cache(
        items: Sequence[Dict[str, Any]],
        scache: Sequence[Dict[str, Any]],
        *,
        num_fg_classes: int = 5,
        part_names: Sequence[str] = SEM_NAMES,
    ) -> Dict[str, Any]:
        cur = {"i": 0}

        def _p(rgb: np.ndarray, mask: np.ndarray, _v: str) -> Dict[str, Any]:
            c = scache[cur["i"]]
            cur["i"] += 1
            m_b = np.asarray(mask, dtype=bool)
            fp = _resize_probs_to_bbox(c["work_probs"], c["crop"].crop_bbox, m_b)
            u_r = compute_foreground_entropy_uncertainty(
                c["work_probs"], c["crop"].work_mask
            )
            u_o = compute_orientation_aware_uncertainty(
                c["work_probs"],
                c["crop"].work_mask,
                polarity_margin=c["pol_margin"],
                sil_dice=c["sil_dice"],
            )
            return {
                "probs": fp,
                "fold": c["fold"],
                "u_raw": u_r,
                "u_ori": u_o,
                "pol_margin": c["pol_margin"],
                "sil_dice": c["sil_dice"],
                "ms": c["ms"],
            }

        return _eval_method_on_dense_items(
            items,
            _p,
            lambda: None,
            num_fg_classes=num_fg_classes,
            part_names=part_names,
        )

    ants_mj = _eval_syn_from_cache(mj_sem_items, syn_cache_mj)
    ants_dt = _eval_syn_from_cache(dtv4_val_items, syn_cache_dt)
    ants_tj = _eval_syn_from_cache(threejs_items, syn_cache_tj)
    ants_v3 = _eval_syn_from_cache(simv3_val_items, syn_cache_v3)
    out["mujoco_6assay_sem5"]["ants_syn_v2"] = {
        k: v for k, v in ants_mj.items() if k != "_raw"
    }
    out["dt_v4_val"]["ants_syn_v2"] = {k: v for k, v in ants_dt.items() if k != "_raw"}
    out["threejs_9scen"]["ants_syn_v2"] = {
        k: v for k, v in ants_tj.items() if k != "_raw"
    }
    out["sim_v3_val"]["ants_syn_v2"] = {k: v for k, v in ants_v3.items() if k != "_raw"}

    # View-tag ablation for ANTs SyN+ v2 (camera_view="auto" vs rig tag)
    ants_auto_fn, ants_auto_rst = make_predictor_fn(
        "ants_syn", camera_view_override="auto", syn_barrier=True
    )
    out["view_tag_ablation"]["ants_syn_v2_auto"] = {
        k: v
        for k, v in _eval_method_on_dense_items(
            mj_sem_items, ants_auto_fn, ants_auto_rst
        ).items()
        if k != "_raw"
    }

    # ANTs SyN+ Fine-11 on MuJoCo+Blender
    out["mujoco_6assay_fine11"]["ants_syn_v2_fine11"] = {
        k: v
        for k, v in _eval_syn_from_cache(
            mj_fine_items, syn_cache_mj_f, num_fg_classes=11, part_names=FINE_NAMES
        ).items()
        if k != "_raw"
    }

    # --- Evaluate 3-seed pure-synthetic Digital Twin hierarchy, ablations, & controls ---
    model_specs = [
        ("v3_ellipsoid", "morphnet", False, False),
        ("v3_ellipsoid_zoom", "morphnet", True, False),
        ("v4_ellipsoid_inv", "morphnet", False, False),
        ("v4_mujoco_blender", "morphnet", False, False),
        ("v4_dtv4", "morphnet", False, False),
        ("v4_mujoco_dtv4", "morphnet", False, False),
        ("v4_unified", "morphnet", False, False),
        ("v4_unified_zoom", "morphnet", True, False),
        ("v4_abl_svf_only", "morphnet", False, False),
        ("v4_abl_direct_only", "morphnet", False, False),
        ("v4_abl_direct_no_svf", "morphnet", False, False),
        ("v4_abl_no_jac", "morphnet", False, False),
        ("v4_abl_no_cov", "morphnet", False, False),
        ("v4_abl_no_diffeo_cov", "morphnet", False, False),
        ("sup_raw4_262k_n200", "raw4_unet", False, False),
        ("sup_raw4_149m_aug_n200", "raw4_unet", False, False),
        ("sup_matched8_n200", "matched8_unet", False, False),
        ("sup_matched8_unified_n480", "matched8_unet", False, True),
        ("v4_ft_replay_n25", "morphnet", False, False),
        ("v4_ft_replay_n200", "morphnet", False, False),
        ("v4_ft_noreplay_n25", "morphnet", False, False),
        ("v4_ft_noreplay_n200", "morphnet", False, False),
    ]

    raw_3s_mj: Dict[str, List[Dict[str, Any]]] = {
        "ants_syn_v2": average_raw_across_seeds([ants_mj["_raw"]], "miou")
    }
    raw_3s_tj: Dict[str, List[Dict[str, Any]]] = {
        "ants_syn_v2": average_raw_across_seeds([ants_tj["_raw"]], "miou")
    }
    raw_3s_dt: Dict[str, List[Dict[str, Any]]] = {
        "ants_syn_v2": average_raw_across_seeds([ants_dt["_raw"]], "miou")
    }

    for method_name, kind, use_zoom, use_cues in model_specs:
        if method_name == "v4_unified_zoom":
            ckpt_base = "v4_unified"
        elif method_name == "v3_ellipsoid_zoom":
            ckpt_base = "v3_ellipsoid"
        elif method_name == "sup_matched8_n200":
            ckpt_base = "sup_matched8_canon_262k_n200"
        else:
            ckpt_base = method_name
        print(
            f"  [Stage 2] Evaluating {method_name} (3 seeds, zoom={use_zoom})...",
            flush=True,
        )
        mj_seeds, dt_seeds, tj_seeds, v3_seeds = [], [], [], []
        for s in SEEDS:
            cp = CKPT_DIR / f"{ckpt_base}_s{s}.pt"
            fn, rst = make_predictor_fn(
                kind,
                ckpt_path=cp,
                dual_scale_trunk_zoom=use_zoom,
                use_orientation_cues=use_cues,
            )
            mj_seeds.append(_eval_method_on_dense_items(mj_sem_items, fn, rst))
            dt_seeds.append(_eval_method_on_dense_items(dtv4_val_items, fn, rst))
            tj_seeds.append(_eval_method_on_dense_items(threejs_items, fn, rst))
            v3_seeds.append(_eval_method_on_dense_items(simv3_val_items, fn, rst))
        raw_3s_mj[method_name] = average_raw_across_seeds(
            [d["_raw"] for d in mj_seeds], "miou"
        )
        raw_3s_tj[method_name] = average_raw_across_seeds(
            [d["_raw"] for d in tj_seeds], "miou"
        )
        raw_3s_dt[method_name] = average_raw_across_seeds(
            [d["_raw"] for d in dt_seeds], "miou"
        )
        out["mujoco_6assay_sem5"][method_name] = _aggregate_seed_dense(mj_seeds)
        out["dt_v4_val"][method_name] = _aggregate_seed_dense(dt_seeds)
        out["threejs_9scen"][method_name] = _aggregate_seed_dense(tj_seeds)
        out["sim_v3_val"][method_name] = _aggregate_seed_dense(v3_seeds)

    # Pure Zero-Shot Hybrid variants (3 seeds, using cached ANTs SyN+ v2 across ALL 4 3D benchmarks!)
    for h_tag, h_pool, nn_base in (
        ("hybrid_v2_bayesian", "moe", "v4_unified"),
        ("hybrid_v2_linear", "linear", "v4_unified"),
        ("hybrid_v2_logop", "log_opinion", "v4_unified"),
        ("hybrid_v2_mujoco", "moe", "v4_mujoco_blender"),
    ):
        print(
            f"  [Stage 2] Evaluating pure zero-shot {h_tag} (3 seeds, all 4 3D benchmarks)...",
            flush=True,
        )
        mj_s, dt_s, tj_s, v3_s = [], [], [], []
        for s in SEEDS:
            cp = CKPT_DIR / f"{nn_base}_s{s}.pt"
            fn_m, rst_m = _make_cached_hybrid_fn(syn_cache_mj, cp, hybrid_pool=h_pool)
            fn_d, rst_d = _make_cached_hybrid_fn(syn_cache_dt, cp, hybrid_pool=h_pool)
            fn_t, rst_t = _make_cached_hybrid_fn(syn_cache_tj, cp, hybrid_pool=h_pool)
            fn_v, rst_v = _make_cached_hybrid_fn(syn_cache_v3, cp, hybrid_pool=h_pool)
            mj_s.append(_eval_method_on_dense_items(mj_sem_items, fn_m, rst_m))
            dt_s.append(_eval_method_on_dense_items(dtv4_val_items, fn_d, rst_d))
            tj_s.append(_eval_method_on_dense_items(threejs_items, fn_t, rst_t))
            v3_s.append(_eval_method_on_dense_items(simv3_val_items, fn_v, rst_v))
        raw_3s_mj[h_tag] = average_raw_across_seeds([d["_raw"] for d in mj_s], "miou")
        raw_3s_tj[h_tag] = average_raw_across_seeds([d["_raw"] for d in tj_s], "miou")
        raw_3s_dt[h_tag] = average_raw_across_seeds([d["_raw"] for d in dt_s], "miou")
        out["mujoco_6assay_sem5"][h_tag] = _aggregate_seed_dense(mj_s)
        out["dt_v4_val"][h_tag] = _aggregate_seed_dense(dt_s)
        out["threejs_9scen"][h_tag] = _aggregate_seed_dense(tj_s)
        out["sim_v3_val"][h_tag] = _aggregate_seed_dense(v3_s)

    # View-tag ablation on MorphNet-v4 Unified & Hybrid Bayesian (camera_view="auto")
    for tag_a, kind_a in (
        ("v4_unified_auto", "morphnet"),
        ("hybrid_v2_bayesian_auto", "hybrid"),
    ):
        s_list = []
        for s in SEEDS:
            cp = CKPT_DIR / f"v4_unified_s{s}.pt"
            fn, rst = make_predictor_fn(
                kind_a,
                ckpt_path=cp,
                camera_view_override="auto",
                dual_scale_trunk_zoom=False,
                syn_barrier=True,
            )
            s_list.append(_eval_method_on_dense_items(mj_sem_items, fn, rst))
        out["view_tag_ablation"][tag_a] = _aggregate_seed_dense(s_list)

    # 11-Part Fine Anatomy: MorphNet-v4-Fine & Hybrid Fine (3 seeds, aligned DT-v4 fine-11!)
    for f_tag, f_kind in (
        ("v4_fine11_0shot", "morphnet"),
        ("hybrid_v2_fine11_0shot", "hybrid"),
    ):
        print(
            f"  [Stage 2] Evaluating 11-part fine anatomy {f_tag} (3 seeds)...",
            flush=True,
        )
        f_seeds = []
        for s in SEEDS:
            cp = CKPT_DIR / f"v4_fine11_s{s}.pt"
            if f_kind == "hybrid":
                fn, rst = _make_cached_hybrid_fn(syn_cache_mj_f, cp, hybrid_pool="moe")
            else:
                fn, rst = make_predictor_fn(
                    f_kind,
                    ckpt_path=cp,
                    dual_scale_trunk_zoom=False,
                    granularity="fine",
                )
            f_seeds.append(
                _eval_method_on_dense_items(
                    mj_fine_items, fn, rst, num_fg_classes=11, part_names=FINE_NAMES
                )
            )
        out["mujoco_6assay_fine11"][f_tag] = _aggregate_seed_dense(f_seeds)

    # Few-shot scaling curve across N in {0, 5, 10, 25, 50, 200} on Three.js 9-scen + MuJoCo 6-assay
    for n_lbl in (0, 5, 10, 25, 50, 200):
        if n_lbl == 0:
            out["fewshot_scaling"]["N=0"] = {
                "threejs": out["threejs_9scen"]["v4_unified"],
                "mujoco": out["mujoco_6assay_sem5"]["v4_unified"],
            }
        elif n_lbl in (25, 200):
            out["fewshot_scaling"][f"N={n_lbl}"] = {
                "threejs": out["threejs_9scen"][f"v4_ft_replay_n{n_lbl}"],
                "mujoco": out["mujoco_6assay_sem5"][f"v4_ft_replay_n{n_lbl}"],
            }
        else:
            tj_s, mj_s = [], []
            for s in SEEDS:
                cp = CKPT_DIR / f"v4_ft_replay_n{n_lbl}_s{s}.pt"
                fn, rst = make_predictor_fn(
                    "morphnet", ckpt_path=cp, dual_scale_trunk_zoom=False
                )
                tj_s.append(_eval_method_on_dense_items(threejs_items, fn, rst))
                mj_s.append(_eval_method_on_dense_items(mj_sem_items, fn, rst))
            out["fewshot_scaling"][f"N={n_lbl}"] = {
                "threejs": _aggregate_seed_dense(tj_s),
                "mujoco": _aggregate_seed_dense(mj_s),
            }

    # Add Three.js In-Domain vs 7-Shift OOD macro summary on every method
    for _m_key, m_val in out["threejs_9scen"].items():
        bg = m_val.get("by_group", {})
        id_vals = [bg[s] for s in IN_DOMAIN_SCENARIOS if s in bg]
        ood_vals = [bg[s] for s in OOD_SCENARIOS if s in bg]
        m_val["indomain_macro"] = round(float(np.mean(id_vals)), 4) if id_vals else None
        m_val["ood_macro"] = round(float(np.mean(ood_vals)), 4) if ood_vals else None

    # Pre-specified 3-seed-averaged paired cluster tests + Holm-Bonferroni (both primary & conditional granularity)
    def _build_paired_family(
        raw_map: Mapping[str, List[Dict[str, Any]]],
        ref_key: str,
        comp_keys: Sequence[str],
        *,
        cluster_field: str = "cluster_id",
    ) -> List[Dict[str, Any]]:
        ref = raw_map[ref_key]
        cids = [r[cluster_field] for r in ref]
        va = [r["miou"] for r in ref]
        rows, raw_ps, raw_pol_ps = [], [], []
        for ck in comp_keys:
            if ck not in raw_map:
                continue
            comp = raw_map[ck]
            vb = [r["miou"] for r in comp]
            res = paired_cluster_wilcoxon(va, vb, cids, n_boot=2000, seed=2026)
            # Per-seed mean deltas (checks direction consistency across all 3 seeds)
            n_s = min(
                len(ref[0].get("seed_scores", [])), len(comp[0].get("seed_scores", []))
            )
            s_deltas = [
                round(
                    float(
                        np.mean(
                            [
                                ra["seed_scores"][si] - rb["seed_scores"][si]
                                for ra, rb in zip(ref, comp)
                            ]
                        )
                    ),
                    5,
                )
                for si in range(n_s)
            ]
            pa, pb, pcids = [], [], []
            for ra, rb in zip(ref, comp):
                if ra["pol_checked"] and rb["pol_checked"]:
                    pa.append(float(ra["pol_rate"]))
                    pb.append(float(rb["pol_rate"]))
                    pcids.append(ra[cluster_field])
            pol_res = paired_cluster_polarity_test(pa, pb, pcids)
            raw_ps.append(res["p_unadj"])
            raw_pol_ps.append(pol_res["p_pol_unadj"])
            rows.append(
                {
                    "reference": ref_key,
                    "comparator": ck,
                    **res,
                    **pol_res,
                    "seed_deltas": s_deltas,
                }
            )
        for row, pa_v, pol_v in zip(
            rows, holm_bonferroni_adjust(raw_ps), holm_bonferroni_adjust(raw_pol_ps)
        ):
            row["p_holm"] = pa_v
            row["p_pol_holm"] = pol_v
            row["significant"] = bool(pa_v < 0.05)
        return rows

    comps_3d = [
        "ants_syn_v2",
        "v3_ellipsoid",
        "v4_mujoco_blender",
        "v4_dtv4",
        "v4_unified",
        "hybrid_v2_logop",
        "sup_raw4_262k_n200",
        "sup_raw4_149m_aug_n200",
        "sup_matched8_n200",
        "sup_matched8_unified_n480",
    ]
    out["paired_tests"]["mujoco_6assay_vs_hybrid"] = _build_paired_family(
        raw_3s_mj, "hybrid_v2_bayesian", comps_3d, cluster_field="cluster_id"
    )
    out["paired_tests"]["threejs_9scen_vs_hybrid"] = _build_paired_family(
        raw_3s_tj, "hybrid_v2_bayesian", comps_3d, cluster_field="cluster_id"
    )
    out["paired_tests"]["threejs_9scen_vs_hybrid_scenario"] = _build_paired_family(
        raw_3s_tj, "hybrid_v2_bayesian", comps_3d, cluster_field="group_cluster_id"
    )
    out["paired_tests"]["dt_v4_val_vs_hybrid"] = _build_paired_family(
        raw_3s_dt, "hybrid_v2_bayesian", comps_3d, cluster_field="cluster_id"
    )
    out["paired_tests"]["dt_v4_val_vs_hybrid_episode"] = _build_paired_family(
        raw_3s_dt, "hybrid_v2_bayesian", comps_3d, cluster_field="group_cluster_id"
    )
    # Causal replay vs no-replay paired tests on BOTH MuJoCo 6-assay (36 episodes) & Three.js
    out["paired_tests"]["replay_vs_noreplay_n200_mujoco"] = paired_cluster_wilcoxon(
        [r["miou"] for r in raw_3s_mj["v4_ft_replay_n200"]],
        [r["miou"] for r in raw_3s_mj["v4_ft_noreplay_n200"]],
        [r["cluster_id"] for r in raw_3s_mj["v4_ft_replay_n200"]],
    )
    out["paired_tests"]["replay_vs_noreplay_n200_threejs"] = paired_cluster_wilcoxon(
        [r["miou"] for r in raw_3s_tj["v4_ft_replay_n200"]],
        [r["miou"] for r in raw_3s_tj["v4_ft_noreplay_n200"]],
        [r["cluster_id"] for r in raw_3s_tj["v4_ft_replay_n200"]],
    )

    atomic_write_json(stage_json, out, indent=2)
    print(f"[Stage 2] Complete -> {stage_json}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Stage 3: External Real Multi-Lab Evaluation (MARS 400 + TVM5K 13-Lab + TriMouse)
# ---------------------------------------------------------------------------


def _compute_chirality_audit(
    datasets: Mapping[str, Sequence[Mapping[str, Any]]],
) -> Dict[str, Any]:
    """Empirically verify left/right ear chirality convention across real public datasets."""
    out: Dict[str, Any] = {}
    for dname, items in datasets.items():
        n_anat, n_mirr = 0, 0
        for s in items:
            meta = s["meta"] if "meta" in s else s
            kps = meta.get("gt_kps", {})
            if not all(
                k in kps for k in ("nose", "tail_base", "left_ear", "right_ear")
            ):
                continue
            vx = float(kps["nose"][0]) - float(kps["tail_base"][0])
            vy = float(kps["nose"][1]) - float(kps["tail_base"][1])
            ex = float(kps["left_ear"][0]) - float(kps["right_ear"][0])
            ey = float(kps["left_ear"][1]) - float(kps["right_ear"][1])
            if math.hypot(vx, vy) < 6.0 or math.hypot(ex, ey) < 2.0:
                continue
            # Image coordinates (+x right, +y down): anatomical left ear has cross(v, e_L-e_R) < 0
            cross = vx * ey - vy * ex
            if cross < 0.0:
                n_anat += 1
            else:
                n_mirr += 1
        tot = n_anat + n_mirr
        out[dname] = {
            "n_checked": tot,
            "anatomical_pct": round(100.0 * n_anat / max(1, tot), 1),
            "viewer_mirrored_pct": round(100.0 * n_mirr / max(1, tot), 1),
            "dominant_convention": "anatomical" if n_anat >= n_mirr else "calms21",
        }
    return out


def _eval_method_on_real_pose_samples(
    samples: Sequence[Dict[str, Any]],
    pred_fn: Callable[[np.ndarray, np.ndarray, str], Dict[str, Any]],
    reset_fn: Callable[[], None],
    *,
    cluster_key: str,
    group_key: str,
    macro_cluster_key: Optional[str] = None,
    strain_key: Optional[str] = None,
) -> Dict[str, Any]:
    pck20s, pck10s, p50ns, p50pxs, pols, chirs, folds, u_raws, u_oris, mss = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    min_j_fg_list, min_j_grid_list = [], []
    clusters = []
    by_group: Dict[str, List[float]] = {}
    by_strain: Dict[str, List[float]] = {}
    per_kp_pck20: Dict[str, List[float]] = {k: [] for k in KP7_NAMES}
    per_kp_pck10: Dict[str, List[float]] = {k: [] for k in KP7_NAMES}
    imp_res22_pcks: List[float] = []
    unimp_int22_pcks: List[float] = []
    imp_frame44_pcks: List[float] = []
    raw_rows: List[Dict[str, Any]] = []

    for i, s in enumerate(samples):
        rgb = np.asarray(s["rgb_crop"], dtype=np.uint8)
        msk = np.asarray(s["mask_crop"], dtype=bool)
        ox0, oy0, _, _ = [int(v) for v in s["crop_bbox"]]
        meta = s["meta"]
        reset_fn()
        res = pred_fn(rgb, msk, "top")
        sc = _score_real_pose_instance(
            res["probs"], msk, (ox0, oy0), meta["gt_kps"], float(meta["body_len"])
        )
        pck20s.append(sc["pck020"])
        pck10s.append(sc["pck010"])
        p50ns.append(sc["p50_norm"])
        p50pxs.append(sc["p50_px"])
        for kname, en in sc["kp_err_norm"].items():
            if kname in per_kp_pck20:
                per_kp_pck20[kname].append(1.0 if en <= 0.20 else 0.0)
                per_kp_pck10[kname].append(1.0 if en <= 0.10 else 0.0)
        if sc["pol_checked"]:
            pols.append(1.0 if sc["pol_ok"] else 0.0)
        if sc["chir_checked"]:
            chirs.append(1.0 if sc["chir_ok"] else 0.0)
        if res["fold"] is not None:
            folds.append(float(res["fold"]))
        if res.get("min_jac_fg") is not None:
            min_j_fg_list.append(float(res["min_jac_fg"]))
        if res.get("min_jac_grid") is not None:
            min_j_grid_list.append(float(res["min_jac_grid"]))
        u_raws.append(float(res["u_raw"]))
        u_oris.append(float(res["u_ori"]))
        mss.append(float(res["ms"]))
        cid = str(meta.get(cluster_key, f"c_{i}"))
        mcid = str(meta.get(macro_cluster_key or group_key, cid))
        clusters.append(cid)
        by_group.setdefault(str(meta.get(group_key, "all")), []).append(sc["pck020"])
        if strain_key is not None:
            by_strain.setdefault(str(meta.get(strain_key, "unknown")), []).append(
                sc["pck020"]
            )
        if meta.get("implanted_resident_verified"):
            imp_res22_pcks.append(sc["pck020"])
        if meta.get("unimplanted_intruder_paired"):
            unimp_int22_pcks.append(sc["pck020"])
        if meta.get("visual_implant_frame_positive"):
            imp_frame44_pcks.append(sc["pck020"])
        raw_rows.append(
            {
                "cluster_id": cid,
                "macro_cluster_id": mcid,
                "pck020": round(sc["pck020"], 5),
                "pol_checked": sc["pol_checked"],
                "pol_ok": sc["pol_ok"],
            }
        )

    ci = cluster_bootstrap_ci(pck20s, clusters, n_boot=2000, seed=2026)
    sel_raw = compute_selective_miou_curve(u_raws, pck20s)
    sel_ori = compute_selective_miou_curve(u_oris, pck20s)
    macro_group_mean = (
        round(float(np.mean([float(np.mean(v)) for v in by_group.values()])), 4)
        if by_group
        else None
    )
    return {
        "pck020": round(float(np.mean(pck20s)), 4),
        "pck020_ci95": [round(ci["ci_lo"], 4), round(ci["ci_hi"], 4)],
        "pck020_macro_group": macro_group_mean,
        "pck010": round(float(np.mean(pck10s)), 4),
        "pose_p50_norm": round(float(np.median(p50ns)), 4),
        "pose_p50_px": round(float(np.median(p50pxs)), 2),
        "per_kp_pck020": {
            k: round(float(np.mean(v)), 4) for k, v in per_kp_pck20.items() if v
        },
        "per_kp_pck010": {
            k: round(float(np.mean(v)), 4) for k, v in per_kp_pck10.items() if v
        },
        "polarity": round(float(np.mean(pols)), 4) if pols else None,
        "polarity_n": len(pols),
        "chirality": round(float(np.mean(chirs)), 4) if chirs else None,
        "fold_pct": round(float(np.mean(folds)) * 100.0, 4) if folds else None,
        "min_jac_fg": round(float(np.min(min_j_fg_list)), 4) if min_j_fg_list else None,
        "min_jac_grid": round(float(np.min(min_j_grid_list)), 4)
        if min_j_grid_list
        else None,
        "frac_jac_le_005_fg": round(
            float(np.mean([1.0 if v <= 0.05 else 0.0 for v in min_j_fg_list])), 4
        )
        if min_j_fg_list
        else None,
        "auroc_raw": round(float(a), 4)
        if (a := compute_failure_detection_auroc(u_raws, pck20s)) is not None
        else None,
        "auroc_ori": round(float(a), 4)
        if (a := compute_failure_detection_auroc(u_oris, pck20s)) is not None
        else None,
        "auroc_fixed050_raw": round(float(a), 4)
        if (
            a := compute_fixed_threshold_failure_auroc(
                u_raws, pck20s, failure_threshold=0.50
            )
        )
        is not None
        else None,
        "auroc_fixed050_ori": round(float(a), 4)
        if (
            a := compute_fixed_threshold_failure_auroc(
                u_oris, pck20s, failure_threshold=0.50
            )
        )
        is not None
        else None,
        "aurc_raw": round(float(a), 4)
        if (a := compute_risk_coverage_aurc(u_raws, pck20s)) is not None
        else None,
        "aurc_ori": round(float(a), 4)
        if (a := compute_risk_coverage_aurc(u_oris, pck20s)) is not None
        else None,
        "selective_raw": {str(k): round(v, 4) for k, v in sel_raw.items()},
        "selective_ori": {str(k): round(v, 4) for k, v in sel_ori.items()},
        "ms_per_inst": round(float(np.mean(mss)), 2),
        "n_items": len(pck20s),
        "n_clusters": ci["n_clusters"],
        "by_group": {
            k: round(float(np.mean(v)), 4) for k, v in sorted(by_group.items())
        },
        "by_strain": {
            k: round(float(np.mean(v)), 4) for k, v in sorted(by_strain.items())
        },
        "implanted_resident_22_pck020": round(float(np.mean(imp_res22_pcks)), 4)
        if imp_res22_pcks
        else None,
        "implanted_resident_22_n": len(imp_res22_pcks),
        "unimplanted_intruder_22_pck020": round(float(np.mean(unimp_int22_pcks)), 4)
        if unimp_int22_pcks
        else None,
        "unimplanted_intruder_22_n": len(unimp_int22_pcks),
        "visual_implant_frame44_pck020": round(float(np.mean(imp_frame44_pcks)), 4)
        if imp_frame44_pcks
        else None,
        "visual_implant_frame44_n": len(imp_frame44_pcks),
        "_raw": raw_rows,
    }


def _aggregate_seed_real(seed_dicts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    base = {k: v for k, v in seed_dicts[0].items() if k != "_raw"}
    # 3-seed-averaged per-instance cluster CI
    if all("_raw" in d for d in seed_dicts):
        avg_raw = average_raw_across_seeds([d["_raw"] for d in seed_dicts], "pck020")
        ci3 = cluster_bootstrap_ci(
            [r["pck020"] for r in avg_raw],
            [r["cluster_id"] for r in avg_raw],
            n_boot=2000,
            seed=2026,
        )
        base["pck020_ci95"] = [round(ci3["ci_lo"], 4), round(ci3["ci_hi"], 4)]
    for mk in (
        "pck020",
        "pck020_macro_group",
        "pck010",
        "pose_p50_norm",
        "pose_p50_px",
        "polarity",
        "chirality",
        "fold_pct",
        "auroc_raw",
        "auroc_ori",
        "auroc_fixed050_raw",
        "auroc_fixed050_ori",
        "aurc_raw",
        "aurc_ori",
        "implanted_resident_22_pck020",
        "unimplanted_intruder_22_pck020",
        "visual_implant_frame44_pck020",
    ):
        vals = [d[mk] for d in seed_dicts if d.get(mk) is not None]
        if vals:
            s = mean_sd_ddof1(vals)
            base[f"{mk}_mean"] = round(s["mean"], 4)
            base[f"{mk}_sd"] = round(s["sd"], 4)
            if mk in base:
                base[mk] = base[f"{mk}_mean"]
    if any(d.get("min_jac_fg") is not None for d in seed_dicts):
        base["min_jac_fg"] = round(
            float(
                min(
                    d["min_jac_fg"]
                    for d in seed_dicts
                    if d.get("min_jac_fg") is not None
                )
            ),
            4,
        )
    if any(d.get("min_jac_grid") is not None for d in seed_dicts):
        base["min_jac_grid"] = round(
            float(
                min(
                    d["min_jac_grid"]
                    for d in seed_dicts
                    if d.get("min_jac_grid") is not None
                )
            ),
            4,
        )
    if any(d.get("frac_jac_le_005_fg") is not None for d in seed_dicts):
        base["frac_jac_le_005_fg"] = round(
            float(
                np.mean(
                    [
                        d["frac_jac_le_005_fg"]
                        for d in seed_dicts
                        if d.get("frac_jac_le_005_fg") is not None
                    ]
                )
            ),
            4,
        )
    for dkey in ("by_group", "by_strain", "per_kp_pck020", "per_kp_pck010"):
        keys = list(seed_dicts[0].get(dkey, {}).keys())
        base[dkey] = {
            k: round(
                float(np.mean([d[dkey][k] for d in seed_dicts if k in d[dkey]])), 4
            )
            for k in keys
        }
    base["seed_pck020"] = [round(d["pck020"], 4) for d in seed_dicts]
    return base


def run_stage3() -> Dict[str, Any]:
    stage_json = OUT_ROOT / "stage3_real_multilab.json"
    if stage_json.is_file():
        print("[Stage 3] Using cached stage3_real_multilab.json", flush=True)
        return json.loads(stage_json.read_text(encoding="utf-8"))

    print(
        "=== STAGE 3: Multi-Institution External Real-World Validation (0 Real Labels) ===",
        flush=True,
    )
    mars_samples = load_mars_eval_400_samples()
    tvm_samples = safe_torch_load(
        CACHE_ROOT / "cache_tvm5k_test.pt", map_location="cpu"
    )["samples"]
    tri_samples = safe_torch_load(
        CACHE_ROOT / "cache_trimouse_eval.pt", map_location="cpu"
    )["samples"]
    calms_data = safe_torch_load(
        CACHE_ROOT / "cache_calms21_temporal.pt", map_location="cpu"
    )

    # Assign temporal-block clusters on MARS (split whenever frame_index gap > 90 frames = ~3 s)
    uniq_mars_frames = sorted({int(s["meta"]["frame_index"]) for s in mars_samples})
    frame_to_block: Dict[int, str] = {}
    blk_id = 0
    for fi_i, fidx in enumerate(uniq_mars_frames):
        if fi_i > 0 and (fidx - uniq_mars_frames[fi_i - 1]) > 90:
            blk_id += 1
        frame_to_block[fidx] = f"mars_blk_{blk_id:03d}"
    for s in mars_samples:
        s["meta"]["temporal_block"] = frame_to_block[int(s["meta"]["frame_index"])]

    # Add frame-level cluster keys & collect TVM5K 13-subdataset metadata
    tvm_sub_info: Dict[str, Dict[str, Any]] = {}
    for i, s in enumerate(tvm_samples):
        s["meta"]["frame_cluster"] = str(s["meta"].get("image_id", f"tvm_{i}"))
        ds = str(s["meta"].get("source_dataset", "unknown"))
        rec = tvm_sub_info.setdefault(ds, {"n": 0, "body_lens": [], "kps": set()})
        rec["n"] += 1
        rec["body_lens"].append(float(s["meta"]["body_len"]))
        rec["kps"].update(s["meta"].get("gt_kps", {}).keys())
    tvm_sub_summary = {
        ds: {
            "n": int(v["n"]),
            "median_body_len_px": round(float(np.median(v["body_lens"])), 1),
            "n_keypoints": len(v["kps"]),
            "keypoints": sorted(v["kps"]),
        }
        for ds, v in sorted(tvm_sub_info.items())
    }
    for i, s in enumerate(tri_samples):
        s["meta"]["frame_cluster"] = (
            f"{s['meta'].get('video', 'v')}_{s['meta'].get('file_name', i)}"
        )

    # Empirical chirality audit across all 4 real benchmarks (stored directly in JSON!)
    calms_flat = [
        {"meta": m_item["meta"]}
        for ep in calms_data["episodes"]
        for fr in ep["frames"]
        for m_item in fr["mice"]
    ]
    chirality_audit = _compute_chirality_audit(
        {
            "mars_400": mars_samples,
            "tvm5k_13subdatasets": tvm_samples,
            "trimouse_8vids": tri_samples,
            "calms21_3eps": calms_flat,
        }
    )

    out: Dict[str, Any] = {
        "counts": {
            "mars_400": len(mars_samples),
            "mars_temporal_blocks": len(set(frame_to_block.values())),
            "mars_implanted_residents_22": sum(
                1 for s in mars_samples if s["meta"].get("implanted_resident_verified")
            ),
            "mars_unimplanted_intruders_22": sum(
                1 for s in mars_samples if s["meta"].get("unimplanted_intruder_paired")
            ),
            "tvm5k_13labs": len(tvm_samples),
            "trimouse_8vids": len(tri_samples),
            "tvm5k_labs": sorted(
                {str(s["meta"].get("source_dataset", "")) for s in tvm_samples}
            ),
            "trimouse_videos": sorted(
                {str(s["meta"].get("video", "")) for s in tri_samples}
            ),
        },
        "tvm5k_subdataset_info": tvm_sub_summary,
        "chirality_audit": chirality_audit,
        "mars_400": {},
        "tvm5k_13labs": {},
        "trimouse_8vids": {},
        "paired_tests": {},
    }

    raw_mars: Dict[str, List[Dict[str, Any]]] = {}
    raw_tvm: Dict[str, List[Dict[str, Any]]] = {}
    raw_tri: Dict[str, List[Dict[str, Any]]] = {}

    # 1. Precompute deterministic ANTs SyN+ v2 (with Barrier) caches once across all 973 real mice
    print(
        "  [Stage 3] Caching deterministic ANTs SyN+ v2 across MARS + TVM5K + TriMouse...",
        flush=True,
    )
    syn_cache_mars = _precompute_syn_cache(
        mars_samples, syn_barrier=True, is_real_pose=True
    )
    syn_cache_tvm = _precompute_syn_cache(
        tvm_samples, syn_barrier=True, is_real_pose=True
    )
    syn_cache_tri = _precompute_syn_cache(
        tri_samples, syn_barrier=True, is_real_pose=True
    )

    def _eval_syn_real_from_cache(
        samples: Sequence[Dict[str, Any]],
        scache: Sequence[Dict[str, Any]],
        *,
        cluster_key: str,
        group_key: str,
        macro_cluster_key: Optional[str] = None,
        strain_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        cur = {"i": 0}

        def _p(rgb: np.ndarray, mask: np.ndarray, _v: str) -> Dict[str, Any]:
            c = scache[cur["i"]]
            cur["i"] += 1
            m_b = np.asarray(mask, dtype=bool)
            fp = _resize_probs_to_bbox(c["work_probs"], c["crop"].crop_bbox, m_b)
            u_r = compute_foreground_entropy_uncertainty(
                c["work_probs"], c["crop"].work_mask
            )
            u_o = compute_orientation_aware_uncertainty(
                c["work_probs"],
                c["crop"].work_mask,
                polarity_margin=c["pol_margin"],
                sil_dice=c["sil_dice"],
            )
            return {
                "probs": fp,
                "fold": c["fold"],
                "u_raw": u_r,
                "u_ori": u_o,
                "pol_margin": c["pol_margin"],
                "sil_dice": c["sil_dice"],
                "ms": c["ms"],
            }

        return _eval_method_on_real_pose_samples(
            samples,
            _p,
            lambda: None,
            cluster_key=cluster_key,
            group_key=group_key,
            macro_cluster_key=macro_cluster_key,
            strain_key=strain_key,
        )

    r_m = _eval_syn_real_from_cache(
        mars_samples,
        syn_cache_mars,
        cluster_key="frame_id",
        group_key="regime",
        macro_cluster_key="temporal_block",
        strain_key="mouse_strain",
    )
    r_t = _eval_syn_real_from_cache(
        tvm_samples,
        syn_cache_tvm,
        cluster_key="frame_cluster",
        group_key="source_dataset",
        macro_cluster_key="source_dataset",
    )
    r_r = _eval_syn_real_from_cache(
        tri_samples,
        syn_cache_tri,
        cluster_key="frame_cluster",
        group_key="video",
        macro_cluster_key="video",
    )
    out["mars_400"]["ants_syn_v2"] = {k: v for k, v in r_m.items() if k != "_raw"}
    out["tvm5k_13labs"]["ants_syn_v2"] = {k: v for k, v in r_t.items() if k != "_raw"}
    out["trimouse_8vids"]["ants_syn_v2"] = {k: v for k, v in r_r.items() if k != "_raw"}
    raw_mars["ants_syn_v2"] = average_raw_across_seeds([r_m["_raw"]], "pck020")
    raw_tvm["ants_syn_v2"] = average_raw_across_seeds([r_t["_raw"]], "pck020")
    raw_tri["ants_syn_v2"] = average_raw_across_seeds([r_r["_raw"]], "pck020")

    # ANTs SyN+ v2 No-Barrier ablation (shows real folding without barrier!)
    print(
        "  [Stage 3] Evaluating ants_syn_no_barrier on MARS + TVM5K + TriMouse...",
        flush=True,
    )
    nb_fn, nb_rst = make_predictor_fn("ants_syn", syn_barrier=False)
    nb_m = _eval_method_on_real_pose_samples(
        mars_samples,
        nb_fn,
        nb_rst,
        cluster_key="frame_id",
        group_key="regime",
        macro_cluster_key="temporal_block",
        strain_key="mouse_strain",
    )
    nb_t = _eval_method_on_real_pose_samples(
        tvm_samples,
        nb_fn,
        nb_rst,
        cluster_key="frame_cluster",
        group_key="source_dataset",
        macro_cluster_key="source_dataset",
    )
    nb_r = _eval_method_on_real_pose_samples(
        tri_samples,
        nb_fn,
        nb_rst,
        cluster_key="frame_cluster",
        group_key="video",
        macro_cluster_key="video",
    )
    out["mars_400"]["ants_syn_no_barrier"] = {
        k: v for k, v in nb_m.items() if k != "_raw"
    }
    out["tvm5k_13labs"]["ants_syn_no_barrier"] = {
        k: v for k, v in nb_t.items() if k != "_raw"
    }
    out["trimouse_8vids"]["ants_syn_no_barrier"] = {
        k: v for k, v in nb_r.items() if k != "_raw"
    }

    # 2. ALL 3-Seed Models on all 3 External Real Benchmarks (ZERO '--' gaps across Tables 2 & 3!)
    real_specs = [
        ("v3_ellipsoid", "morphnet", False, False, ".pt"),
        ("v3_ellipsoid_zoom", "morphnet", True, False, ".pt"),
        ("v4_ellipsoid_inv", "morphnet", False, False, ".pt"),
        ("v4_mujoco_blender", "morphnet", False, False, ".pt"),
        ("v4_dtv4", "morphnet", False, False, ".pt"),
        ("v4_mujoco_dtv4", "morphnet", False, False, ".pt"),
        ("v4_unified", "morphnet", False, False, ".pt"),
        ("v4_unified_onnx", "morphnet", False, False, ".onnx"),
        ("v4_unified_zoom", "morphnet", True, False, ".pt"),
        ("v4_abl_svf_only", "morphnet", False, False, ".pt"),
        ("v4_abl_direct_only", "morphnet", False, False, ".pt"),
        ("v4_abl_direct_no_svf", "morphnet", False, False, ".pt"),
        ("v4_abl_no_jac", "morphnet", False, False, ".pt"),
        ("v4_abl_no_cov", "morphnet", False, False, ".pt"),
        ("v4_abl_no_diffeo_cov", "morphnet", False, False, ".pt"),
        ("sup_raw4_262k_n200", "raw4_unet", False, False, ".pt"),
        ("sup_raw4_149m_aug_n200", "raw4_unet", False, False, ".pt"),
        ("sup_matched8_n200", "matched8_unet", False, False, ".pt"),
        ("sup_matched8_unified_n480", "matched8_unet", False, True, ".pt"),
        ("v4_ft_replay_n25", "morphnet", False, False, ".pt"),
        ("v4_ft_replay_n200", "morphnet", False, False, ".pt"),
        ("v4_ft_noreplay_n200", "morphnet", False, False, ".pt"),
    ]

    for method_name, kind, use_zoom, use_cues, ext in real_specs:
        if method_name in ("v4_unified_zoom", "v4_unified_onnx"):
            ckpt_base = "v4_unified"
        elif method_name == "v3_ellipsoid_zoom":
            ckpt_base = "v3_ellipsoid"
        elif method_name == "sup_matched8_n200":
            ckpt_base = "sup_matched8_canon_262k_n200"
        else:
            ckpt_base = method_name
        print(
            f"  [Stage 3] Evaluating {method_name} (3 seeds, zoom={use_zoom}, ext={ext}) on 973 real mice...",
            flush=True,
        )
        m_s, t_s, r_s = [], [], []
        for s in SEEDS:
            cp = CKPT_DIR / f"{ckpt_base}_s{s}{ext}"
            fn, rst = make_predictor_fn(
                kind,
                ckpt_path=cp,
                dual_scale_trunk_zoom=use_zoom,
                use_orientation_cues=use_cues,
            )
            m_s.append(
                _eval_method_on_real_pose_samples(
                    mars_samples,
                    fn,
                    rst,
                    cluster_key="frame_id",
                    group_key="regime",
                    macro_cluster_key="temporal_block",
                    strain_key="mouse_strain",
                )
            )
            t_s.append(
                _eval_method_on_real_pose_samples(
                    tvm_samples,
                    fn,
                    rst,
                    cluster_key="frame_cluster",
                    group_key="source_dataset",
                    macro_cluster_key="source_dataset",
                )
            )
            r_s.append(
                _eval_method_on_real_pose_samples(
                    tri_samples,
                    fn,
                    rst,
                    cluster_key="frame_cluster",
                    group_key="video",
                    macro_cluster_key="video",
                )
            )
        raw_mars[method_name] = average_raw_across_seeds(
            [d["_raw"] for d in m_s], "pck020"
        )
        raw_tvm[method_name] = average_raw_across_seeds(
            [d["_raw"] for d in t_s], "pck020"
        )
        raw_tri[method_name] = average_raw_across_seeds(
            [d["_raw"] for d in r_s], "pck020"
        )
        out["mars_400"][method_name] = _aggregate_seed_real(m_s)
        out["tvm5k_13labs"][method_name] = _aggregate_seed_real(t_s)
        out["trimouse_8vids"][method_name] = _aggregate_seed_real(r_s)

    # Pure Zero-Shot Hybrid variants (3 seeds, matched beta=0.45, cached ANTs SyN+ v2!)
    for h_tag, h_pool, nn_base in (
        ("hybrid_v2_bayesian", "moe", "v4_unified"),
        ("hybrid_v2_linear", "linear", "v4_unified"),
        ("hybrid_v2_logop", "log_opinion", "v4_unified"),
        ("hybrid_v2_mujoco", "moe", "v4_mujoco_blender"),
    ):
        print(
            f"  [Stage 3] Evaluating pure zero-shot {h_tag} (3 seeds) on 973 real mice...",
            flush=True,
        )
        m_s, t_s, r_s = [], [], []
        for s in SEEDS:
            cp = CKPT_DIR / f"{nn_base}_s{s}.pt"
            fn_m, rst_m = _make_cached_hybrid_fn(syn_cache_mars, cp, hybrid_pool=h_pool)
            fn_t, rst_t = _make_cached_hybrid_fn(syn_cache_tvm, cp, hybrid_pool=h_pool)
            fn_r, rst_r = _make_cached_hybrid_fn(syn_cache_tri, cp, hybrid_pool=h_pool)
            m_s.append(
                _eval_method_on_real_pose_samples(
                    mars_samples,
                    fn_m,
                    rst_m,
                    cluster_key="frame_id",
                    group_key="regime",
                    macro_cluster_key="temporal_block",
                    strain_key="mouse_strain",
                )
            )
            t_s.append(
                _eval_method_on_real_pose_samples(
                    tvm_samples,
                    fn_t,
                    rst_t,
                    cluster_key="frame_cluster",
                    group_key="source_dataset",
                    macro_cluster_key="source_dataset",
                )
            )
            r_s.append(
                _eval_method_on_real_pose_samples(
                    tri_samples,
                    fn_r,
                    rst_r,
                    cluster_key="frame_cluster",
                    group_key="video",
                    macro_cluster_key="video",
                )
            )
        raw_mars[h_tag] = average_raw_across_seeds([d["_raw"] for d in m_s], "pck020")
        raw_tvm[h_tag] = average_raw_across_seeds([d["_raw"] for d in t_s], "pck020")
        raw_tri[h_tag] = average_raw_across_seeds([d["_raw"] for d in r_s], "pck020")
        out["mars_400"][h_tag] = _aggregate_seed_real(m_s)
        out["tvm5k_13labs"][h_tag] = _aggregate_seed_real(t_s)
        out["trimouse_8vids"][h_tag] = _aggregate_seed_real(r_s)

    # Pre-specified 3-seed-averaged paired cluster tests (BOTH macro lab/video/block AND frame-conditional!)
    def _paired_real_family(
        raw_map: Mapping[str, List[Dict[str, Any]]],
        ref_key: str,
        comp_keys: Sequence[str],
        *,
        cluster_field: str = "cluster_id",
    ) -> List[Dict[str, Any]]:
        ref = raw_map[ref_key]
        cids = [r[cluster_field] for r in ref]
        va = [r["pck020"] for r in ref]
        rows, raw_ps, raw_pol_ps = [], [], []
        for ck in comp_keys:
            if ck not in raw_map:
                continue
            comp = raw_map[ck]
            vb = [r["pck020"] for r in comp]
            res = paired_cluster_wilcoxon(va, vb, cids, n_boot=2000, seed=2026)
            n_s = min(
                len(ref[0].get("seed_scores", [])), len(comp[0].get("seed_scores", []))
            )
            s_deltas = [
                round(
                    float(
                        np.mean(
                            [
                                ra["seed_scores"][si] - rb["seed_scores"][si]
                                for ra, rb in zip(ref, comp)
                            ]
                        )
                    ),
                    5,
                )
                for si in range(n_s)
            ]
            pa, pb, pcids = [], [], []
            for ra, rb in zip(ref, comp):
                if ra["pol_checked"] and rb["pol_checked"]:
                    pa.append(float(ra["pol_rate"]))
                    pb.append(float(rb["pol_rate"]))
                    pcids.append(ra[cluster_field])
            pol_res = paired_cluster_polarity_test(pa, pb, pcids)
            raw_ps.append(res["p_unadj"])
            raw_pol_ps.append(pol_res["p_pol_unadj"])
            rows.append(
                {
                    "reference": ref_key,
                    "comparator": ck,
                    **res,
                    **pol_res,
                    "seed_deltas": s_deltas,
                }
            )
        for row, ph, pol_h in zip(
            rows, holm_bonferroni_adjust(raw_ps), holm_bonferroni_adjust(raw_pol_ps)
        ):
            row["p_holm"] = ph
            row["p_pol_holm"] = pol_h
            row["significant"] = bool(ph < 0.05)
        return rows

    comps_real = [
        "ants_syn_v2",
        "v3_ellipsoid",
        "v4_mujoco_blender",
        "v4_unified_zoom",
        "v4_unified",
        "v4_abl_direct_no_svf",
        "v4_abl_no_diffeo_cov",
        "sup_raw4_262k_n200",
        "sup_raw4_149m_aug_n200",
        "sup_matched8_n200",
        "sup_matched8_unified_n480",
    ]
    comps_tvm_tri = [c for c in comps_real if c != "v4_unified"] + [
        "hybrid_v2_bayesian"
    ]

    # Frame-level conditional families
    out["paired_tests"]["mars_vs_hybrid"] = _paired_real_family(
        raw_mars, "hybrid_v2_bayesian", comps_real, cluster_field="cluster_id"
    )
    out["paired_tests"]["mars_vs_v4_unified"] = _paired_real_family(
        raw_mars, "v4_unified", comps_tvm_tri, cluster_field="cluster_id"
    )
    out["paired_tests"]["tvm5k_vs_v4_unified"] = _paired_real_family(
        raw_tvm, "v4_unified", comps_tvm_tri, cluster_field="cluster_id"
    )
    out["paired_tests"]["trimouse_vs_v4_unified"] = _paired_real_family(
        raw_tri, "v4_unified", comps_tvm_tri, cluster_field="cluster_id"
    )
    # Macro independent-unit families (temporal blocks on MARS, 13 sub-datasets on TVM5K, 8 videos on TriMouse)
    out["paired_tests"]["mars_vs_hybrid_block"] = _paired_real_family(
        raw_mars, "hybrid_v2_bayesian", comps_real, cluster_field="macro_cluster_id"
    )
    out["paired_tests"]["mars_vs_v4_unified_block"] = _paired_real_family(
        raw_mars, "v4_unified", comps_tvm_tri, cluster_field="macro_cluster_id"
    )
    out["paired_tests"]["tvm5k_vs_v4_unified_lab13"] = _paired_real_family(
        raw_tvm, "v4_unified", comps_tvm_tri, cluster_field="macro_cluster_id"
    )
    out["paired_tests"]["trimouse_vs_v4_unified_vid8"] = _paired_real_family(
        raw_tri, "v4_unified", comps_tvm_tri, cluster_field="macro_cluster_id"
    )

    atomic_write_json(stage_json, out, indent=2)
    print(f"[Stage 3] Complete -> {stage_json}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Stage 4: CalMS21 Temporal Lock, Sturman OFT Ethology, Rat v2 Cross-Species, CPU HW
# ---------------------------------------------------------------------------


def _eval_calms21_temporal_multiseed(ckpt_paths: Sequence[Path]) -> Dict[str, Any]:
    """3-seed CalMS21 comparison: Single-Frame i.i.d. vs Causal Online vs Bidirectional Lock."""
    data = safe_torch_load(CACHE_ROOT / "cache_calms21_temporal.pt", map_location="cpu")
    seed_runs: List[Dict[str, Any]] = [_eval_calms21_temporal(cp) for cp in ckpt_paths]
    mode_names = ("single_frame_iid", "causal_online", "bidirectional_lock")

    agg_modes: Dict[str, Any] = {}
    for mk in mode_names:
        pck_s = mean_sd_ddof1([sr["modes"][mk]["pck020"] for sr in seed_runs])
        pol_s = mean_sd_ddof1([sr["modes"][mk]["polarity"] for sr in seed_runs])
        chir_s = mean_sd_ddof1([sr["modes"][mk]["chirality"] for sr in seed_runs])
        agg_modes[mk] = {
            "pck020": round(pck_s["mean"], 4),
            "pck020_mean": round(pck_s["mean"], 4),
            "pck020_sd": round(pck_s["sd"], 4),
            "polarity": round(pol_s["mean"], 4),
            "polarity_mean": round(pol_s["mean"], 4),
            "polarity_sd": round(pol_s["sd"], 4),
            "chirality": round(chir_s["mean"], 4),
            "chirality_mean": round(chir_s["mean"], 4),
            "chirality_sd": round(chir_s["sd"], 4),
            "seed_pck020": [round(sr["modes"][mk]["pck020"], 4) for sr in seed_runs],
            "seed_polarity": [
                round(sr["modes"][mk]["polarity"], 4) for sr in seed_runs
            ],
        }

    # Paired 3-seed-averaged block bootstrap (10-frame contiguous blocks per episode)
    paired_calms: Dict[str, Any] = {}
    for ref_m, cmp_m in (
        ("bidirectional_lock", "single_frame_iid"),
        ("bidirectional_lock", "causal_online"),
    ):
        va = [
            float(np.mean([sr["_raw"][ref_m]["pck020"][i] for sr in seed_runs]))
            for i in range(len(seed_runs[0]["_raw"][ref_m]["pck020"]))
        ]
        vb = [
            float(np.mean([sr["_raw"][cmp_m]["pck020"][i] for sr in seed_runs]))
            for i in range(len(seed_runs[0]["_raw"][cmp_m]["pck020"]))
        ]
        pa = [
            float(np.mean([sr["_raw"][ref_m]["pol"][i] for sr in seed_runs]))
            for i in range(len(seed_runs[0]["_raw"][ref_m]["pol"]))
        ]
        pb = [
            float(np.mean([sr["_raw"][cmp_m]["pol"][i] for sr in seed_runs]))
            for i in range(len(seed_runs[0]["_raw"][cmp_m]["pol"]))
        ]
        blks = seed_runs[0]["_raw"][ref_m]["block_ids"]
        pol_blks = seed_runs[0]["_raw"][ref_m]["pol_block_ids"]
        paired_calms[f"{ref_m}_vs_{cmp_m}"] = {
            "pck020": paired_cluster_wilcoxon(va, vb, blks, n_boot=2000, seed=2026),
            "polarity": paired_cluster_wilcoxon(
                pa, pb, pol_blks, n_boot=2000, seed=2026
            ),
        }

    return {
        "n_episodes": len(data["episodes"]),
        "n_instances": seed_runs[0]["n_instances"],
        "n_seeds": len(ckpt_paths),
        "modes": agg_modes,
        "paired_tests": paired_calms,
        "episodes": seed_runs[0]["episodes"],
    }


def _eval_calms21_temporal(ckpt_path: Path) -> Dict[str, Any]:
    """Compare Single-Frame i.i.d. vs Causal Online Temporal vs Bidirectional Polarity Lock."""
    data = safe_torch_load(CACHE_ROOT / "cache_calms21_temporal.pt", map_location="cpu")
    pred_iid = MousePartMorphNetPredictor.from_checkpoint(
        ckpt_path, device="cpu", dual_scale_trunk_zoom=False
    )
    pred_online = MousePartMorphNetPredictor.from_checkpoint(
        ckpt_path, device="cpu", dual_scale_trunk_zoom=False
    )

    modes: Dict[str, Dict[str, List[Any]]] = {
        "single_frame_iid": {
            "pck020": [],
            "pol": [],
            "chir": [],
            "block_ids": [],
            "pol_block_ids": [],
        },
        "causal_online": {
            "pck020": [],
            "pol": [],
            "chir": [],
            "block_ids": [],
            "pol_block_ids": [],
        },
        "bidirectional_lock": {
            "pck020": [],
            "pol": [],
            "chir": [],
            "block_ids": [],
            "pol_block_ids": [],
        },
    }
    ep_summaries: Dict[str, Any] = {}

    for ep in data["episodes"]:
        vid = str(ep["video"])
        pred_online.reset_temporal_state()
        track_seq: Dict[int, List[Dict[str, Any]]] = {}

        for f_ord, fr in enumerate(ep["frames"]):
            blk_id = f"{vid}_b{f_ord // 10}"
            for m_item in fr["mice"]:
                rgb = np.asarray(m_item["rgb_crop"], dtype=np.uint8)
                msk = np.asarray(m_item["mask_crop"], dtype=bool)
                ox0, oy0, _, _ = [int(v) for v in m_item["crop_bbox"]]
                meta = m_item["meta"]
                tid = int(meta.get("track_id", 1))
                gt_kps = meta["gt_kps"]
                blen = float(meta["body_len"])

                pred_iid.reset_temporal_state()
                c_iid, r_iid = pred_iid.predict_instance(rgb, msk, camera_view="top")
                p_iid = _resize_probs_to_bbox(
                    r_iid.work_part_probs, c_iid.crop_bbox, msk
                )
                sc_iid = _score_real_pose_instance(
                    p_iid, msk, (ox0, oy0), gt_kps, blen, chirality="calms21"
                )
                modes["single_frame_iid"]["pck020"].append(sc_iid["pck020"])
                modes["single_frame_iid"]["block_ids"].append(blk_id)
                if sc_iid["pol_checked"]:
                    modes["single_frame_iid"]["pol"].append(
                        1.0 if sc_iid["pol_ok"] else 0.0
                    )
                    modes["single_frame_iid"]["pol_block_ids"].append(blk_id)
                if sc_iid["chir_checked"]:
                    modes["single_frame_iid"]["chir"].append(
                        1.0 if sc_iid["chir_ok"] else 0.0
                    )

                c_on, r_on = pred_online.predict_instance(
                    rgb, msk, instance_label=f"{vid}_t{tid}", camera_view="top"
                )
                p_on = _resize_probs_to_bbox(r_on.work_part_probs, c_on.crop_bbox, msk)
                sc_on = _score_real_pose_instance(
                    p_on, msk, (ox0, oy0), gt_kps, blen, chirality="calms21"
                )
                modes["causal_online"]["pck020"].append(sc_on["pck020"])
                modes["causal_online"]["block_ids"].append(blk_id)
                if sc_on["pol_checked"]:
                    modes["causal_online"]["pol"].append(
                        1.0 if sc_on["pol_ok"] else 0.0
                    )
                    modes["causal_online"]["pol_block_ids"].append(blk_id)
                if sc_on["chir_checked"]:
                    modes["causal_online"]["chir"].append(
                        1.0 if sc_on["chir_ok"] else 0.0
                    )

                u_on = compute_foreground_entropy_uncertainty(
                    r_on.work_part_probs, c_on.work_mask
                )
                track_seq.setdefault(tid, []).append(
                    {
                        "rgb": rgb,
                        "probs": p_on,
                        "mask": msk,
                        "offset": (ox0, oy0),
                        "gt_kps": gt_kps,
                        "blen": blen,
                        "unc": u_on,
                        "pred_kps": sc_on["pred_kps"],
                        "sc_on": sc_on,
                        "block_id": blk_id,
                    }
                )

        for tid, seq in track_seq.items():
            headings = []
            confs = []
            for step in seq:
                pk = step["pred_kps"]
                if "nose" in pk and "tail_base" in pk:
                    vx = pk["nose"][0] - pk["tail_base"][0]
                    vy = pk["nose"][1] - pk["tail_base"][1]
                    nrm = math.hypot(vx, vy)
                    headings.append((vx / nrm, vy / nrm) if nrm > 2.0 else (1.0, 0.0))
                else:
                    headings.append((1.0, 0.0))
                confs.append(max(0.05, 1.0 - float(step["unc"])))
            h_arr = np.asarray(headings, dtype=np.float64)
            w_arr = np.asarray(confs, dtype=np.float64)
            fwd = np.zeros_like(h_arr)
            bwd = np.zeros_like(h_arr)
            fwd[0] = h_arr[0] * w_arr[0]
            for i in range(1, len(seq)):
                fwd[i] = 0.72 * fwd[i - 1] + w_arr[i] * h_arr[i]
            bwd[-1] = h_arr[-1] * w_arr[-1]
            for i in range(len(seq) - 2, -1, -1):
                bwd[i] = 0.72 * bwd[i + 1] + w_arr[i] * h_arr[i]
            cons = fwd + bwd
            for i, step in enumerate(seq):
                cn = math.hypot(float(cons[i, 0]), float(cons[i, 1]))
                if cn > 1e-6:
                    ux, uy = float(cons[i, 0]) / cn, float(cons[i, 1]) / cn
                else:
                    ux, uy = float(h_arr[i, 0]), float(h_arr[i, 1])
                dot = float(h_arr[i, 0] * ux + h_arr[i, 1] * uy)
                if dot < -0.15 and step["unc"] > 0.04:
                    pred_iid.reset_temporal_state()
                    pred_iid._last_heading_by_instance["bidir"] = (ux, uy)
                    c_b, r_b = pred_iid.predict_instance(
                        step["rgb"],
                        step["mask"],
                        instance_label="bidir",
                        velocity_xy=(ux * 25.0, uy * 25.0),
                        camera_view="top",
                    )
                    p_b = _resize_probs_to_bbox(
                        r_b.work_part_probs, c_b.crop_bbox, step["mask"]
                    )
                    sc_b = _score_real_pose_instance(
                        p_b,
                        step["mask"],
                        step["offset"],
                        step["gt_kps"],
                        step["blen"],
                        chirality="calms21",
                    )
                else:
                    sc_b = step["sc_on"]
                modes["bidirectional_lock"]["pck020"].append(sc_b["pck020"])
                modes["bidirectional_lock"]["block_ids"].append(step["block_id"])
                if sc_b["pol_checked"]:
                    modes["bidirectional_lock"]["pol"].append(
                        1.0 if sc_b["pol_ok"] else 0.0
                    )
                    modes["bidirectional_lock"]["pol_block_ids"].append(
                        step["block_id"]
                    )
                if sc_b["chir_checked"]:
                    modes["bidirectional_lock"]["chir"].append(
                        1.0 if sc_b["chir_ok"] else 0.0
                    )
        ep_summaries[vid] = {"n_instances": sum(len(s) for s in track_seq.values())}

    return {
        "n_episodes": len(data["episodes"]),
        "n_instances": len(modes["single_frame_iid"]["pck020"]),
        "modes": {
            mk: {
                "pck020": round(float(np.mean(mv["pck020"])), 4),
                "polarity": round(float(np.mean(mv["pol"])), 4) if mv["pol"] else None,
                "chirality": round(float(np.mean(mv["chir"])), 4)
                if mv["chir"]
                else None,
            }
            for mk, mv in modes.items()
        },
        "episodes": ep_summaries,
        "_raw": modes,
    }


def _eval_sturman_oft_ethology_multiseed(ckpt_paths: Sequence[Path]) -> Dict[str, Any]:
    """3-seed Leave-One-Video-Out 4-class open-field ethology on 8 real Sturman OFT videos.

    Explicitly separates pure anatomical MorphAtlas features (NO arena wall_d leakage)
    from arena-conditioned features (parts_plus_wall, silhouette_only, dlc_only,
    sil_plus_morphatlas, sil_plus_dlc, dlc_plus_morphatlas) and reports all 4 named
    behaviors (Grooming, Supported, Unsupported, Exploring) + video-level LOVO mean +/- SD.
    """
    seed_runs = [_eval_sturman_oft_ethology(cp) for cp in ckpt_paths]
    out: Dict[str, Any] = {
        "n_frames": seed_runs[0]["n_frames"],
        "n_videos": seed_runs[0]["n_videos"],
        "n_seeds": len(ckpt_paths),
        "behaviors": seed_runs[0]["behaviors"],
        "behavior_counts": seed_runs[0]["behavior_counts"],
        "videos": seed_runs[0]["videos"],
        "classifiers": {},
    }
    for clf_name in ("hgb", "logreg"):
        fkeys = [
            k
            for k in seed_runs[0]["classifiers"][clf_name].keys()
            if not k.startswith("p_")
        ]
        clf_agg: Dict[str, Any] = {}
        vid_f1_avg: Dict[str, List[float]] = {}
        uniq_vids = seed_runs[0]["videos"]
        for fk in fkeys:
            avg_per_vid = [
                float(
                    np.mean(
                        [
                            sr["classifiers"][clf_name][fk]["per_video_f1"][v]
                            for sr in seed_runs
                        ]
                    )
                )
                for v in uniq_vids
            ]
            vid_f1_avg[fk] = avg_per_vid
            pm_s = mean_sd_ddof1(
                [sr["classifiers"][clf_name][fk]["pooled_macro_f1"] for sr in seed_runs]
            )
            ba_s = mean_sd_ddof1(
                [sr["classifiers"][clf_name][fk]["pooled_bal_acc"] for sr in seed_runs]
            )
            beh_names = seed_runs[0]["behaviors"]
            per_beh = {
                b: round(
                    float(
                        np.mean(
                            [
                                sr["classifiers"][clf_name][fk]["per_behavior_f1"][b]
                                for sr in seed_runs
                            ]
                        )
                    ),
                    4,
                )
                for b in beh_names
            }
            clf_agg[fk] = {
                "lovo_macro_f1_mean": round(float(np.mean(avg_per_vid)), 4),
                "lovo_macro_f1_sd": round(float(np.std(avg_per_vid, ddof=1)), 4),
                "pooled_macro_f1": round(pm_s["mean"], 4),
                "pooled_macro_f1_seed_sd": round(pm_s["sd"], 4),
                "pooled_bal_acc": round(ba_s["mean"], 4),
                "per_behavior_f1": per_beh,
                "per_video_f1": {
                    v: round(val, 4) for v, val in zip(uniq_vids, avg_per_vid)
                },
            }

        def _wilcoxon_pratt(a_v: Sequence[float], b_v: Sequence[float]) -> float:
            d_v = np.asarray(a_v, dtype=np.float64) - np.asarray(b_v, dtype=np.float64)
            if int(np.sum(np.abs(d_v) > 1e-12)) == 0:
                return 1.0
            try:
                return float(wilcoxon(d_v, zero_method="pratt").pvalue)
            except Exception:
                return float(paired_wilcoxon_p(a_v, b_v))

        p_raws = [
            _wilcoxon_pratt(
                vid_f1_avg["sil_plus_morphatlas"], vid_f1_avg["silhouette_only"]
            ),
            _wilcoxon_pratt(vid_f1_avg["dlc_plus_morphatlas"], vid_f1_avg["dlc_only"]),
            _wilcoxon_pratt(vid_f1_avg["sil_plus_dlc"], vid_f1_avg["dlc_only"]),
            _wilcoxon_pratt(
                vid_f1_avg["parts_plus_wall"], vid_f1_avg["silhouette_only"]
            ),
        ]
        p_hol = holm_bonferroni_adjust(p_raws)
        clf_agg["p_sil_plus_vs_sil"] = round(float(p_raws[0]), 5)
        clf_agg["p_dlc_plus_vs_dlc"] = round(float(p_raws[1]), 5)
        clf_agg["p_sil_dlc_vs_dlc"] = round(float(p_raws[2]), 5)
        clf_agg["p_parts_wall_vs_sil"] = round(float(p_raws[3]), 5)
        clf_agg["p_holm_family"] = {
            "sil_plus_vs_sil": round(float(p_hol[0]), 5),
            "dlc_plus_vs_dlc": round(float(p_hol[1]), 5),
            "sil_dlc_vs_dlc": round(float(p_hol[2]), 5),
            "parts_wall_vs_sil": round(float(p_hol[3]), 5),
        }
        out["classifiers"][clf_name] = clf_agg
    return out


def _eval_sturman_oft_ethology(ckpt_path: Path) -> Dict[str, Any]:
    """Single-seed Leave-One-Video-Out 4-class open-field ethology on 8 real Sturman OFT videos."""
    data = safe_torch_load(
        CACHE_ROOT / "cache_sturman_oft_ethology.pt", map_location="cpu"
    )
    samples = data["samples"]
    pred = MousePartMorphNetPredictor.from_checkpoint(
        ckpt_path, device="cpu", dual_scale_trunk_zoom=False
    )

    X_sil, X_parts_pure, X_parts_wall, X_dlc, y_lbl, vids = [], [], [], [], [], []
    for s in samples:
        rgb = np.asarray(s["rgb_crop"], dtype=np.uint8)
        msk = np.asarray(s["mask_crop"], dtype=bool)
        ox0, oy0, _, _ = [int(v) for v in s["crop_bbox"]]
        meta = s["meta"]
        vids.append(str(meta["video"]))
        y_lbl.append(str(meta["behavior"]))

        ys, xs = np.nonzero(msk)
        area = float(xs.size)
        bw = float(xs.max() - xs.min() + 1) if xs.size else 1.0
        bh = float(ys.max() - ys.min() + 1) if ys.size else 1.0
        aspect = max(bw, bh) / max(1.0, min(bw, bh))
        cnts, _ = cv2.findContours(
            msk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        hull_a = (
            float(cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea))))
            if cnts
            else area
        )
        solidity = area / max(1.0, hull_a)
        cx_f = ox0 + float(xs.mean()) if xs.size else float(ox0)
        cy_f = oy0 + float(ys.mean()) if ys.size else float(oy0)
        corners = meta.get("arena_corners", {})
        if all(k in corners for k in ("tl", "tr", "bl", "br")):
            ax0 = 0.5 * (corners["tl"][0] + corners["bl"][0])
            ax1 = 0.5 * (corners["tr"][0] + corners["br"][0])
            ay0 = 0.5 * (corners["tl"][1] + corners["tr"][1])
            ay1 = 0.5 * (corners["bl"][1] + corners["br"][1])
            aw = max(10.0, ax1 - ax0)
            ah = max(10.0, ay1 - ay0)
            wall_d = min(
                abs(cx_f - ax0) / aw,
                abs(ax1 - cx_f) / aw,
                abs(cy_f - ay0) / ah,
                abs(ay1 - cy_f) / ah,
            )
            nx_c = (cx_f - ax0) / aw
            ny_c = (cy_f - ay0) / ah
        else:
            wall_d, nx_c, ny_c = 0.25, 0.5, 0.5
        sil_feat = [
            area / 10000.0,
            bw / 100.0,
            bh / 100.0,
            aspect,
            solidity,
            wall_d,
            nx_c,
            ny_c,
        ]
        X_sil.append(sil_feat)

        pred.reset_temporal_state()
        c_obj, r_obj = pred.predict_instance(rgb, msk, camera_view="top")
        p_full = _resize_probs_to_bbox(r_obj.work_part_probs, c_obj.crop_bbox, msk)
        pm = np.where(msk, np.argmax(p_full, axis=0) + 1, 0)
        fracs = [float(np.count_nonzero(pm == k)) / max(1.0, area) for k in range(1, 6)]
        mean_p = [
            float(np.mean(p_full[k][msk])) if np.any(msk) else 0.0 for k in range(5)
        ]
        ent = compute_foreground_entropy_uncertainty(p_full, msk)
        h_sel = (pm == 1) | (pm == 2) | (pm == 3)
        t_sel = pm == 4
        if np.any(h_sel) and np.any(t_sel):
            hy, hx = np.nonzero(h_sel)
            ty, tx = np.nonzero(t_sel)
            ht_dist = math.hypot(
                float(hx.mean() - tx.mean()), float(hy.mean() - ty.mean())
            ) / max(1.0, math.sqrt(area))
        else:
            ht_dist = 0.0
        pure_p = (
            fracs
            + mean_p
            + [
                ent,
                ht_dist,
                float(r_obj.metrics.dice_final),
                float(r_obj.metrics.polarity_margin),
            ]
        )
        X_parts_pure.append(pure_p)
        X_parts_wall.append(pure_p + [wall_d])

        dlc = meta.get("dlc_kps", {})

        def _pt(
            name: str,
            _dlc: Mapping[str, Any] = dlc,
            _cx: float = cx_f,
            _cy: float = cy_f,
        ) -> Tuple[float, float]:
            v = _dlc.get(name, (_cx, _cy, 0.0))
            return float(v[0]), float(v[1])

        nose = _pt("nose")
        neck = _pt("neck")
        bc = _pt("bodycentre")
        tb = _pt("tailbase")
        el = _pt("earl")
        er = _pt("earr")
        hl = _pt("hipl")
        hr = _pt("hipr")
        d_nt = max(1.0, math.hypot(nose[0] - tb[0], nose[1] - tb[1]))
        dlc_feat = [
            d_nt / 100.0,
            math.hypot(nose[0] - neck[0], nose[1] - neck[1]) / d_nt,
            math.hypot(neck[0] - bc[0], neck[1] - bc[1]) / d_nt,
            math.hypot(bc[0] - tb[0], bc[1] - tb[1]) / d_nt,
            math.hypot(el[0] - er[0], el[1] - er[1]) / d_nt,
            math.hypot(hl[0] - hr[0], hl[1] - hr[1]) / d_nt,
            wall_d,
        ]
        X_dlc.append(dlc_feat)

    X_sil_a = np.asarray(X_sil, dtype=np.float32)
    X_parts_pure_a = np.asarray(X_parts_pure, dtype=np.float32)
    X_parts_wall_a = np.asarray(X_parts_wall, dtype=np.float32)
    X_dlc_a = np.asarray(X_dlc, dtype=np.float32)
    y_a = np.asarray(y_lbl)
    v_a = np.asarray(vids)
    uniq_vids = sorted(set(vids))
    uniq_behs = sorted(set(y_lbl))
    beh_counts = {b: int(np.sum(y_a == b)) for b in uniq_behs}

    feature_sets = {
        "silhouette_only": X_sil_a,
        "morphatlas_parts_only": X_parts_pure_a,
        "parts_plus_wall": X_parts_wall_a,
        "sil_plus_morphatlas": np.hstack([X_sil_a, X_parts_pure_a]),
        "dlc_only": X_dlc_a,
        "sil_plus_dlc": np.hstack([X_sil_a[:, :5], X_dlc_a]),
        "dlc_plus_morphatlas": np.hstack([X_dlc_a, X_parts_pure_a]),
    }

    res_out: Dict[str, Any] = {
        "n_frames": len(samples),
        "n_videos": len(uniq_vids),
        "behaviors": uniq_behs,
        "behavior_counts": beh_counts,
        "videos": uniq_vids,
        "classifiers": {},
    }
    for clf_name in ("hgb", "logreg"):
        clf_res: Dict[str, Any] = {}
        vid_f1s_map: Dict[str, List[float]] = {}
        for f_name, X_mat in feature_sets.items():
            preds_all = np.empty_like(y_a)
            per_vid_f1 = []
            for v_hold in uniq_vids:
                test_mask = v_a == v_hold
                train_mask = ~test_mask
                if clf_name == "hgb":
                    clf = HistGradientBoostingClassifier(
                        max_depth=4, max_iter=120, learning_rate=0.06, random_state=42
                    )
                else:
                    clf = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(
                            max_iter=1000,
                            C=1.0,
                            class_weight="balanced",
                            random_state=42,
                        ),
                    )
                clf.fit(X_mat[train_mask], y_a[train_mask])
                p_test = clf.predict(X_mat[test_mask])
                preds_all[test_mask] = p_test
                per_vid_f1.append(
                    float(
                        f1_score(
                            y_a[test_mask], p_test, average="macro", zero_division=0
                        )
                    )
                )
            vid_f1s_map[f_name] = per_vid_f1
            per_beh_arr = f1_score(
                y_a, preds_all, labels=uniq_behs, average=None, zero_division=0
            )
            clf_res[f_name] = {
                "pooled_macro_f1": round(
                    float(f1_score(y_a, preds_all, average="macro", zero_division=0)), 4
                ),
                "pooled_bal_acc": round(
                    float(balanced_accuracy_score(y_a, preds_all)), 4
                ),
                "lovo_macro_f1_mean": round(float(np.mean(per_vid_f1)), 4),
                "lovo_macro_f1_sd": round(float(np.std(per_vid_f1, ddof=1)), 4),
                "per_behavior_f1": {
                    b: round(float(v), 4) for b, v in zip(uniq_behs, per_beh_arr)
                },
                "per_video_f1": {v: round(f, 4) for v, f in zip(uniq_vids, per_vid_f1)},
            }
        clf_res["p_sil_plus_vs_sil"] = round(
            paired_wilcoxon_p(
                vid_f1s_map["sil_plus_morphatlas"], vid_f1s_map["silhouette_only"]
            ),
            5,
        )
        clf_res["p_dlc_plus_vs_dlc"] = round(
            paired_wilcoxon_p(
                vid_f1s_map["dlc_plus_morphatlas"], vid_f1s_map["dlc_only"]
            ),
            5,
        )
        res_out["classifiers"][clf_name] = clf_res
    return res_out


def _eval_cross_species_rat_multiseed(ckpt_paths: Sequence[Path]) -> Dict[str, Any]:
    """3-seed zero-shot in-silico transfer to 41-bone LBS Long-Evans Rat v2 (rat-ncap, MIT)."""
    ren = RatV2SkinnedRenderer()
    rat_crops = ren.generate_rat_eval_dataset(
        num_samples=72,
        coats=("black_hooded", "cinnamon", "gray"),
        camera_views=("top", "oblique", "bottom"),
        image_size=(224, 224),
        seed=777,
    )
    rat_items = [
        {
            "id": f"rat_{i:03d}",
            "cluster_id": f"rat_{c.strain}_{i}",
            "rgb": c.rgb,
            "mask": c.binary_mask,
            "gt_map": c.semantic_part_map,
            "camera_view": c.camera_view,
            "strain": c.strain,
            "group": c.scenario,
        }
        for i, c in enumerate(rat_crops)
    ]
    out: Dict[str, Any] = {
        "n_instances": len(rat_items),
        "n_seeds": len(ckpt_paths),
        "asset_attribution": "rat-ncap/rat-ncap (MIT License; Bhattasali et al., 2026)",
        "lbs_joints": ren.num_joints,
        "uv_textures_loaded": sorted(ren.coat_textures.keys()),
        "methods": {},
        "paired_tests": {},
    }
    raw_map: Dict[str, List[Dict[str, Any]]] = {}

    syn_cache_m = _precompute_syn_cache(rat_items, species="mouse", syn_barrier=True)
    syn_cache_r = _precompute_syn_cache(rat_items, species="rat", syn_barrier=True)
    for tag, scache in (
        ("ants_mouse_atlas_0shot", syn_cache_m),
        ("ants_rat_atlas_0shot", syn_cache_r),
    ):
        cur = {"i": 0}

        def _p(
            rgb: np.ndarray, mask: np.ndarray, _v: str, _sc=scache, _c=cur
        ) -> Dict[str, Any]:
            c = _sc[_c["i"]]
            _c["i"] += 1
            m_b = np.asarray(mask, dtype=bool)
            fp = _resize_probs_to_bbox(c["work_probs"], c["crop"].crop_bbox, m_b)
            u_r = compute_foreground_entropy_uncertainty(
                c["work_probs"], c["crop"].work_mask
            )
            u_o = compute_orientation_aware_uncertainty(
                c["work_probs"],
                c["crop"].work_mask,
                polarity_margin=c["pol_margin"],
                sil_dice=c["sil_dice"],
            )
            return {
                "probs": fp,
                "fold": c["fold"],
                "u_raw": u_r,
                "u_ori": u_o,
                "pol_margin": c["pol_margin"],
                "sil_dice": c["sil_dice"],
                "ms": c["ms"],
            }

        r = _eval_method_on_dense_items(rat_items, _p, lambda: None)
        out["methods"][tag] = {k: v for k, v in r.items() if k != "_raw"}
        raw_map[tag] = average_raw_across_seeds([r["_raw"]], "miou")

    for tag, kind, scache in (
        ("morphnet_v4_mouse2rat_0shot", "morphnet", None),
        ("hybrid_v2_mouse_atlas_0shot", "hybrid", syn_cache_m),
        ("hybrid_v2_rat_atlas_0shot", "hybrid", syn_cache_r),
    ):
        seeds_r = []
        for cp in ckpt_paths:
            if kind == "hybrid":
                assert scache is not None
                fn, rst = _make_cached_hybrid_fn(scache, cp, hybrid_pool="moe")
            else:
                fn, rst = make_predictor_fn(
                    "morphnet", ckpt_path=cp, dual_scale_trunk_zoom=False
                )
            seeds_r.append(_eval_method_on_dense_items(rat_items, fn, rst))
        out["methods"][tag] = _aggregate_seed_dense(seeds_r)
        raw_map[tag] = average_raw_across_seeds([d["_raw"] for d in seeds_r], "miou")

    pairs = [
        (
            "hybrid_rat_vs_hybrid_mouse",
            "hybrid_v2_rat_atlas_0shot",
            "hybrid_v2_mouse_atlas_0shot",
        ),
        (
            "hybrid_rat_vs_morphnet",
            "hybrid_v2_rat_atlas_0shot",
            "morphnet_v4_mouse2rat_0shot",
        ),
        (
            "hybrid_rat_vs_ants_mouse",
            "hybrid_v2_rat_atlas_0shot",
            "ants_mouse_atlas_0shot",
        ),
        ("ants_rat_vs_ants_mouse", "ants_rat_atlas_0shot", "ants_mouse_atlas_0shot"),
    ]
    p_raw, p_rows = [], []
    for pname, ka, kb in pairs:
        res = paired_cluster_wilcoxon(
            [r["miou"] for r in raw_map[ka]],
            [r["miou"] for r in raw_map[kb]],
            [r["cluster_id"] for r in raw_map[ka]],
            n_boot=2000,
            seed=2026,
        )
        p_raw.append(res["p_unadj"])
        p_rows.append((pname, res))
    for (pname, res), ph in zip(p_rows, holm_bonferroni_adjust(p_raw)):
        res["p_holm"] = ph
        res["significant"] = bool(ph < 0.05)
        out["paired_tests"][pname] = res
    return out


def _profile_cpu_hardware(
    onnx_path: Path, pt_path: Path, direct_no_svf_onnx: Path
) -> Dict[str, Any]:
    """Comprehensive pure-CPU systems profiling: thread scaling (ONNX & PyTorch, pinned OpenCV),
    Pre/Fwd/Post/Diag breakdown, same-dataset TVM5K-245 Zoom, per-branch Pareto (ANTs/Hybrid/MorphNet),
    bare ORT vs torch-free full-pipeline RSS, Apple SoC telemetry, and MuJoCo render ms/crop."""
    import subprocess
    import onnxruntime as ort
    import mujoco
    from annolid.segmentation.mouse_part_network import _extract_trunk_zoom_mask

    mars_200 = load_mars_eval_400_samples()[:200]
    mars_100 = mars_200[:100]
    tvm_all = safe_torch_load(CACHE_ROOT / "cache_tvm5k_test.pt", map_location="cpu")[
        "samples"
    ]

    def _sysctl(key: str) -> str:
        try:
            return subprocess.check_output(
                ["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except Exception:
            return "unknown"

    cpu_brand = _sysctl("machdep.cpu.brand_string")
    perf_cores = _sysctl("hw.perflevel0.physicalcpu")
    eff_cores = _sysctl("hw.perflevel1.physicalcpu")

    def _summarize_ms(arr: Sequence[float]) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        mean_v = float(np.mean(a))
        return {
            "ms_mean": round(mean_v, 2),
            "ms_sd": round(float(np.std(a, ddof=1)), 2) if a.size >= 2 else 0.0,
            "ms_p50": round(float(np.median(a)), 2),
            "ms_p95": round(float(np.percentile(a, 95)), 2),
            "fps": round(1000.0 / max(1e-6, mean_v), 1),
        }

    prev_cv2_th = cv2.getNumThreads()
    prev_pt_th = torch.get_num_threads()
    cv2.setNumThreads(1)
    _, cfg_ox, meta_ox = load_morph_net_onnx_metadata(onnx_path)
    thread_results: Dict[str, Any] = {}
    pt_thread_results: Dict[str, Any] = {}

    for n_th in (1, 2, 4, 8):
        sess, _, _ = load_morph_net_onnx_session(
            onnx_path, device="cpu", intra_op_num_threads=n_th, inter_op_num_threads=1
        )
        pred_fast = MousePartMorphNetPredictor(
            None,
            device="cpu",
            metadata=meta_ox,
            onnx_session=sess,
            config=cfg_ox,
            dual_scale_trunk_zoom=False,
            compute_diagnostics=False,
            batch_orientations=True,
        )
        pred_diag = MousePartMorphNetPredictor(
            None,
            device="cpu",
            metadata=meta_ox,
            onnx_session=sess,
            config=cfg_ox,
            dual_scale_trunk_zoom=False,
            compute_diagnostics=True,
            batch_orientations=True,
        )
        for s in mars_200[:10]:
            pred_fast.reset_temporal_state()
            pred_fast.predict_instance(s["rgb_crop"], s["mask_crop"], camera_view="top")
            pred_diag.reset_temporal_state()
            pred_diag.predict_instance(s["rgb_crop"], s["mask_crop"], camera_view="top")

        t_fast, t_diag = [], []
        for s in mars_200:
            pred_fast.reset_temporal_state()
            t0 = time.perf_counter()
            pred_fast.predict_instance(s["rgb_crop"], s["mask_crop"], camera_view="top")
            t_fast.append((time.perf_counter() - t0) * 1000.0)
        for s in mars_100:
            pred_diag.reset_temporal_state()
            t0 = time.perf_counter()
            pred_diag.predict_instance(s["rgb_crop"], s["mask_crop"], camera_view="top")
            t_diag.append((time.perf_counter() - t0) * 1000.0)

        thread_results[f"threads_{n_th}"] = {
            "mars200_fast": _summarize_ms(t_fast),
            "mars100_with_gui_diag": _summarize_ms(t_diag),
        }

        torch.set_num_threads(n_th)
        pred_pt = MousePartMorphNetPredictor.from_checkpoint(
            pt_path,
            device="cpu",
            dual_scale_trunk_zoom=False,
            compute_diagnostics=False,
            batch_orientations=True,
        )
        for s in mars_100[:10]:
            pred_pt.reset_temporal_state()
            pred_pt.predict_instance(s["rgb_crop"], s["mask_crop"], camera_view="top")
        t_pt = []
        for s in mars_100:
            pred_pt.reset_temporal_state()
            t0 = time.perf_counter()
            pred_pt.predict_instance(s["rgb_crop"], s["mask_crop"], camera_view="top")
            t_pt.append((time.perf_counter() - t0) * 1000.0)
        pt_thread_results[f"threads_{n_th}"] = _summarize_ms(t_pt)

    # 2. Same-dataset TVM5K-245 Single-Pass vs Dual-Scale Trunk Zoom (4T ONNX, 10 warmups)
    sess_4t, _, _ = load_morph_net_onnx_session(
        onnx_path, device="cpu", intra_op_num_threads=4, inter_op_num_threads=1
    )
    pred_tvm_1p = MousePartMorphNetPredictor(
        None,
        device="cpu",
        metadata=meta_ox,
        onnx_session=sess_4t,
        config=cfg_ox,
        dual_scale_trunk_zoom=False,
        compute_diagnostics=False,
        batch_orientations=True,
    )
    pred_tvm_zm = MousePartMorphNetPredictor(
        None,
        device="cpu",
        metadata=meta_ox,
        onnx_session=sess_4t,
        config=cfg_ox,
        dual_scale_trunk_zoom=True,
        compute_diagnostics=False,
        batch_orientations=True,
    )
    for s in tvm_all[:10]:
        pred_tvm_1p.reset_temporal_state()
        pred_tvm_1p.predict_instance(s["rgb_crop"], s["mask_crop"], camera_view="top")
        pred_tvm_zm.reset_temporal_state()
        pred_tvm_zm.predict_instance(s["rgb_crop"], s["mask_crop"], camera_view="top")

    t_tvm_1p, t_tvm_zm, t_tvm_trig_1p, t_tvm_trig_zm = [], [], [], []
    n_zoom_trig = 0
    for s in tvm_all:
        crop_check = _prepare_instance_crop(
            s["rgb_crop"], s["mask_crop"], crop_size=224, padding_ratio=0.12
        )
        is_trig = bool(
            crop_check is not None
            and _extract_trunk_zoom_mask(crop_check.work_mask) is not None
        )
        if is_trig:
            n_zoom_trig += 1
        pred_tvm_1p.reset_temporal_state()
        t0 = time.perf_counter()
        pred_tvm_1p.predict_instance(s["rgb_crop"], s["mask_crop"], camera_view="top")
        d1 = (time.perf_counter() - t0) * 1000.0
        t_tvm_1p.append(d1)
        pred_tvm_zm.reset_temporal_state()
        t0 = time.perf_counter()
        pred_tvm_zm.predict_instance(s["rgb_crop"], s["mask_crop"], camera_view="top")
        d2 = (time.perf_counter() - t0) * 1000.0
        t_tvm_zm.append(d2)
        if is_trig:
            t_tvm_trig_1p.append(d1)
            t_tvm_trig_zm.append(d2)

    same_dataset_zoom = {
        "dataset": "TVM5K-245",
        "n_instances": len(tvm_all),
        "n_zoom_triggered": n_zoom_trig,
        "trigger_rate_pct": round(100.0 * n_zoom_trig / max(1, len(tvm_all)), 1),
        "single_pass_all": _summarize_ms(t_tvm_1p),
        "dual_zoom_all": _summarize_ms(t_tvm_zm),
        "single_pass_triggered_subset": _summarize_ms(t_tvm_trig_1p),
        "dual_zoom_triggered_subset": _summarize_ms(t_tvm_trig_zm),
    }

    # 3. Stage-level Pre / Fwd / Post / GUI-Diag breakdown (MARS-100 @ 4T ONNX)
    fwd_time_acc = {"sec": 0.0}

    class _TimedSess:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def run(self, *args: Any, **kwargs: Any) -> Any:
            ts = time.perf_counter()
            res = self._inner.run(*args, **kwargs)
            fwd_time_acc["sec"] += time.perf_counter() - ts
            return res

    timed_s = _TimedSess(sess_4t)
    breakdown: Dict[str, Any] = {}
    for b_label, use_batch, use_diag in (
        ("batched_fast", True, False),
        ("batched_gui_diag", True, True),
        ("sequential_gui_diag", False, True),
    ):
        pr_b = MousePartMorphNetPredictor(
            None,
            device="cpu",
            metadata=meta_ox,
            onnx_session=timed_s,
            config=cfg_ox,
            dual_scale_trunk_zoom=False,
            compute_diagnostics=use_diag,
            batch_orientations=use_batch,
        )
        for s in mars_100[:10]:
            pr_b.reset_temporal_state()
            pr_b.predict_instance(s["rgb_crop"], s["mask_crop"], camera_view="top")
        fwd_time_acc["sec"] = 0.0
        calls_list, cands_list, tot_ms_list = [], [], []
        for s in mars_100:
            pr_b.reset_temporal_state()
            t0 = time.perf_counter()
            pr_b.predict_instance(s["rgb_crop"], s["mask_crop"], camera_view="top")
            tot_ms_list.append((time.perf_counter() - t0) * 1000.0)
            calls_list.append(int(pr_b._last_forward_batch_calls))
            cands_list.append(int(pr_b._last_forward_candidates))
        tot_mean = float(np.mean(tot_ms_list))
        fwd_mean = (fwd_time_acc["sec"] * 1000.0) / float(len(mars_100))
        breakdown[b_label] = {
            **_summarize_ms(tot_ms_list),
            "ort_fwd_ms_mean": round(fwd_mean, 2),
            "pre_post_and_diag_ms_mean": round(max(0.0, tot_mean - fwd_mean), 2),
            "avg_ort_calls_per_inst": round(float(np.mean(calls_list)), 2),
            "avg_cov_candidates_per_inst": round(float(np.mean(cands_list)), 2),
        }

    # 4. Complete Accuracy-Speed Pareto across ALL branches (MARS-50 @ 4T CPU, pinned cv2=1)
    mars_50 = mars_100[:50]
    torch.set_num_threads(4)
    pareto_branches: Dict[str, Any] = {}
    if direct_no_svf_onnx.is_file():
        s_ns, c_ns, m_ns = load_morph_net_onnx_session(
            direct_no_svf_onnx,
            device="cpu",
            intra_op_num_threads=4,
            inter_op_num_threads=1,
        )
        p_ns = MousePartMorphNetPredictor(
            None,
            device="cpu",
            metadata=m_ns,
            onnx_session=s_ns,
            config=c_ns,
            dual_scale_trunk_zoom=False,
            compute_diagnostics=False,
            batch_orientations=True,
        )
        for s in mars_50[:6]:
            p_ns.reset_temporal_state()
            p_ns.predict_instance(s["rgb_crop"], s["mask_crop"], camera_view="top")
        t_ns = []
        for s in mars_50:
            p_ns.reset_temporal_state()
            t0 = time.perf_counter()
            p_ns.predict_instance(s["rgb_crop"], s["mask_crop"], camera_view="top")
            t_ns.append((time.perf_counter() - t0) * 1000.0)
        pareto_branches["direct_no_svf_onnx_4t"] = _summarize_ms(t_ns)

    for b_tag, b_flag in (
        ("ants_syn_v2_barrier", True),
        ("ants_syn_v2_no_barrier", False),
    ):
        afn, arst = make_predictor_fn("ants_syn", syn_barrier=b_flag)
        for s in mars_50[:4]:
            arst()
            afn(s["rgb_crop"], s["mask_crop"], "top")
        t_a = []
        for s in mars_50:
            arst()
            t0 = time.perf_counter()
            afn(s["rgb_crop"], s["mask_crop"], "top")
            t_a.append((time.perf_counter() - t0) * 1000.0)
        pareto_branches[b_tag] = _summarize_ms(t_a)

    for h_label, h_ckpt in (
        ("hybrid_v2_moe_onnx_4t", onnx_path),
        ("hybrid_v2_moe_pt_4t", pt_path),
    ):
        hfn, hrst = make_predictor_fn(
            "hybrid",
            ckpt_path=h_ckpt,
            syn_barrier=True,
            hybrid_pool="moe",
            intra_op_num_threads=4,
            compute_diagnostics=False,
        )
        for s in mars_50[:4]:
            hrst()
            hfn(s["rgb_crop"], s["mask_crop"], "top")
        t_h = []
        for s in mars_50:
            hrst()
            t0 = time.perf_counter()
            hfn(s["rgb_crop"], s["mask_crop"], "top")
            t_h.append((time.perf_counter() - t0) * 1000.0)
        pareto_branches[h_label] = _summarize_ms(t_h)

    cv2.setNumThreads(prev_cv2_th)
    torch.set_num_threads(prev_pt_th)

    # 5. Isolated fresh-subprocess RSS measurements: bare ORT vs real torch-free MorphAtlas pipeline!
    rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (
        (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    )
    iso_ort_code = (
        "import resource, sys, numpy as np, onnxruntime as ort; "
        "so = ort.SessionOptions(); so.intra_op_num_threads = 4; so.inter_op_num_threads = 1; "
        f"sess = ort.InferenceSession({str(onnx_path)!r}, sess_options=so, providers=['CPUExecutionProvider']); "
        "inp = sess.get_inputs()[0].name; "
        "sess.run(None, {inp: np.zeros((1, 8, 64, 64), dtype=np.float32)}); "
        "assert 'torch' not in sys.modules; "
        "rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / "
        "((1024.0*1024.0) if sys.platform=='darwin' else 1024.0); "
        "print(round(rss, 1))"
    )
    bare_ort_rss_mb = float(
        subprocess.check_output([sys.executable, "-c", iso_ort_code], text=True)
        .strip()
        .splitlines()[-1]
    )

    sample0_path = OUT_ROOT / "_rss_probe_crop.npz"
    np.savez_compressed(
        str(sample0_path),
        rgb=mars_200[0]["rgb_crop"],
        mask=mars_200[0]["mask_crop"].astype(np.uint8),
    )
    iso_pipe_code = (
        "import resource, sys, numpy as np; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "from annolid.segmentation.mouse_part_network import MousePartMorphNetPredictor; "
        f"z = np.load({str(sample0_path)!r}); "
        f"pred = MousePartMorphNetPredictor.from_checkpoint({str(onnx_path)!r}, device='cpu', intra_op_num_threads=4, compute_diagnostics=False); "
        "out = pred.predict_instance(z['rgb'], z['mask'] > 0, camera_view='top'); "
        "assert out is not None and 'torch' not in sys.modules; "
        "rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / "
        "((1024.0*1024.0) if sys.platform=='darwin' else 1024.0); "
        "print(round(rss, 1))"
    )
    pipeline_torchfree_rss_mb = float(
        subprocess.check_output([sys.executable, "-c", iso_pipe_code], text=True)
        .strip()
        .splitlines()[-1]
    )
    sample0_path.unlink(missing_ok=True)

    # 6. Measured pure-CPU 6-assay MuJoCo+Blender render speed (ms/crop)
    t_mj0 = time.perf_counter()
    mj_ren = MuJoCoSkinnedMouseRenderer()
    mj_prof_crops = mj_ren.generate_mujoco_physics_dataset(
        frames_per_combo=1, episodes_per_assay=1, image_size=(224, 224), seed=77
    )
    mj_elapsed_ms = (time.perf_counter() - t_mj0) * 1000.0
    mj_ms_per_crop = round(mj_elapsed_ms / max(1, len(mj_prof_crops)), 2)

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": cpu_brand,
        "perf_cores": perf_cores,
        "eff_cores": eff_cores,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cv2": cv2.__version__,
        "mujoco": mujoco.__version__,
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "cv2_threads_pinned": 1,
        "pt_fp16_kb": round(pt_path.stat().st_size / 1024.0, 2),
        "onnx_fp32_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3),
        "direct_no_svf_onnx_fp32_mb": round(
            direct_no_svf_onnx.stat().st_size / (1024.0 * 1024.0), 3
        )
        if direct_no_svf_onnx.is_file()
        else None,
        "onnx_threads": thread_results,
        "pytorch_threads": pt_thread_results,
        "same_dataset_zoom_tvm5k": same_dataset_zoom,
        "stage_breakdown_mars100_4t": breakdown,
        "pareto_branches_mars50_4t": pareto_branches,
        "bare_ort_rss_mb": bare_ort_rss_mb,
        "pipeline_torchfree_rss_mb": pipeline_torchfree_rss_mb,
        "full_suite_parent_rss_mb": round(rss_mb, 1),
        "mujoco_6assay_render_ms_per_crop": mj_ms_per_crop,
        "mujoco_6assay_render_n_crops": len(mj_prof_crops),
    }


def run_stage4() -> Dict[str, Any]:
    stage_json = OUT_ROOT / "stage4_temporal_ethology_species_hw.json"
    if stage_json.is_file():
        print(
            "[Stage 4] Using cached stage4_temporal_ethology_species_hw.json",
            flush=True,
        )
        return json.loads(stage_json.read_text(encoding="utf-8"))

    print(
        "=== STAGE 4: 3-Seed CalMS21, Sturman OFT, 41-Bone Rat v2, & CPU Systems Profile ===",
        flush=True,
    )
    u_pts = [CKPT_DIR / f"v4_unified_s{s}.pt" for s in SEEDS]
    u42_pt = CKPT_DIR / "v4_unified_s42.pt"
    u42_onnx = CKPT_DIR / "v4_unified_s42.onnx"
    ns42_onnx = CKPT_DIR / "v4_abl_direct_no_svf_s42.onnx"

    out = {
        "calms21_temporal": _eval_calms21_temporal_multiseed(u_pts),
        "sturman_oft_ethology": _eval_sturman_oft_ethology_multiseed(u_pts),
        "cross_species_rat_v2": _eval_cross_species_rat_multiseed(u_pts),
        "cpu_hardware": _profile_cpu_hardware(u42_onnx, u42_pt, ns42_onnx),
    }
    atomic_write_json(stage_json, out, indent=2)
    print(f"[Stage 4] Complete -> {stage_json}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run MorphAtlas v2 multi-seed publication suite."
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["stage1", "stage2", "stage3", "stage4"],
        choices=["stage1", "stage2", "stage3", "stage4"],
    )
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument(
        "--workers", type=int, default=6, help="Parallel CPU worker count"
    )
    args = parser.parse_args(argv)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    bundle: Dict[str, Any] = {
        "schema_version": 2,
        "paper_slug": "morphatlas",
        "seeds": list(SEEDS),
    }
    if "stage1" in args.stages:
        run_stage1(args.device, workers=args.workers)
    if "stage2" in args.stages:
        run_stage2()
    if "stage3" in args.stages:
        run_stage3()
    if "stage4" in args.stages:
        run_stage4()

    # Merge all available cached stages into canonical paper JSON
    stage_files = {
        "stage1_models": OUT_ROOT / "stage1_models.json",
        "stage2_3d_benchmarks": OUT_ROOT / "stage2_3d_benchmarks.json",
        "stage3_real_multilab": OUT_ROOT / "stage3_real_multilab.json",
        "stage4_downstream_species_hw": OUT_ROOT
        / "stage4_temporal_ethology_species_hw.json",
    }
    for key, sfile in stage_files.items():
        if sfile.is_file():
            bundle[key] = json.loads(sfile.read_text(encoding="utf-8"))

    bundle["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)

    # Strip absolute machine paths from paper JSON before saving!
    def _sanitize_paths(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _sanitize_paths(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_paths(v) for v in obj]
        if isinstance(obj, str) and str(REPO_ROOT) in obj:
            return obj.replace(str(REPO_ROOT) + "/", "")
        return obj

    atomic_write_json(PAPER_JSON, _sanitize_paths(bundle), indent=2)
    print(
        f"ALL REQUESTED STAGES COMPLETE in {bundle['total_elapsed_sec']}s -> {PAPER_JSON}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
