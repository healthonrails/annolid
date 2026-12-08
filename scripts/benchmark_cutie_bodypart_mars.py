#!/usr/bin/env python3
"""Reproducible Cutie-BodyPartSeg v2 & Parts-Before-Points Caltech MARS benchmark.

Uses the 15,000-frame multi-session real Caltech MARS Top-View dataset
(DOI: 10.22002/D1.2011) with a strictly leak-free split (>=15-index guard band
around the 200-frame / 400-mouse stratified ``mars_eval_400`` test set) to:

1. Benchmark all existing *Parts Before Points* models (YOLO11n-pose Sim v3,
   Points2Points-Distill, YOLO11n-seg, Parts2Points-Distill, AL-20*,
   Cutie-Pose v1, Cutie-BodyPartSeg v1) on 400 unseen real Caltech MARS mice.
2. Train and ablate upgraded ``Cutie-BodyPartSeg v2`` (~581 KB fp16, coat-
   invariant foreground RGB normalization, multi-scale mask geometry channels,
   boundary-weighted Tversky loss, tailless mask augmentation, D4 equivariance)
   across three strictly separated supervision regimes:
   - Pure Sim-to-Real Zero-Shot (Sim v3 only, 0 real labels)
   - Zero-Label Real-Video Self-Distillation on strictly disjoint unlabeled
     Caltech MARS frames (cross-model YOLO11n-seg + MorphNet-v3 entropy &
     heading consensus gating, 0 human MARS labels) + synthetic replay
   - Weak Keypoint-to-Part Supervision (N = 50, 200, 600 disjoint MARS mice via
     ``keypoints_and_mask_to_semantic_parts``, 0 dense pixel part polygons)
     + synthetic replay
3. Verify zero OOD forgetting on the independent 9-scenario 3D skeletal-mesh
   suite (``output/two_mice_body_part_eval``) and held-out same-camera
   validation clips (``dataset_v3_bodyparts/val``), plus backbone efficiency
   (``cutie-base-mega.orig.pth`` vs. ``cutie-sam3-bodyparts.pth``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest, wilcoxon
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import open_dict

from annolid.data.body_part_dataset import keypoints_and_mask_to_semantic_parts
from annolid.postprocessing.body_part_to_pose import (
    BodyPartPoseConfig,
    extract_pose_from_part_masks,
    group_part_detections_to_pose_frame,
)
from annolid.segmentation.body_part_benchmark_metrics import (
    bootstrap_ci,
    compute_failure_detection_auroc,
    semantic5_to_coarse3,
)
from annolid.segmentation.cutie_vos.engine import unwrap_cutie_state_dict
from annolid.segmentation.cutie_vos.inference.inference_core import InferenceCore
from annolid.segmentation.cutie_vos.interactive_utils import image_to_torch
from annolid.segmentation.cutie_vos.model.cutie import CUTIE
from annolid.segmentation.cutie_vos.model.cutie_body_part_seg import (
    CutieBodyPartSegConfig,
    CutieBodyPartSegHead,
    compute_body_part_seg_loss,
    load_cutie_body_part_seg_checkpoint,
    predict_cutie_body_part_probs,
    save_cutie_body_part_seg_checkpoint,
)
from annolid.segmentation.cutie_vos.model.cutie_pose import (
    CutieDecoderFeatureTap,
    compute_square_roi_from_mask,
    load_cutie_pose_checkpoint,
    sample_roi_tensor,
)
from annolid.segmentation.mouse_part_network import MousePartMorphNetPredictor
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.safe_torch_load import safe_torch_load

REPO_ROOT = Path(__file__).resolve().parents[1]
CUTIE_CFG_DIR = REPO_ROOT / "annolid" / "segmentation" / "cutie_vos" / "config"
CUTIE_SAM3_WEIGHTS = (
    REPO_ROOT
    / "annolid"
    / "segmentation"
    / "cutie_vos"
    / "weights"
    / "cutie-sam3-bodyparts.pth"
)
CUTIE_ORIG_WEIGHTS = (
    REPO_ROOT
    / "annolid"
    / "segmentation"
    / "cutie_vos"
    / "weights"
    / "cutie-base-mega.orig.pth"
)

MARS_ROOT = REPO_ROOT / "output" / "caltech_mars_top"
MARS_EVAL_ROOT = MARS_ROOT / "mars_eval_400"
MARS_JSON_PATH = MARS_ROOT / "MARS_keypoints_top.json"
MARS_ZIP_PATH = MARS_ROOT / "raw_images_top.zip"
SIM_V3_BP_ROOT = (
    REPO_ROOT / "output" / "sim2real_mouse083_pose" / "dataset_v3_bodyparts"
)
THREEJS_EVAL_ROOT = REPO_ROOT / "output" / "two_mice_body_part_eval"
SIM2REAL_ROOT = REPO_ROOT / "output" / "sim2real_mouse083_pose"
MORPHNET_ONNX = (
    REPO_ROOT
    / "output"
    / "mouse_3d_body_part_paper_benchmark"
    / "checkpoints"
    / "morphnet_v3_zs.onnx"
)
STUDY_OUT_DIR = MARS_ROOT / "cutie_bps_study"
PAPER_RESULTS_JSON = (
    REPO_ROOT / "paper" / "parts_before_points" / "caltech_mars_cutie_v2_results.json"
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
MARS_JSON_KP_ORDER: Tuple[str, ...] = (
    "nose",
    "right_ear",
    "left_ear",
    "neck",
    "right_hip",
    "left_hip",
    "tail_base",
)
CALMS_TO_ANAT: Dict[str, str] = {
    "left_ear": "right_ear",
    "right_ear": "left_ear",
    "left_hip": "right_hip",
    "right_hip": "left_hip",
}
REGIMES: Tuple[str, ...] = (
    "standard_separated",
    "close_social",
    "head_implant",
    "curled_compact",
)
THREEJS_SCENARIOS: Tuple[str, ...] = (
    "arena_explore",
    "calms_resident_intruder",
    "ir_night_explore",
    "ventral_glass_gait",
    "curled_grooming",
    "rearing_oblique",
    "wire_bar_occluded",
    "same_strain_c57_huddle",
    "social_huddle",
)
THREEJS_INDOMAIN = {"arena_explore", "calms_resident_intruder"}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_cutie_backbone(
    weights_path: Path,
    *,
    max_internal_size: int = 480,
    device: str = "cpu",
) -> Tuple[CUTIE, Any]:
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3.2", config_dir=str(CUTIE_CFG_DIR)):
        cfg = compose(config_name="eval_config")
    with open_dict(cfg):
        cfg.weights = str(weights_path)
        cfg.mem_every = 3
        cfg.max_mem_frames = 5
        cfg.max_internal_size = int(max_internal_size)
        cfg.use_long_term = False
        cfg.amp = False
        cfg.chunk_size = -1
        cfg.top_k = 30
        cfg.stagger_updates = 3
    model = CUTIE(cfg, pretrained_backbone=False).to(device).eval()
    raw_sd = safe_torch_load(str(weights_path), map_location=device)
    model.load_weights(unwrap_cutie_state_dict(raw_sd))
    return model, cfg


def extract_cutie_roi_batch_for_frame(
    cutie: CUTIE,
    cfg: Any,
    tap: CutieDecoderFeatureTap,
    img_rgb: np.ndarray,
    obj_masks: Sequence[np.ndarray],
    *,
    roi_pad_scale: float = 1.50,
    min_roi_px: float = 64.0,
    feat_size: int = 32,
    roi_size: int = 64,
    target_sem_masks: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> List[Optional[Dict[str, Any]]]:
    """Run frozen Cutie single-frame encode+decode and extract per-object ROI tensors."""
    h, w = img_rgb.shape[:2]
    mask_idx = np.zeros((h, w), dtype=np.int32)
    valid_oids: List[int] = []
    for oid, mk in enumerate(obj_masks, 1):
        b = np.asarray(mk, dtype=bool)
        if int(np.count_nonzero(b)) >= 16:
            mask_idx[b] = oid
            valid_oids.append(oid)
    if not valid_oids:
        return [None for _ in obj_masks]

    core = InferenceCore(cutie, cfg=cfg)
    img_t = image_to_torch(img_rgb, device="cpu")
    mask_t = torch.from_numpy(mask_idx)
    with torch.inference_mode():
        core.step(img_t, mask_t, objects=valid_oids, idx_mask=True)
        tap.clear()
        core.step(img_t)
        p4, p8 = tap.p4, tap.p8

    if p4 is None or p8 is None:
        return [None for _ in obj_masks]

    img_norm = img_t.unsqueeze(0)  # (1, 3, H, W)
    max_int = int(cfg.max_internal_size)
    oid_to_slot = {oid: idx for idx, oid in enumerate(valid_oids)}
    outputs: List[Optional[Dict[str, Any]]] = []

    for oid, mk in enumerate(obj_masks, 1):
        if oid not in oid_to_slot:
            outputs.append(None)
            continue
        slot = oid_to_slot[oid]
        mk_f = (mask_idx == oid).astype(np.float32)
        roi = compute_square_roi_from_mask(
            mk_f, pad_scale=roi_pad_scale, min_size=min_roi_px
        )
        if roi is None:
            outputs.append(None)
            continue
        p4_r = sample_roi_tensor(
            p4[:, slot],
            roi,
            frame_hw=(h, w),
            out_size=feat_size,
            max_internal_size=max_int,
            feat_stride=4,
        )[0].to(torch.float16)
        p8_r = sample_roi_tensor(
            p8[:, slot],
            roi,
            frame_hw=(h, w),
            out_size=feat_size // 2,
            max_internal_size=max_int,
            feat_stride=8,
        )[0].to(torch.float16)
        msk_t = torch.from_numpy(mk_f).view(1, 1, h, w)
        msk_r = sample_roi_tensor(msk_t, roi, frame_hw=(h, w), out_size=roi_size)[0].to(
            torch.float16
        )
        img_r = sample_roi_tensor(img_norm, roi, frame_hw=(h, w), out_size=roi_size)[
            0
        ].to(torch.float16)

        item: Dict[str, Any] = {
            "p4": p4_r,
            "p8": p8_r,
            "mask": msk_r,
            "img": img_r,
            "roi": tuple(float(v) for v in roi),
            "frame_hw": (h, w),
        }
        if target_sem_masks is not None and target_sem_masks[oid - 1] is not None:
            sem_full = np.asarray(target_sem_masks[oid - 1], dtype=np.uint8)
            x0, y0, x1, y1 = roi
            xs = np.linspace(x0, x1, roi_size, dtype=np.float32)
            ys = np.linspace(y0, y1, roi_size, dtype=np.float32)
            gx, gy = np.meshgrid(xs, ys)
            sem_roi = cv2.remap(
                sem_full,
                gx,
                gy,
                interpolation=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            item["sem"] = torch.from_numpy(sem_roi.astype(np.uint8))
        outputs.append(item)
    return outputs


def score_keypoints_mars(
    pred_kps: Mapping[str, Tuple[float, float]],
    gt_kps: Mapping[str, Sequence[float]],
    body_len: float,
) -> Dict[str, Any]:
    errs_px = np.array(
        [
            float(
                np.hypot(
                    float(pred_kps[k][0]) - float(gt_kps[k][0]),
                    float(pred_kps[k][1]) - float(gt_kps[k][1]),
                )
            )
            for k in KP_NAMES
        ],
        dtype=np.float64,
    )
    bl = max(1.0, float(body_len))
    errs_norm = errs_px / bl
    gt_v = np.array(gt_kps["nose"], dtype=np.float64) - np.array(
        gt_kps["tail_base"], dtype=np.float64
    )
    pr_v = np.array(pred_kps["nose"], dtype=np.float64) - np.array(
        pred_kps["tail_base"], dtype=np.float64
    )
    pol = bool(float(np.dot(gt_v, pr_v)) > 0.0)
    h_v = np.array(pred_kps["nose"], dtype=np.float64) - np.array(
        pred_kps["neck"], dtype=np.float64
    )
    e_v = np.array(pred_kps["left_ear"], dtype=np.float64) - np.array(
        pred_kps["right_ear"], dtype=np.float64
    )
    chir = bool((h_v[0] * e_v[1] - h_v[1] * e_v[0]) < 0.0)

    def _d(pk: str, gk: str) -> float:
        return float(
            np.hypot(
                float(pred_kps[pk][0]) - float(gt_kps[gk][0]),
                float(pred_kps[pk][1]) - float(gt_kps[gk][1]),
            )
        )

    err_unswap = (
        _d("left_ear", "left_ear")
        + _d("right_ear", "right_ear")
        + _d("left_hip", "left_hip")
        + _d("right_hip", "right_hip")
    )
    err_swap = (
        _d("right_ear", "left_ear")
        + _d("left_ear", "right_ear")
        + _d("right_hip", "left_hip")
        + _d("left_hip", "right_hip")
    )
    return {
        "pck020": float((errs_norm <= 0.20).mean()),
        "pck010": float((errs_norm <= 0.10).mean()),
        "pck16": float((errs_px <= 16.0).mean()),
        "pck32": float((errs_px <= 32.0).mean()),
        "mae_norm": float(errs_norm.mean()),
        "mae_px": float(errs_px.mean()),
        "p50_norm": float(np.median(errs_norm)),
        "p50_px": float(np.median(errs_px)),
        "pol": pol,
        "chir": chir,
        "swap": bool(err_swap + 2.0 < err_unswap),
        "per_kp_norm": {k: float(errs_norm[i]) for i, k in enumerate(KP_NAMES)},
        "per_kp_px": {k: float(errs_px[i]) for i, k in enumerate(KP_NAMES)},
    }


def aggregate_mars_metrics(
    name: str,
    rows: Sequence[Optional[Dict[str, Any]]],
    meta_list: Sequence[Mapping[str, Any]],
    *,
    latency_ms: Optional[float] = None,
) -> Dict[str, Any]:
    """Aggregate per-instance MARS metrics over all 400 ground-truth instances."""
    assert len(rows) == len(meta_list)
    n_total = len(meta_list)
    matched_idx = [i for i, r in enumerate(rows) if r is not None]
    recall = float(len(matched_idx)) / float(max(1, n_total))

    # Unconditional PCK@0.20L assigns 0.0 to missed detections (strict full-set metric)
    pck20_all = np.array(
        [0.0 if r is None else float(r["pck020"]) for r in rows], dtype=np.float64
    )
    pck10_all = np.array(
        [0.0 if r is None else float(r["pck010"]) for r in rows], dtype=np.float64
    )
    pck20_ci = bootstrap_ci(pck20_all, seed=42)

    matched_rows = [rows[i] for i in matched_idx if rows[i] is not None]
    pck20_mat = float(np.mean([r["pck020"] for r in matched_rows]))
    pck10_mat = float(np.mean([r["pck010"] for r in matched_rows]))
    p50_norm = float(np.median([r["p50_norm"] for r in matched_rows]))
    p50_px = float(np.median([r["p50_px"] for r in matched_rows]))
    mae_norm = float(np.mean([r["mae_norm"] for r in matched_rows]))
    mae_px = float(np.mean([r["mae_px"] for r in matched_rows]))
    pol = float(np.mean([1.0 if r["pol"] else 0.0 for r in matched_rows]))
    chir = float(np.mean([1.0 if r["chir"] else 0.0 for r in matched_rows]))
    swap = float(np.mean([1.0 if r["swap"] else 0.0 for r in matched_rows]))

    per_regime: Dict[str, Dict[str, float]] = {}
    for rg in REGIMES:
        rg_all = [pck20_all[i] for i, m in enumerate(meta_list) if m["regime"] == rg]
        rg_mat = [
            rows[i]["pck020"]
            for i, m in enumerate(meta_list)
            if m["regime"] == rg and rows[i] is not None
        ]
        per_regime[rg] = {
            "pck020_all": float(np.mean(rg_all)) if rg_all else 0.0,
            "pck020_matched": float(np.mean(rg_mat)) if rg_mat else 0.0,
            "recall": float(len(rg_mat)) / float(max(1, len(rg_all))),
        }

    per_strain: Dict[str, Dict[str, float]] = {}
    for st in ("black_c57", "white_balbc"):
        st_all = [
            pck20_all[i] for i, m in enumerate(meta_list) if m["mouse_strain"] == st
        ]
        st_mat = [
            rows[i]["pck020"]
            for i, m in enumerate(meta_list)
            if m["mouse_strain"] == st and rows[i] is not None
        ]
        st_pol = [
            1.0 if rows[i]["pol"] else 0.0
            for i, m in enumerate(meta_list)
            if m["mouse_strain"] == st and rows[i] is not None
        ]
        st_swp = [
            1.0 if rows[i]["swap"] else 0.0
            for i, m in enumerate(meta_list)
            if m["mouse_strain"] == st and rows[i] is not None
        ]
        per_strain[st] = {
            "pck020_all": float(np.mean(st_all)) if st_all else 0.0,
            "pck020_matched": float(np.mean(st_mat)) if st_mat else 0.0,
            "polarity": float(np.mean(st_pol)) if st_pol else 0.0,
            "swap": float(np.mean(st_swp)) if st_swp else 0.0,
        }

    per_kp_p50_px = {
        k: float(np.median([r["per_kp_px"][k] for r in matched_rows])) for k in KP_NAMES
    }

    # Active-QC AUROC & selective prediction @ 80% coverage (when uncertainty exists)
    uncs = [r.get("unc") for r in matched_rows if r.get("unc") is not None]
    auroc = None
    pck20_at_80 = None
    p50_at_80 = None
    if len(uncs) == len(matched_rows) and len(uncs) >= 20:
        unc_arr = np.array(uncs, dtype=np.float64)
        qual_arr = -np.array([r["mae_norm"] for r in matched_rows], dtype=np.float64)
        auroc = float(
            compute_failure_detection_auroc(qual_arr, unc_arr, failure_quantile=0.25)
        )
        order = np.argsort(unc_arr)
        keep_n = max(1, int(round(0.80 * len(order))))
        kept = order[:keep_n]
        pck20_at_80 = float(np.mean([matched_rows[j]["pck020"] for j in kept]))
        p50_at_80 = float(np.median([matched_rows[j]["p50_norm"] for j in kept]))

    return {
        "name": name,
        "n_total": n_total,
        "n_matched": len(matched_rows),
        "recall": recall,
        "pck020_all": float(pck20_all.mean()),
        "pck020_all_ci": [float(pck20_ci[1]), float(pck20_ci[2])],
        "pck010_all": float(pck10_all.mean()),
        "pck020_matched": pck20_mat,
        "pck010_matched": pck10_mat,
        "p50_norm": p50_norm,
        "p50_px": p50_px,
        "mae_norm": mae_norm,
        "mae_px": mae_px,
        "polarity": pol,
        "chirality": chir,
        "swap_rate": swap,
        "auroc": auroc,
        "pck020_at_80": pck20_at_80,
        "p50_at_80": p50_at_80,
        "per_regime": per_regime,
        "per_strain": per_strain,
        "per_kp_p50_px": per_kp_p50_px,
        "latency_ms": latency_ms,
        "_pck20_all_vec": pck20_all.tolist(),
        "_pol_vec": [0 if r is None else (1 if r["pol"] else 0) for r in rows],
    }


def _grabcut_mouse_mask_from_keypoints(
    img_rgb: np.ndarray,
    kps: Mapping[str, Sequence[float]],
    partner_kps: Mapping[str, Sequence[float]],
) -> np.ndarray:
    """Fast keypoint-seeded GrabCut whole-mouse mask fallback when YOLO-Seg misses."""
    h, w = img_rgb.shape[:2]
    pts = np.array([kps[k] for k in KP_NAMES], dtype=np.float64)
    p_pts = np.array([partner_kps[k] for k in KP_NAMES], dtype=np.float64)
    bl = max(45.0, float(np.linalg.norm(pts[0] - pts[6])))
    pad = max(35.0, 0.45 * bl)
    x0 = max(0, int(math.floor(pts[:, 0].min() - pad)))
    y0 = max(0, int(math.floor(pts[:, 1].min() - pad)))
    x1 = min(w, int(math.ceil(pts[:, 0].max() + pad)))
    y1 = min(h, int(math.ceil(pts[:, 1].max() + pad)))
    if (x1 - x0) < 24 or (y1 - y0) < 24:
        return np.zeros((h, w), dtype=bool)

    crop = img_rgb[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    gc_mask = np.full((ch, cw), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[:3, :] = cv2.GC_BGD
    gc_mask[-3:, :] = cv2.GC_BGD
    gc_mask[:, :3] = cv2.GC_BGD
    gc_mask[:, -3:] = cv2.GC_BGD

    local_pts = pts - np.array([x0, y0], dtype=np.float64)
    local_p = p_pts - np.array([x0, y0], dtype=np.float64)

    # Probable FG around convex hull of keypoints + spine
    hull = cv2.convexHull(local_pts.astype(np.int32))
    pr_fg = np.zeros((ch, cw), dtype=np.uint8)
    cv2.fillConvexPoly(pr_fg, hull, 1)
    r_dil = max(8, int(round(0.14 * bl)))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_dil + 1, 2 * r_dil + 1))
    pr_fg = cv2.dilate(pr_fg, k_dil)
    gc_mask[pr_fg > 0] = cv2.GC_PR_FGD

    # Definite FG along spine (nose -> neck -> mid-hip -> tail_base) and ears
    mid_hip = 0.5 * (local_pts[4] + local_pts[5])
    spine = [local_pts[0], local_pts[3], mid_hip, local_pts[6]]
    r_core = max(4, int(round(0.06 * bl)))
    for a, b in zip(spine[:-1], spine[1:]):
        cv2.line(
            gc_mask,
            (int(round(a[0])), int(round(a[1]))),
            (int(round(b[0])), int(round(b[1]))),
            int(cv2.GC_FGD),
            thickness=max(3, r_core),
        )
    for kp in (local_pts[1], local_pts[2], local_pts[4], local_pts[5]):
        cv2.circle(
            gc_mask,
            (int(round(kp[0])), int(round(kp[1]))),
            max(3, r_core // 2),
            int(cv2.GC_FGD),
            -1,
        )

    # Mark partner's keypoints strictly as background if inside crop
    for kp in local_p:
        px, py = int(round(kp[0])), int(round(kp[1]))
        if 0 <= px < cw and 0 <= py < ch:
            cv2.circle(gc_mask, (px, py), max(5, r_core), int(cv2.GC_BGD), -1)

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(crop, gc_mask, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
        fg_crop = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
    except cv2.error:
        fg_crop = pr_fg > 0

    # Keep component(s) overlapping target keypoints
    n_cc, labels = cv2.connectedComponents(fg_crop.astype(np.uint8))
    keep_cc = set()
    for kp in local_pts:
        px, py = (
            int(np.clip(round(kp[0]), 0, cw - 1)),
            int(np.clip(round(kp[1]), 0, ch - 1)),
        )
        cid = int(labels[py, px])
        if cid > 0:
            keep_cc.add(cid)
    if keep_cc:
        fg_crop = np.isin(labels, list(keep_cc))
    else:
        fg_crop = pr_fg > 0

    full = np.zeros((h, w), dtype=bool)
    full[y0:y1, x0:x1] = fg_crop
    return full


def _decode_mars_entry_kps(
    entry: Mapping[str, Any], mouse_key: str
) -> Dict[str, Tuple[float, float]]:
    c = entry["coords"][mouse_key]
    return {
        MARS_JSON_KP_ORDER[i]: (float(c["x"][i]), float(c["y"][i]))
        for i in range(len(MARS_JSON_KP_ORDER))
    }


def _classify_mars_frame_regime(entry: Mapping[str, Any], idx: int) -> str:
    k_b = _decode_mars_entry_kps(entry, "black")
    k_w = _decode_mars_entry_kps(entry, "white")
    bl_b = float(
        np.hypot(
            k_b["nose"][0] - k_b["tail_base"][0], k_b["nose"][1] - k_b["tail_base"][1]
        )
    )
    bl_w = float(
        np.hypot(
            k_w["nose"][0] - k_w["tail_base"][0], k_w["nose"][1] - k_w["tail_base"][1]
        )
    )
    cb = np.mean(list(k_b.values()), axis=0)
    cw = np.mean(list(k_w.values()), axis=0)
    dist = float(np.linalg.norm(cb - cw))
    if idx >= 10000:
        return "head_implant"
    if min(bl_b, bl_w) < 115.0:
        return "curled_compact"
    if dist < 125.0:
        return "close_social"
    if dist >= 180.0 and min(bl_b, bl_w) >= 145.0:
        return "standard_separated"
    return "other"


def _predict_morphnet_full_frame_probs(
    morphnet: MousePartMorphNetPredictor,
    img_rgb: np.ndarray,
    fg_mask: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """Run MorphNet-v3 (ONNX) single-frame and return (probs_5ch_full, part_id_full, unc)."""
    h, w = img_rgb.shape[:2]
    morphnet.reset_temporal_state()
    out = morphnet.predict_instance(img_rgb, fg_mask, camera_view="top")
    if out is None:
        return None
    crop, res = out
    cx0, cy0, cx1, cy1 = [int(v) for v in crop.crop_bbox]
    ch, cw = cy1 - cy0, cx1 - cx0
    wp = res.work_part_probs.astype(np.float32)  # (5, wh, ww)
    if wp.shape[1:] != (ch, cw):
        wp = np.stack(
            [
                cv2.resize(wp[c], (cw, ch), interpolation=cv2.INTER_LINEAR)
                for c in range(5)
            ],
            axis=0,
        )
    full_p = np.zeros((5, h, w), dtype=np.float32)
    full_p[:, cy0:cy1, cx0:cx1] = wp
    fg = np.asarray(fg_mask, dtype=bool)
    p_sum = full_p.sum(axis=0, keepdims=True)
    full_p = (full_p / np.clip(p_sum, 1e-6, None)) * fg[None]
    part_id = np.where(fg, np.argmax(full_p, axis=0) + 1, 0).astype(np.uint8)
    ent = -np.sum(full_p * np.log(np.clip(full_p, 1e-6, 1.0)), axis=0) / math.log(5.0)
    unc = float(ent[fg].mean()) if np.any(fg) else 1.0
    return full_p, part_id, unc


def stage_cache_all(out_dir: Path, *, seed: int = 42) -> None:
    """Extract and cache frozen Cutie-SAM3 ROI features for all splits (leak-free)."""
    from ultralytics import YOLO

    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    cutie, cfg = load_cutie_backbone(CUTIE_SAM3_WEIGHTS, max_internal_size=480)
    yolo_seg = YOLO(
        str(
            SIM2REAL_ROOT
            / "runs"
            / "yolo11n_seg_sim_v3_bodyparts"
            / "weights"
            / "best.pt"
        )
    )
    morphnet = MousePartMorphNetPredictor.from_checkpoint(MORPHNET_ONNX, device="cpu")

    # 1. Cache mars_eval_400 (200 frames / 400 mice)
    eval_cache_path = out_dir / "cache_mars_eval_400.pt"
    eval_manifest = json.loads((MARS_EVAL_ROOT / "manifest.json").read_text())
    eval_indices = sorted({int(it["frame_index"]) for it in eval_manifest["instances"]})
    forbidden_indices = set()
    for idx in eval_indices:
        for d in range(-15, 16):
            forbidden_indices.add(idx + d)

    if not eval_cache_path.is_file():
        print(
            "[cache] Extracting Cutie features for mars_eval_400 (200 frames / 400 mice)..."
        )
        t0 = time.perf_counter()
        by_frame: Dict[str, List[Dict[str, Any]]] = {}
        for it in eval_manifest["instances"]:
            by_frame.setdefault(it["filename"], []).append(it)
        samples: List[Dict[str, Any]] = []
        with CutieDecoderFeatureTap(cutie) as tap:
            for fi, (fname, insts) in enumerate(sorted(by_frame.items())):
                img_bgr = cv2.imread(str(MARS_EVAL_ROOT / "images" / fname))
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                npz = np.load(MARS_EVAL_ROOT / "masks" / f"{Path(fname).stem}.npz")
                masks = [npz[it["mouse_key"]].astype(bool) for it in insts]
                rois = extract_cutie_roi_batch_for_frame(
                    cutie, cfg, tap, img_rgb, masks
                )
                for it, roi_d in zip(insts, rois):
                    assert roi_d is not None, f"Failed ROI on {it['instance_id']}"
                    roi_d["meta"] = it
                    samples.append(roi_d)
                if (fi + 1) % 50 == 0:
                    print(
                        f"  mars_eval_400: {fi + 1}/{len(by_frame)} frames ({time.perf_counter() - t0:.1f}s)"
                    )
        torch.save({"samples": samples}, str(eval_cache_path))
        print(
            f"[cache] Saved {len(samples)} eval instances -> {eval_cache_path} ({time.perf_counter() - t0:.1f}s)"
        )
    else:
        print(f"[cache] Reusing existing {eval_cache_path}")

    # 2. Cache synthetic dataset_v3_bodyparts (train: 20 clips x 12 frames = 480 insts; val: 4 clips x 12 = 96 insts)
    sim_cache_path = out_dir / "cache_sim_v3.pt"
    if not sim_cache_path.is_file():
        print(
            "[cache] Extracting Cutie features for dataset_v3_bodyparts (train + val)..."
        )
        t0 = time.perf_counter()
        splits_out: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
        with CutieDecoderFeatureTap(cutie) as tap:
            for split_name in ("train", "val"):
                clips_dir = SIM_V3_BP_ROOT / "clips" / split_name
                for clip_dir in sorted(p for p in clips_dir.iterdir() if p.is_dir()):
                    frame_files = sorted((clip_dir / "frames").glob("*.jpg"))
                    # Evenly sample 12 frames per clip (covering full motion & postures)
                    pick = np.linspace(0, len(frame_files) - 1, 12, dtype=int)
                    for p_i in pick:
                        fp = frame_files[int(p_i)]
                        stem = fp.stem
                        img_rgb = cv2.cvtColor(cv2.imread(str(fp)), cv2.COLOR_BGR2RGB)
                        msk_id = cv2.imread(
                            str(clip_dir / "masks" / f"{stem}.png"),
                            cv2.IMREAD_UNCHANGED,
                        )
                        sem_packed = cv2.imread(
                            str(clip_dir / "semantic_part_masks" / f"{stem}.png"),
                            cv2.IMREAD_UNCHANGED,
                        )
                        if msk_id is None or sem_packed is None:
                            continue
                        tids = [int(t) for t in np.unique(msk_id) if int(t) > 0]
                        obj_masks = [(msk_id == tid) for tid in tids]
                        sem_masks = [
                            np.where(
                                (sem_packed >> 4) == tid, sem_packed & 0x0F, 0
                            ).astype(np.uint8)
                            for tid in tids
                        ]
                        rois = extract_cutie_roi_batch_for_frame(
                            cutie,
                            cfg,
                            tap,
                            img_rgb,
                            obj_masks,
                            target_sem_masks=sem_masks,
                        )
                        for tid, roi_d in zip(tids, rois):
                            if roi_d is not None:
                                roi_d["meta"] = {
                                    "clip": clip_dir.name,
                                    "frame": stem,
                                    "track_id": tid,
                                }
                                splits_out[split_name].append(roi_d)
        torch.save(splits_out, str(sim_cache_path))
        print(
            f"[cache] Saved sim_v3 train={len(splits_out['train'])}, val={len(splits_out['val'])} "
            f"-> {sim_cache_path} ({time.perf_counter() - t0:.1f}s)"
        )
    else:
        print(f"[cache] Reusing existing {sim_cache_path}")

    # 3. Cache independent 9-scenario 3D testbed (full-frame 480x640, 100 frames / 200 instances)
    threejs_cache_path = out_dir / "cache_threejs_9scen.pt"
    if not threejs_cache_path.is_file():
        print(
            "[cache] Extracting Cutie features for full-frame 9-scenario 3D suite (100 frames / 200 insts)..."
        )
        t0 = time.perf_counter()
        from annolid.data.body_part_dataset import fine_id_map_to_semantic_parts

        threejs_samples: List[Dict[str, Any]] = []
        with CutieDecoderFeatureTap(cutie) as tap:
            for sc_name in THREEJS_SCENARIOS:
                gt_dir = THREEJS_EVAL_ROOT / sc_name / "ground_truth"
                img_files = sorted((gt_dir / "images").glob("frame_*.jpg"))
                for img_f in img_files:
                    stem = img_f.stem
                    id_path = gt_dir / "masks" / f"{stem}_ids.png"
                    if not id_path.is_file():
                        continue
                    img_rgb = cv2.cvtColor(cv2.imread(str(img_f)), cv2.COLOR_BGR2RGB)
                    id_bgr = cv2.imread(str(id_path), cv2.IMREAD_UNCHANGED)
                    coarse_map = id_bgr[:, :, 0].astype(np.uint8)
                    fine_map = id_bgr[:, :, 1].astype(np.uint8)
                    track_map = id_bgr[:, :, 2].astype(np.uint8)
                    tids = [int(t) for t in np.unique(track_map) if int(t) > 0]
                    # Use body-only parent mask (coarse != 4) matching Parts Before Points contract
                    obj_masks = [(track_map == tid) & (coarse_map != 4) for tid in tids]
                    sem_masks = [
                        fine_id_map_to_semantic_parts(
                            track_map,
                            fine_map,
                            target_track_id=tid,
                            expand_snout_muzzle=True,
                        )
                        for tid in tids
                    ]
                    rois = extract_cutie_roi_batch_for_frame(
                        cutie,
                        cfg,
                        tap,
                        img_rgb,
                        obj_masks,
                        target_sem_masks=sem_masks,
                    )
                    for tid, roi_d in zip(tids, rois):
                        if roi_d is not None:
                            roi_d["meta"] = {
                                "scenario": sc_name,
                                "is_indomain": sc_name in THREEJS_INDOMAIN,
                                "frame": stem,
                                "track_id": tid,
                            }
                            threejs_samples.append(roi_d)
        torch.save({"samples": threejs_samples}, str(threejs_cache_path))
        print(
            f"[cache] Saved {len(threejs_samples)} full-frame 3D instances -> {threejs_cache_path} ({time.perf_counter() - t0:.1f}s)"
        )
    else:
        print(f"[cache] Reusing existing {threejs_cache_path}")

    # Load full 15,000-frame Caltech MARS JSON once for disjoint adaptation splits
    mars_all = json.loads(MARS_JSON_PATH.read_text())

    # 4. Cache Track B: ZERO-LABEL Disjoint Unlabeled MARS Distillation Pool
    #    Uses ZERO MARS human keypoints / boxes! Raw images -> YOLO11n-seg parent masks
    #    + MorphNet-v3 (ONNX) Active-QC entropy & YOLO-Seg heading consensus gating!
    unlab_cache_path = out_dir / "cache_mars_unlabeled_distill.pt"
    if not unlab_cache_path.is_file():
        print(
            "[cache] Building Track B: ZERO-LABEL disjoint Caltech MARS distillation pool..."
        )
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed + 101)
        cand_std = [i for i in range(0, 10000) if i not in forbidden_indices]
        cand_imp = [
            i for i in range(10000, len(mars_all)) if i not in forbidden_indices
        ]
        pick_unlab = sorted(
            rng.choice(cand_std, size=240, replace=False).tolist()
            + rng.choice(cand_imp, size=160, replace=False).tolist()
        )
        assert not (set(pick_unlab) & forbidden_indices), "Leakage guard failed!"

        unlab_samples: List[Dict[str, Any]] = []
        n_candidates = 0
        n_accepted = 0
        with zipfile.ZipFile(MARS_ZIP_PATH) as zf, CutieDecoderFeatureTap(cutie) as tap:
            for fi, idx in enumerate(pick_unlab):
                fname = mars_all[idx]["filename"]
                raw_bytes = zf.read(f"raw_images_top/{fname}")
                img_bgr = cv2.imdecode(
                    np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR
                )
                if img_bgr is None:
                    continue
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                h, w = img_rgb.shape[:2]

                # Zero-shot YOLO11n-seg detections (0 real labels!)
                res = yolo_seg.predict(
                    img_bgr,
                    imgsz=512,
                    conf=0.25,
                    retina_masks=True,
                    device="cpu",
                    verbose=False,
                )[0]
                if res.masks is None or res.boxes is None or len(res.boxes) == 0:
                    continue
                masks_np = res.masks.data.cpu().numpy()
                cls_np = res.boxes.cls.cpu().numpy().astype(int)
                conf_np = res.boxes.conf.cpu().numpy()
                dets = []
                parent_masks: List[Tuple[float, np.ndarray]] = []
                for mi in range(len(cls_np)):
                    cname = str(res.names[cls_np[mi]])
                    mk = masks_np[mi]
                    if mk.shape != (h, w):
                        mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_LINEAR)
                    dets.append(
                        {"class_name": cname, "score": float(conf_np[mi]), "mask": mk}
                    )
                    if cname in {"resident", "intruder"} and float(conf_np[mi]) >= 0.45:
                        b = mk > 0.5
                        area = int(np.count_nonzero(b))
                        if 1500 <= area <= 35000:
                            parent_masks.append((float(conf_np[mi]), b))
                if not parent_masks:
                    continue
                # Non-overlapping top-2 parent silhouettes
                parent_masks.sort(key=lambda x: x[0], reverse=True)
                clean_parents: List[np.ndarray] = []
                occupied = np.zeros((h, w), dtype=bool)
                for _, b in parent_masks:
                    inter = int(np.logical_and(b, occupied).sum())
                    if inter / max(1, int(b.sum())) > 0.25:
                        continue
                    b_excl = b & (~occupied)
                    if int(b_excl.sum()) < 1500:
                        continue
                    clean_parents.append(b_excl)
                    occupied |= b_excl
                    if len(clean_parents) >= 2:
                        break
                if not clean_parents:
                    continue

                # Also extract YOLO-Seg headings for cross-model consensus check
                pframe, _ = group_part_detections_to_pose_frame(
                    dets,
                    frame_index=idx,
                    image_hw=(h, w),
                    config=BodyPartPoseConfig(chirality="anatomical"),
                )
                yolo_headings: List[Tuple[np.ndarray, np.ndarray]] = []
                for inst in pframe.instances:
                    c_xy = np.mean(
                        [[inst.keypoints[k].x, inst.keypoints[k].y] for k in KP_NAMES],
                        axis=0,
                    )
                    hv = np.array(
                        [
                            inst.keypoints["nose"].x - inst.keypoints["tail_base"].x,
                            inst.keypoints["nose"].y - inst.keypoints["tail_base"].y,
                        ],
                        dtype=np.float64,
                    )
                    nrm = float(np.linalg.norm(hv))
                    if nrm > 15.0:
                        yolo_headings.append((c_xy, hv / nrm))

                accepted_masks: List[np.ndarray] = []
                accepted_sems: List[np.ndarray] = []
                for pm in clean_parents:
                    n_candidates += 1
                    # Zero-shot MorphNet-v3 (ONNX) teacher (0 real labels!)
                    mp_out = _predict_morphnet_full_frame_probs(morphnet, img_rgb, pm)
                    if mp_out is None:
                        continue
                    _, part_id, unc = mp_out
                    if unc > 0.17:
                        continue
                    # Must have head/snout + torso
                    has_head = (
                        int(np.count_nonzero((part_id == 1) | (part_id == 2))) >= 40
                    )
                    has_torso = int(np.count_nonzero(part_id == 4)) >= 200
                    if not (has_head and has_torso):
                        continue
                    # Cross-model heading consensus with YOLO-Seg (if matched)
                    ys, xs = np.nonzero(pm)
                    mc = np.array([float(xs.mean()), float(ys.mean())])
                    hy, hx = np.nonzero((part_id == 1) | (part_id == 2))
                    ty, tx = np.nonzero(part_id == 4)
                    mv = np.array(
                        [float(hx.mean() - tx.mean()), float(hy.mean() - ty.mean())]
                    )
                    mn = float(np.linalg.norm(mv))
                    if mn < 8.0:
                        continue
                    mv /= mn
                    consensus_ok = False
                    for yc, yv in yolo_headings:
                        if float(np.linalg.norm(yc - mc)) < 75.0:
                            if float(np.dot(mv, yv)) >= 0.45:
                                consensus_ok = True
                            break
                    # Accept either high-consensus OR ultra-low MorphNet uncertainty (<0.115)
                    if not (consensus_ok or unc <= 0.115):
                        continue
                    accepted_masks.append(pm)
                    accepted_sems.append(part_id.astype(np.uint8))
                    n_accepted += 1

                if not accepted_masks:
                    continue
                rois = extract_cutie_roi_batch_for_frame(
                    cutie,
                    cfg,
                    tap,
                    img_rgb,
                    accepted_masks,
                    target_sem_masks=accepted_sems,
                )
                for roi_d in rois:
                    if roi_d is not None:
                        roi_d["meta"] = {
                            "frame_index": idx,
                            "source": "mars_unlabeled_consensus",
                        }
                        unlab_samples.append(roi_d)
                if (fi + 1) % 80 == 0:
                    print(
                        f"  unlabeled MARS: {fi + 1}/{len(pick_unlab)} frames, accepted={n_accepted}/{n_candidates} "
                        f"({time.perf_counter() - t0:.1f}s)"
                    )
        torch.save(
            {
                "samples": unlab_samples,
                "n_frames_scanned": len(pick_unlab),
                "n_candidates": n_candidates,
                "n_accepted": n_accepted,
            },
            str(unlab_cache_path),
        )
        print(
            f"[cache] Saved {len(unlab_samples)} ZERO-LABEL MARS instances "
            f"(accept {n_accepted}/{n_candidates}) -> {unlab_cache_path} ({time.perf_counter() - t0:.1f}s)"
        )
    else:
        print(f"[cache] Reusing existing {unlab_cache_path}")

    # 5. Cache Track C: WEAK-KP Disjoint MARS Pool (300 frames = 600 real mice, 0 pixel part polygons!)
    #    Strictly disjoint (>=15-index guard band from mars_eval_400), stratified across 4 regimes.
    weak_cache_path = out_dir / "cache_mars_weak_kp_600.pt"
    if not weak_cache_path.is_file():
        print(
            "[cache] Building Track C: WEAK-KP disjoint Caltech MARS pool (300 frames / 600 mice)..."
        )
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed + 202)
        by_reg: Dict[str, List[int]] = {rg: [] for rg in REGIMES}
        for i, entry in enumerate(mars_all):
            if i in forbidden_indices:
                continue
            rg = _classify_mars_frame_regime(entry, i)
            if rg in by_reg:
                by_reg[rg].append(i)
        pick_weak: List[Tuple[int, str]] = []
        for rg in REGIMES:
            chosen = rng.choice(by_reg[rg], size=75, replace=False).tolist()
            for c in chosen:
                pick_weak.append((int(c), rg))
        pick_weak.sort(key=lambda x: x[0])
        assert not ({i for i, _ in pick_weak} & forbidden_indices), (
            "Leakage guard failed!"
        )

        weak_samples: List[Dict[str, Any]] = []
        n_yolo_mask = 0
        n_grabcut_mask = 0
        with zipfile.ZipFile(MARS_ZIP_PATH) as zf, CutieDecoderFeatureTap(cutie) as tap:
            for fi, (idx, rg) in enumerate(pick_weak):
                entry = mars_all[idx]
                fname = entry["filename"]
                raw_bytes = zf.read(f"raw_images_top/{fname}")
                img_bgr = cv2.imdecode(
                    np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR
                )
                if img_bgr is None:
                    continue
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                h, w = img_rgb.shape[:2]

                # Run YOLO11n-seg for clean whole-mouse silhouettes, fallback to keypoint-seeded GrabCut
                res = yolo_seg.predict(
                    img_bgr,
                    imgsz=512,
                    conf=0.20,
                    retina_masks=True,
                    device="cpu",
                    verbose=False,
                )[0]
                cand_masks: List[np.ndarray] = []
                if (
                    res.masks is not None
                    and res.boxes is not None
                    and len(res.boxes) > 0
                ):
                    masks_np = res.masks.data.cpu().numpy()
                    cls_np = res.boxes.cls.cpu().numpy().astype(int)
                    for mi in range(len(cls_np)):
                        if str(res.names[cls_np[mi]]) in {"resident", "intruder"}:
                            mk = masks_np[mi]
                            if mk.shape != (h, w):
                                mk = cv2.resize(
                                    mk, (w, h), interpolation=cv2.INTER_LINEAR
                                )
                            b = mk > 0.5
                            if int(b.sum()) >= 1200:
                                cand_masks.append(b)

                kps_pair = {
                    "black": _decode_mars_entry_kps(entry, "black"),
                    "white": _decode_mars_entry_kps(entry, "white"),
                }
                mouse_masks: List[np.ndarray] = []
                mouse_sems: List[np.ndarray] = []
                mouse_keys = ["black", "white"]
                # Match YOLO masks by 8px keypoint coverage; fallback to GrabCut if <5/7 covered
                k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
                used_cands = set()
                raw_masks: Dict[str, np.ndarray] = {}
                for mk_key in mouse_keys:
                    kps = kps_pair[mk_key]
                    best_ci, best_cov = -1, -1.0
                    for ci, cm in enumerate(cand_masks):
                        if ci in used_cands:
                            continue
                        cm_d = cv2.dilate(cm.astype(np.uint8), k_dil) > 0
                        cov = (
                            sum(
                                1
                                for kx, ky in kps.values()
                                if cm_d[
                                    int(np.clip(round(ky), 0, h - 1)),
                                    int(np.clip(round(kx), 0, w - 1)),
                                ]
                            )
                            / 7.0
                        )
                        if cov > best_cov:
                            best_cov = cov
                            best_ci = ci
                    if best_ci >= 0 and best_cov >= 5.0 / 7.0:
                        raw_masks[mk_key] = cand_masks[best_ci].copy()
                        used_cands.add(best_ci)
                        n_yolo_mask += 1
                    else:
                        partner = "white" if mk_key == "black" else "black"
                        raw_masks[mk_key] = _grabcut_mouse_mask_from_keypoints(
                            img_rgb, kps, kps_pair[partner]
                        )
                        n_grabcut_mask += 1

                # Enforce strict mutual exclusion between black and white masks
                overlap = raw_masks["black"] & raw_masks["white"]
                if np.any(overlap):
                    oy, ox = np.nonzero(overlap)
                    cb = np.mean(list(kps_pair["black"].values()), axis=0)
                    cw = np.mean(list(kps_pair["white"].values()), axis=0)
                    db = (ox - cb[0]) ** 2 + (oy - cb[1]) ** 2
                    dw = (ox - cw[0]) ** 2 + (oy - cw[1]) ** 2
                    raw_masks["black"][oy[db > dw], ox[db > dw]] = False
                    raw_masks["white"][oy[dw >= db], ox[dw >= db]] = False

                for mk_key in mouse_keys:
                    m_b = raw_masks[mk_key]
                    sem = keypoints_and_mask_to_semantic_parts(m_b, kps_pair[mk_key])
                    mouse_masks.append(m_b)
                    mouse_sems.append(sem)

                rois = extract_cutie_roi_batch_for_frame(
                    cutie, cfg, tap, img_rgb, mouse_masks, target_sem_masks=mouse_sems
                )
                for mk_key, roi_d in zip(mouse_keys, rois):
                    if roi_d is not None:
                        roi_d["meta"] = {
                            "frame_index": idx,
                            "regime": rg,
                            "mouse_key": mk_key,
                            "mouse_strain": "black_c57"
                            if mk_key == "black"
                            else "white_balbc",
                        }
                        weak_samples.append(roi_d)
                if (fi + 1) % 60 == 0:
                    print(
                        f"  weak-KP MARS: {fi + 1}/{len(pick_weak)} frames "
                        f"(yolo_m={n_yolo_mask}, grabcut_m={n_grabcut_mask}, {time.perf_counter() - t0:.1f}s)"
                    )
        torch.save(
            {
                "samples": weak_samples,
                "n_yolo_mask": n_yolo_mask,
                "n_grabcut_mask": n_grabcut_mask,
            },
            str(weak_cache_path),
        )
        print(
            f"[cache] Saved {len(weak_samples)} WEAK-KP MARS instances -> {weak_cache_path} "
            f"({time.perf_counter() - t0:.1f}s)"
        )
    else:
        print(f"[cache] Reusing existing {weak_cache_path}")


def _augment_training_batch(
    p4: torch.Tensor,
    p8: torch.Tensor,
    msk: torch.Tensor,
    img: torch.Tensor,
    sem: torch.Tensor,
    *,
    use_d4: bool = True,
    tail_drop_p: float = 0.35,
    coat_invert_p: float = 0.25,
    gray_p: float = 0.50,
    prev_prior_p: float = 0.45,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Chirality-free D4 + coat/illumination + tailless-mask + noisy-prior augmentation."""
    bsz, _, r, _ = img.shape
    p4 = p4.clone()
    p8 = p8.clone()
    msk = msk.clone()
    img = img.clone()
    sem = sem.clone()
    prev = torch.zeros((bsz, 6, r, r), dtype=torch.float32, device=img.device)

    for b in range(bsz):
        # 1. Exact chirality-free D4 dihedral symmetry (4 rotations x 2 reflections)
        if use_d4:
            rot_k = random.randint(0, 3)
            flip_h = random.random() < 0.5
            if flip_h:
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

        # 2. Random tailless-mask augmentation (matches real SAM 2.1 / Cutie tailless silhouettes)
        if random.random() < tail_drop_p:
            tail_px = sem[b] == 5
            if int(tail_px.sum().item()) > 0:
                msk[b, 0][tail_px] = 0.0
                sem[b][tail_px] = 0

        # 3. Coat & monochrome/dark-corner photometric augmentation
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

        # 4. Simulated temporal prior (55% cold-start zeros, 45% shifted+blurred soft prior)
        if random.random() < prev_prior_p:
            oh = (
                F.one_hot(sem[b].long().clamp(0, 5), num_classes=6)
                .permute(2, 0, 1)
                .float()
            )
            dx = random.randint(-3, 3)
            dy = random.randint(-3, 3)
            oh = torch.roll(oh, shifts=(dy, dx), dims=(-2, -1))
            oh = F.avg_pool2d(oh.unsqueeze(0), kernel_size=5, stride=1, padding=2)[0]
            oh = oh * random.uniform(0.55, 0.90) + (1.0 / 6.0) * 0.10
            prev[b] = oh / oh.sum(dim=0, keepdim=True).clamp(min=1e-6)

    return p4, p8, msk, img, prev, sem


def train_cutie_bps_head(
    train_samples: Sequence[Mapping[str, Any]],
    val_samples: Sequence[Mapping[str, Any]],
    *,
    cfg: CutieBodyPartSegConfig,
    init_state_dict: Optional[Mapping[str, torch.Tensor]] = None,
    epochs: int = 32,
    batch_size: int = 24,
    lr: float = 2.0e-3,
    weight_decay: float = 1.0e-4,
    anchor_lambda: float = 0.0,
    use_boundary_tversky: bool = True,
    use_d4: bool = True,
    seed: int = 42,
) -> Tuple[CutieBodyPartSegHead, Dict[str, Any]]:
    """Train or adapt CutieBodyPartSegHead on cached Cutie ROI tensors."""
    set_seed(seed)
    head = CutieBodyPartSegHead(cfg)
    anchor_params: Dict[str, torch.Tensor] = {}
    if init_state_dict is not None:
        head.load_state_dict(
            {
                k: v.float() if v.is_floating_point() else v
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

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    p4_tr = torch.stack([s["p4"].float() for s in train_samples], dim=0)
    p8_tr = torch.stack([s["p8"].float() for s in train_samples], dim=0)
    mk_tr = torch.stack([s["mask"].float() for s in train_samples], dim=0)
    im_tr = torch.stack([s["img"].float() for s in train_samples], dim=0)
    sm_tr = torch.stack([s["sem"].long() for s in train_samples], dim=0)

    p4_va = torch.stack([s["p4"].float() for s in val_samples], dim=0)
    p8_va = torch.stack([s["p8"].float() for s in val_samples], dim=0)
    mk_va = torch.stack([s["mask"].float() for s in val_samples], dim=0)
    im_va = torch.stack([s["img"].float() for s in val_samples], dim=0)
    sm_va = torch.stack([s["sem"].long() for s in val_samples], dim=0)

    n_tr = p4_tr.shape[0]
    best_val_dice = -1.0
    best_sd: Optional[Dict[str, torch.Tensor]] = None
    t0 = time.perf_counter()

    for ep in range(epochs):
        head.train()
        perm = torch.randperm(n_tr)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            if idx.numel() < 2:
                continue
            bp4, bp8, bmk, bim, bpr, bsm = _augment_training_batch(
                p4_tr[idx],
                p8_tr[idx],
                mk_tr[idx],
                im_tr[idx],
                sm_tr[idx],
                use_d4=use_d4,
            )
            opt.zero_grad(set_to_none=True)
            logits = head(bp4, bp8, bmk, bim, bpr)
            loss, _ = compute_body_part_seg_loss(
                logits, bsm, use_boundary_tversky=use_boundary_tversky
            )
            if anchor_lambda > 0.0 and anchor_params:
                reg = logits.new_tensor(0.0)
                for pname, p in head.named_parameters():
                    if pname in anchor_params:
                        reg = reg + ((p - anchor_params[pname]) ** 2).mean()
                loss = loss + float(anchor_lambda) * reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.detach().item())
            n_batches += 1
        sched.step()

        # Validate every 2 epochs + final epoch on synthetic val split (zero MARS test leakage!)
        if (ep + 1) % 2 == 0 or (ep + 1) == epochs:
            head.eval()
            with torch.inference_mode():
                val_logits = head(p4_va, p8_va, mk_va, im_va, None)
                _, val_m = compute_body_part_seg_loss(
                    val_logits, sm_va, use_boundary_tversky=use_boundary_tversky
                )
            if val_m["fg_dice"] > best_val_dice:
                best_val_dice = float(val_m["fg_dice"])
                best_sd = {
                    k: v.detach().cpu().clone() for k, v in head.state_dict().items()
                }
            if (ep + 1) % 4 == 0 or (ep + 1) == epochs:
                print(
                    f"    ep {ep + 1:2d}/{epochs}: train_loss={ep_loss / max(1, n_batches):.4f}, "
                    f"val_fg_dice={val_m['fg_dice']:.4f} (best={best_val_dice:.4f}, {time.perf_counter() - t0:.1f}s)"
                )

    if best_sd is not None:
        head.load_state_dict(best_sd)
    head.eval()
    return head, {
        "train_n": int(n_tr),
        "val_n": int(len(val_samples)),
        "epochs": int(epochs),
        "best_val_fg_dice": best_val_dice,
        "train_sec": round(time.perf_counter() - t0, 2),
        "params": int(sum(p.numel() for p in head.parameters())),
    }


def eval_cutie_bps_on_mars(
    head: CutieBodyPartSegHead,
    eval_samples: Sequence[Mapping[str, Any]],
    *,
    name: str,
    d4_tta: bool = False,
    clamp_to_mask: bool = True,
) -> Dict[str, Any]:
    """Evaluate a CutieBodyPartSegHead on cached mars_eval_400 Cutie ROI tensors."""
    head.eval()
    rows: List[Optional[Dict[str, Any]]] = []
    meta_list = [s["meta"] for s in eval_samples]
    t0 = time.perf_counter()
    for s in eval_samples:
        p4 = s["p4"].float().unsqueeze(0)
        p8 = s["p8"].float().unsqueeze(0)
        mk = s["mask"].float().unsqueeze(0)
        im = s["img"].float().unsqueeze(0)
        probs_t, unc_t = predict_cutie_body_part_probs(
            head,
            p4,
            p8,
            mk,
            im,
            None,
            d4_tta=d4_tta,
            clamp_to_mask=clamp_to_mask,
        )
        probs = probs_t[0].numpy()
        unc = float(unc_t[0].item())
        x0, y0, x1, y1 = s["roi"]
        side = x1 - x0
        scale = side / float(head.cfg.roi_size - 1)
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
        sc = score_keypoints_mars(
            pred_d, s["meta"]["gt_keypoints"], s["meta"]["body_len_px"]
        )
        sc["unc"] = unc
        rows.append(sc)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(eval_samples))
    return aggregate_mars_metrics(name, rows, meta_list, latency_ms=round(dt_ms, 2))


def eval_cutie_bps_on_dense_split(
    head: CutieBodyPartSegHead,
    samples: Sequence[Mapping[str, Any]],
    *,
    d4_tta: bool = False,
    clamp_to_mask: bool = True,
) -> Dict[str, Any]:
    """Evaluate dense Sem-5 mIoU, Coarse-3 mIoU, OOD macro, and Active-QC AUROC on dense-GT samples."""
    head.eval()
    sem5_list, c3_list, unc_list = [], [], []
    by_scen: Dict[str, List[float]] = {}
    per_part: Dict[str, List[float]] = {
        k: [] for k in ("head", "snout", "ear", "torso", "tail")
    }

    for s in samples:
        p4 = s["p4"].float().unsqueeze(0)
        p8 = s["p8"].float().unsqueeze(0)
        mk = s["mask"].float().unsqueeze(0)
        im = s["img"].float().unsqueeze(0)
        gt = s["sem"].numpy().astype(np.uint8)
        fg = mk[0, 0].numpy() > 0.35
        probs_t, unc_t = predict_cutie_body_part_probs(
            head, p4, p8, mk, im, None, d4_tta=d4_tta, clamp_to_mask=clamp_to_mask
        )
        probs = probs_t[0].numpy()
        pred = np.argmax(probs, axis=0).astype(np.uint8)
        if clamp_to_mask:
            pred = np.where(fg, np.argmax(probs[1:], axis=0) + 1, 0).astype(np.uint8)
        part_names = ("head", "snout", "ear", "torso", "tail")
        sem5_ious = []
        for cid, pname in enumerate(part_names, 1):
            p_c = pred == cid
            g_c = gt == cid
            u = int(np.logical_or(p_c, g_c).sum())
            if u > 0:
                iou = float(np.logical_and(p_c, g_c).sum()) / float(u)
                sem5_ious.append(iou)
                per_part[pname].append(iou)
        sem5_val = float(np.mean(sem5_ious)) if sem5_ious else 0.0
        pred_c3 = semantic5_to_coarse3(pred)
        gt_c3 = semantic5_to_coarse3(gt)
        c3_ious = []
        for cid in (1, 2, 3):
            u = int(np.logical_or(pred_c3 == cid, gt_c3 == cid).sum())
            if u > 0:
                c3_ious.append(
                    float(np.logical_and(pred_c3 == cid, gt_c3 == cid).sum()) / float(u)
                )
        c3_val = float(np.mean(c3_ious)) if c3_ious else 0.0
        sem5_list.append(sem5_val)
        c3_list.append(c3_val)
        unc_list.append(float(unc_t[0].item()))
        sc_name = s["meta"].get("scenario")
        if sc_name:
            by_scen.setdefault(sc_name, []).append(sem5_val)

    auroc = float(
        compute_failure_detection_auroc(
            np.array(sem5_list, dtype=np.float64),
            np.array(unc_list, dtype=np.float64),
            failure_quantile=0.25,
        )
    )
    sem5_ci = bootstrap_ci(np.array(sem5_list), seed=42)
    out: Dict[str, Any] = {
        "n": len(samples),
        "sem5_miou": float(np.mean(sem5_list)),
        "sem5_ci": [float(sem5_ci[1]), float(sem5_ci[2])],
        "coarse3_miou": float(np.mean(c3_list)),
        "auroc": auroc,
        "per_part": {k: float(np.mean(v)) if v else 0.0 for k, v in per_part.items()},
    }
    if by_scen:
        out["per_scenario"] = {k: float(np.mean(v)) for k, v in by_scen.items()}
        ind = [v for k, vs in by_scen.items() if k in THREEJS_INDOMAIN for v in vs]
        ood = [
            float(np.mean(vs)) for k, vs in by_scen.items() if k not in THREEJS_INDOMAIN
        ]
        out["indomain_sem5"] = float(np.mean(ind)) if ind else 0.0
        out["ood_macro_sem5"] = float(np.mean(ood)) if ood else 0.0
    return out


def eval_cutie_pose_v1_on_mars(
    eval_samples: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Evaluate matched-capacity Cutie-Pose v1 (582.2 KB) checkpoint on mars_eval_400."""
    pose_head, _ = load_cutie_pose_checkpoint(
        SIM2REAL_ROOT / "cutie_pose" / "cutie_pose_head_sim_v3.pt", device="cpu"
    )
    pose_head.eval()
    rows: List[Optional[Dict[str, Any]]] = []
    meta_list = [s["meta"] for s in eval_samples]
    t0 = time.perf_counter()
    with torch.inference_mode():
        for s in eval_samples:
            p4 = s["p4"].float().unsqueeze(0)
            p8 = s["p8"].float().unsqueeze(0)
            mk = s["mask"].float().unsqueeze(0)
            im = s["img"].float().unsqueeze(0)
            hm_logits, coords_norm, _ = pose_head(p4, p8, mk, im, None)
            c_xy = coords_norm[0].numpy()
            x0, y0, x1, y1 = s["roi"]
            # Map CalMS21 predicted order -> anatomical MARS GT
            pred_d = {}
            for ki, kname in enumerate(pose_head.cfg.keypoint_names):
                pred_d[CALMS_TO_ANAT.get(kname, kname)] = (
                    x0 + float(c_xy[ki, 0]) * (x1 - x0),
                    y0 + float(c_xy[ki, 1]) * (y1 - y0),
                )
            sc = score_keypoints_mars(
                pred_d, s["meta"]["gt_keypoints"], s["meta"]["body_len_px"]
            )
            # Heatmap mean entropy as uncertainty proxy
            hm_p = F.softmax(hm_logits.view(1, 7, -1), dim=-1)
            ent = -(hm_p * torch.log(hm_p.clamp(min=1e-6))).sum(dim=-1) / math.log(
                float(hm_logits.shape[-1] * hm_logits.shape[-2])
            )
            sc["unc"] = float(ent.mean().item())
            rows.append(sc)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(eval_samples))
    return aggregate_mars_metrics(
        "Cutie-Pose v1 (582KB, Sim v3)", rows, meta_list, latency_ms=round(dt_ms, 2)
    )


def eval_yolo_and_oracle_baselines_on_mars(
    eval_samples: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Evaluate Weak-KP Oracle and all 5 Parts-Before-Points YOLO baselines on mars_eval_400."""
    from ultralytics import YOLO

    meta_list = [s["meta"] for s in eval_samples]
    inst_id_to_pos = {m["instance_id"]: i for i, m in enumerate(meta_list)}
    by_frame: Dict[str, List[Mapping[str, Any]]] = {}
    for m in meta_list:
        by_frame.setdefault(m["filename"], []).append(m)
    frames_sorted = sorted(by_frame.items())
    img_paths = [str(MARS_EVAL_ROOT / "images" / fn) for fn, _ in frames_sorted]

    results: List[Dict[str, Any]] = []

    # 0. Weak-KP Oracle Ceiling
    oracle_rows: List[Optional[Dict[str, Any]]] = [None] * len(meta_list)
    for fname, insts in frames_sorted:
        npz = np.load(MARS_EVAL_ROOT / "masks" / f"{Path(fname).stem}.npz")
        for it in insts:
            fg = npz[it["mouse_key"]].astype(bool)
            sem = keypoints_and_mask_to_semantic_parts(fg, it["gt_keypoints"])
            pm = {
                "head": (sem == 1) | (sem == 2) | (sem == 3),
                "snout": sem == 2,
                "ear": sem == 3,
                "torso": sem == 4,
                "tail": sem == 5,
            }
            kps, _ = extract_pose_from_part_masks(
                pm, instance_mask=fg, config=BodyPartPoseConfig(chirality="anatomical")
            )
            pred_d = {k: (float(kps[k].x), float(kps[k].y)) for k in KP_NAMES}
            oracle_rows[inst_id_to_pos[it["instance_id"]]] = score_keypoints_mars(
                pred_d, it["gt_keypoints"], it["body_len_px"]
            )
    results.append(
        aggregate_mars_metrics("Weak-KP->Part->Pose Oracle", oracle_rows, meta_list)
    )

    # 1. Four YOLO11n-pose models
    pose_models = [
        (
            "YOLO11n-pose Sim v3 (0-shot)",
            SIM2REAL_ROOT / "runs/yolo11n_pose_sim_v3_calms7/weights/best.pt",
        ),
        (
            "Points2Points-Distill (Ctrl)",
            SIM2REAL_ROOT / "runs/yolo11n_pose_pts2pts_distill_gated/weights/last.pt",
        ),
        (
            "Parts2Points-Distill (Gated)",
            SIM2REAL_ROOT / "runs/yolo11n_pose_p2p_distill_gated/weights/last.pt",
        ),
        (
            "YOLO11n-pose Sim v3 + AL-20*",
            SIM2REAL_ROOT / "runs/yolo11n_pose_sim_v3_al20/weights/best.pt",
        ),
    ]
    for mname, ckpt in pose_models:
        model = YOLO(str(ckpt))
        rows: List[Optional[Dict[str, Any]]] = [None] * len(meta_list)
        t0 = time.perf_counter()
        for (fname, insts), res in zip(
            frames_sorted,
            model.predict(
                img_paths,
                imgsz=512,
                conf=0.20,
                device="cpu",
                verbose=False,
                stream=True,
            ),
        ):
            if res.keypoints is None or len(res.keypoints) == 0:
                continue
            kxy = res.keypoints.xy.cpu().numpy()
            if kxy.shape[0] == 0:
                continue
            gt_c = np.array(
                [np.mean(list(it["gt_keypoints"].values()), axis=0) for it in insts]
            )
            pr_c = kxy.mean(axis=1)
            cost = np.linalg.norm(pr_c[:, None, :] - gt_c[None, :, :], axis=-1)
            ri, ci = linear_sum_assignment(cost)
            for p_i, g_i in zip(ri, ci):
                if cost[p_i, g_i] > 160.0:
                    continue
                it = insts[g_i]
                pred_d = {
                    CALMS_TO_ANAT.get(kname, kname): (
                        float(kxy[p_i, ki, 0]),
                        float(kxy[p_i, ki, 1]),
                    )
                    for ki, kname in enumerate(KP_NAMES)
                }
                rows[inst_id_to_pos[it["instance_id"]]] = score_keypoints_mars(
                    pred_d, it["gt_keypoints"], it["body_len_px"]
                )
        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(meta_list))
        results.append(
            aggregate_mars_metrics(mname, rows, meta_list, latency_ms=round(dt_ms, 2))
        )

    # 2. YOLO11n-seg Body-Parts -> Pose (0-shot)
    seg_model = YOLO(
        str(SIM2REAL_ROOT / "runs/yolo11n_seg_sim_v3_bodyparts/weights/best.pt")
    )
    seg_rows: List[Optional[Dict[str, Any]]] = [None] * len(meta_list)
    t0 = time.perf_counter()
    for (fname, insts), res in zip(
        frames_sorted,
        seg_model.predict(
            img_paths,
            imgsz=512,
            conf=0.20,
            retina_masks=True,
            device="cpu",
            verbose=False,
            stream=True,
        ),
    ):
        h, w = insts[0]["height"], insts[0]["width"]
        dets = []
        if res.masks is not None and res.boxes is not None and len(res.boxes) > 0:
            masks_np = res.masks.data.cpu().numpy()
            cls_np = res.boxes.cls.cpu().numpy().astype(int)
            conf_np = res.boxes.conf.cpu().numpy()
            for mi in range(len(cls_np)):
                mk = masks_np[mi]
                if mk.shape != (h, w):
                    mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_LINEAR)
                dets.append(
                    {
                        "class_name": str(res.names[cls_np[mi]]),
                        "score": float(conf_np[mi]),
                        "mask": mk,
                    }
                )
        pframe, _ = group_part_detections_to_pose_frame(
            dets,
            frame_index=0,
            image_hw=(h, w),
            config=BodyPartPoseConfig(chirality="anatomical"),
        )
        if not pframe.instances:
            continue
        gt_c = np.array(
            [np.mean(list(it["gt_keypoints"].values()), axis=0) for it in insts]
        )
        pr_c = np.array(
            [
                np.mean(
                    [[inst.keypoints[k].x, inst.keypoints[k].y] for k in KP_NAMES],
                    axis=0,
                )
                for inst in pframe.instances
            ]
        )
        cost = np.linalg.norm(pr_c[:, None, :] - gt_c[None, :, :], axis=-1)
        ri, ci = linear_sum_assignment(cost)
        for p_i, g_i in zip(ri, ci):
            if cost[p_i, g_i] > 160.0:
                continue
            it = insts[g_i]
            inst = pframe.instances[p_i]
            pred_d = {
                k: (float(inst.keypoints[k].x), float(inst.keypoints[k].y))
                for k in KP_NAMES
            }
            seg_rows[inst_id_to_pos[it["instance_id"]]] = score_keypoints_mars(
                pred_d, it["gt_keypoints"], it["body_len_px"]
            )
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(meta_list))
    results.append(
        aggregate_mars_metrics(
            "YOLO11n-seg Body-Parts->Pose",
            seg_rows,
            meta_list,
            latency_ms=round(dt_ms, 2),
        )
    )
    return results


def eval_hybrid_cutie_morphnet_on_mars(
    head: CutieBodyPartSegHead,
    eval_samples: Sequence[Mapping[str, Any]],
    *,
    name: str,
    w_cutie: float = 0.55,
    d4_tta: bool = True,
) -> Dict[str, Any]:
    """Zero-label Dual-Prior Fusion combining Cutie-BodyPartSeg v2 + MorphNet-v3 ONNX."""
    morphnet = MousePartMorphNetPredictor.from_checkpoint(MORPHNET_ONNX, device="cpu")
    head.eval()
    rows: List[Optional[Dict[str, Any]]] = []
    meta_list = [s["meta"] for s in eval_samples]
    t0 = time.perf_counter()
    # Cache frame images & masks once per frame
    img_cache: Dict[str, Tuple[np.ndarray, Any]] = {}
    for s in eval_samples:
        fn = s["meta"]["filename"]
        if fn not in img_cache:
            im = cv2.cvtColor(
                cv2.imread(str(MARS_EVAL_ROOT / "images" / fn)), cv2.COLOR_BGR2RGB
            )
            npz = np.load(MARS_EVAL_ROOT / "masks" / f"{Path(fn).stem}.npz")
            img_cache[fn] = (im, npz)
        img_rgb, npz = img_cache[fn]
        fg_full = npz[s["meta"]["mouse_key"]].astype(bool)

        p4 = s["p4"].float().unsqueeze(0)
        p8 = s["p8"].float().unsqueeze(0)
        mk = s["mask"].float().unsqueeze(0)
        im_r = s["img"].float().unsqueeze(0)
        probs_c_t, _ = predict_cutie_body_part_probs(
            head, p4, p8, mk, im_r, None, d4_tta=d4_tta, clamp_to_mask=True
        )
        probs_c = probs_c_t[0, 1:].numpy()  # (5, 64, 64)

        mp_out = _predict_morphnet_full_frame_probs(morphnet, img_rgb, fg_full)
        x0, y0, x1, y1 = s["roi"]
        r = int(head.cfg.roi_size)
        if mp_out is not None:
            full_p_m, _, _ = mp_out
            xs = np.linspace(x0, x1, r, dtype=np.float32)
            ys = np.linspace(y0, y1, r, dtype=np.float32)
            gx, gy = np.meshgrid(xs, ys)
            probs_m = np.stack(
                [
                    cv2.remap(
                        full_p_m[c],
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
            fused = w_cutie * probs_c + (1.0 - w_cutie) * probs_m
        else:
            fused = probs_c

        fg_r = mk[0, 0].numpy() > 0.35
        fused = (fused / np.clip(fused.sum(axis=0, keepdims=True), 1e-6, None)) * fg_r[
            None
        ]
        ent = -np.sum(fused * np.log(np.clip(fused, 1e-6, 1.0)), axis=0) / math.log(5.0)
        unc = float(ent[fg_r].mean()) if np.any(fg_r) else 0.5
        part_masks = {
            "head": fused[0] + fused[1] + fused[2],
            "snout": fused[1],
            "ear": fused[2],
            "torso": fused[3],
            "tail": fused[4],
        }
        kps_roi, _ = extract_pose_from_part_masks(
            part_masks,
            instance_mask=fg_r.astype(np.float32),
            config=BodyPartPoseConfig(chirality="anatomical", min_part_area_px=2),
        )
        scale = (x1 - x0) / float(r - 1)
        pred_d = {
            k: (x0 + float(kps_roi[k].x) * scale, y0 + float(kps_roi[k].y) * scale)
            for k in KP_NAMES
        }
        sc = score_keypoints_mars(
            pred_d, s["meta"]["gt_keypoints"], s["meta"]["body_len_px"]
        )
        sc["unc"] = unc
        rows.append(sc)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(eval_samples))
    return aggregate_mars_metrics(name, rows, meta_list, latency_ms=round(dt_ms, 2))


def run_paired_significance(
    ref_entry: Mapping[str, Any],
    comparators: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Compute paired Wilcoxon (Holm-adjusted) on PCK@0.20L and exact McNemar on polarity."""
    ref_v = np.array(ref_entry["_pck20_all_vec"], dtype=np.float64)
    ref_p = np.array(ref_entry["_pol_vec"], dtype=np.int32)
    raw_rows = []
    for comp in comparators:
        if comp["name"] == ref_entry["name"]:
            continue
        cv = np.array(comp["_pck20_all_vec"], dtype=np.float64)
        cp = np.array(comp["_pol_vec"], dtype=np.int32)
        diff = ref_v - cv
        ci = bootstrap_ci(diff, seed=42)
        nz = diff[np.abs(diff) > 1e-12]
        p_w = float(wilcoxon(nz).pvalue) if nz.size >= 5 else 1.0
        b = int(((ref_p == 1) & (cp == 0)).sum())
        c = int(((ref_p == 0) & (cp == 1)).sum())
        p_m = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
        raw_rows.append(
            {
                "comparator": comp["name"],
                "delta_pck020": float(diff.mean()),
                "delta_ci": [float(ci[1]), float(ci[2])],
                "p_wilcoxon_raw": p_w,
                "p_mcnemar_pol": p_m,
                "pol_wins_losses": [b, c],
            }
        )
    # Holm-Bonferroni adjustment
    m = len(raw_rows)
    order = np.argsort([r["p_wilcoxon_raw"] for r in raw_rows])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, raw_rows[idx]["p_wilcoxon_raw"] * float(m - rank))
        running_max = max(running_max, adj)
        raw_rows[idx]["p_wilcoxon_holm"] = running_max
    return raw_rows


def stage_train_and_eval(out_dir: Path, *, seed: int = 42) -> Dict[str, Any]:
    """Train all Cutie-BodyPartSeg v2 variants and evaluate across MARS + 3D + Sim-val."""
    set_seed(seed)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    eval_mars = safe_torch_load(
        str(out_dir / "cache_mars_eval_400.pt"), map_location="cpu"
    )["samples"]
    sim_data = safe_torch_load(str(out_dir / "cache_sim_v3.pt"), map_location="cpu")
    sim_train = sim_data["train"]
    sim_val = sim_data["val"]
    threejs_eval = safe_torch_load(
        str(out_dir / "cache_threejs_9scen.pt"), map_location="cpu"
    )["samples"]
    unlab_bundle = safe_torch_load(
        str(out_dir / "cache_mars_unlabeled_distill.pt"), map_location="cpu"
    )
    unlab_mars = unlab_bundle["samples"]
    weak_bundle = safe_torch_load(
        str(out_dir / "cache_mars_weak_kp_600.pt"), map_location="cpu"
    )
    weak_mars = weak_bundle["samples"]

    print(
        f"[data] eval_mars={len(eval_mars)}, sim_train={len(sim_train)}, sim_val={len(sim_val)}, "
        f"threejs={len(threejs_eval)}, unlab_mars={len(unlab_mars)}, weak_mars={len(weak_mars)}"
    )

    mars_table: List[Dict[str, Any]] = []
    dense_3d_table: Dict[str, Any] = {}
    dense_simval_table: Dict[str, Any] = {}
    train_logs: Dict[str, Any] = {}

    # 1. Existing Parts Before Points baselines (Oracle + 5 YOLO + Cutie-Pose v1 + Cutie-BodyPartSeg v1)
    yolo_cache_path = out_dir / "cache_yolo_oracle_mars400.json"
    if yolo_cache_path.is_file():
        print(f"[eval] Reusing cached Oracle & 5 YOLO baselines from {yolo_cache_path}")
        mars_table.extend(json.loads(yolo_cache_path.read_text()))
    else:
        print(
            "[eval] Evaluating Oracle & 5 Parts-Before-Points YOLO baselines on mars_eval_400..."
        )
        yo_res = eval_yolo_and_oracle_baselines_on_mars(eval_mars)
        atomic_write_json(yolo_cache_path, yo_res)
        mars_table.extend(yo_res)
    mars_table.append(eval_cutie_pose_v1_on_mars(eval_mars))

    bps_v1, _ = load_cutie_body_part_seg_checkpoint(
        SIM2REAL_ROOT / "cutie_bodypart_seg" / "cutie_bodypart_seg_head_sim_v3.pt",
        device="cpu",
    )
    mars_table.append(
        eval_cutie_bps_on_mars(
            bps_v1,
            eval_mars,
            name="Cutie-BodyPartSeg v1 (580KB, Sim v3)",
            d4_tta=False,
            clamp_to_mask=False,
        )
    )
    mars_table.append(
        eval_cutie_bps_on_mars(
            bps_v1,
            eval_mars,
            name="Cutie-BodyPartSeg v1 (+FG Clamp)",
            d4_tta=False,
            clamp_to_mask=True,
        )
    )
    dense_3d_table["Cutie-BodyPartSeg v1 (Sim v3)"] = eval_cutie_bps_on_dense_split(
        bps_v1, threejs_eval, d4_tta=False, clamp_to_mask=False
    )
    dense_simval_table["Cutie-BodyPartSeg v1 (Sim v3)"] = eval_cutie_bps_on_dense_split(
        bps_v1, sim_val, d4_tta=False, clamp_to_mask=False
    )

    # 2. Train Track A: Cutie-BodyPartSeg v2 (Sim v3 ONLY — 0 real labels!)
    cfg_v2 = CutieBodyPartSegConfig.v2_default()
    ckpt_v2_sim_path = ckpt_dir / "cutie_bodypart_seg_v2_sim_v3.pt"
    if ckpt_v2_sim_path.is_file():
        print(f"[train] Reusing existing Track A checkpoint {ckpt_v2_sim_path}")
        bps_v2_sim, log_sim = load_cutie_body_part_seg_checkpoint(
            ckpt_v2_sim_path, device="cpu"
        )
    else:
        print(
            "[train] Track A: Training Cutie-BodyPartSeg v2 (Sim v3 ONLY, 0 real labels)..."
        )
        bps_v2_sim, log_sim = train_cutie_bps_head(
            sim_train,
            sim_val,
            cfg=cfg_v2,
            epochs=20,
            batch_size=32,
            lr=3.0e-3,
            use_boundary_tversky=True,
            use_d4=True,
            seed=seed,
        )
        save_cutie_body_part_seg_checkpoint(
            bps_v2_sim,
            ckpt_v2_sim_path,
            metadata={"regime": "sim_v3_only_zero_real", **log_sim},
        )
    log_sim["ckpt_kb"] = round(ckpt_v2_sim_path.stat().st_size / 1024.0, 1)
    train_logs["v2_sim_only"] = log_sim

    mars_table.append(
        eval_cutie_bps_on_mars(
            bps_v2_sim,
            eval_mars,
            name="Cutie-BodyPartSeg v2 (Sim v3, 1x)",
            d4_tta=False,
            clamp_to_mask=True,
        )
    )
    mars_table.append(
        eval_cutie_bps_on_mars(
            bps_v2_sim,
            eval_mars,
            name="Cutie-BodyPartSeg v2 (Sim v3 + D4-TTA)",
            d4_tta=True,
            clamp_to_mask=True,
        )
    )
    dense_3d_table["Cutie-BodyPartSeg v2 (Sim v3 + D4-TTA)"] = (
        eval_cutie_bps_on_dense_split(
            bps_v2_sim, threejs_eval, d4_tta=False, clamp_to_mask=False
        )
    )
    dense_simval_table["Cutie-BodyPartSeg v2 (Sim v3 + D4-TTA)"] = (
        eval_cutie_bps_on_dense_split(
            bps_v2_sim, sim_val, d4_tta=False, clamp_to_mask=False
        )
    )

    # 3. Train Track B: Cutie-BodyPartSeg v2 + ZERO-LABEL MARS Self-Distillation (0 human MARS labels!)
    #    1:1 mix of consensus-gated unlabeled MARS + Sim v3 replay + elastic weight anchor
    rng = np.random.default_rng(seed + 303)
    rep_n = min(len(sim_train), 280)
    rep_idx = rng.choice(len(sim_train), size=rep_n, replace=False).tolist()
    distill_train = list(unlab_mars) + [sim_train[i] for i in rep_idx]
    ckpt_v2_unlab_path = ckpt_dir / "cutie_bodypart_seg_v2_zero_label_mars_distill.pt"
    if ckpt_v2_unlab_path.is_file():
        print(f"[train] Reusing existing Track B checkpoint {ckpt_v2_unlab_path}")
        bps_v2_unlab, log_unlab = load_cutie_body_part_seg_checkpoint(
            ckpt_v2_unlab_path, device="cpu"
        )
    else:
        print(
            f"[train] Track B: Training Cutie-BodyPartSeg v2 + ZERO-LABEL MARS Distill ({len(unlab_mars)} real + {rep_n} replay)..."
        )
        bps_v2_unlab, log_unlab = train_cutie_bps_head(
            distill_train,
            sim_val,
            cfg=cfg_v2,
            init_state_dict=bps_v2_sim.state_dict(),
            epochs=12,
            batch_size=32,
            lr=1.5e-3,
            anchor_lambda=5.0e-4,
            use_boundary_tversky=True,
            use_d4=True,
            seed=seed + 1,
        )
        save_cutie_body_part_seg_checkpoint(
            bps_v2_unlab,
            ckpt_v2_unlab_path,
            metadata={
                "regime": "zero_label_mars_consensus_distill",
                "n_unlabeled_mars": len(unlab_mars),
                "n_sim_replay": rep_n,
                **log_unlab,
            },
        )
    log_unlab["ckpt_kb"] = round(ckpt_v2_unlab_path.stat().st_size / 1024.0, 1)
    log_unlab["n_unlabeled_mars"] = len(unlab_mars)
    log_unlab["n_candidates"] = int(unlab_bundle["n_candidates"])
    train_logs["v2_zero_label_mars_distill"] = log_unlab

    mars_table.append(
        eval_cutie_bps_on_mars(
            bps_v2_unlab,
            eval_mars,
            name="Cutie-BPS v2 + 0-Label MARS Distill (1x)",
            d4_tta=False,
            clamp_to_mask=True,
        )
    )
    mars_table.append(
        eval_cutie_bps_on_mars(
            bps_v2_unlab,
            eval_mars,
            name="Cutie-BPS v2 + 0-Label MARS Distill (D4)",
            d4_tta=True,
            clamp_to_mask=True,
        )
    )
    mars_table.append(
        eval_hybrid_cutie_morphnet_on_mars(
            bps_v2_unlab,
            eval_mars,
            name="Hybrid Cutie-BPS v2 + MorphNet (0-Label)",
            w_cutie=0.55,
            d4_tta=True,
        )
    )
    dense_3d_table["Cutie-BPS v2 + 0-Label MARS Distill (D4)"] = (
        eval_cutie_bps_on_dense_split(
            bps_v2_unlab, threejs_eval, d4_tta=False, clamp_to_mask=False
        )
    )
    dense_simval_table["Cutie-BPS v2 + 0-Label MARS Distill (D4)"] = (
        eval_cutie_bps_on_dense_split(
            bps_v2_unlab, sim_val, d4_tta=False, clamp_to_mask=False
        )
    )

    # 4. Train Track C: Cutie-BodyPartSeg v2 + Weak-KP MARS Scaling (N = 50, 200, 600; 0 pixel part polygons!)
    weak_scaling_models: Dict[int, CutieBodyPartSegHead] = {}
    for n_budget in (50, 200, 600):
        n_use = min(n_budget, len(weak_mars))
        # Stratified sample across 4 regimes
        by_rg: Dict[str, List[int]] = {rg: [] for rg in REGIMES}
        for wi, s in enumerate(weak_mars):
            by_rg[s["meta"]["regime"]].append(wi)
        chosen_idx: List[int] = []
        per_rg = n_use // len(REGIMES)
        rem = n_use - per_rg * len(REGIMES)
        for ri, rg in enumerate(REGIMES):
            k_take = min(len(by_rg[rg]), per_rg + (1 if ri < rem else 0))
            pick = np.linspace(0, len(by_rg[rg]) - 1, k_take, dtype=int)
            chosen_idx.extend([by_rg[rg][int(j)] for j in pick])
        sub_weak = [weak_mars[i] for i in chosen_idx]
        # Repeat small budgets gently + keep proportional Sim v3 replay so zero OOD forgetting
        repeat_k = 3 if n_budget == 50 else (2 if n_budget == 200 else 1)
        rep_sim_n = min(
            len(sim_train), max(160, min(260, len(sub_weak) * repeat_k // 2))
        )
        rep_sim_idx = rng.choice(len(sim_train), size=rep_sim_n, replace=False).tolist()
        tr_mix = sub_weak * repeat_k + [sim_train[i] for i in rep_sim_idx]
        ckpt_wk_path = ckpt_dir / f"cutie_bodypart_seg_v2_weak_kp_mars_n{n_use}.pt"
        if ckpt_wk_path.is_file():
            print(f"[train] Reusing existing Track C checkpoint {ckpt_wk_path}")
            head_wk, log_wk = load_cutie_body_part_seg_checkpoint(
                ckpt_wk_path, device="cpu"
            )
        else:
            print(
                f"[train] Track C: Training Cutie-BodyPartSeg v2 + Weak-KP MARS (N={n_use}, "
                f"mix={len(tr_mix)} incl. {rep_sim_n} sim replay)..."
            )
            head_wk, log_wk = train_cutie_bps_head(
                tr_mix,
                sim_val,
                cfg=cfg_v2,
                init_state_dict=bps_v2_sim.state_dict(),
                epochs=12,
                batch_size=32,
                lr=1.5e-3,
                anchor_lambda=5.0e-4,
                use_boundary_tversky=True,
                use_d4=True,
                seed=seed + 10 + n_budget,
            )
            save_cutie_body_part_seg_checkpoint(
                head_wk,
                ckpt_wk_path,
                metadata={
                    "regime": f"weak_kp_mars_n{n_use}",
                    "n_weak_mars": n_use,
                    **log_wk,
                },
            )
        log_wk["ckpt_kb"] = round(ckpt_wk_path.stat().st_size / 1024.0, 1)
        train_logs[f"v2_weak_kp_n{n_use}"] = log_wk
        weak_scaling_models[n_use] = head_wk

        mars_table.append(
            eval_cutie_bps_on_mars(
                head_wk,
                eval_mars,
                name=f"Cutie-BPS v2 + Weak-KP MARS (N={n_use}, D4)",
                d4_tta=True,
                clamp_to_mask=True,
            )
        )
        if n_budget in (200, 600):
            dense_3d_table[f"Cutie-BPS v2 + Weak-KP MARS (N={n_use})"] = (
                eval_cutie_bps_on_dense_split(
                    head_wk, threejs_eval, d4_tta=False, clamp_to_mask=False
                )
            )
            dense_simval_table[f"Cutie-BPS v2 + Weak-KP MARS (N={n_use})"] = (
                eval_cutie_bps_on_dense_split(
                    head_wk, sim_val, d4_tta=False, clamp_to_mask=False
                )
            )

    # 5. Backbone comparison on 40 representative Caltech MARS frames (80 mice, 10 frames/regime)
    print(
        "[eval] Backbone comparison: cutie-base-mega.orig.pth (134MB) vs cutie-sam3-bodyparts.pth (30.3MB)..."
    )
    bb_results = {}
    by_rg_fn: Dict[str, List[str]] = {rg: [] for rg in REGIMES}
    for s in eval_mars:
        fn = s["meta"]["filename"]
        rg = s["meta"]["regime"]
        if fn not in by_rg_fn[rg]:
            by_rg_fn[rg].append(fn)
    pick_bb_fns = set()
    for rg in REGIMES:
        pick_bb_fns.update(by_rg_fn[rg][:10])
    bb_sub_meta = [s["meta"] for s in eval_mars if s["meta"]["filename"] in pick_bb_fns]
    bb_by_fn: Dict[str, List[Dict[str, Any]]] = {}
    for m in bb_sub_meta:
        bb_by_fn.setdefault(m["filename"], []).append(m)

    for bb_label, bb_path in [
        ("Upstream Cutie Base Mega (133.9MB, 35.0M)", CUTIE_ORIG_WEIGHTS),
        ("Compressed Cutie-SAM3 (30.3MB, 15.8M)", CUTIE_SAM3_WEIGHTS),
    ]:
        if not bb_path.is_file():
            continue
        bb_model, bb_cfg = load_cutie_backbone(bb_path, max_internal_size=480)
        bb_samples = []
        t0 = time.perf_counter()
        with CutieDecoderFeatureTap(bb_model) as tap:
            for fname, insts in sorted(bb_by_fn.items()):
                img_rgb = cv2.cvtColor(
                    cv2.imread(str(MARS_EVAL_ROOT / "images" / fname)),
                    cv2.COLOR_BGR2RGB,
                )
                npz = np.load(MARS_EVAL_ROOT / "masks" / f"{Path(fname).stem}.npz")
                masks = [npz[it["mouse_key"]].astype(bool) for it in insts]
                rois = extract_cutie_roi_batch_for_frame(
                    bb_model, bb_cfg, tap, img_rgb, masks
                )
                for it, roi_d in zip(insts, rois):
                    roi_d["meta"] = it
                    bb_samples.append(roi_d)
        feat_sec = time.perf_counter() - t0
        m_unlab = eval_cutie_bps_on_mars(
            bps_v2_unlab, bb_samples, name=f"{bb_label} [0-Label]", d4_tta=True
        )
        m_wk = eval_cutie_bps_on_mars(
            weak_scaling_models[max(weak_scaling_models)],
            bb_samples,
            name=f"{bb_label} [Weak-KP]",
            d4_tta=True,
        )
        bb_results[bb_label] = {
            "weights_mb": round(bb_path.stat().st_size / (1024 * 1024), 2),
            "num_frames": len(bb_by_fn),
            "num_instances": len(bb_samples),
            "backbone_fps": round(len(bb_by_fn) / max(1e-6, feat_sec), 2),
            "backbone_ms_per_frame": round(
                feat_sec * 1000.0 / max(1, len(bb_by_fn)), 1
            ),
            "zero_label_pck020": round(m_unlab["pck020_all"], 4),
            "zero_label_p50_norm": round(m_unlab["p50_norm"], 4),
            "weak_kp_pck020": round(m_wk["pck020_all"], 4),
            "weak_kp_p50_norm": round(m_wk["p50_norm"], 4),
        }

    # Paired statistical tests against Cutie-BPS v2 + 0-Label MARS Distill (D4) and Weak-KP N=600
    by_name = {r["name"]: r for r in mars_table}
    sig_zero_label = run_paired_significance(
        by_name["Cutie-BPS v2 + 0-Label MARS Distill (D4)"], mars_table
    )
    sig_weak600 = run_paired_significance(
        by_name[f"Cutie-BPS v2 + Weak-KP MARS (N={max(weak_scaling_models)}, D4)"],
        mars_table,
    )

    # Strip private vectors before serializing
    clean_mars_table = [
        {k: v for k, v in r.items() if not k.startswith("_")} for r in mars_table
    ]
    payload = {
        "protocol": {
            "eval_dataset": "Caltech MARS Top-View (DOI: 10.22002/D1.2011), mars_eval_400",
            "n_eval_frames": 200,
            "n_eval_instances": 400,
            "guard_band_indices": 15,
            "seed": seed,
            "chirality": "anatomical",
            "cutie_backbone": "cutie-sam3-bodyparts.pth (30.26 MB, 15.76M params)",
        },
        "mars_400_comparison": clean_mars_table,
        "paired_significance_vs_zero_label_distill": sig_zero_label,
        "paired_significance_vs_weak_kp_n600": sig_weak600,
        "threejs_9scen_dense_eval": dense_3d_table,
        "sim_v3_val_dense_eval": dense_simval_table,
        "backbone_efficiency_mars_80": bb_results,
        "training_logs": train_logs,
    }
    atomic_write_json(out_dir / "cutie_mars_benchmark_results.json", payload)
    atomic_write_json(PAPER_RESULTS_JSON, payload)

    print("\n================ CALTECH MARS (N=400 REAL MICE) SUMMARY ================")
    for r in clean_mars_table:
        au = f"{r['auroc']:.3f}" if r["auroc"] is not None else "  —  "
        p80 = (
            f"{100 * r['pck020_at_80']:5.1f}%"
            if r["pck020_at_80"] is not None
            else "   —  "
        )
        b = 100 * r["per_strain"]["black_c57"]["pck020_all"]
        w = 100 * r["per_strain"]["white_balbc"]["pck020_all"]
        print(
            f"{r['name']:44s} | Rec={100 * r['recall']:5.1f}% | PCK20={100 * r['pck020_all']:5.1f}% "
            f"[{100 * r['pck020_all_ci'][0]:4.1f},{100 * r['pck020_all_ci'][1]:4.1f}] | "
            f"p50={r['p50_norm']:.3f}L ({r['p50_px']:4.1f}px) | Pol={100 * r['polarity']:5.1f}% | "
            f"Swp={100 * r['swap_rate']:4.1f}% | AUROC={au} (@80%={p80}) | B/W={b:4.1f}/{w:4.1f}%"
        )
    print("\n================ 9-SCENARIO INDEPENDENT 3D SUITE (N=200) ================")
    for k, v in dense_3d_table.items():
        print(
            f"{k:44s} | Sem-5={v['sem5_miou']:.3f} | Coarse-3={v['coarse3_miou']:.3f} | "
            f"InDom={v['indomain_sem5']:.3f} | OOD={v['ood_macro_sem5']:.3f} | AUROC={v['auroc']:.3f}"
        )
    print(
        "\n================ BACKBONE COMPARISON (MARS 40 FRAMES / 80 MICE) ================"
    )
    print(json.dumps(bb_results, indent=2))
    return payload


def stage_plot(results_path: Path, out_fig_dir: Path) -> None:
    """Render publication-grade multi-panel Figure 6 for Parts Before Points."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads(results_path.read_text())
    rows = data["mars_400_comparison"]
    by_name = {r["name"]: r for r in rows}

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
        }
    )

    fig, axes = plt.subplots(
        2, 2, figsize=(13.0, 8.2), gridspec_kw={"wspace": 0.28, "hspace": 0.34}
    )

    # Panel A: Unconditional PCK@0.20L (95% CI) across key methods
    pick_a = [
        ("YOLO11n-pose Sim v3 (0-shot)", "YOLO11n-pose Sim v3 (0-shot)", "#94A3B8"),
        ("Points2Points-Distill (Ctrl)", "Points2Points-Distill (Ctrl)", "#64748B"),
        ("YOLO11n-seg Body-Parts->Pose", "YOLO11n-seg Parts (0-shot)", "#F59E0B"),
        ("Parts2Points-Distill (Gated)", "Parts2Points-Distill (0 real)", "#0EA5E9"),
        ("YOLO11n-pose Sim v3 + AL-20*", "YOLO11n-pose + AL-20* (20 real)", "#8B5CF6"),
        ("Cutie-Pose v1 (582KB, Sim v3)", "Cutie-Pose v1 (582KB, Sim v3)", "#EF4444"),
        (
            "Cutie-BodyPartSeg v1 (580KB, Sim v3)",
            "Cutie-BPS v1 (580KB, Sim v3)",
            "#DC2626",
        ),
        (
            "Cutie-BodyPartSeg v2 (Sim v3, 1x)",
            "Cutie-BPS v2 (Sim v3, 1x, 0 real)",
            "#10B981",
        ),
        (
            "Cutie-BPS v2 + 0-Label MARS Distill (D4)",
            "Cutie-BPS v2 + 0-Lbl MARS Distill",
            "#059669",
        ),
        (
            "Hybrid Cutie-BPS v2 + MorphNet (0-Label)",
            "Hybrid Cutie-BPS v2 + MorphNet (0-Lbl)",
            "#0D9488",
        ),
        (
            "Cutie-BPS v2 + Weak-KP MARS (N=50, D4)",
            "Cutie-BPS v2 + Weak-KP (N=50)",
            "#2563EB",
        ),
        (
            "Cutie-BPS v2 + Weak-KP MARS (N=200, D4)",
            "Cutie-BPS v2 + Weak-KP (N=200)",
            "#1D4ED8",
        ),
        (
            "Cutie-BPS v2 + Weak-KP MARS (N=600, D4)",
            "Cutie-BPS v2 + Weak-KP (N=600)",
            "#1E3A8A",
        ),
    ]
    pick_a = [(k, lbl, c) for k, lbl, c in pick_a if k in by_name]
    ax = axes[0, 0]
    ys = np.arange(len(pick_a))
    vals = [100.0 * by_name[k]["pck020_all"] for k, _, _ in pick_a]
    lo = [
        max(0.0, 100.0 * (by_name[k]["pck020_all"] - by_name[k]["pck020_all_ci"][0]))
        for k, _, _ in pick_a
    ]
    hi = [
        max(0.0, 100.0 * (by_name[k]["pck020_all_ci"][1] - by_name[k]["pck020_all"]))
        for k, _, _ in pick_a
    ]
    cols = [c for _, _, c in pick_a]
    ax.barh(ys, vals, xerr=[lo, hi], color=cols, alpha=0.90, capsize=2.5, height=0.72)
    if "Weak-KP->Part->Pose Oracle" in by_name:
        ov = 100.0 * by_name["Weak-KP->Part->Pose Oracle"]["pck020_all"]
        ax.axvline(ov, color="#0F172A", linestyle="--", linewidth=1.2)
        ax.text(
            ov - 1.5,
            0.35,
            f"Weak-KP Oracle\n({ov:.1f}%)",
            ha="right",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(
                boxstyle="round,pad=0.22",
                fc="white",
                ec="#94A3B8",
                lw=0.7,
                alpha=0.95,
            ),
        )
    ax.set_yticks(ys)
    ax.set_yticklabels([lbl for _, lbl, _ in pick_a], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 102)
    ax.set_xlabel("Unconditional PCK@0.20L (%) [95% Bootstrap CI]")
    ax.set_title("A. External Caltech MARS (400 Mice, 4 Regimes)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for i, (v, h_err) in enumerate(zip(vals, hi)):
        ax.text(
            min(97.5, v + h_err + 1.0),
            i,
            f"{v:.1f}%",
            va="center",
            fontsize=7.3,
            fontweight="bold",
        )

    # Panel B: Coat/Strain Collapse Fix (Black C57 vs White BALB/c PCK@0.20L)
    ax = axes[0, 1]
    strain_keys = [
        ("Cutie-Pose v1 (582KB, Sim v3)", "Cutie-Pose\nv1"),
        ("Cutie-BodyPartSeg v1 (580KB, Sim v3)", "Cutie-BPS\nv1"),
        ("Cutie-BodyPartSeg v2 (Sim v3 + D4-TTA)", "Cutie-BPS v2\n(Sim v3)"),
        ("Cutie-BPS v2 + 0-Label MARS Distill (D4)", "Cutie-BPS v2\n(0-Lbl MARS)"),
        ("Parts2Points-Distill (Gated)", "P2P-Distill\n(0-Lbl)"),
        ("Cutie-BPS v2 + Weak-KP MARS (N=600, D4)", "Cutie-BPS v2\n(Weak-KP 600)"),
    ]
    strain_keys = [(k, lbl) for k, lbl in strain_keys if k in by_name]
    xs = np.arange(len(strain_keys))
    w_bar = 0.36
    b_vals = [
        100.0 * by_name[k]["per_strain"]["black_c57"]["pck020_all"]
        for k, _ in strain_keys
    ]
    w_vals = [
        100.0 * by_name[k]["per_strain"]["white_balbc"]["pck020_all"]
        for k, _ in strain_keys
    ]
    ax.bar(
        xs - w_bar / 2,
        b_vals,
        width=w_bar,
        color="#1E293B",
        label="Black C57BL/6 (n=200)",
    )
    ax.bar(
        xs + w_bar / 2,
        w_vals,
        width=w_bar,
        color="#CBD5E1",
        edgecolor="#334155",
        linewidth=0.9,
        label="White BALB/c (n=200)",
    )
    for i, (bv, wv) in enumerate(zip(b_vals, w_vals)):
        ax.text(
            i - w_bar / 2,
            bv + 1.2,
            f"{bv:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
        )
        ax.text(
            i + w_bar / 2,
            wv + 1.2,
            f"{wv:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
        )
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in strain_keys], fontsize=7.6)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Unconditional PCK@0.20L (%)")
    ax.set_title("B. Eliminating White-Mouse Coat Collapse (B vs. W)")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Per-Regime Heatmap across the 4 Caltech MARS Regimes
    ax = axes[1, 0]
    hm_keys = [
        ("Cutie-Pose v1 (582KB, Sim v3)", "Cutie-Pose v1"),
        ("Cutie-BodyPartSeg v1 (580KB, Sim v3)", "Cutie-BPS v1"),
        ("Cutie-BodyPartSeg v2 (Sim v3 + D4-TTA)", "Cutie-BPS v2 (Sim v3)"),
        ("Parts2Points-Distill (Gated)", "P2P-Distill (0 real)"),
        ("Cutie-BPS v2 + 0-Label MARS Distill (D4)", "Cutie-BPS v2 (0-Lbl MARS)"),
        ("Hybrid Cutie-BPS v2 + MorphNet (0-Label)", "Hybrid Cutie-v2 + MorphNet"),
        ("Cutie-BPS v2 + Weak-KP MARS (N=200, D4)", "Cutie-BPS v2 (Weak N=200)"),
        ("Cutie-BPS v2 + Weak-KP MARS (N=600, D4)", "Cutie-BPS v2 (Weak N=600)"),
    ]
    hm_keys = [(k, lbl) for k, lbl in hm_keys if k in by_name]
    mat = np.array(
        [
            [100.0 * by_name[k]["per_regime"][rg]["pck020_all"] for rg in REGIMES]
            for k, _ in hm_keys
        ],
        dtype=np.float64,
    )
    im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=15.0, vmax=95.0)
    ax.set_xticks(np.arange(len(REGIMES)))
    ax.set_xticklabels(
        ["Standard\nSeparated", "Close\nSocial", "Head\nImplant", "Curled /\nCompact"],
        fontsize=8.0,
    )
    ax.set_yticks(np.arange(len(hm_keys)))
    ax.set_yticklabels([lbl for _, lbl in hm_keys], fontsize=7.6)
    ax.set_title("C. Per-Regime Unconditional PCK@0.20L (%)")
    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            v = mat[r_i, c_i]
            ax.text(
                c_i,
                r_i,
                f"{v:.1f}%",
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color="white" if v < 62 else "#0F172A",
            )
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, label="PCK@0.20L (%)")

    # Panel D: Zero OOD Forgetting on Independent 9-Scenario 3D Suite (Sem-5 vs OOD Macro)
    ax = axes[1, 1]
    d3 = data.get("threejs_9scen_dense_eval", {})
    d3_order = [
        ("Cutie-BodyPartSeg v1 (Sim v3)", "Cutie-BPS v1\n(Sim v3)"),
        ("Cutie-BodyPartSeg v2 (Sim v3 + D4-TTA)", "Cutie-BPS v2\n(Sim v3)"),
        ("Cutie-BPS v2 + 0-Label MARS Distill (D4)", "Cutie-BPS v2\n(0-Lbl MARS)"),
        ("Cutie-BPS v2 + Weak-KP MARS (N=200)", "Cutie-BPS v2\n(Weak N=200)"),
        ("Cutie-BPS v2 + Weak-KP MARS (N=600)", "Cutie-BPS v2\n(Weak N=600)"),
    ]
    d3_order = [(k, lbl) for k, lbl in d3_order if k in d3]
    xd = np.arange(len(d3_order))
    sem5_v = [d3[k]["sem5_miou"] for k, _ in d3_order]
    ood_v = [d3[k]["ood_macro_sem5"] for k, _ in d3_order]
    c3_v = [d3[k]["coarse3_miou"] for k, _ in d3_order]
    ax.bar(xd - 0.25, sem5_v, width=0.24, color="#0EA5E9", label="9-Scen Sem-5 mIoU")
    ax.bar(xd, ood_v, width=0.24, color="#10B981", label="7-Shift OOD Macro")
    ax.bar(xd + 0.25, c3_v, width=0.24, color="#6366F1", label="Coarse-3 mIoU")
    for i, (s5, oo, c3) in enumerate(zip(sem5_v, ood_v, c3_v)):
        ax.text(
            i - 0.25,
            s5 + 0.015,
            f"{s5:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
        )
        ax.text(
            i,
            oo + 0.015,
            f"{oo:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
        )
        ax.text(
            i + 0.25,
            c3 + 0.015,
            f"{c3:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
        )
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in d3_order], fontsize=7.5)
    ax.set_ylim(0.0, 0.78)
    ax.set_ylabel("Dense Pixel Segmentation mIoU")
    ax.set_title("D. Zero OOD Forgetting on 9-Scenario 3D Suite (200 Insts)")
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    out_fig_dir.mkdir(parents=True, exist_ok=True)
    p_pdf = out_fig_dir / "fig6_caltech_mars_and_cutie_v2.pdf"
    p_png = out_fig_dir / "fig6_caltech_mars_and_cutie_v2.png"
    fig.savefig(p_pdf, bbox_inches="tight")
    fig.savefig(p_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {p_pdf} and {p_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("cache", "train-eval", "plot", "all"),
        default="all",
        nargs="?",
    )
    parser.add_argument("--out-dir", type=Path, default=STUDY_OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.stage in ("cache", "all"):
        stage_cache_all(args.out_dir, seed=args.seed)
    if args.stage in ("train-eval", "all"):
        stage_train_and_eval(args.out_dir, seed=args.seed)
    if args.stage in ("plot", "all"):
        stage_plot(
            args.out_dir / "cutie_mars_benchmark_results.json",
            REPO_ROOT / "paper" / "parts_before_points" / "figures",
        )


if __name__ == "__main__":
    main()
