#!/usr/bin/env python3
"""Residual-risk closure experiment suite for Parts Before Points.

Directly addresses all residual scientific boundaries identified by the Round-3
8-expert panel without modifying previously verified evaluation caches:

  Part A (hrnet_baselines):
    - 29.31M Top-Down HRNet-W32 (256x256, DARK + Flip-TTA, trained on the 3,950-image
      11-lab TopViewMouse-5K LOO split) evaluated on exact 100%-recall tracked-mask
      tight boxes across MARS-400 (100% OOD), TVM5K-13labs, and Tri-Mouse (100% OOD).
    - 4.30M FastPose-TVM5K HRNet-W18s (HRNet-W32 distilled, raw RGB) and replay-
      regularized MARS fine-tuned checkpoints (N=10, N=50).

  Part B (automask_multilab):
    - Zero-GT-box automatic detection -> SAM 2.1 Base -> Cutie-BPS v2 & MorphNet-v3
      evaluated on both Tri-Mouse (8 videos, 328 mice) and TVM5K (13 labs, 245 mice)
      using (i) strictly zero-label P2P-Distill boxes and (ii) FastPose-TVM5K R18 boxes.

  Part C (morphnet_3seed_target_calib):
    - True 3-seed (42, 123, 777, ddof=1) MorphNet-v3 adaptation on (i) 100% pure-
      synthetic dt_v4_core (0 real pixels/photometry) and (ii) dt_v4_all_iso, with
      exact winning-orientation forward-difference Jacobian audit.
    - 3-seed Unsupervised Target-Cohort Entropy Alignment (target-Z and target-IQR)
      for polarity-gated log-opinion pooling (0 real labels).

  Part D (mps_latency):
    - Unified single-session steady-state Apple M2 CPU & MPS streaming VOS
      benchmark (15 warmup + 15 timed distinct 1024x570 MARS frames, 2 mice/frame):
      Cutie 35.0M vs. 15.8M, full realistic glue (mask decode + host transfer +
      ROI discovery vs. ROI crop + prev-prob warp), Cutie-BPS v2 2-ROI head,
      geometric solver, and directly timed full end-to-end streaming loop.

  Part E (sturman_dlcfree_temporal):
    - DLC-free independent per-video median-background foreground detection -> SAM 2.1
      -> static Cutie-BPS v2 and 5-frame strided (+/-12f: offsets -12,-6,0,+6,+12)
      temporal MorphNet-v3 part kinematics across all 8 Sturman OFT videos
      (0 DLC boxes/corners) in uniform-fp32 8-video LOVO classification.

  Part F (calms21_expanded):
    - Expanded 8-episode strictly untouched CalMS21 streaming VOS cohort drawn from
      mouse079, mouse080, and mouse084 (excluding Real2Sim mouse075), with exact
      8-episode paired Wilcoxon tests and fallback telemetry.

Outputs atomically to:
  paper/parts_before_points/parts_before_points_residual_suite.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from annolid.pose.hrnet import TopDownPosePredictor  # noqa: E402
from annolid.pose.predictor import FastPosePredictor  # noqa: E402
from annolid.postprocessing.body_part_to_pose import (  # noqa: E402
    BodyPartPoseConfig,
    extract_pose_from_part_masks,
)
from annolid.segmentation.cutie_vos.model.cutie_body_part_seg import (  # noqa: E402
    load_cutie_body_part_seg_checkpoint,
    predict_cutie_body_part_probs,
)
from annolid.segmentation.mouse_part_network import (  # noqa: E402
    MousePartMorphNetPredictor,
    fine_tune_mouse_part_morph_net,
)
from annolid.utils.atomic_io import atomic_write_json  # noqa: E402
from annolid.utils.safe_torch_load import safe_torch_load  # noqa: E402

import run_parts_before_points_eval_suite as es  # noqa: E402

InferenceCore = es.InferenceCore
image_to_torch = es.image_to_torch

OUT_JSON = (
    REPO_ROOT
    / "paper"
    / "parts_before_points"
    / "parts_before_points_residual_suite.json"
)
RESIDUAL_CKPT_DIR = (
    REPO_ROOT / "output" / "digital_twin_v4_benchmark" / "checkpoints" / "residual_v3"
)
RESIDUAL_CKPT_DIR.mkdir(parents=True, exist_ok=True)

HRNET_DIR = REPO_ROOT / "output" / "fastpose_hrnet_v24_bench"
STURMAN_VID_DIR = REPO_ROOT / "output" / "open_datasets" / "sturman_oft" / "videos"
OOD_TVM5K_LABS = {"openfield-Pranav-2018-08-20", "TriMouse"}
SEEDS = (42, 123, 777)


def _load_or_init_residual() -> Dict[str, Any]:
    if OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))
    return {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parts": {},
    }


def _save_residual(payload: Dict[str, Any]) -> None:
    payload["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    atomic_write_json(OUT_JSON, payload)


def _load_eval_caches() -> Tuple[
    List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]
]:
    mars_eval = safe_torch_load(
        es.MARS_STUDY_DIR / "cache_mars_eval_400.pt", map_location="cpu"
    )["samples"]
    tvm5k_eval = safe_torch_load(
        es.CACHE_ROOT / "cache_tvm5k_test.pt", map_location="cpu"
    )["samples"]
    trimouse_eval = safe_torch_load(
        es.CACHE_ROOT / "cache_trimouse_eval.pt", map_location="cpu"
    )["samples"]
    return mars_eval, tvm5k_eval, trimouse_eval


def _build_tvm5k_image_index() -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    for p in es.TVM5K_ROOT.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            mapping[p.name] = p
    return mapping


def _resolve_sample_image_path(
    suite_name: str,
    sample: Mapping[str, Any],
    tvm5k_map: Mapping[str, Path],
) -> Path:
    meta = sample["meta"]
    if suite_name == "mars_400":
        return es.MARS_EVAL_ROOT / "images" / str(meta["filename"])
    if suite_name == "tvm5k_13labs":
        return tvm5k_map[str(meta["file_name"])]
    if suite_name == "trimouse_3mice":
        return es.TRIMOUSE_ROOT / str(meta["video"]) / str(meta["file_name"])
    raise ValueError(f"Unknown suite {suite_name}")


def _cluster_id_for(suite_name: str, sample: Mapping[str, Any]) -> str:
    meta = sample["meta"]
    if suite_name == "mars_400":
        return str(meta["filename"])
    if suite_name == "tvm5k_13labs":
        return str(meta.get("source_dataset", "unknown"))
    if suite_name == "trimouse_3mice":
        return str(meta.get("video", "unknown"))
    return "unknown"


def _extract_kps_from_cutie_probs(
    probs6: np.ndarray,
    mask_64: np.ndarray,
    roi: Tuple[float, float, float, float],
) -> Dict[str, Tuple[float, float]]:
    rx0, ry0, rx1, ry1 = roi
    scale = (rx1 - rx0) / float(probs6.shape[-1] - 1)
    pm = {
        "head": probs6[1] + probs6[2] + probs6[3],
        "snout": probs6[2],
        "ear": probs6[3],
        "torso": probs6[4],
        "tail": probs6[5],
    }
    kps_r, _ = extract_pose_from_part_masks(
        pm,
        instance_mask=mask_64,
        config=BodyPartPoseConfig(chirality="anatomical", min_part_area_px=2),
    )
    return {
        k: (rx0 + float(kps_r[k].x) * scale, ry0 + float(kps_r[k].y) * scale)
        for k in es.KP_NAMES
    }


def _extract_kps_from_morphnet_crop(
    morph_pred: MousePartMorphNetPredictor,
    rgb_crop: np.ndarray,
    mask_crop: np.ndarray,
    ox0: float,
    oy0: float,
) -> Optional[Dict[str, Tuple[float, float]]]:
    morph_pred.reset_temporal_state()
    out = morph_pred.predict_instance(
        rgb_crop, mask_crop.astype(bool), camera_view="top"
    )
    if out is None:
        return None
    crop_o, res_o = out
    cx0, cy0, cx1, cy1 = [int(v) for v in crop_o.crop_bbox]
    wp = res_o.work_part_probs.astype(np.float32)
    ch, cw = cy1 - cy0, cx1 - cx0
    if wp.shape[1:] != (ch, cw):
        wp = np.stack(
            [
                cv2.resize(wp[c], (cw, ch), interpolation=cv2.INTER_LINEAR)
                for c in range(5)
            ],
            axis=0,
        )
    fg_sub = mask_crop[cy0:cy1, cx0:cx1].astype(np.float32)
    pm = {
        "head": wp[0] + wp[1] + wp[2],
        "snout": wp[1],
        "ear": wp[2],
        "torso": wp[3],
        "tail": wp[4],
    }
    kps_s, _ = extract_pose_from_part_masks(
        pm,
        instance_mask=fg_sub,
        config=BodyPartPoseConfig(chirality="anatomical", min_part_area_px=2),
    )
    return {
        k: (ox0 + float(cx0) + float(kps_s[k].x), oy0 + float(cy0) + float(kps_s[k].y))
        for k in es.KP_NAMES
    }


def _paired_map_wilcoxon(
    a_map: Mapping[str, float],
    b_map: Mapping[str, float],
    keys: Sequence[str],
) -> Dict[str, Any]:
    diffs = np.array(
        [float(a_map[k]) - float(b_map[k]) for k in keys], dtype=np.float64
    )
    wins = int(np.sum(diffs > 1e-9))
    losses = int(np.sum(diffs < -1e-9))
    ties = int(len(diffs) - wins - losses)
    nz = diffs[np.abs(diffs) > 1e-9]
    p_val = 1.0 if len(nz) == 0 else float(wilcoxon(nz, method="exact").pvalue)
    return {
        "n": len(keys),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_diff": round(float(np.mean(diffs)), 2),
        "p_wilcoxon": round(p_val, 6),
    }


# =============================================================================
# Part A: High-Capacity Top-Down HRNet-W32, Multi-Animal HRNet-W18s & Replay FT
# =============================================================================


def _eval_topdown_hrnet_on_cache(
    td_pred: TopDownPosePredictor,
    suite_name: str,
    samples: Sequence[Mapping[str, Any]],
    tvm5k_map: Mapping[str, Path],
) -> Dict[str, Any]:
    """Evaluate 29.31M Top-Down HRNet-W32 on exact 100%-recall tracked-mask tight bboxes."""
    kp_names = list(td_pred.config.keypoint_names)
    images_rgb: List[np.ndarray] = []
    bboxes: List[Tuple[float, float, float, float]] = []
    img_cache: Dict[Path, np.ndarray] = {}

    for s in samples:
        ip = _resolve_sample_image_path(suite_name, s, tvm5k_map)
        if ip not in img_cache:
            bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Cannot read image: {ip}")
            img_cache[ip] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = img_cache[ip]
        h_f, w_f = rgb.shape[:2]
        images_rgb.append(rgb)

        # Compute exact tight tracked-mask bounding box (TopDownPosePredictor applies 1.25x padding)
        if suite_name == "mars_400":
            m_full = es._load_mars_full_mask(s["meta"], s, h_f, w_f)
            ys, xs = np.nonzero(m_full)
            if ys.size >= 4:
                bbox = (
                    float(xs.min()),
                    float(ys.min()),
                    float(xs.max()) + 1.0,
                    float(ys.max()) + 1.0,
                )
            else:
                bbox = tuple(float(v) for v in s["roi"])  # type: ignore[assignment]
        elif "mask_crop" in s and "crop_bbox" in s:
            ox0, oy0 = float(s["crop_bbox"][0]), float(s["crop_bbox"][1])
            ys, xs = np.nonzero(np.asarray(s["mask_crop"], dtype=bool))
            if ys.size >= 4:
                bbox = (
                    ox0 + float(xs.min()),
                    oy0 + float(ys.min()),
                    ox0 + float(xs.max()) + 1.0,
                    oy0 + float(ys.max()) + 1.0,
                )
            else:
                bbox = tuple(float(v) for v in s["crop_bbox"])  # type: ignore[assignment]
        else:
            bbox = tuple(float(v) for v in s["roi"])  # type: ignore[assignment]
        bboxes.append(bbox)

    coords, _scores = td_pred.predict_crops_rgb(images_rgb, bboxes, batch_size=32)

    pcks: List[float] = []
    p50s: List[float] = []
    pols: List[float] = []
    swps: List[float] = []
    clusters: List[str] = []
    pred_dets: List[float] = []
    gt_dets: List[float] = []
    by_group_pcks: Dict[str, List[float]] = defaultdict(list)
    by_strain_pcks: Dict[str, List[float]] = defaultdict(list)

    kp_field = "gt_keypoints" if suite_name == "mars_400" else "gt_kps"
    bl_field = "body_len_px" if suite_name == "mars_400" else "body_len"

    for idx, s in enumerate(samples):
        meta = s["meta"]
        pred_map = {
            kp_names[k]: (float(coords[idx, k, 0]), float(coords[idx, k, 1]))
            for k in range(len(kp_names))
            if kp_names[k] in es.KP_NAMES
        }
        gt_kps = meta[kp_field]
        bl = float(meta[bl_field])
        if all(k in pred_map for k in ("nose", "neck", "left_ear", "right_ear")):
            hv = np.array(pred_map["nose"]) - np.array(pred_map["neck"])
            lr = np.array(pred_map["left_ear"]) - np.array(pred_map["right_ear"])
            pred_dets.append(float(hv[0] * lr[1] - hv[1] * lr[0]))
        if all(k in gt_kps for k in ("nose", "neck", "left_ear", "right_ear")):
            hv = np.array(gt_kps["nose"]) - np.array(gt_kps["neck"])
            lr = np.array(gt_kps["left_ear"]) - np.array(gt_kps["right_ear"])
            gt_dets.append(float(hv[0] * lr[1] - hv[1] * lr[0]))

        sc = es._score_fastpose_instance_strict(pred_map, gt_kps, bl)
        pck = float(sc["pck020"]) * 100.0
        pcks.append(pck)
        if math.isfinite(float(sc["p50_norm"])):
            p50s.append(float(sc["p50_norm"]))
        pols.append(float(bool(sc["pol"])) * 100.0)
        swps.append(float(bool(sc["swap"])) * 100.0)
        clusters.append(_cluster_id_for(suite_name, s))
        grp = str(
            meta.get("regime")
            or meta.get("source_dataset")
            or meta.get("video")
            or "all"
        )
        by_group_pcks[grp].append(pck)
        strain = meta.get("mouse_strain")
        if strain:
            by_strain_pcks[str(strain)].append(pck)

    m_obs, ci_lo, ci_hi = es.cluster_block_bootstrap_ci(
        pcks, clusters, n_boot=2000, seed=42
    )
    out: Dict[str, Any] = {
        "n_total": len(samples),
        "recall_pct": 100.0,
        "pck020": round(float(m_obs), 2),
        "pck020_ci95_cluster": [round(float(ci_lo), 2), round(float(ci_hi), 2)],
        "p50_norm": round(float(np.median(p50s)), 4) if p50s else None,
        "polarity": round(float(np.mean(pols)), 2) if pols else None,
        "swap": round(float(np.mean(swps)), 2) if swps else None,
        "median_pred_det": round(float(np.median(pred_dets)), 2) if pred_dets else 0.0,
        "median_gt_det": round(float(np.median(gt_dets)), 2) if gt_dets else 0.0,
        "by_group": {
            g: {"n": len(v), "pck020": round(float(np.mean(v)), 2)}
            for g, v in sorted(by_group_pcks.items())
        },
        "by_strain": {
            st: round(float(np.mean(v)), 2) for st, v in sorted(by_strain_pcks.items())
        },
    }
    if suite_name == "tvm5k_13labs":
        iid_vals = [
            float(np.mean(v))
            for g, v in by_group_pcks.items()
            if g not in OOD_TVM5K_LABS
        ]
        ood_vals = [
            float(np.mean(v)) for g, v in by_group_pcks.items() if g in OOD_TVM5K_LABS
        ]
        out["iid_labs_macro_pck020"] = round(float(np.mean(iid_vals)), 2)
        out["ood_labs_macro_pck020"] = round(float(np.mean(ood_vals)), 2)
    if suite_name == "trimouse_3mice":
        unt_pcks = [
            p
            for g, vals in by_group_pcks.items()
            if g != "videocompressed0"
            for p in vals
        ]
        out["untouched_7vid_pooled_pck020"] = round(float(np.mean(unt_pcks)), 2)
    return out


def _build_grouped_frames(
    mars_eval: Sequence[Mapping[str, Any]],
    tvm5k_eval: Sequence[Mapping[str, Any]],
    trimouse_eval: Sequence[Mapping[str, Any]],
    tvm5k_map: Mapping[str, Path],
) -> Tuple[
    List[Tuple[Path, str, List[Dict[str, Any]]]],
    List[Tuple[Path, str, List[Dict[str, Any]]]],
    List[Tuple[Path, str, List[Dict[str, Any]]]],
]:
    by_mars: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in mars_eval:
        by_mars[str(s["meta"]["filename"])].append(dict(s["meta"]))
    mars_frames = [
        (es.MARS_EVAL_ROOT / "images" / fn, fn, metas)
        for fn, metas in sorted(by_mars.items())
    ]

    by_tvm: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for s in tvm5k_eval:
        m = s["meta"]
        by_tvm[(str(m["source_dataset"]), str(m["file_name"]))].append(dict(m))
    tvm_frames = [
        (tvm5k_map[fn], lab, metas)
        for (lab, fn), metas in sorted(by_tvm.items())
        if fn in tvm5k_map
    ]

    by_tri: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for s in trimouse_eval:
        m = s["meta"]
        by_tri[(str(m["video"]), str(m["file_name"]))].append(dict(m))
    tri_frames = [
        (es.TRIMOUSE_ROOT / vid / fn, vid, metas)
        for (vid, fn), metas in sorted(by_tri.items())
    ]
    return mars_frames, tvm_frames, tri_frames


def run_hrnet_and_replay_baselines(device: str) -> Dict[str, Any]:
    print("\n=== Part A: Top-Down HRNet-W32 (29.3M), HRNet-W18s & Replay MARS FT ===")
    mars_eval, tvm5k_eval, trimouse_eval = _load_eval_caches()
    tvm5k_map = _build_tvm5k_image_index()
    out: Dict[str, Any] = {}

    # 1. 29.31M Top-Down HRNet-W32 (exact SuperAnimal-TopViewMouse top-down backbone class)
    td_ckpt = HRNET_DIR / "td_hrnet_w32" / "best.pt"
    td_pred = TopDownPosePredictor(
        td_ckpt, backend="torch", device=device, flip_tta=True, use_dark=True
    )
    td_res: Dict[str, Any] = {
        "checkpoint": str(td_ckpt.relative_to(REPO_ROOT)),
        "backbone": "hrnet_w32",
        "params_m": 29.31,
        "input_size": [256, 256],
        "protocol": "tracked_mask_tight_bbox_100pct_recall_DARK_FlipTTA",
        "train_split": "3,950 real TVM5K LOO images (11 labs; holding out OpenField-Pranav, TriMouse, and all MARS)",
    }
    for sname, scache in [
        ("mars_400", mars_eval),
        ("tvm5k_13labs", tvm5k_eval),
        ("trimouse_3mice", trimouse_eval),
    ]:
        t0 = time.perf_counter()
        td_res[sname] = _eval_topdown_hrnet_on_cache(td_pred, sname, scache, tvm5k_map)
        r = td_res[sname]
        print(
            f"  [TD HRNet-W32 29.3M] {sname}: PCK={r['pck020']:.2f}% "
            f"CI={r['pck020_ci95_cluster']} pol={r['polarity']} swp={r['swap']} "
            f"det={r['median_pred_det']}/{r['median_gt_det']} "
            f"B/W={r['by_strain']} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    out["topdown_hrnet_w32_tvm5k"] = td_res
    del td_pred
    gc.collect()

    # 2. Multi-animal Raw-RGB HRNet-W18s & Replay-Regularized MARS N=10/N=50
    mars_frames, tvm_frames, tri_frames = _build_grouped_frames(
        mars_eval, tvm5k_eval, trimouse_eval, tvm5k_map
    )

    fp_models = [
        (
            "fastpose_tvm5k_hrnet18s",
            HRNET_DIR / "supermouse_v24_hrnet18s_distilled" / "best.pt",
            "hrnet_w18_small_v2 (4.30M, 192x256, HRNet-W32 distilled on 3,950 TVM5K LOO)",
        ),
        (
            "fastpose_tvm5k_mars_n10_replay",
            HRNET_DIR / "mars_v24_n10_replay27kp" / "best.pt",
            "resnet18 (3.33M, 192x320, 30ep MARS N=10 + 27-kp TVM5K replay)",
        ),
        (
            "fastpose_tvm5k_mars_n50_replay",
            HRNET_DIR / "mars_v24_n50_replay27kp" / "best.pt",
            "resnet18 (3.33M, 192x320, 30ep MARS N=50 + 27-kp TVM5K replay)",
        ),
    ]
    for mkey, ckpt, desc in fp_models:
        pred = FastPosePredictor(
            ckpt,
            device=device,
            center_threshold=0.22,
            kp_threshold=0.10,
            max_instances=6,
        )
        mres: Dict[str, Any] = {
            "checkpoint": str(ckpt.relative_to(REPO_ROOT)),
            "description": desc,
        }
        for sname, frames, kp_f, bl_f, grp_k, str_k in [
            (
                "mars_400",
                mars_frames,
                "gt_keypoints",
                "body_len_px",
                "regime",
                "mouse_strain",
            ),
            ("tvm5k_13labs", tvm_frames, "gt_kps", "body_len", "source_dataset", None),
            ("trimouse_3mice", tri_frames, "gt_kps", "body_len", "video", None),
        ]:
            t0 = time.perf_counter()
            r = es._eval_fastpose_on_grouped_frames(
                pred,
                frames,
                kp_field=kp_f,
                bl_field=bl_f,
                group_key=grp_k,
                strain_key=str_k,
            )
            r_clean = es._strip_raw(r)
            if sname == "tvm5k_13labs":
                by_g = r_clean["by_group"]
                iid_v = [
                    v["uncond_pck020"]
                    for g, v in by_g.items()
                    if g not in OOD_TVM5K_LABS
                ]
                ood_v = [
                    v["uncond_pck020"] for g, v in by_g.items() if g in OOD_TVM5K_LABS
                ]
                r_clean["iid_labs_macro_pck020"] = round(float(np.mean(iid_v)), 2)
                r_clean["ood_labs_macro_pck020"] = round(float(np.mean(ood_v)), 2)
            if sname == "trimouse_3mice":
                by_g = r_clean["by_group"]
                num = sum(
                    v["n"] * v["uncond_pck020"]
                    for g, v in by_g.items()
                    if g != "videocompressed0"
                )
                den = sum(v["n"] for g, v in by_g.items() if g != "videocompressed0")
                r_clean["untouched_7vid_pooled_pck020"] = round(num / max(1, den), 2)
            mres[sname] = r_clean
            print(
                f"  [{mkey}] {sname}: uncond={r_clean['uncond_pck020']:.2f}% "
                f"matched={r_clean['matched_pck020']:.2f}% @rec={r_clean['recall_pct']:.1f}% "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
        out[mkey] = mres
        del pred
        gc.collect()

    return out


# =============================================================================
# Part B: Zero-GT-Box Auto-Mask Pipelines on Tri-Mouse & TVM5K
# =============================================================================


def _detect_auto_boxes_for_frame(
    box_source: str,
    detector: Any,
    bgr: np.ndarray,
    rgb: np.ndarray,
    *,
    device: str,
    max_det: int = 4,
) -> Tuple[List[Tuple[float, float, float, float]], List[Tuple[float, float]]]:
    h, w = rgb.shape[:2]
    boxes: List[Tuple[float, float, float, float]] = []
    centers: List[Tuple[float, float]] = []
    if box_source == "p2p_distill":
        res = detector.predict(bgr, conf=0.18, device=device, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            order = np.argsort(-confs)[:max_det]
            for idx in order:
                x0, y0, x1, y1 = [float(v) for v in xyxy[idx]]
                boxes.append(
                    (max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1))
                )
                centers.append((0.5 * (x0 + x1), 0.5 * (y0 + y1)))
    elif box_source == "fastpose_tvm5k":
        preds = detector.predict_image(rgb)
        for inst in preds[:max_det]:
            # Use body keypoints (7-kp body box, excluding distant tail tip) to prevent
            # oversized SAM 2.1 arena-floor masks around curved tails.
            pts = [
                (float(inst.keypoints[k].x), float(inst.keypoints[k].y))
                for k in es.KP_NAMES
                if k in inst.keypoints
                and inst.keypoints[k] is not None
                and inst.keypoints[k].is_valid
            ]
            if len(pts) < 2:
                pts = [
                    (float(pt.x), float(pt.y))
                    for pt in inst.keypoints.values()
                    if pt is not None and pt.is_valid
                ]
            if len(pts) < 2:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            bw = max(24.0, max(xs) - min(xs))
            bh = max(24.0, max(ys) - min(ys))
            px, py = 0.14 * bw, 0.14 * bh
            x0, y0 = max(0.0, min(xs) - px), max(0.0, min(ys) - py)
            x1, y1 = min(float(w), max(xs) + px), min(float(h), max(ys) + py)
            boxes.append((x0, y0, x1, y1))
            centers.append((0.5 * (x0 + x1), 0.5 * (y0 + y1)))
    else:
        raise ValueError(f"Unknown box_source: {box_source}")
    return boxes, centers


def _eval_automask_on_suite(
    suite_name: str,
    samples: Sequence[Mapping[str, Any]],
    tvm5k_map: Mapping[str, Path],
    box_source: str,
    detector: Any,
    sam_model: Any,
    cutie: Any,
    cutie_cfg: Any,
    tap: Any,
    head_dev: Any,
    morphnet_pred: MousePartMorphNetPredictor,
    device: str,
) -> Dict[str, Any]:
    """Zero-GT-box auto-detection -> SAM 2.1 -> Cutie-BPS v2 & MorphNet-v3 on real multi-lab suites."""
    from build_multilab_real_eval_caches import _resolve_mutual_exclusion

    by_img: Dict[Path, List[Mapping[str, Any]]] = defaultdict(list)
    for s in samples:
        by_img[_resolve_sample_image_path(suite_name, s, tvm5k_map)].append(s)

    max_det = 4 if suite_name == "trimouse_3mice" else 3
    n_total = len(samples)
    n_matched = 0

    cutie_uncond: List[float] = []
    cutie_matched: List[float] = []
    cutie_pol: List[float] = []
    cutie_swp: List[float] = []

    morph_uncond: List[float] = []
    morph_matched: List[float] = []
    morph_pol: List[float] = []
    morph_swp: List[float] = []

    clusters: List[str] = []
    by_group_cutie: Dict[str, List[float]] = defaultdict(list)
    by_group_morph: Dict[str, List[float]] = defaultdict(list)

    for ip, frame_samples in sorted(by_img.items(), key=lambda kv: str(kv[0])):
        bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        auto_boxes, auto_centers = _detect_auto_boxes_for_frame(
            box_source, detector, bgr, rgb, device=device, max_det=max_det
        )

        # Build SAM 2.1 masks from ALL auto boxes (zero GT info!)
        auto_masks: List[np.ndarray] = []
        if auto_boxes:
            boxes_arr = np.asarray(auto_boxes, dtype=np.float32)
            sres = sam_model.predict(
                bgr, bboxes=boxes_arr, device=device, verbose=False
            )
            pmasks = (
                sres[0].masks.data.cpu().numpy()
                if (sres and sres[0].masks is not None)
                else None
            )
            for bi, (bx0, by0, bx1, by1) in enumerate(auto_boxes):
                m_bin = None
                if pmasks is not None and bi < pmasks.shape[0]:
                    cand = pmasks[bi] > 0.5
                    if cand.shape != (h, w):
                        cand = (
                            cv2.resize(
                                cand.astype(np.uint8),
                                (w, h),
                                interpolation=cv2.INTER_NEAREST,
                            )
                            > 0
                        )
                    if int(cand.sum()) >= 24:
                        m_bin = cand
                if m_bin is None:
                    m_bin = np.zeros((h, w), dtype=bool)
                    cv2.ellipse(
                        m_bin.view(np.uint8),
                        (int(round(0.5 * (bx0 + bx1))), int(round(0.5 * (by0 + by1)))),
                        (
                            max(6, int(0.35 * (bx1 - bx0))),
                            max(6, int(0.35 * (by1 - by0))),
                        ),
                        0.0,
                        0.0,
                        360.0,
                        1,
                        -1,
                    )
                auto_masks.append(m_bin)
            auto_masks = _resolve_mutual_exclusion(auto_masks, auto_centers)

        auto_rois = (
            es.extract_cutie_rois_for_frame(
                cutie, cutie_cfg, tap, rgb, auto_masks, device=device
            )
            if auto_masks
            else []
        )

        # Predict poses for every valid auto-detected mask
        pred_items: List[Dict[str, Any]] = []
        for mask_i, roi_rec in zip(auto_masks, auto_rois):
            if roi_rec is None:
                continue
            with torch.inference_mode():
                pr_c, _ = predict_cutie_body_part_probs(
                    head_dev,
                    roi_rec["p4"].float().unsqueeze(0).to(device),
                    roi_rec["p8"].float().unsqueeze(0).to(device),
                    roi_rec["mask"].float().unsqueeze(0).to(device),
                    roi_rec["img"].float().unsqueeze(0).to(device),
                    None,
                    d4_tta=False,
                    clamp_to_mask=True,
                )
            kps_c = _extract_kps_from_cutie_probs(
                pr_c[0].detach().cpu().numpy(),
                roi_rec["mask"].float()[0].numpy(),
                roi_rec["roi"],
            )
            ys, xs = np.nonzero(mask_i)
            x0, y0, x1, y1 = (
                int(xs.min()),
                int(ys.min()),
                int(xs.max()) + 1,
                int(ys.max()) + 1,
            )
            pad = max(8, int(round(0.22 * max(x1 - x0, y1 - y0))))
            cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
            cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
            kps_m = _extract_kps_from_morphnet_crop(
                morphnet_pred,
                rgb[cy0:cy1, cx0:cx1],
                mask_i[cy0:cy1, cx0:cx1],
                float(cx0),
                float(cy0),
            )
            pred_items.append(
                {
                    "center": np.array(
                        [float(xs.mean()), float(ys.mean())], dtype=np.float32
                    ),
                    "kps_c": kps_c,
                    "kps_m": kps_m or kps_c,
                }
            )

        # Hungarian match predicted masks to GT instances
        matched_map: Dict[int, int] = {}
        if pred_items and frame_samples:
            g_centers = np.array(
                [
                    np.mean(list(s["meta"]["gt_kps"].values()), axis=0)
                    for s in frame_samples
                ],
                dtype=np.float32,
            )
            p_centers = np.array([p["center"] for p in pred_items], dtype=np.float32)
            cost = np.linalg.norm(
                g_centers[:, None, :] - p_centers[None, :, :], axis=-1
            )
            ri, ci = linear_sum_assignment(cost)
            for r_i, c_i in zip(ri, ci):
                bl = max(15.0, float(frame_samples[r_i]["meta"]["body_len"]))
                if cost[r_i, c_i] <= 0.85 * bl:
                    matched_map[int(r_i)] = int(c_i)

        for gi, s in enumerate(frame_samples):
            meta = s["meta"]
            clusters.append(_cluster_id_for(suite_name, s))
            grp = str(meta.get("source_dataset") or meta.get("video") or "all")
            gt_kps = meta["gt_kps"]
            bl = max(15.0, float(meta["body_len"]))
            if gi not in matched_map:
                cutie_uncond.append(0.0)
                morph_uncond.append(0.0)
                by_group_cutie[grp].append(0.0)
                by_group_morph[grp].append(0.0)
                continue

            n_matched += 1
            pi = matched_map[gi]
            sc_c = es._score_fastpose_instance_strict(
                pred_items[pi]["kps_c"], gt_kps, bl
            )
            pck_c = float(sc_c["pck020"]) * 100.0
            cutie_uncond.append(pck_c)
            cutie_matched.append(pck_c)
            by_group_cutie[grp].append(pck_c)
            cutie_pol.append(float(bool(sc_c["pol"])) * 100.0)
            cutie_swp.append(float(bool(sc_c["swap"])) * 100.0)

            sc_m = es._score_fastpose_instance_strict(
                pred_items[pi]["kps_m"], gt_kps, bl
            )
            pck_m = float(sc_m["pck020"]) * 100.0
            morph_uncond.append(pck_m)
            morph_matched.append(pck_m)
            by_group_morph[grp].append(pck_m)
            morph_pol.append(float(bool(sc_m["pol"])) * 100.0)
            morph_swp.append(float(bool(sc_m["swap"])) * 100.0)

    c_m, c_lo, c_hi = es.cluster_block_bootstrap_ci(
        cutie_uncond, clusters, n_boot=2000, seed=42
    )
    m_m, m_lo, m_hi = es.cluster_block_bootstrap_ci(
        morph_uncond, clusters, n_boot=2000, seed=42
    )

    def _pack(mean_u, matched, pol, swp, lo, hi, by_g):
        d: Dict[str, Any] = {
            "uncond_pck020": round(float(mean_u), 2),
            "uncond_ci95_cluster": [round(float(lo), 2), round(float(hi), 2)],
            "matched_pck020": round(float(np.mean(matched)), 2) if matched else 0.0,
            "matched_polarity": round(float(np.mean(pol)), 2) if pol else 0.0,
            "matched_swap": round(float(np.mean(swp)), 2) if swp else 0.0,
        }
        if suite_name == "trimouse_3mice":
            unt = [
                v for g, vals in by_g.items() if g != "videocompressed0" for v in vals
            ]
            d["untouched_7vid_pooled_pck020"] = (
                round(float(np.mean(unt)), 2) if unt else 0.0
            )
        if suite_name == "tvm5k_13labs":
            iid_v = [
                float(np.mean(v)) for g, v in by_g.items() if g not in OOD_TVM5K_LABS
            ]
            ood_v = [float(np.mean(v)) for g, v in by_g.items() if g in OOD_TVM5K_LABS]
            d["iid_labs_macro_pck020"] = round(float(np.mean(iid_v)), 2)
            d["ood_labs_macro_pck020"] = round(float(np.mean(ood_v)), 2)
        return d

    return {
        "suite": suite_name,
        "box_source": box_source,
        "n_total": n_total,
        "n_detected": n_matched,
        "recall_pct": round(100.0 * n_matched / max(1, n_total), 2),
        "cutie_v2_dt_v4_full0L": _pack(
            c_m, cutie_matched, cutie_pol, cutie_swp, c_lo, c_hi, by_group_cutie
        ),
        "morphnet_v3_dt_v4": _pack(
            m_m, morph_matched, morph_pol, morph_swp, m_lo, m_hi, by_group_morph
        ),
    }


def run_automask_multilab(device: str) -> Dict[str, Any]:
    print("\n=== Part B: Zero-GT-Box Auto-Mask Pipelines on Tri-Mouse & TVM5K ===")
    from ultralytics import SAM, YOLO

    _, tvm5k_eval, trimouse_eval = _load_eval_caches()
    tvm5k_map = _build_tvm5k_image_index()

    sam_model = SAM(str(es.SAM2_WEIGHTS))
    cutie, cutie_cfg, tap = es.load_cutie_backbone(device)
    cutie_head, _ = load_cutie_body_part_seg_checkpoint(
        es.CKPT_ROOT / "cutie_v2_dt_v4_full_distill0_s42.pt", device="cpu"
    )
    head_dev = cutie_head.to(device).eval()
    morph_pred = MousePartMorphNetPredictor.from_checkpoint(
        es.CKPT_ROOT / "morphnet_v3_dt_v4_0shot.pt", device="cpu"
    )

    p2p_yolo = YOLO(str(es.YOLO_POSE_P2P))
    fp_r18 = FastPosePredictor(
        es.FASTPOSE_BENCH_ROOT / "supermouse_v23_r18" / "best.pt",
        device=device,
        center_threshold=0.22,
        kp_threshold=0.10,
        max_instances=6,
    )

    out: Dict[str, Any] = {}
    with tap:
        for suite_name, scache in [
            ("trimouse_3mice", trimouse_eval),
            ("tvm5k_13labs", tvm5k_eval),
        ]:
            for bsrc, det in [("p2p_distill", p2p_yolo), ("fastpose_tvm5k", fp_r18)]:
                t0 = time.perf_counter()
                key = f"{suite_name}__{bsrc}"
                res = _eval_automask_on_suite(
                    suite_name,
                    scache,
                    tvm5k_map,
                    bsrc,
                    det,
                    sam_model,
                    cutie,
                    cutie_cfg,
                    tap,
                    head_dev,
                    morph_pred,
                    device,
                )
                out[key] = res
                c = res["cutie_v2_dt_v4_full0L"]
                m = res["morphnet_v3_dt_v4"]
                print(
                    f"  [{key}] rec={res['recall_pct']:.1f}% | "
                    f"Cutie uncond={c['uncond_pck020']:.1f}% (mch={c['matched_pck020']:.1f}%) | "
                    f"Morph uncond={m['uncond_pck020']:.1f}% (mch={m['matched_pck020']:.1f}%) "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    del sam_model, cutie, head_dev, p2p_yolo, fp_r18
    gc.collect()
    return out


# =============================================================================
# Part C: 3-Seed Pure-Synthetic MorphNet-v3 + Unsupervised Target-Cohort Pooling
# =============================================================================


def _eval_target_calibrated_pooling(
    suite_name: str,
    samples: Sequence[Mapping[str, Any]],
    cutie_head: Any,
    morph_pred: MousePartMorphNetPredictor,
    synval_stats: Mapping[str, float],
    device: str,
) -> Dict[str, Any]:
    """Compare Synthetic-Val Z-Calib vs Unsupervised Target-Cohort Z/IQR Log-Opinion Pooling."""
    pairs = es._extract_expert_probs_pair(
        cutie_head, morph_pred, samples, device=device
    )
    valid_hcs = np.array(
        [it["h_c"] for it in pairs if it["h_m"] is not None], dtype=np.float64
    )
    valid_hms = np.array(
        [it["h_m"] for it in pairs if it["h_m"] is not None], dtype=np.float64
    )
    # Unsupervised target-cohort statistics (0 real labels!)
    t_mu_c, t_sd_c = (
        float(np.mean(valid_hcs)),
        max(1e-4, float(np.std(valid_hcs, ddof=1))),
    )
    t_mu_m, t_sd_m = (
        float(np.mean(valid_hms)),
        max(1e-4, float(np.std(valid_hms, ddof=1))),
    )
    t_med_c = float(np.median(valid_hcs))
    t_iqr_c = max(
        1e-4, float(np.percentile(valid_hcs, 75) - np.percentile(valid_hcs, 25)) / 1.349
    )
    t_med_m = float(np.median(valid_hms))
    t_iqr_m = max(
        1e-4, float(np.percentile(valid_hms, 75) - np.percentile(valid_hms, 25)) / 1.349
    )

    beta_cal = 1.5
    kp_field = "gt_keypoints" if suite_name == "mars_400" else "gt_kps"
    bl_field = "body_len_px" if suite_name == "mars_400" else "body_len"
    cl_key = (
        "filename"
        if suite_name == "mars_400"
        else ("source_dataset" if suite_name == "tvm5k_13labs" else "video")
    )

    def _run_mode(mode: str) -> Dict[str, Any]:
        pcks: List[float] = []
        pols: List[float] = []
        swps: List[float] = []
        uncs: List[float] = []
        clusters: List[str] = []
        routed_m = 0

        for it in pairs:
            p_c = it["p_c"]
            h_c = it["h_c"]
            mp_norm = it["mp_norm"]
            valid = it["valid"]
            h_m = it["h_m"]
            mk = it["mk"]
            fg_m = it["fg_m"]
            meta = it["meta"]
            clusters.append(str(meta.get(cl_key, "all")))

            def _ent6(p6: np.ndarray, _fg: np.ndarray = fg_m) -> float:
                fp = np.clip(p6[1:, _fg], 1e-6, 1.0)
                fp = fp / np.maximum(fp.sum(axis=0, keepdims=True), 1e-6)
                return float(np.mean(-np.sum(fp * np.log(fp), axis=0) / math.log(5.0)))

            if mp_norm is None or valid is None or h_m is None or mode == "cutie_only":
                p_out, u_val = p_c, h_c
            else:
                p_m_full = np.zeros_like(p_c)
                p_m_full[0, ~fg_m] = 1.0
                p_m_full[1:, valid] = mp_norm[:, valid]
                miss = fg_m & (~valid)
                if np.any(miss):
                    p_m_full[1:, miss] = p_c[1:, miss]

                if mode == "morph_only":
                    p_out, u_val = p_m_full, h_m
                    routed_m += 1
                else:
                    if mode == "synval_z_log_pool":
                        zc = (h_c - synval_stats["mu_c"]) / synval_stats["sd_c"]
                        zm = (h_m - synval_stats["mu_m"]) / synval_stats["sd_m"]
                    elif mode == "target_z_log_pool":
                        zc = (h_c - t_mu_c) / t_sd_c
                        zm = (h_m - t_mu_m) / t_sd_m
                    elif mode == "target_iqr_log_pool":
                        zc = (h_c - t_med_c) / t_iqr_c
                        zm = (h_m - t_med_m) / t_iqr_m
                    else:
                        raise ValueError(mode)

                    if zm < zc:
                        routed_m += 1
                    uc = es._polarity_unit_vec(p_c[1:], fg_m)
                    um = es._polarity_unit_vec(mp_norm, fg_m)
                    agree = (
                        True
                        if (uc is None or um is None)
                        else bool(float(np.dot(uc, um)) > 0.0)
                    )
                    if not agree:
                        p_win = p_m_full if zm < zc else p_c
                        p_out = p_win
                        u_val = _ent6(p_win) + 1.0
                    else:
                        wc = math.exp(-beta_cal * max(-4.0, min(4.0, zc)))
                        wm = math.exp(-beta_cal * max(-4.0, min(4.0, zm)))
                        ac = wc / max(1e-9, wc + wm)
                        log_p = ac * np.log(np.clip(p_c[1:, valid], 1e-6, 1.0)) + (
                            1.0 - ac
                        ) * np.log(np.clip(mp_norm[:, valid], 1e-6, 1.0))
                        log_p = log_p - np.max(log_p, axis=0, keepdims=True)
                        ep = np.exp(log_p)
                        ep = ep / np.maximum(ep.sum(axis=0, keepdims=True), 1e-6)
                        p_out = p_c.copy()
                        p_out[1:, valid] = ep
                        u_val = _ent6(p_out)

            kps = _extract_kps_from_cutie_probs(p_out, mk, it["roi"])
            sc = es._score_visible_keypoints(kps, meta[kp_field], float(meta[bl_field]))
            pcks.append(float(sc["pck020"]) * 100.0)
            pols.append(float(bool(sc["pol"])) * 100.0)
            swps.append(float(bool(sc["swap"])) * 100.0)
            uncs.append(float(u_val))

        auroc_q25_raw = es.compute_failure_detection_auroc(
            uncs, [p / 100.0 for p in pcks]
        )
        auroc_q25 = float(auroc_q25_raw) if auroc_q25_raw is not None else 0.5
        y_err50 = np.array([1 if p < 50.0 else 0 for p in pcks], dtype=np.int32)
        auroc_pck50 = (
            float(roc_auc_score(y_err50, np.array(uncs)))
            if len(np.unique(y_err50)) == 2
            else 0.5
        )
        return {
            "pck020": round(float(np.mean(pcks)), 4),
            "polarity": round(float(np.mean(pols)), 4),
            "swap": round(float(np.mean(swps)), 4),
            "auroc": round(auroc_q25, 4),
            "auroc_q25": round(auroc_q25, 4),
            "auroc_pck50": round(auroc_pck50, 4),
            "routed_to_morph_pct": round(100.0 * routed_m / max(1, len(pairs)), 4),
            "_per_instance_pck": pcks,
            "_clusters": clusters,
        }

    modes = {}
    for m in (
        "cutie_only",
        "morph_only",
        "synval_z_log_pool",
        "target_z_log_pool",
        "target_iqr_log_pool",
    ):
        modes[m] = _run_mode(m)
    return {
        "target_entropy_stats": {
            "mu_c": round(t_mu_c, 4),
            "sd_c": round(t_sd_c, 4),
            "mu_m": round(t_mu_m, 4),
            "sd_m": round(t_sd_m, 4),
        },
        "modes": modes,
    }


def _eval_trimouse_7unt_morphnet(
    ckpt_path: Path, trimouse_eval: Sequence[Mapping[str, Any]]
) -> float:
    pred = MousePartMorphNetPredictor.from_checkpoint(ckpt_path, device="cpu")
    pcks: List[float] = []
    for s in trimouse_eval:
        if s["meta"].get("video") == "videocompressed0":
            continue
        ox0, oy0 = float(s["crop_bbox"][0]), float(s["crop_bbox"][1])
        kps = _extract_kps_from_morphnet_crop(
            pred, s["rgb_crop"], np.asarray(s["mask_crop"], dtype=bool), ox0, oy0
        )
        if kps is None:
            continue
        sc = es._score_visible_keypoints(
            kps, s["meta"]["gt_kps"], float(s["meta"]["body_len"])
        )
        pcks.append(float(sc["pck020"]) * 100.0)
    return round(float(np.mean(pcks)), 2) if pcks else 0.0


def run_morphnet_3seed_and_target_calib(device: str) -> Dict[str, Any]:
    print(
        "\n=== Part C: 3-Seed Pure-Syn MorphNet-v3 + Unsupervised Target-Cohort Pooling ==="
    )
    mars_eval, tvm5k_eval, trimouse_eval = _load_eval_caches()

    dt_core = safe_torch_load(
        es.CACHE_ROOT / "cache_dt_v4_core.pt", map_location="cpu"
    )["samples"]
    dt_adts = safe_torch_load(
        es.CACHE_ROOT / "cache_dt_v4_adts_mars.pt", map_location="cpu"
    )["samples"]
    dt_val = safe_torch_load(es.CACHE_ROOT / "cache_dt_v4_val.pt", map_location="cpu")[
        "samples"
    ]

    # 1) 100% PURE SYNTHETIC dt_v4_core (240 crops, ZERO real pixels / ZERO Real2Sim!)
    pure_syn_crops = [
        (s["rgb_crop"], s["mask_crop"], s["sem_crop"])
        for s in dt_core
        if "rgb_crop" in s and "mask_crop" in s and "sem_crop" in s
    ][:240]
    # 2) Balanced dt_v4_all_iso (matching canonical 240-crop pool)
    all_iso_crops = [
        (s["rgb_crop"], s["mask_crop"], s["sem_crop"])
        for s in (dt_core[:150] + dt_adts[:90])
        if "rgb_crop" in s and "mask_crop" in s and "sem_crop" in s
    ][:240]
    val_crops = [
        (s["rgb_crop"], s["mask_crop"], s["sem_crop"])
        for s in dt_val
        if "rgb_crop" in s and "mask_crop" in s and "sem_crop" in s
    ][:48]

    tier_results: Dict[str, Any] = {}
    ckpt_by_tier_seed: Dict[Tuple[str, int], Path] = {}

    for tier_name, train_crops in [
        ("morphnet_v3_dt_v4_core_puresyn", pure_syn_crops),
        ("morphnet_v3_dt_v4_all_iso", all_iso_crops),
    ]:
        seed_metrics: Dict[str, List[float]] = defaultdict(list)
        per_seed_details: List[Dict[str, Any]] = []
        for seed in SEEDS:
            ckpt_p = RESIDUAL_CKPT_DIR / f"{tier_name}_s{seed}.pt"
            if tier_name == "morphnet_v3_dt_v4_all_iso" and seed == 42:
                orig_s42 = es.CKPT_ROOT / "morphnet_v3_dt_v4_0shot.pt"
                if orig_s42.is_file():
                    ckpt_p = orig_s42
            if not ckpt_p.is_file():
                t0 = time.perf_counter()
                fine_tune_mouse_part_morph_net(
                    train_crops,
                    val_samples=val_crops,
                    base_checkpoint=es.MORPHNET_ZS_PT,
                    epochs=16,
                    batch_size=16,
                    learning_rate=1.0e-3,
                    atlas_replay_samples=96,
                    anchor_weight=1e-3,
                    device="cpu",
                    seed=seed,
                    save_path=ckpt_p,
                )
                print(
                    f"  Trained {tier_name} s{seed} in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
            ckpt_by_tier_seed[(tier_name, seed)] = ckpt_p

            ev_m64 = es._eval_morphnet_with_exact_jacobian(
                ckpt_p,
                mars_eval,
                group_key="regime",
                kp_field="gt_keypoints",
                bl_field="body_len_px",
                mars_full_res=False,
            )
            ev_mnat = es._eval_morphnet_with_exact_jacobian(
                ckpt_p,
                mars_eval,
                group_key="regime",
                kp_field="gt_keypoints",
                bl_field="body_len_px",
                mars_full_res=True,
            )
            ev_tv = es._eval_morphnet_with_exact_jacobian(
                ckpt_p, tvm5k_eval, group_key="source_dataset"
            )
            ev_tr = es._eval_morphnet_with_exact_jacobian(
                ckpt_p, trimouse_eval, group_key="video"
            )
            p7 = _eval_trimouse_7unt_morphnet(ckpt_p, trimouse_eval)

            seed_metrics["mars_pck64"].append(float(ev_m64["pck020"]))
            seed_metrics["mars_pck_nat"].append(float(ev_mnat["pck020"]))
            seed_metrics["tvm_pck"].append(float(ev_tv["pck020"]))
            seed_metrics["tvm_pol"].append(float(ev_tv["polarity"]))
            seed_metrics["trim_pck"].append(float(ev_tr["pck020"]))
            seed_metrics["trim_7unt"].append(p7)
            seed_metrics["trim_pol"].append(float(ev_tr["polarity"]))
            seed_metrics["max_fold"].append(
                max(
                    float(ev_m64["exact_fwd_diff_folding_pct"]),
                    float(ev_mnat["exact_fwd_diff_folding_pct"]),
                    float(ev_tv["exact_fwd_diff_folding_pct"]),
                    float(ev_tr["exact_fwd_diff_folding_pct"]),
                )
            )
            seed_metrics["gate_mean"].append(
                float(
                    np.mean(
                        [
                            ev_m64["mean_fg_fusion_gate"],
                            ev_tv["mean_fg_fusion_gate"],
                            ev_tr["mean_fg_fusion_gate"],
                        ]
                    )
                )
            )
            per_seed_details.append(
                {
                    "seed": seed,
                    "mars_400_roi64": ev_m64,
                    "mars_400_native_crop": ev_mnat,
                    "tvm5k_13labs": ev_tv,
                    "trimouse_3mice": {**ev_tr, "untouched_7vid_pooled_pck020": p7},
                }
            )
            print(
                f"  [{tier_name} s{seed}] MARS64={ev_m64['pck020']:.2f}% (Nat={ev_mnat['pck020']:.2f}%) "
                f"TVM5K={ev_tv['pck020']:.2f}% TriM={ev_tr['pck020']:.2f}% "
                f"(7unt={p7:.2f}%) maxFold={seed_metrics['max_fold'][-1]:.4f}%",
                flush=True,
            )

        all_cohort_gates = [
            float(d[k]["mean_fg_fusion_gate"])
            for d in per_seed_details
            for k in ("mars_400_roi64", "tvm5k_13labs", "trimouse_3mice")
        ]
        tier_results[tier_name] = {
            "n_seeds": len(SEEDS),
            "seeds": list(SEEDS),
            "mars_400_roi64_pck020": es._mean_sd_ddof1(
                seed_metrics["mars_pck64"], decimals=4
            ),
            "mars_400_native_pck020": es._mean_sd_ddof1(
                seed_metrics["mars_pck_nat"], decimals=4
            ),
            "tvm5k_pck020": es._mean_sd_ddof1(seed_metrics["tvm_pck"], decimals=4),
            "tvm5k_polarity": es._mean_sd_ddof1(seed_metrics["tvm_pol"], decimals=4),
            "trimouse_pck020": es._mean_sd_ddof1(seed_metrics["trim_pck"], decimals=4),
            "trimouse_7unt_pooled": es._mean_sd_ddof1(
                seed_metrics["trim_7unt"], decimals=4
            ),
            "trimouse_polarity": es._mean_sd_ddof1(
                seed_metrics["trim_pol"], decimals=4
            ),
            "max_fwd_diff_folding_pct": round(max(seed_metrics["max_fold"]), 4),
            "mean_fg_fusion_gate": round(float(np.mean(seed_metrics["gate_mean"])), 4),
            "fg_fusion_gate_range": [
                round(min(all_cohort_gates), 4),
                round(max(all_cohort_gates), 4),
            ],
            "per_seed": per_seed_details,
        }

    # 3-Seed Unsupervised Target-Cohort Calibrated Log-Opinion Pooling!
    # Pair each seed's Cutie DT-v4 Full+0L with that seed's MorphNet DT-v4 All!
    pooling_3seed: Dict[str, Any] = {}
    per_seed_pool: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for seed in SEEDS:
        if seed == 42:
            c_ckpt = es.CKPT_ROOT / "cutie_v2_dt_v4_full_distill0_s42.pt"
        else:
            c_ckpt = (
                es.CKPT_ROOT / "remediation_v2" / f"e1b_true3s_dt_v4_full_s{seed}.pt"
            )
        cutie_head, _ = load_cutie_body_part_seg_checkpoint(c_ckpt, device="cpu")
        cutie_head.eval()
        mn_pred = MousePartMorphNetPredictor.from_checkpoint(
            ckpt_by_tier_seed[("morphnet_v3_dt_v4_all_iso", seed)], device="cpu"
        )

        # Synthetic-val entropy stats for baseline synval_z_log_pool
        val_pairs = es._extract_expert_probs_pair(
            cutie_head, mn_pred, dt_val, device=device
        )
        sv_hc = np.array(
            [it["h_c"] for it in val_pairs if it["h_m"] is not None], dtype=np.float64
        )
        sv_hm = np.array(
            [it["h_m"] for it in val_pairs if it["h_m"] is not None], dtype=np.float64
        )
        sv_stats = {
            "mu_c": float(np.mean(sv_hc)),
            "sd_c": max(1e-4, float(np.std(sv_hc, ddof=1))),
            "mu_m": float(np.mean(sv_hm)),
            "sd_m": max(1e-4, float(np.std(sv_hm, ddof=1))),
        }

        for sname, scache in [
            ("mars_400", mars_eval),
            ("tvm5k_13labs", tvm5k_eval),
            ("trimouse_3mice", trimouse_eval),
        ]:
            res = _eval_target_calibrated_pooling(
                sname, scache, cutie_head, mn_pred, sv_stats, device=device
            )
            per_seed_pool[sname].append(res)

    for sname in ("mars_400", "tvm5k_13labs", "trimouse_3mice"):
        runs = per_seed_pool[sname]
        summary_modes: Dict[str, Any] = {}
        mode_names = list(runs[0]["modes"].keys())
        avg_inst: Dict[str, np.ndarray] = {}
        clusters = runs[0]["modes"]["cutie_only"]["_clusters"]

        for m in mode_names:
            pcks = [r["modes"][m]["pck020"] for r in runs]
            pols = [r["modes"][m]["polarity"] for r in runs]
            swps = [r["modes"][m]["swap"] for r in runs]
            aurocs = [r["modes"][m]["auroc"] for r in runs]
            aurocs50 = [r["modes"][m]["auroc_pck50"] for r in runs]
            rmorph = [r["modes"][m]["routed_to_morph_pct"] for r in runs]
            avg_inst[m] = (
                np.mean([r["modes"][m]["_per_instance_pck"] for r in runs], axis=0)
                / 100.0
            )
            summary_modes[m] = {
                "pck020": es._mean_sd_ddof1(pcks, decimals=4),
                "polarity": es._mean_sd_ddof1(pols, decimals=4),
                "swap": es._mean_sd_ddof1(swps, decimals=4),
                "auroc": es._mean_sd_ddof1(aurocs, decimals=4),
                "auroc_q25": es._mean_sd_ddof1(aurocs, decimals=4),
                "auroc_pck50": es._mean_sd_ddof1(aurocs50, decimals=4),
                "routed_to_morph_pct": es._mean_sd_ddof1(rmorph, decimals=4),
            }

        tests = {
            "target_z_vs_synval_z": es.cluster_paired_wilcoxon(
                avg_inst["target_z_log_pool"], avg_inst["synval_z_log_pool"], clusters
            ),
            "target_z_vs_cutie_only": es.cluster_paired_wilcoxon(
                avg_inst["target_z_log_pool"], avg_inst["cutie_only"], clusters
            ),
            "target_z_vs_morph_only": es.cluster_paired_wilcoxon(
                avg_inst["target_z_log_pool"], avg_inst["morph_only"], clusters
            ),
            "target_iqr_vs_synval_z": es.cluster_paired_wilcoxon(
                avg_inst["target_iqr_log_pool"], avg_inst["synval_z_log_pool"], clusters
            ),
        }
        pooling_3seed[sname] = {
            "modes_3seed_ddof1": summary_modes,
            "cluster_tests": tests,
        }
        tz = summary_modes["target_z_log_pool"]
        sz = summary_modes["synval_z_log_pool"]
        co = summary_modes["cutie_only"]
        mo = summary_modes["morph_only"]
        print(
            f"  [Pool 3S {sname}] Cutie={co['pck020']['mean']:.1f} Morph={mo['pck020']['mean']:.1f} | "
            f"SynZ={sz['pck020']['mean']:.1f} (rM={sz['routed_to_morph_pct']['mean']:.0f}%) -> "
            f"TargetZ={tz['pck020']['mean']:.1f}±{tz['pck020']['sd']:.1f} "
            f"(rM={tz['routed_to_morph_pct']['mean']:.0f}%, AUROC={tz['auroc']['mean']:.3f}, "
            f"p_vs_SynZ={tests['target_z_vs_synval_z']['p_wilcoxon_cluster']:.4g})",
            flush=True,
        )

    return {
        "morphnet_3seed_tiers": tier_results,
        "pooling_3seed_target_calib": pooling_3seed,
    }


# =============================================================================
# Part D: Complete Apple M2 MPS & CPU Latency Breakdown (Closing All Table 7 --)
# =============================================================================


def run_mps_latency_complete(device: str) -> Dict[str, Any]:
    print(
        "\n=== Part D: Unified Single-Session Steady-State CPU & Apple M2 MPS Latency ==="
    )
    mars_eval = safe_torch_load(
        es.MARS_STUDY_DIR / "cache_mars_eval_400.pt", map_location="cpu"
    )["samples"]

    n_warmup = 15
    n_bench = 15
    n_needed = (
        1 + n_warmup + n_bench
    )  # frame 0 seed + 15 warmup + 15 distinct timed frames
    by_fn: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for s in mars_eval:
        by_fn[str(s["meta"]["filename"])].append(s)
    frame_fns = sorted(by_fn.keys())[:n_needed]
    frames_rgb = [
        cv2.cvtColor(
            cv2.imread(str(es.MARS_EVAL_ROOT / "images" / fn), cv2.IMREAD_COLOR),
            cv2.COLOR_BGR2RGB,
        )
        for fn in frame_fns
    ]
    h_f, w_f = frames_rgb[0].shape[:2]

    s_pair = by_fn[frame_fns[0]][:2]
    m0 = es._load_mars_full_mask(s_pair[0]["meta"], s_pair[0], h_f, w_f)
    m1 = es._load_mars_full_mask(s_pair[1]["meta"], s_pair[1], h_f, w_f)
    comb_lbl = np.zeros((h_f, w_f), dtype=np.int32)
    comb_lbl[m0 > 0] = 1
    comb_lbl[(m1 > 0) & (comb_lbl == 0)] = 2

    # Load SAM2 / YOLO11n-seg detector stage timings from canonical eval suite JSON
    # so Cold Auto-Det (1x / 2x) uses consistent detector+SAM2 stages + fresh Cutie/head/solver.
    j4_lat = json.loads(
        (OUT_JSON.parent / "parts_before_points_eval_suite.json").read_text(
            encoding="utf-8"
        )
    )["auto_mask_latency"]["full_latency_breakdown"]

    head_ckpt = es.CKPT_ROOT / "cutie_v2_dt_v4_full_distill0_s42.pt"
    out: Dict[str, Any] = {
        "frame_hw": [h_f, w_f],
        "mice_per_frame": 2,
        "n_warmup_frames": n_warmup,
        "n_bench_frames": n_bench,
        "protocol": (
            "Unified single-session steady-state streaming sweep (n_warmup=15 to fill "
            "max_mem_frames=5 and settle MPS kernels; n_bench=15 distinct frames; "
            "no frame overlap between warmup and timed windows)."
        ),
    }
    devices_to_run = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])

    for dev in devices_to_run:
        # 1. Cutie 35.0M (Orig.) steady-state streaming step
        c35, cfg35, tap35 = es._load_cutie_from_weights(es.CUTIE_ORIG_WEIGHTS, dev)
        with tap35, torch.inference_mode():
            proc35 = InferenceCore(c35, cfg=cfg35)
            proc35.step(
                image_to_torch(frames_rgb[0], device=dev),
                torch.from_numpy(comb_lbl).to(dev),
                objects=[1, 2],
                idx_mask=True,
            )
            for i in range(1, n_warmup + 1):
                proc35.step(image_to_torch(frames_rgb[i], device=dev))
            es._sync_device(dev)
            t0 = time.perf_counter()
            for i in range(n_warmup + 1, n_warmup + 1 + n_bench):
                proc35.step(image_to_torch(frames_rgb[i], device=dev))
            es._sync_device(dev)
            c35_ms = 1000.0 * (time.perf_counter() - t0) / n_bench
        del proc35, c35
        gc.collect()

        # 2. Cutie 15.8M (Comp.) steady-state streaming step + full-stage & E2E loop in ONE session
        c15, cfg15, tap15 = es.load_cutie_backbone(dev)
        head_model, _ = load_cutie_body_part_seg_checkpoint(head_ckpt, device=dev)
        head_model.eval()
        max_int = int(cfg15.max_internal_size)
        fallback_masks = [m0.astype(np.float32), m1.astype(np.float32)]
        fallback_rois = [
            tuple(float(v) for v in s_pair[0]["roi"]),
            tuple(float(v) for v in s_pair[1]["roi"]),
        ]

        with tap15, torch.inference_mode():
            # 2a. Backbone-only steady-state step
            proc15 = InferenceCore(c15, cfg=cfg15)
            proc15.step(
                image_to_torch(frames_rgb[0], device=dev),
                torch.from_numpy(comb_lbl).to(dev),
                objects=[1, 2],
                idx_mask=True,
            )
            for i in range(1, n_warmup + 1):
                proc15.step(image_to_torch(frames_rgb[i], device=dev))
            es._sync_device(dev)
            t0 = time.perf_counter()
            for i in range(n_warmup + 1, n_warmup + 1 + n_bench):
                proc15.step(image_to_torch(frames_rgb[i], device=dev))
            es._sync_device(dev)
            c15_ms = 1000.0 * (time.perf_counter() - t0) / n_bench

            # 2b. Directly timed end-to-end streaming loop with per-stage wall-clock breakdown
            #     (Cutie step -> output_prob_to_mask + host transfer + ROI discovery ->
            #      ROI crop + prev-prob warp -> Cutie-BPS v2 2-ROI head -> 2-ROI solver)
            proc_e2e = InferenceCore(c15, cfg=cfg15)
            proc_e2e.step(
                image_to_torch(frames_rgb[0], device=dev),
                torch.from_numpy(comb_lbl).to(dev),
                objects=[1, 2],
                idx_mask=True,
            )
            prev_rois: List[Tuple[float, float, float, float]] = list(fallback_rois)
            prev_probs: List[np.ndarray] = [
                np.full((6, 64, 64), 1.0 / 6.0, dtype=np.float32) for _ in range(2)
            ]

            def _run_e2e_frame(
                rgb_f: np.ndarray,
                p_rois: List[Tuple[float, float, float, float]],
                p_probs: List[np.ndarray],
                *,
                _dev: str = dev,
                _proc: Any = proc_e2e,
                _tap: Any = tap15,
                _head: Any = head_model,
                _max_int: int = max_int,
                _fb_masks: List[np.ndarray] = fallback_masks,
                _fb_rois: List[Tuple[float, float, float, float]] = fallback_rois,
            ) -> Tuple[
                float,
                float,
                float,
                float,
                float,
                List[Tuple[float, float, float, float]],
                List[np.ndarray],
            ]:
                es._sync_device(_dev)
                ts0 = time.perf_counter()
                out_prob = _proc.step(image_to_torch(rgb_f, device=_dev))
                es._sync_device(_dev)
                ts1 = time.perf_counter()

                # Glue Part 1: mask decode + device->host transfer + ROI discovery (2 ROIs)
                pred_lbl = _proc.output_prob_to_mask(out_prob).detach().cpu().numpy()
                p4_cpu = _tap.p4.detach().cpu().float()
                p8_cpu = _tap.p8.detach().cpu().float()
                img_cpu = image_to_torch(rgb_f, device="cpu").unsqueeze(0).float()
                cur_masks: List[np.ndarray] = []
                cur_rois: List[Tuple[float, float, float, float]] = []
                for oi, tid in enumerate((1, 2)):
                    mk = (pred_lbl == tid).astype(np.float32)
                    if mk.sum() < 10.0:
                        mk = _fb_masks[oi]
                    roi = es.compute_square_roi_from_mask(
                        mk, pad_scale=1.50, min_size=64.0
                    )
                    if roi is None:
                        roi = _fb_rois[oi]
                    cur_masks.append(mk)
                    cur_rois.append(tuple(float(v) for v in roi))
                ts2 = time.perf_counter()

                # Glue Part 2: ROI tensor sampling + prev_part_probs warp + host->device upload (2 ROIs)
                roi_inputs = []
                for oi in range(2):
                    p4_o = p4_cpu[:, oi] if p4_cpu.ndim == 5 else p4_cpu
                    p8_o = p8_cpu[:, oi] if p8_cpu.ndim == 5 else p8_cpu
                    r_cur = cur_rois[oi]
                    f4 = es.sample_roi_tensor(
                        p4_o,
                        r_cur,
                        frame_hw=(h_f, w_f),
                        out_size=32,
                        max_internal_size=_max_int,
                        feat_stride=4,
                    ).to(_dev)
                    f8 = es.sample_roi_tensor(
                        p8_o,
                        r_cur,
                        frame_hw=(h_f, w_f),
                        out_size=16,
                        max_internal_size=_max_int,
                        feat_stride=8,
                    ).to(_dev)
                    mk_r = es.sample_roi_tensor(
                        torch.from_numpy(cur_masks[oi])[None, None],
                        r_cur,
                        frame_hw=(h_f, w_f),
                        out_size=64,
                        max_internal_size=-1,
                        feat_stride=1,
                    ).to(_dev)
                    im_r = es.sample_roi_tensor(
                        img_cpu,
                        r_cur,
                        frame_hw=(h_f, w_f),
                        out_size=64,
                        max_internal_size=-1,
                        feat_stride=1,
                    ).to(_dev)
                    prv_w = es._warp_prev_probs_between_rois(
                        p_probs[oi], p_rois[oi], r_cur, roi_size=64
                    )
                    prv_t = torch.from_numpy(prv_w).unsqueeze(0).to(_dev)
                    roi_inputs.append((f4, f8, mk_r, im_r, prv_t))
                es._sync_device(_dev)
                ts3 = time.perf_counter()

                # Stage 4: Cutie-BPS v2 Head (2 ROIs on dev)
                new_probs: List[np.ndarray] = []
                for f4, f8, mk_r, im_r, prv_t in roi_inputs:
                    probs_t, _ = predict_cutie_body_part_probs(
                        _head,
                        f4,
                        f8,
                        mk_r,
                        im_r,
                        prev_part_probs=prv_t,
                    )
                    new_probs.append(probs_t[0].detach().cpu().numpy())
                es._sync_device(_dev)
                ts4 = time.perf_counter()

                # Stage 5: Geometric Solver (2 ROIs)
                for oi in range(2):
                    mk_roi = roi_inputs[oi][2][0, 0].detach().cpu().numpy() > 0.35
                    _extract_kps_from_cutie_probs(new_probs[oi], mk_roi, cur_rois[oi])
                ts5 = time.perf_counter()

                return (
                    1000.0 * (ts1 - ts0),
                    1000.0 * (ts2 - ts1),
                    1000.0 * (ts3 - ts2),
                    1000.0 * (ts4 - ts3),
                    1000.0 * (ts5 - ts4),
                    cur_rois,
                    new_probs,
                )

            # Warmup full E2E pipeline (fills Cutie memory & compiles MPS kernels)
            for i in range(1, n_warmup + 1):
                _, _, _, _, _, prev_rois, prev_probs = _run_e2e_frame(
                    frames_rgb[i], prev_rois, prev_probs
                )

            # Timed 15-frame steady-state E2E run
            stage_cutie: List[float] = []
            stage_decode_roi: List[float] = []
            stage_sample_warp: List[float] = []
            stage_head: List[float] = []
            stage_solver: List[float] = []
            es._sync_device(dev)
            t_e2e_0 = time.perf_counter()
            for i in range(n_warmup + 1, n_warmup + 1 + n_bench):
                sc_ms, sd_ms, sw_ms, sh_ms, ss_ms, prev_rois, prev_probs = (
                    _run_e2e_frame(frames_rgb[i], prev_rois, prev_probs)
                )
                stage_cutie.append(sc_ms)
                stage_decode_roi.append(sd_ms)
                stage_sample_warp.append(sw_ms)
                stage_head.append(sh_ms)
                stage_solver.append(ss_ms)
            es._sync_device(dev)
            e2e_measured_ms = 1000.0 * (time.perf_counter() - t_e2e_0) / n_bench

        del proc15, proc_e2e, c15, head_model
        gc.collect()

        c15_e2e_ms = float(np.mean(stage_cutie))
        decode_roi_ms = float(np.mean(stage_decode_roi))
        sample_warp_ms = float(np.mean(stage_sample_warp))
        full_glue_ms = decode_roi_ms + sample_warp_ms
        head_2roi_ms = float(np.mean(stage_head))
        solver_2roi_ms = float(np.mean(stage_solver))
        no_glue_ms = c15_e2e_ms + head_2roi_ms + solver_2roi_ms
        with_glue_sum_ms = c15_e2e_ms + full_glue_ms + head_2roi_ms + solver_2roi_ms

        det_ms = float(j4_lat[dev]["yolo11n_seg_ms_per_frame"])
        sam_ms = float(j4_lat[dev]["sam2_base_2box_ms_per_frame"])
        cold_1x_ms = det_ms + sam_ms + with_glue_sum_ms
        cold_2x_ms = cold_1x_ms + c15_e2e_ms

        out[dev] = {
            "cutie_orig_35m_streaming_ms": round(c35_ms, 2),
            "cutie_comp_15m_streaming_ms": round(c15_ms, 2),
            "cutie_comp_15m_in_e2e_ms": round(c15_e2e_ms, 2),
            "cutie_speedup_x": round(c35_ms / max(1e-3, c15_ms), 2),
            "mask_decode_roi_transfer_2roi_ms": round(decode_roi_ms, 2),
            "roi_sample_warp_2roi_ms": round(sample_warp_ms, 2),
            "full_glue_2roi_ms": round(full_glue_ms, 2),
            "roi_crop_and_warp_glue_2roi_ms": round(sample_warp_ms, 2),
            "cutie_bps_v2_head_2roi_ms": round(head_2roi_ms, 2),
            "cutie_bps_v2_head_per_roi_ms": round(head_2roi_ms / 2.0, 2),
            "pose_solver_2roi_ms": round(solver_2roi_ms, 2),
            "streaming_vos_no_glue_ms": round(no_glue_ms, 2),
            "streaming_vos_no_glue_fps": round(1000.0 / no_glue_ms, 2),
            "streaming_vos_with_glue_ms": round(with_glue_sum_ms, 2),
            "streaming_vos_with_glue_fps": round(1000.0 / with_glue_sum_ms, 2),
            "streaming_vos_e2e_measured_ms": round(e2e_measured_ms, 2),
            "streaming_vos_e2e_measured_fps": round(1000.0 / e2e_measured_ms, 2),
            "cold_auto_detect_1x_ms": round(cold_1x_ms, 1),
            "cold_auto_detect_1x_fps": round(1000.0 / cold_1x_ms, 2),
            "cold_auto_detect_2x_ms": round(cold_2x_ms, 1),
            "cold_auto_detect_2x_fps": round(1000.0 / cold_2x_ms, 2),
        }
        print(
            f"  [{dev.upper()}] Cutie35={c35_ms:.1f}ms vs Cutie15={c15_ms:.1f}ms "
            f"({c35_ms / c15_ms:.2f}x) | E2E Cutie={c15_e2e_ms:.1f}ms + "
            f"Glue={full_glue_ms:.1f}ms (dec/ROI={decode_roi_ms:.1f}, crop/warp={sample_warp_ms:.2f}) + "
            f"Head={head_2roi_ms:.1f}ms + Solver={solver_2roi_ms:.2f}ms -> "
            f"Full={e2e_measured_ms:.1f}ms ({1000.0 / e2e_measured_ms:.2f} FPS) | "
            f"Cold 1x/2x={cold_1x_ms:.0f}/{cold_2x_ms:.0f}ms",
            flush=True,
        )

    return out


# =============================================================================
# Part E: Sturman OFT — DLC-Free Independent Boxes & Temporal (±12f) Parts
# =============================================================================


def _compute_video_median_bg(vid_path: Path, n_samples: int = 40) -> np.ndarray:
    cap = cv2.VideoCapture(str(vid_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(
        0, max(0, total - 1), num=min(n_samples, max(1, total)), dtype=int
    )
    frames = []
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, bgr = cap.read()
        if ok and bgr is not None:
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    cap.release()
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def _detect_arena_and_mouse_dlcfree(
    gray: np.ndarray, bg_gray: np.ndarray
) -> Tuple[Optional[Tuple[int, int, int, int]], np.ndarray, Tuple[int, int, int, int]]:
    """Locate arena interior & dark C57 mouse strictly from image brightness & median-bg (0 DLC)."""
    h, w = gray.shape[:2]
    # Bright white enclosure walls bound the open-field arena (0 DLC corners!)
    wall = (bg_gray >= 150).astype(np.uint8)
    wy, wx = np.nonzero(wall)
    if wy.size > 500:
        ax0, ax1 = int(np.percentile(wx, 2)), int(np.percentile(wx, 98))
        ay0, ay1 = int(np.percentile(wy, 2)), int(np.percentile(wy, 98))
        arena_box = (ax0, ay0, ax1, ay1)
    else:
        mx, my = int(0.06 * w), int(0.06 * h)
        arena_box = (mx, my, w - mx, h - my)
        ax0, ay0, ax1, ay1 = arena_box
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    roi_mask[ay0:ay1, ax0:ax1] = 1

    diff = np.clip(bg_gray.astype(np.int16) - gray.astype(np.int16), 0, 255).astype(
        np.uint8
    )
    diff = diff * roi_mask
    thr = max(18, int(np.percentile(diff[roi_mask > 0], 99.6) * 0.45))
    bw = (diff >= thr).astype(np.uint8)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k5)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k5)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    best_i = -1
    best_score = -1.0
    for li in range(1, num_l):
        area = int(stats[li, cv2.CC_STAT_AREA])
        if area < 80 or area > 15000:
            continue
        mean_d = float(diff[labels == li].mean())
        score = float(area) * mean_d
        if score > best_score:
            best_score = score
            best_i = li
    if best_i < 0:
        return None, np.zeros((h, w), dtype=np.uint8), arena_box
    comp = (labels == best_i).astype(np.uint8)
    ys, xs = np.nonzero(comp)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return box, comp, arena_box


def _part_vec_from_5probs(
    probs5: np.ndarray,
    fg_mask: np.ndarray,
    center_xy: Tuple[float, float],
    arena_box: Tuple[int, int, int, int],
) -> np.ndarray:
    """Extract compact 13-d DLC-free anatomical part + silhouette + image-detected wall-distance vector."""
    fg = fg_mask > 0.35
    area = float(fg.sum())
    ax0, ay0, ax1, ay1 = arena_box
    aw = max(40.0, float(ax1 - ax0))
    ah = max(40.0, float(ay1 - ay0))
    cx, cy = center_xy
    wall_d = min(
        abs(cx - ax0) / aw,
        abs(ax1 - cx) / aw,
        abs(cy - ay0) / ah,
        abs(ay1 - cy) / ah,
    )
    if area < 10:
        return np.array([0.0] * 12 + [wall_d], dtype=np.float32)

    p5 = np.clip(probs5[:, fg], 1e-7, 1.0)
    p5 = p5 / np.clip(p5.sum(axis=0, keepdims=True), 1e-7, None)
    fracs = p5.mean(axis=1)  # head, snout, ear, torso, tail
    ent = float(-(p5 * np.log(p5)).sum(axis=0).mean() / math.log(5.0))
    ys, xs = np.nonzero(fg)
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    cov = np.cov(pts.T) if len(pts) > 3 else np.eye(2)
    ev = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-4))
    aspect = float(math.sqrt(ev[1] / ev[0]))
    cnts, _ = cv2.findContours(
        fg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    perim = float(sum(cv2.arcLength(c, True) for c in cnts)) if cnts else 1.0
    compact = float(4.0 * math.pi * area / max(1.0, perim * perim))

    w_head = np.clip(probs5[0] + probs5[1] + probs5[2], 0.0, 1.0) * fg
    w_torso = np.clip(probs5[3], 0.0, 1.0) * fg
    yy, xx = np.mgrid[0 : fg.shape[0], 0 : fg.shape[1]]
    if w_head.sum() > 1e-3 and w_torso.sum() > 1e-3:
        hx = float((xx * w_head).sum() / w_head.sum())
        hy = float((yy * w_head).sum() / w_head.sum())
        tx = float((xx * w_torso).sum() / w_torso.sum())
        ty = float((yy * w_torso).sum() / w_torso.sum())
        ht_dist = float(math.hypot(hx - tx, hy - ty) / max(1.0, math.sqrt(area)))
    else:
        ht_dist = 0.0
    head_tot = float(fracs[0] + fracs[1] + fracs[2])
    snout_to_head = float(fracs[1] / max(1e-4, head_tot))
    ear_to_head = float(fracs[2] / max(1e-4, head_tot))
    return np.array(
        [
            fracs[0],
            fracs[1],
            fracs[2],
            fracs[3],
            fracs[4],
            ent,
            aspect,
            compact,
            ht_dist,
            snout_to_head,
            ear_to_head,
            math.sqrt(area) / 64.0,
            wall_d,
        ],
        dtype=np.float32,
    )


def _lovo_eval_sturman_hgb(
    X: np.ndarray, y: np.ndarray, videos: Sequence[str], class_names: Sequence[str]
) -> Dict[str, Any]:
    uniq_v = sorted(set(videos))
    unt_v = [v for v in uniq_v if v not in {"OFT_12", "OFT_14"}]
    v_arr = np.asarray(videos)
    preds = np.zeros_like(y)
    per_vid_f1: Dict[str, float] = {}
    for v in uniq_v:
        tm = v_arr == v
        clf = HistGradientBoostingClassifier(
            max_iter=120, max_depth=4, learning_rate=0.06, random_state=42
        )
        clf.fit(X[~tm].astype(np.float32), y[~tm])
        preds[tm] = clf.predict(X[tm].astype(np.float32))
        per_vid_f1[v] = round(
            float(f1_score(y[tm], preds[tm], average="macro")) * 100.0, 2
        )
    pooled = round(float(f1_score(y, preds, average="macro")) * 100.0, 2)
    bal = round(float(balanced_accuracy_score(y, preds)) * 100.0, 2)
    pc = f1_score(y, preds, average=None, labels=list(range(len(class_names)))) * 100.0
    v8 = [per_vid_f1[v] for v in uniq_v]
    u6 = [per_vid_f1[v] for v in unt_v]
    return {
        "pooled_macro_f1": pooled,
        "balanced_acc": bal,
        "vid8_mean_f1": round(float(np.mean(v8)), 2),
        "vid8_sd_f1": round(float(np.std(v8, ddof=1)), 2),
        "untouched6_mean_f1": round(float(np.mean(u6)), 2),
        "untouched6_sd_f1": round(float(np.std(u6, ddof=1)), 2),
        "per_class_f1": {c: round(float(val), 2) for c, val in zip(class_names, pc)},
        "per_video_f1": per_vid_f1,
    }


def run_sturman_dlcfree_and_temporal(device: str) -> Dict[str, Any]:
    print(
        "\n=== Part E: Sturman OFT — DLC-Free Detection & Temporal (±12f) DT-v4 Parts ==="
    )
    from ultralytics import SAM

    st_cache = safe_torch_load(
        es.CACHE_ROOT / "cache_sturman_oft_ethology.pt", map_location="cpu"
    )["samples"]
    full_dlc = es._load_sturman_full_dlc()
    class_names = ["Exploring", "Grooming", "Supported", "Unsupported"]
    cls_to_id = {c: i for i, c in enumerate(class_names)}

    valid_samples = [
        s for s in st_cache if str(s["meta"].get("behavior", "")) in cls_to_id
    ]
    n = len(valid_samples)
    videos = [str(s["meta"]["video"]) for s in valid_samples]
    labels = np.array(
        [cls_to_id[str(s["meta"]["behavior"])] for s in valid_samples], dtype=np.int64
    )

    morph_dt4 = MousePartMorphNetPredictor.from_checkpoint(
        es.CKPT_ROOT / "morphnet_v3_dt_v4_0shot.pt", device="cpu"
    )
    cutie_head, _ = load_cutie_body_part_seg_checkpoint(
        es.CKPT_ROOT / "cutie_v2_dt_v4_full_distill0_s42.pt", device="cpu"
    )
    head_dev = cutie_head.float().to(device).eval()
    cutie, cutie_cfg, tap = es.load_cutie_backbone(device)
    sam_model = SAM(str(es.SAM2_WEIGHTS))

    by_vid: Dict[str, List[Tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for idx, s in enumerate(valid_samples):
        by_vid[str(s["meta"]["video"])].append((idx, s))

    X_temp_dlc = np.zeros((n, 36), dtype=np.float32)
    X_dlcfree_static_cutie = np.zeros((n, 13), dtype=np.float32)
    X_dlcbox_static_cutie = np.zeros((n, 13), dtype=np.float32)
    X_dlcfree_temp_morph = np.zeros(
        (n, 56), dtype=np.float32
    )  # mean13+sd13+delta13+center13+kin4
    X_dlcfree_temp_sil = np.zeros(
        (n, 24), dtype=np.float32
    )  # pure silhouette + speed + wall (0 parts, 0 DLC)

    mask_ious: List[float] = []
    det_hits = 0
    offsets = (-12, -6, 0, 6, 12)

    with tap:
        for vid_name, vid_items in sorted(by_vid.items()):
            vpath = STURMAN_VID_DIR / f"{vid_name}.mp4"
            bg_gray = _compute_video_median_bg(vpath, n_samples=40)
            cap = cv2.VideoCapture(str(vpath))
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_buf: Dict[int, np.ndarray] = {}

            def _get_bgr_rgb(
                fidx: int,
                *,
                _total_f: int = total_f,
                _buf: Dict[int, np.ndarray] = frame_buf,
                _cap: Any = cap,
            ) -> Tuple[np.ndarray, np.ndarray]:
                fi = max(0, min(_total_f - 1, int(fidx)))
                if fi not in _buf:
                    _cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                    ok, bgr = _cap.read()
                    if not ok or bgr is None:
                        bgr = np.zeros((576, 928, 3), dtype=np.uint8)
                    _buf[fi] = bgr
                bgr_i = _buf[fi]
                return bgr_i, cv2.cvtColor(bgr_i, cv2.COLOR_BGR2RGB)

            for idx, s in vid_items:
                meta = s["meta"]
                fidx = int(meta["frame_index"])
                corners = meta.get("arena_corners") or {}
                dk = meta["dlc_kps"]
                # 1) Exact 36-d Temporal DLC (12 static + 24 temporal, identical to es.run_sturman_oft_deconfounded)
                h_f, w_f = s["frame_hw"]
                x0_r, y0_r, x1_r, y1_r = s["roi"]
                cx_r, cy_r = 0.5 * (x0_r + x1_r), 0.5 * (y0_r + y1_r)
                if all(c in corners for c in ("tl", "tr", "bl", "br")):
                    ax0 = 0.5 * (corners["tl"][0] + corners["bl"][0])
                    ax1 = 0.5 * (corners["tr"][0] + corners["br"][0])
                    ay0 = 0.5 * (corners["tl"][1] + corners["tr"][1])
                    ay1 = 0.5 * (corners["bl"][1] + corners["br"][1])
                    aw, ah = max(40.0, abs(ax1 - ax0)), max(40.0, abs(ay1 - ay0))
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
                    d_nw = d_bw = min(
                        cx_r / w_f, (w_f - cx_r) / w_f, cy_r / h_f, (h_f - cy_r) / h_f
                    )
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
                dlc_static = [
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
                dlc_temp_kin = (
                    es._extract_temporal_dlc_kinematics(
                        full_dlc[vid_name], fidx, corners
                    )
                    if vid_name in full_dlc
                    else [0.0] * 24
                )
                X_temp_dlc[idx] = np.asarray(
                    dlc_static + dlc_temp_kin, dtype=np.float32
                )

                # 2) Cached DLC-box Cutie-BPS v2 static parts (reference)
                bgr0, rgb0 = _get_bgr_rgb(fidx)
                gray0 = cv2.cvtColor(rgb0, cv2.COLOR_RGB2GRAY)
                box_df, _blob0, arena_box = _detect_arena_and_mouse_dlcfree(
                    gray0, bg_gray
                )

                with torch.inference_mode():
                    pr_ref, _ = predict_cutie_body_part_probs(
                        head_dev,
                        s["p4"].float().unsqueeze(0).to(device),
                        s["p8"].float().unsqueeze(0).to(device),
                        s["mask"].float().unsqueeze(0).to(device),
                        s["img"].float().unsqueeze(0).to(device),
                        None,
                        d4_tta=False,
                        clamp_to_mask=True,
                    )
                X_dlcbox_static_cutie[idx] = _part_vec_from_5probs(
                    pr_ref[0, 1:6].detach().cpu().numpy(),
                    s["mask"].float()[0].numpy(),
                    (cx_r, cy_r),
                    arena_box,
                )

                # 3) DLC-Free median-bg detection -> SAM 2.1 -> Cutie-BPS v2 on center frame
                if box_df is not None:
                    det_hits += 1
                    bx0_p = max(0.0, float(box_df[0]) - 8.0)
                    by0_p = max(0.0, float(box_df[1]) - 8.0)
                    bx1_p = min(float(w_f), float(box_df[2]) + 8.0)
                    by1_p = min(float(h_f), float(box_df[3]) + 8.0)
                    sres = sam_model.predict(
                        bgr0,
                        bboxes=np.asarray(
                            [[bx0_p, by0_p, bx1_p, by1_p]], dtype=np.float32
                        ),
                        device=device,
                        verbose=False,
                    )
                    if (
                        sres
                        and sres[0].masks is not None
                        and len(sres[0].masks.data) > 0
                    ):
                        sam_m0 = sres[0].masks.data[0].cpu().numpy() > 0.5
                        if sam_m0.shape != (h_f, w_f):
                            sam_m0 = (
                                cv2.resize(
                                    sam_m0.astype(np.uint8),
                                    (w_f, h_f),
                                    interpolation=cv2.INTER_NEAREST,
                                )
                                > 0
                            )
                    else:
                        sam_m0 = _blob0 > 0

                    # Audit mask IoU vs cached DLC-box SAM mask
                    cx0, cy0, cx1, cy1 = [int(v) for v in s["crop_bbox"]]
                    ref_full = np.zeros((h_f, w_f), dtype=bool)
                    mc = np.asarray(s["mask_crop"], dtype=bool)
                    rh, rw = min(cy1 - cy0, mc.shape[0]), min(cx1 - cx0, mc.shape[1])
                    ref_full[cy0 : cy0 + rh, cx0 : cx0 + rw] = mc[:rh, :rw]
                    inter = float(np.logical_and(sam_m0, ref_full).sum())
                    union = float(np.logical_or(sam_m0, ref_full).sum())
                    mask_ious.append(inter / max(1.0, union))

                    rois_df = es.extract_cutie_rois_for_frame(
                        cutie, cutie_cfg, tap, rgb0, [sam_m0], device=device
                    )
                    if rois_df and rois_df[0] is not None:
                        rr = rois_df[0]
                        with torch.inference_mode():
                            pr_df, _ = predict_cutie_body_part_probs(
                                head_dev,
                                rr["p4"].float().unsqueeze(0).to(device),
                                rr["p8"].float().unsqueeze(0).to(device),
                                rr["mask"].float().unsqueeze(0).to(device),
                                rr["img"].float().unsqueeze(0).to(device),
                                None,
                                d4_tta=False,
                                clamp_to_mask=True,
                            )
                        df_cx = 0.5 * (rr["roi"][0] + rr["roi"][2])
                        df_cy = 0.5 * (rr["roi"][1] + rr["roi"][3])
                        X_dlcfree_static_cutie[idx] = _part_vec_from_5probs(
                            pr_df[0, 1:6].detach().cpu().numpy(),
                            rr["mask"].float()[0].numpy(),
                            (df_cx, df_cy),
                            arena_box,
                        )

                # 4) Continuous-window (±12f = ±0.48s) DLC-FREE SAM 2.1 + temporal DT-v4 part kinematics!
                seq_vecs: List[np.ndarray] = []
                seq_sils: List[np.ndarray] = []
                seq_cxy: List[np.ndarray] = []
                for off in offsets:
                    bgrt, rgbt = _get_bgr_rgb(fidx + off)
                    gt = cv2.cvtColor(rgbt, cv2.COLOR_RGB2GRAY)
                    bt, blobt, ab_t = _detect_arena_and_mouse_dlcfree(gt, bg_gray)
                    if bt is None:
                        seq_vecs.append(np.zeros(13, dtype=np.float32))
                        seq_sils.append(np.zeros(5, dtype=np.float32))
                        seq_cxy.append(np.array([0.0, 0.0], dtype=np.float32))
                        continue
                    bx0_t = max(0.0, float(bt[0]) - 8.0)
                    by0_t = max(0.0, float(bt[1]) - 8.0)
                    bx1_t = min(float(w_f), float(bt[2]) + 8.0)
                    by1_t = min(float(h_f), float(bt[3]) + 8.0)
                    if off == 0 and box_df is not None:
                        mask_t = sam_m0
                    else:
                        sres_t = sam_model.predict(
                            bgrt,
                            bboxes=np.asarray(
                                [[bx0_t, by0_t, bx1_t, by1_t]], dtype=np.float32
                            ),
                            device=device,
                            verbose=False,
                        )
                        if (
                            sres_t
                            and sres_t[0].masks is not None
                            and len(sres_t[0].masks.data) > 0
                        ):
                            mask_t = sres_t[0].masks.data[0].cpu().numpy() > 0.5
                            if mask_t.shape != (h_f, w_f):
                                mask_t = (
                                    cv2.resize(
                                        mask_t.astype(np.uint8),
                                        (w_f, h_f),
                                        interpolation=cv2.INTER_NEAREST,
                                    )
                                    > 0
                                )
                        else:
                            mask_t = blobt > 0
                    ys_t, xs_t = np.nonzero(mask_t)
                    if ys_t.size < 20:
                        mask_t = blobt > 0
                        ys_t, xs_t = np.nonzero(mask_t)
                    x0, y0, x1, y1 = (
                        int(xs_t.min()),
                        int(ys_t.min()),
                        int(xs_t.max()) + 1,
                        int(ys_t.max()) + 1,
                    )
                    cxy = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)], dtype=np.float32)
                    seq_cxy.append(cxy)
                    pad = max(8, int(round(0.25 * max(x1 - x0, y1 - y0))))
                    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
                    cx1, cy1 = min(w_f, x1 + pad), min(h_f, y1 + pad)
                    rc = rgbt[cy0:cy1, cx0:cx1]
                    mc_t = mask_t[cy0:cy1, cx0:cx1]
                    morph_dt4.reset_temporal_state()
                    m_out = morph_dt4.predict_instance(rc, mc_t, camera_view="top")
                    if m_out is not None:
                        crop_o, res_o = m_out
                        bx0, by0, bx1, by1 = [int(v) for v in crop_o.crop_bbox]
                        wp = res_o.work_part_probs.astype(np.float32)
                        ch, cw = by1 - by0, bx1 - bx0
                        if wp.shape[1:] != (ch, cw):
                            wp = np.stack(
                                [
                                    cv2.resize(
                                        wp[c], (cw, ch), interpolation=cv2.INTER_LINEAR
                                    )
                                    for c in range(5)
                                ],
                                axis=0,
                            )
                        pv = _part_vec_from_5probs(
                            wp,
                            mc_t[by0:by1, bx0:bx1].astype(np.float32),
                            (float(cxy[0]), float(cxy[1])),
                            ab_t,
                        )
                    else:
                        pv = np.zeros(13, dtype=np.float32)
                    seq_vecs.append(pv)
                    seq_sils.append(
                        np.array(
                            [
                                pv[6],
                                pv[7],
                                pv[11],
                                pv[12],
                                float(mask_t.sum()) / 5000.0,
                            ],
                            dtype=np.float32,
                        )
                    )

                sv = np.stack(seq_vecs, axis=0)  # (5, 13)
                ss = np.stack(seq_sils, axis=0)  # (5, 5)
                scxy = np.stack(seq_cxy, axis=0)  # (5, 2)
                step_d = np.linalg.norm(np.diff(scxy, axis=0), axis=1)
                net_disp = float(np.linalg.norm(scxy[-1] - scxy[0]))
                kin4 = np.array(
                    [
                        float(np.mean(step_d)) / 50.0,
                        float(np.std(step_d)) / 50.0,
                        float(np.max(step_d)) / 50.0,
                        net_disp / 100.0,
                    ],
                    dtype=np.float32,
                )
                X_dlcfree_temp_morph[idx] = np.concatenate(
                    [sv.mean(axis=0), sv.std(axis=0), sv[-1] - sv[0], sv[2], kin4],
                    axis=0,
                )
                X_dlcfree_temp_sil[idx] = np.concatenate(
                    [ss.mean(axis=0), ss.std(axis=0), ss[-1] - ss[0], ss[2], kin4],
                    axis=0,
                )

            cap.release()
            frame_buf.clear()
            print(f"  Processed {vid_name}: {len(vid_items)} frames", flush=True)

    del sam_model, cutie, head_dev
    gc.collect()

    configs = {
        "dlcfree_static_cutie_0dlc": X_dlcfree_static_cutie,
        "dlcbox_static_cutie_0dlc": X_dlcbox_static_cutie,
        "dlcfree_temp_sil_0dlc": X_dlcfree_temp_sil,
        "dlcfree_temp_parts_0dlc": X_dlcfree_temp_morph,
        "temp_dlc_36d": X_temp_dlc,
        "dlcfree_temp_sil_plus_temp_dlc": np.concatenate(
            [X_dlcfree_temp_sil, X_temp_dlc], axis=1
        ),
        "dlcfree_static_cutie_plus_temp_dlc": np.concatenate(
            [X_dlcfree_static_cutie, X_temp_dlc], axis=1
        ),
        "dlcfree_temp_parts_plus_temp_dlc": np.concatenate(
            [X_dlcfree_temp_morph, X_temp_dlc], axis=1
        ),
        "dlcfree_both_parts_plus_temp_dlc": np.concatenate(
            [X_dlcfree_static_cutie, X_dlcfree_temp_morph, X_temp_dlc], axis=1
        ),
    }
    res_table = {
        k: _lovo_eval_sturman_hgb(X, labels, videos, class_names)
        for k, X in configs.items()
    }
    v8_keys = sorted(set(videos))
    u6_keys = [v for v in v8_keys if v not in {"OFT_12", "OFT_14"}]

    tests = {
        "dlcfree_temp_parts_0dlc_vs_temp_sil_0dlc_8v": _paired_map_wilcoxon(
            res_table["dlcfree_temp_parts_0dlc"]["per_video_f1"],
            res_table["dlcfree_temp_sil_0dlc"]["per_video_f1"],
            v8_keys,
        ),
        "dlcfree_temp_parts_plus_dlc_vs_temp_dlc_8v": _paired_map_wilcoxon(
            res_table["dlcfree_temp_parts_plus_temp_dlc"]["per_video_f1"],
            res_table["temp_dlc_36d"]["per_video_f1"],
            v8_keys,
        ),
        "dlcfree_temp_parts_plus_dlc_vs_temp_sil_dlc_8v": _paired_map_wilcoxon(
            res_table["dlcfree_temp_parts_plus_temp_dlc"]["per_video_f1"],
            res_table["dlcfree_temp_sil_plus_temp_dlc"]["per_video_f1"],
            v8_keys,
        ),
        "dlcfree_temp_parts_plus_dlc_vs_temp_dlc_6unt": _paired_map_wilcoxon(
            res_table["dlcfree_temp_parts_plus_temp_dlc"]["per_video_f1"],
            res_table["temp_dlc_36d"]["per_video_f1"],
            u6_keys,
        ),
        "dlcfree_static_cutie_plus_dlc_vs_temp_dlc_8v": _paired_map_wilcoxon(
            res_table["dlcfree_static_cutie_plus_temp_dlc"]["per_video_f1"],
            res_table["temp_dlc_36d"]["per_video_f1"],
            v8_keys,
        ),
        "dlcfree_both_parts_plus_dlc_vs_temp_dlc_8v": _paired_map_wilcoxon(
            res_table["dlcfree_both_parts_plus_temp_dlc"]["per_video_f1"],
            res_table["temp_dlc_36d"]["per_video_f1"],
            v8_keys,
        ),
        "dlcfree_both_parts_plus_dlc_vs_temp_sil_dlc_8v": _paired_map_wilcoxon(
            res_table["dlcfree_both_parts_plus_temp_dlc"]["per_video_f1"],
            res_table["dlcfree_temp_sil_plus_temp_dlc"]["per_video_f1"],
            v8_keys,
        ),
        "dlcfree_both_parts_plus_dlc_vs_temp_dlc_6unt": _paired_map_wilcoxon(
            res_table["dlcfree_both_parts_plus_temp_dlc"]["per_video_f1"],
            res_table["temp_dlc_36d"]["per_video_f1"],
            u6_keys,
        ),
    }

    for k, r in res_table.items():
        print(
            f"  [Sturman {k:38s}] pool={r['pooled_macro_f1']:.1f}% "
            f"8v={r['vid8_mean_f1']:.1f}±{r['vid8_sd_f1']:.1f}% 6unt={r['untouched6_mean_f1']:.1f}%",
            flush=True,
        )
    print(
        f"  [DLC-Free SAM vs DLC-Box SAM] det_rate={100.0 * det_hits / n:.1f}% "
        f"mean_mask_IoU={float(np.mean(mask_ious)):.4f} median={float(np.median(mask_ious)):.4f}",
        flush=True,
    )
    return {
        "n_frames": n,
        "dlcfree_detection_rate_pct": round(100.0 * det_hits / max(1, n), 2),
        "dlcfree_vs_dlcbox_sam_mask_iou_mean": round(float(np.mean(mask_ious)), 4),
        "dlcfree_vs_dlcbox_sam_mask_iou_median": round(float(np.median(mask_ious)), 4),
        "lovo_table": res_table,
        "paired_tests": tests,
    }


# =============================================================================
# Part F: Expanded 8-Episode Strictly Untouched CalMS21 Streaming VOS Cohort
# =============================================================================


def _select_untouched_calms21_bouts(
    annot_root: Mapping[str, Any],
    *,
    bout_len: int = 60,
    min_gap: int = 150,
) -> List[Dict[str, Any]]:
    """Select 8 non-overlapping 60-frame bouts strictly from untouched mouse079/080/084."""
    specs = [
        ("mouse080_task1_annotator1", 2, 3),  # 3 mounting bouts
        ("mouse084_task1_annotator1", 2, 3),  # 3 mounting bouts
        ("mouse079_task1_annotator1", 0, 2),  # 2 attack/close-contact bouts
    ]
    bouts: List[Dict[str, Any]] = []
    for vstem, target_cls, n_want in specs:
        key = next(k for k in annot_root if vstem in k)
        ann = np.asarray(annot_root[key]["annotations"], dtype=np.int32)
        kps = np.asarray(annot_root[key]["keypoints"], dtype=np.float32)  # (T, 2, 2, 7)
        win = np.convolve(
            (ann == target_cls).astype(np.int32),
            np.ones(bout_len, dtype=np.int32),
            mode="valid",
        )
        order = np.argsort(-win)
        chosen: List[int] = []
        for s in order:
            si = int(s)
            if win[si] < 15:
                break
            if all(abs(si - c) >= min_gap for c in chosen):
                chosen.append(si)
                if len(chosen) >= n_want:
                    break
        for bi, si in enumerate(sorted(chosen)):
            bouts.append(
                {
                    "episode_id": f"{vstem.split('_')[0]}_b{bi}_{si}",
                    "video": vstem,
                    "video_key": key,
                    "start_frame": si,
                    "end_frame": si + bout_len,
                    "target_behavior_frames": int(win[si]),
                    "behavior_cls": target_cls,
                    "keypoints": kps[si : si + bout_len],
                }
            )
    return bouts


def run_calms21_expanded_untouched(device: str) -> Dict[str, Any]:
    print(
        "\n=== Part F: Expanded 8-Episode Strictly Untouched CalMS21 Streaming VOS ==="
    )
    from ultralytics import SAM
    from build_multilab_real_eval_caches import _resolve_mutual_exclusion

    apply_bidirectional_temporal_polarity_lock = (
        es.apply_bidirectional_temporal_polarity_lock
    )

    d = json.loads(
        (es.CALMS21_ROOT / "calms21_task1_test.json").read_text(encoding="utf-8")
    )
    annot_root = d["annotator-id_0"]
    bouts = _select_untouched_calms21_bouts(annot_root, bout_len=60, min_gap=150)
    print(
        f"  Selected {len(bouts)} untouched episodes: {[b['episode_id'] for b in bouts]}",
        flush=True,
    )

    sam_model = SAM(str(es.SAM2_WEIGHTS))
    cutie, cutie_cfg, tap = es.load_cutie_backbone(device)
    head, _ = load_cutie_body_part_seg_checkpoint(
        es.CKPT_ROOT / "cutie_v2_dt_v4_full_distill0_s42.pt", device="cpu"
    )
    head_dev = head.to(device).eval()

    kp_order = [
        "nose",
        "left_ear",
        "right_ear",
        "neck",
        "left_hip",
        "right_hip",
        "tail_base",
    ]
    max_int = int(cutie_cfg.max_internal_size)

    ep_summaries: List[Dict[str, Any]] = []
    mode_all: Dict[str, Dict[str, List[float]]] = {
        m: defaultdict(list)
        for m in (
            "cold_single_frame",
            "true_streaming_vos_only",
            "true_streaming_vos_abs_lock",
        )
    }
    total_vos_fallbacks = 0
    total_instances = 0
    total_anchors = 0
    total_corrected = 0

    with tap, torch.inference_mode():
        for bout in bouts:
            vpath = es.CALMS21_ROOT / "videos" / f"{bout['video']}.mp4"
            cap = cv2.VideoCapture(str(vpath))
            frames_bgr: List[np.ndarray] = []
            frames_rgb: List[np.ndarray] = []
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(bout["start_frame"]))
            for _ in range(60):
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                frames_bgr.append(bgr)
                frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()

            kps_ep = bout["keypoints"]  # (60, 2, 2, 7)
            h_f, w_f = frames_rgb[0].shape[:2]

            # Episode-level chirality normalization (identical to es._ensure_calms_chirality)
            dets: List[float] = []
            for t in range(len(frames_rgb)):
                for m_idx in range(2):
                    g = {
                        kp_order[k]: (
                            float(kps_ep[t, m_idx, 0, k]),
                            float(kps_ep[t, m_idx, 1, k]),
                        )
                        for k in range(7)
                    }
                    hv = np.array(g["nose"]) - np.array(g["neck"])
                    lr = np.array(g["left_ear"]) - np.array(g["right_ear"])
                    dets.append(float(hv[0] * lr[1] - hv[1] * lr[0]))
            swap_ep_lr = bool(dets and float(np.median(dets)) > 0.0)

            def _gt_for(
                t_i: int,
                m_i: int,
                *,
                _kps_ep: Any = kps_ep,
                _swap_lr: bool = swap_ep_lr,
            ) -> Tuple[Dict[str, Tuple[float, float]], float, bool]:
                g = {
                    kp_order[k]: (
                        float(_kps_ep[t_i, m_i, 0, k]),
                        float(_kps_ep[t_i, m_i, 1, k]),
                    )
                    for k in range(7)
                }
                if _swap_lr:
                    g["left_ear"], g["right_ear"] = g["right_ear"], g["left_ear"]
                    g["left_hip"], g["right_hip"] = g["right_hip"], g["left_hip"]
                bl = float(
                    math.hypot(
                        g["nose"][0] - g["tail_base"][0],
                        g["nose"][1] - g["tail_base"][1],
                    )
                )
                return g, max(45.0, bl), bool(bl < 72.0)

            # Seed frame 0 ONLY with SAM 2.1 masks
            boxes0 = []
            centers0 = []
            for m_idx in range(2):
                xs = kps_ep[0, m_idx, 0, :]
                ys = kps_ep[0, m_idx, 1, :]
                x0, y0 = (
                    max(0.0, float(xs.min()) - 18.0),
                    max(0.0, float(ys.min()) - 18.0),
                )
                x1, y1 = (
                    min(float(w_f), float(xs.max()) + 18.0),
                    min(float(h_f), float(ys.max()) + 18.0),
                )
                boxes0.append((x0, y0, x1, y1))
                centers0.append((0.5 * (x0 + x1), 0.5 * (y0 + y1)))
            f0_masks = es._sam2_masks_from_boxes(
                sam_model, frames_bgr[0], boxes0, centers0
            )
            f0_masks = _resolve_mutual_exclusion(f0_masks, centers0)
            lbl0 = np.zeros((h_f, w_f), dtype=np.int32)
            for m_idx, bm_i in enumerate(f0_masks):
                lbl0[np.asarray(bm_i, dtype=bool)] = m_idx + 1

            # Persistent streaming InferenceCore over all 60 frames (ZERO resets!)
            proc = InferenceCore(cutie, cfg=cutie_cfg)
            stream_by_tid: Dict[int, List[Dict[str, Any]]] = {1: [], 2: []}
            prev_probs: Dict[int, np.ndarray] = {}
            prev_rois: Dict[int, Tuple[float, float, float, float]] = {}
            ep_fallbacks = 0

            for t_idx, (bgr, rgb) in enumerate(zip(frames_bgr, frames_rgb)):
                img_t = image_to_torch(rgb, device=device)
                tap.clear()
                if t_idx == 0:
                    proc.step(
                        img_t,
                        torch.from_numpy(lbl0).to(device),
                        objects=[1, 2],
                        idx_mask=True,
                    )
                    tap.clear()
                    out_prob = proc.step(img_t)
                else:
                    out_prob = proc.step(img_t)

                p4_all = tap.p4.detach().cpu().float()
                p8_all = tap.p8.detach().cpu().float()
                pred_lbl = proc.output_prob_to_mask(out_prob).detach().cpu().numpy()
                img_f = image_to_torch(rgb, device="cpu").unsqueeze(0).float()

                # Collect masks for this frame (streaming VOS mask, SAM fallback only if track lost)
                frame_masks: List[np.ndarray] = []
                for obj_id in (1, 2):
                    m_idx = obj_id - 1
                    total_instances += 1
                    m_vos = pred_lbl == obj_id
                    if int(m_vos.sum()) < 40:
                        ep_fallbacks += 1
                        total_vos_fallbacks += 1
                        xs = kps_ep[t_idx, m_idx, 0, :]
                        ys = kps_ep[t_idx, m_idx, 1, :]
                        bx = (
                            max(0.0, float(xs.min()) - 18.0),
                            max(0.0, float(ys.min()) - 18.0),
                            min(float(w_f), float(xs.max()) + 18.0),
                            min(float(h_f), float(ys.max()) + 18.0),
                        )
                        fb_m = es._sam2_masks_from_boxes(
                            sam_model,
                            bgr,
                            [bx],
                            [(0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3]))],
                        )
                        m_vos = np.asarray(fb_m[0], dtype=bool)
                    frame_masks.append(m_vos)

                # Cold single-frame Cutie features on the EXACT same frame_masks (de-confounded!)
                cold_rois = es.extract_cutie_rois_for_frame(
                    cutie, cutie_cfg, tap, rgb, frame_masks, device=device
                )

                for obj_id in (1, 2):
                    oi = obj_id - 1
                    m_vos = frame_masks[oi]
                    mk_f = m_vos.astype(np.float32)
                    roi = es.compute_square_roi_from_mask(
                        mk_f, pad_scale=1.50, min_size=64.0
                    )
                    if roi is None or cold_rois[oi] is None:
                        continue
                    p4_obj = p4_all[:, oi] if p4_all.ndim == 5 else p4_all
                    p8_obj = p8_all[:, oi] if p8_all.ndim == 5 else p8_all
                    p4_r = es.sample_roi_tensor(
                        p4_obj,
                        roi,
                        frame_hw=(h_f, w_f),
                        out_size=32,
                        max_internal_size=max_int,
                        feat_stride=4,
                    )
                    p8_r = es.sample_roi_tensor(
                        p8_obj,
                        roi,
                        frame_hw=(h_f, w_f),
                        out_size=16,
                        max_internal_size=max_int,
                        feat_stride=8,
                    )
                    mk_r = es.sample_roi_tensor(
                        torch.from_numpy(mk_f).view(1, 1, h_f, w_f),
                        roi,
                        frame_hw=(h_f, w_f),
                        out_size=64,
                    )
                    im_r = es.sample_roi_tensor(
                        img_f, roi, frame_hw=(h_f, w_f), out_size=64
                    )

                    prev_t = None
                    if obj_id in prev_probs:
                        warped = es._warp_prev_probs_between_rois(
                            prev_probs[obj_id], prev_rois[obj_id], roi, roi_size=64
                        )
                        prev_t = torch.from_numpy(warped).unsqueeze(0).to(device)

                    pr_s, u_s = predict_cutie_body_part_probs(
                        head_dev,
                        p4_r.to(device),
                        p8_r.to(device),
                        mk_r.to(device),
                        im_r.to(device),
                        prev_t,
                        d4_tta=False,
                        clamp_to_mask=True,
                    )
                    pr_s_np = pr_s[0].cpu().numpy()
                    prev_probs[obj_id] = pr_s_np
                    prev_rois[obj_id] = roi

                    cr = cold_rois[oi]
                    pr_c, _ = predict_cutie_body_part_probs(
                        head_dev,
                        cr["p4"].float().unsqueeze(0).to(device),
                        cr["p8"].float().unsqueeze(0).to(device),
                        cr["mask"].float().unsqueeze(0).to(device),
                        cr["img"].float().unsqueeze(0).to(device),
                        None,
                        d4_tta=False,
                        clamp_to_mask=True,
                    )
                    gt_d, bl, is_curled = _gt_for(t_idx, oi)
                    stream_by_tid[obj_id].append(
                        {
                            "cold_probs": pr_c[0].cpu().numpy(),
                            "cold_mask": cr["mask"].float()[0].numpy(),
                            "cold_roi": cr["roi"],
                            "stream_probs": pr_s_np,
                            "stream_mask": mk_r[0, 0].numpy(),
                            "stream_roi": roi,
                            "stream_ent": float(u_s[0].item()),
                            "p4": p4_r,
                            "p8": p8_r,
                            "mk": mk_r,
                            "im": im_r,
                            "gt_kps": gt_d,
                            "body_len": bl,
                            "is_curled": is_curled,
                        }
                    )

            # Fixed absolute-threshold lock + score all 3 modes
            ep_mode_pck: Dict[str, List[float]] = defaultdict(list)
            ep_mode_pol: Dict[str, List[float]] = defaultdict(list)
            ep_mode_swp: Dict[str, List[float]] = defaultdict(list)
            ep_anch = 0
            ep_corr = 0

            for tid, traj in sorted(stream_by_tid.items()):
                if len(traj) < 2:
                    continue
                locked = apply_bidirectional_temporal_polarity_lock(
                    [x["stream_probs"] for x in traj],
                    [x["stream_mask"] > 0.35 for x in traj],
                    [x["stream_ent"] for x in traj],
                    anchor_entropy_max=0.14,
                    uncertain_entropy_min=0.20,
                    max_temporal_gap=18,
                    decay_frames=6.0,
                    flip_cos_threshold=-0.20,
                )
                ep_anch += int(locked["anchor_count"])
                ep_corr += len(locked["corrected_indices"])
                corr_set = set(locked["corrected_indices"])

                for idx_t, x in enumerate(traj):
                    if idx_t in corr_set:
                        pr_rot, _ = predict_cutie_body_part_probs(
                            head_dev,
                            torch.rot90(x["p4"], k=2, dims=(-2, -1)).to(device),
                            torch.rot90(x["p8"], k=2, dims=(-2, -1)).to(device),
                            torch.rot90(x["mk"], k=2, dims=(-2, -1)).to(device),
                            torch.rot90(x["im"], k=2, dims=(-2, -1)).to(device),
                            None,
                            d4_tta=False,
                            clamp_to_mask=True,
                        )
                        pr_unrot = (
                            torch.rot90(pr_rot, k=2, dims=(-2, -1))[0].cpu().numpy()
                        )
                        u_lk = es._polarity_unit_vec(
                            locked["part_probs_seq"][idx_t][1:], x["stream_mask"] > 0.35
                        )
                        u_rt = es._polarity_unit_vec(
                            pr_unrot[1:], x["stream_mask"] > 0.35
                        )
                        pr_lock_cur = (
                            pr_unrot
                            if (
                                u_lk is not None
                                and u_rt is not None
                                and float(np.dot(u_lk, u_rt)) > 0.2
                            )
                            else locked["part_probs_seq"][idx_t]
                        )
                    else:
                        pr_lock_cur = x["stream_probs"]

                    for mname, pr_cur, mk_cur, roi_cur in (
                        (
                            "cold_single_frame",
                            x["cold_probs"],
                            x["cold_mask"],
                            x["cold_roi"],
                        ),
                        (
                            "true_streaming_vos_only",
                            x["stream_probs"],
                            x["stream_mask"],
                            x["stream_roi"],
                        ),
                        (
                            "true_streaming_vos_abs_lock",
                            pr_lock_cur,
                            x["stream_mask"],
                            x["stream_roi"],
                        ),
                    ):
                        kps_p = _extract_kps_from_cutie_probs(pr_cur, mk_cur, roi_cur)
                        sc = es._score_visible_keypoints(
                            kps_p, x["gt_kps"], x["body_len"]
                        )
                        pck_v = float(sc["pck020"]) * 100.0
                        pol_v = float(bool(sc["pol"])) * 100.0
                        swp_v = float(bool(sc["swap"])) * 100.0
                        ep_mode_pck[mname].append(pck_v)
                        ep_mode_pol[mname].append(pol_v)
                        ep_mode_swp[mname].append(swp_v)
                        mode_all[mname]["pck"].append(pck_v)
                        mode_all[mname]["pol"].append(pol_v)
                        mode_all[mname]["swp"].append(swp_v)
                        if x["is_curled"]:
                            mode_all[mname]["curl_pck"].append(pck_v)
                            mode_all[mname]["curl_swp"].append(swp_v)

            total_anchors += ep_anch
            total_corrected += ep_corr
            ep_rec = {
                "episode_id": bout["episode_id"],
                "video": bout["video"],
                "start_frame": bout["start_frame"],
                "n_instances": len(ep_mode_pck["cold_single_frame"]),
                "fallbacks": ep_fallbacks,
                "anchors": ep_anch,
                "corrected": ep_corr,
                "cold_pck020": round(
                    float(np.mean(ep_mode_pck["cold_single_frame"])), 2
                ),
                "stream_pck020": round(
                    float(np.mean(ep_mode_pck["true_streaming_vos_only"])), 2
                ),
                "lock_pck020": round(
                    float(np.mean(ep_mode_pck["true_streaming_vos_abs_lock"])), 2
                ),
                "cold_polarity": round(
                    float(np.mean(ep_mode_pol["cold_single_frame"])), 2
                ),
                "stream_polarity": round(
                    float(np.mean(ep_mode_pol["true_streaming_vos_only"])), 2
                ),
                "lock_polarity": round(
                    float(np.mean(ep_mode_pol["true_streaming_vos_abs_lock"])), 2
                ),
                "cold_swap": round(float(np.mean(ep_mode_swp["cold_single_frame"])), 2),
                "stream_swap": round(
                    float(np.mean(ep_mode_swp["true_streaming_vos_only"])), 2
                ),
                "lock_swap": round(
                    float(np.mean(ep_mode_swp["true_streaming_vos_abs_lock"])), 2
                ),
            }
            ep_summaries.append(ep_rec)
            print(
                f"  [{ep_rec['episode_id']}] PCK {ep_rec['cold_pck020']:.1f}->{ep_rec['stream_pck020']:.1f}->{ep_rec['lock_pck020']:.1f}% | "
                f"Pol {ep_rec['cold_polarity']:.1f}->{ep_rec['stream_polarity']:.1f}->{ep_rec['lock_polarity']:.1f}% | "
                f"Swp {ep_rec['cold_swap']:.1f}->{ep_rec['stream_swap']:.1f}->{ep_rec['lock_swap']:.1f}% (fb={ep_fallbacks}, corr={ep_corr})",
                flush=True,
            )

    del sam_model, cutie, head_dev
    gc.collect()

    ep_ids = [e["episode_id"] for e in ep_summaries]
    tests = {
        "stream_vs_cold_pck": _paired_map_wilcoxon(
            {e["episode_id"]: e["stream_pck020"] for e in ep_summaries},
            {e["episode_id"]: e["cold_pck020"] for e in ep_summaries},
            ep_ids,
        ),
        "stream_vs_cold_polarity": _paired_map_wilcoxon(
            {e["episode_id"]: e["stream_polarity"] for e in ep_summaries},
            {e["episode_id"]: e["cold_polarity"] for e in ep_summaries},
            ep_ids,
        ),
        "stream_vs_cold_swap_reduction": _paired_map_wilcoxon(
            {e["episode_id"]: e["cold_swap"] for e in ep_summaries},
            {e["episode_id"]: e["stream_swap"] for e in ep_summaries},
            ep_ids,
        ),
        "lock_vs_cold_pck": _paired_map_wilcoxon(
            {e["episode_id"]: e["lock_pck020"] for e in ep_summaries},
            {e["episode_id"]: e["cold_pck020"] for e in ep_summaries},
            ep_ids,
        ),
        "lock_vs_cold_polarity": _paired_map_wilcoxon(
            {e["episode_id"]: e["lock_polarity"] for e in ep_summaries},
            {e["episode_id"]: e["cold_polarity"] for e in ep_summaries},
            ep_ids,
        ),
        "lock_vs_cold_swap_reduction": _paired_map_wilcoxon(
            {e["episode_id"]: e["cold_swap"] for e in ep_summaries},
            {e["episode_id"]: e["lock_swap"] for e in ep_summaries},
            ep_ids,
        ),
    }

    def _pack_mode(m: str) -> Dict[str, Any]:
        d = mode_all[m]
        return {
            "pck020": round(float(np.mean(d["pck"])), 2),
            "polarity": round(float(np.mean(d["pol"])), 2),
            "swap": round(float(np.mean(d["swp"])), 2),
            "curled_pck020": round(float(np.mean(d["curl_pck"])), 2)
            if d["curl_pck"]
            else 0.0,
            "curled_swap": round(float(np.mean(d["curl_swp"])), 2)
            if d["curl_swp"]
            else 0.0,
        }

    out = {
        "n_episodes": len(ep_summaries),
        "untouched_videos": ["mouse079", "mouse080", "mouse084"],
        "n_instances_total": total_instances,
        "vos_mask_fallbacks": total_vos_fallbacks,
        "total_anchors": total_anchors,
        "total_corrected": total_corrected,
        "n_curled": len(mode_all["cold_single_frame"]["curl_pck"]),
        "modes_pooled": {
            m: _pack_mode(m)
            for m in (
                "cold_single_frame",
                "true_streaming_vos_only",
                "true_streaming_vos_abs_lock",
            )
        },
        "episode_paired_wilcoxon": tests,
        "per_episode": ep_summaries,
    }
    c_m = out["modes_pooled"]["cold_single_frame"]
    s_m = out["modes_pooled"]["true_streaming_vos_only"]
    l_m = out["modes_pooled"]["true_streaming_vos_abs_lock"]
    print(
        f"  [8-Untouched Summary] PCK {c_m['pck020']:.1f}->{s_m['pck020']:.1f}->{l_m['pck020']:.1f}% "
        f"(p_strm={tests['stream_vs_cold_pck']['p_wilcoxon']:.4f}, p_lock={tests['lock_vs_cold_pck']['p_wilcoxon']:.4f}) | "
        f"Swp {c_m['swap']:.1f}->{s_m['swap']:.1f}->{l_m['swap']:.1f}% | "
        f"Fallbacks={total_vos_fallbacks}/{total_instances}",
        flush=True,
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parts",
        nargs="+",
        default=[
            "hrnet_baselines",
            "mps_latency",
            "morphnet_3seed_target_calib",
            "automask_multilab",
            "sturman_dlcfree_temporal",
            "calms21_expanded",
        ],
    )
    parser.add_argument(
        "--device",
        default="mps" if torch.backends.mps.is_available() else "cpu",
    )
    args = parser.parse_args()

    payload = _load_or_init_residual()
    dispatch = {
        "hrnet_baselines": run_hrnet_and_replay_baselines,
        "automask_multilab": run_automask_multilab,
        "morphnet_3seed_target_calib": run_morphnet_3seed_and_target_calib,
        "mps_latency": run_mps_latency_complete,
        "sturman_dlcfree_temporal": run_sturman_dlcfree_and_temporal,
        "calms21_expanded": run_calms21_expanded_untouched,
    }

    for part in args.parts:
        t0 = time.perf_counter()
        payload["parts"][part] = dispatch[part](args.device)
        payload.setdefault("timings_sec", {})[part] = round(time.perf_counter() - t0, 1)
        _save_residual(payload)
        print(
            f"Saved {part} to {OUT_JSON.name} ({payload['timings_sec'][part]}s)",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
