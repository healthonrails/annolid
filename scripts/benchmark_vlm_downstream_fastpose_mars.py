#!/usr/bin/env python3
"""Downstream Caltech MARS FastPose benchmark: Human GT vs Antigravity Neon XHigh labels.

Extends Kawakita (2026, arXiv:2612.13460v1) Fig. 3 from single-mouse Mirror-mouse to
two-mouse freely interacting Caltech MARS (DOI: 10.22002/D1.2011) with Annolid FastPose.

Protocol (zero data leakage):
1. Sample ``N`` training frames (default 20 frames = 40 interacting mice = 280 keypoints)
   strictly outside a +-15 frame guard band around all 200 held-out frames in
   ``mars_eval_400``, plus an independent validation set (``n_val=32``) strictly disjoint
   from both train and test.
2. Draft the exact same ``N`` training frames zero-shot with Antigravity Neon:
   - Pass 1 (``paper_full_frame``, ``gemini-4-neon-xhigh``): exact Kawakita (2026)
     full-frame zero-shot protocol.
   - Pass 2 (``annolid_self_crop_clahe``, ``gemini-4-neon-high``): **100% mask-free**
     coarse-to-fine local zoom cropped strictly around Pass-1 predicted keypoints
     (+45% padding, 2x cubic upscale, 55/45 luminance CLAHE), fused with Pass 1 via
     polarity-guarded confidence weighting and scored by Composite Uncertainty
     (verbalized confidence + multi-scale disagreement + thinking-token count).
3. Build four matched label sets on the exact same ``N`` training images:
   - ``human_gt``: Ground-truth human consensus labels (oracle upper bound).
   - ``vlm_paper_xhigh``: Unedited Kawakita (2026) Neon XHigh full-frame labels.
   - ``vlm_annolid_multiscale``: Unedited Annolid XHigh+High self-cropped multi-scale labels.
   - ``vlm_annolid_review20``: Same Annolid multi-scale labels with ONLY the top 20%
     highest-composite-uncertainty keypoints corrected (80% manual labor saved).
4. Train matched-seed Annolid FastPose v2.2 ResNet-18 models across 3 seeds
   (``42, 43, 44``) and evaluate every checkpoint on ALL 200 held-out frames / 400 mice
   (2,800 keypoints) in ``mars_eval_400``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import cv2
import numpy as np
import torch

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.pose.dataset import PoseAugmentConfig, PoseSample
from annolid.pose.predictor import FastPosePredictor
from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose
from annolid.utils.atomic_io import atomic_write_json

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.benchmark_fastpose_mars import (  # noqa: E402
    CANON_KPS,
    REGIMES,
    load_mars_eval_400,
    make_mars_schema,
    sample_leakfree_mars_pool,
)
from scripts.benchmark_vlm_keypoint_draft_mars import (  # noqa: E402
    MARS_KP_DEFS,
    _chirality_score,
    invoke_agy_once,
    parse_keypoints_json,
)


def _crop_from_predicted_kps(
    bgr: np.ndarray,
    preds: Mapping[str, Mapping[str, Any]],
    *,
    pad_ratio: float = 0.45,
    min_side: int = 160,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Create a 100% mask-free 2x full-bleed CLAHE crop around Pass-1 predicted keypoints."""
    h_img, w_img = bgr.shape[:2]
    xs = [float(v["x"]) for v in preds.values() if v.get("x") is not None]
    ys = [float(v["y"]) for v in preds.values() if v.get("y") is not None]
    if len(xs) < 2:
        cx0, cy0, cx1, cy1 = 0, 0, w_img, h_img
    else:
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        span = max(x1 - x0, y1 - y0, 80.0)
        pad = max(int(round(pad_ratio * span)), 36)
        cx0 = max(0, int(math.floor(x0 - pad)))
        cy0 = max(0, int(math.floor(y0 - pad)))
        cx1 = min(w_img, int(math.ceil(x1 + pad)))
        cy1 = min(h_img, int(math.ceil(y1 + pad)))
        if (cx1 - cx0) < min_side:
            ex = (min_side - (cx1 - cx0)) // 2 + 1
            cx0, cx1 = max(0, cx0 - ex), min(w_img, cx1 + ex)
        if (cy1 - cy0) < min_side:
            ex = (min_side - (cy1 - cy0)) // 2 + 1
            cy0, cy1 = max(0, cy0 - ex), min(h_img, cy1 + ex)
    crop = bgr[cy0:cy1, cx0:cx1].copy()
    ch, cw = crop.shape[:2]
    up = cv2.resize(crop, (cw * 2, ch * 2), interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l_ch)
    up_clahe = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    blended = cv2.addWeighted(up_clahe, 0.55, up, 0.45, 0)
    return blended, {
        "cx0": cx0,
        "cy0": cy0,
        "cx1": cx1,
        "cy1": cy1,
        "cw": cw,
        "ch": ch,
        "rotated_180": False,
    }


def _draft_training_pool(
    *,
    train_samples: Sequence[PoseSample],
    work_dir: Path,
    pass1_model: str = "gemini-4-neon-xhigh",
    pass2_model: str = "gemini-4-neon-high",
    workers: int = 8,
    timeout_p1: int = 1200,
    timeout_p2: int = 480,
) -> Dict[str, Any]:
    """Run resumable Pass-1 (XHigh full-frame) and Pass-2 (High self-cropped CLAHE) drafting."""
    img_dir = work_dir / "train_images"
    crop_dir = work_dir / "train_self_crops"
    p1_dir = work_dir / "cache_pass1_xhigh"
    p2_dir = work_dir / "cache_pass2_selfcrop"
    for d in (img_dir, crop_dir, p1_dir, p2_dir):
        d.mkdir(parents=True, exist_ok=True)

    defs_block = "\n".join(f"- {k}: {MARS_KP_DEFS[k]}" for k in CANON_KPS)

    # Save raw training images so agy can read_file them cleanly
    frame_paths: Dict[int, Path] = {}
    for s in train_samples:
        fidx = int(s.frame_index)
        p = img_dir / f"MARS_train_{fidx:05d}.jpg"
        if not p.is_file():
            bgr = cv2.cvtColor(s.image_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(p), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        frame_paths[fidx] = p.resolve()

    # Pass 1: Paper full-frame with gemini-4-neon-xhigh
    p1_jobs: List[Tuple[int, str, Path, Path]] = []
    p1_results: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for s in train_samples:
        fidx = int(s.frame_index)
        for mk in ("black", "white"):
            cpath = p1_dir / f"frame_{fidx:05d}_{mk}.json"
            if cpath.is_file():
                rec = json.loads(cpath.read_text(encoding="utf-8"))
                if rec.get("ok") and len(rec.get("predictions") or {}) >= 5:
                    p1_results[(fidx, mk)] = rec
                    continue
            p1_jobs.append((fidx, mk, frame_paths[fidx], cpath))

    print(
        f"[Pass 1 | {pass1_model} full-frame] cached={len(p1_results)}/{len(train_samples) * 2}, to_run={len(p1_jobs)}",
        flush=True,
    )

    def _run_p1(
        job: Tuple[int, str, Path, Path],
    ) -> Tuple[Tuple[int, str], Dict[str, Any]]:
        fidx, mk, img_p, cpath = job
        desc = (
            "the BLACK (dark-coated C57BL/6) mouse"
            if mk == "black"
            else "the WHITE (albino BALB/c) mouse"
        )
        prompt = (
            f"You MUST first call read_file on {img_p} to visually inspect the image. Do NOT call any other tools.\n"
            f"This is a Caltech MARS overhead frame (1024x570) showing two freely interacting mice. Annotate ONLY {desc}.\n"
            "Locate all 7 anatomical keypoints in 0-1000 normalized image coordinates "
            "(x=0 left edge, x=1000 right edge, y=0 top edge, y=1000 bottom edge) and estimate "
            "confidence in [0, 1] = P(error <= 10% of nose-to-tail-base length). Give your best estimate if occluded.\n"
            f"{defs_block}\n"
            'Reply ONLY with valid JSON: {"keypoints": {"nose": {"x": 500, "y": 500, "confidence": 0.9}, ...}}'
        )
        meta = {"cx0": 0, "cy0": 0, "cw": 1024, "ch": 570, "rotated_180": False}
        preds: Dict[str, Dict[str, Any]] = {}
        res: Dict[str, Any] = {}
        for _ in range(2):
            res = invoke_agy_once(
                prompt=prompt,
                model=pass1_model,
                add_dir=img_p.parent,
                timeout_s=timeout_p1,
            )
            preds = parse_keypoints_json(res.get("response", ""), meta=meta)
            if len(preds) >= 5:
                break
        rec = {
            "frame_index": fidx,
            "mouse_key": mk,
            "model": pass1_model,
            "ok": len(preds) >= 5,
            "elapsed_s": res.get("elapsed_s"),
            "usage": res.get("usage") or {},
            "meta": meta,
            "predictions": preds,
        }
        atomic_write_json(cpath, rec)
        th = (rec["usage"] or {}).get("thinking_tokens", 0)
        print(
            f"  P1 {pass1_model} f={fidx:05d} {mk:5s}: ok={rec['ok']} {rec['elapsed_s']}s think={th}",
            flush=True,
        )
        return (fidx, mk), rec

    if p1_jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for key, rec in ex.map(_run_p1, p1_jobs):
                p1_results[key] = rec

    # Pass 2: 100% mask-free self-cropped 2x CLAHE local zoom around Pass-1 keypoints
    p2_jobs: List[Tuple[int, str, Path, Dict[str, Any], Path]] = []
    p2_results: Dict[Tuple[int, str], Dict[str, Any]] = {}
    sample_by_idx = {int(s.frame_index): s for s in train_samples}

    for s in train_samples:
        fidx = int(s.frame_index)
        for mk in ("black", "white"):
            cpath = p2_dir / f"frame_{fidx:05d}_{mk}.json"
            if cpath.is_file():
                rec = json.loads(cpath.read_text(encoding="utf-8"))
                if rec.get("ok") and len(rec.get("predictions") or {}) >= 5:
                    p2_results[(fidx, mk)] = rec
                    continue
            p1_preds = (p1_results.get((fidx, mk)) or {}).get("predictions") or {}
            bgr = cv2.cvtColor(sample_by_idx[fidx].image_rgb, cv2.COLOR_RGB2BGR)
            crop_img, meta = _crop_from_predicted_kps(bgr, p1_preds)
            crop_p = (crop_dir / f"crop_{fidx:05d}_{mk}.png").resolve()
            cv2.imwrite(str(crop_p), crop_img)
            p2_jobs.append((fidx, mk, crop_p, meta, cpath))

    print(
        f"[Pass 2 | {pass2_model} mask-free self-crop CLAHE] cached={len(p2_results)}/{len(train_samples) * 2}, to_run={len(p2_jobs)}",
        flush=True,
    )

    def _run_p2(
        job: Tuple[int, str, Path, Dict[str, Any], Path],
    ) -> Tuple[Tuple[int, str], Dict[str, Any]]:
        fidx, mk, crop_p, meta, cpath = job
        desc = (
            "the BLACK (dark-coated C57BL/6) mouse"
            if mk == "black"
            else "the WHITE (albino BALB/c) mouse"
        )
        prompt = (
            f"You MUST first call read_file on {crop_p} to visually inspect the image. Do NOT call any other tools.\n"
            f"This is a 2x zoomed, contrast-enhanced full-bleed overhead crop centered on {desc}. "
            "Ignore any partial neighbouring mouse near the borders.\n"
            "First determine the mouse's heading from tail_base toward nose, and verify dorsal anatomical chirality "
            "(facing nose, left_ear/left_hip on anatomical LEFT, right_ear/right_hip on RIGHT).\n"
            "Report all 7 keypoints in standard 0-1000 normalized coordinates across THIS cropped image "
            "(x=0 left edge, x=1000 right edge, y=0 top edge, y=1000 bottom edge) and calibrated "
            "confidence in [0, 1] = P(error <= 10% body length). Give your best estimate if occluded.\n"
            f"{defs_block}\n"
            'Reply ONLY with valid JSON: {"keypoints": {"nose": {"x": 500, "y": 500, "confidence": 0.9}, ...}}'
        )
        preds: Dict[str, Dict[str, Any]] = {}
        res: Dict[str, Any] = {}
        for _ in range(2):
            res = invoke_agy_once(
                prompt=prompt,
                model=pass2_model,
                add_dir=crop_p.parent,
                timeout_s=timeout_p2,
            )
            preds = parse_keypoints_json(res.get("response", ""), meta=meta)
            if len(preds) >= 5:
                break
        rec = {
            "frame_index": fidx,
            "mouse_key": mk,
            "model": pass2_model,
            "ok": len(preds) >= 5,
            "elapsed_s": res.get("elapsed_s"),
            "usage": res.get("usage") or {},
            "meta": meta,
            "predictions": preds,
        }
        atomic_write_json(cpath, rec)
        th = (rec["usage"] or {}).get("thinking_tokens", 0)
        print(
            f"  P2 {pass2_model} f={fidx:05d} {mk:5s}: ok={rec['ok']} {rec['elapsed_s']}s think={th}",
            flush=True,
        )
        return (fidx, mk), rec

    if p2_jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for key, rec in ex.map(_run_p2, p2_jobs):
                p2_results[key] = rec

    return {"pass1": p1_results, "pass2": p2_results}


def _build_label_variants(
    *,
    train_samples: Sequence[PoseSample],
    drafts: Mapping[str, Any],
) -> Tuple[Dict[str, List[PoseSample]], Dict[str, Any]]:
    """Build 4 matched PoseSample training sets + audit training-label quality."""
    p1 = drafts["pass1"]
    p2 = drafts["pass2"]

    paper_samples: List[PoseSample] = []
    ms_samples: List[PoseSample] = []
    rev20_samples: List[PoseSample] = []

    # Collect per-keypoint composite uncertainty entries for 20% review simulation
    kp_entries: List[Dict[str, Any]] = []
    p1_errs_L: List[float] = []
    ms_errs_L: List[float] = []
    p1_errs_px: List[float] = []
    ms_errs_px: List[float] = []

    for s_idx, s in enumerate(train_samples):
        fidx = int(s.frame_index)
        arr_p1 = np.zeros_like(s.keypoints_xyv)
        arr_ms = np.zeros_like(s.keypoints_xyv)

        for mi, mk in enumerate(("black", "white")):
            gt_xy = s.keypoints_xyv[mi, :, :2]
            body_len = max(10.0, float(np.linalg.norm(gt_xy[0] - gt_xy[6])))
            r1 = p1.get((fidx, mk)) or {}
            r2 = p2.get((fidx, mk)) or {}
            d1 = r1.get("predictions") or {}
            d2 = r2.get("predictions") or {}
            t1 = float((r1.get("usage") or {}).get("thinking_tokens") or 0)
            t2 = float((r2.get("usage") or {}).get("thinking_tokens") or 0)
            meta2 = r2.get("meta") or {"cw": 200, "ch": 200}
            diag2 = math.hypot(float(meta2["cw"]), float(meta2["ch"])) or 200.0

            # Polarity agreement check between global (Pass 1) and local self-crop (Pass 2)
            pol_flip = False
            if all(k in d1 and k in d2 for k in ("nose", "tail_base")):
                v1 = np.array(
                    [
                        d1["nose"]["x"] - d1["tail_base"]["x"],
                        d1["nose"]["y"] - d1["tail_base"]["y"],
                    ]
                )
                v2 = np.array(
                    [
                        d2["nose"]["x"] - d2["tail_base"]["x"],
                        d2["nose"]["y"] - d2["tail_base"]["y"],
                    ]
                )
                if float(np.linalg.norm(v1)) > 5 and float(np.linalg.norm(v2)) > 5:
                    if (
                        float(
                            np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                        )
                        < -0.3
                    ):
                        pol_flip = True
            ear1, hip1 = _chirality_score(d1)
            ear2, hip2 = _chirality_score(d2)

            for ki, kp in enumerate(CANON_KPS):
                a = d1.get(kp)
                b = d2.get(kp)
                if a is not None:
                    arr_p1[mi, ki, 0] = float(a["x"])
                    arr_p1[mi, ki, 1] = float(a["y"])
                    arr_p1[mi, ki, 2] = float(KeypointVisibility.VISIBLE)
                    d_gt1 = math.hypot(
                        float(a["x"]) - float(gt_xy[ki, 0]),
                        float(a["y"]) - float(gt_xy[ki, 1]),
                    )
                    p1_errs_px.append(d_gt1)
                    p1_errs_L.append(d_gt1 / body_len)
                else:
                    p1_errs_L.append(1.0)

                dis = (
                    math.hypot(
                        float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"])
                    )
                    / diag2
                    if (a and b)
                    else 1.0
                )
                use_a, use_b = a is not None, b is not None
                if pol_flip and a is not None:
                    # Prefer global XHigh polarity when local self-crop flips, flag high uncertainty
                    use_b = False
                if (
                    kp in ("left_ear", "right_ear")
                    and ear1 is not None
                    and ear2 is not None
                ):
                    if ear1 and not ear2:
                        use_b = False
                    elif ear2 and not ear1:
                        use_a = False
                if (
                    kp in ("left_hip", "right_hip")
                    and hip1 is not None
                    and hip2 is not None
                ):
                    if hip1 and not hip2:
                        use_b = False
                    elif hip2 and not hip1:
                        use_a = False

                if use_a and use_b and a is not None and b is not None:
                    wa = 0.45 * max(0.15, float(a.get("confidence") or 0.5))
                    wb = 0.55 * max(0.15, float(b.get("confidence") or 0.5))
                    fx = (wa * float(a["x"]) + wb * float(b["x"])) / (wa + wb)
                    fy = (wa * float(a["y"]) + wb * float(b["y"])) / (wa + wb)
                    fc = 0.5 * (
                        float(a.get("confidence") or 0.5)
                        + float(b.get("confidence") or 0.5)
                    )
                elif use_b and b is not None:
                    fx, fy = float(b["x"]), float(b["y"])
                    fc = float(b.get("confidence") or 0.5)
                elif use_a and a is not None:
                    fx, fy = float(a["x"]), float(a["y"])
                    fc = (
                        min(0.45, float(a.get("confidence") or 0.5))
                        if pol_flip
                        else float(a.get("confidence") or 0.5)
                    )
                else:
                    fx, fy, fc = 0.0, 0.0, 0.0

                if use_a or use_b:
                    arr_ms[mi, ki, 0] = fx
                    arr_ms[mi, ki, 1] = fy
                    arr_ms[mi, ki, 2] = float(KeypointVisibility.VISIBLE)
                    d_gtm = math.hypot(
                        fx - float(gt_xy[ki, 0]), fy - float(gt_xy[ki, 1])
                    )
                    ms_errs_px.append(d_gtm)
                    ms_errs_L.append(d_gtm / body_len)
                else:
                    ms_errs_L.append(1.0)

                kp_entries.append(
                    {
                        "s_idx": s_idx,
                        "mi": mi,
                        "ki": ki,
                        "u_conf": 1.0 - fc,
                        "u_dis": dis,
                        "u_think": 0.5 * (t1 + t2),
                    }
                )

        paper_samples.append(
            PoseSample(
                image_path=s.image_path,
                frame_index=s.frame_index,
                keypoints_xyv=arr_p1,
                is_negative=False,
                source_group=s.source_group,
                image_rgb=s.image_rgb,
                instance_names=s.instance_names,
            )
        )
        ms_samples.append(
            PoseSample(
                image_path=s.image_path,
                frame_index=s.frame_index,
                keypoints_xyv=arr_ms,
                is_negative=False,
                source_group=s.source_group,
                image_rgb=s.image_rgb,
                instance_names=s.instance_names,
            )
        )
        rev20_samples.append(
            PoseSample(
                image_path=s.image_path,
                frame_index=s.frame_index,
                keypoints_xyv=arr_ms.copy(),
                is_negative=False,
                source_group=s.source_group,
                image_rgb=s.image_rgb,
                instance_names=s.instance_names,
            )
        )

    # Apply 20% composite-uncertainty human review (correct ONLY top 20% highest-uncertainty keypoints)
    def _r01(vals: Sequence[float]) -> np.ndarray:
        a = np.asarray(vals, dtype=np.float64)
        return np.argsort(np.argsort(a)).astype(np.float64) / max(1, len(a))

    comp = (
        0.40 * _r01([e["u_conf"] for e in kp_entries])
        + 0.30 * _r01([e["u_dis"] for e in kp_entries])
        + 0.30 * _r01([e["u_think"] for e in kp_entries])
    )
    k20 = max(1, int(round(0.20 * len(kp_entries))))
    top20 = np.argsort(-comp)[:k20]
    for idx in top20:
        e = kp_entries[int(idx)]
        rev20_samples[e["s_idx"]].keypoints_xyv[e["mi"], e["ki"]] = train_samples[
            e["s_idx"]
        ].keypoints_xyv[e["mi"], e["ki"]]

    # Measure training-label PCK@10% for rev20
    rev_errs_L: List[float] = []
    for s_gt, s_rev in zip(train_samples, rev20_samples):
        for mi in range(2):
            gt_xy = s_gt.keypoints_xyv[mi, :, :2]
            body_len = max(10.0, float(np.linalg.norm(gt_xy[0] - gt_xy[6])))
            for ki in range(len(CANON_KPS)):
                if s_rev.keypoints_xyv[mi, ki, 2] > 0:
                    d = math.hypot(
                        float(s_rev.keypoints_xyv[mi, ki, 0]) - float(gt_xy[ki, 0]),
                        float(s_rev.keypoints_xyv[mi, ki, 1]) - float(gt_xy[ki, 1]),
                    )
                    rev_errs_L.append(d / body_len)
                else:
                    rev_errs_L.append(1.0)

    train_label_audit = {
        "n_train_frames": len(train_samples),
        "n_train_keypoints": len(kp_entries),
        "vlm_paper_xhigh_label_pck10": round(
            100.0 * sum(e <= 0.10 for e in p1_errs_L) / len(p1_errs_L), 2
        ),
        "vlm_paper_xhigh_label_med_px": round(float(np.median(p1_errs_px)), 2)
        if p1_errs_px
        else None,
        "vlm_annolid_multiscale_label_pck10": round(
            100.0 * sum(e <= 0.10 for e in ms_errs_L) / len(ms_errs_L), 2
        ),
        "vlm_annolid_multiscale_label_med_px": round(float(np.median(ms_errs_px)), 2)
        if ms_errs_px
        else None,
        "vlm_annolid_review20_label_pck10": round(
            100.0 * sum(e <= 0.10 for e in rev_errs_L) / len(rev_errs_L), 2
        ),
        "reviewed_keypoints_count": int(k20),
    }

    return {
        "human_gt": list(train_samples),
        "vlm_paper_xhigh": paper_samples,
        "vlm_annolid_multiscale": ms_samples,
        "vlm_annolid_review20": rev20_samples,
    }, train_label_audit


def _eval_predictor_on_mars400(
    predictor: FastPosePredictor,
    eval_samples: Sequence[PoseSample],
    eval_rgbs: Sequence[np.ndarray],
) -> Dict[str, Any]:
    """Evaluate a trained FastPose predictor on all 200 frames / 400 mice in mars_eval_400."""
    from annolid.utils.assignment import solve_linear_assignment

    pred_frames = predictor.predict_batch_rgb(list(eval_rgbs))
    errs_px: List[float] = []
    errs_L: List[float] = []
    pck10_hits = 0
    pck20_hits = 0
    total_gt_kps = 0
    by_regime: Dict[str, List[int]] = {r: [] for r in REGIMES}
    by_strain: Dict[str, List[int]] = {"black": [], "white": []}
    matched_insts = 0

    for sample, pred_list in zip(eval_samples, pred_frames):
        reg = str(sample.source_group)
        gt_arr = sample.keypoints_xyv  # (2, 7, 3)
        n_gt = gt_arr.shape[0]
        total_gt_kps += n_gt * len(CANON_KPS)

        if not pred_list:
            for gi in range(n_gt):
                mk = sample.instance_names[gi]
                by_regime[reg].extend([0] * len(CANON_KPS))
                by_strain[mk].extend([0] * len(CANON_KPS))
            continue

        # Build (n_gt, n_pred) mean-keypoint cost matrix
        cost = np.full((n_gt, len(pred_list)), 1e6, dtype=np.float64)
        for gi in range(n_gt):
            for pi, pinst in enumerate(pred_list):
                ds = []
                for ki, kname in enumerate(CANON_KPS):
                    pt = pinst.keypoints.get(kname)
                    if pt is not None:
                        ds.append(
                            math.hypot(
                                float(pt.x) - float(gt_arr[gi, ki, 0]),
                                float(pt.y) - float(gt_arr[gi, ki, 1]),
                            )
                        )
                if ds:
                    cost[gi, pi] = float(np.mean(ds))
        pairs = solve_linear_assignment(cost.tolist())
        matched = {int(r): int(c) for r, c in pairs if cost[r, c] < 250.0}

        for gi in range(n_gt):
            mk = sample.instance_names[gi]
            body_len = max(
                10.0, float(np.linalg.norm(gt_arr[gi, 0, :2] - gt_arr[gi, 6, :2]))
            )
            if gi not in matched:
                by_regime[reg].extend([0] * len(CANON_KPS))
                by_strain[mk].extend([0] * len(CANON_KPS))
                continue
            matched_insts += 1
            pinst = pred_list[matched[gi]]
            for ki, kname in enumerate(CANON_KPS):
                pt = pinst.keypoints.get(kname)
                if pt is None:
                    by_regime[reg].append(0)
                    by_strain[mk].append(0)
                    continue
                d = math.hypot(
                    float(pt.x) - float(gt_arr[gi, ki, 0]),
                    float(pt.y) - float(gt_arr[gi, ki, 1]),
                )
                el = d / body_len
                errs_px.append(d)
                errs_L.append(el)
                h10 = int(el <= 0.10)
                h20 = int(el <= 0.20)
                pck10_hits += h10
                pck20_hits += h20
                by_regime[reg].append(h10)
                by_strain[mk].append(h10)

    return {
        "n_eval_instances": len(eval_samples) * 2,
        "matched_instances": matched_insts,
        "instance_recall_pct": round(
            100.0 * matched_insts / (len(eval_samples) * 2), 2
        ),
        "pck10": round(100.0 * pck10_hits / max(1, total_gt_kps), 2),
        "pck20": round(100.0 * pck20_hits / max(1, total_gt_kps), 2),
        "pck_16px": round(
            100.0 * sum(e <= 16.0 for e in errs_px) / max(1, total_gt_kps), 2
        ),
        "median_px": round(float(np.median(errs_px)), 2) if errs_px else None,
        "mean_px": round(float(np.mean(errs_px)), 2) if errs_px else None,
        "median_L": round(float(np.median(errs_L)), 3) if errs_L else None,
        "by_regime_pck10": {
            r: round(100.0 * sum(v) / max(1, len(v)), 2) for r, v in by_regime.items()
        },
        "by_strain_pck10": {
            s: round(100.0 * sum(v) / max(1, len(v)), 2) for s, v in by_strain.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Downstream FastPose MARS training: Human GT vs Antigravity Neon XHigh labels."
    )
    parser.add_argument(
        "--mars-root", type=Path, default=Path("output/caltech_mars_top")
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("output/vlm_keypoint_draft_bench/downstream_n20"),
    )
    parser.add_argument("--n-train", type=int, default=20)
    parser.add_argument("--n-val", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=8.0e-4)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.5)
    parser.add_argument(
        "--init-weights",
        type=Path,
        default=None,
        help="Optional pretrained SuperMouse checkpoint (e.g. output/fastpose_superanimal_bench/supermouse_v23_r18/best.pt).",
    )
    parser.add_argument("--tag", type=str, default="imagenet")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--overwrite-models", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(int(args.threads))
    args.work_dir.mkdir(parents=True, exist_ok=True)
    schema = make_mars_schema()

    eval_samples, _gt_eval, _frame_meta = load_mars_eval_400(args.mars_root)
    eval_indices = {int(s.frame_index) for s in eval_samples}
    eval_rgbs = [
        cv2.cvtColor(cv2.imread(str(s.image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        for s in eval_samples
    ]

    pool = sample_leakfree_mars_pool(
        args.mars_root,
        n_total=int(args.n_train) + int(args.n_val),
        eval_indices=eval_indices,
        guard_band=15,
        seed=123,
    )
    val_samples = pool[: int(args.n_val)]
    train_samples = pool[int(args.n_val) : int(args.n_val) + int(args.n_train)]
    print(
        f"Sampled {len(train_samples)} leak-free train frames ({len(train_samples) * 2} mice) "
        f"+ {len(val_samples)} val frames; test={len(eval_samples)} frames (400 mice).",
        flush=True,
    )

    drafts = _draft_training_pool(
        train_samples=train_samples,
        work_dir=args.work_dir,
        workers=args.workers,
    )
    variants, label_audit = _build_label_variants(
        train_samples=train_samples, drafts=drafts
    )
    print(
        "\n=== TRAINING LABEL AUDIT (N={} frames / {} keypoints) ===".format(
            len(train_samples), len(train_samples) * 14
        )
    )
    print(json.dumps(label_audit, indent=2), flush=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    init_ckpt = (
        str(args.init_weights.resolve())
        if args.init_weights is not None and args.init_weights.is_file()
        else None
    )
    print(
        f"\nTraining matched FastPose v2.2 ResNet-18 models [tag={args.tag}] on device={device} "
        f"(epochs={args.epochs}, bs={args.batch_size}, lr={args.lr}, init={init_ckpt is not None}, seeds={args.seeds})...",
        flush=True,
    )

    results: Dict[str, Any] = {
        "tag": str(args.tag),
        "init_weights": str(args.init_weights) if args.init_weights else None,
        "n_train_frames": len(train_samples),
        "n_val_frames": len(val_samples),
        "n_eval_frames": len(eval_samples),
        "n_eval_instances": len(eval_samples) * 2,
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "seeds": list(args.seeds),
        "device": device,
        "train_label_audit": label_audit,
        "per_variant": {},
    }

    if init_ckpt is not None:
        zs_pred = FastPosePredictor(
            init_ckpt,
            device=device,
            center_threshold=0.25,
            kp_threshold=0.1,
            max_instances=2,
            use_kp_snap=True,
            exclusive_assignment=True,
            pose_nms_oks=0.65,
        )
        ev_zs = _eval_predictor_on_mars400(zs_pred, eval_samples, eval_rgbs)
        results["zero_shot_init_eval"] = ev_zs
        print(
            f"  [zero_shot_init (N=0)  ] PCK@10%={ev_zs['pck10']:5.2f}% PCK@20%={ev_zs['pck20']:5.2f}% "
            f"PCK@16px={ev_zs['pck_16px']:5.2f}% med={ev_zs['median_px']:5.2f}px mean={ev_zs['mean_px']:5.2f}px "
            f"rec={ev_zs['instance_recall_pct']:5.1f}%",
            flush=True,
        )

    for vname in (
        "human_gt",
        "vlm_paper_xhigh",
        "vlm_annolid_multiscale",
        "vlm_annolid_review20",
    ):
        seed_runs: List[Dict[str, Any]] = []
        for sd in args.seeds:
            run_dir = args.work_dir / f"models_{args.tag}" / f"{vname}_s{sd}"
            ckpt = run_dir / "best.pt"
            t0 = time.monotonic()
            if args.overwrite_models or not ckpt.is_file():
                cfg = FastPoseTrainConfig(
                    variant="small",
                    backbone="resnet18",
                    pretrained=(init_ckpt is None),
                    mode="multi",
                    input_size=(192, 320),
                    kp_stride=2,
                    epochs=int(args.epochs),
                    batch_size=int(args.batch_size),
                    lr=float(args.lr),
                    backbone_lr_mult=float(args.backbone_lr_mult),
                    warmup_epochs=2,
                    device=device,
                    seed=int(sd),
                    augment=PoseAugmentConfig(gamma_jitter=0.25),
                    auto_orient_augment=False,
                    init_weights=init_ckpt,
                    init_mode="finetune" if init_ckpt is not None else "auto",
                    export_onnx=False,
                    sigma_center=1.6,
                    adaptive_target_sigma=True,
                    kp_offset_radius=1,
                    center_offset_beta=0.012,
                    val_interval=max(1, int(args.epochs) // 6),
                )
                train_fastpose(
                    None,
                    run_dir,
                    config=cfg,
                    pose_schema=schema,
                    train_samples=variants[vname],
                    val_samples=val_samples,
                )
            pred = FastPosePredictor(
                ckpt,
                device=device,
                center_threshold=0.25,
                kp_threshold=0.1,
                max_instances=2,
                use_kp_snap=True,
                exclusive_assignment=True,
                pose_nms_oks=0.65,
            )
            ev = _eval_predictor_on_mars400(pred, eval_samples, eval_rgbs)
            ev["seed"] = int(sd)
            ev["wall_s"] = round(time.monotonic() - t0, 1)
            seed_runs.append(ev)
            print(
                f"  [{vname:22s} s={sd}] PCK@10%={ev['pck10']:5.2f}% PCK@20%={ev['pck20']:5.2f}% "
                f"PCK@16px={ev['pck_16px']:5.2f}% med={ev['median_px']:5.2f}px mean={ev['mean_px']:5.2f}px "
                f"rec={ev['instance_recall_pct']:5.1f}% ({ev['wall_s']}s)",
                flush=True,
            )

        results["per_variant"][vname] = {
            "seeds": seed_runs,
            "mean_pck10": round(float(np.mean([r["pck10"] for r in seed_runs])), 2),
            "std_pck10": round(float(np.std([r["pck10"] for r in seed_runs])), 2),
            "mean_pck20": round(float(np.mean([r["pck20"] for r in seed_runs])), 2),
            "mean_pck_16px": round(
                float(np.mean([r["pck_16px"] for r in seed_runs])), 2
            ),
            "mean_median_px": round(
                float(np.mean([r["median_px"] for r in seed_runs])), 2
            ),
            "mean_mean_px": round(float(np.mean([r["mean_px"] for r in seed_runs])), 2),
            "mean_recall_pct": round(
                float(np.mean([r["instance_recall_pct"] for r in seed_runs])), 2
            ),
        }

    out_json = args.work_dir / f"downstream_fastpose_{args.tag}_results.json"
    atomic_write_json(out_json, results)
    print(f"\nSaved downstream results to {out_json}", flush=True)
    print(
        json.dumps(
            {
                k: {kk: vv for kk, vv in v.items() if kk != "seeds"}
                for k, v in results["per_variant"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
