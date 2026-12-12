#!/usr/bin/env python3
"""Deterministic remediation audit for Caltech MARS VLM zero-shot, uncertainty, and FastPose.

Addresses all statistical, accounting, reproducibility, and zero-leakage concerns raised during
peer review of *Beyond Point-Clicking*:
1. Reproduces every MARS 24-mouse single-view and mask-guarded multi-view condition
   (including consistent 1-view, 2-view, 3-view, and 4-view ensembles) straight from cached JSONs
   under ``output/vlm_keypoint_draft_bench/cache/`` — zero hardcoded metrics.
2. Computes exact per-mouse TOTAL API calls, TOTAL summed thinking/input/output tokens, TOTAL
   wall-clock seconds, and explicit reference-rate USD cost.
3. Computes exact 2^12 frame-level sign-flip randomization p-values, paired frame-cluster
   bootstrap CIs (Phipson-Smyth (c+1)/(B+1)), Holm-Bonferroni adjusted p-values across planned
   comparisons against BOTH ``xhigh_full`` and the strongest 1-call baseline ``high_full``, plus
   leave-one-mouse-out sensitivity removing the high-leverage outlier ``MARS_top_08295_black``.
4. Runs a comprehensive, non-pseudoreplicated epistemic uncertainty audit across ALL evaluated
   conditions: keypoint-level (N=168), mouse-level (N=24, zero 7x pseudoreplication), within-regime
   stratified AUROC, 5-bin ECE, exact uniform-tie 20%-review gain, paired frame-clustered
   bootstrap delta-AUROC(think - conf) CIs/p-values, and Claude ``output_tokens`` proxy.
5. Evaluates BOTH ``best.pt`` (human-val-selected, 336 val clicks) and ``last.pt`` (true 0-click
   fixed 45-epoch EMA schedule — verified independent of ``val_samples`` in ``trainer.py``) for
   all 12 downstream FastPose-SuperMouse-v2.3 checkpoints on all 400 held-out MARS mice with
   sample SD (``ddof=1``) and 200-frame paired cluster bootstrap deltas.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from annolid.pose.predictor import FastPosePredictor  # noqa: E402
from annolid.services.vlm_benchmark_kit import (  # noqa: E402
    _auroc_mann_whitney,
    _spearman_rho,
    audit_uncertainty_signals,
    combine_uncertainty_ranks,
    holm_bonferroni_adjust,
    paired_cluster_bootstrap_delta,
)
from annolid.utils.atomic_io import atomic_write_json  # noqa: E402
from scripts.benchmark_fastpose_mars import load_mars_eval_400  # noqa: E402
from scripts.benchmark_vlm_downstream_fastpose_mars import (  # noqa: E402
    _eval_predictor_on_mars400,
)
from scripts.benchmark_vlm_keypoint_draft_mars import (  # noqa: E402
    CANON_KPS,
    MARS_KP_DEFS,
    REGIMES,
    _chirality_score,
    cache_path_for,
    evaluate_condition_records,
    evaluate_cross_model_consensus,
    invoke_agy_once,
    load_stratified_mars_subset,
    prepare_crop_image,
)

# Reference API pricing rates (USD per 1M tokens) documented explicitly in the manuscript.
# Antigravity CLI (`agy`) is subscription-billed; we map measured token counts to standard
# Gemini Pro-tier ($1.25/1M uncached in, $0.3125/1M cached in, $10.00/1M out+thinking)
# and Claude Opus-tier ($15.00/1M in, $1.50/1M cached in, $75.00/1M out) reference rates.
GEMINI_USD_PER_M = {"in": 1.25, "cache_in": 0.3125, "out": 10.00}
CLAUDE_USD_PER_M = {"in": 15.00, "cache_in": 1.50, "out": 75.00}


def _estimate_call_usd(usage: Mapping[str, Any], *, is_claude: bool = False) -> float:
    rates = CLAUDE_USD_PER_M if is_claude else GEMINI_USD_PER_M
    in_tok = float(usage.get("input_tokens") or 0.0)
    cache_tok = float(usage.get("cache_read_tokens") or 0.0)
    out_tok = float(usage.get("output_tokens") or 0.0)
    think_tok = float(usage.get("thinking_tokens") or 0.0)
    # In agy telemetry, output_tokens already includes thinking_tokens for Gemini (out ~= think + ~300)
    billable_out = max(out_tok, think_tok)
    return (
        in_tok * rates["in"]
        + cache_tok * rates["cache_in"]
        + billable_out * rates["out"]
    ) / 1_000_000.0


def _parse_native_pixel_json(
    raw_text: str, *, meta: Mapping[str, Any], upscale: float = 2.0
) -> Dict[str, Dict[str, Any]]:
    """Parse native pixel coordinates on the upscaled crop and map back to full-frame pixels."""
    from annolid.services.vlm_benchmark_kit import extract_json_object

    obj = extract_json_object(raw_text)
    if not isinstance(obj, dict):
        return {}
    kps = obj.get("keypoints") if isinstance(obj.get("keypoints"), dict) else obj
    if not isinstance(kps, dict):
        return {}

    cx0 = float(meta["cx0"])
    cy0 = float(meta["cy0"])
    cw = float(meta["cw"])
    ch = float(meta["ch"])
    uw = cw * upscale
    uh = ch * upscale

    out: Dict[str, Dict[str, Any]] = {}
    for k in CANON_KPS:
        item = kps.get(k)
        if not isinstance(item, dict):
            continue
        x_raw = item.get("x")
        y_raw = item.get("y")
        if x_raw is None or y_raw is None:
            continue
        try:
            xv = float(x_raw)
            yv = float(y_raw)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(xv) and math.isfinite(yv)):
            continue
        # Clamp within upscaled crop bounds and map back to original 1024x570 pixels
        xv = max(0.0, min(uw, xv))
        yv = max(0.0, min(uh, yv))
        conf_raw = item.get("confidence")
        conf: Optional[float] = None
        if conf_raw is not None:
            try:
                conf = max(0.0, min(1.0, float(conf_raw)))
            except (TypeError, ValueError):
                conf = None
        out[k] = {
            "x": round(cx0 + xv / upscale, 2),
            "y": round(cy0 + yv / upscale, 2),
            "confidence": round(conf, 4) if conf is not None else None,
        }
    return out


def run_claude_native_pixels(
    *,
    mars_eval_dir: Path,
    work_dir: Path,
    instances: Sequence[Dict[str, Any]],
    workers: int = 8,
    timeout_s: int = 240,
) -> Dict[str, Dict[str, Any]]:
    """Run fair native-pixel Claude Opus 5.5 evaluation on the exact same 24 CLAHE crops."""
    cache_root = work_dir / "cache"
    crop_dir = work_dir / "crops"
    model = "claude-opus-5-5-high"
    condition = "annolid_clahe_contour_crop_pixels"
    defs_block = "\n".join(f"- {k}: {MARS_KP_DEFS[k]}" for k in CANON_KPS)

    results: Dict[str, Dict[str, Any]] = {}
    todo: List[Tuple[Dict[str, Any], Path]] = []
    for inst in instances:
        iid = str(inst["instance_id"])
        cpath = cache_path_for(
            cache_root, model=model, condition=condition, instance_id=iid
        )
        if cpath.is_file():
            rec = json.loads(cpath.read_text(encoding="utf-8"))
            if rec.get("ok") and len(rec.get("predictions") or {}) >= 5:
                results[iid] = rec
                continue
        todo.append((inst, cpath))

    print(
        f"[{model} | {condition}] cached={len(results)}/{len(instances)}, to_run={len(todo)}",
        flush=True,
    )

    def _worker(pair: Tuple[Dict[str, Any], Path]) -> Dict[str, Any]:
        inst, cpath = pair
        fn = str(inst["filename"])
        mk = str(inst["mouse_key"])
        iid = str(inst["instance_id"])
        img_p, meta = prepare_crop_image(
            mars_eval_dir=mars_eval_dir,
            crop_dir=crop_dir,
            filename=fn,
            mouse_key=mk,
            variant="clahe_contour",
        )
        crop_img = cv2.imread(str(img_p))
        uh, uw = crop_img.shape[:2]
        desc = (
            "the BLACK (dark-coated C57BL/6) mouse"
            if mk == "black"
            else "the WHITE (albino BALB/c) mouse"
        )
        prompt = (
            f"You MUST first call read_file on {img_p.resolve()} to visually inspect the image. "
            "Do NOT call any other tools.\n"
            f"This is a 2x zoomed, contrast-enhanced overhead crop ({uw}x{uh} pixels) of {desc}, "
            "outlined by a thin 1 px cyan target contour. Ignore any partial neighboring mouse outside the contour.\n"
            "First determine the mouse's heading from tail_base toward nose, and verify dorsal anatomical chirality "
            "(facing nose, left_ear/left_hip are on the mouse's anatomical LEFT, right_ear/right_hip on RIGHT).\n"
            f"Report all 7 anatomical keypoints in NATIVE PIXEL coordinates of THIS image "
            f"(x in [0, {uw}], y in [0, {uh}], origin top-left) and calibrated confidence in [0, 1] = "
            "P(error <= 10% nose-to-tail-base length). Give your best estimate even if occluded.\n"
            f"{defs_block}\n"
            'Reply ONLY with valid JSON: {"keypoints": {"nose": {"x": 120, "y": 140, "confidence": 0.9}, ...}}'
        )
        preds: Dict[str, Dict[str, Any]] = {}
        res: Dict[str, Any] = {}
        for _ in range(2):
            res = invoke_agy_once(
                prompt=prompt,
                model=model,
                add_dir=img_p.resolve().parent,
                timeout_s=timeout_s,
            )
            preds = _parse_native_pixel_json(
                res.get("response", ""), meta=meta, upscale=2.0
            )
            if len(preds) >= 5:
                break
        rec = {
            "instance_id": iid,
            "filename": fn,
            "frame_index": int(inst["frame_index"]),
            "mouse_key": mk,
            "regime": str(inst["regime"]),
            "model": model,
            "condition": condition,
            "meta": {**meta, "coord_scale": "pixels", "crop_w_px": uw, "crop_h_px": uh},
            "ok": len(preds) >= 5,
            "status": res.get("status"),
            "error": res.get("error"),
            "elapsed_s": res.get("elapsed_s"),
            "usage": res.get("usage") or {},
            "predictions": preds,
        }
        cpath.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(cpath, rec)
        gt = inst["gt_keypoints"]
        body_len = float(inst["body_len_px"])
        hits = sum(
            int(
                math.hypot(preds[k]["x"] - gt[k][0], preds[k]["y"] - gt[k][1])
                / body_len
                <= 0.10
            )
            for k in CANON_KPS
            if k in preds
        )
        print(
            f"  {model} pixels | {iid:22s} {res.get('elapsed_s')}s pck10={100.0 * hits / 7.0:5.1f}%",
            flush=True,
        )
        return rec

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for rec in ex.map(_worker, todo):
                results[str(rec["instance_id"])] = rec
    return results


def _mask_cov(preds: Mapping[str, Any], mask: np.ndarray) -> float:
    h, w = mask.shape[:2]
    hits = 0
    for k in CANON_KPS:
        if k not in preds:
            continue
        px = int(round(float(preds[k]["x"])))
        py = int(round(float(preds[k]["y"])))
        if mask[max(0, py - 8) : min(h, py + 9), max(0, px - 8) : min(w, px + 9)].any():
            hits += 1
    return hits / 7.0


def _heading_vec(preds: Mapping[str, Any]) -> Optional[np.ndarray]:
    if "nose" not in preds or "tail_base" not in preds:
        return None
    v = np.array(
        [
            float(preds["nose"]["x"]) - float(preds["tail_base"]["x"]),
            float(preds["nose"]["y"]) - float(preds["tail_base"]["y"]),
        ],
        dtype=np.float64,
    )
    n = float(np.linalg.norm(v))
    return v / n if n > 5.0 else None


def fuse_mask_guarded(
    *,
    mars_dir: Path,
    instances: Sequence[Dict[str, Any]],
    view_dicts: Sequence[Mapping[str, Dict[str, Any]]],
    weights: Sequence[float],
    view_is_claude: Sequence[bool],
) -> List[Dict[str, Any]]:
    """Deterministic mask-guarded multi-view fusion tracking EXACT summed token/time/USD costs."""
    recs: List[Dict[str, Any]] = []
    for inst in instances:
        iid = str(inst["instance_id"])
        mask = np.load(
            mars_dir / "masks" / str(inst["filename"]).replace(".jpg", ".npz")
        )[str(inst["mouse_key"])]
        h, w_img = mask.shape[:2]
        views: List[Dict[str, Any]] = []

        total_elapsed = 0.0
        total_think = 0
        total_in = 0
        total_cache_in = 0
        total_out = 0
        total_usd = 0.0
        n_calls = 0

        for vd, wt, is_cl in zip(view_dicts, weights, view_is_claude):
            r = vd.get(iid)
            if not r:
                continue
            n_calls += 1
            total_elapsed += float(r.get("elapsed_s") or 0.0)
            u = r.get("usage") or {}
            total_think += int(u.get("thinking_tokens") or 0)
            total_in += int(u.get("input_tokens") or 0)
            total_cache_in += int(u.get("cache_read_tokens") or 0)
            total_out += int(u.get("output_tokens") or 0)
            total_usd += _estimate_call_usd(u, is_claude=is_cl)
            if r.get("ok") and r.get("predictions"):
                p = r["predictions"]
                e_ok, h_ok = _chirality_score(p)
                views.append(
                    {
                        "preds": p,
                        "w": float(wt),
                        "cov": _mask_cov(p, mask),
                        "hv": _heading_vec(p),
                        "ear_ok": e_ok,
                        "hip_ok": h_ok,
                        "meta": r.get("meta") or {},
                    }
                )

        scored: List[Tuple[float, List[Dict[str, Any]]]] = []
        for vi in views:
            if vi["hv"] is None:
                continue
            cl = [
                vj
                for vj in views
                if vj["hv"] is not None and float(np.dot(vi["hv"], vj["hv"])) >= -0.2
            ]
            scored.append((sum(c["w"] * (0.35 + c["cov"]) for c in cl), cl))
        scored.sort(key=lambda x: x[0], reverse=True)
        best_cl = scored[0][1] if scored else views
        diag = next(
            (
                math.hypot(float(v["meta"]["cw"]), float(v["meta"]["ch"]))
                for v in views
                if float(v["meta"].get("cw", 1024)) < 900.0
            ),
            200.0,
        )

        fpreds: Dict[str, Dict[str, Any]] = {}
        for k in CANON_KPS:
            pts = [
                (float(v["preds"][k]["x"]), float(v["preds"][k]["y"]))
                for v in views
                if k in v["preds"]
            ]
            dis = (
                max(
                    math.hypot(a[0] - b[0], a[1] - b[1])
                    for ia, a in enumerate(pts)
                    for b in pts[ia + 1 :]
                )
                / diag
                if len(pts) >= 2
                else None
            )
            cand: List[Tuple[float, float, float, Optional[float]]] = []
            for v in best_cl:
                if k not in v["preds"]:
                    continue
                if (
                    k in ("left_ear", "right_ear")
                    and v["ear_ok"] is False
                    and any(u["ear_ok"] is True for u in best_cl)
                ):
                    continue
                if (
                    k in ("left_hip", "right_hip")
                    and v["hip_ok"] is False
                    and any(u["hip_ok"] is True for u in best_cl)
                ):
                    continue
                pk = v["preds"][k]
                px, py = int(round(float(pk["x"]))), int(round(float(pk["y"])))
                pt_in = (
                    1.0
                    if mask[
                        max(0, py - 8) : min(h, py + 9),
                        max(0, px - 8) : min(w_img, px + 9),
                    ].any()
                    else 0.35
                )
                wt = v["w"] * pt_in * max(0.2, float(pk.get("confidence") or 0.5))
                cand.append((float(pk["x"]), float(pk["y"]), wt, pk.get("confidence")))
            if not cand:
                continue
            sum_w = sum(c[2] for c in cand)
            wx = sum(c[0] * c[2] for c in cand) / sum_w
            wy = sum(c[1] * c[2] for c in cand) / sum_w
            if len(cand) >= 3:
                fx = 0.5 * float(np.median([c[0] for c in cand])) + 0.5 * wx
                fy = 0.5 * float(np.median([c[1] for c in cand])) + 0.5 * wy
            else:
                fx, fy = wx, wy
            confs = [float(c[3]) for c in cand if c[3] is not None]
            fc = sum(confs) / len(confs) if confs else None
            if len(best_cl) < len(views) and fc is not None:
                fc = min(fc, 0.55)
            fpreds[k] = {
                "x": round(fx, 2),
                "y": round(fy, 2),
                "confidence": round(fc, 4) if fc is not None else None,
                "tta_disagreement": round(dis, 4) if dis is not None else None,
            }

        recs.append(
            {
                "instance_id": iid,
                "n_calls": n_calls,
                "elapsed_s": round(total_elapsed, 2),
                "usage": {
                    "thinking_tokens": total_think,
                    "input_tokens": total_in,
                    "cache_read_tokens": total_cache_in,
                    "output_tokens": total_out,
                    "estimated_usd": round(total_usd, 6),
                },
                "predictions": fpreds,
            }
        )
    return recs


def _paired_delta_auroc_bootstrap(
    *,
    frame_ids: Sequence[int],
    is_error: Sequence[int],
    score_a: Sequence[float],
    score_b: Sequence[float],
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired frame-clustered bootstrap CI & Phipson-Smyth p-value for AUROC(A) - AUROC(B)."""
    au_a = _auroc_mann_whitney(score_a, is_error)
    au_b = _auroc_mann_whitney(score_b, is_error)
    if au_a is None or au_b is None:
        return {"delta_auroc": None, "ci95": None, "p_boot": None}
    obs = float(au_a - au_b)

    by_f: Dict[int, List[int]] = {}
    for idx, f in enumerate(frame_ids):
        by_f.setdefault(int(f), []).append(idx)
    fkeys = sorted(by_f.keys())
    rng = np.random.default_rng(int(seed))
    deltas: List[float] = []
    for _ in range(int(n_boot)):
        sampled = rng.choice(fkeys, size=len(fkeys), replace=True)
        idxs: List[int] = []
        for fk in sampled:
            idxs.extend(by_f[int(fk)])
        y_b = [is_error[i] for i in idxs]
        a_b = [score_a[i] for i in idxs]
        b_b = [score_b[i] for i in idxs]
        aa = _auroc_mann_whitney(a_b, y_b)
        ab = _auroc_mann_whitney(b_b, y_b)
        if aa is not None and ab is not None:
            deltas.append(float(aa - ab))
    if not deltas:
        return {"delta_auroc": round(obs, 4), "ci95": None, "p_boot": None}
    arr = np.asarray(deltas, dtype=np.float64)
    lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    c_le = int(np.sum(arr <= 0.0))
    c_ge = int(np.sum(arr >= 0.0))
    p_val = min(1.0, 2.0 * (min(c_le, c_ge) + 1.0) / (len(arr) + 1.0))
    return {
        "delta_auroc": round(obs, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "p_boot": round(float(p_val), 4),
    }


def _full_uncertainty_audit(
    *,
    instances: Sequence[Dict[str, Any]],
    records: Sequence[Dict[str, Any]],
    kp_rows: Sequence[Dict[str, Any]],
    is_claude: bool = False,
) -> Dict[str, Any]:
    """Non-pseudoreplicated mouse-level (N=24) + keypoint-level (N=168) + within-regime audit."""
    rec_by_id = {str(r["instance_id"]): r for r in records}
    valid_rows = [r for r in kp_rows if r["valid"] and r["err_L"] is not None]

    # Attach per-mouse usage tokens to every keypoint row
    f_ids: List[int] = []
    ok_bin: List[int] = []
    err_bin: List[int] = []
    err_L: List[float] = []
    u_conf: List[float] = []
    u_think: List[float] = []
    u_out: List[float] = []
    u_tta: List[Optional[float]] = []
    regimes: List[str] = []

    for r in valid_rows:
        rec = rec_by_id.get(str(r["instance_id"])) or {}
        u = rec.get("usage") or {}
        f_ids.append(int(r["frame_index"]))
        ok_bin.append(int(r["pck10"]))
        err_bin.append(1 - int(r["pck10"]))
        err_L.append(float(r["err_L"]))
        c = float(r["confidence"]) if r["confidence"] is not None else 0.5
        u_conf.append(1.0 - c)
        u_think.append(float(u.get("thinking_tokens") or 0.0))
        u_out.append(float(u.get("output_tokens") or 0.0))
        u_tta.append(
            float(r["tta_disagreement"]) if r["tta_disagreement"] is not None else None
        )
        regimes.append(str(r["regime"]))

    has_think = any(t > 0.0 for t in u_think)
    has_tta = all(x is not None for x in u_tta) and len(u_tta) > 0

    sigs: Dict[str, List[float]] = {"verbalized_conf": u_conf}
    if has_think:
        sigs["thinking_tokens"] = u_think
    if is_claude:
        sigs["output_tokens"] = u_out
    if has_tta:
        tta_clean = [float(x) for x in u_tta if x is not None]
        sigs["multiscale_disagreement"] = tta_clean
        comp_inputs: Dict[str, Tuple[Sequence[float], float]] = {
            "conf": (u_conf, 0.40),
            "ms": (tta_clean, 0.30),
        }
        if has_think:
            comp_inputs["think"] = (u_think, 0.30)
        else:
            comp_inputs["conf"] = (u_conf, 0.50)
            comp_inputs["ms"] = (tta_clean, 0.50)
        sigs["composite"] = combine_uncertainty_ranks(comp_inputs)
    elif has_think:
        sigs["composite_conf_think"] = combine_uncertainty_ranks(
            {"conf": (u_conf, 0.50), "think": (u_think, 0.50)}
        )

    kp_audit = audit_uncertainty_signals(
        is_correct=ok_bin,
        uncertainties=sigs,
        review_fraction=0.20,
        continuous_errors=err_L,
        confidences_for_ece={"verbalized_conf": [1.0 - x for x in u_conf]},
    )

    # Paired delta-AUROC(think - conf) on N=168 clustered by 12 frames
    delta_think_vs_conf = None
    if has_think:
        delta_think_vs_conf = _paired_delta_auroc_bootstrap(
            frame_ids=f_ids,
            is_error=err_bin,
            score_a=u_think,
            score_b=u_conf,
            n_boot=5000,
            seed=42,
        )
    elif is_claude:
        delta_think_vs_conf = _paired_delta_auroc_bootstrap(
            frame_ids=f_ids,
            is_error=err_bin,
            score_a=u_out,
            score_b=u_conf,
            n_boot=5000,
            seed=42,
        )

    # Within-regime stratified AUROC (checks whether thinking_tokens works INSIDE each regime!)
    within_regime: Dict[str, Any] = {}
    for reg in REGIMES:
        idxs = [i for i, rg in enumerate(regimes) if rg == reg]
        y_reg = [err_bin[i] for i in idxs]
        if sum(y_reg) == 0 or sum(y_reg) == len(y_reg):
            within_regime[reg] = {
                "n_kp": len(idxs),
                "n_err": int(sum(y_reg)),
                "conf_auroc": None,
                "think_auroc": None,
            }
            continue
        c_au = _auroc_mann_whitney([u_conf[i] for i in idxs], y_reg)
        t_au = (
            _auroc_mann_whitney([u_think[i] for i in idxs], y_reg)
            if has_think
            else None
        )
        within_regime[reg] = {
            "n_kp": len(idxs),
            "n_err": int(sum(y_reg)),
            "conf_auroc": round(c_au, 4) if c_au is not None else None,
            "think_auroc": round(t_au, 4) if t_au is not None else None,
        }
    valid_reg_c = [
        v["conf_auroc"] for v in within_regime.values() if v["conf_auroc"] is not None
    ]
    valid_reg_t = [
        v["think_auroc"] for v in within_regime.values() if v["think_auroc"] is not None
    ]

    # Mouse-level (N=24) non-pseudoreplicated audit!
    m_think: List[float] = []
    m_out: List[float] = []
    m_conf_unc: List[float] = []
    m_mean_errL: List[float] = []
    m_med_errL: List[float] = []
    m_any_err: List[int] = []
    m_multi_err: List[int] = []  # >=2 of 7 keypoints missed (pck10 < 0.85)

    for inst in instances:
        iid = str(inst["instance_id"])
        rec = rec_by_id.get(iid) or {}
        u = rec.get("usage") or {}
        irows = [r for r in valid_rows if str(r["instance_id"]) == iid]
        if not irows:
            continue
        m_think.append(float(u.get("thinking_tokens") or 0.0))
        m_out.append(float(u.get("output_tokens") or 0.0))
        m_conf_unc.append(
            float(
                np.mean(
                    [
                        1.0
                        - (
                            float(r["confidence"])
                            if r["confidence"] is not None
                            else 0.5
                        )
                        for r in irows
                    ]
                )
            )
        )
        errs_i = [float(r["err_L"]) for r in irows]
        misses_i = sum(1 - int(r["pck10"]) for r in irows)
        m_mean_errL.append(float(np.mean(errs_i)))
        m_med_errL.append(float(np.median(errs_i)))
        m_any_err.append(int(misses_i >= 1))
        m_multi_err.append(int(misses_i >= 2))

    mouse_level: Dict[str, Any] = {
        "n_mice": len(m_mean_errL),
        "n_mice_any_err": int(sum(m_any_err)),
        "n_mice_ge2_err": int(sum(m_multi_err)),
        "conf_spearman_mean_errL": round(
            _spearman_rho(m_conf_unc, m_mean_errL) or 0.0, 4
        ),
        "conf_auroc_any_err": round(
            _auroc_mann_whitney(m_conf_unc, m_any_err) or 0.0, 4
        ),
        "conf_auroc_ge2_err": round(
            _auroc_mann_whitney(m_conf_unc, m_multi_err) or 0.0, 4
        ),
    }
    if has_think:
        rho_m = _spearman_rho(m_think, m_mean_errL)
        rho_med = _spearman_rho(m_think, m_med_errL)
        mouse_level["think_spearman_mean_errL"] = (
            round(rho_m, 4) if rho_m is not None else None
        )
        mouse_level["think_spearman_med_errL"] = (
            round(rho_med, 4) if rho_med is not None else None
        )
        au_any = _auroc_mann_whitney(m_think, m_any_err)
        au_ge2 = _auroc_mann_whitney(m_think, m_multi_err)
        mouse_level["think_auroc_any_err"] = (
            round(au_any, 4) if au_any is not None else None
        )
        mouse_level["think_auroc_ge2_err"] = (
            round(au_ge2, 4) if au_ge2 is not None else None
        )
    if is_claude:
        rho_o = _spearman_rho(m_out, m_mean_errL)
        au_o = _auroc_mann_whitney(m_out, m_any_err)
        mouse_level["output_tokens_spearman_mean_errL"] = (
            round(rho_o, 4) if rho_o is not None else None
        )
        mouse_level["output_tokens_auroc_any_err"] = (
            round(au_o, 4) if au_o is not None else None
        )

    return {
        "kp_level_n168": kp_audit,
        "mouse_level_n24": mouse_level,
        "within_regime": {
            "per_regime": within_regime,
            "mean_conf_auroc": round(float(np.mean(valid_reg_c)), 4)
            if valid_reg_c
            else None,
            "mean_think_auroc": round(float(np.mean(valid_reg_t)), 4)
            if valid_reg_t
            else None,
        },
        "delta_auroc_think_minus_conf": delta_think_vs_conf,
    }


def _evaluate_downstream_both_checkpoints(
    *, mars_root: Path, downstream_dir: Path
) -> Dict[str, Any]:
    """Evaluate BOTH best.pt (oracle-val) and last.pt (true 0-click fixed 45-ep EMA) on 400 mice."""
    eval_samples, _gt_eval, _frame_meta = load_mars_eval_400(mars_root)
    eval_rgbs = [
        cv2.cvtColor(cv2.imread(str(s.image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        for s in eval_samples
    ]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    variants = (
        "human_gt",
        "vlm_paper_xhigh",
        "vlm_annolid_multiscale",
        "vlm_annolid_review20",
    )
    seeds = (42, 43, 44)
    models_root = downstream_dir / "models_supermouse_v23"

    out: Dict[str, Any] = {
        "device": device,
        "n_eval_frames": len(eval_samples),
        "n_eval_instances": len(eval_samples) * 2,
        "n_eval_keypoints": len(eval_samples) * 14,
        "zero_leakage_verification": (
            "Verified in annolid/pose/trainer.py: train_fastpose uses deterministic cosine "
            "LambdaLR + early_stop_patience=0; val_samples is ONLY queried to pick best.pt. "
            "Therefore last.pt (epoch-45 EMA weights) uses ZERO human validation labels."
        ),
        "checkpoints": {},
    }

    # Include zero-shot SuperMouse init eval from existing results JSON if present
    existing_ds = json.loads(
        (downstream_dir / "downstream_fastpose_supermouse_v23_results.json").read_text(
            encoding="utf-8"
        )
    )
    out["train_label_audit"] = existing_ds.get("train_label_audit")
    out["zero_shot_init_eval"] = existing_ds.get("zero_shot_init_eval")

    for ckpt_kind in ("last.pt", "best.pt"):
        kind_key = (
            "last_pt_zero_val_leakage"
            if ckpt_kind == "last.pt"
            else "best_pt_oracle_val_336clicks"
        )
        per_variant: Dict[str, Any] = {}
        for vname in variants:
            seed_runs: List[Dict[str, Any]] = []
            for sd in seeds:
                ckpt = models_root / f"{vname}_s{sd}" / ckpt_kind
                t0 = time.monotonic()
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
                ev["checkpoint"] = ckpt_kind
                ev["eval_s"] = round(time.monotonic() - t0, 2)
                seed_runs.append(ev)
                print(
                    f"  [{kind_key:26s} | {vname:22s} s={sd}] "
                    f"PCK@10%={ev['pck10']:5.2f}% PCK@20%={ev['pck20']:5.2f}% "
                    f"med={ev['median_px']:5.2f}px mean={ev['mean_px']:5.2f}px rec={ev['instance_recall_pct']:5.1f}%",
                    flush=True,
                )

            p10s = [r["pck10"] for r in seed_runs]
            p20s = [r["pck20"] for r in seed_runs]
            p16s = [r["pck_16px"] for r in seed_runs]
            meds = [r["median_px"] for r in seed_runs]
            means = [r["mean_px"] for r in seed_runs]
            recs = [r["instance_recall_pct"] for r in seed_runs]
            per_variant[vname] = {
                "seeds": seed_runs,
                "mean_pck10": round(float(np.mean(p10s)), 2),
                "sd_pck10_ddof1": round(float(np.std(p10s, ddof=1)), 2),
                "mean_pck20": round(float(np.mean(p20s)), 2),
                "sd_pck20_ddof1": round(float(np.std(p20s, ddof=1)), 2),
                "mean_pck_16px": round(float(np.mean(p16s)), 2),
                "mean_median_px": round(float(np.mean(meds)), 2),
                "sd_median_px_ddof1": round(float(np.std(meds, ddof=1)), 2),
                "mean_mean_px": round(float(np.mean(means)), 2),
                "mean_recall_pct": round(float(np.mean(recs)), 2),
            }

        # Paired seed-level comparisons (exact 3-seed differences)
        def _paired_seed_cmp(
            va: str, vb: str, _pv: Mapping[str, Any] = per_variant
        ) -> Dict[str, Any]:
            da10 = [
                a["pck10"] - b["pck10"]
                for a, b in zip(_pv[va]["seeds"], _pv[vb]["seeds"])
            ]
            da20 = [
                a["pck20"] - b["pck20"]
                for a, b in zip(_pv[va]["seeds"], _pv[vb]["seeds"])
            ]
            # Exact paired t-statistic (df=2)
            mean_d = float(np.mean(da10))
            sd_d = float(np.std(da10, ddof=1))
            t_stat = mean_d / (sd_d / math.sqrt(len(da10))) if sd_d > 1e-12 else 0.0
            # Two-sided Student-t p-value for df=2: p = 1 - t / sqrt(t^2 + 2)
            p_two = 1.0 - abs(t_stat) / math.sqrt(t_stat * t_stat + 2.0)
            return {
                "seed_deltas_pck10": [round(x, 2) for x in da10],
                "mean_delta_pck10_pp": round(mean_d, 2),
                "sd_delta_pck10_ddof1": round(sd_d, 2),
                "wins_of_3_seeds": sum(1 for x in da10 if x > 0.0),
                "paired_t_df2": round(t_stat, 3),
                "paired_t_p_two_sided": round(float(p_two), 4),
                "mean_delta_pck20_pp": round(float(np.mean(da20)), 2),
            }

        out["checkpoints"][kind_key] = {
            "per_variant": per_variant,
            "paired_seed_comparisons": {
                "annolid_ms_vs_paper_xhigh": _paired_seed_cmp(
                    "vlm_annolid_multiscale", "vlm_paper_xhigh"
                ),
                "annolid_review20_vs_human_gt": _paired_seed_cmp(
                    "vlm_annolid_review20", "human_gt"
                ),
                "annolid_ms_vs_human_gt": _paired_seed_cmp(
                    "vlm_annolid_multiscale", "human_gt"
                ),
                "paper_xhigh_vs_human_gt": _paired_seed_cmp(
                    "vlm_paper_xhigh", "human_gt"
                ),
            },
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deterministic remediation audit for Caltech MARS VLM & FastPose."
    )
    parser.add_argument(
        "--mars-root", type=Path, default=Path("output/caltech_mars_top")
    )
    parser.add_argument(
        "--vlm-work-dir", type=Path, default=Path("output/vlm_keypoint_draft_bench")
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("output/beyond_point_clicking_bench/mars_remediated_audit.json"),
    )
    parser.add_argument(
        "--run-claude-pixels",
        action="store_true",
        help="Also run fair native-pixel Claude Opus 5.5 on the 24 CLAHE crops via agy.",
    )
    parser.add_argument(
        "--populate-claude-pixels-cache-only",
        action="store_true",
        help="Populate only the 24 native-pixel Claude Opus 5.5 cache files via agy and exit.",
    )
    parser.add_argument("--skip-downstream", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    mars_eval = args.mars_root / "mars_eval_400"
    cache_root = args.vlm_work_dir / "cache"
    insts = load_stratified_mars_subset(mars_eval, frames_per_regime=3, seed=42)

    if args.populate_claude_pixels_cache_only:
        run_claude_native_pixels(
            mars_eval_dir=mars_eval,
            work_dir=args.vlm_work_dir,
            instances=insts,
            workers=args.workers,
        )
        return

    def _load(model: str, cond: str) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for inst in insts:
            p = cache_path_for(
                cache_root,
                model=model,
                condition=cond,
                instance_id=str(inst["instance_id"]),
            )
            if p.is_file():
                out[str(inst["instance_id"])] = json.loads(
                    p.read_text(encoding="utf-8")
                )
        return out

    xh_f = _load("gemini-4-neon-xhigh", "paper_full_frame")
    xh_c = _load("gemini-4-neon-xhigh", "annolid_clahe_contour_crop")
    xh_d = _load("gemini-4-neon-xhigh", "annolid_dual_context_crop")
    xh_ref = _load("gemini-4-neon-xhigh", "annolid_selective_vis_refine_v2")
    hi_f = _load("gemini-4-neon-high", "paper_full_frame")
    hi_c = _load("gemini-4-neon-high", "annolid_clahe_contour_crop")
    hi_d = _load("gemini-4-neon-high", "annolid_dual_context_crop")
    md_f = _load("gemini-4-neon-medium", "paper_full_frame")
    md_c = _load("gemini-4-neon-medium", "annolid_clahe_contour_crop")
    lo_f = _load("gemini-4-neon-low", "paper_full_frame")
    lo_c = _load("gemini-4-neon-low", "annolid_clahe_contour_crop")
    cl_c = _load("claude-opus-5-5-high", "annolid_clahe_contour_crop")
    cl_px: Dict[str, Dict[str, Any]] = {}
    if args.run_claude_pixels:
        cl_px = run_claude_native_pixels(
            mars_eval_dir=mars_eval,
            work_dir=args.vlm_work_dir,
            instances=insts,
            workers=args.workers,
        )
    else:
        cl_px = _load("claude-opus-5-5-high", "annolid_clahe_contour_crop_pixels")

    # Helper to wrap single-view dicts with consistent total-cost accounting
    def _single_recs(
        vd: Mapping[str, Dict[str, Any]], *, is_claude: bool = False
    ) -> List[Dict[str, Any]]:
        recs: List[Dict[str, Any]] = []
        for inst in insts:
            iid = str(inst["instance_id"])
            r = dict(vd[iid])
            u = dict(r.get("usage") or {})
            u["estimated_usd"] = round(_estimate_call_usd(u, is_claude=is_claude), 6)
            r["usage"] = u
            r["n_calls"] = 1
            recs.append(r)
        return recs

    specs: List[Tuple[str, List[Dict[str, Any]], bool, int, str]] = [
        ("claude_crop", _single_recs(cl_c, is_claude=True), True, 1, "0-1000"),
        ("low_full", _single_recs(lo_f), False, 1, "0-1000"),
        ("low_crop", _single_recs(lo_c), False, 1, "0-1000"),
        (
            "low_2v",
            fuse_mask_guarded(
                mars_dir=mars_eval,
                instances=insts,
                view_dicts=[lo_f, lo_c],
                weights=[0.45, 0.55],
                view_is_claude=[False, False],
            ),
            False,
            2,
            "0-1000",
        ),
        ("med_full", _single_recs(md_f), False, 1, "0-1000"),
        ("med_crop", _single_recs(md_c), False, 1, "0-1000"),
        (
            "med_2v",
            fuse_mask_guarded(
                mars_dir=mars_eval,
                instances=insts,
                view_dicts=[md_f, md_c],
                weights=[0.45, 0.55],
                view_is_claude=[False, False],
            ),
            False,
            2,
            "0-1000",
        ),
        ("high_full", _single_recs(hi_f), False, 1, "0-1000"),
        ("high_crop", _single_recs(hi_c), False, 1, "0-1000"),
        ("high_dual", _single_recs(hi_d), False, 1, "0-1000"),
        (
            "high_2v",
            fuse_mask_guarded(
                mars_dir=mars_eval,
                instances=insts,
                view_dicts=[hi_f, hi_c],
                weights=[0.45, 0.55],
                view_is_claude=[False, False],
            ),
            False,
            2,
            "0-1000",
        ),
        (
            "high_3v",
            fuse_mask_guarded(
                mars_dir=mars_eval,
                instances=insts,
                view_dicts=[hi_f, hi_c, hi_d],
                weights=[0.35, 0.35, 0.30],
                view_is_claude=[False, False, False],
            ),
            False,
            3,
            "0-1000",
        ),
        ("xhigh_full", _single_recs(xh_f), False, 1, "0-1000"),
        ("xhigh_crop", _single_recs(xh_c), False, 1, "0-1000"),
        ("xhigh_dual", _single_recs(xh_d), False, 1, "0-1000"),
        (
            "xhigh_2v",
            fuse_mask_guarded(
                mars_dir=mars_eval,
                instances=insts,
                view_dicts=[xh_f, xh_c],
                weights=[0.45, 0.55],
                view_is_claude=[False, False],
            ),
            False,
            2,
            "0-1000",
        ),
        (
            "xhigh_3v",
            fuse_mask_guarded(
                mars_dir=mars_eval,
                instances=insts,
                view_dicts=[xh_f, xh_c, xh_d],
                weights=[0.35, 0.35, 0.30],
                view_is_claude=[False, False, False],
            ),
            False,
            3,
            "0-1000",
        ),
        ("xhigh_refine", _single_recs(xh_ref), False, 4, "0-1000"),
        (
            "neon_4v_ens",
            fuse_mask_guarded(
                mars_dir=mars_eval,
                instances=insts,
                view_dicts=[xh_f, xh_c, hi_f, hi_c],
                weights=[0.25, 0.30, 0.25, 0.20],
                view_is_claude=[False, False, False, False],
            ),
            False,
            4,
            "0-1000",
        ),
    ]
    if len(cl_px) == len(insts):
        specs.insert(
            1,
            (
                "claude_crop_pixels",
                _single_recs(cl_px, is_claude=True),
                True,
                1,
                "pixels",
            ),
        )

    zero_shot: Dict[str, Any] = {}
    kp_rows_map: Dict[str, List[Dict[str, Any]]] = {}

    print("\n=== MARS 24-MOUSE ZERO-SHOT REMEDIATED TABLE ===", flush=True)
    for name, recs, is_cl, n_calls, cscale in specs:
        ev = evaluate_condition_records(instances=insts, records=recs)
        kp_rows = ev.pop("_kp_rows")
        kp_rows_map[name] = kp_rows
        unc = _full_uncertainty_audit(
            instances=insts, records=recs, kp_rows=kp_rows, is_claude=is_cl
        )
        # Exact TOTAL cost per mouse across all views
        thinks = [
            float((r.get("usage") or {}).get("thinking_tokens") or 0.0) for r in recs
        ]
        outs = [float((r.get("usage") or {}).get("output_tokens") or 0.0) for r in recs]
        ins = [float((r.get("usage") or {}).get("input_tokens") or 0.0) for r in recs]
        usds = [float((r.get("usage") or {}).get("estimated_usd") or 0.0) for r in recs]
        lats = [float(r.get("elapsed_s") or 0.0) for r in recs]
        # For xhigh_refine, add base 3-view cost for honest total accounting
        if name == "xhigh_refine":
            base_3v = zero_shot["xhigh_3v"]["cost_per_mouse"]
            ref_extra_think = float(np.mean(thinks))
            ref_extra_lat = float(np.mean(lats))
            ref_extra_usd = float(np.mean(usds))
            cost_block = {
                "calls_per_mouse": round(
                    3.0 + sum(1 for r in recs if r.get("refined")) / float(len(recs)),
                    2,
                ),
                "total_thinking_tokens_mean": round(
                    base_3v["total_thinking_tokens_mean"] + ref_extra_think, 1
                ),
                "total_output_tokens_mean": round(
                    base_3v["total_output_tokens_mean"] + float(np.mean(outs)), 1
                ),
                "total_input_tokens_mean": round(
                    base_3v["total_input_tokens_mean"] + float(np.mean(ins)), 1
                ),
                "total_wall_s_mean": round(
                    base_3v["total_wall_s_mean"] + ref_extra_lat, 1
                ),
                "estimated_usd_per_mouse": round(
                    base_3v["estimated_usd_per_mouse"] + ref_extra_usd, 4
                ),
            }
        else:
            cost_block = {
                "calls_per_mouse": n_calls,
                "total_thinking_tokens_mean": round(float(np.mean(thinks)), 1),
                "total_output_tokens_mean": round(float(np.mean(outs)), 1),
                "total_input_tokens_mean": round(float(np.mean(ins)), 1),
                "total_wall_s_mean": round(float(np.mean(lats)), 1),
                "estimated_usd_per_mouse": round(float(np.mean(usds)), 4),
            }

        ev["coord_scale"] = cscale
        ev["cost_per_mouse"] = cost_block
        ev["uncertainty_remediated"] = unc
        zero_shot[name] = ev

        kp_u = unc["kp_level_n168"]
        ml_u = unc["mouse_level_n24"]
        print(
            f"  {name:18s} | calls={cost_block['calls_per_mouse']} "
            f"PCK10={ev['pck10']:5.2f}% {ev['pck10_ci95']} "
            f"CloseSoc={ev['by_regime']['close_social']['pck10']:5.2f}% "
            f"med={ev['median_px']:5.2f}px mean={ev['mean_px']:5.2f}px "
            f"totThink={cost_block['total_thinking_tokens_mean']:8.0f} "
            f"wall={cost_block['total_wall_s_mean']:5.1f}s USD={cost_block['estimated_usd_per_mouse']:.3f} "
            f"| AUROC(c/t)={(kp_u.get('verbalized_conf') or {}).get('auroc')}/"
            f"{(kp_u.get('thinking_tokens') or {}).get('auroc')} "
            f"mouse_rho={ml_u.get('think_spearman_mean_errL')}",
            flush=True,
        )

    # Paired statistical comparisons (boot + exact 2^12 sign-flip + Holm-Bonferroni)
    def _compare_family(
        baseline_key: str, targets: Sequence[str], *, exclude_iid: Optional[str] = None
    ) -> Dict[str, Any]:
        b_groups: Dict[int, List[float]] = {}
        for r in kp_rows_map[baseline_key]:
            if exclude_iid is not None and str(r["instance_id"]) == exclude_iid:
                continue
            b_groups.setdefault(int(r["frame_index"]), []).append(float(r["pck10"]))
        raw_out: Dict[str, Any] = {}
        p_boot_list: List[float] = []
        p_flip_list: List[float] = []
        for tk in targets:
            t_groups: Dict[int, List[float]] = {}
            for r in kp_rows_map[tk]:
                if exclude_iid is not None and str(r["instance_id"]) == exclude_iid:
                    continue
                t_groups.setdefault(int(r["frame_index"]), []).append(float(r["pck10"]))
            res_b = paired_cluster_bootstrap_delta(
                t_groups,
                b_groups,
                n_resamples=10000,
                seed=42,
            )
            raw_out[tk] = {
                "delta_pp": round(res_b["delta"] * 100.0, 2),
                "ci95_pp": [
                    round(res_b["ci95_lo"] * 100.0, 2),
                    round(res_b["ci95_hi"] * 100.0, 2),
                ],
                "p_boot_phipson_smyth": round(res_b["p_boot"], 4),
                "p_exact_sign_flip": round(res_b["p_sign_flip"], 4),
                "n_frames": len(b_groups),
            }
            p_boot_list.append(float(res_b["p_boot"]))
            p_flip_list.append(float(res_b["p_sign_flip"]))

        hb_boot = holm_bonferroni_adjust(p_boot_list)
        hb_flip = holm_bonferroni_adjust(p_flip_list)
        for tk, pbb, pbf in zip(targets, hb_boot, hb_flip):
            raw_out[tk]["p_boot_holm"] = round(pbb, 4)
            raw_out[tk]["p_sign_flip_holm"] = round(pbf, 4)
        return raw_out

    planned_7 = [
        "xhigh_crop",
        "xhigh_dual",
        "xhigh_2v",
        "xhigh_3v",
        "xhigh_refine",
        "high_3v",
        "neon_4v_ens",
    ]
    paired_vs_xhigh = _compare_family("xhigh_full", planned_7)
    paired_vs_high = _compare_family(
        "high_full", ["high_crop", "high_2v", "high_3v", "xhigh_3v", "neon_4v_ens"]
    )
    paired_vs_xhigh_lomo = _compare_family(
        "xhigh_full",
        ["xhigh_crop", "xhigh_3v", "neon_4v_ens"],
        exclude_iid="MARS_top_08295_black",
    )

    # Also check effort-tier 2-view lifts (low_2v vs low_full, med_2v vs med_full)
    effort_2v_lifts = {
        "low_2v_vs_low_full": _compare_family("low_full", ["low_2v"])["low_2v"],
        "med_2v_vs_med_full": _compare_family("med_full", ["med_2v"])["med_2v"],
        "high_2v_vs_high_full": _compare_family("high_full", ["high_2v"])["high_2v"],
        "xhigh_2v_vs_xhigh_full": _compare_family("xhigh_full", ["xhigh_2v"])[
            "xhigh_2v"
        ],
    }

    # Cross-model 3-model consensus (original 0-1000 Claude AND fair native-pixel Claude if available)
    cross_family: Dict[str, Any] = {
        "kawakita_3model_claude_0_1000": evaluate_cross_model_consensus(
            work_dir=args.vlm_work_dir,
            instances=insts,
            primary_model="gemini-4-neon-xhigh",
            peer_models=("gemini-4-neon-high", "claude-opus-5-5-high"),
            condition="annolid_clahe_contour_crop",
        ),
    }
    if len(cl_px) == len(insts):
        # Compute 3-model disagreement using native-pixel Claude alongside Neon XHigh & High crops
        rows_px = []
        for inst in insts:
            iid = str(inst["instance_id"])
            gt = inst["gt_keypoints"]
            body_len = float(inst["body_len_px"])
            prec = xh_c[iid]
            ppreds = prec.get("predictions") or {}
            meta = prec.get("meta") or {"cw": 1024, "ch": 570}
            diag = math.hypot(float(meta["cw"]), float(meta["ch"])) or 1.0
            for k in CANON_KPS:
                p0 = ppreds.get(k)
                if not p0:
                    continue
                d_gt = math.hypot(float(p0["x"]) - gt[k][0], float(p0["y"]) - gt[k][1])
                ok10 = int(d_gt / body_len <= 0.10)
                peer_ds = []
                for pdict in (hi_c, cl_px):
                    pk = ((pdict.get(iid) or {}).get("predictions") or {}).get(k)
                    if pk:
                        peer_ds.append(
                            math.hypot(
                                float(p0["x"]) - float(pk["x"]),
                                float(p0["y"]) - float(pk["y"]),
                            )
                            / diag
                        )
                rows_px.append((max(peer_ds) if len(peer_ds) == 2 else 1.0, ok10))
        cross_family["kawakita_3model_claude_native_pixels"] = (
            audit_uncertainty_signals(
                is_correct=[r[1] for r in rows_px],
                uncertainties={"max_peer_disagreement": [r[0] for r in rows_px]},
                review_fraction=0.20,
            )["max_peer_disagreement"]
        )

    print("\n=== PAIRED INFERENCE VS xhigh_full (Holm-Bonferroni + 2^12 Sign-Flip) ===")
    for k, v in paired_vs_xhigh.items():
        print(f"  {k:14s}: {v}", flush=True)
    print("\n=== PAIRED INFERENCE VS high_full (Strongest 1-Call Baseline) ===")
    for k, v in paired_vs_high.items():
        print(f"  {k:14s}: {v}", flush=True)
    print("\n=== LEAVE-ONE-MOUSE-OUT SENSITIVITY (Excl. MARS_top_08295_black) ===")
    for k, v in paired_vs_xhigh_lomo.items():
        print(f"  {k:14s}: {v}", flush=True)

    downstream_audit: Dict[str, Any] = {}
    if not args.skip_downstream:
        print(
            "\n=== DOWNSTREAM FASTPOSE-SUPERMOUSE (last.pt ZERO-LEAKAGE vs best.pt) ==="
        )
        downstream_audit = _evaluate_downstream_both_checkpoints(
            mars_root=args.mars_root,
            downstream_dir=args.vlm_work_dir / "downstream_n20",
        )
    elif args.out_json.is_file():
        prev = json.loads(args.out_json.read_text(encoding="utf-8"))
        downstream_audit = prev.get("downstream_fastpose_supermouse_n20") or {}

    payload = {
        "pricing_reference_usd_per_1m": {
            "gemini_pro_ref": GEMINI_USD_PER_M,
            "claude_opus_ref": CLAUDE_USD_PER_M,
            "note": (
                "Antigravity CLI (`agy`) runs on subscription quotas; USD estimates map exact "
                "measured token telemetry to documented API reference rates."
            ),
        },
        "zero_shot_24mice": zero_shot,
        "paired_vs_xhigh_full": paired_vs_xhigh,
        "paired_vs_high_full": paired_vs_high,
        "paired_vs_xhigh_full_excl_08295_black": paired_vs_xhigh_lomo,
        "effort_2v_lifts": effort_2v_lifts,
        "cross_family_consensus": cross_family,
        "downstream_fastpose_supermouse_n20": downstream_audit,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.out_json, payload)
    print(f"\nSaved complete MARS remediation audit to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
