#!/usr/bin/env python3
"""Cross-model, fast-tier, and pose-free zoomed CalMS21 VLM ablation benchmark.

Addresses Reviewer 3's multimodal generalization & spatial-resolution questions on
deterministic stratified N=64 slices (32 Sturman OFT + 32 CalMS21 Task 1):
  1. Fast reasoning tier (`gemini-4-neon-low`) on Sturman Zero-Shot (N=32) and
     CalMS21 Telemetry (N=32) — measures accuracy/F1, latency, token cost, and
     whether `thinking_tokens` still predicts errors at low reasoning effort.
  2. Cross-family VLM (`claude-opus-5-5-high`) on CalMS21 Telemetry (N=32) —
     verifies cross-family behavior classification AND explicit `thinking_tokens=0`
     fallback to verbalized `self_conf`.
  3. Pose-free unsupervised zoomed dyad contact sheets on CalMS21 Zero-Shot (N=32)
     with `gemini-4-neon-medium` — tests whether full-cage 360x200 downsampling
     was the bottleneck behind low zero-shot `attack` / `mount` F1.

Usage:
  .venv/bin/python scripts/benchmark_cross_model_and_zoom_ablation.py --prepare
  .venv/bin/python scripts/benchmark_cross_model_and_zoom_ablation.py --run-vlm --workers 4
  .venv/bin/python scripts/benchmark_cross_model_and_zoom_ablation.py --evaluate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path("scripts").resolve()))
import benchmark_calms21_5videos_visual_and_distill as calms_mod
import benchmark_sturman_oft_multimouse_visual_and_distill as sturman_mod

from annolid.services.vlm_benchmark_kit import (
    ResumableVLMTaskCache,
    audit_uncertainty_signals,
    run_agy_vision_json,
)

BENCH_DIR = Path("output/beyond_point_clicking_bench")
ZOOM_GRID_DIR = BENCH_DIR / "calms21_zoom_grids"
CACHE_DIR = BENCH_DIR / "cross_model_zoom_cache"
OUT_JSON = BENCH_DIR / "cross_model_and_zoom_ablation.json"


def _select_stratified_slices() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically pick 32 Sturman (1/class/mouse) + 32 CalMS21 (8/class balanced)."""
    st_all = json.loads(sturman_mod.WINDOWS_JSON.read_text())
    st_slice: List[Dict[str, Any]] = []
    # 8 mice x 4 classes = 32 windows (take middle window per mouse-class for clean representation)
    by_mc: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for w in st_all:
        by_mc.setdefault((w["mouse_id"], w["gt_label"]), []).append(w)
    for mid in sorted({w["mouse_id"] for w in st_all}):
        for cls in sturman_mod.CLASSES:
            grp = by_mc.get((mid, cls), [])
            if grp:
                st_slice.append(grp[len(grp) // 2])

    c_all = json.loads(calms_mod.WINDOWS_JSON.read_text())
    c_slice: List[Dict[str, Any]] = []
    # 4 classes x 8 windows = 32 windows spread evenly across videos within each class
    for cls in calms_mod.CLASSES:
        grp = [w for w in c_all if w["gt_label"] == cls]
        idxs = np.linspace(0, len(grp) - 1, 8, dtype=int)
        for idx in idxs:
            c_slice.append(grp[int(idx)])
    return st_slice, c_slice


def _compute_median_bg_calms(video_path: Path, n_samples: int = 25) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(60, max(61, total - 60), n_samples, dtype=int)
    frames = []
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if ok:
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def _unsupervised_dyad_box(
    frames_9: List[np.ndarray], bg_gray: np.ndarray
) -> Tuple[int, int, int, int]:
    """Pose-free background-subtraction bounding box enclosing the active mouse pair."""
    h, w = bg_gray.shape
    accum = np.zeros((h, w), dtype=np.float32)
    y0_lim, y1_lim = int(0.06 * h), int(0.94 * h)
    x0_lim, x1_lim = int(0.06 * w), int(0.94 * w)
    for fr in frames_9:
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        diff = np.abs(gray.astype(np.float32) - bg_gray.astype(np.float32))
        accum += diff
    accum /= float(len(frames_9))
    roi = accum[y0_lim:y1_lim, x0_lim:x1_lim]
    thr = max(16.0, float(np.percentile(roi, 96.5)))
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y0_lim:y1_lim, x0_lim:x1_lim] = (roi >= thr).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    num_l, _lbl, stats, _ctrs = cv2.connectedComponentsWithStats(mask)
    if num_l <= 1:
        return int(0.15 * w), int(0.15 * h), int(0.85 * w), int(0.85 * h)
    # Keep top 2 largest components (black + white mouse) with area >= 120 px
    areas = stats[1:, cv2.CC_STAT_AREA]
    order = np.argsort(areas)[::-1]
    keep = [1 + int(i) for i in order[:2] if areas[i] >= 120]
    if not keep:
        keep = [1 + int(order[0])]
    xs0 = [int(stats[k, cv2.CC_STAT_LEFT]) for k in keep]
    ys0 = [int(stats[k, cv2.CC_STAT_TOP]) for k in keep]
    xs1 = [int(stats[k, cv2.CC_STAT_LEFT] + stats[k, cv2.CC_STAT_WIDTH]) for k in keep]
    ys1 = [int(stats[k, cv2.CC_STAT_TOP] + stats[k, cv2.CC_STAT_HEIGHT]) for k in keep]
    bx0, by0, bx1, by1 = min(xs0), min(ys0), max(xs1), max(ys1)
    cx = (bx0 + bx1) // 2
    cy = (by0 + by1) // 2
    # Pad generously while clamping minimum zoom window to 360x270 (4:3)
    bw = max(360, int(round((bx1 - bx0) * 1.45)))
    bh = max(270, int(round((by1 - by0) * 1.45)))
    # Maintain 4:3 aspect ratio
    if bw / max(1, bh) < 4.0 / 3.0:
        bw = int(round(bh * 4.0 / 3.0))
    else:
        bh = int(round(bw * 3.0 / 4.0))
    bw = min(bw, w)
    bh = min(bh, h)
    x0 = max(0, min(w - bw, cx - bw // 2))
    y0 = max(0, min(h - bh, cy - bh // 2))
    return x0, y0, x0 + bw, y0 + bh


def prepare_zoom_grids() -> None:
    _st_slice, c_slice = _select_stratified_slices()
    ZOOM_GRID_DIR.mkdir(parents=True, exist_ok=True)
    by_vid: Dict[str, List[Dict[str, Any]]] = {}
    for w in c_slice:
        by_vid.setdefault(w["video_id"], []).append(w)

    offsets = [-15, -11, -8, -4, 0, 4, 8, 11, 15]
    offsets_s = [o / 30.0 for o in offsets]
    for vid_name, vwins in sorted(by_vid.items()):
        vp = calms_mod._video_path(vid_name)
        bg = _compute_median_bg_calms(vp)
        cap = cv2.VideoCapture(str(vp))
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for item in vwins:
            cf = int(item["center_frame"])
            frames_9 = []
            for off in offsets:
                fi = max(0, min(total_f - 1, cf + off))
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, fr = cap.read()
                if not ok:
                    fr = frames_9[-1].copy()
                frames_9.append(fr)
            x0, y0, x1, y1 = _unsupervised_dyad_box(frames_9, bg)
            # Top row: 3 full-cage overview panels with cyan zoom box
            top_tiles = []
            for idx, lbl in [
                (0, "Cage t=-0.50s"),
                (4, "Cage t=0.00s"),
                (8, "Cage t=+0.50s"),
            ]:
                ov = frames_9[idx].copy()
                cv2.rectangle(ov, (x0, y0), (x1, y1), (0, 255, 255), 3)
                tile = cv2.resize(ov, (320, 180), interpolation=cv2.INTER_AREA)
                cv2.putText(
                    tile, lbl, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2
                )
                top_tiles.append(tile)
            top_row = np.hstack(top_tiles)  # (180, 960, 3)

            # Main 3x3 grid: high-res zoomed dyad crops (320x240 each -> 960x720)
            grid_rows = []
            for r in range(3):
                row_imgs = []
                for c in range(3):
                    k = r * 3 + c
                    crop = frames_9[k][y0:y1, x0:x1]
                    tile = cv2.resize(crop, (320, 240), interpolation=cv2.INTER_CUBIC)
                    cv2.putText(
                        tile,
                        f"#{k + 1} ({offsets_s[k]:+.2f}s)",
                        (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (0, 255, 255),
                        2,
                    )
                    row_imgs.append(tile)
                grid_rows.append(np.hstack(row_imgs))
            sheet = np.vstack([top_row, np.vstack(grid_rows)])  # (900, 960, 3)
            cv2.imwrite(str(ZOOM_GRID_DIR / f"{item['window_id']}.png"), sheet)
        cap.release()
    print(
        f"Prepared {len(c_slice)} pose-free zoomed CalMS21 dyad grids in {ZOOM_GRID_DIR}"
    )


def _calms_zoom_prompt() -> str:
    return (
        "You are an expert mouse social-behavior ethologist scoring the CalMS21 Task 1 Resident-Intruder assay.\n"
        "The image has TWO parts:\n"
        "- TOP ROW (3 panels): Full home-cage overview (yellow box marks the zoomed interaction region).\n"
        "- MAIN 3x3 GRID (9 panels, #1 to #9, spanning 1.0 second): High-resolution zoom on the BLACK resident "
        "and WHITE intruder mice.\n\n"
        "Classify the DOMINANT social behavior initiated by the BLACK resident mouse during this 1.0-second window "
        "into EXACTLY ONE of the 4 official CalMS21 classes:\n"
        "1. `attack`: Aggressive attack — black resident lunges, bites, chases explosively, pins, or wrestles/tumbles "
        "rapidly with the white intruder (fast violent bursts, sudden erratic displacements, or tight wrestling tussle).\n"
        "2. `investigation`: Social investigation — black resident actively approaches and sniffs the white intruder's "
        "face, flanks, or anogenital region WITHOUT climbing onto its back and WITHOUT violent biting/wrestling.\n"
        "3. `mount`: Mounting — black resident climbs onto/straddles the white intruder's back from behind with both "
        "bodies aligned in the same direction and overlapping tightly (resident dorsal over intruder's hindquarters, "
        "relatively steady/sustained alignment rather than explosive wrestling).\n"
        "4. `other`: Non-social / other — mice are separated, exploring independently, self-grooming, or briefly "
        "passing without sustained directed attack, sniffing, or mounting.\n\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "behavior": "attack" | "investigation" | "mount" | "other",\n'
        '  "confidence": <float 0.0 to 1.0>,\n'
        '  "brief_evidence": "<1 short sentence>"\n'
        "}"
    )


def run_vlm_ablations(workers: int) -> None:
    st_slice, c_slice = _select_stratified_slices()
    cdata = json.loads(calms_mod.CALMS_JSON.read_text())["annotator-id_0"]
    kps_map = {
        k.split("/")[-1]: np.asarray(v["keypoints"], dtype=np.float32)
        for k, v in cdata.items()
    }
    cache = ResumableVLMTaskCache(CACHE_DIR)

    # 1. gemini-4-neon-low on Sturman Zero-Shot (N=32)
    def _valid_st(obj: Optional[Dict[str, Any]]) -> bool:
        return (
            isinstance(obj, dict)
            and sturman_mod._normalize_label(obj.get("behavior")) is not None
        )

    def _valid_c(obj: Optional[Dict[str, Any]]) -> bool:
        return (
            isinstance(obj, dict)
            and calms_mod._normalize_label(obj.get("behavior")) is not None
        )

    def _run_batch(
        tag: str,
        model: str,
        condition: str,
        items: List[Dict[str, Any]],
        worker_fn,
        valid_classes: Dict[str, int],
    ) -> None:
        ctr = [0, 0]

        def _prog(iid: str, rec: Dict[str, Any], cached: bool) -> None:
            ctr[0] += 1
            if rec.get("pred_label") == rec.get("gt_label"):
                ctr[1] += 1
            if ctr[0] % 8 == 0 or ctr[0] == len(items):
                print(
                    f"  [{tag} {ctr[0]:2d}/{len(items)}] acc={100 * ctr[1] / ctr[0]:5.1f}% "
                    f"(think={rec.get('thinking_tokens')} {'CACHED' if cached else 'LIVE'})",
                    flush=True,
                )

        done = cache.run_cached_batch(
            items=items,
            item_id_fn=lambda it: it["window_id"],
            worker_fn=worker_fn,
            model=model,
            condition=condition,
            max_workers=workers,
            is_valid_fn=lambda r: bool(
                r.get("ok") and r.get("pred_label") in valid_classes
            ),
            on_item_done=_prog,
        )
        ok_n = sum(
            1
            for r in done.values()
            if r.get("ok") and r.get("pred_label") in valid_classes
        )
        acc_n = sum(
            1 for r in done.values() if r.get("pred_label") == r.get("gt_label")
        )
        print(
            f"Done [{tag}]: {ok_n}/{len(items)} valid | Acc={100 * acc_n / max(1, ok_n):.1f}%",
            flush=True,
        )

    # Pass 1: neon-low Sturman ZS
    def _w_st_low(it: Dict[str, Any]) -> Dict[str, Any]:
        res = run_agy_vision_json(
            prompt=sturman_mod._oft_vlm_prompt(None),
            image_paths=[sturman_mod.GRID_DIR / f"{it['window_id']}.png"],
            model="gemini-4-neon-low",
            retries=1,
            validator=_valid_st,
        )
        p = res.parsed_json or {}
        return {
            "window_id": it["window_id"],
            "group_id": it["mouse_id"],
            "gt_label": it["gt_label"],
            "pred_label": sturman_mod._normalize_label(p.get("behavior")),
            "confidence": float(p.get("confidence", 0.5))
            if isinstance(p.get("confidence"), (int, float))
            else 0.5,
            "ok": bool(res.ok),
            "elapsed_s": round(float(res.elapsed_s), 2),
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "thinking_tokens": res.thinking_tokens,
            "error": res.error,
        }

    _run_batch(
        "neon-low/sturman_zs",
        "gemini-4-neon-low",
        "sturman_zeroshot_32",
        st_slice,
        _w_st_low,
        sturman_mod.CLASS_TO_IDX,
    )

    # Pass 2: neon-low CalMS21 Telemetry
    def _w_c_tel(it: Dict[str, Any], mdl: str) -> Dict[str, Any]:
        tel = calms_mod._window_telemetry(
            kps_map[it["video_id"]], int(it["center_frame"])
        )
        res = run_agy_vision_json(
            prompt=calms_mod._calms_prompt(tel),
            image_paths=[calms_mod.GRID_DIR / f"{it['window_id']}.png"],
            model=mdl,
            retries=1,
            validator=_valid_c,
        )
        p = res.parsed_json or {}
        return {
            "window_id": it["window_id"],
            "group_id": it["video_id"],
            "gt_label": it["gt_label"],
            "pred_label": calms_mod._normalize_label(p.get("behavior")),
            "confidence": float(p.get("confidence", 0.5))
            if isinstance(p.get("confidence"), (int, float))
            else 0.5,
            "ok": bool(res.ok),
            "elapsed_s": round(float(res.elapsed_s), 2),
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "thinking_tokens": res.thinking_tokens,
            "error": res.error,
        }

    _run_batch(
        "neon-low/calms_tel",
        "gemini-4-neon-low",
        "calms21_telemetry_32",
        c_slice,
        lambda it: _w_c_tel(it, "gemini-4-neon-low"),
        calms_mod.CLASS_TO_IDX,
    )

    # Pass 3: claude-opus-5-5-high CalMS21 Telemetry
    _run_batch(
        "claude-opus/calms_tel",
        "claude-opus-5-5-high",
        "calms21_telemetry_32",
        c_slice,
        lambda it: _w_c_tel(it, "claude-opus-5-5-high"),
        calms_mod.CLASS_TO_IDX,
    )

    # Pass 4: gemini-4-neon-medium CalMS21 Pose-Free Zoomed Dyad Zero-Shot
    def _w_c_zoom(it: Dict[str, Any]) -> Dict[str, Any]:
        res = run_agy_vision_json(
            prompt=_calms_zoom_prompt(),
            image_paths=[ZOOM_GRID_DIR / f"{it['window_id']}.png"],
            model="gemini-4-neon-medium",
            retries=1,
            validator=_valid_c,
        )
        p = res.parsed_json or {}
        return {
            "window_id": it["window_id"],
            "group_id": it["video_id"],
            "gt_label": it["gt_label"],
            "pred_label": calms_mod._normalize_label(p.get("behavior")),
            "confidence": float(p.get("confidence", 0.5))
            if isinstance(p.get("confidence"), (int, float))
            else 0.5,
            "ok": bool(res.ok),
            "elapsed_s": round(float(res.elapsed_s), 2),
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "thinking_tokens": res.thinking_tokens,
            "error": res.error,
        }

    _run_batch(
        "neon-med/calms_zs_zoom",
        "gemini-4-neon-medium",
        "calms21_zeroshot_zoomed_32",
        c_slice,
        _w_c_zoom,
        calms_mod.CLASS_TO_IDX,
    )


def _summarize_records(
    items: List[Dict[str, Any]],
    recs: List[Dict[str, Any]],
    classes: List[str],
) -> Dict[str, Any]:
    cls_to_i = {c: i for i, c in enumerate(classes)}
    y_true = np.array([cls_to_i[it["gt_label"]] for it in items], dtype=int)
    y_pred = np.array([cls_to_i[r["pred_label"]] for r in recs], dtype=int)
    acc = 100.0 * float(np.mean(y_true == y_pred))
    mf1 = float(
        f1_score(
            y_true,
            y_pred,
            labels=list(range(len(classes))),
            average="macro",
            zero_division=0,
        )
    )
    pf1 = f1_score(
        y_true, y_pred, labels=list(range(len(classes))), average=None, zero_division=0
    )
    is_ok = [1 if int(a == b) else 0 for a, b in zip(y_true, y_pred)]
    u_conf = [float(1.0 - float(r.get("confidence", 0.5))) for r in recs]
    u_think = [float(r.get("thinking_tokens") or 0.0) for r in recs]
    unc = audit_uncertainty_signals(
        is_correct=is_ok,
        uncertainties={"self_conf_1_minus_c": u_conf, "thinking_tokens": u_think},
        review_fraction=0.20,
        confidences_for_ece={
            "self_conf_1_minus_c": [float(r.get("confidence", 0.5)) for r in recs]
        },
    )
    in_tok = [int(r["input_tokens"]) for r in recs if r.get("input_tokens")]
    out_tok = [int(r["output_tokens"]) for r in recs if r.get("output_tokens")]
    elap = [float(r.get("elapsed_s", 0.0)) for r in recs]
    return {
        "n_windows": len(items),
        "accuracy_pct": round(acc, 2),
        "macro_f1": round(mf1, 4),
        "per_class_f1": {
            classes[i]: round(float(pf1[i]), 4) for i in range(len(classes))
        },
        "mean_latency_s": round(float(np.mean(elap)), 2),
        "mean_input_tokens": round(float(np.mean(in_tok)), 1) if in_tok else None,
        "mean_output_tokens": round(float(np.mean(out_tok)), 1) if out_tok else None,
        "mean_thinking_tokens": round(float(np.mean(u_think)), 1),
        "uncertainty_audit": unc,
    }


def evaluate_all() -> None:
    st_slice, c_slice = _select_stratified_slices()
    cache_new = ResumableVLMTaskCache(CACHE_DIR)
    cache_st = ResumableVLMTaskCache(sturman_mod.VLM_CACHE_DIR)
    cache_c = ResumableVLMTaskCache(calms_mod.VLM_CACHE_DIR)

    def _load(
        cache: ResumableVLMTaskCache, model: str, cond: str, items: List[Dict[str, Any]]
    ) -> Optional[List[Dict[str, Any]]]:
        out = []
        for it in items:
            rec = cache.load(model=model, condition=cond, item_id=it["window_id"])
            if not rec or not rec.get("pred_label"):
                return None
            out.append(rec)
        return out

    results: Dict[str, Any] = {
        "sturman_32_slice_ids": [w["window_id"] for w in st_slice],
        "calms21_32_slice_ids": [w["window_id"] for w in c_slice],
        "sturman_32_comparisons": {},
        "calms21_32_comparisons": {},
    }

    for key, c_obj, mdl, cond in [
        (
            "gemini_4_neon_medium_zeroshot",
            cache_st,
            "gemini-4-neon-medium",
            "zeroshot_dualview",
        ),
        (
            "gemini_4_neon_low_zeroshot",
            cache_new,
            "gemini-4-neon-low",
            "sturman_zeroshot_32",
        ),
    ]:
        recs = _load(c_obj, mdl, cond, st_slice)
        if recs:
            results["sturman_32_comparisons"][key] = _summarize_records(
                st_slice, recs, sturman_mod.CLASSES
            )

    for key, c_obj, mdl, cond in [
        (
            "gemini_4_neon_medium_zeroshot_fullcage",
            cache_c,
            "gemini-4-neon-medium",
            "zeroshot",
        ),
        (
            "gemini_4_neon_medium_zeroshot_zoomed_posefree",
            cache_new,
            "gemini-4-neon-medium",
            "calms21_zeroshot_zoomed_32",
        ),
        (
            "gemini_4_neon_medium_telemetry",
            cache_c,
            "gemini-4-neon-medium",
            "telemetry",
        ),
        (
            "gemini_4_neon_low_telemetry",
            cache_new,
            "gemini-4-neon-low",
            "calms21_telemetry_32",
        ),
        (
            "claude_opus_5_5_high_telemetry",
            cache_new,
            "claude-opus-5-5-high",
            "calms21_telemetry_32",
        ),
    ]:
        recs = _load(c_obj, mdl, cond, c_slice)
        if recs:
            results["calms21_32_comparisons"][key] = _summarize_records(
                c_slice, recs, calms_mod.CLASSES
            )

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print("\n=== CROSS-MODEL, FAST-TIER & ZOOMED-CALMS21 ABLATIONS (N=64) ===")
    for sec in ["sturman_32_comparisons", "calms21_32_comparisons"]:
        print(f"\n-- {sec} --")
        for k, v in results[sec].items():
            print(
                f"  {k:46s}: Acc={v['accuracy_pct']:5.1f}% | MF1={v['macro_f1']:.4f} | "
                f"lat={v['mean_latency_s']:4.1f}s | think={v['mean_thinking_tokens']:6.1f} | "
                f"AUROC_t={v['uncertainty_audit']['thinking_tokens']['auroc']} "
                f"AUROC_c={v['uncertainty_audit']['self_conf_1_minus_c']['auroc']} | "
                f"cls={v['per_class_f1']}"
            )
    print(f"\nSaved: {OUT_JSON}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--run-vlm", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.prepare:
        prepare_zoom_grids()
    if args.run_vlm:
        run_vlm_ablations(args.workers)
    if args.evaluate:
        evaluate_all()


if __name__ == "__main__":
    main()
