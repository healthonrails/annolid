#!/usr/bin/env python3
"""Benchmark coat-identical multi-mouse identity tracking on maDLC Tri-Mouse.

Dataset: Lauer et al. (Nature Methods, 2022) Tri-Mouse (Zenodo 5851157) —
3 coat-identical wild-type dark mice (`mus1`, `mus2`, `mus3`) across 8 video
sequences (112 human-labeled frames, including dense consecutive close-contact
interactions in `videocompressed11short` [38 consecutive frames, dt<=5] and
`videocompressed06short` [11 frames, dt=2..14]).

Evaluates FIVE transparent identity-tracking regimes with zero hidden baselines:
  1. Single-frame ROI Luminance Re-ID (Frame-0 template matching; direct analogue
     of CalMS21 black-vs-white 3-line luminance Re-ID).
  2. Single-frame 16-bin Grayscale Histogram Re-ID (Frame-0 template matching).
  3. REAL Frame-0-Seeded Neural Cutie VOS (`CutieEngine` with Annolid compact
     `cutie-sam3-bodyparts.pth`, seeded ONCE on the first frame of each dense
     sequence and propagated autonomously with ZERO per-frame GT resets!).
  4. REAL Frame-0-Seeded Unsupervised Foreground-Blob + Hungarian Centroid
     Tracker (seeded ONCE on Frame 0, then tracks dark-mouse connected-component
     / distance-watershed blobs purely from raw pixels with ZERO GT resets!).
  5. Oracle Per-Frame GT-Keypoint Centroid Hungarian (explicit upper bound
     assuming an oracle detector that provides error-free centroids every frame).

Also computes empirical CalMS21 (`mouse083`) black-vs-white ROI luminance Re-ID
accuracy (global & close-contact) and Cohen's d directly from raw video frames so
downstream figures load 100% of metrics dynamically from JSON.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import torch

from annolid.segmentation.cutie_vos.engine import CutieEngine
from annolid.segmentation.cutie_vos.interactive_utils import (
    image_to_torch,
    resize_frame_for_inference,
    torch_prob_to_numpy_mask,
)
from annolid.services.vlm_benchmark_kit import wilson_ci

TRI_DIR = Path(
    "output/open_datasets/madlc_trimouse/trimice-dlc-2021-06-22/labeled-data"
)
CUTIE_WEIGHTS = Path(
    "output/cutie_sam3_bodyparts_eval/release_assets/cutie-sam3-bodyparts.pth"
)
OUT_JSON = Path("output/beyond_point_clicking_bench/madlc_trimouse_identity_audit.json")
INDIVIDUALS = ["mus1", "mus2", "mus3"]
BODY_PARTS = [
    "snout",
    "leftear",
    "rightear",
    "shoulder",
    "spine1",
    "spine2",
    "spine3",
    "spine4",
    "tailbase",
]


def _parse_frame_num(img_path: str) -> int:
    stem = Path(img_path).stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    return int(digits) if digits else 0


def _extract_gt_points(
    df: pd.DataFrame, img_rel: str
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Return per-mouse valid body-part points and centroids for one frame."""
    pts_by_m: Dict[str, np.ndarray] = {}
    cent_by_m: Dict[str, np.ndarray] = {}
    for m in INDIVIDUALS:
        cols = [bp for bp in BODY_PARTS if (m, bp, "x") in df.columns]
        arr = np.array(
            [
                [
                    float(df.loc[img_rel, (m, bp, "x")]),
                    float(df.loc[img_rel, (m, bp, "y")]),
                ]
                for bp in cols
            ],
            dtype=np.float64,
        )
        valid = np.all(np.isfinite(arr), axis=1)
        vpts = arr[valid]
        if len(vpts) >= 2:
            pts_by_m[m] = vpts
            cent_by_m[m] = np.mean(vpts, axis=0)
    return pts_by_m, cent_by_m


def _build_seed_index_mask(
    gray: np.ndarray, pts_by_m: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Build mutually exclusive Frame-0 indexed seed mask (1=mus1, 2=mus2, 3=mus3)."""
    h, w = gray.shape
    bg_med = float(np.median(gray))
    fg = (gray < bg_med - 22.0).astype(np.uint8)
    raw_masks: Dict[str, np.ndarray] = {}
    dist_maps: Dict[str, np.ndarray] = {}
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    for m in INDIVIDUALS:
        pts = pts_by_m[m]
        m_img = np.zeros((h, w), dtype=np.uint8)
        hull = cv2.convexHull(np.round(pts).astype(np.int32))
        cv2.fillConvexPoly(m_img, hull, 1)
        m_img = cv2.dilate(m_img, kernel, iterations=1)
        body = (m_img & fg).astype(np.uint8)
        if int(body.sum()) < 30:
            body = m_img
        raw_masks[m] = body
        # Distance to closest GT body keypoint resolves any overlapping seed pixel cleanly
        kp_canvas = np.ones((h, w), dtype=np.uint8)
        for px, py in pts:
            ix = max(0, min(w - 1, int(round(px))))
            iy = max(0, min(h - 1, int(round(py))))
            kp_canvas[iy, ix] = 0
        dist_maps[m] = cv2.distanceTransform(kp_canvas, cv2.DIST_L2, 3)

    idx_mask = np.zeros((h, w), dtype=np.uint8)
    union = (raw_masks["mus1"] | raw_masks["mus2"] | raw_masks["mus3"]) > 0
    stacked_d = np.stack([dist_maps[m] for m in INDIVIDUALS], axis=0)
    nearest_id = np.argmin(stacked_d, axis=0) + 1
    idx_mask[union] = nearest_id[union].astype(np.uint8)
    return idx_mask, raw_masks


def _score_predicted_masks_against_gt(
    pred_idx_mask: np.ndarray,
    pts_by_m: Dict[str, np.ndarray],
    cent_by_m: Dict[str, np.ndarray],
    gt_masks: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Score Cutie predicted object masks {1,2,3} directly against GT mice {mus1,mus2,mus3}.

    Uses two rigorous metrics:
      - `direct_kp_vote_ok`: for each GT mouse m (id=1..3), count how many of its
        visible body keypoints fall inside predicted mask m (or nearest predicted
        mask centroid if none fall directly on mask pixels); NO post-hoc Hungarian!
      - `hungarian_1to1_id_ok`: optimal 1-to-1 assignment by keypoint-in-mask
        overlap + centroid proximity, measuring whether predicted ID == GT ID.
      - `mean_iou`: mean pixel IoU between predicted mask m and GT body mask m.
    """
    h, w = pred_idx_mask.shape
    pred_centroids: Dict[int, Optional[np.ndarray]] = {}
    for oid in (1, 2, 3):
        ys, xs = np.where(pred_idx_mask == oid)
        if len(xs) >= 10:
            pred_centroids[oid] = np.array([float(xs.mean()), float(ys.mean())])
        else:
            pred_centroids[oid] = None

    # Build 3x3 keypoint hit matrix + centroid cost matrix
    hit_mat = np.zeros((3, 3), dtype=np.float64)
    dist_mat = np.full((3, 3), 1e4, dtype=np.float64)
    ious: List[float] = []
    direct_ok = 0

    for i, m in enumerate(INDIVIDUALS):
        pts = pts_by_m[m]
        gt_id = i + 1
        counts = {1: 0, 2: 0, 3: 0}
        for px, py in pts:
            ix = max(0, min(w - 1, int(round(px))))
            iy = max(0, min(h - 1, int(round(py))))
            val = int(pred_idx_mask[iy, ix])
            if val in counts:
                counts[val] += 1
        for j, oid in enumerate((1, 2, 3)):
            hit_mat[i, j] = counts[oid] / max(1.0, float(len(pts)))
            if pred_centroids[oid] is not None:
                dist_mat[i, j] = float(
                    np.linalg.norm(cent_by_m[m] - pred_centroids[oid])
                )
        # Direct ID prediction for GT mouse m (strictest — no global permutation rescue!)
        if max(counts.values()) > 0:
            pred_id_for_m = max(counts.keys(), key=lambda k: counts[k])
            if pred_id_for_m == gt_id:
                direct_ok += 1
        elif pred_centroids[gt_id] is not None and dist_mat[i, gt_id - 1] < 80.0:
            nearest = int(np.argmin(dist_mat[i])) + 1
            if nearest == gt_id:
                direct_ok += 1

        pm = pred_idx_mask == gt_id
        gm = gt_masks[m] > 0
        inter = float(np.sum(pm & gm))
        union = float(np.sum(pm | gm))
        ious.append(inter / union if union > 0 else 0.0)

    # 1-to-1 matching between predicted IDs and GT mice (STRICT gate: non-empty mask + overlap/proximity!)
    cost = -hit_mat + 0.0005 * dist_mat
    r_idx, c_idx = linear_sum_assignment(cost)
    matched_id_ok = 0
    assigned_map: Dict[str, Optional[int]] = {}
    for r, c in zip(r_idx, c_idx):
        oid = int(c + 1)
        valid_match = pred_centroids[oid] is not None and (
            hit_mat[r, c] > 0.0 or dist_mat[r, c] < 80.0
        )
        assigned_map[INDIVIDUALS[r]] = oid if valid_match else None
        if valid_match and r == c:
            matched_id_ok += 1
    return {
        "direct_kp_vote_ok": direct_ok,
        "matched_1to1_id_ok": matched_id_ok,
        "mean_iou": float(np.mean(ious)),
        "assigned_pred_for_gt": assigned_map,
    }


def _extract_unsupervised_3_blobs(
    gray: np.ndarray, bg_gray: np.ndarray, prev_centroids: np.ndarray
) -> np.ndarray:
    """Unsupervised pixel-level dark-mouse blob detector (ZERO GT keypoints!).

    Extracts dark foreground components (`bg - gray > thr`). When 2 or 3 mice
    touch and merge into fewer than 3 connected components, splits merged blobs
    via Euclidean k-means / distance peaks without any ground-truth information.
    """
    diff = np.clip(bg_gray.astype(np.int16) - gray.astype(np.int16), 0, 255).astype(
        np.uint8
    )
    thr = max(24, int(np.percentile(diff, 97.5)))
    fg = (diff >= thr).astype(np.uint8) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)
    num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(fg)
    # Keep components with realistic mouse area (>= 120 px)
    comps = [
        (int(stats[i, cv2.CC_STAT_AREA]), i, centroids[i].astype(np.float64))
        for i in range(1, num_l)
        if stats[i, cv2.CC_STAT_AREA] >= 120
    ]
    comps.sort(key=lambda t: t[0], reverse=True)
    if len(comps) >= 3:
        # Take top 3 largest foreground mouse blobs
        return np.stack([c[2] for c in comps[:3]], axis=0)

    # Merged close-contact blob(s): run unsupervised k-means (k=3) on foreground pixels!
    ys, xs = np.where(fg > 0)
    if len(xs) < 30:
        return prev_centroids.copy()
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _compact, _lbl, centers = cv2.kmeans(
        pts, 3, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    return centers.astype(np.float64)


def _run_real_sequential_tracking_clip(
    clip_name: str,
    seq: List[
        Tuple[
            int,
            str,
            np.ndarray,
            np.ndarray,
            Dict[str, np.ndarray],
            Dict[str, np.ndarray],
        ]
    ],
    engine: CutieEngine,
) -> Dict[str, Any]:
    """Run REAL Frame-0-seeded sequential Cutie VOS + unsupervised blob tracker (ZERO GT resets!)."""
    if len(seq) < 2:
        return {}

    bg_gray = np.median(np.stack([f[3] for f in seq], axis=0), axis=0).astype(np.uint8)

    # Seed ONCE on frame 0 of this contiguous clip!
    f0_num, _rel0, bgr0, gray0, pts0, cent0 = seq[0]
    seed_mask, _gt_m0 = _build_seed_index_mask(gray0, pts0)
    engine.reset_inference_core()
    max_internal_size = int(getattr(engine.cfg, "max_internal_size", 480) or 480)

    rgb0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2RGB)
    out_size = tuple(rgb0.shape[:2])
    fr0_inf = resize_frame_for_inference(rgb0, max_internal_size)
    fr0_t = image_to_torch(fr0_inf, device=engine.device)
    mask0_t = torch.from_numpy(np.ascontiguousarray(seed_mask))

    t_cutie_start = time.monotonic()
    with torch.inference_mode():
        _ = engine.inference_core.step(
            fr0_t,
            mask0_t,
            objects=[1, 2, 3],
            idx_mask=True,
            force_permanent=True,
            return_index_mask=True,
            output_size=out_size,
        )

    # Unsupervised blob tracker state (seeded ONCE on Frame 0, ZERO GT resets!)
    blob_prev_cent = np.stack([cent0[m] for m in INDIVIDUALS], axis=0)
    # Oracle GT-keypoint centroid Hungarian state (upper bound, reset to GT every step)
    oracle_prev_cent = np.stack([cent0[m] for m in INDIVIDUALS], axis=0)

    cutie_direct_ok = 0
    cutie_1to1_ok = 0
    cutie_idsw = 0
    prev_cutie_assign: Optional[Dict[str, int]] = None
    cutie_ious: List[float] = []

    blob_ok = 0
    blob_idsw = 0
    prev_blob_assign: Optional[Dict[str, int]] = None

    oracle_cent_ok = 0

    close_cutie_direct_ok = 0
    close_cutie_1to1_ok = 0
    close_blob_ok = 0
    close_oracle_ok = 0
    close_total = 0

    total_inst = 0
    frame_logs: List[Dict[str, Any]] = []

    for step_idx in range(1, len(seq)):
        fnum, _rel, bgr, gray, pts_m, cent_m = seq[step_idx]
        dt = fnum - seq[step_idx - 1][0]
        _gt_idx_m, gt_masks = _build_seed_index_mask(gray, pts_m)
        gt_cents = np.stack([cent_m[m] for m in INDIVIDUALS], axis=0)
        min_pair_dist = min(
            float(np.linalg.norm(gt_cents[a] - gt_cents[b]))
            for a in range(3)
            for b in range(a + 1, 3)
        )
        is_close = min_pair_dist < 110.0

        # A. REAL Neural Cutie VOS autonomous propagation (ZERO GT reset!)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fr_inf = resize_frame_for_inference(rgb, max_internal_size)
        fr_t = image_to_torch(fr_inf, device=engine.device)
        with torch.inference_mode():
            pred_t = engine.inference_core.step(
                fr_t,
                return_index_mask=True,
                output_size=out_size,
            )
        pred_mask = torch_prob_to_numpy_mask(pred_t)
        c_eval = _score_predicted_masks_against_gt(pred_mask, pts_m, cent_m, gt_masks)
        cutie_direct_ok += c_eval["direct_kp_vote_ok"]
        cutie_1to1_ok += c_eval["matched_1to1_id_ok"]
        cutie_ious.append(c_eval["mean_iou"])
        cur_c_assign = c_eval["assigned_pred_for_gt"]
        if prev_cutie_assign is not None:
            cutie_idsw += sum(
                1
                for m in INDIVIDUALS
                if cur_c_assign[m] is not None
                and prev_cutie_assign[m] is not None
                and cur_c_assign[m] != prev_cutie_assign[m]
            )
        prev_cutie_assign = {
            m: (
                cur_c_assign[m]
                if cur_c_assign[m] is not None
                else (prev_cutie_assign[m] if prev_cutie_assign else None)
            )
            for m in INDIVIDUALS
        }

        # B. REAL Unsupervised Foreground-Blob + Hungarian Centroid Tracker (ZERO GT reset!)
        det_cents = _extract_unsupervised_3_blobs(gray, bg_gray, blob_prev_cent)
        # Match tracked IDs (prev frame) -> current unsupervised detections
        c_track = np.linalg.norm(
            blob_prev_cent[:, None, :] - det_cents[None, :, :], axis=-1
        )
        r_t, c_t = linear_sum_assignment(c_track)
        next_blob_cent = np.zeros_like(blob_prev_cent)
        for r, c in zip(r_t, c_t):
            next_blob_cent[r] = det_cents[c]
        blob_prev_cent = next_blob_cent
        # Evaluate tracked blob IDs against GT mice via 1-to-1 proximity matching
        c_eval_b = np.linalg.norm(
            gt_cents[:, None, :] - blob_prev_cent[None, :, :], axis=-1
        )
        rb, cb = linear_sum_assignment(c_eval_b)
        b_ok = int(sum(1 for r, c in zip(rb, cb) if r == c))
        blob_ok += b_ok
        cur_b_assign = {INDIVIDUALS[r]: int(c + 1) for r, c in zip(rb, cb)}
        if prev_blob_assign is not None:
            blob_idsw += sum(
                1 for m in INDIVIDUALS if cur_b_assign[m] != prev_blob_assign[m]
            )
        prev_blob_assign = cur_b_assign

        # C. Oracle GT-Keypoint Centroid Hungarian (explicit upper bound!)
        c_ora = np.linalg.norm(
            gt_cents[:, None, :] - oracle_prev_cent[None, :, :], axis=-1
        )
        ro, co = linear_sum_assignment(c_ora)
        o_ok = int(sum(1 for r, c in zip(ro, co) if r == c))
        oracle_cent_ok += o_ok
        oracle_prev_cent = gt_cents

        total_inst += 3
        if is_close:
            close_cutie_direct_ok += c_eval["direct_kp_vote_ok"]
            close_cutie_1to1_ok += c_eval["matched_1to1_id_ok"]
            close_blob_ok += b_ok
            close_oracle_ok += o_ok
            close_total += 3

        frame_logs.append(
            {
                "frame": fnum,
                "dt": dt,
                "min_pair_dist_px": round(min_pair_dist, 1),
                "cutie_direct_ok_of_3": c_eval["direct_kp_vote_ok"],
                "cutie_1to1_ok_of_3": c_eval["matched_1to1_id_ok"],
                "cutie_mean_iou": round(c_eval["mean_iou"], 3),
                "unsupervised_blob_ok_of_3": b_ok,
                "oracle_gt_centroid_ok_of_3": o_ok,
            }
        )

    cutie_dt = time.monotonic() - t_cutie_start
    cutie_fps = len(seq) / max(1e-6, cutie_dt)
    return {
        "sequence": clip_name,
        "seed_frame": f0_num,
        "end_frame": seq[-1][0],
        "n_propagated_frames": len(seq) - 1,
        "n_instance_assignments": total_inst,
        "n_close_contact_frames": close_total // 3,
        "n_close_contact_assignments": close_total,
        "cutie_device": str(engine.device),
        "cutie_fps": round(cutie_fps, 2),
        "cutie_direct_kp_ok": cutie_direct_ok,
        "cutie_1to1_ok": cutie_1to1_ok,
        "cutie_idsw": cutie_idsw,
        "cutie_mean_iou": round(float(np.mean(cutie_ious)), 4),
        "cutie_direct_acc_pct": round(100.0 * cutie_direct_ok / max(1, total_inst), 2),
        "cutie_1to1_acc_pct": round(100.0 * cutie_1to1_ok / max(1, total_inst), 2),
        "unsupervised_blob_ok": blob_ok,
        "unsupervised_blob_idsw": blob_idsw,
        "unsupervised_blob_acc_pct": round(100.0 * blob_ok / max(1, total_inst), 2),
        "oracle_gt_centroid_ok": oracle_cent_ok,
        "oracle_gt_centroid_acc_pct": round(
            100.0 * oracle_cent_ok / max(1, total_inst), 2
        ),
        "close_contact": {
            "cutie_direct_ok": close_cutie_direct_ok,
            "cutie_1to1_ok": close_cutie_1to1_ok,
            "unsupervised_blob_ok": close_blob_ok,
            "oracle_gt_centroid_ok": close_oracle_ok,
            "total": close_total,
            "cutie_direct_acc_pct": round(
                100.0 * close_cutie_direct_ok / max(1, close_total), 2
            ),
            "cutie_1to1_acc_pct": round(
                100.0 * close_cutie_1to1_ok / max(1, close_total), 2
            ),
            "unsupervised_blob_acc_pct": round(
                100.0 * close_blob_ok / max(1, close_total), 2
            ),
            "oracle_gt_centroid_acc_pct": round(
                100.0 * close_oracle_ok / max(1, close_total), 2
            ),
        },
        "frame_logs": frame_logs,
    }


def _compute_calms21_luminance_reid() -> Dict[str, Any]:
    """Empirically compute CalMS21 mouse083 black-vs-white ROI luminance Re-ID & Cohen's d."""
    calms_vid = Path(
        "output/videos/calms21_fastpose_cutie_pose_id_demo/work/source/mouse083_task1_annotator1.mp4"
    )
    calms_gt = Path("output/open_datasets/calms21/calms21_task1_test.json")
    if not (calms_vid.is_file() and calms_gt.is_file()):
        return {}
    cdata = json.loads(calms_gt.read_text())["annotator-id_0"][
        "task1/test/mouse083_task1_annotator1"
    ]
    kps = np.asarray(cdata["keypoints"], dtype=np.float64)  # (T, 2, 2, 7)
    cap = cv2.VideoCapture(str(calms_vid))
    res_lums, int_lums = [], []
    all_ok, all_tot = 0, 0
    cc_ok, cc_tot = 0, 0
    for fidx in range(0, min(len(kps), 4880), 5):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        lums = []
        cents = []
        for midx in (0, 1):
            xs = kps[fidx, midx, 0, :]
            ys = kps[fidx, midx, 1, :]
            cx, cy = int(round(float(np.mean(xs)))), int(round(float(np.mean(ys))))
            cents.append(np.array([cx, cy], dtype=np.float64))
            patch = gray[
                max(0, cy - 18) : min(h, cy + 18), max(0, cx - 18) : min(w, cx + 18)
            ]
            lums.append(float(np.mean(patch)) if patch.size > 0 else float("nan"))
        if not (np.isfinite(lums[0]) and np.isfinite(lums[1])):
            continue
        res_lums.append(lums[0])
        int_lums.append(lums[1])
        # Simple 3-line luminance Re-ID rule: darker mouse = resident (0), brighter = intruder (1)
        is_correct = 1 if lums[0] < lums[1] else 0
        all_ok += is_correct
        all_tot += 1
        if float(np.linalg.norm(cents[0] - cents[1])) < 110.0:
            cc_ok += is_correct
            cc_tot += 1
    cap.release()
    v1, v2 = np.asarray(res_lums), np.asarray(int_lums)
    sp = float(np.sqrt(0.5 * (np.var(v1, ddof=1) + np.var(v2, ddof=1)))) + 1e-6
    return {
        "resident_black_mean_gray": round(float(np.mean(v1)), 2),
        "resident_black_std_gray": round(float(np.std(v1)), 2),
        "intruder_white_mean_gray": round(float(np.mean(v2)), 2),
        "intruder_white_std_gray": round(float(np.std(v2)), 2),
        "cohens_d_black_vs_white": round(abs(float(np.mean(v1) - np.mean(v2))) / sp, 3),
        "n_sampled_frames": all_tot,
        "global_luminance_reid_acc_pct": round(100.0 * all_ok / max(1, all_tot), 2),
        "close_contact_n_frames": cc_tot,
        "close_contact_luminance_reid_acc_pct": round(
            100.0 * cc_ok / max(1, cc_tot), 2
        ),
    }


def main() -> None:
    seq_dirs = sorted(p for p in TRI_DIR.iterdir() if p.is_dir())
    all_luminances: Dict[str, List[float]] = {m: [] for m in INDIVIDUALS}

    lum_correct, lum_total = 0, 0
    hist_correct, hist_total = 0, 0
    dense_lum_correct, dense_lum_total = 0, 0
    close_lum_correct, close_lum_total = 0, 0
    per_seq_appearance: Dict[str, Any] = {}

    for sdir in seq_dirs:
        csv_path = sdir / "CollectedData_dlc.csv"
        if not csv_path.is_file():
            continue
        df = pd.read_csv(csv_path, header=[1, 2, 3], index_col=0)
        rows = sorted(df.index.tolist(), key=_parse_frame_num)

        ref_lum: Dict[str, float] = {}
        ref_hist: Dict[str, np.ndarray] = {}
        prev_fnum: Optional[int] = None
        seq_lum_ok, seq_lum_tot, seq_frames = 0, 0, 0

        for img_rel in rows:
            img_p = sdir / Path(img_rel).name
            if not img_p.is_file():
                continue
            gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            pts_by_m, cent_by_m = _extract_gt_points(df, img_rel)
            if len(pts_by_m) < 3:
                continue
            fnum = _parse_frame_num(img_rel)
            _idx_m, raw_masks = _build_seed_index_mask(gray, pts_by_m)
            lums: Dict[str, float] = {}
            hists: Dict[str, np.ndarray] = {}
            for m in INDIVIDUALS:
                vals = gray[raw_masks[m] > 0].astype(np.float64)
                lums[m] = float(np.mean(vals))
                h, _ = np.histogram(vals, bins=16, range=(0, 256), density=True)
                hists[m] = h.astype(np.float64)
                all_luminances[m].append(lums[m])
            seq_frames += 1

            if not ref_lum:
                ref_lum = dict(lums)
                ref_hist = dict(hists)
                prev_fnum = fnum
                continue

            cost_l = np.array(
                [
                    [abs(lums[m1] - ref_lum[m2]) for m2 in INDIVIDUALS]
                    for m1 in INDIVIDUALS
                ]
            )
            cost_h = np.array(
                [
                    [
                        float(np.sum(np.abs(hists[m1] - ref_hist[m2])))
                        for m2 in INDIVIDUALS
                    ]
                    for m1 in INDIVIDUALS
                ]
            )
            rl, cl = linear_sum_assignment(cost_l)
            ok_l = int(sum(1 for r, c in zip(rl, cl) if r == c))
            rh, ch = linear_sum_assignment(cost_h)
            ok_h = int(sum(1 for r, c in zip(rh, ch) if r == c))

            lum_correct += ok_l
            lum_total += 3
            hist_correct += ok_h
            hist_total += 3
            seq_lum_ok += ok_l
            seq_lum_tot += 3

            dt = fnum - (prev_fnum if prev_fnum is not None else fnum)
            min_d = min(
                float(
                    np.linalg.norm(
                        cent_by_m[INDIVIDUALS[a]] - cent_by_m[INDIVIDUALS[b]]
                    )
                )
                for a in range(3)
                for b in range(a + 1, 3)
            )
            if (
                sdir.name in {"videocompressed11short", "videocompressed06short"}
                and dt <= 14
            ):
                dense_lum_correct += ok_l
                dense_lum_total += 3
                if min_d < 110.0:
                    close_lum_correct += ok_l
                    close_lum_total += 3
            prev_fnum = fnum

        per_seq_appearance[sdir.name] = {
            "frames_with_3_mice": seq_frames,
            "luminance_reid_acc_pct": round(
                100.0 * seq_lum_ok / max(1, seq_lum_tot), 2
            ),
        }

    # Run REAL Frame-0-seeded Neural Cutie VOS + Unsupervised Foreground-Blob Tracker (ZERO GT resets!)
    # Split labeled sequences into contiguous video clips wherever dt > 20 frames
    # (videocompressed11short has a 314-frame unrendered gap between frame 66 and 380).
    assert CUTIE_WEIGHTS.is_file(), f"Missing local Cutie checkpoint: {CUTIE_WEIGHTS}"
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    engine = CutieEngine(device=dev, model_weights_path=str(CUTIE_WEIGHTS))
    seq_tracking: Dict[str, Any] = {}
    for target_seq in ["videocompressed11short", "videocompressed06short"]:
        sdir = TRI_DIR / target_seq
        df = pd.read_csv(sdir / "CollectedData_dlc.csv", header=[1, 2, 3], index_col=0)
        rows = sorted(df.index.tolist(), key=_parse_frame_num)
        valid_frames = []
        for img_rel in rows:
            img_p = sdir / Path(img_rel).name
            if not img_p.is_file():
                continue
            bgr = cv2.imread(str(img_p))
            if bgr is None:
                continue
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            pts_by_m, cent_by_m = _extract_gt_points(df, img_rel)
            if len(pts_by_m) == 3:
                valid_frames.append(
                    (_parse_frame_num(img_rel), img_rel, bgr, gray, pts_by_m, cent_by_m)
                )
        clips: List[List[Any]] = []
        for item in valid_frames:
            if not clips or (item[0] - clips[-1][-1][0]) > 20:
                clips.append([item])
            else:
                clips[-1].append(item)
        for ci, clip in enumerate(clips):
            if len(clip) < 2:
                continue
            cname = f"{target_seq}_clip{ci + 1}_f{clip[0][0]}_f{clip[-1][0]}"
            seq_tracking[cname] = _run_real_sequential_tracking_clip(
                cname, clip, engine
            )
    engine.cleanup()

    # Aggregate real sequential tracking across BOTH dense sequences (0 GT resets!)
    tot_n = sum(v["n_instance_assignments"] for v in seq_tracking.values())
    tot_c_dir = sum(v["cutie_direct_kp_ok"] for v in seq_tracking.values())
    tot_c_1to1 = sum(v["cutie_1to1_ok"] for v in seq_tracking.values())
    tot_c_idsw = sum(v["cutie_idsw"] for v in seq_tracking.values())
    tot_b_ok = sum(v["unsupervised_blob_ok"] for v in seq_tracking.values())
    tot_b_idsw = sum(v["unsupervised_blob_idsw"] for v in seq_tracking.values())
    tot_o_ok = sum(v["oracle_gt_centroid_ok"] for v in seq_tracking.values())

    cc_n = sum(v["close_contact"]["total"] for v in seq_tracking.values())
    cc_c_dir = sum(v["close_contact"]["cutie_direct_ok"] for v in seq_tracking.values())
    cc_c_1to1 = sum(v["close_contact"]["cutie_1to1_ok"] for v in seq_tracking.values())
    cc_b_ok = sum(
        v["close_contact"]["unsupervised_blob_ok"] for v in seq_tracking.values()
    )
    cc_o_ok = sum(
        v["close_contact"]["oracle_gt_centroid_ok"] for v in seq_tracking.values()
    )

    lum_stats = {
        m: {
            "mean_gray_0_255": round(float(np.mean(all_luminances[m])), 2),
            "std_gray_0_255": round(float(np.std(all_luminances[m])), 2),
            "n_instances": len(all_luminances[m]),
        }
        for m in INDIVIDUALS
    }
    cohens_d = {}
    for a in range(3):
        for b in range(a + 1, 3):
            m1, m2 = INDIVIDUALS[a], INDIVIDUALS[b]
            v1, v2 = np.asarray(all_luminances[m1]), np.asarray(all_luminances[m2])
            sp = float(np.sqrt(0.5 * (np.var(v1, ddof=1) + np.var(v2, ddof=1)))) + 1e-6
            cohens_d[f"{m1}_vs_{m2}"] = round(
                abs(float(np.mean(v1) - np.mean(v2))) / sp, 3
            )

    calms_contrast = _compute_calms21_luminance_reid()

    # Strip bulky frame_logs from top-level summary but keep counts & metrics crystal clear
    per_seq_clean = {
        k: {mk: mv for mk, mv in v.items() if mk != "frame_logs"}
        for k, v in seq_tracking.items()
    }

    result = {
        "dataset": "maDLC Tri-Mouse (Lauer et al., Nature Methods 2022, Zenodo 5851157)",
        "chance_baseline_3_mice_pct": 33.33,
        "coat_luminance_stats": lum_stats,
        "coat_luminance_cohens_d": cohens_d,
        "max_coat_cohens_d_trimouse": max(cohens_d.values()),
        "calms21_black_vs_white_contrast": calms_contrast,
        "all_sequences_appearance_reid": {
            "n_instance_assignments": lum_total,
            "roi_luminance_reid_acc_pct": round(
                100.0 * lum_correct / max(1, lum_total), 2
            ),
            "roi_luminance_reid_ci95": [
                round(100 * x, 2) for x in wilson_ci(lum_correct, lum_total)
            ],
            "intensity_histogram_reid_acc_pct": round(
                100.0 * hist_correct / max(1, hist_total), 2
            ),
            "intensity_histogram_reid_ci95": [
                round(100 * x, 2) for x in wilson_ci(hist_correct, hist_total)
            ],
        },
        "real_frame0_sequential_tracking_no_gt_reset": {
            "sequences": list(seq_tracking.keys()),
            "cutie_checkpoint": str(CUTIE_WEIGHTS),
            "cutie_device": dev,
            "mean_cutie_fps": round(
                float(np.mean([v["cutie_fps"] for v in seq_tracking.values()])), 2
            ),
            "n_propagated_frames": sum(
                v["n_propagated_frames"] for v in seq_tracking.values()
            ),
            "n_instance_assignments": tot_n,
            "roi_luminance_reid_acc_pct": round(
                100.0 * dense_lum_correct / max(1, dense_lum_total), 2
            ),
            "roi_luminance_reid_ci95": [
                round(100 * x, 2) for x in wilson_ci(dense_lum_correct, dense_lum_total)
            ],
            "unsupervised_blob_hungarian_acc_pct": round(
                100.0 * tot_b_ok / max(1, tot_n), 2
            ),
            "unsupervised_blob_hungarian_ci95": [
                round(100 * x, 2) for x in wilson_ci(tot_b_ok, tot_n)
            ],
            "unsupervised_blob_idsw": tot_b_idsw,
            "neural_cutie_vos_direct_kp_acc_pct": round(
                100.0 * tot_c_dir / max(1, tot_n), 2
            ),
            "neural_cutie_vos_direct_kp_ci95": [
                round(100 * x, 2) for x in wilson_ci(tot_c_dir, tot_n)
            ],
            "neural_cutie_vos_1to1_acc_pct": round(
                100.0 * tot_c_1to1 / max(1, tot_n), 2
            ),
            "neural_cutie_vos_1to1_ci95": [
                round(100 * x, 2) for x in wilson_ci(tot_c_1to1, tot_n)
            ],
            "neural_cutie_vos_idsw": tot_c_idsw,
            "oracle_gt_centroid_hungarian_upper_bound_acc_pct": round(
                100.0 * tot_o_ok / max(1, tot_n), 2
            ),
        },
        "close_contact_subset_dist_lt_110px": {
            "n_frames": cc_n // 3,
            "n_instance_assignments": cc_n,
            "roi_luminance_reid_acc_pct": round(
                100.0 * close_lum_correct / max(1, close_lum_total), 2
            ),
            "roi_luminance_reid_ci95": [
                round(100 * x, 2) for x in wilson_ci(close_lum_correct, close_lum_total)
            ],
            "unsupervised_blob_hungarian_acc_pct": round(
                100.0 * cc_b_ok / max(1, cc_n), 2
            ),
            "unsupervised_blob_hungarian_ci95": [
                round(100 * x, 2) for x in wilson_ci(cc_b_ok, cc_n)
            ],
            "neural_cutie_vos_direct_kp_acc_pct": round(
                100.0 * cc_c_dir / max(1, cc_n), 2
            ),
            "neural_cutie_vos_direct_kp_ci95": [
                round(100 * x, 2) for x in wilson_ci(cc_c_dir, cc_n)
            ],
            "neural_cutie_vos_1to1_acc_pct": round(100.0 * cc_c_1to1 / max(1, cc_n), 2),
            "neural_cutie_vos_1to1_ci95": [
                round(100 * x, 2) for x in wilson_ci(cc_c_1to1, cc_n)
            ],
            "oracle_gt_centroid_hungarian_upper_bound_acc_pct": round(
                100.0 * cc_o_ok / max(1, cc_n), 2
            ),
        },
        "per_sequence_real_tracking": per_seq_clean,
        "per_sequence_appearance": per_seq_appearance,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2))
    print("\n=== maDLC TRI-MOUSE REAL FRAME-0 NEURAL CUTIE VOS IDENTITY AUDIT ===")
    print(
        f"Tri-Mouse Coat Luminance Cohen's d: {cohens_d} (max={max(cohens_d.values())})"
    )
    print(f"CalMS21 Black-vs-White Contrast: {calms_contrast}")
    print(
        f"All 8 Sequences Appearance Re-ID (n={lum_total}): "
        f"Luminance={result['all_sequences_appearance_reid']['roi_luminance_reid_acc_pct']}% | "
        f"Histogram={result['all_sequences_appearance_reid']['intensity_histogram_reid_acc_pct']}%"
    )
    seq_r = result["real_frame0_sequential_tracking_no_gt_reset"]
    print(
        f"REAL Sequential Tracking (0 GT resets, n={tot_n}, Cutie {seq_r['mean_cutie_fps']} FPS on {dev}):\n"
        f"  Luminance Re-ID        : {seq_r['roi_luminance_reid_acc_pct']}%\n"
        f"  Unsup Blob + Hungarian : {seq_r['unsupervised_blob_hungarian_acc_pct']}% (IDSW={tot_b_idsw})\n"
        f"  Neural Cutie VOS (dir) : {seq_r['neural_cutie_vos_direct_kp_acc_pct']}% | 1-to-1: {seq_r['neural_cutie_vos_1to1_acc_pct']}% (IDSW={tot_c_idsw})\n"
        f"  Oracle GT Centroid UB  : {seq_r['oracle_gt_centroid_hungarian_upper_bound_acc_pct']}%"
    )
    cc_r = result["close_contact_subset_dist_lt_110px"]
    print(
        f"Close-Contact (<110px, n={cc_n}): "
        f"Lum={cc_r['roi_luminance_reid_acc_pct']}% | "
        f"Blob={cc_r['unsupervised_blob_hungarian_acc_pct']}% | "
        f"Cutie(dir)={cc_r['neural_cutie_vos_direct_kp_acc_pct']}% | "
        f"Cutie(1to1)={cc_r['neural_cutie_vos_1to1_acc_pct']}% | "
        f"OracleCent={cc_r['oracle_gt_centroid_hungarian_upper_bound_acc_pct']}%"
    )
    print(f"Per-seq Cutie details: {json.dumps(per_seq_clean, indent=2)}")
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
