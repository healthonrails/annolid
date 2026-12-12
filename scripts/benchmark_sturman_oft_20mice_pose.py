#!/usr/bin/env python3
"""Benchmark Sturman et al. (2020) 20-mouse, 3-human-rater Open Field Test.

Quantifies:
1. Exact Human-to-Human inter-rater agreement (Furkan, Jin, Oliver) across all
   20 mice (~300,000 frames; 5,518 annotated bouts) for Supported rearing,
   Unsupported rearing, Grooming, and Other.
2. Controlled Coordinate Bottleneck (Delta_ctx) dissection under strict
   Leave-One-Mouse-Out (20-fold LOMO) AND Leave-One-Camera-Out (4-fold LOCO
   across CAM01-CAM04) comparing:
   - Egocentric 13-KP mouse pose only (zero arena coordinates)
   - Uncalibrated raw pixel 13-KP mouse pose (camera-frame coordinates)
   - Arena-calibrated 13+5-KP pose (+ manual tl/tr/bl/br/centre maze corners)
3. Exports a clean, stratified 3-rater-consensus evaluation table of 1-second
   windows across the 8 video mice (OFT_12, 14, 16, 38, 39, 51, 52, 54) for
   downstream visual (ResNet-18, VLM, and VLM->Student distillation) benchmarks.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score, f1_score

from annolid.services.vlm_benchmark_kit import (
    compute_cluster_bootstrap_ci,
    paired_cluster_bootstrap_delta,
    paired_cluster_sign_flip_p,
)

OFT_DIR = Path("output/open_datasets/sturman_oft")
OUT_JSON = Path("output/beyond_point_clicking_bench/sturman_oft_20mice_pose_audit.json")
WINDOWS_JSON = Path("output/beyond_point_clicking_bench/sturman_oft_8mice_windows.json")

CLASSES = ["Other", "Supported", "Unsupported", "Grooming"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
RATERS = ["Furkan", "Jin", "Oliver"]
FPS = 25.0
MOUSE_PARTS = [
    "nose",
    "headcentre",
    "neck",
    "earl",
    "earr",
    "bodycentre",
    "bcl",
    "bcr",
    "hipl",
    "hipr",
    "tailbase",
    "tailcentre",
    "tailtip",
]
MAZE_PARTS = ["tl", "tr", "bl", "br", "centre"]
VIDEO_MICE = [
    "OFT_12",
    "OFT_14",
    "OFT_16",
    "OFT_38",
    "OFT_39",
    "OFT_51",
    "OFT_52",
    "OFT_54",
]


def _camera_from_dlc_name(dlc_name: str) -> str:
    m = re.match(r"^\d+_(\d+)_A_", dlc_name)
    return f"CAM{m.group(1)}" if m else "CAM00"


def _load_human_labels() -> Tuple[
    Dict[str, str], Dict[str, Dict[str, List[Tuple[float, float, str]]]]
]:
    dlc_map: Dict[str, str] = {}
    bouts: Dict[str, Dict[str, List[Tuple[float, float, str]]]] = {}
    with (OFT_DIR / "AllLabDataOFT_final.csv").open() as f:
        for r in csv.DictReader(f, delimiter=";"):
            mid = r["ID"]
            dlc_map[mid] = r["DLCFile"]
            exp = r["Experimenter"]
            btype = r["type"]
            if btype not in CLASS_TO_IDX:
                continue
            try:
                t0 = float(r["from"])
                t1 = float(r["to"])
            except ValueError:
                continue
            bouts.setdefault(mid, {e: [] for e in RATERS})
            bouts[mid].setdefault(exp, []).append((t0, t1, btype))
    return dlc_map, bouts


def _rasterize_rater_labels(
    n_frames: int,
    mouse_bouts: Dict[str, List[Tuple[float, float, str]]],
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Rasterize frame-level labels per rater + 2-of-3 consensus + agreement mask."""
    per_rater: Dict[str, np.ndarray] = {}
    for exp in RATERS:
        arr = np.zeros(n_frames, dtype=np.int8)
        for t0, t1, btype in mouse_bouts.get(exp, []):
            f0 = max(0, int(round(t0 * FPS)))
            f1 = min(n_frames, int(round(t1 * FPS)) + 1)
            arr[f0:f1] = CLASS_TO_IDX[btype]
        per_rater[exp] = arr

    stack = np.stack([per_rater[e] for e in RATERS], axis=0)  # (3, T)
    # 2-of-3 majority vote (if all 3 disagree -> 0 Other, agreement=1)
    consensus = np.zeros(n_frames, dtype=np.int8)
    agree_count = np.ones(n_frames, dtype=np.int8)
    for c in range(len(CLASSES)):
        votes = np.sum(stack == c, axis=0)
        mask = votes >= 2
        consensus[mask] = c
        agree_count[mask] = np.maximum(agree_count[mask], votes[mask])
    return per_rater, consensus, agree_count


def _extract_window_features(
    dlc_path: Path,
    window_centers: np.ndarray,
    half_win: int = 12,
) -> Dict[str, np.ndarray]:
    """Extract 3 cleanly separated pose feature sets for each 1-s window."""
    df = pd.read_csv(dlc_path, header=[1, 2], index_col=0)
    n_frames = len(df)
    # Load mouse keypoints (T, 13, 3)
    kp = np.zeros((n_frames, len(MOUSE_PARTS), 3), dtype=np.float32)
    for i, p in enumerate(MOUSE_PARTS):
        kp[:, i, 0] = df[(p, "x")].to_numpy(dtype=np.float32)
        kp[:, i, 1] = df[(p, "y")].to_numpy(dtype=np.float32)
        kp[:, i, 2] = df[(p, "likelihood")].to_numpy(dtype=np.float32)

    # Static median arena corners (high-likelihood frames) for Arena-Calibrated Pose
    corners: Dict[str, np.ndarray] = {}
    for mp in MAZE_PARTS:
        xs = df[(mp, "x")].to_numpy(dtype=np.float32)
        ys = df[(mp, "y")].to_numpy(dtype=np.float32)
        lk = df[(mp, "likelihood")].to_numpy(dtype=np.float32)
        good = lk > 0.8
        if np.sum(good) < 20:
            good = lk > 0.2
        corners[mp] = np.array(
            [float(np.median(xs[good])), float(np.median(ys[good]))],
            dtype=np.float32,
        )

    # Compute arena homography/normalized (u, v) in [0, 1]^2 using tl, tr, bl, br
    x_min = 0.5 * (corners["tl"][0] + corners["bl"][0])
    x_max = 0.5 * (corners["tr"][0] + corners["br"][0])
    y_min = 0.5 * (corners["tl"][1] + corners["tr"][1])
    y_max = 0.5 * (corners["bl"][1] + corners["br"][1])
    arena_w = max(1.0, x_max - x_min)
    arena_h = max(1.0, y_max - y_min)
    arena_scale = 0.5 * (arena_w + arena_h)

    # Smooth / interpolate low-likelihood mouse keypoints lightly
    xy = kp[:, :, :2].copy()
    conf = kp[:, :, 2]

    # Body-frame (egocentric) coordinates per frame:
    # Origin = bodycentre (idx 5), x-axis = tailbase (10) -> neck (2)
    bc = xy[:, 5, :]
    neck = xy[:, 2, :]
    tb = xy[:, 10, :]
    nose = xy[:, 0, :]
    hc = xy[:, 1, :]
    earl = xy[:, 3, :]
    earr = xy[:, 4, :]
    bcl = xy[:, 6, :]
    bcr = xy[:, 7, :]
    hipl = xy[:, 8, :]
    hipr = xy[:, 9, :]

    axis = neck - tb
    body_len = np.linalg.norm(axis, axis=1) + 1e-5
    ang = np.arctan2(axis[:, 1], axis[:, 0])
    cos_a = np.cos(-ang)
    sin_a = np.sin(-ang)

    # Rotate all 13 mouse keypoints into egocentric frame (translation + rotation invariant!)
    rel = xy - bc[:, None, :]
    ego_x = rel[:, :, 0] * cos_a[:, None] - rel[:, :, 1] * sin_a[:, None]
    ego_y = rel[:, :, 0] * sin_a[:, None] + rel[:, :, 1] * cos_a[:, None]

    # Kinematic invariants per frame (100% egocentric!)
    nose_tb_dist = np.linalg.norm(nose - tb, axis=1)
    nose_bc_dist = np.linalg.norm(nose - bc, axis=1)
    ear_width = np.linalg.norm(earl - earr, axis=1)
    body_width = np.linalg.norm(bcl - bcr, axis=1)
    hip_width = np.linalg.norm(hipl - hipr, axis=1)
    aspect_ratio = nose_tb_dist / (body_width + 1e-4)
    head_len = np.linalg.norm(nose - neck, axis=1)
    head_ang = np.arctan2(nose[:, 1] - neck[:, 1], nose[:, 0] - neck[:, 0])
    head_turn = np.abs(np.arctan2(np.sin(head_ang - ang), np.cos(head_ang - ang)))

    # Frame-to-frame speeds (translation invariant)
    bc_speed = np.zeros(n_frames, dtype=np.float32)
    bc_speed[1:] = np.linalg.norm(np.diff(bc, axis=0), axis=1)
    nose_speed = np.zeros(n_frames, dtype=np.float32)
    nose_speed[1:] = np.linalg.norm(np.diff(nose, axis=0), axis=1)
    ang_speed = np.zeros(n_frames, dtype=np.float32)
    d_ang = np.diff(ang)
    ang_speed[1:] = np.abs(np.arctan2(np.sin(d_ang), np.cos(d_ang)))
    mean_conf = np.mean(conf[:, :11], axis=1)
    nose_conf = conf[:, 0]

    # Arena-calibrated wall distances (ONLY available if Maze corners are annotated!)
    nose_u = (nose[:, 0] - x_min) / arena_w
    nose_v = (nose[:, 1] - y_min) / arena_h
    bc_u = (bc[:, 0] - x_min) / arena_w
    bc_v = (bc[:, 1] - y_min) / arena_h
    nose_wall_dist = np.minimum.reduce([nose_u, 1.0 - nose_u, nose_v, 1.0 - nose_v])
    bc_wall_dist = np.minimum.reduce([bc_u, 1.0 - bc_u, bc_v, 1.0 - bc_v])
    head_closer_to_wall = bc_wall_dist - nose_wall_dist
    dist_centre = np.hypot(bc_u - 0.5, bc_v - 0.5)
    # Also wall-aligned bearing: does the mouse point toward the nearest wall?
    dx_wall = np.where(nose_u < 0.5, -1.0, 1.0)
    dy_wall = np.where(nose_v < 0.5, -1.0, 1.0)
    near_x = np.minimum(nose_u, 1.0 - nose_u) < np.minimum(nose_v, 1.0 - nose_v)
    wall_nx = np.where(near_x, dx_wall, 0.0)
    wall_ny = np.where(near_x, 0.0, dy_wall)
    heading_ux = axis[:, 0] / body_len
    heading_uy = axis[:, 1] / body_len
    facing_wall_cos = heading_ux * wall_nx + heading_uy * wall_ny

    ego_feats: List[np.ndarray] = []
    pixel_feats: List[np.ndarray] = []
    arena_feats: List[np.ndarray] = []

    for c in window_centers:
        f0 = max(0, int(c) - half_win)
        f1 = min(n_frames, int(c) + half_win + 1)
        sl = slice(f0, f1)

        # Egocentric summary (mean, std, min, max, delta of invariant features + egocentric keypoints)
        scalars = [
            body_len[sl],
            nose_tb_dist[sl],
            nose_bc_dist[sl],
            ear_width[sl],
            body_width[sl],
            hip_width[sl],
            aspect_ratio[sl],
            head_len[sl],
            head_turn[sl],
            bc_speed[sl],
            nose_speed[sl],
            ang_speed[sl],
            mean_conf[sl],
            nose_conf[sl],
        ]
        ef: List[float] = []
        for s in scalars:
            ef.extend(
                [
                    float(np.mean(s)),
                    float(np.std(s)),
                    float(np.percentile(s, 10)),
                    float(np.percentile(s, 90)),
                ]
            )
        # Add mean/std of egocentric coords for key bodyparts (nose, hc, neck, ears, body sides, hips, tailbase)
        for kidx in [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]:
            ef.extend(
                [
                    float(np.mean(ego_x[sl, kidx])),
                    float(np.std(ego_x[sl, kidx])),
                    float(np.mean(ego_y[sl, kidx])),
                    float(np.std(ego_y[sl, kidx])),
                ]
            )
        ef_arr = np.asarray(ef, dtype=np.float32)
        ego_feats.append(ef_arr)

        # Uncalibrated pixel coordinates (raw x, y of nose & bodycentre — no arena corners!)
        pf = np.array(
            [
                float(np.mean(nose[sl, 0])),
                float(np.mean(nose[sl, 1])),
                float(np.mean(bc[sl, 0])),
                float(np.mean(bc[sl, 1])),
                float(np.mean(hc[sl, 0])),
                float(np.mean(hc[sl, 1])),
                float(np.std(nose[sl, 0])),
                float(np.std(nose[sl, 1])),
                float(np.mean(np.cos(ang[sl]))),
                float(np.mean(np.sin(ang[sl]))),
            ],
            dtype=np.float32,
        )
        pixel_feats.append(np.concatenate([ef_arr, pf]))

        # Arena-calibrated features (+5 manual Maze corner points -> wall distances!)
        af = np.array(
            [
                float(np.mean(nose_wall_dist[sl])),
                float(np.min(nose_wall_dist[sl])),
                float(np.max(nose_wall_dist[sl])),
                float(np.std(nose_wall_dist[sl])),
                float(np.mean(bc_wall_dist[sl])),
                float(np.min(bc_wall_dist[sl])),
                float(np.mean(head_closer_to_wall[sl])),
                float(np.mean(dist_centre[sl])),
                float(np.mean(facing_wall_cos[sl])),
                float(np.max(facing_wall_cos[sl])),
                float(np.mean(nose_u[sl])),
                float(np.mean(nose_v[sl])),
                float(np.mean(bc_u[sl])),
                float(np.mean(bc_v[sl])),
                float(np.mean(body_len[sl]) / arena_scale),
                float(np.mean(nose_tb_dist[sl]) / arena_scale),
            ],
            dtype=np.float32,
        )
        arena_feats.append(np.concatenate([ef_arr, af]))

    return {
        "egocentric_pose": np.vstack(ego_feats),
        "uncalibrated_pixel_pose": np.vstack(pixel_feats),
        "arena_calibrated_pose": np.vstack(arena_feats),
    }


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)
    )
    per_cls = f1_score(
        y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0
    )
    beh_f1 = float(
        np.mean(per_cls[1:])
    )  # mean F1 across the 3 active behaviors (S, U, G)
    acc = float(np.mean(y_true == y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred, labels=[0, 1, 2, 3]))
    # Supported vs Unsupported rearing confusion!
    rear_mask = np.isin(y_true, [1, 2])
    rear_acc = (
        float(np.mean(y_true[rear_mask] == y_pred[rear_mask]))
        if np.any(rear_mask)
        else 0.0
    )
    rear_f1 = (
        float(
            f1_score(
                y_true[rear_mask],
                y_pred[rear_mask],
                labels=[1, 2],
                average="macro",
                zero_division=0,
            )
        )
        if np.any(rear_mask)
        else 0.0
    )
    # Unfiltered rearing macro-F1 (penalizes false positives from Other/Grooming!)
    rear_unfiltered_f1 = float(0.5 * (per_cls[1] + per_cls[2]))
    return {
        "accuracy_pct": round(100.0 * acc, 2),
        "macro_f1": round(macro_f1, 4),
        "active_behavior_f1": round(beh_f1, 4),
        "cohen_kappa": round(kappa, 4),
        "rearing_supp_vs_unsupp_f1": round(rear_f1, 4),
        "rearing_unfiltered_f1": round(rear_unfiltered_f1, 4),
        "rearing_supp_vs_unsupp_acc_pct": round(100.0 * rear_acc, 2),
        "per_class_f1": {CLASSES[i]: round(float(per_cls[i]), 4) for i in range(4)},
    }


def _count_bouts(seq: np.ndarray, cls_idx: int) -> int:
    """Count contiguous runs of `cls_idx` in a 1-s window time series."""
    active = (seq == cls_idx).astype(np.int8)
    if len(active) == 0:
        return 0
    return int(active[0] + np.sum((active[1:] == 1) & (active[:-1] == 0)))


def _ethological_endpoint_correlations(
    y_true: np.ndarray, y_pred: np.ndarray, mice_arr: np.ndarray, mice: List[str]
) -> Dict[str, Any]:
    """Per-mouse time-budget (%) and bout-count correlations across all 20 mice."""
    out: Dict[str, Any] = {}
    for cls_idx, cname in [(1, "Supported"), (2, "Unsupported"), (3, "Grooming")]:
        gt_tb, pr_tb = [], []
        gt_bc, pr_bc = [], []
        for mid in mice:
            mm = mice_arr == mid
            yt, yp = y_true[mm], y_pred[mm]
            gt_tb.append(100.0 * float(np.mean(yt == cls_idx)))
            pr_tb.append(100.0 * float(np.mean(yp == cls_idx)))
            gt_bc.append(float(_count_bouts(yt, cls_idx)))
            pr_bc.append(float(_count_bouts(yp, cls_idx)))
        r_tb, p_tb = pearsonr(gt_tb, pr_tb) if np.std(pr_tb) > 1e-9 else (0.0, 1.0)
        rho_tb, _ = spearmanr(gt_tb, pr_tb) if np.std(pr_tb) > 1e-9 else (0.0, 1.0)
        r_bc, p_bc = pearsonr(gt_bc, pr_bc) if np.std(pr_bc) > 1e-9 else (0.0, 1.0)
        rho_bc, _ = spearmanr(gt_bc, pr_bc) if np.std(pr_bc) > 1e-9 else (0.0, 1.0)
        out[cname] = {
            "time_budget_pearson_r": round(float(r_tb), 4),
            "time_budget_pearson_p": round(float(p_tb), 6),
            "time_budget_spearman_rho": round(float(rho_tb), 4),
            "time_budget_mae_pp": round(
                float(np.mean(np.abs(np.array(gt_tb) - np.array(pr_tb)))), 2
            ),
            "bout_count_pearson_r": round(float(r_bc), 4),
            "bout_count_pearson_p": round(float(p_bc), 6),
            "bout_count_spearman_rho": round(float(rho_bc), 4),
        }
    return out


def main() -> None:
    dlc_map, bouts = _load_human_labels()
    mice = sorted(dlc_map.keys(), key=lambda m: int(m.split("_")[1]))
    print(f"Loaded {len(mice)} Sturman OFT mice.")

    # 1. Exact frame-level Human-to-Human Inter-Rater Agreement across ALL 20 mice
    all_rater_frames: Dict[str, List[np.ndarray]] = {e: [] for e in RATERS}
    all_consensus_frames: List[np.ndarray] = []
    mouse_frame_stats: Dict[str, Any] = {}

    # Also build dense 1-s (stride=25 frames, center=12, 37, ...) non-overlapping window dataset across ALL 20 mice!
    win_X: Dict[str, List[np.ndarray]] = {
        "egocentric_pose": [],
        "uncalibrated_pixel_pose": [],
        "arena_calibrated_pose": [],
    }
    win_y: List[np.ndarray] = []
    win_rater_y: Dict[str, List[np.ndarray]] = {e: [] for e in RATERS}
    win_mouse: List[str] = []
    win_camera: List[str] = []
    win_center: List[int] = []
    win_agree: List[int] = []

    for mid in mice:
        dlc_path = OFT_DIR / "dlc_csvs" / dlc_map[mid]
        n_frames = sum(1 for _ in dlc_path.open()) - 3
        cam = _camera_from_dlc_name(dlc_map[mid])
        per_rater, consensus, agree_cnt = _rasterize_rater_labels(n_frames, bouts[mid])
        # Restrict strictly to active assay window [5s, 595s] (avoids experimenter hand at start/end)
        f_start, f_end = int(5 * FPS), min(n_frames - 15, int(595 * FPS))
        for e in RATERS:
            all_rater_frames[e].append(per_rater[e][f_start:f_end])
        all_consensus_frames.append(consensus[f_start:f_end])

        # Non-overlapping 1-second windows (stride=25 frames -> ~590 windows per mouse, ~11,800 total!)
        centers = np.arange(f_start + 12, f_end - 12, 25, dtype=int)
        feats = _extract_window_features(dlc_path, centers, half_win=12)
        # Window consensus label = mode of consensus frames in [c-12, c+12] (with priority to active behavior if >=40% of window!)
        w_y = np.zeros(len(centers), dtype=np.int8)
        w_ag = np.zeros(len(centers), dtype=np.int8)
        w_r: Dict[str, np.ndarray] = {
            e: np.zeros(len(centers), dtype=np.int8) for e in RATERS
        }
        for i, c in enumerate(centers):
            sl = slice(int(c) - 12, int(c) + 13)
            # Majority vote per rater in window
            r_votes = []
            for e in RATERS:
                vals, cnts = np.unique(per_rater[e][sl], return_counts=True)
                # Pick dominant label in window
                w_r[e][i] = vals[int(np.argmax(cnts))]
                r_votes.append(int(w_r[e][i]))
            # Consensus across the 3 raters on this 1-s window
            vals, cnts = np.unique(r_votes, return_counts=True)
            best_idx = int(np.argmax(cnts))
            if cnts[best_idx] >= 2:
                w_y[i] = int(vals[best_idx])
                w_ag[i] = int(cnts[best_idx])
            else:
                w_y[i] = 0
                w_ag[i] = 1

        for k in win_X:
            win_X[k].append(feats[k])
        win_y.append(w_y)
        for e in RATERS:
            win_rater_y[e].append(w_r[e])
        win_mouse.extend([mid] * len(centers))
        win_camera.extend([cam] * len(centers))
        win_center.extend([int(c) for c in centers])
        win_agree.extend([int(a) for a in w_ag])

        cnt_m = {CLASSES[c]: int(np.sum(w_y == c)) for c in range(4)}
        mouse_frame_stats[mid] = {
            "camera": cam,
            "n_frames_assay": int(f_end - f_start),
            "n_1s_windows": int(len(centers)),
            "window_class_counts": cnt_m,
        }

    # Concatenate all 20 mice!
    y_all = np.concatenate(win_y)
    mice_arr = np.asarray(win_mouse)
    cam_arr = np.asarray(win_camera)
    agree_arr = np.asarray(win_agree)
    center_arr = np.asarray(win_center)
    X_all = {k: np.vstack(v) for k, v in win_X.items()}
    rater_win_all = {e: np.concatenate(win_rater_y[e]) for e in RATERS}

    print(f"Total 1-s windows across 20 mice: {len(y_all)}")
    print(
        "Class counts (3-rater consensus):",
        {CLASSES[c]: int(np.sum(y_all == c)) for c in range(4)},
    )

    # Compute Pairwise Human-to-Human Inter-Rater Agreement (Frame-level AND 1-s Window-level!)
    frame_pairs = {}
    win_pairs = {}
    for i in range(len(RATERS)):
        for j in range(i + 1, len(RATERS)):
            r1, r2 = RATERS[i], RATERS[j]
            f1_vec = np.concatenate(all_rater_frames[r1])
            f2_vec = np.concatenate(all_rater_frames[r2])
            frame_pairs[f"{r1}_vs_{r2}"] = _compute_metrics(f1_vec, f2_vec)
            win_pairs[f"{r1}_vs_{r2}"] = _compute_metrics(
                rater_win_all[r1], rater_win_all[r2]
            )

    # Leave-One-Rater-Out (rater vs other-2 agreement windows) + Mean pairwise ceiling
    mean_pair_macro_f1 = float(np.mean([v["macro_f1"] for v in win_pairs.values()]))
    mean_pair_kappa = float(np.mean([v["cohen_kappa"] for v in win_pairs.values()]))
    mean_pair_rear_f1 = float(
        np.mean([v["rearing_supp_vs_unsupp_f1"] for v in win_pairs.values()])
    )
    mean_frame_macro_f1 = float(np.mean([v["macro_f1"] for v in frame_pairs.values()]))
    mean_frame_kappa = float(np.mean([v["cohen_kappa"] for v in frame_pairs.values()]))

    print(
        f"Human-to-Human Pairwise Ceiling (20 mice): "
        f"frame Macro-F1={mean_frame_macro_f1:.4f} (kappa={mean_frame_kappa:.4f}) | "
        f"1-s window Macro-F1={mean_pair_macro_f1:.4f} (kappa={mean_pair_kappa:.4f}, "
        f"Supp-vs-Unsupp F1={mean_pair_rear_f1:.4f})"
    )

    # 2. Strict 20-Fold Leave-One-Mouse-Out (LOMO) AND 4-Fold Leave-One-Camera-Out (LOCO) CV!
    cv_results: Dict[str, Any] = {}
    for split_name, group_arr in [
        ("LOMO_20mice", mice_arr),
        ("LOCO_4cameras", cam_arr),
    ]:
        uniq_groups = sorted(set(group_arr.tolist()))
        split_res: Dict[str, Any] = {}
        preds_by_feat: Dict[str, np.ndarray] = {}
        for feat_name in [
            "egocentric_pose",
            "uncalibrated_pixel_pose",
            "arena_calibrated_pose",
        ]:
            X = X_all[feat_name]
            oof_pred = np.zeros_like(y_all)
            for g in uniq_groups:
                tr = group_arr != g
                test_mask = group_arr == g
                clf = HistGradientBoostingClassifier(
                    max_iter=200,
                    max_depth=6,
                    learning_rate=0.06,
                    class_weight="balanced",
                    random_state=42,
                )
                clf.fit(X[tr], y_all[tr])
                oof_pred[test_mask] = clf.predict(X[test_mask])
            preds_by_feat[feat_name] = oof_pred
            metrics = _compute_metrics(y_all, oof_pred)
            # Per-mouse macro-F1 cluster bootstrap CI!
            per_mouse_f1 = {}
            per_mouse_rear_f1 = {}
            for mid in mice:
                mm = mice_arr == mid
                m_met = _compute_metrics(y_all[mm], oof_pred[mm])
                per_mouse_f1[mid] = [m_met["macro_f1"]]
                per_mouse_rear_f1[mid] = [m_met["rearing_supp_vs_unsupp_f1"]]
            metrics["per_mouse_macro_f1_ci95"] = compute_cluster_bootstrap_ci(
                per_mouse_f1, n_resamples=5000, seed=42
            )
            metrics["per_mouse_rear_f1_ci95"] = compute_cluster_bootstrap_ci(
                per_mouse_rear_f1, n_resamples=5000, seed=42
            )
            if split_name == "LOMO_20mice":
                metrics["ethological_endpoints_20mice"] = (
                    _ethological_endpoint_correlations(y_all, oof_pred, mice_arr, mice)
                )
            split_res[feat_name] = metrics
            print(
                f"  [{split_name}] {feat_name:24s}: "
                f"Macro-F1={metrics['macro_f1']:.4f} | "
                f"Supp={metrics['per_class_f1']['Supported']:.3f}, "
                f"Unsupp={metrics['per_class_f1']['Unsupported']:.3f}, "
                f"Groom={metrics['per_class_f1']['Grooming']:.3f} | "
                f"Supp-vs-Unsupp F1={metrics['rearing_supp_vs_unsupp_f1']:.4f}"
            )

        # Paired cluster bootstrap delta (Arena-Calibrated vs Egocentric Pose, and Arena vs Uncalibrated)
        pm_ego = {
            m: [
                _compute_metrics(
                    y_all[mice_arr == m],
                    preds_by_feat["egocentric_pose"][mice_arr == m],
                )["macro_f1"]
            ]
            for m in mice
        }
        pm_pix = {
            m: [
                _compute_metrics(
                    y_all[mice_arr == m],
                    preds_by_feat["uncalibrated_pixel_pose"][mice_arr == m],
                )["macro_f1"]
            ]
            for m in mice
        }
        pm_are = {
            m: [
                _compute_metrics(
                    y_all[mice_arr == m],
                    preds_by_feat["arena_calibrated_pose"][mice_arr == m],
                )["macro_f1"]
            ]
            for m in mice
        }
        pm_ego_r = {
            m: [
                _compute_metrics(
                    y_all[mice_arr == m],
                    preds_by_feat["egocentric_pose"][mice_arr == m],
                )["rearing_supp_vs_unsupp_f1"]
            ]
            for m in mice
        }
        pm_are_r = {
            m: [
                _compute_metrics(
                    y_all[mice_arr == m],
                    preds_by_feat["arena_calibrated_pose"][mice_arr == m],
                )["rearing_supp_vs_unsupp_f1"]
            ]
            for m in mice
        }
        pm_pix_r = {
            m: [
                _compute_metrics(
                    y_all[mice_arr == m],
                    preds_by_feat["uncalibrated_pixel_pose"][mice_arr == m],
                )["rearing_supp_vs_unsupp_f1"]
            ]
            for m in mice
        }
        split_res["paired_tests"] = {
            "arena_vs_egocentric_macro_f1": paired_cluster_bootstrap_delta(
                pm_are, pm_ego, n_resamples=10000, seed=42
            ),
            "arena_vs_egocentric_rearing_f1": paired_cluster_bootstrap_delta(
                pm_are_r, pm_ego_r, n_resamples=10000, seed=42
            ),
            "arena_vs_uncalibrated_macro_f1": paired_cluster_bootstrap_delta(
                pm_are, pm_pix, n_resamples=10000, seed=42
            ),
            "arena_vs_uncalibrated_rearing_f1": paired_cluster_bootstrap_delta(
                pm_are_r, pm_pix_r, n_resamples=10000, seed=42
            ),
        }
        if split_name == "LOCO_4cameras":
            # Camera-clustered inference matching the G=4 LOCO CV unit!
            cams = sorted(set(cam_arr.tolist()))
            pc_ego = {
                c: [
                    _compute_metrics(
                        y_all[cam_arr == c],
                        preds_by_feat["egocentric_pose"][cam_arr == c],
                    )["macro_f1"]
                ]
                for c in cams
            }
            pc_pix = {
                c: [
                    _compute_metrics(
                        y_all[cam_arr == c],
                        preds_by_feat["uncalibrated_pixel_pose"][cam_arr == c],
                    )["macro_f1"]
                ]
                for c in cams
            }
            pc_are = {
                c: [
                    _compute_metrics(
                        y_all[cam_arr == c],
                        preds_by_feat["arena_calibrated_pose"][cam_arr == c],
                    )["macro_f1"]
                ]
                for c in cams
            }
            pc_ego_r = {
                c: [
                    _compute_metrics(
                        y_all[cam_arr == c],
                        preds_by_feat["egocentric_pose"][cam_arr == c],
                    )["rearing_supp_vs_unsupp_f1"]
                ]
                for c in cams
            }
            pc_pix_r = {
                c: [
                    _compute_metrics(
                        y_all[cam_arr == c],
                        preds_by_feat["uncalibrated_pixel_pose"][cam_arr == c],
                    )["rearing_supp_vs_unsupp_f1"]
                ]
                for c in cams
            }
            pc_are_r = {
                c: [
                    _compute_metrics(
                        y_all[cam_arr == c],
                        preds_by_feat["arena_calibrated_pose"][cam_arr == c],
                    )["rearing_supp_vs_unsupp_f1"]
                ]
                for c in cams
            }
            split_res["paired_tests_camera_clustered_G4"] = {
                "arena_vs_egocentric_macro_f1": paired_cluster_bootstrap_delta(
                    pc_are, pc_ego, n_resamples=10000, seed=42
                ),
                "arena_vs_egocentric_rearing_f1": paired_cluster_bootstrap_delta(
                    pc_are_r, pc_ego_r, n_resamples=10000, seed=42
                ),
                "arena_vs_uncalibrated_macro_f1": paired_cluster_bootstrap_delta(
                    pc_are, pc_pix, n_resamples=10000, seed=42
                ),
                "arena_vs_uncalibrated_rearing_f1": paired_cluster_bootstrap_delta(
                    pc_are_r, pc_pix_r, n_resamples=10000, seed=42
                ),
                "exact_sign_flip_p_floor_G4": round(
                    paired_cluster_sign_flip_p(pc_are, pc_ego), 4
                ),
            }
        cv_results[split_name] = split_res

    # 3. Export stratified 8-mouse video benchmark (N = 192 windows: 24/mouse = 6 per class, preferring 3/3 consensus when available!)
    rng = np.random.default_rng(42)
    selected_windows: List[Dict[str, Any]] = []
    for mid in VIDEO_MICE:
        mm = np.where(mice_arr == mid)[0]
        for cls_idx, cls_name in enumerate(CLASSES):
            cands = mm[y_all[mm] == cls_idx]
            # Prefer unanimous 3/3 consensus, then 2/3 consensus, ensuring temporal spacing >= 50 frames (2s)
            cands_3 = cands[agree_arr[cands] == 3]
            cands_2 = cands[agree_arr[cands] == 2]
            rng.shuffle(cands_3)
            rng.shuffle(cands_2)
            ordered = np.concatenate([cands_3, cands_2])
            picked: List[int] = []
            for idx in ordered:
                c_f = int(center_arr[idx])
                if all(abs(c_f - int(center_arr[p])) >= 50 for p in picked):
                    picked.append(int(idx))
                if len(picked) == 6:
                    break
            # Relax spacing if Grooming has < 6 spaced bouts
            if len(picked) < 6:
                for idx in ordered:
                    if int(idx) not in picked:
                        picked.append(int(idx))
                    if len(picked) == 6:
                        break
            for idx in sorted(picked, key=lambda i: int(center_arr[i])):
                selected_windows.append(
                    {
                        "window_id": f"{mid}_f{int(center_arr[idx]):05d}",
                        "mouse_id": mid,
                        "camera": str(cam_arr[idx]),
                        "dlc_file": dlc_map[mid],
                        "center_frame": int(center_arr[idx]),
                        "time_s": round(int(center_arr[idx]) / FPS, 2),
                        "gt_label": cls_name,
                        "gt_idx": int(cls_idx),
                        "rater_agreement": int(agree_arr[idx]),
                        "raters": {
                            e: CLASSES[int(rater_win_all[e][idx])] for e in RATERS
                        },
                        "global_row_idx": int(idx),
                    }
                )

    print(
        f"Exported {len(selected_windows)} stratified 3-rater windows across {len(VIDEO_MICE)} video mice: "
        + str(
            {c: sum(1 for w in selected_windows if w["gt_label"] == c) for c in CLASSES}
        )
    )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "dataset": "Sturman et al. (2020) Open Field Test (20 mice, 3 human ethologists)",
                "n_mice": len(mice),
                "n_cameras": len(set(cam_arr.tolist())),
                "n_total_1s_windows": int(len(y_all)),
                "class_counts_1s_windows": {
                    CLASSES[c]: int(np.sum(y_all == c)) for c in range(4)
                },
                "human_inter_rater_frame_level": {
                    "pairwise": frame_pairs,
                    "mean_pairwise_macro_f1": round(mean_frame_macro_f1, 4),
                    "mean_pairwise_kappa": round(mean_frame_kappa, 4),
                },
                "human_inter_rater_1s_window_level": {
                    "pairwise": win_pairs,
                    "mean_pairwise_macro_f1": round(mean_pair_macro_f1, 4),
                    "mean_pairwise_kappa": round(mean_pair_kappa, 4),
                    "mean_pairwise_rearing_supp_vs_unsupp_f1": round(
                        mean_pair_rear_f1, 4
                    ),
                },
                "pose_coordinate_bottleneck_cv": cv_results,
                "per_mouse_summary": mouse_frame_stats,
            },
            indent=2,
        )
    )
    if not WINDOWS_JSON.is_file():
        WINDOWS_JSON.write_text(json.dumps(selected_windows, indent=2))
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
