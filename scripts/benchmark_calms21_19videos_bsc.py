#!/usr/bin/env python3
"""Empirical proof of the BSC Identity-Swap Distortion Theorem on ALL 19 official
CalMS21 Task 1 test videos (262,107 frames; official human ethologist labels:
attack, investigation, mount, other).

Also:
1. Evaluates real mouse083 trajectories (`raw_fastpose` with 38.7% contact swap vs
   `cutie_rescued` with 0.0% contact swap) directly against OFFICIAL CalMS21
   human ethologist labels (removing all teacher-proxy circularity!).
2. Sweeps empirical contact-conditional identity-swap rate eps_contact in
   [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50] across ALL 19 official test videos
   (Leave-One-Video-Out CV) and compares empirical Macro-F1 / attack / mount /
   investigation degradation directly against the theoretical BSC capacity curve
   1 - H_b(eps_contact).
3. Exports a stratified 5-video official-human-GT evaluation table (`N = 160`
   real 1-s windows across `mouse075`, `mouse079`, `mouse080`, `mouse083`,
   `mouse084`, balanced across all 4 official human behaviors!) for visual
   ResNet-18, Zero-Shot VLM, Telemetry VLM, and VLM->Student distillation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

from annolid.services.vlm_benchmark_kit import compute_cluster_bootstrap_ci

CALMS_JSON = Path("output/open_datasets/calms21/calms21_task1_test.json")
OUT_JSON = Path("output/beyond_point_clicking_bench/calms21_19videos_official_bsc.json")
WINDOWS_JSON = Path("output/beyond_point_clicking_bench/calms21_5videos_windows.json")

CLASSES = [
    "attack",
    "investigation",
    "mount",
    "other",
]  # matches CalMS21 vocab {0,1,2,3}
FIVE_VIDEOS = [
    "mouse075_task1_annotator1",
    "mouse079_task1_annotator1",
    "mouse080_task1_annotator1",
    "mouse083_task1_annotator1",
    "mouse084_task1_annotator1",
]
CONTACT_THRESH_PX = 140.0  # standard CalMS21 close-interaction radius


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _extract_pair_features(
    kps: np.ndarray,
    centers: np.ndarray,
    half_win: int = 15,
) -> np.ndarray:
    """Extract standard directed + symmetric social pose features from (T, 2, 2, 7) MARS KPs.

    MARS 7 keypoints: 0=nose, 1=left_ear, 2=right_ear, 3=neck, 4=left_hip, 5=right_hip, 6=tail_base.
    Note: Resident = index 0 (black), Intruder = index 1 (white).
    """
    t_len = kps.shape[0]
    # Reshape to (T, 2, 7, 2) -> (x, y)
    xy = np.transpose(kps, (0, 1, 3, 2)).astype(np.float32)
    r = xy[:, 0, :, :]  # resident (T, 7, 2)
    m = xy[:, 1, :, :]  # intruder (T, 7, 2)

    r_nose, r_tb = r[:, 0], r[:, 6]
    m_nose, m_tb = m[:, 0], m[:, 6]
    r_cent = np.mean(r, axis=1)
    m_cent = np.mean(m, axis=1)

    r_axis = r_nose - r_tb
    m_axis = m_nose - m_tb
    r_len = np.linalg.norm(r_axis, axis=1) + 1e-4
    m_len = np.linalg.norm(m_axis, axis=1) + 1e-4
    r_u = r_axis / r_len[:, None]
    m_u = m_axis / m_len[:, None]

    # Symmetric distances
    cent_dist = np.linalg.norm(r_cent - m_cent, axis=1)
    nose_nose = np.linalg.norm(r_nose - m_nose, axis=1)
    min_kp_dist = np.min(
        np.linalg.norm(r[:, :, None, :] - m[:, None, :, :], axis=-1), axis=(1, 2)
    )
    body_align_cos = np.sum(r_u * m_u, axis=1)

    # Directed Resident -> Intruder vs Intruder -> Resident geometry!
    # (THIS is what breaks under identity swaps!)
    r_nose_to_m_tb = np.linalg.norm(r_nose - m_tb, axis=1)
    m_nose_to_r_tb = np.linalg.norm(m_nose - r_tb, axis=1)
    r_nose_to_m_cent = np.linalg.norm(r_nose - m_cent, axis=1)
    m_nose_to_r_cent = np.linalg.norm(m_nose - r_cent, axis=1)
    r_tb_to_m_tb = np.linalg.norm(r_tb - m_tb, axis=1)

    vec_rm = (m_cent - r_cent) / (cent_dist[:, None] + 1e-4)
    vec_mr = -vec_rm
    r_facing_m = np.sum(r_u * vec_rm, axis=1)
    m_facing_r = np.sum(m_u * vec_mr, axis=1)

    # Directed kinematics (speeds + approach velocity)
    r_speed = np.zeros(t_len, dtype=np.float32)
    m_speed = np.zeros(t_len, dtype=np.float32)
    r_speed[1:] = np.linalg.norm(np.diff(r_cent, axis=0), axis=1)
    m_speed[1:] = np.linalg.norm(np.diff(m_cent, axis=0), axis=1)
    d_cent = np.zeros(t_len, dtype=np.float32)
    d_cent[1:] = np.diff(cent_dist)
    # Resident chasing intruder: resident moving toward intruder
    r_vel = np.zeros_like(r_cent)
    m_vel = np.zeros_like(m_cent)
    r_vel[1:] = np.diff(r_cent, axis=0)
    m_vel[1:] = np.diff(m_cent, axis=0)
    r_approach = np.sum(r_vel * vec_rm, axis=1)
    m_approach = np.sum(m_vel * vec_mr, axis=1)
    # Relative size/elongation ratio (changes during mounting / attack)
    len_ratio = r_len / m_len
    r_hip_w = np.linalg.norm(r[:, 4] - r[:, 5], axis=1)
    m_hip_w = np.linalg.norm(m[:, 4] - m[:, 5], axis=1)

    channels = [
        cent_dist,
        nose_nose,
        min_kp_dist,
        body_align_cos,
        r_nose_to_m_tb,
        m_nose_to_r_tb,
        r_nose_to_m_cent,
        m_nose_to_r_cent,
        r_tb_to_m_tb,
        r_facing_m,
        m_facing_r,
        r_speed,
        m_speed,
        r_speed - m_speed,
        d_cent,
        r_approach,
        m_approach,
        r_len,
        m_len,
        len_ratio,
        r_hip_w,
        m_hip_w,
    ]
    mat = np.stack(channels, axis=1)  # (T, C)

    feats = np.zeros((len(centers), mat.shape[1] * 4), dtype=np.float32)
    for i, c in enumerate(centers):
        f0 = max(0, int(c) - half_win)
        f1 = min(t_len, int(c) + half_win + 1)
        sub = mat[f0:f1]
        feats[i] = np.concatenate(
            [
                np.mean(sub, axis=0),
                np.std(sub, axis=0),
                np.percentile(sub, 10, axis=0),
                np.percentile(sub, 90, axis=0),
            ]
        )
    return feats


def _extract_symmetric_pair_features(
    kps: np.ndarray,
    centers: np.ndarray,
    half_win: int = 15,
) -> np.ndarray:
    """Extract strictly identity-invariant (swap-symmetric) pair pose features.

    Every channel is mathematically invariant under swapping mouse 0 <-> mouse 1,
    separating identity-free proximity/kinematics from directed asymmetry.
    """
    t_len = kps.shape[0]
    xy = np.transpose(kps, (0, 1, 3, 2)).astype(np.float32)
    r = xy[:, 0, :, :]
    m = xy[:, 1, :, :]

    r_nose, r_tb = r[:, 0], r[:, 6]
    m_nose, m_tb = m[:, 0], m[:, 6]
    r_cent = np.mean(r, axis=1)
    m_cent = np.mean(m, axis=1)

    r_axis = r_nose - r_tb
    m_axis = m_nose - m_tb
    r_len = np.linalg.norm(r_axis, axis=1) + 1e-4
    m_len = np.linalg.norm(m_axis, axis=1) + 1e-4
    r_u = r_axis / r_len[:, None]
    m_u = m_axis / m_len[:, None]

    cent_dist = np.linalg.norm(r_cent - m_cent, axis=1)
    nose_nose = np.linalg.norm(r_nose - m_nose, axis=1)
    min_kp_dist = np.min(
        np.linalg.norm(r[:, :, None, :] - m[:, None, :, :], axis=-1), axis=(1, 2)
    )
    body_align_cos = np.sum(r_u * m_u, axis=1)

    r_n_m_tb = np.linalg.norm(r_nose - m_tb, axis=1)
    m_n_r_tb = np.linalg.norm(m_nose - r_tb, axis=1)
    r_n_m_c = np.linalg.norm(r_nose - m_cent, axis=1)
    m_n_r_c = np.linalg.norm(m_nose - r_cent, axis=1)
    tb_tb = np.linalg.norm(r_tb - m_tb, axis=1)

    vec_rm = (m_cent - r_cent) / (cent_dist[:, None] + 1e-4)
    r_facing = np.sum(r_u * vec_rm, axis=1)
    m_facing = np.sum(m_u * (-vec_rm), axis=1)

    r_speed = np.zeros(t_len, dtype=np.float32)
    m_speed = np.zeros(t_len, dtype=np.float32)
    r_speed[1:] = np.linalg.norm(np.diff(r_cent, axis=0), axis=1)
    m_speed[1:] = np.linalg.norm(np.diff(m_cent, axis=0), axis=1)
    d_cent = np.zeros(t_len, dtype=np.float32)
    d_cent[1:] = np.diff(cent_dist)

    r_vel = np.zeros_like(r_cent)
    m_vel = np.zeros_like(m_cent)
    r_vel[1:] = np.diff(r_cent, axis=0)
    m_vel[1:] = np.diff(m_cent, axis=0)
    r_app = np.sum(r_vel * vec_rm, axis=1)
    m_app = np.sum(m_vel * (-vec_rm), axis=1)
    r_hip = np.linalg.norm(r[:, 4] - r[:, 5], axis=1)
    m_hip = np.linalg.norm(m[:, 4] - m[:, 5], axis=1)

    channels = [
        cent_dist,
        nose_nose,
        min_kp_dist,
        body_align_cos,
        np.minimum(r_n_m_tb, m_n_r_tb),
        np.maximum(r_n_m_tb, m_n_r_tb),
        np.minimum(r_n_m_c, m_n_r_c),
        np.maximum(r_n_m_c, m_n_r_c),
        tb_tb,
        r_facing + m_facing,
        np.abs(r_facing - m_facing),
        r_speed + m_speed,
        np.abs(r_speed - m_speed),
        d_cent,
        r_app + m_app,
        np.abs(r_app - m_app),
        r_len + m_len,
        np.abs(r_len - m_len),
        r_hip + m_hip,
    ]
    mat = np.stack(channels, axis=1)
    feats = np.zeros((len(centers), mat.shape[1] * 4), dtype=np.float32)
    for i, c in enumerate(centers):
        f0 = max(0, int(c) - half_win)
        f1 = min(t_len, int(c) + half_win + 1)
        sub = mat[f0:f1]
        feats[i] = np.concatenate(
            [
                np.mean(sub, axis=0),
                np.std(sub, axis=0),
                np.percentile(sub, 10, axis=0),
                np.percentile(sub, 90, axis=0),
            ]
        )
    return feats


_KP_ORDER_MARS = (
    "nose",
    "left_ear",
    "right_ear",
    "neck",
    "left_hip",
    "right_hip",
    "tail_base",
)
# CalMS21 official JSON stores left/right ears & hips with reversed image handedness
# relative to Annolid FastPose canonical anatomical left/right.
_ANNOLID_TO_CALMS_KP = {
    "nose": 0,
    "right_ear": 1,
    "left_ear": 2,
    "neck": 3,
    "right_hip": 4,
    "left_hip": 5,
    "tail_base": 6,
}


def _load_labelme_pose_dir_as_calms_kps(
    pose_dir: Path,
    n_frames: int,
    gt_kps: np.ndarray,
    semantic_ids: bool,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Load per-frame Annolid LabelMe pose JSONs into (T, 2, 2, 7) CalMS21 layout.

    For semantic Cutie-rescued predictions, maps ``resident`` -> slot 0 and
    ``intruder`` -> slot 1 directly. For raw FastPose (unlabeled track IDs
    ``mouse_0``, ``mouse_1``), computes one global session-level 1-to-1 track
    mapping (no per-frame oracle!). Missing keypoints are causally forward-filled
    from the last valid frame of that track.
    """
    frame_files = sorted(
        p for p in pose_dir.glob("mouse083_task1_annotator1_*.json") if p.is_file()
    )
    parsed: Dict[int, Dict[str, np.ndarray]] = {}
    track_names: set[str] = set()
    for fp in frame_files:
        digits = "".join(ch for ch in fp.stem.split("_")[-1] if ch.isdigit())
        if not digits:
            continue
        fi = int(digits)
        if fi >= n_frames:
            continue
        obj = json.loads(fp.read_text())
        per_inst: Dict[str, np.ndarray] = {}
        for sh in obj.get("shapes", []):
            pts = sh.get("points")
            if not pts:
                continue
            raw_lbl = str(sh.get("label") or "")
            inst = str(sh.get("instance_label") or "").strip()
            kp_name = str(sh.get("display_label") or "").strip()
            if not inst or not kp_name:
                # Parse e.g. 'mouse_1_left_ear' or 'resident_tail_base'
                matched_kp = None
                for ck in _KP_ORDER_MARS:
                    if raw_lbl.endswith(f"_{ck}"):
                        matched_kp = ck
                        inst = raw_lbl[: -(len(ck) + 1)]
                        break
                if matched_kp is None:
                    continue
                kp_name = matched_kp
            if kp_name not in _ANNOLID_TO_CALMS_KP:
                continue
            kidx = _ANNOLID_TO_CALMS_KP[kp_name]
            if inst not in per_inst:
                per_inst[inst] = np.full((2, 7), np.nan, dtype=np.float32)
            per_inst[inst][0, kidx] = float(pts[0][0])
            per_inst[inst][1, kidx] = float(pts[0][1])
            track_names.add(inst)
        if per_inst:
            parsed[fi] = per_inst

    gt_xy = np.transpose(gt_kps, (0, 1, 3, 2))
    gt_c0 = np.mean(gt_xy[:, 0], axis=1)
    gt_c1 = np.mean(gt_xy[:, 1], axis=1)

    if semantic_ids:
        slot_names = ("resident", "intruder")
    else:
        # Global 1-to-1 track assignment across the entire video (standard MOT alignment)
        cands = sorted(track_names)[:2]
        if len(cands) < 2:
            raise ValueError(f"Expected >=2 tracks in {pose_dir}, found {cands}")
        t0, t1 = cands[0], cands[1]
        d_01, d_10 = 0.0, 0.0
        for fi, pmap in parsed.items():
            if t0 in pmap and t1 in pmap:
                c0 = np.nanmean(pmap[t0], axis=1)
                c1 = np.nanmean(pmap[t1], axis=1)
                if np.all(np.isfinite(c0)) and np.all(np.isfinite(c1)):
                    d_01 += float(
                        np.linalg.norm(c0 - gt_c0[fi]) + np.linalg.norm(c1 - gt_c1[fi])
                    )
                    d_10 += float(
                        np.linalg.norm(c0 - gt_c1[fi]) + np.linalg.norm(c1 - gt_c0[fi])
                    )
        slot_names = (t0, t1) if d_01 <= d_10 else (t1, t0)

    out = np.full((n_frames, 2, 2, 7), np.nan, dtype=np.float32)
    detected_both = 0
    swapped_all = 0
    swapped_contact = 0
    contact_detected = 0
    gt_cdist = np.linalg.norm(gt_c0 - gt_c1, axis=1)

    for fi in range(n_frames):
        pmap = parsed.get(fi, {})
        has_both = True
        for s_idx, sname in enumerate(slot_names):
            if sname in pmap:
                out[fi, s_idx] = pmap[sname]
            else:
                has_both = False
        if has_both:
            c0 = np.nanmean(out[fi, 0], axis=1)
            c1 = np.nanmean(out[fi, 1], axis=1)
            if np.all(np.isfinite(c0)) and np.all(np.isfinite(c1)):
                detected_both += 1
                d_same = float(
                    np.linalg.norm(c0 - gt_c0[fi]) + np.linalg.norm(c1 - gt_c1[fi])
                )
                d_swap = float(
                    np.linalg.norm(c0 - gt_c1[fi]) + np.linalg.norm(c1 - gt_c0[fi])
                )
                is_sw = d_swap + 15.0 < d_same
                if is_sw:
                    swapped_all += 1
                if gt_cdist[fi] < CONTACT_THRESH_PX:
                    contact_detected += 1
                    if is_sw:
                        swapped_contact += 1

    # Causal forward-fill (then backward-fill only for Frame 0 if missing) — zero GT peeking!
    for s_idx in (0, 1):
        for ax in (0, 1):
            for k in range(7):
                col = out[:, s_idx, ax, k]
                valid = np.where(np.isfinite(col))[0]
                if len(valid) == 0:
                    col[:] = 0.0
                else:
                    col[: valid[0]] = col[valid[0]]
                    last = col[valid[0]]
                    for fi in range(valid[0] + 1, n_frames):
                        if np.isfinite(col[fi]):
                            last = col[fi]
                        else:
                            col[fi] = last

    stats = {
        "n_frames_parsed": len(parsed),
        "both_detected_pct": round(100.0 * detected_both / max(1, n_frames), 2),
        "overall_swapped_pct": round(100.0 * swapped_all / max(1, detected_both), 2),
        "contact_swapped_pct": round(
            100.0 * swapped_contact / max(1, contact_detected), 2
        ),
    }
    return out, stats


def _inject_contact_swaps(
    kps: np.ndarray, eps_contact: float, seed: int
) -> Tuple[np.ndarray, float]:
    """Simulate realistic contact-conditional identity swaps (rate eps_contact when cent_dist < 140px)."""
    if eps_contact <= 0.0:
        return kps.copy(), 0.0
    rng = np.random.default_rng(seed)
    out = kps.copy()
    xy = np.transpose(kps, (0, 1, 3, 2))
    cent_dist = np.linalg.norm(
        np.mean(xy[:, 0], axis=1) - np.mean(xy[:, 1], axis=1), axis=1
    )
    contact = cent_dist < CONTACT_THRESH_PX
    # Persistent swap segments during contact bouts (realistic tracker swap dynamics: flip state on bout entry / jitter)
    swap_mask = np.zeros(len(kps), dtype=bool)
    # Chunk into 15-frame (~0.5s) micro-bouts inside contact so swaps distort kinematics realistically
    for start in range(0, len(kps), 15):
        end = min(len(kps), start + 15)
        if np.mean(contact[start:end]) >= 0.5 and rng.random() < eps_contact:
            swap_mask[start:end] = True
    out[swap_mask, 0], out[swap_mask, 1] = kps[swap_mask, 1], kps[swap_mask, 0]
    realized = float(np.mean(swap_mask[contact])) if np.any(contact) else 0.0
    return out, realized


def main() -> None:
    data = json.loads(CALMS_JSON.read_text())["annotator-id_0"]
    vid_keys = sorted(data.keys())
    print(f"Loaded {len(vid_keys)} official CalMS21 Task 1 test videos.")

    # Build dense 1-s (stride=30 frames, 30 fps) dataset across ALL 19 videos (~8,700 windows!)
    kps_by_vid: Dict[str, np.ndarray] = {}
    centers_by_vid: Dict[str, np.ndarray] = {}
    y_by_vid: Dict[str, np.ndarray] = {}
    contact_by_vid: Dict[str, np.ndarray] = {}

    for vk in vid_keys:
        vd = data[vk]
        ann = np.asarray(vd["annotations"], dtype=np.int8)
        kps = np.asarray(vd["keypoints"], dtype=np.float32)
        n = len(ann)
        centers = np.arange(15, n - 15, 30, dtype=int)
        # Window ground truth = mode over [c-15, c+15]
        wy = np.zeros(len(centers), dtype=np.int8)
        xy = np.transpose(kps, (0, 1, 3, 2))
        cdist = np.linalg.norm(
            np.mean(xy[:, 0], axis=1) - np.mean(xy[:, 1], axis=1), axis=1
        )
        wc = np.zeros(len(centers), dtype=bool)
        for i, c in enumerate(centers):
            sl = slice(int(c) - 15, int(c) + 16)
            vals, cnts = np.unique(ann[sl], return_counts=True)
            wy[i] = vals[int(np.argmax(cnts))]
            wc[i] = float(np.mean(cdist[sl])) < CONTACT_THRESH_PX
        short_name = vk.split("/")[-1]
        kps_by_vid[short_name] = kps
        centers_by_vid[short_name] = centers
        y_by_vid[short_name] = wy
        contact_by_vid[short_name] = wc

    short_vids = sorted(kps_by_vid.keys())
    # Precompute clean features for all 19 videos
    clean_X_by_vid = {
        v: _extract_pair_features(kps_by_vid[v], centers_by_vid[v]) for v in short_vids
    }
    y_all = np.concatenate([y_by_vid[v] for v in short_vids])
    vid_arr = np.concatenate([[v] * len(y_by_vid[v]) for v in short_vids])
    print(
        f"Total 1-s windows across 19 videos: {len(y_all)} | "
        + str({CLASSES[c]: int(np.sum(y_all == c)) for c in range(4)})
    )

    # 1. Train strict 19-fold Leave-One-Video-Out (LOVO) models on CLEAN training poses
    #    and evaluate on test videos under eps_contact in {0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50}!
    eps_grid = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
    lovo_models: Dict[str, HistGradientBoostingClassifier] = {}
    X_clean_all = np.vstack([clean_X_by_vid[v] for v in short_vids])
    for v in short_vids:
        tr = vid_arr != v
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.06,
            class_weight="balanced",
            random_state=42,
        )
        clf.fit(X_clean_all[tr], y_all[tr])
        lovo_models[v] = clf

    bsc_sweep: List[Dict[str, Any]] = []
    for eps in eps_grid:
        oof_pred = np.zeros_like(y_all)
        realized_eps: List[float] = []
        offset = 0
        for vi, v in enumerate(short_vids):
            n_v = len(y_by_vid[v])
            if eps == 0.0:
                Xv = clean_X_by_vid[v]
                realized_eps.append(0.0)
            else:
                swapped_kp, r_eps = _inject_contact_swaps(
                    kps_by_vid[v], eps, seed=100 + vi
                )
                Xv = _extract_pair_features(swapped_kp, centers_by_vid[v])
                realized_eps.append(r_eps)
            oof_pred[offset : offset + n_v] = lovo_models[v].predict(Xv)
            offset += n_v

        per_cls = f1_score(
            y_all, oof_pred, labels=[0, 1, 2, 3], average=None, zero_division=0
        )
        macro_f1 = float(np.mean(per_cls))
        social_f1 = float(np.mean(per_cls[:3]))  # attack, investigation, mount
        # Also measure directed-behavior accuracy specifically on attack + mount (strongly asymmetric!)
        dir_mask = np.isin(y_all, [0, 2])
        dir_rec = (
            float(np.mean(oof_pred[dir_mask] == y_all[dir_mask]))
            if np.any(dir_mask)
            else 0.0
        )
        # Per-video social F1 CI
        per_vid_f1 = {}
        for v in short_vids:
            m = vid_arr == v
            present = sorted(set(y_all[m].tolist()))
            per_vid_f1[v] = [
                float(
                    f1_score(
                        y_all[m],
                        oof_pred[m],
                        labels=present,
                        average="macro",
                        zero_division=0,
                    )
                )
            ]
        ci = compute_cluster_bootstrap_ci(per_vid_f1, n_resamples=3000, seed=42)
        cap_bits = 1.0 - _binary_entropy(eps)
        row = {
            "eps_contact": eps,
            "realized_eps_contact": round(float(np.mean(realized_eps)), 4),
            "bsc_capacity_bits": round(cap_bits, 4),
            "macro_f1_4class": round(macro_f1, 4),
            "social_f1_3class": round(social_f1, 4),
            "directed_attack_mount_recall_pct": round(100.0 * dir_rec, 2),
            "per_class_f1": {CLASSES[i]: round(float(per_cls[i]), 4) for i in range(4)},
            "per_video_macro_f1_ci95": ci,
        }
        bsc_sweep.append(row)
        print(
            f"  eps={eps:4.2f} (BSC={cap_bits:.3f} bits): "
            f"Macro-F1={macro_f1:.4f} | Social-F1={social_f1:.4f} | "
            f"A={per_cls[0]:.3f} I={per_cls[1]:.3f} M={per_cls[2]:.3f} O={per_cls[3]:.3f} | "
            f"DirRecall={100 * dir_rec:.1f}%"
        )

    # 1b. Swap-Invariant Symmetric-Only 19-fold LOVO Control (separates identity-free proximity from directed asymmetry!)
    sym_X_by_vid = {
        v: _extract_symmetric_pair_features(kps_by_vid[v], centers_by_vid[v])
        for v in short_vids
    }
    X_sym_all = np.vstack([sym_X_by_vid[v] for v in short_vids])
    sym_oof = np.zeros_like(y_all)
    for v in short_vids:
        tr = vid_arr != v
        test_mask = vid_arr == v
        clf_s = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.06,
            class_weight="balanced",
            random_state=42,
        )
        clf_s.fit(X_sym_all[tr], y_all[tr])
        sym_oof[test_mask] = clf_s.predict(X_sym_all[test_mask])
    sym_per_cls = f1_score(
        y_all, sym_oof, labels=[0, 1, 2, 3], average=None, zero_division=0
    )
    symmetric_invariant_baseline = {
        "description": "19-fold LOVO HGB trained on strictly swap-invariant symmetric pair features (zero identity bits needed; immune to eps_contact)",
        "macro_f1_4class": round(float(np.mean(sym_per_cls)), 4),
        "social_f1_3class": round(float(np.mean(sym_per_cls[:3])), 4),
        "per_class_f1": {CLASSES[i]: round(float(sym_per_cls[i]), 4) for i in range(4)},
    }
    print(
        f"  [Swap-Invariant Symmetric-Only LOVO]: Macro-F1={symmetric_invariant_baseline['macro_f1_4class']:.4f} | "
        f"Social-F1={symmetric_invariant_baseline['social_f1_3class']:.4f} | {symmetric_invariant_baseline['per_class_f1']}"
    )

    # 2. Evaluate REAL mouse083 FastPose Raw vs Cutie-Rescued per-frame LabelMe pose directories
    #    directly against OFFICIAL CalMS21 human ethologist labels (removing all teacher-proxy circularity!)
    mouse083_real_audit: Dict[str, Any] = {}
    m83_gt = np.asarray(
        data["task1/test/mouse083_task1_annotator1"]["annotations"], dtype=np.int8
    )
    m83_kps_gt = np.asarray(
        data["task1/test/mouse083_task1_annotator1"]["keypoints"], dtype=np.float32
    )
    m83_centers = centers_by_vid["mouse083_task1_annotator1"]
    m83_y = y_by_vid["mouse083_task1_annotator1"]
    m83_clf = lovo_models["mouse083_task1_annotator1"]

    # Clean official MARS GT pose baseline on mouse083
    pred_clean = m83_clf.predict(clean_X_by_vid["mouse083_task1_annotator1"])
    pf_clean = f1_score(
        m83_y, pred_clean, labels=[1, 2, 3], average=None, zero_division=0
    )
    mouse083_real_audit["clean_official_gt_mars"] = {
        "official_human_macro_f1_3present": round(float(np.mean(pf_clean)), 4),
        "investigation_f1": round(float(pf_clean[0]), 4),
        "mount_f1": round(float(pf_clean[1]), 4),
        "other_f1": round(float(pf_clean[2]), 4),
    }

    work_dir = Path("output/videos/calms21_fastpose_cutie_pose_id_demo/work")
    raw_dir = work_dir / "fastpose_raw"
    cutie_dir = work_dir / "fastpose_cutie_rescued"
    if raw_dir.is_dir() and cutie_dir.is_dir():
        for tag, pdir, sem in [
            ("real_fastpose_raw", raw_dir, False),
            ("real_fastpose_cutie_rescued", cutie_dir, True),
        ]:
            kps_pred, tstats = _load_labelme_pose_dir_as_calms_kps(
                pdir, len(m83_gt), m83_kps_gt, semantic_ids=sem
            )
            X_m83 = _extract_pair_features(kps_pred, m83_centers)
            pred_m83 = m83_clf.predict(X_m83)
            p_f1 = f1_score(
                m83_y, pred_m83, labels=[1, 2, 3], average=None, zero_division=0
            )
            mouse083_real_audit[tag] = {
                **tstats,
                "official_human_macro_f1_3present": round(float(np.mean(p_f1)), 4),
                "investigation_f1": round(float(p_f1[0]), 4),
                "mount_f1": round(float(p_f1[1]), 4),
                "other_f1": round(float(p_f1[2]), 4),
            }
        delta_f1 = (
            mouse083_real_audit["real_fastpose_cutie_rescued"][
                "official_human_macro_f1_3present"
            ]
            - mouse083_real_audit["real_fastpose_raw"][
                "official_human_macro_f1_3present"
            ]
        )
        mouse083_real_audit["cutie_rescue_gain_macro_f1_pp"] = round(
            100.0 * delta_f1, 2
        )
        print(
            "Real mouse083 audit vs OFFICIAL human labels:",
            json.dumps(mouse083_real_audit, indent=2),
        )

    # 3. Export stratified 5-video official-human-GT evaluation set (N = 160 windows balanced across A, I, M, O!)
    #    mouse075 & mouse079: attack (20 each = 40), investigation (8 each), other (8 each)
    #    mouse080, mouse083, mouse084: mount (13-14 each = 40), investigation (8 each), other (8 each)
    #    -> Exact 40 Attack, 40 Investigation, 40 Mount, 40 Other = 160 real official human-GT 1-s windows!
    rng = np.random.default_rng(42)
    quotas = {
        "mouse075_task1_annotator1": {0: 20, 1: 8, 2: 0, 3: 8},
        "mouse079_task1_annotator1": {0: 20, 1: 8, 2: 0, 3: 8},
        "mouse080_task1_annotator1": {0: 0, 1: 8, 2: 14, 3: 8},
        "mouse083_task1_annotator1": {0: 0, 1: 8, 2: 12, 3: 8},
        "mouse084_task1_annotator1": {0: 0, 1: 8, 2: 14, 3: 8},
    }
    selected: List[Dict[str, Any]] = []
    for vid_name in FIVE_VIDEOS:
        centers = centers_by_vid[vid_name]
        wy = y_by_vid[vid_name]
        # Pure-bout preference: compute fraction of window matching wy[i]
        ann = np.asarray(data[f"task1/test/{vid_name}"]["annotations"], dtype=np.int8)
        purities = np.array(
            [
                float(np.mean(ann[int(c) - 15 : int(c) + 16] == wy[i]))
                for i, c in enumerate(centers)
            ]
        )
        for cls_idx, q in quotas[vid_name].items():
            if q <= 0:
                continue
            cands = np.where((wy == cls_idx) & (purities >= 0.70))[0]
            if len(cands) < q:
                cands = np.where(wy == cls_idx)[0]
            rng.shuffle(cands)
            picked: List[int] = []
            # Ensure >= 60 frames (2s) spacing when possible
            for idx in cands:
                cf = int(centers[idx])
                if all(abs(cf - int(centers[p])) >= 60 for p in picked):
                    picked.append(int(idx))
                if len(picked) == q:
                    break
            if len(picked) < q:
                for idx in cands:
                    if int(idx) not in picked:
                        picked.append(int(idx))
                    if len(picked) == q:
                        break
            for idx in sorted(picked, key=lambda i: int(centers[i])):
                selected.append(
                    {
                        "window_id": f"{vid_name.split('_')[0]}_f{int(centers[idx]):05d}",
                        "video_id": vid_name,
                        "center_frame": int(centers[idx]),
                        "time_s": round(int(centers[idx]) / 30.0, 2),
                        "gt_label": CLASSES[cls_idx],
                        "gt_idx": int(cls_idx),
                        "bout_purity": round(float(purities[idx]), 3),
                        "in_contact": bool(contact_by_vid[vid_name][idx]),
                    }
                )

    print(
        f"Exported {len(selected)} official CalMS21 human-GT 1-s windows across 5 test videos: "
        + str({c: sum(1 for w in selected if w["gt_label"] == c) for c in CLASSES})
    )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "dataset": "Official CalMS21 Task 1 Test Set (Sun et al., NeurIPS 2021; 19 videos, 262,107 frames)",
                "n_videos": len(short_vids),
                "n_total_1s_windows": int(len(y_all)),
                "class_counts_1s_windows": {
                    CLASSES[c]: int(np.sum(y_all == c)) for c in range(4)
                },
                "bsc_contact_swap_sweep_19videos_lovo": bsc_sweep,
                "symmetric_invariant_19videos_lovo": symmetric_invariant_baseline,
                "mouse083_real_tracker_vs_official_human_gt": mouse083_real_audit,
            },
            indent=2,
        )
    )
    if not WINDOWS_JSON.is_file():
        WINDOWS_JSON.write_text(json.dumps(selected, indent=2))
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
