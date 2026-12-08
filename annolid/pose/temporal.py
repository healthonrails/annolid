"""Temporal multi-animal pose track linking, One-Euro smoothing, and tracking-CSV evaluation."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)

__all__ = [
    "extract_pose_appearance_features",
    "extract_video_pose_appearance_features",
    "pose_appearance_distance",
    "link_pose_tracks_hungarian",
    "correct_pose_heading_flips_viterbi",
    "smooth_pose_dataset_temporal",
    "evaluate_pose_tracking_vs_csv",
    "compute_pose_jitter_score",
    "compute_convex_hull_area_stability",
    "compute_keypoint_drop_rate",
]

APPEARANCE_FEATURE_DIM: int = 24


def extract_pose_appearance_features(
    image_rgb: np.ndarray,
    instances: Sequence[PoseInstance],
    *,
    edges: Optional[Sequence[Tuple[str, str]]] = None,
) -> List[Optional[np.ndarray]]:
    """Extract fast mask-free pose-corridor appearance descriptors for multi-animal Re-ID.

    Samples pixels strictly along each instance's interior skeleton corridor using a
    Voronoi exclusion against co-occurring partner instances (preventing coat bleed
    during close social huddles) and computes a compact 24-dim float32 descriptor:
    - dims 0..7: 8-bin luminance histogram in ``[0, 1]``
    - dims 8..13: luminance quantiles ``(p15, p35, p50, p80)``, trimmed mean, trimmed std
    - dims 14..19: shifted chromaticity ``(R-Y, G-Y, B-Y)+0.5`` and normalized RGB
    - dims 20..23: foreground-vs-local-background-ring contrast, IQR, local gradient,
      and non-occluded Voronoi sample fraction.

    Works on both monochrome infrared and color RGB cameras at <0.3 ms/frame on CPU.
    """
    if not instances:
        return []
    img = np.asarray(image_rgb)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.ndim != 3 or img.shape[2] < 3:
        return [None for _ in instances]

    h_img, w_img = int(img.shape[0]), int(img.shape[1])
    if h_img < 4 or w_img < 4:
        return [None for _ in instances]

    # Pre-collect valid keypoint coordinates for every instance for Voronoi partitioning.
    inst_kmaps: List[Dict[str, Tuple[float, float]]] = []
    inst_pts: List[np.ndarray] = []
    for inst in instances:
        kmap: Dict[str, Tuple[float, float]] = {}
        pts_list: List[Tuple[float, float]] = []
        for kn, pt in inst.keypoints.items():
            if pt.is_valid and int(pt.visibility) > 0:
                px = float(pt.x)
                py = float(pt.y)
                if math.isfinite(px) and math.isfinite(py):
                    kmap[kn] = (px, py)
                    pts_list.append((px, py))
        inst_kmaps.append(kmap)
        inst_pts.append(
            np.asarray(pts_list, dtype=np.float32)
            if pts_list
            else np.zeros((0, 2), dtype=np.float32)
        )

    edge_list = list(edges) if edges else []
    out_feats: List[Optional[np.ndarray]] = []
    stencil_unit = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
            [0.7, 0.7],
            [-0.7, 0.7],
            [0.7, -0.7],
            [-0.7, -0.7],
        ],
        dtype=np.float32,
    )
    bone_ts = np.array([0.25, 0.5, 0.75], dtype=np.float32)

    for idx, pts in enumerate(inst_pts):
        if pts.shape[0] == 0:
            out_feats.append(None)
            continue

        kmap = inst_kmaps[idx]
        xmin, ymin = float(pts[:, 0].min()), float(pts[:, 1].min())
        xmax, ymax = float(pts[:, 0].max()), float(pts[:, 1].max())
        diag = max(12.0, math.hypot(xmax - xmin, ymax - ymin))
        radius = float(np.clip(0.055 * diag, 2.0, 7.0))

        # Build interior corridor anchors: keypoints + skeleton bone interior points.
        anchors: List[np.ndarray] = [pts]
        bone_mids: List[Tuple[float, float]] = []
        for u, v in edge_list:
            pu = kmap.get(u)
            pv = kmap.get(v)
            if pu is not None and pv is not None:
                for t_val in bone_ts:
                    bone_mids.append(
                        (
                            pu[0] + float(t_val) * (pv[0] - pu[0]),
                            pu[1] + float(t_val) * (pv[1] - pu[1]),
                        )
                    )
        if not bone_mids and pts.shape[0] >= 2:
            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
            for p_row in pts:
                for t_val in bone_ts:
                    bone_mids.append(
                        (
                            cx + float(t_val) * (float(p_row[0]) - cx),
                            cy + float(t_val) * (float(p_row[1]) - cy),
                        )
                    )
        if bone_mids:
            anchors.append(np.asarray(bone_mids, dtype=np.float32))
        anchor_xy = np.concatenate(anchors, axis=0)

        # Expand anchors with tight interior stencil.
        sample_xy = (
            anchor_xy[:, None, :] + (stencil_unit[None, :, :] * radius)
        ).reshape(-1, 2)
        in_bounds = (
            (sample_xy[:, 0] >= 0.0)
            & (sample_xy[:, 0] <= float(w_img - 1))
            & (sample_xy[:, 1] >= 0.0)
            & (sample_xy[:, 1] <= float(h_img - 1))
        )
        sample_xy = sample_xy[in_bounds]
        total_samples = int(sample_xy.shape[0])
        if total_samples < 4:
            out_feats.append(None)
            continue

        # Voronoi partner exclusion so co-occurring animals don't bleed coats in huddles.
        other_chunks = [
            inst_pts[j] for j in range(len(inst_pts)) if j != idx and inst_pts[j].size
        ]
        clean_frac = 1.0
        if other_chunks:
            other_pts = np.concatenate(other_chunks, axis=0)
            d2_self = (
                ((sample_xy[:, None, :] - pts[None, :, :]) ** 2)
                .sum(axis=-1)
                .min(axis=1)
            )
            d2_other = (
                ((sample_xy[:, None, :] - other_pts[None, :, :]) ** 2)
                .sum(axis=-1)
                .min(axis=1)
            )
            keep_mask = d2_self < (0.85 * d2_other)
            n_keep = int(keep_mask.sum())
            clean_frac = float(n_keep) / float(max(1, total_samples))
            if n_keep >= 12:
                sample_xy = sample_xy[keep_mask]
            else:
                # Heavy full-body overlap: keep the most self-exclusive quartile.
                margin = d2_other - d2_self
                k_top = max(8, total_samples // 4)
                top_idx = np.argpartition(margin, -k_top)[-k_top:]
                sample_xy = sample_xy[top_idx]

        xs = np.clip(np.rint(sample_xy[:, 0]).astype(np.int32), 0, w_img - 1)
        ys = np.clip(np.rint(sample_xy[:, 1]).astype(np.int32), 0, h_img - 1)
        rgb_s = img[ys, xs, :3].astype(np.float32) * (1.0 / 255.0)
        y_lum = 0.299 * rgb_s[:, 0] + 0.587 * rgb_s[:, 1] + 0.114 * rgb_s[:, 2]

        # 8-bin luminance histogram.
        hist, _ = np.histogram(y_lum, bins=8, range=(0.0, 1.0))
        hist_f = hist.astype(np.float32)
        hist_sum = float(hist_f.sum())
        if hist_sum > 0.0:
            hist_f /= hist_sum

        # Robust quantiles (reject glare speculars & dark rim shadows).
        q15, q25, q35, q50, q75, q80, q85 = np.quantile(
            y_lum, [0.15, 0.25, 0.35, 0.50, 0.75, 0.80, 0.85]
        )
        trim_mask = (y_lum >= q15) & (y_lum <= q85)
        y_trim = y_lum[trim_mask] if int(trim_mask.sum()) >= 4 else y_lum
        rgb_trim = rgb_s[trim_mask] if int(trim_mask.sum()) >= 4 else rgb_s
        y_mean = float(y_trim.mean())
        y_std = float(np.clip(y_trim.std() * 2.5, 0.0, 1.0))

        # Chromaticity (zero-variance neutral 0.5 / 0.333 on monochrome IR).
        r_t, g_t, b_t = rgb_trim[:, 0], rgb_trim[:, 1], rgb_trim[:, 2]
        chr_off = np.clip(
            np.array(
                [
                    float((r_t - y_trim).mean()),
                    float((g_t - y_trim).mean()),
                    float((b_t - y_trim).mean()),
                ],
                dtype=np.float32,
            )
            + 0.5,
            0.0,
            1.0,
        )
        rgb_sum = np.maximum(r_t + g_t + b_t, 0.05)
        norm_rgb = np.array(
            [
                float((r_t / rgb_sum).mean()),
                float((g_t / rgb_sum).mean()),
                float((b_t / rgb_sum).mean()),
            ],
            dtype=np.float32,
        )

        # Local background annular ring luminance (cancels arena vignette lighting).
        pad = max(14.0, 0.35 * diag)
        rx0 = float(np.clip(xmin - pad, 0.0, float(w_img - 1)))
        rx1 = float(np.clip(xmax + pad, 0.0, float(w_img - 1)))
        ry0 = float(np.clip(ymin - pad, 0.0, float(h_img - 1)))
        ry1 = float(np.clip(ymax + pad, 0.0, float(h_img - 1)))
        ring_t = np.linspace(0.0, 1.0, 5, dtype=np.float32)
        ring_pts = np.concatenate(
            [
                np.stack(
                    [rx0 + ring_t * (rx1 - rx0), np.full_like(ring_t, ry0)], axis=1
                ),
                np.stack(
                    [rx0 + ring_t * (rx1 - rx0), np.full_like(ring_t, ry1)], axis=1
                ),
                np.stack(
                    [np.full_like(ring_t, rx0), ry0 + ring_t * (ry1 - ry0)], axis=1
                ),
                np.stack(
                    [np.full_like(ring_t, rx1), ry0 + ring_t * (ry1 - ry0)], axis=1
                ),
            ],
            axis=0,
        )
        all_pts = np.concatenate([p for p in inst_pts if p.size], axis=0)
        d2_ring = (
            ((ring_pts[:, None, :] - all_pts[None, :, :]) ** 2).sum(axis=-1).min(axis=1)
        )
        bg_sel = ring_pts[d2_ring >= (0.35 * diag) ** 2]
        if bg_sel.shape[0] < 4:
            bg_sel = ring_pts
        bxs = np.clip(np.rint(bg_sel[:, 0]).astype(np.int32), 0, w_img - 1)
        bys = np.clip(np.rint(bg_sel[:, 1]).astype(np.int32), 0, h_img - 1)
        bg_rgb = img[bys, bxs, :3].astype(np.float32) * (1.0 / 255.0)
        bg_y = float(
            np.median(
                0.299 * bg_rgb[:, 0] + 0.587 * bg_rgb[:, 1] + 0.114 * bg_rgb[:, 2]
            )
        )
        fg_bg_contrast = float(np.clip(0.5 + 0.5 * (float(q50) - bg_y), 0.0, 1.0))

        # Local interior gradient texture (2-px finite differences on sampled pixels).
        xs_p = np.minimum(xs + 2, w_img - 1)
        xs_m = np.maximum(xs - 2, 0)
        ys_p = np.minimum(ys + 2, h_img - 1)
        ys_m = np.maximum(ys - 2, 0)
        gx_rgb = img[ys, xs_p, :3].astype(np.float32) - img[ys, xs_m, :3].astype(
            np.float32
        )
        gy_rgb = img[ys_p, xs, :3].astype(np.float32) - img[ys_m, xs, :3].astype(
            np.float32
        )
        grad_mag = float(
            np.clip(
                (np.abs(gx_rgb).mean() + np.abs(gy_rgb).mean()) * (1.0 / 255.0) * 3.0,
                0.0,
                1.0,
            )
        )
        iqr_val = float(np.clip((float(q75) - float(q25)) * 2.0, 0.0, 1.0))

        feat = np.empty((APPEARANCE_FEATURE_DIM,), dtype=np.float32)
        feat[0:8] = hist_f
        feat[8] = float(q15)
        feat[9] = float(q35)
        feat[10] = float(q50)
        feat[11] = float(q80)
        feat[12] = y_mean
        feat[13] = y_std
        feat[14:17] = chr_off
        feat[17:20] = norm_rgb
        feat[20] = fg_bg_contrast
        feat[21] = iqr_val
        feat[22] = grad_mag
        feat[23] = float(np.clip(clean_frac, 0.0, 1.0))
        out_feats.append(feat)
    return out_feats


def pose_appearance_distance(
    emb_a: Optional[np.ndarray],
    emb_b: Optional[np.ndarray],
) -> float:
    """Metric appearance distance in ``[0, 1]`` between two pose-corridor descriptors."""
    if emb_a is None or emb_b is None:
        return 0.5
    a = np.asarray(emb_a, dtype=np.float32)
    b = np.asarray(emb_b, dtype=np.float32)
    if a.shape != (APPEARANCE_FEATURE_DIM,) or b.shape != (APPEARANCE_FEATURE_DIM,):
        # Generic bounded fallback for caller-supplied custom embeddings.
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na <= 1e-8 or nb <= 1e-8:
            return 0.5
        cos = float(np.dot(a, b) / (na * nb))
        return float(np.clip(0.5 * (1.0 - cos), 0.0, 1.0))

    d_hist = 0.5 * float(np.abs(a[0:8] - b[0:8]).sum())
    d_lum = float(np.abs(a[8:13] - b[8:13]).mean())
    d_bg = float(abs(float(a[20]) - float(b[20])))
    d_chr = float(np.abs(a[14:20] - b[14:20]).mean())
    d_tex = 0.5 * (abs(float(a[13]) - float(b[13])) + abs(float(a[22]) - float(b[22])))
    dist = (
        0.35 * d_hist
        + 0.35 * d_lum
        + 0.15 * d_bg
        + 0.10 * min(1.0, 3.0 * d_chr)
        + 0.05 * d_tex
    )
    return float(np.clip(dist, 0.0, 1.0))


def extract_video_pose_appearance_features(
    video_path: str | Path,
    dataset: PoseDataset,
) -> Dict[int, List[Optional[np.ndarray]]]:
    """Decode only frames present in ``dataset`` from ``video_path`` and extract appearance descriptors."""
    import cv2

    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {vpath}")

    ordered = sorted(dataset.frames, key=lambda f: int(f.frame_index))
    edges = list(dataset.edges)
    out: Dict[int, List[Optional[np.ndarray]]] = {}
    cur_pos = -1
    try:
        for fr in ordered:
            f_idx = int(fr.frame_index)
            if not fr.instances:
                out[f_idx] = []
                continue
            if cur_pos < 0 or f_idx < cur_pos or (f_idx - cur_pos) > 32:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(f_idx))
                cur_pos = f_idx
            else:
                while cur_pos < f_idx:
                    if not cap.grab():
                        break
                    cur_pos += 1
            ret, bgr = cap.read()
            cur_pos += 1
            if not ret or bgr is None:
                out[f_idx] = [None for _ in fr.instances]
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            out[f_idx] = extract_pose_appearance_features(
                rgb, fr.instances, edges=edges
            )
    finally:
        cap.release()
    return out


def _instance_centroid(inst: PoseInstance) -> Optional[Tuple[float, float]]:
    xs: List[float] = []
    ys: List[float] = []
    for pt in inst.keypoints.values():
        if pt.is_valid and int(pt.visibility) > 0:
            xs.append(float(pt.x))
            ys.append(float(pt.y))
    if not xs:
        return None
    return float(sum(xs) / len(xs)), float(sum(ys) / len(ys))


def _pose_pair_distance(
    a: PoseInstance,
    b: PoseInstance,
    vel_xy: Tuple[float, float] = (0.0, 0.0),
) -> float:
    """Mean shared-keypoint distance between velocity-extrapolated ``a`` and ``b``."""
    vx, vy = vel_xy
    dists: List[float] = []
    for k, pa in a.keypoints.items():
        pb = b.keypoints.get(k)
        if (
            pa is not None
            and pb is not None
            and pa.is_valid
            and pb.is_valid
            and int(pa.visibility) > 0
            and int(pb.visibility) > 0
        ):
            dists.append(math.hypot((pa.x + vx) - pb.x, (pa.y + vy) - pb.y))
    if dists:
        return float(sum(dists) / len(dists))
    ca = _instance_centroid(a)
    cb = _instance_centroid(b)
    if ca is not None and cb is not None:
        return math.hypot((ca[0] + vx) - cb[0], (ca[1] + vy) - cb[1])
    return 1e9


def _hungarian_min(cost: np.ndarray) -> List[Tuple[int, int]]:
    if cost.size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(cost)
        return [(int(r), int(c)) for r, c in zip(rows, cols)]
    except Exception:
        n_r, n_c = cost.shape
        used_r, used_c = set(), set()
        pairs = []
        flat = sorted((float(cost[r, c]), r, c) for r in range(n_r) for c in range(n_c))
        for _v, r, c in flat:
            if r not in used_r and c not in used_c:
                used_r.add(r)
                used_c.add(c)
                pairs.append((r, c))
        return pairs


def _compute_cooccur_separability(
    cooccur_dists: Sequence[float],
    within_dists: Sequence[float] = (),
) -> Tuple[float, float]:
    """Return ``(median_between_dist, sep_scale in [0, 1])`` using Fisher between-vs-within SNR.

    Compares same-frame distinct-animal distance (``d_between``) against temporal
    within-animal appearance drift (``d_within`` across ``>=10``-frame lags on the same
    track). This cleanly separates true coat/tag individuality (e.g. black vs. white
    mice: ``d_between=0.52, d_within_p90=0.20, SNR=6.2 -> sep_scale=1.0``) from spatial
    arena lighting gradients across identical animals (e.g. 5 zebrafish under tank glare:
    ``d_between=0.29, d_within_p90=0.25, SNR=2.8 -> sep_scale=0.0``).
    """
    if not cooccur_dists:
        return 0.0, 0.0
    d_between = float(np.median(cooccur_dists))
    if len(within_dists) >= 10:
        d_within_med = float(np.median(within_dists))
        d_within_p90 = float(np.percentile(within_dists, 90))
        margin = d_between - d_within_p90
        fisher_snr = d_between / max(d_within_med, 0.04)
        s_margin = (margin - 0.10) / 0.12
        s_snr = (fisher_snr - 3.2) / 1.8
        sep_scale = float(np.clip(min(s_margin, s_snr), 0.0, 1.0))
    else:
        # Before enough temporal within-track history accumulates, require strong absolute
        # between-animal contrast (> 0.34) to avoid triggering on lighting vignettes.
        sep_scale = float(np.clip((d_between - 0.30) / 0.14, 0.0, 1.0))
    return d_between, sep_scale


def _update_track_prototype(
    st: Dict[str, Any],
    emb: Optional[np.ndarray],
    *,
    is_isolated: bool,
    ema_alpha: float,
    match_app_dist: Optional[float] = None,
    max_update_dist: float = 0.26,
) -> None:
    if emb is None:
        return
    arr = np.asarray(emb, dtype=np.float32)
    clean_frac = float(arr[23]) if arr.shape == (APPEARANCE_FEATURE_DIM,) else 1.0
    if st.get("prototype") is None:
        st["prototype"] = arr.copy()
        st["obs_count"] = 1 if (is_isolated and clean_frac >= 0.45) else 0
        return
    if not is_isolated or clean_frac < 0.45:
        return
    obs = int(st.get("obs_count", 0))
    if (
        match_app_dist is not None
        and match_app_dist > float(max_update_dist)
        and obs >= 4
    ):
        return
    alpha = 0.25 if obs < 8 else float(ema_alpha)
    st["prototype"] = ((1.0 - alpha) * st["prototype"] + alpha * arr).astype(np.float32)
    st["obs_count"] = obs + 1


def _consolidate_non_overlapping_tracklets(
    out_frames: List[PoseFrame],
    frame_embs_aligned: Dict[int, List[Optional[np.ndarray]]],
    track_embs: Dict[int, List[Tuple[int, np.ndarray, bool]]],
    *,
    cooccur_med_d: float,
    sep_scale: float,
    appearance_gate: float,
    max_animals: Optional[int],
) -> None:
    """Consolidate splinter tracklets & repair clear post-occlusion coat swaps using global prototypes.

    Strictly gated on ``sep_scale >= 0.5`` (measured from same-frame distinct animals),
    so identical-coat animals are never altered by appearance heuristics.
    """
    if sep_scale < 0.50:
        return

    tid_frames: Dict[int, set[int]] = {}
    for fr in out_frames:
        fi = int(fr.frame_index)
        for inst in fr.instances:
            if inst.track_id is not None:
                tid_frames.setdefault(int(inst.track_id), set()).add(fi)
    if not tid_frames:
        return

    # Build robust median prototype per tracklet from isolated observations.
    tid_proto: Dict[int, np.ndarray] = {}
    for tid, records in track_embs.items():
        iso = [e for _fi, e, is_iso in records if is_iso]
        use = iso if len(iso) >= 3 else [e for _fi, e, _is_iso in records]
        if use:
            tid_proto[tid] = np.median(np.stack(use, axis=0), axis=0).astype(np.float32)

    eff_gate = min(float(appearance_gate), max(0.22, 0.65 * float(cooccur_med_d)))
    ranked_tids = sorted(
        tid_frames.keys(), key=lambda t: len(tid_frames[t]), reverse=True
    )

    # Pick visually distinct canonical anchors (at most one per distinct appearance cluster).
    anchors: List[int] = []
    for tid in ranked_tids:
        if tid not in tid_proto:
            continue
        if not anchors:
            anchors.append(tid)
            continue
        if max_animals is not None and len(anchors) >= int(max_animals):
            break
        min_d = min(
            pose_appearance_distance(tid_proto[tid], tid_proto[a]) for a in anchors
        )
        if min_d > eff_gate:
            anchors.append(tid)

    if len(anchors) < 2:
        return

    anchor_protos: Dict[int, np.ndarray] = {a: tid_proto[a] for a in anchors}
    anchor_occupied: Dict[int, set[int]] = {a: set(tid_frames[a]) for a in anchors}
    remap: Dict[int, int] = {}

    # Pass 1: Merge strictly non-overlapping splinter tracklets into their visually matching anchor.
    for tid in ranked_tids:
        if tid in anchor_occupied or tid not in tid_proto:
            continue
        all_dists = sorted(
            (pose_appearance_distance(tid_proto[tid], anchor_protos[a]), a)
            for a in anchors
        )
        best_d, best_a = all_dists[0]
        second_d = all_dists[1][0] if len(all_dists) > 1 else 1.0
        if best_d > eff_gate or (second_d - best_d) < 0.10:
            continue
        if not (tid_frames[tid] & anchor_occupied[best_a]):
            remap[tid] = best_a
            anchor_occupied[best_a].update(tid_frames[tid])

    if remap:
        for idx, fr in enumerate(out_frames):
            changed = False
            updated: List[PoseInstance] = []
            for inst in fr.instances:
                old_tid = int(inst.track_id) if inst.track_id is not None else None
                if old_tid is not None and old_tid in remap:
                    new_tid = remap[old_tid]
                    changed = True
                    updated.append(
                        PoseInstance(
                            instance_name=f"track_{new_tid}",
                            keypoints=dict(inst.keypoints),
                            track_id=new_tid,
                            skeleton_name=inst.skeleton_name,
                            score=inst.score,
                            is_predicted=inst.is_predicted,
                        )
                    )
                else:
                    updated.append(inst)
            if changed:
                out_frames[idx] = PoseFrame(
                    frame_index=fr.frame_index,
                    instances=updated,
                    image_path=fr.image_path,
                    image_width=fr.image_width,
                    image_height=fr.image_height,
                    video_name=fr.video_name,
                    source_image_path=fr.source_image_path,
                    source_json_path=fr.source_json_path,
                )

    # Pass 2: Per-frame canonical prototype verification + temporal continuity fill.
    # Repairs isolated coat swaps and short occlusion splinters when appearance is clear,
    # while letting motion bridge 1-frame blurry occlusions without spawning overflow flickers.
    if sep_scale >= 0.70:
        anchor_last_inst: Dict[int, Tuple[int, PoseInstance]] = {}
        for idx, fr in enumerate(out_frames):
            fi = int(fr.frame_index)
            embs = frame_embs_aligned.get(fi)
            insts = list(fr.instances)
            if not embs or len(embs) != len(insts) or not insts:
                continue
            cost = np.full((len(anchors), len(insts)), 1e6, dtype=np.float64)
            app_mat = np.full((len(anchors), len(insts)), 0.5, dtype=np.float64)
            for ai, a_tid in enumerate(anchors):
                ap = anchor_protos[a_tid]
                prev_info = anchor_last_inst.get(a_tid)
                for di, emb in enumerate(embs):
                    d_app = (
                        pose_appearance_distance(ap, emb) if emb is not None else 0.5
                    )
                    app_mat[ai, di] = d_app
                    pos_term = 0.0
                    if prev_info is not None:
                        dt_a = max(1, fi - prev_info[0])
                        if dt_a <= 15:
                            d_pos = _pose_pair_distance(
                                prev_info[1], insts[di], (0.0, 0.0)
                            )
                            pos_term = 0.0015 * min(d_pos, 300.0)
                    tie_bonus = -0.02 if insts[di].track_id == a_tid else 0.0
                    cost[ai, di] = d_app + pos_term + tie_bonus

            pairs = _hungarian_min(cost)
            new_tids: Dict[int, int] = {}
            for ai, di in pairs:
                if cost[ai, di] >= 1e5:
                    continue
                a_tid = anchors[ai]
                d_best = float(app_mat[ai, di])
                other_ds = [
                    float(app_mat[aj, di]) for aj in range(len(anchors)) if aj != ai
                ]
                d_second = min(other_ds) if other_ds else 1.0
                # Accept if appearance is unambiguously this anchor...
                app_ok = (
                    embs[di] is not None
                    and d_best <= eff_gate
                    and (d_second - d_best) >= 0.08
                )
                # ...or if briefly blurred during a tight occlusion, bridge by tight spatial
                # continuity provided appearance does not strongly prefer a different anchor.
                prev_info = anchor_last_inst.get(a_tid)
                pos_ok = False
                if prev_info is not None and (fi - prev_info[0]) <= 10:
                    d_pos = _pose_pair_distance(prev_info[1], insts[di], (0.0, 0.0))
                    if d_pos <= 65.0 and (d_best <= d_second + 0.05):
                        pos_ok = True
                if app_ok or pos_ok:
                    new_tids[di] = a_tid

            used_new = set(new_tids.values())
            changed = False
            updated_insts: List[PoseInstance] = []
            for di, inst in enumerate(insts):
                target_tid = new_tids.get(di)
                if target_tid is not None:
                    anchor_last_inst[target_tid] = (fi, inst)
                    if inst.track_id != target_tid:
                        changed = True
                        updated_insts.append(
                            PoseInstance(
                                instance_name=f"track_{target_tid}",
                                keypoints=dict(inst.keypoints),
                                track_id=target_tid,
                                skeleton_name=inst.skeleton_name,
                                score=inst.score,
                                is_predicted=inst.is_predicted,
                            )
                        )
                    else:
                        updated_insts.append(inst)
                elif inst.track_id in used_new:
                    overflow_tid = max(anchors) + 100 + di
                    changed = True
                    updated_insts.append(
                        PoseInstance(
                            instance_name=f"track_{overflow_tid}",
                            keypoints=dict(inst.keypoints),
                            track_id=overflow_tid,
                            skeleton_name=inst.skeleton_name,
                            score=inst.score,
                            is_predicted=inst.is_predicted,
                        )
                    )
                else:
                    updated_insts.append(inst)
            if changed:
                out_frames[idx] = PoseFrame(
                    frame_index=fr.frame_index,
                    instances=updated_insts,
                    image_path=fr.image_path,
                    image_width=fr.image_width,
                    image_height=fr.image_height,
                    video_name=fr.video_name,
                    source_image_path=fr.source_image_path,
                    source_json_path=fr.source_json_path,
                )


def link_pose_tracks_hungarian(
    dataset: PoseDataset,
    *,
    max_jump_px: float = 120.0,
    max_missing_frames: int = 15,
    frame_embeddings: Optional[Dict[int, Sequence[Optional[np.ndarray]]]] = None,
    appearance_weight: float = 280.0,
    appearance_gate: float = 0.36,
    reid_gallery_frames: int = 3000,
    max_animals: Optional[int] = None,
    gallery_ema_alpha: float = 0.03,
    min_update_sep_px: float = 90.0,
) -> PoseDataset:
    """Assign temporally persistent ``track_id``s via velocity + optional mask-free appearance Re-ID.

    When ``frame_embeddings is None`` and ``max_animals is None``, executes exact
    velocity-extrapolated Hungarian linking (100% backward compatible).
    When ``frame_embeddings`` are provided, adds:
    1. Same-frame co-occurring separability gating (trusts appearance strongly on visually
       distinct animals and automatically falls back to kinematics on identical-coat animals).
    2. Separation-guarded EMA appearance gallery + dormant track re-association over
       long occlusions (``reid_gallery_frames``).
    3. Post-pass non-overlapping tracklet consolidation and unambiguous prototype verification.
    """
    ordered = sorted(dataset.frames, key=lambda f: int(f.frame_index))
    use_reid = frame_embeddings is not None or max_animals is not None
    active: Dict[int, Dict[str, Any]] = {}
    dormant: Dict[int, Dict[str, Any]] = {}
    track_embs: Dict[int, List[Tuple[int, np.ndarray, bool]]] = {}
    frame_embs_aligned: Dict[int, List[Optional[np.ndarray]]] = {}
    cooccur_pair_dists: List[float] = []
    within_track_dists: List[float] = []
    next_tid = 1
    out_frames: List[PoseFrame] = []

    for fr in ordered:
        f_idx = int(fr.frame_index)
        # Move stale active tracks into dormant gallery (or delete if not using Re-ID).
        stale = [
            tid
            for tid, st in active.items()
            if (f_idx - int(st["last_frame"])) > int(max_missing_frames)
        ]
        for tid in stale:
            st = active.pop(tid)
            if use_reid and int(reid_gallery_frames) != 0:
                dormant[tid] = st

        if use_reid and int(reid_gallery_frames) > 0:
            expired = [
                tid
                for tid, st in dormant.items()
                if (f_idx - int(st["last_frame"])) > int(reid_gallery_frames)
            ]
            for tid in expired:
                del dormant[tid]

        tids = sorted(active.keys())
        insts = list(fr.instances)
        cur_embs: List[Optional[np.ndarray]] = []
        if frame_embeddings is not None:
            raw_e = frame_embeddings.get(f_idx)
            if raw_e is not None and len(raw_e) == len(insts):
                cur_embs = [
                    np.asarray(e, dtype=np.float32) if e is not None else None
                    for e in raw_e
                ]
            else:
                cur_embs = [None for _ in insts]
            frame_embs_aligned[f_idx] = cur_embs
        else:
            cur_embs = [None for _ in insts]

        # Precompute per-detection isolation and same-frame distinct-animal appearance distances.
        cur_centroids = [_instance_centroid(inst) for inst in insts]
        is_isolated: List[bool] = []
        for ci, c_i in enumerate(cur_centroids):
            if c_i is None:
                is_isolated.append(False)
                continue
            min_sep = float("inf")
            for cj, c_j in enumerate(cur_centroids):
                if cj == ci or c_j is None:
                    continue
                d_ij = math.hypot(c_i[0] - c_j[0], c_i[1] - c_j[1])
                min_sep = min(min_sep, d_ij)
                if (
                    cj > ci
                    and d_ij >= float(min_update_sep_px)
                    and cur_embs[ci] is not None
                    and cur_embs[cj] is not None
                    and len(cooccur_pair_dists) < 400
                ):
                    cooccur_pair_dists.append(
                        pose_appearance_distance(cur_embs[ci], cur_embs[cj])
                    )
            is_isolated.append(min_sep >= float(min_update_sep_px))

        cooccur_med_d, sep_scale = (
            _compute_cooccur_separability(cooccur_pair_dists, within_track_dists)
            if frame_embeddings is not None
            else (0.0, 0.0)
        )
        eff_gate = (
            min(float(appearance_gate), max(0.22, 0.65 * cooccur_med_d))
            if cooccur_med_d > 0.20
            else float(appearance_gate)
        )

        assigned: Dict[int, int] = {}
        assigned_app_dist: Dict[int, float] = {}

        # Stage 1: Match detections against active tracks (motion + gated appearance).
        all_known_map = {**active, **dormant}
        if tids and insts:
            cost = np.full((len(tids), len(insts)), 1e6, dtype=np.float64)
            app_cache = np.full((len(tids), len(insts)), 0.5, dtype=np.float64)
            for ri, tid in enumerate(tids):
                st = active[tid]
                dt = max(1, f_idx - int(st["last_frame"]))
                vx, vy = st["vel"]
                pred_vel = (vx * min(dt, 3), vy * min(dt, 3))
                proto = st.get("prototype")
                for ci, inst in enumerate(insts):
                    d = _pose_pair_distance(st["inst"], inst, pred_vel)
                    if d <= float(max_jump_px) * min(float(dt), 3.0):
                        if (
                            sep_scale > 0.0
                            and proto is not None
                            and cur_embs[ci] is not None
                        ):
                            d_app = pose_appearance_distance(proto, cur_embs[ci])
                            app_cache[ri, ci] = d_app
                            if sep_scale >= 0.50 and d_app > eff_gate:
                                # Reject contradictory appearance if another known prototype
                                # matches significantly better OR motion jumped far; allow
                                # tight spatial continuity across 1-frame blurry occlusions.
                                other_protos = [
                                    ost.get("prototype")
                                    for otid, ost in all_known_map.items()
                                    if otid != tid and ost.get("prototype") is not None
                                ]
                                min_other = (
                                    min(
                                        pose_appearance_distance(op, cur_embs[ci])
                                        for op in other_protos
                                    )
                                    if other_protos
                                    else 1.0
                                )
                                if d > 45.0 or (d_app - min_other) >= 0.08:
                                    continue
                            cost[ri, ci] = (
                                d + sep_scale * float(appearance_weight) * d_app
                            )
                        else:
                            cost[ri, ci] = d
            for ri, ci in _hungarian_min(cost):
                if cost[ri, ci] < 1e5:
                    assigned[ci] = tids[ri]
                    assigned_app_dist[ci] = float(app_cache[ri, ci])

        # Stage 2: Re-associate unmatched detections against dormant gallery tracks.
        unmatched_cis = [ci for ci in range(len(insts)) if ci not in assigned]
        if use_reid and unmatched_cis and dormant:
            dorm_tids = sorted(dormant.keys())
            d_cost = np.full(
                (len(dorm_tids), len(unmatched_cis)), 1e6, dtype=np.float64
            )
            d_app_mat = np.full(
                (len(dorm_tids), len(unmatched_cis)), 0.5, dtype=np.float64
            )
            for ri, tid in enumerate(dorm_tids):
                st = dormant[tid]
                proto = st.get("prototype")
                seen_bonus = -0.05 if int(st.get("seen_frames", 0)) >= 10 else 0.0
                for col_i, ci in enumerate(unmatched_cis):
                    d_pos = _pose_pair_distance(st["inst"], insts[ci], (0.0, 0.0))
                    if (
                        sep_scale >= 0.35
                        and proto is not None
                        and cur_embs[ci] is not None
                    ):
                        d_app = pose_appearance_distance(proto, cur_embs[ci])
                        d_app_mat[ri, col_i] = d_app
                        if d_app <= eff_gate:
                            d_cost[ri, col_i] = (
                                d_app + 0.0002 * min(d_pos, 600.0) + seen_bonus
                            )
                    elif (
                        sep_scale < 0.35
                        and max_animals is not None
                        and (next_tid - 1) >= int(max_animals)
                    ):
                        # Identical-coat fallback when slot cap is known: spatial proximity.
                        if d_pos <= float(max_jump_px) * 3.5:
                            d_cost[ri, col_i] = d_pos
            for ri, col_i in _hungarian_min(d_cost):
                if d_cost[ri, col_i] < 1e5:
                    tid = dorm_tids[ri]
                    ci = unmatched_cis[col_i]
                    assigned[ci] = tid
                    assigned_app_dist[ci] = float(d_app_mat[ri, col_i])
                    active[tid] = dormant.pop(tid)

        new_insts: List[PoseInstance] = []
        for ci, inst in enumerate(insts):
            tid = assigned.get(ci)
            if tid is None:
                tid = next_tid
                next_tid += 1
            prev = active.get(tid)
            cur_c = cur_centroids[ci]
            vel = (0.0, 0.0)
            if prev is not None and cur_c is not None and prev["centroid"] is not None:
                dt = max(1, f_idx - int(prev["last_frame"]))
                if dt <= int(max_missing_frames):
                    vel = (
                        (cur_c[0] - prev["centroid"][0]) / float(dt),
                        (cur_c[1] - prev["centroid"][1]) / float(dt),
                    )
            linked = PoseInstance(
                instance_name=f"track_{tid}",
                keypoints=dict(inst.keypoints),
                track_id=tid,
                skeleton_name=inst.skeleton_name,
                score=inst.score,
                is_predicted=inst.is_predicted,
            )
            st_new: Dict[str, Any] = {
                "inst": linked,
                "last_frame": f_idx,
                "centroid": cur_c,
                "vel": vel,
                "prototype": prev.get("prototype") if prev is not None else None,
                "obs_count": int(prev.get("obs_count", 0)) if prev is not None else 0,
                "seen_frames": (int(prev.get("seen_frames", 0)) + 1)
                if prev is not None
                else 1,
            }
            if cur_embs[ci] is not None:
                _update_track_prototype(
                    st_new,
                    cur_embs[ci],
                    is_isolated=is_isolated[ci],
                    ema_alpha=gallery_ema_alpha,
                    match_app_dist=assigned_app_dist.get(ci),
                    max_update_dist=0.55 * cooccur_med_d
                    if cooccur_med_d > 0.25
                    else 0.26,
                )
                prev_hist = track_embs.setdefault(tid, [])
                # Record within-animal temporal drift across >=10-frame lags for Fisher SNR gating.
                if is_isolated[ci] and len(within_track_dists) < 400 and prev_hist:
                    for old_fi, old_emb, old_iso in reversed(prev_hist[-40:]):
                        if old_iso and (f_idx - old_fi) >= 10:
                            within_track_dists.append(
                                pose_appearance_distance(old_emb, cur_embs[ci])
                            )
                            break
                prev_hist.append((f_idx, cur_embs[ci], is_isolated[ci]))
            active[tid] = st_new
            new_insts.append(linked)

        out_frames.append(
            PoseFrame(
                frame_index=fr.frame_index,
                instances=new_insts,
                image_path=fr.image_path,
                image_width=fr.image_width,
                image_height=fr.image_height,
                video_name=fr.video_name,
                source_image_path=fr.source_image_path,
                source_json_path=fr.source_json_path,
            )
        )

    if frame_embeddings is not None and track_embs:
        final_med_d, final_sep_scale = _compute_cooccur_separability(
            cooccur_pair_dists, within_track_dists
        )
        _consolidate_non_overlapping_tracklets(
            out_frames,
            frame_embs_aligned,
            track_embs,
            cooccur_med_d=final_med_d,
            sep_scale=final_sep_scale,
            appearance_gate=float(appearance_gate),
            max_animals=max_animals,
        )

    return PoseDataset(
        frames=out_frames,
        keypoints=list(dataset.keypoints),
        edges=list(dataset.edges),
        symmetry_pairs=list(dataset.symmetry_pairs),
        instances=list(dataset.instances),
        multi_animal=dataset.multi_animal,
        source_format=dataset.source_format,
    )


def _one_euro_alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / max(1e-6, 2.0 * math.pi * float(cutoff))
    return 1.0 / (1.0 + tau / max(1e-6, float(dt)))


_HEAD_HINTS: Tuple[str, ...] = (
    "nose",
    "snout",
    "beak",
    "mouth",
    "head",
    "forehead",
    "crown",
)
_TAIL_HINTS: Tuple[str, ...] = (
    "tail_base",
    "root_tail",
    "tail_root",
    "tail_mid",
    "tail_tip",
    "tip_tail",
    "tail",
    "rump",
    "pelvis",
    "abdomen",
)


def _resolve_head_tail_keypoints(kp_order: Sequence[str]) -> Tuple[str, str]:
    """Select anterior (head) and posterior (tail) keypoints by anatomical name, with order fallback."""
    head_kp: Optional[str] = None
    tail_kp: Optional[str] = None
    for hint in _HEAD_HINTS:
        for kp in kp_order:
            low = str(kp).strip().lower()
            if low == hint or hint in low:
                head_kp = kp
                break
        if head_kp is not None:
            break
    for hint in _TAIL_HINTS:
        for kp in kp_order:
            if kp == head_kp:
                continue
            low = str(kp).strip().lower()
            if low == hint or hint in low:
                tail_kp = kp
                break
        if tail_kp is not None:
            break
    if head_kp is None:
        head_kp = next((kp for kp in kp_order if kp != tail_kp), kp_order[0])
    if tail_kp is None:
        tail_kp = next((kp for kp in reversed(kp_order) if kp != head_kp), kp_order[-1])
    return head_kp, tail_kp


def _flip_instance_180(
    inst: PoseInstance,
    *,
    head_kp: str,
    tail_kp: str,
) -> PoseInstance:
    """Invert a predicted skeleton 180 degrees around the head-tail midpoint."""
    p_head = inst.keypoints.get(head_kp)
    p_tail = inst.keypoints.get(tail_kp)
    if (
        p_head is not None
        and p_tail is not None
        and p_head.is_valid
        and p_tail.is_valid
    ):
        mx = 0.5 * (float(p_head.x) + float(p_tail.x))
        my = 0.5 * (float(p_head.y) + float(p_tail.y))
    else:
        c = _instance_centroid(inst)
        if c is None:
            return inst
        mx, my = c

    flipped: Dict[str, PosePoint] = {}
    for kn, pt in inst.keypoints.items():
        if pt.is_valid and int(pt.visibility) > 0:
            flipped[kn] = PosePoint(
                x=2.0 * mx - float(pt.x),
                y=2.0 * my - float(pt.y),
                visibility=pt.visibility,
                score=pt.score,
            )
        else:
            flipped[kn] = pt
    return PoseInstance(
        instance_name=inst.instance_name,
        keypoints=flipped,
        track_id=inst.track_id,
        skeleton_name=inst.skeleton_name,
        score=inst.score,
        is_predicted=inst.is_predicted,
    )


def correct_pose_heading_flips_viterbi(
    dataset: PoseDataset,
    *,
    max_gap_frames: int = 4,
    speed_thresh_px: float = 1.5,
    vel_weight: float = 2.0,
    trans_weight: float = 2.5,
    keep_prior: float = 0.20,
    link_tracks: bool = False,
    max_jump_px: float = 120.0,
) -> PoseDataset:
    """Global 2-state Viterbi DP to fix single- and multi-frame 180-deg heading flips.

    State ``+1`` retains the predicted pose; state ``-1`` rotates the skeleton 180 deg
    around its head-tail midpoint when sustained heading inversions contradict locomotion
    velocity and surrounding temporal orientation continuity.
    """
    work = (
        link_pose_tracks_hungarian(dataset, max_jump_px=max_jump_px)
        if link_tracks
        else dataset
    )
    ordered = sorted(work.frames, key=lambda f: int(f.frame_index))
    kp_order = list(work.keypoints)
    if len(ordered) < 3 or len(kp_order) < 2:
        return work

    head_kp, tail_kp = _resolve_head_tail_keypoints(kp_order)
    frame_insts: List[List[PoseInstance]] = [list(fr.instances) for fr in ordered]
    by_track: Dict[int, List[Tuple[int, int, int]]] = {}
    for fp, fr in enumerate(ordered):
        for ip, inst in enumerate(fr.instances):
            tid = int(inst.track_id) if inst.track_id is not None else ip
            by_track.setdefault(tid, []).append((fp, int(fr.frame_index), ip))

    for _tid, seq in by_track.items():
        n = len(seq)
        if n < 3:
            continue
        # Extract centroids, unit headings, and confidence per track step.
        centroids: List[Optional[Tuple[float, float]]] = []
        headings: List[Optional[Tuple[float, float]]] = []
        for fp, _fi, ip in seq:
            inst = frame_insts[fp][ip]
            centroids.append(_instance_centroid(inst))
            p0 = inst.keypoints.get(head_kp)
            p1 = inst.keypoints.get(tail_kp)
            if p0 is not None and p1 is not None and p0.is_valid and p1.is_valid:
                dx, dy = float(p0.x - p1.x), float(p0.y - p1.y)
                nrm = math.hypot(dx, dy)
                headings.append((dx / nrm, dy / nrm) if nrm > 3.0 else None)
            else:
                headings.append(None)

        # Estimate multi-frame locomotion direction (radius up to 3 frames) for velocity cue.
        emit_plus = np.full(n, float(keep_prior), dtype=np.float64)
        emit_minus = np.full(n, -float(keep_prior), dtype=np.float64)
        for i in range(n):
            hi = headings[i]
            ci = centroids[i]
            if hi is None or ci is None:
                continue
            # Look backward/forward within contiguous frames for clean velocity vector.
            lo = max(0, i - 3)
            hi_idx = min(n - 1, i + 3)
            while lo < i and (seq[i][1] - seq[lo][1]) > max_gap_frames * 2:
                lo += 1
            while hi_idx > i and (seq[hi_idx][1] - seq[i][1]) > max_gap_frames * 2:
                hi_idx -= 1
            c_lo, c_hi = centroids[lo], centroids[hi_idx]
            if c_lo is not None and c_hi is not None and hi_idx > lo:
                dt_f = float(max(1, seq[hi_idx][1] - seq[lo][1]))
                vx = (c_hi[0] - c_lo[0]) / dt_f
                vy = (c_hi[1] - c_lo[1]) / dt_f
                spd = math.hypot(vx, vy)
                thresh = max(float(speed_thresh_px), 1e-6)
                if spd >= float(speed_thresh_px) and spd > 1e-9:
                    dot_v = (vx * hi[0] + vy * hi[1]) / spd
                    scale_v = min(1.0, spd / (2.5 * thresh))
                    emit_plus[i] += float(vel_weight) * scale_v * dot_v
                    emit_minus[i] -= float(vel_weight) * scale_v * dot_v

        # Forward Viterbi DP over states 0 -> +1 (keep), 1 -> -1 (flip 180 deg).
        dp = np.zeros((n, 2), dtype=np.float64)
        back = np.zeros((n, 2), dtype=np.int32)
        dp[0, 0] = emit_plus[0]
        dp[0, 1] = emit_minus[0]
        signs = (1.0, -1.0)
        for i in range(1, n):
            gap = seq[i][1] - seq[i - 1][1]
            h_prev, h_cur = headings[i - 1], headings[i]
            if gap <= int(max_gap_frames) and h_prev is not None and h_cur is not None:
                raw_dot = h_prev[0] * h_cur[0] + h_prev[1] * h_cur[1]
                # Penalize sudden heading reversals between consecutive frames.
                t_scale = float(trans_weight) * (1.0 / max(1.0, float(gap)))
            else:
                raw_dot = 0.0
                t_scale = 0.0
            for cur_s in (0, 1):
                em = emit_plus[i] if cur_s == 0 else emit_minus[i]
                best_v = -1e18
                best_p = 0
                for prev_s in (0, 1):
                    tr = t_scale * signs[prev_s] * signs[cur_s] * raw_dot
                    cand = dp[i - 1, prev_s] + tr + em
                    if cand > best_v:
                        best_v = cand
                        best_p = prev_s
                dp[i, cur_s] = best_v
                back[i, cur_s] = best_p

        states = [0] * n
        states[n - 1] = 0 if dp[n - 1, 0] >= dp[n - 1, 1] else 1
        for i in range(n - 2, -1, -1):
            states[i] = int(back[i + 1, states[i + 1]])

        for i, st in enumerate(states):
            if st == 1:
                fp, _fi, ip = seq[i]
                frame_insts[fp][ip] = _flip_instance_180(
                    frame_insts[fp][ip], head_kp=head_kp, tail_kp=tail_kp
                )

    out_frames = [
        PoseFrame(
            frame_index=fr.frame_index,
            instances=insts,
            image_path=fr.image_path,
            image_width=fr.image_width,
            image_height=fr.image_height,
            video_name=fr.video_name,
            source_image_path=fr.source_image_path,
            source_json_path=fr.source_json_path,
        )
        for fr, insts in zip(ordered, frame_insts)
    ]
    return PoseDataset(
        frames=out_frames,
        keypoints=list(work.keypoints),
        edges=list(work.edges),
        symmetry_pairs=list(work.symmetry_pairs),
        instances=list(work.instances),
        multi_animal=work.multi_animal,
        source_format=work.source_format,
    )


def smooth_pose_dataset_temporal(
    dataset: PoseDataset,
    *,
    fps: float = 30.0,
    min_cutoff: float = 3.5,
    beta: float = 0.08,
    d_cutoff: float = 1.0,
    max_gap_frames: int = 4,
    guard_180_flip: bool = True,
    viterbi_heading: bool = False,
    confidence_weighted: bool = False,
    link_tracks: bool = True,
    max_jump_px: float = 120.0,
    frame_embeddings: Optional[Dict[int, Sequence[Optional[np.ndarray]]]] = None,
    appearance_weight: float = 220.0,
    appearance_gate: float = 0.38,
    reid_gallery_frames: int = 3000,
    max_animals: Optional[int] = None,
) -> PoseDataset:
    """Apply gap-safe One-Euro temporal smoothing + isolated or Viterbi 180-deg flip suppression."""
    work = (
        link_pose_tracks_hungarian(
            dataset,
            max_jump_px=max_jump_px,
            frame_embeddings=frame_embeddings,
            appearance_weight=appearance_weight,
            appearance_gate=appearance_gate,
            reid_gallery_frames=reid_gallery_frames,
            max_animals=max_animals,
        )
        if link_tracks
        else dataset
    )
    if viterbi_heading:
        work = correct_pose_heading_flips_viterbi(
            work, max_gap_frames=max_gap_frames, link_tracks=False
        )
    ordered = sorted(work.frames, key=lambda f: int(f.frame_index))
    if len(ordered) < 2:
        return work

    kp_order = list(work.keypoints)
    # Group references per track_id: list of (frame_pos, frame_index, inst_pos)
    by_track: Dict[int, List[Tuple[int, int, int]]] = {}
    frame_insts: List[List[PoseInstance]] = [list(fr.instances) for fr in ordered]
    for fp, fr in enumerate(ordered):
        for ip, inst in enumerate(fr.instances):
            tid = int(inst.track_id) if inst.track_id is not None else ip
            by_track.setdefault(tid, []).append((fp, int(fr.frame_index), ip))

    # 1. Isolated 180-deg heading-flip guard (interpolates 1-2 frame head<->tail inversions).
    if guard_180_flip and len(kp_order) >= 2:
        head_kp, tail_kp = _resolve_head_tail_keypoints(kp_order)
        for _tid, seq in by_track.items():
            if len(seq) < 3:
                continue
            headings: List[Optional[Tuple[float, float]]] = []
            for fp, _fi, ip in seq:
                inst = frame_insts[fp][ip]
                p0 = inst.keypoints.get(head_kp)
                p1 = inst.keypoints.get(tail_kp)
                if p0 is not None and p1 is not None and p0.is_valid and p1.is_valid:
                    dx, dy = float(p0.x - p1.x), float(p0.y - p1.y)
                    nrm = math.hypot(dx, dy)
                    headings.append((dx / nrm, dy / nrm) if nrm > 3.0 else None)
                else:
                    headings.append(None)

            for i in range(1, len(seq) - 1):
                h_prev, h_cur, h_next = headings[i - 1], headings[i], headings[i + 1]
                if h_prev is None or h_cur is None or h_next is None:
                    continue
                if (seq[i][1] - seq[i - 1][1]) > max_gap_frames or (
                    seq[i + 1][1] - seq[i][1]
                ) > max_gap_frames:
                    continue
                dot_pn = h_prev[0] * h_next[0] + h_prev[1] * h_next[1]
                dot_pc = h_prev[0] * h_cur[0] + h_prev[1] * h_cur[1]
                dot_cn = h_cur[0] * h_next[0] + h_cur[1] * h_next[1]
                if dot_pn > 0.45 and dot_pc < -0.45 and dot_cn < -0.45:
                    fp_p, _f0, ip_p = seq[i - 1]
                    fp_c, _f1, ip_c = seq[i]
                    fp_n, _f2, ip_n = seq[i + 1]
                    inst_p = frame_insts[fp_p][ip_p]
                    inst_c = frame_insts[fp_c][ip_c]
                    inst_n = frame_insts[fp_n][ip_n]
                    fixed_kps = dict(inst_c.keypoints)
                    for kn in kp_order:
                        pp = inst_p.keypoints.get(kn)
                        pn = inst_n.keypoints.get(kn)
                        pc = inst_c.keypoints.get(kn)
                        if (
                            pp is not None
                            and pn is not None
                            and pp.is_valid
                            and pn.is_valid
                        ):
                            fixed_kps[kn] = PosePoint(
                                x=0.5 * (pp.x + pn.x),
                                y=0.5 * (pp.y + pn.y),
                                visibility=pc.visibility if pc is not None else 2,
                                score=pc.score if pc is not None else 0.5,
                            )
                    frame_insts[fp_c][ip_c] = PoseInstance(
                        instance_name=inst_c.instance_name,
                        keypoints=fixed_kps,
                        track_id=inst_c.track_id,
                        skeleton_name=inst_c.skeleton_name,
                        score=inst_c.score,
                        is_predicted=inst_c.is_predicted,
                    )
                    p0_fix = fixed_kps.get(head_kp)
                    p1_fix = fixed_kps.get(tail_kp)
                    if (
                        p0_fix is not None
                        and p1_fix is not None
                        and p0_fix.is_valid
                        and p1_fix.is_valid
                    ):
                        dx_f = float(p0_fix.x - p1_fix.x)
                        dy_f = float(p0_fix.y - p1_fix.y)
                        nrm_f = math.hypot(dx_f, dy_f)
                        headings[i] = (
                            (dx_f / nrm_f, dy_f / nrm_f) if nrm_f > 3.0 else None
                        )
                    else:
                        headings[i] = None

    # 2. Velocity-adaptive One-Euro temporal filter (strictly reset across frame gaps).
    dt_base = 1.0 / max(1.0, float(fps))
    for _tid, seq in by_track.items():
        state: Dict[str, Tuple[int, float, float, float, float]] = {}
        for fp, fi, ip in seq:
            inst = frame_insts[fp][ip]
            new_kps = dict(inst.keypoints)
            for kn, pt in inst.keypoints.items():
                if not pt.is_valid or int(pt.visibility) <= 0:
                    continue
                x, y = float(pt.x), float(pt.y)
                prev = state.get(kn)
                if (
                    prev is None
                    or (fi - prev[0]) <= 0
                    or (fi - prev[0]) > int(max_gap_frames)
                ):
                    state[kn] = (fi, x, y, 0.0, 0.0)
                    continue
                pf, px, py, pdx, pdy = prev
                dt = float(fi - pf) * dt_base
                dx = (x - px) / dt
                dy = (y - py) / dt
                a_d = _one_euro_alpha(d_cutoff, dt)
                edx = a_d * dx + (1.0 - a_d) * pdx
                edy = a_d * dy + (1.0 - a_d) * pdy
                eff_min_cutoff = float(min_cutoff)
                if confidence_weighted and pt.score is not None:
                    sc = max(0.0, min(1.0, float(pt.score)))
                    # Preserve crisp high-confidence peaks while strongly damping uncertain frames.
                    eff_min_cutoff *= 0.4 + 2.8 * (sc * sc)
                cutoff = eff_min_cutoff + float(beta) * math.hypot(edx, edy)
                a_x = _one_euro_alpha(cutoff, dt)
                sx = a_x * x + (1.0 - a_x) * px
                sy = a_x * y + (1.0 - a_x) * py
                state[kn] = (fi, sx, sy, edx, edy)
                new_kps[kn] = PosePoint(
                    x=sx,
                    y=sy,
                    visibility=pt.visibility,
                    score=pt.score,
                )
            frame_insts[fp][ip] = PoseInstance(
                instance_name=inst.instance_name,
                keypoints=new_kps,
                track_id=inst.track_id,
                skeleton_name=inst.skeleton_name,
                score=inst.score,
                is_predicted=inst.is_predicted,
            )

    out_frames = [
        PoseFrame(
            frame_index=fr.frame_index,
            instances=insts,
            image_path=fr.image_path,
            image_width=fr.image_width,
            image_height=fr.image_height,
            video_name=fr.video_name,
            source_image_path=fr.source_image_path,
            source_json_path=fr.source_json_path,
        )
        for fr, insts in zip(ordered, frame_insts)
    ]
    return PoseDataset(
        frames=out_frames,
        keypoints=list(work.keypoints),
        edges=list(work.edges),
        symmetry_pairs=list(work.symmetry_pairs),
        instances=list(work.instances),
        multi_animal=work.multi_animal,
        source_format=work.source_format,
    )


def evaluate_pose_tracking_vs_csv(
    pred_dataset: PoseDataset,
    tracking_csv: str | Path,
    *,
    instance_filter: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compare predicted pose instance centroids & track IDs against an Annolid tracking CSV."""
    csv_path = Path(tracking_csv).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Tracking CSV not found: {csv_path}")

    allowed = {s.lower() for s in instance_filter} if instance_filter else None
    gt_by_frame: Dict[int, List[Tuple[str, float, float]]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                fi = int(float(row.get("frame_number") or row.get("frame") or -1))
                cx = float(row.get("cx") or "nan")
                cy = float(row.get("cy") or "nan")
            except (TypeError, ValueError):
                continue
            if fi < 0 or not (math.isfinite(cx) and math.isfinite(cy)):
                continue
            name = str(row.get("instance_name") or "animal").strip()
            if allowed is not None and name.lower() not in allowed:
                continue
            gt_by_frame.setdefault(fi, []).append((name, cx, cy))

    dists: List[float] = []
    matched = 0
    total_gt = 0
    gt_to_last_tid: Dict[str, int] = {}
    id_switches = 0

    for fr in sorted(pred_dataset.frames, key=lambda f: int(f.frame_index)):
        gt_items = gt_by_frame.get(int(fr.frame_index))
        if not gt_items:
            continue
        total_gt += len(gt_items)
        pred_cs: List[Tuple[int, float, float]] = []
        for idx, inst in enumerate(fr.instances):
            c = _instance_centroid(inst)
            if c is not None:
                tid = int(inst.track_id) if inst.track_id is not None else idx
                pred_cs.append((tid, c[0], c[1]))
        if not pred_cs:
            continue
        cost = np.zeros((len(gt_items), len(pred_cs)), dtype=np.float64)
        for gi, (_gn, gx, gy) in enumerate(gt_items):
            for pi, (_tid, px, py) in enumerate(pred_cs):
                cost[gi, pi] = math.hypot(gx - px, gy - py)
        for gi, pi in _hungarian_min(cost):
            d = float(cost[gi, pi])
            dists.append(d)
            matched += 1
            gn = gt_items[gi][0]
            tid = pred_cs[pi][0]
            if gn in gt_to_last_tid and gt_to_last_tid[gn] != tid:
                id_switches += 1
            gt_to_last_tid[gn] = tid

    arr = (
        np.asarray(dists, dtype=np.float64)
        if dists
        else np.empty((0,), dtype=np.float64)
    )
    return {
        "frames_evaluated": len(
            [f for f in pred_dataset.frames if int(f.frame_index) in gt_by_frame]
        ),
        "total_gt_instances": int(total_gt),
        "matched_instances": int(matched),
        "detection_recall": round(float(matched) / float(max(1, total_gt)), 4),
        "centroid_rmse_px": round(float(np.sqrt(np.mean(arr * arr))), 3)
        if arr.size
        else None,
        "centroid_p50_px": round(float(np.percentile(arr, 50)), 3)
        if arr.size
        else None,
        "centroid_p90_px": round(float(np.percentile(arr, 90)), 3)
        if arr.size
        else None,
        "id_switches": int(id_switches),
    }


def _convex_hull_area_2d(points: Sequence[Tuple[float, float]]) -> float:
    """Pure-Python Andrew's monotone chain convex hull area (zero external deps)."""
    pts = sorted({(float(x), float(y)) for x, y in points})
    if len(pts) < 3:
        return 0.0

    def _cross(
        o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]
    ) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[Tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: List[Tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return 0.0
    area2 = 0.0
    n = len(hull)
    for i in range(n):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    return 0.5 * abs(area2)


def compute_pose_jitter_score(
    dataset: PoseDataset,
    *,
    score_threshold: float = 0.0,
    max_gap_frames: int = 2,
) -> Dict[str, Any]:
    """Compute SuperAnimal unsupervised pose jitter metric (mean |centered speed|).

    For each track and keypoint, computes frame-to-frame Euclidean speeds ``v_t``,
    centers them around the trajectory mean speed ``|v_t - mean(v)|``, and averages
    across keypoints and tracks (lower = smoother temporal predictions).
    """
    ordered = sorted(dataset.frames, key=lambda f: int(f.frame_index))
    tracks: Dict[Tuple[int, str], List[Tuple[int, float, float]]] = {}
    for fr in ordered:
        fi = int(fr.frame_index)
        for idx, inst in enumerate(fr.instances):
            tid = int(inst.track_id) if inst.track_id is not None else (idx + 1)
            for kp_name, pt in inst.keypoints.items():
                if not pt.is_valid or int(pt.visibility) <= 0:
                    continue
                sc = float(pt.score) if pt.score is not None else 1.0
                if sc < float(score_threshold):
                    continue
                tracks.setdefault((tid, kp_name), []).append(
                    (fi, float(pt.x), float(pt.y))
                )

    per_kp_jitters: Dict[str, List[float]] = {}
    all_centered: List[float] = []
    for (_tid, kp_name), seq in tracks.items():
        if len(seq) < 3:
            continue
        speeds: List[float] = []
        for (f0, x0, y0), (f1, x1, y1) in zip(seq, seq[1:]):
            dt = f1 - f0
            if 1 <= dt <= int(max_gap_frames):
                speeds.append(math.hypot(x1 - x0, y1 - y0) / float(dt))
        if len(speeds) < 2:
            continue
        arr = np.asarray(speeds, dtype=np.float64)
        centered = np.abs(arr - float(np.mean(arr)))
        val = float(np.mean(centered))
        per_kp_jitters.setdefault(kp_name, []).append(val)
        all_centered.extend(centered.tolist())

    return {
        "jitter_mean_px": round(float(np.mean(all_centered)), 4)
        if all_centered
        else 0.0,
        "jitter_median_px": round(float(np.median(all_centered)), 4)
        if all_centered
        else 0.0,
        "num_speed_samples": len(all_centered),
        "per_keypoint_jitter_px": {
            k: round(float(np.mean(vs)), 4) for k, vs in sorted(per_kp_jitters.items())
        },
    }


def compute_convex_hull_area_stability(
    dataset: PoseDataset,
    *,
    score_threshold: float = 0.0,
    max_gap_frames: int = 2,
) -> Dict[str, Any]:
    """Compute SuperAnimal convex-hull body area time series and temporal stability."""
    ordered = sorted(dataset.frames, key=lambda f: int(f.frame_index))
    track_areas: Dict[int, List[Tuple[int, float]]] = {}
    for fr in ordered:
        fi = int(fr.frame_index)
        for idx, inst in enumerate(fr.instances):
            tid = int(inst.track_id) if inst.track_id is not None else (idx + 1)
            pts = [
                (float(pt.x), float(pt.y))
                for pt in inst.keypoints.values()
                if pt.is_valid
                and int(pt.visibility) > 0
                and (pt.score is None or float(pt.score) >= float(score_threshold))
            ]
            if len(pts) >= 3:
                track_areas.setdefault(tid, []).append((fi, _convex_hull_area_2d(pts)))

    all_areas: List[float] = []
    rel_deltas: List[float] = []
    for _tid, seq in track_areas.items():
        for _fi, area in seq:
            all_areas.append(area)
        for (f0, a0), (f1, a1) in zip(seq, seq[1:]):
            dt = f1 - f0
            if 1 <= dt <= int(max_gap_frames):
                denom = max(1.0, 0.5 * (a0 + a1))
                rel_deltas.append(abs(a1 - a0) / (denom * float(dt)))

    if not all_areas:
        return {
            "mean_area_px2": 0.0,
            "std_area_px2": 0.0,
            "area_cv": 0.0,
            "mean_rel_step_change": 0.0,
            "num_samples": 0,
        }
    arr = np.asarray(all_areas, dtype=np.float64)
    mean_a = float(np.mean(arr))
    std_a = float(np.std(arr))
    return {
        "mean_area_px2": round(mean_a, 2),
        "std_area_px2": round(std_a, 2),
        "area_cv": round(std_a / max(1e-6, mean_a), 4),
        "mean_rel_step_change": round(float(np.mean(rel_deltas)), 4)
        if rel_deltas
        else 0.0,
        "num_samples": int(arr.size),
    }


def compute_keypoint_drop_rate(
    dataset: PoseDataset,
    *,
    score_threshold: float = 0.10,
    keypoints: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute SuperAnimal keypoint-dropping metric for catastrophic-forgetting evaluation.

    Counts how many expected keypoints per detected instance are missing or fall below
    ``score_threshold`` (lower = better retention of superset keypoints).
    """
    kp_list = (
        [str(k) for k in keypoints]
        if keypoints is not None
        else list(dataset.keypoints or dataset.resolved_keypoints())
    )
    if not kp_list:
        return {
            "mean_dropped_per_instance": 0.0,
            "drop_fraction": 0.0,
            "num_instances": 0,
            "num_keypoints": 0,
            "per_keypoint_drop_rate": {},
        }

    n_inst = 0
    dropped_total = 0
    dropped_per_kp = {k: 0 for k in kp_list}
    for fr in dataset.frames:
        for inst in fr.instances:
            n_inst += 1
            for k in kp_list:
                pt = inst.keypoints.get(k)
                sc = (
                    float(pt.score)
                    if (pt is not None and pt.score is not None)
                    else 1.0
                )
                if pt is None or not pt.is_valid or sc < float(score_threshold):
                    dropped_total += 1
                    dropped_per_kp[k] += 1

    denom_inst = max(1, n_inst)
    return {
        "mean_dropped_per_instance": round(float(dropped_total) / float(denom_inst), 4),
        "drop_fraction": round(
            float(dropped_total) / float(denom_inst * len(kp_list)), 4
        ),
        "num_instances": int(n_inst),
        "num_keypoints": len(kp_list),
        "per_keypoint_drop_rate": {
            k: round(float(v) / float(denom_inst), 4) for k, v in dropped_per_kp.items()
        },
    }
