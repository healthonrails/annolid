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
    "link_pose_tracks_hungarian",
    "correct_pose_heading_flips_viterbi",
    "smooth_pose_dataset_temporal",
    "evaluate_pose_tracking_vs_csv",
    "compute_pose_jitter_score",
    "compute_convex_hull_area_stability",
    "compute_keypoint_drop_rate",
]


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


def link_pose_tracks_hungarian(
    dataset: PoseDataset,
    *,
    max_jump_px: float = 120.0,
    max_missing_frames: int = 15,
) -> PoseDataset:
    """Assign temporally persistent ``track_id``s across frames via velocity-guided Hungarian matching."""
    ordered = sorted(dataset.frames, key=lambda f: int(f.frame_index))
    active: Dict[int, Dict[str, Any]] = {}
    next_tid = 1
    out_frames: List[PoseFrame] = []

    for fr in ordered:
        f_idx = int(fr.frame_index)
        # Expire stale tracks.
        stale = [
            tid
            for tid, st in active.items()
            if (f_idx - int(st["last_frame"])) > int(max_missing_frames)
        ]
        for tid in stale:
            del active[tid]

        tids = sorted(active.keys())
        insts = list(fr.instances)
        assigned: Dict[int, int] = {}

        if tids and insts:
            cost = np.full((len(tids), len(insts)), 1e6, dtype=np.float64)
            for ri, tid in enumerate(tids):
                st = active[tid]
                dt = max(1, f_idx - int(st["last_frame"]))
                vx, vy = st["vel"]
                pred_vel = (vx * min(dt, 3), vy * min(dt, 3))
                for ci, inst in enumerate(insts):
                    d = _pose_pair_distance(st["inst"], inst, pred_vel)
                    if d <= float(max_jump_px) * min(float(dt), 3.0):
                        cost[ri, ci] = d
            for ri, ci in _hungarian_min(cost):
                if cost[ri, ci] < 1e5:
                    assigned[ci] = tids[ri]

        new_insts: List[PoseInstance] = []
        for ci, inst in enumerate(insts):
            tid = assigned.get(ci)
            if tid is None:
                tid = next_tid
                next_tid += 1
            prev = active.get(tid)
            cur_c = _instance_centroid(inst)
            vel = (0.0, 0.0)
            if prev is not None and cur_c is not None and prev["centroid"] is not None:
                dt = max(1, f_idx - int(prev["last_frame"]))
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
            active[tid] = {
                "inst": linked,
                "last_frame": f_idx,
                "centroid": cur_c,
                "vel": vel,
            }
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
) -> PoseDataset:
    """Apply gap-safe One-Euro temporal smoothing + isolated or Viterbi 180-deg flip suppression."""
    work = (
        link_pose_tracks_hungarian(dataset, max_jump_px=max_jump_px)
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
