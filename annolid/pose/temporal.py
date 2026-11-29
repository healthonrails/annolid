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
    "smooth_pose_dataset_temporal",
    "evaluate_pose_tracking_vs_csv",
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


def smooth_pose_dataset_temporal(
    dataset: PoseDataset,
    *,
    fps: float = 30.0,
    min_cutoff: float = 3.5,
    beta: float = 0.08,
    d_cutoff: float = 1.0,
    max_gap_frames: int = 4,
    guard_180_flip: bool = True,
    link_tracks: bool = True,
    max_jump_px: float = 120.0,
) -> PoseDataset:
    """Apply gap-safe One-Euro temporal smoothing + isolated 180-deg flip suppression."""
    work = (
        link_pose_tracks_hungarian(dataset, max_jump_px=max_jump_px)
        if link_tracks
        else dataset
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
        head_kp, tail_kp = kp_order[0], kp_order[-1]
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
                cutoff = float(min_cutoff) + float(beta) * math.hypot(edx, edy)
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
