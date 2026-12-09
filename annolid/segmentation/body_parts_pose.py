"""Body-frame pose, geodesic spine, medial bone, and keypoint skeleton geometry
helpers for intra-instance body-part segmentation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import logging
import math
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from annolid.segmentation.body_parts_geometry import (
    _bridge_disconnected_mask_islands,
    _build_csr_geodesic_graph,
    _l2_normalize_vec,
    compute_masked_geodesic_distances,
)
from annolid.utils.body_part_shapes import (
    classify_keypoint_junction_role,
    infer_intra_part_skeleton_edges,
    infer_part_from_keypoint_name,
    keypoint_axial_polarity,
)

if TYPE_CHECKING:
    from annolid.segmentation.body_parts_scoring import BodyPartPrototype

logger = logging.getLogger(__name__)

__all__ = [
    "BodyFramePose",
    "KeypointGuidedSeedGeometry",
    "_build_keypoint_guided_seed_geometry",
    "_compute_geodesic_spine_pair",
    "_estimate_intrinsic_appearance_dipole",
    "_trace_medial_bone_on_canvas",
    "build_keypoint_guided_seed_geometry",
    "compute_geodesic_spine_pair",
    "estimate_body_frame_pose",
    "estimate_intrinsic_appearance_dipole",
    "trace_medial_bone_on_canvas",
]


@dataclass(frozen=True, slots=True)
class BodyFramePose:
    """Oriented 2D canonical coordinate frame of an animal instance mask."""

    centroid_x: float
    centroid_y: float
    axial_vec: Tuple[float, float]
    lateral_vec: Tuple[float, float]
    axial_scale: float
    lateral_scale: float
    aspect_ratio: float
    u_map: np.ndarray
    v_map: np.ndarray
    thickness_map: np.ndarray
    tortuosity: float = 1.0
    anterior_xy: Tuple[float, float] = (0.0, 0.0)


@dataclass(slots=True)
class KeypointGuidedSeedGeometry:
    """Resolved keypoint-guided skeleton geometry and seed masks inside a work crop."""

    part_labels: List[str]
    grouped_pts: Dict[str, List[Tuple[float, float]]]
    seed_masks: List[np.ndarray]
    local_width: np.ndarray
    limb_width: np.ndarray
    radius: int
    cran_depth: float
    neck_raw_pts: List[Tuple[float, float]]
    cervical_plane: Optional[Tuple[float, float, float, float, float]]
    has_torso: bool
    has_head: bool


def estimate_intrinsic_appearance_dipole(
    fg_feats: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    fg_thickness: np.ndarray,
) -> Tuple[float, float]:
    """Deterministic, rotation-covariant 2D appearance/morphology dipole for circular masks."""
    num_fg = int(dx.size)
    if num_fg < 6:
        return 0.0, 0.0
    centered = fg_feats - fg_feats.mean(axis=1, keepdims=True)
    q = centered.std(axis=1).astype(np.float32)
    if float(np.linalg.norm(q)) > 1e-6:
        q = _l2_normalize_vec(q)
        for _ in range(5):
            scores = q @ centered
            q_next = centered @ scores
            if float(np.linalg.norm(q_next)) <= 1e-6:
                break
            q = _l2_normalize_vec(q_next)
        scores = q @ centered
        score_span = float(scores.max() - scores.min())
        if score_span > 1e-5:
            pos_pole = scores >= float(np.percentile(scores, 70))
            neg_pole = scores <= float(np.percentile(scores, 30))
            if np.any(pos_pole) and np.any(neg_pole):
                # Rotation-invariant polarity functional over pixel feature energy + thickness.
                feat_energy = (
                    np.linalg.norm(centered, axis=0)
                    + 0.35 * fg_thickness
                    - 0.25 * fg_feats[0]
                )
                if float(feat_energy[pos_pole].mean()) < float(
                    feat_energy[neg_pole].mean()
                ):
                    pos_pole, neg_pole = neg_pole, pos_pole
                vx = float(dx[pos_pole].mean() - dx[neg_pole].mean())
                vy = float(dy[pos_pole].mean() - dy[neg_pole].mean())
                if math.hypot(vx, vy) > 1e-4:
                    return vx, vy

    # Pure morphological fallback when interior appearance is completely uniform.
    vx_t = float(np.mean(dx * fg_thickness))
    vy_t = float(np.mean(dy * fg_thickness))
    return vx_t, vy_t


def compute_geodesic_spine_pair(
    main_comp: np.ndarray,
    s0_y: int,
    s0_x: int,
) -> Optional[
    Tuple[
        int,
        int,
        int,
        int,
        float,
        float,
        Optional[np.ndarray],
        Optional[np.ndarray],
    ]
]:
    """Compute intrinsic geodesic diameter endpoints and distance fields reusing a single graph."""
    wh, ww = main_comp.shape
    csr_built = _build_csr_geodesic_graph(
        main_comp, np.ones((wh, ww), dtype=np.float32)
    )
    if csr_built is not None:
        from scipy.sparse.csgraph import dijkstra as _csr_dijkstra

        g_sp, n_ids, g_ys, g_xs = csr_built
        s0_node = int(n_ids[s0_y, s0_x])
        if s0_node < 0:
            return None
        d0_fg = _csr_dijkstra(g_sp, directed=False, indices=[s0_node], min_only=True)
        fin0 = np.flatnonzero(np.isfinite(d0_fg))
        if fin0.size == 0:
            return None
        e1_fg = int(fin0[int(np.argmax(d0_fg[fin0]))])
        e1_y, e1_x = int(g_ys[e1_fg]), int(g_xs[e1_fg])
        d1_fg = _csr_dijkstra(g_sp, directed=False, indices=[e1_fg], min_only=True)
        fin1 = np.flatnonzero(np.isfinite(d1_fg))
        if fin1.size == 0:
            return None
        e2_fg = int(fin1[int(np.argmax(d1_fg[fin1]))])
        e2_y, e2_x = int(g_ys[e2_fg]), int(g_xs[e2_fg])
        d_geo = float(d1_fg[e2_fg])
        d_euc = math.hypot(float(e1_x - e2_x), float(e1_y - e2_y))
        tort = float(d_geo / max(1.0, d_euc))
        if tort > 1.18 and d_geo > 6.0:
            d2_fg = _csr_dijkstra(g_sp, directed=False, indices=[e2_fg], min_only=True)
            d1 = np.full((wh, ww), np.inf, dtype=np.float32)
            d2 = np.full((wh, ww), np.inf, dtype=np.float32)
            d1[g_ys, g_xs] = d1_fg.astype(np.float32)
            d2[g_ys, g_xs] = d2_fg.astype(np.float32)
            return e1_x, e1_y, e2_x, e2_y, d_geo, tort, d1, d2
        return e1_x, e1_y, e2_x, e2_y, d_geo, tort, None, None

    seed0 = np.zeros((wh, ww), dtype=bool)
    seed0[s0_y, s0_x] = True
    d0 = compute_masked_geodesic_distances([seed0], main_comp, edge_weight=0.0)[0]
    fin0_m = np.isfinite(d0)
    if not np.any(fin0_m):
        return None
    fy0, fx0 = np.nonzero(fin0_m)
    e1_i = int(np.argmax(d0[fin0_m]))
    e1_y, e1_x = int(fy0[e1_i]), int(fx0[e1_i])
    seed1 = np.zeros((wh, ww), dtype=bool)
    seed1[e1_y, e1_x] = True
    d1 = compute_masked_geodesic_distances([seed1], main_comp, edge_weight=0.0)[0]
    fin1_m = np.isfinite(d1)
    if not np.any(fin1_m):
        return None
    fy1, fx1 = np.nonzero(fin1_m)
    e2_i = int(np.argmax(d1[fin1_m]))
    e2_y, e2_x = int(fy1[e2_i]), int(fx1[e2_i])
    d_geo = float(d1[e2_y, e2_x])
    d_euc = math.hypot(float(e1_x - e2_x), float(e1_y - e2_y))
    tort = float(d_geo / max(1.0, d_euc))
    if tort > 1.18 and d_geo > 6.0:
        seed2 = np.zeros((wh, ww), dtype=bool)
        seed2[e2_y, e2_x] = True
        d2 = compute_masked_geodesic_distances([seed2], main_comp, edge_weight=0.0)[0]
        return e1_x, e1_y, e2_x, e2_y, d_geo, tort, d1, d2
    return e1_x, e1_y, e2_x, e2_y, d_geo, tort, None, None


def trace_medial_bone_on_canvas(
    canvas: np.ndarray,
    work_mask: np.ndarray,
    thickness_map: np.ndarray,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    radius: int,
    *,
    prefer_thin: bool = False,
) -> None:
    """Draw bone ``p0 -> p1`` on ``canvas``, following the curved silhouette if chord leaves ``work_mask``."""
    wh, ww = work_mask.shape
    x0_i = int(np.clip(round(p0[0]), 0, ww - 1))
    y0_i = int(np.clip(round(p0[1]), 0, wh - 1))
    x1_i = int(np.clip(round(p1[0]), 0, ww - 1))
    y1_i = int(np.clip(round(p1[1]), 0, wh - 1))
    chord_len = math.hypot(float(x1_i - x0_i), float(y1_i - y0_i))
    if chord_len <= 3.0:
        cv2.line(canvas, (x0_i, y0_i), (x1_i, y1_i), 1, thickness=max(1, radius))
        return

    # Sample chord interior to detect if straight line crosses background air (e.g. C-curved tail/spine).
    n_samples = max(4, int(round(chord_len)))
    ts = np.linspace(0.12, 0.88, n_samples)
    sx_arr = np.clip(np.rint(x0_i + ts * (x1_i - x0_i)).astype(np.int32), 0, ww - 1)
    sy_arr = np.clip(np.rint(y0_i + ts * (y1_i - y0_i)).astype(np.int32), 0, wh - 1)
    if bool(np.all(work_mask[sy_arr, sx_arr])):
        if not prefer_thin or float(np.max(thickness_map[sy_arr, sx_arr])) <= 0.36:
            cv2.line(canvas, (x0_i, y0_i), (x1_i, y1_i), 1, thickness=max(1, radius))
            return

    t_clamped = np.maximum(0.0, thickness_map)
    if prefer_thin:
        # Appendage bones (tail / limbs) must stay inside thin protrusions and never shortcut through the fat trunk!
        medial_cost = (1.0 + 8.0 * np.maximum(0.0, t_clamped - 0.28)).astype(np.float32)
    else:
        # Axial trunk / cranial bones hug the thick medial spine rather than grazing outer contours.
        medial_cost = (1.0 / (0.25 + t_clamped)).astype(np.float32)

    csr_graph = _build_csr_geodesic_graph(work_mask, medial_cost)
    if csr_graph is not None:
        try:
            from scipy.sparse.csgraph import dijkstra as _csr_dijkstra

            g_sp, n_ids, g_ys, g_xs = csr_graph
            n0 = int(n_ids[y0_i, x0_i])
            if n0 < 0:
                n0 = int(np.argmin((g_xs - p0[0]) ** 2 + (g_ys - p0[1]) ** 2))
            n1 = int(n_ids[y1_i, x1_i])
            if n1 < 0:
                n1 = int(np.argmin((g_xs - p1[0]) ** 2 + (g_ys - p1[1]) ** 2))
            if n0 >= 0 and n1 >= 0 and n0 != n1:
                dists, preds = _csr_dijkstra(
                    g_sp,
                    directed=False,
                    indices=n0,
                    return_predecessors=True,
                )
                if np.isfinite(dists[n1]):
                    cur = n1
                    pts_path: List[Tuple[int, int]] = []
                    arc_px = 0.0
                    steps = 0
                    max_steps = int(g_xs.size) + 2
                    while cur >= 0 and steps < max_steps:
                        pt_xy = (int(g_xs[cur]), int(g_ys[cur]))
                        if pts_path:
                            arc_px += math.hypot(
                                pt_xy[0] - pts_path[-1][0],
                                pt_xy[1] - pts_path[-1][1],
                            )
                        pts_path.append(pt_xy)
                        if cur == n0:
                            break
                        cur = int(preds[cur])
                        steps += 1
                    if len(pts_path) >= 2 and arc_px <= max(8.0, 2.5 * chord_len):
                        if prefer_thin:
                            path_t = [
                                float(thickness_map[py, px]) for px, py in pts_path
                            ]
                            if float(np.percentile(path_t, 85)) > 0.40:
                                return
                        poly_arr = np.asarray(pts_path, dtype=np.int32).reshape(
                            -1, 1, 2
                        )
                        cv2.polylines(
                            canvas,
                            [poly_arr],
                            isClosed=False,
                            color=1,
                            thickness=max(1, radius),
                        )
                        return
        except ImportError:
            logger.debug(
                "scipy.sparse.csgraph unavailable; falling back to straight bone line",
                exc_info=True,
            )
    if not prefer_thin:
        cv2.line(canvas, (x0_i, y0_i), (x1_i, y1_i), 1, thickness=max(1, radius))


def _compute_mask_pca_frame(
    xs_f: np.ndarray,
    ys_f: np.ndarray,
    *,
    prev_pose: Optional[BodyFramePose],
) -> Tuple[
    float,
    float,
    np.ndarray,
    np.ndarray,
    float,
    float,
    float,
    float,
    float,
]:
    """Compute centroid, principal axis, aspect ratio, and axial/lateral scales."""
    mx = float(xs_f.mean())
    my = float(ys_f.mean())
    dx = xs_f - mx
    dy = ys_f - my

    cxx = float(np.mean(dx * dx))
    cyy = float(np.mean(dy * dy))
    cxy = float(np.mean(dx * dy))
    trace = cxx + cyy
    disc = math.sqrt(max(0.0, (cxx - cyy) ** 2 + 4.0 * cxy * cxy))
    lam1 = max(0.25, 0.5 * (trace + disc))
    lam2 = max(0.25, 0.5 * (trace - disc))
    aspect_ratio = math.sqrt(lam1 / max(lam2, 1e-6))

    if disc < 1e-4 and prev_pose is not None:
        pca_x, pca_y = prev_pose.axial_vec
    elif abs(cxy) > 1e-6 or cxx >= cyy:
        vx = lam1 - cyy
        vy = cxy
        norm = math.hypot(vx, vy)
        pca_x, pca_y = (1.0, 0.0) if norm <= 1e-6 else (vx / norm, vy / norm)
    else:
        vx = cxy
        vy = lam1 - cxx
        norm = math.hypot(vx, vy)
        pca_x, pca_y = (0.0, 1.0) if norm <= 1e-6 else (vx / norm, vy / norm)

    axial_scale = max(3.0, 2.0 * math.sqrt(lam1))
    lateral_scale = max(3.0, 2.0 * math.sqrt(lam2))
    return (
        mx,
        my,
        dx,
        dy,
        aspect_ratio,
        pca_x,
        pca_y,
        axial_scale,
        lateral_scale,
    )


def _extract_keypoint_direction(
    keypoints_work: Optional[Mapping[str, Tuple[float, float]]],
    keypoint_part_map: Optional[Mapping[str, str]],
    *,
    mx: float,
    my: float,
) -> Tuple[
    List[Tuple[float, float, float]],
    List[Tuple[float, float, float]],
    float,
    float,
    float,
]:
    """Extract anterior/posterior keypoint lists and their axial direction vector."""
    ant_pts: List[Tuple[float, float, float]] = []
    post_pts: List[Tuple[float, float, float]] = []
    kp_vx, kp_vy = 0.0, 0.0
    if keypoints_work:
        kp_map = keypoint_part_map or {}
        for kp_name, (kx, ky) in keypoints_work.items():
            pol = keypoint_axial_polarity(kp_name)
            mapped = kp_map.get(kp_name.strip().lower(), "").lower()
            if pol == 0.0 and mapped:
                if "head" in mapped or "anterior" in mapped:
                    pol = 1.0
                elif "tail" in mapped or "posterior" in mapped:
                    pol = -1.0
            if pol > 0.0:
                ant_pts.append((float(kx), float(ky), pol))
            elif pol < 0.0:
                post_pts.append((float(kx), float(ky), -pol))
        if ant_pts and post_pts:
            ax_ant = sum(px * w for px, _py, w in ant_pts) / sum(
                w for _, _, w in ant_pts
            )
            ay_ant = sum(py * w for _px, py, w in ant_pts) / sum(
                w for _, _, w in ant_pts
            )
            ax_post = sum(px * w for px, _py, w in post_pts) / sum(
                w for _, _, w in post_pts
            )
            ay_post = sum(py * w for _px, py, w in post_pts) / sum(
                w for _, _, w in post_pts
            )
            kp_vx, kp_vy = ax_ant - ax_post, ay_ant - ay_post
        elif ant_pts:
            ax_ant = sum(px * w for px, _py, w in ant_pts) / sum(
                w for _, _, w in ant_pts
            )
            ay_ant = sum(py * w for _px, py, w in ant_pts) / sum(
                w for _, _, w in ant_pts
            )
            kp_vx, kp_vy = ax_ant - mx, ay_ant - my
        elif post_pts:
            ax_post = sum(px * w for px, _py, w in post_pts) / sum(
                w for _, _, w in post_pts
            )
            ay_post = sum(py * w for _px, py, w in post_pts) / sum(
                w for _, _, w in post_pts
            )
            kp_vx, kp_vy = mx - ax_post, my - ay_post

    return ant_pts, post_pts, kp_vx, kp_vy, math.hypot(kp_vx, kp_vy)


def _top_advantage_weights(
    sim_stack: np.ndarray,
    idx_p: int,
    sim: np.ndarray,
    *,
    n_fg: int,
    seed_area_ratio: float,
) -> Tuple[np.ndarray, float]:
    """Compute squared top-k competitive advantage weights for one prototype."""
    if sim_stack.shape[0] >= 2:
        other_max = np.max(np.delete(sim_stack, idx_p, axis=0), axis=0)
        adv = sim - other_max
    else:
        adv = sim
    k_top = max(
        4,
        min(
            n_fg,
            int(round(n_fg * float(np.clip(seed_area_ratio * 1.25, 0.02, 0.35)))),
        ),
    )
    thresh = float(np.partition(adv, n_fg - k_top)[n_fg - k_top])
    weights = np.where(
        adv >= thresh,
        (np.maximum(0.0, adv - thresh) + 0.05) ** 2,
        0.0,
    )
    return weights, float(weights.sum())


def _compute_prototype_directional_cues(
    active_protos: Sequence[BodyPartPrototype],
    fg_feats: Optional[np.ndarray],
    *,
    dx: np.ndarray,
    dy: np.ndarray,
    fg_sec_t: np.ndarray,
    work_l_mean: Optional[float],
) -> Tuple[List[Tuple[BodyPartPrototype, np.ndarray, bool]], float, float]:
    """Score active prototypes on foreground pixels and accumulate axial direction vector."""
    proto_vx, proto_vy = 0.0, 0.0
    proto_sims: List[Tuple[BodyPartPrototype, np.ndarray, bool]] = []
    if fg_feats is None or not active_protos:
        return proto_sims, proto_vx, proto_vy

    from annolid.segmentation.body_parts_scoring import _prototype_pixel_similarity

    for proto in active_protos:
        seed_sim, work_sim, is_cross = _prototype_pixel_similarity(
            proto, fg_feats, work_l_mean=work_l_mean
        )
        raw_sim = 0.72 * seed_sim + 0.28 * work_sim
        # Penalize thin-appendage prototypes (e.g. tail/paws) from matching thick head/trunk rims across strains.
        if proto.mean_thickness < 0.16 and proto.seed_area_ratio < 0.15:
            over_t = np.maximum(0.0, fg_sec_t - (proto.mean_thickness + 0.16))
            t_pen = (0.65 if is_cross else 0.20) * (over_t / 0.20) ** 2
        else:
            t_pen = 0.0
        proto_sims.append((proto, raw_sim - t_pen, is_cross))

    n_fg = int(fg_feats.shape[1])
    sim_stack = np.stack([item[1] for item in proto_sims], axis=0)
    for idx_p, (proto, sim, is_cross) in enumerate(proto_sims):
        if proto.is_unassigned or abs(proto.mean_u) < 0.12:
            continue
        weights, w_sum = _top_advantage_weights(
            sim_stack,
            idx_p,
            sim,
            n_fg=n_fg,
            seed_area_ratio=proto.seed_area_ratio,
        )
        if w_sum <= 1e-8:
            continue
        est_dx = float(np.sum(weights * dx) / w_sum)
        est_dy = float(np.sum(weights * dy) / w_sum)
        part_w = (
            float(proto.seed_area_ratio)
            if is_cross
            else float(np.clip(proto.seed_area_ratio, 0.08, 0.35))
        )
        proto_vx += proto.mean_u * part_w * est_dx
        proto_vy += proto.mean_u * part_w * est_dy

    return proto_sims, proto_vx, proto_vy


def _refine_axial_polarity_sign(
    *,
    ax_x: float,
    ax_y: float,
    raw_u: np.ndarray,
    raw_v: np.ndarray,
    mask_bool: np.ndarray,
    fg_feats: Optional[np.ndarray],
    proto_sims: Sequence[Tuple[BodyPartPrototype, np.ndarray, bool]],
    prev_pose: Optional[BodyFramePose],
    active_protos: Sequence[BodyPartPrototype],
    fg_t: np.ndarray,
    fg_sec_t: np.ndarray,
    thickness_map: np.ndarray,
    dir_norm: float,
    wh: int,
    ww: int,
) -> float:
    """Resolve +/-1 axial sign via temporal continuity, prototypes, and pole taper."""
    score_pos = 0.0
    score_neg = 0.0
    if prev_pose is not None:
        cos_prev = ax_x * prev_pose.axial_vec[0] + ax_y * prev_pose.axial_vec[1]
        prev_w = (
            0.65
            if (
                active_protos and any(p.inherited_cross_instance for p in active_protos)
            )
            else 0.32
        )
        score_pos += prev_w * cos_prev
        score_neg -= prev_w * cos_prev

    if fg_feats is not None and proto_sims:
        fg_u = raw_u[mask_bool]
        fg_v = raw_v[mask_bool]
        n_fg = int(fg_feats.shape[1])
        sim_stack = np.stack([item[1] for item in proto_sims], axis=0)
        any_cross_albedo = any(item[2] for item in proto_sims)
        for idx_p, (proto, sim, is_cross) in enumerate(proto_sims):
            if proto.is_unassigned or (
                abs(proto.mean_u) < 0.15 and abs(proto.mean_v) < 0.15
            ):
                continue
            weights, w_sum = _top_advantage_weights(
                sim_stack,
                idx_p,
                sim,
                n_fg=n_fg,
                seed_area_ratio=proto.seed_area_ratio,
            )
            if w_sum <= 1e-8:
                continue
            est_u = float(np.sum(weights * fg_u) / w_sum)
            est_v = float(np.sum(weights * fg_v) / w_sum)
            app_w = 0.45 if is_cross else 1.0
            part_w = (
                float(proto.seed_area_ratio)
                if is_cross
                else float(np.clip(proto.seed_area_ratio, 0.10, 0.35))
            )
            score_pos -= (
                app_w
                * (
                    (est_u - proto.mean_u) ** 2 / max(proto.std_u**2, 0.08)
                    + 0.5 * (est_v - proto.mean_v) ** 2 / max(proto.std_v**2, 0.08)
                )
                * part_w
            )
            score_neg -= (
                app_w
                * (
                    (-est_u - proto.mean_u) ** 2 / max(proto.std_u**2, 0.08)
                    + 0.5 * (-est_v - proto.mean_v) ** 2 / max(proto.std_v**2, 0.08)
                )
                * part_w
            )

        # Distal-pole thickness taper alignment when prototypes include a thin distal appendage (e.g. tail).
        real_t = [p.mean_thickness for p, _, _ in proto_sims if not p.is_unassigned]
        proto_ant = [
            p.mean_thickness
            for p, _, _ in proto_sims
            if not p.is_unassigned and p.mean_u >= 0.20
        ]
        proto_post = [
            p.mean_thickness
            for p, _, _ in proto_sims
            if not p.is_unassigned and p.mean_u <= -0.25
        ]
        has_thin_appendage = (
            bool(real_t) and min(real_t) < 0.23 and (max(real_t) - min(real_t)) > 0.14
        )
        if proto_ant and fg_u.size >= 12:
            pos_pole = fg_u >= float(np.percentile(fg_u, 82))
            neg_pole = fg_u <= float(np.percentile(fg_u, 18))
            if np.any(pos_pole) and np.any(neg_pole):
                pos_t = float(fg_sec_t[pos_pole].mean())
                neg_t = float(fg_sec_t[neg_pole].mean())
                obs_diff = pos_t - neg_t
                r_tip = max(2, int(round(0.045 * min(wh, ww))))
                fg_tip_map = cv2.dilate(
                    thickness_map,
                    cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE, (2 * r_tip + 1, 2 * r_tip + 1)
                    ),
                )[mask_bool]
                pos_tip = fg_u >= float(np.percentile(fg_u, 94))
                neg_tip = fg_u <= float(np.percentile(fg_u, 6))
                tip_pos_t = (
                    float(fg_tip_map[pos_tip].mean()) if np.any(pos_tip) else pos_t
                )
                tip_neg_t = (
                    float(fg_tip_map[neg_tip].mean()) if np.any(neg_tip) else neg_t
                )
                tip_diff = tip_pos_t - tip_neg_t
                if proto_post and (has_thin_appendage or not any_cross_albedo):
                    expected_diff = float(np.mean(proto_ant) - np.mean(proto_post))
                    if abs(expected_diff) > 0.10:
                        if has_thin_appendage and min(pos_t, neg_t) >= 0.34:
                            # Target's 18% quantile is dominated by a fat rump because the tail is
                            # short/clipped; rely on extreme 6% tip taper if a stub exists, else skip.
                            if (
                                min(tip_pos_t, tip_neg_t) < 0.26
                                and abs(tip_diff) > 0.08
                            ):
                                pole_align = float(np.sign(expected_diff)) * tip_diff
                                score_pos += 1.85 * pole_align
                                score_neg -= 1.85 * pole_align
                        else:
                            taper_w = (
                                1.85
                                if (any_cross_albedo and has_thin_appendage)
                                else 0.65
                            )
                            pole_align = float(np.sign(expected_diff)) * obs_diff
                            score_pos += taper_w * pole_align
                            score_neg -= taper_w * pole_align
                elif (
                    any_cross_albedo
                    and min(pos_t, neg_t) < 0.22
                    and abs(obs_diff) > 0.28
                    and float(np.mean(proto_ant)) >= 0.28
                ):
                    # Target exhibits a thin protruding tail (<0.22) even when seed tail was occluded.
                    score_pos += 1.25 * obs_diff
                    score_neg -= 1.25 * obs_diff
    elif prev_pose is None and dir_norm <= 1e-5:
        fg_u = raw_u[mask_bool]
        asym = float(np.mean(np.sign(fg_u) * fg_t))
        score_pos += 0.15 * asym
        score_neg -= 0.15 * asym

    return 1.0 if score_pos >= score_neg else -1.0


def _compute_curved_geodesic_spine_u_map(
    *,
    mask_bool: np.ndarray,
    pose_routing_mask: np.ndarray,
    edt: np.ndarray,
    max_edt: float,
    fg_count: int,
    mx: float,
    my: float,
    wh: int,
    ww: int,
    u_lin: np.ndarray,
    anterior_xy: Tuple[float, float],
    ant_pts: Sequence[Tuple[float, float, float]],
    post_pts: Sequence[Tuple[float, float, float]],
    fg_feats: Optional[np.ndarray],
    active_protos: Sequence[BodyPartPrototype],
    work_l_mean: Optional[float],
    prev_pose: Optional[BodyFramePose],
    thickness_map: np.ndarray,
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Blend intrinsic curved geodesic spine coordinates for C/U-shaped or coiled masks."""
    u_map = u_lin
    tortuosity = 1.0
    cy_i = int(np.clip(round(my), 0, wh - 1))
    cx_i = int(np.clip(round(mx), 0, ww - 1))
    cy_edt = float(edt[cy_i, cx_i]) / max(max_edt, 1e-6) if max_edt > 1e-6 else 1.0
    if fg_count < 16 or (pose_routing_mask[cy_i, cx_i] and cy_edt >= 0.42):
        return u_map, tortuosity, anterior_xy

    num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(
        pose_routing_mask.astype(np.uint8), connectivity=8
    )
    if num_cc > 1:
        largest_cc = 1 + int(np.argmax(cc_stats[1:, cv2.CC_STAT_AREA]))
        main_comp = cc_labels == largest_cc
    else:
        main_comp = mask_bool
    c_ys, c_xs = np.nonzero(main_comp)
    if c_xs.size < 12:
        return u_map, tortuosity, anterior_xy

    s0_idx = int(np.argmax((c_xs - mx) ** 2 + (c_ys - my) ** 2))
    ep_res = compute_geodesic_spine_pair(
        main_comp, int(c_ys[s0_idx]), int(c_xs[s0_idx])
    )
    if ep_res is None:
        return u_map, tortuosity, anterior_xy

    e1_x, e1_y, e2_x, e2_y, d_geo, tortuosity, d1, d2 = ep_res
    if d1 is None or d2 is None:
        return u_map, tortuosity, anterior_xy

    both_fin = np.isfinite(d1) & np.isfinite(d2)
    raw_u_geo = np.zeros((wh, ww), dtype=np.float32)
    raw_u_geo[both_fin] = (
        0.90
        * (d2[both_fin] - d1[both_fin])
        / np.maximum(d1[both_fin] + d2[both_fin], 1e-4)
    )
    # Assign any minor disconnected islands by nearest main_comp pixel.
    extra_fg = mask_bool & ~both_fin
    if np.any(extra_fg) and np.any(both_fin):
        by_s, bx_s = np.nonzero(both_fin)
        ey_s, ex_s = np.nonzero(extra_fg)
        for ey_v, ex_v in zip(ey_s, ex_s):
            near_i = int(np.argmin((bx_s - ex_v) ** 2 + (by_s - ey_v) ** 2))
            raw_u_geo[ey_v, ex_v] = raw_u_geo[by_s[near_i], bx_s[near_i]]

    # Disambiguate whether E1 (+0.9) or E2 (-0.9) is the anterior head pole.
    geo_pos_score = 0.0
    geo_neg_score = 0.0
    if ant_pts or post_pts:
        for px, py, w in ant_pts:
            py_i = int(np.clip(round(py), 0, wh - 1))
            px_i = int(np.clip(round(px), 0, ww - 1))
            u_val = float(raw_u_geo[py_i, px_i])
            geo_pos_score += 3.0 * w * u_val
            geo_neg_score -= 3.0 * w * u_val
        for px, py, w in post_pts:
            py_i = int(np.clip(round(py), 0, wh - 1))
            px_i = int(np.clip(round(px), 0, ww - 1))
            u_val = float(raw_u_geo[py_i, px_i])
            geo_pos_score -= 3.0 * w * u_val
            geo_neg_score += 3.0 * w * u_val
    else:
        if fg_feats is not None and active_protos:
            from annolid.segmentation.body_parts_scoring import (
                _prototype_pixel_similarity,
            )

            fg_ug = raw_u_geo[mask_bool]
            for proto in active_protos:
                if proto.is_unassigned or abs(proto.mean_u) < 0.15:
                    continue
                sim, _w_sim, _ = _prototype_pixel_similarity(
                    proto, fg_feats, work_l_mean=work_l_mean
                )
                weights = np.clip(sim, 0.0, 1.0) ** 2
                w_sum = float(weights.sum())
                if w_sum > 1e-6:
                    est_ug = float(np.sum(weights * fg_ug) / w_sum)
                    geo_pos_score -= (
                        (est_ug - proto.mean_u) ** 2
                        / max(proto.std_u**2, 0.08)
                        * proto.seed_area_ratio
                    )
                    geo_neg_score -= (
                        (-est_ug - proto.mean_u) ** 2
                        / max(proto.std_u**2, 0.08)
                        * proto.seed_area_ratio
                    )
        if prev_pose is not None:
            ph_x, ph_y = prev_pose.anterior_xy
            d_e1 = math.hypot(e1_x - ph_x, e1_y - ph_y)
            d_e2 = math.hypot(e2_x - ph_x, e2_y - ph_y)
            scale_d = max(4.0, d_geo * 0.5)
            geo_pos_score -= 0.45 * (d_e1 / scale_d)
            geo_neg_score -= 0.45 * (d_e2 / scale_d)
        if abs(geo_pos_score - geo_neg_score) < 1e-4:
            pos_tip = main_comp & (raw_u_geo >= 0.35)
            neg_tip = main_comp & (raw_u_geo <= -0.35)
            if np.any(pos_tip) and np.any(neg_tip):
                t_diff = float(
                    thickness_map[pos_tip].mean() - thickness_map[neg_tip].mean()
                )
                geo_pos_score += 0.25 * t_diff
                geo_neg_score -= 0.25 * t_diff

    geo_sign = 1.0 if geo_pos_score >= geo_neg_score else -1.0
    alpha_geo = float(np.clip((tortuosity - 1.18) / 0.22, 0.0, 1.0))
    u_map = ((1.0 - alpha_geo) * u_lin + alpha_geo * (geo_sign * raw_u_geo)).astype(
        np.float32
    )
    anterior_xy = (
        (float(e1_x), float(e1_y)) if geo_sign > 0.0 else (float(e2_x), float(e2_y))
    )
    return u_map, tortuosity, anterior_xy


def estimate_body_frame_pose(
    work_mask: np.ndarray,
    *,
    keypoints_work: Optional[Mapping[str, Tuple[float, float]]] = None,
    keypoint_part_map: Optional[Mapping[str, str]] = None,
    prev_pose: Optional[BodyFramePose] = None,
    features: Optional[np.ndarray] = None,
    prototypes: Optional[Sequence[BodyPartPrototype]] = None,
    work_l_mean: Optional[float] = None,
) -> BodyFramePose:
    """Compute an oriented, polarity-disambiguated canonical 2D pose for ``work_mask``.

    Handles elongated, circular (``aspect_ratio < 1.15``), and curved/coiled
    (C-shape, U-shape) postures deterministically via continuous 2D directional
    cue blending and intrinsic masked geodesic spine coordinates.
    """
    mask_bool = np.asarray(work_mask, dtype=bool)
    wh, ww = mask_bool.shape
    ys, xs = np.nonzero(mask_bool)
    if xs.size == 0:
        zeros = np.zeros((wh, ww), dtype=np.float32)
        return BodyFramePose(
            centroid_x=0.5 * ww,
            centroid_y=0.5 * wh,
            axial_vec=(1.0, 0.0),
            lateral_vec=(0.0, 1.0),
            axial_scale=max(4.0, 0.5 * ww),
            lateral_scale=max(4.0, 0.5 * wh),
            aspect_ratio=1.0,
            u_map=zeros,
            v_map=zeros,
            thickness_map=zeros,
            tortuosity=1.0,
            anterior_xy=(0.5 * ww, 0.5 * wh),
        )

    mx, my, dx, dy, aspect_ratio, pca_x, pca_y, axial_scale, lateral_scale = (
        _compute_mask_pca_frame(
            xs.astype(np.float32),
            ys.astype(np.float32),
            prev_pose=prev_pose,
        )
    )

    pose_routing_mask = _bridge_disconnected_mask_islands(mask_bool, max_gap_px=22)
    edt = cv2.distanceTransform(pose_routing_mask.astype(np.uint8), cv2.DIST_L2, 5)
    max_edt = float(edt.max())
    thickness_map = (
        (edt / max_edt).astype(np.float32)
        if max_edt > 1e-6
        else np.zeros((wh, ww), dtype=np.float32)
    )
    thickness_map[~mask_bool] = 0.0
    fg_t = thickness_map[mask_bool]

    # 1. Continuous 2D directional cues (prevents isotropic PCA angle jitter on circular postures).
    ant_pts, post_pts, kp_vx, kp_vy, kp_norm = _extract_keypoint_direction(
        keypoints_work, keypoint_part_map, mx=mx, my=my
    )

    fg_feats: Optional[np.ndarray] = (
        features[:, mask_bool] if features is not None else None
    )
    sec_r = max(2, int(round(0.12 * min(wh, ww))))
    sec_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * sec_r + 1, 2 * sec_r + 1)
    )
    local_sec_t = cv2.dilate(thickness_map, sec_kernel)
    fg_sec_t = local_sec_t[mask_bool]

    active_protos = [p for p in (prototypes or []) if p is not None]
    proto_sims, proto_vx, proto_vy = _compute_prototype_directional_cues(
        active_protos,
        fg_feats,
        dx=dx,
        dy=dy,
        fg_sec_t=fg_sec_t,
        work_l_mean=work_l_mean,
    )

    proto_norm = math.hypot(proto_vx, proto_vy)
    w_shape = float(np.clip((aspect_ratio - 1.08) / 0.30, 0.0, 1.0)) ** 2

    dir_x, dir_y = 0.0, 0.0
    if kp_norm > 0.5:
        dir_x, dir_y = kp_vx / kp_norm, kp_vy / kp_norm
    elif proto_norm > 0.08 or prev_pose is not None:
        if proto_norm > 0.08:
            dir_x += proto_vx / proto_norm
            dir_y += proto_vy / proto_norm
        if prev_pose is not None:
            prev_w = 0.40 if proto_norm > 0.08 else 1.0
            dir_x += prev_w * prev_pose.axial_vec[0]
            dir_y += prev_w * prev_pose.axial_vec[1]
    elif w_shape < 0.75 and fg_feats is not None:
        intr_vx, intr_vy = estimate_intrinsic_appearance_dipole(fg_feats, dx, dy, fg_t)
        intr_norm = math.hypot(intr_vx, intr_vy)
        if intr_norm > 1e-4:
            dir_x, dir_y = intr_vx / intr_norm, intr_vy / intr_norm

    dir_norm = math.hypot(dir_x, dir_y)
    if dir_norm > 1e-5:
        dir_x /= dir_norm
        dir_y /= dir_norm
        if pca_x * dir_x + pca_y * dir_y < 0.0:
            pca_x, pca_y = -pca_x, -pca_y
        bx = w_shape * pca_x + (1.0 - w_shape) * dir_x
        by = w_shape * pca_y + (1.0 - w_shape) * dir_y
        bnorm = math.hypot(bx, by)
        ax_x, ax_y = (dir_x, dir_y) if bnorm <= 1e-6 else (bx / bnorm, by / bnorm)
    else:
        ax_x, ax_y = pca_x, pca_y

    grid_y, grid_x = np.meshgrid(
        np.arange(wh, dtype=np.float32),
        np.arange(ww, dtype=np.float32),
        indexing="ij",
    )
    rel_x = grid_x - mx
    rel_y = grid_y - my
    raw_u = (rel_x * ax_x + rel_y * ax_y) / axial_scale
    raw_v = (rel_x * (-ax_y) + rel_y * ax_x) / lateral_scale

    # Secondary bidirectional refinement on elongated shapes when keypoints are absent.
    sign = (
        1.0
        if kp_norm > 0.5
        else _refine_axial_polarity_sign(
            ax_x=ax_x,
            ax_y=ax_y,
            raw_u=raw_u,
            raw_v=raw_v,
            mask_bool=mask_bool,
            fg_feats=fg_feats,
            proto_sims=proto_sims,
            prev_pose=prev_pose,
            active_protos=active_protos,
            fg_t=fg_t,
            fg_sec_t=fg_sec_t,
            thickness_map=thickness_map,
            dir_norm=dir_norm,
            wh=wh,
            ww=ww,
        )
    )

    ax_x *= sign
    ax_y *= sign
    lat_x = -ax_y
    lat_y = ax_x
    u_lin = (sign * raw_u).astype(np.float32)
    v_map = (sign * raw_v).astype(np.float32)
    anterior_xy = (
        float(mx + 0.45 * axial_scale * ax_x),
        float(my + 0.45 * axial_scale * ax_y),
    )

    # 2. Intrinsic curved geodesic spine coordinate for C-shaped / U-shaped / coiled postures.
    u_map, tortuosity, anterior_xy = _compute_curved_geodesic_spine_u_map(
        mask_bool=mask_bool,
        pose_routing_mask=pose_routing_mask,
        edt=edt,
        max_edt=max_edt,
        fg_count=int(xs.size),
        mx=mx,
        my=my,
        wh=wh,
        ww=ww,
        u_lin=u_lin,
        anterior_xy=anterior_xy,
        ant_pts=ant_pts,
        post_pts=post_pts,
        fg_feats=fg_feats,
        active_protos=active_protos,
        work_l_mean=work_l_mean,
        prev_pose=prev_pose,
        thickness_map=thickness_map,
    )

    return BodyFramePose(
        centroid_x=mx,
        centroid_y=my,
        axial_vec=(float(ax_x), float(ax_y)),
        lateral_vec=(float(lat_x), float(lat_y)),
        axial_scale=float(axial_scale),
        lateral_scale=float(lateral_scale),
        aspect_ratio=float(aspect_ratio),
        u_map=u_map,
        v_map=v_map,
        thickness_map=thickness_map,
        tortuosity=float(tortuosity),
        anterior_xy=anterior_xy,
    )


def build_keypoint_guided_seed_geometry(
    work_mask: np.ndarray,
    pose: BodyFramePose,
    kps_work: Mapping[str, Tuple[float, float]],
    *,
    keypoint_part_map: Optional[Mapping[str, str]] = None,
    keypoint_granularity: str = "coarse",
    skeleton_edges: Optional[Sequence[Tuple[str, str]]] = None,
) -> Optional[KeypointGuidedSeedGeometry]:
    """Construct junction-adjusted keypoint groups and medial-bone seed masks inside ``work_mask``."""
    wh, ww = work_mask.shape
    kp_part_map = keypoint_part_map or {}
    kp_to_part: Dict[str, str] = {}
    kp_role: Dict[str, str] = {}
    grouped_raw: Dict[str, List[Tuple[str, float, float, str]]] = defaultdict(list)
    for kp_name, (kx, ky) in kps_work.items():
        explicit = kp_part_map.get(kp_name.strip().lower())
        mapped = explicit or infer_part_from_keypoint_name(
            kp_name, granularity=keypoint_granularity
        )
        role = "" if explicit else classify_keypoint_junction_role(kp_name)
        kp_to_part[kp_name] = mapped
        kp_role[kp_name] = role
        grouped_raw[mapped].append((kp_name, kx, ky, role))

    part_labels = list(grouped_raw.keys())
    if not part_labels:
        return None

    has_torso = "torso" in grouped_raw
    has_head = "head" in grouped_raw

    radius = max(1, int(round(0.04 * max(wh, ww))))
    sec_r = max(2, int(round(0.10 * min(wh, ww))))
    local_width = cv2.dilate(
        pose.thickness_map,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * sec_r + 1, 2 * sec_r + 1)),
    )
    limb_r = max(2, int(round(0.055 * min(wh, ww))))
    limb_width = cv2.dilate(
        pose.thickness_map,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * limb_r + 1, 2 * limb_r + 1)),
    )
    r_open = max(2, int(round(0.065 * min(wh, ww))))
    opened_body = (
        cv2.morphologyEx(
            work_mask.astype(np.uint8),
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * r_open + 1, 2 * r_open + 1)
            ),
        )
        > 0
    )
    fg_ys_all, fg_xs_all = np.nonzero(work_mask)
    torso_raw_pts = [(kx, ky) for _n, kx, ky, _r in grouped_raw.get("torso", [])]
    if torso_raw_pts:
        t_samples = [
            float(
                local_width[
                    int(np.clip(round(ty), 0, wh - 1)),
                    int(np.clip(round(tx), 0, ww - 1)),
                ]
            )
            for tx, ty in torso_raw_pts
        ]
        trunk_t_est = float(np.mean(t_samples))
    else:
        trunk_t_est = 0.75
    has_thick_core = bool(np.any(opened_body)) and trunk_t_est >= 0.42
    thin_protrusion = work_mask & ~opened_body

    head_raw_pts = [(kx, ky) for _n, kx, ky, _r in grouped_raw.get("head", [])]
    neck_raw_pts = [
        (kx, ky) for _n, kx, ky, r in grouped_raw.get("torso", []) if r == "head_torso"
    ]
    if head_raw_pts and neck_raw_pts:
        cran_depth = max(
            2.0 * float(radius),
            max(
                min(math.hypot(hx - nx, hy - ny) for nx, ny in neck_raw_pts)
                for hx, hy in head_raw_pts
            ),
        )
    else:
        cran_depth = max(4.0 * float(radius), 0.22 * float(max(wh, ww)))

    # Adjust inter-part junction hinges (e.g. tail_base, neck) inward toward their part's
    # interior shaft/landmarks when neighboring regions are also present, preventing Voronoi
    # midpoints from cutting into the adjacent head or pelvic rump.
    effective_kp_xy: Dict[str, Tuple[float, float]] = {
        kp_name: (kx, ky) for kp_name, (kx, ky) in kps_work.items()
    }
    non_tail_other_pts = [
        (kx, ky)
        for pname_o, entries_o in grouped_raw.items()
        if pname_o not in {"tail", "torso"}
        for _n, kx, ky, _r in entries_o
    ]
    cervical_plane: Optional[Tuple[float, float, float, float, float]] = None
    grouped_pts: Dict[str, List[Tuple[float, float]]] = {}
    for pname, entries in grouped_raw.items():
        pts_out: List[Tuple[float, float]] = []
        if pname == "tail" and has_torso and fg_xs_all.size > 0:
            distal = [
                (kp_name, kx, ky) for kp_name, kx, ky, r in entries if r != "torso_tail"
            ]
            max_snap_d2 = float((radius + 3) ** 2)
            on_shaft_distal = [
                (kx, ky)
                for _n, kx, ky in distal
                if float(np.min((fg_xs_all - kx) ** 2 + (fg_ys_all - ky) ** 2))
                <= max_snap_d2
            ]
            if on_shaft_distal:
                pts_out = list(on_shaft_distal)
                for kp_name, kx, ky, r in entries:
                    if r == "torso_tail":
                        nx, ny = min(
                            on_shaft_distal,
                            key=lambda p: (p[0] - kx) ** 2 + (p[1] - ky) ** 2,
                        )
                        effective_kp_xy[kp_name] = (nx, ny)
            else:
                fg_thin_prot = thin_protrusion[fg_ys_all, fg_xs_all]
                max_perp = max(3.0, 0.075 * float(min(wh, ww)))
                for kp_name, kx, ky, r in entries:
                    if r == "torso_tail" and torso_raw_pts:
                        tx, ty = min(
                            torso_raw_pts,
                            key=lambda p: (p[0] - kx) ** 2 + (p[1] - ky) ** 2,
                        )
                        vx, vy = kx - tx, ky - ty
                        v_len = math.hypot(vx, vy)
                        if v_len > 1.0:
                            ux, uy = vx / v_len, vy / v_len
                            proj = (fg_xs_all - kx) * ux + (fg_ys_all - ky) * uy
                            perp = np.abs(
                                -(fg_xs_all - kx) * uy + (fg_ys_all - ky) * ux
                            )
                            cand = (
                                (proj >= 1.0)
                                & (proj <= 0.40 * max(wh, ww))
                                & (perp <= np.maximum(max_perp, 0.70 * proj))
                                & fg_thin_prot
                            )
                            if non_tail_other_pts and np.any(cand):
                                d_tb = np.hypot(fg_xs_all - kx, fg_ys_all - ky)
                                min_d_other = np.min(
                                    np.stack(
                                        [
                                            np.hypot(fg_xs_all - ox, fg_ys_all - oy)
                                            for ox, oy in non_tail_other_pts
                                        ],
                                        axis=0,
                                    ),
                                    axis=0,
                                )
                                cand &= d_tb < (min_d_other - 1.5)
                            cand_idx = np.flatnonzero(cand)
                            if cand_idx.size >= 1:
                                order = cand_idx[np.argsort(proj[cand_idx])]
                                i0 = int(order[int(0.35 * (order.size - 1))])
                                i1 = int(order[int(0.80 * (order.size - 1))])
                                p_prox = (
                                    float(fg_xs_all[i0]),
                                    float(fg_ys_all[i0]),
                                )
                                p_dist = (
                                    float(fg_xs_all[i1]),
                                    float(fg_ys_all[i1]),
                                )
                                effective_kp_xy[kp_name] = p_prox
                                pts_out.append(p_prox)
                                if p_dist != p_prox:
                                    pts_out.append(p_dist)
                                continue
                        if has_thick_core:
                            # Distal tail is occluded/off-screen and no thin caudal stub protrudes.
                            continue
                    if not has_thick_core:
                        pts_out.append((kx, ky))
        elif pname == "torso" and has_head:
            trunk_core = [(kx, ky) for _n, kx, ky, r in entries if r != "head_torso"]
            for kp_name, kx, ky, r in entries:
                if r == "head_torso" and trunk_core:
                    cx_t = sum(p[0] for p in trunk_core) / len(trunk_core)
                    cy_t = sum(p[1] for p in trunk_core) / len(trunk_core)
                    d_ct = math.hypot(cx_t - kx, cy_t - ky)
                    nx_near, ny_near = min(
                        trunk_core,
                        key=lambda p: (p[0] - kx) ** 2 + (p[1] - ky) ** 2,
                    )
                    d_near = math.hypot(nx_near - kx, ny_near - ky)
                    if d_ct > 1e-3:
                        u_nt_x = (cx_t - kx) / d_ct
                        u_nt_y = (cy_t - ky) / d_ct
                        if head_raw_pts:
                            cran_axial = max(
                                -(hx - kx) * u_nt_x - (hy - ky) * u_nt_y
                                for hx, hy in head_raw_pts
                            )
                            if cran_axial > 0.0:
                                cran_depth = max(2.0 * float(radius), cran_axial)
                        d_ref = d_near if d_near > 0.25 * d_ct else 0.55 * d_ct
                        shift_len = min(0.38 * d_ref, 0.38 * cran_depth)
                        sx = kx + u_nt_x * shift_len
                        sy = ky + u_nt_y * shift_len
                        if head_raw_pts:
                            h_mx = sum(p[0] for p in head_raw_pts) / len(head_raw_pts)
                            h_my = sum(p[1] for p in head_raw_pts) / len(head_raw_pts)
                            if (h_mx - kx) * u_nt_x + (
                                h_my - ky
                            ) * u_nt_y <= 0.15 * d_ct:
                                cervical_plane = (sx, sy, u_nt_x, u_nt_y, d_ct)
                    else:
                        sx, sy = kx, ky
                    effective_kp_xy[kp_name] = (sx, sy)
                    pts_out.append((sx, sy))
                else:
                    pts_out.append((kx, ky))
            forelimb_pts = [
                (fx, fy)
                for kp_name, (fx, fy) in kps_work.items()
                if "forelimb"
                in infer_part_from_keypoint_name(kp_name, granularity="fine")
            ]
            if forelimb_pts and pts_out:
                base_torso_pts = list(pts_out)
                for fx, fy in forelimb_pts:
                    if head_raw_pts and (
                        min(math.hypot(fx - hx, fy - hy) for hx, hy in head_raw_pts)
                        < 0.65 * cran_depth
                    ):
                        continue
                    ax_t, ay_t = min(
                        base_torso_pts,
                        key=lambda p: (p[0] - fx) ** 2 + (p[1] - fy) ** 2,
                    )
                    sh_x = 0.42 * fx + 0.58 * ax_t
                    sh_y = 0.42 * fy + 0.58 * ay_t
                    sh_xi = int(np.clip(round(sh_x), 0, ww - 1))
                    sh_yi = int(np.clip(round(sh_y), 0, wh - 1))
                    if (
                        work_mask[sh_yi, sh_xi]
                        and float(pose.thickness_map[sh_yi, sh_xi]) >= 0.34
                    ):
                        pts_out.append((sh_x, sh_y))
        else:
            pts_out = [(kx, ky) for _n, kx, ky, _r in entries]
        grouped_pts[pname] = pts_out

    part_labels = [p for p in part_labels if grouped_pts.get(p)]
    if not part_labels:
        return None
    has_torso = "torso" in part_labels
    has_head = "head" in part_labels

    active_bones = (
        list(skeleton_edges)
        if skeleton_edges
        else infer_intra_part_skeleton_edges(kps_work.keys())
    )
    max_bone_snap_d2 = float((radius + 3) ** 2)
    seed_masks: List[np.ndarray] = []
    for pname in part_labels:
        is_limb = pname == "limbs" or "limb" in pname.lower()
        is_tail = pname == "tail" or pname.endswith("_tail")
        p_rad = max(1, radius // 2) if (is_limb and (has_torso or has_head)) else radius
        canvas = np.zeros((wh, ww), dtype=np.uint8)
        for kx, ky in grouped_pts[pname]:
            cv2.circle(canvas, (int(round(kx)), int(round(ky))), p_rad, 1, -1)
        # Rasterize intra-part skeleton bones along the curved medial axis!
        if active_bones and fg_xs_all.size > 0:
            for src, dst in active_bones:
                if (
                    src in effective_kp_xy
                    and dst in effective_kp_xy
                    and kp_to_part.get(src) == pname
                    and kp_to_part.get(dst) == pname
                ):
                    p0_f = effective_kp_xy[src]
                    p1_f = effective_kp_xy[dst]
                    if (
                        float(
                            np.min(
                                (fg_xs_all - p0_f[0]) ** 2 + (fg_ys_all - p0_f[1]) ** 2
                            )
                        )
                        > max_bone_snap_d2
                        or float(
                            np.min(
                                (fg_xs_all - p1_f[0]) ** 2 + (fg_ys_all - p1_f[1]) ** 2
                            )
                        )
                        > max_bone_snap_d2
                    ):
                        continue
                    bone_thick = 1 if (is_limb or is_tail) else max(1, p_rad // 2)
                    trace_medial_bone_on_canvas(
                        canvas,
                        work_mask,
                        pose.thickness_map,
                        p0_f,
                        p1_f,
                        bone_thick,
                        prefer_thin=(is_limb or is_tail),
                    )
        sm = (canvas > 0) & work_mask
        if not np.any(sm):
            # Snap slightly off-mask keypoint to nearest foreground pixel in work_mask!
            ys_fg, xs_fg = np.nonzero(work_mask)
            for kx, ky in grouped_pts[pname]:
                d2 = (xs_fg - kx) ** 2 + (ys_fg - ky) ** 2
                nearest = int(np.argmin(d2))
                sm[ys_fg[nearest], xs_fg[nearest]] = True
        seed_masks.append(sm)

    return KeypointGuidedSeedGeometry(
        part_labels=part_labels,
        grouped_pts=grouped_pts,
        seed_masks=seed_masks,
        local_width=local_width,
        limb_width=limb_width,
        radius=radius,
        cran_depth=cran_depth,
        neck_raw_pts=neck_raw_pts,
        cervical_plane=cervical_plane,
        has_torso=has_torso,
        has_head=has_head,
    )


# Private aliases for backward compatibility with body_parts.py re-exports.
_estimate_intrinsic_appearance_dipole = estimate_intrinsic_appearance_dipole
_compute_geodesic_spine_pair = compute_geodesic_spine_pair
_trace_medial_bone_on_canvas = trace_medial_bone_on_canvas
_build_keypoint_guided_seed_geometry = build_keypoint_guided_seed_geometry
