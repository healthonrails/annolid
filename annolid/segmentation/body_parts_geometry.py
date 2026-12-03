"""Geometry, mask/polygon conversion, geodesic graph, and LabelMe parsing helpers
for intra-instance body-part segmentation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import logging
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    visibility_from_labelme_shape,
)
from annolid.utils.body_part_shapes import (
    extract_body_part_label,
    extract_body_part_parent_instance,
    is_body_part_shape_payload,
)
from annolid.utils.mask_geometry import tight_mask_bbox
from annolid.utils.zone_shapes import is_zone_shape_payload

logger = logging.getLogger(__name__)

__all__ = [
    "FullFrameInstanceTrack",
    "InstanceCrop",
    "_FullFrameInstanceTrack",
    "_InstanceCrop",
    "_bridge_disconnected_mask_islands",
    "_build_csr_geodesic_graph",
    "_clean_part_components",
    "_compute_crop_edge_strength",
    "_l2_normalize_channels",
    "_l2_normalize_vec",
    "_largest_valid_polygon",
    "_mask_to_largest_polygon",
    "_polygonize_crop_parts",
    "_prepare_instance_crop",
    "_rasterize_polygon",
    "_scale_keypoints_to_work",
    "_split_merged_parent_blob",
    "bridge_disconnected_mask_islands",
    "build_csr_geodesic_graph",
    "clean_part_components",
    "compute_crop_edge_strength",
    "compute_masked_geodesic_distances",
    "l2_normalize_channels",
    "l2_normalize_vec",
    "largest_valid_polygon",
    "mask_to_largest_polygon",
    "parse_frame_instances_and_seed_parts",
    "polygonize_crop_parts",
    "prepare_instance_crop",
    "rasterize_polygon",
    "scale_keypoints_to_work",
    "split_merged_parent_blob",
]


@dataclass(slots=True)
class InstanceCrop:
    crop_rgb: np.ndarray
    crop_mask: np.ndarray
    work_rgb: np.ndarray
    work_mask: np.ndarray
    crop_bbox: Tuple[int, int, int, int]  # (cx0, cy0, cx1, cy1)
    scale_x: float
    scale_y: float


@dataclass(slots=True)
class FullFrameInstanceTrack:
    centroid_x: float
    centroid_y: float
    vel_x: float
    vel_y: float
    ema_area: float
    mean_lab: np.ndarray  # (3,) float32
    last_group_id: Optional[int | str]
    frames_missing: int = 0


def l2_normalize_channels(arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=0, keepdims=True)
    return arr / np.maximum(norms, eps)


def l2_normalize_vec(vec: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= eps:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32, copy=False)


def prepare_instance_crop(
    frame_rgb: np.ndarray,
    instance_mask: np.ndarray,
    *,
    crop_size: int,
    padding_ratio: float,
) -> Optional[InstanceCrop]:
    mask_bool = np.asarray(instance_mask, dtype=bool)
    bbox = tight_mask_bbox(mask_bool)
    if bbox is None:
        return None
    H, W = mask_bool.shape
    x0, y0, x1, y1 = bbox
    box_span = max(x1 - x0, y1 - y0)
    pad = max(6, int(round(box_span * float(padding_ratio))))
    cx0 = max(0, x0 - pad)
    cy0 = max(0, y0 - pad)
    cx1 = min(W, x1 + pad)
    cy1 = min(H, y1 + pad)
    if cx1 <= cx0 or cy1 <= cy0:
        return None

    crop_rgb = np.asarray(frame_rgb[cy0:cy1, cx0:cx1], dtype=np.uint8)
    crop_mask = mask_bool[cy0:cy1, cx0:cx1].copy()
    if not np.any(crop_mask):
        return None

    ch, cw = crop_mask.shape
    max_side = max(ch, cw)
    if max_side > crop_size:
        ratio = float(crop_size) / float(max_side)
        wh = max(8, int(round(ch * ratio)))
        ww = max(8, int(round(cw * ratio)))
        work_rgb = cv2.resize(crop_rgb, (ww, wh), interpolation=cv2.INTER_AREA)
        work_mask = (
            cv2.resize(
                crop_mask.astype(np.uint8),
                (ww, wh),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        if not np.any(work_mask):
            work_mask = (
                cv2.resize(
                    crop_mask.astype(np.float32),
                    (ww, wh),
                    interpolation=cv2.INTER_LINEAR,
                )
                > 0.05
            )
        scale_x = float(ww) / float(cw)
        scale_y = float(wh) / float(ch)
    else:
        work_rgb = crop_rgb
        work_mask = crop_mask
        scale_x = 1.0
        scale_y = 1.0

    return InstanceCrop(
        crop_rgb=crop_rgb,
        crop_mask=crop_mask,
        work_rgb=work_rgb,
        work_mask=work_mask,
        crop_bbox=(cx0, cy0, cx1, cy1),
        scale_x=scale_x,
        scale_y=scale_y,
    )


def scale_keypoints_to_work(
    keypoints: Optional[Mapping[str, Tuple[float, float]]],
    crop: InstanceCrop,
) -> Dict[str, Tuple[float, float]]:
    if not keypoints:
        return {}
    cx0, cy0, _cx1, _cy1 = crop.crop_bbox
    wh, ww = crop.work_mask.shape
    scaled: Dict[str, Tuple[float, float]] = {}
    for name, pt in keypoints.items():
        if pt is None or len(pt) < 2:
            continue
        kx, ky = float(pt[0]), float(pt[1])
        if not (math.isfinite(kx) and math.isfinite(ky)):
            continue
        wx = (kx - cx0) * crop.scale_x
        wy = (ky - cy0) * crop.scale_y
        if -4.0 <= wx <= ww + 4.0 and -4.0 <= wy <= wh + 4.0:
            scaled[str(name)] = (
                float(np.clip(wx, 0.0, max(0.0, ww - 1.0))),
                float(np.clip(wy, 0.0, max(0.0, wh - 1.0))),
            )
    return scaled


def compute_crop_edge_strength(
    work_rgb: np.ndarray, work_mask: np.ndarray
) -> np.ndarray:
    """Compute normalized visual boundary strength ``[0, 1]`` inside ``work_mask``."""
    lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    smoothed = cv2.GaussianBlur(lab, (0, 0), sigmaX=1.0, sigmaY=1.0)
    gx = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(np.sum(gx * gx + gy * gy, axis=-1))
    mask_bool = np.asarray(work_mask, dtype=bool)
    if np.any(mask_bool):
        p95 = float(np.percentile(mag[mask_bool], 95))
        scale = max(1.0, p95)
    else:
        scale = max(1.0, float(mag.max()))
    return np.clip(mag / scale, 0.0, 1.5).astype(np.float32)


def bridge_disconnected_mask_islands(
    domain_mask: np.ndarray,
    *,
    max_gap_px: int = 22,
    min_island_px: int = 6,
) -> np.ndarray:
    """Connect multi-component fragments of a bar-occluded instance across narrow gaps.

    Returns ``domain_mask`` unchanged whenever it already has ``<= 1`` foreground component,
    so unoccluded C/U-curved postures never bridge across concave air gaps.
    """
    mask_bool = np.asarray(domain_mask, dtype=bool)
    n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(
        mask_bool.astype(np.uint8), connectivity=8
    )
    if n_cc <= 2:
        return mask_bool
    valid_ids = [
        cid
        for cid in range(1, n_cc)
        if int(stats[cid, cv2.CC_STAT_AREA]) >= min_island_px
    ]
    if len(valid_ids) <= 1:
        return mask_bool

    valid_ids.sort(key=lambda cid: -int(stats[cid, cv2.CC_STAT_AREA]))
    bridged_u8 = mask_bool.astype(np.uint8)
    joined_mask = cc_lbl == valid_ids[0]
    max_d2 = float(max_gap_px * max_gap_px)

    for cid in valid_ids[1:]:
        comp_m = cc_lbl == cid
        j_ys, j_xs = np.nonzero(joined_mask)
        c_ys, c_xs = np.nonzero(comp_m)
        if j_xs.size == 0 or c_xs.size == 0:
            continue
        # Subsample boundary/foreground coordinates if large for O(1) bridge lookup.
        j_step = max(1, int(j_xs.size // 240))
        c_step = max(1, int(c_xs.size // 160))
        jx_s, jy_s = j_xs[::j_step], j_ys[::j_step]
        cx_s, cy_s = c_xs[::c_step], c_ys[::c_step]
        d2_mat = (jx_s[:, None] - cx_s[None, :]) ** 2 + (
            jy_s[:, None] - cy_s[None, :]
        ) ** 2
        flat_min = int(np.argmin(d2_mat))
        ji, ci = divmod(flat_min, cx_s.size)
        if float(d2_mat[ji, ci]) <= max_d2:
            cv2.line(
                bridged_u8,
                (int(jx_s[ji]), int(jy_s[ji])),
                (int(cx_s[ci]), int(cy_s[ci])),
                1,
                thickness=3,
            )
            joined_mask = bridged_u8 > 0
    return bridged_u8 > 0


def build_csr_geodesic_graph(
    domain: np.ndarray,
    cost: np.ndarray,
) -> Optional[Tuple[Any, np.ndarray, np.ndarray, np.ndarray]]:
    """Build reusable 8-connected sparse foreground graph ``(csr_graph, node_ids, fg_ys, fg_xs)``."""
    try:
        from scipy.sparse import csr_matrix
    except ImportError:
        return None
    H, W = domain.shape
    node_ids = np.full((H, W), -1, dtype=np.int32)
    fg_ys, fg_xs = np.nonzero(domain)
    num_fg = int(fg_xs.size)
    if num_fg == 0:
        return None
    node_ids[fg_ys, fg_xs] = np.arange(num_fg, dtype=np.int32)

    src_list: List[np.ndarray] = []
    dst_list: List[np.ndarray] = []
    w_list: List[np.ndarray] = []
    for dy, dx, step_len in (
        (0, 1, 1.0),
        (1, 0, 1.0),
        (1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
    ):
        y0_s = slice(0, H - dy)
        y1_s = slice(dy, H)
        if dx >= 0:
            x0_s = slice(0, W - dx)
            x1_s = slice(dx, W)
        else:
            x0_s = slice(-dx, W)
            x1_s = slice(0, W + dx)
        u = node_ids[y0_s, x0_s]
        v = node_ids[y1_s, x1_s]
        valid = (u >= 0) & (v >= 0)
        if not np.any(valid):
            continue
        u_valid = u[valid]
        v_valid = v[valid]
        c_uv = (
            0.5 * step_len * (cost[y0_s, x0_s][valid] + cost[y1_s, x1_s][valid])
        ).astype(np.float32)
        src_list.append(u_valid)
        dst_list.append(v_valid)
        w_list.append(c_uv)

    if src_list:
        rows = np.concatenate(src_list)
        cols = np.concatenate(dst_list)
        weights = np.concatenate(w_list)
        graph = csr_matrix((weights, (rows, cols)), shape=(num_fg, num_fg))
    else:
        graph = csr_matrix((num_fg, num_fg), dtype=np.float32)
    return graph, node_ids, fg_ys, fg_xs


def compute_masked_geodesic_distances(
    seed_masks: Sequence[np.ndarray],
    domain_mask: np.ndarray,
    *,
    edge_strength: Optional[np.ndarray] = None,
    edge_weight: float = 3.5,
    max_solve_side: int = 256,
    bridge_occluder_gaps: bool = False,
) -> np.ndarray:
    """Compute edge-weighted geodesic distances ``(K, H, W)`` strictly inside ``domain_mask``.

    Paths cannot cross background pixels ``~domain_mask``, preventing curled/coiled
    appendages (e.g. a tail tip near the nose) from bleeding across air gaps.
    When ``bridge_occluder_gaps=True`` and ``domain_mask`` is sliced into multiple
    disconnected fragments by a narrow occluder (e.g. overhead cage bars), wavefronts
    route across narrow inter-fragment bridges while output distances on ``~domain_mask``
    remain ``np.inf``.
    """
    orig_domain = np.asarray(domain_mask, dtype=bool)
    H, W = orig_domain.shape
    num_seeds = len(seed_masks)
    if num_seeds == 0:
        return np.zeros((0, H, W), dtype=np.float32)
    if not np.any(orig_domain):
        return np.full((num_seeds, H, W), np.inf, dtype=np.float32)

    domain = (
        bridge_disconnected_mask_islands(orig_domain, max_gap_px=22)
        if bridge_occluder_gaps
        else orig_domain
    )

    cost = np.ones((H, W), dtype=np.float32)
    if edge_strength is not None and float(edge_weight) > 0.0:
        cost = cost + float(edge_weight) * np.asarray(edge_strength, dtype=np.float32)
    if bridge_occluder_gaps:
        bridge_only = domain & (~orig_domain)
        if np.any(bridge_only):
            cost[bridge_only] = 1.35

    try:
        import scipy.sparse.csgraph as _csgraph  # noqa: F401

        has_scipy = True
    except ImportError:
        has_scipy = False

    max_grid = max(
        32, int(max_solve_side) if has_scipy else min(int(max_solve_side), 112)
    )
    if max(H, W) > max_grid:
        scale = float(max_grid) / float(max(H, W))
        gh = max(8, int(round(H * scale)))
        gw = max(8, int(round(W * scale)))
        g_domain = (
            cv2.resize(
                domain.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST
            )
            > 0
        )
        if not np.any(g_domain):
            g_domain = (
                cv2.resize(
                    domain.astype(np.float32), (gw, gh), interpolation=cv2.INTER_LINEAR
                )
                > 0.05
            )
        g_cost = cv2.resize(cost, (gw, gh), interpolation=cv2.INTER_AREA) / scale
        g_seeds = []
        for smask in seed_masks:
            s_bool = np.asarray(smask, dtype=bool) & domain
            gs = (
                cv2.resize(
                    s_bool.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST
                )
                > 0
            ) & g_domain
            if not np.any(gs) and np.any(s_bool):
                ys_s, xs_s = np.nonzero(s_bool)
                cy_s = min(gh - 1, max(0, int(round(float(ys_s.mean()) * gh / H))))
                cx_s = min(gw - 1, max(0, int(round(float(xs_s.mean()) * gw / W))))
                gs[cy_s, cx_s] = True
                g_domain[cy_s, cx_s] = True
            g_seeds.append(gs)
    else:
        gh, gw = H, W
        g_domain = domain
        g_cost = cost
        g_seeds = [np.asarray(sm, dtype=bool) & domain for sm in seed_masks]

    dist: Optional[np.ndarray] = None
    csr_built = build_csr_geodesic_graph(g_domain, g_cost)
    if csr_built is not None:
        try:
            from scipy.sparse.csgraph import dijkstra

            graph, node_ids, fg_ys, fg_xs = csr_built
            dist = np.full((num_seeds, gh, gw), np.inf, dtype=np.float32)
            for idx, gs in enumerate(g_seeds):
                seed_nodes = node_ids[gs]
                if seed_nodes.size == 0:
                    continue
                dists_fg = dijkstra(
                    graph,
                    directed=False,
                    indices=seed_nodes,
                    min_only=True,
                )
                dist[idx, fg_ys, fg_xs] = dists_fg.astype(np.float32)
        except ImportError:
            dist = None

    if dist is None:
        # Pure-NumPy fallback: vectorized 8-neighbor Bellman-Ford on compact grid (<= 112 px).
        dist = np.full((num_seeds, gh, gw), np.inf, dtype=np.float32)
        for idx, gs in enumerate(g_seeds):
            dist[idx, gs] = 0.0

        ch = 0.5 * (g_cost[:, :-1] + g_cost[:, 1:])
        cv_step = 0.5 * (g_cost[:-1, :] + g_cost[1:, :])
        cd1 = 0.5 * math.sqrt(2.0) * (g_cost[:-1, :-1] + g_cost[1:, 1:])
        cd2 = 0.5 * math.sqrt(2.0) * (g_cost[:-1, 1:] + g_cost[1:, :-1])
        inv_dom = ~g_domain

        max_iters = 2 * (gh + gw) + 8
        for _ in range(max_iters):
            prev = dist.copy()
            dist[:, :, 1:] = np.minimum(dist[:, :, 1:], dist[:, :, :-1] + ch)
            dist[:, :, :-1] = np.minimum(dist[:, :, :-1], dist[:, :, 1:] + ch)
            dist[:, 1:, :] = np.minimum(dist[:, 1:, :], dist[:, :-1, :] + cv_step)
            dist[:, :-1, :] = np.minimum(dist[:, :-1, :], dist[:, 1:, :] + cv_step)
            dist[:, 1:, 1:] = np.minimum(dist[:, 1:, 1:], dist[:, :-1, :-1] + cd1)
            dist[:, :-1, :-1] = np.minimum(dist[:, :-1, :-1], dist[:, 1:, 1:] + cd1)
            dist[:, 1:, :-1] = np.minimum(dist[:, 1:, :-1], dist[:, :-1, 1:] + cd2)
            dist[:, :-1, 1:] = np.minimum(dist[:, :-1, 1:], dist[:, 1:, :-1] + cd2)
            dist[:, inv_dom] = np.inf
            cur_finite = np.isfinite(dist)
            prev_finite = np.isfinite(prev)
            if np.array_equal(cur_finite, prev_finite) and (
                not np.any(cur_finite)
                or float(np.max(np.abs(dist[cur_finite] - prev[cur_finite]))) < 1e-3
            ):
                break

    if (gh, gw) == (H, W):
        if bridge_occluder_gaps:
            dist[:, ~orig_domain] = np.inf
        return dist

    out_full = np.full((num_seeds, H, W), np.inf, dtype=np.float32)
    for idx in range(num_seeds):
        finite_slice = np.isfinite(dist[idx])
        if not np.any(finite_slice):
            continue
        valid_f = finite_slice.astype(np.float32)
        weighted = np.where(finite_slice, dist[idx], 0.0).astype(np.float32)
        up_num = cv2.resize(weighted, (W, H), interpolation=cv2.INTER_LINEAR)
        up_den = cv2.resize(valid_f, (W, H), interpolation=cv2.INTER_LINEAR)
        reach = (up_den > 1e-3) & orig_domain
        out_full[idx, reach] = up_num[reach] / np.maximum(up_den[reach], 1e-4)
    return out_full


def clean_part_components(
    mask: np.ndarray,
    score_map: np.ndarray,
    *,
    min_area_px: int,
) -> np.ndarray:
    if not np.any(mask):
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return mask
    keep = np.zeros_like(mask, dtype=bool)
    best_comp = 1
    best_mass = -1.0
    for comp_id in range(1, num_labels):
        area = int(stats[comp_id, cv2.CC_STAT_AREA])
        comp_mask = labels == comp_id
        mass = float(score_map[comp_mask].sum())
        if mass > best_mass:
            best_mass = mass
            best_comp = comp_id
        if area >= min_area_px:
            keep |= comp_mask
    if not np.any(keep) and int(stats[best_comp, cv2.CC_STAT_AREA]) >= max(
        1, min_area_px // 2
    ):
        keep |= labels == best_comp
    return keep


def largest_valid_polygon(geom: Any) -> Any:
    from shapely.geometry import GeometryCollection, MultiPolygon, Polygon

    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom if geom.area > 0.0 else None
    if isinstance(geom, MultiPolygon):
        polys = [p for p in geom.geoms if isinstance(p, Polygon) and p.area > 0.0]
        return max(polys, key=lambda p: p.area) if polys else None
    if isinstance(geom, GeometryCollection):
        polys = [
            cand
            for item in geom.geoms
            if (cand := largest_valid_polygon(item)) is not None
        ]
        return max(polys, key=lambda p: p.area) if polys else None
    return None


def rasterize_polygon(
    points: Sequence[Sequence[float]],
    height: int,
    width: int,
) -> np.ndarray:
    mask = np.zeros((int(height), int(width)), dtype=np.uint8)
    if len(points) < 3:
        return mask.astype(bool)
    arr = np.rint(np.asarray(points, dtype=np.float64)[:, :2]).astype(np.int32)
    cv2.fillPoly(mask, [arr], 1)
    return mask.astype(bool)


def mask_to_largest_polygon(
    mask: np.ndarray,
    *,
    epsilon: float = 1.0,
) -> List[Tuple[float, float]]:
    contours, _ = cv2.findContours(
        np.asarray(mask, dtype=np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    if epsilon > 0.0:
        approx = cv2.approxPolyDP(largest, float(epsilon), True)
    else:
        approx = largest
    pts = approx.reshape(-1, 2)
    if len(pts) < 3:
        pts = largest.reshape(-1, 2)
    if len(pts) < 3:
        return []
    return [(float(x), float(y)) for x, y in pts]


def polygonize_crop_parts(
    part_masks: Mapping[str, np.ndarray],
    confidences: Mapping[str, float],
    crop_mask: np.ndarray,
    crop_bbox: Tuple[int, int, int, int],
    *,
    min_part_area_px: int = 6,
    polygon_epsilon: float = 1.0,
    parent_polygon: Optional[Sequence[Tuple[float, float]]] = None,
) -> Dict[str, List[List[Tuple[float, float]]]]:
    """Extract simplified, non-overlapping polygons strictly inside the parent geometry."""
    from shapely import make_valid
    from shapely.errors import ShapelyError
    from shapely.geometry import LineString, MultiPolygon, Polygon

    cx0, cy0, _cx1, _cy1 = crop_bbox
    # Build parent Shapely geometry in full-frame coordinates for exact containment clipping.
    parent_geom = None
    if parent_polygon is not None and len(parent_polygon) >= 3:
        try:
            raw_parent = Polygon([(float(x), float(y)) for x, y in parent_polygon])
            if not raw_parent.is_valid:
                raw_parent = make_valid(raw_parent)
            parent_geom = largest_valid_polygon(raw_parent)
        except (ShapelyError, TypeError, ValueError):
            logger.debug("Failed to construct parent polygon geometry", exc_info=True)
            parent_geom = None
    if parent_geom is None:
        parent_contours, _ = cv2.findContours(
            crop_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        parent_polys = []
        for cnt in parent_contours:
            pts = cnt.reshape(-1, 2).astype(np.float64)
            if len(pts) >= 3:
                poly = Polygon([(float(x + cx0), float(y + cy0)) for x, y in pts])
                if not poly.is_valid:
                    poly = make_valid(poly)
                valid_p = largest_valid_polygon(poly)
                if valid_p is not None:
                    parent_polys.append(valid_p)
        if len(parent_polys) == 1:
            parent_geom = parent_polys[0]
        elif len(parent_polys) > 1:
            parent_geom = MultiPolygon(parent_polys)

    ordered = sorted(
        part_masks.keys(),
        key=lambda name: (-float(confidences.get(name, 0.0)), name),
    )
    claimed_geom = None
    polygons_out: Dict[str, List[List[Tuple[float, float]]]] = {}
    clearance = 1e-3
    min_comp_area = max(0.5, float(min_part_area_px) * 0.4)

    for pname in ordered:
        pm = part_masks[pname]
        contours, _ = cv2.findContours(
            pm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        contours_sorted = sorted(contours, key=cv2.contourArea, reverse=True)
        candidate_polys: List[Polygon] = []
        for cnt in contours_sorted:
            if (
                len(candidate_polys) >= 1
                and float(cv2.contourArea(cnt)) < min_comp_area
            ):
                continue
            if polygon_epsilon > 0.0:
                approx = cv2.approxPolyDP(cnt, float(polygon_epsilon), True)
            else:
                approx = cnt
            pts = approx.reshape(-1, 2).astype(np.float64)
            if len(pts) < 3:
                pts = cnt.reshape(-1, 2).astype(np.float64)
            if len(pts) < 3:
                continue
            shifted = [(float(x + cx0), float(y + cy0)) for x, y in pts]
            try:
                raw_g = Polygon(shifted)
                if not raw_g.is_valid:
                    raw_g = make_valid(raw_g)
                sub_p = largest_valid_polygon(raw_g)
                if sub_p is not None and sub_p.area >= 0.5:
                    candidate_polys.append(sub_p)
            except (ShapelyError, TypeError, ValueError):
                logger.debug(
                    "Skipping invalid candidate part contour for %s",
                    pname,
                    exc_info=True,
                )
                continue
        if not candidate_polys:
            continue

        try:
            geom: Any = candidate_polys[0]
            for extra_c in candidate_polys[1:]:
                geom = make_valid(geom.union(extra_c))
            if not geom.is_valid:
                geom = make_valid(geom)
            if parent_geom is not None:
                geom = make_valid(geom.intersection(parent_geom))
            if claimed_geom is not None:
                geom = make_valid(
                    geom.difference(
                        claimed_geom.buffer(clearance, quad_segs=1, join_style="mitre")
                    )
                )
            # Open any interior holes created by subtracting enclosed sibling parts
            # via hair-thin 0.02px slits so simple LabelMe rings never overlap!
            raw_pieces: List[Polygon] = (
                [geom]
                if isinstance(geom, Polygon)
                else [
                    sub_g
                    for sub_g in getattr(geom, "geoms", ())
                    if isinstance(sub_g, Polygon)
                ]
            )
            valid_pieces: List[Polygon] = []
            for rp in raw_pieces:
                if rp.area < 0.5:
                    continue
                if len(rp.interiors) == 0:
                    valid_pieces.append(rp)
                    continue
                cur_g: Any = rp
                for _pass in range(3):
                    cur_polys = (
                        [cur_g]
                        if isinstance(cur_g, Polygon)
                        else [
                            g
                            for g in getattr(cur_g, "geoms", ())
                            if isinstance(g, Polygon)
                        ]
                    )
                    holes_left = [
                        ring
                        for cp in cur_polys
                        for ring in cp.interiors
                        if len(ring.coords) >= 4
                    ]
                    if not holes_left:
                        break
                    _minx, miny, _maxx, maxy = cur_g.bounds
                    for ring in holes_left:
                        hole_p = Polygon(ring)
                        hx = (
                            float(hole_p.representative_point().x)
                            if hole_p.area > 0.0
                            else float(ring.coords[0][0])
                        )
                        slit = LineString([(hx, miny - 1.0), (hx, maxy + 1.0)]).buffer(
                            0.015, cap_style="flat"
                        )
                        cur_g = make_valid(cur_g.difference(slit))
                for sp in (
                    [cur_g]
                    if isinstance(cur_g, Polygon)
                    else list(getattr(cur_g, "geoms", ()))
                ):
                    if isinstance(sp, Polygon) and sp.area >= 0.5:
                        valid_pieces.append(sp)
            valid_pieces.sort(key=lambda g: g.area, reverse=True)
        except (ShapelyError, TypeError, ValueError):
            logger.debug(
                "Polygon clipping failed for body part %s",
                pname,
                exc_info=True,
            )
            valid_pieces = []

        if not valid_pieces:
            continue
        part_coords_list: List[List[Tuple[float, float]]] = []
        for vp in valid_pieces:
            if len(part_coords_list) >= 1 and vp.area < min_comp_area:
                continue
            coords = [(float(x), float(y)) for x, y in vp.exterior.coords[:-1]]
            if len(coords) >= 3:
                part_coords_list.append(coords)
                claimed_geom = (
                    vp if claimed_geom is None else make_valid(claimed_geom.union(vp))
                )
        if part_coords_list:
            polygons_out[pname] = part_coords_list
    return polygons_out


def split_merged_parent_blob(
    frame_rgb: np.ndarray,
    merged_mask: np.ndarray,
    members: Sequence[str],
    *,
    full_frame_tracks: Optional[Mapping[str, FullFrameInstanceTrack]] = None,
    min_part_area_px: int = 6,
    geodesic_edge_weight: float = 3.5,
    keypoints_by_instance: Optional[
        Mapping[str, Mapping[str, Tuple[float, float]]]
    ] = None,
) -> Optional[Dict[str, np.ndarray]]:
    """Partition a merged multi-animal parent mask via edge-weighted geodesics + area balance."""
    if len(members) < 2:
        return None
    bbox = tight_mask_bbox(merged_mask)
    if bbox is None:
        return None
    H, W = merged_mask.shape
    x0, y0, x1, y1 = bbox
    pad = max(4, int(round(0.08 * max(x1 - x0, y1 - y0))))
    cx0 = max(0, x0 - pad)
    cy0 = max(0, y0 - pad)
    cx1 = min(W, x1 + pad)
    cy1 = min(H, y1 + pad)
    crop_rgb = np.asarray(frame_rgb[cy0:cy1, cx0:cx1], dtype=np.uint8)
    crop_mask = np.asarray(merged_mask[cy0:cy1, cx0:cx1], dtype=bool)
    ch, cw = crop_mask.shape
    fg_ys, fg_xs = np.nonzero(crop_mask)
    total_fg = int(fg_xs.size)
    if total_fg < 2 * max(8, min_part_area_px):
        return None

    tracks = full_frame_tracks or {}
    edt = cv2.distanceTransform(crop_mask.astype(np.uint8), cv2.DIST_L2, 5)
    crop_lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Build interior anchor points / seed masks for each merged animal.
    anchor_pts: List[Tuple[float, float]] = []
    seed_masks: List[np.ndarray] = []
    target_areas: List[float] = []
    for lbl in members:
        trk = tracks.get(lbl)
        target_areas.append(
            float(trk.ema_area)
            if trk is not None and trk.ema_area > 8.0
            else float(total_fg) / float(len(members))
        )
        kps = (keypoints_by_instance or {}).get(lbl) or {}
        in_crop_kps = [
            (float(kx - cx0), float(ky - cy0))
            for kx, ky in kps.values()
            if 0 <= int(round(ky - cy0)) < ch
            and 0 <= int(round(kx - cx0)) < cw
            and crop_mask[int(round(ky - cy0)), int(round(kx - cx0))]
        ]
        sm = np.zeros((ch, cw), dtype=bool)
        if in_crop_kps:
            for kx_c, ky_c in in_crop_kps:
                cv2.circle(
                    sm.view(np.uint8),
                    (int(round(kx_c)), int(round(ky_c))),
                    2,
                    1,
                    -1,
                )
            sm &= crop_mask
            ax_m = float(np.mean([p[0] for p in in_crop_kps]))
            ay_m = float(np.mean([p[1] for p in in_crop_kps]))
            anchor_pts.append((ax_m, ay_m))
        elif trk is not None:
            pred_x = float(trk.centroid_x + trk.vel_x - cx0)
            pred_y = float(trk.centroid_y + trk.vel_y - cy0)
            d2 = (fg_xs - pred_x) ** 2 + (fg_ys - pred_y) ** 2
            # Prefer interior medial pixels near the motion-predicted centroid.
            score_anchor = -np.sqrt(d2) + 0.35 * edt[fg_ys, fg_xs]
            best_i = int(np.argmax(score_anchor))
            bx, by = int(fg_xs[best_i]), int(fg_ys[best_i])
            cv2.circle(sm.view(np.uint8), (bx, by), 2, 1, -1)
            sm &= crop_mask
            anchor_pts.append((float(bx), float(by)))
        else:
            anchor_pts.append((float(fg_xs.mean()), float(fg_ys.mean())))
        seed_masks.append(sm)

    # If any seeds are empty or nearly coincident (e.g. head-on overlap), separate them
    # deterministically along the blob's principal axis aligned with track positions/appearance.
    min_pair_dist = min(
        (
            math.hypot(
                anchor_pts[i][0] - anchor_pts[j][0],
                anchor_pts[i][1] - anchor_pts[j][1],
            )
            for i in range(len(members))
            for j in range(i + 1, len(members))
        ),
        default=0.0,
    )
    if min_pair_dist < 5.0 or any(not np.any(sm) for sm in seed_masks):
        mx_c, my_c = float(fg_xs.mean()), float(fg_ys.mean())
        dx_c = fg_xs.astype(np.float32) - mx_c
        dy_c = fg_ys.astype(np.float32) - my_c
        cxx = float(np.mean(dx_c * dx_c))
        cyy = float(np.mean(dy_c * dy_c))
        cxy = float(np.mean(dx_c * dy_c))
        disc = math.sqrt(max(0.0, (cxx - cyy) ** 2 + 4.0 * cxy * cxy))
        lam1 = max(1.0, 0.5 * (cxx + cyy + disc))
        vx, vy = (
            (lam1 - cyy, cxy) if (abs(cxy) > 1e-6 or cxx >= cyy) else (cxy, lam1 - cxx)
        )
        vn = max(1e-6, math.hypot(vx, vy))
        vx, vy = vx / vn, vy / vn
        proj = dx_c * vx + dy_c * vy
        quant_targets = np.linspace(-0.55, 0.55, len(members)) * float(
            np.percentile(np.abs(proj), 90)
        )
        # Order members along (vx, vy) according to their prior motion-predicted projection!
        member_proj = []
        for idx_m, lbl in enumerate(members):
            trk = tracks.get(lbl)
            if trk is not None:
                px_m = float(trk.centroid_x + trk.vel_x - cx0) - mx_c
                py_m = float(trk.centroid_y + trk.vel_y - cy0) - my_c
                p_val = px_m * vx + py_m * vy
            else:
                p_val = (anchor_pts[idx_m][0] - mx_c) * vx + (
                    anchor_pts[idx_m][1] - my_c
                ) * vy
            member_proj.append((p_val, idx_m))
        member_proj.sort(key=lambda item: item[0])
        seed_masks = [np.zeros((ch, cw), dtype=bool) for _ in members]
        for rank_i, (_pval, m_idx) in enumerate(member_proj):
            target_p = quant_targets[rank_i]
            best_fg = int(
                np.argmax(-np.abs(proj - target_p) + 0.25 * edt[fg_ys, fg_xs])
            )
            sx, sy = int(fg_xs[best_fg]), int(fg_ys[best_fg])
            cv2.circle(seed_masks[m_idx].view(np.uint8), (sx, sy), 2, 1, -1)
            seed_masks[m_idx] &= crop_mask

    edge_map = compute_crop_edge_strength(crop_rgb, crop_mask)
    geo_dists = compute_masked_geodesic_distances(
        seed_masks,
        crop_mask,
        edge_strength=edge_map,
        edge_weight=max(4.5, geodesic_edge_weight),
    )
    scale_len = max(6.0, 0.35 * math.sqrt(float(total_fg)))
    M = len(members)
    base_scores = np.full((M, ch, cw), -1e6, dtype=np.float32)
    for m_idx, lbl in enumerate(members):
        d_slice = geo_dists[m_idx]
        finite = np.isfinite(d_slice)
        s_geo = np.where(finite, -d_slice / scale_len, -8.0)
        trk = tracks.get(lbl)
        if trk is not None:
            lab_diff = np.linalg.norm(crop_lab - trk.mean_lab[None, None, :], axis=-1)
            s_app = -0.04 * lab_diff
        else:
            s_app = 0.0
        base_scores[m_idx] = (s_geo + s_app).astype(np.float32)
        base_scores[m_idx, ~crop_mask] = -1e6

    # Calibrate additive area-balance biases so neither animal swallows the entire blob.
    sum_targets = max(1.0, float(sum(target_areas)))
    target_shares = [t / sum_targets for t in target_areas]
    biases = np.zeros(M, dtype=np.float32)
    for _ in range(5):
        adj = base_scores + biases[:, None, None]
        winners = np.argmax(adj, axis=0)
        for m_idx in range(M):
            cur_share = float(np.count_nonzero(crop_mask & (winners == m_idx))) / float(
                total_fg
            )
            err = target_shares[m_idx] - cur_share
            biases[m_idx] += float(np.clip(1.25 * err, -0.45, 0.45))
        biases -= float(biases.mean())

    final_winners = np.argmax(base_scores + biases[:, None, None], axis=0)
    min_req = max(8, min_part_area_px)
    out_masks: Dict[str, np.ndarray] = {}
    for m_idx, lbl in enumerate(members):
        sub_crop = crop_mask & (final_winners == m_idx)
        sub_crop = clean_part_components(
            sub_crop,
            np.exp(np.clip(base_scores[m_idx], -10.0, 10.0)),
            min_area_px=min_req,
        )
        if int(np.count_nonzero(sub_crop)) < min_req:
            return None
        full_m = np.zeros((H, W), dtype=bool)
        full_m[cy0:cy1, cx0:cx1] = sub_crop
        out_masks[lbl] = full_m
    return out_masks


def parse_frame_instances_and_seed_parts(
    payload: Mapping[str, Any],
    *,
    default_height: int,
    default_width: int,
    infer_nested_seeds: bool = True,
) -> Tuple[
    Dict[str, np.ndarray],
    Dict[str, List[Tuple[float, float]]],
    Dict[str, Optional[int | str]],
    Dict[str, Dict[str, np.ndarray]],
    Dict[str, Dict[str, Tuple[float, float]]],
]:
    """Extract parent instances, explicit/nested body-part seeds, and keypoints from a LabelMe payload."""
    img_h = int(payload.get("imageHeight") or default_height)
    img_w = int(payload.get("imageWidth") or default_width)
    shapes = payload.get("shapes") or []
    if not isinstance(shapes, list):
        shapes = []

    raw_polygons: List[
        Tuple[
            int,
            Mapping[str, Any],
            str,
            Optional[int | str],
            List[Tuple[float, float]],
            np.ndarray,
        ]
    ] = []
    explicit_parts: List[
        Tuple[Mapping[str, Any], str, str, Optional[int | str], np.ndarray]
    ] = []
    point_shapes: List[Mapping[str, Any]] = []

    for idx, shape in enumerate(shapes):
        if not isinstance(shape, Mapping) or is_zone_shape_payload(shape):
            continue
        stype = str(shape.get("shape_type") or "polygon").strip().lower()
        if stype == "point":
            point_shapes.append(shape)
            continue
        if stype != "polygon":
            continue
        pts_raw = shape.get("points") or []
        pts = [
            (float(pt[0]), float(pt[1]))
            for pt in pts_raw
            if isinstance(pt, (list, tuple)) and len(pt) >= 2
        ]
        if len(pts) < 3:
            continue
        mask = rasterize_polygon(pts, img_h, img_w)
        if not np.any(mask):
            continue
        gid = shape.get("group_id")
        if is_body_part_shape_payload(shape):
            parent_hint = extract_body_part_parent_instance(shape)
            part_lbl = extract_body_part_label(shape) or "part"
            explicit_parts.append((shape, parent_hint, part_lbl, gid, mask))
        else:
            flags = (
                shape.get("flags") if isinstance(shape.get("flags"), Mapping) else {}
            )
            inst_lbl = str(
                shape.get("instance_label")
                or (flags.get("instance_label") if flags else "")
                or shape.get("label")
                or ""
            ).strip()
            if inst_lbl:
                raw_polygons.append((idx, shape, inst_lbl, gid, pts, mask))

    # Optional automatic nested seed detection when a user manually draws child polygons
    # (e.g. "head", "torso", "tail") inside a parent animal polygon ("mouse_1") without custom flags.
    nested_child_indices: set[int] = set()
    inferred_parts: List[Tuple[str, str, np.ndarray]] = []
    if infer_nested_seeds and len(raw_polygons) >= 2:
        areas = [int(np.count_nonzero(item[5])) for item in raw_polygons]
        for c_i, (_s_idx, c_shape, c_lbl, c_gid, _c_pts, c_mask) in enumerate(
            raw_polygons
        ):
            c_area = areas[c_i]
            if c_area <= 0:
                continue
            best_parent_i: Optional[int] = None
            best_containment = 0.0
            for p_i, (_ps_idx, _p_shape, p_lbl, p_gid, _p_pts, p_mask) in enumerate(
                raw_polygons
            ):
                if p_i == c_i or p_i in nested_child_indices:
                    continue
                p_area = areas[p_i]
                if c_area >= 0.90 * p_area:
                    continue
                # Never treat two same-class animals ("mouse" inside "mouse") as parent/part!
                if c_lbl.lower() == p_lbl.lower():
                    continue
                if (
                    c_gid is not None
                    and p_gid is not None
                    and str(c_gid).strip() != str(p_gid).strip()
                ):
                    continue
                inter = int(np.count_nonzero(c_mask & p_mask))
                containment = float(inter) / float(c_area)
                if containment >= 0.85 and containment > best_containment:
                    best_containment = containment
                    best_parent_i = p_i
            if best_parent_i is not None:
                nested_child_indices.add(c_i)

    # Assign stable disambiguated parent names first, then attach inferred nested parts.
    identity_counts: Dict[str, int] = defaultdict(int)
    seen_identities: Dict[str, set[str]] = defaultdict(set)
    for orig_i, (_idx, sh, lbl, gid, _pts, _m) in enumerate(raw_polygons):
        if orig_i in nested_child_indices:
            continue
        flags = sh.get("flags") if isinstance(sh.get("flags"), Mapping) else {}
        explicit_inst = str(
            sh.get("instance_label")
            or (flags.get("instance_label") if flags else "")
            or ""
        ).strip()
        if explicit_inst:
            id_key = f"inst:{explicit_inst}"
        elif gid not in (None, ""):
            id_key = f"gid:{str(gid).strip()}"
        else:
            id_key = f"anon:{orig_i}"
        if id_key not in seen_identities[lbl]:
            seen_identities[lbl].add(id_key)
            identity_counts[lbl] += 1

    parent_masks: Dict[str, np.ndarray] = {}
    parent_polys: Dict[str, List[Tuple[float, float]]] = {}
    parent_gids: Dict[str, Optional[int | str]] = {}
    gid_to_parent: Dict[str, str] = {}
    entry_index_to_parent_name: Dict[int, str] = {}
    seen_ord: Dict[str, int] = defaultdict(int)

    for orig_i, (_idx, _sh, lbl, gid, pts, mask) in enumerate(raw_polygons):
        if orig_i in nested_child_indices:
            continue
        if identity_counts[lbl] > 1:
            if gid not in (None, ""):
                inst_name = f"{lbl}_{str(gid).strip()}"
            else:
                inst_name = f"{lbl}_{seen_ord[lbl]}"
                seen_ord[lbl] += 1
                while inst_name in parent_masks:
                    inst_name = f"{lbl}_{seen_ord[lbl]}"
                    seen_ord[lbl] += 1
        else:
            inst_name = lbl

        if inst_name in parent_masks:
            parent_masks[inst_name] = parent_masks[inst_name] | mask
            # Empty list signals multi-polygon parent so segment_frame clips to all mask islands.
            parent_polys[inst_name] = []
        else:
            parent_masks[inst_name] = mask
            parent_polys[inst_name] = pts
            parent_gids[inst_name] = gid
            if gid not in (None, ""):
                gid_to_parent[str(gid).strip()] = inst_name
        entry_index_to_parent_name[orig_i] = inst_name

    # Resolve nested inferred parts to their containing disambiguated parent.
    for c_i in sorted(nested_child_indices):
        _idx, _c_sh, c_lbl, c_gid, _c_pts, c_mask = raw_polygons[c_i]
        part_name = extract_body_part_label(_c_sh) or c_lbl
        chosen_parent = None
        if c_gid not in (None, "") and str(c_gid).strip() in gid_to_parent:
            chosen_parent = gid_to_parent[str(c_gid).strip()]
        if chosen_parent is None:
            best_inter = 0
            for pname, pmask in parent_masks.items():
                inter = int(np.count_nonzero(c_mask & pmask))
                if inter > best_inter:
                    best_inter = inter
                    chosen_parent = pname
        if chosen_parent is not None:
            if part_name.lower().startswith(f"{chosen_parent.lower()}:"):
                part_name = part_name.split(":", 1)[1].strip() or part_name
            inferred_parts.append((chosen_parent, part_name, c_mask))

    seed_parts: Dict[str, Dict[str, np.ndarray]] = defaultdict(dict)
    for _sh, parent_hint, part_lbl, gid, pmask in explicit_parts:
        target_parent = None
        if parent_hint and parent_hint in parent_masks:
            target_parent = parent_hint
        elif gid not in (None, "") and str(gid).strip() in gid_to_parent:
            target_parent = gid_to_parent[str(gid).strip()]
        else:
            best_inter = 0
            for pname, inst_m in parent_masks.items():
                inter = int(np.count_nonzero(pmask & inst_m))
                if inter > best_inter:
                    best_inter = inter
                    target_parent = pname
        if target_parent is not None:
            seed_parts[target_parent][part_lbl] = pmask & parent_masks[target_parent]

    for target_parent, part_lbl, pmask in inferred_parts:
        seed_parts[target_parent].setdefault(
            part_lbl, pmask & parent_masks[target_parent]
        )

    # Associate visible keypoints with their parent instance.
    keypoints_by_inst: Dict[str, Dict[str, Tuple[float, float]]] = defaultdict(dict)
    for shape in point_shapes:
        if shape.get("visible") is False:
            continue
        kp_vis = visibility_from_labelme_shape(shape)
        if kp_vis is not None and int(kp_vis) < int(KeypointVisibility.VISIBLE):
            continue
        pts_raw = shape.get("points") or []
        if (
            not pts_raw
            or not isinstance(pts_raw[0], (list, tuple))
            or len(pts_raw[0]) < 2
        ):
            continue
        px, py = float(pts_raw[0][0]), float(pts_raw[0][1])
        if not (math.isfinite(px) and math.isfinite(py)):
            continue
        flags = shape.get("flags") if isinstance(shape.get("flags"), Mapping) else {}
        inst_hint = str(
            shape.get("instance_label")
            or (flags.get("instance_label") if flags else "")
            or ""
        ).strip()
        kp_lbl = str(
            shape.get("display_label")
            or (flags.get("display_label") if flags else "")
            or shape.get("label")
            or ""
        ).strip()
        if not kp_lbl:
            continue
        gid = shape.get("group_id")
        owner = None
        if inst_hint and inst_hint in parent_masks:
            owner = inst_hint
        elif gid not in (None, "") and str(gid).strip() in gid_to_parent:
            owner = gid_to_parent[str(gid).strip()]
        elif len(parent_masks) == 1:
            owner = next(iter(parent_masks))
        else:
            ix = int(round(px))
            iy = int(round(py))
            containing = [
                pname
                for pname, pmask in parent_masks.items()
                if 0 <= iy < img_h and 0 <= ix < img_w and bool(pmask[iy, ix])
            ]
            if len(containing) == 1:
                owner = containing[0]
        if owner is not None:
            if kp_lbl.lower().startswith(f"{owner.lower()}:"):
                kp_lbl = kp_lbl.split(":", 1)[1].strip() or kp_lbl
            keypoints_by_inst[owner][kp_lbl] = (px, py)

    return (
        parent_masks,
        parent_polys,
        parent_gids,
        dict(seed_parts),
        dict(keypoints_by_inst),
    )


# Private aliases for backward compatibility with body_parts.py re-exports.
_InstanceCrop = InstanceCrop
_FullFrameInstanceTrack = FullFrameInstanceTrack
_l2_normalize_channels = l2_normalize_channels
_l2_normalize_vec = l2_normalize_vec
_prepare_instance_crop = prepare_instance_crop
_scale_keypoints_to_work = scale_keypoints_to_work
_compute_crop_edge_strength = compute_crop_edge_strength
_bridge_disconnected_mask_islands = bridge_disconnected_mask_islands
_build_csr_geodesic_graph = build_csr_geodesic_graph
_clean_part_components = clean_part_components
_largest_valid_polygon = largest_valid_polygon
_rasterize_polygon = rasterize_polygon
_mask_to_largest_polygon = mask_to_largest_polygon
_polygonize_crop_parts = polygonize_crop_parts
_split_merged_parent_blob = split_merged_parent_blob
