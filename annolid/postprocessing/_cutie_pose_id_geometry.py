"""Pure-Python/NumPy COCO RLE, bitmap, polygon geometry, and mask health for Cutie Pose ID."""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
import csv
import json
import logging
import math
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    visibility_from_labelme_shape,
)
from annolid.annotation.pose_interop.model import PosePoint
from annolid.annotation.pose_schema import PoseSchema
from annolid.annotation.shape_identity import resolve_point_shape_identity
from annolid.postprocessing._cutie_pose_id_types import (
    _CUTIE_RECOVERY_NOTE_TOKENS,
    _MAX_RLE_PIXELS,
    _TRAILING_INT_RE,
    CutiePoseIDConfig,
    MaskInstanceGeometry,
    _PoseRecord,
)
from annolid.postprocessing._identity_common import (
    bbox_iou,
    compute_shape_geometry,
    is_whole_instance_shape,
    load_annotation_frames,
    normalize_id,
    normalize_text,
    point_xy,
    safe_float,
    shape_instance_label,
    shape_points,
    shape_track_id,
)
from annolid.utils.assignment import solve_linear_assignment
from annolid.utils.body_part_shapes import split_body_part_csv_instance_name
from annolid.utils.zone_shapes import is_zone_shape_payload

logger = logging.getLogger(__name__)


def _decode_coco_compressed_rle_counts(counts_str: str) -> Optional[List[int]]:
    """Pure-Python decoder for COCO LEB128 delta-encoded compressed RLE counts."""
    if not counts_str:
        return None
    cnts: List[int] = []
    n = len(counts_str)
    p = 0
    while p < n:
        x = 0
        k = 0
        more = True
        c = 0
        while more:
            if p >= n:
                return None
            c = ord(counts_str[p]) - 48
            if c < 0:
                return None
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if k > 12:
                return None
        if c & 0x10:
            x -= 1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        if x < 0:
            return None
        cnts.append(int(x))
    return cnts


def _rle_counts_to_cropped_bitmap(
    counts: Sequence[int],
    height: int,
    width: int,
) -> Optional[Tuple[np.ndarray, Tuple[int, int]]]:
    """Decode COCO Fortran-order RLE counts directly into a tight foreground bool crop.

    Runs in O(#runs) memory and time without allocating a full ``(height, width)`` buffer.
    """
    if height <= 0 or width <= 0 or (height * width) > _MAX_RLE_PIXELS:
        return None
    total = int(height) * int(width)
    if not counts:
        return None

    pos = 0
    fg_runs: List[Tuple[int, int]] = []
    min_x = width
    max_x = -1
    min_y = height
    max_y = -1

    for idx, raw_run in enumerate(counts):
        if isinstance(raw_run, bool):
            return None
        try:
            run = int(raw_run)
        except (TypeError, ValueError):
            return None
        if run < 0:
            return None
        end = pos + run
        if end > total:
            return None
        if (idx & 1) == 1 and run > 0:
            fg_runs.append((pos, end))
            c0, r0 = divmod(pos, height)
            c1, r1 = divmod(end - 1, height)
            if c0 < min_x:
                min_x = c0
            if c1 > max_x:
                max_x = c1
            if c0 == c1:
                if r0 < min_y:
                    min_y = r0
                if r1 > max_y:
                    max_y = r1
            else:
                min_y = 0
                max_y = height - 1
        pos = end

    if pos != total or not fg_runs or max_x < min_x or max_y < min_y:
        return None

    crop_h = max_y - min_y + 1
    crop_w = max_x - min_x + 1
    crop = np.zeros((crop_h, crop_w), dtype=bool)
    for start, end in fg_runs:
        c0, r0 = divmod(start, height)
        c1, r1 = divmod(end - 1, height)
        if c0 == c1:
            crop[r0 - min_y : r1 - min_y + 1, c0 - min_x] = True
        else:
            crop[r0 - min_y : height - min_y, c0 - min_x] = True
            if c1 > c0 + 1:
                crop[0 : height - min_y, (c0 + 1 - min_x) : (c1 - min_x)] = True
            crop[0 : r1 - min_y + 1, c1 - min_x] = True

    return crop, (int(min_x), int(min_y))


def _compute_mask_boundary_xy(
    crop: np.ndarray,
    origin: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return frame-coordinate ``(bx, by)`` int32 arrays of 4-connected boundary pixels."""
    if crop.size == 0:
        empty = np.empty((0,), dtype=np.int32)
        return empty, empty
    pad = np.pad(crop, 1, mode="constant", constant_values=False)
    interior = crop & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    boundary = crop & ~interior
    by, bx = np.nonzero(boundary)
    ox, oy = int(origin[0]), int(origin[1])
    return (
        bx.astype(np.int32, copy=False) + ox,
        by.astype(np.int32, copy=False) + oy,
    )


def _rdp_simplify_polygon(
    pts: Sequence[Tuple[float, float]],
    *,
    epsilon: float = 1.5,
) -> List[Tuple[float, float]]:
    """Ramer-Douglas-Peucker simplification for an open/closed polyline in pure Python."""
    n = len(pts)
    if n <= 4:
        return list(pts)
    keep = [False] * n
    keep[0] = True
    keep[-1] = True
    stack: List[Tuple[int, int]] = [(0, n - 1)]
    while stack:
        s_idx, e_idx = stack.pop()
        if e_idx <= s_idx + 1:
            continue
        ax, ay = pts[s_idx]
        bx, by = pts[e_idx]
        max_d = -1.0
        far_idx = -1
        for i in range(s_idx + 1, e_idx):
            d = _point_to_segment_distance(pts[i][0], pts[i][1], ax, ay, bx, by)
            if d > max_d:
                max_d = d
                far_idx = i
        if max_d > epsilon and far_idx > s_idx:
            keep[far_idx] = True
            stack.append((s_idx, far_idx))
            stack.append((far_idx, e_idx))
    return [pts[i] for i in range(n) if keep[i]]


def _trace_crop_outer_contour_pure_python(
    crop: np.ndarray,
    origin: Tuple[int, int],
    *,
    max_vertices: int = 96,
) -> Tuple[Tuple[float, float], ...]:
    """Pure-Python Moore-neighbor contour tracer (fallback when ``cv2`` is unavailable)."""
    mh, mw = crop.shape
    ys, xs = np.nonzero(crop)
    if xs.size == 0:
        return ()
    ox, oy = float(origin[0]), float(origin[1])
    pad = np.pad(crop, 1, mode="constant", constant_values=False)
    sr = int(ys[0]) + 1
    sc = int(xs[0]) + 1

    dirs: Tuple[Tuple[int, int], ...] = (
        (0, -1),
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
    )
    dir_to_idx = {d: i for i, d in enumerate(dirs)}

    contour: List[Tuple[float, float]] = [
        (ox + float(sc - 1) + 0.5, oy + float(sr - 1) + 0.5)
    ]
    cur_r, cur_c = sr, sc
    back_idx = 0  # (sr, sc - 1) is guaranteed False
    max_steps = min(200_000, max(64, 4 * (mh * mw + 4)))

    for _ in range(max_steps):
        found = False
        nxt_r = cur_r
        nxt_c = cur_c
        nxt_back = back_idx
        for off in range(1, 9):
            d_idx = (back_idx + off) % 8
            dr, dc = dirs[d_idx]
            nr, nc = cur_r + dr, cur_c + dc
            if pad[nr, nc]:
                prev_d = dirs[(d_idx - 1) % 8]
                bg_r, bg_c = cur_r + prev_d[0], cur_c + prev_d[1]
                nxt_r, nxt_c = nr, nc
                nxt_back = dir_to_idx[(bg_r - nr, bg_c - nc)]
                found = True
                break
        if not found:
            break
        if nxt_r == sr and nxt_c == sc and nxt_back == 0:
            break
        cur_r, cur_c, back_idx = nxt_r, nxt_c, nxt_back
        contour.append((ox + float(cur_c - 1) + 0.5, oy + float(cur_r - 1) + 0.5))

    if len(contour) < 3:
        x0, y0 = float(origin[0]), float(origin[1])
        x1, y1 = x0 + float(mw), y0 + float(mh)
        return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))

    simplified = _rdp_simplify_polygon(contour, epsilon=1.5)
    if len(simplified) > max_vertices:
        step = max(1, int(math.ceil(float(len(simplified)) / float(max_vertices))))
        simplified = simplified[::step]
    if len(simplified) < 3:
        return tuple(contour[:max_vertices])
    return tuple(simplified)


def _extract_crop_outer_polygon(
    crop: np.ndarray,
    origin: Tuple[int, int],
    *,
    max_vertices: int = 96,
) -> Tuple[Tuple[float, float], ...]:
    """Extract a compact outer contour polygon from a cropped bool mask for overlay previews."""
    mh, mw = crop.shape
    if mh <= 0 or mw <= 0 or not np.any(crop):
        return ()
    ox, oy = float(origin[0]), float(origin[1])
    try:
        import cv2

        contours, _ = cv2.findContours(
            crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            best = max(contours, key=cv2.contourArea)
            if best.shape[0] >= 3:
                perim = float(cv2.arcLength(best, True))
                eps = max(1.0, min(3.0, 0.005 * perim))
                approx = cv2.approxPolyDP(best, eps, True)
                if approx.shape[0] >= 3:
                    best = approx
                pts = best.reshape(-1, 2)
                if pts.shape[0] > max_vertices:
                    step = max(
                        1, int(math.ceil(float(pts.shape[0]) / float(max_vertices)))
                    )
                    pts = pts[::step]
                if pts.shape[0] >= 3:
                    return tuple(
                        (ox + float(p[0]) + 0.5, oy + float(p[1]) + 0.5) for p in pts
                    )
    except Exception as exc:
        logger.debug(
            "OpenCV contour extraction unavailable; using pure-Python fallback: %s",
            exc,
        )
    return _trace_crop_outer_contour_pure_python(
        crop, origin, max_vertices=max_vertices
    )


def _bitmap_to_mask_geometry(
    raw_mask: np.ndarray,
    *,
    origin: Tuple[int, int],
    mask_id: str,
    group_id: Optional[int],
    track_id: Optional[str],
    has_recovery_note: bool = False,
    recovery_note: str = "",
    annotation_source: str = "",
) -> Optional[MaskInstanceGeometry]:
    """Build a compact tight-cropped ``MaskInstanceGeometry`` from a 2D boolean bitmap."""
    arr = np.asarray(raw_mask)
    if arr.ndim > 2:
        arr = arr[..., 0]
    if arr.ndim != 2 or arr.size == 0:
        return None
    bool_arr = arr.astype(bool, copy=False)
    ys, xs = np.nonzero(bool_arr)
    if xs.size == 0:
        return None

    lx0 = int(xs.min())
    lx1 = int(xs.max())
    ly0 = int(ys.min())
    ly1 = int(ys.max())
    crop = np.ascontiguousarray(bool_arr[ly0 : ly1 + 1, lx0 : lx1 + 1], dtype=bool)
    ox = int(origin[0]) + lx0
    oy = int(origin[1]) + ly0
    ch, cw = crop.shape

    area = float(xs.size)
    cx = float(origin[0]) + float(np.mean(xs)) + 0.5
    cy = float(origin[1]) + float(np.mean(ys)) + 0.5
    bbox = (float(ox), float(oy), float(ox + cw), float(oy + ch))
    boundary_xy = _compute_mask_boundary_xy(crop, (ox, oy))
    poly = _extract_crop_outer_polygon(crop, (ox, oy))
    if len(poly) < 3:
        x1, y1, x2, y2 = bbox
        poly = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))

    return MaskInstanceGeometry(
        mask_id=str(mask_id),
        group_id=group_id,
        track_id=track_id,
        polygon=poly,
        bbox=bbox,
        centroid=(cx, cy),
        area=area,
        shape_type="mask",
        has_recovery_note=has_recovery_note,
        recovery_note=recovery_note,
        annotation_source=annotation_source,
        mask_bitmap=crop,
        mask_origin=(ox, oy),
        boundary_xy=boundary_xy,
    )


def _parse_segmentation_cell(
    raw_seg: Any,
) -> Tuple[
    Optional[Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]],
    Optional[Tuple[Tuple[float, float], ...]],
    bool,
]:
    """Parse a CSV ``segmentation`` cell containing COCO RLE or COCO polygon(s).

    Returns ``(raster_info, polygon_pts, malformed)`` where ``raster_info`` is
    ``(crop_bool, (x0, y0), (height, width))``.
    """
    if raw_seg is None:
        return None, None, False
    parsed: Any = raw_seg
    if isinstance(raw_seg, str):
        text = raw_seg.strip()
        if not text or text.lower() in {"none", "nan", "null", "{}", "[]"}:
            return None, None, False
        try:
            parsed = json.loads(text)
        except Exception:
            try:
                parsed = ast.literal_eval(text)
            except (ValueError, SyntaxError, TypeError):
                return None, None, True

    if isinstance(parsed, Mapping):
        if "counts" not in parsed or "size" not in parsed:
            return None, None, True
        size = parsed.get("size")
        counts_raw = parsed.get("counts")
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            return None, None, True
        try:
            height, width = int(size[0]), int(size[1])
        except (TypeError, ValueError):
            return None, None, True

        counts_list: Optional[List[int]] = None
        if isinstance(counts_raw, bytes):
            try:
                counts_list = _decode_coco_compressed_rle_counts(
                    counts_raw.decode("utf-8")
                )
            except UnicodeDecodeError:
                return None, None, True
        elif isinstance(counts_raw, str):
            counts_list = _decode_coco_compressed_rle_counts(counts_raw)
        elif isinstance(counts_raw, (list, tuple)):
            counts_list = list(counts_raw)
        else:
            return None, None, True

        if counts_list is None:
            return None, None, True
        decoded = _rle_counts_to_cropped_bitmap(counts_list, height, width)
        if decoded is None:
            # Valid empty RLE mask (all zeros) vs truly malformed sum mismatch:
            if (
                height > 0
                and width > 0
                and all(
                    isinstance(v, int) and not isinstance(v, bool) and v >= 0
                    for v in counts_list
                )
                and sum(counts_list) == height * width
            ):
                return None, None, False
            return None, None, True
        crop, origin = decoded
        return (crop, origin, (height, width)), None, False

    if isinstance(parsed, list) and parsed:
        # Optional support for COCO polygon segmentation lists: [[x1, y1, x2, y2, ...], ...]
        best_poly: Tuple[Tuple[float, float], ...] = ()
        best_area = -1.0
        candidates = parsed if isinstance(parsed[0], (list, tuple)) else [parsed]
        for cand in candidates:
            if (
                not isinstance(cand, (list, tuple))
                or len(cand) < 6
                or len(cand) % 2 != 0
            ):
                continue
            pts: List[Tuple[float, float]] = []
            valid = True
            for i in range(0, len(cand), 2):
                fx = safe_float(cand[i])
                fy = safe_float(cand[i + 1])
                if fx is None or fy is None:
                    valid = False
                    break
                pts.append((fx, fy))
            if valid and len(pts) >= 3:
                # Shoelace area
                n_p = len(pts)
                a2 = 0.0
                for idx in range(n_p):
                    x0, y0 = pts[idx]
                    x1, y1 = pts[(idx + 1) % n_p]
                    a2 += x0 * y1 - x1 * y0
                area = abs(a2) * 0.5
                if area > best_area:
                    best_area = area
                    best_poly = tuple(pts)
        if best_poly:
            return None, best_poly, False
        return None, None, True

    return None, None, True


def _decode_labelme_shape_mask(raw_mask: Any) -> Optional[np.ndarray]:
    """Decode a LabelMe ``shape_type='mask'`` payload (ndarray or base64 PNG) to 2D bool."""
    if raw_mask is None:
        return None
    if isinstance(raw_mask, np.ndarray):
        arr = raw_mask
        if arr.ndim > 2:
            arr = arr[..., 0]
        return arr.astype(bool) if arr.ndim == 2 and arr.size > 0 else None
    if isinstance(raw_mask, (str, bytes)) and raw_mask:
        try:
            from annolid.utils.annotation_compat import img_b64_to_arr

            arr = img_b64_to_arr(raw_mask)
            if arr.ndim > 2:
                arr = arr[..., 0]
            return arr.astype(bool) if arr.ndim == 2 and arr.size > 0 else None
        except Exception:
            return None
    return None


def _point_in_polygon(
    px: float, py: float, poly: Sequence[Tuple[float, float]]
) -> bool:
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if math.isclose(px, xi, abs_tol=1e-9) and math.isclose(py, yi, abs_tol=1e-9):
            return True
        if (yi > py) != (yj > py):
            x_intersect = (xj - xi) * (py - yi) / (yj - yi) + xi
            if px <= x_intersect:
                inside = not inside
        j = i
    return inside


def _point_to_segment_distance(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    dx = bx - ax
    dy = by - ay
    len2 = dx * dx + dy * dy
    if len2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len2))
    qx = ax + t * dx
    qy = ay + t * dy
    return math.hypot(px - qx, py - qy)


def _point_to_mask_boundary_distance(
    px: float, py: float, mask: MaskInstanceGeometry
) -> Tuple[bool, float]:
    """Return ``(is_inside, boundary_distance_px)`` where distance is ``0.0`` if inside."""
    if mask.mask_bitmap is not None:
        ox, oy = mask.mask_origin
        mh, mw = mask.mask_bitmap.shape
        ix = int(math.floor(px)) - ox
        iy = int(math.floor(py)) - oy
        if 0 <= ix < mw and 0 <= iy < mh and bool(mask.mask_bitmap[iy, ix]):
            return True, 0.0
        bxy = mask.boundary_xy
        if bxy is None:
            bxy = _compute_mask_boundary_xy(mask.mask_bitmap, mask.mask_origin)
        bx, by = bxy
        if bx.size > 0:
            bxf = bx.astype(np.float64, copy=False)
            byf = by.astype(np.float64, copy=False)
            dx = np.maximum(0.0, np.maximum(bxf - px, px - (bxf + 1.0)))
            dy = np.maximum(0.0, np.maximum(byf - py, py - (byf + 1.0)))
            min_d2 = float(np.min(dx * dx + dy * dy))
            if min_d2 <= 1e-12:
                return True, 0.0
            return False, float(math.sqrt(min_d2))
        return False, 0.0

    if mask.shape_type == "circle" and mask.circle_radius is not None:
        d_center = math.hypot(px - mask.centroid[0], py - mask.centroid[1])
        if d_center <= mask.circle_radius + 1e-6:
            return True, 0.0
        return False, float(d_center - mask.circle_radius)

    x1, y1, x2, y2 = mask.bbox
    in_bbox = (x1 - 1e-6 <= px <= x2 + 1e-6) and (y1 - 1e-6 <= py <= y2 + 1e-6)

    if mask.shape_type == "rectangle" or len(mask.polygon) < 3:
        if in_bbox:
            return True, 0.0
        dx = max(x1 - px, 0.0, px - x2)
        dy = max(y1 - py, 0.0, py - y2)
        return False, float(math.hypot(dx, dy))

    if in_bbox and _point_in_polygon(px, py, mask.polygon):
        return True, 0.0

    poly = mask.polygon
    n = len(poly)
    best_dist = math.inf
    for idx in range(n):
        ax, ay = poly[idx]
        bx, by = poly[(idx + 1) % n]
        d = _point_to_segment_distance(px, py, ax, ay, bx, by)
        if d < best_dist:
            best_dist = d
    return False, float(best_dist if math.isfinite(best_dist) else 0.0)


def _points_in_mask_grid(
    xs: np.ndarray, ys: np.ndarray, mask: MaskInstanceGeometry
) -> np.ndarray:
    """Vectorized containment test supporting both raster bitmaps and polygons."""
    if mask.mask_bitmap is not None:
        ox, oy = mask.mask_origin
        mh, mw = mask.mask_bitmap.shape
        ix = np.floor(xs).astype(np.int64) - ox
        iy = np.floor(ys).astype(np.int64) - oy
        valid = (ix >= 0) & (ix < mw) & (iy >= 0) & (iy < mh)
        out = np.zeros(xs.shape, dtype=bool)
        if np.any(valid):
            out[valid] = mask.mask_bitmap[iy[valid], ix[valid]]
        return out
    if mask.shape_type == "circle" and mask.circle_radius is not None:
        dx = xs - mask.centroid[0]
        dy = ys - mask.centroid[1]
        return (dx * dx + dy * dy) <= (mask.circle_radius * mask.circle_radius)
    if mask.shape_type == "rectangle" or len(mask.polygon) < 3:
        x1, y1, x2, y2 = mask.bbox
        return (xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2)
    return _points_in_polygon_grid(xs, ys, mask.polygon)


def _points_in_polygon_grid(
    xs: np.ndarray, ys: np.ndarray, poly: Sequence[Tuple[float, float]]
) -> np.ndarray:
    """Vectorized NumPy ray-casting test for an array of 2D points."""
    n = len(poly)
    if n < 3:
        return np.zeros(xs.shape, dtype=bool)
    inside = np.zeros(xs.shape, dtype=bool)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = (yi > ys) != (yj > ys)
        if np.any(cond):
            denom = yj - yi
            if abs(denom) > 1e-12:
                x_int = (xj - xi) * (ys[cond] - yi) / denom + xi
                inside[cond] ^= xs[cond] <= x_int
        j = i
    return inside


def _mask_pair_overlap_iou(
    a: MaskInstanceGeometry,
    b: MaskInstanceGeometry,
    *,
    grid_samples: int = 16,
) -> float:
    """Compute exact pixel IoU (when bitmaps are available) or polygon/bbox IoU."""
    if a.mask_bitmap is not None and b.mask_bitmap is not None:
        ax0, ay0 = a.mask_origin
        ah, aw = a.mask_bitmap.shape
        ax1, ay1 = ax0 + aw, ay0 + ah
        bx0, by0 = b.mask_origin
        bh, bw = b.mask_bitmap.shape
        bx1, by1 = bx0 + bw, by0 + bh
        ix0 = max(ax0, bx0)
        iy0 = max(ay0, by0)
        ix1 = min(ax1, bx1)
        iy1 = min(ay1, by1)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        sub_a = a.mask_bitmap[iy0 - ay0 : iy1 - ay0, ix0 - ax0 : ix1 - ax0]
        sub_b = b.mask_bitmap[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0]
        inter = int(np.count_nonzero(sub_a & sub_b))
        if inter <= 0:
            return 0.0
        area_a = int(np.count_nonzero(a.mask_bitmap))
        area_b = int(np.count_nonzero(b.mask_bitmap))
        union = area_a + area_b - inter
        return float(inter) / float(union) if union > 0 else 0.0

    biou = bbox_iou(a.bbox, b.bbox)
    if biou is None or biou <= 0.0:
        return 0.0
    if (
        a.mask_bitmap is None
        and b.mask_bitmap is None
        and (
            len(a.polygon) < 3
            or len(b.polygon) < 3
            or (a.shape_type == "rectangle" and b.shape_type == "rectangle")
        )
    ):
        return float(biou)

    # Sample the union bounding box on a compact grid for mixed raster/polygon or polygon IoU.
    ux1 = min(a.bbox[0], b.bbox[0])
    uy1 = min(a.bbox[1], b.bbox[1])
    ux2 = max(a.bbox[2], b.bbox[2])
    uy2 = max(a.bbox[3], b.bbox[3])
    if ux2 <= ux1 + 1e-6 or uy2 <= uy1 + 1e-6:
        return float(biou)
    gx = np.linspace(ux1, ux2, grid_samples, dtype=np.float64)
    gy = np.linspace(uy1, uy2, grid_samples, dtype=np.float64)
    xx, yy = np.meshgrid(gx, gy)
    in_a = _points_in_mask_grid(xx, yy, a)
    in_b = _points_in_mask_grid(xx, yy, b)
    union = int(np.count_nonzero(in_a | in_b))
    if union <= 0:
        return 0.0
    inter = int(np.count_nonzero(in_a & in_b))
    return float(inter) / float(union)


def _extract_recovery_note(shape: Mapping[str, Any]) -> Tuple[bool, str]:
    notes: List[str] = []
    desc = shape.get("description")
    if isinstance(desc, str) and desc.strip():
        notes.append(desc.strip())
    for key in ("other_data", "otherData", "flags"):
        container = shape.get(key)
        if isinstance(container, Mapping):
            note = container.get("note")
            if isinstance(note, str) and note.strip():
                notes.append(note.strip())
    joined = "; ".join(notes)
    low = joined.lower()
    has_recovery = any(tok in low for tok in _CUTIE_RECOVERY_NOTE_TOKENS)
    return has_recovery, joined


def _extract_annotation_source(shape: Mapping[str, Any]) -> str:
    raw = shape.get("annotation_source")
    if raw is not None:
        return normalize_text(raw).lower()
    for key in ("other_data", "otherData"):
        container = shape.get(key)
        if (
            isinstance(container, Mapping)
            and container.get("annotation_source") is not None
        ):
            return normalize_text(container.get("annotation_source")).lower()
    return ""


def _parse_int_group_id(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _shape_to_mask_geometry(shape: Mapping[str, Any]) -> Optional[MaskInstanceGeometry]:
    if not is_whole_instance_shape(shape, allow_point=False):
        return None
    mask_id = shape_instance_label(shape) or shape_track_id(
        shape, fallback_to_label=True
    )
    if not mask_id:
        return None
    stype = normalize_text(shape.get("shape_type")).lower() or "polygon"
    has_rec, rec_note = _extract_recovery_note(shape)
    gid = _parse_int_group_id(shape.get("group_id"))
    tid = shape_track_id(shape, fallback_to_label=False) or None
    ann_src = _extract_annotation_source(shape)

    # Decode exact raster bitmap for LabelMe shape_type == "mask" payloads.
    if stype == "mask" and shape.get("mask") is not None:
        raw_bitmap = _decode_labelme_shape_mask(shape.get("mask"))
        if raw_bitmap is not None:
            x0, y0 = 0, 0
            pts = shape.get("points")
            if isinstance(pts, list) and pts:
                px, py = point_xy(pts[0])
                if px is not None and py is not None:
                    x0 = int(round(px))
                    y0 = int(round(py))
            bm_geom = _bitmap_to_mask_geometry(
                raw_bitmap,
                origin=(x0, y0),
                mask_id=str(mask_id),
                group_id=gid,
                track_id=tid,
                has_recovery_note=has_rec,
                recovery_note=rec_note,
                annotation_source=ann_src,
            )
            if bm_geom is not None:
                return bm_geom

    geom = compute_shape_geometry(shape)
    if geom.centroid is None or geom.bbox is None:
        return None
    poly = tuple((float(x), float(y)) for x, y in shape_points(shape))
    circle_r: Optional[float] = None
    if stype == "circle":
        circle_r = max(1.0, 0.5 * max(geom.width, geom.height))
    return MaskInstanceGeometry(
        mask_id=str(mask_id),
        group_id=gid,
        track_id=tid,
        polygon=poly,
        bbox=geom.bbox,
        centroid=geom.centroid,
        area=float(max(geom.area, 0.0)),
        shape_type=stype,
        circle_radius=circle_r,
        has_recovery_note=has_rec,
        recovery_note=rec_note,
        annotation_source=ann_src,
    )


def _usable_pose_keypoints(
    pose: _PoseRecord,
    *,
    exclude_occluded: bool,
) -> List[Tuple[str, float, float, float]]:
    """Return ``[(kp_name, x, y, weight), ...]`` for spatial mask matching."""
    visible_pts: List[Tuple[str, float, float, float]] = []
    all_pts: List[Tuple[str, float, float, float]] = []
    for kp_name, pt in pose.keypoints.items():
        if not pt.is_valid:
            continue
        vis = int(pt.visibility)
        if vis <= int(KeypointVisibility.MISSING):
            continue
        raw_score = (
            float(pt.score)
            if pt.score is not None and math.isfinite(float(pt.score))
            else 1.0
        )
        weight = max(0.25, min(1.0, raw_score))
        entry = (str(kp_name), float(pt.x), float(pt.y), weight)
        all_pts.append(entry)
        if not exclude_occluded or vis != int(KeypointVisibility.OCCLUDED):
            visible_pts.append(entry)
    return visible_pts if visible_pts else all_pts


def _extract_labelme_pose_records(
    payload: Mapping[str, Any],
    *,
    pose_schema: Optional[PoseSchema],
) -> List[_PoseRecord]:
    shapes = payload.get("shapes")
    if not isinstance(shapes, list):
        return []

    payload_instance = normalize_text(payload.get("instance_label"))
    if not payload_instance and isinstance(payload.get("annolid_flags_meta"), Mapping):
        payload_instance = normalize_text(
            payload["annolid_flags_meta"].get("instance_label")
        )

    grouped: Dict[Tuple[str, Optional[int]], _PoseRecord] = {}
    order: List[Tuple[str, Optional[int]]] = []

    for shape_idx, shape in enumerate(shapes):
        if not isinstance(shape, Mapping) or is_zone_shape_payload(shape):
            continue
        if normalize_text(shape.get("shape_type")).lower() != "point":
            continue
        pts = shape.get("points")
        if not isinstance(pts, list) or not pts:
            continue
        px, py = point_xy(pts[0])
        if px is None or py is None:
            continue

        inst_name, kp_name, gid = resolve_point_shape_identity(
            shape,
            payload_instance=payload_instance,
            pose_schema=pose_schema,
        )
        if not kp_name:
            continue

        vis = visibility_from_labelme_shape(shape)
        vis_code = int(vis) if vis is not None else int(KeypointVisibility.VISIBLE)
        if vis_code <= int(KeypointVisibility.MISSING):
            continue

        score = safe_float(shape.get("score"))
        if score is None and isinstance(shape.get("other_data"), Mapping):
            score = safe_float(shape["other_data"].get("score"))
        flags = shape.get("flags") if isinstance(shape.get("flags"), Mapping) else {}
        is_pred = bool(flags.get("predicted", False))

        key = (inst_name, gid)
        if key not in grouped:
            grouped[key] = _PoseRecord(
                pose_index=len(order),
                observed_pose_id=inst_name,
                observed_group_id=gid,
                keypoints={},
                shape_indices=[],
                shape_keypoint_names={},
                is_predicted=is_pred,
            )
            order.append(key)
        rec = grouped[key]
        rec.keypoints[kp_name] = PosePoint(
            x=float(px),
            y=float(py),
            score=score,
            visibility=vis_code,
        )
        rec.shape_indices.append(int(shape_idx))
        rec.shape_keypoint_names[int(shape_idx)] = str(kp_name)
        if is_pred:
            rec.is_predicted = True

    records = [grouped[k] for k in order if grouped[k].keypoints]
    for idx, rec in enumerate(records):
        rec.pose_index = idx
        scores = [
            float(pt.score)
            for pt in rec.keypoints.values()
            if pt.score is not None and math.isfinite(float(pt.score))
        ]
        if scores:
            rec.score = sum(scores) / float(len(scores))
    return records


def _load_masks_from_tracking_csv(
    csv_path: Path,
    *,
    start_frame: Optional[int],
    end_frame: Optional[int],
) -> Tuple[
    Dict[int, List[MaskInstanceGeometry]],
    Dict[int, Tuple[float, float]],
    List[str],
]:
    masks_by_frame: Dict[int, List[MaskInstanceGeometry]] = defaultdict(list)
    image_sizes: Dict[int, Tuple[float, float]] = {}
    warnings: List[str] = []
    used_centroid_proxy = False
    malformed_seg_rows = 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        seg_col: Optional[str] = None
        if reader.fieldnames:
            lower_map = {
                str(col).strip().lower(): col for col in reader.fieldnames if col
            }
            for cand in ("segmentation", "rle", "mask"):
                if cand in lower_map:
                    seg_col = lower_map[cand]
                    break

        for row in reader:
            f_raw = safe_float(row.get("frame_number") or row.get("frame"))
            if f_raw is None:
                continue
            fnum = int(f_raw)
            if start_frame is not None and fnum < start_frame:
                continue
            if end_frame is not None and fnum > end_frame:
                continue

            raw_name = normalize_text(
                row.get("instance_name") or row.get("label") or row.get("track_id")
            )
            if not raw_name:
                continue
            # Skip hierarchical body-part rows (e.g. mouse_1:head)
            _parent, part = split_body_part_csv_instance_name(raw_name)
            if part:
                continue

            gid = _parse_int_group_id(row.get("group_id") or row.get("track_id"))
            tid = normalize_id(row.get("track_id") or row.get("tracking_id")) or None

            # Prefer exact COCO RLE / polygon segmentation column when present.
            if seg_col is not None and row.get(seg_col):
                raster_info, seg_poly, malformed = _parse_segmentation_cell(
                    row.get(seg_col)
                )
                if raster_info is not None:
                    crop, origin, (img_h, img_w) = raster_info
                    image_sizes[fnum] = (float(img_w), float(img_h))
                    mg = _bitmap_to_mask_geometry(
                        crop,
                        origin=origin,
                        mask_id=raw_name,
                        group_id=gid,
                        track_id=tid,
                        annotation_source="tracking_csv_rle",
                    )
                    if mg is not None:
                        masks_by_frame[fnum].append(mg)
                        continue
                elif seg_poly is not None:
                    xs = [p[0] for p in seg_poly]
                    ys = [p[1] for p in seg_poly]
                    n_p = len(seg_poly)
                    a2 = 0.0
                    cx_num = 0.0
                    cy_num = 0.0
                    for idx in range(n_p):
                        px0, py0 = seg_poly[idx]
                        px1, py1 = seg_poly[(idx + 1) % n_p]
                        cross = px0 * py1 - px1 * py0
                        a2 += cross
                        cx_num += (px0 + px1) * cross
                        cy_num += (py0 + py1) * cross
                    area = abs(a2) * 0.5
                    if abs(a2) > 1e-9:
                        cent = (cx_num / (3.0 * a2), cy_num / (3.0 * a2))
                    else:
                        cent = (sum(xs) / float(n_p), sum(ys) / float(n_p))
                    masks_by_frame[fnum].append(
                        MaskInstanceGeometry(
                            mask_id=raw_name,
                            group_id=gid,
                            track_id=tid,
                            polygon=seg_poly,
                            bbox=(min(xs), min(ys), max(xs), max(ys)),
                            centroid=cent,
                            area=float(area),
                            shape_type="polygon",
                            annotation_source="tracking_csv_polygon",
                        )
                    )
                    continue
                elif malformed:
                    malformed_seg_rows += 1

            x1 = safe_float(row.get("x1"))
            y1 = safe_float(row.get("y1"))
            x2 = safe_float(row.get("x2"))
            y2 = safe_float(row.get("y2"))
            cx = safe_float(row.get("cx_tracked") or row.get("cx"))
            cy = safe_float(row.get("cy_tracked") or row.get("cy"))
            area_val = safe_float(row.get("area"))

            if None not in (x1, y1, x2, y2):
                left, right = min(float(x1), float(x2)), max(float(x1), float(x2))
                top, bottom = min(float(y1), float(y2)), max(float(y1), float(y2))
                # Skip degenerate point-like keypoint rows exported by labelme2csv.
                if (right - left) < 1.0 and (bottom - top) < 1.0:
                    continue
                poly = ((left, top), (right, top), (right, bottom), (left, bottom))
                centroid = (
                    float(cx) if cx is not None else 0.5 * (left + right),
                    float(cy) if cy is not None else 0.5 * (top + bottom),
                )
                area = (
                    float(area_val)
                    if area_val is not None and area_val > 0.0
                    else (right - left) * (bottom - top)
                )
                masks_by_frame[fnum].append(
                    MaskInstanceGeometry(
                        mask_id=raw_name,
                        group_id=gid,
                        track_id=tid,
                        polygon=poly,
                        bbox=(left, top, right, bottom),
                        centroid=centroid,
                        area=area,
                        shape_type="rectangle",
                        annotation_source="tracking_csv",
                    )
                )
            elif cx is not None and cy is not None:
                used_centroid_proxy = True
                radius = (
                    max(10.0, math.sqrt(float(area_val) / math.pi))
                    if area_val is not None and area_val > 0.0
                    else 25.0
                )
                masks_by_frame[fnum].append(
                    MaskInstanceGeometry(
                        mask_id=raw_name,
                        group_id=gid,
                        track_id=tid,
                        polygon=(),
                        bbox=(cx - radius, cy - radius, cx + radius, cy + radius),
                        centroid=(float(cx), float(cy)),
                        area=float(math.pi * radius * radius),
                        shape_type="circle",
                        circle_radius=radius,
                        annotation_source="tracking_csv",
                    )
                )

    if malformed_seg_rows > 0:
        warnings.append(
            f"Mask source CSV had {malformed_seg_rows} malformed segmentation/RLE row(s); fell back to bbox/centroid geometry for those rows."
        )
    if used_centroid_proxy:
        warnings.append(
            "Mask source CSV lacked segmentation and x1/y1/x2/y2 bounds on some rows; fell back to circular centroid proxies."
        )
    return dict(masks_by_frame), image_sizes, warnings


def _load_masks_from_source(
    mask_source: Path,
    *,
    start_frame: Optional[int],
    end_frame: Optional[int],
) -> Tuple[
    Dict[int, List[MaskInstanceGeometry]],
    Dict[int, Tuple[float, float]],
    List[str],
]:
    """Load per-frame Cutie whole-animal masks from a LabelMe/AnnotationStore dir or CSV."""
    if not mask_source.exists():
        raise FileNotFoundError(f"Cutie mask source not found: {mask_source}")

    if mask_source.is_file() and mask_source.suffix.lower() == ".csv":
        masks, img_sizes, warns = _load_masks_from_tracking_csv(
            mask_source, start_frame=start_frame, end_frame=end_frame
        )
        return masks, img_sizes, warns

    if not mask_source.is_dir():
        raise ValueError(
            f"Unsupported Cutie mask source '{mask_source}'. "
            "Provide a LabelMe / AnnotationStore directory or a *_tracking.csv file."
        )

    records, _store_backed = load_annotation_frames(
        mask_source, start_frame=start_frame, end_frame=end_frame
    )
    masks_by_frame: Dict[int, List[MaskInstanceGeometry]] = {}
    image_sizes: Dict[int, Tuple[float, float]] = {}
    for rec in records:
        w = safe_float(rec.payload.get("imageWidth"))
        h = safe_float(rec.payload.get("imageHeight"))
        if w is not None and h is not None and w > 0 and h > 0:
            image_sizes[int(rec.frame_number)] = (float(w), float(h))
        shapes = rec.payload.get("shapes")
        if not isinstance(shapes, list):
            continue
        frame_masks: List[MaskInstanceGeometry] = []
        for shape in shapes:
            if not isinstance(shape, Mapping):
                continue
            mg = _shape_to_mask_geometry(shape)
            if mg is not None:
                frame_masks.append(mg)
        if frame_masks:
            masks_by_frame[int(rec.frame_number)] = frame_masks
    return masks_by_frame, image_sizes, []


def _resolve_canonical_mask_group_ids(
    masks_by_frame: Mapping[int, Sequence[MaskInstanceGeometry]],
) -> Tuple[Tuple[str, ...], Dict[str, Optional[int]], Dict[str, int]]:
    """Return ``(canonical_mask_ids, explicit_mask_group_ids, fallback_group_ids)``."""
    id_counts: Counter[str] = Counter()
    explicit_gid_votes: Dict[str, Counter[int]] = defaultdict(Counter)
    for frame_masks in masks_by_frame.values():
        for mask in frame_masks:
            id_counts[mask.mask_id] += 1
            if mask.group_id is not None:
                explicit_gid_votes[mask.mask_id][int(mask.group_id)] += 1

    canonical_ids = tuple(sorted(id_counts.keys()))
    explicit_gids: Dict[str, Optional[int]] = {}
    used_gids: set[int] = set()
    for mid in canonical_ids:
        votes = explicit_gid_votes.get(mid)
        if votes:
            chosen = votes.most_common(1)[0][0]
            explicit_gids[mid] = int(chosen)
            used_gids.add(int(chosen))
        else:
            explicit_gids[mid] = None

    fallback_gids: Dict[str, int] = {}
    next_gid = 1
    for mid in canonical_ids:
        if explicit_gids[mid] is not None:
            fallback_gids[mid] = int(explicit_gids[mid])  # type: ignore[arg-type]
            continue
        m = _TRAILING_INT_RE.search(mid)
        if m is not None:
            cand = int(m.group(1))
            if cand >= 0 and cand not in used_gids:
                fallback_gids[mid] = cand
                used_gids.add(cand)
                continue
        while next_gid in used_gids:
            next_gid += 1
        fallback_gids[mid] = next_gid
        used_gids.add(next_gid)
        next_gid += 1

    return canonical_ids, explicit_gids, fallback_gids


def _evaluate_cutie_mask_health(
    masks_by_frame: Mapping[int, Sequence[MaskInstanceGeometry]],
    cfg: CutiePoseIDConfig,
) -> Dict[int, Dict[str, Any]]:
    """Inspect Cutie masks across frames for recovery notes, duplicates, overlaps, area jumps, and swaps."""
    health: Dict[int, Dict[str, Any]] = {}
    if not cfg.check_cutie_mask_health:
        return health

    areas_by_id: Dict[str, List[float]] = defaultdict(list)
    for frame_masks in masks_by_frame.values():
        for mask in frame_masks:
            if mask.area > 0.0:
                areas_by_id[mask.mask_id].append(mask.area)
    median_area: Dict[str, float] = {
        mid: float(median(vals)) for mid, vals in areas_by_id.items() if len(vals) >= 3
    }

    prev_centroids: Optional[Dict[str, Tuple[float, float]]] = None
    prev_frame: Optional[int] = None
    # Per-mask last observed kinematics: mid -> (frame, cx, cy, vx, vy, has_vel, diag)
    last_seen: Dict[str, Tuple[int, float, float, float, float, bool, float]] = {}
    # Per-pair last clean-separated anchor:
    # (la, lb) -> (frame, ca, va, has_va, cb, vb, has_vb, avg_diag)
    clean_pair_anchor: Dict[
        Tuple[str, str],
        Tuple[
            int,
            Tuple[float, float],
            Tuple[float, float],
            bool,
            Tuple[float, float],
            Tuple[float, float],
            bool,
            float,
        ],
    ] = {}
    max_occ_gap = max(1, int(getattr(cfg, "swap_occlusion_max_gap_frames", 12)))

    for fnum in sorted(masks_by_frame.keys()):
        frame_masks = list(masks_by_frame[fnum])
        frame_issues: List[str] = []
        overlapping_pairs: List[Tuple[str, str, float]] = []
        suspect_masks: set[str] = set()

        # 1. Duplicate mask IDs on one frame
        counts = Counter(m.mask_id for m in frame_masks)
        dups = sorted(mid for mid, cnt in counts.items() if cnt > 1)
        if dups:
            frame_issues.append("duplicate_cutie_mask")
            suspect_masks.update(dups)

        # 2. Cutie recovery/fallback notes
        for m in frame_masks:
            if m.has_recovery_note:
                frame_issues.append("cutie_mask_recovery")
                suspect_masks.add(m.mask_id)
                break

        # 3. Sudden mask area jump vs dataset median
        for m in frame_masks:
            ref_a = median_area.get(m.mask_id)
            if ref_a is not None and ref_a > 1e-6 and m.area > 0.0:
                ratio = max(m.area / ref_a, ref_a / m.area)
                if ratio >= float(cfg.max_mask_area_ratio):
                    frame_issues.append("cutie_mask_area_jump")
                    suspect_masks.add(m.mask_id)
                    break

        # 4. Pairwise mask overlap
        overlap_pair_set: set[Tuple[str, str]] = set()
        for i in range(len(frame_masks)):
            for j in range(i + 1, len(frame_masks)):
                ma, mb = frame_masks[i], frame_masks[j]
                if ma.mask_id == mb.mask_id:
                    continue
                ov = _mask_pair_overlap_iou(ma, mb)
                if ov >= float(cfg.mask_overlap_iou_threshold):
                    overlapping_pairs.append((ma.mask_id, mb.mask_id, ov))
                    a_id, b_id = (
                        (ma.mask_id, mb.mask_id)
                        if ma.mask_id < mb.mask_id
                        else (mb.mask_id, ma.mask_id)
                    )
                    overlap_pair_set.add((a_id, b_id))

        # 5. Sudden centroid swap ambiguity (instantaneous AND post-dropout/post-overlap)
        cur_centroids: Dict[str, Tuple[float, float]] = {}
        cur_diags: Dict[str, float] = {}
        if not dups:
            for m in frame_masks:
                cur_centroids[m.mask_id] = m.centroid
                cur_diags[m.mask_id] = float(m.diagonal)

        flagged_swap_pairs: set[Tuple[str, str]] = set()
        if (
            prev_centroids is not None
            and prev_frame is not None
            and (fnum - prev_frame) <= 3
            and len(cur_centroids) >= 2
            and set(cur_centroids.keys()) == set(prev_centroids.keys())
        ):
            labels = sorted(cur_centroids.keys())
            n = len(labels)
            cost = [
                [
                    math.hypot(
                        prev_centroids[la][0] - cur_centroids[lb][0],
                        prev_centroids[la][1] - cur_centroids[lb][1],
                    )
                    for lb in labels
                ]
                for la in labels
            ]
            baseline = sum(cost[i][i] for i in range(n))
            pairs = solve_linear_assignment(cost)
            alt = sum(cost[r][c] for r, c in pairs)
            swapped = [(labels[r], labels[c]) for r, c in pairs if r != c]
            avg_diag = sum(m.diagonal for m in frame_masks) / float(
                max(1, len(frame_masks))
            )
            abs_thresh = max(12.0, 0.35 * avg_diag)
            if (
                swapped
                and baseline > 1e-6
                and (baseline - alt) >= abs_thresh
                and ((baseline - alt) / baseline) >= 0.35
            ):
                frame_issues.append("cutie_mask_swap_suspect")
                for la, lb in swapped:
                    suspect_masks.add(la)
                    suspect_masks.add(lb)
                    pair_key = (la, lb) if la < lb else (lb, la)
                    flagged_swap_pairs.add(pair_key)

        # 5b. Dropout-resilient & velocity-extrapolated post-overlap swap check.
        # Prevents a 1..12-frame mask dropout or multi-frame overlap crossing from
        # silently resetting `prev_centroids` and masking an identity exchange.
        if not dups and len(cur_centroids) >= 2:
            sorted_ids = sorted(cur_centroids.keys())
            for i in range(len(sorted_ids)):
                for j in range(i + 1, len(sorted_ids)):
                    la, lb = sorted_ids[i], sorted_ids[j]
                    pair_key = (la, lb)
                    ca, cb = cur_centroids[la], cur_centroids[lb]
                    pair_diag = 0.5 * (cur_diags[la] + cur_diags[lb])
                    cur_sep = math.hypot(ca[0] - cb[0], ca[1] - cb[1])
                    is_clean_sep = pair_key not in overlap_pair_set and cur_sep >= max(
                        14.0, 0.45 * pair_diag
                    )
                    if not is_clean_sep:
                        continue

                    anchor = clean_pair_anchor.get(pair_key)
                    if anchor is not None and pair_key not in flagged_swap_pairs:
                        prev_f, pa, va, has_va, pb, vb, has_vb, prev_diag = anchor
                        dt_gap = fnum - prev_f
                        if 1 < dt_gap <= max_occ_gap:
                            ref_diag = 0.5 * (pair_diag + prev_diag)
                            # Determine whether one mask remained visible during a dropout
                            # vs. both masks went through a multi-frame overlap/crossing.
                            seen_a = last_seen.get(la)
                            seen_b = last_seen.get(lb)
                            a_recent = (
                                seen_a is not None
                                and seen_a[0] > prev_f
                                and (fnum - seen_a[0]) <= 3
                            )
                            b_recent = (
                                seen_b is not None
                                and seen_b[0] > prev_f
                                and (fnum - seen_b[0]) <= 3
                            )
                            if a_recent and not b_recent:
                                # Mask lb dropped out while la stayed visible:
                                # la's true recent position is seen_a; lb reappeared from pb.
                                pred_a = (seen_a[1], seen_a[2])
                                damp = 0.5 * min(dt_gap, 2)
                                pred_b = (
                                    pb[0] + (vb[0] * damp if has_vb else 0.0),
                                    pb[1] + (vb[1] * damp if has_vb else 0.0),
                                )
                                can_check = True
                            elif b_recent and not a_recent:
                                damp = 0.5 * min(dt_gap, 2)
                                pred_a = (
                                    pa[0] + (va[0] * damp if has_va else 0.0),
                                    pa[1] + (va[1] * damp if has_va else 0.0),
                                )
                                pred_b = (seen_b[1], seen_b[2])
                                can_check = True
                            elif has_va and has_vb:
                                # Both overlapped or both dropped out: extrapolate along
                                # pre-overlap clean velocities (distinguishes clean pass-
                                # through crossings from bounce-back identity swaps!).
                                pred_a = (
                                    pa[0] + va[0] * dt_gap,
                                    pa[1] + va[1] * dt_gap,
                                )
                                pred_b = (
                                    pb[0] + vb[0] * dt_gap,
                                    pb[1] + vb[1] * dt_gap,
                                )
                                pred_sep = math.hypot(
                                    pred_a[0] - pred_b[0], pred_a[1] - pred_b[1]
                                )
                                can_check = pred_sep >= max(14.0, 0.45 * ref_diag)
                            else:
                                can_check = False

                            if can_check:
                                d_aa = math.hypot(pred_a[0] - ca[0], pred_a[1] - ca[1])
                                d_bb = math.hypot(pred_b[0] - cb[0], pred_b[1] - cb[1])
                                d_ab = math.hypot(pred_a[0] - cb[0], pred_a[1] - cb[1])
                                d_ba = math.hypot(pred_b[0] - ca[0], pred_b[1] - ca[1])
                                baseline = d_aa + d_bb
                                alt = d_ab + d_ba
                                abs_thresh = max(16.0, 0.45 * ref_diag)
                                max_alt_tight = max(30.0, 0.90 * ref_diag)
                                if (
                                    baseline > 1e-6
                                    and (baseline - alt) >= abs_thresh
                                    and ((baseline - alt) / baseline) >= 0.45
                                    and d_ab < d_aa
                                    and d_ba < d_bb
                                    and alt <= max_alt_tight
                                ):
                                    if "cutie_mask_swap_suspect" not in frame_issues:
                                        frame_issues.append("cutie_mask_swap_suspect")
                                    suspect_masks.add(la)
                                    suspect_masks.add(lb)
                                    flagged_swap_pairs.add(pair_key)

        # Update per-mask kinematic history (skip velocity update on frames flagged as swap)
        if cur_centroids:
            for mid, (cx, cy) in cur_centroids.items():
                diag = cur_diags[mid]
                prev_rec = last_seen.get(mid)
                vx, vy, has_vel = 0.0, 0.0, False
                if (
                    prev_rec is not None
                    and mid not in suspect_masks
                    and 1 <= (fnum - prev_rec[0]) <= 3
                ):
                    dt = float(fnum - prev_rec[0])
                    nvx = (cx - prev_rec[1]) / dt
                    nvy = (cy - prev_rec[2]) / dt
                    spd = math.hypot(nvx, nvy)
                    max_spd = max(8.0, 0.50 * diag)
                    if spd > max_spd and spd > 1e-6:
                        scale = max_spd / spd
                        nvx *= scale
                        nvy *= scale
                    if prev_rec[5]:
                        vx = 0.6 * nvx + 0.4 * prev_rec[3]
                        vy = 0.6 * nvy + 0.4 * prev_rec[4]
                    else:
                        vx, vy = nvx, nvy
                    has_vel = True
                last_seen[mid] = (fnum, cx, cy, vx, vy, has_vel, diag)

            # Refresh clean-separated pairwise anchors
            if len(cur_centroids) >= 2:
                sorted_ids = sorted(cur_centroids.keys())
                for i in range(len(sorted_ids)):
                    for j in range(i + 1, len(sorted_ids)):
                        la, lb = sorted_ids[i], sorted_ids[j]
                        pair_key = (la, lb)
                        if pair_key in overlap_pair_set:
                            continue
                        ca, cb = cur_centroids[la], cur_centroids[lb]
                        pair_diag = 0.5 * (cur_diags[la] + cur_diags[lb])
                        if math.hypot(ca[0] - cb[0], ca[1] - cb[1]) >= max(
                            14.0, 0.45 * pair_diag
                        ):
                            sa = last_seen[la]
                            sb = last_seen[lb]
                            clean_pair_anchor[pair_key] = (
                                fnum,
                                ca,
                                (sa[3], sa[4]),
                                sa[5],
                                cb,
                                (sb[3], sb[4]),
                                sb[5],
                                pair_diag,
                            )

            prev_centroids = cur_centroids
            prev_frame = fnum

        if frame_issues or overlapping_pairs:
            health[fnum] = {
                "issues": sorted(set(frame_issues)),
                "overlapping_pairs": overlapping_pairs,
                "suspect_masks": sorted(suspect_masks),
            }

    return health
