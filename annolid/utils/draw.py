"""
Modified from here:
https://github.com/ZQPei/deep_sort_pytorch/blob/master/utils/draw.py

"""

import logging
import math
import re
import zlib
import numpy as np
import cv2
from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple
from annolid.utils.config import get_config
from annolid.utils.palette import (
    get_instance_color_bgr as get_instance_color_bgr,
    get_instance_palette_bgr,
)

logger = logging.getLogger(__name__)

# High-contrast BGR palette for OpenCV skeleton rendering across multiple instances.
# First 8 entries match Annolid's historical palette; extended to 28 perceptually
# distinct colors via CIEDE2000 (use get_instance_color_bgr for arbitrary indices).
SKELETON_INSTANCE_COLORS_BGR: Tuple[Tuple[int, int, int], ...] = (
    get_instance_palette_bgr(28)
)


def _parse_rule_names(raw_value) -> list[str]:
    """Parse NAME/EVENTS/ZONES config entries from either YAML lists or whitespace strings."""
    if raw_value is None:
        return []
    if isinstance(raw_value, str):
        return [token for token in re.split(r"[,\s]+", raw_value) if token]
    if isinstance(raw_value, (list, tuple, set)):
        parsed: list[str] = []
        for item in raw_value:
            parsed.extend(_parse_rule_names(item))
        return parsed
    text = str(raw_value).strip()
    return [text] if text else []


def get_keypoint_connection_rules(keypoint_cfg_file=None):
    """Keypoint connection rules defined in the config file.

    Args:
        keypoint_cfg_file (str, optional): a yaml config file. Defaults to None.

    Returns:
        [(tuples),]: [(body_part_1,body_part2,(225,255,0))]
    """
    if keypoint_cfg_file is None:
        keypoint_cfg_file = Path(__file__).parent.parent / "configs" / "keypoints.yaml"
    else:
        keypoint_cfg_file = Path(keypoint_cfg_file)

    keypoints_connection_rules = []
    head_rules = {}
    body_rules = {}
    name_rules = []
    event_rules = []
    zone_rules = []

    if keypoint_cfg_file.exists():
        try:
            loaded_rules = get_config(str(keypoint_cfg_file))
            if isinstance(loaded_rules, dict):
                head_rules = dict(loaded_rules.get("HEAD", {}))
                body_rules = dict(loaded_rules.get("BODY", {}))
                name_rules = _parse_rule_names(loaded_rules.get("NAME", []))
                event_rules = _parse_rule_names(loaded_rules.get("EVENTS", []))
                zone_rules = _parse_rule_names(loaded_rules.get("ZONES", []))
        except Exception as exc:
            logger.debug(
                "Failed to load keypoint config from %s: %s",
                keypoint_cfg_file,
                exc,
            )
    # Fallback to empty collections when the file is missing or invalid.
    head_rules = head_rules or {}
    body_rules = body_rules or {}
    name_rules = name_rules or []
    event_rules = event_rules or []
    zone_rules = zone_rules or []

    # color is a placeholder for future customization
    for k, v in head_rules.items():
        v, r, g, b = v.split(",")
        color = (int(r), int(g), int(b))
        keypoints_connection_rules.append((k, v, color))
    for k, v in body_rules.items():
        v, r, g, b = v.split(",")
        color = (int(r), int(g), int(b))
        keypoints_connection_rules.append((k, v, color))
    return (keypoints_connection_rules, name_rules, event_rules, zone_rules)


def _keypoint_color():
    keypoint_connection_rules, _, _, _ = get_keypoint_connection_rules()
    keypoint_colors = {}
    for kcr in keypoint_connection_rules:
        keypoint_colors[kcr[0]] = kcr[-1]
    return keypoint_colors


KEYPOINT_COLORS = _keypoint_color()


def compute_color_for_labels(label):
    """
    Simple function that adds fixed color depending on the class
    """
    palette = (2**11 - 1, 2**15 - 1, 2**20 - 1)
    color = [int((p * (label**2 - label + 1)) % 255) for p in palette]
    return tuple(color)


def _stable_label_bucket(label_text: str, modulo: int = 100) -> int:
    """Map an arbitrary string label deterministically to `[0, modulo)`."""
    return int(zlib.crc32(str(label_text).encode("utf-8")) % max(1, int(modulo)))


def get_label_color(label_id):
    if label_id in KEYPOINT_COLORS:
        return label_id, KEYPOINT_COLORS[label_id]
    try:
        _id = int(label_id) if label_id is not None else 0
        color = compute_color_for_labels(_id)
        label = "{}{:d}".format("", _id)
    except (TypeError, ValueError):
        label_text = str(label_id)
        _label_id = label_text.split(":")[0] if ":" in label_text else label_text
        color = compute_color_for_labels(_stable_label_bucket(_label_id, 100))
        label = label_text
    return label, color


def blend_mask_overlay(
    img: np.ndarray,
    mask: np.ndarray,
    color: Sequence[int],
    *,
    alpha: float = 0.4,
    draw_contour: bool = False,
    contour_thickness: int = 1,
    in_place: bool = True,
) -> np.ndarray:
    """Alpha-blend a single binary mask onto `img` restricted to its non-zero ROI."""
    out = img if in_place else img.copy()
    if mask is None or out.ndim < 2 or out.size == 0:
        return out

    mask_arr = np.asarray(mask)
    if mask_arr.ndim == 3:
        mask_arr = mask_arr[..., 0]
    if mask_arr.ndim != 2 or mask_arr.size == 0:
        return out

    h, w = out.shape[:2]
    mask_u8 = np.ascontiguousarray(mask_arr > 0, dtype=np.uint8)
    if mask_u8.shape != (h, w):
        mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)

    x, y, bw, bh = cv2.boundingRect(mask_u8)
    if bw <= 0 or bh <= 0:
        return out

    roi_u8 = mask_u8[y : y + bh, x : x + bw]
    roi_bool = roi_u8.astype(bool, copy=False)
    roi_out = out[y : y + bh, x : x + bw]
    alpha_f = float(np.clip(alpha, 0.0, 1.0))

    if alpha_f > 0.0:
        if out.ndim == 2:
            c_val = float(color[0]) if isinstance(color, Sequence) else float(color)
            blended = (
                roi_out[roi_bool].astype(np.float32) * (1.0 - alpha_f) + c_val * alpha_f
            )
            if np.issubdtype(out.dtype, np.integer):
                info = np.iinfo(out.dtype)
                roi_out[roi_bool] = np.clip(
                    np.rint(blended), info.min, info.max
                ).astype(out.dtype)
            else:
                roi_out[roi_bool] = blended.astype(out.dtype)
        else:
            channels = min(3, out.shape[2])
            c_vec = np.asarray(color[:channels], dtype=np.float32)
            blended = (
                roi_out[roi_bool, :channels].astype(np.float32) * (1.0 - alpha_f)
                + c_vec * alpha_f
            )
            if np.issubdtype(out.dtype, np.integer):
                info = np.iinfo(out.dtype)
                roi_out[roi_bool, :channels] = np.clip(
                    np.rint(blended), info.min, info.max
                ).astype(out.dtype)
            else:
                roi_out[roi_bool, :channels] = blended.astype(out.dtype)

    if draw_contour:
        contours, _ = cv2.findContours(
            roi_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            contour_color = (
                int(color[0])
                if out.ndim == 2
                else tuple(int(v) for v in color[: min(3, out.shape[2])])
            )
            cv2.drawContours(
                roi_out,
                contours,
                -1,
                contour_color,
                max(1, int(contour_thickness)),
            )

    return out


def draw_binary_masks(
    img,
    masks,
    identities=None,
    *,
    alpha: float = 0.4,
    draw_contour: bool = False,
    contour_thickness: int = 1,
    colors: Optional[Sequence[Sequence[int]]] = None,
    in_place: bool = True,
):
    """Render binary masks onto `img` using ROI-cropped true alpha blending."""
    out = img if in_place else img.copy()
    if masks is None:
        return out
    for i, _mask in enumerate(masks):
        if colors is not None and i < len(colors):
            color = colors[i]
        else:
            ident = (
                identities[i] if (identities is not None and i < len(identities)) else i
            )
            _, color = get_label_color(ident)
        blend_mask_overlay(
            out,
            _mask,
            color,
            alpha=alpha,
            draw_contour=draw_contour,
            contour_thickness=contour_thickness,
            in_place=True,
        )
    return out


def draw_boxes(
    img, bbox, identities=None, offset=(0, 0), draw_track=False, points=None
):
    for i, box in enumerate(bbox):
        x1, y1, x2, y2 = [int(coord) for coord in box]
        x1 += offset[0]
        x2 += offset[0]
        y1 += offset[1]
        y2 += offset[1]

        _id = identities[i] if (identities is not None and i < len(identities)) else i

        label, color = get_label_color(_id)

        t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_PLAIN, 2, 2)[0]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        cv2.rectangle(
            img, (x1, y1), (x1 + t_size[0] + 3, y1 + t_size[1] + 4), color, -1
        )
        cv2.putText(
            img,
            label,
            (x1, y1 + t_size[1] + 4),
            cv2.FONT_HERSHEY_PLAIN,
            2,
            [255, 255, 255],
            2,
        )

        if draw_track and points is not None:
            track_key = _stable_label_bucket(_id, 100) if isinstance(_id, str) else _id
            center = (int((x2 + x1) / 2), int((y2 + y1) / 2))
            points[track_key].append(center)
            track = points[track_key]
            thickness = 2
            if track is not None:
                for j in range(1, len(track)):
                    if track[j - 1] is None or track[j] is None:
                        continue
                    cv2.line(img, track[j - 1], track[j], color, thickness)

    return img


def _normalize_draw_color(color, ndim: int, channels: int, *, default_gray: int = 255):
    """Normalize a BGR/RGBA/scalar color to match the target image's channel count."""
    if ndim == 2:
        if isinstance(color, (tuple, list, np.ndarray)):
            vals = [int(c) for c in color[:3]]
            return int(max(vals)) if max(vals) > 0 else int(default_gray)
        return int(color)
    if isinstance(color, (int, float, np.integer, np.floating)):
        v = int(color)
        return (v, v, v, 255) if channels == 4 else (v, v, v)
    seq = tuple(int(c) for c in color)
    if channels == 4:
        if len(seq) >= 4:
            return seq[:4]
        if len(seq) == 3:
            return (seq[0], seq[1], seq[2], 255)
        if len(seq) == 1:
            return (seq[0], seq[0], seq[0], 255)
        return (0, 100, 0, 255)
    if len(seq) >= 3:
        return seq[:3]
    if len(seq) == 1:
        return (seq[0], seq[0], seq[0])
    return (0, 100, 0)


def draw_flow(
    img,
    flow,
    step=16,
    quiver=(0, 100, 0),
    *,
    in_place: bool = False,
    draw_arrowheads: bool = False,
    dot_color=None,
    line_thickness: int = 3,
):
    """
    Draw optical-flow quiver vectors onto `img` (or a copy when `in_place=False`).

    Modified from:
    https://gist.github.com/RodolfoFerro/11d39fad57e21b5e85fe4d4a906cf098
    """
    step_i = max(1, int(step))
    h, w = img.shape[:2]
    needs_writeback = bool(in_place) and (not img.flags["C_CONTIGUOUS"])
    vis = np.ascontiguousarray(img) if (not in_place or needs_writeback) else img
    if not in_place and vis is img:
        vis = img.copy()
    if h <= 0 or w <= 0 or flow is None:
        return img if in_place else vis

    flow_arr = np.asarray(flow)
    if flow_arr.ndim != 3 or flow_arr.shape[2] < 2:
        return img if in_place else vis
    h_lim = min(h, int(flow_arr.shape[0]))
    w_lim = min(w, int(flow_arr.shape[1]))
    if h_lim <= 0 or w_lim <= 0:
        return img if in_place else vis

    start = step_i / 2.0
    ys = np.arange(start, h_lim, step_i, dtype=np.float64).astype(np.int32)
    xs = np.arange(start, w_lim, step_i, dtype=np.float64).astype(np.int32)
    if ys.size == 0:
        ys = np.array([h_lim // 2], dtype=np.int32)
    if xs.size == 0:
        xs = np.array([w_lim // 2], dtype=np.int32)

    y_grid, x_grid = np.meshgrid(ys, xs, indexing="ij")
    y = y_grid.ravel()
    x = x_grid.ravel()
    fx = flow_arr[y, x, 0]
    fy = flow_arr[y, x, 1]

    # Filter out zero and non-finite flow vectors so cv2.polylines never overflows.
    keep = np.isfinite(fx) & np.isfinite(fy) & ((fx != 0) | (fy != 0))
    if not np.any(keep):
        return img if in_place else vis

    x = x[keep]
    y = y[keep]
    fx = fx[keep].astype(np.float64, copy=False)
    fy = fy[keep].astype(np.float64, copy=False)

    x2_exact = np.clip(x + fx, -1_000_000.0, 1_000_000.0)
    y2_exact = np.clip(y + fy, -1_000_000.0, 1_000_000.0)
    x2 = np.rint(x2_exact).astype(np.int32)
    y2 = np.rint(y2_exact).astype(np.int32)
    lines = np.empty((x.size, 2, 2), dtype=np.int32)
    lines[:, 0, 0] = x
    lines[:, 0, 1] = y
    lines[:, 1, 0] = x2
    lines[:, 1, 1] = y2

    channels = int(vis.shape[2]) if vis.ndim == 3 else 1
    quiver_norm = _normalize_draw_color(quiver, vis.ndim, channels, default_gray=255)
    thickness_i = max(1, int(line_thickness))
    cv2.polylines(vis, lines, False, quiver_norm, thickness_i)

    if draw_arrowheads:
        lengths = np.hypot(fx, fy)
        head_mask = lengths >= 3.0
        if np.any(head_mask):
            hx = x2_exact[head_mask]
            hy = y2_exact[head_mask]
            ux = fx[head_mask] / lengths[head_mask]
            uy = fy[head_mask] / lengths[head_mask]
            tip_len = np.minimum(
                lengths[head_mask] * 0.65,
                np.maximum(4.5, float(step_i) * 0.35),
            )
            # Rotate unit vector backwards by +/- 35 degrees so wings extend cleanly
            # beyond the shaft thickness for crisp vector arrowheads.
            cos_a = 0.8191520442889918
            sin_a = 0.573576436351046
            lx = np.clip(
                np.rint(hx - tip_len * (ux * cos_a - uy * sin_a)),
                -1_000_000.0,
                1_000_000.0,
            ).astype(np.int32)
            ly = np.clip(
                np.rint(hy - tip_len * (ux * sin_a + uy * cos_a)),
                -1_000_000.0,
                1_000_000.0,
            ).astype(np.int32)
            rx = np.clip(
                np.rint(hx - tip_len * (ux * cos_a + uy * sin_a)),
                -1_000_000.0,
                1_000_000.0,
            ).astype(np.int32)
            ry = np.clip(
                np.rint(hy - tip_len * (-ux * sin_a + uy * cos_a)),
                -1_000_000.0,
                1_000_000.0,
            ).astype(np.int32)
            hx_i = x2[head_mask]
            hy_i = y2[head_mask]
            head_polys = np.empty((hx_i.size, 3, 2), dtype=np.int32)
            head_polys[:, 0, 0] = lx
            head_polys[:, 0, 1] = ly
            head_polys[:, 1, 0] = hx_i
            head_polys[:, 1, 1] = hy_i
            head_polys[:, 2, 0] = rx
            head_polys[:, 2, 1] = ry
            cv2.polylines(vis, head_polys, False, quiver_norm, max(1, thickness_i - 1))

    # Stamp the exact 5-pixel footprint of cv2.circle(vis, (x1, y1), 1, color, -1)
    # in vectorized NumPy instead of thousands of per-point Python OpenCV calls.
    if dot_color is None:
        if vis.ndim == 3 and channels == 4:
            dot_norm = (0, 255, 0, 255)
        elif vis.ndim == 3:
            dot_norm = (0, 255, 0)
        else:
            dot_norm = 255
    else:
        dot_norm = _normalize_draw_color(
            dot_color, vis.ndim, channels, default_gray=255
        )
    vis[y, x] = dot_norm
    valid_l = x > 0
    if np.any(valid_l):
        vis[y[valid_l], x[valid_l] - 1] = dot_norm
    valid_r = (x + 1) < w
    if np.any(valid_r):
        vis[y[valid_r], x[valid_r] + 1] = dot_norm
    valid_u = y > 0
    if np.any(valid_u):
        vis[y[valid_u] - 1, x[valid_u]] = dot_norm
    valid_d = (y + 1) < h
    if np.any(valid_d):
        vis[y[valid_d] + 1, x[valid_d]] = dot_norm

    if needs_writeback:
        img[...] = vis
        return img
    return vis


def _draw_dashed_line_cv2(
    frame: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_px: float = 8.0,
    gap_px: float = 5.0,
) -> None:
    """Draw an antialiased dashed line segment on an OpenCV image."""
    x1, y1 = float(pt1[0]), float(pt1[1])
    x2, y2 = float(pt2[0]), float(pt2[1])
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1e-3:
        return
    ux = (x2 - x1) / dist
    uy = (y2 - y1) / dist
    stride = max(2.0, float(dash_px) + float(gap_px))
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + float(dash_px))
        sx = int(round(x1 + ux * pos))
        sy = int(round(y1 + uy * pos))
        ex = int(round(x1 + ux * end))
        ey = int(round(y1 + uy * end))
        cv2.line(frame, (sx, sy), (ex, ey), color, thickness, lineType=cv2.LINE_AA)
        pos += stride


def draw_keypoint_connections(
    frame, keypoints, keypoint_connection_rules=None, max_dist=250
):
    """Draw antialiased skeleton lines between defined keypoints."""

    if keypoint_connection_rules is None:
        return frame

    for kp0, kp1, color in keypoint_connection_rules:
        if kp0 in keypoints and kp1 in keypoints:
            raw0 = keypoints[kp0]
            raw1 = keypoints[kp1]
            if len(raw0) < 2 or len(raw1) < 2:
                continue
            x0, y0 = float(raw0[0]), float(raw0[1])
            x1, y1 = float(raw1[0]), float(raw1[1])
            if not (
                math.isfinite(x0)
                and math.isfinite(y0)
                and math.isfinite(x1)
                and math.isfinite(y1)
            ):
                continue
            dist = math.hypot(x1 - x0, y1 - y0)
            if max_dist is None or dist < max_dist:
                p0 = (int(round(x0)), int(round(y0)))
                p1 = (int(round(x1)), int(round(y1)))
                cv2.line(frame, p0, p1, color, 3, lineType=cv2.LINE_AA)
            else:
                logger.debug(
                    "Skipping keypoint connection %s-%s: distance %.1f >= max_dist %s",
                    kp0,
                    kp1,
                    dist,
                    max_dist,
                )
    return frame


def draw_pose_skeleton(
    frame: np.ndarray,
    keypoints: Mapping[str, object],
    *,
    pose_schema: Optional[object] = None,
    edges: Optional[Sequence[Tuple[str, str]]] = None,
    color: Optional[Tuple[int, int, int]] = None,
    thickness: int = 2,
    point_radius: int = 4,
    draw_points: bool = True,
    draw_labels: bool = False,
    max_dist: Optional[float] = None,
) -> np.ndarray:
    """Draw a single- or multi-instance pose skeleton onto an OpenCV BGR image.

    Args:
        frame: HxWx3 uint8 OpenCV image (modified in-place and returned).
        keypoints: Either a single-instance mapping ``{kp_name: (x, y[, vis])}``
            or a multi-instance mapping ``{instance_name: {kp_name: (x, y[, vis])}}``.
        pose_schema: Optional ``PoseSchema`` providing ``edges`` (and base edge stripping).
        edges: Optional explicit ``[(kp_a, kp_b), ...]`` edge list (overrides ``pose_schema``).
        color: Optional fixed BGR tuple for single-instance rendering.
        thickness: Line thickness in pixels.
        point_radius: Keypoint circle radius in pixels.
        draw_points: Whether to draw keypoint circles on top of bones.
        draw_labels: Whether to draw keypoint names beside circles.
        max_dist: Optional maximum bone length in pixels; longer edges are skipped.
    """
    if not keypoints:
        return frame

    edge_pairs: list[Tuple[str, str]] = []
    if edges is not None:
        edge_pairs = [(str(a).strip(), str(b).strip()) for a, b in edges if a and b]
    elif pose_schema is not None:
        if hasattr(pose_schema, "base_edges"):
            edge_pairs = list(pose_schema.base_edges())
        else:
            edge_pairs = [
                (str(a).strip(), str(b).strip())
                for a, b in (getattr(pose_schema, "edges", None) or ())
                if a and b
            ]

    # Detect multi-instance vs single-instance mapping.
    first_val = next(iter(keypoints.values()))
    if isinstance(first_val, Mapping):
        instances: list[Tuple[str, Mapping[str, object]]] = [
            (str(inst_name), inst_kps)
            for inst_name, inst_kps in keypoints.items()
            if isinstance(inst_kps, Mapping)
        ]
    else:
        instances = [("instance_0", keypoints)]

    def _parse_kp(raw: object) -> Optional[Tuple[int, int, int]]:
        if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) < 2:
            return None
        x = float(raw[0])
        y = float(raw[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        vis = 2
        if len(raw) >= 3:
            try:
                vf = float(raw[2])
                if not math.isfinite(vf) or vf <= 0.0:
                    return None
                vis = 1 if int(round(vf)) == 1 else 2
            except (TypeError, ValueError):
                vis = 2
        return (int(round(x)), int(round(y)), vis)

    for inst_idx, (_inst_name, kp_map) in enumerate(instances):
        inst_color = (
            color
            if (color is not None and len(instances) == 1)
            else SKELETON_INSTANCE_COLORS_BGR[
                inst_idx % len(SKELETON_INSTANCE_COLORS_BGR)
            ]
        )
        parsed: dict[str, Tuple[int, int, int]] = {}
        for k, v in kp_map.items():
            pt = _parse_kp(v)
            if pt is not None:
                parsed[str(k).strip()] = pt

        # Draw bones with subtle dark shadow for readability on bright/dark backgrounds.
        for a, b in edge_pairs:
            pa = parsed.get(a)
            pb = parsed.get(b)
            if pa is None or pb is None:
                continue
            if (
                max_dist is not None
                and math.hypot(pb[0] - pa[0], pb[1] - pa[1]) >= max_dist
            ):
                continue
            occluded = (pa[2] == 1) or (pb[2] == 1)
            p0 = (pa[0], pa[1])
            p1 = (pb[0], pb[1])
            if occluded:
                _draw_dashed_line_cv2(
                    frame, p0, p1, (20, 20, 20), thickness=thickness + 2
                )
                _draw_dashed_line_cv2(frame, p0, p1, inst_color, thickness=thickness)
            else:
                cv2.line(
                    frame, p0, p1, (20, 20, 20), thickness + 2, lineType=cv2.LINE_AA
                )
                cv2.line(frame, p0, p1, inst_color, thickness, lineType=cv2.LINE_AA)

        if draw_points:
            for _kp_name, (px, py, vis) in parsed.items():
                if vis == 1:
                    cv2.circle(
                        frame,
                        (px, py),
                        point_radius + 1,
                        (20, 20, 20),
                        2,
                        lineType=cv2.LINE_AA,
                    )
                    cv2.circle(
                        frame,
                        (px, py),
                        point_radius,
                        inst_color,
                        2,
                        lineType=cv2.LINE_AA,
                    )
                else:
                    cv2.circle(
                        frame,
                        (px, py),
                        point_radius + 1,
                        (20, 20, 20),
                        -1,
                        lineType=cv2.LINE_AA,
                    )
                    cv2.circle(
                        frame,
                        (px, py),
                        point_radius,
                        inst_color,
                        -1,
                        lineType=cv2.LINE_AA,
                    )

        if draw_labels and parsed:
            mean_x = sum(pt[0] for pt in parsed.values()) / float(len(parsed))
            for kp_name, (px, py, _vis) in parsed.items():
                (tw, _th), _ = cv2.getTextSize(
                    kp_name, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
                )
                if px < mean_x - 5.0 and (px - point_radius - 4 - tw) >= 2:
                    tx = px - point_radius - 4 - tw
                else:
                    tx = px + point_radius + 4
                origin = (int(tx), int(py - 2))
                cv2.putText(
                    frame,
                    kp_name,
                    origin,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (18, 18, 18),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    kp_name,
                    origin,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    inst_color,
                    1,
                    cv2.LINE_AA,
                )
    return frame
