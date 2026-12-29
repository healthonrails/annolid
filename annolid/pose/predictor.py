"""High-speed PyTorch + ONNX Runtime inference engine for FastPoseNet."""

from __future__ import annotations

import csv
import functools
import json
import logging
import math
import os
from pathlib import Path
import platform
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.annotation.pose_schema import PoseSchema
from annolid.pose.dataset import (
    PoseSample,
    letterbox_and_normalize_batch_rgb,
    letterbox_image_and_keypoints,
    normalize_rgb_to_chw,
    unletterbox_keypoints,
)
from annolid.pose.export import (
    MULTI_OUTPUT_NAMES,
    MULTI_SCALE_OUTPUT_NAMES,
    SINGLE_COMPACT_OUTPUT_NAMES,
    SINGLE_OUTPUT_NAMES,
    onnx_metadata_path_for,
)
from annolid.utils.assignment import solve_linear_assignment
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

logger = logging.getLogger(__name__)

__all__ = ["FastPosePredictor"]


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    from annolid.utils.numerics import stable_sigmoid

    return stable_sigmoid(x, clip_range=(-40.0, 40.0))


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    from annolid.utils.numerics import stable_softmax

    return stable_softmax(x, axis=axis, eps=1e-12)


def _prob_to_logit(p: float) -> float:
    pv = float(p)
    if pv <= 0.0:
        return -float("inf")
    if pv >= 1.0:
        return float("inf")
    pv = min(max(pv, 1e-6), 1.0 - 1e-6)
    return math.log(pv / (1.0 - pv))


def _dark_subpixel_offset_logits(
    z_2d: np.ndarray, gx: int, gy: int, *, hk: int, wk: int
) -> Tuple[float, float]:
    """2D quadratic Taylor (DARK) log-sigmoid Newton offset directly from raw heatmap logits."""
    if gx <= 0 or gx >= wk - 1 or gy <= 0 or gy >= hk - 1:
        return 0.0, 0.0
    patch = np.clip(
        z_2d[gy - 1 : gy + 2, gx - 1 : gx + 2].astype(np.float64), -40.0, 40.0
    )
    # log(sigmoid(z)) = -log(1 + exp(-z)) = -logaddexp(0, -z) (numerically exact, no underflow)
    lp = -np.logaddexp(0.0, -patch)
    dx = 0.5 * (lp[1, 2] - lp[1, 0])
    dy = 0.5 * (lp[2, 1] - lp[0, 1])
    dxx = lp[1, 2] - 2.0 * lp[1, 1] + lp[1, 0]
    dyy = lp[2, 1] - 2.0 * lp[1, 1] + lp[0, 1]
    dxy = 0.25 * (lp[2, 2] - lp[2, 0] - lp[0, 2] + lp[0, 0])
    det = dxx * dyy - dxy * dxy
    if dxx >= -1e-6 or dyy >= -1e-6 or det <= 1e-6:
        return 0.0, 0.0
    off_x = float(np.clip(-(dyy * dx - dxy * dy) / det, -0.5, 0.5))
    off_y = float(np.clip(-(-dxy * dx + dxx * dy) / det, -0.5, 0.5))
    return off_x, off_y


def _decode_single_np(
    outputs: Dict[str, np.ndarray],
    *,
    input_hw: Tuple[int, int],
    score_threshold: float = 0.25,
    min_present_keypoints: int = 1,
    subpixel_mode: str = "centroid",
    simcc_window_px: int = 8,
) -> List[List[Tuple[float, float, float]]]:
    """Pure-NumPy decoder for single-animal outputs.

    - ``subpixel_mode="centroid"``: legacy 5x5 local soft-argmax + 9-bin 1D SimCC soft-argmax.
    - ``subpixel_mode="dark"``: fast v4 2D logit-DARK Taylor peak + peak-constrained 1D
      quadratic SimCC refinement (19-20% faster CPU decode with sharper sub-pixel OKS).
    """
    hm_logits = outputs["hm_logits"]
    simcc_x = outputs["simcc_x"]
    simcc_y = outputs["simcc_y"]
    vis_logits = outputs["vis_logits"]

    h_in, w_in = int(input_hw[0]), int(input_hw[1])
    b, k, hk, wk = hm_logits.shape
    st_x = float(w_in) / float(max(1, wk))
    st_y = float(h_in) / float(max(1, hk))

    hm_peak = _sigmoid_np(hm_logits.max(axis=(2, 3)))
    vis_prob = _sigmoid_np(vis_logits)
    sc = np.sqrt(np.maximum(hm_peak * vis_prob, 0.0))
    use_dark = str(subpixel_mode or "centroid").strip().lower() == "dark"
    win = max(4, int(simcc_window_px))

    results: List[List[Tuple[float, float, float]]] = []
    for bi in range(b):
        present = int((sc[bi] >= float(score_threshold)).sum())
        if present < int(min_present_keypoints):
            results.append([])
            continue
        kps: List[Tuple[float, float, float]] = []
        for ki in range(k):
            score_val = float(sc[bi, ki])
            if score_val < float(score_threshold):
                kps.append((float("nan"), float("nan"), score_val))
                continue

            hmap = hm_logits[bi, ki]
            flat = int(np.argmax(hmap))
            py, px = divmod(flat, wk)

            if use_dark:
                dkx, dky = _dark_subpixel_offset_logits(hmap, px, py, hk=hk, wk=wk)
                hx_px = (float(px) + dkx + 0.5) * st_x
                hy_px = (float(py) + dky + 0.5) * st_y

                # Constrain 1D SimCC search around the 2D peak to eliminate cross-peak ambiguity.
                cx_i = int(round(hx_px))
                ax0, ax1 = max(0, cx_i - win), min(w_in, cx_i + win + 1)
                sx_sub = simcc_x[bi, ki, ax0:ax1]
                lx = int(np.argmax(sx_sub))
                ix = ax0 + lx
                if 1 <= lx < len(sx_sub) - 1:
                    v0, v1, v2 = (
                        float(sx_sub[lx - 1]),
                        float(sx_sub[lx]),
                        float(sx_sub[lx + 1]),
                    )
                    denom = v0 - 2.0 * v1 + v2
                    dx1 = (
                        float(np.clip(0.5 * (v0 - v2) / denom, -0.5, 0.5))
                        if denom < -1e-6
                        else 0.0
                    )
                else:
                    dx1 = 0.0
                simx = float(ix) + dx1 + 0.5

                cy_i = int(round(hy_px))
                ay0, ay1 = max(0, cy_i - win), min(h_in, cy_i + win + 1)
                sy_sub = simcc_y[bi, ki, ay0:ay1]
                ly = int(np.argmax(sy_sub))
                iy = ay0 + ly
                if 1 <= ly < len(sy_sub) - 1:
                    v0, v1, v2 = (
                        float(sy_sub[ly - 1]),
                        float(sy_sub[ly]),
                        float(sy_sub[ly + 1]),
                    )
                    denom = v0 - 2.0 * v1 + v2
                    dy1 = (
                        float(np.clip(0.5 * (v0 - v2) / denom, -0.5, 0.5))
                        if denom < -1e-6
                        else 0.0
                    )
                else:
                    dy1 = 0.0
                simy = float(iy) + dy1 + 0.5
            else:
                y0, y1 = max(0, py - 2), min(hk - 1, py + 2)
                x0, x1 = max(0, px - 2), min(wk - 1, px + 2)
                patch = hmap[y0 : y1 + 1, x0 : x1 + 1]
                p_exp = np.exp(patch - float(patch.max()))
                p_w = p_exp / max(float(p_exp.sum()), 1e-12)
                xs = np.arange(x0, x1 + 1, dtype=np.float32)
                ys = np.arange(y0, y1 + 1, dtype=np.float32)
                hx_px = (float((p_w * xs[None, :]).sum()) + 0.5) * st_x
                hy_px = (float((p_w * ys[:, None]).sum()) + 0.5) * st_y

                sx_row = simcc_x[bi, ki]
                ix = int(np.argmax(sx_row))
                ax0, ax1 = max(0, ix - 4), min(w_in - 1, ix + 4)
                px1 = np.exp(sx_row[ax0 : ax1 + 1] - float(sx_row[ax0 : ax1 + 1].max()))
                px1 /= max(float(px1.sum()), 1e-12)
                simx = float(
                    (px1 * (np.arange(ax0, ax1 + 1, dtype=np.float32) + 0.5)).sum()
                )

                sy_row = simcc_y[bi, ki]
                iy = int(np.argmax(sy_row))
                ay0, ay1 = max(0, iy - 4), min(h_in - 1, iy + 4)
                py1 = np.exp(sy_row[ay0 : ay1 + 1] - float(sy_row[ay0 : ay1 + 1].max()))
                py1 /= max(float(py1.sum()), 1e-12)
                simy = float(
                    (py1 * (np.arange(ay0, ay1 + 1, dtype=np.float32) + 0.5)).sum()
                )

            if math.hypot(simx - hx_px, simy - hy_px) <= 6.0:
                fx = 0.5 * hx_px + 0.5 * simx
                fy = 0.5 * hy_px + 0.5 * simy
            else:
                fx, fy = hx_px, hy_px
            kps.append((float(fx), float(fy), score_val))
        results.append(kps)
    return results


def _max_pool_3x3_np(arr: np.ndarray) -> np.ndarray:
    """Fast 3x3 max filter over last two spatial axes using OpenCV dilate.

    Enforces C-contiguity so NHWC / ``channels_last`` strided arrays from
    PyTorch CPU never produce copy-on-reshape views that discard dilated writes.
    """
    arr_c = np.ascontiguousarray(arr)
    out = np.empty(arr_c.shape, dtype=arr_c.dtype, order="C")
    kernel = np.ones((3, 3), dtype=np.uint8)
    flat = arr_c.reshape(-1, arr_c.shape[-2], arr_c.shape[-1])
    out_flat = out.reshape(-1, arr_c.shape[-2], arr_c.shape[-1])
    for i in range(flat.shape[0]):
        out_flat[i] = cv2.dilate(flat[i], kernel)
    return out


def _pose_pair_oks_input_space(
    kps_a: Sequence[Tuple[float, float, float]],
    kps_b: Sequence[Tuple[float, float, float]],
    *,
    sigma: float = 0.08,
) -> float:
    """Compute symmetric Pose-OKS similarity between two decoded instances in input-px space."""
    pts_a: List[Tuple[float, float]] = []
    pts_b: List[Tuple[float, float]] = []
    shared_d2: List[float] = []
    for (ax, ay, _as), (bx, by, _bs) in zip(kps_a, kps_b):
        va = math.isfinite(ax) and math.isfinite(ay)
        vb = math.isfinite(bx) and math.isfinite(by)
        if va:
            pts_a.append((ax, ay))
        if vb:
            pts_b.append((bx, by))
        if va and vb:
            dx = ax - bx
            dy = ay - by
            shared_d2.append(dx * dx + dy * dy)
    if not shared_d2:
        return 0.0
    xs = [p[0] for p in pts_a] + [p[0] for p in pts_b]
    ys = [p[1] for p in pts_a] + [p[1] for p in pts_b]
    bw = max(1.0, max(xs) - min(xs))
    bh = max(1.0, max(ys) - min(ys))
    diag = max(8.0, math.hypot(bw, bh))
    area = max(64.0, bw * bh, (0.5 * diag) ** 2)
    denom = 2.0 * area * ((2.0 * float(sigma)) ** 2)
    if denom <= 1e-12:
        return 0.0
    return float(sum(math.exp(-d2 / denom) for d2 in shared_d2) / float(len(shared_d2)))


def _dark_subpixel_offset(
    hm_2d: np.ndarray, gx: int, gy: int, *, hk: int, wk: int
) -> Tuple[float, float]:
    """2D quadratic Taylor (DARK) log-space sub-pixel Newton offset around ``(gx, gy)``.

    For peak-normalized continuous Gaussians ``g(x,y) = exp(-((x-cx)^2+(y-cy)^2)/(2*s^2) + C)``,
    ``-H^{-1} grad(log g)`` recovers the exact sub-pixel offset ``(cx - gx, cy - gy)``.
    """
    if gx <= 0 or gx >= wk - 1 or gy <= 0 or gy >= hk - 1:
        return 0.0, 0.0
    patch = np.maximum(hm_2d[gy - 1 : gy + 2, gx - 1 : gx + 2], 1e-6).astype(np.float64)
    lp = np.log(patch)
    dx = 0.5 * (lp[1, 2] - lp[1, 0])
    dy = 0.5 * (lp[2, 1] - lp[0, 1])
    dxx = lp[1, 2] - 2.0 * lp[1, 1] + lp[1, 0]
    dyy = lp[2, 1] - 2.0 * lp[1, 1] + lp[0, 1]
    dxy = 0.25 * (lp[2, 2] - lp[2, 0] - lp[0, 2] + lp[0, 0])
    det = dxx * dyy - dxy * dxy
    # Require strictly concave local Hessian (dxx < 0, dyy < 0, det > 0).
    if dxx >= -1e-6 or dyy >= -1e-6 or det <= 1e-6:
        return 0.0, 0.0
    off_x = -(dyy * dx - dxy * dy) / det
    off_y = -(-dxy * dx + dxx * dy) / det
    off_x = float(np.clip(off_x, -0.5, 0.5))
    off_y = float(np.clip(off_y, -0.5, 0.5))
    return off_x, off_y


def _refine_snapped_keypoint(
    k_hm_bi_ki: np.ndarray,
    k_off_bi: np.ndarray,
    *,
    ki: int,
    gx: int,
    gy: int,
    hk: int,
    wk: int,
    k_stride_x: float,
    k_stride_y: float,
    subpixel_mode: str = "centroid",
) -> Tuple[float, float]:
    """Sub-pixel refinement combining learned offset with DARK Taylor or 3x3 centroid."""
    ox = float(k_off_bi[2 * ki, gy, gx])
    oy = float(k_off_bi[2 * ki + 1, gy, gx])
    if str(subpixel_mode or "centroid").strip().lower() == "dark":
        dkx, dky = _dark_subpixel_offset(k_hm_bi_ki, gx, gy, hk=hk, wk=wk)
        # Fuse unclipped learned offset (60%) with unbiased DARK Taylor peak (40%).
        px_f = (0.60 * (gx + ox) + 0.40 * (gx + dkx) + 0.5) * k_stride_x
        py_f = (0.60 * (gy + oy) + 0.40 * (gy + dky) + 0.5) * k_stride_y
        return float(px_f), float(py_f)

    ly0, ly1 = max(0, gy - 1), min(hk - 1, gy + 1)
    lx0, lx1 = max(0, gx - 1), min(wk - 1, gx + 1)
    lp = np.maximum(k_hm_bi_ki[ly0 : ly1 + 1, lx0 : lx1 + 1], 0.0)
    lp_w = lp * lp
    lw = float(lp_w.sum())
    if lw > 1e-8:
        cx_loc = float(
            (lp_w * np.arange(lx0, lx1 + 1, dtype=np.float32)[None, :]).sum() / lw
        )
        cy_loc = float(
            (lp_w * np.arange(ly0, ly1 + 1, dtype=np.float32)[:, None]).sum() / lw
        )
    else:
        cx_loc, cy_loc = float(gx), float(gy)
    px_f = (0.5 * (gx + ox) + 0.5 * cx_loc + 0.5) * k_stride_x
    py_f = (0.5 * (gy + oy) + 0.5 * cy_loc + 0.5) * k_stride_y
    return float(px_f), float(py_f)


def _refine_snapped_keypoint_logits(
    k_z_bi_ki: np.ndarray,
    k_off_bi: np.ndarray,
    *,
    ki: int,
    gx: int,
    gy: int,
    hk: int,
    wk: int,
    k_stride_x: float,
    k_stride_y: float,
    subpixel_mode: str = "centroid",
) -> Tuple[float, float]:
    """Sub-pixel refinement directly on raw keypoint logits (avoids full-tensor sigmoid)."""
    ox = float(k_off_bi[2 * ki, gy, gx])
    oy = float(k_off_bi[2 * ki + 1, gy, gx])
    if str(subpixel_mode or "centroid").strip().lower() == "dark":
        dkx, dky = _dark_subpixel_offset_logits(k_z_bi_ki, gx, gy, hk=hk, wk=wk)
        px_f = (0.60 * (gx + ox) + 0.40 * (gx + dkx) + 0.5) * k_stride_x
        py_f = (0.60 * (gy + oy) + 0.40 * (gy + dky) + 0.5) * k_stride_y
        return float(px_f), float(py_f)

    ly0, ly1 = max(0, gy - 1), min(hk - 1, gy + 1)
    lx0, lx1 = max(0, gx - 1), min(wk - 1, gx + 1)
    lp = _sigmoid_np(k_z_bi_ki[ly0 : ly1 + 1, lx0 : lx1 + 1])
    lp_w = lp * lp
    lw = float(lp_w.sum())
    if lw > 1e-8:
        cx_loc = float(
            (lp_w * np.arange(lx0, lx1 + 1, dtype=np.float32)[None, :]).sum() / lw
        )
        cy_loc = float(
            (lp_w * np.arange(ly0, ly1 + 1, dtype=np.float32)[:, None]).sum() / lw
        )
    else:
        cx_loc, cy_loc = float(gx), float(gy)
    px_f = (0.5 * (gx + ox) + 0.5 * cx_loc + 0.5) * k_stride_x
    py_f = (0.5 * (gy + oy) + 0.5 * cy_loc + 0.5) * k_stride_y
    return float(px_f), float(py_f)


def _collect_center_candidates_np(
    cm: np.ndarray,
    c_off_b: np.ndarray,
    c_vz_b: np.ndarray,
    c_scale_b: Optional[np.ndarray],
    *,
    k: int,
    hc: int,
    wc: int,
    c_stride_x: float,
    c_stride_y: float,
    c_tz: float,
    kernel: np.ndarray,
    cand_limit: int,
    nms_radius_px: float,
    subpixel_center: bool,
    use_adaptive_snap: bool,
    eff_lever_beta: float,
    base_snap_r: float,
) -> List[Dict[str, Any]]:
    """Stage 1: gather candidate center proposals with 3x3 subpixel center ensemble."""
    if float(cm.max()) < c_tz:
        return []
    ys, xs = np.nonzero((cm >= c_tz) & (cm == cv2.dilate(cm, kernel)))
    if len(ys) == 0:
        return []
    c_scores_all = _sigmoid_np(cm[ys, xs])
    order = np.argsort(-c_scores_all)

    candidates: List[Dict[str, Any]] = []
    kept_centers: List[Tuple[float, float]] = []
    for idx in order:
        if len(candidates) >= cand_limit:
            break
        cy_i = int(ys[idx])
        cx_i = int(xs[idx])
        c_score = float(c_scores_all[idx])
        cx_px = (cx_i + 0.5) * c_stride_x
        cy_px = (cy_i + 0.5) * c_stride_y
        if any(
            math.hypot(cx_px - kx, cy_px - ky) < float(nms_radius_px)
            for kx, ky in kept_centers
        ):
            continue

        vis_vec = _sigmoid_np(c_vz_b[:, cy_i, cx_i])
        rough: List[Tuple[float, float, float]] = []
        used_ens = False
        if bool(subpixel_center) and 1 <= cx_i < wc - 1 and 1 <= cy_i < hc - 1:
            hp = _sigmoid_np(cm[cy_i - 1 : cy_i + 2, cx_i - 1 : cx_i + 2])
            mw = np.where(hp >= 0.65 * c_score, hp, 0.0)
            ws = float(mw.sum())
            if ws > c_score + 1e-6:
                gxg = np.arange(cx_i - 1, cx_i + 2, dtype=np.float32)[None, :]
                gyg = np.arange(cy_i - 1, cy_i + 2, dtype=np.float32)[:, None]
                inv_ws = 1.0 / ws
                for ki in range(k):
                    rx_g = (
                        float(
                            (
                                mw
                                * (
                                    gxg
                                    + c_off_b[
                                        2 * ki,
                                        cy_i - 1 : cy_i + 2,
                                        cx_i - 1 : cx_i + 2,
                                    ]
                                )
                            ).sum()
                        )
                        * inv_ws
                    )
                    ry_g = (
                        float(
                            (
                                mw
                                * (
                                    gyg
                                    + c_off_b[
                                        2 * ki + 1,
                                        cy_i - 1 : cy_i + 2,
                                        cx_i - 1 : cx_i + 2,
                                    ]
                                )
                            ).sum()
                        )
                        * inv_ws
                    )
                    rough.append(
                        (
                            (rx_g + 0.5) * c_stride_x,
                            (ry_g + 0.5) * c_stride_y,
                            float(vis_vec[ki]),
                        )
                    )
                used_ens = True
        if not used_ens:
            for ki in range(k):
                dx_s = float(c_off_b[2 * ki, cy_i, cx_i])
                dy_s = float(c_off_b[2 * ki + 1, cy_i, cx_i])
                rough.append(
                    (
                        (cx_i + dx_s + 0.5) * c_stride_x,
                        (cy_i + dy_s + 0.5) * c_stride_y,
                        float(vis_vec[ki]),
                    )
                )

        if use_adaptive_snap:
            if c_scale_b is not None:
                sw_px = float(c_scale_b[0, cy_i, cx_i]) * c_stride_x
                sh_px = float(c_scale_b[1, cy_i, cx_i]) * c_stride_y
                inst_s_px = math.sqrt(max(sw_px * sh_px, 64.0))
            else:
                rxs = [r[0] for r in rough if r[2] >= 0.25] or [r[0] for r in rough]
                rys = [r[1] for r in rough if r[2] >= 0.25] or [r[1] for r in rough]
                sw_px = max(8.0, max(rxs) - min(rxs))
                sh_px = max(8.0, max(rys) - min(rys))
                inst_s_px = math.sqrt(max(sw_px * sh_px, 64.0))
            if eff_lever_beta > 0.0:
                cand_base_r = float(
                    np.clip(0.34 * inst_s_px, 8.0, max(32.0, base_snap_r))
                )
            else:
                # Exact v3 adaptive base snap radius when lever-arm expansion is disabled.
                cand_base_r = float(
                    np.clip(0.38 * inst_s_px, 8.0, max(30.0, base_snap_r))
                )
        else:
            cand_base_r = base_snap_r

        kept_centers.append((cx_px, cy_px))
        candidates.append(
            {
                "score": c_score,
                "center": (cx_px, cy_px),
                "rough": rough,
                "base_r": cand_base_r,
                "keypoints": [(float("nan"), float("nan"), 0.0)] * k,
                "valid_count": 0,
            }
        )
    return candidates


def _rescore_and_nms_candidates_np(
    candidates: List[Dict[str, Any]],
    *,
    alpha_r: float,
    use_pose_nms: bool,
    pose_nms_oks: float,
    max_instances: int,
) -> List[Dict[str, Any]]:
    """Stage 3: Pose-Quality Rescoring + Pose-OKS duplicate suppression."""
    if alpha_r < 0.999:
        for cand in candidates:
            kp_vals = [p[2] for p in cand["keypoints"] if math.isfinite(p[0])]
            if kp_vals:
                mean_kp = max(sum(kp_vals) / float(len(kp_vals)), 1e-4)
                cand["score"] = (float(cand["score"]) ** alpha_r) * (
                    mean_kp ** (1.0 - alpha_r)
                )
        candidates.sort(key=lambda c: float(c["score"]), reverse=True)

    instances: List[Dict[str, Any]] = []
    for cand in candidates:
        if cand["valid_count"] == 0:
            continue
        if use_pose_nms and instances:
            is_dup = any(
                _pose_pair_oks_input_space(cand["keypoints"], prev["keypoints"])
                >= float(pose_nms_oks)
                for prev in instances
            )
            if is_dup:
                continue
        instances.append(
            {
                "score": float(cand["score"]),
                "center": cand["center"],
                "keypoints": cand["keypoints"],
            }
        )
        if len(instances) >= int(max_instances):
            break
    return instances


def _decode_multi_np(
    outputs: Dict[str, np.ndarray],
    *,
    input_hw: Tuple[int, int],
    center_threshold: float = 0.35,
    kp_threshold: float = 0.15,
    snap_radius_px: float = 18.0,
    max_instances: int = 16,
    nms_radius_px: float = 4.5,
    claim_penalty: float = 0.25,
    use_kp_snap: bool = True,
    exclusive_assignment: str = "hungarian",
    pose_nms_oks: float = 0.70,
    subpixel_mode: str = "centroid",
    adaptive_snap: bool = False,
    rescore_alpha: Optional[float] = None,
    lever_arm_beta: float = 0.25,
    subpixel_center: bool = True,
) -> List[List[Dict[str, Any]]]:
    """Pure-NumPy FastPose v4 multi-animal decoder (100% compatible with v2/v3 outputs).

    Operates directly in logit space for peak detection and DARK Taylor refinement
    (avoiding full-tensor sigmoids so the richer 3x3 heatmap-weighted subpixel center
    offset ensemble, lever-arm adaptive snap radii, and pose-quality rescoring remain
    near latency-neutral on CPU), alongside per-keypoint Hungarian assignment and
    Pose-OKS duplicate suppression.
    """
    c_z_np = np.ascontiguousarray(outputs["center_logits"])
    c_off_np = np.ascontiguousarray(outputs["center_offsets"])
    c_vz_np = np.ascontiguousarray(outputs["center_kp_vis"])
    k_z_np = np.ascontiguousarray(outputs["kp_logits"])
    k_off_np = np.ascontiguousarray(outputs["kp_offsets"])
    c_scale_np = (
        np.ascontiguousarray(outputs["center_scale"])
        if "center_scale" in outputs
        else None
    )

    b, _1, hc, wc = c_z_np.shape
    _b, k, hk, wk = k_z_np.shape
    h_in, w_in = int(input_hw[0]), int(input_hw[1])
    c_stride_x = float(w_in) / float(wc)
    c_stride_y = float(h_in) / float(hc)
    k_stride_x = float(w_in) / float(wk)
    k_stride_y = float(h_in) / float(hk)

    kernel = np.ones((3, 3), dtype=np.uint8)
    c_tz = _prob_to_logit(center_threshold)
    k_tz = _prob_to_logit(kp_threshold)
    min_aff = max(0.05, 0.25 * float(kp_threshold))

    base_snap_r = float(snap_radius_px)
    use_adaptive_snap = bool(adaptive_snap) or (c_scale_np is not None)
    eff_lever_beta = max(0.0, float(lever_arm_beta)) if use_adaptive_snap else 0.0
    max_snap_cap = max(36.0, base_snap_r)
    assign_mode = str(exclusive_assignment or "hungarian").strip().lower()
    use_pose_nms = float(pose_nms_oks) > 0.0
    cand_limit = (
        min(32, max(int(max_instances) * 2, int(max_instances)))
        if use_pose_nms
        else int(max_instances)
    )
    eff_rescore = (
        float(rescore_alpha)
        if rescore_alpha is not None
        else (
            0.25
            if (
                use_adaptive_snap
                or str(subpixel_mode or "centroid").strip().lower() == "dark"
            )
            else 1.0
        )
    )
    alpha_r = float(np.clip(eff_rescore, 0.0, 1.0))

    batch_results: List[List[Dict[str, Any]]] = []
    for bi in range(b):
        candidates = _collect_center_candidates_np(
            c_z_np[bi, 0],
            c_off_np[bi],
            c_vz_np[bi],
            c_scale_np[bi] if c_scale_np is not None else None,
            k=k,
            hc=hc,
            wc=wc,
            c_stride_x=c_stride_x,
            c_stride_y=c_stride_y,
            c_tz=c_tz,
            kernel=kernel,
            cand_limit=cand_limit,
            nms_radius_px=nms_radius_px,
            subpixel_center=subpixel_center,
            use_adaptive_snap=use_adaptive_snap,
            eff_lever_beta=eff_lever_beta,
            base_snap_r=base_snap_r,
        )
        if not candidates:
            batch_results.append([])
            continue

        n_cands = len(candidates)
        # Stage 2: Snap rough keypoints to Stride-2/4 local kp_logits peaks.
        if assign_mode == "hungarian" and bool(use_kp_snap):
            for ki in range(k):
                kz = k_z_np[bi, ki]
                peaks: List[Tuple[int, int, float, float, float]] = []
                if float(kz.max()) >= k_tz:
                    py_all, px_all = np.nonzero(
                        (kz >= k_tz) & (kz == cv2.dilate(kz, kernel))
                    )
                    if len(py_all) > 0:
                        pz = kz[py_all, px_all]
                        p_order = np.argsort(-pz)[:48]
                        p_probs = _sigmoid_np(pz[p_order])
                        for j, pi in enumerate(p_order):
                            gy = int(py_all[pi])
                            gx = int(px_all[pi])
                            peaks.append(
                                (
                                    gx,
                                    gy,
                                    (gx + 0.5) * k_stride_x,
                                    (gy + 0.5) * k_stride_y,
                                    float(p_probs[j]),
                                )
                            )

                matched_peak: Dict[int, int] = {}
                claimed_peak_idx: set[int] = set()
                n_peaks = len(peaks)
                if n_peaks > 0:
                    cost_mat: List[List[Optional[float]]] = [
                        [None] * (n_peaks + n_cands) for _ in range(n_cands)
                    ]
                    any_edge = False
                    for ci, cand in enumerate(candidates):
                        rx_px, ry_px, _vis_p = cand["rough"][ki]
                        c_snap_r = (
                            min(
                                max_snap_cap,
                                float(cand["base_r"])
                                + eff_lever_beta
                                * math.hypot(
                                    rx_px - cand["center"][0],
                                    ry_px - cand["center"][1],
                                ),
                            )
                            if eff_lever_beta > 0.0
                            else float(cand["base_r"])
                        )
                        c_sig = max(3.5, 0.45 * c_snap_r)
                        cost_mat[ci][n_peaks + ci] = 0.0
                        for pi, (_gx, _gy, pk_px, pk_py, hm_v) in enumerate(peaks):
                            d_px = math.hypot(pk_px - rx_px, pk_py - ry_px)
                            if d_px <= c_snap_r:
                                aff = hm_v * math.exp(-0.5 * (d_px / c_sig) ** 2)
                                if aff >= min_aff:
                                    cost_mat[ci][pi] = -aff
                                    any_edge = True
                    if any_edge:
                        for ci, col_i in solve_linear_assignment(cost_mat):
                            if col_i < n_peaks:
                                matched_peak[ci] = col_i
                                claimed_peak_idx.add(col_i)

                for ci, cand in enumerate(candidates):
                    rx_px, ry_px, vis_p = cand["rough"][ki]
                    c_score = float(cand["score"])
                    c_snap_r = (
                        min(
                            max_snap_cap,
                            float(cand["base_r"])
                            + eff_lever_beta
                            * math.hypot(
                                rx_px - cand["center"][0],
                                ry_px - cand["center"][1],
                            ),
                        )
                        if eff_lever_beta > 0.0
                        else float(cand["base_r"])
                    )
                    c_sig = max(3.5, 0.45 * c_snap_r)
                    chosen_pi = matched_peak.get(ci)

                    if chosen_pi is None and n_peaks > 0 and float(claim_penalty) > 0.0:
                        best_aff = min_aff
                        best_pi: Optional[int] = None
                        shared_r = 0.65 * c_snap_r
                        for pi, (_gx, _gy, pk_px, pk_py, hm_v) in enumerate(peaks):
                            d_px = math.hypot(pk_px - rx_px, pk_py - ry_px)
                            if d_px > shared_r:
                                continue
                            aff = hm_v * math.exp(-0.5 * (d_px / c_sig) ** 2)
                            if pi in claimed_peak_idx:
                                aff *= float(claim_penalty)
                            if aff > best_aff:
                                best_aff = aff
                                best_pi = pi
                        if best_pi is not None:
                            chosen_pi = best_pi

                    if chosen_pi is not None:
                        gx, gy, _pkx, _pky, hm_v = peaks[chosen_pi]
                        px_f, py_f = _refine_snapped_keypoint_logits(
                            kz,
                            k_off_np[bi],
                            ki=ki,
                            gx=gx,
                            gy=gy,
                            hk=hk,
                            wk=wk,
                            k_stride_x=k_stride_x,
                            k_stride_y=k_stride_y,
                            subpixel_mode=subpixel_mode,
                        )
                        kp_sc = float(math.sqrt(max(0.0, hm_v * max(vis_p, 0.25))))
                        cand["keypoints"][ki] = (px_f, py_f, kp_sc)
                        cand["valid_count"] += 1
                    elif vis_p >= max(float(kp_threshold), 0.35):
                        cand["keypoints"][ki] = (rx_px, ry_px, float(vis_p * c_score))
                        cand["valid_count"] += 1
                    else:
                        cand["keypoints"][ki] = (
                            float("nan"),
                            float("nan"),
                            float(vis_p * c_score),
                        )
        else:
            # Legacy greedy sequential snap or rough-only mode.
            k_dil_by_k: List[Optional[np.ndarray]] = [
                cv2.dilate(k_z_np[bi, ki], kernel) if bool(use_kp_snap) else None
                for ki in range(k)
            ]
            claimed_peaks: set[Tuple[int, int, int]] = set()
            for cand in candidates:
                c_score = float(cand["score"])
                for ki in range(k):
                    rx_px, ry_px, vis_p = cand["rough"][ki]
                    c_snap_r = (
                        min(
                            max_snap_cap,
                            float(cand["base_r"])
                            + eff_lever_beta
                            * math.hypot(
                                rx_px - cand["center"][0],
                                ry_px - cand["center"][1],
                            ),
                        )
                        if eff_lever_beta > 0.0
                        else float(cand["base_r"])
                    )
                    c_sig = max(3.5, 0.45 * c_snap_r)
                    snap_rx = max(1, int(math.ceil(c_snap_r / max(k_stride_x, 1e-6))))
                    snap_ry = max(1, int(math.ceil(c_snap_r / max(k_stride_y, 1e-6))))
                    rkx = rx_px / k_stride_x - 0.5
                    rky = ry_px / k_stride_y - 0.5
                    x0 = max(0, int(math.floor(rkx)) - snap_rx)
                    x1 = min(wk - 1, int(math.ceil(rkx)) + snap_rx)
                    y0 = max(0, int(math.floor(rky)) - snap_ry)
                    y1 = min(hk - 1, int(math.ceil(rky)) + snap_ry)

                    best_score = -1.0
                    best_xy: Optional[Tuple[int, int]] = None
                    best_raw_hm = 0.0
                    kz = k_z_np[bi, ki]
                    kdil = k_dil_by_k[ki]
                    if bool(use_kp_snap) and kdil is not None and x1 >= x0 and y1 >= y0:
                        z_patch = kz[y0 : y1 + 1, x0 : x1 + 1]
                        d_patch = kdil[y0 : y1 + 1, x0 : x1 + 1]
                        py_rel, px_rel = np.nonzero(
                            (z_patch >= k_tz) & (z_patch == d_patch)
                        )
                        for pr, pc in zip(py_rel, px_rel):
                            gy = y0 + int(pr)
                            gx = x0 + int(pc)
                            pk_px = (gx + 0.5) * k_stride_x
                            pk_py = (gy + 0.5) * k_stride_y
                            d_px = math.hypot(pk_px - rx_px, pk_py - ry_px)
                            if d_px > c_snap_r:
                                continue
                            hm_v = float(
                                1.0
                                / (
                                    1.0
                                    + math.exp(
                                        -max(-40.0, min(40.0, float(z_patch[pr, pc])))
                                    )
                                )
                            )
                            aff = hm_v * math.exp(-0.5 * (d_px / c_sig) ** 2)
                            if (ki, gx, gy) in claimed_peaks:
                                aff *= float(claim_penalty)
                            if aff > best_score:
                                best_score = aff
                                best_xy = (gx, gy)
                                best_raw_hm = hm_v

                    if best_xy is not None and best_raw_hm >= float(kp_threshold):
                        gx, gy = best_xy
                        claimed_peaks.add((ki, gx, gy))
                        px_f, py_f = _refine_snapped_keypoint_logits(
                            kz,
                            k_off_np[bi],
                            ki=ki,
                            gx=gx,
                            gy=gy,
                            hk=hk,
                            wk=wk,
                            k_stride_x=k_stride_x,
                            k_stride_y=k_stride_y,
                            subpixel_mode=subpixel_mode,
                        )
                        kp_sc = float(
                            math.sqrt(max(0.0, best_raw_hm * max(vis_p, 0.25)))
                        )
                        cand["keypoints"][ki] = (px_f, py_f, kp_sc)
                        cand["valid_count"] += 1
                    elif vis_p >= max(float(kp_threshold), 0.35):
                        cand["keypoints"][ki] = (rx_px, ry_px, float(vis_p * c_score))
                        cand["valid_count"] += 1
                    else:
                        cand["keypoints"][ki] = (
                            float("nan"),
                            float("nan"),
                            float(vis_p * c_score),
                        )

        batch_results.append(
            _rescore_and_nms_candidates_np(
                candidates,
                alpha_r=alpha_r,
                use_pose_nms=use_pose_nms,
                pose_nms_oks=pose_nms_oks,
                max_instances=max_instances,
            )
        )
    return batch_results


@functools.lru_cache(maxsize=1)
def _optimal_ort_cpu_threads() -> int:
    """Return optimal intra-op CPU thread count (cached; uses Apple Silicon P-core count when available)."""
    cpu_cnt = int(os.cpu_count() or 4)
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1.0,
            ).strip()
            pcores = int(out)
            if pcores > 0:
                return pcores
        except (OSError, subprocess.SubprocessError, ValueError, TypeError):
            logger.debug(
                "Could not query Apple Silicon P-core count via sysctl",
                exc_info=True,
            )
        return max(1, min(4, cpu_cnt // 2))
    return max(1, min(8, cpu_cnt))


def _shift_x_left_linear_np(arr: np.ndarray, delta: float) -> np.ndarray:
    """Evaluate ``arr[..., x + delta]`` along the last axis using monotonic linear interpolation."""
    w = int(arr.shape[-1])
    d = float(delta)
    if w <= 1 or abs(d) < 1e-9:
        return arr
    out = np.empty_like(arr)
    out[..., :-1] = (1.0 - d) * arr[..., :-1] + d * arr[..., 1:]
    out[..., -1] = arr[..., -1]
    return out


def _shift_x_left_cubic_np(arr: np.ndarray, delta: float) -> np.ndarray:
    """Evaluate ``arr[..., x + delta]`` along the last axis using 4-point Lagrange cubic interpolation.

    Exact for quadratic/cubic functions (such as Gaussian log-probability fields),
    falling back to linear interpolation at the 1-cell borders.
    """
    w = int(arr.shape[-1])
    d = float(delta)
    if w <= 1 or abs(d) < 1e-9:
        return arr
    if w < 4:
        return _shift_x_left_linear_np(arr, d)
    out = np.empty_like(arr)
    wm1 = -d * (1.0 - d) * (2.0 - d) / 6.0
    w0 = (1.0 + d) * (1.0 - d) * (2.0 - d) / 2.0
    w1 = (1.0 + d) * d * (2.0 - d) / 2.0
    w2 = -(1.0 + d) * d * (1.0 - d) / 6.0
    out[..., 1:-2] = (
        wm1 * arr[..., :-3]
        + w0 * arr[..., 1:-2]
        + w1 * arr[..., 2:-1]
        + w2 * arr[..., 3:]
    )
    out[..., 0] = (1.0 - d) * arr[..., 0] + d * arr[..., 1]
    out[..., -2] = (1.0 - d) * arr[..., -2] + d * arr[..., -1]
    out[..., -1] = arr[..., -1]
    return out


def _blend_udp_flipped_heatmap_logits(
    orig_logits: np.ndarray,
    flip_logits_rev: np.ndarray,
    *,
    stride_x: float,
) -> np.ndarray:
    """Blend original and flipped heatmap logits with exact UDP ``1/s_x`` log-prob alignment.

    Because ``log(sigmoid(z))`` of a Gaussian heatmap is a smooth quadratic without
    the ``p -> 1`` logit singularity, shifting ``log(sigmoid(flip_logits_rev))`` by
    ``+1/stride_x`` grid cells via 4-point Lagrange cubic interpolation removes the
    ``+1.0`` px naive-reversal bias to ``< 1e-3`` px under DARK decoding.
    """
    delta = 1.0 / max(1.0, float(stride_x))
    p_orig = _sigmoid_np(orig_logits.astype(np.float32, copy=False))
    z_flip = np.clip(flip_logits_rev.astype(np.float32, copy=False), -40.0, 40.0)
    log_p_flip = -np.logaddexp(0.0, -z_flip)
    log_p_aligned = _shift_x_left_cubic_np(log_p_flip, delta)
    # Per-channel uniform downward shift prevents >0 overshoot without clipping peak curvature.
    peak_over = np.maximum(0.0, log_p_aligned.max(axis=(-2, -1), keepdims=True))
    p_flip_aligned = np.exp(log_p_aligned - peak_over)
    p_avg = np.clip(0.5 * (p_orig + p_flip_aligned), 1e-6, 1.0 - 1e-6)
    return np.log(p_avg / (1.0 - p_avg)).astype(orig_logits.dtype, copy=False)


class FastPosePredictor:
    """Unified high-speed predictor supporting fused PyTorch (.pt) and ONNX Runtime (.onnx)."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        backend: str = "auto",
        device: str = "auto",
        ort_provider: str = "auto",
        ort_num_threads: Optional[int] = None,
        ort_allow_spinning: Optional[bool] = None,
        flip_tta: bool = False,
        score_threshold: float = 0.25,
        center_threshold: float = 0.35,
        kp_threshold: float = 0.15,
        max_instances: int = 16,
        nms_radius_px: float = 4.5,
        snap_radius_px: float = 18.0,
        claim_penalty: float = 0.25,
        use_kp_snap: bool = True,
        exclusive_assignment: str = "hungarian",
        pose_nms_oks: float = 0.70,
        spatial_pyramid_scales: Optional[Sequence[float]] = None,
        pyramid_conf_threshold: float = 0.20,
        pyramid_cosine_threshold: float = 0.70,
        inference_scale: float = 1.0,
        pose_rescore_alpha: float = 0.25,
    ) -> None:
        self.weights_path = Path(weights_path).expanduser().resolve()
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"FastPose weights not found: {self.weights_path}")

        self.flip_tta = bool(flip_tta)
        self.score_threshold = float(score_threshold)
        self.center_threshold = float(center_threshold)
        self.kp_threshold = float(kp_threshold)
        self.max_instances = int(max_instances)
        self.nms_radius_px = float(nms_radius_px)
        self.snap_radius_px = float(snap_radius_px)
        self.claim_penalty = float(claim_penalty)
        self.use_kp_snap = bool(use_kp_snap)
        self.exclusive_assignment = (
            str(exclusive_assignment or "hungarian").strip().lower()
        )
        self.pose_nms_oks = float(pose_nms_oks)
        self.spatial_pyramid_scales: Tuple[float, ...] = (
            tuple(float(s) for s in spatial_pyramid_scales if float(s) > 0.0)
            if spatial_pyramid_scales
            else ()
        )
        self.pyramid_conf_threshold = float(pyramid_conf_threshold)
        self.pyramid_cosine_threshold = float(pyramid_cosine_threshold)
        self.inference_scale = max(0.25, float(inference_scale))
        self.pose_rescore_alpha = float(np.clip(pose_rescore_alpha, 0.0, 1.0))

        req_backend = str(backend or "auto").strip().lower()
        if req_backend == "auto":
            req_backend = (
                "onnx" if self.weights_path.suffix.lower() == ".onnx" else "torch"
            )
        if req_backend not in {"torch", "onnx"}:
            raise ValueError(
                f"Unsupported backend {backend!r}; expected 'auto', 'torch', or 'onnx'."
            )
        self.backend = req_backend
        self.ort_provider = str(ort_provider or "auto").strip().lower()
        self.ort_num_threads = (
            max(1, int(ort_num_threads)) if ort_num_threads is not None else None
        )
        self.ort_allow_spinning = (
            bool(ort_allow_spinning) if ort_allow_spinning is not None else None
        )
        self.active_providers: Tuple[str, ...] = ()

        self._torch_model = None
        self._torch_device = None
        self._ort_session = None
        self._ort_output_names: Tuple[str, ...] = ()
        self.preprocess_mode: str = "standard"
        self.subpixel_mode: str = "centroid"
        self.predict_scale: bool = False

        if self.backend == "onnx":
            self._init_onnx(device=device, ort_provider=self.ort_provider)
        else:
            self._init_torch(device=device)

    def _init_onnx(self, *, device: str, ort_provider: str = "auto") -> None:
        import onnxruntime as ort

        meta_path = onnx_metadata_path_for(self.weights_path)
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"Missing FastPose ONNX metadata sidecar: {meta_path}"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg_dict = meta["config"]
        self.mode = str(cfg_dict.get("mode", "single"))
        self.preprocess_mode = (
            str(cfg_dict.get("preprocess_mode", "standard")).strip().lower()
        )
        self.subpixel_mode = (
            str(cfg_dict.get("subpixel_mode", "centroid")).strip().lower()
        )
        self.predict_scale = bool(cfg_dict.get("predict_scale", False))
        self.input_size = (
            int(cfg_dict["input_size"][0]),
            int(cfg_dict["input_size"][1]),
        )
        self.keypoint_names = tuple(
            str(k) for k in cfg_dict.get("keypoint_names") or ()
        )
        self.schema = (
            PoseSchema.from_dict(meta["schema"])
            if isinstance(meta.get("schema"), dict) and meta["schema"].get("keypoints")
            else PoseSchema(version="1.0", keypoints=list(self.keypoint_names))
        )
        default_multi_names = (
            MULTI_SCALE_OUTPUT_NAMES if self.predict_scale else MULTI_OUTPUT_NAMES
        )
        default_single_names = (
            SINGLE_COMPACT_OUTPUT_NAMES
            if bool(cfg_dict.get("compact_heads", False))
            else SINGLE_OUTPUT_NAMES
        )
        self._ort_output_names = tuple(
            meta.get("output_names")
            or (default_single_names if self.mode == "single" else default_multi_names)
        )

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = (
            self.ort_num_threads
            if self.ort_num_threads is not None
            else _optimal_ort_cpu_threads()
        )
        sess_opts.inter_op_num_threads = 1
        if self.ort_allow_spinning is not None:
            sess_opts.add_session_config_entry(
                "session.intra_op.allow_spinning",
                "1" if self.ort_allow_spinning else "0",
            )
        avail = set(ort.get_available_providers())
        req_p = str(ort_provider or "auto").strip().lower()
        dev_norm = str(device or "auto").strip().lower()
        providers = ["CPUExecutionProvider"]
        if req_p == "cpu" or dev_norm == "cpu":
            providers = ["CPUExecutionProvider"]
        elif req_p == "coreml":
            if "CoreMLExecutionProvider" in avail:
                providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        elif req_p == "cuda":
            if "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            if "CUDAExecutionProvider" in avail and dev_norm != "mps":
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        try:
            self._ort_session = ort.InferenceSession(
                str(self.weights_path), sess_options=sess_opts, providers=providers
            )
        except Exception as exc:
            if providers == ["CPUExecutionProvider"]:
                raise
            import warnings

            warnings.warn(
                f"ONNX Runtime provider(s) {providers} failed on {self.weights_path.name} "
                f"({exc}); falling back to CPUExecutionProvider.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._ort_session = ort.InferenceSession(
                str(self.weights_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
        self.active_providers = tuple(self._ort_session.get_providers())

    def _init_torch(self, *, device: str) -> None:
        import torch

        from annolid.pose.model import FastPoseConfig, FastPoseNet
        from annolid.pose.trainer import resolve_torch_device
        from annolid.utils.safe_torch_load import safe_torch_load

        self._torch_device = resolve_torch_device(device)
        payload = safe_torch_load(self.weights_path, map_location="cpu")
        if not isinstance(payload, dict) or "config" not in payload:
            raise ValueError(f"Invalid FastPose checkpoint: {self.weights_path}")

        cfg = FastPoseConfig.from_dict(payload["config"])
        self.mode = cfg.mode
        self.preprocess_mode = str(cfg.preprocess_mode or "standard").strip().lower()
        self.subpixel_mode = str(cfg.subpixel_mode or "centroid").strip().lower()
        self.predict_scale = bool(cfg.predict_scale)
        self.input_size = cfg.input_size
        self.keypoint_names = cfg.keypoint_names
        raw_schema = payload.get("schema")
        self.schema = (
            PoseSchema.from_dict(raw_schema)
            if isinstance(raw_schema, dict) and raw_schema.get("keypoints")
            else PoseSchema(version="1.0", keypoints=list(self.keypoint_names))
        )

        model = FastPoseNet(cfg)
        model.load_state_dict(payload["model_state"])
        model.fuse_for_inference()
        self._use_channels_last = self._torch_device.type == "cpu"
        if self._use_channels_last:
            self._torch_model = model.to(
                self._torch_device, memory_format=torch.channels_last
            ).eval()
        else:
            self._torch_model = model.to(self._torch_device).eval()

    def _sync_backend(self) -> None:
        if self.backend != "torch" or self._torch_device is None:
            return
        from annolid.pose.trainer import sync_torch_device

        sync_torch_device(self._torch_device)

    def _blend_flip_tta(
        self, x_np: np.ndarray, orig_outputs: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """Symmetry-safe horizontal-flip Test-Time Augmentation averaging logits/offsets."""
        x_flip = np.ascontiguousarray(x_np[:, :, :, ::-1])
        flip_out = self._forward_numpy_batch(x_flip)

        k = len(self.keypoint_names)
        kp_to_idx = {n: i for i, n in enumerate(self.keypoint_names)}
        perm = list(range(k))
        for left_n, right_n in (
            self.schema.symmetry_pairs
            or PoseSchema.infer_symmetry_pairs(self.keypoint_names)
        ):
            li = kp_to_idx.get(left_n)
            ri = kp_to_idx.get(right_n)
            if li is not None and ri is not None:
                perm[li] = ri
                perm[ri] = li

        out = dict(orig_outputs)
        udp_align = self.subpixel_mode == "dark"
        w_in = float(x_np.shape[3])
        if self.mode == "single":
            hm_f = flip_out["hm_logits"][:, perm, :, ::-1]
            sx_f = flip_out["simcc_x"][:, perm, ::-1]
            if udp_align and sx_f.shape[-1] > 1:
                # Align (W-1)-x training flip convention with pixel-center SimCC bins.
                sx_aligned = np.empty_like(sx_f)
                sx_aligned[:, :, :-1] = sx_f[:, :, 1:]
                sx_aligned[:, :, -1] = sx_f[:, :, -1]
                sx_f = sx_aligned
            sy_f = flip_out["simcc_y"][:, perm, :]
            vis_f = flip_out["vis_logits"][:, perm]
            if udp_align:
                hm_stride_x = w_in / float(max(1, hm_f.shape[-1]))
                out["hm_logits"] = _blend_udp_flipped_heatmap_logits(
                    orig_outputs["hm_logits"], hm_f, stride_x=hm_stride_x
                )
            else:
                out["hm_logits"] = 0.5 * (orig_outputs["hm_logits"] + hm_f)
            out["simcc_x"] = 0.5 * (orig_outputs["simcc_x"] + sx_f)
            out["simcc_y"] = 0.5 * (orig_outputs["simcc_y"] + sy_f)
            out["vis_logits"] = 0.5 * (orig_outputs["vis_logits"] + vis_f)
        else:
            c_hm_f = flip_out["center_logits"][:, :, :, ::-1]
            c_vis_f = flip_out["center_kp_vis"][:, perm, :, ::-1]
            k_hm_f = flip_out["kp_logits"][:, perm, :, ::-1]

            b, _2k, hc, wc = orig_outputs["center_offsets"].shape
            c_stride_x = w_in / float(max(1, wc))
            _b, _2k2, hk, wk = orig_outputs["kp_offsets"].shape
            k_stride_x = w_in / float(max(1, wk))

            c_off_f = flip_out["center_offsets"][:, :, :, ::-1].reshape(b, k, 2, hc, wc)
            c_off_f = c_off_f[:, perm].copy()
            k_off_f = flip_out["kp_offsets"][:, :, :, ::-1].reshape(b, k, 2, hk, wk)
            k_off_f = k_off_f[:, perm].copy()

            if udp_align:
                c_delta = 1.0 / max(1.0, c_stride_x)
                k_delta = 1.0 / max(1.0, k_stride_x)
                out["center_logits"] = _blend_udp_flipped_heatmap_logits(
                    orig_outputs["center_logits"], c_hm_f, stride_x=c_stride_x
                )
                out["kp_logits"] = _blend_udp_flipped_heatmap_logits(
                    orig_outputs["kp_logits"], k_hm_f, stride_x=k_stride_x
                )
                c_vis_f = _shift_x_left_linear_np(c_vis_f, c_delta)
                # Shifting the reversed offset tensor to u = (W_g-1)-g-1/s_x cancels the -1/s_x term.
                c_off_f = _shift_x_left_linear_np(c_off_f, c_delta)
                c_off_f[:, :, 0] = -c_off_f[:, :, 0]
                k_off_f = _shift_x_left_linear_np(k_off_f, k_delta)
                k_off_f[:, :, 0] = -k_off_f[:, :, 0]
            else:
                out["center_logits"] = 0.5 * (orig_outputs["center_logits"] + c_hm_f)
                out["kp_logits"] = 0.5 * (orig_outputs["kp_logits"] + k_hm_f)
                c_off_f[:, :, 0] = -c_off_f[:, :, 0]
                k_off_f[:, :, 0] = -k_off_f[:, :, 0]

            c_off_f = c_off_f.reshape(b, 2 * k, hc, wc)
            k_off_f = k_off_f.reshape(b, 2 * k, hk, wk)

            out["center_offsets"] = 0.5 * (orig_outputs["center_offsets"] + c_off_f)
            out["center_kp_vis"] = 0.5 * (orig_outputs["center_kp_vis"] + c_vis_f)
            out["kp_offsets"] = 0.5 * (orig_outputs["kp_offsets"] + k_off_f)
            if "center_scale" in orig_outputs and "center_scale" in flip_out:
                c_sc_f = flip_out["center_scale"][:, :, :, ::-1]
                if udp_align:
                    c_sc_f = _shift_x_left_linear_np(c_sc_f, 1.0 / max(1.0, c_stride_x))
                out["center_scale"] = 0.5 * (orig_outputs["center_scale"] + c_sc_f)
        return out

    def _forward_numpy_batch(self, x_np: np.ndarray) -> Dict[str, np.ndarray]:
        if self.backend == "onnx":
            assert self._ort_session is not None
            raw_outs = self._ort_session.run(None, {"image": x_np})
            return {
                name: np.asarray(arr, dtype=np.float32)
                for name, arr in zip(self._ort_output_names, raw_outs)
            }

        import torch

        assert self._torch_model is not None and self._torch_device is not None
        with torch.inference_mode():
            x_t = torch.from_numpy(x_np)
            if getattr(self, "_use_channels_last", False):
                x_t = x_t.to(self._torch_device, memory_format=torch.channels_last)
            else:
                x_t = x_t.to(self._torch_device)
            out_t = self._torch_model(x_t)
            return {
                k: np.ascontiguousarray(v.detach().cpu().contiguous().numpy())
                for k, v in out_t.items()
            }

    def _decode_outputs_to_instances(
        self,
        outputs: Dict[str, np.ndarray],
        metas: Sequence[Tuple[float, float, float]],
        *,
        input_hw: Tuple[int, int],
    ) -> List[List[PoseInstance]]:
        batch_instances: List[List[PoseInstance]] = []
        if self.mode == "single":
            decoded = _decode_single_np(
                outputs,
                input_hw=input_hw,
                score_threshold=self.score_threshold,
                min_present_keypoints=1,
                subpixel_mode=self.subpixel_mode,
            )
            for kps_list, meta in zip(decoded, metas):
                if not kps_list:
                    batch_instances.append([])
                    continue
                xy = np.array([[p[0], p[1]] for p in kps_list], dtype=np.float32)
                xy_orig = unletterbox_keypoints(xy, meta)
                kp_dict: Dict[str, PosePoint] = {}
                valid_scores: List[float] = []
                for ki, kp_name in enumerate(self.keypoint_names):
                    px, py = float(xy_orig[ki, 0]), float(xy_orig[ki, 1])
                    sc = float(kps_list[ki][2])
                    if math.isfinite(px) and math.isfinite(py):
                        kp_dict[kp_name] = PosePoint(
                            x=px,
                            y=py,
                            score=sc,
                            visibility=int(KeypointVisibility.VISIBLE),
                        )
                        valid_scores.append(sc)
                if kp_dict:
                    batch_instances.append(
                        [
                            PoseInstance(
                                instance_name="mouse_1",
                                keypoints=kp_dict,
                                track_id=1,
                                score=float(np.mean(valid_scores)),
                                is_predicted=True,
                            )
                        ]
                    )
                else:
                    batch_instances.append([])
        else:
            decoded_multi = _decode_multi_np(
                outputs,
                input_hw=input_hw,
                center_threshold=self.center_threshold,
                kp_threshold=self.kp_threshold,
                snap_radius_px=self.snap_radius_px,
                max_instances=self.max_instances,
                nms_radius_px=self.nms_radius_px,
                claim_penalty=self.claim_penalty,
                use_kp_snap=self.use_kp_snap,
                exclusive_assignment=self.exclusive_assignment,
                pose_nms_oks=self.pose_nms_oks,
                subpixel_mode=self.subpixel_mode,
                adaptive_snap=self.predict_scale or (self.subpixel_mode == "dark"),
                rescore_alpha=self.pose_rescore_alpha,
            )
            for inst_dicts, meta in zip(decoded_multi, metas):
                out_insts: List[PoseInstance] = []
                for idx, item in enumerate(inst_dicts):
                    kps_list = item["keypoints"]
                    xy = np.array([[p[0], p[1]] for p in kps_list], dtype=np.float32)
                    xy_orig = unletterbox_keypoints(xy, meta)
                    kp_dict = {}
                    for ki, kp_name in enumerate(self.keypoint_names):
                        px, py = float(xy_orig[ki, 0]), float(xy_orig[ki, 1])
                        sc = float(kps_list[ki][2])
                        if math.isfinite(px) and math.isfinite(py):
                            kp_dict[kp_name] = PosePoint(
                                x=px,
                                y=py,
                                score=sc,
                                visibility=int(KeypointVisibility.VISIBLE),
                            )
                    if kp_dict:
                        out_insts.append(
                            PoseInstance(
                                instance_name=f"mouse_{idx + 1}",
                                keypoints=kp_dict,
                                track_id=idx + 1,
                                score=float(item["score"]),
                                is_predicted=True,
                            )
                        )
                batch_instances.append(out_insts)
        return batch_instances

    def _predict_single_scale_batch_rgb(
        self,
        images_rgb: Sequence[np.ndarray],
        *,
        scale: float = 1.0,
    ) -> List[List[PoseInstance]]:
        """Run batched inference at a single relative scale factor.

        - On PyTorch (100% fully convolutional FastPoseNet), ``scale != 1.0`` directly
          resizes the network input to ``(round16(scale*H), round16(scale*W))``.
        - On static-shape ONNX models, ``scale < 1.0`` renders a centered downscaled
          canvas inside ``input_size`` (zoom-out) and ``scale > 1.0`` evaluates a 2x2
          overlapping zoomed tile grid projected cleanly back to original coordinates.
        """
        s_val = max(0.25, float(scale))
        empty_kps = np.zeros((0, len(self.keypoint_names), 3), dtype=np.float32)

        if abs(s_val - 1.0) <= 1e-3:
            target_hw = self.input_size
            x_np, metas = letterbox_and_normalize_batch_rgb(
                images_rgb, target_hw, preprocess_mode=self.preprocess_mode
            )
            outputs = self._forward_numpy_batch(x_np)
            if self.flip_tta:
                outputs = self._blend_flip_tta(x_np, outputs)
            return self._decode_outputs_to_instances(outputs, metas, input_hw=target_hw)

        if self.backend == "torch":
            sh = max(64, min(1024, int(round(self.input_size[0] * s_val / 16.0)) * 16))
            sw = max(64, min(1024, int(round(self.input_size[1] * s_val / 16.0)) * 16))
            target_hw = (sh, sw)
            x_np, metas = letterbox_and_normalize_batch_rgb(
                images_rgb, target_hw, preprocess_mode=self.preprocess_mode
            )
            outputs = self._forward_numpy_batch(x_np)
            if self.flip_tta:
                outputs = self._blend_flip_tta(x_np, outputs)
            return self._decode_outputs_to_instances(outputs, metas, input_hw=target_hw)

        # Static-shape ONNX path:
        th, tw = self.input_size
        if s_val < 1.0:
            inner_h = max(32, int(round(th * s_val)))
            inner_w = max(32, int(round(tw * s_val)))
            pad_top = (th - inner_h) // 2
            pad_left = (tw - inner_w) // 2
            tensors = []
            metas = []
            for img in images_rgb:
                lb_in, _k, (sc_in, px_in, py_in) = letterbox_image_and_keypoints(
                    img, empty_kps, (inner_h, inner_w)
                )
                canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
                canvas[pad_top : pad_top + inner_h, pad_left : pad_left + inner_w] = (
                    lb_in
                )
                tensors.append(
                    normalize_rgb_to_chw(canvas, preprocess_mode=self.preprocess_mode)
                )
                metas.append((sc_in, px_in + float(pad_left), py_in + float(pad_top)))
            x_np = np.stack(tensors, axis=0).astype(np.float32, copy=False)
            outputs = self._forward_numpy_batch(x_np)
            if self.flip_tta:
                outputs = self._blend_flip_tta(x_np, outputs)
            return self._decode_outputs_to_instances(
                outputs, metas, input_hw=self.input_size
            )

        # Static-shape ONNX zoom-in (s_val > 1.0): 2x2 overlapping tiles projected back.
        tile_frac = max(0.5, min(0.95, 1.0 / s_val))
        merged_batch: List[List[PoseInstance]] = []
        for img in images_rgb:
            oh, ow = int(img.shape[0]), int(img.shape[1])
            crop_h = max(32, int(round(oh * tile_frac)))
            crop_w = max(32, int(round(ow * tile_frac)))
            y_starts = [0, max(0, oh - crop_h)]
            x_starts = [0, max(0, ow - crop_w)]
            tiles: List[np.ndarray] = []
            offsets: List[Tuple[int, int]] = []
            for ys in y_starts:
                for xs in x_starts:
                    tiles.append(img[ys : ys + crop_h, xs : xs + crop_w])
                    offsets.append((xs, ys))
            tile_preds = self._predict_single_scale_batch_rgb(tiles, scale=1.0)
            cand_insts: List[PoseInstance] = []
            for (ox, oy), insts in zip(offsets, tile_preds):
                for inst in insts:
                    shifted_kps = {
                        kn: PosePoint(
                            x=float(pt.x) + float(ox),
                            y=float(pt.y) + float(oy),
                            score=pt.score,
                            visibility=pt.visibility,
                        )
                        for kn, pt in inst.keypoints.items()
                        if pt.is_valid
                    }
                    if shifted_kps:
                        cand_insts.append(
                            PoseInstance(
                                instance_name=inst.instance_name,
                                keypoints=shifted_kps,
                                track_id=inst.track_id,
                                score=inst.score,
                                is_predicted=True,
                            )
                        )
            cand_insts.sort(key=lambda inst: float(inst.score or 0.0), reverse=True)
            if self.mode == "single":
                merged_batch.append(cand_insts[:1])
            else:
                kept: List[PoseInstance] = []
                for cand in cand_insts:
                    cand_tuple = [
                        (
                            float(cand.keypoints[kn].x),
                            float(cand.keypoints[kn].y),
                            float(cand.keypoints[kn].score or 1.0),
                        )
                        if kn in cand.keypoints
                        else (float("nan"), float("nan"), 0.0)
                        for kn in self.keypoint_names
                    ]
                    is_dup = False
                    for prev in kept:
                        prev_tuple = [
                            (
                                float(prev.keypoints[kn].x),
                                float(prev.keypoints[kn].y),
                                float(prev.keypoints[kn].score or 1.0),
                            )
                            if kn in prev.keypoints
                            else (float("nan"), float("nan"), 0.0)
                            for kn in self.keypoint_names
                        ]
                        if _pose_pair_oks_input_space(cand_tuple, prev_tuple) >= max(
                            0.55, float(self.pose_nms_oks) - 0.1
                        ):
                            is_dup = True
                            break
                    if not is_dup:
                        kept.append(cand)
                        if len(kept) >= int(self.max_instances):
                            break
                merged_batch.append(kept)
        return merged_batch

    def _aggregate_spatial_pyramid_frame(
        self,
        scale_preds: Sequence[List[PoseInstance]],
    ) -> List[PoseInstance]:
        """Aggregate multi-scale predictions via SuperAnimal confidence + cosine-similarity median."""
        non_empty = [insts for insts in scale_preds if insts]
        if not non_empty:
            return []
        if len(non_empty) == 1:
            return list(non_empty[0])

        def _merge_instance_cluster(cluster: Sequence[PoseInstance]) -> PoseInstance:
            if len(cluster) == 1:
                return cluster[0]
            # 1. Compute preliminary per-keypoint median across scales (confidence filtered).
            med_xy: Dict[str, Tuple[float, float]] = {}
            for kn in self.keypoint_names:
                xs: List[float] = []
                ys: List[float] = []
                for inst in cluster:
                    pt = inst.keypoints.get(kn)
                    if pt is None or not pt.is_valid:
                        continue
                    sc = float(pt.score) if pt.score is not None else 1.0
                    if sc >= float(self.pyramid_conf_threshold):
                        xs.append(float(pt.x))
                        ys.append(float(pt.y))
                if xs:
                    med_xy[kn] = (float(np.median(xs)), float(np.median(ys)))

            # 2. Filter outlier scales using centered pose-vector cosine similarity vs median pose.
            kept_insts: List[PoseInstance] = []
            if len(med_xy) >= 3:
                med_kps = list(med_xy.keys())
                m_arr = np.array([med_xy[kn] for kn in med_kps], dtype=np.float64)
                m_vec = (m_arr - m_arr.mean(axis=0, keepdims=True)).reshape(-1)
                m_norm = float(np.linalg.norm(m_vec))
                for inst in cluster:
                    shared = [
                        kn
                        for kn in med_kps
                        if kn in inst.keypoints and inst.keypoints[kn].is_valid
                    ]
                    if len(shared) < 3 or m_norm < 1e-6:
                        kept_insts.append(inst)
                        continue
                    idx_s = [med_kps.index(kn) for kn in shared]
                    p_arr = np.array(
                        [
                            (float(inst.keypoints[kn].x), float(inst.keypoints[kn].y))
                            for kn in shared
                        ],
                        dtype=np.float64,
                    )
                    m_sub = m_arr[idx_s]
                    p_v = (p_arr - p_arr.mean(axis=0, keepdims=True)).reshape(-1)
                    m_v = (m_sub - m_sub.mean(axis=0, keepdims=True)).reshape(-1)
                    denom = float(np.linalg.norm(p_v) * np.linalg.norm(m_v))
                    cos_sim = float(np.dot(p_v, m_v) / denom) if denom > 1e-6 else 1.0
                    if cos_sim >= float(self.pyramid_cosine_threshold):
                        kept_insts.append(inst)
            if not kept_insts:
                kept_insts = list(cluster)

            # 3. Final per-keypoint median over filtered scales (fallback to unfiltered if needed).
            final_kps: Dict[str, PosePoint] = {}
            all_sc: List[float] = []
            for kn in self.keypoint_names:
                cands = [
                    inst.keypoints[kn]
                    for inst in kept_insts
                    if kn in inst.keypoints
                    and inst.keypoints[kn].is_valid
                    and float(inst.keypoints[kn].score or 1.0)
                    >= float(self.pyramid_conf_threshold)
                ]
                if not cands:
                    cands = [
                        inst.keypoints[kn]
                        for inst in kept_insts
                        if kn in inst.keypoints and inst.keypoints[kn].is_valid
                    ]
                if not cands:
                    continue
                fx = float(np.median([float(p.x) for p in cands]))
                fy = float(np.median([float(p.y) for p in cands]))
                fsc = float(np.max([float(p.score or 1.0) for p in cands]))
                final_kps[kn] = PosePoint(
                    x=fx,
                    y=fy,
                    score=fsc,
                    visibility=int(KeypointVisibility.VISIBLE),
                )
                all_sc.append(fsc)
            best_ref = max(kept_insts, key=lambda inst: float(inst.score or 0.0))
            return PoseInstance(
                instance_name=best_ref.instance_name,
                keypoints=final_kps,
                track_id=best_ref.track_id,
                score=float(np.mean(all_sc)) if all_sc else best_ref.score,
                is_predicted=True,
            )

        if self.mode == "single":
            return [_merge_instance_cluster([insts[0] for insts in non_empty])]

        # Multi-animal: anchor on scale with highest summed instance score, match others via Hungarian.
        anchor_idx = max(
            range(len(non_empty)),
            key=lambda i: sum(float(inst.score or 0.0) for inst in non_empty[i]),
        )
        clusters: List[List[PoseInstance]] = [[inst] for inst in non_empty[anchor_idx]]
        for si, insts in enumerate(non_empty):
            if si == anchor_idx or not insts:
                continue
            cost: List[List[Optional[float]]] = [
                [None] * len(insts) for _ in range(len(clusters))
            ]
            for ci, cl in enumerate(clusters):
                ref = cl[0]
                for pi, cand in enumerate(insts):
                    ds = [
                        math.hypot(
                            float(ref.keypoints[kn].x) - float(cand.keypoints[kn].x),
                            float(ref.keypoints[kn].y) - float(cand.keypoints[kn].y),
                        )
                        for kn in self.keypoint_names
                        if kn in ref.keypoints
                        and kn in cand.keypoints
                        and ref.keypoints[kn].is_valid
                        and cand.keypoints[kn].is_valid
                    ]
                    if ds:
                        cost[ci][pi] = float(np.mean(ds))
            for ci, pi in solve_linear_assignment(cost):
                d_val = cost[ci][pi]
                if d_val is not None and d_val <= 120.0:
                    clusters[ci].append(insts[pi])

        out: List[PoseInstance] = []
        for idx, cl in enumerate(clusters):
            merged = _merge_instance_cluster(cl)
            out.append(
                PoseInstance(
                    instance_name=f"mouse_{idx + 1}",
                    keypoints=merged.keypoints,
                    track_id=idx + 1,
                    score=merged.score,
                    is_predicted=True,
                )
            )
        return out

    def calibrate_optimal_scale(
        self,
        sample_images_rgb: Sequence[np.ndarray],
        *,
        scales: Sequence[float] = (0.65, 0.85, 1.0, 1.25, 1.5),
        lock_scale: bool = True,
    ) -> Dict[str, Any]:
        """One-shot unsupervised spatial-scale auto-calibration on sample OOD frames.

        Probes each candidate scale, scores each scale by mean high-confidence keypoint
        likelihood and agreement with the cross-scale median pose, and optionally locks
        ``self.inference_scale`` to the optimal scale so subsequent video frames run at
        full single-pass O(1) speed.
        """
        imgs = list(sample_images_rgb)
        scale_list = [float(s) for s in scales if float(s) > 0.0]
        if not imgs or not scale_list:
            return {"best_scale": float(self.inference_scale), "per_scale": {}}

        per_scale_preds: Dict[float, List[List[PoseInstance]]] = {}
        for s_val in scale_list:
            per_scale_preds[s_val] = self._predict_single_scale_batch_rgb(
                imgs, scale=s_val
            )

        # Build cross-scale consensus reference per frame to penalize hallucinated outliers.
        consensus = [
            self._aggregate_spatial_pyramid_frame(
                [per_scale_preds[s_val][fi] for s_val in scale_list]
            )
            for fi in range(len(imgs))
        ]

        per_scale_stats: Dict[str, Dict[str, float]] = {}
        best_scale = scale_list[0]
        best_obj = -1e9
        for s_val in scale_list:
            kp_scores: List[float] = []
            det_frames = 0
            agree_sims: List[float] = []
            for fi, insts in enumerate(per_scale_preds[s_val]):
                if not insts:
                    continue
                det_frames += 1
                for inst in insts:
                    for pt in inst.keypoints.values():
                        if pt.is_valid:
                            kp_scores.append(float(pt.score or 0.0))
                if consensus[fi]:
                    refs = consensus[fi]
                    pair_dists: List[Tuple[float, int, int]] = []
                    for r_idx, ref in enumerate(refs):
                        for c_idx, cand in enumerate(insts):
                            shared = [
                                kn
                                for kn in self.keypoint_names
                                if kn in ref.keypoints
                                and kn in cand.keypoints
                                and ref.keypoints[kn].is_valid
                                and cand.keypoints[kn].is_valid
                            ]
                            if not shared:
                                continue
                            d_mean = float(
                                np.mean(
                                    [
                                        math.hypot(
                                            float(ref.keypoints[kn].x)
                                            - float(cand.keypoints[kn].x),
                                            float(ref.keypoints[kn].y)
                                            - float(cand.keypoints[kn].y),
                                        )
                                        for kn in shared
                                    ]
                                )
                            )
                            pair_dists.append((d_mean, r_idx, c_idx))
                    pair_dists.sort(key=lambda item: item[0])
                    used_refs: set[int] = set()
                    used_cands: set[int] = set()
                    for d_mean, r_idx, c_idx in pair_dists:
                        if r_idx in used_refs or c_idx in used_cands:
                            continue
                        used_refs.add(r_idx)
                        used_cands.add(c_idx)
                        agree_sims.append(math.exp(-d_mean / 40.0))

            mean_conf = float(np.mean(kp_scores)) if kp_scores else 0.0
            det_rate = float(det_frames) / float(len(imgs))
            mean_agree = float(np.mean(agree_sims)) if agree_sims else 0.5
            obj = det_rate * mean_conf * (0.5 + 0.5 * mean_agree)
            per_scale_stats[f"{s_val:.2f}"] = {
                "objective": round(obj, 4),
                "mean_conf": round(mean_conf, 4),
                "detect_rate": round(det_rate, 4),
                "consensus_agreement": round(mean_agree, 4),
            }
            if obj > best_obj:
                best_obj = obj
                best_scale = s_val

        if lock_scale:
            self.inference_scale = float(best_scale)
        return {
            "best_scale": float(best_scale),
            "best_objective": round(float(best_obj), 4),
            "per_scale": per_scale_stats,
        }

    def predict_batch_rgb(
        self,
        images_rgb: Sequence[np.ndarray],
    ) -> List[List[PoseInstance]]:
        """Run batched pose inference on a list of uint8 RGB images."""
        if not images_rgb:
            return []
        if len(self.spatial_pyramid_scales) >= 2:
            all_scale_preds = [
                self._predict_single_scale_batch_rgb(images_rgb, scale=s_val)
                for s_val in self.spatial_pyramid_scales
            ]
            return [
                self._aggregate_spatial_pyramid_frame(
                    [sp[fi] for sp in all_scale_preds]
                )
                for fi in range(len(images_rgb))
            ]
        eff_scale = (
            self.spatial_pyramid_scales[0]
            if len(self.spatial_pyramid_scales) == 1
            else self.inference_scale
        )
        return self._predict_single_scale_batch_rgb(images_rgb, scale=eff_scale)

    def predict_image(self, image: str | Path | np.ndarray) -> List[PoseInstance]:
        if isinstance(image, (str, Path)):
            bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Unable to read image: {image}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            rgb = image
        return self.predict_batch_rgb([rgb])[0]

    def predict_samples(
        self,
        samples: Sequence[PoseSample],
        *,
        batch_size: int = 8,
    ) -> Tuple[PoseDataset, Dict[str, float]]:
        """Run inference over ``PoseSample`` items and return ``(PoseDataset, timing_dict)``."""
        rgbs: List[np.ndarray] = []
        for s in samples:
            if s.image_rgb is not None:
                rgbs.append(s.image_rgb)
            elif s.image_path is not None:
                bgr = cv2.imread(str(s.image_path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError(f"Unable to read image: {s.image_path}")
                rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            else:
                raise ValueError("PoseSample missing both image_rgb and image_path.")

        # Warmup 1 step for accurate latency measurement.
        if rgbs:
            _ = self.predict_batch_rgb(rgbs[:1])
        self._sync_backend()

        bs = max(1, int(batch_size))
        all_preds: List[List[PoseInstance]] = []
        t0 = time.perf_counter()
        for start in range(0, len(rgbs), bs):
            all_preds.extend(self.predict_batch_rgb(rgbs[start : start + bs]))
        self._sync_backend()
        elapsed = max(1e-9, time.perf_counter() - t0)

        frames: List[PoseFrame] = []
        for sample, insts, rgb in zip(samples, all_preds, rgbs):
            frames.append(
                PoseFrame(
                    frame_index=int(sample.frame_index),
                    instances=insts,
                    image_path=sample.image_path.name if sample.image_path else "",
                    image_width=int(rgb.shape[1]),
                    image_height=int(rgb.shape[0]),
                    source_image_path=str(sample.image_path)
                    if sample.image_path
                    else None,
                )
            )
        ds = PoseDataset(
            frames=frames,
            keypoints=list(self.keypoint_names),
            edges=list(self.schema.base_edges()),
            symmetry_pairs=list(self.schema.symmetry_pairs),
            multi_animal=(self.mode == "multi"),
            source_format="fastpose_pred",
        )
        timing = {
            "num_frames": float(len(rgbs)),
            "total_seconds": float(elapsed),
            "ms_per_frame": float(1000.0 * elapsed / max(1, len(rgbs))),
            "fps": float(len(rgbs) / elapsed),
            "batch_size": float(bs),
        }
        return ds, timing

    def _build_labelme_payload(
        self,
        *,
        image_name: str,
        width: int,
        height: int,
        instances: Sequence[PoseInstance],
    ) -> Dict[str, Any]:
        shapes: List[Dict[str, Any]] = []
        multi = self.mode == "multi" or len(instances) > 1
        for i_idx, inst in enumerate(instances):
            for kp_name, pt in inst.keypoints.items():
                lbl = f"{inst.instance_name}_{kp_name}" if multi else kp_name
                shapes.append(
                    {
                        "label": lbl,
                        "points": [[round(float(pt.x), 3), round(float(pt.y), 3)]],
                        "group_id": int(inst.track_id)
                        if (multi and inst.track_id is not None)
                        else (i_idx + 1 if multi else None),
                        "shape_type": "point",
                        "flags": {"kp_visible": True},
                        "score": round(float(pt.score), 4)
                        if pt.score is not None
                        else None,
                    }
                )
        flags: Dict[str, bool] = {}
        return {
            "version": "5.0.0",
            "flags": flags,
            "shapes": shapes,
            "imagePath": image_name,
            "imageData": None,
            "imageHeight": int(height),
            "imageWidth": int(width),
        }

    def _write_labelme_frame(
        self,
        out_json: Path,
        *,
        image_name: str,
        width: int,
        height: int,
        instances: Sequence[PoseInstance],
    ) -> Dict[str, Any]:
        payload = self._build_labelme_payload(
            image_name=image_name,
            width=width,
            height=height,
            instances=instances,
        )
        atomic_write_json(out_json, payload, indent=2, ensure_ascii=True)
        return payload

    def predict_directory(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        *,
        batch_size: int = 8,
        progress_callback: Optional[
            Callable[[int, int, Dict[str, float]], None]
        ] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Run batched inference over a folder of images and write LabelMe JSONs."""
        in_dir = Path(input_dir).expanduser().resolve()
        out_dir = Path(output_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        self.schema.save(out_dir / "pose_schema.json")

        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        image_paths = sorted(
            p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in exts
        )
        bs = max(1, int(batch_size))
        total = len(image_paths)
        processed = 0
        was_cancelled = False
        t0 = time.perf_counter()

        for start in range(0, total, bs):
            if cancel_event is not None and cancel_event.is_set():
                was_cancelled = True
                break
            chunk_paths = image_paths[start : start + bs]
            rgbs: List[np.ndarray] = []
            for p in chunk_paths:
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError(f"Unable to read image: {p}")
                rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            preds = self.predict_batch_rgb(rgbs)
            for p, rgb, insts in zip(chunk_paths, rgbs, preds):
                self._write_labelme_frame(
                    out_dir / f"{p.stem}.json",
                    image_name=p.name,
                    width=int(rgb.shape[1]),
                    height=int(rgb.shape[0]),
                    instances=insts,
                )
            processed += len(chunk_paths)
            if progress_callback is not None:
                dt = max(1e-9, time.perf_counter() - t0)
                progress_callback(
                    processed,
                    total,
                    {"fps": float(processed / dt), "elapsed_s": float(dt)},
                )

        self._sync_backend()
        elapsed = max(1e-9, time.perf_counter() - t0)
        return {
            "input_dir": str(in_dir),
            "output_dir": str(out_dir),
            "frames_processed": processed,
            "total_frames": total,
            "cancelled": was_cancelled,
            "backend": self.backend,
            "num_frames": float(processed),
            "total_seconds": float(elapsed),
            "ms_per_frame": float(1000.0 * elapsed / max(1, processed)),
            "fps": float(processed / elapsed),
            "batch_size": float(bs),
        }

    def predict_video(
        self,
        video_path: str | Path,
        output_dir: str | Path,
        *,
        batch_size: int = 8,
        max_frames: Optional[int] = None,
        temporal_smooth: bool = False,
        confidence_weighted: bool = False,
        viterbi_heading: bool = False,
        appearance_reid: bool = False,
        max_animals: Optional[int] = None,
        save_ndjson: bool = False,
        save_tracking_csv: bool = False,
        progress_callback: Optional[
            Callable[[int, int, Dict[str, float]], None]
        ] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Run batched inference on a video and write per-frame LabelMe JSONs."""
        vpath = Path(video_path).expanduser().resolve()
        if not vpath.is_file():
            raise FileNotFoundError(f"Video file not found: {vpath}")
        out_dir = Path(output_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        self.schema.save(out_dir / "pose_schema.json")

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {vpath}")

        vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not math.isfinite(vid_fps) or vid_fps <= 0.0:
            vid_fps = 30.0
        raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        est_total = (
            min(raw_total, int(max_frames))
            if (raw_total > 0 and max_frames is not None)
            else (int(max_frames) if max_frames is not None else raw_total)
        )
        stem = vpath.stem
        bs = max(1, int(batch_size))
        buf_rgb: List[np.ndarray] = []
        buf_idx: List[int] = []
        collected_frames: List[PoseFrame] = []
        frame_embeddings: Dict[int, List[Optional[np.ndarray]]] = {}
        ndjson_lines: List[str] = []
        tracking_rows: List[Tuple[int, float, float, str, int, float]] = []
        need_buffer_all = bool(
            temporal_smooth
            or appearance_reid
            or viterbi_heading
            or (max_animals is not None)
        )
        schema_edges = list(self.schema.base_edges())
        extract_app_fn = None
        if appearance_reid:
            from annolid.pose.temporal import extract_pose_appearance_features

            extract_app_fn = extract_pose_appearance_features
        total_frames = 0
        was_cancelled = False
        t0 = time.perf_counter()

        def _record_extras(
            f_i: int,
            payload: Dict[str, Any],
            instances: Sequence[PoseInstance],
        ) -> None:
            if save_ndjson:
                rec = {
                    "frame": int(f_i),
                    "imagePath": payload["imagePath"],
                    "imageHeight": payload["imageHeight"],
                    "imageWidth": payload["imageWidth"],
                    "flags": payload["flags"],
                    "shapes": payload["shapes"],
                }
                ndjson_lines.append(json.dumps(rec, ensure_ascii=True))
            if save_tracking_csv:
                for i_idx, inst in enumerate(instances):
                    pts = [
                        (float(pt.x), float(pt.y))
                        for pt in inst.keypoints.values()
                        if pt.is_valid
                    ]
                    if not pts:
                        continue
                    cx = sum(p[0] for p in pts) / float(len(pts))
                    cy = sum(p[1] for p in pts) / float(len(pts))
                    tid = (
                        int(inst.track_id) if inst.track_id is not None else (i_idx + 1)
                    )
                    sc = float(inst.score) if inst.score is not None else 1.0
                    tracking_rows.append(
                        (
                            int(f_i),
                            round(cx, 3),
                            round(cy, 3),
                            str(inst.instance_name or f"track_{tid}"),
                            tid,
                            round(sc, 4),
                        )
                    )

        def _flush() -> None:
            if not buf_rgb:
                return
            preds = self.predict_batch_rgb(buf_rgb)
            for f_i, rgb, insts in zip(buf_idx, buf_rgb, preds):
                if extract_app_fn is not None:
                    frame_embeddings[int(f_i)] = extract_app_fn(
                        rgb, insts, edges=schema_edges
                    )
                if need_buffer_all:
                    collected_frames.append(
                        PoseFrame(
                            frame_index=int(f_i),
                            instances=insts,
                            image_path=f"{stem}_{f_i:09d}.png",
                            image_width=int(rgb.shape[1]),
                            image_height=int(rgb.shape[0]),
                            video_name=stem,
                        )
                    )
                else:
                    payload = self._write_labelme_frame(
                        out_dir / f"{stem}_{f_i:09d}.json",
                        image_name=f"{stem}_{f_i:09d}.png",
                        width=int(rgb.shape[1]),
                        height=int(rgb.shape[0]),
                        instances=insts,
                    )
                    _record_extras(f_i, payload, insts)
            buf_rgb.clear()
            buf_idx.clear()
            if progress_callback is not None:
                dt = max(1e-9, time.perf_counter() - t0)
                progress_callback(
                    total_frames,
                    est_total,
                    {"fps": float(total_frames / dt), "elapsed_s": float(dt)},
                )

        try:
            f_idx = 0
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    was_cancelled = True
                    break
                if max_frames is not None and f_idx >= int(max_frames):
                    break
                ret, bgr = cap.read()
                if not ret or bgr is None:
                    break
                buf_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                buf_idx.append(f_idx)
                f_idx += 1
                total_frames += 1
                if len(buf_rgb) >= bs:
                    _flush()
            _flush()
        finally:
            cap.release()

        if need_buffer_all and collected_frames:
            from annolid.pose.temporal import (
                correct_pose_heading_flips_viterbi,
                link_pose_tracks_hungarian,
                smooth_pose_dataset_temporal,
            )

            raw_ds = PoseDataset(
                frames=collected_frames,
                keypoints=list(self.keypoint_names),
                edges=schema_edges,
                symmetry_pairs=list(self.schema.symmetry_pairs),
                multi_animal=(self.mode == "multi"),
                source_format="fastpose_video",
            )
            if temporal_smooth:
                sm_ds = smooth_pose_dataset_temporal(
                    raw_ds,
                    fps=vid_fps,
                    viterbi_heading=bool(viterbi_heading),
                    confidence_weighted=bool(confidence_weighted),
                    frame_embeddings=frame_embeddings if appearance_reid else None,
                    max_animals=max_animals,
                )
            else:
                sm_ds = link_pose_tracks_hungarian(
                    raw_ds,
                    frame_embeddings=frame_embeddings if appearance_reid else None,
                    max_animals=max_animals,
                )
                if viterbi_heading:
                    sm_ds = correct_pose_heading_flips_viterbi(sm_ds)
            for fr in sm_ds.frames:
                payload = self._write_labelme_frame(
                    out_dir / f"{stem}_{int(fr.frame_index):09d}.json",
                    image_name=f"{stem}_{int(fr.frame_index):09d}.png",
                    width=int(fr.image_width or 0),
                    height=int(fr.image_height or 0),
                    instances=fr.instances,
                )
                _record_extras(int(fr.frame_index), payload, fr.instances)

        ndjson_path: Optional[Path] = None
        if save_ndjson:
            ndjson_path = out_dir / f"{stem}_annotations.ndjson"
            atomic_write_text(
                ndjson_path,
                "\n".join(ndjson_lines) + ("\n" if ndjson_lines else ""),
                encoding="utf-8",
            )

        tracking_csv_path: Optional[Path] = None
        if save_tracking_csv:
            tracking_csv_path = out_dir / f"{stem}_tracking.csv"
            import io as _io

            buf_csv = _io.StringIO()
            writer = csv.writer(buf_csv)
            writer.writerow(
                ["frame_number", "cx", "cy", "instance_name", "track_id", "score"]
            )
            writer.writerows(tracking_rows)
            atomic_write_text(tracking_csv_path, buf_csv.getvalue(), encoding="utf-8")

        elapsed = max(1e-9, time.perf_counter() - t0)
        return {
            "video_path": str(vpath),
            "output_dir": str(out_dir),
            "frames_processed": total_frames,
            "video_fps": float(vid_fps),
            "cancelled": was_cancelled,
            "backend": self.backend,
            "temporal_smooth": bool(temporal_smooth),
            "confidence_weighted": bool(confidence_weighted),
            "viterbi_heading": bool(viterbi_heading),
            "appearance_reid": bool(appearance_reid),
            "max_animals": int(max_animals) if max_animals is not None else None,
            "ndjson_path": str(ndjson_path) if ndjson_path is not None else None,
            "tracking_csv_path": (
                str(tracking_csv_path) if tracking_csv_path is not None else None
            ),
            "total_seconds": float(elapsed),
            "ms_per_frame": float(1000.0 * elapsed / max(1, total_frames)),
            "fps": float(total_frames / elapsed),
        }
