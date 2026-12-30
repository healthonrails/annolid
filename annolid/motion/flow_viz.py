# Flow visualization code used from https://github.com/tomrunia/OpticalFlow_Visualization


# MIT License
#
# Copyright (c) 2018 Tom Runia
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to conditions.
#
# Author: Tom Runia
# Date Created: 2018-08-03

import numpy as np

_COLORWHEEL_CACHE = None


def _build_colorwheel():
    RY = 15
    YG = 6
    GC = 4
    CB = 11
    BM = 13
    MR = 6

    ncols = RY + YG + GC + CB + BM + MR
    colorwheel = np.zeros((ncols, 3), dtype=np.float32)
    col = 0

    # RY
    colorwheel[0:RY, 0] = 255
    colorwheel[0:RY, 1] = np.floor(255 * np.arange(0, RY) / RY)
    col = col + RY
    # YG
    colorwheel[col : col + YG, 0] = 255 - np.floor(255 * np.arange(0, YG) / YG)
    colorwheel[col : col + YG, 1] = 255
    col = col + YG
    # GC
    colorwheel[col : col + GC, 1] = 255
    colorwheel[col : col + GC, 2] = np.floor(255 * np.arange(0, GC) / GC)
    col = col + GC
    # CB
    colorwheel[col : col + CB, 1] = 255 - np.floor(255 * np.arange(CB) / CB)
    colorwheel[col : col + CB, 2] = 255
    col = col + CB
    # BM
    colorwheel[col : col + BM, 2] = 255
    colorwheel[col : col + BM, 0] = np.floor(255 * np.arange(0, BM) / BM)
    col = col + BM
    # MR
    colorwheel[col : col + MR, 2] = 255 - np.floor(255 * np.arange(MR) / MR)
    colorwheel[col : col + MR, 0] = 255
    return colorwheel


def _get_cached_colorwheel():
    global _COLORWHEEL_CACHE
    if _COLORWHEEL_CACHE is None:
        _COLORWHEEL_CACHE = _build_colorwheel()
    return _COLORWHEEL_CACHE


def make_colorwheel():
    """
    Generates a color wheel for optical flow visualization as presented in:
        Baker et al. "A Database and Evaluation Methodology for Optical Flow" (ICCV, 2007)
        URL: http://vision.middlebury.edu/flow/flowEval-iccv07.pdf

    Code follows the original C++ source code of Daniel Scharstein.
    Code follows the the Matlab source code of Deqing Sun.

    Returns:
        np.ndarray: Color wheel
    """
    return _get_cached_colorwheel().copy()


def flow_uv_to_colors(u, v, convert_to_bgr=False):
    """
    Applies the flow color wheel to (possibly clipped) flow components u and v.

    According to the C++ source code of Daniel Scharstein
    According to the Matlab source code of Deqing Sun

    Args:
        u (np.ndarray): Input horizontal flow of shape [H,W]
        v (np.ndarray): Input vertical flow of shape [H,W]
        convert_to_bgr (bool, optional): Convert output image to BGR. Defaults to False.

    Returns:
        np.ndarray: Flow visualization image of shape [H,W,3]
    """
    u = np.nan_to_num(np.asarray(u, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    v = np.nan_to_num(np.asarray(v, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if u.ndim != 2 or v.ndim != 2 or u.shape != v.shape:
        raise ValueError(
            f"Expected 2D u and v arrays with matching shapes, got {u.shape} and {v.shape}"
        )

    flow_image = np.empty((u.shape[0], u.shape[1], 3), np.uint8)
    if u.size == 0:
        return flow_image
    colorwheel = _get_cached_colorwheel()  # shape [55x3]
    ncols = colorwheel.shape[0]
    rad = np.hypot(u, v)
    a = np.arctan2(-v, -u) / np.pi
    fk = (a + 1.0) * 0.5 * (ncols - 1)
    k0 = np.clip(np.floor(fk).astype(np.int32), 0, ncols - 1)
    k1 = k0 + 1
    k1[k1 == ncols] = 0
    f = fk - k0
    one_minus_f = 1.0 - f
    in_range = rad <= 1.0
    for i in range(3):
        tmp = colorwheel[:, i] * (1.0 / 255.0)
        col = one_minus_f * tmp[k0] + f * tmp[k1]
        col = np.where(in_range, 1.0 - rad * (1.0 - col), col * 0.75)
        # Note the 2-i => BGR instead of RGB
        ch_idx = 2 - i if convert_to_bgr else i
        flow_image[:, :, ch_idx] = np.clip(np.floor(255.0 * col), 0.0, 255.0).astype(
            np.uint8
        )
    return flow_image


def flow_to_image(flow_uv, clip_flow=None, convert_to_bgr=False, *, max_mag=None):
    """
    Expects a two dimensional flow image of shape ``(H, W, 2)``.

    Args:
        flow_uv (np.ndarray): Flow UV image of shape ``[H, W, 2]``
        clip_flow (float, optional): Symmetric clip bound for flow components. Defaults to None.
        convert_to_bgr (bool, optional): Convert output image to BGR. Defaults to False.
        max_mag (float, optional): Explicit magnitude normalization bound (overrides max radius).

    Returns:
        np.ndarray: Flow visualization image of shape ``[H, W, 3]``
    """
    flow_uv = np.asarray(flow_uv, dtype=np.float32)
    if flow_uv.ndim != 3:
        raise ValueError(
            f"Input flow must have three dimensions (H, W, 2), got shape {flow_uv.shape}"
        )
    if flow_uv.shape[2] != 2:
        raise ValueError(
            f"Input flow must have shape (H, W, 2), got shape {flow_uv.shape}"
        )
    flow_uv = np.nan_to_num(flow_uv, nan=0.0, posinf=0.0, neginf=0.0)
    if clip_flow is not None:
        clip_val = float(clip_flow)
        if np.isfinite(clip_val):
            bound = abs(clip_val)
            flow_uv = np.clip(flow_uv, -bound, bound)
    u = flow_uv[:, :, 0]
    v = flow_uv[:, :, 1]
    if max_mag is not None and np.isfinite(float(max_mag)) and float(max_mag) > 0.0:
        rad_max = float(max_mag)
    else:
        # Compute radius in float64 to avoid float32 overflow on large finite vectors (e.g. 1e38).
        rad64 = np.hypot(u.astype(np.float64), v.astype(np.float64))
        rad_max = float(np.max(rad64)) if rad64.size else 0.0
        if not np.isfinite(rad_max):
            rad_max = 0.0
    epsilon = 1e-5
    inv_scale = 1.0 / (rad_max + epsilon)
    u_norm = (u.astype(np.float64) * inv_scale).astype(np.float32)
    v_norm = (v.astype(np.float64) * inv_scale).astype(np.float32)
    return flow_uv_to_colors(u_norm, v_norm, convert_to_bgr)


def make_colorwheel_legend(
    size: int = 128,
    *,
    mode: str = "colorwheel",
    as_rgba: bool = False,
    convert_to_bgr: bool = False,
    background: int = 255,
) -> np.ndarray:
    """Render a circular optical-flow direction/magnitude legend tile.

    Args:
        size: Output square tile side in pixels (clamped to ``>= 16``).
        mode: ``"colorwheel"`` (Middlebury) or ``"hsv"`` (OpenCV HSV wheel).
        as_rgba: If ``True``, return an ``(S, S, 4)`` RGBA/BGRA image with transparent
            background outside the disk.
        convert_to_bgr: If ``True``, output BGR (or BGRA) channel order for OpenCV.
        background: Solid grayscale background level ``[0, 255]`` outside the disk.
    """
    side = max(16, int(size))
    coords = np.linspace(-1.0, 1.0, side, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)
    radius = np.hypot(xx, yy)
    inside = radius <= 1.0

    mode_key = str(mode or "colorwheel").strip().lower()
    if mode_key == "hsv":
        import cv2

        ang_deg = np.degrees(np.arctan2(yy, xx)).astype(np.float32)
        hue = np.clip((np.mod(ang_deg, 360.0) * 0.5), 0.0, 179.0).astype(np.uint8)
        sat = np.clip(np.rint(np.minimum(radius, 1.0) * 255.0), 0.0, 255.0).astype(
            np.uint8
        )
        hsv = np.empty((side, side, 3), dtype=np.uint8)
        hsv[..., 0] = hue
        hsv[..., 1] = sat
        hsv[..., 2] = 255
        code = cv2.COLOR_HSV2BGR if convert_to_bgr else cv2.COLOR_HSV2RGB
        tile = cv2.cvtColor(hsv, code)
    else:
        u = np.where(inside, xx, 0.0)
        v = np.where(inside, yy, 0.0)
        tile = flow_uv_to_colors(u, v, convert_to_bgr=convert_to_bgr)

    bg_val = int(np.clip(int(background), 0, 255))
    tile[~inside] = bg_val
    # Crisp 1-pixel ring around the legend perimeter for visibility on light/dark video.
    ring = (radius >= max(0.0, 1.0 - 2.0 / float(side))) & inside
    tile[ring] = 64

    if not as_rgba:
        return tile
    rgba = np.empty((side, side, 4), dtype=np.uint8)
    rgba[..., :3] = tile
    rgba[..., 3] = np.where(inside, 255, 0).astype(np.uint8)
    return rgba
