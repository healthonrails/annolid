"""Tomography, Radon transform, filtered backprojection, and 2D scientific maps.

Extracted from :mod:`annolid.services.explainer_motion`. All ``qtpy`` and
``numpy`` imports remain lazy so lean ``annolid[gui]`` installs import cleanly.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from annolid.services.explainer_motion_core import (
    _clamp01,
    _resolve_palette,
    draw_text_box,
    lagged_progress,
    lerp,
    smooth,
)

# ---------------------------------------------------------------------------
# 11. Tomography, Radon Transform, Filtered Backprojection & 2D Scientific Maps
# ---------------------------------------------------------------------------

_HEATMAP_QIMAGE_CACHE: dict[tuple[int, str, float, float], Any] = {}


def make_shepp_logan_phantom(size: int = 128) -> Any:
    """Build a crisp modified Shepp–Logan 2D medical CT head phantom in pure NumPy."""
    import numpy as np

    n = max(32, int(size))
    coords = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    xx, yy = np.meshgrid(coords, -coords)
    img = np.zeros((n, n), dtype=np.float32)

    # (intensity, a, b, x0, y0, angle_deg) — classic modified Shepp–Logan ellipses
    ellipses = (
        (1.00, 0.69, 0.92, 0.0, 0.0, 0.0),  # Outer skull bone
        (-0.80, 0.6624, 0.874, 0.0, -0.0184, 0.0),  # Brain cavity
        (-0.20, 0.11, 0.31, 0.22, 0.0, -18.0),  # Right ventricle
        (-0.20, 0.16, 0.41, -0.22, 0.0, 18.0),  # Left ventricle
        (0.24, 0.21, 0.25, 0.0, 0.35, 0.0),  # Upper dense structure
        (0.22, 0.065, 0.065, 0.0, 0.10, 0.0),  # Midline node
        (0.20, 0.055, 0.055, 0.0, -0.10, 0.0),  # Midline node 2
        (0.28, 0.065, 0.045, -0.09, -0.58, 0.0),  # Bottom-left lesion
        (0.22, 0.045, 0.045, 0.0, -0.58, 0.0),  # Bottom-center nodule
        (0.26, 0.045, 0.075, 0.08, -0.58, 0.0),  # Bottom-right lesion
    )
    for val, a, b, x0, y0, phi_deg in ellipses:
        phi = math.radians(phi_deg)
        cp, sp = math.cos(phi), math.sin(phi)
        dx = xx - x0
        dy = yy - y0
        xr = dx * cp + dy * sp
        yr = -dx * sp + dy * cp
        mask = (xr / a) ** 2 + (yr / b) ** 2 <= 1.0
        img[mask] += val

    return np.clip(img, 0.0, 1.0)


def make_point_phantom(
    size: int = 128,
    points: Sequence[tuple[float, float, float, float]] = (
        (0.36, 0.22, 0.10, 1.0),
        (-0.26, -0.30, 0.07, 0.72),
    ),
) -> Any:
    """Build a crisp off-center disk phantom to prove why points trace sine waves in a sinogram."""
    import numpy as np

    n = max(32, int(size))
    coords = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    xx, yy = np.meshgrid(coords, -coords)
    img = np.zeros((n, n), dtype=np.float32)
    for x0, y0, rad, val in points:
        r2 = (xx - float(x0)) ** 2 + (yy - float(y0)) ** 2
        img += float(val) * np.exp(-r2 / max(float(rad) ** 2, 1e-4)).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


def _bilinear_sample_2d(img: Any, px: Any, py: Any) -> Any:
    import numpy as np

    h, w = img.shape
    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    dx = px - x0
    dy = py - y0
    valid = (x0 >= 0) & (x0 < w - 1) & (y0 >= 0) & (y0 < h - 1)
    x0c = np.clip(x0, 0, w - 2)
    y0c = np.clip(y0, 0, h - 2)
    out = (
        (1.0 - dx) * (1.0 - dy) * img[y0c, x0c]
        + dx * (1.0 - dy) * img[y0c, x0c + 1]
        + (1.0 - dx) * dy * img[y0c + 1, x0c]
        + dx * dy * img[y0c + 1, x0c + 1]
    )
    return np.where(valid, out, 0.0)


def compute_radon_sinogram(img: Any, angles_deg: Sequence[float]) -> Any:
    """Compute exact parallel-beam 2D Radon transform ``R[f](theta, s)`` in pure NumPy.

    Returns array of shape ``(n_det, len(angles_deg))`` where rows index detector
    offset ``s`` from ``+1`` (top) to ``-1`` (bottom) and columns index angle ``theta``.
    """
    import numpy as np

    arr = np.asarray(img, dtype=np.float32)
    n = int(arr.shape[0])
    s_grid = np.linspace(-1.0, 1.0, n, dtype=np.float32)[:, None]
    t_grid = np.linspace(-1.0, 1.0, n, dtype=np.float32)[None, :]
    dt = 2.0 / float(max(n - 1, 1))
    half = 0.5 * float(n - 1)

    sino = np.zeros((n, len(angles_deg)), dtype=np.float32)
    for idx, ang in enumerate(angles_deg):
        rad = math.radians(float(ang))
        c, s = math.cos(rad), math.sin(rad)
        # Ray points: x = s*cos(th) - t*sin(th), y = s*sin(th) + t*cos(th)
        x = s_grid * c - t_grid * s
        y = s_grid * s + t_grid * c
        px = (x + 1.0) * half
        py = (1.0 - y) * half
        vals = _bilinear_sample_2d(arr, px, py)
        sino[:, idx] = vals.sum(axis=1) * dt
    return sino


def _fbp_ramp_weights(freqs_norm_0_to_1: Any, filter_name: str = "cosine") -> Any:
    """Evaluate canonical Kak & Slaney CT FBP frequency filter on ``u = |w|/w_max in [0, 1]``."""
    import numpy as np

    u = np.clip(np.asarray(freqs_norm_0_to_1, dtype=np.float32), 0.0, 1.0)
    key = str(filter_name or "cosine").strip().lower().replace("_", "-")
    if key in ("ram-lak", "ramlak", "ramp"):
        return u
    if key in ("shepp-logan", "shepplogan"):
        return (u * np.sinc(0.5 * u)).astype(np.float32)
    if key in ("hann", "hanning"):
        return (u * 0.5 * (1.0 + np.cos(math.pi * u))).astype(np.float32)
    # Default: cosine-apodized ramp (smoothly tapers to 0 at Nyquist)
    return (u * np.cos(0.46 * math.pi * u)).astype(np.float32)


def get_fbp_filter_curve(
    n_points: int = 129,
    filter_name: str = "ram-lak",
) -> list[float]:
    """Return a symmetric 1D FBP filter frequency response ``H(w)`` over ``w in [-1, 1]``."""
    import numpy as np

    n = max(17, int(n_points))
    w = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    return _fbp_ramp_weights(np.abs(w), filter_name=filter_name).tolist()


def filter_sinogram_1d(
    sinogram: Any,
    *,
    filter_name: str = "ram-lak",
) -> Any:
    """Apply a 1D FBP frequency ramp filter along each projection column of ``sinogram``.

    Preserves the authentic spatial-domain **negative side-lobes** that cancel out
    the ``1/r`` naive backprojection halo!
    """
    import numpy as np

    sino = np.asarray(sinogram, dtype=np.float32)
    is_1d = sino.ndim == 1
    if is_1d:
        sino = sino[:, None]
    n_det, n_ang = sino.shape
    fft_len = 1
    while fft_len < 2 * n_det:
        fft_len *= 2
    padded = np.zeros((fft_len, n_ang), dtype=np.float32)
    padded[:n_det, :] = sino
    freqs_u = 2.0 * np.fft.rfftfreq(fft_len).astype(np.float32)
    ramp = _fbp_ramp_weights(freqs_u, filter_name=filter_name)
    proj_fft = np.fft.rfft(padded, axis=0) * ramp[:, None]
    filtered = np.fft.irfft(proj_fft, n=fft_len, axis=0)[:n_det, :].astype(np.float32)
    return filtered[:, 0] if is_1d else filtered


def compute_backprojection(
    sinogram: Any,
    angles_deg: Sequence[float],
    *,
    filtered: bool = True,
    filter_name: str = "cosine",
    max_angles: int | None = None,
    clip_nonnegative: bool = True,
) -> Any:
    """Reconstruct a 2D image via Naive Backprojection (``filtered=False``) or
    Filtered Backprojection (``filtered=True``, ``filter_name`` in
    ``{'ram-lak', 'shepp-logan', 'cosine', 'hann'}``) in pure NumPy.
    """
    import numpy as np

    sino = np.asarray(sinogram, dtype=np.float32)
    n_det, n_ang_total = sino.shape
    use_n = (
        n_ang_total if max_angles is None else max(1, min(n_ang_total, int(max_angles)))
    )
    if use_n < n_ang_total:
        idxs = np.linspace(0, n_ang_total - 1, use_n, endpoint=False).astype(int)
    else:
        idxs = np.arange(n_ang_total)

    sub_sino = sino[:, idxs]
    sub_angles = [float(angles_deg[i]) for i in idxs]

    if filtered:
        work_sino = filter_sinogram_1d(sub_sino, filter_name=filter_name)
    else:
        work_sino = sub_sino

    coords = np.linspace(-1.0, 1.0, n_det, dtype=np.float32)
    xx, yy = np.meshgrid(coords, -coords)
    half = 0.5 * float(n_det - 1)
    recon = np.zeros((n_det, n_det), dtype=np.float32)

    for col_i, ang in enumerate(sub_angles):
        rad = math.radians(ang)
        s_coord = xx * math.cos(rad) + yy * math.sin(rad)
        s_idx = (s_coord + 1.0) * half
        i0 = np.floor(s_idx).astype(np.int32)
        frac = s_idx - i0
        valid = (i0 >= 0) & (i0 < n_det - 1)
        i0c = np.clip(i0, 0, n_det - 2)
        col = work_sino[:, col_i]
        samp = (1.0 - frac) * col[i0c] + frac * col[i0c + 1]
        recon += np.where(valid, samp, 0.0)

    recon *= math.pi / float(max(len(sub_angles), 1))
    return np.clip(recon, 0.0, None) if clip_nonnegative else recon


def _tv_denoise_2d(img: Any, *, weight: float = 0.015, n_steps: int = 8) -> Any:
    """Pure-NumPy Chambolle dual projection 2D isotropic Total Variation denoiser."""
    import numpy as np

    u0 = np.asarray(img, dtype=np.float32)
    w = float(weight)
    if w <= 1e-8 or n_steps <= 0:
        return u0.copy()
    px = np.zeros_like(u0)
    py = np.zeros_like(u0)
    tau = 0.24
    for _ in range(int(n_steps)):
        div_p = np.zeros_like(u0)
        div_p[:-1, :] += px[:-1, :]
        div_p[1:, :] -= px[:-1, :]
        div_p[:, :-1] += py[:, :-1]
        div_p[:, 1:] -= py[:, :-1]
        u = u0 + w * div_p
        gx = np.zeros_like(u0)
        gy = np.zeros_like(u0)
        gx[:-1, :] = u[1:, :] - u[:-1, :]
        gy[:, :-1] = u[:, 1:] - u[:, :-1]
        norm_g = np.sqrt(gx * gx + gy * gy)
        denom = 1.0 + (tau / w) * norm_g
        px = (px + (tau / w) * gx) / denom
        py = (py + (tau / w) * gy) / denom
    div_p = np.zeros_like(u0)
    div_p[:-1, :] += px[:-1, :]
    div_p[1:, :] -= px[:-1, :]
    div_p[:, :-1] += py[:, :-1]
    div_p[:, 1:] -= py[:, :-1]
    return (u0 + w * div_p).astype(np.float32)


def compute_iterative_ct_reconstruction(
    sinogram: Any,
    angles_deg: Sequence[float],
    *,
    n_iters: int = 16,
    step_size: float = 1.25,
    tv_weight: float = 0.0,
    nonneg: bool = True,
    init_image: Any | None = None,
    snapshot_iters: Sequence[int] = (),
) -> dict[str, Any]:
    """Pure-NumPy SIRT / MBIR iterative CT solver with optional Total Variation prior.

    Normalizes forward and backprojection weights so iterations converge stably
    from zero or FBP initialization on both clean, noisy low-dose, and sparse-view
    sinograms. Returns ``{"image", "residuals", "snapshots"}``.
    """
    import numpy as np

    sino = np.asarray(sinogram, dtype=np.float32)
    n_det, _ = sino.shape
    angles = [float(a) for a in angles_deg]

    ones_img = np.ones((n_det, n_det), dtype=np.float32)
    row_norm = np.maximum(compute_radon_sinogram(ones_img, angles), 0.15)
    col_norm = np.maximum(
        compute_backprojection(
            np.ones_like(sino),
            angles,
            filtered=False,
            clip_nonnegative=False,
        ),
        0.15,
    )

    if init_image is not None:
        x = np.asarray(init_image, dtype=np.float32).copy()
    else:
        x = np.zeros((n_det, n_det), dtype=np.float32)

    snap_set = {int(k) for k in snapshot_iters if int(k) >= 0}
    snapshots: dict[int, Any] = {}
    if 0 in snap_set:
        snapshots[0] = x.copy()

    residuals: list[float] = []
    for it in range(1, max(1, int(n_iters)) + 1):
        pred = compute_radon_sinogram(x, angles)
        diff = sino - pred
        residuals.append(float(np.sqrt(np.mean(diff * diff))))
        corr = (
            compute_backprojection(
                diff / row_norm,
                angles,
                filtered=False,
                clip_nonnegative=False,
            )
            / col_norm
        )
        x = x + float(step_size) * corr
        if float(tv_weight) > 0.0:
            x = _tv_denoise_2d(x, weight=float(tv_weight), n_steps=6)
        if nonneg:
            x = np.clip(x, 0.0, None)
        if it in snap_set:
            snapshots[it] = x.copy()

    final_pred = compute_radon_sinogram(x, angles)
    final_diff = sino - final_pred
    residuals.append(float(np.sqrt(np.mean(final_diff * final_diff))))
    return {"image": x, "residuals": residuals, "snapshots": snapshots}


def array_to_colormap_qimage(
    arr_2d: Any,
    *,
    colormap: str = "bone",
    vmin: float | None = None,
    vmax: float | None = None,
) -> Any:
    """Convert a 2D NumPy array into a crisp ``QImage`` using 3B1B scientific colormaps."""
    import numpy as np
    from qtpy import QtGui

    arr = np.asarray(arr_2d, dtype=np.float32)
    lo = float(np.nanmin(arr)) if vmin is None else float(vmin)
    hi = float(np.nanmax(arr)) if vmax is None else float(vmax)
    if hi - lo < 1e-8:
        hi = lo + 1.0
    norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)

    # 5-stop LUT interpolation in [0, 1]
    luts: dict[str, tuple[tuple[int, int, int], ...]] = {
        "bone": (
            (7, 11, 18),
            (32, 48, 68),
            (108, 138, 162),
            (204, 218, 226),
            (248, 250, 252),
        ),
        "sinogram": (
            (7, 11, 18),
            (20, 62, 108),
            (88, 196, 221),
            (247, 208, 96),
            (255, 252, 240),
        ),
        "spectrum": (
            (7, 11, 18),
            (68, 38, 118),
            (154, 114, 172),
            (88, 196, 221),
            (247, 208, 96),
        ),
        "fire": (
            (7, 11, 18),
            (116, 28, 42),
            (236, 98, 85),
            (247, 208, 96),
            (255, 252, 240),
        ),
    }
    stops = np.asarray(luts.get(colormap, luts["bone"]), dtype=np.float32)
    n_seg = len(stops) - 1
    scaled = norm * float(n_seg)
    idx0 = np.clip(np.floor(scaled).astype(np.int32), 0, n_seg - 1)
    frac = (scaled - idx0)[..., None]
    rgb = np.clip(
        (1.0 - frac) * stops[idx0] + frac * stops[idx0 + 1], 0.0, 255.0
    ).astype(np.uint8)
    rgb = np.ascontiguousarray(rgb)
    h, w, _ = rgb.shape
    qimg = QtGui.QImage(rgb.data, w, h, w * 3, QtGui.QImage.Format_RGB888)
    return qimg.copy()


def draw_heatmap_panel(
    p: Any,
    rect: Any,
    arr_2d: Any,
    *,
    badge: str = "",
    caption: str = "",
    colormap: str = "bone",
    accent: str = "#58C4DD",
    vmin: float | None = None,
    vmax: float | None = None,
    square_aspect: bool = True,
    progress: float = 1.0,
    overlay_fn: Callable[[Any, Any], None] | None = None,
    palette: Any = None,
) -> Any:
    """Render any 2D NumPy medical/scientific array cleanly inside a 3B1B card frame."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import draw_card, draw_pill, qcol

    pal = _resolve_palette(palette)
    u = smooth(progress)
    if u <= 0.01:
        return rect

    p.save()
    p.setOpacity(p.opacity() * u)
    draw_card(
        p,
        rect,
        fill=pal.panel,
        fill_alpha=0.94,
        border=accent,
        border_alpha=0.82,
        border_w=2.0,
        radius=18.0,
        glow=accent,
        palette=pal,
    )
    top_pad = 50.0 if badge else 18.0
    bot_pad = 44.0 if caption else 18.0
    if badge:
        draw_pill(
            p,
            rect.left() + 20.0,
            rect.top() + 28.0,
            badge,
            bg=accent,
            bg_alpha=0.22,
            border=accent,
            fg=accent,
            font_size=12,
            pad_x=12.0,
            pad_y=3.5,
            align_left=True,
            palette=pal,
        )

    avail = QtCore.QRectF(
        rect.left() + 18.0,
        rect.top() + top_pad,
        max(24.0, rect.width() - 36.0),
        max(24.0, rect.height() - top_pad - bot_pad),
    )
    if square_aspect:
        side = min(avail.width(), avail.height())
        img_rect = QtCore.QRectF(
            avail.center().x() - side * 0.5,
            avail.center().y() - side * 0.5,
            side,
            side,
        )
    else:
        img_rect = avail

    key = (
        id(arr_2d),
        colormap,
        -1e9 if vmin is None else round(float(vmin), 5),
        1e9 if vmax is None else round(float(vmax), 5),
    )
    qimg = _HEATMAP_QIMAGE_CACHE.get(key)
    if qimg is None:
        qimg = array_to_colormap_qimage(arr_2d, colormap=colormap, vmin=vmin, vmax=vmax)
        if len(_HEATMAP_QIMAGE_CACHE) > 96:
            _HEATMAP_QIMAGE_CACHE.clear()
        _HEATMAP_QIMAGE_CACHE[key] = qimg

    clip = QtGui.QPainterPath()
    clip.addRoundedRect(img_rect, 10.0, 10.0)
    p.save()
    p.setClipPath(clip, QtCore.Qt.IntersectClip)
    p.drawImage(img_rect, qimg)
    if overlay_fn is not None:
        overlay_fn(p, img_rect)
    p.restore()

    p.setPen(QtGui.QPen(qcol(accent, 0.52), 1.4))
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawRoundedRect(img_rect, 10.0, 10.0)

    if caption:
        draw_text_box(
            p,
            QtCore.QRectF(
                rect.left() + 18.0,
                rect.bottom() - 38.0,
                rect.width() - 36.0,
                30.0,
            ),
            caption,
            size=15,
            bold=True,
            color=pal.subtext,
            align="center",
            valign="center",
            parse_math=True,
            palette=pal,
        )
    p.restore()
    return img_rect


def draw_1d_signal_card(
    p: Any,
    rect: Any,
    ys: Sequence[float],
    *,
    badge: str = "",
    caption: str = "",
    color: str = "#58C4DD",
    fill_alpha: float = 0.22,
    y_range: tuple[float, float] | None = None,
    x_ticks: Sequence[str] = (),
    progress: float = 1.0,
    palette: Any = None,
) -> Any:
    """Draw a crisp 3Blue1Brown 1D waveform, projection profile, or frequency filter card."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import (
        draw_card,
        draw_pill,
        make_font,
        qcol,
    )

    pal = _resolve_palette(palette)
    u = smooth(progress)
    if u <= 0.01 or len(ys) < 2:
        return rect

    vals = [float(v) for v in ys]
    if y_range is not None:
        y_lo, y_hi = float(y_range[0]), float(y_range[1])
    else:
        y_lo = min(0.0, min(vals))
        y_hi = max(vals)
        if y_hi - y_lo < 1e-6:
            y_hi = y_lo + 1.0

    p.save()
    p.setOpacity(p.opacity() * u)
    draw_card(
        p,
        rect,
        fill=pal.panel,
        fill_alpha=0.94,
        border=color,
        border_alpha=0.78,
        border_w=1.8,
        radius=16.0,
        palette=pal,
    )
    if badge:
        draw_pill(
            p,
            rect.left() + 18.0,
            rect.top() + 26.0,
            badge,
            bg=color,
            bg_alpha=0.20,
            border=color,
            fg=color,
            font_size=12,
            pad_x=11.0,
            pad_y=3.0,
            align_left=True,
            palette=pal,
        )
    top_pad = 48.0 if badge else 18.0
    if x_ticks and caption:
        bot_pad = 58.0
    elif x_ticks or caption:
        bot_pad = 36.0
    else:
        bot_pad = 18.0
    plot = QtCore.QRectF(
        rect.left() + 22.0,
        rect.top() + top_pad,
        max(30.0, rect.width() - 44.0),
        max(30.0, rect.height() - top_pad - bot_pad),
    )
    # Subtle baseline & vertical center line
    y0_norm = _clamp01((0.0 - y_lo) / max(y_hi - y_lo, 1e-6))
    y0_px = plot.bottom() - y0_norm * plot.height()
    p.setPen(QtGui.QPen(qcol(pal.border, 0.70), 1.2))
    p.drawLine(QtCore.QPointF(plot.left(), y0_px), QtCore.QPointF(plot.right(), y0_px))
    p.setPen(QtGui.QPen(qcol(pal.border, 0.45), 1.0, QtCore.Qt.DashLine))
    p.drawLine(
        QtCore.QPointF(plot.center().x(), plot.top()),
        QtCore.QPointF(plot.center().x(), plot.bottom()),
    )

    n = len(vals)
    draw_n = max(2, int(round(n * u)))
    pts = []
    for i in range(draw_n):
        fx = i / float(n - 1)
        fy = _clamp01((vals[i] - y_lo) / max(y_hi - y_lo, 1e-6))
        pts.append(
            (plot.left() + fx * plot.width(), plot.bottom() - fy * plot.height())
        )

    line_path = QtGui.QPainterPath()
    line_path.moveTo(pts[0][0], pts[0][1])
    for px, py in pts[1:]:
        line_path.lineTo(px, py)

    if fill_alpha > 0.01:
        area = QtGui.QPainterPath()
        area.moveTo(pts[0][0], y0_px)
        for px, py in pts:
            area.lineTo(px, py)
        area.lineTo(pts[-1][0], y0_px)
        area.closeSubpath()
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(color, fill_alpha))
        p.drawPath(area)

    p.setPen(
        QtGui.QPen(qcol(color, 0.25), 7.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
    )
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(line_path)
    p.setPen(
        QtGui.QPen(qcol(color, 0.98), 2.8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
    )
    p.drawPath(line_path)

    if x_ticks:
        p.setFont(make_font(pal.font_mono, 12))
        p.setPen(qcol(pal.muted, 0.92))
        nt = len(x_ticks)
        for ti, lbl in enumerate(x_ticks):
            if nt == 1:
                p.drawText(
                    QtCore.QRectF(plot.left(), plot.bottom() + 4.0, plot.width(), 18.0),
                    QtCore.Qt.AlignCenter,
                    lbl,
                )
            elif ti == 0:
                p.drawText(
                    QtCore.QRectF(plot.left(), plot.bottom() + 4.0, 96.0, 18.0),
                    QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                    lbl,
                )
            elif ti == nt - 1:
                p.drawText(
                    QtCore.QRectF(plot.right() - 96.0, plot.bottom() + 4.0, 96.0, 18.0),
                    QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                    lbl,
                )
            else:
                tx = plot.left() + (ti / float(nt - 1)) * plot.width()
                p.drawText(
                    QtCore.QRectF(tx - 48.0, plot.bottom() + 4.0, 96.0, 18.0),
                    QtCore.Qt.AlignCenter,
                    lbl,
                )
    if caption:
        draw_text_box(
            p,
            QtCore.QRectF(
                rect.left() + 18.0,
                rect.bottom() - 28.0,
                rect.width() - 36.0,
                22.0,
            ),
            caption,
            size=13,
            bold=True,
            color=pal.subtext,
            align="center",
            parse_math=True,
            palette=pal,
        )
    p.restore()
    return plot


def draw_ct_gantry_and_sinogram(
    p: Any,
    gantry_rect: Any,
    sino_rect: Any,
    phantom: Any,
    sinogram: Any,
    angles_deg: Sequence[float],
    angle_idx: int,
    *,
    phantom_cmap: str = "bone",
    sino_cmap: str = "sinogram",
    accent: str = "#58C4DD",
    beam_color: str = "#F7D060",
    progress: float = 1.0,
    gantry_badge: str = "LIVE ROTATING CT GANTRY",
    sino_badge: str = "RADON SINOGRAM  R[f](θ, s)",
    palette: Any = None,
) -> float:
    """Animated 3Blue1Brown CT gantry rotating around a real phantom + live Sinogram painter."""
    import numpy as np
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import (
        draw_card,
        draw_pill,
        make_font,
        qcol,
    )

    pal = _resolve_palette(palette)
    u = smooth(progress)
    n_ang = max(1, len(angles_deg))
    idx = max(0, min(n_ang - 1, int(angle_idx)))
    theta_deg = float(angles_deg[idx])
    if u <= 0.01:
        return theta_deg

    # --- 1) Left Panel: Rotating X-Ray Gantry + Live 1D Projection Behind Detector ---
    p.save()
    p.setOpacity(p.opacity() * u)
    draw_card(
        p,
        gantry_rect,
        fill=pal.panel,
        fill_alpha=0.94,
        border=accent,
        border_w=2.0,
        radius=18.0,
        glow=accent,
        palette=pal,
    )
    draw_pill(
        p,
        gantry_rect.left() + 20.0,
        gantry_rect.top() + 28.0,
        gantry_badge,
        bg=accent,
        bg_alpha=0.22,
        border=accent,
        fg=accent,
        font_size=12,
        align_left=True,
        palette=pal,
    )
    draw_pill(
        p,
        gantry_rect.right() - 20.0,
        gantry_rect.top() + 28.0,
        f"θ = {theta_deg:5.1f}°",
        bg=beam_color,
        bg_alpha=0.24,
        border=beam_color,
        fg=beam_color,
        font_size=13,
        align_right=True,
        palette=pal,
    )

    cx = float(gantry_rect.center().x())
    cy = float(gantry_rect.top()) + 54.0 + (float(gantry_rect.height()) - 72.0) * 0.50
    ring_r = (
        min(float(gantry_rect.width()) - 68.0, float(gantry_rect.height()) - 98.0)
        * 0.44
    )
    bore_r = ring_r * 0.54

    # Outer CT gantry ring
    p.setPen(QtGui.QPen(qcol(pal.border, 0.85), 3.0))
    p.setBrush(qcol(pal.bg_top, 0.85))
    p.drawEllipse(QtCore.QPointF(cx, cy), ring_r, ring_r)
    p.setPen(QtGui.QPen(qcol(accent, 0.42), 1.4, QtCore.Qt.DashLine))
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawEllipse(QtCore.QPointF(cx, cy), ring_r * 0.86, ring_r * 0.86)

    # Real 2D phantom rendered inside the bore
    p_key = (id(phantom), phantom_cmap, 0.0, 1.0)
    p_qimg = _HEATMAP_QIMAGE_CACHE.get(p_key)
    if p_qimg is None:
        p_qimg = array_to_colormap_qimage(
            phantom, colormap=phantom_cmap, vmin=0.0, vmax=1.0
        )
        _HEATMAP_QIMAGE_CACHE[p_key] = p_qimg
    bore_rect = QtCore.QRectF(cx - bore_r, cy - bore_r, 2.0 * bore_r, 2.0 * bore_r)
    bclip = QtGui.QPainterPath()
    bclip.addEllipse(bore_rect)
    p.save()
    p.setClipPath(bclip, QtCore.Qt.IntersectClip)
    p.drawImage(bore_rect, p_qimg)
    p.restore()
    p.setPen(QtGui.QPen(qcol(accent, 0.68), 1.8))
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawEllipse(QtCore.QPointF(cx, cy), bore_r, bore_r)

    # Rotating parallel X-ray source, beams, detector bar & live 1D projection profile!
    rad = math.radians(theta_deg)
    # Ray unit direction t_hat = (-sin(th), -cos(th)) in canvas coords (y down!)
    # Detector offset unit s_hat = (cos(th), -sin(th)) in canvas coords
    sx_u, sy_u = math.cos(rad), -math.sin(rad)
    tx_u, ty_u = -math.sin(rad), -math.cos(rad)
    bar_dist = ring_r * 0.78
    bar_half = bore_r * 0.96

    src_cx = cx - tx_u * bar_dist
    src_cy = cy - ty_u * bar_dist
    det_cx = cx + tx_u * bar_dist
    det_cy = cy + ty_u * bar_dist

    # Parallel X-ray rays across the phantom
    n_rays = 11
    for ri in range(n_rays):
        frac = lerp(-0.92, 0.92, ri / float(n_rays - 1))
        off = frac * bar_half
        r0 = QtCore.QPointF(src_cx + sx_u * off, src_cy + sy_u * off)
        r1 = QtCore.QPointF(det_cx + sx_u * off, det_cy + sy_u * off)
        p.setPen(QtGui.QPen(qcol(beam_color, 0.30 if ri % 2 else 0.56), 1.5))
        p.drawLine(r0, r1)

    # X-ray emitter bar (amber) & detector bar (cyan)
    p.setPen(
        QtGui.QPen(qcol(beam_color, 0.96), 5.5, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
    )
    p.drawLine(
        QtCore.QPointF(src_cx - sx_u * bar_half, src_cy - sy_u * bar_half),
        QtCore.QPointF(src_cx + sx_u * bar_half, src_cy + sy_u * bar_half),
    )
    p.setPen(
        QtGui.QPen(qcol(accent, 0.96), 5.5, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
    )
    p.drawLine(
        QtCore.QPointF(det_cx - sx_u * bar_half, det_cy - sy_u * bar_half),
        QtCore.QPointF(det_cx + sx_u * bar_half, det_cy + sy_u * bar_half),
    )

    # Live 1D projection curve drawn right outside the detector bar!
    sino_arr = np.asarray(sinogram, dtype=np.float32)
    col = sino_arr[:, idx]
    s_max = max(float(np.max(sino_arr)), 1e-4)
    n_det = len(col)
    prof_path = QtGui.QPainterPath()
    prof_h = ring_r * 0.24
    for di in range(n_det):
        frac = lerp(-1.0, 1.0, di / float(max(n_det - 1, 1)))
        off = frac * bar_half
        h_val = (float(col[di]) / s_max) * prof_h
        px = det_cx + sx_u * off + tx_u * (6.0 + h_val)
        py = det_cy + sy_u * off + ty_u * (6.0 + h_val)
        if di == 0:
            prof_path.moveTo(px, py)
        else:
            prof_path.lineTo(px, py)
    p.setPen(
        QtGui.QPen(qcol(pal.green, 0.96), 2.4, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
    )
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(prof_path)
    p.restore()

    # --- 2) Right Panel: Progressive Real-Time Sinogram R[f](theta, s) ---
    s_vmax = max(float(np.max(sino_arr)), 1e-4)

    def _sino_overlay(painter: Any, img_r: Any) -> None:
        # Dim unrevealed columns to the right of active angle_idx
        frac_x = (idx + 1) / float(n_ang)
        cur_x = float(img_r.left()) + frac_x * float(img_r.width())
        if cur_x < float(img_r.right()) - 1.0:
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(QtGui.QColor(7, 11, 18, 215))
            painter.drawRect(
                QtCore.QRectF(
                    cur_x,
                    img_r.top(),
                    float(img_r.right()) - cur_x,
                    img_r.height(),
                )
            )
        # Glowing active scanline at current angle theta
        painter.setPen(QtGui.QPen(qcol(beam_color, 0.98), 2.4))
        painter.drawLine(
            QtCore.QPointF(cur_x, img_r.top()), QtCore.QPointF(cur_x, img_r.bottom())
        )
        # Angle axis tick labels inside bottom of sinogram viewport
        painter.setFont(make_font(pal.font_mono, 12, bold=True))
        painter.setPen(qcol(pal.text, 0.85))
        for deg_lbl, fx in (
            ("0°", 0.04),
            ("45°", 0.25),
            ("90°", 0.50),
            ("135°", 0.75),
            ("180°", 0.96),
        ):
            tx = float(img_r.left()) + fx * float(img_r.width())
            painter.drawText(
                QtCore.QRectF(tx - 24.0, img_r.bottom() - 22.0, 48.0, 18.0),
                QtCore.Qt.AlignCenter,
                deg_lbl,
            )

    draw_heatmap_panel(
        p,
        sino_rect,
        sino_arr,
        badge=sino_badge,
        caption="Horizontal: Projection Angle θ (0° → 180°)   ·   Vertical: Detector Offset s",
        colormap=sino_cmap,
        accent=beam_color,
        vmin=0.0,
        vmax=s_vmax,
        square_aspect=False,
        progress=u,
        overlay_fn=_sino_overlay,
        palette=pal,
    )
    return theta_deg


def draw_polar_jacobian_diagram(
    p: Any,
    rect: Any,
    *,
    outer_r_frac: float = 0.78,
    inner_r_frac: float = 0.24,
    wedge_deg: float = 22.0,
    center_deg: float = 34.0,
    progress: float = 1.0,
    badge: str = "POLAR JACOBIAN  dωₓ dωᵧ = |ω| dω dθ",
    caption: str = "Outer frequency cell is |ω|× wider than inner cell → Ramp Weight |ω|!",
    palette: Any = None,
) -> None:
    """3Blue1Brown visual proof of the polar Jacobian ``|ω|`` in 2D Fourier space."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import (
        draw_card,
        draw_pill,
        make_font,
        qcol,
    )

    pal = _resolve_palette(palette)
    u = smooth(progress)
    if u <= 0.01:
        return

    p.save()
    p.setOpacity(p.opacity() * u)
    draw_card(
        p,
        rect,
        fill=pal.panel,
        fill_alpha=0.94,
        border=pal.amber,
        border_w=2.0,
        radius=18.0,
        glow=pal.amber,
        palette=pal,
    )
    if badge:
        draw_pill(
            p,
            rect.left() + 20.0,
            rect.top() + 28.0,
            badge,
            bg=pal.amber,
            bg_alpha=0.22,
            border=pal.amber,
            fg=pal.amber,
            font_size=12,
            align_left=True,
            palette=pal,
        )

    cx = float(rect.center().x())
    cy = float(rect.top()) + 54.0 + (float(rect.height()) - 96.0) * 0.50
    max_r = min(float(rect.width()) - 84.0, float(rect.height()) - 118.0) * 0.48

    # Concentric polar frequency rings & radial spokes
    for rf in (0.25, 0.50, 0.75, 1.0):
        p.setPen(QtGui.QPen(qcol(pal.cyan, 0.22), 1.2))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawEllipse(QtCore.QPointF(cx, cy), max_r * rf, max_r * rf)
    for k in range(12):
        ang = math.radians(k * 15.0)
        dx, dy = math.cos(ang) * max_r, -math.sin(ang) * max_r
        p.setPen(QtGui.QPen(qcol(pal.cyan, 0.16), 1.0))
        p.drawLine(QtCore.QPointF(cx - dx, cy - dy), QtCore.QPointF(cx + dx, cy + dy))

    # Main axes (ω_x, ω_y)
    p.setPen(QtGui.QPen(qcol(pal.text, 0.55), 1.6))
    p.drawLine(
        QtCore.QPointF(cx - max_r * 1.06, cy), QtCore.QPointF(cx + max_r * 1.06, cy)
    )
    p.drawLine(
        QtCore.QPointF(cx, cy - max_r * 1.06), QtCore.QPointF(cx, cy + max_r * 1.06)
    )
    p.setFont(make_font(pal.font_note, 16, bold=True, italic=True))
    p.setPen(qcol(pal.text, 0.88))
    p.drawText(QtCore.QPointF(cx + max_r * 0.90, cy - 10.0), "ωₓ")
    p.drawText(QtCore.QPointF(cx + 10.0, cy - max_r * 0.92), "ωᵧ")

    # Highlighted radial cone [theta0, theta1]
    a0 = float(center_deg) - float(wedge_deg) * 0.5
    a1 = float(center_deg) + float(wedge_deg) * 0.5
    for ang_d in (a0, a1):
        ar = math.radians(ang_d)
        p.setPen(QtGui.QPen(qcol(pal.amber, 0.78), 2.0, QtCore.Qt.DashLine))
        p.drawLine(
            QtCore.QPointF(cx, cy),
            QtCore.QPointF(cx + math.cos(ar) * max_r, cy - math.sin(ar) * max_r),
        )

    def _draw_polar_patch(
        r_mid_f: float,
        dr_f: float,
        col: str,
        tag: str,
        *,
        label_pos: tuple[float, float],
    ) -> None:
        r_lo = max(0.05, r_mid_f - dr_f * 0.5) * max_r
        r_hi = min(0.98, r_mid_f + dr_f * 0.5) * max_r
        path = QtGui.QPainterPath()
        steps = 20
        for si in range(steps + 1):
            ang = math.radians(lerp(a0, a1, si / float(steps)))
            px, py = cx + math.cos(ang) * r_hi, cy - math.sin(ang) * r_hi
            if si == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
        for si in range(steps, -1, -1):
            ang = math.radians(lerp(a0, a1, si / float(steps)))
            path.lineTo(cx + math.cos(ang) * r_lo, cy - math.sin(ang) * r_lo)
        path.closeSubpath()
        p.setPen(QtGui.QPen(qcol(col, 0.98), 2.4))
        p.setBrush(qcol(col, 0.36))
        p.drawPath(path)

        mid_r = math.radians(center_deg)
        mx = cx + math.cos(mid_r) * (0.5 * (r_lo + r_hi))
        my = cy - math.sin(mid_r) * (0.5 * (r_lo + r_hi))
        lx, ly = label_pos
        lx = min(float(rect.right()) - 118.0, max(float(rect.left()) + 118.0, lx))
        ly = min(float(rect.bottom()) - 58.0, max(float(rect.top()) + 68.0, ly))
        p.setPen(QtGui.QPen(qcol(col, 0.72), 1.6, QtCore.Qt.DashLine))
        p.drawLine(QtCore.QPointF(mx, my), QtCore.QPointF(lx, ly))
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(col, 0.96))
        p.drawEllipse(QtCore.QPointF(mx, my), 4.0, 4.0)
        draw_pill(
            p,
            lx,
            ly,
            tag,
            bg="#070B12",
            bg_alpha=0.90,
            border=col,
            fg=col,
            font_size=12,
            pad_x=10.0,
            pad_y=3.0,
            palette=pal,
        )

    # Keep inner and outer callout pills on opposite sides of the cone so they NEVER overlap
    inner_lx = cx - max_r * 0.44
    inner_ly = cy + max_r * 0.24
    mid_r = math.radians(center_deg)
    outer_r_px = min(0.98, float(outer_r_frac) + 0.06) * max_r
    outer_lx = cx + math.cos(mid_r) * (outer_r_px + 34.0)
    outer_ly = cy - math.sin(mid_r) * (outer_r_px + 34.0) - 10.0
    _draw_polar_patch(
        float(inner_r_frac),
        0.12,
        pal.red,
        "Small |ω| · Tiny Cell",
        label_pos=(inner_lx, inner_ly),
    )
    _draw_polar_patch(
        float(outer_r_frac),
        0.12,
        pal.green,
        f"Large |ω| · {max(1.0, outer_r_frac / max(inner_r_frac, 0.08)):.1f}× Area!",
        label_pos=(outer_lx, outer_ly),
    )

    if caption:
        draw_text_box(
            p,
            QtCore.QRectF(
                rect.left() + 18.0, rect.bottom() - 36.0, rect.width() - 36.0, 28.0
            ),
            caption,
            size=14,
            bold=True,
            color=pal.subtext,
            align="center",
            valign="center",
            palette=pal,
        )
    p.restore()


def draw_dual_signal_compare_card(
    p: Any,
    rect: Any,
    curves: Sequence[tuple[Sequence[float], str, str]],
    *,
    badge: str = "",
    caption: str = "",
    y_range: tuple[float, float] | None = None,
    x_ticks: Sequence[str] = (),
    highlight_negative_idx: int | None = None,
    negative_color: str = "#FC6255",
    progress: float = 1.0,
    palette: Any = None,
) -> Any:
    """Overlay 1–3 1D waveforms/filters cleanly with optional negative-lobe shading."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import (
        draw_card,
        draw_pill,
        make_font,
        qcol,
    )

    pal = _resolve_palette(palette)
    u = smooth(progress)
    if u <= 0.01 or not curves:
        return rect

    all_vals = [float(v) for ys, _lbl, _col in curves for v in ys]
    if not all_vals:
        return rect
    if y_range is not None:
        y_lo, y_hi = float(y_range[0]), float(y_range[1])
    else:
        y_lo = min(0.0, min(all_vals))
        y_hi = max(all_vals)
        if y_hi - y_lo < 1e-6:
            y_hi = y_lo + 1.0
        pad = 0.08 * (y_hi - y_lo)
        y_lo -= pad if y_lo < 0.0 else 0.0
        y_hi += pad

    border_col = curves[0][2] if curves else pal.cyan
    p.save()
    p.setOpacity(p.opacity() * u)
    draw_card(
        p,
        rect,
        fill=pal.panel,
        fill_alpha=0.94,
        border=border_col,
        border_alpha=0.80,
        border_w=1.8,
        radius=16.0,
        palette=pal,
    )
    if badge:
        draw_pill(
            p,
            rect.left() + 18.0,
            rect.top() + 26.0,
            badge,
            bg=border_col,
            bg_alpha=0.20,
            border=border_col,
            fg=border_col,
            font_size=12,
            pad_x=11.0,
            pad_y=3.0,
            align_left=True,
            palette=pal,
        )

    # Compact legend pills top-right
    leg_x = float(rect.right()) - 18.0
    for _ys, lbl, col in reversed(curves):
        if not lbl:
            continue
        pr = draw_pill(
            p,
            leg_x,
            rect.top() + 26.0,
            lbl,
            bg=col,
            bg_alpha=0.20,
            border=col,
            fg=col,
            font_size=11,
            pad_x=10.0,
            pad_y=2.5,
            align_right=True,
            palette=pal,
        )
        leg_x = float(pr.left()) - 8.0

    top_pad = 52.0
    bot_pad = (
        58.0 if (x_ticks and caption) else (36.0 if (x_ticks or caption) else 18.0)
    )
    plot = QtCore.QRectF(
        rect.left() + 24.0,
        rect.top() + top_pad,
        max(30.0, rect.width() - 48.0),
        max(30.0, rect.height() - top_pad - bot_pad),
    )

    # Zero baseline & vertical center reference
    y0_norm = _clamp01((0.0 - y_lo) / max(y_hi - y_lo, 1e-6))
    y0_px = plot.bottom() - y0_norm * plot.height()
    p.setPen(QtGui.QPen(qcol(pal.text, 0.42), 1.4, QtCore.Qt.DashLine))
    p.drawLine(QtCore.QPointF(plot.left(), y0_px), QtCore.QPointF(plot.right(), y0_px))
    p.setPen(QtGui.QPen(qcol(pal.border, 0.45), 1.0, QtCore.Qt.DashLine))
    p.drawLine(
        QtCore.QPointF(plot.center().x(), plot.top()),
        QtCore.QPointF(plot.center().x(), plot.bottom()),
    )

    for c_idx, (ys, _lbl, col) in enumerate(curves):
        vals = [float(v) for v in ys]
        n = len(vals)
        if n < 2:
            continue
        draw_n = max(2, int(round(n * u)))
        pts = []
        for i in range(draw_n):
            fx = i / float(n - 1)
            fy = _clamp01((vals[i] - y_lo) / max(y_hi - y_lo, 1e-6))
            pts.append(
                (plot.left() + fx * plot.width(), plot.bottom() - fy * plot.height())
            )

        # Optional glowing coral shade strictly under negative side-lobes (< 0)!
        if highlight_negative_idx is not None and c_idx == highlight_negative_idx:
            neg_area = QtGui.QPainterPath()
            in_neg = False
            for i in range(draw_n):
                px, py = pts[i]
                if vals[i] < 0.0:
                    if not in_neg:
                        neg_area.moveTo(px, y0_px)
                        in_neg = True
                    neg_area.lineTo(px, py)
                elif in_neg:
                    neg_area.lineTo(px, y0_px)
                    neg_area.closeSubpath()
                    in_neg = False
            if in_neg:
                neg_area.lineTo(pts[-1][0], y0_px)
                neg_area.closeSubpath()
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(qcol(negative_color, 0.34))
            p.drawPath(neg_area)

        lpath = QtGui.QPainterPath()
        lpath.moveTo(pts[0][0], pts[0][1])
        for px, py in pts[1:]:
            lpath.lineTo(px, py)
        p.setPen(
            QtGui.QPen(qcol(col, 0.22), 6.5, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
        )
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawPath(lpath)
        p.setPen(
            QtGui.QPen(qcol(col, 0.96), 2.8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
        )
        p.drawPath(lpath)

    if x_ticks:
        p.setFont(make_font(pal.font_mono, 12))
        p.setPen(qcol(pal.muted, 0.92))
        nt = len(x_ticks)
        for ti, lbl in enumerate(x_ticks):
            if nt == 1:
                p.drawText(
                    QtCore.QRectF(plot.left(), plot.bottom() + 4.0, plot.width(), 18.0),
                    QtCore.Qt.AlignCenter,
                    lbl,
                )
            elif ti == 0:
                p.drawText(
                    QtCore.QRectF(plot.left(), plot.bottom() + 4.0, 96.0, 18.0),
                    QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                    lbl,
                )
            elif ti == nt - 1:
                p.drawText(
                    QtCore.QRectF(plot.right() - 96.0, plot.bottom() + 4.0, 96.0, 18.0),
                    QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                    lbl,
                )
            else:
                tx = plot.left() + (ti / float(nt - 1)) * plot.width()
                p.drawText(
                    QtCore.QRectF(tx - 48.0, plot.bottom() + 4.0, 96.0, 18.0),
                    QtCore.Qt.AlignCenter,
                    lbl,
                )
    if caption:
        draw_text_box(
            p,
            QtCore.QRectF(
                rect.left() + 18.0,
                rect.bottom() - 28.0,
                rect.width() - 36.0,
                22.0,
            ),
            caption,
            size=13,
            bold=True,
            color=pal.subtext,
            align="center",
            parse_math=True,
            palette=pal,
        )
    p.restore()
    return plot


def draw_kaczmarz_projection_diagram(
    p: Any,
    rect: Any,
    *,
    step_progress: float = 1.0,
    n_steps: int = 8,
    progress: float = 1.0,
    badge: str = "KACZMARZ / ART · ORTHOGONAL RAY PROJECTIONS",
    caption: str = "Each equation defines a hyperplane; projecting orthogonally zig-zags straight to x*!",
    palette: Any = None,
) -> None:
    """3Blue1Brown geometric visualization of ART / Kaczmarz alternating hyperplane projections."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import (
        draw_card,
        draw_pill,
        make_font,
        qcol,
    )

    pal = _resolve_palette(palette)
    u_enter = smooth(progress)
    if u_enter <= 0.01:
        return

    p.save()
    p.setOpacity(p.opacity() * u_enter)
    draw_card(
        p,
        rect,
        fill=pal.panel,
        fill_alpha=0.94,
        border=pal.cyan,
        border_w=2.0,
        radius=18.0,
        glow=pal.cyan,
        palette=pal,
    )
    if badge:
        draw_pill(
            p,
            rect.left() + 20.0,
            rect.top() + 28.0,
            badge,
            bg=pal.cyan,
            bg_alpha=0.22,
            border=pal.cyan,
            fg=pal.cyan,
            font_size=12,
            align_left=True,
            palette=pal,
        )

    # Coordinate frame inside card: x*, two intersecting hyperplanes H1 & H2
    plot = QtCore.QRectF(
        rect.left() + 24.0,
        rect.top() + 56.0,
        rect.width() - 48.0,
        rect.height() - 104.0,
    )
    p.save()
    p.setClipRect(plot)

    def _to_px(vx: float, vy: float) -> tuple[float, float]:
        px = plot.left() + ((vx + 1.15) / 2.30) * plot.width()
        py = plot.bottom() - ((vy + 0.90) / 1.85) * plot.height()
        return (px, py)

    # Subtle background grid
    p.setPen(QtGui.QPen(qcol(pal.border, 0.35), 1.0))
    for gx in (-1.0, -0.5, 0.0, 0.5, 1.0):
        xpx, _ = _to_px(gx, 0.0)
        p.drawLine(QtCore.QPointF(xpx, plot.top()), QtCore.QPointF(xpx, plot.bottom()))
    for gy in (-0.5, 0.0, 0.5):
        _, ypx = _to_px(0.0, gy)
        p.drawLine(QtCore.QPointF(plot.left(), ypx), QtCore.QPointF(plot.right(), ypx))

    # True solution x* at (0.36, 0.24)
    x_star = (0.36, 0.24)
    # Two constraint lines passing through x* at angles ~18 deg and ~62 deg
    ang1, ang2 = math.radians(18.0), math.radians(64.0)
    d1 = (math.cos(ang1), math.sin(ang1))
    d2 = (math.cos(ang2), math.sin(ang2))
    n1 = (-d1[1], d1[0])
    n2 = (-d2[1], d2[0])
    rhs1 = n1[0] * x_star[0] + n1[1] * x_star[1]
    rhs2 = n2[0] * x_star[0] + n2[1] * x_star[1]

    for dv, col, lbl, t_lbl in (
        (d1, pal.cyan, "Ray 1: a₁ᵀx = p₁", -0.86),
        (d2, pal.amber, "Ray 2: a₂ᵀx = p₂", -0.96),
    ):
        p0 = _to_px(x_star[0] - 2.0 * dv[0], x_star[1] - 2.0 * dv[1])
        p1 = _to_px(x_star[0] + 2.0 * dv[0], x_star[1] + 2.0 * dv[1])
        p.setPen(QtGui.QPen(qcol(col, 0.24), 7.0))
        p.drawLine(QtCore.QPointF(*p0), QtCore.QPointF(*p1))
        p.setPen(QtGui.QPen(qcol(col, 0.92), 2.4))
        p.drawLine(QtCore.QPointF(*p0), QtCore.QPointF(*p1))
        lx, ly = _to_px(x_star[0] + t_lbl * dv[0], x_star[1] + t_lbl * dv[1])
        draw_pill(
            p,
            max(plot.left() + 86.0, min(plot.right() - 86.0, lx)),
            max(plot.top() + 24.0, min(plot.bottom() - 24.0, ly - 16.0)),
            lbl,
            bg="#070B12",
            bg_alpha=0.88,
            border=col,
            fg=col,
            font_size=11,
            pad_x=8.0,
            pad_y=3.0,
            palette=pal,
        )

    # Exact Kaczmarz alternating orthogonal projections from x^(0)
    pts: list[tuple[float, float]] = [(-0.88, 0.62)]
    normals = ((n1, rhs1), (n2, rhs2))
    steps_n = max(2, int(n_steps))
    for k in range(steps_n):
        nv, rh = normals[k % 2]
        cx, cy = pts[-1]
        dot_err = rh - (nv[0] * cx + nv[1] * cy)
        pts.append((cx + dot_err * nv[0], cy + dot_err * nv[1]))

    u_step = max(0.0, min(1.0, float(step_progress)))
    exact_seg = u_step * float(steps_n)
    cur_pos = pts[0]
    for k in range(steps_n):
        seg_u = max(0.0, min(1.0, exact_seg - float(k)))
        if seg_u <= 1e-3:
            break
        a_pt = pts[k]
        b_pt = pts[k + 1]
        tip = (lerp(a_pt[0], b_pt[0], seg_u), lerp(a_pt[1], b_pt[1], seg_u))
        cur_pos = tip
        pa = _to_px(*a_pt)
        pb = _to_px(*tip)
        seg_col = pal.green if k >= steps_n - 2 else pal.violet
        p.setPen(
            QtGui.QPen(
                qcol(seg_col, 0.94),
                2.6,
                QtCore.Qt.SolidLine,
                QtCore.Qt.RoundCap,
            )
        )
        p.drawLine(QtCore.QPointF(*pa), QtCore.QPointF(*pb))
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(seg_col, 0.96))
        p.drawEllipse(QtCore.QPointF(*pa), 4.2, 4.2)

    # Starting guess x^(0) label
    x0_px = _to_px(*pts[0])
    p.setPen(QtGui.QPen(qcol(pal.red, 0.96), 2.0))
    p.setBrush(qcol(pal.red, 0.92))
    p.drawEllipse(QtCore.QPointF(*x0_px), 6.0, 6.0)
    p.setFont(make_font(pal.font_mono, 13, bold=True))
    p.setPen(qcol(pal.red, 0.98))
    p.drawText(QtCore.QPointF(x0_px[0] + 10.0, x0_px[1] - 6.0), "x⁽⁰⁾")

    # True intersection x* star
    xs_px = _to_px(*x_star)
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(qcol(pal.green, 0.28))
    p.drawEllipse(QtCore.QPointF(*xs_px), 16.0, 16.0)
    p.setBrush(qcol(pal.green, 0.98))
    p.drawEllipse(QtCore.QPointF(*xs_px), 6.5, 6.5)
    p.setFont(make_font(pal.font_mono, 14, bold=True))
    p.setPen(qcol(pal.green, 0.98))
    p.drawText(QtCore.QPointF(xs_px[0] + 16.0, xs_px[1] + 5.0), "x* (True Slice)")

    # Current iterate tracer
    cur_px = _to_px(*cur_pos)
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(qcol("#FFFFFF", 0.32))
    p.drawEllipse(QtCore.QPointF(*cur_px), 11.0, 11.0)
    p.setBrush(QtGui.QColor("#FFFFFF"))
    p.drawEllipse(QtCore.QPointF(*cur_px), 4.6, 4.6)

    dist = math.hypot(cur_pos[0] - x_star[0], cur_pos[1] - x_star[1])
    draw_pill(
        p,
        plot.right() - 10.0,
        plot.top() + 20.0,
        f"‖x⁽ᵏ⁾ − x*‖ = {dist:.2f}",
        bg="#070B12",
        bg_alpha=0.88,
        border=pal.green if dist < 0.15 else pal.violet,
        fg=pal.green if dist < 0.15 else pal.violet,
        font_size=12,
        pad_x=10.0,
        pad_y=3.0,
        align_right=True,
        palette=pal,
    )
    p.restore()

    if caption:
        draw_text_box(
            p,
            QtCore.QRectF(
                rect.left() + 18.0,
                rect.bottom() - 36.0,
                rect.width() - 36.0,
                28.0,
            ),
            caption,
            size=14,
            bold=True,
            color=pal.subtext,
            align="center",
            valign="center",
            palette=pal,
        )
    p.restore()


def draw_hounsfield_scale_bar(
    p: Any,
    rect: Any,
    *,
    active_idx: int = -1,
    progress: float = 1.0,
    badge: str = "HOUNSFIELD UNIT (HU) CLINICAL SCALE",
    caption: str = "CT numbers calibrate every pixel to water (0 HU) and air (-1000 HU) across every hospital on Earth!",
    palette: Any = None,
) -> None:
    """Draw a calibrated clinical Hounsfield Unit (HU) tissue-density spectrum bar."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import (
        draw_card,
        draw_pill,
        qcol,
    )

    pal = _resolve_palette(palette)
    u = smooth(progress)
    if u <= 0.01:
        return

    p.save()
    p.setOpacity(p.opacity() * u)
    draw_card(
        p,
        rect,
        fill=pal.panel,
        fill_alpha=0.94,
        border=pal.teal,
        border_w=2.0,
        radius=18.0,
        glow=pal.teal if active_idx >= 0 else None,
        palette=pal,
    )
    if badge:
        draw_pill(
            p,
            rect.left() + 20.0,
            rect.top() + 28.0,
            badge,
            bg=pal.teal,
            bg_alpha=0.22,
            border=pal.teal,
            fg=pal.teal,
            font_size=12,
            align_left=True,
            palette=pal,
        )

    bar_x = rect.left() + 52.0
    bar_w = rect.width() - 104.0
    bar_y = rect.top() + rect.height() * 0.50
    bar_h = 26.0
    bar_rect = QtCore.QRectF(bar_x, bar_y - bar_h * 0.5, bar_w, bar_h)

    grad = QtGui.QLinearGradient(bar_rect.left(), 0.0, bar_rect.right(), 0.0)
    grad.setColorAt(0.00, QtGui.QColor("#090E18"))
    grad.setColorAt(0.24, QtGui.QColor("#1D334A"))
    grad.setColorAt(0.46, QtGui.QColor("#436682"))
    grad.setColorAt(0.66, QtGui.QColor("#92AFC6"))
    grad.setColorAt(0.84, QtGui.QColor("#DCE7F2"))
    grad.setColorAt(1.00, QtGui.QColor("#F7D060"))
    p.setPen(QtGui.QPen(qcol(pal.border, 0.90), 1.6))
    p.setBrush(grad)
    p.drawRoundedRect(bar_rect, 8.0, 8.0)

    # Nonlinear visual spacing so the dense soft-tissue window (-100 to +100 HU) is legible
    tissues = (
        ("Air", "-1000", 0.02, pal.muted, True),
        ("Lung", "-700", 0.17, pal.cyan, False),
        ("Fat", "-100", 0.34, pal.violet, True),
        ("Water", "0 HU", 0.50, pal.teal, False),
        ("Brain", "+35", 0.65, pal.green, True),
        ("Blood", "+60", 0.80, pal.red, False),
        ("Bone", "+1000", 0.97, pal.amber, True),
    )
    for idx, (label, hu_txt, frac, col, above) in enumerate(tissues):
        tu = lagged_progress(u, idx, len(tissues), lag_ratio=0.12)
        if tu <= 0.01:
            continue
        tx = bar_x + frac * bar_w
        is_hi = active_idx == idx
        tick_y0 = bar_y - bar_h * 0.5 if above else bar_y + bar_h * 0.5
        tick_y1 = bar_y - bar_h * 0.5 - 24.0 if above else bar_y + bar_h * 0.5 + 24.0
        p.setPen(QtGui.QPen(qcol(col, 0.98 if is_hi else 0.78), 2.8 if is_hi else 1.8))
        p.drawLine(QtCore.QPointF(tx, tick_y0), QtCore.QPointF(tx, tick_y1))
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(col, 0.98))
        p.drawEllipse(
            QtCore.QPointF(tx, bar_y), 5.5 if is_hi else 4.0, 5.5 if is_hi else 4.0
        )

        tag_y = tick_y1 - 18.0 if above else tick_y1 + 18.0
        draw_pill(
            p,
            max(rect.left() + 68.0, min(rect.right() - 68.0, tx)),
            tag_y,
            f"{label} ({hu_txt})",
            bg=col if is_hi else "#070B12",
            bg_alpha=0.28 if is_hi else 0.86,
            border=col,
            fg=col,
            font_size=12 if is_hi else 11,
            pad_x=9.0,
            pad_y=3.0,
            palette=pal,
        )

    if caption:
        draw_text_box(
            p,
            QtCore.QRectF(
                rect.left() + 18.0,
                rect.bottom() - 32.0,
                rect.width() - 36.0,
                24.0,
            ),
            caption,
            size=13,
            bold=True,
            color=pal.subtext,
            align="center",
            valign="center",
            palette=pal,
        )
    p.restore()


__all__ = [
    "array_to_colormap_qimage",
    "compute_backprojection",
    "compute_iterative_ct_reconstruction",
    "compute_radon_sinogram",
    "draw_1d_signal_card",
    "draw_ct_gantry_and_sinogram",
    "draw_dual_signal_compare_card",
    "draw_heatmap_panel",
    "draw_hounsfield_scale_bar",
    "draw_kaczmarz_projection_diagram",
    "draw_polar_jacobian_diagram",
    "filter_sinogram_1d",
    "get_fbp_filter_curve",
    "make_point_phantom",
    "make_shepp_logan_phantom",
]
