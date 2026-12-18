"""Vector calculus, electromagnetism, optics, and spectroscopy explainer primitives.

Extracted from :mod:`annolid.services.explainer_motion`. All ``qtpy`` imports
remain lazy so lean ``annolid[gui]`` installs import cleanly.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from annolid.services.explainer_motion_core import (
    _clamp01,
    _resolve_palette,
    draw_curly_brace,
    draw_text_box,
    lagged_progress,
    lerp,
    smooth,
)
from annolid.services.explainer_motion_worlds import (
    NumberPlane,
    draw_function_graph,
)

# ---------------------------------------------------------------------------
# 9. Vector Calculus & Physics Fields (3B1B ArrowVectorField, Curl, EM Wave)
# ---------------------------------------------------------------------------


def _lerp_hex_color(c0: str, c1: str, u: float) -> str:
    t = _clamp01(u)
    h0 = c0.lstrip("#")
    h1 = c1.lstrip("#")
    r = int(round(lerp(int(h0[0:2], 16), int(h1[0:2], 16), t)))
    g = int(round(lerp(int(h0[2:4], 16), int(h1[2:4], 16), t)))
    b = int(round(lerp(int(h0[4:6], 16), int(h1[4:6], 16), t)))
    return f"#{r:02X}{g:02X}{b:02X}"


def _field_magnitude_color(
    norm_mag: float,
    color_low: str,
    color_mid: str,
    color_high: str,
    color_peak: str,
) -> str:
    u = _clamp01(norm_mag)
    if u < 0.35:
        return _lerp_hex_color(color_low, color_mid, u / 0.35)
    if u < 0.72:
        return _lerp_hex_color(color_mid, color_high, (u - 0.35) / 0.37)
    return _lerp_hex_color(color_high, color_peak, (u - 0.72) / 0.28)


def draw_vector_field_2d(
    p: Any,
    plane: NumberPlane,
    field_fn: Callable[[float, float], tuple[float, float]],
    *,
    cols: int = 15,
    rows: int = 10,
    progress: float = 1.0,
    max_arrow_px: float = 34.0,
    mag_scale: float = 1.5,
    min_mag: float = 1e-4,
    exclude_points: Sequence[tuple[float, float, float]] = (),
    color_low: str = "#3B82F6",
    color_mid: str = "#58C4DD",
    color_high: str = "#F7D060",
    color_peak: str = "#FC6255",
    phase_pulse: float = 0.0,
    alpha: float = 1.0,
) -> None:
    """Manim ``ArrowVectorField`` analogue on ``plane`` with magnitude color-mapping."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import qcol

    u_all = _clamp01(progress)
    if u_all <= 0.005 or alpha <= 0.01:
        return

    n_cols = max(2, int(cols))
    n_rows = max(2, int(rows))
    cx_math = 0.5 * (plane.x_min + plane.x_max)
    cy_math = 0.5 * (plane.y_min + plane.y_max)
    max_rad = max(
        1e-6,
        math.hypot(
            0.5 * (plane.x_max - plane.x_min), 0.5 * (plane.y_max - plane.y_min)
        ),
    )

    p.save()
    p.setClipRect(plane.rect, QtCore.Qt.IntersectClip)

    for ri in range(n_rows):
        yv = lerp(plane.y_min, plane.y_max, (ri + 0.5) / float(n_rows))
        for ci in range(n_cols):
            xv = lerp(plane.x_min, plane.x_max, (ci + 0.5) / float(n_cols))
            if any(math.hypot(xv - ex, yv - ey) < er for ex, ey, er in exclude_points):
                continue
            try:
                fx, fy = field_fn(xv, yv)
            except Exception:
                continue
            if not (math.isfinite(fx) and math.isfinite(fy)):
                continue
            mag = math.hypot(fx, fy)
            if mag < min_mag:
                continue

            # Staggered radial reveal from center outward
            r_frac = _clamp01(math.hypot(xv - cx_math, yv - cy_math) / max_rad)
            item_u = smooth(_clamp01((u_all - r_frac * 0.42) / 0.58))
            if item_u <= 0.02:
                continue

            norm_mag = math.tanh(mag / max(float(mag_scale), 1e-4))
            pulse_boost = (
                1.0 + 0.10 * math.sin(float(phase_pulse) * 3.0 - r_frac * 5.0)
                if abs(phase_pulse) > 1e-4
                else 1.0
            )
            arrow_len = max(
                7.0,
                float(max_arrow_px) * (0.34 + 0.66 * norm_mag) * item_u * pulse_boost,
            )
            col = _field_magnitude_color(
                norm_mag, color_low, color_mid, color_high, color_peak
            )

            px, py = plane.c2p(xv, yv)
            # Note screen y points downward while math fy points upward
            ang = math.atan2(-fy, fx)
            dx = math.cos(ang) * arrow_len * 0.5
            dy = math.sin(ang) * arrow_len * 0.5
            x0, y0 = px - dx, py - dy
            x1, y1 = px + dx, py + dy
            a_eff = _clamp01(alpha * item_u * (0.58 + 0.42 * norm_mag))

            p.setPen(
                QtGui.QPen(
                    qcol(col, a_eff),
                    1.9 + 0.9 * norm_mag,
                    QtCore.Qt.SolidLine,
                    QtCore.Qt.RoundCap,
                )
            )
            p.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(x1, y1))

            head = min(8.5, max(4.5, arrow_len * 0.30))
            tip = QtCore.QPointF(x1, y1)
            lp = QtCore.QPointF(
                x1 - head * math.cos(ang - 0.50), y1 - head * math.sin(ang - 0.50)
            )
            rp = QtCore.QPointF(
                x1 - head * math.cos(ang + 0.50), y1 - head * math.sin(ang + 0.50)
            )
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(qcol(col, a_eff))
            p.drawPolygon(QtGui.QPolygonF([tip, lp, rp]))

    p.restore()


def draw_curl_loop(
    p: Any,
    cx: float,
    cy: float,
    radius: float,
    *,
    strength: float = 1.0,
    phase: float = 0.0,
    n_arrows: int = 6,
    color: str = "#58C4DD",
    width: float = 3.2,
    progress: float = 1.0,
    label: str = "",
    palette: Any = None,
) -> None:
    """Draw animated rotating tangential curl arcs around ``(cx, cy)``.

    Sign of ``strength`` sets circulation direction (positive = CCW, negative = CW)
    and ``abs(strength)`` modulates opacity and arc sweep.
    """
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import make_font, qcol

    u = smooth(progress)
    mag = min(1.0, abs(float(strength)))
    if u <= 0.01 or mag <= 0.03:
        return
    pal = _resolve_palette(palette)
    sgn = 1.0 if float(strength) >= 0.0 else -1.0
    n = max(2, int(n_arrows))
    arc_span = (2.0 * math.pi / float(n)) * 0.58 * u
    head = 10.5

    p.save()
    a_eff = _clamp01(u * (0.28 + 0.72 * mag))
    for i in range(n):
        base = (2.0 * math.pi * i / float(n)) + sgn * float(phase)
        steps = 18
        path = QtGui.QPainterPath()
        pts: list[tuple[float, float]] = []
        for s_i in range(steps + 1):
            ang = base + sgn * arc_span * (s_i / float(steps))
            # Screen coordinates: CCW in math => -sin for y
            px = float(cx) + float(radius) * math.cos(ang)
            py = float(cy) - float(radius) * math.sin(ang)
            pts.append((px, py))
            if s_i == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)

        p.setPen(
            QtGui.QPen(
                qcol(color, a_eff * 0.28),
                width + 5.0,
                QtCore.Qt.SolidLine,
                QtCore.Qt.RoundCap,
            )
        )
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawPath(path)

        p.setPen(
            QtGui.QPen(
                qcol(color, a_eff * 0.95),
                width,
                QtCore.Qt.SolidLine,
                QtCore.Qt.RoundCap,
            )
        )
        p.drawPath(path)

        if len(pts) >= 2:
            x1, y1 = pts[-1]
            x0, y0 = pts[-2]
            tang = math.atan2(y1 - y0, x1 - x0)
            tip = QtCore.QPointF(x1, y1)
            lp = QtCore.QPointF(
                x1 - head * math.cos(tang - 0.48), y1 - head * math.sin(tang - 0.48)
            )
            rp = QtCore.QPointF(
                x1 - head * math.cos(tang + 0.48), y1 - head * math.sin(tang + 0.48)
            )
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(qcol(color, a_eff * 0.96))
            p.drawPolygon(QtGui.QPolygonF([tip, lp, rp]))

    if label:
        lfont = make_font(pal.font_mono, 15, bold=True)
        p.setFont(lfont)
        lw = max(320.0, QtGui.QFontMetricsF(lfont).horizontalAdvance(label) + 24.0)
        p.setPen(qcol(color, a_eff))
        p.drawText(
            QtCore.QRectF(cx - lw * 0.5, cy - radius - 34.0, lw, 26.0),
            QtCore.Qt.AlignCenter,
            label,
        )
    p.restore()


def draw_gaussian_surface(
    p: Any,
    cx: float,
    cy: float,
    radius: float,
    *,
    color: str = "#F7D060",
    flux_label: str = "",
    progress: float = 1.0,
    pulse_t: float = 0.0,
    fill_alpha: float = 0.08,
    palette: Any = None,
) -> None:
    """Draw a glowing dashed closed Gaussian surface loop with optional flux badge."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import draw_pill, qcol

    u = smooth(progress)
    if u <= 0.01:
        return
    pal = _resolve_palette(palette)
    r = float(radius) * (0.85 + 0.15 * u)
    p.save()
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(qcol(color, fill_alpha * u))
    p.drawEllipse(QtCore.QPointF(cx, cy), r, r)

    pen = QtGui.QPen(qcol(color, 0.92 * u), 2.8, QtCore.Qt.DashLine, QtCore.Qt.RoundCap)
    pen.setDashPattern([9, 6])
    pen.setDashOffset(-float(pulse_t) * 18.0)
    p.setPen(pen)
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawEllipse(QtCore.QPointF(cx, cy), r, r)

    if flux_label and u > 0.35:
        draw_pill(
            p,
            float(cx),
            float(cy) - r - 22.0,
            flux_label,
            bg=color,
            bg_alpha=0.22 * u,
            border=color,
            fg=color,
            font_size=15,
            pad_x=14.0,
            pad_y=5.0,
            palette=pal,
        )
    p.restore()


def draw_em_wave_3d(
    p: Any,
    rect: Any,
    *,
    phase: float = 0.0,
    progress: float = 1.0,
    e_color: str = "#58C4DD",
    b_color: str = "#F7D060",
    k_color: str = "#83C167",
    n_cycles: float = 2.2,
    e_label: str = "E (Electric)",
    b_label: str = "B (Magnetic)",
    k_label: str = "c = E × B",
    show_vectors: bool = True,
    palette: Any = None,
) -> None:
    """Render a crisp 3Blue1Brown-style isometric 3D propagating electromagnetic wave."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import draw_pill, make_font, qcol

    u = smooth(progress)
    if u <= 0.01:
        return
    pal = _resolve_palette(palette)

    rx = float(rect.left())
    ry = float(rect.top())
    rw = float(rect.width())
    rh = float(rect.height())

    # Isometric 3D -> 2D basis: z runs left->right with slight perspective tilt
    orig_x = rx + rw * 0.11
    orig_y = ry + rh * 0.56
    z_vec = (rw * 0.78, -rh * 0.12)
    e_amp = rh * 0.31
    b_vec = (-rw * 0.095, rh * 0.19)  # horizontal perpendicular into/out of page

    def proj(z_frac: float, e_val: float, b_val: float) -> tuple[float, float]:
        px = orig_x + z_vec[0] * z_frac + b_vec[0] * b_val
        py = orig_y + z_vec[1] * z_frac - e_amp * e_val + b_vec[1] * b_val
        return px, py

    p.save()
    p.setClipRect(rect, QtCore.Qt.IntersectClip)

    # Propagation axis z
    ax0 = proj(-0.04, 0.0, 0.0)
    ax1 = proj(1.03 * u, 0.0, 0.0)
    p.setPen(
        QtGui.QPen(
            qcol(k_color, 0.85 * u), 2.8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap
        )
    )
    p.drawLine(QtCore.QPointF(*ax0), QtCore.QPointF(*ax1))
    if u > 0.45:
        ang = math.atan2(ax1[1] - ax0[1], ax1[0] - ax0[0])
        head = 14.0
        tip = QtCore.QPointF(*ax1)
        lp = QtCore.QPointF(
            ax1[0] - head * math.cos(ang - 0.42), ax1[1] - head * math.sin(ang - 0.42)
        )
        rp = QtCore.QPointF(
            ax1[0] - head * math.cos(ang + 0.42), ax1[1] - head * math.sin(ang + 0.42)
        )
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(k_color, 0.95 * u))
        p.drawPolygon(QtGui.QPolygonF([tip, lp, rp]))

    # Draw B-wave (horizontal, behind/ribbon) then E-wave (vertical, foreground)
    samples = max(24, int(round(140 * u)))
    k_freq = 2.0 * math.pi * float(n_cycles)

    def _draw_wave_plane(is_electric: bool, col: str) -> None:
        curve = QtGui.QPainterPath()
        ribbon = QtGui.QPainterPath()
        p0 = proj(0.0, 0.0, 0.0)
        ribbon.moveTo(*p0)
        for i in range(samples + 1):
            zf = (i / float(samples)) * u
            val = math.sin(k_freq * zf - float(phase))
            pt = proj(zf, val if is_electric else 0.0, 0.0 if is_electric else val)
            if i == 0:
                curve.moveTo(*pt)
            else:
                curve.lineTo(*pt)
            ribbon.lineTo(*pt)
        end_axis = proj(u, 0.0, 0.0)
        ribbon.lineTo(*end_axis)
        ribbon.closeSubpath()

        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(col, 0.14 * u))
        p.drawPath(ribbon)

        if show_vectors:
            n_spines = 26
            for si in range(1, n_spines):
                zf = si / float(n_spines)
                if zf > u:
                    break
                val = math.sin(k_freq * zf - float(phase))
                if abs(val) < 0.08:
                    continue
                bpt = proj(zf, 0.0, 0.0)
                tpt = proj(zf, val if is_electric else 0.0, 0.0 if is_electric else val)
                p.setPen(
                    QtGui.QPen(
                        qcol(col, 0.55 * u),
                        1.6,
                        QtCore.Qt.SolidLine,
                        QtCore.Qt.RoundCap,
                    )
                )
                p.drawLine(QtCore.QPointF(*bpt), QtCore.QPointF(*tpt))
                p.setPen(QtCore.Qt.NoPen)
                p.setBrush(qcol(col, 0.85 * u))
                p.drawEllipse(QtCore.QPointF(*tpt), 2.8, 2.8)

        p.setPen(
            QtGui.QPen(
                qcol(col, 0.26 * u), 8.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap
            )
        )
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawPath(curve)
        p.setPen(
            QtGui.QPen(
                qcol(col, 0.98 * u), 3.2, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap
            )
        )
        p.drawPath(curve)

    _draw_wave_plane(is_electric=False, col=b_color)
    _draw_wave_plane(is_electric=True, col=e_color)

    # Legend pills cleanly placed inside top-right & bottom-right corners
    if u > 0.30:
        draw_pill(
            p,
            rx + 20.0,
            ry + 28.0,
            e_label,
            bg=e_color,
            bg_alpha=0.22 * u,
            border=e_color,
            fg=e_color,
            font_size=15,
            align_left=True,
            palette=pal,
        )
        draw_pill(
            p,
            rx + 20.0,
            ry + rh - 28.0,
            b_label,
            bg=b_color,
            bg_alpha=0.22 * u,
            border=b_color,
            fg=b_color,
            font_size=15,
            align_left=True,
            palette=pal,
        )
        draw_pill(
            p,
            rx + rw - 20.0,
            ry + 28.0,
            k_label,
            bg=k_color,
            bg_alpha=0.22 * u,
            border=k_color,
            fg=k_color,
            font_size=15,
            align_right=True,
            palette=pal,
        )
        p.setFont(make_font(pal.font_mono, 14, bold=True))
        p.setPen(qcol(pal.subtext, 0.85 * u))
        p.drawText(
            QtCore.QRectF(rx + rw - 280.0, ry + rh - 36.0, 260.0, 24.0),
            QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
            "E ⊥ B ⊥ direction c",
        )
    p.restore()


# ---------------------------------------------------------------------------
# 10. Optics, Spectroscopy, Calibration Plots & Beat Micro-Stepper
# ---------------------------------------------------------------------------


def wavelength_to_hex(wavelength_nm: float) -> str:
    """Convert optical wavelength in nanometers (380–780 nm, plus UV/NIR) to RGB hex."""
    wl = float(wavelength_nm)
    if wl < 380.0:
        return "#8B5CF6"  # UV violet
    if wl < 440.0:
        r, g, b = -(wl - 440.0) / 60.0, 0.0, 1.0
    elif wl < 490.0:
        r, g, b = 0.0, (wl - 440.0) / 50.0, 1.0
    elif wl < 510.0:
        r, g, b = 0.0, 1.0, -(wl - 510.0) / 20.0
    elif wl < 580.0:
        r, g, b = (wl - 510.0) / 70.0, 1.0, 0.0
    elif wl < 645.0:
        r, g, b = 1.0, -(wl - 645.0) / 65.0, 0.0
    elif wl <= 780.0:
        r, g, b = 1.0, 0.0, 0.0
    else:
        return "#DC2626"  # Near-IR deep crimson

    if wl < 420.0:
        factor = 0.45 + 0.55 * (wl - 380.0) / 40.0
    elif wl > 700.0:
        factor = 0.45 + 0.55 * (780.0 - wl) / 80.0
    else:
        factor = 1.0

    gamma = 0.80
    ri = int(round(255.0 * ((max(0.0, r) * factor) ** gamma))) if r > 0.0 else 0
    gi = int(round(255.0 * ((max(0.0, g) * factor) ** gamma))) if g > 0.0 else 0
    bi = int(round(255.0 * ((max(0.0, b) * factor) ** gamma))) if b > 0.0 else 0
    return f"#{ri:02X}{gi:02X}{bi:02X}"


def draw_spectrum_bar(
    p: Any,
    rect: Any,
    *,
    wavelength_nm: float | None = None,
    wl_min: float = 380.0,
    wl_max: float = 780.0,
    absorption_fn: Callable[[float], float] | None = None,
    absorption_color: str = "#F8FAFC",
    marker_label: str = "",
    progress: float = 1.0,
    palette: Any = None,
) -> Callable[[float], float]:
    """Draw a visible-spectrum rainbow bar with optional ε(λ) curve and cursor."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import draw_card, make_font, qcol

    pal = _resolve_palette(palette)
    u = smooth(progress)
    rx = float(rect.left())
    ry = float(rect.top())
    rw = float(rect.width())
    rh = float(rect.height())
    pad_x = 24.0
    x0, x1 = rx + pad_x, rx + rw - pad_x
    span = max(float(wl_max) - float(wl_min), 1e-3)

    def to_x(wl: float) -> float:
        return x0 + _clamp01((float(wl) - float(wl_min)) / span) * (x1 - x0)

    if u <= 0.01:
        return to_x

    p.save()
    p.setOpacity(p.opacity() * u)
    draw_card(
        p,
        rect,
        fill=pal.panel,
        fill_alpha=0.92,
        border=pal.border,
        border_w=1.6,
        radius=16.0,
        palette=pal,
    )

    bar_h = 26.0
    bar_y = ry + rh - 52.0
    grad = QtGui.QLinearGradient(x0, bar_y, x1, bar_y)
    n_stops = 16
    for i in range(n_stops + 1):
        frac = i / float(n_stops)
        wl = lerp(wl_min, wl_max, frac)
        grad.setColorAt(frac, QtGui.QColor(wavelength_to_hex(wl)))

    p.setPen(QtGui.QPen(qcol(pal.border, 0.8), 1.2))
    p.setBrush(QtGui.QBrush(grad))
    p.drawRoundedRect(QtCore.QRectF(x0, bar_y, x1 - x0, bar_h), 7.0, 7.0)

    # Optional molar-absorptivity spectrum curve above the rainbow bar
    curve_top = ry + 26.0
    curve_bot = bar_y - 12.0
    curve_h = max(24.0, curve_bot - curve_top)
    if absorption_fn is not None and curve_h > 20.0:
        path = QtGui.QPainterPath()
        fill_path = QtGui.QPainterPath()
        fill_path.moveTo(x0, curve_bot)
        samples = 120
        for i in range(samples + 1):
            frac = (i / float(samples)) * u
            wl = lerp(wl_min, wl_max, frac)
            val = _clamp01(float(absorption_fn(wl)))
            px = x0 + frac * (x1 - x0)
            py = curve_bot - val * curve_h
            if i == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
            fill_path.lineTo(px, py)
        fill_path.lineTo(x0 + u * (x1 - x0), curve_bot)
        fill_path.closeSubpath()
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(absorption_color, 0.16))
        p.drawPath(fill_path)
        p.setPen(
            QtGui.QPen(
                qcol(absorption_color, 0.94),
                2.6,
                QtCore.Qt.SolidLine,
                QtCore.Qt.RoundCap,
            )
        )
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawPath(path)

    # Wavelength tick marks
    p.setFont(make_font(pal.font_mono, 13))
    p.setPen(QtGui.QColor(pal.muted))
    tick_start = int(math.ceil(wl_min / 100.0) * 100)
    for twl in range(tick_start, int(wl_max) + 1, 100):
        tx = to_x(float(twl))
        p.drawText(
            QtCore.QRectF(tx - 34.0, bar_y + bar_h + 4.0, 68.0, 18.0),
            QtCore.Qt.AlignCenter,
            f"{twl} nm",
        )

    # Active wavelength cursor
    if wavelength_nm is not None:
        mx = to_x(float(wavelength_nm))
        mcol = wavelength_to_hex(float(wavelength_nm))
        p.setPen(
            QtGui.QPen(qcol(mcol, 0.96), 2.8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
        )
        p.drawLine(
            QtCore.QPointF(mx, curve_top - 4.0), QtCore.QPointF(mx, bar_y + bar_h + 4.0)
        )
        if absorption_fn is not None:
            mv = _clamp01(float(absorption_fn(float(wavelength_nm))))
            my = curve_bot - mv * curve_h
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(qcol(mcol, 0.36))
            p.drawEllipse(QtCore.QPointF(mx, my), 12.0, 12.0)
            p.setBrush(QtGui.QColor("#FFFFFF"))
            p.drawEllipse(QtCore.QPointF(mx, my), 4.8, 4.8)
        lbl = marker_label or f"λ = {float(wavelength_nm):.0f} nm"
        lfont = make_font(pal.font_mono, 14, bold=True)
        p.setFont(lfont)
        lw = QtGui.QFontMetricsF(lfont).horizontalAdvance(lbl) + 16.0
        lx = max(x0, min(x1 - lw, mx - lw * 0.5))
        lrect = QtCore.QRectF(lx, ry + 6.0, lw, 22.0)
        p.setPen(QtGui.QPen(qcol(mcol, 0.88), 1.4))
        p.setBrush(QtGui.QColor(8, 13, 24, 232))
        p.drawRoundedRect(lrect, 6.0, 6.0)
        p.setPen(QtGui.QColor(mcol))
        p.drawText(lrect, QtCore.Qt.AlignCenter, lbl)
    p.restore()
    return to_x


def draw_light_beam_cuvette(
    p: Any,
    rect: Any,
    *,
    absorbance: float = 0.5,
    concentration_frac: float = 0.5,
    path_frac: float = 0.65,
    wavelength_nm: float = 590.0,
    beam_color: str | None = None,
    liquid_color: str | None = None,
    phase: float = 0.0,
    progress: float = 1.0,
    source_label: str = "I₀ = 100%",
    path_label: str = "ℓ",
    show_detector: bool = True,
    palette: Any = None,
) -> dict[str, float]:
    """Animated 3Blue1Brown spectrophotometer optical bench obeying Beer–Lambert law.

    Renders a monochromatic light emitter -> variable-width quartz cuvette filled
    with deterministic solute particles -> exponentially decaying beam
    ``I(x) = I_0 * 10^(-A * x/l)`` -> live photodetector readout.
    Returns ``{"absorbance": A, "transmittance": T}``.
    """
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import (
        draw_card,
        draw_pill,
        qcol,
    )

    pal = _resolve_palette(palette)
    u = smooth(progress)
    A = max(0.0, float(absorbance))
    T = 10.0 ** (-A)
    if u <= 0.01:
        return {"absorbance": A, "transmittance": T}

    bcol = beam_color or wavelength_to_hex(wavelength_nm)
    lcol = liquid_color or pal.cyan

    rx = float(rect.left())
    ry = float(rect.top())
    rw = float(rect.width())
    rh = float(rect.height())

    p.save()
    p.setOpacity(p.opacity() * u)
    draw_card(
        p,
        rect,
        fill=pal.panel,
        fill_alpha=0.92,
        border=bcol,
        border_alpha=0.68,
        border_w=1.8,
        radius=18.0,
        palette=pal,
    )

    beam_y = ry + rh * 0.50
    beam_h = min(76.0, rh * 0.24)

    # Emitter box (left)
    src_rect = QtCore.QRectF(rx + 26.0, beam_y - 54.0, 126.0, 108.0)
    draw_card(
        p,
        src_rect,
        fill=pal.bg_top,
        border=bcol,
        border_w=2.0,
        radius=14.0,
        glow=bcol,
        palette=pal,
    )
    draw_text_box(
        p,
        QtCore.QRectF(
            src_rect.left() + 6.0, src_rect.top() + 14.0, src_rect.width() - 12.0, 26.0
        ),
        "LIGHT SOURCE",
        size=12,
        bold=True,
        color=bcol,
        align="center",
        palette=pal,
    )
    draw_text_box(
        p,
        QtCore.QRectF(
            src_rect.left() + 6.0, src_rect.top() + 44.0, src_rect.width() - 12.0, 28.0
        ),
        source_label,
        size=16,
        bold=True,
        family=pal.font_mono,
        color=pal.text,
        align="center",
        palette=pal,
    )
    draw_text_box(
        p,
        QtCore.QRectF(
            src_rect.left() + 6.0, src_rect.top() + 74.0, src_rect.width() - 12.0, 22.0
        ),
        f"{float(wavelength_nm):.0f} nm",
        size=13,
        family=pal.font_mono,
        color=bcol,
        align="center",
        palette=pal,
    )

    # Detector box (right)
    det_w = 178.0 if show_detector else 24.0
    det_rect = QtCore.QRectF(rx + rw - det_w - 26.0, beam_y - 68.0, det_w, 136.0)

    # Cuvette geometry centered between source and detector, width scales with path_frac!
    gap_left = src_rect.right() + 42.0
    gap_right = det_rect.left() - 42.0
    max_cuv_w = max(120.0, gap_right - gap_left)
    cuv_w = max(84.0, max_cuv_w * (0.28 + 0.72 * _clamp01(path_frac)))
    cuv_x0 = 0.5 * (gap_left + gap_right) - cuv_w * 0.5
    cuv_x1 = cuv_x0 + cuv_w
    cuv_h = min(rh * 0.64, 240.0)
    cuv_y0 = beam_y - cuv_h * 0.5
    cuv_rect = QtCore.QRectF(cuv_x0, cuv_y0, cuv_w, cuv_h)

    # 1) Incoming beam (full intensity I_0)
    in_rect = QtCore.QRectF(
        src_rect.right() + 2.0,
        beam_y - beam_h * 0.5,
        max(4.0, cuv_x0 - src_rect.right() - 2.0),
        beam_h,
    )
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(qcol(bcol, 0.34))
    p.drawRect(in_rect)
    p.setBrush(qcol(bcol, 0.72))
    p.drawRect(
        QtCore.QRectF(
            in_rect.left(), beam_y - beam_h * 0.18, in_rect.width(), beam_h * 0.36
        )
    )

    # 2) Cuvette interior liquid tint + exponentially decaying beam strips
    c_frac = _clamp01(concentration_frac)
    p.setBrush(qcol(lcol, 0.06 + 0.22 * c_frac))
    p.drawRoundedRect(cuv_rect, 10.0, 10.0)

    n_strips = 48
    strip_w = cuv_w / float(n_strips)
    for si in range(n_strips):
        frac = (si + 0.5) / float(n_strips)
        local_t = 10.0 ** (-A * frac)
        sx = cuv_x0 + si * strip_w
        p.setBrush(qcol(bcol, 0.34 * local_t))
        p.drawRect(QtCore.QRectF(sx, beam_y - beam_h * 0.5, strip_w + 0.8, beam_h))
        p.setBrush(qcol(bcol, 0.72 * local_t))
        p.drawRect(
            QtCore.QRectF(sx, beam_y - beam_h * 0.18, strip_w + 0.8, beam_h * 0.36)
        )

    # Traveling optical wavelets across the full path (intensity tracks Beer-Lambert!)
    wave_path = QtGui.QPainterPath()
    w_x0 = src_rect.right() + 4.0
    w_x1 = det_rect.left() - 4.0
    n_w = 110
    for i in range(n_w + 1):
        wx = lerp(w_x0, w_x1, i / float(n_w))
        if wx < cuv_x0:
            amp = 1.0
        elif wx <= cuv_x1:
            amp = 10.0 ** (-A * ((wx - cuv_x0) / max(cuv_w, 1.0)))
        else:
            amp = T
        wy = beam_y + math.sin((wx - w_x0) * 0.065 - float(phase) * 4.5) * (
            beam_h * 0.34 * max(0.08, math.sqrt(amp))
        )
        if i == 0:
            wave_path.moveTo(wx, wy)
        else:
            wave_path.lineTo(wx, wy)
    p.setPen(
        QtGui.QPen(qcol("#FFFFFF", 0.58), 1.8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
    )
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(wave_path)

    # Deterministic solute molecule cloud (count proportional to concentration_frac)
    max_mols = 96
    n_mols = int(round(max_mols * c_frac))
    p.setPen(QtCore.Qt.NoPen)
    for mi in range(n_mols):
        # Uncorrelated 2D R2 plastic-constant quasirandom coordinates mod 1.0 (isotropic, zero flicker)
        u_x = ((mi + 1) * 0.7548776662466927 + 0.13) % 1.0
        u_y = ((mi + 1) * 0.5698402909980532 + 0.27) % 1.0
        fx = 0.05 + 0.90 * u_x
        fy = 0.07 + 0.86 * u_y
        mx = cuv_x0 + fx * cuv_w
        my = cuv_y0 + fy * cuv_h
        in_beam = abs(my - beam_y) <= beam_h * 0.52
        if in_beam and A > 0.05:
            local_t = 10.0 ** (-A * fx)
            flash = 0.20 + 0.28 * (0.5 + 0.5 * math.sin(float(phase) * 4.0 + mi * 1.7))
            p.setBrush(qcol(bcol, flash * local_t))
            p.drawEllipse(QtCore.QPointF(mx, my), 9.0, 9.0)
        p.setBrush(qcol(lcol, 0.85 if in_beam else 0.55))
        p.drawEllipse(QtCore.QPointF(mx, my), 4.0, 4.0)

    # Crisp quartz glass walls of cuvette
    p.setPen(QtGui.QPen(qcol("#E2E8F0", 0.78), 2.6))
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawRoundedRect(cuv_rect, 10.0, 10.0)

    # Path length bracket below cuvette
    draw_curly_brace(
        p,
        cuv_rect,
        direction="bottom",
        progress=u,
        color=pal.amber,
        depth=12.0,
        gap=6.0,
        label=path_label,
        label_size=15,
        palette=pal,
    )

    # 3) Outgoing attenuated beam (intensity I = I_0 * 10^-A)
    out_rect = QtCore.QRectF(
        cuv_x1, beam_y - beam_h * 0.5, max(4.0, det_rect.left() - cuv_x1 - 2.0), beam_h
    )
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(qcol(bcol, 0.34 * T))
    p.drawRect(out_rect)
    p.setBrush(qcol(bcol, 0.72 * T))
    p.drawRect(
        QtCore.QRectF(
            out_rect.left(), beam_y - beam_h * 0.18, out_rect.width(), beam_h * 0.36
        )
    )

    # 4) Photodetector readout card
    if show_detector:
        det_border = (
            pal.green if 0.1 <= A <= 1.2 else (pal.amber if A < 0.1 else pal.red)
        )
        draw_card(
            p,
            det_rect,
            fill=pal.bg_top,
            border=det_border,
            border_w=2.0,
            radius=14.0,
            glow=det_border,
            palette=pal,
        )
        draw_text_box(
            p,
            QtCore.QRectF(
                det_rect.left() + 8.0,
                det_rect.top() + 10.0,
                det_rect.width() - 16.0,
                22.0,
            ),
            "DETECTOR",
            size=12,
            bold=True,
            color=det_border,
            align="center",
            palette=pal,
        )
        draw_text_box(
            p,
            QtCore.QRectF(
                det_rect.left() + 8.0,
                det_rect.top() + 36.0,
                det_rect.width() - 16.0,
                32.0,
            ),
            f"T = {T * 100.0:.1f}%",
            size=20,
            bold=True,
            family=pal.font_mono,
            color=bcol,
            align="center",
            palette=pal,
        )
        draw_text_box(
            p,
            QtCore.QRectF(
                det_rect.left() + 8.0,
                det_rect.top() + 72.0,
                det_rect.width() - 16.0,
                32.0,
            ),
            f"A = {A:.2f}",
            size=22,
            bold=True,
            family=pal.font_mono,
            color=pal.amber,
            align="center",
            palette=pal,
        )
        draw_pill(
            p,
            det_rect.center().x(),
            det_rect.bottom() - 18.0,
            f"Absorbed {(1.0 - T) * 100.0:.1f}%",
            bg=det_border,
            bg_alpha=0.20,
            border=det_border,
            fg=det_border,
            font_size=12,
            pad_x=10.0,
            pad_y=3.0,
            palette=pal,
        )
    p.restore()
    return {"absorbance": A, "transmittance": T}


def draw_scatter_with_fit(
    p: Any,
    plane: NumberPlane,
    points: Sequence[tuple[float, float]],
    *,
    ideal_fn: Callable[[float], float] | None = None,
    fit_fn: Callable[[float], float] | None = None,
    point_color: str = "#F7D060",
    ideal_color: str = "#58C4DD",
    fit_color: str = "#FC6255",
    progress: float = 1.0,
    ideal_label: str = "",
    fit_label: str = "",
    palette: Any = None,
) -> None:
    """Plot measured lab data dots alongside an ideal linear law and real-world roll-off."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import qcol

    u = smooth(progress)
    if u <= 0.01:
        return
    pal = _resolve_palette(palette)

    if ideal_fn is not None:
        draw_function_graph(
            p,
            plane,
            ideal_fn,
            progress=u,
            color=ideal_color,
            width=2.8,
            glow=False,
            show_tracer=False,
            label=ideal_label,
            palette=pal,
        )
    if fit_fn is not None:
        draw_function_graph(
            p,
            plane,
            fit_fn,
            progress=u,
            color=fit_color,
            width=3.2,
            glow=True,
            show_tracer=False,
            label=fit_label,
            palette=pal,
        )

    p.save()
    p.setClipRect(plane.rect, QtCore.Qt.IntersectClip)
    n = len(points)
    for idx, (xv, yv) in enumerate(points):
        pu = lagged_progress(u, idx, max(1, n), lag_ratio=0.18)
        if pu <= 0.02:
            continue
        px, py = plane.c2p(xv, yv)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(point_color, 0.30 * pu))
        p.drawEllipse(QtCore.QPointF(px, py), 11.0 * pu, 11.0 * pu)
        p.setPen(QtGui.QPen(QtGui.QColor("#070B12"), 1.6))
        p.setBrush(qcol(point_color, 0.96 * pu))
        p.drawEllipse(QtCore.QPointF(px, py), 5.6 * pu, 5.6 * pu)
    p.restore()


__all__ = [
    "draw_curl_loop",
    "draw_em_wave_3d",
    "draw_gaussian_surface",
    "draw_light_beam_cuvette",
    "draw_scatter_with_fit",
    "draw_spectrum_bar",
    "draw_vector_field_2d",
    "wavelength_to_hex",
]
