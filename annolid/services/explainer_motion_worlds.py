"""3Blue1Brown mathematical worlds, NumberPlane, graphs, sliders, and signal flows.

Extracted from :mod:`annolid.services.explainer_motion`. All ``qtpy`` imports
remain lazy so lean ``annolid[gui]`` installs import cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

from annolid.services.explainer_motion_core import (
    _clamp01,
    _resolve_palette,
    draw_text_box,
    lerp,
    smooth,
)

# ---------------------------------------------------------------------------
# 7. 3Blue1Brown Mathematical Worlds: NumberPlane, Graphs, Linear Transforms
# ---------------------------------------------------------------------------


@dataclass
class NumberPlane:
    """Manim-style 2D mathematical coordinate plane with ``c2p`` / ``p2c`` transforms."""

    rect: Any
    x_range: tuple[float, float, float] = (-4.0, 4.0, 1.0)
    y_range: tuple[float, float, float] = (-3.0, 3.0, 1.0)
    x_label: str = "x"
    y_label: str = "y"
    grid_color: str = "#58C4DD"
    axis_color: str = "#E2E8F0"
    equal_aspect: bool = False

    def _effective_bounds(self) -> tuple[float, float, float, float]:
        x0, x1 = float(self.x_range[0]), float(self.x_range[1])
        y0, y1 = float(self.y_range[0]), float(self.y_range[1])
        if not self.equal_aspect:
            return x0, x1, y0, y1
        rw = max(float(self.rect.width()), 1e-6)
        rh = max(float(self.rect.height()), 1e-6)
        x_span = max(x1 - x0, 1e-6)
        y_span = max(y1 - y0, 1e-6)
        # Pick isotropic pixel-per-unit scale that preserves the requested spans
        ppu = min(rw / x_span, rh / y_span)
        eff_x = rw / max(ppu, 1e-6)
        eff_y = rh / max(ppu, 1e-6)
        xm = 0.5 * (x0 + x1)
        ym = 0.5 * (y0 + y1)
        return xm - 0.5 * eff_x, xm + 0.5 * eff_x, ym - 0.5 * eff_y, ym + 0.5 * eff_y

    @property
    def x_min(self) -> float:
        return self._effective_bounds()[0]

    @property
    def x_max(self) -> float:
        return self._effective_bounds()[1]

    @property
    def x_step(self) -> float:
        return max(1e-6, float(self.x_range[2]))

    @property
    def y_min(self) -> float:
        return self._effective_bounds()[2]

    @property
    def y_max(self) -> float:
        return self._effective_bounds()[3]

    @property
    def y_step(self) -> float:
        return max(1e-6, float(self.y_range[2]))

    def c2p(self, x: float, y: float) -> tuple[float, float]:
        """Convert math coordinates ``(x, y)`` to canvas pixel ``(px, py)``."""
        rx = float(self.rect.x())
        ry = float(self.rect.y())
        rw = float(self.rect.width())
        rh = float(self.rect.height())
        fx = (float(x) - self.x_min) / max(self.x_max - self.x_min, 1e-6)
        fy = (float(y) - self.y_min) / max(self.y_max - self.y_min, 1e-6)
        return rx + fx * rw, ry + (1.0 - fy) * rh

    def p2c(self, px: float, py: float) -> tuple[float, float]:
        """Convert canvas pixel ``(px, py)`` back to math coordinates ``(x, y)``."""
        rx = float(self.rect.x())
        ry = float(self.rect.y())
        rw = max(float(self.rect.width()), 1e-6)
        rh = max(float(self.rect.height()), 1e-6)
        fx = (float(px) - rx) / rw
        fy = 1.0 - (float(py) - ry) / rh
        return (
            self.x_min + fx * (self.x_max - self.x_min),
            self.y_min + fy * (self.y_max - self.y_min),
        )

    def _grid_ticks(self, lo: float, hi: float, step: float) -> list[float]:
        ticks: list[float] = []
        k0 = int(math.ceil(lo / step - 1e-9))
        k1 = int(math.floor(hi / step + 1e-9))
        for k in range(k0, min(k1 + 1, k0 + 200)):
            val = k * step
            if abs(val) < 1e-9:
                val = 0.0
            ticks.append(val)
        return ticks

    def draw(
        self,
        p: Any,
        *,
        progress: float = 1.0,
        show_grid: bool = True,
        show_ticks: bool = True,
        show_labels: bool = True,
        bg_alpha: float = 0.55,
        palette: Any = None,
    ) -> None:
        """Render the 3Blue1Brown-style blue coordinate grid and labeled axes."""
        from qtpy import QtCore, QtGui

        from annolid.services.explainer_video_board import make_font, qcol

        u = smooth(progress)
        if u <= 0.005:
            return
        pal = _resolve_palette(palette)
        p.save()
        p.setClipRect(
            self.rect.adjusted(-48.0, -32.0, 48.0, 38.0), QtCore.Qt.IntersectClip
        )

        if bg_alpha > 0.01:
            p.setPen(QtGui.QPen(qcol(self.grid_color, 0.35 * u), 1.4))
            p.setBrush(QtGui.QColor(8, 14, 26, int(round(255 * bg_alpha * u))))
            p.drawRoundedRect(self.rect, 14.0, 14.0)

        ox, oy = self.c2p(0.0, 0.0)
        ox_clamped = max(float(self.rect.left()), min(float(self.rect.right()), ox))
        oy_clamped = max(float(self.rect.top()), min(float(self.rect.bottom()), oy))

        if show_grid:
            x_ticks = self._grid_ticks(self.x_min, self.x_max, self.x_step)
            y_ticks = self._grid_ticks(self.y_min, self.y_max, self.y_step)
            p.setPen(QtGui.QPen(qcol(self.grid_color, 0.24 * u), 1.2))
            for xv in x_ticks:
                px, _ = self.c2p(xv, 0.0)
                y_a = lerp(oy_clamped, float(self.rect.top()), u)
                y_b = lerp(oy_clamped, float(self.rect.bottom()), u)
                p.drawLine(QtCore.QPointF(px, y_a), QtCore.QPointF(px, y_b))
            for yv in y_ticks:
                _, py = self.c2p(0.0, yv)
                x_a = lerp(ox_clamped, float(self.rect.left()), u)
                x_b = lerp(ox_clamped, float(self.rect.right()), u)
                p.drawLine(QtCore.QPointF(x_a, py), QtCore.QPointF(x_b, py))

        # Main axes growing outward from origin
        p.setPen(
            QtGui.QPen(
                qcol(self.axis_color, 0.92 * u),
                2.2,
                QtCore.Qt.SolidLine,
                QtCore.Qt.RoundCap,
            )
        )
        x_lo = lerp(ox_clamped, float(self.rect.left()), u)
        x_hi = lerp(ox_clamped, float(self.rect.right()), u)
        y_hi = lerp(oy_clamped, float(self.rect.top()), u)
        y_lo = lerp(oy_clamped, float(self.rect.bottom()), u)
        p.drawLine(QtCore.QPointF(x_lo, oy_clamped), QtCore.QPointF(x_hi, oy_clamped))
        p.drawLine(QtCore.QPointF(ox_clamped, y_lo), QtCore.QPointF(ox_clamped, y_hi))

        # Axis arrowheads
        if u > 0.65:
            ah = 9.0
            p.drawLine(
                QtCore.QPointF(x_hi, oy_clamped),
                QtCore.QPointF(x_hi - ah, oy_clamped - 5.0),
            )
            p.drawLine(
                QtCore.QPointF(x_hi, oy_clamped),
                QtCore.QPointF(x_hi - ah, oy_clamped + 5.0),
            )
            p.drawLine(
                QtCore.QPointF(ox_clamped, y_hi),
                QtCore.QPointF(ox_clamped - 5.0, y_hi + ah),
            )
            p.drawLine(
                QtCore.QPointF(ox_clamped, y_hi),
                QtCore.QPointF(ox_clamped + 5.0, y_hi + ah),
            )

        if show_ticks and u > 0.35:
            tick_a = smooth((u - 0.35) / 0.65)
            p.setFont(make_font(pal.font_mono, 13))
            p.setPen(qcol(pal.muted, 0.92 * tick_a))
            for xv in self._grid_ticks(self.x_min, self.x_max, self.x_step):
                if abs(xv) < 1e-9:
                    continue
                px, _ = self.c2p(xv, 0.0)
                lbl = f"{xv:g}"
                p.drawText(
                    QtCore.QRectF(px - 24.0, oy_clamped + 6.0, 48.0, 20.0),
                    QtCore.Qt.AlignCenter,
                    lbl,
                )
            for yv in self._grid_ticks(self.y_min, self.y_max, self.y_step):
                if abs(yv) < 1e-9:
                    continue
                _, py = self.c2p(0.0, yv)
                lbl = f"{yv:g}"
                p.drawText(
                    QtCore.QRectF(ox_clamped - 54.0, py - 10.0, 46.0, 20.0),
                    QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                    lbl,
                )

        if show_labels and u > 0.50:
            lbl_a = smooth((u - 0.50) / 0.50)
            lfont = make_font(pal.font_note, 19, bold=True, italic=True)
            p.setFont(lfont)
            fm = QtGui.QFontMetricsF(lfont)
            p.setPen(qcol(self.axis_color, 0.95 * lbl_a))
            if self.x_label:
                xlw = max(56.0, fm.horizontalAdvance(self.x_label) + 14.0)
                max_xlw = max(56.0, float(self.rect.width()) - 16.0)
                w_x = min(xlw, max_xlw)
                p.drawText(
                    QtCore.QRectF(
                        float(self.rect.right()) - w_x - 6.0,
                        oy_clamped - 34.0,
                        w_x,
                        26.0,
                    ),
                    QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                    self.x_label,
                )
            if self.y_label:
                ylw = max(80.0, fm.horizontalAdvance(self.y_label) + 14.0)
                max_ylw = max(80.0, float(self.rect.right()) - ox_clamped - 16.0)
                p.drawText(
                    QtCore.QRectF(
                        ox_clamped + 10.0,
                        float(self.rect.top()) + 4.0,
                        min(ylw, max_ylw),
                        26.0,
                    ),
                    QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                    self.y_label,
                )
        p.restore()

    def draw_transformed_grid(
        self,
        p: Any,
        matrix: tuple[tuple[float, float], tuple[float, float]],
        *,
        progress: float = 1.0,
        show_ghost_grid: bool = True,
        show_basis_vectors: bool = True,
        show_unit_area: bool = True,
        grid_color: str = "#58C4DD",
        i_hat_color: str = "#83C167",
        j_hat_color: str = "#FC6255",
        area_color: str = "#F7D060",
        palette: Any = None,
    ) -> float:
        """Iconic 3Blue1Brown Essence of Linear Algebra 2x2 grid transformation!

        Smoothly warps the coordinate grid from identity ``I`` to ``matrix`` at
        ``progress`` in ``[0, 1]``, highlights the transformed basis vectors
        ``i-hat`` and ``j-hat``, shades the transformed unit square (area = |det|),
        and returns the instantaneous determinant.
        """
        from qtpy import QtCore, QtGui

        from annolid.services.explainer_video_board import qcol

        u = smooth(progress)
        a = lerp(1.0, float(matrix[0][0]), u)
        b = lerp(0.0, float(matrix[0][1]), u)
        c = lerp(0.0, float(matrix[1][0]), u)
        d = lerp(1.0, float(matrix[1][1]), u)
        det = a * d - b * c

        def _warp(x: float, y: float) -> tuple[float, float]:
            return self.c2p(a * x + b * y, c * x + d * y)

        if show_ghost_grid:
            self.draw(
                p,
                progress=1.0,
                show_grid=True,
                show_ticks=False,
                show_labels=False,
                bg_alpha=0.60,
                palette=palette,
            )

        p.save()
        p.setClipRect(self.rect, QtCore.Qt.IntersectClip)

        # Warped unit square showing determinant scaling
        if show_unit_area:
            poly = QtGui.QPolygonF(
                [
                    QtCore.QPointF(*_warp(0.0, 0.0)),
                    QtCore.QPointF(*_warp(1.0, 0.0)),
                    QtCore.QPointF(*_warp(1.0, 1.0)),
                    QtCore.QPointF(*_warp(0.0, 1.0)),
                ]
            )
            p.setPen(QtGui.QPen(qcol(area_color, 0.85), 1.8))
            p.setBrush(qcol(area_color, 0.22))
            p.drawPolygon(poly)

        # Warped grid lines
        span_x = max(abs(self.x_min), abs(self.x_max)) + 3.0
        span_y = max(abs(self.y_min), abs(self.y_max)) + 3.0
        for xv in self._grid_ticks(-span_x, span_x, self.x_step):
            is_axis = abs(xv) < 1e-9
            p.setPen(
                QtGui.QPen(
                    qcol(
                        "#FFFFFF" if is_axis else grid_color, 0.88 if is_axis else 0.52
                    ),
                    2.2 if is_axis else 1.5,
                )
            )
            p0 = QtCore.QPointF(*_warp(xv, -span_y))
            p1 = QtCore.QPointF(*_warp(xv, span_y))
            p.drawLine(p0, p1)

        for yv in self._grid_ticks(-span_y, span_y, self.y_step):
            is_axis = abs(yv) < 1e-9
            p.setPen(
                QtGui.QPen(
                    qcol(
                        "#FFFFFF" if is_axis else grid_color, 0.88 if is_axis else 0.52
                    ),
                    2.2 if is_axis else 1.5,
                )
            )
            p0 = QtCore.QPointF(*_warp(-span_x, yv))
            p1 = QtCore.QPointF(*_warp(span_x, yv))
            p.drawLine(p0, p1)

        if show_basis_vectors:
            a_lbl = 0.0 if abs(a) < 0.05 else a
            b_lbl = 0.0 if abs(b) < 0.05 else b
            c_lbl = 0.0 if abs(c) < 0.05 else c
            d_lbl = 0.0 if abs(d) < 0.05 else d
            draw_vector_2d(
                p,
                self,
                a,
                c,
                color=i_hat_color,
                label=f"î ({a_lbl:.1f}, {c_lbl:.1f})",
                width=4.0,
                palette=palette,
            )
            draw_vector_2d(
                p,
                self,
                b,
                d,
                color=j_hat_color,
                label=f"ĵ ({b_lbl:.1f}, {d_lbl:.1f})",
                width=4.0,
                palette=palette,
            )
        p.restore()
        return det


def draw_vector_2d(
    p: Any,
    plane: NumberPlane,
    vx: float,
    vy: float,
    *,
    origin: tuple[float, float] = (0.0, 0.0),
    color: str = "#83C167",
    width: float = 3.6,
    head: float = 13.0,
    progress: float = 1.0,
    label: str = "",
    show_components: bool = False,
    palette: Any = None,
) -> tuple[float, float]:
    """Draw a glowing 2D math vector on ``plane`` with optional component projections."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import make_font, qcol

    u = smooth(progress)
    ox, oy = plane.c2p(origin[0], origin[1])
    tx_full, ty_full = plane.c2p(origin[0] + vx, origin[1] + vy)
    tx = lerp(ox, tx_full, u)
    ty = lerp(oy, ty_full, u)
    if u <= 0.01:
        return (ox, oy)

    pal = _resolve_palette(palette)
    p.save()
    if show_components:
        cx_px, cy_px = plane.c2p(origin[0] + vx * u, origin[1])
        dash_pen = QtGui.QPen(qcol(color, 0.45), 1.6, QtCore.Qt.DashLine)
        p.setPen(dash_pen)
        p.drawLine(QtCore.QPointF(ox, oy), QtCore.QPointF(cx_px, cy_px))
        p.drawLine(QtCore.QPointF(cx_px, cy_px), QtCore.QPointF(tx, ty))

    # Glow + crisp shaft
    p.setPen(
        QtGui.QPen(
            qcol(color, 0.25), width + 5.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap
        )
    )
    p.drawLine(QtCore.QPointF(ox, oy), QtCore.QPointF(tx, ty))
    p.setPen(
        QtGui.QPen(qcol(color, 0.96), width, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
    )
    p.drawLine(QtCore.QPointF(ox, oy), QtCore.QPointF(tx, ty))

    # Filled triangular arrowhead
    ang = math.atan2(ty - oy, tx - ox)
    if math.hypot(tx - ox, ty - oy) > 6.0:
        tip = QtCore.QPointF(tx, ty)
        left_pt = QtCore.QPointF(
            tx - head * math.cos(ang - 0.42), ty - head * math.sin(ang - 0.42)
        )
        right_pt = QtCore.QPointF(
            tx - head * math.cos(ang + 0.42), ty - head * math.sin(ang + 0.42)
        )
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(color, 0.96))
        p.drawPolygon(QtGui.QPolygonF([tip, left_pt, right_pt]))

    if label and u > 0.45:
        la = smooth((u - 0.45) / 0.55)
        p.setFont(make_font(pal.font_mono, 15, bold=True))
        p.setPen(qcol(color, 0.98 * la))
        lx = tx + 10.0 * math.cos(ang) + 8.0
        ly = ty + 10.0 * math.sin(ang) - 10.0
        p.drawText(QtCore.QPointF(lx, ly), label)
    p.restore()
    return (tx, ty)


def draw_function_graph(
    p: Any,
    plane: NumberPlane,
    fn: Callable[[float], float],
    *,
    x_min: float | None = None,
    x_max: float | None = None,
    samples: int = 240,
    progress: float = 1.0,
    color: str = "#F7D060",
    width: float = 3.6,
    glow: bool = True,
    fill_under: bool = False,
    fill_alpha: float = 0.18,
    riemann_n: int = 0,
    tangent_x: float | None = None,
    tangent_color: str = "#83C167",
    tangent_span: float = 1.35,
    show_tracer: bool = True,
    label: str = "",
    palette: Any = None,
) -> tuple[float, float] | None:
    """Draw a smooth Manim-style animated function curve on ``plane``.

    Supports:
    - Progressive ``Create`` drawing with glowing tracer bead
    - Optional area shading under curve (``fill_under=True``)
    - Optional animated Riemann sum rectangles (``riemann_n > 0``)
    - Optional live tangent line + numerical derivative slope badge at ``tangent_x``
    """
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import make_font, qcol

    u = smooth(progress)
    if u <= 0.005:
        return None
    pal = _resolve_palette(palette)
    lo = plane.x_min if x_min is None else float(x_min)
    hi = plane.x_max if x_max is None else float(x_max)
    hi_cur = lerp(lo, hi, u)
    n_pts = max(8, int(round(samples * u)))

    pts: list[tuple[float, float, float, float]] = []
    for i in range(n_pts + 1):
        xv = lerp(lo, hi_cur, i / float(n_pts))
        try:
            yv = float(fn(xv))
        except Exception:
            continue
        if not math.isfinite(yv):
            continue
        if abs(yv) > 1e5:
            continue
        px, py = plane.c2p(xv, yv)
        pts.append((xv, yv, px, py))

    if len(pts) < 2:
        return None

    p.save()
    p.setClipRect(plane.rect, QtCore.Qt.IntersectClip)

    # Optional Riemann rectangles
    if riemann_n > 0:
        n_bars = int(riemann_n)
        dx = (hi - lo) / float(n_bars)
        _, y_zero = plane.c2p(0.0, 0.0)
        for bi in range(n_bars):
            bx0 = lo + bi * dx
            bx1 = bx0 + dx
            if bx0 > hi_cur:
                break
            bmid = bx0 + 0.5 * dx
            try:
                by = float(fn(bmid))
            except Exception:
                continue
            if not math.isfinite(by):
                continue
            p_x0, p_y = plane.c2p(bx0, by)
            p_x1, _ = plane.c2p(min(bx1, hi_cur), by)
            bar_rect = QtCore.QRectF(
                min(p_x0, p_x1),
                min(p_y, y_zero),
                max(1.0, abs(p_x1 - p_x0) - 1.5),
                abs(y_zero - p_y),
            )
            p.setPen(QtGui.QPen(qcol(color, 0.65), 1.1))
            p.setBrush(qcol(color, 0.24))
            p.drawRect(bar_rect)

    # Optional shaded area under curve
    if fill_under:
        _, y_zero = plane.c2p(0.0, 0.0)
        area = QtGui.QPainterPath()
        area.moveTo(pts[0][2], y_zero)
        for _, _, px, py in pts:
            area.lineTo(px, py)
        area.lineTo(pts[-1][2], y_zero)
        area.closeSubpath()
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(color, fill_alpha))
        p.drawPath(area)

    # Main curve path (splitting across steep discontinuities)
    path = QtGui.QPainterPath()
    started = False
    prev_py = 0.0
    max_jump = float(plane.rect.height()) * 0.95
    for _, _, px, py in pts:
        if not started or abs(py - prev_py) > max_jump:
            path.moveTo(px, py)
            started = True
        else:
            path.lineTo(px, py)
        prev_py = py

    if glow:
        p.setPen(
            QtGui.QPen(
                qcol(color, 0.24),
                width + 6.0,
                QtCore.Qt.SolidLine,
                QtCore.Qt.RoundCap,
                QtCore.Qt.RoundJoin,
            )
        )
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawPath(path)

    p.setPen(
        QtGui.QPen(
            qcol(color, 0.98),
            width,
            QtCore.Qt.SolidLine,
            QtCore.Qt.RoundCap,
            QtCore.Qt.RoundJoin,
        )
    )
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(path)

    # Leading glowing tracer dot during draw-in
    tip_px, tip_py = pts[-1][2], pts[-1][3]
    if show_tracer and 0.03 < u < 0.99:
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(color, 0.35))
        p.drawEllipse(QtCore.QPointF(tip_px, tip_py), 12.0, 12.0)
        p.setBrush(QtGui.QColor("#FFFFFF"))
        p.drawEllipse(QtCore.QPointF(tip_px, tip_py), 4.5, 4.5)

    # Optional live tangent line + slope badge at tangent_x
    if tangent_x is not None:
        tx = float(tangent_x)
        eps = max(1e-4, (hi - lo) * 1e-4)
        try:
            ty = float(fn(tx))
            slope = (float(fn(tx + eps)) - float(fn(tx - eps))) / (2.0 * eps)
        except Exception:
            ty, slope = float("nan"), float("nan")
        if math.isfinite(ty) and math.isfinite(slope):
            t0x, t0y = plane.c2p(tx - tangent_span, ty - slope * tangent_span)
            t1x, t1y = plane.c2p(tx + tangent_span, ty + slope * tangent_span)
            cx_px, cy_px = plane.c2p(tx, ty)
            # Dashed drop line to x-axis
            _, y_axis_px = plane.c2p(tx, 0.0)
            p.setPen(QtGui.QPen(qcol(tangent_color, 0.45), 1.6, QtCore.Qt.DashLine))
            p.drawLine(QtCore.QPointF(cx_px, cy_px), QtCore.QPointF(cx_px, y_axis_px))
            # Tangent line
            p.setPen(
                QtGui.QPen(
                    qcol(tangent_color, 0.94),
                    2.8,
                    QtCore.Qt.SolidLine,
                    QtCore.Qt.RoundCap,
                )
            )
            p.drawLine(QtCore.QPointF(t0x, t0y), QtCore.QPointF(t1x, t1y))
            # Glowing contact dot
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(qcol(tangent_color, 0.35))
            p.drawEllipse(QtCore.QPointF(cx_px, cy_px), 13.0, 13.0)
            p.setBrush(QtGui.QColor(tangent_color))
            p.drawEllipse(QtCore.QPointF(cx_px, cy_px), 5.5, 5.5)
            # Slope readout badge (flip left near right edge so it never clips)
            slope_txt = f"x={tx:.2f}, slope={slope:+.2f}"
            sfont = make_font(pal.font_mono, 14, bold=True)
            p.setFont(sfont)
            fm = QtGui.QFontMetricsF(sfont)
            sw = fm.horizontalAdvance(slope_txt) + 18.0
            sh = fm.height() + 8.0
            if cx_px + 14.0 + sw > float(plane.rect.right()) - 10.0:
                bx = max(float(plane.rect.left()) + 10.0, cx_px - sw - 14.0)
            else:
                bx = cx_px + 14.0
            by = max(
                float(plane.rect.top()) + 10.0,
                min(float(plane.rect.bottom()) - sh - 10.0, cy_px - sh - 10.0),
            )
            brect = QtCore.QRectF(bx, by, sw, sh)
            p.setPen(QtGui.QPen(qcol(tangent_color, 0.85), 1.4))
            p.setBrush(QtGui.QColor(9, 15, 28, 224))
            p.drawRoundedRect(brect, 7.0, 7.0)
            p.setPen(QtGui.QColor(tangent_color))
            p.drawText(brect, QtCore.Qt.AlignCenter, slope_txt)

    if label and u > 0.70:
        la = smooth((u - 0.70) / 0.30)
        lfont = make_font(pal.font_ui, 15, bold=True)
        p.setFont(lfont)
        fm = QtGui.QFontMetricsF(lfont)
        lw = fm.horizontalAdvance(label) + 14.0
        lh = fm.height() + 6.0
        # Anchor to the last visible point inside plane.rect so steep curves exiting
        # the top/bottom still show their label cleanly inside the axes.
        vis_px, vis_py = tip_px, tip_py
        for _xv, _yv, px_i, py_i in reversed(pts):
            if (
                float(plane.rect.left()) + 8.0
                <= px_i
                <= float(plane.rect.right()) - 8.0
                and float(plane.rect.top()) + 8.0
                <= py_i
                <= float(plane.rect.bottom()) - 8.0
            ):
                vis_px, vis_py = px_i, py_i
                break
        lx = max(
            float(plane.rect.left()) + 10.0,
            min(float(plane.rect.right()) - lw - 10.0, vis_px - lw * 0.5),
        )
        ly = max(
            float(plane.rect.top()) + 10.0,
            min(float(plane.rect.bottom()) - lh - 38.0, vis_py - lh - 8.0),
        )
        lrect = QtCore.QRectF(lx, ly, lw, lh)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(9, 15, 28, int(round(190 * la))))
        p.drawRoundedRect(lrect, 6.0, 6.0)
        p.setPen(qcol(color, 0.98 * la))
        p.drawText(lrect, QtCore.Qt.AlignCenter, label)

    p.restore()
    return (tip_px, tip_py)


def draw_number_line(
    p: Any,
    x0: float,
    x1: float,
    y: float,
    v_min: float,
    v_max: float,
    *,
    step: float = 1.0,
    markers: Sequence[tuple[float, str, str]] = (),
    highlight_interval: tuple[float, float, str] | None = None,
    progress: float = 1.0,
    palette: Any = None,
) -> Callable[[float], float]:
    """Draw a 1D Manim ``NumberLine`` with animated tracking beads and interval highlight."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import make_font, qcol

    pal = _resolve_palette(palette)
    u = smooth(progress)
    span = max(float(v_max) - float(v_min), 1e-6)

    def to_px(val: float) -> float:
        return float(x0) + ((float(val) - float(v_min)) / span) * (
            float(x1) - float(x0)
        )

    if u <= 0.01:
        return to_px

    p.save()
    mid = (float(x0) + float(x1)) * 0.5
    cur_x0 = lerp(mid, float(x0), u)
    cur_x1 = lerp(mid, float(x1), u)

    if highlight_interval is not None:
        ia, ib, icol = highlight_interval
        px_a, px_b = to_px(ia), to_px(ib)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(icol, 0.25 * u))
        p.drawRoundedRect(
            QtCore.QRectF(min(px_a, px_b), y - 10.0, abs(px_b - px_a), 20.0),
            8.0,
            8.0,
        )

    p.setPen(
        QtGui.QPen(
            qcol(pal.subtext, 0.90 * u), 2.6, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap
        )
    )
    p.drawLine(QtCore.QPointF(cur_x0, y), QtCore.QPointF(cur_x1, y))

    # Ticks
    st = max(1e-6, float(step))
    k0 = int(math.ceil(v_min / st - 1e-9))
    k1 = int(math.floor(v_max / st + 1e-9))
    p.setFont(make_font(pal.font_mono, 14))
    for k in range(k0, min(k1 + 1, k0 + 80)):
        tv = k * st
        if abs(tv) < 1e-9:
            tv = 0.0
        tx = to_px(tv)
        if tx < cur_x0 - 1.0 or tx > cur_x1 + 1.0:
            continue
        p.setPen(QtGui.QPen(qcol(pal.subtext, 0.78 * u), 1.8))
        p.drawLine(QtCore.QPointF(tx, y - 7.0), QtCore.QPointF(tx, y + 7.0))
        p.setPen(qcol(pal.muted, 0.90 * u))
        p.drawText(
            QtCore.QRectF(tx - 28.0, y + 12.0, 56.0, 22.0),
            QtCore.Qt.AlignCenter,
            f"{tv:g}",
        )

    # Animated tracking beads
    for m_val, m_label, m_color in markers:
        mx = to_px(m_val)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(m_color, 0.30 * u))
        p.drawEllipse(QtCore.QPointF(mx, y), 14.0, 14.0)
        p.setBrush(qcol(m_color, 0.98 * u))
        p.drawEllipse(QtCore.QPointF(mx, y), 6.5, 6.5)
        if m_label:
            p.setFont(make_font(pal.font_ui, 15, bold=True))
            p.setPen(qcol(m_color, 0.98 * u))
            p.drawText(
                QtCore.QRectF(mx - 80.0, y - 42.0, 160.0, 26.0),
                QtCore.Qt.AlignCenter,
                m_label,
            )
    p.restore()
    return to_px


# ---------------------------------------------------------------------------
# 8. Live Parameter Slider, Morphing Bars & Animated Signal Flow
# ---------------------------------------------------------------------------


def draw_parameter_slider(
    p: Any,
    rect: Any,
    label: str,
    value: float,
    v_min: float,
    v_max: float,
    *,
    color: str = "#F7D060",
    fmt: str = "{:.2f}",
    subtitle: str = "",
    alpha: float = 1.0,
    palette: Any = None,
) -> None:
    """Draw a glowing 3Blue1Brown live ``ValueTracker`` parameter dial/slider."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import draw_card, make_font, qcol

    if alpha <= 0.01:
        return
    pal = _resolve_palette(palette)
    frac = _clamp01(
        (float(value) - float(v_min)) / max(float(v_max) - float(v_min), 1e-6)
    )

    p.save()
    p.setOpacity(_clamp01(alpha))
    draw_card(
        p,
        rect,
        fill=pal.panel,
        fill_alpha=0.94,
        border=color,
        border_alpha=0.80,
        border_w=1.8,
        radius=14.0,
        palette=pal,
    )

    x0 = float(rect.left()) + 24.0
    x1 = float(rect.right()) - 24.0
    top_y = float(rect.top()) + 14.0

    # Header: label left, live numeric value right
    p.setFont(make_font(pal.font_ui, 17, bold=True))
    p.setPen(QtGui.QColor(pal.text))
    p.drawText(
        QtCore.QRectF(x0, top_y, (x1 - x0) * 0.65, 28.0),
        QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
        label,
    )

    val_str = fmt.format(float(value))
    p.setFont(make_font(pal.font_mono, 22, bold=True))
    p.setPen(QtGui.QColor(color))
    p.drawText(
        QtCore.QRectF(x0, top_y - 2.0, x1 - x0, 30.0),
        QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
        val_str,
    )

    # Track
    track_y = float(rect.top()) + float(rect.height()) * (0.60 if subtitle else 0.68)
    p.setPen(
        QtGui.QPen(qcol(pal.border, 0.90), 6.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
    )
    p.drawLine(QtCore.QPointF(x0 + 4.0, track_y), QtCore.QPointF(x1 - 4.0, track_y))

    knob_x = lerp(x0 + 4.0, x1 - 4.0, frac)
    p.setPen(
        QtGui.QPen(qcol(color, 0.95), 6.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
    )
    p.drawLine(QtCore.QPointF(x0 + 4.0, track_y), QtCore.QPointF(knob_x, track_y))

    # Glowing knob
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(qcol(color, 0.30))
    p.drawEllipse(QtCore.QPointF(knob_x, track_y), 16.0, 16.0)
    p.setBrush(QtGui.QColor(color))
    p.drawEllipse(QtCore.QPointF(knob_x, track_y), 9.0, 9.0)
    p.setBrush(QtGui.QColor("#0B1221"))
    p.drawEllipse(QtCore.QPointF(knob_x, track_y), 3.5, 3.5)

    # Min / max ticks & optional subtitle
    p.setFont(make_font(pal.font_mono, 12))
    p.setPen(QtGui.QColor(pal.muted))
    p.drawText(
        QtCore.QRectF(x0, track_y + 12.0, 80.0, 18.0), QtCore.Qt.AlignLeft, f"{v_min:g}"
    )
    p.drawText(
        QtCore.QRectF(x1 - 80.0, track_y + 12.0, 80.0, 18.0),
        QtCore.Qt.AlignRight,
        f"{v_max:g}",
    )
    if subtitle:
        p.setFont(make_font(pal.font_ui, 13, bold=True))
        p.setPen(QtGui.QColor(pal.subtext))
        p.drawText(
            QtCore.QRectF(
                x0 + 60.0, track_y + 12.0, max(20.0, (x1 - x0) - 120.0), 20.0
            ),
            QtCore.Qt.AlignCenter,
            subtitle,
        )
    p.restore()


def draw_morphing_bars(
    p: Any,
    rect: Any,
    items: Sequence[tuple[str, float, str]],
    *,
    max_val: float = 1.0,
    progress: float = 1.0,
    value_fmt: str = "{:.1%}",
    title: str = "",
    palette: Any = None,
) -> None:
    """Draw smooth animated vertical bars driven by live values (e.g. Softmax probabilities)."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import make_font, qcol

    if not items or progress <= 0.01:
        return
    pal = _resolve_palette(palette)
    u = smooth(progress)
    gx = float(rect.left())
    gy = float(rect.top())
    gw = float(rect.width())
    gh = float(rect.height())

    top_pad = 42.0 if title else 16.0
    base_y = gy + gh - 42.0
    max_h = max(24.0, base_y - (gy + top_pad + 28.0))
    col_w = gw / float(len(items))

    p.save()
    if title:
        p.setFont(make_font(pal.font_ui, 18, bold=True))
        p.setPen(qcol(pal.text, u))
        p.drawText(QtCore.QRectF(gx, gy + 4.0, gw, 28.0), QtCore.Qt.AlignCenter, title)

    p.setPen(QtGui.QPen(qcol(pal.border, 0.90 * u), 2.0))
    p.drawLine(
        QtCore.QPointF(gx + 12.0, base_y), QtCore.QPointF(gx + gw - 12.0, base_y)
    )

    denom = max(float(max_val), 1e-6)
    for idx, (lbl, val, col) in enumerate(items):
        cx = gx + idx * col_w + col_w * 0.5
        bw = min(104.0, col_w * 0.58)
        frac = _clamp01(float(val) / denom)
        bh = max(4.0, max_h * frac * u)
        bar_rect = QtCore.QRectF(cx - bw * 0.5, base_y - bh, bw, bh)

        grad = QtGui.QLinearGradient(
            bar_rect.left(), bar_rect.top(), bar_rect.left(), bar_rect.bottom()
        )
        grad.setColorAt(0.0, qcol(col, 0.72 * u))
        grad.setColorAt(1.0, qcol(col, 0.24 * u))
        p.setPen(QtGui.QPen(qcol(col, 0.96 * u), 2.0))
        p.setBrush(QtGui.QBrush(grad))
        p.drawRoundedRect(bar_rect, 8.0, 8.0)

        p.setFont(make_font(pal.font_mono, 16, bold=True))
        p.setPen(qcol(col, u))
        p.drawText(
            QtCore.QRectF(cx - col_w * 0.48, base_y - bh - 30.0, col_w * 0.96, 26.0),
            QtCore.Qt.AlignCenter,
            value_fmt.format(float(val)),
        )
        p.setFont(make_font(pal.font_ui, 15, bold=True))
        p.setPen(qcol(pal.text, u))
        p.drawText(
            QtCore.QRectF(cx - col_w * 0.48, base_y + 8.0, col_w * 0.96, 26.0),
            QtCore.Qt.AlignCenter,
            str(lbl),
        )
    p.restore()


def draw_flow_node(
    p: Any,
    rect: Any,
    title: str,
    *,
    subtitle: str = "",
    badge: str = "",
    color: str = "#58C4DD",
    active: float = 0.0,
    alpha: float = 1.0,
    palette: Any = None,
) -> Any:
    """Draw a glowing architecture / algorithm flow block with active highlight state."""
    from qtpy import QtCore

    from annolid.services.explainer_video_board import draw_card, draw_pill

    if alpha <= 0.01:
        return rect
    pal = _resolve_palette(palette)
    act = _clamp01(active)
    p.save()
    p.setOpacity(p.opacity() * _clamp01(alpha))
    draw_card(
        p,
        rect,
        fill=pal.panel,
        fill_alpha=0.95,
        border=color,
        border_alpha=0.60 + 0.38 * act,
        border_w=1.8 + 1.4 * act,
        radius=15.0,
        glow=color if act > 0.15 else None,
        palette=pal,
    )
    if act > 0.15:
        draw_card(
            p,
            rect,
            fill=color,
            fill_alpha=0.14 * act,
            border=None,
            radius=15.0,
            palette=pal,
        )
    if badge:
        draw_pill(
            p,
            rect.center().x(),
            rect.top() - 2.0,
            badge,
            bg=color,
            bg_alpha=0.28,
            border=color,
            fg=color,
            font_size=12,
            pad_x=12.0,
            pad_y=3.0,
            palette=pal,
        )
    if subtitle:
        draw_text_box(
            p,
            QtCore.QRectF(
                rect.left() + 14.0,
                rect.top() + 18.0,
                rect.width() - 28.0,
                rect.height() * 0.44,
            ),
            title,
            size=19,
            bold=True,
            color=pal.text,
            align="center",
            valign="center",
            palette=pal,
        )
        draw_text_box(
            p,
            QtCore.QRectF(
                rect.left() + 14.0,
                rect.top() + rect.height() * 0.54,
                rect.width() - 28.0,
                rect.height() * 0.38,
            ),
            subtitle,
            size=14,
            bold=False,
            color=color if act > 0.2 else pal.subtext,
            align="center",
            valign="top",
            palette=pal,
        )
    else:
        draw_text_box(
            p,
            rect.adjusted(14.0, 10.0, -14.0, -10.0),
            title,
            size=20,
            bold=True,
            color=pal.text,
            align="center",
            valign="center",
            palette=pal,
        )
    p.restore()
    return rect


def draw_signal_flow(
    p: Any,
    points: Sequence[tuple[float, float]],
    *,
    color: str = "#58C4DD",
    width: float = 3.0,
    progress: float = 1.0,
    pulse_t: float = 0.0,
    n_pulses: int = 2,
    head: float = 11.0,
    label: str = "",
    palette: Any = None,
) -> None:
    """Draw a signal wire with animated glowing light pulses flowing along ``points``."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import make_font, qcol

    if len(points) < 2 or progress <= 0.01:
        return
    pal = _resolve_palette(palette)
    u = smooth(progress)

    path = QtGui.QPainterPath()
    path.moveTo(float(points[0][0]), float(points[0][1]))
    for px, py in points[1:]:
        path.lineTo(float(px), float(py))

    # Build partial path 0..u
    sub = QtGui.QPainterPath()
    steps = max(16, int(round(64 * u)))
    tip = None
    prev_tip = None
    for i in range(steps + 1):
        pct = min(0.9999, u * (i / float(steps)))
        pt = path.pointAtPercent(pct)
        if i == 0:
            sub.moveTo(pt)
        else:
            sub.lineTo(pt)
        prev_tip = tip
        tip = pt

    p.save()
    p.setPen(
        QtGui.QPen(
            qcol(color, 0.22),
            width + 5.0,
            QtCore.Qt.SolidLine,
            QtCore.Qt.RoundCap,
            QtCore.Qt.RoundJoin,
        )
    )
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(sub)

    p.setPen(
        QtGui.QPen(
            qcol(color, 0.88),
            width,
            QtCore.Qt.SolidLine,
            QtCore.Qt.RoundCap,
            QtCore.Qt.RoundJoin,
        )
    )
    p.drawPath(sub)

    # Arrowhead at tip
    if u > 0.65 and tip is not None and prev_tip is not None:
        ang = math.atan2(tip.y() - prev_tip.y(), tip.x() - prev_tip.x())
        p1 = QtCore.QPointF(
            tip.x() - head * math.cos(ang - 0.45), tip.y() - head * math.sin(ang - 0.45)
        )
        p2 = QtCore.QPointF(
            tip.x() - head * math.cos(ang + 0.45), tip.y() - head * math.sin(ang + 0.45)
        )
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(color, 0.94))
        p.drawPolygon(QtGui.QPolygonF([tip, p1, p2]))

    # Travelling glowing pulses along wire
    if n_pulses > 0 and u > 0.20:
        for k in range(int(n_pulses)):
            phase = (float(pulse_t) * 0.65 + k / float(n_pulses)) % 1.0
            if phase > u:
                continue
            pt = path.pointAtPercent(min(0.999, phase))
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(qcol(color, 0.34))
            p.drawEllipse(pt, 11.0, 11.0)
            p.setBrush(QtGui.QColor("#FFFFFF"))
            p.drawEllipse(pt, 4.2, 4.2)

    if label and u > 0.50:
        mid_pt = path.pointAtPercent(0.5)
        p.setFont(make_font(pal.font_mono, 13, bold=True))
        p.setPen(qcol(color, 0.95))
        p.drawText(
            QtCore.QRectF(mid_pt.x() - 90.0, mid_pt.y() - 28.0, 180.0, 22.0),
            QtCore.Qt.AlignCenter,
            label,
        )
    p.restore()


__all__ = [
    "NumberPlane",
    "draw_flow_node",
    "draw_function_graph",
    "draw_morphing_bars",
    "draw_number_line",
    "draw_parameter_slider",
    "draw_signal_flow",
    "draw_vector_2d",
]
