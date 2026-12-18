"""Manim / 3Blue1Brown-inspired motion, equation anatomy, and math visualization engine.

Provides composable, zero-boilerplate primitives for beat-synchronized
1920x1080 concept explainer videos rendered through Annolid's offscreen
Qt/``QPainter`` studio pipeline (no external Manim/Cairo/LaTeX install needed):

1. **Manim-style rate functions & lagged choreography**:
   ``smooth``, ``smootherstep``, ``rush_into``, ``rush_from``,
   ``there_and_back``, ``there_and_back_with_pause``, ``overshoot``,
   ``spring``, ``wiggle``, ``double_smooth``, ``lagged_progress``,
   ``beat_window``, ``beat_pulse``.
2. **Continuous keyframed variables & 2D camera**:
   :class:`ValueTracker` (animate parameters smoothly across beats while
   graphs, bars, tangent lines, and readouts update continuously at 30 FPS)
   and :class:`Camera2D` (smooth pan/zoom camera transforms on ``QPainter``).
3. **Andrew Ng + 3Blue1Brown pedagogical primitives**:
   - :class:`EquationTerm` / :func:`draw_equation_anatomy` — split any hard
     equation into color-coded LaTeX components, spotlight ONE component at a
     time (dimming inactive terms, tracing a glowing ``SurroundingRectangle``
     + cubic-Bézier ``Brace`` + intuition & worked-number callout).
   - :class:`DerivationStep` / :func:`draw_equation_derivation` — progressive
     step-by-step algebraic transformations with reason pills & write reveal.
   - :class:`HistoryMilestone` / :func:`draw_history_timeline` — animated
     historical timeline grounding *who* invented an idea and *why*.
4. **3Blue1Brown mathematical worlds & dynamics**:
   - :class:`NumberPlane` with animated grid creation and real-time 2x2
     linear-transformation grid warping (``draw_transformed_grid``).
   - :func:`draw_function_graph` (progressive ``Create`` trace, shaded area,
     Riemann rectangles, live tangent line & slope readout).
   - :func:`draw_number_line`, :func:`draw_vector_2d`, :func:`draw_curly_brace`,
     :func:`draw_surrounding_rect`, :func:`draw_focus_dimmer`,
     :func:`draw_write_latex`, :func:`draw_parameter_slider`,
     :func:`draw_morphing_bars`, :func:`draw_flow_node`, :func:`draw_signal_flow`.

All ``qtpy`` / ``matplotlib`` / ``numpy`` imports remain lazy so lean
``annolid[gui]`` installs import this module with zero overhead.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# ---------------------------------------------------------------------------
# 1. Manim-inspired rate functions & choreography helpers (pure Python math)
# ---------------------------------------------------------------------------


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))


def lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation from ``a`` to ``b`` at factor ``t``."""
    return float(a) + (float(b) - float(a)) * float(t)


def linear(t: float) -> float:
    return _clamp01(t)


def smooth(t: float, inflection: float = 10.0) -> float:
    """Manim's signature sigmoid-based smooth easing (zero-velocity endpoints)."""
    u = _clamp01(t)
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    k = max(1.0, float(inflection))
    err = 1.0 / (1.0 + math.exp(0.5 * k))
    raw = 1.0 / (1.0 + math.exp(-k * (u - 0.5)))
    return _clamp01((raw - err) / (1.0 - 2.0 * err))


def smootherstep(t: float) -> float:
    """C^2 quintic smoothstep (6t^5 - 15t^4 + 10t^3)."""
    u = _clamp01(t)
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def rush_into(t: float, inflection: float = 10.0) -> float:
    """Slow start, accelerating cleanly into the finish (Manim ``rush_into``)."""
    u = _clamp01(t)
    return 2.0 * smooth(0.5 * u, inflection=inflection)


def rush_from(t: float, inflection: float = 10.0) -> float:
    """Fast entrance, settling smoothly at rest (Manim ``rush_from``)."""
    u = _clamp01(t)
    return 2.0 * smooth(0.5 * (u + 1.0), inflection=inflection) - 1.0


def there_and_back(t: float, inflection: float = 10.0) -> float:
    """Pulse 0 -> 1 -> 0 smoothly (Manim ``there_and_back``)."""
    u = _clamp01(t)
    v = 2.0 * u if u < 0.5 else 2.0 * (1.0 - u)
    return smooth(v, inflection=inflection)


def there_and_back_with_pause(t: float, pause_ratio: float = 1.0 / 3.0) -> float:
    """Pulse 0 -> 1, hold at 1 for ``pause_ratio``, then return 1 -> 0."""
    u = _clamp01(t)
    pr = max(0.0, min(0.9, float(pause_ratio)))
    a = (1.0 - pr) * 0.5
    if u < a:
        return smooth(u / max(a, 1e-6))
    if u < 1.0 - a:
        return 1.0
    return smooth((1.0 - u) / max(a, 1e-6))


def double_smooth(t: float) -> float:
    """Two-stage smooth ease with a subtle midpoint breath."""
    u = _clamp01(t)
    if u < 0.5:
        return 0.5 * smooth(2.0 * u)
    return 0.5 * (1.0 + smooth(2.0 * u - 1.0))


def overshoot(t: float, strength: float = 1.45) -> float:
    """Ease-out back curve with subtle elastic overshoot (unclamped > 1 mid-flight)."""
    u = _clamp01(t)
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    s = float(strength)
    v = u - 1.0
    return 1.0 + v * v * ((s + 1.0) * v + s)


def spring(t: float, damping: float = 5.5, freq: float = 1.8) -> float:
    """Underdamped spring settling cleanly to 1.0."""
    u = _clamp01(t)
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    decay = math.exp(-float(damping) * u)
    val = 1.0 - decay * math.cos(2.0 * math.pi * float(freq) * u)
    end_err = math.exp(-float(damping)) * math.cos(2.0 * math.pi * float(freq))
    return val + end_err * u


def wiggle(t: float, wiggles: float = 2.0) -> float:
    """Oscillating emphasis pulse returning cleanly to 0 at endpoints."""
    u = _clamp01(t)
    return there_and_back(u) * math.sin(float(wiggles) * math.pi * u)


RateFn = Callable[[float], float]

RATE_FUNCTIONS: dict[str, RateFn] = {
    "linear": linear,
    "smooth": smooth,
    "smootherstep": smootherstep,
    "rush_into": rush_into,
    "rush_from": rush_from,
    "there_and_back": there_and_back,
    "there_and_back_with_pause": there_and_back_with_pause,
    "double_smooth": double_smooth,
    "overshoot": overshoot,
    "spring": spring,
    "wiggle": wiggle,
}


def get_rate_function(name: str | RateFn | None) -> RateFn:
    """Resolve a rate function by name or callable (defaults to ``smooth``)."""
    if callable(name):
        return name
    if not name:
        return smooth
    return RATE_FUNCTIONS.get(str(name).strip().lower(), smooth)


def lagged_progress(
    progress: float,
    index: int,
    count: int,
    *,
    lag_ratio: float = 0.35,
    rate_func: RateFn = smooth,
) -> float:
    """Manim ``LaggedStart`` helper: staggered 0->1 progress for item ``index`` of ``count``."""
    u = _clamp01(progress)
    n = max(1, int(count))
    if n == 1:
        return float(rate_func(u))
    lag = max(0.0, min(1.0, float(lag_ratio)))
    span = 1.0 / (1.0 + lag * (n - 1))
    start = float(index) * lag * span
    local = _clamp01((u - start) / max(span, 1e-6))
    return float(rate_func(local))


def beat_window(
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    start_key: str,
    end_key: str | None = None,
    *,
    ramp_in_s: float = 0.50,
    ramp_out_s: float = 0.38,
    rate_func: RateFn = smooth,
) -> float:
    """Return smooth 0->1->0 visibility across ``[start_key .. end_key]``.

    When ``end_key`` is ``None``, the element stays at 1.0 after ``start_key``.
    """
    b0 = beats[start_key]
    t0 = float(b0["local_start_s"])
    enter = float(rate_func(_clamp01((float(t_local) - t0) / max(ramp_in_s, 0.05))))
    if end_key is None:
        return enter
    b1 = beats[end_key]
    t1 = float(b1["local_end_s"])
    if float(t_local) <= t1 - ramp_out_s:
        return enter
    exit_u = _clamp01((t1 - float(t_local)) / max(ramp_out_s, 0.05))
    return min(enter, float(rate_func(exit_u)))


def beat_pulse(
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    key: str,
    *,
    frac_start: float = 0.05,
    frac_end: float = 0.92,
) -> float:
    """Return a smooth 0->1->0 emphasis pulse within beat ``key``."""
    b = beats[key]
    t0 = float(b["local_start_s"]) + float(b["duration_s"]) * float(frac_start)
    t1 = float(b["local_start_s"]) + float(b["duration_s"]) * float(frac_end)
    if float(t_local) < t0 or float(t_local) > t1:
        return 0.0
    return there_and_back((float(t_local) - t0) / max(t1 - t0, 0.05))


# ---------------------------------------------------------------------------
# 2. ValueTracker & Camera2D (Manim-inspired continuous dynamics & camera)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ValueKeyframe:
    """Beat-anchored transition for :class:`ValueTracker`."""

    beat_id: str
    target: float
    frac_start: float = 0.05
    frac_end: float = 0.88
    rate_func: RateFn = smooth


class ValueTracker:
    """Manim-style animated scalar variable evaluated smoothly at scene time ``t``.

    Example::

        temp = (
            ValueTracker(1.0)
            .animate_to("b2", 0.25, frac_start=0.05, frac_end=0.80)
            .animate_to("b3", 5.00, frac_start=0.10, frac_end=0.85)
        )
        T = temp.value_at(t, beats)
    """

    def __init__(
        self,
        initial: float = 0.0,
        *,
        keyframes: Sequence[ValueKeyframe] = (),
        override: float | None = None,
    ) -> None:
        self.initial = float(initial)
        self._keyframes: list[ValueKeyframe] = list(keyframes)
        self.override: float | None = float(override) if override is not None else None

    def animate_to(
        self,
        beat_id: str,
        target: float,
        *,
        frac_start: float = 0.05,
        frac_end: float = 0.88,
        rate_func: str | RateFn = smooth,
    ) -> ValueTracker:
        """Append a beat-anchored transition and return ``self`` for chaining."""
        self._keyframes.append(
            ValueKeyframe(
                beat_id=str(beat_id),
                target=float(target),
                frac_start=float(frac_start),
                frac_end=float(frac_end),
                rate_func=get_rate_function(rate_func),
            )
        )
        return self

    def value_at(
        self,
        t_local: float,
        beats: Mapping[str, Mapping[str, Any]],
    ) -> float:
        """Evaluate the continuous tracked value at local scene time ``t_local``."""
        if self.override is not None:
            return float(self.override)
        val = self.initial
        t_now = float(t_local)
        for kf in self._keyframes:
            b = beats.get(kf.beat_id)
            if b is None:
                continue
            b_start = float(b["local_start_s"])
            b_dur = max(float(b["duration_s"]), 0.05)
            t0 = b_start + b_dur * kf.frac_start
            t1 = b_start + b_dur * kf.frac_end
            if t_now <= t0:
                break
            if t_now >= t1:
                val = kf.target
                continue
            u = _clamp01((t_now - t0) / max(t1 - t0, 1e-4))
            val = lerp(val, kf.target, float(kf.rate_func(u)))
            break
        return float(val)


@dataclass(frozen=True)
class CameraState:
    """2D camera framing state (center in 1920x1080 canvas coordinates + zoom)."""

    cx: float = 960.0
    cy: float = 540.0
    zoom: float = 1.0
    angle_deg: float = 0.0

    def blend(self, other: CameraState, progress: float) -> CameraState:
        u = smooth(progress)
        return CameraState(
            cx=lerp(self.cx, other.cx, u),
            cy=lerp(self.cy, other.cy, u),
            zoom=lerp(self.zoom, other.zoom, u),
            angle_deg=lerp(self.angle_deg, other.angle_deg, u),
        )


def camera_focus_rect(
    rect: Any,
    *,
    zoom_pad: float = 1.35,
    max_zoom: float = 2.2,
    canvas_w: float = 1920.0,
    canvas_h: float = 1080.0,
    top_margin: float = 84.0,
) -> CameraState:
    """Compute a :class:`CameraState` framing ``rect`` cleanly inside the stage."""
    rx = float(rect.x())
    ry = float(rect.y())
    rw = max(float(rect.width()), 40.0)
    rh = max(float(rect.height()), 40.0)
    avail_w = canvas_w * 0.90
    avail_h = (canvas_h - top_margin) * 0.88
    raw_zoom = min(avail_w / (rw * zoom_pad), avail_h / (rh * zoom_pad))
    z = max(1.0, min(float(max_zoom), raw_zoom))
    return CameraState(cx=rx + rw * 0.5, cy=ry + rh * 0.5, zoom=z)


class Camera2D:
    """Context manager applying smooth Manim-style pan/zoom to a ``QPainter``.

    Example::

        state = CameraState().blend(CameraState(cx=640, cy=420, zoom=1.45), p_zoom)
        with Camera2D(painter, state):
            ...  # drawn zoomed & panned smoothly
    """

    def __init__(
        self,
        painter: Any,
        state: CameraState | None = None,
        *,
        cx: float | None = None,
        cy: float | None = None,
        zoom: float | None = None,
        angle_deg: float | None = None,
        canvas_w: float = 1920.0,
        canvas_h: float = 1080.0,
    ) -> None:
        base = state or CameraState(cx=canvas_w * 0.5, cy=canvas_h * 0.5, zoom=1.0)
        self._p = painter
        self._cx = float(base.cx if cx is None else cx)
        self._cy = float(base.cy if cy is None else cy)
        self._zoom = max(0.2, float(base.zoom if zoom is None else zoom))
        self._angle = float(base.angle_deg if angle_deg is None else angle_deg)
        self._vw = float(canvas_w)
        self._vh = float(canvas_h)

    def __enter__(self) -> Camera2D:
        self._p.save()
        if (
            abs(self._zoom - 1.0) > 1e-4
            or abs(self._cx - self._vw * 0.5) > 0.2
            or abs(self._cy - self._vh * 0.5) > 0.2
            or abs(self._angle) > 1e-4
        ):
            self._p.translate(self._vw * 0.5, self._vh * 0.5)
            if abs(self._angle) > 1e-4:
                self._p.rotate(-self._angle)
            self._p.scale(self._zoom, self._zoom)
            self._p.translate(-self._cx, -self._cy)
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self._p.restore()


# ---------------------------------------------------------------------------
# 3. Core Pedagogical Data Models (Equation Anatomy, Derivations, History)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EquationTerm:
    """Single semantic piece of a decomposed equation (Andrew Ng + 3B1B style)."""

    id: str
    tex: str
    label: str
    intuition: str
    color: str = "#58C4DD"
    example: str = ""
    brace_side: str = "bottom"  # "bottom" | "top"
    operator_before: str = ""  # Optional neutral operator e.g. "=", "+", "·"


@dataclass(frozen=True)
class DerivationStep:
    """One algebraic transformation step in a progressive equation derivation."""

    tex: str
    title: str = ""
    reason: str = ""
    color: str = "#F8FAFC"
    accent: str = "#58C4DD"
    highlight_note: str = ""


@dataclass(frozen=True)
class HistoryMilestone:
    """Single historical milestone on a 3Blue1Brown/Andrew Ng origin timeline."""

    year: str
    person: str
    title: str
    detail: str
    color: str = "#58C4DD"
    era_tag: str = ""
    formula_tex: str = ""
    key_insight: str = ""
    portrait_path: str = ""
    years: str = ""
    location: str = ""
    life_note: str = ""
    portrait_focus: tuple[float, float, float] = (0.50, 0.36, 1.06)


# ---------------------------------------------------------------------------
# 4. Typography, Callout, Focus Spotlight, Brace & Write-Reveal Primitives
# ---------------------------------------------------------------------------


def _resolve_palette(palette: Any = None):
    if palette is not None:
        return palette
    from annolid.services.explainer_video_kit import DARK_LECTURE_PALETTE

    return DARK_LECTURE_PALETTE


def draw_text_box(
    p: Any,
    rect: Any,
    text: str,
    *,
    size: int = 18,
    bold: bool = False,
    italic: bool = False,
    family: str | None = None,
    color: str | None = None,
    align: str = "left",
    valign: str = "top",
    wrap: bool = True,
    alpha: float = 1.0,
    dy: float = 0.0,
    palette: Any = None,
) -> None:
    """Draw word-wrapped typography cleanly inside ``rect`` (with optional slide-in ``dy``)."""
    from qtpy import QtCore

    from annolid.services.explainer_video_kit import make_font, qcol

    if alpha <= 0.01 or not text:
        return
    pal = _resolve_palette(palette)
    h_map = {
        "left": QtCore.Qt.AlignLeft,
        "center": QtCore.Qt.AlignHCenter,
        "right": QtCore.Qt.AlignRight,
    }
    v_map = {
        "top": QtCore.Qt.AlignTop,
        "center": QtCore.Qt.AlignVCenter,
        "bottom": QtCore.Qt.AlignBottom,
    }
    flags = int(h_map.get(align, QtCore.Qt.AlignLeft)) | int(
        v_map.get(valign, QtCore.Qt.AlignTop)
    )
    if wrap:
        flags |= int(QtCore.Qt.TextWordWrap)

    target = rect.translated(0.0, float(dy)) if abs(dy) > 0.01 else rect
    p.save()
    p.setFont(
        make_font(
            family or pal.font_ui, int(size), bold=bool(bold), italic=bool(italic)
        )
    )
    p.setPen(qcol(color or pal.text, alpha))
    p.drawText(target, flags, str(text))
    p.restore()


def draw_callout_banner(
    p: Any,
    rect: Any,
    badge: str,
    body: str,
    *,
    headline: str = "",
    accent: str | None = None,
    progress: float = 1.0,
    palette: Any = None,
    body_size: int = 18,
) -> None:
    """Andrew Ng / 3B1B left-accented insight or historical note banner."""
    from qtpy import QtCore

    from annolid.services.explainer_video_kit import draw_card, draw_pill, qcol

    u = smooth(progress)
    if u <= 0.01:
        return
    pal = _resolve_palette(palette)
    acc = accent or pal.amber
    dy = (1.0 - u) * 14.0
    r = rect.translated(0.0, dy)
    p.save()
    p.setOpacity(p.opacity() * u)
    draw_card(
        p,
        r,
        fill=pal.panel,
        fill_alpha=0.94,
        border=acc,
        border_alpha=0.88,
        border_w=1.8,
        radius=16.0,
        glow=acc,
        palette=pal,
    )
    # Crisp vertical accent bar along left edge
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(qcol(acc, 0.95))
    p.drawRoundedRect(
        QtCore.QRectF(
            r.left() + 8.0, r.top() + 14.0, 5.0, max(12.0, r.height() - 28.0)
        ),
        2.5,
        2.5,
    )
    inner_x = r.left() + 28.0
    inner_w = max(40.0, r.width() - 48.0)
    cur_y = r.top() + 16.0
    if badge:
        pill_rect = draw_pill(
            p,
            inner_x,
            cur_y + 16.0,
            badge.upper(),
            bg=acc,
            bg_alpha=0.22,
            border=acc,
            fg=acc,
            font_size=13,
            pad_x=14.0,
            pad_y=5.0,
            align_left=True,
            palette=pal,
        )
        if headline:
            from qtpy import QtGui

            from annolid.services.explainer_video_kit import make_font

            h_font = make_font(pal.font_ui, 19, bold=True)
            h_need = QtGui.QFontMetricsF(h_font).horizontalAdvance(headline) + 12.0
            avail_beside = float(r.right()) - float(pill_rect.right()) - 32.0
            if avail_beside >= h_need:
                draw_text_box(
                    p,
                    QtCore.QRectF(
                        pill_rect.right() + 14.0,
                        cur_y + 2.0,
                        max(40.0, avail_beside),
                        30.0,
                    ),
                    headline,
                    size=19,
                    bold=True,
                    color=pal.text,
                    valign="center",
                    wrap=False,
                    palette=pal,
                )
                cur_y = pill_rect.bottom() + 10.0
            else:
                cur_y = pill_rect.bottom() + 8.0
                draw_text_box(
                    p,
                    QtCore.QRectF(inner_x, cur_y, inner_w, 30.0),
                    headline,
                    size=19,
                    bold=True,
                    color=pal.text,
                    valign="center",
                    wrap=False,
                    palette=pal,
                )
                cur_y += 34.0
        else:
            cur_y = pill_rect.bottom() + 10.0
    elif headline:
        draw_text_box(
            p,
            QtCore.QRectF(inner_x, cur_y, inner_w, 30.0),
            headline,
            size=20,
            bold=True,
            color=acc,
            palette=pal,
        )
        cur_y += 34.0

    draw_text_box(
        p,
        QtCore.QRectF(inner_x, cur_y, inner_w, max(24.0, r.bottom() - cur_y - 14.0)),
        body,
        size=body_size,
        bold=False,
        color=pal.text,
        palette=pal,
    )
    p.restore()


def draw_focus_dimmer(
    p: Any,
    focus_rect: Any,
    *,
    alpha: float = 0.52,
    radius: float = 18.0,
    pad: float = 12.0,
    canvas_w: float = 1920.0,
    canvas_h: float = 1080.0,
) -> None:
    """Softly dim everything outside ``focus_rect`` to focus viewer attention."""
    from qtpy import QtCore, QtGui

    a = _clamp01(alpha)
    if a <= 0.005:
        return
    p.save()
    path = QtGui.QPainterPath()
    path.setFillRule(QtCore.Qt.OddEvenFill)
    path.addRect(QtCore.QRectF(0.0, 0.0, canvas_w, canvas_h))
    cut = focus_rect.adjusted(-pad, -pad, pad, pad)
    path.addRoundedRect(cut, radius, radius)
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(QtGui.QColor(4, 8, 18, int(round(255 * a))))
    p.drawPath(path)
    p.restore()


def draw_surrounding_rect(
    p: Any,
    rect: Any,
    color: str = "#F7D060",
    *,
    progress: float = 1.0,
    pad: float = 10.0,
    radius: float = 12.0,
    width: float = 3.0,
    glow: bool = True,
    fill_alpha: float = 0.08,
    show_spark: bool = True,
) -> Any:
    """Manim ``SurroundingRectangle`` / ``Circumscribe`` progressive glowing trace."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_kit import qcol

    u = _clamp01(progress)
    target = rect.adjusted(-pad, -pad, pad, pad)
    if u <= 0.005:
        return target

    full_path = QtGui.QPainterPath()
    full_path.addRoundedRect(target, radius, radius)

    # Sample path along arc-length fraction 0..u
    sub = QtGui.QPainterPath()
    steps = max(24, int(round(96 * u)))
    tip = None
    for i in range(steps + 1):
        pct = min(0.9999, u * (i / float(steps)))
        pt = full_path.pointAtPercent(pct)
        if i == 0:
            sub.moveTo(pt)
        else:
            sub.lineTo(pt)
        tip = pt

    p.save()
    if fill_alpha > 0.001:
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(color, fill_alpha * u))
        p.drawRoundedRect(target, radius, radius)

    if glow:
        for gw, ga in ((width + 7.0, 0.14), (width + 3.0, 0.28)):
            p.setPen(
                QtGui.QPen(
                    qcol(color, ga),
                    gw,
                    QtCore.Qt.SolidLine,
                    QtCore.Qt.RoundCap,
                    QtCore.Qt.RoundJoin,
                )
            )
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawPath(sub)

    p.setPen(
        QtGui.QPen(
            qcol(color, 0.96),
            width,
            QtCore.Qt.SolidLine,
            QtCore.Qt.RoundCap,
            QtCore.Qt.RoundJoin,
        )
    )
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(sub)

    if show_spark and tip is not None and 0.04 < u < 0.98:
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(color, 0.45))
        p.drawEllipse(tip, 9.0, 9.0)
        p.setBrush(QtGui.QColor("#FFFFFF"))
        p.drawEllipse(tip, 3.8, 3.8)
    p.restore()
    return target


def draw_curly_brace(
    p: Any,
    rect: Any,
    *,
    direction: str = "bottom",
    progress: float = 1.0,
    color: str = "#F7D060",
    depth: float = 18.0,
    gap: float = 10.0,
    width: float = 2.8,
    label: str = "",
    latex_label: str = "",
    label_size: int = 18,
    palette: Any = None,
) -> Any:
    """Draw a smooth cubic-Bézier Manim ``Brace`` on any side of ``rect``.

    Expands symmetrically from the center tip outward as ``progress`` goes 0 -> 1.
    Returns the ``QPointF`` of the brace tip.
    """
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_kit import draw_latex, qcol

    u = smooth(progress)
    pal = _resolve_palette(palette)
    side = str(direction or "bottom").strip().lower()
    rx0, ry0 = float(rect.left()), float(rect.top())
    rx1, ry1 = float(rect.right()), float(rect.bottom())
    cx, cy = (rx0 + rx1) * 0.5, (ry0 + ry1) * 0.5

    if side in ("bottom", "top"):
        sgn = 1.0 if side == "bottom" else -1.0
        base_y = (ry1 + gap) if side == "bottom" else (ry0 - gap)
        half_w = max(14.0, (rx1 - rx0) * 0.5) * u
        mid_y = base_y + sgn * depth * 0.5
        tip_y = base_y + sgn * depth
        tip = QtCore.QPointF(cx, tip_y)
        if u <= 0.02:
            return tip

        path = QtGui.QPainterPath()
        # Left arm: tip -> left end
        path.moveTo(cx, tip_y)
        path.cubicTo(
            cx - half_w * 0.14,
            mid_y,
            cx - half_w * 0.86,
            mid_y,
            cx - half_w,
            base_y,
        )
        # Right arm: tip -> right end
        path.moveTo(cx, tip_y)
        path.cubicTo(
            cx + half_w * 0.14,
            mid_y,
            cx + half_w * 0.86,
            mid_y,
            cx + half_w,
            base_y,
        )
    else:
        sgn = 1.0 if side == "right" else -1.0
        base_x = (rx1 + gap) if side == "right" else (rx0 - gap)
        half_h = max(14.0, (ry1 - ry0) * 0.5) * u
        mid_x = base_x + sgn * depth * 0.5
        tip_x = base_x + sgn * depth
        tip = QtCore.QPointF(tip_x, cy)
        if u <= 0.02:
            return tip

        path = QtGui.QPainterPath()
        path.moveTo(tip_x, cy)
        path.cubicTo(
            mid_x,
            cy - half_h * 0.14,
            mid_x,
            cy - half_h * 0.86,
            base_x,
            cy - half_h,
        )
        path.moveTo(tip_x, cy)
        path.cubicTo(
            mid_x,
            cy + half_h * 0.14,
            mid_x,
            cy + half_h * 0.86,
            base_x,
            cy + half_h,
        )

    p.save()
    p.setPen(
        QtGui.QPen(
            qcol(color, 0.94 * u),
            width,
            QtCore.Qt.SolidLine,
            QtCore.Qt.RoundCap,
            QtCore.Qt.RoundJoin,
        )
    )
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(path)

    label_u = smooth((u - 0.25) / 0.75) if u > 0.25 else 0.0
    if label_u > 0.01:
        if latex_label:
            lx = tip.x() + (
                18.0 if side == "right" else (-18.0 if side == "left" else 0.0)
            )
            ly = tip.y() + (
                26.0 if side == "bottom" else (-26.0 if side == "top" else 0.0)
            )
            l_align = (
                "left" if side == "right" else ("right" if side == "left" else "center")
            )
            draw_latex(
                p,
                lx,
                ly,
                latex_label,
                font_size=label_size,
                color=color,
                align=l_align,
                alpha=label_u,
            )
        elif label:
            if side == "bottom":
                lrect = QtCore.QRectF(cx - 240.0, tip.y() + 8.0, 480.0, 34.0)
                draw_text_box(
                    p,
                    lrect,
                    label,
                    size=label_size,
                    bold=True,
                    color=color,
                    align="center",
                    alpha=label_u,
                    palette=pal,
                )
            elif side == "top":
                lrect = QtCore.QRectF(cx - 240.0, tip.y() - 38.0, 480.0, 34.0)
                draw_text_box(
                    p,
                    lrect,
                    label,
                    size=label_size,
                    bold=True,
                    color=color,
                    align="center",
                    alpha=label_u,
                    palette=pal,
                )
            elif side == "right":
                lrect = QtCore.QRectF(tip.x() + 12.0, cy - 18.0, 360.0, 36.0)
                draw_text_box(
                    p,
                    lrect,
                    label,
                    size=label_size,
                    bold=True,
                    color=color,
                    align="left",
                    valign="center",
                    alpha=label_u,
                    palette=pal,
                )
            else:
                lrect = QtCore.QRectF(tip.x() - 372.0, cy - 18.0, 360.0, 36.0)
                draw_text_box(
                    p,
                    lrect,
                    label,
                    size=label_size,
                    bold=True,
                    color=color,
                    align="right",
                    valign="center",
                    alpha=label_u,
                    palette=pal,
                )
    p.restore()
    return tip


def draw_write_latex(
    p: Any,
    x: float,
    y: float,
    tex: str,
    *,
    progress: float = 1.0,
    font_size: int = 26,
    color: str = "#F8FAFC",
    dpi: int = 200,
    align: str = "center",
    max_width: float | None = None,
    scale: float = 0.60,
    spark_color: str | None = None,
) -> Any:
    """Manim ``Write``-inspired progressive left-to-right reveal of a LaTeX equation."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_kit import qcol, render_latex_qimage

    u = smooth(progress)
    if u <= 0.005:
        return QtCore.QRectF(x, y, 0.0, 0.0)

    img = render_latex_qimage(tex, font_size=font_size, color=color, dpi=dpi)
    dw = float(img.width()) * float(scale)
    dh = float(img.height()) * float(scale)
    if max_width is not None and dw > float(max_width) and dw > 1e-3:
        ratio = float(max_width) / dw
        dw *= ratio
        dh *= ratio

    if align == "left":
        rx = float(x)
    elif align == "right":
        rx = float(x) - dw
    else:
        rx = float(x) - dw * 0.5
    ry = float(y) - dh * 0.5
    target = QtCore.QRectF(rx, ry, dw, dh)

    p.save()
    clip_w = dw * u
    p.setClipRect(
        QtCore.QRectF(rx - 4.0, ry - 8.0, clip_w + 6.0, dh + 16.0),
        QtCore.Qt.IntersectClip,
    )
    p.setOpacity(p.opacity() * min(1.0, 0.25 + 0.75 * u))
    p.drawImage(target, img)
    p.restore()

    if 0.04 < u < 0.96:
        edge_x = rx + clip_w
        sp_col = spark_color or color
        p.save()
        p.setPen(
            QtGui.QPen(qcol(sp_col, 0.60), 2.2, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
        )
        p.drawLine(
            QtCore.QPointF(edge_x, ry + dh * 0.14),
            QtCore.QPointF(edge_x, ry + dh * 0.86),
        )
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(sp_col, 0.35))
        p.drawEllipse(QtCore.QPointF(edge_x, y), 10.0, 10.0)
        p.setBrush(QtGui.QColor("#FFFFFF"))
        p.drawEllipse(QtCore.QPointF(edge_x, y), 3.4, 3.4)
        p.restore()

    return target


# ---------------------------------------------------------------------------
# 5. Equation Anatomy & Step-by-Step Derivation (Andrew Ng + 3B1B Signature)
# ---------------------------------------------------------------------------


def draw_equation_anatomy(
    p: Any,
    cx: float,
    cy: float,
    terms: Sequence[EquationTerm],
    *,
    active_term_id: str | None = None,
    reveal_progress: float = 1.0,
    highlight_progress: float = 1.0,
    font_size: int = 30,
    scale: float = 0.62,
    term_gap: float = 22.0,
    max_width: float = 1660.0,
    inactive_alpha: float = 0.28,
    show_all_braces: bool = False,
    callout_rect: Any = None,
    palette: Any = None,
) -> dict[str, Any]:
    """Break a hard equation into individually color-coded, spotlighted components.

    - Renders each :class:`EquationTerm` in its own semantic color.
    - When ``active_term_id`` is provided, dims inactive terms to ``inactive_alpha``,
      draws a glowing Manim ``SurroundingRectangle`` around the active term, draws an
      animated ``Brace`` with the term's plain-English name, and (when
      ``callout_rect`` is provided) displays the Andrew Ng intuition & concrete
      worked example card below!
    - Returns ``dict[term_id, QRectF]`` for exact downstream arrow/camera linking.
    """
    from qtpy import QtCore

    from annolid.services.explainer_video_kit import render_latex_qimage

    if not terms:
        return {}
    pal = _resolve_palette(palette)

    # Measure all parts (optional operator_before + term tex)
    pieces: list[tuple[str, str | None, Any, float, float, EquationTerm | None]] = []
    for idx, term in enumerate(terms):
        if term.operator_before:
            op_img = render_latex_qimage(
                term.operator_before, font_size=font_size, color=pal.subtext
            )
            pieces.append(
                (
                    f"__op_{idx}",
                    None,
                    op_img,
                    float(op_img.width()) * scale,
                    float(op_img.height()) * scale,
                    None,
                )
            )
        t_img = render_latex_qimage(term.tex, font_size=font_size, color=term.color)
        pieces.append(
            (
                term.id,
                term.id,
                t_img,
                float(t_img.width()) * scale,
                float(t_img.height()) * scale,
                term,
            )
        )

    total_w = sum(item[3] for item in pieces) + term_gap * max(0, len(pieces) - 1)
    fit = min(1.0, float(max_width) / max(total_w, 1.0))
    scaled_total_w = total_w * fit
    scaled_gap = term_gap * fit
    x_cursor = float(cx) - scaled_total_w * 0.5

    rects: dict[str, Any] = {}
    active_term: EquationTerm | None = None
    active_rect = None
    term_count = len(terms)
    term_idx_map = {t.id: i for i, t in enumerate(terms)}

    use_overview_legend = (
        show_all_braces
        and active_term_id is None
        and len(terms) > 2
        and any(item[3] * fit < 190.0 for item in pieces if item[1] is not None)
    )

    for _key, tid, img, raw_w, raw_h, term_obj in pieces:
        w = raw_w * fit
        h = raw_h * fit
        rect = QtCore.QRectF(x_cursor, float(cy) - h * 0.5, w, h)
        x_cursor += w + scaled_gap

        if tid is None:
            # Neutral operator between terms
            op_alpha = smooth(reveal_progress) * (
                1.0 if active_term_id is None else max(0.42, inactive_alpha + 0.15)
            )
            p.save()
            p.setOpacity(_clamp01(op_alpha))
            p.drawImage(rect, img)
            p.restore()
            continue

        rects[tid] = rect
        t_index = term_idx_map[tid]
        item_reveal = lagged_progress(
            reveal_progress, t_index, term_count, lag_ratio=0.25
        )
        if item_reveal <= 0.01:
            continue

        is_active = active_term_id is not None and tid == active_term_id
        if active_term_id is None:
            opacity = item_reveal
        elif is_active:
            opacity = item_reveal
            active_term = term_obj
            active_rect = rect
        else:
            opacity = item_reveal * lerp(
                1.0, inactive_alpha, smooth(highlight_progress)
            )

        dy = (1.0 - item_reveal) * 14.0
        draw_rect = rect.translated(0.0, dy)
        p.save()
        p.setOpacity(_clamp01(opacity))
        p.drawImage(draw_rect, img)
        p.restore()

        if (
            show_all_braces
            and active_term_id is None
            and not use_overview_legend
            and term_obj is not None
        ):
            draw_curly_brace(
                p,
                draw_rect,
                direction=term_obj.brace_side,
                progress=item_reveal,
                color=term_obj.color,
                label=term_obj.label,
                label_size=16,
                palette=pal,
            )

    if use_overview_legend and terms:
        from annolid.services.explainer_video_kit import draw_pill

        max_bottom = max(float(r.bottom()) for r in rects.values())
        pill_y = max_bottom + 46.0
        n_t = len(terms)
        span_w = min(1560.0, max(540.0, n_t * 320.0))
        x_start = float(cx) - span_w * 0.5
        slot_w = span_w / float(n_t)
        for t_i, t_obj in enumerate(terms):
            tu = lagged_progress(reveal_progress, t_i, n_t, lag_ratio=0.18)
            if tu <= 0.05:
                continue
            draw_pill(
                p,
                x_start + (t_i + 0.5) * slot_w,
                pill_y,
                f"{t_i + 1}. {t_obj.label}",
                bg=t_obj.color,
                bg_alpha=0.18 * tu,
                border=t_obj.color,
                fg=t_obj.color,
                font_size=15,
                pad_x=16.0,
                pad_y=6.0,
                palette=pal,
            )

    if active_term is not None and active_rect is not None:
        hp = smooth(highlight_progress)
        draw_surrounding_rect(
            p,
            active_rect,
            color=active_term.color,
            progress=hp,
            pad=12.0,
            radius=12.0,
            width=3.0,
            glow=True,
            fill_alpha=0.10,
        )
        draw_curly_brace(
            p,
            active_rect,
            direction=active_term.brace_side,
            progress=hp,
            color=active_term.color,
            label=active_term.label,
            label_size=19,
            palette=pal,
        )
        if callout_rect is not None:
            body_text = active_term.intuition
            if active_term.example:
                body_text = f"{body_text}\nConcrete check: {active_term.example}"
            draw_callout_banner(
                p,
                callout_rect,
                badge=f"COMPONENT · {active_term.label}",
                headline="",
                body=body_text,
                accent=active_term.color,
                progress=hp,
                palette=pal,
                body_size=19,
            )

    return rects


def draw_equation_derivation(
    p: Any,
    rect: Any,
    steps: Sequence[DerivationStep],
    *,
    active_idx: int,
    step_progress: float = 1.0,
    max_visible: int = 3,
    palette: Any = None,
) -> list[Any]:
    """Render a progressive step-by-step algebraic derivation inside ``rect``.

    Shows up to ``max_visible`` recent steps stacked cleanly: previous steps dim
    into calm context while the newest step animates in with a transformation
    reason pill, down-arrow connector, and Manim ``Write`` reveal.
    """
    from qtpy import QtCore

    from annolid.services.explainer_video_kit import draw_arrow, draw_card, draw_pill

    if not steps:
        return []
    pal = _resolve_palette(palette)
    clamped_idx = max(0, min(len(steps) - 1, int(active_idx)))
    start_idx = max(0, clamped_idx - max(1, int(max_visible)) + 1)
    visible = list(enumerate(steps[start_idx : clamped_idx + 1], start=start_idx))
    n_vis = len(visible)

    x0 = float(rect.left())
    y0 = float(rect.top())
    w = float(rect.width())
    h = float(rect.height())

    gap = 44.0
    slot_h = min(195.0, (h - gap * max(0, n_vis - 1)) / max(1, n_vis))
    total_h = n_vis * slot_h + gap * max(0, n_vis - 1)
    cur_y = y0 + max(0.0, (h - total_h) * 0.42)

    out_rects: list[Any] = []
    for pos, (s_idx, step) in enumerate(visible):
        is_current = s_idx == clamped_idx
        u = smooth(step_progress) if is_current else 1.0
        card_alpha = u if is_current else (0.58 if pos == n_vis - 2 else 0.36)
        card_rect = QtCore.QRectF(x0, cur_y + (1.0 - u) * 18.0, w, slot_h)
        out_rects.append(card_rect)

        if pos > 0:
            arrow_y0 = cur_y - gap + 6.0
            arrow_y1 = cur_y - 6.0
            draw_arrow(
                p,
                x0 + w * 0.5,
                arrow_y0,
                x0 + w * 0.5,
                arrow_y1,
                color=step.accent,
                width=3.0,
                head=9.0,
                progress=u if is_current else 1.0,
            )
            if step.reason:
                draw_pill(
                    p,
                    x0 + w * 0.5 + 24.0,
                    (arrow_y0 + arrow_y1) * 0.5,
                    step.reason,
                    bg=step.accent,
                    bg_alpha=0.20 * card_alpha,
                    border=step.accent,
                    fg=step.accent,
                    font_size=14,
                    pad_x=14.0,
                    pad_y=4.0,
                    align_left=True,
                    palette=pal,
                )

        p.save()
        p.setOpacity(_clamp01(card_alpha))
        draw_card(
            p,
            card_rect,
            fill=pal.panel_alt if is_current else pal.panel,
            fill_alpha=0.94,
            border=step.accent if is_current else pal.border,
            border_alpha=0.92 if is_current else 0.60,
            border_w=2.4 if is_current else 1.4,
            radius=16.0,
            glow=step.accent if is_current else None,
            palette=pal,
        )
        step_badge = f"STEP {s_idx + 1}" + (
            f" · {step.title.upper()}" if step.title else ""
        )
        draw_pill(
            p,
            card_rect.left() + 20.0,
            card_rect.top() + 24.0,
            step_badge,
            bg=step.accent,
            bg_alpha=0.22,
            border=step.accent,
            fg=step.accent,
            font_size=13,
            pad_x=14.0,
            pad_y=4.0,
            align_left=True,
            palette=pal,
        )
        eq_cy = card_rect.top() + slot_h * (0.54 if step.highlight_note else 0.58)
        draw_write_latex(
            p,
            card_rect.center().x(),
            eq_cy,
            step.tex,
            progress=u if is_current else 1.0,
            font_size=26 if is_current else 22,
            color=step.color,
            max_width=w - 96.0,
            spark_color=step.accent,
        )
        if step.highlight_note:
            draw_text_box(
                p,
                QtCore.QRectF(
                    card_rect.left() + 28.0,
                    card_rect.bottom() - 36.0,
                    w - 56.0,
                    28.0,
                ),
                step.highlight_note,
                size=15,
                bold=True,
                color=step.accent if is_current else pal.subtext,
                align="center",
                palette=pal,
            )
        p.restore()
        cur_y += slot_h + gap

    return out_rects


# ---------------------------------------------------------------------------
# 6. Historical Storytelling Timeline (Andrew Ng / 3B1B Origin Arc)
# ---------------------------------------------------------------------------


def draw_history_timeline(
    p: Any,
    rect: Any,
    milestones: Sequence[HistoryMilestone],
    *,
    active_idx: int = 0,
    progress: float = 1.0,
    palette: Any = None,
) -> list[Any]:
    """Draw an animated historical lineage timeline with active era spotlight."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_kit import draw_pill, qcol

    if not milestones:
        return []
    pal = _resolve_palette(palette)
    n = len(milestones)
    act = max(0, min(n - 1, int(active_idx)))
    u = smooth(progress)

    x0 = float(rect.left()) + 96.0
    x1 = float(rect.right()) - 96.0
    track_y = float(rect.top()) + float(rect.height()) * 0.34
    xs = [
        (x0 + x1) * 0.5 if n == 1 else lerp(x0, x1, i / float(n - 1)) for i in range(n)
    ]

    p.save()
    # Base dim timeline rail
    p.setPen(
        QtGui.QPen(qcol(pal.border, 0.70), 4.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
    )
    p.drawLine(QtCore.QPointF(x0, track_y), QtCore.QPointF(x1, track_y))

    # Glowing active rail progressing up to active milestone
    prev_x = xs[max(0, act - 1)] if act > 0 else x0
    cur_x = lerp(prev_x, xs[act], u) if act > 0 else lerp(x0, xs[0], u)
    if cur_x > x0 + 1.0:
        grad = QtGui.QLinearGradient(x0, track_y, cur_x, track_y)
        grad.setColorAt(0.0, QtGui.QColor(milestones[0].color))
        grad.setColorAt(1.0, QtGui.QColor(milestones[act].color))
        p.setPen(
            QtGui.QPen(QtGui.QBrush(grad), 5.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
        )
        p.drawLine(QtCore.QPointF(x0, track_y), QtCore.QPointF(cur_x, track_y))

    node_centers: list[Any] = []
    for idx, ms in enumerate(milestones):
        nx = xs[idx]
        pt = QtCore.QPointF(nx, track_y)
        node_centers.append(pt)
        is_past = idx < act
        is_active = idx == act
        node_alpha = 1.0 if is_past else (u if is_active else 0.25)

        if is_active:
            for r_glow, a_glow in ((26.0, 0.14), (18.0, 0.28)):
                p.setPen(QtCore.Qt.NoPen)
                p.setBrush(qcol(ms.color, a_glow * u))
                p.drawEllipse(pt, r_glow, r_glow)

        p.setPen(QtGui.QPen(qcol(ms.color, 0.95 * node_alpha), 3.0))
        p.setBrush(
            qcol(ms.color if (is_past or is_active) else pal.panel, 0.95 * node_alpha)
        )
        p.drawEllipse(pt, 10.5 if is_active else 8.0, 10.5 if is_active else 8.0)

        # Year pill above node
        draw_pill(
            p,
            nx,
            track_y - 46.0,
            ms.year,
            bg=ms.color,
            bg_alpha=(0.28 if is_active else 0.14) * node_alpha,
            border=ms.color,
            fg=pal.text if is_active else ms.color,
            font_size=16 if is_active else 14,
            pad_x=16.0,
            pad_y=5.0,
            palette=pal,
        )
        # Person + short title below node
        lbl_w = min(280.0, max(160.0, (x1 - x0) / max(1, n) + 40.0))
        draw_text_box(
            p,
            QtCore.QRectF(nx - lbl_w * 0.5, track_y + 24.0, lbl_w, 26.0),
            ms.person,
            size=16 if is_active else 14,
            bold=True,
            color=pal.text if is_active else pal.subtext,
            align="center",
            alpha=node_alpha,
            palette=pal,
        )
        draw_text_box(
            p,
            QtCore.QRectF(nx - lbl_w * 0.5, track_y + 52.0, lbl_w, 46.0),
            ms.title,
            size=14,
            bold=False,
            color=ms.color if is_active else pal.muted,
            align="center",
            alpha=node_alpha,
            palette=pal,
        )

    # Active milestone spotlight card in the lower half of rect
    active_ms = milestones[act]
    card_top = track_y + 118.0
    card_h = max(140.0, float(rect.bottom()) - card_top - 12.0)
    spot_rect = QtCore.QRectF(
        float(rect.left()) + 40.0,
        card_top,
        float(rect.width()) - 80.0,
        card_h,
    )
    badge_txt = f"{active_ms.year} · {active_ms.person}"
    if active_ms.era_tag:
        badge_txt = f"{badge_txt} · {active_ms.era_tag}"
    if (
        active_ms.formula_tex
        or active_ms.key_insight
        or active_ms.portrait_path
        or active_ms.life_note
    ):
        from annolid.services.explainer_video_kit import draw_card

        p.save()
        p.setOpacity(u)
        draw_card(
            p,
            spot_rect,
            fill=pal.panel,
            fill_alpha=0.94,
            border=active_ms.color,
            border_alpha=0.88,
            border_w=2.0,
            radius=18.0,
            glow=active_ms.color,
            palette=pal,
        )
        # Left accent bar
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(active_ms.color, 0.92))
        p.drawRoundedRect(
            QtCore.QRectF(
                spot_rect.left() + 10.0,
                spot_rect.top() + 14.0,
                5.0,
                max(20.0, spot_rect.height() - 28.0),
            ),
            2.5,
            2.5,
        )
        has_portrait_col = bool(active_ms.portrait_path or active_ms.life_note)
        portrait_gutter = 0.0
        if has_portrait_col:
            portrait_gutter = min(230.0, max(170.0, spot_rect.width() * 0.14))
            med_r = min(68.0, max(44.0, (spot_rect.height() - 96.0) * 0.36))
            med_cx = spot_rect.left() + 26.0 + portrait_gutter * 0.5
            med_cy = spot_rect.top() + 28.0 + med_r
            fx, fy, fz = active_ms.portrait_focus
            draw_portrait_medallion(
                p,
                med_cx,
                med_cy,
                med_r,
                active_ms.person,
                years=active_ms.years or active_ms.year,
                location=active_ms.location,
                image_path=active_ms.portrait_path or None,
                accent=active_ms.color,
                progress=u,
                show_label=True,
                x_bias=fx,
                y_bias=fy,
                portrait_zoom=fz,
                palette=pal,
            )

        sx = spot_rect.left() + 34.0 + portrait_gutter
        sw = spot_rect.width() - 64.0 - portrait_gutter
        sy = spot_rect.top() + 22.0
        pill_r = draw_pill(
            p,
            sx,
            sy + 14.0,
            badge_txt,
            bg=active_ms.color,
            bg_alpha=0.22,
            border=active_ms.color,
            fg=active_ms.color,
            font_size=14,
            pad_x=16.0,
            pad_y=5.0,
            align_left=True,
            palette=pal,
        )
        hx = float(pill_r.right()) + 16.0
        draw_text_box(
            p,
            QtCore.QRectF(
                hx, sy - 2.0, max(180.0, spot_rect.right() - 28.0 - hx), 34.0
            ),
            active_ms.title,
            size=24,
            bold=True,
            color=pal.text,
            palette=pal,
        )
        has_formula = bool(active_ms.formula_tex)
        detail_txt = active_ms.detail
        if active_ms.life_note:
            detail_txt = f"{detail_txt}\n{active_ms.life_note}"
        detail_h = 92.0 if has_formula else max(96.0, spot_rect.height() - 126.0)
        draw_text_box(
            p,
            QtCore.QRectF(sx, sy + 46.0, sw, detail_h),
            detail_txt,
            size=20 if active_ms.life_note else 21,
            color=pal.subtext,
            palette=pal,
        )
        if has_formula:
            eq_y = sy + 46.0 + detail_h + 8.0
            eq_h = max(
                74.0,
                spot_rect.bottom() - eq_y - (62.0 if active_ms.key_insight else 20.0),
            )
            eq_box = QtCore.QRectF(sx, eq_y, sw, eq_h)
            draw_card(
                p,
                eq_box,
                fill=pal.bg_top,
                fill_alpha=0.88,
                border=active_ms.color,
                border_alpha=0.45,
                border_w=1.4,
                radius=14.0,
                palette=pal,
            )
            draw_write_latex(
                p,
                eq_box.center().x(),
                eq_box.center().y(),
                active_ms.formula_tex,
                progress=u,
                font_size=28,
                color=active_ms.color,
                max_width=sw - 64.0,
                spark_color=pal.amber,
            )
        if active_ms.key_insight:
            draw_pill(
                p,
                sx + sw * 0.5,
                spot_rect.bottom() - 32.0,
                active_ms.key_insight,
                bg=active_ms.color,
                bg_alpha=0.18,
                border=active_ms.color,
                fg=pal.text,
                font_size=15,
                pad_x=22.0,
                pad_y=6.0,
                palette=pal,
            )
        p.restore()
    else:
        draw_callout_banner(
            p,
            spot_rect,
            badge=badge_txt,
            headline=active_ms.title,
            body=active_ms.detail,
            accent=active_ms.color,
            progress=u,
            palette=pal,
            body_size=20,
        )
    p.restore()
    return node_centers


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

    @property
    def x_min(self) -> float:
        return float(self.x_range[0])

    @property
    def x_max(self) -> float:
        return float(self.x_range[1])

    @property
    def x_step(self) -> float:
        return max(1e-6, float(self.x_range[2]))

    @property
    def y_min(self) -> float:
        return float(self.y_range[0])

    @property
    def y_max(self) -> float:
        return float(self.y_range[1])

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

        from annolid.services.explainer_video_kit import make_font, qcol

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

        from annolid.services.explainer_video_kit import qcol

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
            draw_vector_2d(
                p,
                self,
                a,
                c,
                color=i_hat_color,
                label=f"î ({a:.1f}, {c:.1f})",
                width=4.0,
                palette=palette,
            )
            draw_vector_2d(
                p,
                self,
                b,
                d,
                color=j_hat_color,
                label=f"ĵ ({b:.1f}, {d:.1f})",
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

    from annolid.services.explainer_video_kit import make_font, qcol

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

    from annolid.services.explainer_video_kit import make_font, qcol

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

    from annolid.services.explainer_video_kit import make_font, qcol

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

    from annolid.services.explainer_video_kit import draw_card, make_font, qcol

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

    from annolid.services.explainer_video_kit import make_font, qcol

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

    from annolid.services.explainer_video_kit import draw_card, draw_pill

    if alpha <= 0.01:
        return rect
    pal = _resolve_palette(palette)
    act = _clamp01(active)
    p.save()
    p.setOpacity(_clamp01(alpha))
    draw_card(
        p,
        rect,
        fill=color if act > 0.25 else pal.panel,
        fill_alpha=0.16 * act + 0.90 * (1.0 - 0.5 * act),
        border=color,
        border_alpha=0.60 + 0.38 * act,
        border_w=1.8 + 1.4 * act,
        radius=15.0,
        glow=color if act > 0.15 else None,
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

    from annolid.services.explainer_video_kit import make_font, qcol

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

    from annolid.services.explainer_video_kit import qcol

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

    from annolid.services.explainer_video_kit import make_font, qcol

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

    from annolid.services.explainer_video_kit import draw_pill, qcol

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

    from annolid.services.explainer_video_kit import draw_pill, make_font, qcol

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


def draw_beat_stepper(
    p: Any,
    x: float,
    y: float,
    active_idx: int,
    total_beats: int,
    *,
    accent: str | None = None,
    palette: Any = None,
) -> None:
    """Draw compact 3Blue1Brown beat-progress micro-dots inside a scene header."""
    from qtpy import QtCore

    from annolid.services.explainer_video_kit import qcol

    n = max(1, int(total_beats))
    pal = _resolve_palette(palette)
    acc = accent or pal.cyan
    p.save()
    p.setPen(QtCore.Qt.NoPen)
    cx = float(x)
    for i in range(n):
        if i == active_idx:
            p.setBrush(qcol(acc, 0.96))
            p.drawRoundedRect(QtCore.QRectF(cx, float(y) - 3.5, 22.0, 7.0), 3.5, 3.5)
            cx += 30.0
        elif i < active_idx:
            p.setBrush(qcol(acc, 0.50))
            p.drawEllipse(QtCore.QPointF(cx + 3.5, float(y)), 3.5, 3.5)
            cx += 15.0
        else:
            p.setBrush(qcol(pal.muted, 0.35))
            p.drawEllipse(QtCore.QPointF(cx + 3.5, float(y)), 3.5, 3.5)
            cx += 15.0
    p.restore()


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

    from annolid.services.explainer_video_kit import draw_card, make_font, qcol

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

    from annolid.services.explainer_video_kit import (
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

    from annolid.services.explainer_video_kit import qcol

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


# ---------------------------------------------------------------------------
# 10. Woven Historical Storytelling: Portraits, Archival Plates & Story Cameos
# ---------------------------------------------------------------------------

_STORY_IMAGE_CACHE: dict[str, Any] = {}


def _load_story_qimage(image_path: str | Path | None) -> Any | None:
    """Load and cache a local portrait or archival illustration as a ``QImage``."""
    raw = str(image_path or "").strip()
    if not raw:
        return None
    try:
        p = Path(raw).expanduser()
        if not p.is_file():
            return None
        resolved = p.resolve()
        st = resolved.stat()
        cache_key = f"{resolved}|{st.st_mtime_ns}|{st.st_size}"
        cached = _STORY_IMAGE_CACHE.get(cache_key)
        if cached is not None:
            return cached
        from qtpy import QtGui

        img = QtGui.QImage(str(resolved))
        if img.isNull():
            return None
        img = img.convertToFormat(QtGui.QImage.Format_ARGB32_Premultiplied)
        if len(_STORY_IMAGE_CACHE) >= 64:
            _STORY_IMAGE_CACHE.pop(next(iter(_STORY_IMAGE_CACHE)))
        _STORY_IMAGE_CACHE[cache_key] = img
        return img
    except Exception:
        return None


def _initials_for_name(name: str) -> str:
    parts = [w for w in str(name or "").replace(".", " ").split() if w]
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def _draw_cover_image_in_rect(
    p: Any,
    img: Any,
    target_rect: Any,
    *,
    zoom: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    x_bias: float = 0.50,
    y_bias: float = 0.45,
) -> None:
    """Draw ``img`` cover-cropped cleanly inside ``target_rect`` with optional Ken Burns pan/zoom."""
    from qtpy import QtCore

    iw = float(img.width())
    ih = float(img.height())
    tw = max(1.0, float(target_rect.width()))
    th = max(1.0, float(target_rect.height()))
    if iw <= 1.0 or ih <= 1.0:
        return

    z = max(1.0, float(zoom))
    target_ar = tw / th
    img_ar = iw / ih
    if img_ar > target_ar:
        crop_h = ih / z
        crop_w = crop_h * target_ar
    else:
        crop_w = iw / z
        crop_h = crop_w / target_ar

    cx = iw * float(x_bias) + float(pan_x) * (iw - crop_w) * 0.5
    cy = ih * float(y_bias) + float(pan_y) * (ih - crop_h) * 0.5
    sx = max(0.0, min(iw - crop_w, cx - crop_w * 0.5))
    sy = max(0.0, min(ih - crop_h, cy - crop_h * 0.5))
    src = QtCore.QRectF(sx, sy, crop_w, crop_h)
    p.drawImage(target_rect, img, src)


def draw_portrait_medallion(
    p: Any,
    cx: float,
    cy: float,
    radius: float,
    name: str,
    *,
    years: str = "",
    location: str = "",
    image_path: str | Path | None = None,
    accent: str = "#F7D060",
    progress: float = 1.0,
    show_label: bool = True,
    x_bias: float = 0.50,
    y_bias: float = 0.36,
    portrait_zoom: float = 1.06,
    palette: Any = None,
) -> Any:
    """Draw a museum-grade circular scientist portrait medallion (real image or engraved crest)."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_kit import make_font, qcol

    pal = _resolve_palette(palette)
    u = smooth(progress)
    r = max(16.0, float(radius))
    bounds = QtCore.QRectF(float(cx) - r, float(cy) - r, 2.0 * r, 2.0 * r)
    if u <= 0.01:
        return bounds

    p.save()
    p.setOpacity(p.opacity() * u)

    # Soft studio halo behind medallion
    for dr, ga in ((10.0, 0.12), (5.0, 0.22)):
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(accent, ga))
        p.drawEllipse(QtCore.QPointF(cx, cy), r + dr, r + dr)

    # Circular clipped interior (photo/illustration OR engraved monogram crest)
    clip = QtGui.QPainterPath()
    clip.addEllipse(bounds)
    p.save()
    p.setClipPath(clip, QtCore.Qt.IntersectClip)

    img = _load_story_qimage(image_path)
    if img is not None:
        _draw_cover_image_in_rect(
            p, img, bounds, zoom=portrait_zoom, x_bias=x_bias, y_bias=y_bias
        )
        # Subtle radial edge vignette so portrait melts cleanly into dark obsidian board
        vig = QtGui.QRadialGradient(cx, cy, r)
        vig.setColorAt(0.0, QtGui.QColor(0, 0, 0, 0))
        vig.setColorAt(0.74, QtGui.QColor(7, 11, 18, 28))
        vig.setColorAt(1.0, QtGui.QColor(7, 11, 18, 155))
        p.fillRect(bounds, vig)
    else:
        bg_grad = QtGui.QRadialGradient(cx - r * 0.25, cy - r * 0.25, r * 1.35)
        bg_grad.setColorAt(0.0, qcol(accent, 0.28))
        bg_grad.setColorAt(0.65, QtGui.QColor(pal.panel_alt))
        bg_grad.setColorAt(1.0, QtGui.QColor(pal.bg_top))
        p.fillRect(bounds, bg_grad)
        p.setPen(QtGui.QPen(qcol(accent, 0.42), 1.2, QtCore.Qt.DashLine))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawEllipse(QtCore.QPointF(cx, cy), r * 0.80, r * 0.80)
        initials = _initials_for_name(name)
        mfont = make_font(pal.font_note, max(16, int(round(r * 0.68))), bold=True)
        p.setFont(mfont)
        p.setPen(qcol(accent, 0.96))
        p.drawText(bounds, QtCore.Qt.AlignCenter, initials)
    p.restore()

    # Double brass/accent metallic border
    p.setBrush(QtCore.Qt.NoBrush)
    p.setPen(QtGui.QPen(qcol(accent, 0.95), 2.6))
    p.drawEllipse(QtCore.QPointF(cx, cy), r, r)
    p.setPen(QtGui.QPen(qcol("#FFFFFF", 0.35), 1.0))
    p.drawEllipse(QtCore.QPointF(cx, cy), r - 2.6, r - 2.6)

    if show_label and name:
        nfont = make_font(pal.font_ui, 15 if r >= 44.0 else 13, bold=True)
        fm = QtGui.QFontMetricsF(nfont)
        lw = max(r * 2.5, fm.horizontalAdvance(name) + 18.0)
        draw_text_box(
            p,
            QtCore.QRectF(float(cx) - lw * 0.5, float(cy) + r + 8.0, lw, 24.0),
            name,
            size=15 if r >= 44.0 else 13,
            bold=True,
            color=pal.text,
            align="center",
            wrap=False,
            palette=pal,
        )
        meta = " · ".join(x for x in (years, location) if x)
        if meta:
            mfont2 = make_font(pal.font_ui, 12)
            fm2 = QtGui.QFontMetricsF(mfont2)
            mw = max(lw, fm2.horizontalAdvance(meta) + 16.0)
            draw_text_box(
                p,
                QtCore.QRectF(float(cx) - mw * 0.5, float(cy) + r + 30.0, mw, 22.0),
                meta,
                size=12,
                color=accent,
                align="center",
                wrap=False,
                palette=pal,
            )

    p.restore()
    return bounds


def draw_archival_plate(
    p: Any,
    rect: Any,
    *,
    image_path: str | Path | None = None,
    title: str = "",
    caption: str = "",
    year: str = "",
    location: str = "",
    credit: str = "",
    accent: str = "#F7D060",
    ken_burns_t: float = 0.0,
    progress: float = 1.0,
    palette: Any = None,
) -> Any:
    """Render a documentary archival illustration/portrait plate with smooth Ken Burns motion."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_kit import draw_card, draw_pill, qcol

    pal = _resolve_palette(palette)
    u = smooth(progress)
    if u <= 0.01:
        return rect

    p.save()
    p.setOpacity(p.opacity() * u)
    draw_card(
        p,
        rect,
        fill=pal.bg_top,
        fill_alpha=0.96,
        border=accent,
        border_alpha=0.84,
        border_w=2.2,
        radius=18.0,
        glow=accent,
        palette=pal,
    )

    inner = rect.adjusted(10.0, 10.0, -10.0, -10.0)
    clip = QtGui.QPainterPath()
    clip.addRoundedRect(inner, 12.0, 12.0)

    p.save()
    p.setClipPath(clip, QtCore.Qt.IntersectClip)
    img = _load_story_qimage(image_path)
    if img is not None:
        kb = _clamp01(float(ken_burns_t) / 18.0)
        zoom = 1.01 + 0.065 * kb
        pan_x = lerp(-0.22, 0.22, kb)
        pan_y = lerp(-0.12, 0.12, kb)
        _draw_cover_image_in_rect(
            p, img, inner, zoom=zoom, pan_x=pan_x, pan_y=pan_y, y_bias=0.45
        )
    else:
        # Tasteful copperplate-grid documentary placeholder when no picture file is attached yet
        bg = QtGui.QLinearGradient(inner.topLeft(), inner.bottomRight())
        bg.setColorAt(0.0, QtGui.QColor(pal.panel_alt))
        bg.setColorAt(1.0, QtGui.QColor(pal.bg_top))
        p.fillRect(inner, bg)
        p.setPen(QtGui.QPen(qcol(accent, 0.14), 1.0))
        step = 34.0
        gx = float(inner.left()) + step
        while gx < float(inner.right()):
            p.drawLine(
                QtCore.QPointF(gx, inner.top()), QtCore.QPointF(gx, inner.bottom())
            )
            gx += step
        gy = float(inner.top()) + step
        while gy < float(inner.bottom()):
            p.drawLine(
                QtCore.QPointF(inner.left(), gy), QtCore.QPointF(inner.right(), gy)
            )
            gy += step
        # Decorative astronomical/optical compass ring in background
        cc = inner.center()
        cr = min(inner.width(), inner.height()) * 0.26
        p.setPen(QtGui.QPen(qcol(accent, 0.28), 1.6, QtCore.Qt.DashLine))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawEllipse(cc, cr, cr)
        p.drawEllipse(cc, cr * 0.62, cr * 0.62)
        if title:
            draw_text_box(
                p,
                inner.adjusted(36.0, 56.0, -36.0, -72.0),
                title,
                size=26,
                bold=True,
                italic=True,
                family=pal.font_note,
                color=accent,
                align="center",
                valign="center",
                palette=pal,
            )

    # Bottom scrim for crystal-clear archival caption & provenance credit
    if caption or credit:
        scrim_h = min(132.0, inner.height() * 0.34)
        scrim_rect = QtCore.QRectF(
            inner.left(), inner.bottom() - scrim_h, inner.width(), scrim_h
        )
        grad = QtGui.QLinearGradient(
            inner.left(), scrim_rect.top(), inner.left(), inner.bottom()
        )
        grad.setColorAt(0.0, QtGui.QColor(7, 11, 18, 0))
        grad.setColorAt(0.38, QtGui.QColor(7, 11, 18, 178))
        grad.setColorAt(1.0, QtGui.QColor(7, 11, 18, 232))
        p.fillRect(scrim_rect, grad)
        if caption:
            draw_text_box(
                p,
                QtCore.QRectF(
                    inner.left() + 20.0,
                    inner.bottom() - (78.0 if credit else 60.0),
                    inner.width() - 40.0,
                    50.0,
                ),
                caption,
                size=16,
                bold=True,
                color=pal.text,
                valign="bottom",
                palette=pal,
            )
        if credit:
            draw_text_box(
                p,
                QtCore.QRectF(
                    inner.left() + 20.0,
                    inner.bottom() - 26.0,
                    inner.width() - 40.0,
                    20.0,
                ),
                credit,
                size=12,
                italic=True,
                color=pal.muted,
                align="right",
                palette=pal,
            )

    # Subtle museum inner hairline frame
    p.setPen(QtGui.QPen(qcol(accent, 0.36), 1.2))
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawRoundedRect(inner.adjusted(1.0, 1.0, -1.0, -1.0), 11.0, 11.0)
    p.restore()

    # Top-left archival year & location stamp pill
    stamp = " · ".join(x for x in (year, location) if x)
    if stamp:
        draw_pill(
            p,
            inner.left() + 14.0,
            inner.top() + 26.0,
            stamp.upper(),
            bg="#070B12",
            bg_alpha=0.84,
            border=accent,
            fg=accent,
            font_size=13,
            pad_x=14.0,
            pad_y=5.0,
            align_left=True,
            palette=pal,
        )

    p.restore()
    return rect


def draw_story_cameo(
    p: Any,
    rect: Any,
    name: str,
    anecdote: str,
    *,
    years: str = "",
    location: str = "",
    image_path: str | Path | None = None,
    accent: str = "#F7D060",
    badge: str = "",
    progress: float = 1.0,
    x_bias: float = 0.50,
    y_bias: float = 0.36,
    portrait_zoom: float = 1.06,
    palette: Any = None,
) -> Any:
    """Draw a compact woven human-story cameo strip that pairs naturally with live math/plots."""
    from qtpy import QtCore

    from annolid.services.explainer_video_kit import draw_card, draw_pill

    pal = _resolve_palette(palette)
    u = smooth(progress)
    if u <= 0.01:
        return rect

    dy = (1.0 - u) * 10.0
    box = rect.translated(0.0, dy)
    p.save()
    p.setOpacity(p.opacity() * u)
    draw_card(
        p,
        box,
        fill=pal.panel,
        fill_alpha=0.94,
        border=accent,
        border_alpha=0.80,
        border_w=1.8,
        radius=16.0,
        glow=accent,
        palette=pal,
    )

    r = min(40.0, max(22.0, box.height() * 0.36))
    med_cx = box.left() + 18.0 + r
    med_cy = box.center().y()
    draw_portrait_medallion(
        p,
        med_cx,
        med_cy,
        r,
        name,
        years=years,
        location=location,
        image_path=image_path,
        accent=accent,
        progress=1.0,
        show_label=False,
        x_bias=x_bias,
        y_bias=y_bias,
        portrait_zoom=portrait_zoom,
        palette=pal,
    )

    tx = med_cx + r + 18.0
    tw = max(120.0, box.right() - tx - 18.0)
    hdr_tag = badge or " · ".join(x for x in (name, years, location) if x)
    compact = box.height() < 105.0
    pill_y = box.top() + (22.0 if compact else 28.0)
    draw_pill(
        p,
        tx,
        pill_y,
        hdr_tag,
        bg=accent,
        bg_alpha=0.20,
        border=accent,
        fg=accent,
        font_size=12 if compact else 13,
        pad_x=12.0,
        pad_y=3.0 if compact else 4.0,
        align_left=True,
        palette=pal,
    )
    body_top = pill_y + (16.0 if compact else 22.0)
    draw_text_box(
        p,
        QtCore.QRectF(tx, body_top, tw, max(24.0, box.bottom() - body_top - 8.0)),
        anecdote,
        size=14 if compact else 17,
        color=pal.text if compact else pal.subtext,
        palette=pal,
    )
    p.restore()
    return box


def draw_quote_ribbon(
    p: Any,
    rect: Any,
    quote: str,
    attribution: str = "",
    *,
    accent: str = "#F7D060",
    progress: float = 1.0,
    palette: Any = None,
) -> Any:
    """Draw a 3Blue1Brown-style serif italic historical quote or turning-point story card."""
    from qtpy import QtCore

    from annolid.services.explainer_video_kit import draw_card, make_font, qcol

    pal = _resolve_palette(palette)
    u = smooth(progress)
    if u <= 0.01 or not quote:
        return rect

    dy = (1.0 - u) * 10.0
    box = rect.translated(0.0, dy)
    p.save()
    p.setOpacity(p.opacity() * u)
    draw_card(
        p,
        box,
        fill=pal.bg_top,
        fill_alpha=0.90,
        border=accent,
        border_alpha=0.62,
        border_w=1.6,
        radius=16.0,
        palette=pal,
    )
    # Left brass vertical quote rule
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(qcol(accent, 0.90))
    p.drawRoundedRect(
        QtCore.QRectF(
            box.left() + 12.0,
            box.top() + 16.0,
            4.0,
            max(16.0, box.height() - 32.0),
        ),
        2.0,
        2.0,
    )
    # Subtle oversized opening quotation mark
    p.setFont(make_font(pal.font_note, 54, bold=True))
    p.setPen(qcol(accent, 0.26))
    p.drawText(
        QtCore.QRectF(box.left() + 24.0, box.top() + 4.0, 48.0, 56.0),
        QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop,
        "“",
    )
    q_h = max(36.0, box.height() - (46.0 if attribution else 24.0))
    draw_text_box(
        p,
        QtCore.QRectF(box.left() + 54.0, box.top() + 16.0, box.width() - 74.0, q_h),
        quote,
        size=19 if box.height() >= 120.0 else 16,
        italic=True,
        family=pal.font_note,
        color=pal.text,
        valign="center",
        palette=pal,
    )
    if attribution:
        draw_text_box(
            p,
            QtCore.QRectF(
                box.left() + 54.0,
                box.bottom() - 32.0,
                box.width() - 74.0,
                24.0,
            ),
            f"— {attribution}",
            size=14,
            bold=True,
            color=accent,
            align="right",
            palette=pal,
        )
    p.restore()
    return box


def draw_scene_header_with_cameo(
    p: Any,
    eyebrow: str,
    title: str,
    accent: str,
    active_beat: int,
    total_beats: int,
    *,
    cameo_name: str,
    cameo_anecdote: str,
    cameo_years: str = "",
    cameo_location: str = "",
    cameo_image: str | Path | None = None,
    cameo_face: tuple[float, float, float] = (0.50, 0.36, 1.06),
    cameo_accent: str | None = None,
    cameo_badge: str = "",
    cameo_progress: float = 1.0,
    palette: Any = None,
) -> None:
    """Draw a cameo-safe scene header + beat stepper paired with a top-right scientist cameo."""
    from qtpy import QtCore

    from annolid.services.explainer_video_kit import draw_scene_header

    pal = _resolve_palette(palette)
    draw_scene_header(
        p,
        eyebrow,
        title,
        accent,
        max_width=1196.0,
        title_size=34,
        palette=pal,
    )
    draw_beat_stepper(
        p, 180.0, 184.0, active_beat, total_beats, accent=accent, palette=pal
    )
    fx, fy, fz = cameo_face
    c_acc = cameo_accent or accent
    tag = cameo_badge or " · ".join(x for x in (cameo_years, cameo_name) if x)
    draw_story_cameo(
        p,
        QtCore.QRectF(1296.0, 88.0, 548.0, 106.0),
        cameo_name,
        cameo_anecdote,
        years=cameo_years,
        location=cameo_location,
        image_path=cameo_image,
        accent=c_acc,
        badge=tag,
        progress=cameo_progress,
        x_bias=fx,
        y_bias=fy,
        portrait_zoom=fz,
        palette=pal,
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

    from annolid.services.explainer_video_kit import draw_card, draw_pill, qcol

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

    from annolid.services.explainer_video_kit import (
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

    from annolid.services.explainer_video_kit import (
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

    from annolid.services.explainer_video_kit import (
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

    from annolid.services.explainer_video_kit import (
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
            palette=pal,
        )
    p.restore()
    return plot


__all__ = [
    "Camera2D",
    "CameraState",
    "DerivationStep",
    "EquationTerm",
    "HistoryMilestone",
    "NumberPlane",
    "RATE_FUNCTIONS",
    "RateFn",
    "ValueKeyframe",
    "ValueTracker",
    "array_to_colormap_qimage",
    "beat_pulse",
    "beat_window",
    "camera_focus_rect",
    "compute_backprojection",
    "compute_radon_sinogram",
    "double_smooth",
    "draw_1d_signal_card",
    "draw_archival_plate",
    "draw_beat_stepper",
    "draw_callout_banner",
    "draw_ct_gantry_and_sinogram",
    "draw_curl_loop",
    "draw_curly_brace",
    "draw_dual_signal_compare_card",
    "draw_em_wave_3d",
    "draw_equation_anatomy",
    "draw_equation_derivation",
    "draw_flow_node",
    "draw_focus_dimmer",
    "draw_function_graph",
    "draw_gaussian_surface",
    "draw_heatmap_panel",
    "draw_history_timeline",
    "draw_light_beam_cuvette",
    "draw_morphing_bars",
    "draw_number_line",
    "draw_parameter_slider",
    "draw_polar_jacobian_diagram",
    "draw_portrait_medallion",
    "draw_quote_ribbon",
    "draw_scatter_with_fit",
    "draw_scene_header_with_cameo",
    "draw_signal_flow",
    "draw_spectrum_bar",
    "draw_story_cameo",
    "draw_surrounding_rect",
    "draw_text_box",
    "draw_vector_2d",
    "draw_vector_field_2d",
    "draw_write_latex",
    "filter_sinogram_1d",
    "get_fbp_filter_curve",
    "get_rate_function",
    "lagged_progress",
    "lerp",
    "linear",
    "make_point_phantom",
    "make_shepp_logan_phantom",
    "overshoot",
    "rush_from",
    "rush_into",
    "smooth",
    "smootherstep",
    "spring",
    "there_and_back",
    "there_and_back_with_pause",
    "wavelength_to_hex",
    "wiggle",
]
