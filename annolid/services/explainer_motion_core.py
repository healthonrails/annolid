"""Core Manim-inspired rate functions, ValueTracker, Camera2D, and equation anatomy.

Extracted from :mod:`annolid.services.explainer_motion` as the shared foundation
for math worlds, physics/optics, historical storytelling, and tomography modules.
All ``qtpy`` / ``matplotlib`` / ``numpy`` imports remain lazy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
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
class NotationItem:
    """Single mathematical symbol or notation entry for a LaTeX symbol glossary."""

    symbol_tex: str
    name: str
    meaning: str
    color: str = "#58C4DD"
    domain: str = ""
    example: str = ""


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
    from annolid.services.explainer_video_board import DARK_LECTURE_PALETTE

    return DARK_LECTURE_PALETTE


def _split_inline_math_tokens(line: str) -> list[tuple[str, str]]:
    """Split a single line into ``('text', ...)`` and ``('math', tex)`` tokens.

    Unescaped ``$...$`` and ``$$...$$`` spans become inline LaTeX math tokens;
    ``\\$`` renders as a literal dollar sign. Unclosed trailing delimiters stay
    plain text safely.
    """
    tokens: list[tuple[str, str]] = []
    buf: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if line[i] == "\\" and i + 1 < n and line[i + 1] == "$":
            buf.append("$")
            i += 2
            continue
        if line[i] == "$":
            is_display = i + 1 < n and line[i + 1] == "$"
            delim_len = 2 if is_display else 1
            j = i + delim_len
            found = -1
            while j < n:
                if line[j] == "\\" and j + 1 < n and line[j + 1] == "$":
                    j += 2
                    continue
                if is_display:
                    if line[j] == "$" and j + 1 < n and line[j + 1] == "$":
                        found = j
                        break
                else:
                    if line[j] == "$":
                        found = j
                        break
                j += 1
            if found != -1 and found > i + delim_len:
                inner = line[i + delim_len : found].strip()
                if inner:
                    if buf:
                        tokens.append(("text", "".join(buf)))
                        buf.clear()
                    tokens.append(("math", inner))
                    i = found + delim_len
                    continue
            if is_display:
                buf.append("$$")
                i += 2
                continue
        buf.append(line[i])
        i += 1
    if buf:
        tokens.append(("text", "".join(buf)))
    return tokens


def _draw_math_rich_text_box(
    p: Any,
    target: Any,
    text: str,
    *,
    font: Any,
    size: int,
    color: str,
    align: str,
    valign: str,
    wrap: bool,
    alpha: float,
) -> None:
    """Word-wrap mixed prose and inline ``$...$`` LaTeX/matrix tokens inside ``target``."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import qcol, render_latex_qimage

    fm = QtGui.QFontMetricsF(font)
    line_base_h = float(fm.height()) * 1.18
    space_w = float(fm.horizontalAdvance(" "))
    max_w = max(24.0, float(target.width()))
    # Match inline math cap-height harmoniously with UI pixel font size
    math_fs = max(14, int(round(size * 1.08)))
    math_scale = 0.46

    # Build wrapped visual lines: each item is ("text", str, w, h) or ("math", QImage, w, h)
    visual_lines: list[tuple[list[tuple[str, Any, float, float]], float, float]] = []
    for raw_para in str(text).split("\n"):
        if not raw_para.strip():
            visual_lines.append(([], 0.0, line_base_h * 0.72))
            continue

        # Convert paragraph into wrappable groups (glue adjacent non-space atoms, e.g. math + trailing ',')
        groups: list[list[tuple[str, Any, float, float]]] = []
        cur_grp: list[tuple[str, Any, float, float]] = []

        for kind, content in _split_inline_math_tokens(raw_para):
            if kind == "math" and content:
                im = render_latex_qimage(content, font_size=math_fs, color=color)
                mw = float(im.width()) * math_scale
                mh = float(im.height()) * math_scale
                if mw > max_w and mw > 1e-3:
                    r = max_w / mw
                    mw *= r
                    mh *= r
                cur_grp.append(("math", im, mw, mh))
            else:
                parts = content.split(" ")
                for pi, word in enumerate(parts):
                    if word:
                        cur_grp.append(
                            (
                                "text",
                                word,
                                float(fm.horizontalAdvance(word)),
                                line_base_h,
                            )
                        )
                    if pi < len(parts) - 1:
                        if cur_grp:
                            groups.append(list(cur_grp))
                            cur_grp.clear()
                        groups.append([("space", " ", space_w, line_base_h)])
        if cur_grp:
            groups.append(list(cur_grp))
            cur_grp.clear()

        # Greedy word wrap across atomic groups (so trailing ',' / '.' never orphans!)
        cur_items: list[tuple[str, Any, float, float]] = []
        cur_w = 0.0
        cur_h = line_base_h
        for grp in groups:
            is_space = len(grp) == 1 and grp[0][0] == "space"
            if is_space and not cur_items:
                continue
            grp_w = sum(a[2] for a in grp)
            grp_h = max(a[3] for a in grp)
            if wrap and cur_items and (cur_w + grp_w) > max_w + 1.0:
                while cur_items and cur_items[-1][0] == "space":
                    cur_w -= cur_items.pop()[2]
                visual_lines.append((cur_items, cur_w, cur_h))
                cur_items = []
                cur_w = 0.0
                cur_h = line_base_h
                if is_space:
                    continue
            cur_items.extend(grp)
            cur_w += grp_w
            cur_h = max(cur_h, grp_h + 4.0)
        while cur_items and cur_items[-1][0] == "space":
            cur_w -= cur_items.pop()[2]
        if cur_items:
            visual_lines.append((cur_items, cur_w, cur_h))

    if not visual_lines:
        return

    line_gap = max(2.0, float(size) * 0.18)
    total_h = sum(lh for _, _, lh in visual_lines) + line_gap * max(
        0, len(visual_lines) - 1
    )
    avail_h = max(12.0, float(target.height()))
    if total_h > avail_h and len(visual_lines) > 1:
        line_gap = max(0.0, line_gap * 0.35)
        total_h = sum(lh for _, _, lh in visual_lines) + line_gap * max(
            0, len(visual_lines) - 1
        )
    v_fit = min(1.0, avail_h / max(total_h, 1.0)) if total_h > avail_h else 1.0
    drawn_h = total_h * v_fit

    if valign == "center":
        cur_y = float(target.top()) + (avail_h - drawn_h) * 0.5
    elif valign == "bottom":
        cur_y = float(target.bottom()) - drawn_h
    else:
        cur_y = float(target.top())

    p.save()
    p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
    p.setFont(font)
    p.setPen(qcol(color, 1.0))
    p.setOpacity(p.opacity() * _clamp01(alpha))
    for items, lw, lh in visual_lines:
        lh_s = lh * v_fit
        lw_s = lw * v_fit
        if align == "center":
            cx = float(target.left()) + (float(target.width()) - lw_s) * 0.5
        elif align == "right":
            cx = float(target.right()) - lw_s
        else:
            cx = float(target.left())
        mid_y = cur_y + lh_s * 0.5
        for ak, aval, aw, ah in items:
            aw_s = aw * v_fit
            ah_s = ah * v_fit
            if ak == "text":
                if v_fit < 0.99:
                    p.save()
                    p.translate(cx, mid_y)
                    p.scale(v_fit, v_fit)
                    p.drawText(
                        QtCore.QRectF(0.0, -line_base_h * 0.5, aw + 2.0, line_base_h),
                        QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                        str(aval),
                    )
                    p.restore()
                else:
                    p.drawText(
                        QtCore.QRectF(
                            cx, mid_y - line_base_h * 0.5, aw + 2.0, line_base_h
                        ),
                        QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                        str(aval),
                    )
            elif ak == "math":
                p.drawImage(QtCore.QRectF(cx, mid_y - ah_s * 0.5, aw_s, ah_s), aval)
            cx += aw_s
        cur_y += lh_s + line_gap * v_fit
    p.restore()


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
    parse_math: bool = False,
    palette: Any = None,
) -> None:
    """Draw word-wrapped typography cleanly inside ``rect`` (with optional inline ``$...$`` math)."""
    from qtpy import QtCore

    from annolid.services.explainer_video_board import make_font, qcol

    if alpha <= 0.01 or not text:
        return
    pal = _resolve_palette(palette)
    target = rect.translated(0.0, float(dy)) if abs(dy) > 0.01 else rect
    font = make_font(
        family or pal.font_ui, int(size), bold=bool(bold), italic=bool(italic)
    )
    if parse_math and "$" in str(text):
        _draw_math_rich_text_box(
            p,
            target,
            str(text),
            font=font,
            size=int(size),
            color=color or pal.text,
            align=align,
            valign=valign,
            wrap=wrap,
            alpha=alpha,
        )
        return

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

    p.save()
    raw_txt = str(text)
    if wrap and float(target.height()) > 16.0 and float(target.width()) > 24.0:
        from qtpy import QtGui

        cur_sz = int(size)
        min_sz = max(10, cur_sz - 4)
        fm = QtGui.QFontMetricsF(font)
        need_h = fm.boundingRect(target, flags, raw_txt).height()
        while cur_sz > min_sz and need_h > float(target.height()) + 2.0:
            cur_sz -= 1
            font = make_font(
                family or pal.font_ui, cur_sz, bold=bool(bold), italic=bool(italic)
            )
            fm = QtGui.QFontMetricsF(font)
            need_h = fm.boundingRect(target, flags, raw_txt).height()
    p.setFont(font)
    p.setPen(qcol(color or pal.text, alpha))
    p.drawText(target, flags, raw_txt)
    p.restore()


def _safe_uppercase_badge(text: str) -> str:
    """Uppercase ASCII letters while preserving Greek symbols and inline ``$...$`` math."""
    raw = str(text or "")
    out: list[str] = []
    in_math = False
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n and raw[i + 1] == "$":
            out.append(raw[i : i + 2])
            i += 2
            continue
        if ch == "$":
            in_math = not in_math
            out.append(ch)
            i += 1
            continue
        if not in_math and "a" <= ch <= "z":
            out.append(ch.upper())
        else:
            out.append(ch)
        i += 1
    return "".join(out)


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
    parse_math: bool = False,
) -> None:
    """Andrew Ng / 3B1B left-accented insight or historical note banner."""
    from qtpy import QtCore

    from annolid.services.explainer_video_board import draw_card, draw_pill, qcol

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
            _safe_uppercase_badge(badge),
            bg=acc,
            bg_alpha=0.22,
            border=acc,
            fg=acc,
            font_size=13,
            pad_x=14.0,
            pad_y=5.0,
            align_left=True,
            max_width=inner_w,
            palette=pal,
        )
        if headline:
            from qtpy import QtGui

            from annolid.services.explainer_video_board import make_font

            h_font = make_font(pal.font_ui, 19, bold=True)
            h_need = QtGui.QFontMetricsF(h_font).horizontalAdvance(headline) + 12.0
            avail_beside = float(r.right()) - float(pill_rect.right()) - 32.0
            if avail_beside >= h_need and "$" not in headline:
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
                    parse_math=parse_math,
                    palette=pal,
                )
                cur_y = pill_rect.bottom() + 10.0
            else:
                cur_y = pill_rect.bottom() + 8.0
                draw_text_box(
                    p,
                    QtCore.QRectF(inner_x, cur_y, inner_w, 34.0),
                    headline,
                    size=19,
                    bold=True,
                    color=pal.text,
                    valign="center",
                    wrap=False,
                    parse_math=parse_math,
                    palette=pal,
                )
                cur_y += 38.0
        else:
            cur_y = pill_rect.bottom() + 10.0
    elif headline:
        draw_text_box(
            p,
            QtCore.QRectF(inner_x, cur_y, inner_w, 34.0),
            headline,
            size=20,
            bold=True,
            color=acc,
            parse_math=parse_math,
            palette=pal,
        )
        cur_y += 38.0

    draw_text_box(
        p,
        QtCore.QRectF(inner_x, cur_y, inner_w, max(24.0, r.bottom() - cur_y - 14.0)),
        body,
        size=body_size,
        bold=False,
        color=pal.text,
        parse_math=parse_math,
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

    from annolid.services.explainer_video_board import qcol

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

    from annolid.services.explainer_video_board import draw_latex, qcol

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
    max_height: float | None = None,
    scale: float = 0.60,
    spark_color: str | None = None,
) -> Any:
    """Manim ``Write``-inspired progressive left-to-right reveal of a LaTeX equation or matrix."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import qcol, render_latex_qimage

    u = smooth(progress)
    if u <= 0.005:
        return QtCore.QRectF(x, y, 0.0, 0.0)

    img = render_latex_qimage(tex, font_size=font_size, color=color, dpi=dpi)
    dw = float(img.width()) * float(scale)
    dh = float(img.height()) * float(scale)
    fit = 1.0
    if max_width is not None and dw > float(max_width) and dw > 1e-3:
        fit = min(fit, float(max_width) / dw)
    if max_height is not None and dh > float(max_height) and dh > 1e-3:
        fit = min(fit, float(max_height) / dh)
    dw *= fit
    dh *= fit

    if align == "left":
        rx = float(x)
    elif align == "right":
        rx = float(x) - dw
    else:
        rx = float(x) - dw * 0.5
    ry = float(y) - dh * 0.5
    target = QtCore.QRectF(rx, ry, dw, dh)

    p.save()
    p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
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
    max_height: float | None = None,
    inactive_alpha: float = 0.28,
    show_all_braces: bool = False,
    callout_rect: Any = None,
    parse_math: bool = True,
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
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import render_latex_qimage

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
    max_raw_h = max((item[4] for item in pieces), default=1.0)
    fit = min(1.0, float(max_width) / max(total_w, 1.0))
    if max_height is not None and max_raw_h > 1e-3:
        fit = min(fit, float(max_height) / max_raw_h)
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
            p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
            p.setOpacity(p.opacity() * _clamp01(op_alpha))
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
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
        p.setOpacity(p.opacity() * _clamp01(opacity))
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
        from annolid.services.explainer_video_board import draw_pill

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
                parse_math=parse_math,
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

    from annolid.services.explainer_video_board import draw_arrow, draw_card, draw_pill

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
                reason_x = x0 + w * 0.5 + 24.0
                reason_max_w = max(120.0, (x0 + w) - reason_x - 14.0)
                draw_pill(
                    p,
                    reason_x,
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
                    max_width=reason_max_w,
                    palette=pal,
                )

        p.save()
        p.setOpacity(p.opacity() * _clamp01(card_alpha))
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
        raw_title = str(step.title or "").strip()
        if raw_title and re.match(r"^step\s+\d+\b", raw_title, re.IGNORECASE):
            step_badge = _safe_uppercase_badge(raw_title)
        else:
            step_badge = f"STEP {s_idx + 1}" + (
                f" · {_safe_uppercase_badge(raw_title)}" if raw_title else ""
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
            max_width=max(120.0, w - 40.0),
            palette=pal,
        )
        eq_cy = card_rect.top() + slot_h * (0.54 if step.highlight_note else 0.58)
        eq_max_h = max(44.0, slot_h - (88.0 if step.highlight_note else 62.0))
        draw_write_latex(
            p,
            card_rect.center().x(),
            eq_cy,
            step.tex,
            progress=u if is_current else 1.0,
            font_size=26 if is_current else 22,
            color=step.color,
            max_width=w - 96.0,
            max_height=eq_max_h,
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
                parse_math=True,
                palette=pal,
            )
        p.restore()
        cur_y += slot_h + gap

    return out_rects


def draw_notation_legend(
    p: Any,
    rect: Any,
    items: Sequence[NotationItem],
    *,
    title: str = "NOTATION & SYMBOL GUIDE",
    active_idx: int | None = None,
    progress: float = 1.0,
    columns: int | None = None,
    accent: str | None = None,
    palette: Any = None,
) -> list[Any]:
    """Render a clean, color-coded LaTeX symbol & notation glossary inside ``rect``.

    Every symbol is rendered in publication-grade STIX LaTeX inside a glowing well
    alongside its plain-English name, optional domain/units pill, and intuition
    (with inline ``$...$`` math support). Automatically chooses a calm 1-row strip,
    1-column list, or 2-column grid to prevent visual crowding.
    """
    from qtpy import QtCore

    from annolid.services.explainer_video_board import draw_card, draw_latex, draw_pill

    if not items:
        return []
    pal = _resolve_palette(palette)
    acc = accent or pal.cyan
    u = smooth(progress)
    if u <= 0.01:
        return []

    n = len(items)
    rx = float(rect.left())
    ry = float(rect.top())
    rw = float(rect.width())
    rh = float(rect.height())
    compact_strip = rh < 168.0 and n <= 4

    p.save()
    p.setOpacity(p.opacity() * u)
    draw_card(
        p,
        rect,
        fill=pal.panel,
        fill_alpha=0.92,
        border=acc,
        border_alpha=0.72,
        border_w=1.8,
        radius=18.0,
        palette=pal,
    )

    body_top = ry + 14.0
    if title and not compact_strip:
        draw_pill(
            p,
            rx + 22.0,
            ry + 28.0,
            _safe_uppercase_badge(title),
            bg=acc,
            bg_alpha=0.20,
            border=acc,
            fg=acc,
            font_size=13,
            pad_x=14.0,
            pad_y=4.0,
            align_left=True,
            max_width=rw - 44.0,
            palette=pal,
        )
        body_top = ry + 56.0
    elif title and compact_strip:
        draw_pill(
            p,
            rx + 18.0,
            ry + 22.0,
            _safe_uppercase_badge(title),
            bg=acc,
            bg_alpha=0.18,
            border=acc,
            fg=acc,
            font_size=11,
            pad_x=10.0,
            pad_y=2.5,
            align_left=True,
            max_width=rw - 36.0,
            palette=pal,
        )
        body_top = ry + 42.0

    if columns is not None and int(columns) >= 1:
        cols = min(n, int(columns))
    elif compact_strip:
        cols = n
    elif rw >= 940.0 and n >= 3:
        cols = 2
    else:
        cols = 1

    rows = int(math.ceil(n / float(cols)))
    pad_x = 18.0
    pad_bot = 14.0
    gap_x = 16.0
    gap_y = 12.0 if not compact_strip else 8.0
    avail_w = max(80.0, rw - pad_x * 2.0)
    avail_h = max(48.0, (ry + rh - pad_bot) - body_top)
    cell_w = (avail_w - gap_x * max(0, cols - 1)) / float(cols)
    cell_h = (avail_h - gap_y * max(0, rows - 1)) / float(rows)

    out_rects: list[Any] = []
    for idx, item in enumerate(items):
        r_i, c_i = divmod(idx, cols)
        cx0 = rx + pad_x + c_i * (cell_w + gap_x)
        cy0 = body_top + r_i * (cell_h + gap_y)
        cr = QtCore.QRectF(cx0, cy0, cell_w, cell_h)
        out_rects.append(cr)

        item_u = lagged_progress(u, idx, n, lag_ratio=0.14)
        if active_idx is None:
            is_cur = False
            card_alpha = item_u
        elif idx == active_idx:
            is_cur = True
            card_alpha = item_u
        elif idx < active_idx:
            is_cur = False
            card_alpha = 0.78 * item_u
        else:
            is_cur = False
            card_alpha = 0.42 * item_u

        if card_alpha <= 0.01:
            continue

        col = item.color or acc
        p.save()
        p.setOpacity(p.opacity() * _clamp01(card_alpha))
        draw_card(
            p,
            cr,
            fill=pal.bg_top if not is_cur else pal.panel_alt,
            fill_alpha=0.95,
            border=col if is_cur else pal.border,
            border_alpha=0.95 if is_cur else 0.72,
            border_w=2.2 if is_cur else 1.4,
            radius=13.0,
            glow=col if is_cur else None,
            palette=pal,
        )

        # Left glowing STIX LaTeX symbol box
        sym_w = min(max(76.0, cell_w * 0.22), 148.0 if not compact_strip else 86.0)
        sym_rect = QtCore.QRectF(
            cr.left() + 10.0,
            cr.top() + 8.0,
            sym_w,
            max(28.0, cr.height() - 16.0),
        )
        draw_card(
            p,
            sym_rect,
            fill=pal.panel,
            fill_alpha=0.96,
            border=col,
            border_alpha=0.85,
            border_w=1.6,
            radius=10.0,
            palette=pal,
        )
        draw_latex(
            p,
            sym_rect.center().x(),
            sym_rect.center().y(),
            item.symbol_tex,
            font_size=26 if not compact_strip else 20,
            color=col,
            max_width=sym_rect.width() - 14.0,
            max_height=sym_rect.height() - 12.0,
        )

        tx = sym_rect.right() + 14.0
        tw = max(48.0, cr.right() - tx - 14.0)
        if compact_strip:
            title_h = min(24.0, cr.height() * 0.42)
            draw_text_box(
                p,
                QtCore.QRectF(tx, cr.top() + 6.0, tw, title_h),
                item.name,
                size=14,
                bold=True,
                color=col if is_cur else pal.text,
                valign="center",
                wrap=False,
                parse_math=True,
                palette=pal,
            )
            draw_text_box(
                p,
                QtCore.QRectF(
                    tx,
                    cr.top() + 6.0 + title_h,
                    tw,
                    max(20.0, cr.height() - title_h - 12.0),
                ),
                item.meaning,
                size=13,
                color=pal.subtext,
                valign="center",
                parse_math=True,
                palette=pal,
            )
        else:
            hdr_h = 28.0
            name_w = tw
            if item.domain:
                dom_rect = draw_pill(
                    p,
                    cr.right() - 14.0,
                    cr.top() + 24.0,
                    item.domain,
                    bg=col,
                    bg_alpha=0.18,
                    border=col,
                    fg=col,
                    font_size=12,
                    pad_x=10.0,
                    pad_y=3.0,
                    align_right=True,
                    max_width=min(180.0, tw * 0.42),
                    palette=pal,
                )
                name_w = max(60.0, float(dom_rect.left()) - tx - 10.0)
            draw_text_box(
                p,
                QtCore.QRectF(tx, cr.top() + 10.0, name_w, hdr_h),
                item.name,
                size=18 if cell_h >= 104.0 else 16,
                bold=True,
                color="#FFFFFF" if is_cur else pal.text,
                valign="center",
                wrap=False,
                parse_math=True,
                palette=pal,
            )
            body_text = item.meaning
            if item.example and cell_h >= 112.0:
                body_text = f"{body_text}\nExample: {item.example}"
            draw_text_box(
                p,
                QtCore.QRectF(
                    tx,
                    cr.top() + 40.0,
                    tw,
                    max(24.0, cr.bottom() - (cr.top() + 48.0)),
                ),
                body_text,
                size=16 if cell_h >= 110.0 else 14,
                color=pal.text if is_cur else pal.subtext,
                valign="center",
                parse_math=True,
                palette=pal,
            )
        p.restore()

    p.restore()
    return out_rects


def draw_equation_showcase(
    p: Any,
    rect: Any,
    tex: str,
    *,
    badge: str = "CORE EQUATION",
    subtitle: str = "",
    notation: Sequence[NotationItem] = (),
    notation_title: str = "NOTATION & SYMBOL GUIDE",
    active_notation_idx: int | None = None,
    progress: float = 1.0,
    accent: str | None = None,
    eq_color: str | None = None,
    font_size: int = 34,
    palette: Any = None,
) -> tuple[Any, list[Any]]:
    """Render a calm, uncrowded hero LaTeX equation paired with an optional notation glossary."""
    from qtpy import QtCore

    from annolid.services.explainer_video_board import draw_card, draw_pill

    pal = _resolve_palette(palette)
    acc = accent or pal.cyan
    u = smooth(progress)
    if u <= 0.01:
        return rect, []

    rx = float(rect.left())
    ry = float(rect.top())
    rw = float(rect.width())
    rh = float(rect.height())

    if notation:
        eq_h = max(210.0, min(300.0, rh * 0.37))
        eq_rect = QtCore.QRectF(rx, ry, rw, eq_h)
        not_rect = QtCore.QRectF(
            rx, eq_rect.bottom() + 20.0, rw, max(160.0, rh - eq_h - 20.0)
        )
    else:
        eq_rect = rect
        not_rect = None

    p.save()
    p.setOpacity(p.opacity() * u)
    draw_card(
        p,
        eq_rect,
        fill=pal.panel,
        fill_alpha=0.94,
        border=acc,
        border_alpha=0.86,
        border_w=2.2,
        radius=20.0,
        glow=acc,
        palette=pal,
    )
    if badge:
        draw_pill(
            p,
            eq_rect.left() + 24.0,
            eq_rect.top() + 30.0,
            _safe_uppercase_badge(badge),
            bg=acc,
            bg_alpha=0.22,
            border=acc,
            fg=acc,
            font_size=14,
            pad_x=14.0,
            pad_y=5.0,
            align_left=True,
            max_width=eq_rect.width() - 48.0,
            palette=pal,
        )
    eq_top = eq_rect.top() + (58.0 if badge else 18.0)
    eq_bot = eq_rect.bottom() - (48.0 if subtitle else 18.0)
    eq_cy = (eq_top + eq_bot) * 0.5
    draw_write_latex(
        p,
        eq_rect.center().x(),
        eq_cy,
        tex,
        progress=u,
        font_size=font_size,
        color=eq_color or pal.text,
        max_width=eq_rect.width() - 84.0,
        max_height=max(54.0, eq_bot - eq_top),
        spark_color=acc,
    )
    if subtitle:
        draw_text_box(
            p,
            QtCore.QRectF(
                eq_rect.left() + 28.0,
                eq_rect.bottom() - 44.0,
                eq_rect.width() - 56.0,
                34.0,
            ),
            subtitle,
            size=17,
            color=pal.subtext,
            align="center",
            valign="center",
            parse_math=True,
            palette=pal,
        )
    p.restore()

    not_rects: list[Any] = []
    if not_rect is not None and notation:
        not_rects = draw_notation_legend(
            p,
            not_rect,
            notation,
            title=notation_title,
            active_idx=active_notation_idx,
            progress=u,
            accent=acc,
            palette=pal,
        )
    return eq_rect, not_rects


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

    from annolid.services.explainer_video_board import qcol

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


__all__ = [
    "Camera2D",
    "CameraState",
    "DerivationStep",
    "EquationTerm",
    "HistoryMilestone",
    "NotationItem",
    "RATE_FUNCTIONS",
    "RateFn",
    "ValueKeyframe",
    "ValueTracker",
    "beat_pulse",
    "beat_window",
    "camera_focus_rect",
    "double_smooth",
    "draw_beat_stepper",
    "draw_callout_banner",
    "draw_curly_brace",
    "draw_equation_anatomy",
    "draw_equation_derivation",
    "draw_equation_showcase",
    "draw_focus_dimmer",
    "draw_notation_legend",
    "draw_surrounding_rect",
    "draw_text_box",
    "draw_write_latex",
    "get_rate_function",
    "lagged_progress",
    "lerp",
    "linear",
    "overshoot",
    "rush_from",
    "rush_into",
    "smooth",
    "smootherstep",
    "spring",
    "there_and_back",
    "there_and_back_with_pause",
    "wiggle",
]
