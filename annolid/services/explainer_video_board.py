"""Studio palettes, pure geometry/easing helpers, LaTeX, and Qt board primitives.

Extracted from :mod:`annolid.services.explainer_video_kit` so board rendering
stays modular and below the repository module LOC cap while preserving lazy
``qtpy`` / ``matplotlib`` / ``numpy`` imports for lean ``annolid[gui]`` installs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import re
from typing import Any, Callable, Mapping, Sequence

from annolid.services.explainer_latex import (
    _LATEX_CACHE as _LATEX_CACHE,
    _LATEX_CACHE_MAX_SIZE as _LATEX_CACHE_MAX_SIZE,
    _TEX_UNICODE_FALLBACK as _TEX_UNICODE_FALLBACK,
    _normalize_mathtext_for_mpl as _normalize_mathtext_for_mpl,
    _parse_composite_latex_tokens as _parse_composite_latex_tokens,
    _render_latex_qt_fallback as _render_latex_qt_fallback,
    _render_latex_with_axis as _render_latex_with_axis,
    _replace_arrow_cmd as _replace_arrow_cmd,
    _split_top_level_matrix_rows as _split_top_level_matrix_rows,
    _tex_to_unicode_fallback as _tex_to_unicode_fallback,
    check_latex_expression,
    draw_latex,
    draw_latex_matrix,
    render_latex_qimage,
)

CANVAS_W = 1920
CANVAS_H = 1080
DEFAULT_FPS = 30
DEFAULT_XFADE_S = 0.40

SUPPORTED_RIBBON_STYLES: tuple[str, ...] = (
    "auto",
    "tabs",
    "chapters",
    "acts",
    "minimal",
)


@dataclass(frozen=True)
class ExplainerPalette:
    """Semantic color & typography palette for animated lecture boards."""

    name: str
    bg_top: str
    bg_mid: str
    bg_bot: str
    panel: str
    panel_alt: str
    border: str
    text: str
    subtext: str
    muted: str
    green: str
    cyan: str
    amber: str
    red: str
    violet: str
    teal: str
    font_ui: str = "Avenir Next"
    font_mono: str = "Menlo"
    font_note: str = "Georgia"


DARK_LECTURE_PALETTE = ExplainerPalette(
    name="dark_lecture",
    bg_top="#0B1221",
    bg_mid="#111B2E",
    bg_bot="#0D1526",
    panel="#152036",
    panel_alt="#1A2742",
    border="#2B3D5E",
    text="#F8FAFC",
    subtext="#CBD5E1",
    muted="#8EA0BC",
    green="#34D399",
    cyan="#38BDF8",
    amber="#FBBF24",
    red="#F87171",
    violet="#A78BFA",
    teal="#2DD4BF",
)

ANNOLID_TEAL_BOARD_PALETTE = ExplainerPalette(
    name="annolid_teal_board",
    bg_top="#09151E",
    bg_mid="#0E212D",
    bg_bot="#0B1B24",
    panel="#122736",
    panel_alt="#183244",
    border="#244B5F",
    text="#F8FAFC",
    subtext="#CBD5E1",
    muted="#8DA9B9",
    green="#34D399",
    cyan="#2DD4BF",
    amber="#F59E0B",
    red="#F87171",
    violet="#A78BFA",
    teal="#5EEAD4",
)

THREE_BLUE_ONE_BROWN_PALETTE = ExplainerPalette(
    name="3b1b_classic",
    bg_top="#070B12",
    bg_mid="#0D121D",
    bg_bot="#080C14",
    panel="#121A2B",
    panel_alt="#18233A",
    border="#293A57",
    text="#F8FAFC",
    subtext="#CBD5E1",
    muted="#8A9BB5",
    green="#83C167",
    cyan="#58C4DD",
    amber="#F7D060",
    red="#FC6255",
    violet="#9A72AC",
    teal="#5CD0B3",
)

CHALKBOARD_WARM_PALETTE = ExplainerPalette(
    name="chalkboard_warm",
    bg_top="#0E1714",
    bg_mid="#13211C",
    bg_bot="#0C1411",
    panel="#182A24",
    panel_alt="#1F362E",
    border="#2E4F43",
    text="#F7F5EE",
    subtext="#D6D3C7",
    muted="#94A89F",
    green="#7ED987",
    cyan="#6AD4E5",
    amber="#F6C95E",
    red="#F47A70",
    violet="#C39BF5",
    teal="#5EEAD4",
)

PALETTES: dict[str, ExplainerPalette] = {
    DARK_LECTURE_PALETTE.name: DARK_LECTURE_PALETTE,
    ANNOLID_TEAL_BOARD_PALETTE.name: ANNOLID_TEAL_BOARD_PALETTE,
    THREE_BLUE_ONE_BROWN_PALETTE.name: THREE_BLUE_ONE_BROWN_PALETTE,
    CHALKBOARD_WARM_PALETTE.name: CHALKBOARD_WARM_PALETTE,
}


def get_explainer_palette(name: str = "dark_lecture") -> ExplainerPalette:
    """Resolve a named explainer board palette."""
    key = str(name or "dark_lecture").strip().lower()
    return PALETTES.get(key, DARK_LECTURE_PALETTE)


# ---------------------------------------------------------------------------
# Easing, beat progress, and pure geometry helpers (zero Qt deps)
# ---------------------------------------------------------------------------
def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))


def ease_out(t: float) -> float:
    u = 1.0 - clamp01(t)
    return 1.0 - u * u * u


def ease_in_out(t: float) -> float:
    u = clamp01(t)
    return u * u * (3.0 - 2.0 * u)


def beat_prog(
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    key: str,
    ramp_s: float = 0.55,
) -> float:
    """Return eased 0->1 animation progress starting at beat ``key``'s start."""
    b = beats[key]
    return ease_out((float(t_local) - float(b["local_start_s"])) / max(ramp_s, 0.05))


def beat_span(
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    key: str,
    frac_start: float = 0.0,
    frac_end: float = 1.0,
) -> float:
    """Return eased 0->1 progress across a fractional window of beat ``key``."""
    b = beats[key]
    t0 = float(b["local_start_s"]) + float(b["duration_s"]) * float(frac_start)
    t1 = float(b["local_start_s"]) + float(b["duration_s"]) * float(frac_end)
    return ease_in_out((float(t_local) - t0) / max(t1 - t0, 0.05))


def compute_box_iou_xywh(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> tuple[float, tuple[float, float, float, float]]:
    """Compute exact Intersection-over-Union and intersection ``(x, y, w, h)``."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ix0 = max(ax, bx)
    iy0 = max(ay, by)
    ix1 = min(ax + aw, bx + bw)
    iy1 = min(ay + ah, by + bh)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter_area = iw * ih
    union_area = max(0.0, aw) * max(0.0, ah) + max(0.0, bw) * max(0.0, bh) - inter_area
    iou = inter_area / union_area if union_area > 1e-6 else 0.0
    return iou, (ix0, iy0, iw, ih)


# ---------------------------------------------------------------------------
# Offscreen Qt/QPainter studio board primitives (lazy qtpy / matplotlib imports)
# ---------------------------------------------------------------------------
_BG_CACHE: dict[tuple[int, int, str], Any] = {}


def ensure_offscreen_qt_app():
    """Create or return an offscreen ``QApplication`` safe for headless renders."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")
    from annolid.infrastructure.runtime import configure_qt_runtime

    configure_qt_runtime()
    from qtpy import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(["annolid-explainer"])
    return app


def qcol(hex_str: str, alpha: float = 1.0):
    from qtpy import QtGui

    c = QtGui.QColor(hex_str)
    c.setAlphaF(clamp01(alpha))
    return c


def make_font(
    family: str,
    size: int,
    *,
    bold: bool = False,
    italic: bool = False,
):
    from qtpy import QtGui

    f = QtGui.QFont(family)
    f.setPixelSize(int(size))
    f.setBold(bool(bold))
    f.setItalic(bool(italic))
    return f


def compute_iou(r1, r2):
    """Compute IoU and intersected ``QRectF`` for two ``QRectF`` bounding boxes."""
    inter = r1.intersected(r2)
    ia = max(0.0, float(inter.width())) * max(0.0, float(inter.height()))
    a1 = max(0.0, float(r1.width())) * max(0.0, float(r1.height()))
    a2 = max(0.0, float(r2.width())) * max(0.0, float(r2.height()))
    ua = a1 + a2 - ia
    return (ia / ua if ua > 1e-6 else 0.0), inter


def draw_board_background(
    p,
    *,
    width: int = CANVAS_W,
    height: int = CANVAS_H,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    """Blit a cached 1080p dark lecture board with subtle studio glow and dot grid."""
    from qtpy import QtCore, QtGui

    key = (int(width), int(height), palette.name)
    cached = _BG_CACHE.get(key)
    if cached is None:
        bg = QtGui.QImage(width, height, QtGui.QImage.Format_RGB888)
        bp = QtGui.QPainter(bg)
        bp.setRenderHint(QtGui.QPainter.Antialiasing)
        grad = QtGui.QLinearGradient(0, 0, width * 0.35, height)
        grad.setColorAt(0.0, QtGui.QColor(palette.bg_top))
        grad.setColorAt(0.55, QtGui.QColor(palette.bg_mid))
        grad.setColorAt(1.0, QtGui.QColor(palette.bg_bot))
        bp.fillRect(0, 0, width, height, grad)

        rad = QtGui.QRadialGradient(width * 0.5, height * 0.25, width * 0.65)
        rad.setColorAt(0.0, qcol(palette.cyan, 0.07))
        rad.setColorAt(0.6, qcol(palette.violet, 0.03))
        rad.setColorAt(1.0, QtGui.QColor(0, 0, 0, 0))
        bp.fillRect(0, 0, width, height, rad)

        bp.setPen(QtCore.Qt.NoPen)
        bp.setBrush(QtGui.QColor(148, 163, 184, 18))
        for gx in range(40, width, 48):
            for gy in range(96, height - 30, 48):
                bp.drawEllipse(QtCore.QPointF(gx, gy), 1.2, 1.2)
        bp.end()
        _BG_CACHE[key] = bg
        cached = bg
    p.drawImage(0, 0, cached)


def draw_ambient_stage_life(
    p,
    t_global: float,
    *,
    active_beat_progress: float | None = None,
    show_beat_rail: bool = False,
    accent: str | None = None,
    width: int = CANVAS_W,
    height: int = CANVAS_H,
    intensity: float = 1.0,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    """Paint ultra-subtle drifting studio light and an optional bottom beat rail.

    Designed to keep calm math/story slides gently alive at 30 FPS (avoiding
    static dead-frame feel and false-positive freeze-frame penalties) with
    negligible render cost (<0.3 ms/frame) and zero layout interference.
    The bottom beat-progress rail is disabled by default (opt-in via
    ``show_beat_rail=True``).
    """
    from qtpy import QtCore, QtGui

    strength = clamp01(float(intensity))
    if strength <= 0.0:
        return
    t = float(t_global)
    acc = accent or palette.cyan

    p.save()
    # Gentle counter-drifting studio aura blooms across dark obsidian background
    cx1 = width * (0.50 + 0.18 * math.sin(0.23 * t))
    cy1 = height * (0.30 + 0.10 * math.cos(0.17 * t))
    rad1 = QtGui.QRadialGradient(cx1, cy1, width * 0.42)
    rad1.setColorAt(0.0, qcol(acc, 0.045 * strength))
    rad1.setColorAt(0.55, qcol(palette.teal, 0.018 * strength))
    rad1.setColorAt(1.0, QtGui.QColor(0, 0, 0, 0))
    p.fillRect(0, 74, width, max(0, height - 74), rad1)

    cx2 = width * (0.52 - 0.22 * math.cos(0.19 * t + 0.7))
    cy2 = height * (0.74 + 0.08 * math.sin(0.15 * t))
    rad2 = QtGui.QRadialGradient(cx2, cy2, width * 0.36)
    rad2.setColorAt(0.0, qcol(palette.violet, 0.030 * strength))
    rad2.setColorAt(0.60, qcol(palette.amber, 0.012 * strength))
    rad2.setColorAt(1.0, QtGui.QColor(0, 0, 0, 0))
    p.fillRect(0, 74, width, max(0, height - 74), rad2)

    # Subtle drifting ambient dust/starlight motes along outer margins
    p.setPen(QtCore.Qt.NoPen)
    for idx in range(6):
        phase = idx * 1.13 + t * (0.09 + 0.02 * (idx % 3))
        mx = 64.0 + ((idx * 317.0 + t * (7.0 + idx * 1.7)) % max(1.0, width - 128.0))
        my = 104.0 + (height - 140.0) * (0.12 + 0.76 * (0.5 + 0.5 * math.sin(phase)))
        alpha = (0.07 + 0.05 * math.sin(t * 0.9 + idx * 1.7)) * strength
        p.setBrush(qcol(acc if idx % 2 == 0 else palette.amber, alpha))
        r = 1.6 + 0.5 * math.sin(t * 0.7 + idx)
        p.drawEllipse(QtCore.QPointF(mx, my), r, r)

    # Optional hairline spoken-beat cadence bar along very bottom edge (off by default)
    if show_beat_rail and active_beat_progress is not None:
        bp = clamp01(float(active_beat_progress))
        rail_x0 = 48.0
        rail_w = float(width) - 96.0
        rail_y = float(height) - 4.0
        p.setBrush(QtGui.QColor(148, 163, 184, 24))
        p.drawRoundedRect(QtCore.QRectF(rail_x0, rail_y, rail_w, 2.5), 1.2, 1.2)
        fill_w = rail_w * bp
        if fill_w > 1.0:
            grad = QtGui.QLinearGradient(rail_x0, rail_y, rail_x0 + rail_w, rail_y)
            grad.setColorAt(0.0, qcol(palette.cyan, 0.50 * strength))
            grad.setColorAt(0.65, qcol(palette.teal, 0.62 * strength))
            grad.setColorAt(1.0, qcol(palette.amber, 0.78 * strength))
            p.setBrush(grad)
            p.drawRoundedRect(QtCore.QRectF(rail_x0, rail_y, fill_w, 2.5), 1.2, 1.2)
            p.setBrush(qcol(palette.amber, 0.85 * strength))
            p.drawEllipse(QtCore.QPointF(rail_x0 + fill_w, rail_y + 1.25), 3.2, 3.2)
    p.restore()


def _format_ribbon_clock(seconds: float) -> str:
    sec = max(0, int(round(float(seconds))))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _resolve_ribbon_style(
    ribbon_style: str,
    scenes_meta: Sequence[Mapping[str, Any]],
) -> str:
    req = str(ribbon_style or "auto").strip().lower()
    has_acts = any(str(sm.get("act") or "").strip() for sm in scenes_meta)
    n = len(scenes_meta)
    if req not in SUPPORTED_RIBBON_STYLES or req == "auto":
        if has_acts:
            return "acts"
        return "tabs" if n <= 10 else "chapters"
    if req == "acts" and not has_acts:
        return "chapters" if n > 10 else "tabs"
    return req


def _compute_scene_weights(scenes_meta: Sequence[Mapping[str, Any]]) -> list[float]:
    raw_weights: list[float] = []
    for sm in scenes_meta:
        dur = float(sm.get("duration_s") or 0.0)
        raw_weights.append(dur if dur > 0.0 else 1.0)
    total = sum(raw_weights) or float(max(1, len(raw_weights)))
    return [w / total for w in raw_weights]


def _draw_segmented_chapter_rail(
    p,
    scenes_meta: Sequence[Mapping[str, Any]],
    active_idx: int,
    global_progress: float,
    *,
    y: float,
    height: float,
    width: int,
    palette: ExplainerPalette,
) -> None:
    from qtpy import QtCore, QtGui

    p.fillRect(
        QtCore.QRectF(0.0, y, float(width), height), QtGui.QColor(30, 41, 59, 145)
    )
    weights = _compute_scene_weights(scenes_meta)

    # Subtle highlight on the active chapter's span
    if 0 <= active_idx < len(weights):
        seg_x0 = sum(weights[:active_idx]) * width
        seg_w = weights[active_idx] * width
        p.fillRect(
            QtCore.QRectF(seg_x0, y, seg_w, height),
            qcol(palette.cyan, 0.28),
        )

    prog_w = float(width) * clamp01(global_progress)
    if prog_w > 0.5:
        pg = QtGui.QLinearGradient(0.0, y, float(width), y)
        pg.setColorAt(0.0, QtGui.QColor(palette.cyan))
        pg.setColorAt(0.55, QtGui.QColor(palette.teal))
        pg.setColorAt(1.0, QtGui.QColor(palette.amber))
        p.fillRect(QtCore.QRectF(0.0, y, prog_w, height), pg)

    # Crisp YouTube-style chapter boundary divider ticks
    if len(weights) > 1:
        acc_w = 0.0
        tick_col = QtGui.QColor(palette.bg_top)
        for w in weights[:-1]:
            acc_w += w
            tx = acc_w * width
            p.fillRect(QtCore.QRectF(tx - 1.0, y, 2.0, height), tick_col)


_ACT_PREFIX_RE = re.compile(
    r"^\s*act\s+(?:[ivxlcdm]+|\d+)\s*(?:[·•:\-–—|]\s*|$)",
    re.IGNORECASE,
)


def clean_section_label(label: str) -> str:
    """Strip leading 'Act I · ' / 'Act 2:' prefixes so section labels stay natural."""
    text = str(label or "").strip()
    if not text:
        return ""
    cleaned = _ACT_PREFIX_RE.sub("", text).strip()
    return cleaned


def _group_acts(
    scenes_meta: Sequence[Mapping[str, Any]],
) -> list[tuple[str, list[int]]]:
    raw_groups: list[tuple[str, list[int]]] = []
    for idx, sm in enumerate(scenes_meta):
        raw_name = str(sm.get("act") or "").strip()
        if raw_groups and raw_groups[-1][0] == raw_name:
            raw_groups[-1][1].append(idx)
        else:
            raw_groups.append((raw_name, [idx]))
    groups: list[tuple[str, list[int]]] = []
    for g_idx, (raw_name, idxs) in enumerate(raw_groups):
        if not raw_name:
            label = "Overview"
        else:
            label = clean_section_label(raw_name) or f"Part {g_idx + 1}"
        if groups and groups[-1][0] == label:
            groups[-1][1].extend(idxs)
        else:
            groups.append((label, list(idxs)))
    return groups


def _draw_ribbon_acts_mode(
    p,
    scenes_meta: Sequence[Mapping[str, Any]],
    active_idx: int,
    *,
    tab_x0: float,
    width: int,
    elapsed_s: float | None,
    total_s: float | None,
    palette: ExplainerPalette,
) -> None:
    from qtpy import QtCore, QtGui

    n = max(1, len(scenes_meta))
    right_x = float(width) - 48.0

    # Right-side chapter counter (+ optional clock) pill
    clk = (
        f" · {_format_ribbon_clock(elapsed_s)}"
        if elapsed_s is not None and (total_s is None or total_s > 0.0)
        else ""
    )
    ctr_label = f"Ch {min(n, max(1, active_idx + 1))}/{n}{clk}"
    ctr_font = make_font(palette.font_ui, 13, bold=True)
    ctr_fm = QtGui.QFontMetricsF(ctr_font)
    ctr_w = max(92.0, ctr_fm.horizontalAdvance(ctr_label) + 26.0)
    ctr_rect = QtCore.QRectF(right_x - ctr_w, 17, ctr_w, 36)
    p.setBrush(qcol(palette.amber, 0.16))
    p.setPen(QtGui.QPen(qcol(palette.amber, 0.72), 1.3))
    p.drawRoundedRect(ctr_rect, 18, 18)
    p.setFont(ctr_font)
    p.setPen(QtGui.QColor(palette.amber))
    p.drawText(ctr_rect, QtCore.Qt.AlignCenter, ctr_label)
    right_x = float(ctr_rect.left()) - 12.0

    # Active chapter pill immediately left of counter so viewers see the exact slide topic
    active_sm = scenes_meta[max(0, min(n - 1, active_idx))]
    chap_label = str(
        active_sm.get("short_tab")
        or active_sm.get("chapter_title")
        or active_sm.get("id")
        or ""
    ).strip()
    groups = _group_acts(scenes_meta)
    avail_total = right_x - tab_x0
    chap_w = min(290.0, max(150.0, avail_total * 0.24)) if chap_label else 0.0
    if chap_w > 0.0 and avail_total - chap_w >= 340.0:
        chap_rect = QtCore.QRectF(right_x - chap_w, 17, chap_w, 36)
        p.setBrush(QtGui.QColor(30, 41, 59, 135))
        p.setPen(QtGui.QPen(qcol(palette.teal, 0.55), 1.2))
        p.drawRoundedRect(chap_rect, 18, 18)
        cfont = make_font(palette.font_ui, 13, bold=True)
        p.setFont(cfont)
        p.setPen(QtGui.QColor(palette.text))
        cfm = QtGui.QFontMetricsF(cfont)
        p.drawText(
            chap_rect,
            QtCore.Qt.AlignCenter,
            cfm.elidedText(chap_label, QtCore.Qt.ElideRight, chap_w - 20.0),
        )
        right_x = float(chap_rect.left()) - 14.0

    # Window acts smoothly only if >8 distinct acts exist
    active_act_pos = 0
    for g_pos, (_name, idxs) in enumerate(groups):
        if active_idx in idxs:
            active_act_pos = g_pos
            break
    max_acts = 8
    if len(groups) > max_acts:
        half = max_acts // 2
        w0 = max(0, min(len(groups) - max_acts, active_act_pos - half))
        vis_groups = list(enumerate(groups))[w0 : w0 + max_acts]
    else:
        vis_groups = list(enumerate(groups))

    avail_w = max(120.0, right_x - tab_x0)
    gap = 10.0 if len(vis_groups) <= 5 else 8.0
    pill_w = (avail_w - gap * (len(vis_groups) - 1)) / max(1, len(vis_groups))
    pfs = 14 if len(vis_groups) <= 5 else 12

    for pos, (g_idx, (act_name, idxs)) in enumerate(vis_groups):
        ax = tab_x0 + pos * (pill_w + gap)
        rect = QtCore.QRectF(ax, 17, pill_w, 36)
        is_active = g_idx == active_act_pos
        is_done = g_idx < active_act_pos
        if is_active:
            p.setBrush(qcol(palette.cyan, 0.14))
            p.setPen(QtCore.Qt.NoPen)
            p.drawRoundedRect(rect, 18, 18)
            # Subtle inner fill showing position inside this Act
            sub_pos = idxs.index(active_idx) if active_idx in idxs else 0
            sub_frac = float(sub_pos + 1) / float(max(1, len(idxs)))
            clip = QtGui.QPainterPath()
            clip.addRoundedRect(rect, 18, 18)
            p.save()
            p.setClipPath(clip)
            p.fillRect(
                QtCore.QRectF(rect.left(), rect.top(), rect.width() * sub_frac, 36.0),
                qcol(palette.cyan, 0.22),
            )
            p.restore()
            p.setBrush(QtCore.Qt.NoBrush)
            p.setPen(QtGui.QPen(qcol(palette.cyan, 0.92), 1.6))
            p.drawRoundedRect(rect, 18, 18)
            txt_col = QtGui.QColor(palette.text)
        elif is_done:
            p.setBrush(qcol(palette.green, 0.12))
            p.setPen(QtGui.QPen(qcol(palette.green, 0.45), 1.1))
            p.drawRoundedRect(rect, 18, 18)
            txt_col = qcol(palette.green, 0.92)
        else:
            p.setBrush(QtGui.QColor(30, 41, 59, 95))
            p.setPen(QtGui.QPen(QtGui.QColor(100, 116, 139, 55), 1.0))
            p.drawRoundedRect(rect, 18, 18)
            txt_col = qcol(palette.muted, 0.85)
        font = make_font(palette.font_ui, pfs, bold=is_active)
        p.setFont(font)
        p.setPen(txt_col)
        raw_lbl = f"✓ {act_name}" if is_done else act_name
        fm = QtGui.QFontMetricsF(font)
        p.drawText(
            rect,
            QtCore.Qt.AlignCenter,
            fm.elidedText(raw_lbl, QtCore.Qt.ElideRight, max(28.0, pill_w - 18.0)),
        )


def _draw_ribbon_chapters_mode(
    p,
    scenes_meta: Sequence[Mapping[str, Any]],
    active_idx: int,
    *,
    tab_x0: float,
    width: int,
    elapsed_s: float | None,
    total_s: float | None,
    palette: ExplainerPalette,
) -> None:
    from qtpy import QtCore, QtGui

    n = max(1, len(scenes_meta))
    idx = max(0, min(n - 1, int(active_idx)))
    sm = scenes_meta[idx]
    right_x = float(width) - 48.0

    # Optional clock pill on far right
    if elapsed_s is not None and total_s is not None and total_s > 0.0:
        clk_lbl = f"{_format_ribbon_clock(elapsed_s)} / {_format_ribbon_clock(total_s)}"
        cfont = make_font(palette.font_mono, 13, bold=True)
        cfm = QtGui.QFontMetricsF(cfont)
        cw = max(108.0, cfm.horizontalAdvance(clk_lbl) + 22.0)
        crect = QtCore.QRectF(right_x - cw, 18, cw, 34)
        p.setBrush(QtGui.QColor(30, 41, 59, 135))
        p.setPen(QtGui.QPen(qcol(palette.border, 0.90), 1.1))
        p.drawRoundedRect(crect, 17, 17)
        p.setFont(cfont)
        p.setPen(QtGui.QColor(palette.subtext))
        p.drawText(crect, QtCore.Qt.AlignCenter, clk_lbl)
        right_x = float(crect.left()) - 12.0

    # Next chapter teaser pill on the right (keeps forward curiosity alive!)
    if idx + 1 < n:
        next_sm = scenes_meta[idx + 1]
        next_lbl = f"Next: {str(next_sm.get('short_tab') or next_sm.get('chapter_title') or next_sm.get('id') or '')}"
        nfont = make_font(palette.font_ui, 13)
        nfm = QtGui.QFontMetricsF(nfont)
        nw = min(290.0, max(120.0, nfm.horizontalAdvance(next_lbl) + 28.0))
        if right_x - nw - tab_x0 >= 380.0:
            nrect = QtCore.QRectF(right_x - nw, 18, nw, 34)
            p.setBrush(QtGui.QColor(30, 41, 59, 95))
            p.setPen(QtGui.QPen(QtGui.QColor(100, 116, 139, 65), 1.0))
            p.drawRoundedRect(nrect, 17, 17)
            p.setFont(nfont)
            p.setPen(qcol(palette.muted, 0.92))
            p.drawText(
                nrect,
                QtCore.Qt.AlignCenter,
                nfm.elidedText(next_lbl, QtCore.Qt.ElideRight, nw - 20.0),
            )
            right_x = float(nrect.left()) - 14.0

    # Active chapter badge + generous readable title (zero 11px cramped truncation!)
    badge_lbl = f"CHAPTER {idx + 1} / {n}"
    bfont = make_font(palette.font_ui, 13, bold=True)
    bfm = QtGui.QFontMetricsF(bfont)
    bw = max(124.0, bfm.horizontalAdvance(badge_lbl) + 26.0)
    brect = QtCore.QRectF(tab_x0, 18, bw, 34)
    p.setBrush(qcol(palette.cyan, 0.20))
    p.setPen(QtGui.QPen(qcol(palette.cyan, 0.88), 1.4))
    p.drawRoundedRect(brect, 17, 17)
    p.setFont(bfont)
    p.setPen(QtGui.QColor(palette.cyan))
    p.drawText(brect, QtCore.Qt.AlignCenter, badge_lbl)

    title_x = float(brect.right()) + 16.0
    title_w = max(120.0, right_x - title_x)
    title_txt = str(
        sm.get("chapter_title") or sm.get("short_tab") or sm.get("id") or ""
    ).strip()
    tfont = make_font(palette.font_ui, 17, bold=True)
    tfm = QtGui.QFontMetricsF(tfont)
    p.setFont(tfont)
    p.setPen(QtGui.QColor(palette.text))
    p.drawText(
        QtCore.QRectF(title_x, 16, title_w, 38),
        QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
        tfm.elidedText(title_txt, QtCore.Qt.ElideRight, title_w),
    )


def draw_top_ribbon(
    p,
    scenes_meta: Sequence[Mapping[str, Any]],
    active_idx: int,
    global_progress: float,
    *,
    brand_label: str = "EXPLAINER · STEP BY STEP",
    ribbon_style: str = "auto",
    elapsed_s: float | None = None,
    total_s: float | None = None,
    width: int = CANVAS_W,
    height: int = CANVAS_H,
    rail_position: str = "bottom",
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    """Draw persistent navigation ribbon supporting short decks AND long multi-section videos.

    ``ribbon_style`` controls the layout:
    - ``"auto"`` (default): uses ``"acts"`` when scenes specify section labels,
      ``"tabs"`` for short decks (<= 10 scenes), and ``"chapters"`` (YouTube-style
      active-chapter breadcrumb + segmented proportional timeline bar) for longer
      11–40+ scene documentaries with zero cramped tab truncation.
    - ``"tabs"``: classic pill stepper tabs (sliding window if > 12 scenes).
    - ``"chapters"``: uncrowded active chapter header + next teaser + segmented bar.
    - ``"acts"``: grouped section pills (with any 'Act I' prefixes stripped) +
      active chapter pill + segmented bar.
    - ``"minimal"``: sleek translucent documentary strip maximizing canvas space.

    ``rail_position`` controls where the proportional chapter segment line is drawn:
    ``"bottom"`` (default, clean YouTube-style bottom edge rail), ``"top"``, or ``"none"``.
    """
    from qtpy import QtCore, QtGui

    style = _resolve_ribbon_style(ribbon_style, scenes_meta)

    p.save()
    bg_alpha = 152 if style == "minimal" else 224
    p.fillRect(0, 0, width, 74, QtGui.QColor(11, 18, 33, bg_alpha))
    p.setPen(QtGui.QPen(QtGui.QColor(148, 163, 184, 34), 1))
    p.drawLine(0, 74, width, 74)

    rail_pos = str(rail_position or "bottom").strip().lower()
    if rail_pos != "none":
        rail_h = 6.0 if style in ("chapters", "acts") else 4.0
        rail_y = (
            float(height) - rail_h if rail_pos == "bottom" else 74.0 - min(rail_h, 5.0)
        )
        _draw_segmented_chapter_rail(
            p,
            scenes_meta,
            active_idx,
            global_progress,
            y=rail_y,
            height=rail_h,
            width=width,
            palette=palette,
        )

    brand_rect = QtCore.QRectF(48, 17, 250, 38)
    p.setPen(QtGui.QPen(qcol(palette.cyan, 0.55), 1.4))
    p.setBrush(qcol(palette.cyan, 0.12))
    p.drawRoundedRect(brand_rect, 19, 19)
    p.setFont(make_font(palette.font_ui, 15, bold=True))
    p.setPen(QtGui.QColor(palette.text))
    p.drawText(brand_rect, QtCore.Qt.AlignCenter, brand_label)

    n = max(1, len(scenes_meta))
    idx_clamped = max(0, min(n - 1, int(active_idx)))
    tab_x0 = 322.0

    if style == "minimal":
        sm = scenes_meta[idx_clamped]
        sec_clean = clean_section_label(str(sm.get("act") or ""))
        act_prefix = f"{sec_clean} · " if sec_clean else ""
        ch_title = str(
            sm.get("chapter_title") or sm.get("short_tab") or sm.get("id") or ""
        )
        clk = f" · {_format_ribbon_clock(elapsed_s)}" if elapsed_s is not None else ""
        summary = f"{act_prefix}{ch_title}  ·  {idx_clamped + 1} / {n}{clk}"
        mfont = make_font(palette.font_ui, 14, bold=True)
        mfm = QtGui.QFontMetricsF(mfont)
        p.setFont(mfont)
        p.setPen(qcol(palette.subtext, 0.92))
        avail = max(160.0, float(width) - 48.0 - tab_x0)
        p.drawText(
            QtCore.QRectF(tab_x0, 17, avail, 38),
            QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
            mfm.elidedText(summary, QtCore.Qt.ElideRight, avail),
        )
        p.restore()
        return

    if style == "acts":
        _draw_ribbon_acts_mode(
            p,
            scenes_meta,
            idx_clamped,
            tab_x0=tab_x0,
            width=width,
            elapsed_s=elapsed_s,
            total_s=total_s,
            palette=palette,
        )
        p.restore()
        return

    if style == "chapters":
        _draw_ribbon_chapters_mode(
            p,
            scenes_meta,
            idx_clamped,
            tab_x0=tab_x0,
            width=width,
            elapsed_s=elapsed_s,
            total_s=total_s,
            palette=palette,
        )
        p.restore()
        return

    # Classic "tabs" mode (uncrowded <=10 scenes, or windowed when forced >12)
    right_margin = 48.0
    if n > 10:
        ctr_w = 88.0
        ctr_rect = QtCore.QRectF(width - right_margin - ctr_w, 18, ctr_w, 36)
        p.setBrush(qcol(palette.amber, 0.16))
        p.setPen(QtGui.QPen(qcol(palette.amber, 0.72), 1.3))
        p.drawRoundedRect(ctr_rect, 18, 18)
        p.setFont(make_font(palette.font_ui, 13, bold=True))
        p.setPen(QtGui.QColor(palette.amber))
        p.drawText(ctr_rect, QtCore.Qt.AlignCenter, f"{idx_clamped + 1} / {n}")
        right_margin += ctr_w + 10.0

    max_visible_tabs = 12
    if n > max_visible_tabs:
        half = max_visible_tabs // 2
        win_start = max(0, min(n - max_visible_tabs, idx_clamped - half))
        visible_indices = list(range(win_start, win_start + max_visible_tabs))
    else:
        visible_indices = list(range(n))

    vis_n = max(1, len(visible_indices))
    avail_w = width - tab_x0 - right_margin
    gap = 10.0 if vis_n <= 8 else (7.0 if vis_n <= 10 else 6.0)
    tab_w = (avail_w - gap * (vis_n - 1)) / vis_n
    tab_fs = 14 if vis_n <= 8 else (12 if vis_n <= 10 else 11)

    for pos, idx in enumerate(visible_indices):
        sm = scenes_meta[idx]
        tx = tab_x0 + pos * (tab_w + gap)
        rect = QtCore.QRectF(tx, 18, tab_w, 36)
        is_active = idx == idx_clamped
        is_done = idx < idx_clamped
        if is_active:
            p.setBrush(qcol(palette.cyan, 0.22))
            p.setPen(QtGui.QPen(qcol(palette.cyan, 0.90), 1.6))
            txt_col = QtGui.QColor(palette.text)
        elif is_done:
            p.setBrush(qcol(palette.green, 0.12))
            p.setPen(QtGui.QPen(qcol(palette.green, 0.45), 1.1))
            txt_col = qcol(palette.green, 0.92)
        else:
            p.setBrush(QtGui.QColor(30, 41, 59, 95))
            p.setPen(QtGui.QPen(QtGui.QColor(100, 116, 139, 55), 1.0))
            txt_col = qcol(palette.muted, 0.85)
        p.drawRoundedRect(rect, 18, 18)
        font = make_font(palette.font_ui, tab_fs, bold=is_active)
        p.setFont(font)
        p.setPen(txt_col)
        short_lbl = str(sm.get("short_tab") or sm.get("id") or f"{idx + 1}")
        raw_label = f"✓ {short_lbl}" if is_done else short_lbl
        fm = QtGui.QFontMetricsF(font)
        label = fm.elidedText(raw_label, QtCore.Qt.ElideRight, max(24.0, tab_w - 14.0))
        p.drawText(rect, QtCore.Qt.AlignCenter, label)
    p.restore()


def draw_scene_header(
    p,
    eyebrow: str,
    title: str,
    accent: str | None = None,
    *,
    alpha: float = 1.0,
    max_width: float = 1768.0,
    title_size: int = 38,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    from qtpy import QtCore, QtGui

    acc = accent or palette.cyan
    mw = max(320.0, float(max_width))
    p.save()
    p.setOpacity(p.opacity() * clamp01(alpha))
    p.setFont(make_font(palette.font_ui, 16, bold=True))
    p.setPen(QtGui.QColor(acc))
    p.drawText(
        QtCore.QRectF(76, 94, mw, 26),
        QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
        eyebrow.upper(),
    )
    # Auto-fit title font cleanly if constrained by a top-right story cameo!
    tsize = int(title_size)
    tfont = make_font(palette.font_ui, tsize, bold=True)
    fm = QtGui.QFontMetricsF(tfont)
    while tsize > 24 and fm.horizontalAdvance(title) > mw:
        tsize -= 2
        tfont = make_font(palette.font_ui, tsize, bold=True)
        fm = QtGui.QFontMetricsF(tfont)
    p.setFont(tfont)
    p.setPen(QtGui.QColor(palette.text))
    p.drawText(
        QtCore.QRectF(76, 122, mw, 54),
        QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
        title,
    )
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(qcol(acc, 0.85))
    p.drawRoundedRect(QtCore.QRectF(76, 182, 88, 4), 2, 2)
    p.restore()


def draw_card(
    p,
    rect,
    *,
    fill: str | None = None,
    fill_alpha: float = 0.92,
    border: str | None = None,
    border_alpha: float = 0.85,
    border_w: float = 1.6,
    radius: float = 18.0,
    glow: str | None = None,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    from qtpy import QtCore, QtGui

    p.save()
    if glow:
        for i, a in [(8, 0.08), (4, 0.14)]:
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(qcol(glow, a))
            p.drawRoundedRect(
                rect.adjusted(-i, -i, i, i), radius + i * 0.5, radius + i * 0.5
            )
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(QtGui.QColor(2, 6, 16, 110))
    p.drawRoundedRect(rect.translated(0, 6), radius, radius)

    p.setBrush(qcol(fill or palette.panel, fill_alpha))
    p.setPen(QtGui.QPen(qcol(border or palette.border, border_alpha), border_w))
    p.drawRoundedRect(rect, radius, radius)
    p.restore()


def draw_pill(
    p,
    cx: float,
    cy: float,
    text: str,
    *,
    bg: str | None = None,
    bg_alpha: float = 0.22,
    border: str | None = None,
    fg: str | None = None,
    font_size: int = 18,
    pad_x: float = 18.0,
    pad_y: float = 8.0,
    bold: bool = True,
    align_left: bool = False,
    align_right: bool = False,
    max_width: float | None = None,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
):
    from qtpy import QtCore, QtGui

    p.save()
    fs = int(font_size)
    px_pad = float(pad_x)
    label = str(text)
    font = make_font(palette.font_ui, fs, bold=bold)
    fm = QtGui.QFontMetricsF(font)
    tw = fm.horizontalAdvance(label)
    if max_width is not None and float(max_width) > 24.0:
        limit = float(max_width)
        while fs > max(9, int(font_size) - 4) and (tw + px_pad * 2.0) > limit:
            fs -= 1
            font = make_font(palette.font_ui, fs, bold=bold)
            fm = QtGui.QFontMetricsF(font)
            tw = fm.horizontalAdvance(label)
        if (tw + px_pad * 2.0) > limit:
            px_pad = min(px_pad, max(8.0, limit * 0.08))
            label = fm.elidedText(
                label, QtCore.Qt.ElideRight, max(12.0, limit - px_pad * 2.0)
            )
            tw = fm.horizontalAdvance(label)
    p.setFont(font)
    th = fm.height()
    w = tw + px_pad * 2.0
    if max_width is not None and float(max_width) > 24.0:
        w = min(w, float(max_width))
    h = th + pad_y * 2.0
    if align_left:
        x = cx
    elif align_right:
        x = cx - w
    else:
        x = cx - w * 0.5
    y = cy - h * 0.5
    rect = QtCore.QRectF(x, y, w, h)
    p.setBrush(qcol(bg or palette.cyan, bg_alpha))
    p.setPen(QtGui.QPen(qcol(border or palette.cyan, 0.90), 1.6))
    p.drawRoundedRect(rect, h * 0.5, h * 0.5)
    p.setPen(QtGui.QColor(fg or palette.text))
    p.drawText(rect, QtCore.Qt.AlignCenter, label)
    p.restore()
    return rect


def draw_fraction(
    p,
    cx: float,
    cy: float,
    num: str,
    den: str,
    *,
    font_size: int = 24,
    num_color: str | None = None,
    den_color: str | None = None,
    bar_color: str | None = None,
    family: str | None = None,
    bold: bool = True,
    min_bar_w: float = 90.0,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> float:
    from qtpy import QtCore, QtGui

    p.save()
    f = make_font(family or palette.font_ui, font_size, bold=bold)
    p.setFont(f)
    fm = QtGui.QFontMetricsF(f)
    nw = fm.horizontalAdvance(num)
    dw = fm.horizontalAdvance(den)
    bar_w = max(min_bar_w, max(nw, dw) + 24.0)
    h = fm.height()

    p.setPen(QtGui.QColor(num_color or palette.text))
    p.drawText(
        QtCore.QRectF(cx - bar_w * 0.5, cy - h - 7, bar_w, h),
        QtCore.Qt.AlignCenter,
        num,
    )
    p.setPen(
        QtGui.QPen(
            QtGui.QColor(bar_color or palette.subtext),
            2.4,
            QtCore.Qt.SolidLine,
            QtCore.Qt.RoundCap,
        )
    )
    p.drawLine(
        QtCore.QPointF(cx - bar_w * 0.5, cy),
        QtCore.QPointF(cx + bar_w * 0.5, cy),
    )
    p.setPen(QtGui.QColor(den_color or palette.subtext))
    p.drawText(
        QtCore.QRectF(cx - bar_w * 0.5, cy + 7, bar_w, h),
        QtCore.Qt.AlignCenter,
        den,
    )
    p.restore()
    return bar_w


def draw_hand_underline(
    p,
    x0: float,
    x1: float,
    y: float,
    progress: float,
    color: str = DARK_LECTURE_PALETTE.amber,
    width: float = 4.5,
) -> None:
    from qtpy import QtCore, QtGui

    u = clamp01(progress)
    if u <= 0.001:
        return
    p.save()
    path = QtGui.QPainterPath()
    steps = 36
    n = max(2, int(round(steps * u)))
    for i in range(n + 1):
        s = min(u, i / steps)
        px = x0 + (x1 - x0) * s
        py = y + math.sin(s * math.pi) * (-4.0) + math.sin(s * math.pi * 2.3) * 1.4
        if i == 0:
            path.moveTo(px, py)
        else:
            path.lineTo(px, py)
    p.setPen(
        QtGui.QPen(qcol(color, 0.92), width, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
    )
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(path)
    p.restore()


def draw_hand_oval(
    p,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    progress: float,
    color: str = DARK_LECTURE_PALETTE.amber,
    width: float = 3.8,
) -> None:
    from qtpy import QtCore, QtGui

    u = clamp01(progress)
    if u <= 0.001:
        return
    p.save()
    path = QtGui.QPainterPath()
    steps = 64
    total_ang = 2.08 * math.pi * u
    for i in range(steps + 1):
        ang = -0.35 + total_ang * (i / steps)
        wobble = 1.0 + 0.035 * math.sin(ang * 2.0 + 0.7)
        px = cx + rx * wobble * math.cos(ang)
        py = cy + ry * wobble * math.sin(ang)
        if i == 0:
            path.moveTo(px, py)
        else:
            path.lineTo(px, py)
    p.setPen(
        QtGui.QPen(qcol(color, 0.92), width, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
    )
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(path)
    p.restore()


def draw_arrow(
    p,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = DARK_LECTURE_PALETTE.amber,
    width: float = 3.0,
    head: float = 12.0,
    progress: float = 1.0,
) -> None:
    from qtpy import QtCore, QtGui

    u = clamp01(progress)
    if u <= 0.01:
        return
    xe = x0 + (x1 - x0) * u
    ye = y0 + (y1 - y0) * u
    p.save()
    p.setPen(
        QtGui.QPen(qcol(color, 0.92), width, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
    )
    p.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(xe, ye))
    if u > 0.75:
        ang = math.atan2(y1 - y0, x1 - x0)
        p1 = QtCore.QPointF(
            xe - head * math.cos(ang - 0.45), ye - head * math.sin(ang - 0.45)
        )
        p2 = QtCore.QPointF(
            xe - head * math.cos(ang + 0.45), ye - head * math.sin(ang + 0.45)
        )
        p.drawLine(QtCore.QPointF(xe, ye), p1)
        p.drawLine(QtCore.QPointF(xe, ye), p2)
    p.restore()


def draw_bbox(
    p,
    rect,
    color: str,
    *,
    dashed: bool = False,
    width: float = 3.2,
    fill_alpha: float = 0.08,
    label: str = "",
    label_pos: str = "top",
    alpha: float = 1.0,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    from qtpy import QtCore, QtGui

    if alpha <= 0.01:
        return
    p.save()
    p.setOpacity(clamp01(alpha))
    p.setBrush(qcol(color, fill_alpha))
    pen = QtGui.QPen(QtGui.QColor(color), width)
    if dashed:
        pen.setStyle(QtCore.Qt.DashLine)
        pen.setDashPattern([7, 5])
    p.setPen(pen)
    p.drawRoundedRect(rect, 6, 6)

    if label:
        font = make_font(palette.font_ui, 15, bold=True)
        p.setFont(font)
        fm = QtGui.QFontMetricsF(font)
        lw = fm.horizontalAdvance(label) + 18
        lh = fm.height() + 8
        lx = rect.left()
        ly = (rect.top() - lh - 4) if label_pos == "top" else (rect.bottom() + 4)
        lrect = QtCore.QRectF(lx, ly, lw, lh)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(color))
        p.drawRoundedRect(lrect, 6, 6)
        p.setPen(QtGui.QColor("#07101D"))
        p.drawText(lrect, QtCore.Qt.AlignCenter, label)
    p.restore()


def draw_pr_axes(
    p,
    plot_rect,
    *,
    title: str = "Precision–Recall Curve",
    x_label: str = "Recall  (TP / Total GT)",
    y_label: str = "Precision  (TP / Predicted)",
    compact: bool = False,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> tuple[Callable[[float], float], Callable[[float], float]]:
    """Draw clean normalized [0, 1] x [0, 1] coordinate axes and return (to_x, to_y)."""
    from qtpy import QtCore, QtGui

    x0 = float(plot_rect.x())
    y0 = float(plot_rect.y())
    w = float(plot_rect.width())
    h = float(plot_rect.height())
    x1, y1 = x0 + w, y0 + h

    def to_x(val: float) -> float:
        return x0 + clamp01(val) * w

    def to_y(val: float) -> float:
        return y1 - clamp01(val) * h

    p.save()
    ticks = [0.0, 0.25, 0.50, 0.75, 1.00] if not compact else [0.0, 0.5, 1.0]
    p.setFont(make_font(palette.font_mono, 13 if compact else 15))
    for tv in ticks:
        gx = to_x(tv)
        gy = to_y(tv)
        p.setPen(QtGui.QPen(QtGui.QColor(148, 163, 184, 34 if tv > 0 else 80), 1.0))
        p.drawLine(QtCore.QPointF(gx, y0), QtCore.QPointF(gx, y1))
        p.drawLine(QtCore.QPointF(x0, gy), QtCore.QPointF(x1, gy))

        p.setPen(QtGui.QColor(palette.muted))
        lbl = f"{tv:.2f}" if not compact else f"{tv:.1f}"
        p.drawText(QtCore.QRectF(gx - 28, y1 + 8, 56, 22), QtCore.Qt.AlignCenter, lbl)
        p.drawText(
            QtCore.QRectF(x0 - 58, gy - 11, 50, 22),
            QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
            lbl,
        )

    p.setPen(QtGui.QPen(QtGui.QColor(palette.subtext), 2.0))
    p.drawLine(QtCore.QPointF(x0, y1), QtCore.QPointF(x1 + 6, y1))
    p.drawLine(QtCore.QPointF(x0, y1), QtCore.QPointF(x0, y0 - 6))

    if not compact:
        p.setFont(make_font(palette.font_ui, 18, bold=True))
        p.setPen(QtGui.QColor(palette.violet))
        p.drawText(QtCore.QRectF(x0, y1 + 36, w, 26), QtCore.Qt.AlignCenter, x_label)

        p.save()
        p.translate(x0 - 68, y0 + h * 0.5)
        p.rotate(-90)
        p.setPen(QtGui.QColor(palette.cyan))
        p.drawText(QtCore.QRectF(-160, -14, 320, 28), QtCore.Qt.AlignCenter, y_label)
        p.restore()

    if title:
        p.setFont(make_font(palette.font_ui, 19 if compact else 22, bold=True))
        p.setPen(QtGui.QColor(palette.text))
        p.drawText(
            QtCore.QRectF(x0, y0 - (44 if compact else 68), w, 32),
            QtCore.Qt.AlignCenter,
            title,
        )

    p.restore()
    return to_x, to_y


__all__ = [
    "ANNOLID_TEAL_BOARD_PALETTE",
    "CANVAS_H",
    "CANVAS_W",
    "CHALKBOARD_WARM_PALETTE",
    "DARK_LECTURE_PALETTE",
    "DEFAULT_FPS",
    "DEFAULT_XFADE_S",
    "ExplainerPalette",
    "PALETTES",
    "SUPPORTED_RIBBON_STYLES",
    "THREE_BLUE_ONE_BROWN_PALETTE",
    "beat_prog",
    "beat_span",
    "check_latex_expression",
    "clamp01",
    "clean_section_label",
    "compute_box_iou_xywh",
    "compute_iou",
    "draw_ambient_stage_life",
    "draw_arrow",
    "draw_bbox",
    "draw_board_background",
    "draw_card",
    "draw_fraction",
    "draw_hand_oval",
    "draw_hand_underline",
    "draw_latex",
    "draw_latex_matrix",
    "draw_pill",
    "draw_pr_axes",
    "draw_scene_header",
    "draw_top_ribbon",
    "ease_in_out",
    "ease_out",
    "ensure_offscreen_qt_app",
    "get_explainer_palette",
    "make_font",
    "qcol",
    "render_latex_qimage",
]
