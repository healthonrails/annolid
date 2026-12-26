"""Woven historical storytelling primitives: portraits, archival plates, cameos, timelines.

Extracted from :mod:`annolid.services.explainer_motion`. All ``qtpy`` imports
remain lazy so lean ``annolid[gui]`` installs import cleanly.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Sequence

from annolid.services.explainer_motion_core import (
    HistoryMilestone,
    _resolve_palette,
    _safe_uppercase_badge,
    draw_beat_stepper,
    draw_callout_banner,
    draw_text_box,
    draw_write_latex,
    lerp,
    smooth,
)

# ---------------------------------------------------------------------------
# 10. Woven Historical Storytelling: Portraits, Archival Plates & Story Cameos
# ---------------------------------------------------------------------------

STORY_KIND_STYLES: dict[str, tuple[str, str]] = {
    "origin": ("ORIGIN", "amber"),
    "eureka": ("EUREKA", "cyan"),
    "failure": ("REAL FAILURE", "red"),
    "triumph": ("TRIUMPH", "green"),
    "near_miss": ("NEAR MISS", "amber"),
    "rivalry": ("RIVALRY", "violet"),
    "paradox": ("PARADOX", "cyan"),
}


def _resolve_story_kind_style(
    story_kind: str,
    accent: str | None,
    palette: Any,
) -> tuple[str, str]:
    """Return ``(badge_prefix, accent_hex)`` for a story kind + optional accent override."""
    kind = str(story_kind or "").strip().lower()
    prefix, pal_attr = STORY_KIND_STYLES.get(kind, ("", "amber"))
    if accent:
        raw = str(accent).strip()
        if raw.startswith("#"):
            return prefix, raw
        if hasattr(palette, raw):
            return prefix, str(getattr(palette, raw))
        return prefix, raw
    return prefix, str(getattr(palette, pal_attr, "#F7D060"))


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
    cleaned = re.sub(r"\([^)]*\)", " ", str(name or ""))
    words = [
        "".join(ch for ch in w if ch.isalpha())
        for w in cleaned.replace(".", " ").split()
    ]
    parts = [w for w in words if w]
    if not parts:
        fallback = [w for w in str(name or "").split() if w]
        return fallback[0][:2].upper() if fallback else "?"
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

    from annolid.services.explainer_video_board import make_font, qcol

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
        # Smooth continuous wave so long documentary scenes never freeze flat after 18s
        kb = 0.5 - 0.5 * math.cos(math.pi * max(0.0, float(ken_burns_t)) / 24.0)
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
    accent: str | None = None,
    badge: str = "",
    story_kind: str = "",
    progress: float = 1.0,
    x_bias: float = 0.50,
    y_bias: float = 0.36,
    portrait_zoom: float = 1.06,
    palette: Any = None,
) -> Any:
    """Draw a compact woven human-story or failure/triumph cameo strip inside any scene."""
    from qtpy import QtCore

    from annolid.services.explainer_video_board import draw_card, draw_pill

    pal = _resolve_palette(palette)
    kind_prefix, resolved_acc = _resolve_story_kind_style(story_kind, accent, pal)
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
        border=resolved_acc,
        border_alpha=0.82,
        border_w=1.8,
        radius=16.0,
        glow=resolved_acc,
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
        accent=resolved_acc,
        progress=1.0,
        show_label=False,
        x_bias=x_bias,
        y_bias=y_bias,
        portrait_zoom=portrait_zoom,
        palette=pal,
    )

    tx = med_cx + r + 18.0
    tw = max(120.0, box.right() - tx - 18.0)
    base_tag = badge or " · ".join(x for x in (name, years, location) if x)
    if kind_prefix and kind_prefix not in base_tag.upper():
        hdr_tag = f"{kind_prefix} · {base_tag}" if base_tag else kind_prefix
    else:
        hdr_tag = base_tag
    compact = box.height() < 130.0
    pill_y = box.top() + (22.0 if compact else 28.0)
    pill_rect = draw_pill(
        p,
        tx,
        pill_y,
        _safe_uppercase_badge(hdr_tag),
        bg=resolved_acc,
        bg_alpha=0.20,
        border=resolved_acc,
        fg=resolved_acc,
        font_size=12 if compact else 13,
        pad_x=12.0,
        pad_y=3.0 if compact else 4.0,
        align_left=True,
        max_width=tw,
        palette=pal,
    )
    body_top = float(pill_rect.bottom()) + (4.0 if compact else 8.0)
    draw_text_box(
        p,
        QtCore.QRectF(tx, body_top, tw, max(28.0, box.bottom() - body_top - 6.0)),
        anecdote,
        size=14 if compact else 17,
        color=pal.text if compact else pal.subtext,
        valign="center",
        parse_math=True,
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

    from annolid.services.explainer_video_board import draw_card, make_font, qcol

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
    cameo_story_kind: str = "",
    cameo_progress: float = 1.0,
    palette: Any = None,
) -> None:
    """Draw a cameo-safe scene header + beat stepper paired with a top-right scientist cameo."""
    from qtpy import QtCore

    from annolid.services.explainer_video_board import draw_scene_header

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
    c_acc = cameo_accent or (None if cameo_story_kind else accent)
    tag = cameo_badge or " · ".join(x for x in (cameo_years, cameo_name) if x)
    draw_story_cameo(
        p,
        QtCore.QRectF(1284.0, 82.0, 560.0, 114.0),
        cameo_name,
        cameo_anecdote,
        years=cameo_years,
        location=cameo_location,
        image_path=cameo_image,
        accent=c_acc,
        badge=tag,
        story_kind=cameo_story_kind,
        progress=cameo_progress,
        x_bias=fx,
        y_bias=fy,
        portrait_zoom=fz,
        palette=pal,
    )


def draw_case_study_card(
    p: Any,
    rect: Any,
    incident: str,
    what_happened: str,
    *,
    story_kind: str = "failure",
    year: str = "",
    location: str = "",
    formula_tex: str = "",
    math_cause: str = "",
    resolution: str = "",
    active_stage: int = 2,
    p_stakes: float = 1.0,
    p_math: float = 1.0,
    p_resolution: float = 1.0,
    accent: str | None = None,
    palette: Any = None,
) -> list[Any]:
    """Render a 3-act real-world failure, near-miss, rivalry, or triumph case study card.

    Reveals three clean, spacious bands synced to beats:
    1. **What Happened / The Stakes** (human setting, year, real-world tension)
    2. **The Hidden Math Mechanism** (STIX LaTeX equation + causal intuition)
    3. **The Fix / Lesson** (what engineering solution or breakthrough followed)
    """
    from qtpy import QtCore

    from annolid.services.explainer_video_board import draw_card, draw_pill

    pal = _resolve_palette(palette)
    kind_prefix, kind_acc = _resolve_story_kind_style(story_kind, accent, pal)
    u0 = smooth(p_stakes)
    u1 = smooth(p_math)
    u2 = smooth(p_resolution)
    if u0 <= 0.01:
        return []

    rx = float(rect.left())
    ry = float(rect.top())
    rw = float(rect.width())
    rh = float(rect.height())

    acts: list[tuple[str, str, str, float, str]] = [
        (
            " · ".join(x for x in (kind_prefix or "CASE STUDY", year, location) if x),
            incident,
            what_happened,
            u0,
            kind_acc,
        )
    ]
    if formula_tex or math_cause:
        acts.append(
            (
                "THE HIDDEN MATH MECHANISM",
                "",
                math_cause,
                u1,
                pal.cyan,
            )
        )
    if resolution:
        res_col = (
            pal.green
            if str(story_kind or "").lower() in ("failure", "near_miss", "triumph")
            else pal.amber
        )
        acts.append(
            (
                "THE FIX & ENGINEERING LESSON"
                if str(story_kind or "").lower() in ("failure", "near_miss")
                else "WHY THIS BREAKTHROUGH LASTED",
                "",
                resolution,
                u2,
                res_col,
            )
        )

    gap = 18.0
    n_acts = len(acts)
    weights = [1.05, 1.30 if formula_tex else 1.0, 0.95][:n_acts]
    w_sum = sum(weights)
    avail_h = max(180.0, rh - gap * max(0, n_acts - 1))

    out_rects: list[Any] = []
    cur_y = ry
    for idx, (badge_txt, headline, body, prog, col) in enumerate(acts):
        bh = avail_h * (weights[idx] / w_sum)
        box = QtCore.QRectF(rx, cur_y, rw, bh)
        out_rects.append(box)
        cur_y += bh + gap
        if prog <= 0.01:
            continue

        is_cur = idx == min(max(0, int(active_stage)), n_acts - 1)
        alpha = prog * (1.0 if is_cur else 0.78)
        dy = (1.0 - prog) * 12.0
        b_draw = box.translated(0.0, dy)

        p.save()
        p.setOpacity(p.opacity() * alpha)
        draw_card(
            p,
            b_draw,
            fill=pal.panel_alt if is_cur else pal.panel,
            fill_alpha=0.95,
            border=col if is_cur else pal.border,
            border_alpha=0.95 if is_cur else 0.72,
            border_w=2.3 if is_cur else 1.5,
            radius=18.0,
            glow=col if is_cur else None,
            palette=pal,
        )
        inner_x = b_draw.left() + 22.0
        inner_w = b_draw.width() - 44.0
        pill_r = draw_pill(
            p,
            inner_x,
            b_draw.top() + 26.0,
            _safe_uppercase_badge(badge_txt),
            bg=col,
            bg_alpha=0.20,
            border=col,
            fg=col,
            font_size=13,
            pad_x=13.0,
            pad_y=4.0,
            align_left=True,
            max_width=inner_w,
            palette=pal,
        )
        y_ptr = pill_r.bottom() + 8.0

        if headline:
            draw_text_box(
                p,
                QtCore.QRectF(inner_x, y_ptr, inner_w, 34.0),
                headline,
                size=21,
                bold=True,
                color="#FFFFFF" if is_cur else pal.text,
                valign="center",
                wrap=False,
                parse_math=True,
                palette=pal,
            )
            y_ptr += 36.0

        if idx == 1 and formula_tex:
            eq_h = max(72.0, min(116.0, (b_draw.bottom() - y_ptr) * 0.48))
            eq_r = QtCore.QRectF(inner_x, y_ptr, inner_w, eq_h)
            draw_card(
                p,
                eq_r,
                fill=pal.bg_top,
                fill_alpha=0.92,
                border=col,
                border_alpha=0.55,
                border_w=1.4,
                radius=12.0,
                palette=pal,
            )
            draw_write_latex(
                p,
                eq_r.center().x(),
                eq_r.center().y(),
                formula_tex,
                progress=prog,
                font_size=26,
                color="#FFFFFF",
                max_width=eq_r.width() - 36.0,
                max_height=eq_r.height() - 18.0,
                spark_color=col,
            )
            y_ptr = eq_r.bottom() + 10.0

        rem_h = max(28.0, b_draw.bottom() - y_ptr - 10.0)
        if body:
            draw_text_box(
                p,
                QtCore.QRectF(inner_x, y_ptr, inner_w, rem_h),
                body,
                size=18 if rem_h >= 78.0 else 16,
                color=pal.text if is_cur else pal.subtext,
                valign="center",
                parse_math=True,
                palette=pal,
            )
        p.restore()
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

    from annolid.services.explainer_video_board import draw_pill, qcol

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
        from annolid.services.explainer_video_board import draw_card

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
# 11. Long-Form Documentary Act Interludes & Viewer Prediction Challenges
# ---------------------------------------------------------------------------


def draw_act_interlude(
    p: Any,
    rect: Any,
    act_label: str,
    title: str,
    *,
    subtitle: str = "",
    hook_question: str = "",
    hero_tex: str = "",
    upcoming_chapters: Sequence[str] = (),
    accent: str | None = None,
    progress: float = 1.0,
    t_local: float = 0.0,
    palette: Any = None,
) -> Any:
    """Draw a cinematic full-stage documentary Act break card to reset viewer attention.

    Designed for longer multi-act YouTube science documentaries (10–25+ min),
    creating crisp dramatic chapter turns with an animated light sweep, large
    typographic hierarchy, optional formula teaser, and upcoming chapter pills.
    """
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import (
        clean_section_label,
        draw_card,
        draw_pill,
        qcol,
    )

    pal = _resolve_palette(palette)
    acc = accent or pal.amber
    u = smooth(progress)
    if u <= 0.01:
        return rect

    cx = float(rect.center().x())
    y0 = float(rect.top())
    rw = float(rect.width())
    rh = float(rect.height())

    p.save()
    p.setOpacity(p.opacity() * u)

    # Atmospheric stage spotlight behind the section headline
    glow_r = max(rw, rh) * 0.48
    rad = QtGui.QRadialGradient(
        cx + 42.0 * math.sin(float(t_local) * 0.65),
        y0 + rh * 0.36,
        glow_r,
    )
    rad.setColorAt(0.0, qcol(acc, 0.16))
    rad.setColorAt(0.45, qcol(pal.cyan, 0.06))
    rad.setColorAt(1.0, QtGui.QColor(0, 0, 0, 0))
    p.fillRect(rect, rad)

    # Expanding horizontal documentary rule above and below the section title
    rule_w = min(rw * 0.62, 920.0) * smooth(min(1.0, u * 1.15))
    rule_y_top = y0 + rh * 0.14
    if rule_w > 8.0:
        lg = QtGui.QLinearGradient(cx - rule_w * 0.5, 0, cx + rule_w * 0.5, 0)
        lg.setColorAt(0.0, QtGui.QColor(0, 0, 0, 0))
        lg.setColorAt(0.25, qcol(acc, 0.72))
        lg.setColorAt(0.50, qcol(pal.text, 0.90))
        lg.setColorAt(0.75, qcol(acc, 0.72))
        lg.setColorAt(1.0, QtGui.QColor(0, 0, 0, 0))
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(lg)
        p.drawRoundedRect(
            QtCore.QRectF(cx - rule_w * 0.5, rule_y_top, rule_w, 2.5), 1.2, 1.2
        )

    # Section badge pill (strips any leading 'Act I · ' prefix so labels stay natural)
    clean_badge = clean_section_label(act_label) or "NEXT SECTION"
    badge_txt = _safe_uppercase_badge(clean_badge)
    draw_pill(
        p,
        cx,
        rule_y_top + 46.0,
        badge_txt,
        bg=acc,
        bg_alpha=0.22,
        border=acc,
        fg=acc,
        font_size=18,
        pad_x=26.0,
        pad_y=8.0,
        max_width=rw * 0.78,
        palette=pal,
    )

    # Dramatic hero Act title
    title_y = rule_y_top + 88.0
    title_h = 124.0
    draw_text_box(
        p,
        QtCore.QRectF(rect.left() + 80.0, title_y, rw - 160.0, title_h),
        title,
        size=52,
        bold=True,
        color=pal.text,
        align="center",
        valign="center",
        parse_math=True,
        palette=pal,
    )

    cur_y = title_y + title_h + 12.0
    # Hook question or dramatic subtitle
    lead_copy = hook_question or subtitle
    if lead_copy:
        draw_text_box(
            p,
            QtCore.QRectF(rect.left() + 140.0, cur_y, rw - 280.0, 96.0),
            lead_copy,
            size=26,
            italic=bool(hook_question),
            family=pal.font_note if hook_question else pal.font_ui,
            color=acc if hook_question else pal.subtext,
            align="center",
            valign="center",
            parse_math=True,
            palette=pal,
        )
        cur_y += 108.0

    # Optional glowing formula teaser card
    if hero_tex:
        box_w = min(980.0, rw - 280.0)
        box_h = 148.0
        eq_box = QtCore.QRectF(cx - box_w * 0.5, cur_y, box_w, box_h)
        draw_card(
            p,
            eq_box,
            fill=pal.panel,
            fill_alpha=0.92,
            border=acc,
            border_alpha=0.80,
            border_w=2.0,
            radius=20.0,
            glow=acc,
            palette=pal,
        )
        draw_write_latex(
            p,
            eq_box.center().x(),
            eq_box.center().y(),
            hero_tex,
            progress=smooth(max(0.0, (u - 0.15) / 0.85)),
            font_size=34,
            color=acc,
            max_width=box_w - 72.0,
            max_height=box_h - 32.0,
            spark_color=pal.cyan,
        )
        cur_y += box_h + 26.0
    elif subtitle and hook_question:
        draw_text_box(
            p,
            QtCore.QRectF(rect.left() + 180.0, cur_y, rw - 360.0, 66.0),
            subtitle,
            size=21,
            color=pal.subtext,
            align="center",
            valign="center",
            parse_math=True,
            palette=pal,
        )
        cur_y += 78.0

    # Upcoming chapter roadmap chips along the bottom
    chapters = [str(c).strip() for c in upcoming_chapters if str(c or "").strip()][:5]
    if chapters:
        chip_y = min(float(rect.bottom()) - 58.0, max(cur_y + 24.0, y0 + rh * 0.82))
        n_c = len(chapters)
        gap = 16.0
        max_chip_w = min(290.0, (rw - 160.0 - gap * (n_c - 1)) / n_c)
        total_w = n_c * max_chip_w + (n_c - 1) * gap
        sx = cx - total_w * 0.5
        for c_idx, ch_lbl in enumerate(chapters):
            cp = smooth(max(0.0, min(1.0, (u - 0.18 - c_idx * 0.08) / 0.45)))
            if cp <= 0.02:
                continue
            p.save()
            p.setOpacity(p.opacity() * cp)
            draw_pill(
                p,
                sx + c_idx * (max_chip_w + gap) + max_chip_w * 0.5,
                chip_y,
                f"{c_idx + 1}. {ch_lbl}",
                bg=pal.panel_alt,
                bg_alpha=0.92,
                border=acc if c_idx == 0 else pal.border,
                fg=pal.text if c_idx == 0 else pal.subtext,
                font_size=15,
                pad_x=16.0,
                pad_y=7.0,
                max_width=max_chip_w,
                palette=pal,
            )
            p.restore()

    p.restore()
    return rect


def draw_prediction_challenge(
    p: Any,
    rect: Any,
    question: str,
    options: Sequence[str],
    *,
    stage: int = 0,
    correct_index: int = 0,
    trap_index: int | None = None,
    formula_tex: str = "",
    explanation: str = "",
    badge: str = "PAUSE & PREDICT",
    accent: str | None = None,
    progress: float = 1.0,
    stage_progress: float = 1.0,
    palette: Any = None,
) -> list[Any]:
    """Draw an interactive multi-stage viewer intuition challenge.

    - ``stage == 0``: Pose the counterintuitive question + 2–4 option tiles.
    - ``stage == 1``: Cross out the intuitive trap (if ``trap_index`` is set)
      while keeping curiosity suspense high.
    - ``stage >= 2``: Illuminate the true answer in emerald/gold and reveal the
      mathematical explanation banner underneath.
    """
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import (
        draw_card,
        draw_pill,
        make_font,
        qcol,
    )

    pal = _resolve_palette(palette)
    acc = accent or pal.amber
    u = smooth(progress)
    su = smooth(stage_progress)
    if u <= 0.01:
        return []

    opts = [str(o).strip() for o in options if str(o or "").strip()][:4]
    if not opts:
        opts = ["Option A", "Option B"]
    n_opts = len(opts)
    corr_idx = max(0, min(n_opts - 1, int(correct_index)))
    t_idx = (
        int(trap_index)
        if trap_index is not None and 0 <= int(trap_index) < n_opts
        else None
    )

    x0 = float(rect.left())
    y0 = float(rect.top())
    rw = float(rect.width())
    rh = float(rect.height())

    p.save()
    p.setOpacity(p.opacity() * u)

    # 1. Top prompt / puzzle card
    has_formula = bool(str(formula_tex or "").strip())
    q_h = 152.0 if has_formula else 132.0
    q_rect = QtCore.QRectF(x0, y0, rw, q_h)
    draw_card(
        p,
        q_rect,
        fill=pal.panel,
        fill_alpha=0.94,
        border=acc,
        border_alpha=0.82,
        border_w=2.0,
        radius=18.0,
        glow=acc,
        palette=pal,
    )
    draw_pill(
        p,
        x0 + 24.0,
        y0 + 28.0,
        _safe_uppercase_badge(badge or "PAUSE & PREDICT"),
        bg=acc,
        bg_alpha=0.22,
        border=acc,
        fg=acc,
        font_size=14,
        pad_x=16.0,
        pad_y=5.0,
        align_left=True,
        palette=pal,
    )
    if has_formula:
        q_text_w = rw * 0.56
        draw_text_box(
            p,
            QtCore.QRectF(x0 + 26.0, y0 + 50.0, q_text_w, q_h - 62.0),
            question,
            size=24,
            bold=True,
            color=pal.text,
            valign="center",
            parse_math=True,
            palette=pal,
        )
        draw_write_latex(
            p,
            x0 + q_text_w + (rw - q_text_w - 28.0) * 0.5 + 10.0,
            y0 + q_h * 0.54,
            formula_tex,
            progress=u,
            font_size=26,
            color=pal.cyan,
            max_width=rw - q_text_w - 64.0,
            max_height=q_h - 36.0,
        )
    else:
        draw_text_box(
            p,
            QtCore.QRectF(x0 + 26.0, y0 + 50.0, rw - 52.0, q_h - 60.0),
            question,
            size=26,
            bold=True,
            color=pal.text,
            valign="center",
            parse_math=True,
            palette=pal,
        )

    # 2. Option choice tiles (2x2 for 3–4 options, 1x2 for 2 options)
    show_expl = stage >= 2 and bool(str(explanation or "").strip())
    expl_h = 162.0 if show_expl else 0.0
    grid_top = y0 + q_h + 22.0
    grid_h = max(180.0, rh - q_h - 22.0 - (expl_h + 20.0 if show_expl else 0.0))
    cols = 2
    rows = 1 if n_opts <= 2 else 2
    gap_x = 24.0
    gap_y = 20.0
    tile_w = (rw - gap_x * (cols - 1)) / cols
    tile_h = (grid_h - gap_y * (rows - 1)) / rows
    letters = ("A", "B", "C", "D")
    tile_rects: list[Any] = []

    for idx, opt_txt in enumerate(opts):
        r_i, c_i = divmod(idx, cols)
        tx = x0 + c_i * (tile_w + gap_x)
        ty = grid_top + r_i * (tile_h + gap_y)
        trect = QtCore.QRectF(tx, ty, tile_w, tile_h)
        tile_rects.append(trect)

        is_trap = t_idx is not None and idx == t_idx and stage >= 1
        is_correct = idx == corr_idx and stage >= 2
        is_dimmed = (stage >= 2 and not is_correct) or (is_trap and not is_correct)

        if is_correct:
            border_col = pal.green
            fill_col = pal.panel_alt
            glow_col = pal.green
            tile_op = 1.0
            tag_txt = "✓ TRUE ANSWER"
            tag_col = pal.green
        elif is_trap:
            border_col = pal.red
            fill_col = pal.panel
            glow_col = None
            tile_op = lerp(1.0, 0.56, su if stage == 1 else 1.0)
            tag_txt = "✕ COMMON TRAP"
            tag_col = pal.red
        else:
            border_col = pal.border if is_dimmed else pal.cyan
            fill_col = pal.panel
            glow_col = None
            tile_op = lerp(1.0, 0.38, su) if is_dimmed else 1.0
            tag_txt = ""
            tag_col = pal.cyan

        p.save()
        p.setOpacity(p.opacity() * tile_op)
        draw_card(
            p,
            trect,
            fill=fill_col,
            fill_alpha=0.94,
            border=border_col,
            border_alpha=0.92 if (is_correct or is_trap) else 0.55,
            border_w=2.8 if is_correct else (2.0 if is_trap else 1.5),
            radius=16.0,
            glow=glow_col,
            palette=pal,
        )

        # Letter badge circle (A / B / C / D)
        badge_r = 22.0
        bcx = tx + 38.0
        bcy = ty + tile_h * 0.5
        p.setBrush(qcol(border_col, 0.22))
        p.setPen(QtGui.QPen(qcol(border_col, 0.92), 2.0))
        p.drawEllipse(QtCore.QPointF(bcx, bcy), badge_r, badge_r)
        p.setFont(make_font(pal.font_ui, 18, bold=True))
        p.setPen(QtGui.QColor(pal.text if is_correct else border_col))
        p.drawText(
            QtCore.QRectF(bcx - badge_r, bcy - badge_r, badge_r * 2, badge_r * 2),
            QtCore.Qt.AlignCenter,
            letters[idx],
        )

        text_x = tx + 76.0
        text_w = tile_w - 96.0
        top_pad = 36.0 if tag_txt else 14.0
        draw_text_box(
            p,
            QtCore.QRectF(text_x, ty + top_pad, text_w, tile_h - top_pad - 14.0),
            opt_txt,
            size=22 if n_opts <= 2 else 19,
            bold=is_correct,
            color=pal.text if not is_dimmed else pal.subtext,
            valign="center",
            parse_math=True,
            palette=pal,
        )

        # Animated crimson cross-out strike across the option body (kept clear of top-right badge)
        if is_trap:
            strike_p = su if stage == 1 else 1.0
            sx0, sy0 = tx + 22.0, ty + tile_h - 20.0
            sx1 = lerp(sx0, tx + tile_w - 22.0, strike_p)
            sy1 = lerp(sy0, ty + 48.0, strike_p)
            p.setPen(QtGui.QPen(qcol(pal.red, 0.58), 2.8, QtCore.Qt.SolidLine))
            p.drawLine(QtCore.QPointF(sx0, sy0), QtCore.QPointF(sx1, sy1))

        if tag_txt:
            draw_pill(
                p,
                tx + tile_w - 16.0,
                ty + 24.0,
                tag_txt,
                bg=tag_col,
                bg_alpha=0.22,
                border=tag_col,
                fg=tag_col,
                font_size=12,
                pad_x=12.0,
                pad_y=4.0,
                align_right=True,
                palette=pal,
            )
        p.restore()

    # 3. Bottom mathematical payoff banner revealed on stage >= 2
    if show_expl:
        expl_rect = QtCore.QRectF(x0, grid_top + grid_h + 20.0, rw, expl_h)
        draw_callout_banner(
            p,
            expl_rect,
            badge="WHY IT WORKS · PAYOFF",
            headline=f"Answer {letters[corr_idx]}: {opts[corr_idx]}",
            body=explanation,
            accent=pal.green,
            progress=su,
            body_size=19,
            parse_math=True,
            palette=pal,
        )

    p.restore()
    return tile_rects


__all__ = [
    "STORY_KIND_STYLES",
    "draw_act_interlude",
    "draw_archival_plate",
    "draw_case_study_card",
    "draw_history_timeline",
    "draw_portrait_medallion",
    "draw_prediction_challenge",
    "draw_quote_ribbon",
    "draw_scene_header_with_cameo",
    "draw_story_cameo",
]
