"""Reusable offscreen Qt/QPainter studio compositor and FFmpeg encoder for Annolid tutorial videos.

Provides:
- Studio theme palettes (``annolid_teal``, ``slate_indigo``, ``dark_studio``)
- Reusable vector drawing primitives (auto-sized pills, spotlight callouts,
  KPI side cards, multi-stage pipeline strips, animated comparison/footfall
  panels, rounded drop-shadow media cards)
- Built-in renderers for all 7 declarative ``TutorialSceneSpec`` layouts
- Optional per-scene custom ``scene_hook`` extension for bespoke Python overlays
- Headless Qt widget screenshot capture helper (``capture_qt_widget_png``)

``qtpy`` and ``cv2`` are imported lazily inside functions so importing this
module stays lean and never requires a display server or optional ML extras.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Sequence

from annolid.domain.tutorial_video import (
    CodeCard,
    ComparisonPanel,
    MediaAsset,
    PipelineStage,
    SideCallout,
    SpotlightCallout,
    TutorialSceneSpec,
    TutorialVideoSpec,
    resolve_spec_asset_path,
    sanitize_output_filename,
)

CANVAS_W = 1920

logger = logging.getLogger(__name__)
CANVAS_H = 1080
_VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"})
_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})


@dataclass(frozen=True)
class StudioThemePalette:
    """Color and typography palette for the studio compositor."""

    name: str
    accent: str
    accent_dark: str
    accent_light: str
    accent_soft_bg: str
    accent_border: str
    highlight_secondary: str
    dark_bg_start: str
    dark_bg_mid: str
    dark_bg_end: str
    light_bg_start: str
    light_bg_mid: str
    light_bg_end: str
    grid_rgb_light: tuple[int, int, int, int]
    grid_rgb_dark: tuple[int, int, int, int]
    ui_font: str = "Helvetica Neue"
    mono_font: str = "Menlo"


THEMES: dict[str, StudioThemePalette] = {
    "annolid_teal": StudioThemePalette(
        name="annolid_teal",
        accent="#0D9488",
        accent_dark="#0F766E",
        accent_light="#5EEAD4",
        accent_soft_bg="#F0FDFA",
        accent_border="#99F6E4",
        highlight_secondary="#EA580C",
        dark_bg_start="#0B1622",
        dark_bg_mid="#0F2331",
        dark_bg_end="#0B2E33",
        light_bg_start="#F0FDFA",
        light_bg_mid="#F8FAFC",
        light_bg_end="#EEF2F6",
        grid_rgb_light=(13, 148, 136, 14),
        grid_rgb_dark=(255, 255, 255, 10),
    ),
    "slate_indigo": StudioThemePalette(
        name="slate_indigo",
        accent="#4F46E5",
        accent_dark="#3730A3",
        accent_light="#A5B4FC",
        accent_soft_bg="#EEF2FF",
        accent_border="#C7D2FE",
        highlight_secondary="#D97706",
        dark_bg_start="#0B1020",
        dark_bg_mid="#141B34",
        dark_bg_end="#1E1B4B",
        light_bg_start="#EEF2FF",
        light_bg_mid="#F8FAFC",
        light_bg_end="#F1F5F9",
        grid_rgb_light=(79, 70, 229, 13),
        grid_rgb_dark=(255, 255, 255, 10),
    ),
    "dark_studio": StudioThemePalette(
        name="dark_studio",
        accent="#0EA5E9",
        accent_dark="#0369A1",
        accent_light="#7DD3FC",
        accent_soft_bg="#0F172A",
        accent_border="#38BDF8",
        highlight_secondary="#F97316",
        dark_bg_start="#090D16",
        dark_bg_mid="#0F172A",
        dark_bg_end="#0B2239",
        light_bg_start="#F0F9FF",
        light_bg_mid="#F8FAFC",
        light_bg_end="#E2E8F0",
        grid_rgb_light=(14, 165, 233, 14),
        grid_rgb_dark=(125, 211, 252, 12),
    ),
}


def get_theme_palette(name: str = "annolid_teal") -> StudioThemePalette:
    key = str(name or "annolid_teal").strip().lower()
    return THEMES.get(key, THEMES["annolid_teal"])


def ease_in_out(t: float) -> float:
    x = max(0.0, min(1.0, float(t)))
    return x * x * (3.0 - 2.0 * x)


def ease_out(t: float) -> float:
    x = max(0.0, min(1.0, float(t)))
    return 1.0 - (1.0 - x) ** 3


def compute_spotlight_alpha(
    progress: float,
    start_frac: float,
    end_frac: float,
    fade_frac: float = 0.10,
) -> float:
    """Compute smooth fade-in / hold / fade-out opacity for a timed spotlight."""
    u = max(0.0, min(1.0, float(progress)))
    fade = max(0.01, float(fade_frac))
    if u < start_frac:
        return 0.0
    fade_in = ease_out(min(1.0, (u - start_frac) / fade))
    if end_frac >= 0.999:
        return fade_in
    if u > end_frac:
        return 0.0
    fade_out_start = max(start_frac, end_frac - fade)
    if u <= fade_out_start:
        return fade_in
    fade_out = 1.0 - ease_out(min(1.0, (u - fade_out_start) / fade))
    return max(0.0, min(1.0, fade_in * fade_out))


@dataclass
class LoadedMedia:
    """In-memory frame list for a resolved ``MediaAsset``."""

    asset: MediaAsset
    frames: list[Any]  # list[QtGui.QImage]

    def frame_at(self, local_t: float) -> Any:
        if len(self.frames) == 1:
            return self.frames[0]
        idx = int(
            (max(0.0, float(local_t)) * max(1.0, float(self.asset.fps)))
            % len(self.frames)
        )
        return self.frames[idx]


@dataclass
class SceneRenderContext:
    """Runtime frame context passed to optional custom ``scene_hook`` callbacks."""

    spec: TutorialVideoSpec
    scene: TutorialSceneSpec
    scene_index: int
    local_t: float
    scene_duration_s: float
    global_t: float
    total_duration_s: float
    scene_progress: float
    global_progress: float
    palette: StudioThemePalette
    media: list[LoadedMedia]
    main_rect: Any
    side_rect: Any


SceneHook = Callable[[SceneRenderContext, Any], bool | None]


@dataclass
class ComposeResult:
    """Paths produced by ``compose_tutorial_video``."""

    video_path: Path
    thumbnail_path: Path
    qa_stills: list[Path]
    total_frames: int
    duration_s: float
    size_bytes: int


def _ensure_offscreen_qt_app() -> Any:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from annolid.infrastructure.runtime import configure_qt_runtime

    configure_qt_runtime()
    from qtpy import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _load_media_asset(
    asset: MediaAsset, *, base_dir: Path | None = None
) -> LoadedMedia:
    """Load an image, image sequence directory, or video clip into ``QImage`` frames."""
    from qtpy import QtGui

    resolved = resolve_spec_asset_path(asset.path, base_dir)
    if not resolved.exists():
        raise FileNotFoundError(f"Tutorial media asset not found: {resolved}")

    kind = asset.kind
    if kind == "auto":
        if resolved.is_dir():
            kind = "sequence"
        elif resolved.suffix.lower() in _VIDEO_EXTENSIONS:
            kind = "video"
        else:
            kind = "image"

    frames: list[Any] = []
    if kind == "sequence":
        seq_root = resolved.resolve()
        files = sorted(
            p
            for p in seq_root.iterdir()
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
        )
        selected = files[:: max(1, int(asset.step))][: max(1, int(asset.max_frames))]
        for p in selected:
            p_resolved = p.resolve()
            if p_resolved != seq_root and seq_root not in p_resolved.parents:
                raise ValueError(
                    f"Tutorial sequence media entry escapes sequence directory: {p}"
                )
            img = QtGui.QImage(str(p_resolved))
            if not img.isNull():
                frames.append(img)
    elif kind == "video":
        import cv2

        cap = cv2.VideoCapture(str(resolved))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video media asset: {resolved}")
        try:
            idx = 0
            step = max(1, int(asset.step))
            limit = max(1, int(asset.max_frames))
            while len(frames) < limit:
                ok, bgr = cap.read()
                if not ok:
                    break
                if idx % step == 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    h, w, _ = rgb.shape
                    qimg = QtGui.QImage(
                        rgb.data,
                        w,
                        h,
                        int(rgb.strides[0]),
                        QtGui.QImage.Format_RGB888,
                    ).copy()
                    frames.append(qimg)
                idx += 1
        finally:
            cap.release()
    else:
        img = QtGui.QImage(str(resolved))
        if not img.isNull():
            frames.append(img)

    if not frames:
        raise RuntimeError(f"No readable frames found in media asset: {resolved}")
    return LoadedMedia(asset=asset, frames=frames)


# ---------------------------------------------------------------------------
# Reusable low-level studio QPainter primitives (canonical 1920x1080 space)
# ---------------------------------------------------------------------------


def draw_studio_background(
    painter: Any,
    palette: StudioThemePalette,
    *,
    dark: bool = False,
    width: int = CANVAS_W,
    height: int = CANVAS_H,
) -> None:
    from qtpy import QtGui

    grad = QtGui.QLinearGradient(0, 0, width, height)
    if dark:
        grad.setColorAt(0.0, QtGui.QColor(palette.dark_bg_start))
        grad.setColorAt(0.55, QtGui.QColor(palette.dark_bg_mid))
        grad.setColorAt(1.0, QtGui.QColor(palette.dark_bg_end))
    else:
        grad.setColorAt(0.0, QtGui.QColor(palette.light_bg_start))
        grad.setColorAt(0.45, QtGui.QColor(palette.light_bg_mid))
        grad.setColorAt(1.0, QtGui.QColor(palette.light_bg_end))
    painter.fillRect(0, 0, width, height, grad)

    rgba = palette.grid_rgb_dark if dark else palette.grid_rgb_light
    painter.setPen(QtGui.QPen(QtGui.QColor(*rgba), 1))
    for x in range(0, width + 80, 80):
        painter.drawLine(x, 0, x, height)
    for y in range(0, height + 80, 80):
        painter.drawLine(0, y, width, y)


def draw_header_and_subtitle(
    painter: Any,
    palette: StudioThemePalette,
    *,
    step_badge: str,
    title: str,
    brand: str,
    subtitle_line: str,
    progress_frac: float,
    dark: bool = False,
) -> None:
    from qtpy import QtCore, QtGui

    painter.fillRect(0, 0, CANVAS_W, 6, QtGui.QColor("#1E293B" if dark else "#E2E8F0"))
    painter.fillRect(
        0,
        0,
        int(CANVAS_W * max(0.0, min(1.0, float(progress_frac)))),
        6,
        QtGui.QColor(palette.accent),
    )

    if step_badge:
        painter.setFont(QtGui.QFont(palette.ui_font, 13, QtGui.QFont.Bold))
        fm = painter.fontMetrics()
        bw = fm.horizontalAdvance(step_badge) + 32
        painter.setBrush(QtGui.QColor(palette.accent))
        painter.setPen(QtCore.Qt.NoPen)
        painter.drawRoundedRect(48, 20, bw, 36, 18, 18)
        painter.setPen(QtGui.QColor("#FFFFFF"))
        painter.drawText(
            QtCore.QRect(48, 20, bw, 36), QtCore.Qt.AlignCenter, step_badge
        )

        painter.setFont(QtGui.QFont(palette.ui_font, 20, QtGui.QFont.Bold))
        painter.setPen(QtGui.QColor("#F8FAFC" if dark else "#0F172A"))
        painter.drawText(
            QtCore.QRect(48 + bw + 18, 18, CANVAS_W - (48 + bw + 18) - 430, 40),
            QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
            title,
        )

        if brand:
            painter.setFont(QtGui.QFont(palette.ui_font, 13, QtGui.QFont.DemiBold))
            painter.setPen(
                QtGui.QColor(palette.accent_light if dark else palette.accent_dark)
            )
            painter.drawText(
                QtCore.QRect(CANVAS_W - 430, 20, 382, 36),
                QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                brand,
            )

    if subtitle_line:
        painter.setFont(QtGui.QFont(palette.ui_font, 17, QtGui.QFont.Medium))
        rect_sub = QtCore.QRect(110, CANVAS_H - 78, CANVAS_W - 220, 56)
        painter.setBrush(QtGui.QColor(15, 23, 42, 228))
        accent_q = QtGui.QColor(palette.accent_light)
        accent_q.setAlpha(115)
        painter.setPen(QtGui.QPen(accent_q, 1.5))
        painter.drawRoundedRect(rect_sub, 14, 14)
        painter.setPen(QtGui.QColor("#F8FAFC"))
        painter.drawText(
            rect_sub.adjusted(22, 0, -22, 0),
            QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap,
            subtitle_line,
        )


def draw_corner_pill(
    painter: Any,
    x: float,
    y: float,
    text: str,
    palette: StudioThemePalette,
    *,
    max_width: float | None = None,
    height: float = 34.0,
) -> Any:
    """Draw a rounded translucent label pill auto-sized to ``text`` so it never clips."""
    from qtpy import QtCore, QtGui

    if not text:
        return QtCore.QRectF(x, y, 0.0, 0.0)
    font = QtGui.QFont(palette.ui_font, 13, QtGui.QFont.Bold)
    painter.setFont(font)
    fm = painter.fontMetrics()
    text_str = str(text)
    pw = float(fm.horizontalAdvance(text_str) + 32)
    if max_width is not None and pw > max_width:
        pw = max(80.0, float(max_width))
        text_str = fm.elidedText(text_str, QtCore.Qt.ElideRight, int(pw - 24))
    rect = QtCore.QRectF(x, y, pw, height)
    painter.setBrush(QtGui.QColor(15, 23, 42, 218))
    painter.setPen(QtCore.Qt.NoPen)
    painter.drawRoundedRect(rect, 10, 10)
    painter.setPen(QtGui.QColor(palette.accent_light))
    painter.drawText(rect, QtCore.Qt.AlignCenter, text_str)
    return rect


def draw_card_image(
    painter: Any,
    img: Any,
    target_rect: Any,
    *,
    radius: float = 12.0,
    cover: bool = False,
) -> Any:
    """Draw ``QImage`` inside ``target_rect`` with rounded clipping and soft shadow."""
    from qtpy import QtCore, QtGui

    iw, ih = float(img.width()), float(img.height())
    if cover:
        drawn = QtCore.QRectF(target_rect)
        scale = max(
            target_rect.width() / max(1.0, iw),
            target_rect.height() / max(1.0, ih),
        )
        sw, sh = target_rect.width() / scale, target_rect.height() / scale
        sx, sy = (iw - sw) * 0.5, (ih - sh) * 0.5
        src_r = QtCore.QRectF(sx, sy, sw, sh)
    else:
        scale = min(
            target_rect.width() / max(1.0, iw),
            target_rect.height() / max(1.0, ih),
        )
        dw, dh = iw * scale, ih * scale
        dx = target_rect.x() + (target_rect.width() - dw) * 0.5
        dy = target_rect.y() + (target_rect.height() - dh) * 0.5
        drawn = QtCore.QRectF(dx, dy, dw, dh)
        src_r = QtCore.QRectF(0, 0, iw, ih)

    painter.setPen(QtCore.Qt.NoPen)
    painter.setBrush(QtGui.QColor(15, 23, 42, 24))
    painter.drawRoundedRect(drawn.adjusted(4, 7, 8, 11), radius, radius)

    painter.save()
    path = QtGui.QPainterPath()
    path.addRoundedRect(drawn, radius, radius)
    painter.setClipPath(path)
    painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
    painter.drawImage(drawn, img, src_r)
    painter.restore()

    painter.setBrush(QtCore.Qt.NoBrush)
    painter.setPen(QtGui.QPen(QtGui.QColor("#CBD5E1"), 2.0))
    painter.drawRoundedRect(drawn, radius, radius)
    return drawn


def draw_placeholder_card(
    painter: Any,
    target_rect: Any,
    title: str,
    subtitle: str,
    palette: StudioThemePalette,
    *,
    dark: bool = False,
    radius: float = 14.0,
) -> Any:
    """Render a clean studio placeholder card when no media asset is attached yet."""
    from qtpy import QtCore, QtGui

    rect = QtCore.QRectF(target_rect)
    painter.setBrush(
        QtGui.QColor(255, 255, 255, 16) if dark else QtGui.QColor("#FFFFFF")
    )
    painter.setPen(
        QtGui.QPen(
            QtGui.QColor(palette.accent if dark else palette.accent_border),
            2.0,
            QtCore.Qt.DashLine,
        )
    )
    painter.drawRoundedRect(rect, radius, radius)

    painter.setFont(QtGui.QFont(palette.ui_font, 22, QtGui.QFont.Bold))
    painter.setPen(QtGui.QColor("#F8FAFC" if dark else "#0F172A"))
    painter.drawText(
        QtCore.QRectF(rect.x() + 36, rect.center().y() - 48, rect.width() - 72, 42),
        QtCore.Qt.AlignCenter,
        title or "Visual Canvas",
    )
    if subtitle:
        painter.setFont(QtGui.QFont(palette.ui_font, 14))
        painter.setPen(QtGui.QColor("#94A3B8" if dark else "#475569"))
        painter.drawText(
            QtCore.QRectF(rect.x() + 48, rect.center().y() + 4, rect.width() - 96, 68),
            QtCore.Qt.AlignHCenter | QtCore.Qt.TextWordWrap,
            subtitle,
        )
    return rect


def draw_spotlight_box(
    painter: Any,
    parent_rect: Any,
    spotlight: SpotlightCallout,
    alpha: float,
    palette: StudioThemePalette,
) -> None:
    """Draw a timed animated spotlight highlight box + clamped floating label pill."""
    from qtpy import QtCore, QtGui

    if alpha <= 0.01:
        return
    a = max(0.0, min(1.0, float(alpha)))
    rx = parent_rect.x() + spotlight.nx * parent_rect.width()
    ry = parent_rect.y() + spotlight.ny * parent_rect.height()
    rw = spotlight.nw * parent_rect.width()
    rh = spotlight.nh * parent_rect.height()
    box = QtCore.QRectF(rx, ry, rw, rh)

    col = QtGui.QColor(spotlight.accent or palette.accent)
    fill_col = QtGui.QColor(col)
    fill_col.setAlpha(int(22 * a))
    stroke_col = QtGui.QColor(col)
    stroke_col.setAlpha(int(245 * a))

    painter.setBrush(fill_col)
    painter.setPen(QtGui.QPen(stroke_col, 3.5))
    painter.drawRoundedRect(box.adjusted(-3, -3, 3, 3), 10, 10)

    if spotlight.label:
        painter.setFont(QtGui.QFont(palette.ui_font, 13, QtGui.QFont.Bold))
        fm = painter.fontMetrics()
        lw = float(fm.horizontalAdvance(spotlight.label) + 28)
        lh = 32.0
        tag_pos = spotlight.tag_pos
        if tag_pos == "top-right":
            lx, ly = box.right() - lw, ry - lh - 8
        elif tag_pos == "bottom-left":
            lx, ly = rx, box.bottom() + 8
        elif tag_pos == "bottom-right":
            lx, ly = box.right() - lw, box.bottom() + 8
        elif tag_pos == "inside-bottom-left":
            lx, ly = rx + 10, box.bottom() - lh - 10
        elif tag_pos == "inside-bottom-right":
            lx, ly = box.right() - lw - 10, box.bottom() - lh - 10
        elif tag_pos == "inside-top-right":
            lx, ly = box.right() - lw - 10, ry + 10
        else:
            lx, ly = rx, ry - lh - 8

        lx = max(parent_rect.x() + 8, min(lx, parent_rect.right() - lw - 8))
        ly = max(parent_rect.y() + 4, min(ly, parent_rect.bottom() - lh - 4))

        pill_bg = QtGui.QColor(spotlight.accent or palette.accent_dark)
        pill_bg.setAlpha(int(245 * a))
        painter.setBrush(pill_bg)
        painter.setPen(QtCore.Qt.NoPen)
        painter.drawRoundedRect(QtCore.QRectF(lx, ly, lw, lh), 8, 8)
        painter.setPen(QtGui.QColor(255, 255, 255, int(255 * a)))
        painter.drawText(
            QtCore.QRectF(lx, ly, lw, lh), QtCore.Qt.AlignCenter, spotlight.label
        )


def draw_side_callout_card(
    painter: Any,
    rect: Any,
    callout: SideCallout | None,
    palette: StudioThemePalette,
) -> None:
    from qtpy import QtCore, QtGui

    painter.setBrush(QtGui.QColor("#FFFFFF"))
    painter.setPen(QtGui.QPen(QtGui.QColor(palette.accent_border), 2))
    painter.drawRoundedRect(rect, 14, 14)

    painter.setBrush(QtGui.QColor(palette.accent))
    painter.setPen(QtCore.Qt.NoPen)
    painter.drawRoundedRect(QtCore.QRectF(rect.x(), rect.y(), rect.width(), 8), 4, 4)

    if callout is None:
        return

    y = rect.y() + 26
    if callout.kpi_big:
        painter.setFont(QtGui.QFont(palette.ui_font, 30, QtGui.QFont.Bold))
        painter.setPen(QtGui.QColor(palette.accent_dark))
        painter.drawText(
            QtCore.QRectF(rect.x() + 22, y, rect.width() - 44, 44),
            QtCore.Qt.AlignLeft,
            callout.kpi_big,
        )
        y += 42
        if callout.kpi_sub:
            painter.setFont(QtGui.QFont(palette.ui_font, 12, QtGui.QFont.DemiBold))
            painter.setPen(QtGui.QColor("#475569"))
            painter.drawText(
                QtCore.QRectF(rect.x() + 22, y, rect.width() - 44, 24),
                QtCore.Qt.AlignLeft,
                callout.kpi_sub,
            )
            y += 30
        painter.setPen(QtGui.QPen(QtGui.QColor("#E2E8F0"), 1.5))
        painter.drawLine(int(rect.x() + 22), int(y), int(rect.right() - 22), int(y))
        y += 18

    if callout.heading:
        painter.setFont(QtGui.QFont(palette.ui_font, 16, QtGui.QFont.Bold))
        painter.setPen(QtGui.QColor("#0F172A"))
        heading_r = QtCore.QRectF(rect.x() + 22, y, rect.width() - 44, 52)
        drawn_h = painter.boundingRect(
            heading_r, QtCore.Qt.AlignLeft | QtCore.Qt.TextWordWrap, callout.heading
        )
        painter.drawText(
            heading_r, QtCore.Qt.AlignLeft | QtCore.Qt.TextWordWrap, callout.heading
        )
        y += max(34.0, drawn_h.height() + 12.0)

    painter.setFont(QtGui.QFont(palette.ui_font, 13))
    for bullet in callout.bullets:
        if y > rect.bottom() - 36:
            break
        painter.setBrush(QtGui.QColor(palette.accent))
        painter.setPen(QtCore.Qt.NoPen)
        painter.drawEllipse(QtCore.QPointF(rect.x() + 30, y + 10), 4.5, 4.5)
        painter.setPen(QtGui.QColor("#334155"))
        br = QtCore.QRectF(rect.x() + 44, y - 2, rect.width() - 64, 128)
        drawn_br = painter.boundingRect(
            br, QtCore.Qt.AlignLeft | QtCore.Qt.TextWordWrap, bullet
        )
        painter.drawText(br, QtCore.Qt.AlignLeft | QtCore.Qt.TextWordWrap, bullet)
        y += max(28.0, drawn_br.height() + 14.0)


def draw_pipeline_strip(
    painter: Any,
    rect: Any,
    title: str,
    stages: Sequence[PipelineStage],
    palette: StudioThemePalette,
) -> None:
    from qtpy import QtCore, QtGui

    painter.setBrush(QtGui.QColor("#FFFFFF"))
    painter.setPen(QtGui.QPen(QtGui.QColor(palette.accent_border), 2))
    painter.drawRoundedRect(rect, 14, 14)

    if title:
        painter.setFont(QtGui.QFont(palette.ui_font, 17, QtGui.QFont.Bold))
        painter.setPen(QtGui.QColor("#0F172A"))
        painter.drawText(int(rect.x() + 24), int(rect.y() + 36), title)

    if not stages:
        return

    count = min(5, len(stages))
    gap = 40.0
    pad_x = 24.0
    sw = (rect.width() - 2 * pad_x - (count - 1) * gap) / count
    sy = rect.y() + (62.0 if title else 24.0)
    sh = max(84.0, rect.bottom() - sy - 24.0)

    for idx, st in enumerate(stages[:count]):
        sx = rect.x() + pad_x + idx * (sw + gap)
        sr = QtCore.QRectF(sx, sy, sw, sh)
        painter.setBrush(QtGui.QColor(palette.accent_soft_bg))
        painter.setPen(QtGui.QPen(QtGui.QColor(palette.accent), 2))
        painter.drawRoundedRect(sr, 12, 12)

        painter.setFont(QtGui.QFont(palette.ui_font, 15, QtGui.QFont.Bold))
        painter.setPen(QtGui.QColor(palette.accent_dark))
        painter.drawText(
            QtCore.QRectF(sx + 14, sy + 14, sw - 28, 30),
            QtCore.Qt.AlignLeft,
            st.title,
        )
        painter.setFont(QtGui.QFont(palette.ui_font, 13))
        painter.setPen(QtGui.QColor("#334155"))
        painter.drawText(
            QtCore.QRectF(sx + 14, sy + 48, sw - 28, sh - 58),
            QtCore.Qt.AlignLeft | QtCore.Qt.TextWordWrap,
            st.body,
        )
        if idx < count - 1:
            ax = sx + sw + 8
            ay = sy + sh * 0.5
            painter.setPen(QtGui.QPen(QtGui.QColor(palette.accent), 3.5))
            painter.drawLine(int(ax), int(ay), int(ax + gap - 16), int(ay))
            painter.drawLine(
                int(ax + gap - 24), int(ay - 7), int(ax + gap - 16), int(ay)
            )
            painter.drawLine(
                int(ax + gap - 24), int(ay + 7), int(ax + gap - 16), int(ay)
            )


def draw_comparison_panels(
    painter: Any,
    rect: Any,
    title: str,
    panels: Sequence[ComparisonPanel],
    local_t: float,
    progress: float,
    palette: StudioThemePalette,
) -> None:
    """Draw 1-3 side-by-side animated bar/phase panels with auto-measured label columns."""
    from qtpy import QtCore, QtGui

    painter.setBrush(QtGui.QColor("#FFFFFF"))
    painter.setPen(QtGui.QPen(QtGui.QColor(palette.accent_border), 2))
    painter.drawRoundedRect(rect, 14, 14)

    if title:
        painter.setFont(QtGui.QFont(palette.ui_font, 20, QtGui.QFont.Bold))
        painter.setPen(QtGui.QColor("#0F172A"))
        painter.drawText(int(rect.x() + 28), int(rect.y() + 42), title)

    if not panels:
        return

    count = min(3, len(panels))
    gap = 24.0
    pad_x = 28.0
    pw = (rect.width() - 2 * pad_x - (count - 1) * gap) / count
    py = rect.y() + (68.0 if title else 24.0)
    ph = max(120.0, rect.bottom() - py - 24.0)
    phase_shift = (max(0.0, float(local_t)) * 0.55) % 1.0

    label_font = QtGui.QFont(palette.mono_font, 12, QtGui.QFont.Bold)
    for idx, panel in enumerate(panels[:count]):
        px = rect.x() + pad_x + idx * (pw + gap)
        pr = QtCore.QRectF(px, py, pw, ph)
        active = panel.active_after_frac <= progress <= panel.active_before_frac
        col = panel.accent or palette.accent

        painter.setBrush(QtGui.QColor("#F8FAFC"))
        painter.setPen(
            QtGui.QPen(
                QtGui.QColor(col if active else "#CBD5E1"),
                3.0 if active else 1.5,
            )
        )
        painter.drawRoundedRect(pr, 12, 12)

        painter.setFont(QtGui.QFont(palette.ui_font, 16, QtGui.QFont.Bold))
        painter.setPen(QtGui.QColor(col))
        painter.drawText(int(pr.x() + 20), int(pr.y() + 34), panel.title)
        if panel.subtitle:
            painter.setFont(QtGui.QFont(palette.ui_font, 13, QtGui.QFont.DemiBold))
            painter.setPen(QtGui.QColor("#334155"))
            painter.drawText(int(pr.x() + 20), int(pr.y() + 60), panel.subtitle)

        if not panel.bars:
            continue

        painter.setFont(label_font)
        fm = painter.fontMetrics()
        max_lbl_w = max(
            (fm.horizontalAdvance(b.label) for b in panel.bars),
            default=90,
        )
        label_col_w = min(int(pw * 0.44), max(110, max_lbl_w + 18))
        track_x = pr.x() + 20 + label_col_w
        track_w = max(80.0, pr.right() - 20 - track_x)
        row_step = min(66.0, max(36.0, (pr.height() - 108.0) / max(1, len(panel.bars))))
        ly = pr.y() + 92.0

        for bar in panel.bars:
            painter.setFont(label_font)
            painter.setPen(QtGui.QColor("#475569"))
            painter.drawText(int(pr.x() + 20), int(ly + 22), bar.label)

            tr = QtCore.QRectF(track_x, ly + 4, track_w, 28)
            painter.setBrush(QtGui.QColor("#E2E8F0"))
            painter.setPen(QtCore.Qt.NoPen)
            painter.drawRoundedRect(tr, 6, 6)

            painter.save()
            clip = QtGui.QPainterPath()
            clip.addRoundedRect(tr, 6, 6)
            painter.setClipPath(clip)
            painter.setBrush(QtGui.QColor(col))
            if bar.animated:
                for rep in (-1, 0, 1):
                    bx = tr.x() + ((bar.phase_start + phase_shift + rep) * track_w)
                    painter.drawRoundedRect(
                        QtCore.QRectF(bx, tr.y(), bar.duty * track_w, tr.height()),
                        6,
                        6,
                    )
            else:
                bx = tr.x() + max(0.0, min(1.0, bar.phase_start)) * track_w
                bw = max(0.0, min(1.0, bar.duty)) * track_w
                painter.drawRoundedRect(
                    QtCore.QRectF(bx, tr.y(), bw, tr.height()), 6, 6
                )
            painter.restore()
            ly += row_step


def _draw_code_column(
    painter: Any,
    rect: Any,
    card: CodeCard | None,
    palette: StudioThemePalette,
    *,
    is_right: bool = False,
) -> None:
    from qtpy import QtCore, QtGui

    painter.setBrush(QtGui.QColor(255, 255, 255, 14))
    painter.setPen(QtGui.QPen(QtGui.QColor(palette.accent), 2))
    painter.drawRoundedRect(rect, 16, 16)
    if card is None:
        return

    painter.setFont(QtGui.QFont(palette.ui_font, 21, QtGui.QFont.Bold))
    painter.setPen(QtGui.QColor(palette.accent_light))
    painter.drawText(int(rect.x() + 26), int(rect.y() + 44), card.title)

    has_footer = bool(card.footer_title or card.footer_lines)
    code_h = 540.0 if has_footer else (rect.height() - 102.0)
    code_box = QtCore.QRectF(rect.x() + 26, rect.y() + 72, rect.width() - 52, code_h)
    painter.setBrush(QtGui.QColor("#0F172A"))
    painter.setPen(QtGui.QPen(QtGui.QColor("#334155"), 1.5))
    painter.drawRoundedRect(code_box, 12, 12)

    painter.setFont(QtGui.QFont(palette.mono_font, 12))
    painter.setPen(QtGui.QColor("#E2E8F0"))
    painter.drawText(
        code_box.adjusted(20, 18, -20, -18),
        QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop,
        card.code,
    )

    if has_footer:
        fb = QtCore.QRectF(
            rect.x() + 26,
            code_box.bottom() + 24,
            rect.width() - 52,
            max(120.0, rect.bottom() - (code_box.bottom() + 24) - 26),
        )
        accent_bg = QtGui.QColor(palette.accent)
        accent_bg.setAlpha(36)
        painter.setBrush(accent_bg)
        painter.setPen(QtGui.QPen(QtGui.QColor(palette.accent_light), 1.5))
        painter.drawRoundedRect(fb, 14, 14)

        if card.footer_title:
            painter.setFont(QtGui.QFont(palette.ui_font, 18, QtGui.QFont.Bold))
            painter.setPen(QtGui.QColor("#FFFFFF"))
            painter.drawText(int(fb.x() + 22), int(fb.y() + 40), card.footer_title)

        painter.setFont(
            QtGui.QFont(
                palette.mono_font if is_right else palette.ui_font,
                13 if is_right else 14,
            )
        )
        painter.setPen(QtGui.QColor(palette.accent_border if is_right else "#F1F5F9"))
        painter.drawText(
            QtCore.QRectF(fb.x() + 22, fb.y() + 62, fb.width() - 44, fb.height() - 74),
            QtCore.Qt.AlignLeft | QtCore.Qt.TextWordWrap,
            "\n".join(card.footer_lines),
        )


def _render_builtin_scene(ctx: SceneRenderContext, painter: Any) -> None:
    from qtpy import QtCore, QtGui

    sc = ctx.scene
    pal = ctx.palette
    dark = sc.effective_dark()

    draw_studio_background(painter, pal, dark=dark)

    if sc.layout == "hero_intro":
        draw_header_and_subtitle(
            painter,
            pal,
            step_badge="",
            title="",
            brand=ctx.spec.brand,
            subtitle_line=sc.subtitle,
            progress_frac=ctx.global_progress,
            dark=dark,
        )
        badge_txt = sc.badge or "ANNOLID STEP-BY-STEP TUTORIAL"
        painter.setFont(QtGui.QFont(pal.ui_font, 14, QtGui.QFont.Bold))
        fm_b = painter.fontMetrics()
        bw = max(280, fm_b.horizontalAdvance(badge_txt) + 64)
        painter.setBrush(QtGui.QColor(pal.accent))
        painter.setPen(QtCore.Qt.NoPen)
        painter.drawRoundedRect((CANVAS_W - bw) // 2, 70, bw, 42, 21, 21)
        painter.setPen(QtGui.QColor("#FFFFFF"))
        painter.drawText(
            QtCore.QRect((CANVAS_W - bw) // 2, 70, bw, 42),
            QtCore.Qt.AlignCenter,
            badge_txt,
        )

        painter.setFont(QtGui.QFont(pal.ui_font, 52, QtGui.QFont.Bold))
        painter.setPen(QtGui.QColor("#FFFFFF"))
        painter.drawText(
            QtCore.QRect(80, 128, CANVAS_W - 160, 82),
            QtCore.Qt.AlignCenter,
            sc.title or ctx.spec.title,
        )

        if sc.chapter_title and sc.chapter_title != sc.title:
            sub_banner = sc.chapter_title
        elif sc.side_callout and sc.side_callout.kpi_sub:
            sub_banner = sc.side_callout.kpi_sub
        else:
            sub_banner = sc.subtitle
        if sub_banner:
            painter.setFont(QtGui.QFont(pal.ui_font, 21, QtGui.QFont.Medium))
            painter.setPen(QtGui.QColor(pal.accent_border))
            painter.drawText(
                QtCore.QRect(110, 216, CANVAS_W - 220, 42),
                QtCore.Qt.AlignCenter,
                sub_banner,
            )

        # Up to 3 showcase media panels (or clean placeholder cards)
        if ctx.media:
            cards = ctx.media[:3]
            count = len(cards)
            gap = 28.0
            total_w = 1736.0
            cw = (total_w - (count - 1) * gap) / count
            ch = 356.0
            start_x = (CANVAS_W - total_w) * 0.5
            for idx, item in enumerate(cards):
                cx = start_x + idx * (cw + gap)
                cy = 294.0
                if item.asset.label:
                    painter.setBrush(QtGui.QColor(pal.accent))
                    painter.setPen(QtCore.Qt.NoPen)
                    painter.drawRoundedRect(QtCore.QRectF(cx, cy, cw, 34), 8, 8)
                    painter.setFont(QtGui.QFont(pal.ui_font, 14, QtGui.QFont.Bold))
                    painter.setPen(QtGui.QColor("#FFFFFF"))
                    painter.drawText(
                        QtCore.QRectF(cx + 14, cy, cw - 28, 34),
                        QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                        item.asset.label,
                    )
                    img_r = QtCore.QRectF(cx, cy + 38, cw, ch - 38)
                else:
                    img_r = QtCore.QRectF(cx, cy, cw, ch)
                draw_card_image(
                    painter,
                    item.frame_at(ctx.local_t),
                    img_r,
                    radius=14,
                    cover=(item.asset.fit != "contain" or len(cards) >= 2),
                )
        else:
            draw_placeholder_card(
                painter,
                QtCore.QRectF(192, 294, 1536, 356),
                sc.title or ctx.spec.title,
                "Add 1–3 media screenshots, frame sequences, or video clips in storyboard media[]",
                pal,
                dark=True,
            )

        if sc.highlights:
            hl_items = sc.highlights[:4]
            count = len(hl_items)
            gap = 28.0
            pw = min(370.0, (1540.0 - (count - 1) * gap) / count)
            total_w = count * pw + (count - 1) * gap
            start_x = (CANVAS_W - total_w) * 0.5
            for idx, hm in enumerate(hl_items):
                px = start_x + idx * (pw + gap)
                pr = QtCore.QRectF(px, 690, pw, 110)
                painter.setBrush(QtGui.QColor(255, 255, 255, 16))
                painter.setPen(QtGui.QPen(QtGui.QColor(pal.accent_light), 1.5))
                painter.drawRoundedRect(pr, 14, 14)
                painter.setFont(QtGui.QFont(pal.ui_font, 24, QtGui.QFont.Bold))
                painter.setPen(QtGui.QColor("#FFFFFF"))
                painter.drawText(
                    QtCore.QRectF(px + 12, 706, pw - 24, 38),
                    QtCore.Qt.AlignCenter,
                    hm.title,
                )
                painter.setFont(QtGui.QFont(pal.ui_font, 14))
                painter.setPen(QtGui.QColor(pal.accent_border))
                painter.drawText(
                    QtCore.QRectF(px + 12, 748, pw - 24, 34),
                    QtCore.Qt.AlignCenter,
                    hm.subtitle,
                )
        return

    if sc.layout == "code_and_cli_outro":
        draw_header_and_subtitle(
            painter,
            pal,
            step_badge=sc.badge or "AUTOMATION & NEXT STEPS",
            title=sc.title or "Automate in Python & CLI",
            brand=ctx.spec.brand,
            subtitle_line=sc.subtitle,
            progress_frac=ctx.global_progress,
            dark=dark,
        )
        _draw_code_column(
            painter, QtCore.QRectF(48, 86, 900, 882), sc.left_code, pal, is_right=False
        )
        _draw_code_column(
            painter, QtCore.QRectF(972, 86, 900, 882), sc.right_code, pal, is_right=True
        )
        return

    # Standard studio chrome for scenes 2..N-1
    draw_header_and_subtitle(
        painter,
        pal,
        step_badge=sc.badge or f"STEP {ctx.scene_index + 1}",
        title=sc.title or ctx.spec.title,
        brand=ctx.spec.brand,
        subtitle_line=sc.subtitle,
        progress_frac=ctx.global_progress,
        dark=dark,
    )

    main_rect = ctx.main_rect
    side_rect = ctx.side_rect

    if sc.layout == "full_media":
        full_rect = QtCore.QRectF(48, 82, CANVAS_W - 96, 892)
        if ctx.media:
            item = ctx.media[0]
            drawn = draw_card_image(
                painter,
                item.frame_at(ctx.local_t),
                full_rect,
                radius=14,
                cover=(item.asset.fit == "cover"),
            )
            if item.asset.label:
                draw_corner_pill(
                    painter,
                    drawn.x() + 18,
                    drawn.y() + 16,
                    item.asset.label,
                    pal,
                    max_width=drawn.width() - 36,
                )
            for sp in sc.spotlights:
                a = compute_spotlight_alpha(
                    ctx.scene_progress, sp.start_frac, sp.end_frac, sp.fade_frac
                )
                draw_spotlight_box(painter, drawn, sp, a, pal)
        else:
            draw_placeholder_card(
                painter, full_rect, sc.title, sc.subtitle, pal, dark=dark
            )
        return

    if sc.layout == "dual_media_stack":
        if len(ctx.media) >= 3:
            # 2-up top row + wide bottom card (e.g., FlyBody walking/flight + Connectome)
            top_left = QtCore.QRectF(48, 82, 634, 345)
            top_right = QtCore.QRectF(704, 82, 634, 345)
            bot_r = QtCore.QRectF(48, 446, 1290, 528)
            for rect_c, item in [
                (top_left, ctx.media[0]),
                (top_right, ctx.media[1]),
                (bot_r, ctx.media[2]),
            ]:
                drawn = draw_card_image(
                    painter,
                    item.frame_at(ctx.local_t),
                    rect_c,
                    radius=12,
                    cover=(item.asset.fit == "cover"),
                )
                if item.asset.label:
                    draw_corner_pill(
                        painter,
                        drawn.x() + 16,
                        drawn.y() + 14,
                        item.asset.label,
                        pal,
                        max_width=drawn.width() - 32,
                    )
        else:
            top_c = QtCore.QRectF(48, 82, 1290, 440)
            bot_c = QtCore.QRectF(48, 540, 1290, 434)
            for idx, rect_c in enumerate((top_c, bot_c)):
                if idx < len(ctx.media):
                    item = ctx.media[idx]
                    drawn = draw_card_image(
                        painter,
                        item.frame_at(ctx.local_t),
                        rect_c,
                        radius=14,
                        cover=(item.asset.fit == "cover"),
                    )
                    if item.asset.label:
                        draw_corner_pill(
                            painter,
                            drawn.x() + 18,
                            drawn.y() + 16,
                            item.asset.label,
                            pal,
                            max_width=drawn.width() - 36,
                        )
                else:
                    draw_placeholder_card(
                        painter,
                        rect_c,
                        f"Media Slot {idx + 1}",
                        "Attach an image, frame folder, or clip in scene.media",
                        pal,
                        dark=dark,
                    )
        draw_side_callout_card(painter, side_rect, sc.side_callout, pal)
        return

    if sc.layout == "triptych_showcase":
        cw, ch, gap = 418.0, 390.0, 18.0
        for idx in range(3):
            x = 48.0 + idx * (cw + gap)
            card = QtCore.QRectF(x, 82, cw, ch)
            painter.setBrush(QtGui.QColor("#FFFFFF"))
            painter.setPen(QtGui.QPen(QtGui.QColor(pal.accent_border), 2))
            painter.drawRoundedRect(card, 14, 14)

            lbl = (
                ctx.media[idx].asset.label
                if idx < len(ctx.media) and ctx.media[idx].asset.label
                else f"Panel {idx + 1}"
            )
            painter.setBrush(QtGui.QColor(pal.accent))
            painter.setPen(QtCore.Qt.NoPen)
            painter.drawRoundedRect(QtCore.QRectF(x, 82, cw, 38), 12, 12)
            painter.setFont(QtGui.QFont(pal.ui_font, 14, QtGui.QFont.Bold))
            painter.setPen(QtGui.QColor("#FFFFFF"))
            painter.drawText(
                QtCore.QRectF(x + 10, 82, cw - 20, 38), QtCore.Qt.AlignCenter, lbl
            )
            inner_r = QtCore.QRectF(x + 10, 128, cw - 20, ch - 56)
            if idx < len(ctx.media):
                draw_card_image(
                    painter,
                    ctx.media[idx].frame_at(ctx.local_t),
                    inner_r,
                    radius=10,
                    cover=(ctx.media[idx].asset.fit != "contain"),
                )
            else:
                draw_placeholder_card(painter, inner_r, lbl, "", pal, dark=dark)

        bot_r = QtCore.QRectF(48, 494, 1290, 480)
        if sc.comparison_panels:
            draw_comparison_panels(
                painter,
                bot_r,
                sc.comparison_title or sc.title,
                sc.comparison_panels,
                ctx.local_t,
                ctx.scene_progress,
                pal,
            )
        elif sc.pipeline_stages:
            draw_pipeline_strip(
                painter, bot_r, sc.pipeline_title or sc.title, sc.pipeline_stages, pal
            )
        elif len(ctx.media) >= 4:
            draw_card_image(
                painter,
                ctx.media[3].frame_at(ctx.local_t),
                bot_r,
                radius=14,
                cover=(ctx.media[3].asset.fit == "cover"),
            )
        else:
            draw_placeholder_card(
                painter,
                bot_r,
                sc.comparison_title or "Comparison / Analysis Area",
                "Optional: configure comparison_panels, pipeline_stages, or a 4th media item",
                pal,
                dark=dark,
            )
        draw_side_callout_card(painter, side_rect, sc.side_callout, pal)
        return

    if sc.layout == "pipeline_with_media":
        pipe_r = QtCore.QRectF(48, 82, 1290, 224)
        draw_pipeline_strip(
            painter, pipe_r, sc.pipeline_title or sc.title, sc.pipeline_stages, pal
        )
        media_r = QtCore.QRectF(48, 326, 1290, 648)
        if ctx.media:
            item = ctx.media[0]
            drawn = draw_card_image(
                painter,
                item.frame_at(ctx.local_t),
                media_r,
                radius=14,
                cover=(item.asset.fit == "cover"),
            )
            if item.asset.label:
                draw_corner_pill(
                    painter,
                    drawn.x() + 18,
                    drawn.y() + 16,
                    item.asset.label,
                    pal,
                    max_width=drawn.width() - 36,
                )
            for sp in sc.spotlights:
                a = compute_spotlight_alpha(
                    ctx.scene_progress, sp.start_frac, sp.end_frac, sp.fade_frac
                )
                draw_spotlight_box(painter, drawn, sp, a, pal)
        else:
            draw_placeholder_card(
                painter,
                media_r,
                sc.title,
                "Optional: attach a GUI dialog screenshot or video clip in scene.media[0]",
                pal,
                dark=dark,
            )
        draw_side_callout_card(painter, side_rect, sc.side_callout, pal)
        return

    # Default: "spotlight_walkthrough"
    if ctx.media:
        item = ctx.media[0]
        drawn = draw_card_image(
            painter,
            item.frame_at(ctx.local_t),
            main_rect,
            radius=14,
            cover=(item.asset.fit == "cover"),
        )
        if item.asset.label:
            draw_corner_pill(
                painter,
                drawn.x() + 18,
                drawn.y() + 16,
                item.asset.label,
                pal,
                max_width=drawn.width() - 36,
            )
        for sp in sc.spotlights:
            a = compute_spotlight_alpha(
                ctx.scene_progress, sp.start_frac, sp.end_frac, sp.fade_frac
            )
            draw_spotlight_box(painter, drawn, sp, a, pal)
    else:
        draw_placeholder_card(
            painter,
            main_rect,
            sc.title,
            "Attach a GUI screenshot, frame sequence, or video clip in scene.media[0]",
            pal,
            dark=dark,
        )
    draw_side_callout_card(painter, side_rect, sc.side_callout, pal)


def compose_tutorial_video(
    spec: TutorialVideoSpec,
    timings: Sequence[tuple[float, float]],
    master_audio_path: str | Path,
    out_dir: str | Path,
    *,
    base_dir: Path | None = None,
    scene_hook: SceneHook | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> ComposeResult:
    """Render every frame of ``spec`` offscreen with Qt and encode MP4 via FFmpeg."""
    if len(timings) != len(spec.scenes):
        raise ValueError(
            f"Timings length ({len(timings)}) does not match scenes length ({len(spec.scenes)})."
        )
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "ffmpeg binary not found on PATH; install FFmpeg to compose tutorial videos."
        )

    audio_file = Path(master_audio_path).expanduser().resolve()
    if not audio_file.is_file():
        raise FileNotFoundError(f"Master audio file not found: {audio_file}")

    _ensure_offscreen_qt_app()
    from qtpy import QtCore, QtGui

    out_root = Path(out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    qa_dir = out_root / "qa_stills"
    qa_dir.mkdir(parents=True, exist_ok=True)

    video_path = out_root / sanitize_output_filename(spec.output_filename)
    thumb_path = out_root / "thumbnail.jpg"
    palette = get_theme_palette(spec.theme)

    # Preload media assets per scene.
    scene_media: list[list[LoadedMedia]] = []
    for scene in spec.scenes:
        loaded = [_load_media_asset(m, base_dir=base_dir) for m in scene.media]
        scene_media.append(loaded)

    total_dur = max(0.5, float(timings[-1][1]))
    fps = int(spec.fps)
    w, h = int(spec.width), int(spec.height)
    total_frames = max(1, int(math.ceil(total_dur * fps)))
    scale_x = w / float(CANVAS_W)
    scale_y = h / float(CANVAS_H)

    tmp_video_path = video_path.with_name(f".{video_path.stem}.part{video_path.suffix}")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "warning",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgra",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-i",
        str(audio_file),
        "-c:v",
        "libx264",
        "-preset",
        str(spec.preset or "medium"),
        "-crf",
        str(int(spec.crf)),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        "-shortest",
        str(tmp_video_path),
    ]
    stderr_file = tempfile.TemporaryFile(mode="w+b")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=stderr_file,
    )
    assert proc.stdin is not None

    frame_img = QtGui.QImage(w, h, QtGui.QImage.Format_ARGB32)
    prev_img = QtGui.QImage(w, h, QtGui.QImage.Format_ARGB32)
    main_rect = QtCore.QRectF(48, 76, 1290, 904)
    side_rect = QtCore.QRectF(1366, 76, 506, 904)

    qa_targets: dict[int, Path] = {}
    for i, (sc, (t0, t1)) in enumerate(zip(spec.scenes, timings), start=1):
        mid_fi = min(total_frames - 1, max(0, int(round(((t0 + t1) * 0.5) * fps))))
        qa_targets[mid_fi] = qa_dir / f"qa_{i:02d}_{sc.id}.jpg"
    thumb_frame = min(
        total_frames - 1, max(0, int(round(min(3.5, timings[0][1] * 0.5) * fps)))
    )
    saved_qa: list[Path] = []
    fade_s = max(0.0, float(spec.fade_s))

    def _paint_scene(
        s_idx: int, local_t: float, scene_dur: float, global_t: float, painter: Any
    ) -> None:
        painter.save()
        if abs(scale_x - 1.0) > 1e-6 or abs(scale_y - 1.0) > 1e-6:
            painter.scale(scale_x, scale_y)
        ctx = SceneRenderContext(
            spec=spec,
            scene=spec.scenes[s_idx],
            scene_index=s_idx,
            local_t=local_t,
            scene_duration_s=scene_dur,
            global_t=global_t,
            total_duration_s=total_dur,
            scene_progress=max(0.0, min(1.0, local_t / max(0.001, scene_dur))),
            global_progress=max(0.0, min(1.0, global_t / max(0.001, total_dur))),
            palette=palette,
            media=scene_media[s_idx],
            main_rect=main_rect,
            side_rect=side_rect,
        )
        handled = False
        if scene_hook is not None:
            handled = bool(scene_hook(ctx, painter))
        if not handled:
            _render_builtin_scene(ctx, painter)
        painter.restore()

    write_error: Exception | None = None
    try:
        report_every = max(1, fps * 10)
        for fi in range(total_frames):
            t_global = fi / float(fps)
            s_idx = len(spec.scenes) - 1
            for i, (t0, t1) in enumerate(timings):
                if t0 <= t_global < t1:
                    s_idx = i
                    break
            t0, t1 = timings[s_idx]
            local_t = t_global - t0
            scene_dur = max(0.001, t1 - t0)

            painter = QtGui.QPainter(frame_img)
            try:
                painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
                painter.setRenderHint(QtGui.QPainter.TextAntialiasing, True)
                _paint_scene(s_idx, local_t, scene_dur, t_global, painter)

                if fade_s > 0.0 and s_idx > 0 and local_t < fade_s:
                    pt0, pt1 = timings[s_idx - 1]
                    p_prev = QtGui.QPainter(prev_img)
                    try:
                        p_prev.setRenderHint(QtGui.QPainter.Antialiasing, True)
                        p_prev.setRenderHint(QtGui.QPainter.TextAntialiasing, True)
                        _paint_scene(
                            s_idx - 1,
                            pt1 - pt0,
                            max(0.001, pt1 - pt0),
                            t_global,
                            p_prev,
                        )
                    finally:
                        p_prev.end()
                    painter.setOpacity(1.0 - ease_in_out(local_t / fade_s))
                    painter.drawImage(0, 0, prev_img)
                    painter.setOpacity(1.0)

                if t_global < 0.35:
                    painter.fillRect(
                        0,
                        0,
                        w,
                        h,
                        QtGui.QColor(11, 22, 34, int(255 * (1.0 - t_global / 0.35))),
                    )
                elif (total_dur - t_global) < 0.45:
                    painter.fillRect(
                        0,
                        0,
                        w,
                        h,
                        QtGui.QColor(
                            11,
                            22,
                            34,
                            int(255 * (1.0 - max(0.0, total_dur - t_global) / 0.45)),
                        ),
                    )
            finally:
                painter.end()

            if fi == thumb_frame:
                thumb = frame_img.scaled(
                    1280,
                    720,
                    QtCore.Qt.IgnoreAspectRatio,
                    QtCore.Qt.SmoothTransformation,
                )
                thumb.save(str(thumb_path), "JPG", 92)
            if fi in qa_targets:
                qa_path = qa_targets[fi]
                frame_img.save(str(qa_path), "JPG", 90)
                saved_qa.append(qa_path)

            ptr = frame_img.constBits()
            buf = memoryview(ptr).cast("B")[: w * h * 4]
            proc.stdin.write(buf)

            if progress_callback and (fi % report_every == 0 or fi == total_frames - 1):
                progress_callback(
                    fi + 1,
                    total_frames,
                    f"Rendered frame {fi + 1}/{total_frames}",
                )
    except Exception as exc:
        write_error = exc
    finally:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            proc.stdin = None

    timeout_s = max(120, int(total_dur * 6))
    try:
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            tmp_video_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"FFmpeg timed out after {timeout_s}s encoding {video_path}."
            ) from write_error

        stderr_file.seek(0)
        stderr_bytes = stderr_file.read()
    finally:
        stderr_file.close()

    if write_error is not None:
        tmp_video_path.unlink(missing_ok=True)
        stderr_txt = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"Failed while piping video frames to FFmpeg: {write_error}"
            + (f"\nFFmpeg stderr:\n{stderr_txt}" if stderr_txt else "")
        ) from write_error

    if proc.returncode != 0:
        tmp_video_path.unlink(missing_ok=True)
        stderr_txt = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"FFmpeg exited with code {proc.returncode} while encoding {video_path}."
            + (f"\n{stderr_txt}" if stderr_txt else "")
        )

    os.replace(tmp_video_path, video_path)

    return ComposeResult(
        video_path=video_path,
        thumbnail_path=thumb_path,
        qa_stills=saved_qa,
        total_frames=total_frames,
        duration_s=round(total_dur, 2),
        size_bytes=video_path.stat().st_size,
    )


def capture_qt_widget_png(
    widget_factory: Callable[[], Any],
    out_path: str | Path,
    *,
    width: int | None = None,
    height: int | None = None,
    isolate_home: bool = True,
) -> Path:
    """Capture a crisp headless PNG screenshot of any Qt widget/dialog.

    When ``isolate_home=True`` (default), temporarily redirects ``HOME`` into a
    scratch directory during widget creation so settings under ``~/.annolid``
    are never touched or leaked into tutorial captures.
    """
    _ensure_offscreen_qt_app()
    from qtpy import QtWidgets

    dst = Path(out_path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    old_home = os.environ.get("HOME")
    tmp_ctx = (
        tempfile.TemporaryDirectory(prefix="annolid_capture_") if isolate_home else None
    )
    widget = None
    try:
        if tmp_ctx is not None:
            os.environ["HOME"] = tmp_ctx.name
        widget = widget_factory()
        if width is not None and height is not None:
            widget.resize(int(width), int(height))
        widget.show()
        QtWidgets.QApplication.processEvents()
        pixmap = widget.grab()
        if not pixmap.save(str(dst), "PNG"):
            raise RuntimeError(f"Failed to save Qt widget screenshot to {dst}")
        return dst
    finally:
        if widget is not None:
            try:
                widget.close()
                widget.deleteLater()
                QtWidgets.QApplication.processEvents()
            except (RuntimeError, AttributeError, TypeError):
                logger.debug(
                    "Failed to clean up captured Qt widget",
                    exc_info=True,
                )
        if tmp_ctx is not None:
            if old_home is None:
                os.environ.pop("HOME", None)
            else:
                os.environ["HOME"] = old_home
            tmp_ctx.cleanup()


__all__ = (
    "CANVAS_H",
    "CANVAS_W",
    "ComposeResult",
    "LoadedMedia",
    "SceneHook",
    "SceneRenderContext",
    "StudioThemePalette",
    "THEMES",
    "capture_qt_widget_png",
    "compose_tutorial_video",
    "compute_spotlight_alpha",
    "draw_card_image",
    "draw_comparison_panels",
    "draw_corner_pill",
    "draw_header_and_subtitle",
    "draw_pipeline_strip",
    "draw_placeholder_card",
    "draw_side_callout_card",
    "draw_spotlight_box",
    "draw_studio_background",
    "ease_in_out",
    "ease_out",
    "get_theme_palette",
)
