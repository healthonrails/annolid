"""Native Qt (QPainter + QImage) interactive waveform and spectrogram canvas.

Zero dependency on `matplotlib` — works identically across full installs, lean
`annolid[gui]` installs, and frozen desktop bundles with sub-millisecond
playhead/crosshair repaints and pixel-aligned waveform + spectrogram panes.
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from annolid.services.audio_analysis import (
    AudioSegmentAnnotation,
    SpectrogramConfig,
    SpectrogramResult,
    compute_spectrogram,
    downsample_waveform_bins,
    format_frequency,
    format_time_short,
)

# Perceptual colormap keyframe stops: (t in [0, 1], R, G, B in [0, 255])
_COLORMAP_STOPS = {
    "inferno": (
        (0.00, 0, 0, 4),
        (0.14, 31, 12, 72),
        (0.28, 85, 15, 109),
        (0.43, 136, 34, 106),
        (0.57, 186, 54, 85),
        (0.71, 227, 89, 51),
        (0.86, 249, 149, 10),
        (1.00, 252, 255, 164),
    ),
    "viridis": (
        (0.00, 68, 1, 84),
        (0.17, 71, 45, 123),
        (0.33, 59, 82, 139),
        (0.50, 33, 145, 140),
        (0.67, 53, 183, 121),
        (0.83, 144, 215, 67),
        (1.00, 253, 231, 37),
    ),
    "magma": (
        (0.00, 0, 0, 4),
        (0.17, 28, 16, 68),
        (0.33, 79, 18, 123),
        (0.50, 129, 37, 129),
        (0.67, 181, 54, 122),
        (0.83, 229, 89, 100),
        (0.92, 251, 159, 109),
        (1.00, 252, 253, 191),
    ),
    "plasma": (
        (0.00, 13, 8, 135),
        (0.17, 75, 3, 161),
        (0.33, 125, 3, 168),
        (0.50, 168, 34, 150),
        (0.67, 203, 70, 121),
        (0.83, 237, 121, 83),
        (0.92, 251, 179, 46),
        (1.00, 240, 249, 33),
    ),
    "gray": (
        (0.00, 0, 0, 0),
        (1.00, 255, 255, 255),
    ),
    "gray_r": (
        (0.00, 255, 255, 255),
        (1.00, 0, 0, 0),
    ),
}

COLORMAP_NAMES: Tuple[str, ...] = tuple(_COLORMAP_STOPS.keys())

_SEGMENT_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (34, 197, 94),  # green
    (56, 189, 248),  # sky
    (168, 85, 247),  # violet
    (244, 114, 182),  # pink
    (250, 204, 21),  # yellow
    (45, 212, 191),  # teal
)


@lru_cache(maxsize=16)
def build_colormap_lut(name: str = "inferno") -> np.ndarray:
    """Return a cached ``(256, 3)`` uint8 RGB lookup table for ``name``."""
    key = str(name or "inferno").strip().lower()
    stops = _COLORMAP_STOPS.get(key, _COLORMAP_STOPS["inferno"])
    ts = np.asarray([s[0] for s in stops], dtype=np.float64)
    grid = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    lut = np.empty((256, 3), dtype=np.uint8)
    for ch in range(3):
        vals = np.asarray([s[ch + 1] for s in stops], dtype=np.float64)
        lut[:, ch] = np.clip(np.round(np.interp(grid, ts, vals)), 0, 255).astype(
            np.uint8
        )
    return lut


def spectrogram_to_qimage(
    spec: SpectrogramResult,
    *,
    colormap: str = "inferno",
) -> QtGui.QImage:
    """Convert a ``SpectrogramResult`` into an owned RGB888 ``QImage`` (high-freq top)."""
    db = spec.power_db
    if db.ndim != 2 or db.size == 0:
        return QtGui.QImage()
    span = max(1e-6, float(spec.db_max) - float(spec.db_min))
    norm = np.clip((db - np.float32(spec.db_min)) / np.float32(span), 0.0, 1.0)
    idx = np.round(norm * 255.0).astype(np.uint8)
    # Flip vertically so low frequencies sit at the bottom and Nyquist at the top.
    idx = idx[::-1, :]
    lut = build_colormap_lut(colormap)
    rgb = np.ascontiguousarray(lut[idx])
    h, w, _ = rgb.shape
    qimg = QtGui.QImage(
        rgb.data,
        int(w),
        int(h),
        int(w * 3),
        QtGui.QImage.Format_RGB888,
    )
    return qimg.copy()


def _segment_rgb(label: str, index: int) -> Tuple[int, int, int]:
    """Stable color per segment label."""
    if label:
        h = sum((i + 1) * ord(ch) for i, ch in enumerate(label))
        return _SEGMENT_COLORS[h % len(_SEGMENT_COLORS)]
    return _SEGMENT_COLORS[index % len(_SEGMENT_COLORS)]


def _event_pos(event) -> QtCore.QPointF:
    pos_fn = getattr(event, "position", None)
    if callable(pos_fn):
        return QtCore.QPointF(pos_fn())
    return QtCore.QPointF(event.pos())


def _nice_tick_step(span: float, target_ticks: int = 6) -> float:
    if span <= 0.0 or not math.isfinite(span):
        return 1.0
    raw = span / max(1.0, float(target_ticks))
    exp = math.floor(math.log10(raw))
    base = 10.0**exp
    frac = raw / base
    if frac <= 1.5:
        nice = 1.0
    elif frac <= 3.0:
        nice = 2.0
    elif frac <= 7.0:
        nice = 5.0
    else:
        nice = 10.0
    return nice * base


class _BaseAudioPlotPane(QtWidgets.QWidget):
    """Shared coordinate mapping, selection handles, zoom/pan, and crosshair logic."""

    LEFT_PAD = 62.0
    RIGHT_PAD = 52.0
    TOP_PAD = 18.0
    BOTTOM_PAD = 20.0
    HANDLE_HIT_PX = 8.0
    DRAG_THRESHOLD_PX = 4.0

    def __init__(self, owner: "AudioAnalysisCanvas", parent=None) -> None:
        super().__init__(parent)
        self._owner = owner
        self.setMouseTracking(True)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )
        self._drag_mode: Optional[str] = None
        self._press_pos: Optional[QtCore.QPointF] = None
        self._press_time_s: Optional[float] = None
        self._press_modifiers: QtCore.Qt.KeyboardModifiers = QtCore.Qt.NoModifier
        self._pan_anchor_view: Optional[Tuple[float, float]] = None
        self._hover_pos: Optional[QtCore.QPointF] = None

    def _is_dark_theme(self) -> bool:
        bg = self.palette().color(QtGui.QPalette.Window)
        return bg.lightness() < 128

    def _plot_rect(self) -> QtCore.QRectF:
        return QtCore.QRectF(
            self.LEFT_PAD,
            self.TOP_PAD,
            max(20.0, float(self.width()) - self.LEFT_PAD - self.RIGHT_PAD),
            max(20.0, float(self.height()) - self.TOP_PAD - self.BOTTOM_PAD),
        )

    def _time_to_x(self, time_s: float, rect: Optional[QtCore.QRectF] = None) -> float:
        r = rect if rect is not None else self._plot_rect()
        v0, v1 = self._owner.view_range
        span = max(1e-9, v1 - v0)
        return r.left() + ((float(time_s) - v0) / span) * r.width()

    def _x_to_time(self, x_px: float, rect: Optional[QtCore.QRectF] = None) -> float:
        r = rect if rect is not None else self._plot_rect()
        v0, v1 = self._owner.view_range
        frac = max(0.0, min(1.0, (float(x_px) - r.left()) / max(1.0, r.width())))
        t = v0 + frac * (v1 - v0)
        return max(0.0, min(t, self._owner.duration_sec))

    def _hit_selection_edge(self, pos: QtCore.QPointF) -> Optional[str]:
        sel = self._owner.selection
        if not sel:
            return None
        r = self._plot_rect()
        if not r.adjusted(-self.HANDLE_HIT_PX, 0, self.HANDLE_HIT_PX, 0).contains(pos):
            return None
        x0 = self._time_to_x(sel[0], r)
        x1 = self._time_to_x(sel[1], r)
        d0 = abs(pos.x() - x0)
        d1 = abs(pos.x() - x1)
        if d0 <= self.HANDLE_HIT_PX and d0 <= d1:
            return "resize_left"
        if d1 <= self.HANDLE_HIT_PX:
            return "resize_right"
        return None

    def _segment_index_at_time(self, time_s: float) -> int:
        best_idx = -1
        best_dur = float("inf")
        for idx, seg in enumerate(self._owner.segments):
            if seg.start_s <= time_s <= seg.end_s:
                dur = seg.duration_s
                if dur < best_dur:
                    best_dur = dur
                    best_idx = idx
        return best_idx

    def _draw_segments_overlay(
        self,
        painter: QtGui.QPainter,
        rect: QtCore.QRectF,
        *,
        draw_labels: bool,
    ) -> None:
        v0, v1 = self._owner.view_range
        selected_idx = self._owner.selected_segment_index
        for idx, seg in enumerate(self._owner.segments):
            if seg.end_s <= v0 or seg.start_s >= v1:
                continue
            x0 = self._time_to_x(max(v0, seg.start_s), rect)
            x1 = self._time_to_x(min(v1, seg.end_s), rect)
            w = max(2.0, x1 - x0)
            r_col, g_col, b_col = _segment_rgb(seg.label, idx)
            is_sel = idx == selected_idx
            fill_alpha = 68 if is_sel else 36
            painter.fillRect(
                QtCore.QRectF(x0, rect.top(), w, rect.height()),
                QtGui.QColor(r_col, g_col, b_col, fill_alpha),
            )
            border_pen = QtGui.QPen(
                QtGui.QColor(r_col, g_col, b_col, 230 if is_sel else 145),
                1.6 if is_sel else 1.0,
            )
            painter.setPen(border_pen)
            painter.drawLine(
                QtCore.QPointF(x0, rect.top()), QtCore.QPointF(x0, rect.bottom())
            )
            painter.drawLine(
                QtCore.QPointF(x1, rect.top()), QtCore.QPointF(x1, rect.bottom())
            )
            if draw_labels and w >= 20.0:
                chip_h = 15.0
                chip_rect = QtCore.QRectF(
                    x0 + 2.0,
                    rect.top() + 2.0,
                    min(max(24.0, w - 4.0), 140.0),
                    chip_h,
                )
                painter.fillRect(
                    chip_rect, QtGui.QColor(r_col, g_col, b_col, 210 if is_sel else 165)
                )
                painter.setPen(QtGui.QColor("#0f172a"))
                font = painter.font()
                font.setPointSize(8)
                font.setBold(is_sel)
                painter.setFont(font)
                elided = painter.fontMetrics().elidedText(
                    seg.label or "segment",
                    QtCore.Qt.ElideRight,
                    int(chip_rect.width() - 4.0),
                )
                painter.drawText(
                    chip_rect.adjusted(2, 0, -2, 0),
                    QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                    elided,
                )

    def _draw_selection_overlay(
        self, painter: QtGui.QPainter, rect: QtCore.QRectF
    ) -> None:
        sel = self._owner.selection
        if not sel or sel[1] <= sel[0]:
            return
        v0, v1 = self._owner.view_range
        if sel[1] < v0 or sel[0] > v1:
            return
        x0 = self._time_to_x(max(v0, sel[0]), rect)
        x1 = self._time_to_x(min(v1, sel[1]), rect)
        sel_rect = QtCore.QRectF(x0, rect.top(), max(1.5, x1 - x0), rect.height())
        painter.fillRect(sel_rect, QtGui.QColor(245, 158, 11, 52))

        handle_pen = QtGui.QPen(QtGui.QColor(245, 158, 11, 235), 2.0)
        painter.setPen(handle_pen)
        if v0 <= sel[0] <= v1:
            hx0 = self._time_to_x(sel[0], rect)
            painter.drawLine(
                QtCore.QPointF(hx0, rect.top()), QtCore.QPointF(hx0, rect.bottom())
            )
            painter.fillRect(
                QtCore.QRectF(hx0 - 3.0, rect.center().y() - 9.0, 6.0, 18.0),
                QtGui.QColor(245, 158, 11, 235),
            )
        if v0 <= sel[1] <= v1:
            hx1 = self._time_to_x(sel[1], rect)
            painter.drawLine(
                QtCore.QPointF(hx1, rect.top()), QtCore.QPointF(hx1, rect.bottom())
            )
            painter.fillRect(
                QtCore.QRectF(hx1 - 3.0, rect.center().y() - 9.0, 6.0, 18.0),
                QtGui.QColor(245, 158, 11, 235),
            )

    def _draw_playhead(self, painter: QtGui.QPainter, rect: QtCore.QRectF) -> None:
        t = self._owner.playhead_time
        if t is None:
            return
        v0, v1 = self._owner.view_range
        if t < v0 or t > v1:
            return
        px = self._time_to_x(t, rect)
        painter.setPen(QtGui.QPen(QtGui.QColor("#ef4444"), 1.8))
        painter.drawLine(
            QtCore.QPointF(px, rect.top()), QtCore.QPointF(px, rect.bottom())
        )
        tri = QtGui.QPolygonF(
            [
                QtCore.QPointF(px - 5.0, rect.top()),
                QtCore.QPointF(px + 5.0, rect.top()),
                QtCore.QPointF(px, rect.top() + 7.0),
            ]
        )
        painter.setBrush(QtGui.QColor("#ef4444"))
        painter.setPen(QtCore.Qt.NoPen)
        painter.drawPolygon(tri)

    def _draw_hover_crosshair(
        self, painter: QtGui.QPainter, rect: QtCore.QRectF
    ) -> None:
        hover_t = self._owner.hover_time_s
        if hover_t is None:
            return
        v0, v1 = self._owner.view_range
        if hover_t < v0 or hover_t > v1:
            return
        hx = self._time_to_x(hover_t, rect)
        pen = QtGui.QPen(QtGui.QColor(148, 163, 184, 160), 1.0, QtCore.Qt.DashLine)
        painter.setPen(pen)
        painter.drawLine(
            QtCore.QPointF(hx, rect.top()), QtCore.QPointF(hx, rect.bottom())
        )
        if self._hover_pos is not None and rect.contains(self._hover_pos):
            hy = float(self._hover_pos.y())
            painter.drawLine(
                QtCore.QPointF(rect.left(), hy), QtCore.QPointF(rect.right(), hy)
            )

    def _format_hover_info(self, pos: QtCore.QPointF) -> str:
        t = self._x_to_time(pos.x())
        fps = self._owner.fps
        frame_part = f" (frame {int(round(t * fps))})" if fps and fps > 0 else ""
        return f"t = {format_time_short(t)}{frame_part}"

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self._owner.has_audio:
            super().mousePressEvent(event)
            return
        pos = _event_pos(event)
        rect = self._plot_rect()
        if not rect.adjusted(-self.HANDLE_HIT_PX, 0, self.HANDLE_HIT_PX, 0).contains(
            pos
        ):
            super().mousePressEvent(event)
            return

        if event.button() == QtCore.Qt.MiddleButton or (
            event.button() == QtCore.Qt.LeftButton
            and bool(event.modifiers() & QtCore.Qt.AltModifier)
        ):
            self._drag_mode = "pan"
            self._press_pos = pos
            self._pan_anchor_view = self._owner.view_range
            self.setCursor(QtCore.Qt.ClosedHandCursor)
            event.accept()
            return

        if event.button() == QtCore.Qt.LeftButton:
            self._press_pos = pos
            self._press_time_s = self._x_to_time(pos.x(), rect)
            self._press_modifiers = event.modifiers()
            edge = self._hit_selection_edge(pos)
            if edge is not None:
                self._drag_mode = edge
            else:
                self._drag_mode = "press"
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        pos = _event_pos(event)
        rect = self._plot_rect()
        self._hover_pos = pos if rect.contains(pos) else None
        if self._owner.has_audio and rect.contains(pos):
            t = self._x_to_time(pos.x(), rect)
            self._owner._set_hover(t, self._format_hover_info(pos))
        else:
            self._owner._set_hover(None, "")

        if (
            self._drag_mode == "pan"
            and self._press_pos is not None
            and self._pan_anchor_view is not None
        ):
            dx_px = pos.x() - self._press_pos.x()
            v0, v1 = self._pan_anchor_view
            dt = -(dx_px / max(1.0, rect.width())) * (v1 - v0)
            self._owner.set_view_range(v0 + dt, v1 + dt)
            event.accept()
            return

        if self._drag_mode in ("resize_left", "resize_right") and self._owner.selection:
            t_cur = self._x_to_time(pos.x(), rect)
            s0, s1 = self._owner.selection
            if self._drag_mode == "resize_left":
                self._owner._apply_interactive_selection(t_cur, s1, final=False)
            else:
                self._owner._apply_interactive_selection(s0, t_cur, final=False)
            event.accept()
            return

        if (
            self._drag_mode == "press"
            and self._press_pos is not None
            and self._press_time_s is not None
        ):
            if abs(pos.x() - self._press_pos.x()) >= self.DRAG_THRESHOLD_PX:
                self._drag_mode = "select"
            else:
                event.accept()
                return

        if self._drag_mode == "select" and self._press_time_s is not None:
            t_cur = self._x_to_time(pos.x(), rect)
            self._owner._apply_interactive_selection(
                self._press_time_s, t_cur, final=False
            )
            event.accept()
            return

        # Update hover cursor
        if self._owner.has_audio and rect.contains(pos):
            edge = self._hit_selection_edge(pos)
            if edge is not None:
                self.setCursor(QtCore.Qt.SizeHorCursor)
            else:
                self.setCursor(QtCore.Qt.CrossCursor)
        else:
            self.unsetCursor()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self._owner.has_audio or self._drag_mode is None:
            super().mouseReleaseEvent(event)
            return
        pos = _event_pos(event)
        rect = self._plot_rect()
        mode = self._drag_mode
        mods = self._press_modifiers
        self._drag_mode = None
        self._press_pos = None
        self._press_time_s = None
        self._pan_anchor_view = None
        self.unsetCursor()

        if mode == "pan":
            event.accept()
            return

        t_cur = self._x_to_time(pos.x(), rect)
        if mode in ("select", "resize_left", "resize_right"):
            sel = self._owner.selection
            if sel is not None and sel[1] > sel[0]:
                self._owner._apply_interactive_selection(sel[0], sel[1], final=True)
            event.accept()
            return

        if mode == "press":
            target_t = t_cur
            if bool(mods & QtCore.Qt.ShiftModifier):
                self._owner.shiftPreviewRequested.emit(target_t)
            else:
                # Check if user clicked on a segment label chip at top of waveform
                if isinstance(self, _WaveformView) and pos.y() <= rect.top() + 20.0:
                    seg_idx = self._segment_index_at_time(target_t)
                    if seg_idx >= 0:
                        self._owner.segmentClicked.emit(seg_idx)
                        event.accept()
                        return
                self._owner.set_playhead_time(target_t)
                self._owner.timeSeekRequested.emit(target_t)
            event.accept()
            return

        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._owner.has_audio and event.button() == QtCore.Qt.LeftButton:
            pos = _event_pos(event)
            rect = self._plot_rect()
            if rect.contains(pos):
                t = self._x_to_time(pos.x(), rect)
                seg_idx = self._segment_index_at_time(t)
                if seg_idx >= 0:
                    self._owner.segmentDoubleClicked.emit(seg_idx)
                    event.accept()
                    return
        super().mouseDoubleClickEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover_pos = None
        self._owner._set_hover(None, "")
        super().leaveEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        if not self._owner.has_audio:
            super().wheelEvent(event)
            return
        delta_y = event.angleDelta().y()
        delta_x = event.angleDelta().x()
        v0, v1 = self._owner.view_range
        span = v1 - v0
        if bool(event.modifiers() & QtCore.Qt.ShiftModifier) or (
            delta_x != 0 and delta_y == 0
        ):
            step_delta = delta_x if delta_x != 0 else delta_y
            shift = (-0.15 if step_delta > 0 else 0.15) * span
            self._owner.set_view_range(v0 + shift, v1 + shift)
            event.accept()
            return
        if delta_y != 0:
            rect = self._plot_rect()
            anchor_t = self._x_to_time(_event_pos(event).x(), rect)
            factor = 0.78 if delta_y > 0 else 1.28
            self._owner.zoom_around(anchor_t, factor)
            event.accept()
            return
        super().wheelEvent(event)


class _WaveformView(_BaseAudioPlotPane):
    """High-speed QPainter waveform envelope (peak ribbon + inner RMS fill)."""

    TOP_PAD = 18.0
    BOTTOM_PAD = 6.0

    def __init__(self, owner: "AudioAnalysisCanvas", parent=None) -> None:
        super().__init__(owner, parent)
        self.setMinimumHeight(76)
        self._cache_key: Optional[Tuple] = None
        self._cached_bins: Optional[
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = None

    def invalidate_cache(self) -> None:
        self._cache_key = None
        self._cached_bins = None

    def _get_bins(
        self, width_px: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v0, v1 = self._owner.view_range
        max_bins = max(120, min(2400, int(width_px * 1.5)))
        key = (
            self._owner.audio_revision,
            round(v0, 6),
            round(v1, 6),
            max_bins,
        )
        if self._cache_key == key and self._cached_bins is not None:
            return self._cached_bins
        samples = self._owner.samples
        sr = self._owner.sample_rate
        if samples is None or sr <= 0.0:
            empty_t = np.empty(0, dtype=np.float64)
            empty_f = np.empty(0, dtype=np.float32)
            res = (empty_t, empty_f, empty_f, empty_f)
        else:
            res = downsample_waveform_bins(
                samples, sr, start_s=v0, end_s=v1, max_bins=max_bins
            )
        self._cache_key = key
        self._cached_bins = res
        return res

    def _format_hover_info(self, pos: QtCore.QPointF) -> str:
        base = super()._format_hover_info(pos)
        rect = self._plot_rect()
        amp = 1.0 - 2.0 * ((float(pos.y()) - rect.top()) / max(1.0, rect.height()))
        amp = max(-1.0, min(1.0, amp))
        return f"{base} · amp = {amp:+.2f}"

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        dark = self._is_dark_theme()
        bg_outer = QtGui.QColor("#0b1120") if dark else QtGui.QColor("#f8fafc")
        bg_plot = QtGui.QColor("#0f172a") if dark else QtGui.QColor("#ffffff")
        border_col = QtGui.QColor("#334155") if dark else QtGui.QColor("#cbd5e1")
        grid_col = QtGui.QColor("#1e293b") if dark else QtGui.QColor("#e2e8f0")
        text_col = QtGui.QColor("#cbd5e1") if dark else QtGui.QColor("#475569")
        peak_col = QtGui.QColor("#38bdf8") if dark else QtGui.QColor("#0284c7")
        rms_col = QtGui.QColor("#0ea5e9") if dark else QtGui.QColor("#0369a1")

        painter.fillRect(self.rect(), bg_outer)
        rect = self._plot_rect()
        painter.fillRect(rect, bg_plot)

        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)

        # Title
        painter.setPen(text_col)
        painter.drawText(
            QtCore.QRectF(rect.left() + 2, 1.0, 140.0, self.TOP_PAD - 2.0),
            QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
            "Waveform",
        )

        # Horizontal amplitude grid & Y ticks (+1, 0, -1)
        for val in (1.0, 0.5, 0.0, -0.5, -1.0):
            gy = rect.top() + (1.0 - val) * 0.5 * rect.height()
            pen = (
                QtGui.QPen(border_col, 1.0)
                if val == 0.0
                else QtGui.QPen(grid_col, 1.0, QtCore.Qt.DotLine)
            )
            painter.setPen(pen)
            painter.drawLine(
                QtCore.QPointF(rect.left(), gy), QtCore.QPointF(rect.right(), gy)
            )
            if val in (1.0, 0.0, -1.0):
                painter.setPen(text_col)
                painter.drawText(
                    QtCore.QRectF(2.0, gy - 7.0, self.LEFT_PAD - 8.0, 14.0),
                    QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                    f"{val:+.0f}" if val != 0.0 else "0",
                )

        if not self._owner.has_audio:
            painter.setPen(text_col)
            painter.drawText(
                rect,
                QtCore.Qt.AlignCenter,
                "No audio loaded — open a video with audio or click 'Open…' to load a WAV/MP3/FLAC file.",
            )
            painter.setPen(QtGui.QPen(border_col, 1.0))
            painter.drawRect(rect)
            painter.end()
            return

        painter.save()
        painter.setClipRect(rect)

        # Draw segments behind waveform
        self._draw_segments_overlay(painter, rect, draw_labels=True)

        # Draw waveform peak & RMS bars
        times, mins, maxs, rms = self._get_bins(int(rect.width()))
        if times.size > 0:
            v0, v1 = self._owner.view_range
            span = max(1e-9, v1 - v0)
            xs = rect.left() + ((times - v0) / span) * rect.width()
            mid_y = rect.top() + 0.5 * rect.height()
            half_h = 0.48 * rect.height()

            if times.size <= int(rect.width() * 0.6) and np.allclose(mins, maxs):
                # Zoomed in to individual samples: draw smooth polyline.
                painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
                path = QtGui.QPainterPath()
                y0 = mid_y - float(np.clip(maxs[0], -1.0, 1.0)) * half_h
                path.moveTo(float(xs[0]), y0)
                for i in range(1, int(times.size)):
                    yi = mid_y - float(np.clip(maxs[i], -1.0, 1.0)) * half_h
                    path.lineTo(float(xs[i]), yi)
                painter.setPen(QtGui.QPen(peak_col, 1.25))
                painter.drawPath(path)
            else:
                # Envelope vertical lines: peak ribbon + inner RMS core
                peak_lines = []
                rms_lines = []
                for i in range(int(times.size)):
                    x = float(xs[i])
                    if x < rect.left() - 2.0 or x > rect.right() + 2.0:
                        continue
                    y_hi = mid_y - float(np.clip(maxs[i], -1.0, 1.0)) * half_h
                    y_lo = mid_y - float(np.clip(mins[i], -1.0, 1.0)) * half_h
                    if abs(y_lo - y_hi) < 1.0:
                        y_hi -= 0.5
                        y_lo += 0.5
                    peak_lines.append(QtCore.QLineF(x, y_hi, x, y_lo))
                    r_val = float(np.clip(rms[i], 0.0, 1.0)) * half_h
                    if r_val >= 0.6:
                        rms_lines.append(
                            QtCore.QLineF(x, mid_y - r_val, x, mid_y + r_val)
                        )
                if peak_lines:
                    painter.setPen(QtGui.QPen(peak_col, 1.0))
                    painter.drawLines(peak_lines)
                if rms_lines:
                    painter.setPen(QtGui.QPen(rms_col, 1.0))
                    painter.drawLines(rms_lines)

        self._draw_selection_overlay(painter, rect)
        self._draw_playhead(painter, rect)
        self._draw_hover_crosshair(painter, rect)
        painter.restore()

        painter.setPen(QtGui.QPen(border_col, 1.0))
        painter.drawRect(rect)
        painter.end()


class _SpectrogramView(_BaseAudioPlotPane):
    """High-speed native QImage STFT spectrogram with dB colorbar & frequency axis."""

    TOP_PAD = 8.0
    BOTTOM_PAD = 22.0

    def __init__(self, owner: "AudioAnalysisCanvas", parent=None) -> None:
        super().__init__(owner, parent)
        self.setMinimumHeight(110)
        self._cache_key: Optional[Tuple] = None
        self._cached_spec: Optional[SpectrogramResult] = None
        self._cached_qimage: QtGui.QImage = QtGui.QImage()
        self._cbar_cache_cmap: Optional[str] = None
        self._cbar_qimage: QtGui.QImage = QtGui.QImage()

    def invalidate_cache(self) -> None:
        self._cache_key = None
        self._cached_spec = None
        self._cached_qimage = QtGui.QImage()

    @property
    def current_spectrogram(self) -> Optional[SpectrogramResult]:
        return self._cached_spec

    def _ensure_spectrogram(
        self, width_px: int
    ) -> Tuple[Optional[SpectrogramResult], QtGui.QImage]:
        v0, v1 = self._owner.view_range
        cfg = self._owner.spectrogram_config
        cmap = self._owner.colormap
        max_cols = max(128, min(cfg.max_cols, int(width_px * 1.5)))
        eff_cfg = SpectrogramConfig(
            nfft=cfg.nfft,
            window=cfg.window,
            fmin_hz=cfg.fmin_hz,
            fmax_hz=cfg.fmax_hz,
            db_floor=cfg.db_floor,
            db_ceil=cfg.db_ceil,
            pre_emphasis=cfg.pre_emphasis,
            max_cols=max_cols,
        )
        key = (
            self._owner.audio_revision,
            round(v0, 6),
            round(v1, 6),
            eff_cfg,
            cmap,
        )
        if self._cache_key == key:
            return self._cached_spec, self._cached_qimage

        samples = self._owner.samples
        sr = self._owner.sample_rate
        if samples is None or sr <= 0.0:
            self._cache_key = key
            self._cached_spec = None
            self._cached_qimage = QtGui.QImage()
            return None, self._cached_qimage

        spec = compute_spectrogram(samples, sr, config=eff_cfg, start_s=v0, end_s=v1)
        qimg = (
            spectrogram_to_qimage(spec, colormap=cmap)
            if spec is not None
            else QtGui.QImage()
        )
        self._cache_key = key
        self._cached_spec = spec
        self._cached_qimage = qimg
        return spec, qimg

    def _colorbar_image(self, cmap: str) -> QtGui.QImage:
        if self._cbar_cache_cmap == cmap and not self._cbar_qimage.isNull():
            return self._cbar_qimage
        lut = build_colormap_lut(cmap)
        grad = np.ascontiguousarray(lut[::-1, :][:, None, :])  # (256, 1, 3)
        qimg = QtGui.QImage(grad.data, 1, 256, 3, QtGui.QImage.Format_RGB888).copy()
        self._cbar_cache_cmap = cmap
        self._cbar_qimage = qimg
        return qimg

    def _y_to_freq_hz(self, y_px: float, rect: QtCore.QRectF) -> Optional[float]:
        spec = self._cached_spec
        if spec is None:
            return None
        frac = 1.0 - max(
            0.0, min(1.0, (float(y_px) - rect.top()) / max(1.0, rect.height()))
        )
        return spec.fmin_hz + frac * (spec.fmax_hz - spec.fmin_hz)

    def _format_hover_info(self, pos: QtCore.QPointF) -> str:
        base = super()._format_hover_info(pos)
        rect = self._plot_rect()
        spec = self._cached_spec
        if spec is None or not rect.contains(pos):
            return base
        freq = self._y_to_freq_hz(pos.y(), rect)
        if freq is None:
            return base
        # Lookup intensity in cached power_db matrix
        db_str = ""
        if spec.power_db.size > 0:
            t_cur = self._x_to_time(pos.x(), rect)
            col = int(np.searchsorted(spec.times_s, t_cur))
            col = max(0, min(col, spec.power_db.shape[1] - 1))
            row = int(np.searchsorted(spec.freqs_hz, freq))
            row = max(0, min(row, spec.power_db.shape[0] - 1))
            db_val = float(spec.power_db[row, col])
            db_str = f" · {db_val:.1f} dB"
        return f"{base} · f = {format_frequency(freq)}{db_str}"

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        dark = self._is_dark_theme()
        bg_outer = QtGui.QColor("#0b1120") if dark else QtGui.QColor("#f8fafc")
        bg_plot = QtGui.QColor("#020617") if dark else QtGui.QColor("#0f172a")
        border_col = QtGui.QColor("#334155") if dark else QtGui.QColor("#cbd5e1")
        text_col = QtGui.QColor("#cbd5e1") if dark else QtGui.QColor("#475569")

        painter.fillRect(self.rect(), bg_outer)
        rect = self._plot_rect()
        painter.fillRect(rect, bg_plot)

        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)

        spec, qimg = (
            self._ensure_spectrogram(int(rect.width()))
            if self._owner.has_audio
            else (None, QtGui.QImage())
        )

        painter.save()
        painter.setClipRect(rect)
        if spec is not None and not qimg.isNull():
            painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
            painter.drawImage(rect, qimg)

            # Draw optional bandpass frequency boundary guides
            if self._owner.bandpass_active:
                cfg = self._owner.spectrogram_config
                f_span = max(1e-6, spec.fmax_hz - spec.fmin_hz)
                guide_pen = QtGui.QPen(QtGui.QColor("#22d3ee"), 1.3, QtCore.Qt.DashLine)
                painter.setPen(guide_pen)
                if cfg.fmin_hz > spec.fmin_hz:
                    gy = (
                        rect.bottom()
                        - ((cfg.fmin_hz - spec.fmin_hz) / f_span) * rect.height()
                    )
                    painter.drawLine(
                        QtCore.QPointF(rect.left(), gy),
                        QtCore.QPointF(rect.right(), gy),
                    )
                if cfg.fmax_hz is not None and cfg.fmax_hz < spec.fmax_hz:
                    gy = (
                        rect.bottom()
                        - ((cfg.fmax_hz - spec.fmin_hz) / f_span) * rect.height()
                    )
                    painter.drawLine(
                        QtCore.QPointF(rect.left(), gy),
                        QtCore.QPointF(rect.right(), gy),
                    )
        elif self._owner.has_audio:
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(
                rect,
                QtCore.Qt.AlignCenter,
                "Audio segment too short for STFT spectrogram.",
            )

        self._draw_segments_overlay(painter, rect, draw_labels=False)
        self._draw_selection_overlay(painter, rect)
        self._draw_playhead(painter, rect)
        self._draw_hover_crosshair(painter, rect)
        painter.restore()

        # Frequency Y-axis ticks (left margin)
        if spec is not None:
            f0, f1 = spec.fmin_hz, spec.fmax_hz
            n_yticks = max(2, min(5, int(rect.height() // 32) + 1))
            painter.setPen(text_col)
            for i in range(n_yticks):
                frac = float(i) / float(max(1, n_yticks - 1))
                fv = f0 + frac * (f1 - f0)
                gy = rect.bottom() - frac * rect.height()
                lbl = f"{fv / 1000.0:.1f}k" if f1 >= 2000.0 else f"{fv:.0f}"
                painter.drawText(
                    QtCore.QRectF(2.0, gy - 7.0, self.LEFT_PAD - 8.0, 14.0),
                    QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter,
                    lbl,
                )

            # Vertical dB colorbar (right margin)
            cbar_rect = QtCore.QRectF(
                rect.right() + 8.0,
                rect.top(),
                10.0,
                rect.height(),
            )
            cbar_img = self._colorbar_image(self._owner.colormap)
            if not cbar_img.isNull():
                painter.drawImage(cbar_rect, cbar_img)
            painter.setPen(QtGui.QPen(border_col, 1.0))
            painter.drawRect(cbar_rect)
            painter.setPen(text_col)
            painter.drawText(
                QtCore.QRectF(cbar_rect.right() + 3.0, rect.top() - 2.0, 32.0, 14.0),
                QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop,
                f"{spec.db_max:.0f}",
            )
            painter.drawText(
                QtCore.QRectF(
                    cbar_rect.right() + 3.0, rect.bottom() - 12.0, 32.0, 14.0
                ),
                QtCore.Qt.AlignLeft | QtCore.Qt.AlignBottom,
                f"{spec.db_min:.0f}",
            )
            if rect.height() >= 70.0:
                painter.drawText(
                    QtCore.QRectF(
                        cbar_rect.right() + 3.0,
                        rect.center().y() - 7.0,
                        32.0,
                        14.0,
                    ),
                    QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                    "dB",
                )

        # Shared time X-axis ticks (bottom margin)
        v0, v1 = self._owner.view_range
        span = max(0.0, v1 - v0)
        if span > 0.0:
            step = _nice_tick_step(span, target_ticks=max(3, int(rect.width() // 110)))
            first_tick = math.ceil(v0 / step) * step
            t_cur = first_tick
            painter.setPen(text_col)
            guard = 0
            while t_cur <= v1 + 1e-9 and guard < 40:
                guard += 1
                tx = self._time_to_x(t_cur, rect)
                if rect.left() - 2 <= tx <= rect.right() + 2:
                    painter.drawLine(
                        QtCore.QPointF(tx, rect.bottom()),
                        QtCore.QPointF(tx, rect.bottom() + 4.0),
                    )
                    lbl = (
                        f"{t_cur:.2f}s"
                        if step < 0.1
                        else (
                            f"{t_cur:.1f}s" if step < 1.0 else format_time_short(t_cur)
                        )
                    )
                    painter.drawText(
                        QtCore.QRectF(tx - 36.0, rect.bottom() + 4.0, 72.0, 16.0),
                        QtCore.Qt.AlignCenter,
                        lbl,
                    )
                t_cur += step

        painter.setPen(QtGui.QPen(border_col, 1.0))
        painter.drawRect(rect)
        painter.end()


class AudioAnalysisCanvas(QtWidgets.QWidget):
    """Synchronized Waveform + Spectrogram native Qt canvas with zoom/pan/segments."""

    selectionChanged = QtCore.Signal(float, float)
    selectionChanging = QtCore.Signal(float, float)
    timeSeekRequested = QtCore.Signal(float)
    shiftPreviewRequested = QtCore.Signal(float)
    segmentClicked = QtCore.Signal(int)
    segmentDoubleClicked = QtCore.Signal(int)
    viewRangeChanged = QtCore.Signal(float, float)
    cursorInfoChanged = QtCore.Signal(str)

    _SCROLL_SCALE = 10000

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._samples: Optional[np.ndarray] = None
        self._sample_rate: float = 0.0
        self._duration_sec: float = 0.0
        self._fps: Optional[float] = None
        self._audio_revision: int = 0
        self._view_start_s: float = 0.0
        self._view_end_s: float = 0.0
        self._selection: Optional[Tuple[float, float]] = None
        self._playhead_time: Optional[float] = None
        self._hover_time_s: Optional[float] = None
        self._segments: List[AudioSegmentAnnotation] = []
        self._selected_segment_index: int = -1
        self._spec_config: SpectrogramConfig = SpectrogramConfig()
        self._colormap: str = "inferno"
        self._bandpass_active: bool = False
        self._updating_scrollbar: bool = False

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical, self)
        self.waveform_view = _WaveformView(self, self.splitter)
        self.spectrogram_view = _SpectrogramView(self, self.splitter)
        self.splitter.addWidget(self.waveform_view)
        self.splitter.addWidget(self.spectrogram_view)
        self.splitter.setStretchFactor(0, 2)
        self.splitter.setStretchFactor(1, 3)
        layout.addWidget(self.splitter, 1)

        self.h_scrollbar = QtWidgets.QScrollBar(QtCore.Qt.Horizontal, self)
        self.h_scrollbar.setRange(0, 0)
        self.h_scrollbar.setEnabled(False)
        self.h_scrollbar.valueChanged.connect(self._on_scrollbar_changed)
        layout.addWidget(self.h_scrollbar)

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #
    @property
    def has_audio(self) -> bool:
        return (
            self._samples is not None
            and self._samples.size > 0
            and self._sample_rate > 0.0
            and self._duration_sec > 0.0
        )

    @property
    def samples(self) -> Optional[np.ndarray]:
        return self._samples

    @property
    def sample_rate(self) -> float:
        return self._sample_rate

    @property
    def duration_sec(self) -> float:
        return self._duration_sec

    @property
    def fps(self) -> Optional[float]:
        return self._fps

    @property
    def audio_revision(self) -> int:
        return self._audio_revision

    @property
    def view_range(self) -> Tuple[float, float]:
        return (self._view_start_s, self._view_end_s)

    @property
    def selection(self) -> Optional[Tuple[float, float]]:
        return self._selection

    @property
    def playhead_time(self) -> Optional[float]:
        return self._playhead_time

    @property
    def hover_time_s(self) -> Optional[float]:
        return self._hover_time_s

    @property
    def segments(self) -> List[AudioSegmentAnnotation]:
        return self._segments

    @property
    def selected_segment_index(self) -> int:
        return self._selected_segment_index

    @property
    def spectrogram_config(self) -> SpectrogramConfig:
        return self._spec_config

    @property
    def colormap(self) -> str:
        return self._colormap

    @property
    def bandpass_active(self) -> bool:
        return self._bandpass_active

    def current_spectrogram(self) -> Optional[SpectrogramResult]:
        return self.spectrogram_view.current_spectrogram

    # ------------------------------------------------------------------ #
    # Public Control Methods
    # ------------------------------------------------------------------ #
    def set_audio(
        self,
        samples: Optional[np.ndarray],
        sample_rate: float,
        *,
        fps: Optional[float] = None,
    ) -> None:
        self._audio_revision += 1
        self._fps = float(fps) if fps and fps > 0 else None
        if samples is None or np.asarray(samples).size == 0 or sample_rate <= 0.0:
            self.clear()
            return
        mono = np.asarray(samples, dtype=np.float32)
        if mono.ndim == 2:
            if mono.shape[0] <= 8 and mono.shape[1] > mono.shape[0]:
                mono = np.mean(mono, axis=0, dtype=np.float32)
            else:
                mono = np.mean(mono, axis=1, dtype=np.float32)
        else:
            mono = mono.reshape(-1)
        self._samples = mono
        self._sample_rate = float(sample_rate)
        self._duration_sec = float(mono.shape[0]) / self._sample_rate
        self._view_start_s = 0.0
        self._view_end_s = self._duration_sec
        self._playhead_time = 0.0
        self.waveform_view.invalidate_cache()
        self.spectrogram_view.invalidate_cache()
        self._sync_scrollbar()
        self._repaint_panes()

    def clear(self) -> None:
        self._audio_revision += 1
        self._samples = None
        self._sample_rate = 0.0
        self._duration_sec = 0.0
        self._view_start_s = 0.0
        self._view_end_s = 0.0
        self._selection = None
        self._playhead_time = None
        self._hover_time_s = None
        self._segments = []
        self._selected_segment_index = -1
        self.waveform_view.invalidate_cache()
        self.spectrogram_view.invalidate_cache()
        self._sync_scrollbar()
        self._repaint_panes()

    def set_selection(self, selection: Optional[Tuple[float, float]]) -> None:
        if selection is None:
            self._selection = None
        else:
            s0 = max(0.0, min(float(selection[0]), float(selection[1])))
            s1 = max(s0, float(max(selection[0], selection[1])))
            if self._duration_sec > 0.0:
                s0 = min(s0, self._duration_sec)
                s1 = min(s1, self._duration_sec)
            self._selection = (s0, s1) if s1 > s0 else None
        self._repaint_panes()

    def set_playhead_time(self, time_s: Optional[float]) -> None:
        if time_s is None:
            self._playhead_time = None
        else:
            t = max(0.0, float(time_s))
            if self._duration_sec > 0.0:
                t = min(t, self._duration_sec)
            self._playhead_time = t
        self._repaint_panes()

    def set_segments(
        self,
        segments: Sequence[AudioSegmentAnnotation],
        *,
        selected_index: int = -1,
    ) -> None:
        self._segments = list(segments)
        self._selected_segment_index = int(selected_index)
        self._repaint_panes()

    def set_spectrogram_config(
        self,
        config: SpectrogramConfig,
        *,
        colormap: Optional[str] = None,
        bandpass_active: Optional[bool] = None,
    ) -> None:
        self._spec_config = config
        if colormap is not None and colormap in _COLORMAP_STOPS:
            self._colormap = str(colormap)
        if bandpass_active is not None:
            self._bandpass_active = bool(bandpass_active)
        self.spectrogram_view.invalidate_cache()
        self._repaint_panes()

    def set_view_range(self, start_s: float, end_s: float) -> None:
        if self._duration_sec <= 0.0:
            self._view_start_s = 0.0
            self._view_end_s = 0.0
            self._sync_scrollbar()
            return
        min_span = min(
            self._duration_sec, max(0.005, 16.0 / max(1.0, self._sample_rate))
        )
        span = max(min_span, min(self._duration_sec, float(end_s) - float(start_s)))
        v0 = max(0.0, min(float(start_s), self._duration_sec - span))
        v1 = min(self._duration_sec, v0 + span)
        if abs(v0 - self._view_start_s) <= 1e-7 and abs(v1 - self._view_end_s) <= 1e-7:
            return
        self._view_start_s = v0
        self._view_end_s = v1
        self._sync_scrollbar()
        self._repaint_panes()
        self.viewRangeChanged.emit(v0, v1)

    def zoom_around(self, anchor_s: float, factor: float) -> None:
        if not self.has_audio:
            return
        v0, v1 = self._view_start_s, self._view_end_s
        old_span = max(1e-6, v1 - v0)
        new_span = max(
            min(self._duration_sec, 0.01),
            min(self._duration_sec, old_span * float(factor)),
        )
        frac = max(0.0, min(1.0, (float(anchor_s) - v0) / old_span))
        new_start = float(anchor_s) - frac * new_span
        self.set_view_range(new_start, new_start + new_span)

    def zoom_in(self) -> None:
        anchor = (
            0.5 * (self._selection[0] + self._selection[1])
            if self._selection
            else 0.5 * (self._view_start_s + self._view_end_s)
        )
        self.zoom_around(anchor, 0.5)

    def zoom_out(self) -> None:
        anchor = 0.5 * (self._view_start_s + self._view_end_s)
        self.zoom_around(anchor, 2.0)

    def zoom_to_selection(self) -> None:
        if not self.has_audio or not self._selection:
            return
        s0, s1 = self._selection
        pad = max(0.02, 0.15 * (s1 - s0))
        self.set_view_range(s0 - pad, s1 + pad)

    def reset_zoom(self) -> None:
        if not self.has_audio:
            return
        self.set_view_range(0.0, self._duration_sec)

    def save_png(self, path: str | Path) -> bool:
        """Render the waveform + spectrogram splitter cleanly to a PNG file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        pixmap = self.splitter.grab()
        if pixmap.isNull():
            return False
        return bool(pixmap.save(str(target), "PNG"))

    # ------------------------------------------------------------------ #
    # Internal Sync Helpers
    # ------------------------------------------------------------------ #
    def _apply_interactive_selection(
        self, start_s: float, end_s: float, *, final: bool
    ) -> None:
        s0 = max(0.0, min(float(start_s), float(end_s)))
        s1 = max(s0, float(max(start_s, end_s)))
        if self._duration_sec > 0.0:
            s0 = min(s0, self._duration_sec)
            s1 = min(s1, self._duration_sec)
        self._selection = (s0, s1) if s1 > s0 else None
        self._repaint_panes()
        if self._selection is not None:
            if final:
                self.selectionChanged.emit(s0, s1)
            else:
                self.selectionChanging.emit(s0, s1)

    def _set_hover(self, time_s: Optional[float], info: str) -> None:
        changed = time_s != self._hover_time_s
        self._hover_time_s = time_s
        if changed:
            self._repaint_panes()
        self.cursorInfoChanged.emit(info)

    def _sync_scrollbar(self) -> None:
        self._updating_scrollbar = True
        try:
            if not self.has_audio or self._duration_sec <= 0.0:
                self.h_scrollbar.setRange(0, 0)
                self.h_scrollbar.setEnabled(False)
                return
            span = max(1e-6, self._view_end_s - self._view_start_s)
            if span >= self._duration_sec - 1e-6:
                self.h_scrollbar.setRange(0, 0)
                self.h_scrollbar.setPageStep(self._SCROLL_SCALE)
                self.h_scrollbar.setValue(0)
                self.h_scrollbar.setEnabled(False)
                return
            page = max(1, int(round((span / self._duration_sec) * self._SCROLL_SCALE)))
            max_val = max(0, self._SCROLL_SCALE - page)
            val = int(
                round((self._view_start_s / self._duration_sec) * self._SCROLL_SCALE)
            )
            self.h_scrollbar.setEnabled(True)
            self.h_scrollbar.setPageStep(page)
            self.h_scrollbar.setSingleStep(max(1, page // 10))
            self.h_scrollbar.setRange(0, max_val)
            self.h_scrollbar.setValue(max(0, min(val, max_val)))
        finally:
            self._updating_scrollbar = False

    def _on_scrollbar_changed(self, value: int) -> None:
        if self._updating_scrollbar or not self.has_audio:
            return
        span = self._view_end_s - self._view_start_s
        new_start = (float(value) / float(self._SCROLL_SCALE)) * self._duration_sec
        self.set_view_range(new_start, new_start + span)

    def _repaint_panes(self) -> None:
        self.waveform_view.update()
        self.spectrogram_view.update()
