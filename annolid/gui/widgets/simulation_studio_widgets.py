"""Pure-Qt visualization widgets for Annolid Simulation Studio.

Intentionally avoids ``matplotlib`` and ``pandas`` so frozen desktop bundles and lean
``annolid[gui]`` installs load Simulation Studio instantaneously.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from qtpy import QtCore, QtGui, QtWidgets

from annolid.utils.coerce import safe_float

BEHAVIOR_COLOR_PALETTE: Dict[str, str] = {
    "walk": "#38bdf8",
    "trot": "#2563eb",
    "sniff": "#f59e0b",
    "rear": "#a855f7",
    "groom": "#10b981",
    "vte_scan": "#ec4899",
    "head_dip": "#ef4444",
    "approach": "#14b8a6",
    "social_nose_sniff": "#f97316",
    "social_anogenital": "#e11d48",
    "social_follow": "#6366f1",
    "pause": "#94a3b8",
}

_FALLBACK_COLORS: Tuple[str, ...] = (
    "#0ea5e9",
    "#22c55e",
    "#eab308",
    "#f43f5e",
    "#8b5cf6",
    "#06b6d4",
)


def behavior_color(behavior: str) -> QtGui.QColor:
    """Return a consistent, colorblind-aware QColor for an ethogram behavior label."""
    key = str(behavior or "").strip().lower()
    if key in BEHAVIOR_COLOR_PALETTE:
        return QtGui.QColor(BEHAVIOR_COLOR_PALETTE[key])
    idx = sum(ord(ch) for ch in key) % len(_FALLBACK_COLORS)
    return QtGui.QColor(_FALLBACK_COLORS[idx])


class EthogramTimelineWidget(QtWidgets.QWidget):
    """Interactive pure-Qt QPainter ethogram timeline & legend for 1+ subjects."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(138)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Preferred,
        )
        self.setMouseTracking(True)
        self._bouts: List[Dict[str, Any]] = []
        self._duration_sec: float = 0.0
        self._behavior_fractions: Dict[str, float] = {}
        self._hit_rects: List[Tuple[QtCore.QRectF, Dict[str, Any]]] = []

    def set_ethogram(
        self,
        bouts: Sequence[Mapping[str, Any]],
        *,
        duration_sec: float = 0.0,
        behavior_fractions: Mapping[str, float] | None = None,
    ) -> None:
        """Populate ethogram bouts and optional behavior time-budget fractions."""
        self._bouts = [dict(b) for b in bouts if isinstance(b, Mapping)]
        max_stop = max(
            (safe_float(b.get("stop_sec"), 0.0) for b in self._bouts), default=0.0
        )
        self._duration_sec = max(safe_float(duration_sec, 0.0), max_stop, 0.0)
        self._behavior_fractions = {
            str(k): safe_float(v, 0.0) for k, v in (behavior_fractions or {}).items()
        }
        self._hit_rects.clear()
        self.update()

    def clear_ethogram(self) -> None:
        self._bouts.clear()
        self._duration_sec = 0.0
        self._behavior_fractions.clear()
        self._hit_rects.clear()
        self.update()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        pos = (
            event.position()
            if hasattr(event, "position")
            else QtCore.QPointF(event.pos())
        )
        for rect, bout in self._hit_rects:
            if rect.contains(pos):
                beh = str(bout.get("behavior") or "").replace("_", " ").title()
                subj = str(bout.get("subject") or "mouse")
                t0 = safe_float(bout.get("start_sec"), 0.0)
                t1 = safe_float(bout.get("stop_sec"), t0)
                dur = safe_float(bout.get("duration_sec"), max(0.0, t1 - t0))
                QtWidgets.QToolTip.showText(
                    event.globalPos()
                    if hasattr(event, "globalPos")
                    else event.globalPosition().toPoint(),
                    f"{subj} — {beh}\n{t0:.2f}s → {t1:.2f}s ({dur:.2f}s)",
                    self,
                )
                return
        QtWidgets.QToolTip.hideText()
        super().mouseMoveEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        _ = event
        painter = QtGui.QPainter(self)
        try:
            painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
            rect = self.rect().adjusted(4, 4, -4, -4)
            self._hit_rects.clear()

            bg = QtGui.QColor("#111827")
            border = QtGui.QColor("#334155")
            painter.setPen(QtGui.QPen(border, 1.0))
            painter.setBrush(bg)
            painter.drawRoundedRect(rect, 6, 6)

            if not self._bouts or self._duration_sec <= 0.0:
                painter.setPen(QtGui.QColor("#94a3b8"))
                painter.drawText(
                    rect,
                    QtCore.Qt.AlignCenter,
                    "Run a MuJoCo simulation or select a saved run to inspect its ethogram timeline.",
                )
                return

            subjects: List[str] = []
            for b in self._bouts:
                s = str(b.get("subject") or "mouse")
                if s not in subjects:
                    subjects.append(s)

            pad_left = 74
            pad_right = 14
            pad_top = 12
            legend_h = 34
            axis_h = 20
            track_area_h = max(24, rect.height() - pad_top - legend_h - axis_h - 6)
            row_h = max(16.0, min(28.0, track_area_h / max(len(subjects), 1) - 4.0))
            plot_x = rect.left() + pad_left
            plot_w = max(40.0, float(rect.width() - pad_left - pad_right))

            label_font = QtGui.QFont(self.font())
            label_font.setPointSize(max(8, label_font.pointSize() - 1))
            painter.setFont(label_font)

            # Draw subtle vertical time gridlines
            n_ticks = 5
            grid_pen = QtGui.QPen(QtGui.QColor("#1e293b"), 1.0)
            for ti in range(n_ticks + 1):
                frac = ti / float(n_ticks)
                gx = plot_x + frac * plot_w
                painter.setPen(grid_pen)
                painter.drawLine(
                    QtCore.QPointF(gx, rect.top() + pad_top),
                    QtCore.QPointF(gx, rect.top() + pad_top + track_area_h),
                )
                t_val = frac * self._duration_sec
                painter.setPen(QtGui.QColor("#94a3b8"))
                tick_rect = QtCore.QRectF(
                    gx - 22.0,
                    rect.top() + pad_top + track_area_h + 2.0,
                    44.0,
                    axis_h,
                )
                painter.drawText(tick_rect, QtCore.Qt.AlignCenter, f"{t_val:.1f}s")

            # Draw each subject ethogram lane
            for row_idx, subj in enumerate(subjects):
                y0 = rect.top() + pad_top + row_idx * (row_h + 6.0)
                lbl_rect = QtCore.QRectF(rect.left() + 8.0, y0, pad_left - 14.0, row_h)
                painter.setPen(QtGui.QColor("#e2e8f0"))
                painter.drawText(
                    lbl_rect,
                    QtCore.Qt.AlignVCenter | QtCore.Qt.AlignRight,
                    subj[:10],
                )
                lane_bg = QtCore.QRectF(plot_x, y0, plot_w, row_h)
                painter.setPen(QtCore.Qt.NoPen)
                painter.setBrush(QtGui.QColor("#1e293b"))
                painter.drawRoundedRect(lane_bg, 3, 3)

                for bout in self._bouts:
                    if str(bout.get("subject") or "mouse") != subj:
                        continue
                    t0 = max(
                        0.0,
                        min(
                            self._duration_sec,
                            safe_float(bout.get("start_sec"), 0.0),
                        ),
                    )
                    t1 = max(
                        t0,
                        min(
                            self._duration_sec,
                            safe_float(bout.get("stop_sec"), t0),
                        ),
                    )
                    x0 = plot_x + (t0 / self._duration_sec) * plot_w
                    max_w = max(0.0, (plot_x + plot_w) - x0)
                    w = min(max_w, max(2.0, ((t1 - t0) / self._duration_sec) * plot_w))
                    if w <= 0.0:
                        continue
                    bar_rect = QtCore.QRectF(x0, y0 + 1.0, w, row_h - 2.0)
                    col = behavior_color(str(bout.get("behavior") or ""))
                    painter.setBrush(col)
                    painter.drawRoundedRect(bar_rect, 2, 2)
                    self._hit_rects.append((bar_rect, bout))

            # Draw compact behavior legend with percentage badges at bottom
            seen_behaviors: List[str] = []
            if self._behavior_fractions:
                seen_behaviors.extend(
                    k
                    for k, _v in sorted(
                        self._behavior_fractions.items(),
                        key=lambda kv: kv[1],
                        reverse=True,
                    )
                )
            for b in self._bouts:
                beh = str(b.get("behavior") or "")
                if beh and beh not in seen_behaviors:
                    seen_behaviors.append(beh)

            leg_y = rect.bottom() - legend_h + 6
            cx = rect.left() + 10
            fm = painter.fontMetrics()
            for beh in seen_behaviors:
                pct = self._behavior_fractions.get(beh)
                pretty = beh.replace("_", " ").title()
                chip_text = f"{pretty} {pct * 100:.0f}%" if pct is not None else pretty
                chip_w = fm.horizontalAdvance(chip_text) + 22
                if cx + chip_w > rect.right() - 8:
                    break
                painter.setPen(QtCore.Qt.NoPen)
                painter.setBrush(behavior_color(beh))
                painter.drawRoundedRect(QtCore.QRectF(cx, leg_y + 3, 10, 10), 2, 2)
                painter.setPen(QtGui.QColor("#cbd5e1"))
                painter.drawText(
                    QtCore.QRectF(cx + 14, leg_y, chip_w - 14, 18),
                    QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
                    chip_text,
                )
                cx += chip_w + 6
        finally:
            painter.end()


class SimulationPreviewWidget(QtWidgets.QWidget):
    """Aspect-preserving preview frame for MuJoCo contact sheets and keyframes."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._pixmap: Optional[QtGui.QPixmap] = None
        self._image_path: Optional[Path] = None

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self._image_label = QtWidgets.QLabel(self)
        self._image_label.setAlignment(QtCore.Qt.AlignCenter)
        self._image_label.setMinimumHeight(185)
        self._image_label.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored,
            QtWidgets.QSizePolicy.Ignored,
        )
        self._image_label.setStyleSheet(
            "QLabel { background-color: #0f172a; color: #94a3b8; "
            "border: 1px solid #334155; border-radius: 6px; padding: 6px; }"
        )
        self._image_label.setWordWrap(True)
        self._image_label.setText(
            "No preview frame loaded yet.\n"
            "Enable 'Render Video & Contact Sheet' and run an assay, or select a saved run in History."
        )
        layout.addWidget(self._image_label, 1)

        self._caption_label = QtWidgets.QLabel("", self)
        self._caption_label.setMinimumHeight(16)
        self._caption_label.setStyleSheet("color: #64748b; font-size: 11px;")
        layout.addWidget(self._caption_label)

    @property
    def current_image_path(self) -> Optional[Path]:
        return self._image_path

    def set_image(self, path: str | Path | None, *, caption: str = "") -> bool:
        """Load and display a PNG/JPG preview image; returns True if loaded."""
        if not path:
            self.clear_preview(caption or "No rendered preview available for this run.")
            return False
        candidate = Path(path).expanduser()
        if not candidate.is_file():
            self.clear_preview(f"Preview image not found: {candidate.name}")
            return False
        pix = QtGui.QPixmap(str(candidate))
        if pix.isNull():
            self.clear_preview(f"Could not decode preview image: {candidate.name}")
            return False
        self._pixmap = pix
        self._image_path = candidate
        self._caption_label.setText(
            caption or f"{candidate.name} ({pix.width()}×{pix.height()})"
        )
        self._update_scaled_pixmap()
        return True

    def clear_preview(self, message: str = "") -> None:
        self._pixmap = None
        self._image_path = None
        self._image_label.setPixmap(QtGui.QPixmap())
        self._image_label.setText(
            message
            or "No preview frame loaded yet.\n"
            "Run a simulation with video rendering enabled or choose a saved run."
        )
        self._caption_label.setText("")

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_scaled_pixmap()

    def _update_scaled_pixmap(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        avail = self._image_label.size() - QtCore.QSize(16, 16)
        if avail.width() <= 10 or avail.height() <= 10:
            return
        scaled = self._pixmap.scaled(
            avail,
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation,
        )
        self._image_label.setPixmap(scaled)


__all__ = [
    "BEHAVIOR_COLOR_PALETTE",
    "EthogramTimelineWidget",
    "SimulationPreviewWidget",
    "behavior_color",
]
