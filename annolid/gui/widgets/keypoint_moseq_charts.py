"""Native pure-Qt interactive scientific visualizations for Keypoint-MoSeq Studio.

Renders all core Keypoint-MoSeq visual analytics using ``QPainter`` + NumPy without
requiring Matplotlib, SciPy, or QtWebEngine:
- ``PCAScreeAndModesCanvas``: scree + cumulative variance + skeleton eigenpose modes
- ``KappaScanCanvas``: median syllable duration & active states vs log10(kappa)
- ``SyllableUsageTimelineCanvas``: clickable recording ethogram ribbon + ranked usage bars
- ``SyllableTrajectoryCanvas``: onset-aligned egocentric skeleton trajectory with time gradient
- ``SyllableGridPreviewCanvas``: animated 3x3 exemplar bout grid player (video or skeleton)
- ``SyllableDendrogramCanvas``: hierarchical similarity dendrogram with cuttable clusters
- ``TransitionGraphCanvas``: directed circular Markov transition & group-diff graph
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from annolid.behavior.keypoint_moseq import (
    KappaScanReport,
    KeypointPCAModel,
    compute_pc_pose_modes,
)
from annolid.behavior.keypoint_moseq_analysis import (
    MoSeqProjectResults,
    SyllableBout,
    SyllableDendrogram,
    SyllableStatsRow,
    SyllableTrajectoryProfile,
    SyllableTransitionSummary,
    syllable_hex_color,
)

logger = logging.getLogger(__name__)

__all__ = [
    "KappaScanCanvas",
    "PCAScreeAndModesCanvas",
    "SyllableDendrogramCanvas",
    "SyllableGridPreviewCanvas",
    "SyllableTrajectoryCanvas",
    "SyllableUsageTimelineCanvas",
    "TransitionGraphCanvas",
]


def _time_gradient_color(frac: float) -> QtGui.QColor:
    """Smooth blue -> cyan -> amber -> crimson gradient for ``frac in [0, 1]``."""
    t = max(0.0, min(1.0, float(frac)))
    stops = (
        (0.0, (59, 130, 246)),
        (0.35, (20, 184, 166)),
        (0.70, (245, 158, 11)),
        (1.0, (239, 68, 68)),
    )
    for idx in range(len(stops) - 1):
        t0, c0 = stops[idx]
        t1, c1 = stops[idx + 1]
        if t <= t1:
            alpha = (t - t0) / max(1e-6, t1 - t0)
            r = int(round(c0[0] + alpha * (c1[0] - c0[0])))
            g = int(round(c0[1] + alpha * (c1[1] - c0[1])))
            b = int(round(c0[2] + alpha * (c1[2] - c0[2])))
            return QtGui.QColor(r, g, b)
    return QtGui.QColor(239, 68, 68)


def _draw_panel_frame(painter: QtGui.QPainter, rect: QtCore.QRect) -> QtCore.QRect:
    panel = rect.adjusted(2, 2, -2, -2)
    painter.setPen(QtGui.QPen(QtGui.QColor("#334155"), 1))
    painter.setBrush(QtGui.QColor("#0f172a"))
    painter.drawRoundedRect(panel, 8, 8)
    return panel


# ---------------------------------------------------------------------------
# 1. PCA Scree Plot + Skeleton Eigenpose Modes
# ---------------------------------------------------------------------------


class PCAScreeAndModesCanvas(QtWidgets.QWidget):
    """Split canvas showing PCA explained variance (left) and selected PC pose mode (right)."""

    latentDimSelected = QtCore.Signal(int)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(520, 240)
        self._pca: Optional[KeypointPCAModel] = None
        self._skeleton: Tuple[Tuple[str, str], ...] = ()
        self._selected_dim: int = 4
        self._pc_index: int = 0
        self._bar_rects: List[Tuple[QtCore.QRectF, int]] = []

    def set_pca_data(
        self,
        pca: Optional[KeypointPCAModel],
        *,
        skeleton: Sequence[Tuple[str, str]] = (),
        selected_dim: Optional[int] = None,
        pc_index: int = 0,
    ) -> None:
        self._pca = pca
        self._skeleton = tuple((str(a), str(b)) for a, b in skeleton)
        if selected_dim is not None:
            self._selected_dim = max(1, int(selected_dim))
        elif pca is not None:
            self._selected_dim = int(pca.recommended_latent_dim)
        self._pc_index = max(0, int(pc_index))
        self.update()

    def set_selected_dim(self, dim: int) -> None:
        self._selected_dim = max(1, int(dim))
        self.update()

    def set_pc_index(self, pc_index: int) -> None:
        self._pc_index = max(0, int(pc_index))
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:  # noqa: N802
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        panel = _draw_panel_frame(painter, self.rect())
        self._bar_rects = []

        if self._pca is None or self._pca.explained_variance_ratio.size == 0:
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(
                panel,
                QtCore.Qt.AlignCenter,
                "Fit PCA on aligned egocentric poses to inspect scree variance & skeleton eigenposes.",
            )
            return

        mid_x = panel.left() + int(panel.width() * 0.56)
        left_rect = QtCore.QRect(
            panel.left() + 10,
            panel.top() + 8,
            mid_x - panel.left() - 16,
            panel.height() - 16,
        )
        right_rect = QtCore.QRect(
            mid_x + 4, panel.top() + 8, panel.right() - mid_x - 14, panel.height() - 16
        )

        self._paint_scree(painter, left_rect)
        painter.setPen(QtGui.QPen(QtGui.QColor("#1e293b"), 1))
        painter.drawLine(mid_x, panel.top() + 12, mid_x, panel.bottom() - 12)
        self._paint_eigenpose(painter, right_rect)

    def _paint_scree(self, painter: QtGui.QPainter, rect: QtCore.QRect) -> None:
        assert self._pca is not None
        ratios = self._pca.explained_variance_ratio[:12]
        cum = self._pca.cumulative_variance_ratio[:12]
        n = int(ratios.size)

        painter.setPen(QtGui.QColor("#e2e8f0"))
        font = painter.font()
        font.setBold(True)
        font.setPointSize(9)
        painter.setFont(font)
        painter.drawText(
            rect.left(),
            rect.top() + 14,
            f"PCA Scree (rec dim={self._pca.recommended_latent_dim}, active={self._selected_dim}) — click bar",
        )

        pad_l, pad_r, pad_t, pad_b = 34, 10, 26, 26
        plot = QtCore.QRectF(
            rect.left() + pad_l,
            rect.top() + pad_t,
            max(40, rect.width() - pad_l - pad_r),
            max(40, rect.height() - pad_t - pad_b),
        )

        # 90% threshold dashed line
        y_90 = plot.bottom() - 0.90 * plot.height()
        painter.setPen(QtGui.QPen(QtGui.QColor("#10b981"), 1.2, QtCore.Qt.DashLine))
        painter.drawLine(
            QtCore.QPointF(plot.left(), y_90), QtCore.QPointF(plot.right(), y_90)
        )
        font.setBold(False)
        font.setPointSize(8)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#10b981"))
        painter.drawText(int(plot.left() + 4), int(y_90 - 3), "90% variance")

        # Y ticks
        painter.setPen(QtGui.QColor("#94a3b8"))
        for pct in (0, 50, 100):
            yy = plot.bottom() - (pct / 100.0) * plot.height()
            painter.drawText(int(rect.left()), int(yy + 4), f"{pct}%")

        slot_w = plot.width() / float(max(1, n))
        bar_w = max(8.0, slot_w * 0.62)
        cum_pts: List[QtCore.QPointF] = []
        for i in range(n):
            dim_num = i + 1
            cx = plot.left() + (i + 0.5) * slot_w
            bh = float(ratios[i]) * plot.height()
            brect = QtCore.QRectF(cx - bar_w * 0.5, plot.bottom() - bh, bar_w, bh)
            self._bar_rects.append(
                (
                    QtCore.QRectF(cx - slot_w * 0.5, plot.top(), slot_w, plot.height()),
                    dim_num,
                )
            )

            col = QtGui.QColor(
                "#38bdf8" if dim_num <= self._selected_dim else "#475569"
            )
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(col)
            painter.drawRoundedRect(brect, 2, 2)

            cy = plot.bottom() - float(cum[i]) * plot.height()
            cum_pts.append(QtCore.QPointF(cx, cy))

            painter.setPen(QtGui.QColor("#cbd5e1"))
            painter.drawText(
                QtCore.QRectF(cx - slot_w * 0.5, plot.bottom() + 2, slot_w, 16),
                QtCore.Qt.AlignCenter,
                f"PC{dim_num}",
            )

        if len(cum_pts) >= 2:
            painter.setPen(QtGui.QPen(QtGui.QColor("#f59e0b"), 2.0))
            for p1, p2 in zip(cum_pts[:-1], cum_pts[1:]):
                painter.drawLine(p1, p2)
        painter.setBrush(QtGui.QColor("#fbbf24"))
        painter.setPen(QtCore.Qt.NoPen)
        for pt in cum_pts:
            painter.drawEllipse(pt, 3.0, 3.0)

    def _paint_eigenpose(self, painter: QtGui.QPainter, rect: QtCore.QRect) -> None:
        assert self._pca is not None
        idx = max(0, min(self._pc_index, self._pca.components.shape[0] - 1))
        var_pct = float(self._pca.explained_variance_ratio[idx]) * 100.0
        modes = compute_pc_pose_modes(self._pca, idx, sigma_scale=2.0)
        mean_p = modes["mean"][:, :2]
        plus_p = modes["plus"][:, :2]
        minus_p = modes["minus"][:, :2]

        font = painter.font()
        font.setBold(True)
        font.setPointSize(9)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#e2e8f0"))
        painter.drawText(
            rect.left() + 4,
            rect.top() + 14,
            f"PC{idx + 1} Eigenpose ({var_pct:.1f}% var)",
        )

        font.setBold(False)
        font.setPointSize(8)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#94a3b8"))
        painter.drawText(
            rect.left() + 4,
            rect.bottom() - 4,
            "Gray: Mean  |  Cyan: +2σ  |  Amber: -2σ",
        )

        plot = rect.adjusted(14, 26, -14, -22)
        all_pts = np.concatenate([mean_p, plus_p, minus_p], axis=0)
        x_min, y_min = float(np.min(all_pts[:, 0])), float(np.min(all_pts[:, 1]))
        x_max, y_max = float(np.max(all_pts[:, 0])), float(np.max(all_pts[:, 1]))
        span = max(1e-3, max(x_max - x_min, y_max - y_min)) * 1.25
        cx_w = 0.5 * (x_min + x_max)
        cy_w = 0.5 * (y_min + y_max)
        scale = min(plot.width(), plot.height()) / span

        def _to_px(arr: np.ndarray) -> List[QtCore.QPointF]:
            return [
                QtCore.QPointF(
                    plot.center().x() + (float(p[0]) - cx_w) * scale,
                    plot.center().y() - (float(p[1]) - cy_w) * scale,
                )
                for p in arr
            ]

        bp_idx = {bp: i for i, bp in enumerate(self._pca.use_bodyparts)}
        for pose_arr, color_hex, width, radius in (
            (minus_p, "#f59e0b", 1.8, 3.2),
            (plus_p, "#38bdf8", 1.8, 3.2),
            (mean_p, "#cbd5e1", 2.2, 4.0),
        ):
            pts = _to_px(pose_arr)
            painter.setPen(QtGui.QPen(QtGui.QColor(color_hex), width))
            for a, b in self._skeleton:
                ia, ib = bp_idx.get(a), bp_idx.get(b)
                if ia is not None and ib is not None:
                    painter.drawLine(pts[ia], pts[ib])
            painter.setBrush(QtGui.QColor(color_hex))
            painter.setPen(QtCore.Qt.NoPen)
            for pt in pts:
                painter.drawEllipse(pt, radius, radius)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        pos = (
            event.position()
            if hasattr(event, "position")
            else QtCore.QPointF(event.pos())
        )
        for rect, dim in self._bar_rects:
            if rect.contains(pos):
                self._selected_dim = dim
                self.update()
                self.latentDimSelected.emit(dim)
                return
        super().mousePressEvent(event)


# ---------------------------------------------------------------------------
# 2. Kappa Scan Plot
# ---------------------------------------------------------------------------


class KappaScanCanvas(QtWidgets.QWidget):
    """Interactive log10(kappa) vs Median Syllable Duration (ms) & Active States plot."""

    kappaSelected = QtCore.Signal(float)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 210)
        self._report: Optional[KappaScanReport] = None
        self._selected_kappa: Optional[float] = None
        self._hit_pts: List[Tuple[QtCore.QPointF, float]] = []

    def set_report(self, report: Optional[KappaScanReport]) -> None:
        self._report = report
        self._selected_kappa = report.recommended_kappa if report is not None else None
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:  # noqa: N802
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        panel = _draw_panel_frame(painter, self.rect())
        self._hit_pts = []

        if self._report is None or not self._report.points:
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(
                panel,
                QtCore.Qt.AlignCenter,
                "Run Kappa Scan to map sticky transition prior κ against median syllable duration (ms).",
            )
            return

        pts = self._report.points
        font = painter.font()
        font.setBold(True)
        font.setPointSize(9)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#e2e8f0"))
        painter.drawText(
            panel.left() + 12,
            panel.top() + 18,
            f"Kappa Scan (recommended κ = {self._report.recommended_kappa:.3g}) — click a point to apply",
        )

        pad_l, pad_r, pad_t, pad_b = 54, 48, 30, 30
        plot = QtCore.QRectF(
            panel.left() + pad_l,
            panel.top() + pad_t,
            max(60, panel.width() - pad_l - pad_r),
            max(50, panel.height() - pad_t - pad_b),
        )

        xs = [p.log10_kappa for p in pts]
        durs = [p.median_duration_ms for p in pts]
        states = [p.active_states for p in pts]
        x_lo, x_hi = min(xs), max(xs)
        dx = max(1e-3, x_hi - x_lo)
        y_hi = max(max(durs), self._report.target_duration_ms * 1.15, 100.0) * 1.1
        s_hi = max(max(states), 4) * 1.15

        # Target duration dashed line
        ty = plot.bottom() - (self._report.target_duration_ms / y_hi) * plot.height()
        painter.setPen(QtGui.QPen(QtGui.QColor("#10b981"), 1.2, QtCore.Qt.DashLine))
        painter.drawLine(
            QtCore.QPointF(plot.left(), ty), QtCore.QPointF(plot.right(), ty)
        )

        font.setBold(False)
        font.setPointSize(8)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#10b981"))
        painter.drawText(
            int(plot.left() + 6),
            int(ty - 4),
            f"Target {self._report.target_duration_ms:.0f} ms",
        )

        # Axes ticks
        painter.setPen(QtGui.QColor("#38bdf8"))
        for frac in (0.0, 0.5, 1.0):
            yy = plot.bottom() - frac * plot.height()
            painter.drawText(int(panel.left() + 6), int(yy + 4), f"{frac * y_hi:.0f}ms")
        painter.setPen(QtGui.QColor("#f59e0b"))
        for frac in (0.0, 0.5, 1.0):
            yy = plot.bottom() - frac * plot.height()
            painter.drawText(
                int(plot.right() + 6), int(yy + 4), f"{int(round(frac * s_hi))}st"
            )

        dur_coords: List[QtCore.QPointF] = []
        st_coords: List[QtCore.QPointF] = []
        for p in pts:
            fx = (p.log10_kappa - x_lo) / dx if len(pts) > 1 else 0.5
            px = plot.left() + fx * plot.width()
            py_d = plot.bottom() - (p.median_duration_ms / y_hi) * plot.height()
            py_s = plot.bottom() - (p.active_states / s_hi) * plot.height()
            dur_coords.append(QtCore.QPointF(px, py_d))
            st_coords.append(QtCore.QPointF(px, py_s))
            self._hit_pts.append((QtCore.QPointF(px, py_d), p.kappa))
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(
                int(px - 16), int(plot.bottom() + 16), f"1e{p.log10_kappa:.1f}"
            )

        if len(dur_coords) >= 2:
            painter.setPen(QtGui.QPen(QtGui.QColor("#38bdf8"), 2.2))
            for a, b in zip(dur_coords[:-1], dur_coords[1:]):
                painter.drawLine(a, b)
            painter.setPen(QtGui.QPen(QtGui.QColor("#f59e0b"), 1.6, QtCore.Qt.DashLine))
            for a, b in zip(st_coords[:-1], st_coords[1:]):
                painter.drawLine(a, b)

        for pt_d, pt_s, p in zip(dur_coords, st_coords, pts):
            is_sel = (
                self._selected_kappa is not None
                and abs(
                    math.log10(max(1e-12, p.kappa))
                    - math.log10(max(1e-12, self._selected_kappa))
                )
                < 1e-3
            )
            painter.setBrush(QtGui.QColor("#10b981" if is_sel else "#38bdf8"))
            painter.setPen(QtGui.QPen(QtGui.QColor("#f8fafc"), 1.5 if is_sel else 1.0))
            painter.drawEllipse(pt_d, 6.0 if is_sel else 4.5, 6.0 if is_sel else 4.5)
            painter.setBrush(QtGui.QColor("#f59e0b"))
            painter.setPen(QtCore.Qt.NoPen)
            painter.drawEllipse(pt_s, 3.2, 3.2)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        pos = (
            event.position()
            if hasattr(event, "position")
            else QtCore.QPointF(event.pos())
        )
        best_k: Optional[float] = None
        best_d = 22.0
        for pt, k_val in self._hit_pts:
            d = math.hypot(pt.x() - pos.x(), pt.y() - pos.y())
            if d < best_d:
                best_d = d
                best_k = k_val
        if best_k is not None:
            self._selected_kappa = best_k
            self.update()
            self.kappaSelected.emit(best_k)
            return
        super().mousePressEvent(event)


# ---------------------------------------------------------------------------
# 3. Syllable Ethogram Ribbon + Ranked Frequency Bars
# ---------------------------------------------------------------------------


class SyllableUsageTimelineCanvas(QtWidgets.QWidget):
    """Top: clickable syllable ethogram ribbon. Bottom: ranked syllable usage bar chart."""

    syllableSelected = QtCore.Signal(int)
    frameSelected = QtCore.Signal(int)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 190)
        self._frames: np.ndarray = np.empty(0, dtype=np.int64)
        self._syllable_seq: np.ndarray = np.empty(0, dtype=np.int64)
        self._stats: List[SyllableStatsRow] = []
        self._selected_syllable: Optional[int] = None
        self._recording_name: str = ""
        self._ribbon_rect = QtCore.QRectF()
        self._bar_rects: List[Tuple[QtCore.QRectF, int]] = []

    def set_data(
        self,
        *,
        recording_name: str,
        frames: np.ndarray,
        syllable_seq: np.ndarray,
        stats_rows: Sequence[SyllableStatsRow],
        selected_syllable: Optional[int] = None,
    ) -> None:
        self._recording_name = str(recording_name or "")
        self._frames = np.asarray(frames, dtype=np.int64)
        self._syllable_seq = np.asarray(syllable_seq, dtype=np.int64)
        self._stats = list(stats_rows)[:16]
        self._selected_syllable = selected_syllable
        self.update()

    def set_selected_syllable(self, syllable_id: Optional[int]) -> None:
        self._selected_syllable = syllable_id
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:  # noqa: N802
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        panel = _draw_panel_frame(painter, self.rect())
        self._bar_rects = []

        if self._syllable_seq.size == 0 and not self._stats:
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(
                panel,
                QtCore.Qt.AlignCenter,
                "Fit or import a Keypoint-MoSeq model to inspect the syllable ethogram and usage distribution.",
            )
            return

        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)

        # 1. Recording ethogram ribbon
        pad_x = 14
        ribbon = QtCore.QRectF(
            panel.left() + pad_x,
            panel.top() + 22,
            max(60, panel.width() - 2 * pad_x),
            28,
        )
        self._ribbon_rect = ribbon
        painter.setPen(QtGui.QColor("#cbd5e1"))
        painter.drawText(
            int(ribbon.left()),
            int(ribbon.top() - 5),
            f"Syllable Ethogram Ribbon ({self._recording_name}) — click to jump canvas frame",
        )
        painter.fillRect(ribbon, QtGui.QColor("#1e293b"))
        n = int(self._syllable_seq.size)
        if n > 0:
            # Draw contiguous runs for crisp, fast painting
            start = 0
            for i in range(1, n + 1):
                if i == n or self._syllable_seq[i] != self._syllable_seq[start]:
                    syl = int(self._syllable_seq[start])
                    x0 = ribbon.left() + (start / float(n)) * ribbon.width()
                    x1 = ribbon.left() + (i / float(n)) * ribbon.width()
                    col = QtGui.QColor(syllable_hex_color(syl))
                    if (
                        self._selected_syllable is not None
                        and syl != self._selected_syllable
                    ):
                        col.setAlpha(75)
                    painter.fillRect(
                        QtCore.QRectF(
                            x0, ribbon.top(), max(1.0, x1 - x0), ribbon.height()
                        ),
                        col,
                    )
                    start = i

        # 2. Ranked usage bar chart
        bar_top = ribbon.bottom() + 22
        bar_plot = QtCore.QRectF(
            panel.left() + 36,
            bar_top,
            max(60, panel.width() - 48),
            max(40, panel.bottom() - bar_top - 24),
        )
        painter.setPen(QtGui.QColor("#cbd5e1"))
        painter.drawText(
            int(bar_plot.left()),
            int(bar_plot.top() - 5),
            "Syllable Usage Frequency (%) — click bar to inspect",
        )

        if self._stats:
            max_f = max(0.05, max(r.frequency for r in self._stats))
            m = len(self._stats)
            slot_w = bar_plot.width() / float(max(1, m))
            bw = max(8.0, slot_w * 0.66)
            for i, row in enumerate(self._stats):
                cx = bar_plot.left() + (i + 0.5) * slot_w
                bh = (row.frequency / max_f) * bar_plot.height()
                rect_b = QtCore.QRectF(cx - bw * 0.5, bar_plot.bottom() - bh, bw, bh)
                self._bar_rects.append(
                    (
                        QtCore.QRectF(
                            cx - slot_w * 0.5, bar_plot.top(), slot_w, bar_plot.height()
                        ),
                        row.syllable,
                    )
                )
                col = QtGui.QColor(syllable_hex_color(row.syllable))
                is_sel = self._selected_syllable == row.syllable
                if self._selected_syllable is not None and not is_sel:
                    col.setAlpha(110)
                painter.setBrush(col)
                painter.setPen(
                    QtGui.QPen(QtGui.QColor("#f8fafc"), 1.6)
                    if is_sel
                    else QtCore.Qt.NoPen
                )
                painter.drawRoundedRect(rect_b, 2, 2)
                painter.setPen(QtGui.QColor("#e2e8f0"))
                painter.drawText(
                    QtCore.QRectF(cx - slot_w * 0.5, bar_plot.bottom() + 2, slot_w, 16),
                    QtCore.Qt.AlignCenter,
                    f"S{row.syllable}",
                )

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        pos = (
            event.position()
            if hasattr(event, "position")
            else QtCore.QPointF(event.pos())
        )
        if self._ribbon_rect.contains(pos) and self._frames.size > 0:
            frac = (pos.x() - self._ribbon_rect.left()) / max(
                1.0, self._ribbon_rect.width()
            )
            idx = max(
                0,
                min(self._frames.size - 1, int(round(frac * (self._frames.size - 1)))),
            )
            self.frameSelected.emit(int(self._frames[idx]))
            self.syllableSelected.emit(int(self._syllable_seq[idx]))
            return
        for rect, syl in self._bar_rects:
            if rect.contains(pos):
                self._selected_syllable = syl
                self.update()
                self.syllableSelected.emit(syl)
                return
        super().mousePressEvent(event)


# ---------------------------------------------------------------------------
# 4. Iconic Onset-Aligned Egocentric Syllable Trajectory Plot
# ---------------------------------------------------------------------------


class SyllableTrajectoryCanvas(QtWidgets.QWidget):
    """Renders the median onset-aligned skeleton trajectory with a temporal color gradient."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(280, 220)
        self._profile: Optional[SyllableTrajectoryProfile] = None

    def set_profile(self, profile: Optional[SyllableTrajectoryProfile]) -> None:
        self._profile = profile
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:  # noqa: N802
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        panel = _draw_panel_frame(painter, self.rect())

        prof = self._profile
        if prof is None or prof.median_pose.size == 0:
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(
                panel,
                QtCore.Qt.AlignCenter,
                "Select a syllable to view its onset-aligned egocentric trajectory.",
            )
            return

        font = painter.font()
        font.setBold(True)
        font.setPointSize(9)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#e2e8f0"))
        painter.drawText(
            panel.left() + 10,
            panel.top() + 18,
            f"Trajectory: {prof.label} (n={prof.bout_count} bouts)",
        )
        font.setBold(False)
        font.setPointSize(8)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#94a3b8"))
        painter.drawText(
            panel.left() + 10,
            panel.bottom() - 6,
            f"Blue (-{prof.pre_frames}f) → Teal (onset) → Red (+{prof.post_frames}f)",
        )

        plot = panel.adjusted(16, 28, -16, -24)
        pose = prof.median_pose  # (W, K, 2)
        cpath = prof.centroid_path  # (W, 2)
        w_len = pose.shape[0]

        all_xy = np.concatenate([pose.reshape(-1, 2), cpath], axis=0)
        x_min, y_min = float(np.min(all_xy[:, 0])), float(np.min(all_xy[:, 1]))
        x_max, y_max = float(np.max(all_xy[:, 0])), float(np.max(all_xy[:, 1]))
        span = max(1e-3, max(x_max - x_min, y_max - y_min)) * 1.28
        cx_w, cy_w = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
        scale = min(plot.width(), plot.height()) / span

        def _map(pt_xy: np.ndarray) -> QtCore.QPointF:
            return QtCore.QPointF(
                plot.center().x() + (float(pt_xy[0]) - cx_w) * scale,
                plot.center().y() - (float(pt_xy[1]) - cy_w) * scale,
            )

        # Draw faint coordinate cross at onset origin (0, 0)
        origin_px = _map(np.array([0.0, 0.0]))
        painter.setPen(QtGui.QPen(QtGui.QColor("#1e293b"), 1, QtCore.Qt.DashLine))
        painter.drawLine(
            QtCore.QPointF(plot.left(), origin_px.y()),
            QtCore.QPointF(plot.right(), origin_px.y()),
        )
        painter.drawLine(
            QtCore.QPointF(origin_px.x(), plot.top()),
            QtCore.QPointF(origin_px.x(), plot.bottom()),
        )

        # Subsample skeleton frames cleanly across the window (~7 snapshots)
        bp_idx = {bp: i for i, bp in enumerate(prof.bodyparts)}
        snap_indices = sorted(
            set(np.linspace(0, w_len - 1, min(7, w_len)).round().astype(int).tolist())
        )
        for s_idx in snap_indices:
            frac = s_idx / float(max(1, w_len - 1))
            col = _time_gradient_color(frac)
            col.setAlpha(210 if s_idx == prof.pre_frames else 150)
            pts = [_map(pose[s_idx, k]) for k in range(pose.shape[1])]
            painter.setPen(QtGui.QPen(col, 2.2 if s_idx == prof.pre_frames else 1.5))
            for a, b in prof.skeleton:
                ia, ib = bp_idx.get(a), bp_idx.get(b)
                if (
                    ia is not None
                    and ib is not None
                    and ia < len(pts)
                    and ib < len(pts)
                ):
                    painter.drawLine(pts[ia], pts[ib])
            painter.setBrush(col)
            painter.setPen(QtCore.Qt.NoPen)
            for pt in pts:
                painter.drawEllipse(pt, 2.6, 2.6)

        # Draw smooth centroid trail
        c_pts = [_map(cpath[t]) for t in range(w_len)]
        for t in range(w_len - 1):
            col = _time_gradient_color(t / float(max(1, w_len - 1)))
            painter.setPen(QtGui.QPen(col, 2.4))
            painter.drawLine(c_pts[t], c_pts[t + 1])

        # Highlight onset centroid
        onset_i = max(0, min(w_len - 1, prof.pre_frames))
        painter.setBrush(QtGui.QColor("#ffffff"))
        painter.setPen(QtGui.QPen(QtGui.QColor("#0f172a"), 1.4))
        painter.drawEllipse(c_pts[onset_i], 4.5, 4.5)


# ---------------------------------------------------------------------------
# 5. Live 3x3 Exemplar Grid Movie Preview Player
# ---------------------------------------------------------------------------


class SyllableGridPreviewCanvas(QtWidgets.QWidget):
    """Animated 3x3 multi-instance exemplar grid (cropped video clips or skeleton animations)."""

    boutClicked = QtCore.Signal(str, int, int)  # recording, start_frame, end_frame

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(280, 220)
        self._results: Optional[MoSeqProjectResults] = None
        self._bouts: List[SyllableBout] = []
        self._pre_frames: int = 4
        self._post_frames: int = 16
        self._cursor: int = 0
        self._playing: bool = False
        self._video_frames: List[List[Optional[QtGui.QImage]]] = []
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(75)
        self._timer.timeout.connect(self._advance_frame)

    def set_syllable_bouts(
        self,
        results: Optional[MoSeqProjectResults],
        bouts: Sequence[SyllableBout],
        *,
        pre_frames: int = 4,
        post_frames: int = 16,
    ) -> None:
        self._timer.stop()
        self._playing = False
        self._results = results
        self._bouts = list(bouts)[:9]
        self._pre_frames = max(1, int(pre_frames))
        self._post_frames = max(4, int(post_frames))
        self._cursor = self._pre_frames
        self._video_frames = []
        self._preload_video_crops()
        self.update()

    def toggle_play(self) -> bool:
        if not self._bouts:
            return False
        if self._playing:
            self._timer.stop()
            self._playing = False
        else:
            self._timer.start()
            self._playing = True
        self.update()
        return self._playing

    def stop(self) -> None:
        self._timer.stop()
        self._playing = False

    def _advance_frame(self) -> None:
        win = self._pre_frames + self._post_frames + 1
        self._cursor = (self._cursor + 1) % max(1, win)
        self.update()

    def _preload_video_crops(self) -> None:
        if self._results is None or not self._bouts:
            return
        win = self._pre_frames + self._post_frames + 1
        try:
            import cv2
        except ImportError:
            return
        tile = 96
        half = tile // 2
        caps: Dict[str, Any] = {}
        cap_pos: Dict[str, Optional[int]] = {}
        try:
            for b in self._bouts:
                rec = self._results.recordings.get(b.recording)
                if (
                    rec is None
                    or not rec.video_path
                    or not Path(rec.video_path).is_file()
                ):
                    self._video_frames.append([None] * win)
                    continue
                vkey = str(rec.video_path)
                cap = caps.get(vkey)
                if cap is None:
                    cap = cv2.VideoCapture(vkey)
                    caps[vkey] = cap
                    cap_pos[vkey] = None
                if not cap.isOpened():
                    self._video_frames.append([None] * win)
                    continue
                frames_q: List[Optional[QtGui.QImage]] = []
                t_len = int(rec.syllable.size)
                last_fr_num: Optional[int] = None
                last_bgr: Optional[np.ndarray] = None
                for off in range(-self._pre_frames, self._post_frames + 1):
                    idx = max(0, min(t_len - 1, b.start_idx + off))
                    fr_num = max(0, int(rec.frames[idx]))
                    if fr_num == last_fr_num and last_bgr is not None:
                        ok, bgr = True, last_bgr
                    else:
                        cur = cap_pos.get(vkey)
                        if cur == fr_num:
                            ok, bgr = cap.read()
                            cap_pos[vkey] = fr_num + 1 if ok else None
                        elif cur is not None and 0 < (fr_num - cur) <= 4:
                            for _ in range(fr_num - cur):
                                cap.grab()
                            ok, bgr = cap.read()
                            cap_pos[vkey] = fr_num + 1 if ok else None
                        else:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, fr_num)
                            ok, bgr = cap.read()
                            cap_pos[vkey] = fr_num + 1 if ok else None
                        if ok and bgr is not None:
                            last_fr_num = fr_num
                            last_bgr = bgr
                    if not ok or bgr is None:
                        frames_q.append(None)
                        continue
                    cx = int(round(float(rec.centroid[idx, 0])))
                    cy = int(round(float(rec.centroid[idx, 1])))
                    h_i, w_i = bgr.shape[:2]
                    x0, y0 = cx - half, cy - half
                    patch = np.zeros((tile, tile, 3), dtype=np.uint8)
                    sx0, sy0 = max(0, x0), max(0, y0)
                    sx1, sy1 = min(w_i, x0 + tile), min(h_i, y0 + tile)
                    if sx1 > sx0 and sy1 > sy0:
                        patch[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = bgr[
                            sy0:sy1, sx0:sx1
                        ]
                    rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
                    qimg = QtGui.QImage(
                        rgb.data,
                        tile,
                        tile,
                        int(rgb.strides[0]),
                        QtGui.QImage.Format_RGB888,
                    ).copy()
                    frames_q.append(qimg)
                self._video_frames.append(frames_q)
        finally:
            for cap in caps.values():
                cap.release()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:  # noqa: N802
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        panel = _draw_panel_frame(painter, self.rect())

        if not self._bouts or self._results is None:
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(
                panel,
                QtCore.Qt.AlignCenter,
                "Select a syllable to preview its 3×3 exemplar grid (click tile to jump canvas).",
            )
            return

        rel_f = self._cursor - self._pre_frames
        painter.setPen(QtGui.QColor("#e2e8f0"))
        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)
        state_lbl = "Playing" if self._playing else "Paused"
        painter.drawText(
            panel.left() + 10,
            panel.top() + 16,
            f"3×3 Grid Preview ({state_lbl} | t={rel_f:+d}f) — click any tile to jump/replay",
        )

        grid_rect = panel.adjusted(6, 22, -6, -6)
        cols, rows = 3, 3
        cw = max(24, grid_rect.width() // cols)
        ch = max(24, grid_rect.height() // rows)
        bp_idx = {bp: i for i, bp in enumerate(self._results.bodyparts)}

        for idx, bout in enumerate(self._bouts[:9]):
            r, c = divmod(idx, cols)
            cell = QtCore.QRect(
                grid_rect.left() + c * cw + 2,
                grid_rect.top() + r * ch + 2,
                cw - 4,
                ch - 4,
            )
            painter.fillRect(cell, QtGui.QColor("#1e293b"))

            qimg = (
                self._video_frames[idx][self._cursor]
                if idx < len(self._video_frames)
                and self._cursor < len(self._video_frames[idx])
                else None
            )
            if qimg is not None and not qimg.isNull():
                scaled = qimg.scaled(
                    cell.size(),
                    QtCore.Qt.KeepAspectRatio,
                    QtCore.Qt.SmoothTransformation,
                )
                ox = cell.x() + (cell.width() - scaled.width()) // 2
                oy = cell.y() + (cell.height() - scaled.height()) // 2
                painter.drawImage(ox, oy, scaled)
            else:
                # Render crisp egocentric skeleton animation directly when no video is attached
                rec = self._results.recordings.get(bout.recording)
                if rec is not None and rec.ego_coords is not None:
                    t_idx = max(0, min(rec.syllable.size - 1, bout.start_idx + rel_f))
                    pose = (
                        rec.denoised_ego_coords[t_idx, :, :2]
                        if rec.denoised_ego_coords is not None
                        else rec.ego_coords[t_idx, :, :2]
                    )
                    span = max(20.0, float(np.max(np.abs(pose))) * 2.4)
                    scale = min(cell.width(), cell.height()) / span
                    pts = [
                        QtCore.QPointF(
                            cell.center().x() + float(p[0]) * scale,
                            cell.center().y() - float(p[1]) * scale,
                        )
                        for p in pose
                    ]
                    painter.setPen(QtGui.QPen(QtGui.QColor("#38bdf8"), 1.6))
                    for a, b_kp in self._results.skeleton:
                        ia, ib = bp_idx.get(a), bp_idx.get(b_kp)
                        if (
                            ia is not None
                            and ib is not None
                            and ia < len(pts)
                            and ib < len(pts)
                        ):
                            painter.drawLine(pts[ia], pts[ib])
                    painter.setBrush(QtGui.QColor("#f59e0b"))
                    painter.setPen(QtCore.Qt.NoPen)
                    for pt in pts:
                        painter.drawEllipse(pt, 2.3, 2.3)

            # Active bout indicator dot
            in_bout = 0 <= rel_f < bout.frame_count
            painter.setBrush(QtGui.QColor("#22c55e" if in_bout else "#64748b"))
            painter.setPen(QtCore.Qt.NoPen)
            painter.drawEllipse(
                QtCore.QPointF(cell.left() + 8, cell.top() + 8), 3.5, 3.5
            )
            painter.setPen(QtGui.QColor("#f8fafc"))
            painter.drawText(
                cell.adjusted(15, 1, -2, -2),
                QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft,
                f"#{bout.start_frame}",
            )

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        if not self._bouts:
            return
        pos = (
            event.position()
            if hasattr(event, "position")
            else QtCore.QPointF(event.pos())
        )
        grid_rect = self.rect().adjusted(8, 24, -8, -8)
        if not grid_rect.contains(int(pos.x()), int(pos.y())):
            return
        cw = max(1, grid_rect.width() // 3)
        ch = max(1, grid_rect.height() // 3)
        col = min(2, max(0, int((pos.x() - grid_rect.left()) // cw)))
        row = min(2, max(0, int((pos.y() - grid_rect.top()) // ch)))
        idx = row * 3 + col
        if 0 <= idx < len(self._bouts):
            b = self._bouts[idx]
            self.boutClicked.emit(b.recording, b.start_frame, b.end_frame)
            return
        super().mousePressEvent(event)


# ---------------------------------------------------------------------------
# 6. Hierarchical Syllable Similarity Dendrogram
# ---------------------------------------------------------------------------


class SyllableDendrogramCanvas(QtWidgets.QWidget):
    """Interactive hierarchical similarity dendrogram with cut threshold line."""

    syllableSelected = QtCore.Signal(int)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(360, 220)
        self._dend: Optional[SyllableDendrogram] = None
        self._cut_threshold: Optional[float] = None
        self._leaf_hits: List[Tuple[QtCore.QPointF, int]] = []

    def set_dendrogram(
        self,
        dend: Optional[SyllableDendrogram],
        *,
        cut_threshold: Optional[float] = None,
    ) -> None:
        self._dend = dend
        self._cut_threshold = cut_threshold
        self.update()

    def set_cut_threshold(self, threshold: Optional[float]) -> None:
        self._cut_threshold = threshold
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:  # noqa: N802
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        panel = _draw_panel_frame(painter, self.rect())
        self._leaf_hits = []

        dend = self._dend
        if dend is None or len(dend.syllables) < 2 or not dend.merges:
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(
                panel,
                QtCore.Qt.AlignCenter,
                "At least 2 syllables are required to draw the similarity dendrogram.",
            )
            return

        m = len(dend.syllables)
        font = painter.font()
        font.setBold(True)
        font.setPointSize(9)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#e2e8f0"))
        painter.drawText(
            panel.left() + 12,
            panel.top() + 18,
            f"Similarity Dendrogram ({dend.metric} / {dend.linkage})",
        )

        pad_l, pad_r, pad_t, pad_b = 46, 16, 30, 48
        plot = QtCore.QRectF(
            panel.left() + pad_l,
            panel.top() + pad_t,
            max(60, panel.width() - pad_l - pad_r),
            max(50, panel.height() - pad_t - pad_b),
        )
        max_d = max(1e-6, max(mg.distance for mg in dend.merges))

        x_pos: Dict[int, float] = {}
        y_pos: Dict[int, float] = {}
        for rank, leaf_idx in enumerate(dend.leaf_order):
            x_pos[leaf_idx] = plot.left() + ((rank + 0.5) / float(m)) * plot.width()
            y_pos[leaf_idx] = plot.bottom()

        font.setBold(False)
        font.setPointSize(8)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#94a3b8"))
        for frac in (0.0, 0.5, 1.0):
            yy = plot.bottom() - frac * plot.height()
            painter.drawText(int(panel.left() + 6), int(yy + 4), f"{frac * max_d:.2f}")

        for mg in dend.merges:
            xl, yl = x_pos[mg.left], y_pos[mg.left]
            xr, yr = x_pos[mg.right], y_pos[mg.right]
            ym = plot.bottom() - (mg.distance / max_d) * plot.height()
            x_pos[mg.cluster_id] = 0.5 * (xl + xr)
            y_pos[mg.cluster_id] = ym
            below_cut = (
                self._cut_threshold is not None and mg.distance <= self._cut_threshold
            )
            col = QtGui.QColor("#10b981" if below_cut else "#38bdf8")
            painter.setPen(QtGui.QPen(col, 2.0 if below_cut else 1.5))
            painter.drawLine(QtCore.QPointF(xl, yl), QtCore.QPointF(xl, ym))
            painter.drawLine(QtCore.QPointF(xl, ym), QtCore.QPointF(xr, ym))
            painter.drawLine(QtCore.QPointF(xr, ym), QtCore.QPointF(xr, yr))

        if self._cut_threshold is not None and 0.0 <= self._cut_threshold <= max_d:
            cy = plot.bottom() - (self._cut_threshold / max_d) * plot.height()
            painter.setPen(QtGui.QPen(QtGui.QColor("#f59e0b"), 1.3, QtCore.Qt.DashLine))
            painter.drawLine(
                QtCore.QPointF(plot.left(), cy), QtCore.QPointF(plot.right(), cy)
            )

        for leaf_idx in dend.leaf_order:
            syl = dend.syllables[leaf_idx]
            pt = QtCore.QPointF(x_pos[leaf_idx], plot.bottom())
            self._leaf_hits.append((pt, syl))
            painter.setBrush(QtGui.QColor(syllable_hex_color(syl)))
            painter.setPen(QtGui.QPen(QtGui.QColor("#f8fafc"), 1.0))
            painter.drawEllipse(pt, 4.5, 4.5)
            painter.setPen(QtGui.QColor("#e2e8f0"))
            painter.drawText(
                QtCore.QRectF(pt.x() - 18, plot.bottom() + 6, 36, 18),
                QtCore.Qt.AlignCenter,
                f"S{syl}",
            )

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        pos = (
            event.position()
            if hasattr(event, "position")
            else QtCore.QPointF(event.pos())
        )
        for pt, syl in self._leaf_hits:
            if math.hypot(pt.x() - pos.x(), pt.y() - pos.y()) <= 16.0:
                self.syllableSelected.emit(syl)
                return
        super().mousePressEvent(event)


# ---------------------------------------------------------------------------
# 7. Interactive Directed Syllable Transition & Group-Diff Graph
# ---------------------------------------------------------------------------


class TransitionGraphCanvas(QtWidgets.QWidget):
    """Circular Markov transition graph supporting pooled, per-group, and ΔP diff modes."""

    syllableSelected = QtCore.Signal(int)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(360, 240)
        self._summary: Optional[SyllableTransitionSummary] = None
        self._mode_key: str = "__all__"
        self._min_prob: float = 0.08
        self._selected_syllable: Optional[int] = None
        self._node_hits: List[Tuple[QtCore.QPointF, float, int]] = []

    def set_transitions(
        self,
        summary: Optional[SyllableTransitionSummary],
        *,
        mode_key: str = "__all__",
        min_prob: float = 0.08,
    ) -> None:
        self._summary = summary
        self._mode_key = str(mode_key or "__all__")
        self._min_prob = max(0.0, float(min_prob))
        self.update()

    def set_mode_and_threshold(self, mode_key: str, min_prob: float) -> None:
        self._mode_key = str(mode_key or "__all__")
        self._min_prob = max(0.0, float(min_prob))
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:  # noqa: N802
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        panel = _draw_panel_frame(painter, self.rect())
        self._node_hits = []

        summ = self._summary
        if summ is None or len(summ.syllables) == 0:
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(
                panel, QtCore.Qt.AlignCenter, "No syllable transition graph available."
            )
            return

        is_diff = self._mode_key in summ.group_diff_probs
        if is_diff:
            mat = summ.group_diff_probs[self._mode_key]
            title = f"Transition ΔP ({self._mode_key}) — Blue: +  Red: −"
        elif self._mode_key in summ.by_group_probs:
            mat = summ.by_group_probs[self._mode_key]
            title = f"Transition Graph: {self._mode_key}"
        else:
            mat = summ.probabilities
            title = f"Transition Graph (Entropy: {summ.entropy_bits:.2f} bits)"

        font = painter.font()
        font.setBold(True)
        font.setPointSize(9)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#e2e8f0"))
        painter.drawText(panel.left() + 12, panel.top() + 18, title)

        m = len(summ.syllables)
        cx = panel.center().x()
        cy = panel.center().y() + 8
        rad = min(panel.width(), panel.height() - 28) * 0.34
        coords = [
            QtCore.QPointF(
                cx + rad * math.cos(2.0 * math.pi * i / float(m) - math.pi * 0.5),
                cy + rad * math.sin(2.0 * math.pi * i / float(m) - math.pi * 0.5),
            )
            for i in range(m)
        ]

        # Draw edges
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                val = float(mat[i, j])
                mag = abs(val)
                if mag < self._min_prob:
                    continue
                syl_i, syl_j = summ.syllables[i], summ.syllables[j]
                focused = (
                    self._selected_syllable is None
                    or self._selected_syllable in (syl_i, syl_j)
                )
                if is_diff:
                    col = QtGui.QColor("#38bdf8" if val >= 0.0 else "#f43f5e")
                else:
                    col = QtGui.QColor("#38bdf8")
                col.setAlpha(220 if focused else 45)
                pen = QtGui.QPen(col, 1.0 + 4.0 * min(1.0, mag))
                painter.setPen(pen)
                painter.setBrush(QtCore.Qt.NoBrush)

                p1, p2 = coords[i], coords[j]
                dx, dy = p2.x() - p1.x(), p2.y() - p1.y()
                dist = max(1.0, math.hypot(dx, dy))
                ctrl = QtCore.QPointF(
                    0.5 * (p1.x() + p2.x()) - (dy / dist) * 18.0,
                    0.5 * (p1.y() + p2.y()) + (dx / dist) * 18.0,
                )
                path = QtGui.QPainterPath(p1)
                path.quadTo(ctrl, p2)
                painter.drawPath(path)

        # Draw nodes
        max_u = max(1e-6, float(np.max(summ.usage)) if summ.usage.size else 1.0)
        font.setPointSize(8)
        painter.setFont(font)
        for i, syl in enumerate(summ.syllables):
            pt = coords[i]
            u = float(summ.usage[i]) if i < summ.usage.size else 0.0
            nr = 10.0 + 11.0 * math.sqrt(max(0.0, u / max_u))
            self._node_hits.append((pt, nr + 4.0, syl))
            is_sel = self._selected_syllable == syl
            painter.setBrush(QtGui.QColor(syllable_hex_color(syl)))
            painter.setPen(QtGui.QPen(QtGui.QColor("#f8fafc"), 2.2 if is_sel else 1.2))
            painter.drawEllipse(pt, nr, nr)
            painter.setPen(QtGui.QColor("#ffffff"))
            painter.drawText(
                QtCore.QRectF(pt.x() - nr, pt.y() - nr, nr * 2.0, nr * 2.0),
                QtCore.Qt.AlignCenter,
                str(syl),
            )

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        pos = (
            event.position()
            if hasattr(event, "position")
            else QtCore.QPointF(event.pos())
        )
        for pt, hit_r, syl in self._node_hits:
            if math.hypot(pt.x() - pos.x(), pt.y() - pos.y()) <= hit_r:
                self._selected_syllable = (
                    None if self._selected_syllable == syl else syl
                )
                self.update()
                self.syllableSelected.emit(syl)
                return
        super().mousePressEvent(event)
