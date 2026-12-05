"""Interactive Bidirectional VOS Disagreement Verification & Span Triage dialog.

Pure Qt implementation (no eager ``pandas`` or ``matplotlib`` imports) so it stays
compatible with lean ``annolid[gui]`` installations and frozen desktop bundles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from qtpy import QtCore, QtGui, QtWidgets

from annolid.postprocessing._identity_common import load_annotation_frames
from annolid.postprocessing.bidirectional_verification import (
    BidirectionalVerificationError,
    BidirectionalVerificationResult,
    compare_bidirectional_tracks,
    resolve_disagreement_span,
    swap_span_identities,
)

__all__ = ["MaskPassPreviewCanvas", "BidirectionalVerifyDialog"]

_MASK_COLORS: Tuple[str, ...] = (
    "#38bdf8",
    "#f97316",
    "#4ade80",
    "#e879f9",
    "#facc15",
    "#f87171",
)


class MaskPassPreviewCanvas(QtWidgets.QWidget):
    """Lightweight ``QPainter`` polygon preview for one tracking pass at a span midpoint."""

    def __init__(self, title: str, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._title = title
        self._shapes: List[Tuple[str, List[Tuple[float, float]]]] = []
        self._frame_size: Tuple[float, float] = (640.0, 480.0)
        self._frame_idx: Optional[int] = None
        self.setMinimumSize(220, 145)

    def set_frame_shapes(
        self,
        frame_idx: Optional[int],
        shapes: List[Tuple[str, List[Tuple[float, float]]]],
        *,
        image_size: Tuple[float, float] = (640.0, 480.0),
    ) -> None:
        self._frame_idx = frame_idx
        self._shapes = list(shapes)
        self._frame_size = (
            max(1.0, float(image_size[0])),
            max(1.0, float(image_size[1])),
        )
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        rect = self.rect()
        painter.fillRect(rect, QtGui.QColor("#0f172a"))
        painter.setPen(QtGui.QPen(QtGui.QColor("#334155"), 1))
        painter.drawRect(rect.adjusted(0, 0, -1, -1))

        hdr = (
            f"{self._title} (Frame {self._frame_idx})"
            if self._frame_idx is not None
            else self._title
        )
        painter.setPen(QtGui.QColor("#e2e8f0"))
        painter.drawText(8, 16, hdr)

        if not self._shapes:
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(rect, QtCore.Qt.AlignCenter, "No shapes on frame")
            return

        pad = 22.0
        w = max(20.0, float(rect.width()) - 2.0 * pad)
        h = max(20.0, float(rect.height()) - pad - 10.0)
        sx = w / self._frame_size[0]
        sy = h / self._frame_size[1]
        scale = min(sx, sy)
        ox = pad + 0.5 * (w - self._frame_size[0] * scale)
        oy = pad + 0.5 * (h - self._frame_size[1] * scale)

        label_names = sorted({lbl for lbl, _ in self._shapes})
        cmap = {
            lbl: QtGui.QColor(_MASK_COLORS[i % len(_MASK_COLORS)])
            for i, lbl in enumerate(label_names)
        }
        for lbl, pts in self._shapes:
            if len(pts) < 2:
                continue
            col = QtGui.QColor(cmap[lbl])
            fill_col = QtGui.QColor(col)
            fill_col.setAlpha(95)
            painter.setPen(QtGui.QPen(col, 2.0))
            painter.setBrush(fill_col)
            qpts = [QtCore.QPointF(ox + x * scale, oy + y * scale) for x, y in pts]
            if len(qpts) >= 3:
                painter.drawPolygon(QtGui.QPolygonF(qpts))
            else:
                painter.drawRect(QtCore.QRectF(qpts[0], qpts[1]))
            cx = sum(p.x() for p in qpts) / len(qpts)
            cy = sum(p.y() for p in qpts) / len(qpts)
            painter.setPen(QtGui.QColor("#ffffff"))
            painter.drawText(QtCore.QPointF(cx + 3.0, cy), lbl)


class BidirectionalVerifyDialog(QtWidgets.QDialog):
    """Compare forward vs. reverse tracking folders, jump to swap frames, and resolve spans."""

    jumpToFrameRequested = QtCore.Signal(int)

    def __init__(
        self,
        *,
        forward_dir: Optional[Path | str] = None,
        backward_dir: Optional[Path | str] = None,
        merged_dir: Optional[Path | str] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Bidirectional VOS Verification & Swap Triage")
        self.resize(840, 560)
        self._last_result: Optional[BidirectionalVerificationResult] = None
        self._fwd_frame_cache: Dict[
            int, Tuple[Tuple[float, float], List[Tuple[str, List[Tuple[float, float]]]]]
        ] = {}
        self._bwd_frame_cache: Dict[
            int, Tuple[Tuple[float, float], List[Tuple[str, List[Tuple[float, float]]]]]
        ] = {}
        self._build_ui()
        if forward_dir:
            self.forward_edit.setText(str(Path(forward_dir).expanduser().resolve()))
        if backward_dir:
            self.backward_edit.setText(str(Path(backward_dir).expanduser().resolve()))
        if merged_dir:
            self.merged_edit.setText(str(Path(merged_dir).expanduser().resolve()))

    @property
    def last_result(self) -> Optional[BidirectionalVerificationResult]:
        return self._last_result

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        form = QtWidgets.QGridLayout()
        self.forward_edit = QtWidgets.QLineEdit(self)
        self.forward_edit.setPlaceholderText(
            "Forward tracking pass folder (LabelMe JSON / NDJSON)"
        )
        fwd_btn = QtWidgets.QPushButton("Browse…", self)
        fwd_btn.clicked.connect(
            lambda: self._pick_dir(self.forward_edit, "Forward Pass Folder")
        )

        self.backward_edit = QtWidgets.QLineEdit(self)
        self.backward_edit.setPlaceholderText(
            "Reverse tracking pass folder (LabelMe JSON / NDJSON)"
        )
        bwd_btn = QtWidgets.QPushButton("Browse…", self)
        bwd_btn.clicked.connect(
            lambda: self._pick_dir(self.backward_edit, "Backward Pass Folder")
        )

        self.merged_edit = QtWidgets.QLineEdit(self)
        self.merged_edit.setPlaceholderText(
            "(Optional) Verified merged output folder for span resolution"
        )
        mrg_btn = QtWidgets.QPushButton("Browse…", self)
        mrg_btn.clicked.connect(
            lambda: self._pick_dir(self.merged_edit, "Merged Output Folder")
        )

        form.addWidget(QtWidgets.QLabel("Forward Folder:"), 0, 0)
        form.addWidget(self.forward_edit, 0, 1)
        form.addWidget(fwd_btn, 0, 2)
        form.addWidget(QtWidgets.QLabel("Backward Folder:"), 1, 0)
        form.addWidget(self.backward_edit, 1, 1)
        form.addWidget(bwd_btn, 1, 2)
        form.addWidget(QtWidgets.QLabel("Merged Output:"), 2, 0)
        form.addWidget(self.merged_edit, 2, 1)
        form.addWidget(mrg_btn, 2, 2)
        root.addLayout(form)

        opts = QtWidgets.QHBoxLayout()
        opts.addWidget(QtWidgets.QLabel("Min IoU:"))
        self.iou_spin = QtWidgets.QDoubleSpinBox(self)
        self.iou_spin.setRange(0.05, 0.99)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.setDecimals(2)
        self.iou_spin.setValue(0.50)
        opts.addWidget(self.iou_spin)
        opts.addSpacing(12)
        opts.addWidget(QtWidgets.QLabel("Merge gap (frames):"))
        self.gap_spin = QtWidgets.QSpinBox(self)
        self.gap_spin.setRange(0, 100)
        self.gap_spin.setValue(2)
        opts.addWidget(self.gap_spin)
        opts.addStretch(1)
        self.compare_btn = QtWidgets.QPushButton("Compare Passes", self)
        self.compare_btn.clicked.connect(self.run_comparison)
        opts.addWidget(self.compare_btn)
        root.addLayout(opts)

        self.summary_label = QtWidgets.QLabel(
            "Select Forward and Backward tracking folders, then click Compare Passes to isolate disagreement spans.",
            self,
        )
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)

        self.spans_table = QtWidgets.QTableWidget(0, 6, self)
        self.spans_table.setHorizontalHeaderLabels(
            ["Rank", "Frame Span", "Kind", "Min IoU", "Affected", "Summary"]
        )
        self.spans_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.spans_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.spans_table.horizontalHeader().setStretchLastSection(True)
        self.spans_table.itemSelectionChanged.connect(self._update_side_by_side_preview)
        self.spans_table.cellDoubleClicked.connect(self._jump_to_selected_span)
        root.addWidget(self.spans_table, 1)

        preview_row = QtWidgets.QHBoxLayout()
        self.fwd_preview = MaskPassPreviewCanvas("Forward Pass", self)
        self.bwd_preview = MaskPassPreviewCanvas("Backward Pass", self)
        preview_row.addWidget(self.fwd_preview, 1)
        preview_row.addWidget(self.bwd_preview, 1)
        root.addLayout(preview_row)

        footer = QtWidgets.QHBoxLayout()
        self.jump_btn = QtWidgets.QPushButton("Jump to Midpoint Frame", self)
        self.jump_btn.clicked.connect(self._jump_to_selected_span)
        self.accept_fwd_btn = QtWidgets.QPushButton("Accept Forward for Span", self)
        self.accept_fwd_btn.clicked.connect(lambda: self._resolve_selected("forward"))
        self.accept_bwd_btn = QtWidgets.QPushButton("Accept Backward for Span", self)
        self.accept_bwd_btn.clicked.connect(lambda: self._resolve_selected("backward"))
        self.swap_ids_btn = QtWidgets.QPushButton("Swap IDs Here", self)
        self.swap_ids_btn.setToolTip(
            "Swap the two affected instance labels across the selected disagreement span into Merged Output"
        )
        self.swap_ids_btn.clicked.connect(self._swap_ids_selected)
        close_btn = QtWidgets.QPushButton("Close", self)
        close_btn.clicked.connect(self.accept)
        footer.addWidget(self.jump_btn)
        footer.addWidget(self.accept_fwd_btn)
        footer.addWidget(self.accept_bwd_btn)
        footer.addWidget(self.swap_ids_btn)
        footer.addStretch(1)
        footer.addWidget(close_btn)
        root.addLayout(footer)

    def _pick_dir(self, target_edit: QtWidgets.QLineEdit, title: str) -> None:
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, title, target_edit.text().strip() or str(Path.cwd())
        )
        if chosen:
            target_edit.setText(chosen)

    def run_comparison(self) -> Optional[BidirectionalVerificationResult]:
        fwd = self.forward_edit.text().strip()
        bwd = self.backward_edit.text().strip()
        if not fwd or not bwd:
            self.summary_label.setText(
                "Specify both Forward and Backward tracking folders first."
            )
            return None
        merged = self.merged_edit.text().strip() or None
        try:
            res = compare_bidirectional_tracks(
                fwd,
                bwd,
                iou_threshold=float(self.iou_spin.value()),
                merge_gap_frames=int(self.gap_spin.value()),
                merged_output_dir=merged,
            )
        except (
            BidirectionalVerificationError,
            FileNotFoundError,
            ValueError,
            OSError,
        ) as exc:
            self.summary_label.setText(f"Verification failed: {exc}")
            return None

        self._last_result = res
        self._fwd_frame_cache = self._load_preview_cache(fwd)
        self._bwd_frame_cache = self._load_preview_cache(bwd)
        self.spans_table.setRowCount(len(res.spans))
        for row_idx, sp in enumerate(res.spans):
            cells = [
                str(sp.rank),
                f"{sp.frame_start}-{sp.frame_end} ({sp.frame_count}f)",
                sp.kind,
                f"{sp.min_iou:.2f}",
                ", ".join(sp.affected_instances),
                sp.summary,
            ]
            for col_idx, txt in enumerate(cells):
                self.spans_table.setItem(
                    row_idx, col_idx, QtWidgets.QTableWidgetItem(txt)
                )
        self.summary_label.setText(
            f"Verified {res.agreed_frames}/{res.total_frames} frames ({res.verified_frame_pct:.2f}%) · "
            f"Review burden: {res.review_burden_pct:.2f}% ({len(res.spans)} span(s); "
            f"swaps={res.identity_swap_frames}, divergence={res.mask_divergence_frames}, missing={res.missing_instance_frames})."
        )
        if res.spans:
            self.spans_table.selectRow(0)
            self._update_side_by_side_preview()
        return res

    @staticmethod
    def _load_preview_cache(
        folder: str,
    ) -> Dict[
        int, Tuple[Tuple[float, float], List[Tuple[str, List[Tuple[float, float]]]]]
    ]:
        cache: Dict[
            int, Tuple[Tuple[float, float], List[Tuple[str, List[Tuple[float, float]]]]]
        ] = {}
        try:
            records, _meta = load_annotation_frames(Path(folder))
        except Exception:
            return cache
        for rec in records:
            payload = rec.payload or {}
            w = float(payload.get("imageWidth") or 640.0)
            h = float(payload.get("imageHeight") or 480.0)
            shapes: List[Tuple[str, List[Tuple[float, float]]]] = []
            for sh in payload.get("shapes") or ():
                if not isinstance(sh, dict):
                    continue
                lbl = str(sh.get("label") or "").strip()
                pts = [
                    (float(p[0]), float(p[1]))
                    for p in (sh.get("points") or ())
                    if isinstance(p, (list, tuple)) and len(p) >= 2
                ]
                if lbl and len(pts) >= 2:
                    shapes.append((lbl, pts))
                    max_x = max(p[0] for p in pts)
                    max_y = max(p[1] for p in pts)
                    w = max(w, max_x + 10.0)
                    h = max(h, max_y + 10.0)
            cache[int(rec.frame_number)] = ((w, h), shapes)
        return cache

    def _update_side_by_side_preview(self) -> None:
        sp = self._selected_span()
        if sp is None:
            self.fwd_preview.set_frame_shapes(None, [])
            self.bwd_preview.set_frame_shapes(None, [])
            return
        mid = int(sp.midpoint_frame)
        f_sz, f_shapes = self._fwd_frame_cache.get(mid, ((640.0, 480.0), []))
        b_sz, b_shapes = self._bwd_frame_cache.get(mid, ((640.0, 480.0), []))
        self.fwd_preview.set_frame_shapes(mid, f_shapes, image_size=f_sz)
        self.bwd_preview.set_frame_shapes(mid, b_shapes, image_size=b_sz)

    def _selected_span(self):
        if self._last_result is None:
            return None
        row = self.spans_table.currentRow()
        if row < 0 or row >= len(self._last_result.spans):
            return None
        return self._last_result.spans[row]

    def _jump_to_selected_span(self, *_args: object) -> None:
        sp = self._selected_span()
        if sp is not None:
            self.jumpToFrameRequested.emit(int(sp.midpoint_frame))

    def _resolve_selected(self, choice: str) -> None:
        sp = self._selected_span()
        merged = self.merged_edit.text().strip()
        if sp is None:
            self.summary_label.setText("Select a disagreement span row first.")
            return
        if not merged:
            self.summary_label.setText(
                "Specify a Merged Output folder to write resolved span annotations."
            )
            return
        try:
            updated = resolve_disagreement_span(
                merged,
                self.forward_edit.text().strip(),
                self.backward_edit.text().strip(),
                frame_start=sp.frame_start,
                frame_end=sp.frame_end,
                choice=choice,
            )
            row = self.spans_table.currentRow()
            if row >= 0:
                self.spans_table.setItem(
                    row, 2, QtWidgets.QTableWidgetItem(f"resolved_{choice}")
                )
            self.summary_label.setText(
                f"Resolved span [{sp.frame_start}-{sp.frame_end}] using {choice} pass ({updated} frame(s) written)."
            )
        except (BidirectionalVerificationError, FileNotFoundError, OSError) as exc:
            self.summary_label.setText(f"Resolution failed: {exc}")

    def _swap_ids_selected(self) -> None:
        sp = self._selected_span()
        merged = self.merged_edit.text().strip()
        if sp is None:
            self.summary_label.setText("Select a disagreement span row first.")
            return
        if not merged:
            self.summary_label.setText(
                "Specify a Merged Output folder to write swapped span annotations."
            )
            return
        affected = [str(a).strip() for a in sp.affected_instances if str(a).strip()]
        if len(affected) < 2:
            self.summary_label.setText(
                "Swap IDs Here requires at least 2 affected instance labels in the span."
            )
            return
        try:
            updated = swap_span_identities(
                merged,
                self.forward_edit.text().strip(),
                frame_start=sp.frame_start,
                frame_end=sp.frame_end,
                label_a=affected[0],
                label_b=affected[1],
            )
            row = self.spans_table.currentRow()
            if row >= 0:
                self.spans_table.setItem(
                    row,
                    2,
                    QtWidgets.QTableWidgetItem(f"swapped_{affected[0]}_{affected[1]}"),
                )
            self.summary_label.setText(
                f"Swapped {affected[0]} <-> {affected[1]} across [{sp.frame_start}-{sp.frame_end}] ({updated} frame(s) written)."
            )
        except (BidirectionalVerificationError, FileNotFoundError, OSError) as exc:
            self.summary_label.setText(f"Swap failed: {exc}")
