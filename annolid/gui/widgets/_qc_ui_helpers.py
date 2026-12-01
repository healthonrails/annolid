"""Shared theme-aware Qt helpers for Quality Control tables, sorting, and badges.

Pure ``qtpy`` + stdlib only so lean ``annolid[gui]`` startup stays untouched.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

from qtpy import QtCore, QtGui, QtWidgets

SEVERITY_SORT_RANK = {
    "error": 3,
    "fail": 3,
    "failed": 3,
    "warning": 2,
    "warn": 2,
    "info": 1,
    "pass": 0,
    "passed": 0,
    "ok": 0,
}


def is_dark_palette(widget: Optional[QtWidgets.QWidget] = None) -> bool:
    """Return True when the active widget/application palette has a dark base."""
    pal = widget.palette() if widget is not None else QtWidgets.QApplication.palette()
    base = pal.color(QtGui.QPalette.Base)
    return base.lightness() < 128


def severity_color(
    severity: str, *, widget: Optional[QtWidgets.QWidget] = None
) -> Optional[QtGui.QColor]:
    """Return a high-contrast foreground color for a QC severity or gate label."""
    key = str(severity or "").strip().lower()
    dark = is_dark_palette(widget)
    if key in {"error", "fail", "failed", "missing_image", "negative_conflict"}:
        return QtGui.QColor("#f87171" if dark else "#b91c1c")
    if key in {"warning", "warn", "empty"}:
        return QtGui.QColor("#fbbf24" if dark else "#b45309")
    if key in {"info", "negative"}:
        return QtGui.QColor("#60a5fa" if dark else "#1d4ed8")
    if key in {"pass", "passed", "ok", "valid"}:
        return QtGui.QColor("#4ade80" if dark else "#15803d")
    return None


def apply_severity_style(
    item: QtWidgets.QTableWidgetItem,
    severity: str,
    *,
    widget: Optional[QtWidgets.QWidget] = None,
) -> None:
    """Apply consistent, theme-aware foreground color and emphasis to a severity cell."""
    color = severity_color(severity, widget=widget)
    if color is not None:
        item.setForeground(QtGui.QBrush(color))
    key = str(severity or "").strip().lower()
    if key in {"error", "fail", "failed", "negative_conflict"}:
        font = item.font()
        font.setBold(True)
        item.setFont(font)


def apply_status_label_style(
    label: QtWidgets.QLabel,
    status: str,
) -> None:
    """Apply theme-aware status emphasis to a KPI value or status summary label."""
    color = severity_color(status, widget=label)
    if color is None:
        label.setStyleSheet("")
    else:
        label.setStyleSheet(f"color: {color.name()}; font-weight: 700;")


def infer_sort_key(value: Any, *, is_severity: bool = False) -> Any:
    """Derive a natural numeric or severity sort key for table cell values."""
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    text = str(value).strip()
    if not text or text == "—":
        return None
    low = text.lower()
    if is_severity and low in SEVERITY_SORT_RANK:
        return float(SEVERITY_SORT_RANK[low])
    numeric_candidate = text[:-1].strip() if text.endswith("%") else text
    try:
        fval = float(numeric_candidate)
        if math.isfinite(fval):
            return fval
    except ValueError:
        pass
    return low


class SortableTableWidgetItem(QtWidgets.QTableWidgetItem):
    """QTableWidgetItem supporting natural numeric and severity sorting."""

    def __init__(
        self,
        text: str,
        *,
        sort_key: Any = None,
    ) -> None:
        super().__init__(text)
        self._sort_key = sort_key

    def __lt__(self, other: QtWidgets.QTableWidgetItem) -> bool:
        if isinstance(other, SortableTableWidgetItem):
            a = self._sort_key
            b = other._sort_key
            if a is None and b is None:
                return False
            if a is None:
                return False
            if b is None:
                return True
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                return float(a) < float(b)
            return str(a) < str(b)
        return super().__lt__(other)


def populate_sortable_table(
    table: QtWidgets.QTableWidget,
    rows: Sequence[Sequence[Any]],
    *,
    frame_targets: Optional[Sequence[Optional[int]]] = None,
    severity_col: Optional[int] = None,
    row_payloads: Optional[Sequence[Any]] = None,
    align_right_cols: Sequence[int] = (),
) -> None:
    """Populate a QTableWidget safely with numeric/severity sorting and optional metadata."""
    was_sorting = table.isSortingEnabled()
    table.setSortingEnabled(False)
    table.setRowCount(len(rows))
    right_set = set(align_right_cols)
    for r_idx, row in enumerate(rows):
        target_frame = (
            frame_targets[r_idx]
            if frame_targets is not None and r_idx < len(frame_targets)
            else None
        )
        payload = (
            row_payloads[r_idx]
            if row_payloads is not None and r_idx < len(row_payloads)
            else None
        )
        for c_idx, cell in enumerate(row):
            txt = "—" if cell is None else str(cell)
            is_sev = severity_col is not None and c_idx == severity_col
            item = SortableTableWidgetItem(
                txt, sort_key=infer_sort_key(cell, is_severity=is_sev)
            )
            if c_idx in right_set:
                item.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            if is_sev:
                apply_severity_style(item, txt, widget=table)
            if c_idx == 0:
                if target_frame is not None:
                    item.setData(QtCore.Qt.UserRole, int(target_frame))
                if payload is not None:
                    item.setData(QtCore.Qt.UserRole + 1, payload)
            table.setItem(r_idx, c_idx, item)
    table.resizeColumnsToContents()
    table.setSortingEnabled(was_sorting)
