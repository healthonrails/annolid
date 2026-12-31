from __future__ import annotations

from datetime import datetime
from typing import Iterable, Optional

from qtpy import QtCore, QtWidgets


class PdfReadingLogWidget(QtWidgets.QWidget):
    """Per-PDF reading activity log with snippets and click-to-jump navigation."""

    entry_activated = QtCore.Signal(dict)
    clear_requested = QtCore.Signal()

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        title = QtWidgets.QLabel("Reading Log", self)
        title.setStyleSheet("font-weight: 600;")
        self.count_label = QtWidgets.QLabel("0 events", self)
        self.count_label.setStyleSheet("opacity: 0.72; font-size: 11px;")
        self.clear_button = QtWidgets.QPushButton("Clear", self)
        self.clear_button.setFixedHeight(24)
        self.clear_button.clicked.connect(self.clear_requested.emit)
        header.addWidget(title, 0)
        header.addWidget(self.count_label, 1)
        header.addWidget(self.clear_button, 0)
        layout.addLayout(header)

        self.empty_label = QtWidgets.QLabel(
            "No activity yet. Double-click any paragraph or click Read Page to track bookmarks, notes, and reading positions.",
            self,
        )
        self.empty_label.setWordWrap(True)
        self.empty_label.setAlignment(QtCore.Qt.AlignCenter)
        self.empty_label.setStyleSheet(
            "opacity: 0.70; padding: 14px 10px; font-size: 11.5px;"
        )
        layout.addWidget(self.empty_label)

        self.list_widget = QtWidgets.QListWidget(self)
        self.list_widget.setUniformItemSizes(False)
        self.list_widget.setWordWrap(True)
        self.list_widget.setAlternatingRowColors(True)
        self.list_widget.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.list_widget.setToolTip("Click an event to jump back to that page or note")
        self.list_widget.itemActivated.connect(self._on_item_activated)
        self.list_widget.itemClicked.connect(self._on_item_activated)
        layout.addWidget(self.list_widget, 1)
        self._refresh_empty_state()

    def _refresh_empty_state(self) -> None:
        count = self.list_widget.count()
        self.count_label.setText(f"{count} event" if count == 1 else f"{count} events")
        self.empty_label.setVisible(count == 0)
        self.list_widget.setVisible(count > 0)
        self.clear_button.setEnabled(count > 0)

    def clear(self) -> None:
        self.list_widget.clear()
        self._refresh_empty_state()

    def set_entries(self, entries: Iterable[dict]) -> None:
        self.list_widget.clear()
        for entry in entries:
            self._append_item(entry, scroll=False)
        if self.list_widget.count() > 0:
            self.list_widget.scrollToBottom()
        self._refresh_empty_state()

    def add_entry(self, entry: dict) -> None:
        self._append_item(entry, scroll=True)
        self._refresh_empty_state()

    def _append_item(self, entry: dict, *, scroll: bool) -> None:
        if not isinstance(entry, dict):
            return
        text = self._format_entry(entry)
        if not text:
            return
        item = QtWidgets.QListWidgetItem(text)
        item.setData(QtCore.Qt.UserRole, dict(entry))
        item.setToolTip(self._format_tooltip(entry, text))
        self.list_widget.addItem(item)
        if scroll:
            self.list_widget.scrollToBottom()

    @staticmethod
    def _format_timestamp(entry: dict) -> str:
        ts_raw = entry.get("ts")
        try:
            ts = float(ts_raw) if ts_raw is not None else 0.0
        except Exception:
            ts = 0.0
        if ts > 0:
            try:
                return datetime.fromtimestamp(ts).strftime("%H:%M:%S")
            except Exception:
                return ""
        return ""

    @classmethod
    def _format_entry(cls, entry: dict) -> str:
        time_str = cls._format_timestamp(entry)
        label = str(entry.get("label") or entry.get("type") or "Event").strip()
        if not label:
            label = "Event"
        page = entry.get("pageNum")
        page_str = ""
        try:
            p = int(page) if page is not None else 0
            if p > 0:
                page_str = f"p.{p}"
        except Exception:
            page_str = ""
        snippet = " ".join(str(entry.get("snippet") or "").split()).strip()
        if len(snippet) > 64:
            snippet = snippet[:61].rstrip() + "…"

        parts = []
        if time_str:
            parts.append(f"[{time_str}]")
        parts.append(label)
        if page_str:
            parts.append(f"· {page_str}")
        head = " ".join(parts).strip()
        if snippet:
            return f"{head}\n“{snippet}”"
        return head

    @classmethod
    def _format_tooltip(cls, entry: dict, fallback: str) -> str:
        snippet = " ".join(str(entry.get("snippet") or "").split()).strip()
        if not snippet:
            return fallback
        time_str = cls._format_timestamp(entry)
        label = str(entry.get("label") or entry.get("type") or "Event").strip()
        page = entry.get("pageNum")
        page_part = f" (Page {int(page)})" if isinstance(page, int) and page > 0 else ""
        prefix = f"[{time_str}] " if time_str else ""
        return f"{prefix}{label}{page_part}\n\n{snippet}"

    def _on_item_activated(self, item: QtWidgets.QListWidgetItem) -> None:
        if item is None:
            return
        payload = item.data(QtCore.Qt.UserRole)
        if isinstance(payload, dict):
            self.entry_activated.emit(payload)


__all__ = ["PdfReadingLogWidget"]
