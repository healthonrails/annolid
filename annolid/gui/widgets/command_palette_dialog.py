"""Keyboard-first Command Palette (Ctrl+K) for Annolid GUI actions and studios.

Discovers actions dynamically from the main window's menu bar so every menu
entry, workbench, dialog, and conversion tool is instantly searchable by label,
category breadcrumb, tooltip, or keyboard shortcut.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, List, Optional, Sequence

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt

__all__ = [
    "CommandPaletteDialog",
    "CommandPaletteEntry",
    "clean_mnemonic_text",
    "collect_window_menu_actions",
    "filter_command_entries",
    "score_command_match",
]

_MNEMONIC_RE = re.compile(r"&([^&])")


def clean_mnemonic_text(text: str) -> str:
    """Remove Qt mnemonic '&' accelerators while preserving literal '&&'."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    placeholder = "\x00AMP\x00"
    escaped = raw.replace("&&", placeholder)
    cleaned = _MNEMONIC_RE.sub(r"\1", escaped)
    return cleaned.replace(placeholder, "&").strip()


@dataclass(frozen=True)
class CommandPaletteEntry:
    """One searchable GUI command bound to a live ``QAction``."""

    label: str
    category: str
    shortcut: str
    tip: str
    action: QtWidgets.QAction

    @property
    def display_title(self) -> str:
        if self.category:
            return f"{self.category} › {self.label}"
        return self.label

    @property
    def searchable_text(self) -> str:
        return f"{self.label} {self.category} {self.shortcut} {self.tip}".lower()


def collect_window_menu_actions(
    window: Any,
    *,
    include_disabled: bool = False,
) -> List[CommandPaletteEntry]:
    """Walk ``window.menuBar()`` recursively and collect unique actionable commands."""
    menu_bar_fn = getattr(window, "menuBar", None)
    menu_bar = menu_bar_fn() if callable(menu_bar_fn) else None
    if menu_bar is None:
        return []

    entries: List[CommandPaletteEntry] = []
    seen_ids: set[int] = set()

    def _walk_menu(menu: QtWidgets.QMenu, trail: Sequence[str]) -> None:
        for act in menu.actions():
            if act is None or act.isSeparator():
                continue
            submenu = act.menu()
            if submenu is not None:
                sub_title = clean_mnemonic_text(act.text() or submenu.title())
                next_trail = (*trail, sub_title) if sub_title else tuple(trail)
                _walk_menu(submenu, next_trail)
                continue
            if not include_disabled and not act.isEnabled():
                continue
            label = clean_mnemonic_text(act.text())
            if not label or label.startswith("("):
                continue
            aid = id(act)
            if aid in seen_ids:
                continue
            seen_ids.add(aid)
            shortcut_text = ""
            try:
                seq = act.shortcut()
                if not seq.isEmpty():
                    shortcut_text = seq.toString(QtGui.QKeySequence.NativeText)
            except Exception:
                shortcut_text = ""
            tip_text = clean_mnemonic_text(act.statusTip() or act.toolTip() or "")
            if tip_text == label:
                tip_text = ""
            entries.append(
                CommandPaletteEntry(
                    label=label,
                    category=" › ".join(t for t in trail if t),
                    shortcut=shortcut_text,
                    tip=tip_text,
                    action=act,
                )
            )

    for top_act in menu_bar.actions():
        top_menu = top_act.menu() if top_act is not None else None
        if top_menu is None:
            continue
        top_title = clean_mnemonic_text(top_act.text() or top_menu.title())
        _walk_menu(top_menu, (top_title,) if top_title else ())

    return entries


def _is_subsequence(needle: str, haystack: str) -> bool:
    it = iter(haystack)
    return all(ch in it for ch in needle)


def score_command_match(query: str, entry: CommandPaletteEntry) -> Optional[int]:
    """Return a match score (higher is better) or ``None`` if query does not match."""
    q = str(query or "").strip().lower()
    if not q:
        return 0
    tokens = [tok for tok in q.split() if tok]
    if not tokens:
        return 0

    label_l = entry.label.lower()
    cat_l = entry.category.lower()
    tip_l = entry.tip.lower()
    short_l = entry.shortcut.lower()
    full_l = entry.searchable_text

    total = 0
    for tok in tokens:
        if label_l.startswith(tok):
            total += 120
        elif tok in label_l:
            total += 90
        elif tok in cat_l:
            total += 55
        elif tok in short_l:
            total += 50
        elif tok in tip_l:
            total += 35
        elif len(tok) >= 2 and _is_subsequence(tok, label_l):
            total += 20
        elif len(tok) >= 3 and _is_subsequence(tok, full_l):
            total += 10
        else:
            return None

    # Mild bonus for matching the full query phrase directly in the label.
    if q in label_l:
        total += 40
    return total


def filter_command_entries(
    entries: Sequence[CommandPaletteEntry], query: str
) -> List[CommandPaletteEntry]:
    """Filter and rank entries by match score while preserving menu order on ties."""
    q = str(query or "").strip()
    if not q:
        return list(entries)
    scored: List[tuple[int, int, CommandPaletteEntry]] = []
    for idx, entry in enumerate(entries):
        sc = score_command_match(q, entry)
        if sc is not None:
            scored.append((sc, -idx, entry))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored]


class CommandPaletteDialog(QtWidgets.QDialog):
    """Modal keyboard-driven Command Palette dialog (Ctrl+K)."""

    def __init__(
        self,
        owner_window: Any,
        *,
        entries: Optional[Sequence[CommandPaletteEntry]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._owner_window = owner_window
        self._all_entries: List[CommandPaletteEntry] = (
            list(entries)
            if entries is not None
            else collect_window_menu_actions(owner_window)
        )
        self._filtered_entries: List[CommandPaletteEntry] = []
        self._executed_entry: Optional[CommandPaletteEntry] = None

        self.setWindowTitle(self.tr("Command Palette"))
        self.setMinimumSize(560, 420)
        self.setModal(True)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 10)
        layout.setSpacing(8)

        self.search_edit = QtWidgets.QLineEdit(self)
        self.search_edit.setPlaceholderText(
            self.tr("Type a command, studio, analysis tool, or shortcut…")
        )
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.installEventFilter(self)
        layout.addWidget(self.search_edit)

        self.results_list = QtWidgets.QListWidget(self)
        self.results_list.setUniformItemSizes(False)
        self.results_list.setAlternatingRowColors(True)
        self.results_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        layout.addWidget(self.results_list, 1)

        self.hint_label = QtWidgets.QLabel(self)
        self.hint_label.setStyleSheet("color: gray; font-size: 11px;")
        layout.addWidget(self.hint_label)

        self.search_edit.textChanged.connect(self._apply_filter)
        self.results_list.itemActivated.connect(lambda _item: self.execute_selected())
        self.results_list.currentRowChanged.connect(self._update_hint)

        self._apply_filter("")
        self.search_edit.setFocus(Qt.ActiveWindowFocusReason)

    @property
    def executed_entry(self) -> Optional[CommandPaletteEntry]:
        return self._executed_entry

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if obj is self.search_edit and event.type() == QtCore.QEvent.KeyPress:
            key = event.key()
            if key in (Qt.Key_Down, Qt.Key_Up):
                count = self.results_list.count()
                if count > 0:
                    cur = self.results_list.currentRow()
                    step = 1 if key == Qt.Key_Down else -1
                    nxt = (cur + step) % count if cur >= 0 else 0
                    self.results_list.setCurrentRow(nxt)
                return True
            if key in (Qt.Key_Return, Qt.Key_Enter):
                if self.execute_selected():
                    return True
            if key == Qt.Key_Escape:
                self.reject()
                return True
        return super().eventFilter(obj, event)

    def _apply_filter(self, query: str) -> None:
        self._filtered_entries = filter_command_entries(self._all_entries, query)
        self.results_list.clear()
        for entry in self._filtered_entries:
            title = entry.display_title
            if entry.shortcut:
                title = f"{title}    [{entry.shortcut}]"
            item = QtWidgets.QListWidgetItem(title)
            if entry.tip:
                item.setToolTip(entry.tip)
            self.results_list.addItem(item)
        if self._filtered_entries:
            self.results_list.setCurrentRow(0)
        self._update_hint(self.results_list.currentRow())

    def _update_hint(self, row: int) -> None:
        total = len(self._filtered_entries)
        if 0 <= row < total:
            entry = self._filtered_entries[row]
            detail = entry.tip or entry.display_title
            self.hint_label.setText(
                f"{total} command(s) — {detail}  (Enter to run, Esc to close)"
            )
        else:
            self.hint_label.setText(
                self.tr("No matching commands. Try a broader keyword.")
            )

    def execute_selected(self) -> bool:
        """Trigger the currently selected command and close the palette."""
        row = self.results_list.currentRow()
        if row < 0 or row >= len(self._filtered_entries):
            return False
        entry = self._filtered_entries[row]
        self._executed_entry = entry
        self.accept()
        if entry.action is not None and entry.action.isEnabled():
            entry.action.trigger()
        return True
