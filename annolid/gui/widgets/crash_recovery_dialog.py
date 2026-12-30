"""Interactive dialog for inspecting and restoring crash-recovery shadow drafts.

Non-destructive by default: backs up any existing target LabelMe ``.json``
before atomically writing restored shapes, and never touches primary project
files until the user explicitly confirms restoration.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, List, Optional

from qtpy import QtWidgets

from annolid.services.crash_recovery import CrashRecoveryJournal, RecoveryDraft
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.logger import logger

__all__ = [
    "CrashRecoveryDialog",
    "restore_recovery_draft",
]


def restore_recovery_draft(
    draft: RecoveryDraft,
    *,
    backup_existing: bool = True,
) -> Path:
    """Atomically restore ``draft`` to its target LabelMe JSON path.

    Preserves existing metadata keys (``version``, ``flags``, ``imagePath``,
    ``imageWidth``, ``imageHeight``) when the target JSON already exists on disk,
    and creates a ``.pre_recovery.bak`` backup first when ``backup_existing=True``.
    """
    target = Path(draft.target_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    base_payload: dict[str, Any] = {}
    if target.is_file():
        if backup_existing:
            bak_path = target.with_name(f"{target.name}.pre_recovery.bak")
            try:
                shutil.copy2(target, bak_path)
            except OSError as exc:
                logger.warning(
                    "Could not write pre-recovery backup %s: %s", bak_path, exc
                )
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                base_payload = existing
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            base_payload = {}

    shapes = draft.payload.get("shapes")
    if not isinstance(shapes, list):
        raise ValueError("Recovery draft does not contain a valid 'shapes' list.")

    merged = dict(base_payload)
    merged.setdefault("version", "5.0.1")
    merged.setdefault("flags", {})
    raw_filename = str(draft.payload.get("filename") or "").strip()
    if "imagePath" not in merged and raw_filename:
        merged["imagePath"] = Path(raw_filename).name
    merged["shapes"] = shapes
    atomic_write_json(target, merged, indent=2)
    return target


class CrashRecoveryDialog(QtWidgets.QDialog):
    """Modal dialog to review, restore, or discard shadow crash-recovery drafts."""

    def __init__(
        self,
        owner_window: Any = None,
        *,
        journal: Optional[CrashRecoveryJournal] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._owner_window = owner_window
        self._journal = journal or CrashRecoveryJournal()
        self._drafts: List[RecoveryDraft] = []
        self._restored_paths: List[Path] = []

        self.setWindowTitle(self.tr("Recover Unsaved Annotation Drafts"))
        self.setMinimumSize(640, 380)

        layout = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            self.tr(
                "These non-destructive shadow drafts were saved automatically while "
                "editing. Restoring a draft backs up any existing JSON file before "
                "writing the recovered shapes."
            ),
            self,
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.drafts_list = QtWidgets.QListWidget(self)
        self.drafts_list.setAlternatingRowColors(True)
        self.drafts_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        layout.addWidget(self.drafts_list, 1)

        self.status_label = QtWidgets.QLabel(self)
        self.status_label.setStyleSheet("color: gray; font-size: 11px;")
        layout.addWidget(self.status_label)

        btn_row = QtWidgets.QHBoxLayout()
        self.restore_btn = QtWidgets.QPushButton(self.tr("Restore Selected"), self)
        self.discard_btn = QtWidgets.QPushButton(self.tr("Discard Selected"), self)
        self.discard_all_btn = QtWidgets.QPushButton(self.tr("Discard All"), self)
        self.close_btn = QtWidgets.QPushButton(self.tr("Close"), self)

        btn_row.addWidget(self.restore_btn)
        btn_row.addWidget(self.discard_btn)
        btn_row.addWidget(self.discard_all_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.close_btn)
        layout.addLayout(btn_row)

        self.restore_btn.clicked.connect(self.restore_selected)
        self.discard_btn.clicked.connect(self.discard_selected)
        self.discard_all_btn.clicked.connect(self.discard_all)
        self.close_btn.clicked.connect(self.accept)
        self.drafts_list.currentRowChanged.connect(self._sync_buttons)

        self.refresh_drafts()

    @property
    def restored_paths(self) -> List[Path]:
        return list(self._restored_paths)

    def refresh_drafts(self) -> None:
        self._journal.prune_expired_drafts()
        self._drafts = self._journal.list_recoverable_drafts()
        self.drafts_list.clear()
        for draft in self._drafts:
            shapes = draft.payload.get("shapes")
            n_shapes = len(shapes) if isinstance(shapes, list) else 0
            frame_no = draft.payload.get("frame_number")
            frame_tag = f" | frame {frame_no}" if frame_no is not None else ""
            label = (
                f"{Path(draft.target_path).name}  ({n_shapes} shape(s){frame_tag})  "
                f"— {draft.saved_at_utc}"
            )
            item = QtWidgets.QListWidgetItem(label)
            item.setToolTip(draft.target_path)
            self.drafts_list.addItem(item)
        if self._drafts:
            self.drafts_list.setCurrentRow(0)
            self.status_label.setText(
                self.tr("%d recoverable draft(s) found.") % len(self._drafts)
            )
        else:
            self.status_label.setText(self.tr("No recoverable unsaved drafts found."))
        self._sync_buttons(self.drafts_list.currentRow())

    def _sync_buttons(self, row: int) -> None:
        has_sel = 0 <= row < len(self._drafts)
        self.restore_btn.setEnabled(has_sel)
        self.discard_btn.setEnabled(has_sel)
        self.discard_all_btn.setEnabled(bool(self._drafts))

    def restore_selected(self) -> Optional[Path]:
        row = self.drafts_list.currentRow()
        if row < 0 or row >= len(self._drafts):
            return None
        draft = self._drafts[row]
        try:
            restored = restore_recovery_draft(draft, backup_existing=True)
            self._journal.discard_draft(draft.target_path)
            self._restored_paths.append(restored)
            self.status_label.setText(self.tr("Restored draft to %s") % str(restored))
            self.refresh_drafts()
            return restored
        except Exception as exc:
            logger.warning("Failed restoring recovery draft: %s", exc, exc_info=True)
            self.status_label.setText(self.tr("Restore failed: %s") % str(exc))
            return None

    def discard_selected(self) -> bool:
        row = self.drafts_list.currentRow()
        if row < 0 or row >= len(self._drafts):
            return False
        draft = self._drafts[row]
        removed = self._journal.discard_draft(draft.target_path)
        self.refresh_drafts()
        return removed

    def discard_all(self) -> int:
        removed = 0
        for draft in list(self._drafts):
            if self._journal.discard_draft(draft.target_path):
                removed += 1
        self.refresh_drafts()
        return removed
