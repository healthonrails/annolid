"""Non-destructive crash-recovery shadow autosave journal for unsaved annotations.

Independent of destructive in-place Auto Save: writes atomic recovery drafts
under ``~/.annolid/recovery/`` whenever annotations are edited, discards them
upon explicit save or clean close, and allows safe recovery after crashes or
GPU OOMs without touching the user's primary JSON/NDJSON files until confirmed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional

from annolid.utils.atomic_io import atomic_write_private_json

__all__ = [
    "CrashRecoveryJournal",
    "RecoveryDraft",
    "default_recovery_dir",
]


def default_recovery_dir() -> Path:
    return Path.home() / ".annolid" / "recovery"


@dataclass(frozen=True)
class RecoveryDraft:
    """Metadata and annotation payload for one recoverable shadow draft."""

    draft_path: Path
    target_path: str
    saved_at_utc: str
    saved_epoch_s: float
    source_mtime_s: Optional[float]
    pid: int
    payload: Dict[str, Any]


class CrashRecoveryJournal:
    """Atomic, non-destructive shadow autosave manager."""

    def __init__(self, recovery_dir: Optional[Path | str] = None) -> None:
        self.recovery_dir = (
            Path(recovery_dir).expanduser()
            if recovery_dir is not None
            else default_recovery_dir()
        )

    def _ensure_dir(self) -> None:
        self.recovery_dir.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            try:
                os.chmod(self.recovery_dir, 0o700)
            except OSError:
                pass

    def draft_path_for(self, target_path: str | Path) -> Path:
        norm = str(Path(target_path).expanduser().resolve())
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:32]
        return self.recovery_dir / f"draft_{digest}.json"

    def save_draft(
        self,
        target_path: str | Path,
        payload: Mapping[str, Any],
        *,
        source_mtime_s: Optional[float] = None,
    ) -> Path:
        """Atomically persist a shadow recovery draft for ``target_path``."""
        self._ensure_dir()
        resolved = Path(target_path).expanduser().resolve()
        if source_mtime_s is None and resolved.is_file():
            try:
                source_mtime_s = float(resolved.stat().st_mtime)
            except OSError:
                source_mtime_s = None
        now = time.time()
        record = {
            "schema": "annolid_recovery_draft/v1",
            "target_path": str(resolved),
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "saved_epoch_s": now,
            "source_mtime_s": source_mtime_s,
            "pid": os.getpid(),
            "payload": dict(payload),
        }
        draft_file = self.draft_path_for(resolved)
        atomic_write_private_json(draft_file, record, indent=2)
        return draft_file

    def _parse_draft(self, draft_file: Path) -> Optional[RecoveryDraft]:
        if not draft_file.is_file():
            return None
        try:
            raw = json.loads(draft_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(raw, Mapping) or not isinstance(raw.get("payload"), Mapping):
            return None
        target = str(raw.get("target_path") or "").strip()
        if not target:
            return None
        try:
            saved_epoch = float(raw.get("saved_epoch_s") or draft_file.stat().st_mtime)
        except (TypeError, ValueError, OSError):
            saved_epoch = 0.0
        src_mtime = raw.get("source_mtime_s")
        try:
            src_mtime_f = float(src_mtime) if src_mtime is not None else None
        except (TypeError, ValueError):
            src_mtime_f = None
        return RecoveryDraft(
            draft_path=draft_file,
            target_path=target,
            saved_at_utc=str(raw.get("saved_at_utc") or ""),
            saved_epoch_s=saved_epoch,
            source_mtime_s=src_mtime_f,
            pid=int(raw.get("pid") or 0),
            payload=dict(raw["payload"]),
        )

    def get_recoverable_draft(self, target_path: str | Path) -> Optional[RecoveryDraft]:
        """Return a shadow draft if present and newer than the saved file on disk."""
        resolved = Path(target_path).expanduser().resolve()
        draft = self._parse_draft(self.draft_path_for(resolved))
        if draft is None:
            return None
        if resolved.is_file():
            try:
                disk_mtime = float(resolved.stat().st_mtime)
            except OSError:
                disk_mtime = 0.0
            # Ignore stale drafts when the primary file was explicitly saved later.
            if draft.saved_epoch_s + 1e-6 < disk_mtime:
                return None
        return draft

    def list_recoverable_drafts(
        self, *, max_age_hours: float = 168.0
    ) -> List[RecoveryDraft]:
        """List all valid recoverable drafts sorted newest-first."""
        if not self.recovery_dir.is_dir():
            return []
        cutoff = time.time() - max(0.0, float(max_age_hours)) * 3600.0
        drafts: List[RecoveryDraft] = []
        for path in sorted(self.recovery_dir.glob("draft_*.json")):
            draft = self._parse_draft(path)
            if draft is None or draft.saved_epoch_s < cutoff:
                continue
            target = Path(draft.target_path)
            if target.is_file():
                try:
                    if draft.saved_epoch_s + 1e-6 < float(target.stat().st_mtime):
                        continue
                except OSError:
                    pass
            drafts.append(draft)
        drafts.sort(key=lambda d: d.saved_epoch_s, reverse=True)
        return drafts

    def discard_draft(self, target_path: str | Path) -> bool:
        """Delete the shadow draft for ``target_path`` (e.g., after explicit save)."""
        draft_file = self.draft_path_for(target_path)
        if not draft_file.exists():
            return False
        try:
            draft_file.unlink(missing_ok=True)
            return True
        except OSError:
            return False

    def prune_expired_drafts(self, *, max_age_hours: float = 168.0) -> int:
        """Remove drafts older than ``max_age_hours`` and return count removed."""
        if not self.recovery_dir.is_dir():
            return 0
        cutoff = time.time() - max(0.0, float(max_age_hours)) * 3600.0
        removed = 0
        for path in list(self.recovery_dir.glob("draft_*.json")):
            draft = self._parse_draft(path)
            stale = draft is None or draft.saved_epoch_s < cutoff
            if stale:
                try:
                    path.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    continue
        return removed
