"""Zero-copy blinded behavioral scoring manifests, audit trails, and cohort unblinding.

Allows labs to randomize and mask video/session identities during manual scoring,
active-learning labeling, or tracking QC without copying or renaming multi-GB
recordings on disk, then unblind cleanly into ``cohort.py`` metadata CSVs.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import random
import secrets
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

__all__ = [
    "BlindingError",
    "BlindingBundle",
    "create_blinding_session",
    "load_blinding_manifest",
    "load_blinding_key",
    "resolve_blinded_media_path",
    "record_blinding_audit_event",
    "unblind_to_cohort_metadata_csv",
    "summarize_blinding_status",
]


class BlindingError(ValueError):
    """Raised when blinding manifests, keys, or metadata inputs are invalid."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_private_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write sensitive key JSON with restrictive ``0o600`` permissions."""
    dst = Path(path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        os.replace(tmp_path, dst)
        return dst
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _read_metadata_lookup(
    metadata_csv: Optional[Path | str],
) -> Dict[str, Dict[str, str]]:
    """Read optional experimental-group metadata CSV keyed by filename or stem."""
    if metadata_csv is None or str(metadata_csv).strip() == "":
        return {}
    src = Path(metadata_csv).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {src}")
    lookup: Dict[str, Dict[str, str]] = {}
    with src.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return {}
        key_cols = [
            c
            for c in reader.fieldnames
            if str(c or "").strip().lower()
            in {
                "recording",
                "file",
                "filename",
                "video",
                "video_path",
                "stem",
                "session",
            }
        ]
        if not key_cols:
            key_cols = [reader.fieldnames[0]]
        for row in reader:
            cleaned = {
                str(k).strip().lower(): str(v or "").strip()
                for k, v in row.items()
                if k is not None
            }
            for col in key_cols:
                raw_k = str(row.get(col) or "").strip()
                if not raw_k:
                    continue
                p = Path(raw_k)
                lookup[raw_k.lower()] = cleaned
                lookup[p.name.lower()] = cleaned
                lookup[p.stem.lower()] = cleaned
    return lookup


@dataclass(frozen=True)
class BlindingBundle:
    """Paths and summary counts created by ``create_blinding_session``."""

    manifest_path: Path
    key_path: Path
    session_count: int
    seed: int
    aliases: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "manifest_path": str(self.manifest_path),
            "key_path": str(self.key_path),
            "session_count": int(self.session_count),
            "seed": int(self.seed),
            "aliases": list(self.aliases),
        }


def create_blinding_session(
    media_paths: Sequence[Path | str],
    *,
    output_dir: Path | str,
    metadata_csv: Optional[Path | str] = None,
    seed: Optional[int] = None,
    prefix: str = "blind",
    key_path: Optional[Path | str] = None,
    study_name: str = "",
) -> BlindingBundle:
    """Create a zero-copy blinded review manifest and a restricted ``0o600`` unblinding key."""
    resolved_media: List[Path] = []
    seen: set[Path] = set()
    for raw in media_paths:
        p = Path(raw).expanduser().resolve()
        if p in seen:
            continue
        seen.add(p)
        resolved_media.append(p)
    if not resolved_media:
        raise BlindingError(
            "At least one video or session path is required to create a blinded study."
        )

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_lookup = _read_metadata_lookup(metadata_csv)
    eff_seed = int(seed) if seed is not None else secrets.randbits(32)
    rng = random.Random(eff_seed)

    # Sort deterministically before shuffling so identical input sets + seed match cleanly
    ordered = sorted(resolved_media, key=lambda p: str(p))
    rng.shuffle(ordered)

    clean_prefix = (
        "".join(
            ch if (ch.isalnum() or ch in {"_", "-"}) else "_"
            for ch in str(prefix or "blind").strip()
        ).strip("._-")
        or "blind"
    )
    width = max(3, len(str(len(ordered))))

    manifest_entries: List[Dict[str, Any]] = []
    key_entries: List[Dict[str, Any]] = []
    aliases: List[str] = []

    for idx, src_path in enumerate(ordered, start=1):
        alias = f"{clean_prefix}_{idx:0{width}d}"
        aliases.append(alias)
        token = hashlib.sha256(
            f"{eff_seed}:{idx}:{src_path.name}".encode("utf-8")
        ).hexdigest()[:12]
        meta = (
            meta_lookup.get(str(src_path).lower())
            or meta_lookup.get(src_path.name.lower())
            or meta_lookup.get(src_path.stem.lower())
            or {}
        )
        manifest_entries.append(
            {
                "alias": alias,
                "token": token,
                "order": idx,
                "status": "pending",
                "completed_at_utc": None,
                "notes": "",
            }
        )
        key_entries.append(
            {
                "alias": alias,
                "token": token,
                "source_path": str(src_path),
                "original_filename": src_path.name,
                "original_stem": src_path.stem,
                "group": meta.get("group")
                or meta.get("treatment")
                or meta.get("genotype")
                or "",
                "subject": meta.get("subject")
                or meta.get("animal_id")
                or meta.get("mouse_id")
                or "",
                "sex": meta.get("sex") or "",
                "day": meta.get("day") or meta.get("session_day") or "",
                "metadata": meta,
            }
        )

    created_iso = _utc_now_iso()
    manifest_payload: Dict[str, Any] = {
        "schema": "annolid_blinding_manifest/v1",
        "study_name": str(study_name or out_dir.name),
        "created_at_utc": created_iso,
        "blinded": True,
        "session_count": len(manifest_entries),
        "sessions": manifest_entries,
        "audit_log": [
            {
                "timestamp_utc": created_iso,
                "action": "created",
                "alias": "*",
                "annotator": "",
                "note": f"Created zero-copy blinded manifest for {len(manifest_entries)} session(s).",
            }
        ],
    }
    key_payload: Dict[str, Any] = {
        "schema": "annolid_blinding_key/v1",
        "study_name": str(study_name or out_dir.name),
        "created_at_utc": created_iso,
        "seed": eff_seed,
        "manifest_path": str(out_dir / "blinding_manifest.json"),
        "entries": key_entries,
    }

    manifest_path = out_dir / "blinding_manifest.json"
    resolved_key_path = (
        Path(key_path).expanduser().resolve()
        if key_path is not None and str(key_path).strip() != ""
        else out_dir / "blinding_key.json"
    )
    atomic_write_json(manifest_path, manifest_payload)
    _write_private_json_atomic(resolved_key_path, key_payload)

    return BlindingBundle(
        manifest_path=manifest_path,
        key_path=resolved_key_path,
        session_count=len(manifest_entries),
        seed=eff_seed,
        aliases=tuple(aliases),
    )


def load_blinding_manifest(manifest_path: Path | str) -> Dict[str, Any]:
    src = Path(manifest_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Blinding manifest not found: {src}")
    data = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("sessions"), list):
        raise BlindingError(f"Invalid blinding manifest format: {src}")
    return data


def load_blinding_key(key_path: Path | str) -> Dict[str, Any]:
    src = Path(key_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Blinding key not found: {src}")
    data = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise BlindingError(f"Invalid blinding key format: {src}")
    return data


def resolve_blinded_media_path(alias: str, key_path: Path | str) -> Path:
    """Look up the underlying local media path for *alias* from the PI key file."""
    key_data = load_blinding_key(key_path)
    target = str(alias or "").strip()
    if not target or "/" in target or "\\" in target or ".." in target:
        raise BlindingError(f"Invalid blinded alias: {alias!r}")
    for entry in key_data.get("entries", []):
        if str(entry.get("alias") or "").strip() == target:
            raw = str(entry.get("source_path") or "").strip()
            if not raw:
                raise BlindingError(
                    f"Blinding key entry for '{target}' has empty source_path."
                )
            return Path(raw).expanduser().resolve()
    raise KeyError(f"Blinded alias '{target}' not found in blinding key.")


def record_blinding_audit_event(
    manifest_path: Path | str,
    *,
    alias: str,
    action: str,
    annotator: str = "",
    note: str = "",
    mark_status: Optional[str] = None,
) -> Dict[str, Any]:
    """Append an immutable UTC audit record to ``blinding_manifest.json`` atomically."""
    src = Path(manifest_path).expanduser().resolve()
    data = load_blinding_manifest(src)
    now_iso = _utc_now_iso()
    target = str(alias or "").strip()
    valid_statuses = {"pending", "in_progress", "completed", "excluded"}
    if mark_status is not None and mark_status not in valid_statuses:
        raise BlindingError(
            f"Unsupported blinded session status '{mark_status}'. Expected one of {sorted(valid_statuses)}."
        )

    matched = False
    for sess in data.get("sessions", []):
        if str(sess.get("alias") or "").strip() == target:
            matched = True
            if mark_status is not None:
                sess["status"] = mark_status
                if mark_status == "completed":
                    sess["completed_at_utc"] = now_iso
            if note:
                sess["notes"] = str(note)
            break
    if not matched and target != "*":
        raise KeyError(f"Blinded alias '{target}' not found in manifest: {src}")

    audit = list(data.get("audit_log") or [])
    audit.append(
        {
            "timestamp_utc": now_iso,
            "action": str(action or "event").strip(),
            "alias": target,
            "annotator": str(annotator or "").strip(),
            "note": str(note or "").strip(),
        }
    )
    data["audit_log"] = audit
    atomic_write_json(src, data)
    return data


def unblind_to_cohort_metadata_csv(
    key_path: Path | str,
    *,
    output_csv: Path | str,
) -> Path:
    """Export a ``cohort.py``-compatible metadata CSV mapping blinded aliases back to groups."""
    key_data = load_blinding_key(key_path)
    entries = list(key_data.get("entries") or [])
    if not entries:
        raise BlindingError("Blinding key contains no entries to unblind.")

    extra_keys: List[str] = sorted(
        {
            str(k)
            for e in entries
            for k in (e.get("metadata") or {}).keys()
            if str(k)
            not in {
                "recording",
                "group",
                "subject",
                "sex",
                "day",
                "blinded_alias",
                "original_filename",
                "original_stem",
            }
        }
    )
    fieldnames = [
        "recording",
        "group",
        "subject",
        "sex",
        "day",
        "blinded_alias",
        "original_filename",
        "original_stem",
        *extra_keys,
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for e in entries:
        meta = dict(e.get("metadata") or {})
        row: Dict[str, Any] = {
            "recording": e.get("alias", ""),
            "group": e.get("group", ""),
            "subject": e.get("subject", ""),
            "sex": e.get("sex", ""),
            "day": e.get("day", ""),
            "blinded_alias": e.get("alias", ""),
            "original_filename": e.get("original_filename", ""),
            "original_stem": e.get("original_stem", ""),
        }
        for ek in extra_keys:
            row[ek] = meta.get(ek, "")
        writer.writerow(row)
    dst = Path(output_csv).expanduser().resolve()
    atomic_write_text(dst, buf.getvalue(), encoding="utf-8")
    return dst


def summarize_blinding_status(manifest_path: Path | str) -> Dict[str, Any]:
    """Return ARRIVE-friendly blinding compliance and completion summary."""
    data = load_blinding_manifest(manifest_path)
    sessions = list(data.get("sessions") or [])
    counts: Dict[str, int] = {
        "pending": 0,
        "in_progress": 0,
        "completed": 0,
        "excluded": 0,
    }
    for s in sessions:
        st = str(s.get("status") or "pending").strip().lower()
        counts[st] = counts.get(st, 0) + 1
    audit = list(data.get("audit_log") or [])
    annotators = sorted(
        {
            str(ev.get("annotator") or "").strip()
            for ev in audit
            if str(ev.get("annotator") or "").strip()
        }
    )
    return {
        "schema": "annolid_blinding_status/v1",
        "study_name": str(data.get("study_name") or ""),
        "blinded": bool(data.get("blinded", True)),
        "total_sessions": len(sessions),
        "status_counts": counts,
        "audit_events": len(audit),
        "annotators": annotators,
        "manifest_path": str(Path(manifest_path).expanduser().resolve()),
    }
