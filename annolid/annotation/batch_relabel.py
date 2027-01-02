from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any, Callable, Dict, Optional, Set, Tuple

from annolid.utils.annotation_store import AnnotationStore
from annolid.utils.atomic_io import atomic_write_json


@dataclass(frozen=True)
class BatchRelabelResult:
    root: Path
    old_label: str
    new_label: str
    dry_run: bool
    json_files_scanned: int
    json_files_updated: int
    store_files_scanned: int
    store_files_updated: int
    shapes_renamed: int
    records_updated: int
    cancelled: bool = False
    backups_created: int = 0

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["root"] = str(self.root)
        return data


def format_batch_relabel_result(summary: BatchRelabelResult) -> str:
    tag = (
        "CANCELLED"
        if summary.cancelled
        else ("DRY-RUN" if summary.dry_run else "RELABELED")
    )
    return (
        f"[{tag}] {summary.root}: '{summary.old_label}' -> '{summary.new_label}'\n"
        f"Shapes renamed: {summary.shapes_renamed} | "
        f"JSON updated: {summary.json_files_updated}/{summary.json_files_scanned} | "
        f"NDJSON stores updated: {summary.store_files_updated}/{summary.store_files_scanned} "
        f"(records={summary.records_updated}, backups={summary.backups_created})"
    )


def _create_backup(path: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = path.with_name(f"{path.name}.{stamp}.bak")
    counter = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.name}.{stamp}.{counter}.bak")
        counter += 1
    shutil.copy2(path, candidate)
    return candidate


def _is_within_root(path: Path, root_path: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return False
    return resolved == root_path or root_path in resolved.parents


def _payload_has_matching_label(payload: Dict[str, Any], old: str) -> bool:
    shapes = payload.get("shapes")
    if not isinstance(shapes, list):
        return False
    compound_prefix = f"{old}:"
    for shape in shapes:
        if not isinstance(shape, dict):
            continue
        label = str(shape.get("label") or "")
        if label == old or label.startswith(compound_prefix):
            return True
        for attr_key in ("parent_instance", "instance_label"):
            if str(shape.get(attr_key) or "").strip() == old:
                return True
        flags = shape.get("flags")
        if isinstance(flags, dict):
            for flag_key in ("parent_instance", "instance_label"):
                if str(flags.get(flag_key) or "").strip() == old:
                    return True
    return False


def _is_non_annotation_json(path: Path) -> bool:
    name = path.name.lower()
    return (
        name == "project.annolid.json"
        or name.endswith(".idx.json")
        or name.endswith("_zones.json")
        or name.endswith("_tracking_stats.json")
    )


def _rename_shapes_in_payload(payload: Dict[str, Any], old: str, new: str) -> int:
    shapes = payload.get("shapes")
    if not isinstance(shapes, list):
        return 0
    changed = 0
    compound_prefix = f"{old}:"
    for shape in shapes:
        if not isinstance(shape, dict):
            continue
        shape_changed = False
        label = str(shape.get("label") or "")
        if label == old:
            shape["label"] = new
            shape_changed = True
        elif label.startswith(compound_prefix):
            shape["label"] = f"{new}:{label[len(compound_prefix) :]}"
            shape_changed = True

        for attr_key in ("parent_instance", "instance_label"):
            if str(shape.get(attr_key) or "").strip() == old:
                shape[attr_key] = new
                shape_changed = True

        flags = shape.get("flags")
        if isinstance(flags, dict):
            for flag_key in ("parent_instance", "instance_label"):
                if str(flags.get(flag_key) or "").strip() == old:
                    flags[flag_key] = new
                    shape_changed = True

        if shape_changed:
            changed += 1
    return changed


def _write_json_atomic(
    path: Path, payload: Dict[str, Any], *, pretty: bool = True
) -> None:
    atomic_write_json(
        path,
        payload,
        indent=2 if pretty else None,
        ensure_ascii=False,
        separators=None if pretty else (",", ":"),
        trailing_newline=pretty,
    )


def _is_store_stub(payload: Dict[str, Any]) -> bool:
    return "annotation_store" in payload and not isinstance(payload.get("shapes"), list)


def _process_labelme_json(
    path: Path, old: str, new: str, *, dry_run: bool, backup: bool = False
) -> Tuple[int, bool, Optional[int], bool]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return 0, False, None, False
    if not isinstance(payload, dict):
        return 0, False, None, False
    # Do not rewrite annotation-store stubs that only reference NDJSON.
    if _is_store_stub(payload):
        return 0, False, None, False

    frame_num = AnnotationStore.frame_number_from_path(path)
    changed_shapes = _rename_shapes_in_payload(payload, old, new)
    if changed_shapes <= 0:
        return 0, False, frame_num, False
    backed_up = False
    if not dry_run:
        if backup:
            _create_backup(path)
            backed_up = True
        _write_json_atomic(path, payload)
    return changed_shapes, True, frame_num, backed_up


def _process_annotation_store(
    path: Path,
    old: str,
    new: str,
    *,
    dry_run: bool,
    backup: bool = False,
    skip_frames: Optional[Set[int]] = None,
) -> Tuple[int, int, bool, bool]:
    store = AnnotationStore(path)
    try:
        records = store.iter_records()
    except Exception:
        return 0, 0, False, False

    changed_shapes = 0
    changed_records = 0
    updates: Dict[int, Dict[str, Any]] = {}
    for frame_key, payload in records.items():
        if not isinstance(payload, dict):
            continue
        try:
            frame_int = int(frame_key)
        except (TypeError, ValueError):
            continue
        if skip_frames and frame_int in skip_frames:
            continue
        if not _payload_has_matching_label(payload, old):
            continue

        candidate = copy.deepcopy(payload)
        changed = _rename_shapes_in_payload(candidate, old, new)
        if changed > 0:
            changed_records += 1
            changed_shapes += changed
            updates[frame_int] = candidate

    if changed_records <= 0:
        return 0, 0, False, False

    backed_up = False
    if not dry_run:
        if backup:
            _create_backup(path)
            backed_up = True
        store.update_frames(updates)
    return changed_shapes, changed_records, True, backed_up


def collect_label_counts(
    *,
    root: Path | str,
    include_json_files: bool = True,
    include_annotation_stores: bool = True,
) -> Dict[str, int]:
    root_path = Path(root).expanduser().resolve()
    counts: Dict[str, int] = {}
    disk_frames_by_dir: Dict[Path, Set[int]] = {}

    def _bump(label: str) -> None:
        token = str(label or "").strip()
        if not token:
            token = "unknown"
        counts[token] = int(counts.get(token, 0)) + 1

    if include_json_files:
        for path in root_path.rglob("*.json"):
            if (
                not _is_within_root(path, root_path)
                or not path.is_file()
                or _is_non_annotation_json(path)
            ):
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(payload, dict) or _is_store_stub(payload):
                continue
            frame_num = AnnotationStore.frame_number_from_path(path)
            if frame_num is not None:
                disk_frames_by_dir.setdefault(path.parent.resolve(), set()).add(
                    int(frame_num)
                )
            shapes = payload.get("shapes")
            if not isinstance(shapes, list):
                continue
            for shape in shapes:
                if not isinstance(shape, dict):
                    continue
                _bump(str(shape.get("label") or ""))

    if include_annotation_stores:
        pattern = f"*{AnnotationStore.STORE_SUFFIX}"
        for path in root_path.rglob(pattern):
            if not _is_within_root(path, root_path) or not path.is_file():
                continue
            store = AnnotationStore(path)
            try:
                records = store.iter_records()
            except Exception:
                continue
            disk_frames = disk_frames_by_dir.get(path.parent.resolve(), set())
            for frame_key, payload in records.items():
                if not isinstance(payload, dict):
                    continue
                try:
                    frame_int = int(frame_key)
                except (TypeError, ValueError):
                    continue
                if frame_int in disk_frames:
                    continue
                shapes = payload.get("shapes")
                if not isinstance(shapes, list):
                    continue
                for shape in shapes:
                    if not isinstance(shape, dict):
                        continue
                    _bump(str(shape.get("label") or ""))
    return counts


def run_batch_relabel(
    *,
    root: Path | str,
    old_label: str,
    new_label: str,
    include_json_files: bool = True,
    include_annotation_stores: bool = True,
    dry_run: bool = False,
    backup: bool = False,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> BatchRelabelResult:
    root_path = Path(root).expanduser().resolve()
    old = str(old_label or "").strip()
    new = str(new_label or "").strip()
    if not old:
        raise ValueError("old_label must be non-empty")
    if not new:
        raise ValueError("new_label must be non-empty")
    if old == new:
        raise ValueError("old_label and new_label are identical")

    json_scanned = 0
    json_updated = 0
    store_scanned = 0
    store_updated = 0
    shapes_renamed = 0
    records_updated = 0
    backups_created = 0
    disk_frames_by_dir: Dict[Path, Set[int]] = {}

    if include_json_files:
        json_candidates = [
            p
            for p in sorted(root_path.rglob("*.json"))
            if _is_within_root(p, root_path)
            and p.is_file()
            and not _is_non_annotation_json(p)
        ]
        total_j = len(json_candidates)
        for idx, path in enumerate(json_candidates, start=1):
            if cancel_check is not None and cancel_check():
                break
            if progress_cb is not None and (
                idx == 1 or idx % 50 == 0 or idx == total_j
            ):
                progress_cb(
                    int((idx / max(1, total_j)) * 50),
                    f"Scanning JSON files ({idx}/{total_j})...",
                )
            json_scanned += 1
            changed_shapes, changed_file, frame_num, backed_up = _process_labelme_json(
                path, old, new, dry_run=dry_run, backup=backup
            )
            if frame_num is not None:
                disk_frames_by_dir.setdefault(path.parent.resolve(), set()).add(
                    int(frame_num)
                )
            shapes_renamed += int(changed_shapes)
            if changed_file:
                json_updated += 1
            if backed_up:
                backups_created += 1

    if include_annotation_stores and not (cancel_check is not None and cancel_check()):
        pattern = f"*{AnnotationStore.STORE_SUFFIX}"
        store_candidates = [
            p
            for p in sorted(root_path.rglob(pattern))
            if _is_within_root(p, root_path) and p.is_file()
        ]
        total_s = len(store_candidates)
        for idx, path in enumerate(store_candidates, start=1):
            if cancel_check is not None and cancel_check():
                break
            if progress_cb is not None:
                progress_cb(
                    50 + int((idx / max(1, total_s)) * 45),
                    f"Scanning NDJSON store {path.name} ({idx}/{total_s})...",
                )
            store_scanned += 1
            skip_frames = disk_frames_by_dir.get(path.parent.resolve())
            changed_shapes, changed_rows, changed_file, backed_up = (
                _process_annotation_store(
                    path,
                    old,
                    new,
                    dry_run=dry_run,
                    backup=backup,
                    skip_frames=skip_frames,
                )
            )
            shapes_renamed += int(changed_shapes)
            records_updated += int(changed_rows)
            if changed_file:
                store_updated += 1
            if backed_up:
                backups_created += 1

    cancelled = bool(cancel_check is not None and cancel_check())
    if progress_cb is not None:
        progress_cb(100, f"Renamed {shapes_renamed} shape(s).")

    return BatchRelabelResult(
        root=root_path,
        old_label=old,
        new_label=new,
        dry_run=bool(dry_run),
        json_files_scanned=int(json_scanned),
        json_files_updated=int(json_updated),
        store_files_scanned=int(store_scanned),
        store_files_updated=int(store_updated),
        shapes_renamed=int(shapes_renamed),
        records_updated=int(records_updated),
        cancelled=cancelled,
        backups_created=int(backups_created),
    )
