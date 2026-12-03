from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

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


def _is_non_annotation_json(path: Path) -> bool:
    name = path.name.lower()
    return (
        name == "project.annolid.json"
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
    path: Path, old: str, new: str, *, dry_run: bool
) -> Tuple[int, bool, Optional[int]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return 0, False, None
    if not isinstance(payload, dict):
        return 0, False, None
    # Do not rewrite annotation-store stubs that only reference NDJSON.
    if _is_store_stub(payload):
        return 0, False, None

    frame_num = AnnotationStore.frame_number_from_path(path)
    changed_shapes = _rename_shapes_in_payload(payload, old, new)
    if changed_shapes <= 0:
        return 0, False, frame_num
    if not dry_run:
        _write_json_atomic(path, payload)
    return changed_shapes, True, frame_num


def _process_annotation_store(
    path: Path,
    old: str,
    new: str,
    *,
    dry_run: bool,
    skip_frames: Optional[Set[int]] = None,
) -> Tuple[int, int, bool]:
    store = AnnotationStore(path)
    try:
        records = store.iter_records()
    except Exception:
        return 0, 0, False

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

        candidate = copy.deepcopy(payload)
        changed = _rename_shapes_in_payload(candidate, old, new)
        if changed > 0:
            changed_records += 1
            changed_shapes += changed
            updates[frame_int] = candidate

    if changed_records <= 0:
        return 0, 0, False

    if not dry_run:
        store.update_frames(updates)
    return changed_shapes, changed_records, True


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
            if not path.is_file() or _is_non_annotation_json(path):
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
            if not path.is_file():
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
    disk_frames_by_dir: Dict[Path, Set[int]] = {}

    if include_json_files:
        for path in root_path.rglob("*.json"):
            if not path.is_file() or _is_non_annotation_json(path):
                continue
            json_scanned += 1
            changed_shapes, changed_file, frame_num = _process_labelme_json(
                path, old, new, dry_run=dry_run
            )
            if frame_num is not None:
                disk_frames_by_dir.setdefault(path.parent.resolve(), set()).add(
                    int(frame_num)
                )
            shapes_renamed += int(changed_shapes)
            if changed_file:
                json_updated += 1

    if include_annotation_stores:
        pattern = f"*{AnnotationStore.STORE_SUFFIX}"
        for path in root_path.rglob(pattern):
            if not path.is_file():
                continue
            store_scanned += 1
            skip_frames = disk_frames_by_dir.get(path.parent.resolve())
            changed_shapes, changed_rows, changed_file = _process_annotation_store(
                path,
                old,
                new,
                dry_run=dry_run,
                skip_frames=skip_frames,
            )
            shapes_renamed += int(changed_shapes)
            records_updated += int(changed_rows)
            if changed_file:
                store_updated += 1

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
    )
