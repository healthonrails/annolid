from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional, Sequence, Tuple

from annolid.annotation.labelme2yolo import Labelme2YOLO
from annolid.annotation.negative_frames import is_labeled_frame_payload
from annolid.annotation.pose_schema import find_pose_schema_in_dir
from annolid.datasets._utils import (
    image_needs_exif_transpose,
    is_path_within_roots,
    make_private_tempdir,
    normalize_allowed_roots,
)
from annolid.datasets.labelme_collection import (
    IMAGE_EXTENSIONS,
    iter_label_index_records,
    is_labeled_labelme_json,
    normalize_split_name,
    resolve_image_path,
)
from annolid.utils.annotation_store import (
    AnnotationStore,
    iter_annotation_stores_in_dir,
    load_labelme_json,
)
from annolid.utils.atomic_io import install_file
from annolid.utils.logger import logger
from annolid.utils.zone_shapes import is_zone_shape_payload


@dataclass(frozen=True)
class IndexedPair:
    json_path: Path
    image_path: Path


def _infer_split_from_path(
    path: Path,
    *,
    root: Optional[Path] = None,
) -> Optional[str]:
    target = Path(path)
    if root is not None:
        try:
            target = target.relative_to(root)
        except ValueError:
            pass
    parts = target.parts[:-1]
    for part in reversed(parts):
        split = normalize_split_name(str(part))
        if split:
            return split
    return None


def _short_hash(value: str, length: int = 10) -> str:
    return hashlib.sha1(
        value.encode("utf-8", errors="ignore"), usedforsecurity=False
    ).hexdigest()[:length]


def _install_file(src: Path, dst: Path, *, mode: str) -> None:
    install_file(src, dst, mode=mode, overwrite=True)


def _resolve_index_entry_path(raw: str, *, index_dir: Path) -> Path:
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p
    by_index = index_dir / p
    if by_index.exists():
        return by_index
    if p.exists():
        return p
    return by_index


def _dedupe_index_records_latest(
    records: Iterable[Dict[str, object]],
    *,
    index_dir: Optional[Path] = None,
) -> list[Dict[str, object]]:
    """Keep only the latest record per resolved ``json_path`` from an append-only index."""
    entries: list[Optional[Dict[str, object]]] = []
    key_to_pos: Dict[str, int] = {}
    for rec in records:
        key: Optional[str] = None
        json_raw = rec.get("json_path")
        image_raw = rec.get("image_path")
        if isinstance(json_raw, str) and json_raw:
            cand = (
                _resolve_index_entry_path(json_raw, index_dir=index_dir)
                if index_dir is not None
                else Path(json_raw).expanduser()
            )
            try:
                key = str(cand.resolve())
            except OSError:
                key = str(cand)
        elif isinstance(image_raw, str) and image_raw:
            cand = (
                _resolve_index_entry_path(image_raw, index_dir=index_dir)
                if index_dir is not None
                else Path(image_raw).expanduser()
            )
            try:
                key = str(cand.with_suffix(".json").resolve())
            except OSError:
                key = str(cand.with_suffix(".json"))
        if key is not None:
            prev_pos = key_to_pos.get(key)
            if prev_pos is not None:
                entries[prev_pos] = None
            key_to_pos[key] = len(entries)
        entries.append(rec)
    return [rec for rec in entries if rec is not None]


def _discover_pose_schema_file(
    *,
    pose_schema_path: Optional[Path | str],
    pairs: Sequence[IndexedPair],
    common_pairs_root: Path,
    index_file: Path,
    allowed_roots: Tuple[Path, ...] = (),
) -> Optional[Path]:
    """Resolve an explicit or auto-discovered pose schema file for staged YOLO conversion."""
    if pose_schema_path is not None:
        resolved = Path(pose_schema_path).expanduser().resolve()
        if allowed_roots and not is_path_within_roots(resolved, allowed_roots):
            raise PermissionError(
                f"Pose schema path is outside allowed_read_roots: {resolved}"
            )
        if not resolved.is_file():
            raise FileNotFoundError(f"Pose schema not found: {resolved}")
        return resolved

    search_dirs: list[Path] = []
    seen: set[Path] = set()

    def _add_dir(candidate: Path) -> None:
        try:
            resolved_dir = candidate.expanduser().resolve()
        except OSError:
            resolved_dir = candidate
        if allowed_roots and not is_path_within_roots(resolved_dir, allowed_roots):
            return
        if resolved_dir not in seen and resolved_dir.is_dir():
            seen.add(resolved_dir)
            search_dirs.append(resolved_dir)

    _add_dir(common_pairs_root)
    for parent in sorted({p.json_path.parent for p in pairs}):
        _add_dir(parent)
        _add_dir(parent.parent)
    _add_dir(index_file.parent)
    _add_dir(index_file.parent.parent)
    _add_dir(index_file.parent.parent.parent)

    for folder in search_dirs:
        found = find_pose_schema_in_dir(folder)
        if found is not None and found.is_file():
            if allowed_roots and not is_path_within_roots(found, allowed_roots):
                continue
            return found
    return None


def _validate_dataset_dir(output_dir: Path, dataset_name: str) -> Path:
    raw_name = str(dataset_name or "").strip()
    if (
        not raw_name
        or "/" in raw_name
        or "\\" in raw_name
        or raw_name in {".", ".."}
        or ".." in Path(raw_name).parts
    ):
        raise ValueError(
            f"Invalid dataset_name (must be a single folder name without path separators): {dataset_name!r}"
        )
    resolved_output = output_dir.expanduser().resolve()
    dataset_dir = (resolved_output / raw_name).resolve()
    if dataset_dir.parent != resolved_output:
        raise ValueError(
            f"Refusing to target YOLO dataset directory outside output_dir: {dataset_dir}"
        )
    return dataset_dir


def _frame_exists_in_any_store(json_path: Path) -> bool:
    frame_num = AnnotationStore.frame_number_from_path(json_path)
    if frame_num is None:
        return False
    canonical = AnnotationStore.for_frame_path(json_path)
    if canonical.store_path.exists() and canonical.has_frame_fast(frame_num):
        return True
    parent = json_path.parent
    if parent.is_dir():
        for store_path in iter_annotation_stores_in_dir(parent):
            if store_path == canonical.store_path:
                continue
            try:
                store = AnnotationStore(store_path)
                if store.has_frame_fast(frame_num):
                    return True
            except Exception:
                continue
    return False


def _iter_indexed_pairs_with_payload(
    index_file: Path,
    *,
    include_empty: bool = False,
    allowed_roots: Tuple[Path, ...] = (),
) -> Iterator[Tuple[Optional[IndexedPair], Optional[Dict[str, object]], str]]:
    """Yield (pair, payload, reason) loading each deduplicated JSON at most once."""
    index_file = Path(index_file).expanduser().resolve()
    index_dir = index_file.parent
    for rec in _dedupe_index_records_latest(
        iter_label_index_records(index_file), index_dir=index_dir
    ):
        image_path_raw = rec.get("image_path")
        json_path_raw = rec.get("json_path")
        if not isinstance(image_path_raw, str) or not image_path_raw:
            yield None, None, "missing_image_path"
            continue
        image_path = _resolve_index_entry_path(image_path_raw, index_dir=index_dir)
        if allowed_roots and not is_path_within_roots(image_path, allowed_roots):
            raise PermissionError(
                f"Indexed image_path is outside allowed_read_roots: {image_path}"
            )

        json_path: Optional[Path] = None
        if isinstance(json_path_raw, str) and json_path_raw:
            json_path = _resolve_index_entry_path(json_path_raw, index_dir=index_dir)
            if allowed_roots and not is_path_within_roots(json_path, allowed_roots):
                raise PermissionError(
                    f"Indexed json_path is outside allowed_read_roots: {json_path}"
                )

        if json_path is None:
            inferred = image_path.with_suffix(".json")
            if inferred.exists() or _frame_exists_in_any_store(inferred):
                json_path = inferred

        if json_path is None:
            yield None, None, "missing_json"
            continue

        if not json_path.exists() and not _frame_exists_in_any_store(json_path):
            yield None, None, "missing_json"
            continue

        payload: Optional[Dict[str, object]] = None
        try:
            raw_payload = load_labelme_json(json_path)
            if isinstance(raw_payload, dict):
                payload = raw_payload
        except Exception as exc:
            logger.warning("Skipping unreadable JSON %s: %s", json_path, exc)
            payload = None

        if not include_empty and not is_labeled_labelme_json(
            json_path, payload=payload
        ):
            yield None, None, "empty_shapes"
            continue

        if not image_path.exists():
            resolved = resolve_image_path(
                json_path,
                payload=payload,
                allowed_roots=allowed_roots or None,
            )
            if resolved is None or not resolved.exists():
                yield None, None, "missing_image"
                continue
            image_path = resolved

        yield (
            IndexedPair(json_path=json_path.resolve(), image_path=image_path.resolve()),
            payload,
            "ok",
        )


def iter_indexed_pairs(
    index_file: Path,
    *,
    include_empty: bool = False,
) -> Iterator[Tuple[Optional[IndexedPair], str]]:
    """Yield (pair, reason) from a label index file, skipping missing entries robustly."""
    for pair, _payload, reason in _iter_indexed_pairs_with_payload(
        index_file, include_empty=include_empty
    ):
        yield pair, reason


def build_yolo_from_label_index(
    *,
    index_file: Path,
    output_dir: Path,
    dataset_name: str = "YOLO_dataset",
    val_size: float = 0.1,
    test_size: float = 0.1,
    link_mode: str = "hardlink",
    task: str = "auto",
    include_empty: bool = False,
    include_visibility: bool = False,
    seed: int = 0,
    group_by_source: bool = False,
    overwrite: bool = True,
    keep_staging: bool = False,
    pose_schema_path: Optional[Path | str] = None,
    allowed_read_roots: Optional[Sequence[Path | str]] = None,
    pred_worker=None,
    stop_event=None,
) -> Dict[str, object]:
    """Convert an Annolid label index JSONL into a YOLO dataset directory.

    This stages per-frame JSON+image pairs into a temporary directory so existing
    Labelme2YOLO conversion can run. Missing/deleted JSON or images are skipped.
    """
    norm_allowed_roots = normalize_allowed_roots(allowed_read_roots)
    index_file = Path(index_file).expanduser().resolve()
    if norm_allowed_roots and not is_path_within_roots(index_file, norm_allowed_roots):
        raise PermissionError(f"index_file is outside allowed_read_roots: {index_file}")
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = _validate_dataset_dir(output_dir, dataset_name)

    pairs_with_payload: list[Tuple[IndexedPair, Optional[Dict[str, object]]]] = []
    stats = {
        "records_total": 0,
        "pairs_ok": 0,
        "skipped_missing_json": 0,
        "skipped_missing_image": 0,
        "skipped_missing_image_path": 0,
        "skipped_empty_shapes": 0,
        "skipped_other": 0,
    }

    for pair, payload, reason in _iter_indexed_pairs_with_payload(
        index_file,
        include_empty=include_empty,
        allowed_roots=norm_allowed_roots,
    ):
        stats["records_total"] += 1
        if pair is None:
            if reason == "missing_json":
                stats["skipped_missing_json"] += 1
            elif reason == "missing_image":
                stats["skipped_missing_image"] += 1
            elif reason == "missing_image_path":
                stats["skipped_missing_image_path"] += 1
            elif reason == "empty_shapes":
                stats["skipped_empty_shapes"] += 1
            else:
                stats["skipped_other"] += 1
            continue
        pairs_with_payload.append((pair, payload))

    pairs = [pair for pair, _ in pairs_with_payload]
    stats["pairs_ok"] = len(pairs)
    if not pairs:
        return {
            "status": "no_pairs",
            "index_file": str(index_file),
            "output_dir": str(output_dir),
            **stats,
        }

    requested_task = (task or "auto").strip().lower()
    if requested_task in {"seg", "segment"}:
        requested_task = "segmentation"
    elif requested_task in {"det", "detection", "bbox"}:
        requested_task = "detect"
    if requested_task not in {"auto", "detect", "segmentation", "pose"}:
        raise ValueError(f"Unsupported task: {task!r}")

    effective_task = requested_task
    if requested_task == "auto":
        dataset_has_points = False
        for _pair, payload in pairs_with_payload:
            if not isinstance(payload, dict):
                continue
            shapes = payload.get("shapes") or []
            if not isinstance(shapes, list):
                continue
            if any(
                isinstance(s, dict)
                and not is_zone_shape_payload(s)
                and (s.get("shape_type") or "polygon").lower() == "point"
                for s in shapes
            ):
                dataset_has_points = True
                break
        # Prefer pose when any keypoints exist to avoid producing mixed-format datasets.
        effective_task = "pose" if dataset_has_points else "segmentation"

    if stop_event is not None and stop_event.is_set():
        return {
            "status": "cancelled",
            "stopped": True,
            "index_file": str(index_file),
            "output_dir": str(output_dir),
            "dataset_dir": None,
            "staging_dir": None,
            "task": effective_task,
            **stats,
        }
    if dataset_dir.exists() and not overwrite:
        raise FileExistsError(
            f"YOLO dataset directory already exists (overwrite=False): {dataset_dir}"
        )

    staging_parent = (output_dir / "logs") if keep_staging else output_dir
    staging_parent.mkdir(parents=True, exist_ok=True)
    staging_dir = make_private_tempdir(prefix=".index_staging_", dir=staging_parent)

    try:
        total = len(pairs)
        pair_parents = [str(p.json_path.parent) for p in pairs]
        try:
            common_pairs_root = Path(os.path.commonpath(pair_parents))
        except ValueError:
            common_pairs_root = index_file.parent
        if len({p.json_path.parent for p in pairs}) == 1 and index_file.parent.is_dir():
            if normalize_split_name(common_pairs_root.name) is not None:
                common_pairs_root = common_pairs_root.parent
            else:
                try:
                    shared = Path(
                        os.path.commonpath(
                            [str(index_file.parent), str(common_pairs_root)]
                        )
                    )
                    if shared != Path(common_pairs_root.anchor):
                        common_pairs_root = shared
                except ValueError:
                    pass
        staged_count = 0
        for i, (pair, cached_payload) in enumerate(pairs_with_payload, start=1):
            if stop_event is not None and stop_event.is_set():
                return {
                    "status": "cancelled",
                    "stopped": True,
                    "index_file": str(index_file),
                    "output_dir": str(output_dir),
                    "dataset_dir": None,
                    "staging_dir": str(staging_dir) if keep_staging else None,
                    "task": effective_task,
                    **stats,
                }

            # Validate payload before staging image so malformed records never leave orphan PNGs.
            if not isinstance(cached_payload, dict):
                logger.warning("Skipping non-dict JSON payload: %s", pair.json_path)
                stats["skipped_other"] += 1
                continue

            unique = _short_hash(str(pair.json_path))
            stem = f"{pair.json_path.stem}__{unique}"
            split_name = _infer_split_from_path(pair.json_path, root=common_pairs_root)
            # Preserve sanitized source-group subdirectory so group_by_source=True
            # keeps multi-video folders separated instead of collapsing to "default".
            group_subdir: Optional[str] = None
            try:
                rel_parent = pair.json_path.parent.relative_to(common_pairs_root)
                rel_parts = [
                    re.sub(r"[^A-Za-z0-9_.-]+", "_", p).strip("._")
                    for p in rel_parent.parts
                    if p
                    and p not in {".", ".."}
                    and p.lower() != (split_name or "").lower()
                ]
                rel_parts = [p for p in rel_parts if p]
                if rel_parts:
                    group_subdir = "/".join(rel_parts)
            except ValueError:
                parent_tok = re.sub(
                    r"[^A-Za-z0-9_.-]+", "_", pair.json_path.parent.name
                ).strip("._")
                if parent_tok:
                    group_subdir = parent_tok
            split_dir = staging_dir / split_name if split_name else staging_dir
            if group_subdir:
                split_dir = split_dir / group_subdir
            split_dir.mkdir(parents=True, exist_ok=True)
            staged_json = split_dir / f"{stem}.json"
            payload = dict(cached_payload)

            if effective_task in {"segmentation", "detect"}:
                shapes = payload.get("shapes") or []
                if not isinstance(shapes, list):
                    shapes = []
                payload["shapes"] = [
                    s
                    for s in shapes
                    if isinstance(s, dict)
                    and (s.get("shape_type") or "polygon").lower() != "point"
                ]
                if not include_empty and not is_labeled_frame_payload(
                    payload, include_negative=True
                ):
                    stats["skipped_empty_shapes"] += 1
                    continue
            # For pose, keep polygons + points so polygons can provide better bounds.

            # Keep native image extensions via hardlink/copy unless EXIF transpose is needed,
            # avoiding expensive JPEG->PNG decode/re-encode overhead.
            src_suffix = pair.image_path.suffix.lower()
            needs_transpose = src_suffix != ".png" and image_needs_exif_transpose(
                pair.image_path
            )
            if src_suffix in IMAGE_EXTENSIONS and not needs_transpose:
                actual_staged_img = split_dir / f"{stem}{pair.image_path.suffix}"
                _install_file(pair.image_path, actual_staged_img, mode=link_mode)
            else:
                staged_png = split_dir / f"{stem}.png"
                actual_staged_img = staged_png
                try:
                    from PIL import Image, ImageOps

                    with Image.open(pair.image_path) as img:
                        orig_size = img.size
                        transposed = ImageOps.exif_transpose(img)
                        transposed.save(staged_png)
                        if (
                            transposed.size != orig_size
                            or not payload.get("imageWidth")
                            or not payload.get("imageHeight")
                        ):
                            payload["imageWidth"] = int(transposed.size[0])
                            payload["imageHeight"] = int(transposed.size[1])
                except Exception:
                    actual_staged_img = split_dir / f"{stem}{pair.image_path.suffix}"
                    _install_file(pair.image_path, actual_staged_img, mode="copy")

            payload["imagePath"] = actual_staged_img.name
            payload.pop("imageData", None)
            staged_json.write_text(
                json.dumps(payload, separators=(",", ":")),
                encoding="utf-8",
            )
            staged_count += 1

            if pred_worker is not None and total > 0:
                pct = int(round((i / total) * 100))
                pred_worker.progress_signal.emit(max(0, min(100, pct)))

        stats["pairs_ok"] = staged_count
        if staged_count == 0:
            return {
                "status": "no_pairs",
                "index_file": str(index_file),
                "output_dir": str(output_dir),
                "staging_dir": str(staging_dir) if keep_staging else None,
                **stats,
            }

        if stop_event is not None and stop_event.is_set():
            return {
                "status": "cancelled",
                "stopped": True,
                "index_file": str(index_file),
                "output_dir": str(output_dir),
                "dataset_dir": None,
                "staging_dir": str(staging_dir) if keep_staging else None,
                "task": effective_task,
                **stats,
            }

        staged_schema_path: Optional[str] = None
        discovered_schema = _discover_pose_schema_file(
            pose_schema_path=pose_schema_path,
            pairs=pairs,
            common_pairs_root=common_pairs_root,
            index_file=index_file,
            allowed_roots=norm_allowed_roots,
        )
        if discovered_schema is not None:
            schema_ext = discovered_schema.suffix.lower()
            if schema_ext not in {".json", ".yaml", ".yml"}:
                schema_ext = ".json"
            staged_schema = staging_dir / f"pose_schema{schema_ext}"
            shutil.copy2(discovered_schema, staged_schema)
            staged_schema_path = str(staged_schema)

        for meta_parent in (index_file.parent, common_pairs_root):
            proj_meta = meta_parent / "project.annolid.json"
            if proj_meta.is_file() and (
                not norm_allowed_roots
                or is_path_within_roots(proj_meta, norm_allowed_roots)
            ):
                dst_proj = staging_dir / "project.annolid.json"
                if not dst_proj.exists():
                    shutil.copy2(proj_meta, dst_proj)
                break

        staged_dataset_dir = staging_dir / dataset_dir.name
        converter = Labelme2YOLO(
            str(staging_dir),
            to_seg=(effective_task != "detect"),
            yolo_dataset_name=dataset_dir.name,
            include_visibility=bool(include_visibility),
            pose_schema_path=staged_schema_path,
            output_dir=staged_dataset_dir,
        )
        converter.convert(
            val_size=val_size,
            test_size=test_size,
            seed=int(seed),
            group_by_source=bool(group_by_source),
            stop_event=stop_event,
        )

        if stop_event is not None and stop_event.is_set():
            return {
                "status": "cancelled",
                "stopped": True,
                "index_file": str(index_file),
                "output_dir": str(output_dir),
                "dataset_dir": None,
                "staging_dir": str(staging_dir) if keep_staging else None,
                "task": effective_task,
                **stats,
            }

        if not staged_dataset_dir.exists():
            raise RuntimeError(f"YOLO dataset folder not created: {staged_dataset_dir}")

        dataset_dir = _validate_dataset_dir(output_dir, dataset_name)
        backup_dir: Optional[Path] = None
        if dataset_dir.exists():
            if not overwrite:
                raise FileExistsError(
                    f"YOLO dataset directory already exists (overwrite=False): {dataset_dir}"
                )
            backup_dir = Path(
                tempfile.mkdtemp(
                    prefix=f".{dataset_dir.name}_bak_", dir=str(output_dir)
                )
            )
            backup_dir.rmdir()
            os.replace(dataset_dir, backup_dir)
        try:
            shutil.move(str(staged_dataset_dir), str(dataset_dir))
        except Exception:
            if (
                backup_dir is not None
                and backup_dir.exists()
                and not dataset_dir.exists()
            ):
                os.replace(backup_dir, dataset_dir)
            raise
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)

        return {
            "status": "ok",
            "index_file": str(index_file),
            "output_dir": str(output_dir),
            "dataset_dir": str(dataset_dir),
            "staging_dir": str(staging_dir) if keep_staging else None,
            "task": effective_task,
            **stats,
        }
    finally:
        if not keep_staging:
            try:
                shutil.rmtree(staging_dir, ignore_errors=True)
            except Exception:
                logger.debug("Failed to cleanup staging directory.", exc_info=True)
