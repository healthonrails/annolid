"""Utilities for collecting LabelMe-style PNG/JSON annotation pairs.

This is useful for aggregating manually corrected annotations saved across
multiple Annolid sessions into a single dataset directory.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import yaml
from annolid.datasets._utils import (
    balanced_group_split_keys,
    is_path_within_roots,
    normalize_allowed_roots,
    validate_relative_path,
)
from annolid.domain.datasets import CollectedPair
from annolid.utils.annotation_store import (
    AnnotationStore,
    AnnotationStoreError,
    iter_annotation_stores_in_dir,
    iter_dual_source_frame_paths,
    load_labelme_json,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text, install_file
from annolid.utils.logger import logger
from annolid.utils.log_paths import (
    APP_LABEL_INDEX_SUBDIR,
    APP_LOGS_DIRNAME,
    ANNOLID_LOGS_DIRNAME,
    resolve_annolid_logs_root,
)


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
DEFAULT_LABEL_INDEX_DIRNAME = f"{APP_LOGS_DIRNAME}/{APP_LABEL_INDEX_SUBDIR}"
DEFAULT_LABEL_INDEX_NAME = "annolid_dataset.jsonl"
_SPLIT_NAME_PATTERN = re.compile(
    r"^(train(?:ing)?|val|valid(?:ation)?|test)(?:[_-].+)?$",
    re.IGNORECASE,
)
_NON_LABELME_JSON_NAMES = frozenset(
    {
        "project.annolid.json",
        "pose_schema.json",
        "pose_label_qc.json",
        "identity_governor_report.json",
        "temporal_identity_repair_report.json",
        "dataset_summary.json",
        "train_config.json",
        "train_summary.json",
        "metrics.json",
        "annotations.json",
        "annotations_train.json",
        "annotations_valid.json",
        "person_keypoints.json",
        "instances.json",
    }
)


def is_non_labelme_json(path: Path) -> bool:
    """Return True when *path* is a metadata/COCO/project JSON rather than a LabelMe frame."""
    name = path.name
    low = name.lower()
    return bool(
        name in _NON_LABELME_JSON_NAMES
        or low.endswith(".subjects.json")
        or low.endswith(".stats.json")
        or low.endswith("_tracking_stats.json")
        or low.endswith(".segments.json")
        or low.endswith("_zones.json")
        or low.startswith(("instances_", "person_keypoints_", "pose_schema"))
    )


def default_annolid_logs_root(dataset_root: Optional[Path] = None) -> Path:
    """Resolve the annolid_logs root with bot-workspace fallback."""
    return resolve_annolid_logs_root(dataset_root)


def default_label_index_path(dataset_root: Optional[Path] = None) -> Path:
    logs_root = default_annolid_logs_root(dataset_root)
    return logs_root / APP_LABEL_INDEX_SUBDIR / DEFAULT_LABEL_INDEX_NAME


def resolve_label_index_path(
    index_file: Path, dataset_root: Optional[Path] = None
) -> Path:
    """Resolve index file path, anchoring relative paths to dataset_root/logs.

    When dataset_root is missing, relative paths are anchored to the bot workspace
    logs directory.
    """
    candidate = Path(index_file).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    logs_root = default_annolid_logs_root(dataset_root).resolve()
    parts = [p for p in candidate.parts if p not in (".", "")]
    if any(p == ".." for p in parts):
        raise ValueError(
            f"Unsafe relative index_file path (path traversal not allowed): {index_file!r}"
        )
    if not parts:
        return (logs_root / DEFAULT_LABEL_INDEX_NAME).resolve()
    if parts[0] in {ANNOLID_LOGS_DIRNAME, APP_LOGS_DIRNAME}:
        parts = parts[1:]
    if not parts:
        return (logs_root / APP_LABEL_INDEX_SUBDIR / DEFAULT_LABEL_INDEX_NAME).resolve()
    resolved = logs_root.joinpath(*parts)
    if resolved.suffix:
        # Plain filename should default under logs/label_index
        if len(parts) == 1:
            return (logs_root / APP_LABEL_INDEX_SUBDIR / parts[0]).resolve()
        return resolved.resolve()
    return (resolved / DEFAULT_LABEL_INDEX_NAME).resolve()


def normalize_labelme_sources(
    sources: Sequence[Path],
) -> Tuple[List[Path], List[Path]]:
    existing: List[Path] = []
    missing: List[Path] = []
    seen: Set[Path] = set()
    for src in sources:
        candidate = Path(src).expanduser()
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.exists():
            existing.append(resolved)
        else:
            missing.append(candidate)
    return existing, missing


def _find_sidecar_image(json_path: Path) -> Optional[Path]:
    base = json_path.with_suffix("")
    for ext in IMAGE_EXTENSIONS:
        candidate = base.with_suffix(ext)
        if candidate.exists():
            return candidate
        upper_cand = base.with_suffix(ext.upper())
        if upper_cand != candidate and upper_cand.exists():
            return upper_cand
    return None


def _load_labelme_payload(json_path: Path) -> Optional[Dict[str, object]]:
    try:
        payload = load_labelme_json(json_path)
    except Exception:
        return None
    if isinstance(payload, dict):
        return payload
    return None


def _is_valid_image_candidate(
    candidate: Path,
    *,
    allowed_roots: Tuple[Path, ...] = (),
) -> bool:
    if candidate.suffix.lower() not in IMAGE_EXTENSIONS:
        return False
    if not candidate.is_file():
        return False
    if allowed_roots and not is_path_within_roots(candidate, allowed_roots):
        return False
    return True


def resolve_image_path(
    json_path: Path,
    *,
    payload: Optional[Dict[str, object]] = None,
    allowed_roots: Optional[Sequence[Path | str]] = None,
) -> Optional[Path]:
    """Resolve the image corresponding to a LabelMe JSON file."""
    norm_roots = normalize_allowed_roots(allowed_roots)
    sidecar = _find_sidecar_image(json_path)
    if sidecar is not None and (
        not norm_roots or is_path_within_roots(sidecar, norm_roots)
    ):
        return sidecar

    resolved_payload = (
        payload if isinstance(payload, dict) else _load_labelme_payload(json_path)
    )
    if not isinstance(resolved_payload, dict):
        return None

    image_path = resolved_payload.get("imagePath")
    if not image_path:
        return None

    normalized_image_path = str(image_path).strip().replace("\\", "/")
    if not normalized_image_path:
        return None

    # Avoid treating Windows drive-letter paths (e.g. C:/foo/bar.png) as relative on POSIX.
    has_windows_drive = (
        len(normalized_image_path) >= 2 and normalized_image_path[1] == ":"
    )
    if not has_windows_drive:
        candidate = Path(normalized_image_path)
        if not candidate.is_absolute():
            candidate = json_path.parent / candidate
        if _is_valid_image_candidate(candidate, allowed_roots=norm_roots):
            return candidate

    # Fallback to basename next to json_path (e.g. Windows paths copied to POSIX).
    image_basename = Path(normalized_image_path).name
    if image_basename and image_basename not in {".", ".."}:
        local_candidate = json_path.parent / image_basename
        if _is_valid_image_candidate(local_candidate, allowed_roots=norm_roots):
            return local_candidate

    # As a final fallback, look for common extensions with the same stem.
    stem = Path(normalized_image_path).stem
    if stem and stem not in {".", ".."}:
        base = json_path.parent / stem
        for ext in IMAGE_EXTENSIONS:
            alt = base.with_suffix(ext)
            if _is_valid_image_candidate(alt, allowed_roots=norm_roots):
                return alt
            upper_alt = base.with_suffix(ext.upper())
            if upper_alt != alt and _is_valid_image_candidate(
                upper_alt, allowed_roots=norm_roots
            ):
                return upper_alt
    return None


def is_labeled_labelme_json(
    json_path: Path,
    *,
    payload: Optional[Dict[str, object]] = None,
    include_negative: bool = True,
) -> bool:
    """Return True when the JSON contains at least one shape or marks a negative frame."""
    from annolid.annotation.negative_frames import is_labeled_frame_payload

    resolved_payload = (
        payload if isinstance(payload, dict) else _load_labelme_payload(json_path)
    )
    return is_labeled_frame_payload(resolved_payload, include_negative=include_negative)


def build_label_index_record(
    *,
    image_path: Path,
    json_path: Optional[Path],
    source: str,
    payload: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    record: Dict[str, object] = {
        "record_version": 1,
        "indexed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": source,
        "image_path": str(Path(image_path).expanduser().resolve()),
        "json_path": str(Path(json_path).expanduser().resolve()) if json_path else None,
    }

    if json_path:
        json_path_obj = Path(json_path)
        payload_data = (
            payload
            if isinstance(payload, dict)
            else _load_labelme_payload(json_path_obj)
        )
        if isinstance(payload_data, dict):
            from annolid.annotation.negative_frames import is_negative_frame_payload

            shapes = payload_data.get("shapes", [])
            if isinstance(shapes, list):
                label_counts: Dict[str, int] = {}
                for s in shapes:
                    if isinstance(s, dict):
                        lbl = str(s.get("label") or "").strip()
                        if lbl:
                            label_counts[lbl] = label_counts.get(lbl, 0) + 1
                record["shapes_count"] = len(shapes)
                record["labels"] = sorted(label_counts.keys())
                if label_counts:
                    record["label_counts"] = label_counts
            if is_negative_frame_payload(payload_data):
                record["negative_frame"] = True
            for key in ("imageHeight", "imageWidth", "imagePath"):
                if key in payload_data:
                    record[key] = payload_data.get(key)

        stat_target = json_path_obj
        if not stat_target.exists():
            try:
                candidate_store = AnnotationStore.for_frame_path(
                    json_path_obj
                ).store_path
                if candidate_store.exists():
                    stat_target = candidate_store
                elif json_path_obj.parent.is_dir():
                    for extra_store in iter_annotation_stores_in_dir(
                        json_path_obj.parent
                    ):
                        if extra_store.exists():
                            stat_target = extra_store
                            break
            except (AnnotationStoreError, OSError, ValueError):
                logger.debug(
                    "Failed resolving annotation store stat target for %s",
                    json_path_obj,
                    exc_info=True,
                )
        try:
            stat = stat_target.stat()
        except OSError:
            pass
        else:
            record["json_mtime_ns"] = stat.st_mtime_ns
            record["json_size"] = stat.st_size

    try:
        stat = Path(image_path).stat()
    except OSError:
        pass
    else:
        record["image_mtime_ns"] = stat.st_mtime_ns
        record["image_size"] = stat.st_size

    return record


def _iter_jsonl_records(path: Path) -> Iterator[Dict[str, object]]:
    if not path.exists():
        return
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    yield payload
    except OSError:
        return


def iter_label_index_records(index_file: Path) -> Iterator[Dict[str, object]]:
    """Iterate label index JSONL records."""
    yield from _iter_jsonl_records(Path(index_file))


def load_indexed_image_paths(index_file: Path) -> Set[str]:
    """Return all image paths already present in an index file."""
    indexed: Set[str] = set()
    for rec in iter_label_index_records(Path(index_file)):
        image_path = rec.get("image_path")
        if isinstance(image_path, str) and image_path:
            indexed.add(image_path)
    return indexed


def append_label_index_record(
    index_file: Path,
    record: Dict[str, object],
) -> None:
    index_file = Path(index_file).expanduser().resolve()
    _ensure_dir(index_file.parent)
    with index_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, separators=(",", ":")))
        fh.write("\n")


def index_labelme_pair(
    *,
    json_path: Path,
    index_file: Path,
    image_path: Optional[Path] = None,
    include_empty: bool = False,
    source: str = "annolid",
) -> Optional[Dict[str, object]]:
    """Append one labeled pair to an index file (no file copying)."""
    json_path = Path(json_path)
    payload = _load_labelme_payload(json_path)
    if not json_path.exists() and payload is None:
        return None

    if not include_empty and not is_labeled_labelme_json(json_path, payload=payload):
        return None

    resolved_image = (
        Path(image_path)
        if image_path
        else resolve_image_path(json_path, payload=payload)
    )
    if resolved_image is None or not resolved_image.exists():
        return None

    record = build_label_index_record(
        image_path=resolved_image,
        json_path=json_path,
        source=source,
        payload=payload,
    )
    append_label_index_record(index_file, record)
    return record


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _install_file(
    src: Path,
    dst: Path,
    *,
    mode: str,
    overwrite: bool,
) -> None:
    install_file(src, dst, mode=mode, overwrite=overwrite)


def collect_labelme_pair(
    json_path: Path,
    dataset_root: Path,
    *,
    image_path: Optional[Path] = None,
    group: Optional[str] = None,
    mode: str = "hardlink",
    overwrite: bool = True,
    include_empty: bool = False,
    manifest_name: str = "manifest.jsonl",
    payload: Optional[Dict[str, object]] = None,
) -> Optional[CollectedPair]:
    """Collect one JSON+image pair into the dataset root.

    Args:
        json_path: Source LabelMe JSON path.
        dataset_root: Root dataset directory that will receive collected files.
        image_path: Optional explicit image path; otherwise inferred.
        group: Optional subfolder name under dataset_root (defaults to json parent).
        mode: One of "hardlink", "copy", "symlink".
        overwrite: Replace existing collected files when True.
        include_empty: Collect JSON files with empty "shapes" when True.
        manifest_name: Append collection events to this jsonl file in dataset_root.
        payload: Optional pre-loaded LabelMe dict to avoid redundant disk reads.
    """
    json_path = Path(json_path)
    json_on_disk = json_path.exists()
    is_stub_json = False
    raw_disk: Optional[Dict[str, object]] = None
    if json_on_disk and payload is None:
        try:
            parsed_disk = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(parsed_disk, dict):
                raw_disk = parsed_disk
                if "annotation_store" in parsed_disk and "shapes" not in parsed_disk:
                    is_stub_json = True
        except (OSError, ValueError, TypeError):
            is_stub_json = False

    needs_materialize = (not json_on_disk) or is_stub_json
    resolved_payload: Optional[Dict[str, object]]
    if isinstance(payload, dict):
        resolved_payload = payload
    elif needs_materialize:
        resolved_payload = _load_labelme_payload(json_path)
    else:
        resolved_payload = raw_disk
    if needs_materialize and resolved_payload is None:
        return None

    if not include_empty and not is_labeled_labelme_json(
        json_path, payload=resolved_payload
    ):
        return None

    resolved_image = (
        Path(image_path)
        if image_path
        else resolve_image_path(json_path, payload=resolved_payload)
    )
    if resolved_image is None or not resolved_image.exists():
        return None

    dataset_root = Path(dataset_root).expanduser().resolve()
    manifest_rel = validate_relative_path(manifest_name, label="manifest_name")
    manifest_path = (dataset_root / manifest_rel).resolve()
    if manifest_path != dataset_root and dataset_root not in manifest_path.parents:
        raise ValueError(
            f"Unsafe manifest_name escaping dataset_root: {manifest_name!r}"
        )

    if group is None:
        group_name = json_path.parent.name or "labels"
    else:
        group_name = str(group)
    if group_name.strip() == "":
        dest_dir = dataset_root
    else:
        group_rel = Path(group_name)
        if group_rel.is_absolute() or ".." in group_rel.parts:
            raise ValueError(
                f"Unsafe collection group escaping dataset_root: {group_name!r}"
            )
        dest_dir = (dataset_root / group_rel).resolve()
        if dest_dir != dataset_root and dataset_root not in dest_dir.parents:
            raise ValueError(
                f"Unsafe collection group escaping dataset_root: {group_name!r}"
            )
    dest_json = dest_dir / json_path.name
    dest_image = dest_dir / resolved_image.name

    needs_imagepath_rewrite = (
        isinstance(resolved_payload, dict)
        and str(resolved_payload.get("imagePath") or "").strip() != dest_image.name
    )
    if json_on_disk and not is_stub_json and not needs_imagepath_rewrite:
        _install_file(json_path, dest_json, mode=mode, overwrite=overwrite)
    elif overwrite or not dest_json.exists():
        _ensure_dir(dest_json.parent)
        materialized = dict(
            resolved_payload
            if isinstance(resolved_payload, dict)
            else (_load_labelme_payload(json_path) or {})
        )
        materialized["imagePath"] = dest_image.name
        atomic_write_json(dest_json, materialized, indent=2)
    _install_file(resolved_image, dest_image, mode=mode, overwrite=overwrite)
    try:
        json_stat_source = (
            dest_json
            if (needs_materialize and dest_json.exists())
            else (json_path if json_on_disk else dest_json)
        )
        record: Dict[str, object] = {
            "collected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": mode,
            "group": group_name,
            "source_json": str(json_path.resolve()),
            "source_image": str(resolved_image.resolve()),
            "dest_json": str(dest_json),
            "dest_image": str(dest_image),
            "source_json_mtime_ns": json_stat_source.stat().st_mtime_ns,
            "source_image_mtime_ns": resolved_image.stat().st_mtime_ns,
            "source_json_size": json_stat_source.stat().st_size,
            "source_image_size": resolved_image.stat().st_size,
        }
        _ensure_dir(manifest_path.parent)
        with manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, separators=(",", ":")))
            fh.write("\n")
    except Exception as exc:
        logger.warning("Failed to update label collection manifest: %s", exc)

    return CollectedPair(
        source_json=json_path,
        source_image=resolved_image,
        dest_json=dest_json,
        dest_image=dest_image,
    )


def iter_labelme_json_files(source: Path, *, recursive: bool = True) -> Iterator[Path]:
    yield from iter_dual_source_frame_paths(
        Path(source),
        recursive=recursive,
        exclude_json=is_non_labelme_json,
        canonical_store_only=True,
    )


def iter_labelme_pairs(
    sources: Sequence[Path],
    *,
    recursive: bool = True,
    include_empty: bool = False,
) -> List[Tuple[Path, Path]]:
    pairs: List[Tuple[Path, Path]] = []
    for src in sources:
        for json_path in iter_labelme_json_files(Path(src), recursive=recursive):
            sidecar = _find_sidecar_image(json_path)
            payload: Optional[Dict[str, object]] = None
            if (not include_empty) or sidecar is None:
                payload = _load_labelme_payload(json_path)
            if not include_empty and not is_labeled_labelme_json(
                json_path, payload=payload
            ):
                continue
            image_path = (
                sidecar
                if sidecar is not None
                else resolve_image_path(json_path, payload=payload)
            )
            if image_path is None or not Path(image_path).exists():
                continue
            pairs.append((Path(json_path), Path(image_path)))
    return pairs


def _group_key_from_path(path: Path, *, group_by: str, regex: Optional[str]) -> str:
    group_by = str(group_by or "parent").strip().lower()
    if group_by == "none":
        return ""
    if group_by == "parent":
        return path.parent.name or path.name
    if group_by == "grandparent":
        return path.parent.parent.name or path.parent.name or path.name
    if group_by == "stem_prefix":
        stem = path.stem
        for sep in ("_", "-", "."):
            if sep in stem:
                return stem.split(sep)[0]
        return stem
    if group_by == "regex" and regex:
        import re

        match = re.search(regex, path.as_posix())
        if match:
            if match.groups():
                return match.group(1)
            return match.group(0)
    return path.parent.name or path.name


def normalize_split_name(name: str) -> Optional[str]:
    """Normalize a split folder name (e.g. ``train_01``, ``valid``, ``test``) to ``train``/``val``/``test``."""
    token = str(name or "").strip().lower()
    match = _SPLIT_NAME_PATTERN.match(token)
    if not match:
        return None
    base = match.group(1).lower()
    if base.startswith("train"):
        return "train"
    if base.startswith("val") or base.startswith("valid"):
        return "val"
    if base == "test":
        return "test"
    return None


_normalize_split_name = normalize_split_name


def _infer_split_from_relative_path(rel_path: Path) -> Optional[str]:
    # Infer from directory names only (not from file stem).
    for part in reversed(rel_path.parts[:-1]):
        split = _normalize_split_name(part)
        if split:
            return split
    return None


def infer_split_pairs_from_sources(
    pairs: Sequence[Tuple[Path, Path]],
    *,
    sources: Sequence[Path],
) -> Optional[Dict[str, List[Tuple[Path, Path]]]]:
    roots = []
    for src in sources:
        candidate = Path(src).expanduser()
        if not candidate.exists():
            continue
        try:
            roots.append(candidate.resolve())
        except OSError:
            roots.append(candidate)
    if not roots:
        return None

    # Prefer the most specific source root first.
    roots.sort(key=lambda p: len(p.parts), reverse=True)
    # Recognize explicit multi-root split directories (e.g. sources=[data/train, data/val])
    # only when >=2 distinct exact split names are passed as roots so a single folder
    # named "test_project" is never misclassified as a test split.
    exact_split_tokens = {
        "train": "train",
        "training": "train",
        "val": "val",
        "valid": "val",
        "validation": "val",
        "test": "test",
    }
    root_exact_splits = {
        root: exact_split_tokens[root.name.strip().lower()]
        for root in roots
        if root.name.strip().lower() in exact_split_tokens
    }
    allow_root_name_fallback = len(set(root_exact_splits.values())) >= 2

    splits: Dict[str, List[Tuple[Path, Path]]] = {"train": [], "val": [], "test": []}
    unmatched: List[Tuple[Path, Path]] = []

    for pair in pairs:
        json_path = Path(pair[0])
        try:
            resolved = json_path.resolve()
        except OSError:
            resolved = json_path

        split_name: Optional[str] = None
        for root in roots:
            try:
                rel = resolved.relative_to(root)
            except ValueError:
                continue
            split_name = _infer_split_from_relative_path(rel)
            if split_name is None and allow_root_name_fallback:
                split_name = root_exact_splits.get(root)
            if split_name:
                break

        if split_name:
            splits[split_name].append(pair)
        else:
            unmatched.append(pair)

    if not any(splits.values()):
        return None

    # Keep non-matching files in train by default.
    if unmatched:
        splits["train"].extend(unmatched)

    return splits


def split_labelme_pairs(
    pairs: Sequence[Tuple[Path, Path]],
    *,
    val_size: float = 0.1,
    test_size: float = 0.0,
    seed: int = 0,
    group_by: str = "parent",
    group_regex: Optional[str] = None,
) -> Dict[str, List[Tuple[Path, Path]]]:
    import random

    total = len(pairs)
    if total == 0:
        return {"train": [], "val": [], "test": []}

    val_size = max(0.0, float(val_size))
    test_size = max(0.0, float(test_size))
    if val_size + test_size >= 1.0:
        raise ValueError("val_size + test_size must be < 1.0")

    rng = random.Random(int(seed))
    group_by_norm = str(group_by or "parent").strip().lower()

    if group_by_norm == "none":
        indices = list(range(total))
        rng.shuffle(indices)
        val_n = int(round(val_size * total))
        test_n = int(round(test_size * total))
        while val_n + test_n >= total and (val_n > 0 or test_n > 0):
            if test_n > 0:
                test_n -= 1
            elif val_n > 0:
                val_n -= 1
        val_idx = set(indices[:val_n])
        test_idx = set(indices[val_n : val_n + test_n])
        train = []
        val = []
        test = []
        for i, pair in enumerate(pairs):
            if i in val_idx:
                val.append(pair)
            elif i in test_idx:
                test.append(pair)
            else:
                train.append(pair)
        return {"train": train, "val": val, "test": test}

    groups: Dict[str, List[Tuple[Path, Path]]] = {}
    for json_path, image_path in pairs:
        key = _group_key_from_path(
            Path(image_path), group_by=group_by_norm, regex=group_regex
        )
        groups.setdefault(key, []).append((json_path, image_path))

    train_keys, val_keys, test_keys = balanced_group_split_keys(
        {k: len(v) for k, v in groups.items()},
        val_size=val_size,
        test_size=test_size,
        seed=int(seed),
    )

    train: List[Tuple[Path, Path]] = []
    val: List[Tuple[Path, Path]] = []
    test: List[Tuple[Path, Path]] = []
    for key in train_keys:
        train.extend(groups[key])
    for key in val_keys:
        val.extend(groups[key])
    for key in test_keys:
        test.extend(groups[key])

    return {"train": train, "val": val, "test": test}


def infer_labelme_keypoint_names(
    pairs: Sequence[Tuple[Path, Path]],
    *,
    max_files: int = 500,
    min_count: int = 1,
) -> List[str]:
    counts: Dict[str, int] = {}
    inspected = 0
    for json_path, _ in pairs:
        if inspected >= int(max_files):
            break
        inspected += 1
        try:
            payload = load_labelme_json(json_path)
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        shapes = payload.get("shapes")
        if not isinstance(shapes, list):
            continue
        for shape in shapes:
            if not isinstance(shape, dict):
                continue
            if shape.get("shape_type") != "point":
                continue
            label = str(shape.get("label") or "").strip()
            if not label:
                continue
            counts[label] = counts.get(label, 0) + 1

    items = [(name, cnt) for name, cnt in counts.items() if cnt >= int(min_count)]
    items.sort(key=lambda x: (-x[1], x[0]))
    return [name for name, _ in items]


def write_labelme_index(
    pairs: Sequence[Tuple[Path, Path]],
    *,
    index_file: Path,
    source: str = "annolid_cli",
) -> None:
    index_file = Path(index_file).expanduser().resolve()
    _ensure_dir(index_file.parent)
    lines = [
        json.dumps(
            build_label_index_record(
                image_path=Path(image_path),
                json_path=Path(json_path),
                source=source,
            ),
            separators=(",", ":"),
        )
        for json_path, image_path in pairs
    ]
    payload = ("\n".join(lines) + "\n") if lines else ""
    atomic_write_text(index_file, payload, encoding="utf-8")


def generate_labelme_spec_and_splits(
    *,
    sources: Sequence[Path],
    dataset_root: Path,
    recursive: bool = True,
    include_empty: bool = False,
    split_dir: Optional[str] = None,
    val_size: float = 0.1,
    test_size: float = 0.0,
    seed: int = 0,
    group_by: str = "parent",
    group_regex: Optional[str] = None,
    keypoint_names: Optional[Sequence[str]] = None,
    kpt_dims: int = 3,
    infer_flip_idx: bool = True,
    max_keypoint_files: int = 500,
    min_keypoint_count: int = 1,
    spec_path: Optional[Path] = None,
    split_sources: Optional[Dict[str, Sequence[Path]]] = None,
    source: str = "annolid_cli",
) -> Dict[str, object]:
    dataset_root = Path(dataset_root).expanduser().resolve()
    split_dir_name = str(split_dir or DEFAULT_LABEL_INDEX_DIRNAME)
    split_dir_rel = validate_relative_path(split_dir_name, label="split_dir")
    split_dir_path = (dataset_root / split_dir_rel).resolve()
    if split_dir_path != dataset_root and dataset_root not in split_dir_path.parents:
        raise ValueError(f"Unsafe split_dir escaping dataset_root: {split_dir_name!r}")
    split_dir_path.mkdir(parents=True, exist_ok=True)

    if split_sources:
        splits = {
            "train": iter_labelme_pairs(
                split_sources.get("train", []),
                recursive=recursive,
                include_empty=include_empty,
            ),
            "val": iter_labelme_pairs(
                split_sources.get("val", []),
                recursive=recursive,
                include_empty=include_empty,
            ),
            "test": iter_labelme_pairs(
                split_sources.get("test", []),
                recursive=recursive,
                include_empty=include_empty,
            ),
        }
        pairs = splits["train"] + splits["val"] + splits["test"]
    else:
        pairs = iter_labelme_pairs(
            sources,
            recursive=recursive,
            include_empty=include_empty,
        )
        inferred_splits = infer_split_pairs_from_sources(pairs, sources=sources)
        if inferred_splits:
            splits = inferred_splits
        else:
            splits = split_labelme_pairs(
                pairs,
                val_size=float(val_size),
                test_size=float(test_size),
                seed=int(seed),
                group_by=str(group_by),
                group_regex=(str(group_regex) if group_regex else None),
            )

    train_index: Optional[Path] = split_dir_path / "labelme_train.jsonl"
    val_index: Optional[Path] = split_dir_path / "labelme_val.jsonl"
    test_index: Optional[Path] = split_dir_path / "labelme_test.jsonl"

    if splits.get("train"):
        write_labelme_index(
            splits.get("train", []), index_file=train_index, source=source
        )
    else:
        train_index = None
    if splits.get("val"):
        write_labelme_index(splits.get("val", []), index_file=val_index, source=source)
    else:
        val_index = None
    if splits.get("test"):
        write_labelme_index(
            splits.get("test", []), index_file=test_index, source=source
        )
    else:
        test_index = None

    names_list = [str(n).strip() for n in (keypoint_names or []) if str(n).strip()]
    if not names_list:
        names_list = infer_labelme_keypoint_names(
            pairs,
            max_files=int(max_keypoint_files),
            min_count=int(min_keypoint_count),
        )
    if not names_list:
        raise ValueError(
            "Could not infer keypoint names from LabelMe JSONs. "
            "Provide keypoint names explicitly."
        )

    flip_idx = None
    if bool(infer_flip_idx):
        from annolid.segmentation.dino_kpseg.keypoints import infer_flip_idx_from_names

        flip_idx = infer_flip_idx_from_names(names_list, kpt_count=len(names_list))

    spec_out = spec_path or (dataset_root / "labelme_spec.yaml")
    spec_file = build_labelme_spec(
        dataset_root=dataset_root,
        train_index=train_index if splits.get("train") else None,
        val_index=val_index,
        test_index=test_index,
        keypoint_names=names_list,
        kpt_dims=int(kpt_dims),
        flip_idx=flip_idx,
        output_yaml=Path(spec_out),
    )
    return {
        "spec_path": str(spec_file),
        "split_counts": {
            "train": len(splits.get("train", [])),
            "val": len(splits.get("val", [])),
            "test": len(splits.get("test", [])),
        },
        "train_index": str(train_index) if train_index else None,
        "val_index": str(val_index) if val_index else None,
        "test_index": str(test_index) if test_index else None,
        "keypoint_names": names_list,
        "flip_idx": flip_idx,
    }


def build_labelme_spec(
    *,
    dataset_root: Path,
    train_index: Optional[Path],
    val_index: Optional[Path],
    test_index: Optional[Path],
    keypoint_names: List[str],
    kpt_dims: int = 3,
    flip_idx: Optional[List[int]] = None,
    output_yaml: Path,
) -> Path:
    resolved_root = Path(dataset_root).expanduser().resolve()

    def _format_index_entry(index_path: Path) -> str:
        resolved_idx = Path(index_path).expanduser().resolve()
        try:
            return resolved_idx.relative_to(resolved_root).as_posix()
        except ValueError:
            return str(resolved_idx)

    payload: Dict[str, object] = {
        "format": "labelme",
        "path": str(resolved_root),
        "kpt_shape": [int(len(keypoint_names)), int(kpt_dims)],
        "keypoint_names": list(keypoint_names),
    }
    if train_index:
        payload["train"] = _format_index_entry(train_index)
    if val_index:
        payload["val"] = _format_index_entry(val_index)
    if test_index:
        payload["test"] = _format_index_entry(test_index)
    if flip_idx:
        payload["flip_idx"] = list(flip_idx)

    output_yaml = Path(output_yaml).expanduser().resolve()
    _ensure_dir(output_yaml.parent)
    atomic_write_text(
        output_yaml, yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
    )
    return output_yaml


def collect_labelme_dataset(
    sources: Sequence[Path],
    dataset_root: Path,
    *,
    recursive: bool = True,
    mode: str = "hardlink",
    overwrite: bool = False,
    include_empty: bool = False,
    flat: bool = False,
) -> Dict[str, int]:
    """Collect all label pairs found in the sources into dataset_root."""
    collected = 0
    skipped = 0
    missing_image = 0

    for src in sources:
        for json_path in iter_labelme_json_files(Path(src), recursive=recursive):
            sidecar = _find_sidecar_image(json_path)
            payload = _load_labelme_payload(json_path)
            image_path = (
                sidecar
                if sidecar is not None
                else resolve_image_path(json_path, payload=payload)
            )
            if image_path is None:
                missing_image += 1
                continue
            group = "" if flat else json_path.parent.name
            pair = collect_labelme_pair(
                json_path,
                dataset_root,
                image_path=image_path,
                group=group,
                mode=mode,
                overwrite=overwrite,
                include_empty=include_empty,
                payload=payload,
            )
            if pair is None:
                skipped += 1
            else:
                collected += 1

    return {
        "collected": collected,
        "skipped": skipped,
        "missing_image": missing_image,
    }


def index_labelme_dataset(
    sources: Sequence[Path],
    *,
    index_file: Path,
    recursive: bool = True,
    include_empty: bool = False,
    dedupe: bool = True,
    source: str = "annolid_cli",
    progress_callback: Optional[Callable[[Dict[str, object]], None]] = None,
    stop_event=None,
    event_sample_limit: int = 25,
) -> Dict[str, object]:
    """Scan sources and append labeled image/json absolute paths to an index file.

    Returns:
        Backward-compatible counters plus bot-friendly structured fields:
        - total_json, processed, stopped
        - skip_reasons: per-reason counts
        - events_sample: bounded list of processed/skipped examples
    """
    appended = 0
    skipped = 0
    missing_image = 0
    processed = 0
    stopped = False
    limit = max(0, int(event_sample_limit))
    skip_reasons: Dict[str, int] = {
        "duplicate_image": 0,
        "empty_labels": 0,
        "missing_image": 0,
        "invalid_json": 0,
    }
    events_sample: List[Dict[str, object]] = []

    indexed_images: Set[str] = set()
    if dedupe:
        indexed_images = load_indexed_image_paths(index_file)

    def _safe_abs(path: Path) -> str:
        candidate = Path(path).expanduser()
        try:
            return str(candidate.resolve())
        except OSError:
            return str(candidate)

    source_paths = [Path(src) for src in sources]
    all_json_files: List[Path] = []
    for src in source_paths:
        all_json_files.extend(
            list(iter_labelme_json_files(Path(src), recursive=recursive))
        )
    all_json_files = sorted(
        all_json_files, key=lambda p: str(Path(p).expanduser()).lower()
    )
    total_json = len(all_json_files)

    resolved_index = Path(index_file).expanduser().resolve()
    index_fh = None
    try:
        for json_path in all_json_files:
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break
            processed += 1
            payload: Optional[Dict[str, object]] = None
            sidecar_image = _find_sidecar_image(json_path)
            if (not include_empty) or sidecar_image is None:
                payload = _load_labelme_payload(json_path)
            image_path = (
                sidecar_image
                if sidecar_image is not None
                else resolve_image_path(json_path, payload=payload)
            )
            event: Dict[str, object] = {
                "json_path": _safe_abs(Path(json_path)),
                "status": "skipped",
            }
            if image_path is not None:
                event["image_path"] = _safe_abs(Path(image_path))
            else:
                event["image_path"] = None

            reason = ""
            if image_path is None:
                reason = "missing_image"
                missing_image += 1
                skipped += 1
                skip_reasons[reason] += 1
            else:
                image_abs = str(Path(image_path).expanduser().resolve())
                if dedupe and image_abs in indexed_images:
                    reason = "duplicate_image"
                    skipped += 1
                    skip_reasons[reason] += 1
                elif (not include_empty) and payload is None:
                    reason = "invalid_json"
                    skipped += 1
                    skip_reasons[reason] += 1
                elif (not include_empty) and (
                    not is_labeled_labelme_json(json_path, payload=payload)
                ):
                    reason = "empty_labels"
                    skipped += 1
                    skip_reasons[reason] += 1
                else:
                    record = build_label_index_record(
                        image_path=Path(image_path),
                        json_path=Path(json_path),
                        source=source,
                        payload=payload,
                    )
                    if index_fh is None:
                        _ensure_dir(resolved_index.parent)
                        index_fh = resolved_index.open("a", encoding="utf-8")
                    index_fh.write(json.dumps(record, separators=(",", ":")))
                    index_fh.write("\n")
                    appended += 1
                    event["status"] = "appended"
                    if dedupe:
                        indexed_images.add(image_abs)

            if reason:
                event["reason"] = reason

            if len(events_sample) < limit:
                events_sample.append(event)

            if progress_callback is not None and total_json > 0:
                progress_payload = {
                    "total_json": total_json,
                    "processed": processed,
                    "appended": appended,
                    "skipped": skipped,
                    "missing_image": missing_image,
                    "skip_reasons": dict(skip_reasons),
                    "percent": int(round((processed / total_json) * 100)),
                }
                progress_callback(progress_payload)
    finally:
        if index_fh is not None:
            index_fh.flush()
            index_fh.close()

    summary: Dict[str, object] = {
        "appended": appended,
        "skipped": skipped,
        "missing_image": missing_image,
        "total_json": total_json,
        "processed": processed,
        "stopped": stopped,
        "skip_reasons": skip_reasons,
        "events_sample": events_sample,
    }
    return summary


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="annolid label-index",
        description="Index LabelMe PNG/JSON pairs by absolute path (no copying).",
    )
    p.add_argument(
        "--source",
        action="append",
        required=True,
        help="Source folder (repeatable) containing per-frame JSON/PNG pairs.",
    )
    p.add_argument(
        "--dataset-root",
        required=True,
        help="Directory that will store the index file.",
    )
    p.add_argument("--recursive", action="store_true", default=True)
    p.add_argument(
        "--no-recursive",
        dest="recursive",
        action="store_false",
        help="Only scan the top-level of each source directory.",
    )
    p.add_argument(
        "--include-empty",
        action="store_true",
        help="Collect JSON files even when they contain no shapes.",
    )
    p.add_argument(
        "--index-file",
        default=str(Path(DEFAULT_LABEL_INDEX_DIRNAME) / DEFAULT_LABEL_INDEX_NAME),
        help=(
            "Index file path relative to --dataset-root "
            f"(default: {DEFAULT_LABEL_INDEX_DIRNAME}/{DEFAULT_LABEL_INDEX_NAME})."
        ),
    )
    p.add_argument(
        "--allow-duplicates",
        action="store_true",
        help="Append even if the image path already exists in the index.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_argparser().parse_args(list(argv) if argv is not None else None)
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    index_file = resolve_label_index_path(
        Path(args.index_file), dataset_root=dataset_root
    )

    summary = index_labelme_dataset(
        [Path(p) for p in args.source],
        index_file=index_file,
        recursive=bool(args.recursive),
        include_empty=bool(args.include_empty),
        dedupe=not bool(args.allow_duplicates),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
