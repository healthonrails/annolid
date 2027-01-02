"""Reproducible, leakage-free group-aware train/val/test dataset splitting.

Supports YOLO datasets (``data.yaml`` or ``images/``+``labels/``), COCO JSON
datasets (including pose keypoints/skeleton), and LabelMe dual-storage projects
(standalone ``.json`` + ``*_annotations.ndjson``). Guarantees that all frames
from the same video/source group are placed into a single split (zero temporal
leakage) while balancing class counts and split ratios deterministically via
``seed``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import errno
import json
import os
from pathlib import Path
import random
import re
import shutil
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import yaml

from annolid.datasets.labelme_collection import is_non_labelme_json
from annolid.infrastructure import (
    AnnotationStore,
    AnnotationStoreError,
    atomic_write_json,
    atomic_write_text,
    load_labelme_json,
)
from annolid.services.annotation_ops import discover_annotation_stores
from annolid.services.dataset_audit import (
    IMAGE_EXTENSIONS,
    _compile_group_regex,
    _enforce_allowed_read_path,
    _find_coco_json_files,
    _find_yolo_yaml,
    _load_yaml_dict,
    _normalize_read_roots,
    _parse_yolo_names,
    _resolve_coco_image_path,
    _resolve_yolo_split_images,
    _strip_leading_split_dirs,
    _yolo_label_path_for_image,
    check_split_leakage,
    detect_training_dataset_format,
    infer_source_group,
)
from annolid.utils.annotation_store_codec import (
    STORE_SUFFIX,
    _record_to_labelme_payload,
)

__all__ = [
    "GroupSplitResult",
    "SplitBucketSummary",
    "assign_groups_to_splits",
    "format_split_result",
    "split_dataset_by_group",
]

_VALID_LINK_MODES = frozenset({"copy", "hardlink", "symlink"})


@dataclass
class SplitBucketSummary:
    """Per-split summary statistics for a group-aware dataset split."""

    split: str
    image_count: int = 0
    labeled_count: int = 0
    group_count: int = 0
    groups: List[str] = field(default_factory=list)
    label_counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GroupSplitResult:
    """Outcome summary for a leakage-free group-aware dataset split."""

    source_path: str
    output_dir: str
    dataset_format: str
    dry_run: bool
    seed: int
    val_ratio: float
    test_ratio: float
    link_mode: str
    total_images: int = 0
    total_groups: int = 0
    duplicates_removed: int = 0
    verified_zero_leakage: bool = True
    cancelled: bool = False
    group_regex: Optional[str] = None
    manifest_path: Optional[str] = None
    data_yaml_path: Optional[str] = None
    splits: Dict[str, SplitBucketSummary] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_path": self.source_path,
            "output_dir": self.output_dir,
            "dataset_format": self.dataset_format,
            "dry_run": self.dry_run,
            "seed": self.seed,
            "val_ratio": self.val_ratio,
            "test_ratio": self.test_ratio,
            "link_mode": self.link_mode,
            "total_images": self.total_images,
            "total_groups": self.total_groups,
            "duplicates_removed": self.duplicates_removed,
            "verified_zero_leakage": self.verified_zero_leakage,
            "cancelled": self.cancelled,
            "group_regex": self.group_regex,
            "manifest_path": self.manifest_path,
            "data_yaml_path": self.data_yaml_path,
            "splits": {k: v.to_dict() for k, v in self.splits.items()},
        }


@dataclass
class _DatasetSample:
    image_path: Optional[Path]
    annotation_path: Optional[Path]
    filename: str
    source_group: str
    label_counts: Counter[str] = field(default_factory=Counter)
    output_stem: str = ""
    coco_image: Optional[Dict[str, Any]] = None
    coco_annotations: List[Dict[str, Any]] = field(default_factory=list)
    labelme_payload: Optional[Dict[str, Any]] = None
    raw_image_path: Optional[str] = None


def _normalized_rel_dedup_key(
    path: Path,
    *,
    root: Optional[Path],
    group: str,
    fallback_name: str,
) -> Tuple[str, str]:
    """Build a dedup key that collapses identical cross-split samples without merging distinct subdirs."""
    if root is not None:
        try:
            rel = path.resolve().relative_to(root.resolve())
            stripped = _strip_leading_split_dirs(rel.parts)
            if stripped:
                return (group.lower(), "/".join(stripped).lower())
        except (ValueError, OSError):
            pass
    return (group.lower(), fallback_name.lower())


def _assign_collision_free_stems(samples: Sequence[_DatasetSample]) -> None:
    """Ensure distinct source groups with identical basenames never collide on output."""
    stem_counts = Counter(Path(s.filename).stem.lower() for s in samples)
    used: set[str] = set()
    for sample in samples:
        base_stem = Path(sample.filename).stem
        if stem_counts[base_stem.lower()] > 1:
            safe_group = (
                "".join(
                    ch if ch.isalnum() or ch in ("-", "_") else "_"
                    for ch in sample.source_group
                ).strip("_")
                or "group"
            )
            candidate = f"{safe_group}_{base_stem}"
        else:
            candidate = base_stem
        unique = candidate
        idx = 1
        while unique.lower() in used:
            unique = f"{candidate}_{idx}"
            idx += 1
        used.add(unique.lower())
        sample.output_stem = unique


def assign_groups_to_splits(
    group_sizes: Mapping[str, int],
    *,
    group_label_counts: Optional[Mapping[str, Mapping[str, int]]] = None,
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    seed: int = 42,
) -> Dict[str, str]:
    """Deterministically assign whole source groups to ``train`` / ``val`` [/ ``test``].

    Uses class-stratified greedy balancing so every group stays intact inside
    exactly one split (zero leakage) while matching target split proportions
    and class distributions as closely as possible.
    """
    val_r = float(val_ratio)
    test_r = float(test_ratio)
    if not (0.0 < val_r < 1.0):
        raise ValueError(
            f"val_ratio must be strictly between 0 and 1 (got {val_ratio})."
        )
    if not (0.0 <= test_r < 1.0):
        raise ValueError(f"test_ratio must be in [0, 1) (got {test_ratio}).")
    if val_r + test_r >= 1.0:
        raise ValueError(
            f"val_ratio + test_ratio must be < 1.0 (got {val_r} + {test_r})."
        )

    groups = [g for g, sz in sorted(group_sizes.items()) if int(sz) > 0]
    min_required = 3 if test_r > 0.0 else 2
    if len(groups) < min_required:
        raise ValueError(
            f"Cannot create a leakage-free split with {len(groups)} source group(s); "
            f"at least {min_required} distinct video/source groups are required."
        )

    train_r = 1.0 - val_r - test_r
    target_ratios: Dict[str, float] = {"train": train_r, "val": val_r}
    split_order = ["train", "val"]
    if test_r > 0.0:
        target_ratios["test"] = test_r
        split_order.append("test")

    total_items = float(sum(int(group_sizes[g]) for g in groups))
    total_labels: Counter[str] = Counter()
    normalized_labels: Dict[str, Counter[str]] = {}
    for g in groups:
        lc = Counter(
            {
                str(k): int(v)
                for k, v in ((group_label_counts or {}).get(g) or {}).items()
                if int(v) > 0
            }
        )
        normalized_labels[g] = lc
        total_labels.update(lc)

    # Shuffle deterministically for tie-breaking, then order larger / rarer-class
    # groups first so greedy placement produces tight balance.
    rng = random.Random(int(seed))
    shuffled = list(groups)
    rng.shuffle(shuffled)
    tie_rank = {g: idx for idx, g in enumerate(shuffled)}

    def _group_priority(g: str) -> Tuple[float, int, int]:
        lc = normalized_labels[g]
        rarest = min((total_labels[lbl] for lbl in lc), default=10**9)
        return (float(rarest), -int(group_sizes[g]), tie_rank[g])

    ordered_groups = sorted(groups, key=_group_priority)

    assignment: Dict[str, str] = {}
    split_counts: Dict[str, int] = {s: 0 for s in split_order}
    split_group_counts: Dict[str, int] = {s: 0 for s in split_order}
    split_labels: Dict[str, Counter[str]] = {s: Counter() for s in split_order}

    remaining = len(ordered_groups)
    for g in ordered_groups:
        g_size = int(group_sizes[g])
        g_labels = normalized_labels[g]
        empty_splits = [s for s in split_order if split_group_counts[s] == 0]
        # Guarantee every requested split receives at least 1 group.
        if empty_splits and remaining <= len(empty_splits):
            candidates = empty_splits
        else:
            candidates = split_order

        best_split = candidates[0]
        best_cost = float("inf")
        for s in candidates:
            # Evaluate normalized L2 deviation across all splits if g is placed in s.
            cost = 0.0
            for other in split_order:
                proj_size = split_counts[other] + (g_size if other == s else 0)
                target_size = target_ratios[other] * total_items
                diff = (proj_size - target_size) / max(1.0, target_size)
                cost += 2.0 * (diff * diff)
                for lbl, lbl_total in total_labels.items():
                    if lbl_total <= 0:
                        continue
                    proj_lbl = split_labels[other][lbl] + (
                        g_labels[lbl] if other == s else 0
                    )
                    target_lbl = target_ratios[other] * float(lbl_total)
                    ldiff = (proj_lbl - target_lbl) / max(1.0, target_lbl)
                    cost += ldiff * ldiff
            # Small bonus for filling an empty non-train split early when scores tie.
            if split_group_counts[s] == 0 and s != "train":
                cost -= 1e-6
            if cost < best_cost:
                best_cost = cost
                best_split = s

        assignment[g] = best_split
        split_counts[best_split] += g_size
        split_group_counts[best_split] += 1
        split_labels[best_split].update(g_labels)
        remaining -= 1

    return assignment


def _materialize_file(src: Path, dst: Path, *, link_mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link_mode == "copy":
        shutil.copy2(src, dst)
    elif link_mode == "hardlink":
        try:
            os.link(src, dst)
        except OSError as exc:
            if exc.errno == errno.EXDEV:
                raise ValueError(
                    "Hardlink failed across filesystems; use link_mode='copy' or 'symlink' instead."
                ) from exc
            raise
    elif link_mode == "symlink":
        os.symlink(src.resolve(), dst)
    else:
        raise ValueError(f"Unsupported link_mode {link_mode!r}.")


def _read_yolo_label_counts(
    label_path: Path,
    names: Mapping[int, str],
) -> Counter[str]:
    counts: Counter[str] = Counter()
    if not label_path.is_file():
        return counts
    try:
        raw = label_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return counts
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            cls_id = int(stripped.split()[0])
        except ValueError:
            continue
        counts[names.get(cls_id, f"class_{cls_id}")] += 1
    return counts


def _collect_yolo_samples(
    source_path: Path,
    *,
    compiled_regex: Optional[re.Pattern[str]] = None,
    allowed_roots: Optional[Sequence[Path]] = None,
) -> Tuple[List[_DatasetSample], int, Dict[str, Any]]:
    yaml_path = _find_yolo_yaml(source_path, allowed_roots=allowed_roots)
    if yaml_path is not None:
        yaml_path = _enforce_allowed_read_path(
            yaml_path, allowed_roots, context="YOLO data.yaml"
        )
    yaml_dir = yaml_path.parent if yaml_path is not None else source_path
    data: Dict[str, Any] = {}
    if yaml_path is not None:
        loaded = _load_yaml_dict(yaml_path)
        if loaded is not None:
            data = loaded
    names, nc = _parse_yolo_names(data)
    raw_base = data.get("path")
    if raw_base:
        base_cand = Path(str(raw_base)).expanduser()
        dataset_root = (
            base_cand.resolve()
            if base_cand.is_absolute()
            else (yaml_dir / base_cand).resolve()
        )
    else:
        dataset_root = yaml_dir
    dataset_root = _enforce_allowed_read_path(
        dataset_root, allowed_roots, context="YOLO data.yaml 'path'"
    )

    split_entries: List[Tuple[str, Any]] = []
    if data:
        for split in ("train", "val", "test"):
            if data.get(split):
                split_entries.append((split, data[split]))
    else:
        for split in ("train", "val", "test"):
            for cand in (
                dataset_root / "images" / split,
                dataset_root / split / "images",
            ):
                if cand.is_dir():
                    split_entries.append((split, str(cand)))
                    break
        if not split_entries and (dataset_root / "images").is_dir():
            split_entries.append(("all", str(dataset_root / "images")))

    dummy_issues: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[str, str]] = set()
    samples: List[_DatasetSample] = []
    duplicates_removed = 0

    for split_name, entry in split_entries:
        images, split_root = _resolve_yolo_split_images(
            entry,
            dataset_root=dataset_root,
            yaml_dir=yaml_dir,
            issues=dummy_issues,
            split_name=split_name,
            allowed_roots=allowed_roots,
        )
        for img_path in images:
            if not img_path.is_file():
                continue
            group = infer_source_group(
                img_path, split_root=split_root, group_regex=compiled_regex
            )
            dedup_key = _normalized_rel_dedup_key(
                img_path,
                root=split_root or dataset_root,
                group=group,
                fallback_name=img_path.name,
            )
            if dedup_key in seen_keys:
                duplicates_removed += 1
                continue
            seen_keys.add(dedup_key)
            label_path = _yolo_label_path_for_image(img_path)
            label_path = _enforce_allowed_read_path(
                label_path, allowed_roots, context=f"YOLO {split_name} label"
            )
            lcounts = _read_yolo_label_counts(label_path, names)
            samples.append(
                _DatasetSample(
                    image_path=img_path,
                    annotation_path=label_path if label_path.is_file() else None,
                    filename=img_path.name,
                    source_group=group,
                    label_counts=lcounts,
                )
            )

    meta: Dict[str, Any] = {
        "names": names,
        "nc": nc if nc is not None else len(names),
        "dataset_root": dataset_root,
    }
    for extra_key in (
        "task",
        "kpt_shape",
        "flip_idx",
        "kpt_labels",
        "kpt_names",
        "skeleton",
        "kpt_color",
    ):
        if extra_key in data:
            meta[extra_key] = data[extra_key]
    return samples, duplicates_removed, meta


def _resolve_labelme_image_path(
    base_dir: Path,
    payload: Mapping[str, Any],
    *,
    stem_fallback: Optional[str] = None,
    allowed_roots: Optional[Sequence[Path]] = None,
) -> Optional[Path]:
    img_raw = str(payload.get("imagePath") or "").strip()
    img_path: Optional[Path] = None
    if img_raw:
        cand = Path(img_raw)
        if not cand.is_absolute():
            cand = (base_dir / cand).resolve()
        if cand.is_file():
            img_path = cand
        else:
            sib = base_dir / Path(img_raw).name
            if sib.is_file():
                img_path = sib.resolve()
    if img_path is None and stem_fallback:
        for ext in IMAGE_EXTENSIONS:
            sib = base_dir / f"{stem_fallback}{ext}"
            if sib.is_file():
                img_path = sib.resolve()
                break
    if img_path is not None:
        return _enforce_allowed_read_path(
            img_path, allowed_roots, context="LabelMe imagePath"
        )
    return None


def _count_labelme_shapes(payload: Mapping[str, Any]) -> Counter[str]:
    lcounts: Counter[str] = Counter()
    raw_shapes = payload.get("shapes")
    if isinstance(raw_shapes, list):
        for shape in raw_shapes:
            if isinstance(shape, dict):
                lbl = str(shape.get("label") or "").strip()
                if lbl:
                    lcounts[lbl] += 1
    return lcounts


def _collect_labelme_samples(
    source_path: Path,
    *,
    compiled_regex: Optional[re.Pattern[str]] = None,
    allowed_roots: Optional[Sequence[Path]] = None,
) -> Tuple[List[_DatasetSample], int]:
    if not source_path.is_dir():
        raise ValueError(f"LabelMe dataset source must be a directory: {source_path}")
    seen_keys: set[Tuple[str, str]] = set()
    disk_frame_keys: set[Tuple[Path, str, int]] = set()
    samples: List[_DatasetSample] = []
    duplicates_removed = 0

    for json_path in sorted(source_path.rglob("*.json")):
        if (
            json_path.name.endswith(".idx.json")
            or is_non_labelme_json(json_path)
            or json_path.name
            in {
                "split_manifest.json",
                "annolid_snapshot_manifest.json",
                "metadata.json",
                "manifest.json",
                "config.json",
            }
        ):
            continue
        json_path = _enforce_allowed_read_path(
            json_path, allowed_roots, context="LabelMe JSON"
        )
        is_stub = False
        try:
            raw_disk = json.loads(json_path.read_text(encoding="utf-8"))
            if (
                isinstance(raw_disk, dict)
                and "annotation_store" in raw_disk
                and "shapes" not in raw_disk
            ):
                is_stub = True
                payload = load_labelme_json(json_path)
            else:
                payload = raw_disk
        except (AnnotationStoreError, OSError, UnicodeDecodeError, ValueError):
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("shapes"), list):
            continue

        frame_num = AnnotationStore.frame_number_from_path(json_path)
        if frame_num is not None:
            stem_prefix = re.sub(
                r"[_-]?(?:frame[_-]?)?\d+$", "", json_path.stem
            ).lower()
            disk_frame_keys.add(
                (json_path.parent.resolve(), stem_prefix, int(frame_num))
            )

        img_path = _resolve_labelme_image_path(
            json_path.parent,
            payload,
            stem_fallback=json_path.stem,
            allowed_roots=allowed_roots,
        )
        ref_name = img_path.name if img_path is not None else json_path.name
        group_probe = (
            img_path
            if (img_path is not None and img_path.is_relative_to(source_path))
            else json_path
        )
        group = infer_source_group(
            group_probe,
            split_root=source_path,
            group_regex=compiled_regex,
        )
        dedup_key = _normalized_rel_dedup_key(
            group_probe,
            root=source_path,
            group=group,
            fallback_name=ref_name,
        )
        if dedup_key in seen_keys:
            duplicates_removed += 1
            continue
        seen_keys.add(dedup_key)

        raw_img_field = payload.get("imagePath")
        samples.append(
            _DatasetSample(
                image_path=img_path,
                annotation_path=json_path.resolve(),
                filename=ref_name,
                source_group=group,
                label_counts=_count_labelme_shapes(payload),
                labelme_payload=dict(payload) if is_stub else None,
                raw_image_path=str(raw_img_field)
                if isinstance(raw_img_field, str)
                else None,
            )
        )

    # Dual-storage parity: include NDJSON-backed AnnotationStore frames not
    # shadowed by a standalone per-frame .json seed in the same directory.
    for store_path in discover_annotation_stores(source_path, recursive=True):
        store_path = _enforce_allowed_read_path(
            store_path, allowed_roots, context="AnnotationStore NDJSON"
        )
        store_dir = store_path.parent.resolve()
        store_stem = (
            store_path.name[: -len(STORE_SUFFIX)]
            if store_path.name.endswith(STORE_SUFFIX)
            else store_path.stem
        )
        try:
            store = AnnotationStore(store_path)
            frame_records = store.iter_records()
        except (AnnotationStoreError, OSError, ValueError):
            continue
        for frame_num in sorted(frame_records):
            if (store_dir, store_stem.lower(), int(frame_num)) in disk_frame_keys or (
                store_dir,
                "",
                int(frame_num),
            ) in disk_frame_keys:
                continue
            raw_rec = frame_records[frame_num]
            if not isinstance(raw_rec, dict) or not isinstance(
                raw_rec.get("shapes"), list
            ):
                continue
            payload = _record_to_labelme_payload(raw_rec)
            fallback_stem = f"{store_stem}_frame_{int(frame_num):06d}"
            img_raw = str(payload.get("imagePath") or "").strip()
            img_path = _resolve_labelme_image_path(
                store_dir,
                payload,
                stem_fallback=Path(img_raw).stem if img_raw else fallback_stem,
                allowed_roots=allowed_roots,
            )
            ref_name = (
                img_path.name
                if img_path is not None
                else (Path(img_raw).name if img_raw else f"{fallback_stem}.json")
            )
            group_probe = (
                img_path
                if (img_path is not None and img_path.is_relative_to(source_path))
                else (store_dir / ref_name)
            )
            group = infer_source_group(
                group_probe,
                split_root=source_path,
                group_regex=compiled_regex,
            )
            if group == "default" and store_stem:
                group = store_stem
            dedup_key = _normalized_rel_dedup_key(
                group_probe,
                root=source_path,
                group=group,
                fallback_name=ref_name,
            )
            if dedup_key in seen_keys:
                duplicates_removed += 1
                continue
            seen_keys.add(dedup_key)
            samples.append(
                _DatasetSample(
                    image_path=img_path,
                    annotation_path=store_path,
                    filename=ref_name,
                    source_group=group,
                    label_counts=_count_labelme_shapes(payload),
                    labelme_payload=payload,
                    raw_image_path=img_raw or None,
                )
            )
    return samples, duplicates_removed


def _collect_coco_samples(
    source_path: Path,
    *,
    compiled_regex: Optional[re.Pattern[str]] = None,
    allowed_roots: Optional[Sequence[Path]] = None,
) -> Tuple[List[_DatasetSample], int, Dict[str, Any]]:
    coco_files = _find_coco_json_files(source_path, allowed_roots=allowed_roots)
    if not coco_files:
        raise ValueError(f"No valid COCO JSON files found under {source_path}.")

    merged_categories: List[Dict[str, Any]] = []
    cat_key_to_new_id: Dict[Tuple[str, str], int] = {}
    new_cat_names: Dict[int, str] = {}
    info_meta: Dict[str, Any] = {}
    licenses_meta: List[Any] = []

    seen_keys: set[Tuple[str, str]] = set()
    samples: List[_DatasetSample] = []
    duplicates_removed = 0

    for _split_name, json_path in coco_files:
        json_path = _enforce_allowed_read_path(
            json_path, allowed_roots, context="COCO annotations JSON"
        )
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if not info_meta and isinstance(payload.get("info"), dict):
            info_meta = dict(payload["info"])
        if not licenses_meta and isinstance(payload.get("licenses"), list):
            licenses_meta = list(payload["licenses"])

        local_cat_remap: Dict[int, int] = {}
        for cat in payload.get("categories", []):
            if not isinstance(cat, dict) or "id" not in cat:
                continue
            try:
                old_cid = int(cat["id"])
            except (TypeError, ValueError):
                continue
            cname = str(cat.get("name") or f"category_{old_cid}")
            supercat = str(cat.get("supercategory") or "")
            ckey = (cname, supercat)
            if ckey not in cat_key_to_new_id:
                new_cid = len(merged_categories) + 1
                cat_key_to_new_id[ckey] = new_cid
                new_cat_names[new_cid] = cname
                entry = dict(cat)
                entry["id"] = new_cid
                entry["name"] = cname
                merged_categories.append(entry)
            local_cat_remap[old_cid] = cat_key_to_new_id[ckey]

        anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for ann in payload.get("annotations", []):
            if not isinstance(ann, dict):
                continue
            try:
                iid = int(ann.get("image_id"))
                old_cid = int(ann.get("category_id"))
            except (TypeError, ValueError):
                continue
            if old_cid not in local_cat_remap:
                continue
            remapped = dict(ann)
            remapped["category_id"] = local_cat_remap[old_cid]
            anns_by_img[iid].append(remapped)

        for img in payload.get("images", []):
            if not isinstance(img, dict) or "id" not in img:
                continue
            try:
                iid = int(img["id"])
            except (TypeError, ValueError):
                continue
            file_name = str(img.get("file_name") or "").strip().replace("\\", "/")
            base_name = Path(file_name).name if file_name else f"image_{iid}.png"
            group = infer_source_group(
                file_name or base_name, group_regex=compiled_regex
            )
            fn_parts = _strip_leading_split_dirs(Path(file_name.lstrip("/")).parts)
            rel_key = "/".join(fn_parts) if fn_parts else base_name
            dedup_key = (group.lower(), rel_key.lower())
            if dedup_key in seen_keys:
                duplicates_removed += 1
                continue
            seen_keys.add(dedup_key)

            resolved_img = (
                _resolve_coco_image_path(
                    json_path, file_name, allowed_roots=allowed_roots
                )
                if file_name
                else None
            )
            img_anns = anns_by_img.get(iid, [])
            lcounts: Counter[str] = Counter()
            for ann in img_anns:
                cid = int(ann["category_id"])
                lcounts[new_cat_names.get(cid, f"category_{cid}")] += 1

            samples.append(
                _DatasetSample(
                    image_path=resolved_img.resolve() if resolved_img else None,
                    annotation_path=json_path.resolve(),
                    filename=base_name,
                    source_group=group,
                    label_counts=lcounts,
                    coco_image=dict(img),
                    coco_annotations=img_anns,
                )
            )

    coco_meta: Dict[str, Any] = {
        "info": info_meta,
        "licenses": licenses_meta,
        "categories": merged_categories,
    }
    return samples, duplicates_removed, coco_meta


def _write_coco_split_files(
    samples_by_split: Mapping[str, Sequence[_DatasetSample]],
    *,
    dest_root: Path,
    coco_meta: Mapping[str, Any],
    link_mode: str,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> bool:
    """Materialize COCO split directories and atomic ``annotations.json`` files."""
    total = sum(len(bucket) for bucket in samples_by_split.values())
    done = 0
    for split_name, bucket in sorted(samples_by_split.items()):
        split_dir = dest_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        out_images: List[Dict[str, Any]] = []
        out_anns: List[Dict[str, Any]] = []
        next_img_id = 1
        next_ann_id = 1

        for sample in bucket:
            if cancel_check is not None and cancel_check():
                return True
            done += 1
            if progress_cb is not None and (
                done == 1 or done % 25 == 0 or done == total
            ):
                pct = 20 + int((done / max(1, total)) * 70)
                progress_cb(pct, f"Writing COCO {split_name} sample {done}/{total}...")

            suffix = (
                sample.image_path.suffix
                if sample.image_path is not None
                else (Path(sample.filename).suffix or ".png")
            )
            out_img_name = f"{sample.output_stem}{suffix}"
            if sample.image_path is not None:
                _materialize_file(
                    sample.image_path,
                    split_dir / out_img_name,
                    link_mode=link_mode,
                )

            img_entry = dict(sample.coco_image or {})
            img_entry["id"] = next_img_id
            img_entry["file_name"] = out_img_name
            out_images.append(img_entry)

            for ann in sample.coco_annotations:
                ann_entry = dict(ann)
                ann_entry["id"] = next_ann_id
                ann_entry["image_id"] = next_img_id
                out_anns.append(ann_entry)
                next_ann_id += 1
            next_img_id += 1

        payload: Dict[str, Any] = {
            "info": dict(coco_meta.get("info") or {}),
            "licenses": list(coco_meta.get("licenses") or []),
            "images": out_images,
            "annotations": out_anns,
            "categories": list(coco_meta.get("categories") or []),
        }
        atomic_write_json(split_dir / "annotations.json", payload)
    return False


def _validate_disjoint_output_dir(
    src_path: Path,
    dest_root: Path,
    samples: Optional[Sequence[_DatasetSample]] = None,
    *,
    extra_source_roots: Optional[Sequence[Path]] = None,
) -> None:
    """Reject in-place or overlapping output directories that could corrupt source data."""
    if dest_root == src_path:
        raise ValueError(
            "output_dir must be a distinct directory from source to avoid destructive in-place overwrite."
        )
    if src_path.is_dir():
        if dest_root.is_relative_to(src_path) or src_path.is_relative_to(dest_root):
            raise ValueError(
                f"output_dir ({dest_root}) must not overlap or nest inside source directory ({src_path})."
            )
    else:
        if dest_root == src_path.parent or src_path.is_relative_to(dest_root):
            raise ValueError(
                f"output_dir ({dest_root}) must not equal or contain source manifest ({src_path})."
            )
    for extra_root in extra_source_roots or ():
        resolved_extra = extra_root.expanduser().resolve()
        if resolved_extra.is_dir() and (
            dest_root.is_relative_to(resolved_extra)
            or resolved_extra.is_relative_to(dest_root)
        ):
            raise ValueError(
                f"output_dir ({dest_root}) must not overlap or nest inside dataset root ({resolved_extra})."
            )
    if samples:
        for sample in samples:
            for ref in (sample.image_path, sample.annotation_path):
                if ref is not None and ref.resolve().is_relative_to(dest_root):
                    raise ValueError(
                        f"output_dir ({dest_root}) overlaps source dataset file ({ref}); "
                        "choose a completely separate destination directory."
                    )


def _write_labelme_sample(
    sample: _DatasetSample,
    *,
    split_dir: Path,
    link_mode: str,
) -> None:
    out_img_name: Optional[str] = None
    if sample.image_path is not None:
        out_img_name = f"{sample.output_stem}{sample.image_path.suffix}"
        _materialize_file(
            sample.image_path,
            split_dir / out_img_name,
            link_mode=link_mode,
        )
    out_json_path = split_dir / f"{sample.output_stem}.json"
    if sample.labelme_payload is not None:
        out_payload = dict(sample.labelme_payload)
        if out_img_name is not None:
            out_payload["imagePath"] = out_img_name
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out_json_path, out_payload)
        return
    if sample.annotation_path is None:
        return
    if out_img_name is not None and sample.raw_image_path != out_img_name:
        try:
            raw_payload = json.loads(sample.annotation_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            raw_payload = None
        if (
            isinstance(raw_payload, dict)
            and raw_payload.get("imagePath") != out_img_name
        ):
            raw_payload["imagePath"] = out_img_name
            out_json_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(out_json_path, raw_payload)
            return
    _materialize_file(sample.annotation_path, out_json_path, link_mode=link_mode)


def split_dataset_by_group(
    source: str | Path,
    output_dir: str | Path,
    *,
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    seed: int = 42,
    link_mode: str = "copy",
    dry_run: bool = False,
    group_regex: Optional[str] = None,
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> GroupSplitResult:
    """Create a reproducible, leakage-free group-aware train/val[/test] dataset split."""
    mode = str(link_mode or "copy").strip().lower()
    if mode not in _VALID_LINK_MODES:
        raise ValueError(
            f"Unsupported link_mode {link_mode!r}; expected one of {sorted(_VALID_LINK_MODES)}."
        )

    compiled_regex = _compile_group_regex(group_regex)
    allowed_roots = _normalize_read_roots(allowed_read_roots)
    src_path = _enforce_allowed_read_path(
        Path(source), allowed_roots, context="dataset source"
    )
    if not src_path.exists():
        raise FileNotFoundError(f"Dataset source does not exist: {src_path}")
    dest_root = Path(output_dir).expanduser().resolve()
    _validate_disjoint_output_dir(src_path, dest_root)

    if progress_cb is not None:
        progress_cb(10, "Scanning dataset samples and source groups...")

    fmt, _ = detect_training_dataset_format(src_path, allowed_roots=allowed_roots)
    yolo_meta: Dict[str, Any] = {}
    coco_meta: Dict[str, Any] = {}
    if fmt == "yolo":
        samples, duplicates_removed, yolo_meta = _collect_yolo_samples(
            src_path,
            compiled_regex=compiled_regex,
            allowed_roots=allowed_roots,
        )
        dataset_format = "yolo"
    elif fmt == "coco":
        samples, duplicates_removed, coco_meta = _collect_coco_samples(
            src_path,
            compiled_regex=compiled_regex,
            allowed_roots=allowed_roots,
        )
        dataset_format = "coco"
    else:
        samples, duplicates_removed = _collect_labelme_samples(
            src_path,
            compiled_regex=compiled_regex,
            allowed_roots=allowed_roots,
        )
        dataset_format = "labelme"

    if not samples:
        raise ValueError(
            f"No valid {dataset_format.upper()} samples found under {src_path}."
        )

    extra_roots: List[Path] = []
    if isinstance(yolo_meta.get("dataset_root"), Path):
        extra_roots.append(yolo_meta["dataset_root"])
    _validate_disjoint_output_dir(
        src_path, dest_root, samples, extra_source_roots=extra_roots
    )
    _assign_collision_free_stems(samples)

    group_sizes: Counter[str] = Counter()
    group_labels: Dict[str, Counter[str]] = defaultdict(Counter)
    for sample in samples:
        group_sizes[sample.source_group] += 1
        group_labels[sample.source_group].update(sample.label_counts)

    assignment = assign_groups_to_splits(
        group_sizes,
        group_label_counts=group_labels,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    samples_by_split: Dict[str, List[_DatasetSample]] = defaultdict(list)
    leak_check_input: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for sample in samples:
        split_name = assignment[sample.source_group]
        samples_by_split[split_name].append(sample)
        out_name = f"{sample.output_stem}{Path(sample.filename).suffix}"
        leak_check_input[split_name].append((out_name, sample.source_group))

    leak_issues: List[Dict[str, Any]] = []
    leak_report = check_split_leakage(
        leak_check_input, root_path=dest_root, issues=leak_issues
    )
    verified_zero_leakage = (
        not leak_report["duplicate_stems"] and not leak_report["leakage_groups"]
    )

    split_summaries: Dict[str, SplitBucketSummary] = {}
    for split_name in sorted(samples_by_split):
        bucket = samples_by_split[split_name]
        lbl_counter: Counter[str] = Counter()
        groups_here: set[str] = set()
        labeled_here = 0
        for sample in bucket:
            groups_here.add(sample.source_group)
            if sample.label_counts:
                labeled_here += 1
                lbl_counter.update(sample.label_counts)
        split_summaries[split_name] = SplitBucketSummary(
            split=split_name,
            image_count=len(bucket),
            labeled_count=labeled_here,
            group_count=len(groups_here),
            groups=sorted(groups_here),
            label_counts=dict(sorted(lbl_counter.items())),
        )

    manifest_path: Optional[Path] = None
    data_yaml_path: Optional[Path] = None
    cancelled = False

    if not dry_run and cancel_check is not None and cancel_check():
        cancelled = True
    elif not dry_run:
        dest_root.mkdir(parents=True, exist_ok=True)
        # Unlink stale manifests/caches before clearing splits so a cancelled re-split
        # never leaves stale data.yaml or split_manifest.json beside partial outputs.
        for stale_file in (
            dest_root / "data.yaml",
            dest_root / "split_manifest.json",
        ):
            if stale_file.is_file() or stale_file.is_symlink():
                stale_file.unlink()
        if dataset_format == "yolo":
            # Clear stale split subdirectories and Ultralytics .cache files before writing.
            for sub in ("images", "labels"):
                for sp in ("train", "val", "test", "valid"):
                    stale_dir = dest_root / sub / sp
                    if stale_dir.is_symlink():
                        stale_dir.unlink()
                    elif stale_dir.is_dir():
                        shutil.rmtree(stale_dir)
            labels_root = dest_root / "labels"
            if labels_root.is_dir():
                for cache_f in labels_root.glob("*.cache"):
                    if cache_f.is_file() or cache_f.is_symlink():
                        cache_f.unlink()
        else:
            for sp in ("train", "val", "test", "valid"):
                stale_dir = dest_root / sp
                if stale_dir.is_symlink():
                    stale_dir.unlink()
                elif stale_dir.is_dir():
                    shutil.rmtree(stale_dir)
        if dataset_format == "coco":
            cancelled = _write_coco_split_files(
                samples_by_split,
                dest_root=dest_root,
                coco_meta=coco_meta,
                link_mode=mode,
                cancel_check=cancel_check,
                progress_cb=progress_cb,
            )
        else:
            total = len(samples)
            done = 0
            for split_name, bucket in sorted(samples_by_split.items()):
                for sample in bucket:
                    if cancel_check is not None and cancel_check():
                        cancelled = True
                        break
                    done += 1
                    if progress_cb is not None and (
                        done == 1 or done % 25 == 0 or done == total
                    ):
                        pct = 20 + int((done / max(1, total)) * 70)
                        progress_cb(
                            pct, f"Writing {split_name} sample {done}/{total}..."
                        )
                    if dataset_format == "yolo":
                        if sample.image_path is None:
                            continue
                        out_img_name = f"{sample.output_stem}{sample.image_path.suffix}"
                        dst_img = dest_root / "images" / split_name / out_img_name
                        _materialize_file(sample.image_path, dst_img, link_mode=mode)
                        if sample.annotation_path is not None:
                            dst_lbl = (
                                dest_root
                                / "labels"
                                / split_name
                                / f"{sample.output_stem}.txt"
                            )
                            _materialize_file(
                                sample.annotation_path, dst_lbl, link_mode=mode
                            )
                    else:
                        _write_labelme_sample(
                            sample,
                            split_dir=dest_root / split_name,
                            link_mode=mode,
                        )
                if cancelled:
                    break

        if not cancelled:
            if dataset_format == "yolo":
                names_map: Dict[int, str] = dict(yolo_meta.get("names") or {})
                if not names_map:
                    inferred_labels = {
                        str(lbl).strip()
                        for s in samples
                        for lbl in (s.label_counts or {}).keys()
                        if str(lbl).strip()
                    }
                    class_id_pat = re.compile(r"^class_(\d+)$")
                    if inferred_labels and all(
                        class_id_pat.match(lbl) for lbl in inferred_labels
                    ):
                        for lbl in inferred_labels:
                            m_cid = class_id_pat.match(lbl)
                            if m_cid is not None:
                                names_map[int(m_cid.group(1))] = lbl
                    else:
                        names_map = {
                            idx: lbl for idx, lbl in enumerate(sorted(inferred_labels))
                        }
                nc_from_names = (max(names_map) + 1) if names_map else 0
                nc_val = max(int(yolo_meta.get("nc") or 0), nc_from_names)
                if names_map and sorted(names_map) == list(range(len(names_map))):
                    names_out: Any = [names_map[i] for i in range(len(names_map))]
                else:
                    names_out = names_map
                yaml_payload: Dict[str, Any] = {
                    "path": ".",
                    "train": "images/train",
                    "val": "images/val",
                }
                if "test" in split_summaries:
                    yaml_payload["test"] = "images/test"
                yaml_payload["nc"] = nc_val
                yaml_payload["names"] = names_out
                for extra_key in (
                    "task",
                    "kpt_shape",
                    "flip_idx",
                    "kpt_labels",
                    "kpt_names",
                    "skeleton",
                    "kpt_color",
                ):
                    if extra_key in yolo_meta:
                        yaml_payload[extra_key] = yolo_meta[extra_key]
                data_yaml_path = dest_root / "data.yaml"
                atomic_write_text(
                    data_yaml_path,
                    yaml.safe_dump(yaml_payload, sort_keys=False, allow_unicode=True),
                )

            manifest_path = dest_root / "split_manifest.json"
            result_preview = {
                "source_path": str(src_path),
                "output_dir": str(dest_root),
                "dataset_format": dataset_format,
                "seed": int(seed),
                "val_ratio": float(val_ratio),
                "test_ratio": float(test_ratio),
                "link_mode": mode,
                "group_regex": compiled_regex.pattern if compiled_regex else None,
                "total_images": len(samples),
                "total_groups": len(group_sizes),
                "duplicates_removed": duplicates_removed,
                "verified_zero_leakage": verified_zero_leakage,
                "splits": {k: v.to_dict() for k, v in split_summaries.items()},
            }
            atomic_write_json(manifest_path, result_preview)

    if progress_cb is not None and not cancelled:
        progress_cb(
            100,
            f"Group split {'preview' if dry_run else 'complete'} "
            f"({len(samples)} image(s), {len(group_sizes)} group(s)).",
        )

    return GroupSplitResult(
        source_path=str(src_path),
        output_dir=str(dest_root),
        dataset_format=dataset_format,
        dry_run=bool(dry_run),
        seed=int(seed),
        val_ratio=float(val_ratio),
        test_ratio=float(test_ratio),
        link_mode=mode,
        total_images=len(samples),
        total_groups=len(group_sizes),
        duplicates_removed=duplicates_removed,
        verified_zero_leakage=verified_zero_leakage,
        cancelled=bool(cancelled),
        group_regex=compiled_regex.pattern if compiled_regex else None,
        manifest_path=str(manifest_path) if manifest_path is not None else None,
        data_yaml_path=str(data_yaml_path) if data_yaml_path is not None else None,
        splits=split_summaries,
    )


def format_split_result(result: GroupSplitResult) -> str:
    """Format a GroupSplitResult as a concise human-readable report."""
    if result.cancelled:
        tag = "CANCELLED"
    elif result.dry_run:
        tag = "DRY-RUN"
    else:
        tag = "SPLIT"
    leak_txt = (
        "verified zero leakage" if result.verified_zero_leakage else "LEAKAGE WARNING"
    )
    lines = [
        f"[{tag}] {result.dataset_format.upper()} group split ({leak_txt}): "
        f"{result.source_path} -> {result.output_dir}",
        (
            f"Total: {result.total_images} image(s) across {result.total_groups} source group(s), "
            f"duplicates_removed={result.duplicates_removed}, seed={result.seed}, mode={result.link_mode}"
        ),
    ]
    for split_name in ("train", "val", "test"):
        bucket = result.splits.get(split_name)
        if bucket is None:
            continue
        lines.append(
            f"  - {split_name:5s}: images={bucket.image_count}, labeled={bucket.labeled_count}, "
            f"groups={bucket.group_count} ({', '.join(bucket.groups[:6])}"
            f"{', ...' if len(bucket.groups) > 6 else ''})"
        )
    if result.data_yaml_path:
        lines.append(f"YOLO config: {result.data_yaml_path}")
    if result.manifest_path:
        lines.append(f"Split manifest: {result.manifest_path}")
    return "\n".join(lines)
