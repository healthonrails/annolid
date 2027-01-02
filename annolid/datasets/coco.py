from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
from collections import deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

import logging
from annolid.datasets._utils import (
    balanced_group_split_keys,
    make_private_tempdir,
    probe_image_size,
)
from annolid.utils.atomic_io import atomic_write_text, install_file

logger = logging.getLogger(__name__)


_COCO_SPLIT_FILENAMES = {
    # Prefer keypoint annotations when multiple COCO variants are present.
    "train": ("person_keypoints_train.json", "instances_train.json", "train.json"),
    "val": ("person_keypoints_val.json", "instances_val.json", "val.json"),
    "test": ("person_keypoints_test.json", "instances_test.json", "test.json"),
}

_COCO_SPLIT_DIRS = {
    "train": ("train",),
    "val": ("val", "valid", "validation"),
    "test": ("test",),
}

_COCO_SPLIT_LOCAL_FILENAMES = (
    "annotations.json",
    "person_keypoints.json",
    "instances.json",
)


def looks_like_coco_spec(data_cfg: Dict[str, Any]) -> bool:
    fmt = str(data_cfg.get("format") or data_cfg.get("type") or "").strip().lower()
    if fmt in {"coco", "coco_pose", "coco_keypoints"}:
        return True

    for split in ("train", "val", "test"):
        value = data_cfg.get(split)
        entries = value if isinstance(value, (list, tuple)) else [value]
        for entry in entries:
            if isinstance(entry, str) and entry.strip().lower().endswith(".json"):
                return True
    return False


def build_coco_spec_from_annotations_dir(
    annotations_dir: Path,
) -> Optional[Dict[str, Any]]:
    if not annotations_dir.is_dir():
        return None

    split_files: Dict[str, Path] = {}
    for split, candidates in _COCO_SPLIT_FILENAMES.items():
        for name in candidates:
            candidate = annotations_dir / name
            if candidate.exists():
                split_files[split] = candidate
                break

    if "train" not in split_files and "val" not in split_files:
        return None

    root_path = annotations_dir
    image_root = "."
    if (annotations_dir / "images").exists():
        image_root = "images"
    elif (annotations_dir.parent / "images").exists():
        root_path = annotations_dir.parent
        image_root = "images"

    payload: Dict[str, Any] = {
        "format": "coco",
        "path": str(root_path.resolve()),
        "image_root": image_root,
    }
    resolved_root = root_path.resolve()
    for split, ann_path in split_files.items():
        payload[split] = str(ann_path.resolve().relative_to(resolved_root))
    return payload


def build_coco_spec_from_split_dirs(dataset_root: Path) -> Optional[Dict[str, Any]]:
    dataset_root = Path(dataset_root).expanduser().resolve()
    if not dataset_root.is_dir():
        return None

    split_files: Dict[str, Path] = {}
    for split, dir_names in _COCO_SPLIT_DIRS.items():
        for dir_name in dir_names:
            split_dir = dataset_root / dir_name
            if not split_dir.is_dir():
                continue
            for file_name in _COCO_SPLIT_LOCAL_FILENAMES:
                ann_path = split_dir / file_name
                if ann_path.exists():
                    split_files[split] = ann_path
                    break
            if split in split_files:
                break

    if "train" not in split_files and "val" not in split_files:
        return None

    payload: Dict[str, Any] = {
        "format": "coco",
        "path": str(dataset_root),
        "image_root": ".",
    }
    for split, ann_path in split_files.items():
        payload[split] = str(ann_path.relative_to(dataset_root))
    return payload


def _iter_subdirs_up_to_depth(root: Path, *, max_depth: int) -> Iterable[Path]:
    """Yield subdirectories of *root* in breadth-first sorted order up to *max_depth*."""
    limit = max(1, int(max_depth))
    queue: deque[Tuple[Path, int]] = deque([(root, 0)])
    while queue:
        current, depth = queue.popleft()
        if depth >= limit:
            continue
        try:
            children = sorted(
                (
                    entry
                    for entry in os.scandir(current)
                    if entry.is_dir(follow_symlinks=False)
                ),
                key=lambda e: e.name.lower(),
            )
        except OSError:
            continue
        for entry in children:
            child_path = Path(entry.path)
            yield child_path
            if depth + 1 < limit:
                queue.append((child_path, depth + 1))


def build_coco_spec_from_dataset_path(path: Path) -> Optional[Dict[str, Any]]:
    candidate = Path(path).expanduser().resolve()
    if not candidate.is_dir():
        return None

    payload = build_coco_spec_from_annotations_dir(candidate)
    if payload is not None:
        return payload

    common = candidate / "annotations"
    if common.is_dir():
        payload = build_coco_spec_from_annotations_dir(common)
        if payload is not None:
            return payload

    payload = build_coco_spec_from_split_dirs(candidate)
    if payload is not None:
        return payload

    for subdir in _iter_subdirs_up_to_depth(candidate, max_depth=2):
        payload = build_coco_spec_from_annotations_dir(subdir)
        if payload is not None:
            return payload
        payload = build_coco_spec_from_split_dirs(subdir)
        if payload is not None:
            return payload
    return None


def discover_coco_annotations_dir(
    input_dir: Path,
    *,
    max_depth: int = 2,
) -> Optional[Path]:
    """Find a COCO annotations directory from a user-selected dataset path."""
    candidate = Path(input_dir).expanduser().resolve()
    if not candidate.is_dir():
        return None

    if build_coco_spec_from_annotations_dir(candidate) is not None:
        return candidate

    common = candidate / "annotations"
    if common.is_dir() and build_coco_spec_from_annotations_dir(common) is not None:
        return common

    if build_coco_spec_from_split_dirs(candidate) is not None:
        return candidate

    for subdir in _iter_subdirs_up_to_depth(
        candidate, max_depth=max(1, int(max_depth))
    ):
        if build_coco_spec_from_annotations_dir(subdir) is not None:
            return subdir
        if build_coco_spec_from_split_dirs(subdir) is not None:
            return subdir
    return None


def _annotation_has_segmentation(ann: Dict[str, Any]) -> bool:
    seg = ann.get("segmentation")
    if isinstance(seg, list):
        for poly in seg:
            if isinstance(poly, list) and len(poly) >= 6:
                return True
        return False
    if isinstance(seg, dict):
        counts = seg.get("counts")
        size = seg.get("size")
        return bool(
            counts is not None and isinstance(size, (list, tuple)) and len(size) == 2
        )
    return False


def _coco_payload_has_segmentation(ann_payload: Dict[str, Any]) -> bool:
    annotations = ann_payload.get("annotations")
    for ann in annotations if isinstance(annotations, list) else []:
        if isinstance(ann, dict) and _annotation_has_segmentation(ann):
            return True
    return False


def _coco_has_segmentation(
    *,
    config_path: Path,
    payload: Dict[str, Any],
    loaded_anns: Optional[Dict[Path, Dict[str, Any]]] = None,
) -> bool:
    ann_paths = resolve_coco_annotation_paths(config_path=config_path, payload=payload)
    for ann_path in ann_paths.values():
        if ann_path is None or not ann_path.exists():
            continue
        ann_payload = (
            loaded_anns[ann_path]
            if loaded_anns is not None and ann_path in loaded_anns
            else _load_json_dict(ann_path)
        )
        if _coco_payload_has_segmentation(ann_payload):
            return True
    return False


def infer_coco_task_from_payloads(
    *,
    payload: Dict[str, Any],
    ann_payloads: Iterable[Dict[str, Any]],
) -> str:
    """Infer COCO task ('pose', 'seg', or 'detect') from already-loaded JSON dicts."""
    if (
        payload.get("kpt_shape")
        or payload.get("keypoint_names")
        or payload.get("flip_idx")
    ):
        return "pose"

    has_seg = False
    for ann_payload in ann_payloads:
        if not isinstance(ann_payload, dict):
            continue
        categories = ann_payload.get("categories")
        for category in categories if isinstance(categories, list) else []:
            kpts = category.get("keypoints") if isinstance(category, dict) else None
            if isinstance(kpts, list) and len(kpts) > 0:
                return "pose"
        annotations = ann_payload.get("annotations")
        for ann in annotations if isinstance(annotations, list) else []:
            if not isinstance(ann, dict):
                continue
            keypoints = ann.get("keypoints")
            if isinstance(keypoints, list) and len(keypoints) >= 3:
                return "pose"
            if not has_seg and _annotation_has_segmentation(ann):
                has_seg = True
    return "seg" if has_seg else "detect"


def infer_coco_task(
    *,
    config_path: Path,
    payload: Dict[str, Any],
    loaded_anns: Optional[Dict[Path, Dict[str, Any]]] = None,
) -> str:
    if (
        payload.get("kpt_shape")
        or payload.get("keypoint_names")
        or payload.get("flip_idx")
    ):
        return "pose"

    ann_paths = resolve_coco_annotation_paths(config_path=config_path, payload=payload)
    ann_payloads: List[Dict[str, Any]] = []
    for ann_path in ann_paths.values():
        if ann_path is None or not ann_path.exists():
            continue
        if loaded_anns is not None and ann_path in loaded_anns:
            ann_payloads.append(loaded_anns[ann_path])
        else:
            parsed = _load_json_dict(ann_path)
            if loaded_anns is not None:
                loaded_anns[ann_path] = parsed
            ann_payloads.append(parsed)
    return infer_coco_task_from_payloads(payload=payload, ann_payloads=ann_payloads)


def _normalize_coco_expected_task(expected_task: Optional[str]) -> Optional[str]:
    if expected_task is None:
        return None
    token = str(expected_task).strip().lower()
    if not token:
        return None
    if token in {"seg", "segment", "segmentation"}:
        return "seg"
    if token in {"detect", "detection", "bbox"}:
        return "detect"
    return token


def materialize_coco_spec_as_yolo(
    *,
    config_path: Path,
    output_dir: Optional[Path] = None,
    link_mode: str = "hardlink",
    expected_task: Optional[str] = None,
) -> Path:
    payload = read_yaml_dict(config_path)
    loaded_anns: Dict[Path, Dict[str, Any]] = {}
    inferred_task = infer_coco_task(
        config_path=config_path, payload=payload, loaded_anns=loaded_anns
    )
    norm_expected = _normalize_coco_expected_task(expected_task)

    if norm_expected is None:
        target_task = inferred_task
    elif norm_expected == "pose":
        if inferred_task != "pose":
            raise ValueError(
                f"Expected a COCO pose dataset, but inferred {inferred_task} from {config_path}"
            )
        target_task = "pose"
    elif norm_expected == "seg":
        if inferred_task != "seg" and not _coco_has_segmentation(
            config_path=config_path, payload=payload, loaded_anns=loaded_anns
        ):
            raise ValueError(
                f"Expected a COCO seg dataset, but inferred {inferred_task} from {config_path}"
            )
        target_task = "seg"
    elif norm_expected == "detect":
        # COCO segmentation and pose datasets also carry bounding boxes and can train detectors.
        target_task = "detect"
    else:
        if inferred_task != norm_expected:
            raise ValueError(
                f"Expected a COCO {expected_task} dataset, but inferred {inferred_task} from {config_path}"
            )
        target_task = norm_expected

    created_temp_dir = output_dir is None
    target_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else make_private_tempdir(prefix=f"{config_path.stem}_coco_yolo_")
    )
    source_root = resolve_coco_root_path(
        config_path=config_path, payload=payload
    ).resolve()
    if target_dir == source_root or target_dir in source_root.parents:
        raise ValueError(
            f"Refusing to materialize YOLO dataset into COCO source root or ancestor: {target_dir}"
        )

    try:
        if target_task == "pose":
            from annolid.segmentation.dino_kpseg.dataset_specs import (
                load_coco_pose_spec,
                materialize_coco_pose_as_yolo,
            )

            spec = load_coco_pose_spec(config_path)
            return materialize_coco_pose_as_yolo(
                spec=spec,
                output_dir=target_dir,
                link_mode=link_mode,
            )
        if target_task == "seg":
            return _materialize_coco_boxes_or_segments_as_yolo(
                config_path=config_path,
                output_dir=target_dir,
                link_mode=link_mode,
                segmentation=True,
                loaded_anns=loaded_anns,
            )
        return _materialize_coco_boxes_or_segments_as_yolo(
            config_path=config_path,
            output_dir=target_dir,
            link_mode=link_mode,
            segmentation=False,
            loaded_anns=loaded_anns,
        )
    except Exception:
        if created_temp_dir and target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        raise


def materialize_coco_detection_as_yolo(
    *,
    config_path: Path,
    output_dir: Path,
    link_mode: str = "hardlink",
) -> Path:
    return _materialize_coco_boxes_or_segments_as_yolo(
        config_path=config_path,
        output_dir=output_dir,
        link_mode=link_mode,
        segmentation=False,
    )


def materialize_coco_segmentation_as_yolo(
    *,
    config_path: Path,
    output_dir: Path,
    link_mode: str = "hardlink",
) -> Path:
    return _materialize_coco_boxes_or_segments_as_yolo(
        config_path=config_path,
        output_dir=output_dir,
        link_mode=link_mode,
        segmentation=True,
    )


def _materialize_coco_boxes_or_segments_as_yolo(
    *,
    config_path: Path,
    output_dir: Path,
    link_mode: str = "hardlink",
    segmentation: bool = False,
    loaded_anns: Optional[Dict[Path, Dict[str, Any]]] = None,
) -> Path:
    payload = read_yaml_dict(config_path)
    root_path = resolve_coco_root_path(config_path=config_path, payload=payload)
    image_root = payload.get("image_root") or payload.get("images") or "."
    image_root_path = resolve_dataset_path(
        value=str(image_root),
        config_path=config_path,
        root_path=root_path,
    )
    ann_paths = resolve_coco_annotation_paths(config_path=config_path, payload=payload)

    output_dir = Path(output_dir).expanduser().resolve()
    protected_roots: List[Path] = [
        root_path.resolve(),
        image_root_path.resolve(),
        config_path.expanduser().resolve().parent,
    ]
    for ann_p in ann_paths.values():
        if ann_p is not None:
            protected_roots.append(ann_p.expanduser().resolve().parent)
    for prot in protected_roots:
        if output_dir == prot or output_dir in prot.parents:
            raise ValueError(
                f"Refusing to materialize YOLO dataset into COCO source root or ancestor: {output_dir}"
            )

    ann_cache: Dict[Path, Dict[str, Any]] = (
        loaded_anns if loaded_anns is not None else {}
    )

    def _get_ann_payload(path: Path) -> Dict[str, Any]:
        cached = ann_cache.get(path)
        if cached is None:
            cached = _load_json_dict(path)
            ann_cache[path] = cached
        return cached

    # Validate and parse all existing split JSONs before clearing output_dir so
    # corrupt inputs never destroy an existing materialized dataset.
    for existing_ann in iter_existing_paths(ann_paths.values()):
        _get_ann_payload(existing_ann)

    if output_dir.exists():
        shutil.rmtree(output_dir)

    first_existing_ann = next(iter_existing_paths(ann_paths.values()), None)
    names, category_id_to_index = _load_categories(
        first_existing_ann,
        default_name="object",
        payload=_get_ann_payload(first_existing_ann)
        if first_existing_ann is not None
        else None,
    )

    raw_val_split = payload.get("val_split")
    val_split = _safe_float(raw_val_split)
    if val_split is None:
        val_split = 0.1 if ann_paths.get("val") is None else 0.0
    val_split = float(max(0.0, min(0.9, val_split)))
    val_seed = _safe_int(payload.get("val_seed"))
    if val_seed is None:
        val_seed = 0
    auto_val_split = _safe_bool(payload.get("auto_val_split"), default=True)

    counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    auto_val_split_used = False

    if (
        ann_paths.get("train") is not None
        and ann_paths.get("val") is None
        and auto_val_split
        and val_split > 0.0
    ):
        train_ann_path = ann_paths["train"]
        assert train_ann_path is not None
        train_ann_payload = _get_ann_payload(train_ann_path)
        train_ids, val_ids = _split_image_ids_for_val(
            train_ann_path,
            val_split=val_split,
            seed=int(val_seed),
            payload=train_ann_payload,
        )
        counts["train"] = _convert_coco_split(
            split_name="train",
            ann_path=train_ann_path,
            image_root=image_root_path,
            root_path=root_path,
            output_dir=output_dir,
            category_id_to_index=category_id_to_index,
            include_image_ids=train_ids,
            link_mode=link_mode,
            segmentation=segmentation,
            payload=train_ann_payload,
        )
        counts["val"] = _convert_coco_split(
            split_name="val",
            ann_path=train_ann_path,
            image_root=image_root_path,
            root_path=root_path,
            output_dir=output_dir,
            category_id_to_index=category_id_to_index,
            include_image_ids=val_ids,
            link_mode=link_mode,
            segmentation=segmentation,
            payload=train_ann_payload,
        )
        auto_val_split_used = counts["val"] > 0
    else:
        for split in ("train", "val", "test"):
            ann_path = ann_paths.get(split)
            if ann_path is None:
                continue
            counts[split] = _convert_coco_split(
                split_name=split,
                ann_path=ann_path,
                image_root=image_root_path,
                root_path=root_path,
                output_dir=output_dir,
                category_id_to_index=category_id_to_index,
                include_image_ids=None,
                link_mode=link_mode,
                segmentation=segmentation,
                payload=_get_ann_payload(ann_path),
            )

    val_entry = "images/val"
    if counts["val"] == 0 and ann_paths.get("val") is None and counts["train"] > 0:
        # Single-image COCO train sets have no split-off val images; point val to train
        # so Ultralytics validation does not crash on an empty/missing val directory.
        val_entry = "images/train"
    elif not (output_dir / "images" / "val").exists():
        (output_dir / "images" / "val").mkdir(parents=True, exist_ok=True)

    yolo_payload: Dict[str, Any] = {
        "path": str(output_dir),
        "train": "images/train",
        "val": val_entry,
        "nc": int(max(1, len(names))),
        "names": list(names),
        "images_train_count": int(counts["train"]),
        "images_val_count": int(counts["val"]),
    }
    if counts["test"] or ann_paths.get("test") is not None:
        yolo_payload["test"] = "images/test"
        yolo_payload["images_test_count"] = int(counts["test"])
    if auto_val_split_used:
        yolo_payload["auto_val_split"] = True
        yolo_payload["val_split"] = float(val_split)
        yolo_payload["val_seed"] = int(val_seed)
        yolo_payload["source_val_missing"] = True

    yolo_yaml = output_dir / "data.yaml"
    atomic_write_text(
        yolo_yaml,
        yaml.safe_dump(yolo_payload, sort_keys=False),
        encoding="utf-8",
    )
    return yolo_yaml


def resolve_coco_annotation_paths(
    *,
    config_path: Path,
    payload: Dict[str, Any],
) -> Dict[str, Optional[Path]]:
    root_path = resolve_coco_root_path(config_path=config_path, payload=payload)
    return {
        split: resolve_dataset_path(
            value=str(payload[split]),
            config_path=config_path,
            root_path=root_path,
        )
        if payload.get(split)
        else None
        for split in ("train", "val", "test")
    }


def resolve_coco_root_path(*, config_path: Path, payload: Dict[str, Any]) -> Path:
    raw_root = payload.get("path")
    if not raw_root:
        return config_path.parent.resolve()
    root = Path(str(raw_root)).expanduser()
    if root.is_absolute():
        return root.resolve()
    return (config_path.parent / root).resolve()


def resolve_dataset_path(*, config_path: Path, root_path: Path, value: str) -> Path:
    candidate = Path(str(value)).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (root_path / candidate).resolve()


def read_yaml_dict(path: Path) -> Dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid YAML: {path}")
    return dict(payload)


def load_coco_json(path: str | Path) -> Dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid COCO JSON: {path}")
    return payload


def extract_coco_categories(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    categories = payload.get("categories", [])
    categories = categories if isinstance(categories, list) else []
    parsed: List[Dict[str, Any]] = []
    for category in categories:
        if isinstance(category, dict):
            parsed.append(category)

    def _cat_sort_key(category: Dict[str, Any]) -> Tuple[int, int]:
        cid = _safe_int(category.get("id"))
        if cid is None:
            return (1, 0)
        return (0, cid)

    return sorted(parsed, key=_cat_sort_key)


def extract_coco_class_names(payload: Dict[str, Any]) -> List[str]:
    return [
        str(category.get("name") or "") for category in extract_coco_categories(payload)
    ]


def extract_coco_keypoint_meta(payload: Dict[str, Any]) -> Dict[str, Any]:
    categories = extract_coco_categories(payload)
    if not categories:
        return {"num_keypoints": 0, "keypoint_names": [], "skeleton": []}
    chosen = next(
        (
            cat
            for cat in categories
            if isinstance(cat.get("keypoints"), list) and len(cat["keypoints"]) > 0
        ),
        categories[0],
    )
    keypoint_names = chosen.get("keypoints", [])
    skeleton = chosen.get("skeleton", [])
    keypoint_names = keypoint_names if isinstance(keypoint_names, list) else []
    skeleton = skeleton if isinstance(skeleton, list) else []
    return {
        "num_keypoints": len(keypoint_names),
        "keypoint_names": [str(name) for name in keypoint_names],
        "skeleton": skeleton,
    }


def load_coco_categories(path: str | Path) -> List[Dict[str, Any]]:
    return extract_coco_categories(load_coco_json(path))


def load_coco_class_names(path: str | Path) -> List[str]:
    return extract_coco_class_names(load_coco_json(path))


def load_coco_keypoint_meta(path: str | Path) -> Dict[str, Any]:
    return extract_coco_keypoint_meta(load_coco_json(path))


def load_coco_category_id_map(path: str | Path) -> Dict[int, int]:
    return {
        int(category["id"]): idx
        for idx, category in enumerate(load_coco_categories(path))
        if "id" in category
    }


def iter_existing_paths(paths: Iterable[Optional[Path]]) -> Iterable[Path]:
    for path in paths:
        if path is not None and path.exists():
            yield path


def _polygon_signed_area2(pts: Sequence[Tuple[float, float]]) -> float:
    area2 = 0.0
    n = len(pts)
    for idx in range(n):
        x1, y1 = pts[idx]
        x2, y2 = pts[(idx + 1) % n]
        area2 += x1 * y2 - x2 * y1
    return area2


def _merge_multi_segment(
    segments: List[List[Tuple[float, float]]],
) -> List[Tuple[float, float]]:
    """Merge multi-part polygon contours into a single closed YOLO-seg contour."""
    if not segments:
        return []
    merged = list(segments[0])
    if len(segments) == 1:
        return merged

    # Harmonize winding direction so opposite-winding parts do not cancel in shoelace area.
    if _polygon_signed_area2(merged) < 0.0:
        merged.reverse()

    try:
        import numpy as np
    except ImportError:
        np = None  # type: ignore[assignment]

    for raw_seg in segments[1:]:
        if len(raw_seg) < 3:
            continue
        seg = list(raw_seg)
        if _polygon_signed_area2(seg) < 0.0:
            seg.reverse()
        best_i = 0
        best_j = 0
        if np is not None and len(merged) * len(seg) <= 2_000_000:
            a = np.asarray(merged, dtype=np.float64)
            b = np.asarray(seg, dtype=np.float64)
            diff = a[:, None, :] - b[None, :, :]
            dist_sq = np.einsum("ijk,ijk->ij", diff, diff)
            flat_idx = int(np.argmin(dist_sq))
            best_i, best_j = divmod(flat_idx, len(seg))
        elif np is not None:
            # Chunked vectorized search keeps memory bounded on very dense masks.
            a = np.asarray(merged, dtype=np.float64)
            b = np.asarray(seg, dtype=np.float64)
            best_dist = float("inf")
            chunk = 256
            for start in range(0, len(merged), chunk):
                sub = a[start : start + chunk]
                diff = sub[:, None, :] - b[None, :, :]
                dist_sq = np.einsum("ijk,ijk->ij", diff, diff)
                local_flat = int(np.argmin(dist_sq))
                li, lj = divmod(local_flat, len(seg))
                dval = float(dist_sq[li, lj])
                if dval < best_dist:
                    best_dist = dval
                    best_i = start + li
                    best_j = lj
        else:
            best_dist = float("inf")
            for i, (mx, my) in enumerate(merged):
                for j, (sx, sy) in enumerate(seg):
                    dx = mx - sx
                    dy = my - sy
                    dist_sq_val = dx * dx + dy * dy
                    if dist_sq_val < best_dist:
                        best_dist = dist_sq_val
                        best_i = i
                        best_j = j
        rotated = seg[best_j:] + seg[:best_j] + [seg[best_j]]
        merged = (
            merged[: best_i + 1] + rotated + [merged[best_i]] + merged[best_i + 1 :]
        )
    return merged


def _decode_coco_rle_to_polygons(
    rle: Dict[str, Any],
) -> List[List[Tuple[float, float]]]:
    """Decode uncompressed or compressed COCO RLE dict into polygon contours."""
    import cv2
    import numpy as np

    counts = rle.get("counts")
    size = rle.get("size")
    if counts is None or not isinstance(size, (list, tuple)) or len(size) != 2:
        return []
    try:
        height, width = int(size[0]), int(size[1])
    except Exception:
        return []
    if height <= 0 or width <= 0:
        return []

    mask: Optional[Any] = None
    if isinstance(counts, list):
        flat = np.zeros(height * width, dtype=np.uint8)
        pos = 0
        val = 0
        for run in counts:
            try:
                length = max(0, int(run))
            except Exception:
                return []
            end = min(flat.size, pos + length)
            if val == 1 and end > pos:
                flat[pos:end] = 1
            pos = end
            val = 1 - val
            if pos >= flat.size:
                break
        mask = flat.reshape((height, width), order="F")
    elif isinstance(counts, (str, bytes)):
        try:
            from pycocotools import mask as coco_mask_util  # type: ignore

            rle_payload = {
                "size": [height, width],
                "counts": counts.encode("utf-8") if isinstance(counts, str) else counts,
            }
            decoded = coco_mask_util.decode(rle_payload)
            mask = np.asarray(decoded, dtype=np.uint8)
        except Exception:
            logger.warning(
                "Could not decode compressed COCO RLE mask (pycocotools may be missing); "
                "mask polygon skipped."
            )
            return []
    else:
        return []

    if mask is None or mask.size == 0:
        return []
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    mask = np.ascontiguousarray((mask > 0).astype(np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: List[List[Tuple[float, float]]] = []
    for contour in contours:
        pts = contour.reshape(-1, 2)
        if pts.shape[0] < 3:
            continue
        polygons.append([(float(x), float(y)) for x, y in pts])
    return polygons


def _extract_coco_segmentation_polygon(
    ann: Dict[str, Any],
) -> List[Tuple[float, float]]:
    """Extract a single merged polygon (pixel coordinates) from a COCO annotation."""
    seg = ann.get("segmentation")
    segments: List[List[Tuple[float, float]]] = []
    if isinstance(seg, list):
        for poly in seg:
            if not isinstance(poly, list) or len(poly) < 6:
                continue
            pts: List[Tuple[float, float]] = []
            try:
                for idx in range(0, len(poly) - 1, 2):
                    px, py = float(poly[idx]), float(poly[idx + 1])
                    if not (math.isfinite(px) and math.isfinite(py)):
                        pts = []
                        break
                    pts.append((px, py))
            except Exception:
                continue
            if len(pts) >= 3:
                segments.append(pts)
    elif isinstance(seg, dict):
        segments = _decode_coco_rle_to_polygons(seg)

    if segments:
        return _merge_multi_segment(segments)

    # Never synthesize a 4-corner rectangle mask from a crowd bbox when RLE could not decode.
    if ann.get("iscrowd"):
        return []

    # Fallback: convert bbox to a 4-corner polygon so mixed annotations stay valid YOLO-seg.
    bbox = ann.get("bbox")
    if isinstance(bbox, list) and len(bbox) >= 4:
        try:
            x, y, bw, bh = [float(v) for v in bbox[:4]]
        except Exception:
            return []
        if all(math.isfinite(v) for v in (x, y, bw, bh)) and bw > 0.0 and bh > 0.0:
            return [(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)]
    return []


def _convert_coco_split(
    *,
    split_name: str,
    ann_path: Path,
    image_root: Path,
    root_path: Path,
    output_dir: Path,
    category_id_to_index: Dict[int, int],
    include_image_ids: Optional[set[int]],
    link_mode: str,
    segmentation: bool = False,
    payload: Optional[Dict[str, Any]] = None,
) -> int:
    payload = payload if isinstance(payload, dict) else _load_json_dict(ann_path)
    images = payload.get("images")
    annotations = payload.get("annotations")
    images_list = images if isinstance(images, list) else []
    ann_list = annotations if isinstance(annotations, list) else []

    images_by_id: Dict[int, Dict[str, Any]] = {}
    for image_rec in images_list:
        if not isinstance(image_rec, dict):
            continue
        image_id = _safe_int(image_rec.get("id"))
        if image_id is None:
            continue
        images_by_id[image_id] = image_rec

    ann_by_image: Dict[int, List[Dict[str, Any]]] = {}
    for ann in ann_list:
        if not isinstance(ann, dict):
            continue
        image_id = _safe_int(ann.get("image_id"))
        if image_id is None:
            continue
        ann_by_image.setdefault(image_id, []).append(ann)

    (output_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    written = 0
    for image_id in sorted(images_by_id.keys()):
        if include_image_ids is not None and int(image_id) not in include_image_ids:
            continue
        image_rec = images_by_id[image_id]
        file_name = str(image_rec.get("file_name") or "").strip()
        if not file_name:
            continue
        src_image = _resolve_coco_image_path(
            file_name=file_name,
            root_path=root_path,
            image_root=image_root,
            ann_path=ann_path,
        )
        if src_image is None:
            continue

        width = _safe_int(image_rec.get("width")) or 0
        height = _safe_int(image_rec.get("height")) or 0
        if width <= 0 or height <= 0:
            try:
                width, height = probe_image_size(src_image)
            except Exception:
                continue
        if width <= 0 or height <= 0:
            continue

        normalized_file_name = file_name.replace("\\", "/")
        stem = f"{Path(normalized_file_name).stem}__{int(image_id)}"
        dst_image = (
            output_dir / "images" / split_name / f"{stem}{src_image.suffix or '.jpg'}"
        )
        _install_file(src_image, dst_image, mode=link_mode)
        dst_label = output_dir / "labels" / split_name / f"{stem}.txt"

        lines: List[str] = []
        for ann in ann_by_image.get(image_id, []):
            if ann.get("iscrowd") and not segmentation:
                continue
            category_id = _safe_int(ann.get("category_id"))
            if category_id is None:
                continue
            if category_id not in category_id_to_index:
                logger.debug(
                    "Skipping COCO annotation with unmapped category_id=%s in %s",
                    category_id,
                    ann_path,
                )
                continue
            cls_idx = int(category_id_to_index[category_id])

            if segmentation:
                poly_pts = _extract_coco_segmentation_polygon(ann)
                if len(poly_pts) < 3:
                    continue
                norm_pts: List[Tuple[float, float]] = []
                for px, py in poly_pts:
                    if not (math.isfinite(px) and math.isfinite(py)):
                        norm_pts = []
                        break
                    nx = min(1.0, max(0.0, px / float(width)))
                    ny = min(1.0, max(0.0, py / float(height)))
                    norm_pts.append((nx, ny))
                if len(norm_pts) < 3:
                    continue
                uniq_norm = {(round(x, 6), round(y, 6)) for x, y in norm_pts}
                if len(uniq_norm) < 3:
                    continue
                area2 = 0.0
                for idx_v in range(len(norm_pts)):
                    nx1, ny1 = norm_pts[idx_v]
                    nx2, ny2 = norm_pts[(idx_v + 1) % len(norm_pts)]
                    area2 += nx1 * ny2 - nx2 * ny1
                if abs(area2) * 0.5 <= 1e-9:
                    continue
                coords = [f"{nx:.6f} {ny:.6f}" for nx, ny in norm_pts]
                lines.append(f"{cls_idx} " + " ".join(coords))
            else:
                bbox = ann.get("bbox")
                if not isinstance(bbox, list) or len(bbox) < 4:
                    continue
                try:
                    x, y, bw, bh = [float(v) for v in bbox[:4]]
                except Exception:
                    continue
                if (
                    not all(math.isfinite(v) for v in (x, y, bw, bh))
                    or bw <= 0.0
                    or bh <= 0.0
                ):
                    continue
                x1 = min(float(width), max(0.0, x))
                y1 = min(float(height), max(0.0, y))
                x2 = min(float(width), max(0.0, x + bw))
                y2 = min(float(height), max(0.0, y + bh))
                if x2 <= x1 or y2 <= y1:
                    continue
                cx = ((x1 + x2) / 2.0) / float(width)
                cy = ((y1 + y2) / 2.0) / float(height)
                nw = (x2 - x1) / float(width)
                nh = (y2 - y1) / float(height)
                lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        dst_label.write_text(
            ("\n".join(lines) + ("\n" if lines else "")),
            encoding="utf-8",
        )
        written += 1
    return int(written)


def _convert_coco_detection_split(
    *,
    split_name: str,
    ann_path: Path,
    image_root: Path,
    root_path: Path,
    output_dir: Path,
    category_id_to_index: Dict[int, int],
    include_image_ids: Optional[set[int]],
    link_mode: str,
) -> int:
    return _convert_coco_split(
        split_name=split_name,
        ann_path=ann_path,
        image_root=image_root,
        root_path=root_path,
        output_dir=output_dir,
        category_id_to_index=category_id_to_index,
        include_image_ids=include_image_ids,
        link_mode=link_mode,
        segmentation=False,
    )


def _infer_coco_image_group(file_name: str, image_id: int) -> str:
    """Infer a video/session group key from a COCO image ``file_name`` to prevent split leakage."""
    raw = str(file_name or "").strip().replace("\\", "/")
    if not raw:
        return f"img_{image_id}"
    p = Path(raw)
    generic = {
        "images",
        "train",
        "val",
        "valid",
        "validation",
        "test",
        "frames",
        "data",
    }
    for part in p.parts[:-1]:
        cleaned = part.strip()
        if cleaned and cleaned.lower() not in generic:
            return cleaned
    stem = p.stem.strip()
    stripped = re.sub(
        r"(?:^|[_\-.])(?:frame|frm|img|f)[_\-.]?\d+$", "", stem, flags=re.IGNORECASE
    ).strip(" _-.")
    if stripped == stem:
        stripped = re.sub(r"(?:[_\-.]\d{3,}|\d{4,})$", "", stem).strip(" _-.")
    return stripped or stem or f"img_{image_id}"


def _split_image_ids_for_val(
    ann_path: Path,
    *,
    val_split: float,
    seed: int,
    payload: Optional[Dict[str, Any]] = None,
) -> Tuple[set[int], set[int]]:
    payload = payload if isinstance(payload, dict) else _load_json_dict(ann_path)
    images = payload.get("images")
    records = [
        rec
        for rec in (images if isinstance(images, list) else [])
        if isinstance(rec, dict)
    ]
    id_to_file: Dict[int, str] = {}
    for rec in records:
        image_id = _safe_int(rec.get("id"))
        if image_id is not None and image_id not in id_to_file:
            id_to_file[int(image_id)] = str(rec.get("file_name") or "")
    image_ids = sorted(id_to_file.keys())
    if len(image_ids) <= 1 or float(val_split) <= 0.0:
        return set(image_ids), set()

    val_count = int(round(float(len(image_ids)) * float(val_split)))
    val_count = max(1, min(len(image_ids) - 1, val_count))
    rng = random.Random(int(seed))

    # Group by video/session source when multiple groups exist to prevent frame leakage.
    groups: Dict[str, List[int]] = {}
    for image_id in image_ids:
        grp = _infer_coco_image_group(id_to_file[image_id], image_id)
        groups.setdefault(grp, []).append(image_id)
    if len(groups) >= 2:
        _train_grps, val_grps, _test_grps = balanced_group_split_keys(
            {grp: len(ids) for grp, ids in groups.items()},
            val_size=float(val_split),
            test_size=0.0,
            seed=int(seed),
        )
        val_ids: set[int] = set()
        for grp in val_grps:
            val_ids.update(groups[grp])
        if val_ids and len(val_ids) < len(image_ids):
            train_ids = {int(i) for i in image_ids if int(i) not in val_ids}
            return train_ids, val_ids

    val_ids = set(rng.sample(image_ids, val_count))
    train_ids = {
        int(image_id) for image_id in image_ids if int(image_id) not in val_ids
    }
    return train_ids, val_ids


def _validate_coco_file_name(file_name: str) -> Path:
    raw_text = str(file_name or "").strip().replace("\\", "/")
    if not raw_text:
        raise ValueError("COCO image file_name must be non-empty.")
    if raw_text.startswith("/") or (len(raw_text) >= 2 and raw_text[1] == ":"):
        raise ValueError(
            f"Unsafe COCO image file_name (absolute path not allowed): {file_name!r}"
        )
    rel = Path(raw_text)
    if rel.is_absolute() or not rel.parts or any(part == ".." for part in rel.parts):
        raise ValueError(
            f"Unsafe COCO image file_name (path traversal not allowed): {file_name!r}"
        )
    return rel


def _resolve_coco_image_path(
    *,
    file_name: str,
    root_path: Path,
    image_root: Path,
    ann_path: Optional[Path] = None,
) -> Optional[Path]:
    raw = _validate_coco_file_name(file_name)
    candidates: List[Tuple[Path, Path]] = []
    if ann_path is not None:
        ann_parent = ann_path.parent
        candidates.append((ann_parent, ann_parent / raw))
    candidates.append((image_root, image_root / raw))
    candidates.append((root_path, root_path / raw))
    if ann_path is not None:
        ann_parent = ann_path.parent
        candidates.append((ann_parent, ann_parent / raw.name))
    for base, candidate in candidates:
        if not candidate.exists():
            continue
        resolved = candidate.resolve()
        try:
            resolved.relative_to(base.resolve())
        except ValueError as exc:
            raise ValueError(
                f"COCO image file_name escapes dataset root: {file_name!r}"
            ) from exc
        return resolved
    return None


def _load_categories(
    ann_path: Optional[Path],
    *,
    default_name: str,
    payload: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], Dict[int, int]]:
    if payload is None:
        if ann_path is None or not ann_path.exists():
            return [default_name], {1: 0}
        payload = _load_json_dict(ann_path)
    sorted_categories = extract_coco_categories(payload)
    names: List[str] = []
    category_id_to_index: Dict[int, int] = {}
    for category in sorted_categories:
        category_id = _safe_int(category.get("id"))
        if category_id is None or category_id in category_id_to_index:
            continue
        category_id_to_index[category_id] = len(names)
        names.append(str(category.get("name") or f"class_{category_id}"))
    if not names:
        names = [default_name]
        category_id_to_index = {1: 0}
    return names, category_id_to_index


def _load_json_dict(path: Path) -> Dict[str, Any]:
    return load_coco_json(path)


def _install_file(src: Path, dst: Path, *, mode: str) -> None:
    install_file(src, dst, mode=mode, overwrite=True)


def _safe_int(value: Any) -> Optional[int]:
    from annolid.utils.coerce import safe_int as _coerce_safe_int

    return _coerce_safe_int(value, reject_bool=False)


def _safe_float(value: Any) -> Optional[float]:
    from annolid.utils.coerce import safe_float as _coerce_safe_float

    return _coerce_safe_float(value, finite_only=True, reject_bool=True)


def _safe_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    token = str(value).strip().lower()
    if token in {"1", "true", "yes", "on"}:
        return True
    if token in {"0", "false", "no", "off"}:
        return False
    return bool(default)
