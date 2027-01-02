"""Convert LabelMe JSON annotations to COCO datasets."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import datetime as _dt
import hashlib
import io
import logging
import math
import os
from pathlib import Path
import random
import re
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageOps
import yaml

from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    visibility_from_labelme_shape,
)
from annolid.annotation.negative_frames import is_labeled_frame_payload
from annolid.annotation.pose_schema import PoseSchema, find_pose_schema_in_dir
from annolid.annotation.shape_identity import resolve_keypoint_identity
from annolid.datasets._utils import (
    balanced_group_split_keys,
    image_needs_exif_transpose,
)
from annolid.datasets.labelme_collection import (
    is_non_labelme_json,
    resolve_image_path,
)
from annolid.utils.annotation_compat import img_b64_to_arr
from annolid.utils.annotation_store import (
    AnnotationStore,
    _record_to_labelme_payload,
    load_labelme_json,
)
from annolid.utils.atomic_io import (
    atomic_save_pil_image,
    atomic_write_json,
    atomic_write_text,
    install_file,
)
from annolid.utils.body_part_shapes import (
    extract_body_part_label,
    extract_body_part_parent_instance,
    is_body_part_shape_payload,
)
from annolid.utils.zone_shapes import is_zone_shape_payload

logger = logging.getLogger(__name__)

try:
    import pycocotools.mask as coco_mask
except Exception:  # pragma: no cover - optional at import time
    coco_mask = None

try:
    from annolid.utils import annotation_compat as labelme
except Exception:  # pragma: no cover
    labelme = None


_IGNORE_LABELS = {"__ignore__", "_background_"}


def _require_runtime_deps() -> None:
    if coco_mask is None:
        raise RuntimeError(
            "labelme2coco requires pycocotools. Install with: pip install pycocotools"
        )
    if labelme is None:
        raise RuntimeError("labelme2coco requires annolid annotation_compat utilities.")


def _normalize_train_count(total: int, train_valid_split: float) -> int:
    if total <= 0:
        return 0
    value = float(train_valid_split)
    if value <= 0:
        return 0
    if value <= 1:
        return max(0, min(total, int(round(total * value))))
    return max(0, min(total, int(round(value))))


_FRAME_SUFFIX_RE = re.compile(r"(\d+)$")
_IGNORED_RECURSIVE_DIRS = frozenset(
    {"annolid_logs", "logs", "YOLO_dataset", "YOLO_pose_vis"}
)


@dataclass(frozen=True)
class _LabelmeRecord:
    source_path: Path
    image_path: Optional[Path]
    output_stem: str
    payload: Dict[str, object] = field(compare=False, repr=False)


def _should_ignore_recursive_path(path: Path, root: Path) -> bool:
    try:
        rel_parts = set(path.relative_to(root).parts[:-1])
    except Exception:
        rel_parts = set(path.parts[:-1])
    if rel_parts & _IGNORED_RECURSIVE_DIRS:
        return True
    return any(part.startswith("YOLO_") for part in rel_parts)


def _safe_coco_output_stem(source_path: Path, root: Path, used_stems: Set[str]) -> str:
    try:
        rel = source_path.relative_to(root)
    except Exception:
        rel = Path(source_path.name)
    if len(rel.parts) == 1:
        base = source_path.stem
    else:
        raw = rel.with_suffix("").as_posix().strip("/")
        base = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw.replace("/", "__"))
        if len(base) > 180:
            digest = hashlib.sha1(
                raw.encode("utf-8"), usedforsecurity=False
            ).hexdigest()[:10]
            base = f"{base[:165]}_{digest}"
    candidate = base or "frame"
    suffix = 1
    while candidate in used_stems:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used_stems.add(candidate)
    return candidate


def _normalize_group_id(gid: object) -> Optional[str]:
    if gid is None or isinstance(gid, bool):
        return None
    text = str(gid).strip()
    return text or None


def _list_labelme_records(
    input_dir: Path, *, recursive: bool = False, include_empty: bool = False
) -> List[_LabelmeRecord]:
    records: List[_LabelmeRecord] = []
    used_stems: Set[str] = set()
    disk_frames_by_prefix: Dict[Tuple[Path, str], Set[int]] = {}
    disk_image_paths: Set[Path] = set()

    json_iter = (
        sorted(input_dir.rglob("*.json"))
        if recursive
        else sorted(input_dir.glob("*.json"))
    )
    for json_path in json_iter:
        if not json_path.is_file():
            continue
        if recursive and _should_ignore_recursive_path(json_path, input_dir):
            continue
        if is_non_labelme_json(json_path):
            continue
        try:
            payload = load_labelme_json(json_path)
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        image_path = resolve_image_path(json_path, payload=payload)
        has_image = (image_path is not None and image_path.exists()) or bool(
            payload.get("imageData")
        )
        if not has_image:
            continue
        if not include_empty and not is_labeled_frame_payload(
            payload, include_negative=True
        ):
            continue
        resolved_img = image_path.resolve() if image_path is not None else None
        if resolved_img is not None:
            disk_image_paths.add(resolved_img)
        m_frame = _FRAME_SUFFIX_RE.search(json_path.stem)
        if m_frame:
            stem_prefix = json_path.stem[: m_frame.start()].rstrip("_-")
            disk_frames_by_prefix.setdefault(
                (json_path.parent.resolve(), stem_prefix), set()
            ).add(int(m_frame.group(1)))
        stem = _safe_coco_output_stem(json_path, input_dir, used_stems)
        records.append(
            _LabelmeRecord(
                source_path=json_path,
                image_path=image_path,
                output_stem=stem,
                payload=payload,
            )
        )

    # Also include AnnotationStore (*_annotations.ndjson) records not overridden by disk JSON seeds.
    store_iter = (
        sorted(input_dir.rglob("*_annotations.ndjson"))
        if recursive
        else sorted(input_dir.glob("*_annotations.ndjson"))
    )
    suffix_len = len(AnnotationStore.STORE_SUFFIX)
    for store_path in store_iter:
        if not store_path.is_file():
            continue
        if recursive and _should_ignore_recursive_path(store_path, input_dir):
            continue
        store_dir = store_path.parent.resolve()
        prefix = store_path.name[:-suffix_len] or store_dir.name
        disk_frames = disk_frames_by_prefix.get(
            (store_dir, prefix), set()
        ) | disk_frames_by_prefix.get((store_dir, ""), set())
        try:
            store_records = AnnotationStore(store_path).iter_records()
        except Exception as exc:
            logger.warning(
                "Skipping unreadable AnnotationStore %s during COCO export: %s",
                store_path,
                exc,
            )
            continue
        for fno in sorted(store_records.keys()):
            try:
                frame_num = int(fno)
            except (TypeError, ValueError):
                continue
            if frame_num in disk_frames:
                continue
            raw_rec = store_records[fno]
            if not isinstance(raw_rec, dict):
                continue
            rec = _record_to_labelme_payload(raw_rec)
            if not include_empty and not is_labeled_frame_payload(
                rec, include_negative=True
            ):
                continue
            synthetic_json = store_dir / f"{prefix}_{frame_num:09d}.json"
            image_path = resolve_image_path(synthetic_json, payload=rec)
            has_image = (image_path is not None and image_path.exists()) or bool(
                rec.get("imageData")
            )
            if not has_image:
                continue
            resolved_img = image_path.resolve() if image_path is not None else None
            if resolved_img is not None and resolved_img in disk_image_paths:
                continue
            if resolved_img is not None:
                disk_image_paths.add(resolved_img)
            disk_frames_by_prefix.setdefault((store_dir, prefix), set()).add(frame_num)
            stem = _safe_coco_output_stem(synthetic_json, input_dir, used_stems)
            records.append(
                _LabelmeRecord(
                    source_path=synthetic_json,
                    image_path=image_path,
                    output_stem=stem,
                    payload=rec,
                )
            )
    return records


def _list_labelme_pairs(input_dir: Path) -> List[Tuple[Path, Path]]:
    out: List[Tuple[Path, Path]] = []
    for rec in _list_labelme_records(input_dir, recursive=False):
        if rec.image_path is not None and rec.image_path.exists():
            out.append((rec.source_path, rec.image_path))
    return out


def _open_record_image_rgb(record: _LabelmeRecord) -> Image.Image:
    if record.image_path is not None and record.image_path.exists():
        with Image.open(record.image_path) as pil:
            return ImageOps.exif_transpose(pil).convert("RGB")
    image_data = record.payload.get("imageData")
    if isinstance(image_data, str) and image_data.strip():
        try:
            raw_bytes = base64.b64decode(image_data)
            with Image.open(io.BytesIO(raw_bytes)) as pil:
                return ImageOps.exif_transpose(pil).convert("RGB")
        except Exception:
            arr = img_b64_to_arr(image_data)
            return Image.fromarray(arr).convert("RGB")
    raise FileNotFoundError(f"Image not found for annotation: {record.source_path}")


def _write_record_jpeg(record: _LabelmeRecord, dst_img: Path) -> Tuple[int, int]:
    """Write ``record`` image as JPEG to ``dst_img`` and return ``(width, height)``."""
    if record.image_path is not None and record.image_path.exists():
        needs_transpose = image_needs_exif_transpose(record.image_path)
        with Image.open(record.image_path) as pil:
            if not needs_transpose and pil.format == "JPEG" and pil.mode == "RGB":
                w, h = pil.size
                copy_directly = True
            else:
                rgb = ImageOps.exif_transpose(pil).convert("RGB")
                w, h = rgb.size
                copy_directly = False
        if copy_directly:
            install_file(record.image_path, dst_img, mode="copy")
            return int(w), int(h)
        try:
            atomic_save_pil_image(rgb, dst_img, format="JPEG", quality=95)
            return int(w), int(h)
        finally:
            rgb.close()

    pil = _open_record_image_rgb(record)
    try:
        w, h = pil.size
        atomic_save_pil_image(pil, dst_img, format="JPEG", quality=95)
        return int(w), int(h)
    finally:
        pil.close()


_VALID_EXPORT_LEVELS = {"instances", "parts", "both"}


def _normalize_export_level(export_level: Optional[str]) -> str:
    level = str(export_level or "instances").strip().lower()
    if level not in _VALID_EXPORT_LEVELS:
        raise ValueError(
            f"Unsupported export_level={export_level!r}. "
            f"Expected one of {sorted(_VALID_EXPORT_LEVELS)}."
        )
    return level


def _is_pose_keypoint_point_shape(
    shape: Dict[str, object],
    *,
    areal_group_ids: set[object],
) -> bool:
    """Return True when a ``point`` shape represents a pose keypoint rather than a standalone dot mask."""
    shape_type = str(shape.get("shape_type") or "polygon").lower().strip()
    if shape_type != "point":
        return False
    flags = shape.get("flags")
    if isinstance(flags, dict) and "kp_visible" in flags:
        return True
    if "kp_visibility" in shape or "instance_label" in shape:
        return True
    gid = shape.get("group_id")
    return gid is not None and gid in areal_group_ids


def _collect_areal_group_ids(shapes: Sequence[object]) -> set[object]:
    gids: set[object] = set()
    for sh in shapes:
        if not isinstance(sh, dict) or is_zone_shape_payload(sh):
            continue
        st = str(sh.get("shape_type") or "polygon").lower().strip()
        if st != "point" and sh.get("group_id") is not None:
            gids.add(sh.get("group_id"))
    return gids


def _shape_export_category_name(
    shape: Dict[str, object],
    *,
    export_level: str,
    areal_group_ids: Optional[set[object]] = None,
) -> Optional[str]:
    if is_zone_shape_payload(shape):
        return None
    shape_type = str(shape.get("shape_type") or "polygon").lower().strip()
    if export_level == "parts" and shape_type == "point":
        return None
    if areal_group_ids is not None and _is_pose_keypoint_point_shape(
        shape, areal_group_ids=areal_group_ids
    ):
        return None
    is_part = is_body_part_shape_payload(shape)
    if export_level == "instances" and is_part:
        return None
    if export_level == "parts" and not is_part:
        return None
    if is_part:
        part_name = extract_body_part_label(shape) or str(shape.get("label") or "")
        clean = part_name.strip()
    else:
        clean = str(shape.get("label") or "").strip()
    if not clean or clean in _IGNORE_LABELS:
        return None
    return clean


def _read_label_names(
    labels_file: Optional[str],
    pairs: Sequence[Tuple[Path, Path] | _LabelmeRecord],
    *,
    export_level: str = "instances",
) -> List[str]:
    if labels_file:
        path = Path(labels_file)
        if not path.exists():
            raise FileNotFoundError(f"labels_file not found: {path}")
        labels: List[str] = []
        seen_labels: Set[str] = set()
        for raw in path.read_text(encoding="utf-8").splitlines():
            name = str(raw).strip()
            if not name or name in _IGNORE_LABELS or name in seen_labels:
                continue
            seen_labels.add(name)
            labels.append(name)
        return labels

    names: Dict[str, None] = {}
    for item in pairs:
        if isinstance(item, _LabelmeRecord):
            payload: object = item.payload
        else:
            json_path = item[0]
            try:
                payload = load_labelme_json(json_path)
            except Exception:
                continue
        raw_shapes = payload.get("shapes", []) if isinstance(payload, dict) else []
        areal_gids = _collect_areal_group_ids(raw_shapes)
        for shape in raw_shapes:
            if not isinstance(shape, dict):
                continue
            name = _shape_export_category_name(
                shape, export_level=export_level, areal_group_ids=areal_gids
            )
            if not name:
                continue
            names[name] = None
    return sorted(names.keys())


def _shape_to_polygon_points(
    shape: Dict[str, object],
    *,
    image_hw: Tuple[int, int],
    radius_ratio: float,
) -> Optional[List[List[float]]]:
    points = shape.get("points")
    shape_type = str(shape.get("shape_type") or "polygon").lower().strip()
    if not isinstance(points, list) or not points:
        return None

    def _pt(p: object) -> Optional[Tuple[float, float]]:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            return None
        try:
            x, y = float(p[0]), float(p[1])
        except Exception:
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        return x, y

    h, w = image_hw
    fw, fh = float(max(0, int(w))), float(max(0, int(h)))

    def _clamp(x: float, y: float) -> Tuple[float, float]:
        if fw > 0.0 and fh > 0.0:
            return min(max(x, 0.0), fw), min(max(y, 0.0), fh)
        return x, y

    if shape_type in {"polygon", "oriented_rectangle"}:
        poly = [_pt(p) for p in points]
        out = [list(_clamp(pt[0], pt[1])) for pt in poly if pt is not None]
        distinct = {(round(x, 6), round(y, 6)) for x, y in out}
        return out if len(out) >= 3 and len(distinct) >= 3 else None

    if shape_type == "rectangle" and len(points) >= 2:
        p1, p2 = _pt(points[0]), _pt(points[1])
        if p1 is None or p2 is None:
            return None
        x1, y1 = _clamp(*p1)
        x2, y2 = _clamp(*p2)
        xa, xb = sorted([x1, x2])
        ya, yb = sorted([y1, y2])
        if xa >= xb or ya >= yb:
            return None
        return [[xa, ya], [xb, ya], [xb, yb], [xa, yb]]

    if shape_type == "circle" and len(points) >= 2:
        c, e = _pt(points[0]), _pt(points[1])
        if c is None or e is None:
            return None
        cx, cy = c
        ex, ey = e
        r = math.hypot(ex - cx, ey - cy)
        if r <= 0:
            return None
        num = 32
        out = [
            list(
                _clamp(
                    cx + r * math.cos(2 * math.pi * i / num),
                    cy + r * math.sin(2 * math.pi * i / num),
                )
            )
            for i in range(num)
        ]
        distinct = {(round(x, 6), round(y, 6)) for x, y in out}
        return out if len(distinct) >= 3 else None

    if shape_type == "point" and len(points) >= 1:
        p = _pt(points[0])
        if p is None:
            return None
        x, y = p
        r = max(3.0, float(min(h, w)) * float(radius_ratio))
        num = 20
        out = [
            list(
                _clamp(
                    x + r * math.cos(2 * math.pi * i / num),
                    y + r * math.sin(2 * math.pi * i / num),
                )
            )
            for i in range(num)
        ]
        distinct = {(round(px, 6), round(py, 6)) for px, py in out}
        return out if len(distinct) >= 3 else None

    return None


def _warn_skipped_polygon(
    shape: Dict[str, object],
    *,
    json_path: Path,
) -> None:
    shape_type = str(shape.get("shape_type") or "polygon").lower().strip()
    if shape_type not in {"polygon", "oriented_rectangle"}:
        return
    raw_points = shape.get("points")
    point_count = len(raw_points) if isinstance(raw_points, list) else 0
    label_name = str(shape.get("label") or "").strip() or "<unlabeled>"
    logger.warning(
        "Skipping invalid %s shape '%s' in %s (%d point(s)): polygons require at least "
        "3 distinct vertices for COCO export. Use 'point' mode for single-point landmarks "
        "or redraw the polygon.",
        shape_type,
        label_name,
        json_path.name,
        point_count,
    )


def _shape_point(shape: Dict[str, object]) -> Optional[Tuple[float, float]]:
    points = shape.get("points")
    if not isinstance(points, list) or not points:
        return None
    p0 = points[0]
    if not isinstance(p0, (list, tuple)) or len(p0) < 2:
        return None
    try:
        x, y = float(p0[0]), float(p0[1])
    except Exception:
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y


def _poly_flat(poly: Sequence[Sequence[float]]) -> Optional[List[float]]:
    if len(poly) < 3:
        return None
    flat: List[float] = []
    for p in poly:
        if len(p) < 2:
            return None
        flat.extend([float(p[0]), float(p[1])])
    return flat if len(flat) >= 6 else None


def _encode_mask(mask: np.ndarray) -> Dict[str, object]:
    if coco_mask is None:
        raise RuntimeError("pycocotools is required")
    enc = coco_mask.encode(np.asfortranarray(mask.astype(np.uint8)))
    if isinstance(enc, list):  # pragma: no cover
        enc = enc[0]
    return enc


def _build_dataset_skeleton(
    categories: Sequence[Dict[str, object]],
) -> Dict[str, object]:
    utc_now = _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None)
    now = utc_now.isoformat() + "Z"
    return {
        "info": {
            "description": "Annolid LabelMe to COCO export",
            "version": "1.0",
            "year": utc_now.year,
            "date_created": now,
        },
        "licenses": [{"id": 1, "name": "Unknown", "url": ""}],
        "images": [],
        "annotations": [],
        "categories": list(categories),
    }


def _build_segmentation_categories(
    category_names: Sequence[str],
) -> List[Dict[str, object]]:
    return [
        {"id": idx + 1, "name": name, "supercategory": "object"}
        for idx, name in enumerate(category_names)
    ]


def _build_keypoint_categories(
    category_names: Sequence[str],
    keypoint_names: Sequence[str],
    skeleton: Optional[Sequence[Sequence[int]]] = None,
) -> List[Dict[str, object]]:
    skeleton_pairs = [
        [int(pair[0]), int(pair[1])]
        for pair in (skeleton or [])
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    ]
    categories: List[Dict[str, object]] = []
    for idx, name in enumerate(category_names):
        categories.append(
            {
                "id": idx + 1,
                "name": name,
                "supercategory": "animal",
                "keypoints": list(keypoint_names),
                "skeleton": [list(pair) for pair in skeleton_pairs],
            }
        )
    return categories


def _resolve_labelme_keypoint_identity(
    shape: Dict[str, object],
    pose_schema: Optional[PoseSchema],
) -> Tuple[Optional[str], str]:
    """Resolve optional instance prefix and canonical keypoint name for a point shape."""
    return resolve_keypoint_identity(shape, pose_schema=pose_schema)


def _resolve_keypoints_pose_schema(
    input_dir: Path,
    pose_schema_path: Optional[str | Path],
) -> Optional[PoseSchema]:
    """Load an explicit or auto-discovered pose schema for COCO keypoints export."""
    if pose_schema_path is not None:
        resolved_schema = Path(pose_schema_path).expanduser().resolve()
        if not resolved_schema.exists():
            raise FileNotFoundError(f"Pose schema not found: {resolved_schema}")
        pose_schema = PoseSchema.load(resolved_schema)
        pose_schema.normalize_prefixed_keypoints()
        return pose_schema

    discovered_schema = find_pose_schema_in_dir(input_dir)
    if discovered_schema is None:
        return None
    try:
        pose_schema = PoseSchema.load(discovered_schema)
        pose_schema.normalize_prefixed_keypoints()
        return pose_schema
    except Exception as exc:
        logger.warning(
            "Failed to load discovered pose schema %s: %s",
            discovered_schema,
            exc,
        )
        return None


def _infer_keypoints_categories(
    records: Sequence[_LabelmeRecord],
    *,
    labels_file: Optional[str],
    pose_schema: Optional[PoseSchema],
    progress_step: int,
    last_progress: int,
):
    """Scan records to infer COCO keypoint categories, yielding staged progress."""
    total = len(records)
    keypoint_names_map: Dict[str, None] = {}
    instance_names_map: Dict[str, None] = {}
    for pidx, record in enumerate(records, start=1):
        json_path = record.source_path
        payload = record.payload
        if isinstance(payload, dict):
            for shape in payload.get("shapes", []):
                if not isinstance(shape, dict):
                    continue
                if is_zone_shape_payload(shape) or is_body_part_shape_payload(shape):
                    continue
                label_name = str(shape.get("label") or "").strip()
                if not label_name or label_name in _IGNORE_LABELS:
                    continue
                shape_type = str(shape.get("shape_type") or "polygon").lower().strip()
                if shape_type == "point":
                    _inst, kp_label = _resolve_labelme_keypoint_identity(
                        shape, pose_schema
                    )
                    if kp_label and kp_label not in _IGNORE_LABELS:
                        keypoint_names_map[kp_label] = None
                else:
                    instance_names_map[label_name] = None

        if pidx == total or pidx % progress_step == 0:
            pre_progress = min(20, max(1, int(round((pidx / total) * 20))))
            if pre_progress != last_progress:
                last_progress = pre_progress
                yield pre_progress, str(json_path)

    if pose_schema is not None and pose_schema.keypoints:
        keypoint_names = list(pose_schema.keypoints)
        for kp in sorted(keypoint_names_map.keys()):
            if kp not in keypoint_names:
                keypoint_names.append(kp)
    else:
        keypoint_names = sorted(keypoint_names_map.keys())
    if not keypoint_names:
        raise ValueError(
            "No keypoint labels found. COCO keypoints mode requires point shapes."
        )

    if instance_names_map:
        category_names = sorted(instance_names_map.keys())
    else:
        category_names = ["animal"]
        if labels_file:
            inferred = _read_label_names(labels_file, records)
            if inferred:
                category_names = [inferred[0]]

    coco_skeleton = (
        pose_schema.to_coco_skeleton(keypoint_names) if pose_schema is not None else []
    )
    categories = _build_keypoint_categories(
        category_names,
        keypoint_names,
        skeleton=coco_skeleton,
    )
    return categories, category_names, keypoint_names, last_progress


def _append_segmentation_annotations(
    *,
    payload: Dict[str, object],
    image_id: int,
    h: int,
    w: int,
    level: str,
    name_to_id: Dict[str, int],
    radius_ratio: float,
    json_path: Path,
    target_annotations: List[Dict[str, object]],
    next_ann_id: int,
) -> int:
    """Append segmentation COCO annotations for one frame and return updated ann id."""
    grouped: Dict[Tuple[str, str, bool, str], List[Dict[str, object]]] = {}
    frame_shapes = payload.get("shapes", [])
    areal_gids = _collect_areal_group_ids(frame_shapes)
    for sidx, shape in enumerate(frame_shapes):
        if not isinstance(shape, dict):
            continue
        label_name = _shape_export_category_name(
            shape, export_level=level, areal_group_ids=areal_gids
        )
        if not label_name or label_name not in name_to_id:
            continue
        is_part = is_body_part_shape_payload(shape)
        parent_inst = extract_body_part_parent_instance(shape) if is_part else ""
        gid = _normalize_group_id(shape.get("group_id"))
        if is_part:
            owner = parent_inst or (gid if gid is not None else f"part_{sidx}")
            gid_key = f"part:{owner}:{label_name}:{sidx}"
        else:
            gid_key = gid if gid is not None else f"shape_{sidx}"
        grouped.setdefault((label_name, gid_key, is_part, parent_inst), []).append(
            shape
        )

    for (label_name, _gid, is_part, parent_inst), shapes in grouped.items():
        mask_union = np.zeros((int(h), int(w)), dtype=np.uint8)
        segmentations: List[List[float]] = []
        for shape in shapes:
            st = str(shape.get("shape_type") or "polygon").lower().strip()
            if st == "mask" and shape.get("mask") is not None:
                try:
                    shape_mask = labelme.utils.shape_to_mask(
                        (int(h), int(w)),
                        shape.get("points") or [],
                        "mask",
                        mask=shape.get("mask"),
                    )
                    mask_union = np.maximum(mask_union, shape_mask.astype(np.uint8))
                    from annolid.annotation.masks import mask_to_polygons

                    polys, _ = mask_to_polygons(shape_mask.astype(np.uint8))
                    for poly_flat in polys:
                        coords = [float(v) for v in poly_flat]
                        if len(coords) >= 6:
                            segmentations.append(coords)
                except Exception:
                    continue
                continue
            poly = _shape_to_polygon_points(
                shape,
                image_hw=(int(h), int(w)),
                radius_ratio=float(radius_ratio),
            )
            if poly is None:
                _warn_skipped_polygon(shape, json_path=json_path)
                continue
            flat = _poly_flat(poly)
            if flat is not None:
                segmentations.append(flat)

            try:
                shape_mask = labelme.utils.shape_to_mask(
                    (int(h), int(w)), poly, "polygon"
                )
                mask_union = np.maximum(mask_union, shape_mask.astype(np.uint8))
            except Exception:
                continue

        if int(mask_union.sum()) <= 0:
            continue

        enc = _encode_mask(mask_union)
        area = float(coco_mask.area(enc))
        bbox = coco_mask.toBbox(enc).astype(float).tolist()
        if bbox and len(bbox) == 4:
            bbox = [
                float(bbox[0]),
                float(bbox[1]),
                float(bbox[2]),
                float(bbox[3]),
            ]

        if not segmentations:
            x, y, bw, bh = bbox
            segmentations = [[x, y, x + bw, y, x + bw, y + bh, x, y + bh]]

        ann: Dict[str, object] = {
            "id": int(next_ann_id),
            "image_id": int(image_id),
            "category_id": int(name_to_id[label_name]),
            "segmentation": segmentations,
            "area": float(area),
            "bbox": bbox,
            "iscrowd": 0,
        }
        if is_part:
            ann["is_body_part"] = True
            if parent_inst:
                ann["parent_instance"] = parent_inst
        target_annotations.append(ann)
        next_ann_id += 1
    return next_ann_id


def _append_keypoint_annotations(
    *,
    payload: Dict[str, object],
    image_id: int,
    h: int,
    w: int,
    pose_schema: Optional[PoseSchema],
    keypoint_index: Dict[str, int],
    name_to_id: Dict[str, int],
    default_class_name: str,
    radius_ratio: float,
    json_path: Path,
    target_annotations: List[Dict[str, object]],
    next_ann_id: int,
) -> int:
    """Append keypoints COCO annotations for one frame and return updated ann id."""
    # Group by instance id so one COCO annotation is emitted per instance.
    #
    # When group_id is None on a **point** shape we fall it into a shared
    # "_default_instance_" bucket so all ungrouped keypoints in the same
    # Labelme JSON (same image) are merged into a single COCO annotation.
    # For non-point shapes (polygon / rectangle) lacking group_id we still
    # use a per-shape unique key so separate instance masks are not merged.
    grouped_kp: Dict[str, List[Dict[str, object]]] = {}
    ungrouped_non_point_keys: List[Tuple[str, str]] = []
    for sidx, shape in enumerate(payload.get("shapes", [])):
        if not isinstance(shape, dict):
            continue
        if is_zone_shape_payload(shape) or is_body_part_shape_payload(shape):
            continue
        gid = _normalize_group_id(shape.get("group_id"))
        st = str(shape.get("shape_type") or "polygon").lower().strip()
        if gid is not None:
            gid_key = gid
        elif st == "point":
            inst_hint, _kp = _resolve_labelme_keypoint_identity(shape, pose_schema)
            gid_key = f"inst:{inst_hint}" if inst_hint else "_default_instance_"
        else:
            gid_key = f"shape_{sidx}"
            ungrouped_non_point_keys.append(
                (gid_key, str(shape.get("label") or "").strip())
            )
        grouped_kp.setdefault(gid_key, []).append(shape)

    # Merge ungrouped non-point shapes with matching ungrouped keypoint buckets
    # when the pairing is unambiguous (prevents splitting single-animal polygon + keypoints).
    if ungrouped_non_point_keys:
        label_counts: Dict[str, int] = {}
        for _k, lbl in ungrouped_non_point_keys:
            if lbl:
                label_counts[lbl] = label_counts.get(lbl, 0) + 1
        remaining_ungrouped: List[str] = []
        for shape_key, lbl in ungrouped_non_point_keys:
            inst_bucket = f"inst:{lbl}" if lbl else ""
            if (
                inst_bucket
                and label_counts.get(lbl, 0) == 1
                and inst_bucket in grouped_kp
                and shape_key in grouped_kp
            ):
                grouped_kp[inst_bucket].extend(grouped_kp.pop(shape_key))
            else:
                remaining_ungrouped.append(shape_key)
        if (
            len(remaining_ungrouped) == 1
            and "_default_instance_" in grouped_kp
            and remaining_ungrouped[0] in grouped_kp
        ):
            grouped_kp["_default_instance_"].extend(
                grouped_kp.pop(remaining_ungrouped[0])
            )

    for _gid, shapes in grouped_kp.items():
        non_point_shapes: List[Dict[str, object]] = []
        point_shapes: List[Dict[str, object]] = []
        for shape in shapes:
            st = str(shape.get("shape_type") or "polygon").lower().strip()
            if st == "point":
                point_shapes.append(shape)
            else:
                non_point_shapes.append(shape)

        if not non_point_shapes and not point_shapes:
            continue

        class_name = default_class_name
        for shape in non_point_shapes:
            label_name = str(shape.get("label") or "").strip()
            if label_name and label_name in name_to_id:
                class_name = label_name
                break

        kpt_values: List[float] = [0.0] * (len(keypoint_index) * 3)
        num_keypoints = 0
        xy_visible: List[Tuple[float, float]] = []
        for shape in point_shapes:
            _inst, kp_label = _resolve_labelme_keypoint_identity(shape, pose_schema)
            kidx = keypoint_index.get(kp_label)
            if kidx is None:
                continue
            vis_code = visibility_from_labelme_shape(shape)
            if vis_code == int(KeypointVisibility.MISSING):
                continue
            coco_vis = 1.0 if vis_code == int(KeypointVisibility.OCCLUDED) else 2.0
            xy = _shape_point(shape)
            if xy is None:
                continue
            x, y = xy
            if x < 0 or y < 0 or x >= w or y >= h:
                # Still keep keypoint visible in COCO, but clamp for safety.
                x = min(max(float(x), 0.0), float(max(w - 1, 0)))
                y = min(max(float(y), 0.0), float(max(h - 1, 0)))
            off = kidx * 3
            # Keep first valid keypoint instance for duplicate labels.
            if kpt_values[off + 2] > 0:
                continue
            kpt_values[off] = float(x)
            kpt_values[off + 1] = float(y)
            kpt_values[off + 2] = coco_vis
            num_keypoints += 1
            xy_visible.append((float(x), float(y)))

        segmentations: List[List[float]] = []
        mask_union = np.zeros((int(h), int(w)), dtype=np.uint8)
        for shape in non_point_shapes:
            st = str(shape.get("shape_type") or "polygon").lower().strip()
            if st == "mask" and shape.get("mask") is not None:
                try:
                    shape_mask = labelme.utils.shape_to_mask(
                        (int(h), int(w)),
                        shape.get("points") or [],
                        "mask",
                        mask=shape.get("mask"),
                    )
                    mask_union = np.maximum(mask_union, shape_mask.astype(np.uint8))
                    from annolid.annotation.masks import mask_to_polygons

                    polys, _ = mask_to_polygons(shape_mask.astype(np.uint8))
                    for poly_flat in polys:
                        coords = [float(v) for v in poly_flat]
                        if len(coords) >= 6:
                            segmentations.append(coords)
                except Exception:
                    continue
                continue
            poly = _shape_to_polygon_points(
                shape,
                image_hw=(int(h), int(w)),
                radius_ratio=float(radius_ratio),
            )
            if poly is None:
                _warn_skipped_polygon(shape, json_path=json_path)
                continue
            flat = _poly_flat(poly)
            if flat is not None:
                segmentations.append(flat)
            try:
                shape_mask = labelme.utils.shape_to_mask(
                    (int(h), int(w)), poly, "polygon"
                )
                mask_union = np.maximum(mask_union, shape_mask.astype(np.uint8))
            except Exception:
                continue

        if int(mask_union.sum()) > 0:
            enc = _encode_mask(mask_union)
            area = float(coco_mask.area(enc))
            bbox = coco_mask.toBbox(enc).astype(float).tolist()
            if bbox and len(bbox) == 4:
                bbox = [
                    float(bbox[0]),
                    float(bbox[1]),
                    float(bbox[2]),
                    float(bbox[3]),
                ]
            if not segmentations and bbox and len(bbox) == 4:
                x, y, bw, bh = bbox
                segmentations = [[x, y, x + bw, y, x + bw, y + bh, x, y + bh]]
        elif xy_visible:
            xs = [xy[0] for xy in xy_visible]
            ys = [xy[1] for xy in xy_visible]
            pad = max(5.0, float(min(w, h)) * float(radius_ratio))
            x0 = max(0.0, min(xs) - pad)
            y0 = max(0.0, min(ys) - pad)
            x1 = min(float(w), max(xs) + pad)
            y1 = min(float(h), max(ys) + pad)
            bw = max(1.0, x1 - x0)
            bh = max(1.0, y1 - y0)
            bbox = [x0, y0, bw, bh]
            area = float(bw * bh)
            segmentations = [[x0, y0, x0 + bw, y0, x0 + bw, y0 + bh, x0, y0 + bh]]
        else:
            continue

        ann: Dict[str, object] = {
            "id": int(next_ann_id),
            "image_id": int(image_id),
            "category_id": int(
                name_to_id.get(class_name, name_to_id[default_class_name])
            ),
            "segmentation": segmentations,
            "area": float(area),
            "bbox": bbox,
            "iscrowd": 0,
            "keypoints": [float(v) for v in kpt_values],
            "num_keypoints": int(num_keypoints),
        }
        target_annotations.append(ann)
        next_ann_id += 1
    return next_ann_id


def _with_prefixed_image_paths(
    data: Dict[str, object], prefix: str
) -> Dict[str, object]:
    """Return a shallow copy of COCO payload with image ``file_name`` prefixed."""
    clean_prefix = prefix.strip("/")
    out = dict(data)
    images = data.get("images")
    if isinstance(images, list):
        prefixed_images = []
        for img in images:
            if isinstance(img, dict):
                img_copy = dict(img)
                fname = str(img_copy.get("file_name") or "").replace("\\", "/")
                if fname and not fname.startswith(f"{clean_prefix}/"):
                    img_copy["file_name"] = f"{clean_prefix}/{fname}"
                prefixed_images.append(img_copy)
            else:
                prefixed_images.append(img)
        out["images"] = prefixed_images
    return out


def _write_coco_export_files(
    out_dir: Path,
    input_dir: Path,
    *,
    train_data: Dict[str, object],
    valid_data: Dict[str, object],
    category_names: Sequence[str],
    mode: str,
) -> None:
    """Atomically write train/valid COCO JSON files and data.yaml metadata."""
    train_ann = out_dir / "train" / "annotations.json"
    valid_ann = out_dir / "valid" / "annotations.json"
    train_ann.parent.mkdir(parents=True, exist_ok=True)
    valid_ann.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(train_ann, train_data, indent=2)
    atomic_write_json(valid_ann, valid_data, indent=2)

    atomic_write_json(
        out_dir / "annotations_train.json",
        _with_prefixed_image_paths(train_data, "train"),
        indent=2,
    )
    atomic_write_json(
        out_dir / "annotations_valid.json",
        _with_prefixed_image_paths(valid_data, "valid"),
        indent=2,
    )

    meta = {
        "DATASET": {
            "name": input_dir.name,
            "train_info": str(Path("train") / "annotations.json"),
            "train_images": str(Path("train") / "JPEGImages"),
            "valid_info": str(Path("valid") / "annotations.json"),
            "valid_images": str(Path("valid") / "JPEGImages"),
            "class_names": list(category_names),
            "output_mode": mode,
        }
    }
    atomic_write_text(
        out_dir / "data.yaml",
        yaml.safe_dump(meta, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def _select_train_keys(
    records: Sequence[_LabelmeRecord],
    *,
    input_dir: Path,
    train_valid_split: float,
    seed: int,
    group_by_source: bool,
) -> Tuple[List[_LabelmeRecord], Set[Tuple[Path, str]]]:
    """Order records deterministically and choose which record keys belong to train."""
    shuffled = list(records)
    total = len(shuffled)
    train_n = _normalize_train_count(total, train_valid_split)
    if not group_by_source:
        random.Random(int(seed)).shuffle(shuffled)
        return shuffled, {
            (rec.source_path, rec.output_stem) for rec in shuffled[:train_n]
        }

    group_counts: Dict[str, int] = {}
    rec_groups: Dict[Tuple[Path, str], str] = {}
    for rec in shuffled:
        key = (rec.source_path, rec.output_stem)
        try:
            rel_parent = rec.source_path.parent.relative_to(input_dir).as_posix()
        except ValueError:
            rel_parent = rec.source_path.parent.name
        m_fr = _FRAME_SUFFIX_RE.search(rec.source_path.stem)
        stem_prefix = (
            rec.source_path.stem[: m_fr.start()].rstrip("_-")
            if m_fr
            else rec.source_path.stem
        )
        gkey = f"{rel_parent}/{stem_prefix}" if rel_parent != "." else stem_prefix
        rec_groups[key] = gkey
        group_counts[gkey] = group_counts.get(gkey, 0) + 1

    if train_n == 0:
        return shuffled, set()
    if train_n >= total:
        return shuffled, {(rec.source_path, rec.output_stem) for rec in shuffled}
    if len(group_counts) >= 2:
        val_ratio = max(0.0, min(1.0, (total - train_n) / float(total)))
        train_g, _val_g, _test_g = balanced_group_split_keys(
            group_counts, val_size=val_ratio, seed=int(seed)
        )
        return shuffled, {key for key, gkey in rec_groups.items() if gkey in train_g}
    random.Random(int(seed)).shuffle(shuffled)
    return shuffled, {(rec.source_path, rec.output_stem) for rec in shuffled[:train_n]}


def convert(
    input_annotated_dir: str,
    output_annotated_dir: str,
    labels_file: Optional[str] = "labels.txt",
    vis: bool = False,  # kept for backward compatibility
    save_mask: bool = True,  # kept for backward compatibility
    train_valid_split: float = 0.7,
    radius_ratio: float = 0.01,
    output_mode: str = "segmentation",
    export_level: str = "instances",
    pose_schema_path: Optional[str | Path] = None,
    recursive: bool = False,
    seed: int = 0,
    group_by_source: bool = False,
    include_empty: bool = False,
) -> Iterator[Tuple[int, str]]:
    """Convert LabelMe directory to train/valid COCO JSON files.

    Args:
        radius_ratio: Fraction of the shorter image dimension used as the
            circle radius when converting a ``point`` shape to a polygon mask
            (segmentation mode), and as the padding for fallback bounding boxes
            in keypoints mode when no instance polygon is present. Defaults
            to ``0.01`` (1 %), which produces a small ~5 px dot or ~10x10 px box
            on a 512-pixel image.
        output_mode: ``"segmentation"`` (default) or ``"keypoints"``.
        export_level: ``"instances"`` (default: whole-object shapes only,
            skipping child body parts), ``"parts"`` (body-part polygons only),
            or ``"both"`` (both parent instances and child body-part polygons).
        pose_schema_path: Optional path to a ``PoseSchema`` JSON/YAML file used
            in keypoints mode for canonical keypoint ordering and COCO
            ``skeleton`` edges. When omitted, a sibling ``pose_schema.{json,yaml,yml}``
            in ``input_annotated_dir`` is auto-discovered if present.

    Yields:
        (progress_percent, json_path)
    """
    del vis, save_mask
    _require_runtime_deps()

    mode = str(output_mode or "segmentation").strip().lower()
    if mode in {"coco_keypoints", "keypoint", "pose"}:
        mode = "keypoints"
    if mode not in {"segmentation", "keypoints"}:
        raise ValueError(
            f"Unsupported output_mode={output_mode!r}. Use 'segmentation' or 'keypoints'."
        )
    level = _normalize_export_level(export_level)

    input_dir = Path(input_annotated_dir).expanduser().resolve()
    out_dir = Path(output_annotated_dir).expanduser().resolve()
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if out_dir == input_dir or out_dir in input_dir.parents:
        raise ValueError(
            f"Refusing to write COCO output into input directory or ancestor: {out_dir}"
        )

    records = _list_labelme_records(
        input_dir, recursive=bool(recursive), include_empty=bool(include_empty)
    )
    total = len(records)
    if total == 0:
        raise ValueError(
            f"No valid LabelMe json/image pairs or AnnotationStore frames found in {input_dir}"
        )

    last_progress = -1
    progress_step = max(1, total // 20)

    pose_schema: Optional[PoseSchema] = None
    keypoint_names: List[str] = []
    if mode == "segmentation":
        category_names = _read_label_names(labels_file, records, export_level=level)
        if not category_names:
            raise ValueError(
                "No categories found. Provide labels_file or valid shape labels."
            )
        categories = _build_segmentation_categories(category_names)
    else:
        pose_schema = _resolve_keypoints_pose_schema(input_dir, pose_schema_path)
        (
            categories,
            category_names,
            keypoint_names,
            last_progress,
        ) = yield from _infer_keypoints_categories(
            records,
            labels_file=labels_file,
            pose_schema=pose_schema,
            progress_step=progress_step,
            last_progress=last_progress,
        )

    name_to_id = {str(cat["name"]): int(cat["id"]) for cat in categories}

    shuffled, train_keys = _select_train_keys(
        records,
        input_dir=input_dir,
        train_valid_split=train_valid_split,
        seed=seed,
        group_by_source=group_by_source,
    )

    train_img_dir = out_dir / "train" / "JPEGImages"
    valid_img_dir = out_dir / "valid" / "JPEGImages"
    train_img_dir.mkdir(parents=True, exist_ok=True)
    valid_img_dir.mkdir(parents=True, exist_ok=True)

    train_data = _build_dataset_skeleton(categories)
    valid_data = _build_dataset_skeleton(categories)

    train_img_id = 1
    valid_img_id = 1
    train_ann_id = 1
    valid_ann_id = 1

    keypoint_index: Dict[str, int] = (
        {name: idx for idx, name in enumerate(keypoint_names)}
        if mode == "keypoints"
        else {}
    )
    default_class_name = category_names[0]

    for idx, record in enumerate(shuffled, start=1):
        json_path = record.source_path
        progress = (
            min(100, int(round(20 + (idx / total) * 80)))
            if mode == "keypoints"
            else int(round((idx / total) * 100))
        )
        if progress != last_progress:
            last_progress = progress
            yield progress, str(json_path)

        payload = record.payload
        if not isinstance(payload, dict):
            continue

        is_train = (record.source_path, record.output_stem) in train_keys
        if is_train:
            dst_img = train_img_dir / f"{record.output_stem}.jpg"
            w, h = _write_record_jpeg(record, dst_img)
            image_id = train_img_id
            train_img_id += 1
            target = train_data
        else:
            dst_img = valid_img_dir / f"{record.output_stem}.jpg"
            w, h = _write_record_jpeg(record, dst_img)
            image_id = valid_img_id
            valid_img_id += 1
            target = valid_data

        ann_rel = os.path.relpath(
            dst_img,
            (out_dir / ("train" if is_train else "valid")),
        ).replace("\\", "/")
        target["images"].append(
            {
                "id": int(image_id),
                "license": 1,
                "file_name": ann_rel,
                "height": int(h),
                "width": int(w),
                "date_captured": None,
            }
        )

        next_ann_id = train_ann_id if is_train else valid_ann_id
        if mode == "segmentation":
            next_ann_id = _append_segmentation_annotations(
                payload=payload,
                image_id=image_id,
                h=h,
                w=w,
                level=level,
                name_to_id=name_to_id,
                radius_ratio=radius_ratio,
                json_path=json_path,
                target_annotations=target["annotations"],
                next_ann_id=next_ann_id,
            )
        else:
            next_ann_id = _append_keypoint_annotations(
                payload=payload,
                image_id=image_id,
                h=h,
                w=w,
                pose_schema=pose_schema,
                keypoint_index=keypoint_index,
                name_to_id=name_to_id,
                default_class_name=default_class_name,
                radius_ratio=radius_ratio,
                json_path=json_path,
                target_annotations=target["annotations"],
                next_ann_id=next_ann_id,
            )
        if is_train:
            train_ann_id = next_ann_id
        else:
            valid_ann_id = next_ann_id

    _write_coco_export_files(
        out_dir,
        input_dir,
        train_data=train_data,
        valid_data=valid_data,
        category_names=category_names,
        mode=mode,
    )
    logger.info("COCO export complete: %s (mode=%s)", out_dir, mode)
