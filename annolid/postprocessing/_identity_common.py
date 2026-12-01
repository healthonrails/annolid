"""Shared geometry, metadata, dual-storage I/O, and child-shape helpers for identity repair."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from annolid.utils.annotation_store import AnnotationStore, _record_to_labelme_payload
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.body_part_shapes import is_body_part_shape_payload
from annolid.utils.zone_shapes import is_zone_shape_payload


TRACK_ID_KEYS: tuple[str, ...] = ("track_id", "tracking_id", "instance_id", "group_id")
_INSTANCE_LABEL_KEYS: tuple[str, ...] = ("instance_label", "instance_name")
_CHILD_PARENT_ATTR_KEYS: tuple[str, ...] = (
    "parent_instance",
    "instance_label",
    "instance_name",
)
_CHILD_LABEL_DELIMITERS: tuple[str, ...] = ("_", "-", "|", " ")
_INT_ID_RE = re.compile(r"^-?\d+$")
_FRAME_NUM_RE = re.compile(r"(\d+)(?=\.json$)")


def normalize_text(value: Any) -> str:
    """Normalize a metadata value to stripped text, preserving numeric ``0``."""
    if value is None or isinstance(value, bool):
        return ""
    return str(value).strip()


def normalize_id(value: Any) -> str:
    """Normalize a track/group identifier to a stripped string (preserving ``0``)."""
    return normalize_text(value)


def is_truthy(value: Any) -> bool:
    """Return True for boolean True or truthy string/numeric tokens."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value) and math.isfinite(float(value))
    return normalize_text(value).lower() in {"1", "true", "yes", "on"}


def safe_float(value: Any) -> float | None:
    """Parse ``value`` as a finite float, rejecting booleans and NaN/Inf."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def coerce_id_like(raw_val: Any, canonical: str) -> Any:
    """Preserve integer type when updating an existing integer ID field."""
    if (
        isinstance(raw_val, int)
        and not isinstance(raw_val, bool)
        and _INT_ID_RE.fullmatch(canonical) is not None
    ):
        return int(canonical)
    return canonical


def frame_number_from_name(path: Path) -> int | None:
    """Extract the trailing integer frame index from a LabelMe frame JSON filename."""
    match = _FRAME_NUM_RE.search(path.name)
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def point_xy(point: Any) -> tuple[float | None, float | None]:
    """Safely extract ``(x, y)`` finite floats from a 2D point sequence."""
    if isinstance(point, (str, bytes)):
        return None, None
    if not isinstance(point, Sequence) or len(point) < 2:
        return None, None
    return safe_float(point[0]), safe_float(point[1])


def shape_points(shape: Mapping[str, Any]) -> list[tuple[float, float]]:
    """Return normalized 2D coordinates for a polygon/rectangle/circle/mask shape."""
    points = shape.get("points")
    if not isinstance(points, list) or not points:
        return []

    shape_type = normalize_text(shape.get("shape_type")).lower()
    if shape_type == "rectangle" and len(points) >= 2:
        x1, y1 = point_xy(points[0])
        x2, y2 = point_xy(points[1])
        if None in (x1, y1, x2, y2):
            return []
        left = min(float(x1), float(x2))
        right = max(float(x1), float(x2))
        top = min(float(y1), float(y2))
        bottom = max(float(y1), float(y2))
        return [(left, top), (right, top), (right, bottom), (left, bottom)]

    coords: list[tuple[float, float]] = []
    for point in points:
        x, y = point_xy(point)
        if x is not None and y is not None:
            coords.append((float(x), float(y)))
    return coords


def polygon_area(points: Sequence[tuple[float, float]]) -> float:
    """Return unsigned shoelace area for a 2D polygon vertex sequence."""
    if len(points) < 3:
        return 0.0
    double_area = 0.0
    n = len(points)
    for idx in range(n):
        x1, y1 = points[idx]
        x2, y2 = points[(idx + 1) % n]
        double_area += (x1 * y2) - (x2 * y1)
    return abs(double_area) * 0.5


def polygon_centroid(
    points: Sequence[tuple[float, float]],
) -> tuple[float, float] | None:
    """Return area-weighted polygon centroid, falling back to unique-vertex mean."""
    if not points:
        return None
    ring = list(points)
    if len(ring) >= 2 and ring[0] == ring[-1]:
        ring = ring[:-1]
    if not ring:
        return None
    if len(ring) >= 3:
        signed_double_area = 0.0
        cx_acc = 0.0
        cy_acc = 0.0
        n = len(ring)
        for idx in range(n):
            x1, y1 = ring[idx]
            x2, y2 = ring[(idx + 1) % n]
            cross = (x1 * y2) - (x2 * y1)
            signed_double_area += cross
            cx_acc += (x1 + x2) * cross
            cy_acc += (y1 + y2) * cross
        if not math.isclose(signed_double_area, 0.0, abs_tol=1e-9):
            factor = 1.0 / (3.0 * signed_double_area)
            cx = cx_acc * factor
            cy = cy_acc * factor
            if math.isfinite(cx) and math.isfinite(cy):
                return (float(cx), float(cy))
    return (
        float(sum(x for x, _ in ring) / len(ring)),
        float(sum(y for _, y in ring) / len(ring)),
    )


@dataclass(frozen=True)
class ShapeGeometry:
    """Normalized geometric summary of a single LabelMe shape."""

    centroid: tuple[float, float] | None
    area: float
    bbox: tuple[float, float, float, float] | None
    width: float
    height: float
    aspect_ratio: float | None
    orientation: float | None


def _principal_axis_orientation(
    coords: Sequence[tuple[float, float]],
    centroid: tuple[float, float] | None,
) -> float | None:
    if len(coords) < 2 or centroid is None:
        return None
    ring = list(coords)
    if len(ring) >= 2 and ring[0] == ring[-1]:
        ring = ring[:-1]
    if len(ring) < 2:
        return None
    cx, cy = centroid
    n = float(len(ring))
    xx = sum((x - cx) * (x - cx) for x, _ in ring) / n
    yy = sum((y - cy) * (y - cy) for _, y in ring) / n
    xy = sum((x - cx) * (y - cy) for x, y in ring) / n
    if math.isclose(xx, yy, abs_tol=1e-9) and math.isclose(xy, 0.0, abs_tol=1e-9):
        return None
    return float(0.5 * math.atan2(2.0 * xy, xx - yy) % math.pi)


def compute_shape_geometry(shape: Mapping[str, Any]) -> ShapeGeometry:
    """Extract centroid, area, bbox, dimensions, aspect ratio, and principal axis."""
    points = shape.get("points")
    if not isinstance(points, list) or not points:
        return ShapeGeometry(None, 0.0, None, 0.0, 0.0, None, None)

    shape_type = normalize_text(shape.get("shape_type")).lower()
    if shape_type == "circle" and len(points) >= 2:
        cx, cy = point_xy(points[0])
        ex, ey = point_xy(points[1])
        if None not in (cx, cy, ex, ey):
            radius = math.hypot(float(ex) - float(cx), float(ey) - float(cy))
            diam = 2.0 * radius
            return ShapeGeometry(
                centroid=(float(cx), float(cy)),
                area=float(math.pi * radius * radius),
                bbox=(
                    float(cx) - radius,
                    float(cy) - radius,
                    float(cx) + radius,
                    float(cy) + radius,
                ),
                width=float(diam),
                height=float(diam),
                aspect_ratio=1.0 if diam > 0.0 else None,
                orientation=None,
            )
        return ShapeGeometry(None, 0.0, None, 0.0, 0.0, None, None)

    coords = shape_points(shape)
    if not coords:
        return ShapeGeometry(None, 0.0, None, 0.0, 0.0, None, None)

    xs = [x for x, _ in coords]
    ys = [y for _, y in coords]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    width = max(0.0, max_x - min_x)
    height = max(0.0, max_y - min_y)
    aspect_ratio: float | None = None
    if width > 0.0 and height > 0.0:
        aspect_ratio = float(max(width, height) / min(width, height))

    if shape_type == "rectangle" and len(coords) == 4:
        centroid = ((min_x + max_x) * 0.5, (min_y + max_y) * 0.5)
        area = float(width * height)
    else:
        centroid = polygon_centroid(coords)
        area = float(polygon_area(coords))

    return ShapeGeometry(
        centroid=centroid,
        area=area,
        bbox=(float(min_x), float(min_y), float(max_x), float(max_y)),
        width=float(width),
        height=float(height),
        aspect_ratio=aspect_ratio,
        orientation=_principal_axis_orientation(coords, centroid),
    )


def distance(
    p1: tuple[float, float] | None,
    p2: tuple[float, float] | None,
) -> float | None:
    if p1 is None or p2 is None:
        return None
    return float(math.hypot(float(p1[0]) - float(p2[0]), float(p1[1]) - float(p2[1])))


def bbox_iou(
    a: tuple[float, float, float, float] | None,
    b: tuple[float, float, float, float] | None,
) -> float | None:
    if a is None or b is None:
        return None
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if a_area <= 0.0 or b_area <= 0.0:
        return None
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = inter_w * inter_h
    union = a_area + b_area - intersection
    if union <= 0.0:
        return None
    return float(intersection / union)


def shift_bbox(
    bbox: tuple[float, float, float, float] | None,
    *,
    dx: float,
    dy: float,
) -> tuple[float, float, float, float] | None:
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    return (x1 + float(dx), y1 + float(dy), x2 + float(dx), y2 + float(dy))


def angle_delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    delta = abs((float(a) - float(b)) % math.pi)
    if delta > math.pi * 0.5:
        delta = math.pi - delta
    return float(delta)


def shape_instance_label(shape: Mapping[str, Any]) -> str:
    """Return the instance label for a shape across top-level, flags, or label."""
    for key in _INSTANCE_LABEL_KEYS:
        value = normalize_text(shape.get(key))
        if value:
            return value
    flags = shape.get("flags")
    if isinstance(flags, Mapping):
        for key in _INSTANCE_LABEL_KEYS:
            value = normalize_text(flags.get(key))
            if value:
                return value
    label = normalize_text(shape.get("label"))
    if ":" in label:
        return label.split(":", 1)[0].strip()
    return label


def shape_track_id(
    shape: Mapping[str, Any],
    *,
    fallback_to_label: bool = False,
) -> str:
    """Return the shape's explicit track/group ID (preserving ``0``), optionally falling back to label."""
    for key in TRACK_ID_KEYS:
        value = normalize_id(shape.get(key))
        if value:
            return value
    flags = shape.get("flags")
    if isinstance(flags, Mapping):
        for key in TRACK_ID_KEYS:
            value = normalize_id(flags.get(key))
            if value:
                return value
    if fallback_to_label:
        return shape_instance_label(shape)
    return ""


def is_whole_instance_shape(
    shape: Mapping[str, Any],
    *,
    allow_point: bool = False,
) -> bool:
    """Return True when ``shape`` is a whole-animal instance shape (not zone/body-part/keypoint)."""
    if not isinstance(shape, Mapping):
        return False
    if is_zone_shape_payload(shape) or is_body_part_shape_payload(shape):
        return False
    shape_type = normalize_text(shape.get("shape_type")).lower()
    if not allow_point and shape_type == "point":
        return False
    if shape_type in {"line", "linestrip"}:
        return False
    return True


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write a JSON object with UTF-8 formatting and a trailing newline."""
    atomic_write_json(
        path,
        dict(payload),
        indent=2,
        ensure_ascii=False,
        trailing_newline=True,
    )


def discover_annotation_stores(annotation_dir: Path) -> list[AnnotationStore]:
    """Return all unique ``*_annotations.ndjson`` stores in ``annotation_dir``."""
    stores: list[AnnotationStore] = []
    seen: set[Path] = set()
    default_store = AnnotationStore.for_frame_path(
        annotation_dir / f"{annotation_dir.name}_000000000.json"
    )
    candidates = [default_store.store_path] + sorted(
        annotation_dir.glob(f"*{AnnotationStore.STORE_SUFFIX}")
    )
    for store_path in candidates:
        if not store_path.is_file():
            continue
        resolved = store_path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        stores.append(AnnotationStore(store_path))
    return stores


def normalize_frame_bounds(
    start_frame: int | None = None,
    end_frame: int | None = None,
    *,
    default_start: int | None = None,
) -> tuple[int | None, int | None]:
    """Normalize optional inclusive ``[start_frame, end_frame]`` bounds.

    Follows Annolid's ``end_frame=-1`` sentinel (meaning no upper bound / last frame)
    and rejects invalid negative values or inverted ranges.
    """
    start: int | None = default_start if start_frame is None else int(start_frame)
    if start is not None and start < 0:
        raise ValueError(f"start_frame must be >= 0, got {start}.")

    end: int | None = None if end_frame is None else int(end_frame)
    if end is not None:
        if end == -1:
            end = None
        elif end < -1:
            raise ValueError(f"end_frame must be >= 0 or -1, got {end}.")

    if start is not None and end is not None and end < start:
        raise ValueError(
            f"end_frame ({end}) cannot be less than start_frame ({start})."
        )
    return start, end


def _is_zone_only_payload(payload: Mapping[str, Any]) -> bool:
    """Return True when a JSON payload looks like a standalone zone file, not a frame."""
    if "imagePath" in payload or "imageData" in payload:
        return False
    shapes = payload.get("shapes")
    if not isinstance(shapes, list) or not shapes:
        return False
    shape_dicts = [s for s in shapes if isinstance(s, Mapping)]
    return bool(shape_dicts) and all(is_zone_shape_payload(s) for s in shape_dicts)


def _is_frame_annotation_payload(payload: Any) -> bool:
    """Return True when a parsed JSON dict is a LabelMe frame or AnnotationStore stub."""
    if not isinstance(payload, dict):
        return False
    if "annotation_store" in payload and not isinstance(payload.get("shapes"), list):
        return True
    if not isinstance(payload.get("shapes"), list):
        return False
    if _is_zone_only_payload(payload):
        return False
    return True


def has_annotation_frames(annotation_dir: str | Path) -> bool:
    """Return True when ``annotation_dir`` contains frame JSONs or non-empty AnnotationStores."""
    folder = Path(annotation_dir).expanduser()
    if not folder.exists() or not folder.is_dir():
        return False
    for path in sorted(folder.glob("*.json")):
        if frame_number_from_name(path) is None:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if _is_frame_annotation_payload(payload):
            return True
    for store in discover_annotation_stores(folder):
        try:
            if any(True for _ in store.iter_frames()):
                return True
        except Exception:
            continue
    return False


@dataclass
class LoadedFrameRecord:
    """One loaded frame annotation from either a disk JSON file or an AnnotationStore."""

    frame_number: int
    json_path: Path
    payload: dict[str, Any]
    store_info: tuple[AnnotationStore, int, dict[str, Any]] | None = None


def _frame_file_priority(path: Path, dir_name: str) -> tuple[int, str]:
    """Prefer canonical ``<dir_name>_<frame>.json`` when duplicate disk JSONs share a frame."""
    prefix = f"{dir_name}_".lower()
    is_canonical = 0 if path.name.lower().startswith(prefix) else 1
    return (is_canonical, path.name)


def load_annotation_frames(
    annotation_dir: Path,
    *,
    start_frame: int | None = None,
    end_frame: int | None = None,
) -> tuple[
    list[LoadedFrameRecord],
    dict[Path, tuple[AnnotationStore, int, dict[str, Any]]],
]:
    """Load per-frame annotations from both disk JSONs and AnnotationStores.

    Disk JSON files (manual seeds / stubs) take precedence over store records
    with the same frame number, preserving Annolid's dual-storage contract.
    Non-frame JSON artifacts (reports, policies, standalone zone files) are
    ignored so they never shadow real frame records.
    """
    norm_start, norm_end = normalize_frame_bounds(start_frame, end_frame)
    records: list[LoadedFrameRecord] = []
    store_backed: dict[Path, tuple[AnnotationStore, int, dict[str, Any]]] = {}
    loaded_frames: set[int] = set()

    def _in_range(frame_num: int) -> bool:
        if norm_start is not None and frame_num < norm_start:
            return False
        if norm_end is not None and frame_num > norm_end:
            return False
        return True

    disk_candidates = sorted(
        annotation_dir.glob("*.json"),
        key=lambda p: _frame_file_priority(p, annotation_dir.name),
    )
    for json_path in disk_candidates:
        frame_number = frame_number_from_name(json_path)
        if frame_number is None:
            continue
        try:
            raw_payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not _is_frame_annotation_payload(raw_payload):
            continue
        if "annotation_store" in raw_payload and not isinstance(
            raw_payload.get("shapes"), list
        ):
            try:
                stub_frame = int(raw_payload.get("frame", frame_number))
            except (TypeError, ValueError):
                stub_frame = int(frame_number)
            if stub_frame in loaded_frames:
                continue
            if not _in_range(stub_frame):
                loaded_frames.add(stub_frame)
                continue
            try:
                store = AnnotationStore.for_frame_path(
                    json_path, raw_payload.get("annotation_store")
                )
                record = store.get_frame(stub_frame)
            except Exception:
                continue
            if not isinstance(record, dict):
                continue
            payload = _record_to_labelme_payload(record)
            info = (store, stub_frame, dict(record))
            store_backed[json_path] = info
            loaded_frames.add(stub_frame)
            records.append(LoadedFrameRecord(stub_frame, json_path, payload, info))
            continue

        frame_int = int(frame_number)
        if frame_int in loaded_frames:
            continue
        loaded_frames.add(frame_int)
        if not _in_range(frame_int):
            continue
        records.append(LoadedFrameRecord(frame_int, json_path, raw_payload, None))

    for store in discover_annotation_stores(annotation_dir):
        stem = store.store_path.name
        if stem.endswith(AnnotationStore.STORE_SUFFIX):
            stem = stem[: -len(AnnotationStore.STORE_SUFFIX)]
        stem = stem or annotation_dir.name
        try:
            frame_numbers = sorted(store.iter_frames())
        except Exception:
            continue
        for frame_number in frame_numbers:
            frame_int = int(frame_number)
            if frame_int in loaded_frames:
                continue
            if not _in_range(frame_int):
                continue
            try:
                record = store.get_frame(frame_int)
            except Exception:
                continue
            if not isinstance(record, dict):
                continue
            virtual_path = annotation_dir / f"{stem}_{frame_int:09d}.json"
            payload = _record_to_labelme_payload(record)
            info = (store, frame_int, dict(record))
            store_backed[virtual_path] = info
            loaded_frames.add(frame_int)
            records.append(LoadedFrameRecord(frame_int, virtual_path, payload, info))

    records.sort(key=lambda item: item.frame_number)
    return records, store_backed


def persist_updated_frames(
    updated_payloads: Mapping[Path, Mapping[str, Any]],
    store_backed: Mapping[Path, tuple[AnnotationStore, int, dict[str, Any]]],
) -> int:
    """Persist modified disk JSONs atomically and batch-update AnnotationStore frames."""
    store_batches: dict[Path, tuple[AnnotationStore, dict[int, dict[str, Any]]]] = {}
    written_files = 0
    for path, payload in sorted(updated_payloads.items()):
        if not isinstance(payload, Mapping):
            continue
        store_info = store_backed.get(path)
        if store_info is not None:
            store, frame_num, orig_record = store_info
            updated_record = dict(orig_record)
            updated_record["frame"] = int(frame_num)
            updated_record["shapes"] = list(payload.get("shapes") or [])
            _, batch = store_batches.setdefault(store.store_path.resolve(), (store, {}))
            batch[int(frame_num)] = updated_record
            written_files += 1
        else:
            write_json_atomic(path, payload)
            written_files += 1

    for store, batch in store_batches.values():
        store.update_frames(batch)
    return written_files


def discover_zone_files(annotation_dir: Path) -> list[Path]:
    """Find candidate ``*_zones.json`` / ``zones.json`` files in or next to ``annotation_dir``."""
    candidates: list[Path] = []
    seen: set[Path] = set()
    search_dirs = [annotation_dir]
    if annotation_dir.parent != annotation_dir:
        search_dirs.append(annotation_dir.parent)
    for directory in search_dirs:
        if not directory.exists() or not directory.is_dir():
            continue
        for pattern in ("*_zones.json", "zones.json"):
            for path in sorted(directory.glob(pattern)):
                if not path.is_file():
                    continue
                resolved = path.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    candidates.append(resolved)
    return candidates


@dataclass(frozen=True)
class FolderInspectionSummary:
    """Summary of annotations discovered in a session directory."""

    annotation_dir: Path
    frame_count: int
    disk_json_frames: int
    store_frames: int
    min_frame: int | None
    max_frame: int | None
    label_counts: dict[str, int] = field(default_factory=dict)
    track_id_counts: dict[str, int] = field(default_factory=dict)
    estimated_instance_count: int | None = None
    has_body_parts: bool = False
    has_keypoints: bool = False
    discovered_zone_files: tuple[Path, ...] = ()


def inspect_annotation_folder(
    annotation_dir: str | Path,
    *,
    max_frames: int | None = None,
) -> FolderInspectionSummary:
    """Inspect a frame JSON / AnnotationStore folder for labels, IDs, counts, and zones."""
    resolved = Path(annotation_dir).expanduser().resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise FileNotFoundError(f"Annotation folder not found: {resolved}")

    records, store_backed = load_annotation_frames(resolved)
    total_frames = len(records)
    disk_frames = sum(1 for rec in records if rec.json_path not in store_backed)
    store_frames = total_frames - disk_frames
    min_frame = records[0].frame_number if records else None
    max_frame = records[-1].frame_number if records else None

    sampled = records[:max_frames] if max_frames and max_frames > 0 else records
    label_counts: Counter[str] = Counter()
    track_id_counts: Counter[str] = Counter()
    per_frame_counts: Counter[int] = Counter()
    has_body_parts = False
    has_keypoints = False

    for rec in sampled:
        shapes = rec.payload.get("shapes")
        if not isinstance(shapes, list):
            continue
        frame_instances = 0
        for shape in shapes:
            if not isinstance(shape, Mapping):
                continue
            if is_zone_shape_payload(shape):
                continue
            if is_body_part_shape_payload(shape):
                has_body_parts = True
                continue
            if normalize_text(shape.get("shape_type")).lower() == "point":
                has_keypoints = True
                continue
            if not is_whole_instance_shape(shape):
                continue
            label = shape_instance_label(shape)
            track_id = shape_track_id(shape, fallback_to_label=True)
            if label:
                label_counts[label] += 1
            if track_id:
                track_id_counts[track_id] += 1
            if label or track_id:
                frame_instances += 1
        if frame_instances > 0:
            per_frame_counts[frame_instances] += 1

    estimated_count: int | None = None
    if per_frame_counts:
        estimated_count = max(
            per_frame_counts.items(),
            key=lambda item: (item[1], item[0]),
        )[0]

    return FolderInspectionSummary(
        annotation_dir=resolved,
        frame_count=total_frames,
        disk_json_frames=disk_frames,
        store_frames=store_frames,
        min_frame=min_frame,
        max_frame=max_frame,
        label_counts=dict(sorted(label_counts.items())),
        track_id_counts=dict(sorted(track_id_counts.items())),
        estimated_instance_count=estimated_count,
        has_body_parts=has_body_parts,
        has_keypoints=has_keypoints,
        discovered_zone_files=tuple(discover_zone_files(resolved)),
    )


def _point_in_polygon_xy(
    px: float,
    py: float,
    poly: Sequence[tuple[float, float]],
) -> bool:
    """Ray-casting point-in-polygon test (inclusive of vertices/edges)."""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        # On-vertex quick check
        if math.isclose(px, xi, abs_tol=1e-9) and math.isclose(py, yi, abs_tol=1e-9):
            return True
        if (yi > py) != (yj > py):
            x_intersect = (xj - xi) * (py - yi) / (yj - yi) + xi
            if px <= x_intersect:
                inside = not inside
        j = i
    return inside


def _shape_contains_point(
    shape: Mapping[str, Any],
    point: tuple[float, float],
    geom: ShapeGeometry,
) -> bool:
    if geom.bbox is None:
        return False
    px, py = point
    x1, y1, x2, y2 = geom.bbox
    if px < x1 or px > x2 or py < y1 or py > y2:
        return False
    shape_type = normalize_text(shape.get("shape_type")).lower()
    if shape_type == "rectangle":
        return True
    if shape_type == "circle" and geom.centroid is not None:
        radius = (x2 - x1) * 0.5
        return math.hypot(px - geom.centroid[0], py - geom.centroid[1]) <= radius + 1e-6
    coords = shape_points(shape)
    if len(coords) >= 3:
        return _point_in_polygon_xy(px, py, coords)
    return True


def _disambiguate_parent_spatially(
    child_shape: Mapping[str, Any],
    candidates: Sequence[tuple[str, Mapping[str, Any], ShapeGeometry]],
) -> str:
    """Resolve the owning parent label among duplicate-label parents on the same frame."""
    child_geom = compute_shape_geometry(child_shape)
    child_pt = child_geom.centroid
    if child_pt is None or not candidates:
        return ""

    containing = [
        target_label
        for target_label, parent_shape, parent_geom in candidates
        if _shape_contains_point(parent_shape, child_pt, parent_geom)
    ]
    unique_containing = sorted(set(containing))
    if len(unique_containing) == 1:
        return unique_containing[0]

    # Fall back to nearest parent centroid if strictly closer than any rival label.
    scored: list[tuple[float, str]] = []
    for target_label, _parent_shape, parent_geom in candidates:
        d = distance(child_pt, parent_geom.centroid)
        if d is not None:
            scored.append((d, target_label))
    if not scored:
        return ""
    scored.sort(key=lambda item: item[0])
    if len(scored) == 1:
        return scored[0][1]
    if scored[0][1] == scored[1][1]:
        return scored[0][1]
    if scored[0][0] + 1e-6 < scored[1][0]:
        return scored[0][1]
    return ""


def _match_child_parent_and_label(
    shape: Mapping[str, Any],
    *,
    ordered_old_labels: Sequence[str],
    label_remap: Mapping[str, str],
    id_to_parent_remap: Mapping[str, str],
    ambiguous_parent_candidates: Mapping[
        str, Sequence[tuple[str, Mapping[str, Any], ShapeGeometry]]
    ],
    is_point: bool,
) -> tuple[str, str]:
    """Identify ``(old_parent_label, new_parent_label)`` for a child body-part or keypoint."""
    flags = shape.get("flags") if isinstance(shape.get("flags"), Mapping) else {}
    other = (
        shape.get("other_data")
        if isinstance(shape.get("other_data"), Mapping)
        else (
            shape.get("otherData")
            if isinstance(shape.get("otherData"), Mapping)
            else {}
        )
    )
    label = normalize_text(shape.get("label"))

    candidate_parents: list[str] = []
    for key in _CHILD_PARENT_ATTR_KEYS:
        for container in (shape, flags, other):
            val = normalize_text(container.get(key))
            if val and val not in candidate_parents:
                candidate_parents.append(val)
    if ":" in label:
        prefix = label.split(":", 1)[0].strip()
        if prefix and prefix not in candidate_parents:
            candidate_parents.append(prefix)

    # 1. Exact unambiguous label match.
    for old_parent in candidate_parents:
        if old_parent in label_remap:
            return old_parent, label_remap[old_parent]

    # 2. Delimited keypoint prefix match for unambiguous labels.
    if is_point and label:
        for cand in ordered_old_labels:
            if any(
                label.startswith(f"{cand}{delim}") and len(label) > len(cand) + 1
                for delim in _CHILD_LABEL_DELIMITERS
            ):
                return cand, label_remap[cand]

    # 3. Unambiguous explicit track/group ID match (critical when multiple tracks share a generic label).
    if id_to_parent_remap:
        child_tid = shape_track_id(shape, fallback_to_label=False)
        if child_tid and child_tid in id_to_parent_remap:
            old_ref = candidate_parents[0] if candidate_parents else ""
            if not old_ref and is_point and label:
                for amb_lbl in sorted(
                    ambiguous_parent_candidates.keys(), key=len, reverse=True
                ):
                    if any(
                        label.startswith(f"{amb_lbl}{delim}")
                        and len(label) > len(amb_lbl) + 1
                        for delim in _CHILD_LABEL_DELIMITERS
                    ):
                        old_ref = amb_lbl
                        break
            return old_ref, id_to_parent_remap[child_tid]

    # 4. Spatial disambiguation when duplicate parent labels split into multiple identities on this frame.
    if ambiguous_parent_candidates:
        amb_old = ""
        for old_parent in candidate_parents:
            if old_parent in ambiguous_parent_candidates:
                amb_old = old_parent
                break
        if not amb_old and is_point and label:
            for cand in sorted(
                ambiguous_parent_candidates.keys(), key=len, reverse=True
            ):
                if any(
                    label.startswith(f"{cand}{delim}") and len(label) > len(cand) + 1
                    for delim in _CHILD_LABEL_DELIMITERS
                ):
                    amb_old = cand
                    break
        if amb_old:
            resolved = _disambiguate_parent_spatially(
                shape, ambiguous_parent_candidates[amb_old]
            )
            if resolved and resolved != amb_old:
                return amb_old, resolved

    return "", ""


def partition_parent_remaps(
    transitions: Sequence[tuple[str, str, str, str, Mapping[str, Any]]],
) -> tuple[
    dict[str, str],
    dict[str, str],
    dict[str, list[tuple[str, Mapping[str, Any]]]],
]:
    """Partition per-frame parent transitions into unambiguous and ambiguous child remaps.

    Each entry in ``transitions`` is ``(old_label, new_label, old_track_id, new_track_id, repaired_shape)``
    covering every whole-instance shape on the frame (including unchanged shapes).
    """
    by_old_label: dict[str, list[tuple[str, Mapping[str, Any]]]] = {}
    by_old_tid: dict[str, list[tuple[str, bool]]] = {}

    for old_label, new_label, old_tid, new_tid, repaired_shape in transitions:
        if old_label and new_label:
            by_old_label.setdefault(old_label, []).append((new_label, repaired_shape))
        if old_tid and new_label:
            changed = (old_label != new_label) or (bool(new_tid) and old_tid != new_tid)
            by_old_tid.setdefault(old_tid, []).append((new_label, changed))

    label_remap: dict[str, str] = {}
    ambiguous_parent_shapes: dict[str, list[tuple[str, Mapping[str, Any]]]] = {}
    for old_label, pairs in by_old_label.items():
        targets = {target for target, _shape in pairs}
        if len(targets) == 1:
            only_target = next(iter(targets))
            if only_target != old_label:
                label_remap[old_label] = only_target
        elif len(targets) > 1:
            ambiguous_parent_shapes[old_label] = pairs

    id_to_parent_remap: dict[str, str] = {}
    for old_tid, entries in by_old_tid.items():
        targets = {target for target, _changed in entries}
        if len(targets) == 1 and any(changed for _target, changed in entries):
            id_to_parent_remap[old_tid] = next(iter(targets))

    return label_remap, id_to_parent_remap, ambiguous_parent_shapes


def remap_child_shapes(
    shapes: list[Any],
    *,
    label_remap: Mapping[str, str],
    id_to_parent_remap: Mapping[str, str] | None = None,
    ambiguous_parent_shapes: Mapping[str, Sequence[tuple[str, Mapping[str, Any]]]]
    | None = None,
    canonical_track_ids: Mapping[str, str] | None = None,
    id_field_overrides_by_label: Mapping[str, Mapping[str, Any]] | None = None,
    flag_id_overrides_by_label: Mapping[str, Mapping[str, Any]] | None = None,
    group_id_by_label: Mapping[str, Any] | None = None,
) -> int:
    """Simultaneously remap child body-part polygons and pose keypoints in place.

    Single-pass matching prevents collisions during simultaneous ``A <-> B``
    identity swaps on the same frame. When duplicate parent labels split into
    multiple target identities on a frame, child ownership is disambiguated via
    explicit track/group IDs first and spatial containment/proximity second.
    """
    if not label_remap and not id_to_parent_remap and not ambiguous_parent_shapes:
        return 0

    id_parent_map = dict(id_to_parent_remap or {})
    canonical_map = dict(canonical_track_ids or {})
    top_id_map = dict(id_field_overrides_by_label or {})
    flag_id_map = dict(flag_id_overrides_by_label or {})
    group_map = dict(group_id_by_label or {})
    ordered_old = sorted(label_remap.keys(), key=len, reverse=True)
    ambiguous_candidates: dict[
        str, list[tuple[str, Mapping[str, Any], ShapeGeometry]]
    ] = {}
    for old_lbl, pairs in (ambiguous_parent_shapes or {}).items():
        ambiguous_candidates[old_lbl] = [
            (target_lbl, parent_shape, compute_shape_geometry(parent_shape))
            for target_lbl, parent_shape in pairs
        ]
    updated = 0

    for shape in shapes:
        if not isinstance(shape, dict):
            continue
        if is_zone_shape_payload(shape):
            continue
        is_bp = is_body_part_shape_payload(shape)
        is_pt = normalize_text(shape.get("shape_type")).lower() == "point"
        if not is_bp and not is_pt:
            continue

        old_parent, new_parent = _match_child_parent_and_label(
            shape,
            ordered_old_labels=ordered_old,
            label_remap=label_remap,
            id_to_parent_remap=id_parent_map,
            ambiguous_parent_candidates=ambiguous_candidates,
            is_point=is_pt,
        )
        if not new_parent:
            continue

        shape_changed = False
        label = normalize_text(shape.get("label"))
        if old_parent and label:
            if ":" in label and label.split(":", 1)[0].strip() == old_parent:
                suffix = label.split(":", 1)[1].strip()
                new_label = f"{new_parent}:{suffix}" if suffix else new_parent
                if new_label != label:
                    shape["label"] = new_label
                    shape_changed = True
            elif is_pt:
                for delim in _CHILD_LABEL_DELIMITERS:
                    if (
                        label.startswith(f"{old_parent}{delim}")
                        and len(label) > len(old_parent) + 1
                    ):
                        new_label = f"{new_parent}{delim}{label[len(old_parent) + 1 :]}"
                        if new_label != label:
                            shape["label"] = new_label
                            shape_changed = True
                        break

        flags = shape.get("flags") if isinstance(shape.get("flags"), dict) else None
        other_containers: list[dict[str, Any]] = []
        for other_key in ("other_data", "otherData"):
            other_obj = shape.get(other_key)
            if isinstance(other_obj, dict):
                other_containers.append(other_obj)

        for attr_key in _CHILD_PARENT_ATTR_KEYS:
            for container in (shape, flags, *other_containers):
                if container is None or attr_key not in container:
                    continue
                current = normalize_text(container.get(attr_key))
                if (old_parent and current == old_parent) or (
                    not old_parent and current and current != new_parent
                ):
                    if current != new_parent:
                        container[attr_key] = new_parent
                        shape_changed = True

        # Keep track/group IDs aligned on child shapes when canonical IDs or templates exist.
        canonical = canonical_map.get(new_parent)
        if canonical:
            for key in TRACK_ID_KEYS:
                raw_val = shape.get(key)
                current_id = normalize_id(raw_val)
                if current_id and current_id != canonical:
                    shape[key] = coerce_id_like(raw_val, canonical)
                    shape_changed = True
            if flags is not None:
                for key in TRACK_ID_KEYS:
                    raw_val = flags.get(key)
                    current_id = normalize_id(raw_val)
                    if current_id and current_id != canonical:
                        flags[key] = coerce_id_like(raw_val, canonical)
                        shape_changed = True
        else:
            if new_parent in group_map:
                target_gid = group_map[new_parent]
                if target_gid not in (None, "") and shape.get("group_id") != target_gid:
                    shape["group_id"] = target_gid
                    shape_changed = True
            for key, target_val in top_id_map.get(new_parent, {}).items():
                if key in shape and shape.get(key) != target_val:
                    shape[key] = target_val
                    shape_changed = True
            if flags is not None:
                for key, target_val in flag_id_map.get(new_parent, {}).items():
                    if key in flags and flags.get(key) != target_val:
                        flags[key] = target_val
                        shape_changed = True

        if shape_changed:
            updated += 1
    return updated
