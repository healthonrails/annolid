"""Project and dual-storage health diagnostics with safe atomic repair."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.infrastructure import (
    AnnotationStore,
    atomic_write_json,
    load_labelme_json,
)
from annolid.services.annotation_ops import (
    _create_timestamped_backup,
    discover_annotation_stores,
    salvage_and_compact_store,
)
from annolid.services.dataset_audit import (
    _normalize_read_roots,
    audit_dataset_for_training,
    check_split_leakage,
    detect_training_dataset_format,
    infer_source_group,
)
from annolid.utils.annotation_store_codec import (
    STORE_SUFFIX,
    explicit_frame_for_record,
    frame_number_from_raw_bytes,
)
from annolid.utils.logger import logger

__all__ = [
    "DoctorFixAction",
    "DoctorIssue",
    "ProjectDoctorReport",
    "format_project_doctor_report",
    "run_project_doctor",
]

_KNOWN_SHAPE_TYPES = frozenset(
    {
        "polygon",
        "rectangle",
        "oriented_rectangle",
        "circle",
        "line",
        "point",
        "linestrip",
        "points",
        "mask",
    }
)
_NON_LABELME_FILENAMES = frozenset(
    {
        "project.annolid.json",
        "split_manifest.json",
        "annolid_snapshot_manifest.json",
        "package.json",
        "tsconfig.json",
        "manifest.json",
        "annotations.json",
        "metadata.json",
        "config.json",
    }
)


@dataclass
class DoctorIssue:
    """Single finding produced by the Annolid project health doctor."""

    severity: str
    code: str
    path: str
    message: str
    fixable: bool = False
    frame: Optional[int] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DoctorFixAction:
    """Record of an automatic safe repair attempted by ``run_project_doctor``."""

    action: str
    path: str
    status: str
    detail: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ProjectDoctorReport:
    """Structured health report for a project or results directory."""

    target_path: str
    status: str
    summary: Dict[str, Any]
    issues: List[DoctorIssue] = field(default_factory=list)
    fixes: List[DoctorFixAction] = field(default_factory=list)
    truncated_issues: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_path": self.target_path,
            "status": self.status,
            "summary": dict(self.summary),
            "issues": [item.to_dict() for item in self.issues],
            "fixes": [item.to_dict() for item in self.fixes],
            "truncated_issues": self.truncated_issues,
        }

    def format_text(self) -> str:
        return format_project_doctor_report(self)


class _IssueCollector:
    """Bounded issue accumulator preserving exact severity totals."""

    def __init__(self, max_issues: int) -> None:
        self.max_issues = max(1, int(max_issues))
        self.items: List[DoctorIssue] = []
        self.truncated = 0
        self.counts: Dict[str, int] = {"error": 0, "warning": 0, "info": 0}

    def add(self, issue: DoctorIssue) -> None:
        sev = issue.severity if issue.severity in self.counts else "warning"
        self.counts[sev] += 1
        if len(self.items) < self.max_issues:
            self.items.append(issue)
        else:
            self.truncated += 1


def _has_valid_mask_payload(shape: Mapping[str, Any]) -> bool:
    raw_mask = shape.get("mask")
    if raw_mask is None:
        return False
    if isinstance(raw_mask, str):
        return bool(raw_mask.strip())
    if isinstance(raw_mask, (bytes, bytearray)):
        return len(raw_mask) > 0
    if isinstance(raw_mask, Mapping):
        return bool(raw_mask.get("counts") is not None and raw_mask.get("size"))
    size_attr = getattr(raw_mask, "size", None)
    if isinstance(size_attr, int):
        return size_attr > 0
    return bool(raw_mask)


def _shape_signature(shape: Mapping[str, Any]) -> Optional[Tuple[Any, ...]]:
    """Return a canonical dedup key for a valid LabelMe shape dict."""
    label = str(shape.get("label") or "").strip()
    shape_type = str(shape.get("shape_type") or "polygon").strip().lower()
    group_id = shape.get("group_id")
    points = shape.get("points")
    if not isinstance(points, list):
        return None
    has_mask = shape_type == "mask" and _has_valid_mask_payload(shape)
    if not points and not has_mask:
        return None
    norm_pts: List[Tuple[float, float]] = []
    for pt in points:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            return None
        try:
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        norm_pts.append((round(x, 3), round(y, 3)))
    mask_sig: Optional[str] = None
    if has_mask:
        import hashlib

        raw_mask = shape.get("mask")
        if isinstance(raw_mask, str):
            mask_bytes = raw_mask.encode("utf-8")
        elif isinstance(raw_mask, (bytes, bytearray)):
            mask_bytes = bytes(raw_mask)
        else:
            mask_bytes = json.dumps(raw_mask, sort_keys=True, default=str).encode(
                "utf-8"
            )
        mask_sig = hashlib.sha256(mask_bytes).hexdigest()
    flags = shape.get("flags")
    flags_sig = (
        tuple(sorted((str(k), repr(v)) for k, v in flags.items()))
        if isinstance(flags, Mapping) and flags
        else ()
    )
    kp_vis = shape.get("kp_visibility")
    vis_sig = repr(kp_vis) if kp_vis is not None else None
    return (label, shape_type, group_id, tuple(norm_pts), mask_sig, flags_sig, vis_sig)


def _is_degenerate_or_invalid_shape(shape: Any) -> Tuple[bool, str]:
    """Return ``(is_invalid, reason_code)`` for a single LabelMe shape entry."""
    if not isinstance(shape, Mapping):
        return True, "invalid_shape_entry"
    shape_type = str(shape.get("shape_type") or "polygon").strip().lower()
    points = shape.get("points")
    if not isinstance(points, list):
        return True, "invalid_shape_geometry"
    if shape_type == "mask" and _has_valid_mask_payload(shape):
        min_points = 0
    elif shape_type == "polygon":
        min_points = 3
    elif shape_type in {"rectangle", "circle", "line", "linestrip"}:
        min_points = 2
    else:
        min_points = 1
    if len(points) < min_points:
        return True, "invalid_shape_geometry"
    coords: List[Tuple[float, float]] = []
    for pt in points:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            return True, "invalid_shape_geometry"
        try:
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError):
            return True, "invalid_shape_geometry"
        if not (math.isfinite(x) and math.isfinite(y)):
            return True, "invalid_shape_geometry"
        coords.append((x, y))
    if shape_type == "polygon":
        area2 = 0.0
        n = len(coords)
        for i in range(n):
            x1, y1 = coords[i]
            x2, y2 = coords[(i + 1) % n]
            area2 += x1 * y2 - x2 * y1
        if abs(area2) <= 1e-9:
            return True, "degenerate_shape_geometry"
    elif shape_type == "rectangle":
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        if abs(max(xs) - min(xs)) <= 1e-9 or abs(max(ys) - min(ys)) <= 1e-9:
            return True, "degenerate_shape_geometry"
    return False, ""


def _sanitize_shapes_list(
    raw_shapes: Any,
) -> Tuple[List[Any], int, int]:
    """Remove degenerate/invalid and exact-duplicate shapes, returning ``(cleaned, removed_invalid, removed_dups)``."""
    if not isinstance(raw_shapes, list):
        return [], 0, 0
    cleaned: List[Any] = []
    seen_sigs: set[Tuple[Any, ...]] = set()
    removed_invalid = 0
    removed_dups = 0
    for shape in raw_shapes:
        invalid, _reason = _is_degenerate_or_invalid_shape(shape)
        if invalid:
            removed_invalid += 1
            continue
        sig = _shape_signature(shape)
        if sig is not None:
            if sig in seen_sigs:
                removed_dups += 1
                continue
            seen_sigs.add(sig)
        cleaned.append(shape)
    return cleaned, removed_invalid, removed_dups


def _validate_shapes_payload(
    payload: Mapping[str, Any],
    *,
    source_path: str,
    frame: Optional[int],
    collector: _IssueCollector,
) -> int:
    """Validate LabelMe shape geometry and metadata, returning total shapes checked."""
    raw_shapes = payload.get("shapes")
    if raw_shapes is None:
        return 0
    if not isinstance(raw_shapes, list):
        collector.add(
            DoctorIssue(
                severity="error",
                code="invalid_shapes_field",
                path=source_path,
                frame=frame,
                message="Expected 'shapes' to be a list.",
            )
        )
        return 0

    seen_sigs: set[Tuple[Any, ...]] = set()
    for idx, shape in enumerate(raw_shapes):
        if not isinstance(shape, Mapping):
            collector.add(
                DoctorIssue(
                    severity="error",
                    code="invalid_shape_entry",
                    path=source_path,
                    frame=frame,
                    message=f"Shape #{idx} is not a JSON object.",
                    fixable=True,
                )
            )
            continue
        label = str(shape.get("label") or "").strip()
        if not label:
            collector.add(
                DoctorIssue(
                    severity="warning",
                    code="empty_shape_label",
                    path=source_path,
                    frame=frame,
                    message=f"Shape #{idx} has an empty or missing label.",
                )
            )
        shape_type = str(shape.get("shape_type") or "polygon").strip().lower()
        if shape_type and shape_type not in _KNOWN_SHAPE_TYPES:
            collector.add(
                DoctorIssue(
                    severity="warning",
                    code="unknown_shape_type",
                    path=source_path,
                    frame=frame,
                    message=f"Shape #{idx} ({label or 'unlabeled'}) uses unknown shape_type {shape_type!r}.",
                )
            )
        points = shape.get("points")
        if not isinstance(points, list):
            collector.add(
                DoctorIssue(
                    severity="error",
                    code="invalid_shape_geometry",
                    path=source_path,
                    frame=frame,
                    message=f"Shape #{idx} ({label or 'unlabeled'}) is missing a valid 'points' list.",
                    fixable=True,
                )
            )
            continue
        min_points = (
            3
            if shape_type == "polygon"
            else (
                2 if shape_type in {"rectangle", "circle", "line", "linestrip"} else 1
            )
        )
        if len(points) < min_points:
            collector.add(
                DoctorIssue(
                    severity="error",
                    code="invalid_shape_geometry",
                    path=source_path,
                    frame=frame,
                    message=(
                        f"Shape #{idx} ({label or 'unlabeled'}, {shape_type}) has "
                        f"{len(points)} point(s); expected at least {min_points}."
                    ),
                    fixable=True,
                )
            )
            continue
        bad_coord = False
        for pt in points:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                bad_coord = True
                break
            try:
                x, y = float(pt[0]), float(pt[1])
            except (TypeError, ValueError):
                bad_coord = True
                break
            if not (math.isfinite(x) and math.isfinite(y)):
                bad_coord = True
                break
        if bad_coord:
            collector.add(
                DoctorIssue(
                    severity="error",
                    code="invalid_shape_geometry",
                    path=source_path,
                    frame=frame,
                    message=f"Shape #{idx} ({label or 'unlabeled'}) contains non-finite or malformed coordinates.",
                    fixable=True,
                )
            )
            continue
        is_degen, reason = _is_degenerate_or_invalid_shape(shape)
        if is_degen and reason == "degenerate_shape_geometry":
            collector.add(
                DoctorIssue(
                    severity="warning",
                    code="degenerate_shape_geometry",
                    path=source_path,
                    frame=frame,
                    message=f"Shape #{idx} ({label or 'unlabeled'}, {shape_type}) has zero area.",
                    fixable=True,
                )
            )
            continue
        sig = _shape_signature(shape)
        if sig is not None:
            if sig in seen_sigs:
                collector.add(
                    DoctorIssue(
                        severity="warning",
                        code="duplicate_shape",
                        path=source_path,
                        frame=frame,
                        message=f"Shape #{idx} ({label or 'unlabeled'}, {shape_type}) duplicates an earlier shape on the same frame.",
                        fixable=True,
                    )
                )
            else:
                seen_sigs.add(sig)
    return len(raw_shapes)


def _check_project_manifests(
    root: Path,
    *,
    recursive: bool,
    collector: _IssueCollector,
) -> int:
    manifests = (
        sorted(root.rglob("project.annolid.json"))
        if recursive and root.is_dir()
        else (
            [root / "project.annolid.json"]
            if root.is_dir() and (root / "project.annolid.json").is_file()
            else (
                [root] if root.is_file() and root.name == "project.annolid.json" else []
            )
        )
    )
    checked = 0
    for manifest_path in manifests:
        checked += 1
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            collector.add(
                DoctorIssue(
                    severity="error",
                    code="project_manifest_corrupt",
                    path=str(manifest_path),
                    message=f"Could not parse project manifest: {exc}",
                )
            )
            continue
        if not isinstance(data, dict):
            collector.add(
                DoctorIssue(
                    severity="error",
                    code="project_manifest_corrupt",
                    path=str(manifest_path),
                    message="Project manifest root must be a JSON object.",
                )
            )
            continue
        for key in ("fps", "px_per_cm", "pixels_per_cm"):
            val = data.get(key)
            if val is not None:
                try:
                    num = float(val)
                    if not math.isfinite(num) or num <= 0.0:
                        raise ValueError("must be > 0")
                except (TypeError, ValueError):
                    collector.add(
                        DoctorIssue(
                            severity="warning",
                            code="invalid_calibration_value",
                            path=str(manifest_path),
                            message=f"Project manifest field {key!r} has invalid value {val!r}.",
                        )
                    )
        directories = data.get("directories")
        if isinstance(directories, Mapping):
            for dir_key, rel_dir in directories.items():
                if not isinstance(rel_dir, str) or not rel_dir.strip():
                    continue
                cand = (manifest_path.parent / rel_dir).expanduser()
                if not cand.exists():
                    collector.add(
                        DoctorIssue(
                            severity="info",
                            code="missing_project_directory",
                            path=str(manifest_path),
                            message=f"Configured project directory {dir_key!r} ({rel_dir}) does not exist.",
                        )
                    )
    return checked


def _is_within_read_roots(
    candidate: Path,
    allowed_roots: Optional[Sequence[Path]],
) -> bool:
    if not allowed_roots:
        return True
    try:
        resolved = candidate.expanduser().resolve()
    except OSError:
        return False
    for root in allowed_roots:
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def _inspect_disk_json_files(
    root: Path,
    *,
    recursive: bool,
    check_images: bool,
    fix: bool = False,
    dry_run: bool = False,
    backup: bool = True,
    collector: _IssueCollector,
    fixes: Optional[List[DoctorFixAction]] = None,
    allowed_roots: Optional[Sequence[Path]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Tuple[
    int,
    int,
    Dict[Tuple[Path, int], Dict[str, Any]],
    List[Tuple[str, Path, Optional[int], Dict[str, Any], bool]],
    int,
]:
    """Audit standalone LabelMe ``.json`` files and optionally apply safe atomic fixes."""
    if root.is_file():
        candidates = (
            [root]
            if root.suffix.lower() == ".json"
            and root.name not in _NON_LABELME_FILENAMES
            else []
        )
    else:
        globber = root.rglob if recursive else root.glob
        candidates = sorted(
            p
            for p in globber("*.json")
            if p.is_file()
            and p.name not in _NON_LABELME_FILENAMES
            and not p.name.endswith(".idx.json")
        )

    files_checked = 0
    shapes_checked = 0
    resolved_json_errors = 0
    disk_frame_map: Dict[Tuple[Path, int], Dict[str, Any]] = {}
    disk_records: List[Tuple[str, Path, Optional[int], Dict[str, Any], bool]] = []

    for json_path in candidates:
        if cancel_check is not None and cancel_check():
            break
        try:
            raw = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            collector.add(
                DoctorIssue(
                    severity="error",
                    code="corrupt_json",
                    path=str(json_path),
                    message=f"Unparseable JSON file: {exc}",
                )
            )
            files_checked += 1
            continue

        if not isinstance(raw, dict):
            continue

        is_stub = isinstance(raw.get("annotation_store"), str) and "frame" in raw
        frame_num = AnnotationStore.frame_number_from_path(json_path)
        is_labelme = (
            is_stub or "shapes" in raw or "imagePath" in raw or frame_num is not None
        )
        if not is_labelme:
            continue

        files_checked += 1
        if is_stub:
            store_name = str(raw.get("annotation_store") or "").strip()
            expected_store = json_path.parent / store_name
            if not store_name or not expected_store.is_file():
                collector.add(
                    DoctorIssue(
                        severity="error",
                        code="broken_store_stub",
                        path=str(json_path),
                        frame=frame_num,
                        message=f"Stub references missing annotation store {store_name!r}.",
                    )
                )
                continue
            try:
                payload = load_labelme_json(json_path)
            except Exception as exc:
                collector.add(
                    DoctorIssue(
                        severity="error",
                        code="broken_store_stub",
                        path=str(json_path),
                        frame=frame_num,
                        message=f"Failed resolving annotation store stub: {exc}",
                    )
                )
                continue
        else:
            payload = raw

        if not isinstance(payload, dict):
            continue

        shapes_checked += _validate_shapes_payload(
            payload,
            source_path=str(json_path),
            frame=frame_num,
            collector=collector,
        )

        image_missing = False
        repaired_image_path: Optional[str] = None
        if check_images and not is_stub and not payload.get("imageData"):
            image_path_raw = payload.get("imagePath")
            if isinstance(image_path_raw, str) and image_path_raw.strip():
                img_rel = Path(image_path_raw)
                basename_candidate = json_path.parent / img_rel.name
                if img_rel.is_absolute():
                    abs_exists = _is_within_read_roots(img_rel, allowed_roots) and (
                        img_rel.is_file()
                    )
                    if not abs_exists:
                        can_repair = bool(img_rel.name and basename_candidate.is_file())
                        image_missing = not can_repair
                        collector.add(
                            DoctorIssue(
                                severity="warning",
                                code="non_portable_image_path",
                                path=str(json_path),
                                frame=frame_num,
                                fixable=can_repair,
                                message=(
                                    f"imagePath points to a missing absolute path: {image_path_raw!r}."
                                    + (
                                        f" Sibling {img_rel.name!r} exists and can be linked relatively."
                                        if can_repair
                                        else ""
                                    )
                                ),
                            )
                        )
                        if can_repair:
                            repaired_image_path = img_rel.name
                else:
                    candidate = json_path.parent / img_rel
                    has_sibling_store = (
                        json_path.parent / f"{json_path.parent.name}{STORE_SUFFIX}"
                    ).is_file()
                    rel_exists = _is_within_read_roots(candidate, allowed_roots) and (
                        candidate.is_file()
                    )
                    if not rel_exists and not has_sibling_store:
                        can_repair = bool(
                            img_rel.name
                            and str(img_rel) != img_rel.name
                            and basename_candidate.is_file()
                        )
                        image_missing = not can_repair
                        collector.add(
                            DoctorIssue(
                                severity="warning",
                                code="missing_image_file",
                                path=str(json_path),
                                frame=frame_num,
                                fixable=can_repair,
                                message=(
                                    f"Referenced imagePath {image_path_raw!r} does not exist next to JSON."
                                    + (
                                        f" Sibling {img_rel.name!r} exists and can be linked relatively."
                                        if can_repair
                                        else ""
                                    )
                                ),
                            )
                        )
                        if can_repair:
                            repaired_image_path = img_rel.name

        if fix and not is_stub:
            raw_shapes = payload.get("shapes")
            cleaned_shapes: Optional[List[Any]] = None
            removed_invalid = 0
            removed_dups = 0
            removed_error_shapes = 0
            if isinstance(raw_shapes, list):
                for shp in raw_shapes:
                    is_bad, reason = _is_degenerate_or_invalid_shape(shp)
                    if is_bad and reason in {
                        "invalid_shape_entry",
                        "invalid_shape_geometry",
                    }:
                        removed_error_shapes += 1
                cleaned_shapes, removed_invalid, removed_dups = _sanitize_shapes_list(
                    raw_shapes
                )
            needs_shape_clean = (removed_invalid + removed_dups) > 0
            needs_img_fix = repaired_image_path is not None
            if needs_shape_clean or needs_img_fix:
                if dry_run:
                    if needs_img_fix and fixes is not None:
                        fixes.append(
                            DoctorFixAction(
                                action="repair_image_path",
                                path=str(json_path),
                                status="planned",
                                detail=f"Would update imagePath to relative {repaired_image_path!r}.",
                            )
                        )
                    if needs_shape_clean and fixes is not None:
                        fixes.append(
                            DoctorFixAction(
                                action="clean_json_shapes",
                                path=str(json_path),
                                status="planned",
                                detail=(
                                    f"Would remove {removed_invalid} invalid/degenerate and "
                                    f"{removed_dups} duplicate shape(s)."
                                ),
                            )
                        )
                else:
                    updated = dict(payload)
                    if needs_img_fix:
                        updated["imagePath"] = repaired_image_path
                    if needs_shape_clean and cleaned_shapes is not None:
                        updated["shapes"] = cleaned_shapes
                    try:
                        bak = _create_timestamped_backup(json_path) if backup else None
                        atomic_write_json(json_path, updated)
                        payload = updated
                        if needs_img_fix:
                            image_missing = False
                            if fixes is not None:
                                fixes.append(
                                    DoctorFixAction(
                                        action="repair_image_path",
                                        path=str(json_path),
                                        status="applied",
                                        detail=f"Updated imagePath to relative {repaired_image_path!r}.",
                                        details={
                                            "backup_path": str(bak) if bak else None
                                        },
                                    )
                                )
                        if needs_shape_clean:
                            resolved_json_errors += removed_error_shapes
                            if fixes is not None:
                                fixes.append(
                                    DoctorFixAction(
                                        action="clean_json_shapes",
                                        path=str(json_path),
                                        status="applied",
                                        detail=(
                                            f"Removed {removed_invalid} invalid/degenerate and "
                                            f"{removed_dups} duplicate shape(s)."
                                        ),
                                        details={
                                            "removed_invalid": removed_invalid,
                                            "removed_duplicates": removed_dups,
                                            "backup_path": str(bak) if bak else None,
                                        },
                                    )
                                )
                    except OSError as exc:
                        if fixes is not None:
                            fixes.append(
                                DoctorFixAction(
                                    action="repair_json_file",
                                    path=str(json_path),
                                    status="failed",
                                    detail=str(exc),
                                )
                            )

        if frame_num is not None and not is_stub:
            try:
                dir_key = json_path.parent.resolve()
            except OSError:
                dir_key = json_path.parent
            disk_frame_map[(dir_key, int(frame_num))] = payload

        if not is_stub:
            other = payload.get("otherData")
            source_group = (
                str(other.get("source_group")).strip()
                if isinstance(other, Mapping) and other.get("source_group")
                else json_path.parent.name
            )
            disk_records.append(
                (source_group, json_path, frame_num, payload, image_missing)
            )

    return (
        files_checked,
        shapes_checked,
        disk_frame_map,
        disk_records,
        resolved_json_errors,
    )


def _inspect_and_fix_stores(
    root: Path,
    *,
    recursive: bool,
    fix: bool,
    compact: bool,
    dry_run: bool = False,
    backup: bool,
    disk_frame_map: Mapping[Tuple[Path, int], Dict[str, Any]],
    collector: _IssueCollector,
    fixes: List[DoctorFixAction],
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Tuple[
    Dict[str, int],
    Dict[str, int],
    Dict[Tuple[Path, int], Tuple[str, Path, Dict[str, Any]]],
    int,
]:
    """Audit all ``*_annotations.ndjson`` files and optionally apply safe atomic fixes."""
    stores = discover_annotation_stores(root, recursive=recursive)
    corrupt_lines_by_store: Dict[str, int] = {}
    store_frame_records: Dict[Tuple[Path, int], Tuple[str, Path, Dict[str, Any]]] = {}
    resolved_store_shape_errors = 0
    metrics = {
        "stores_checked": len(stores),
        "store_frames_checked": 0,
        "store_shapes_checked": 0,
        "store_redundant_lines": 0,
        "store_corrupt_lines": 0,
        "dual_source_overlap_frames": 0,
        "dual_source_divergent_frames": 0,
        "stale_temp_files": 0,
    }

    for store_path in stores:
        if cancel_check is not None and cancel_check():
            break

        # Detect leftover atomic-write temporary files (never delete automatically).
        for leftover in sorted(store_path.parent.glob(f"{store_path.name}.*.tmp")):
            if leftover.is_file():
                metrics["stale_temp_files"] += 1
                collector.add(
                    DoctorIssue(
                        severity="warning",
                        code="stale_temp_file",
                        path=str(leftover),
                        message="Found leftover temporary NDJSON rewrite file.",
                        fixable=False,
                    )
                )

        AnnotationStore.flush_active_buffers(store_path)
        total_lines = 0
        corrupt_lines = 0
        frameless_lines = 0
        latest_records: Dict[int, Dict[str, Any]] = {}

        try:
            with store_path.open("rb") as fh:
                for line_no, raw_line in enumerate(fh, start=1):
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    total_lines += 1
                    try:
                        decoded = json.loads(stripped.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        corrupt_lines += 1
                        collector.add(
                            DoctorIssue(
                                severity="error",
                                code="corrupt_ndjson_line",
                                path=str(store_path),
                                message=f"Line {line_no} is not valid JSON: {exc}",
                                fixable=True,
                                details={"line": line_no},
                            )
                        )
                        continue
                    if not isinstance(decoded, dict):
                        corrupt_lines += 1
                        collector.add(
                            DoctorIssue(
                                severity="error",
                                code="corrupt_ndjson_line",
                                path=str(store_path),
                                message=f"Line {line_no} is not a JSON object.",
                                fixable=True,
                                details={"line": line_no},
                            )
                        )
                        continue
                    frame_num = frame_number_from_raw_bytes(stripped)
                    if frame_num is None:
                        frame_num = explicit_frame_for_record(decoded)
                    if frame_num is None:
                        frameless_lines += 1
                    else:
                        latest_records[int(frame_num)] = decoded
        except OSError as exc:
            collector.add(
                DoctorIssue(
                    severity="error",
                    code="unreadable_ndjson_store",
                    path=str(store_path),
                    message=f"Could not read annotation store: {exc}",
                )
            )
            continue

        valid_lines = total_lines - corrupt_lines
        unique_frames = len(latest_records) + frameless_lines
        redundant_lines = max(0, valid_lines - unique_frames)
        metrics["store_corrupt_lines"] += corrupt_lines
        metrics["store_redundant_lines"] += redundant_lines
        metrics["store_frames_checked"] += len(latest_records)
        if corrupt_lines > 0:
            corrupt_lines_by_store[str(store_path)] = corrupt_lines

        if frameless_lines > 0:
            collector.add(
                DoctorIssue(
                    severity="warning",
                    code="legacy_frameless_ndjson",
                    path=str(store_path),
                    message=(
                        f"{frameless_lines} row(s) omit explicit 'frame' metadata."
                    ),
                    fixable=True,
                )
            )
        if redundant_lines > 0:
            collector.add(
                DoctorIssue(
                    severity="warning",
                    code="ndjson_redundant_rows",
                    path=str(store_path),
                    message=(
                        f"Store has {redundant_lines} superseded duplicate row(s) "
                        f"({total_lines} total vs {unique_frames} unique)."
                    ),
                    fixable=True,
                    details={
                        "total_lines": total_lines,
                        "unique_frames": unique_frames,
                        "redundant_lines": redundant_lines,
                    },
                )
            )

        try:
            dir_key = store_path.parent.resolve()
        except OSError:
            dir_key = store_path.parent

        for frame_num, record in sorted(latest_records.items()):
            payload = (
                record.get("data") if isinstance(record.get("data"), dict) else record
            )
            metrics["store_shapes_checked"] += _validate_shapes_payload(
                payload,
                source_path=str(store_path),
                frame=frame_num,
                collector=collector,
            )
            source_group = (
                store_path.stem.removesuffix("_annotations") or store_path.parent.name
            )
            store_frame_records[(dir_key, frame_num)] = (
                source_group,
                store_path,
                payload,
            )
            disk_payload = disk_frame_map.get((dir_key, frame_num))
            if disk_payload is not None:
                metrics["dual_source_overlap_frames"] += 1
                disk_shapes = disk_payload.get("shapes")
                store_shapes = payload.get("shapes")
                disk_labels = sorted(
                    str(s.get("label") or "")
                    for s in (disk_shapes if isinstance(disk_shapes, list) else [])
                    if isinstance(s, Mapping)
                )
                store_labels = sorted(
                    str(s.get("label") or "")
                    for s in (store_shapes if isinstance(store_shapes, list) else [])
                    if isinstance(s, Mapping)
                )
                if disk_labels != store_labels:
                    metrics["dual_source_divergent_frames"] += 1
                    collector.add(
                        DoctorIssue(
                            severity="info",
                            code="dual_source_divergence",
                            path=str(store_path),
                            frame=frame_num,
                            message=(
                                f"Frame {frame_num} exists in both disk .json ({len(disk_labels)} shapes) "
                                f"and NDJSON ({len(store_labels)} shapes); disk .json takes precedence."
                            ),
                        )
                    )

        # Apply safe atomic repairs when requested.
        store_backed_up = False
        if fix or compact:
            should_salvage = fix and corrupt_lines > 0
            should_compact = (compact or fix) and redundant_lines > 0
            if compact and not fix and corrupt_lines > 0:
                fixes.append(
                    DoctorFixAction(
                        action="compact_ndjson",
                        path=str(store_path),
                        status="skipped",
                        detail=(
                            f"Skipped compaction because store has {corrupt_lines} corrupt line(s); "
                            "run with --fix to salvage and compact safely."
                        ),
                    )
                )
            elif should_salvage or should_compact:
                try:
                    outcome = salvage_and_compact_store(
                        store_path,
                        backup=backup,
                        sort_by_frame=True,
                        dry_run=dry_run,
                        salvage_corrupt=should_salvage,
                        min_redundant_lines=1,
                    )
                    action_name = (
                        "salvage_and_compact_ndjson"
                        if should_salvage
                        else "compact_ndjson"
                    )
                    if outcome.backup_path:
                        store_backed_up = True
                    status_label = (
                        "planned"
                        if dry_run
                        else ("applied" if outcome.rewritten else "skipped")
                    )
                    fixes.append(
                        DoctorFixAction(
                            action=action_name,
                            path=str(store_path),
                            status=status_label,
                            detail=(
                                f"removed {outcome.redundant_lines_removed} redundant, "
                                f"skipped {outcome.corrupt_lines_skipped} corrupt, "
                                f"saved {outcome.bytes_saved} bytes"
                            ),
                            details=outcome.to_dict(),
                        )
                    )
                except Exception as exc:
                    logger.debug(
                        "Failed repairing annotation store %s",
                        store_path,
                        exc_info=True,
                    )
                    fixes.append(
                        DoctorFixAction(
                            action="repair_ndjson",
                            path=str(store_path),
                            status="failed",
                            detail=str(exc),
                        )
                    )

            if fix and frameless_lines > 0 and corrupt_lines == 0:
                if dry_run:
                    fixes.append(
                        DoctorFixAction(
                            action="migrate_explicit_frame_metadata",
                            path=str(store_path),
                            status="planned",
                            detail=f"Would add explicit frame keys to {frameless_lines} legacy row(s).",
                        )
                    )
                else:
                    try:
                        store = AnnotationStore(store_path)
                        store._ensure_explicit_frame_metadata(_flush_buffers=True)
                        fixes.append(
                            DoctorFixAction(
                                action="migrate_explicit_frame_metadata",
                                path=str(store_path),
                                status="applied",
                                detail=f"Added explicit frame keys to {frameless_lines} legacy row(s).",
                            )
                        )
                    except Exception as exc:
                        fixes.append(
                            DoctorFixAction(
                                action="migrate_explicit_frame_metadata",
                                path=str(store_path),
                                status="failed",
                                detail=str(exc),
                            )
                        )

            if fix:
                cleaned_frames: Dict[int, Dict[str, Any]] = {}
                total_invalid = 0
                total_dups = 0
                total_err_shapes = 0
                for frame_num, record in sorted(latest_records.items()):
                    payload = (
                        record.get("data")
                        if isinstance(record.get("data"), dict)
                        else record
                    )
                    raw_shapes = payload.get("shapes")
                    if not isinstance(raw_shapes, list):
                        continue
                    cleaned, rem_inv, rem_dup = _sanitize_shapes_list(raw_shapes)
                    if rem_inv + rem_dup > 0:
                        for shp in raw_shapes:
                            is_bad, reason = _is_degenerate_or_invalid_shape(shp)
                            if is_bad and reason in {
                                "invalid_shape_entry",
                                "invalid_shape_geometry",
                            }:
                                total_err_shapes += 1
                        updated_payload = dict(payload)
                        updated_payload["shapes"] = cleaned
                        cleaned_frames[frame_num] = updated_payload
                        total_invalid += rem_inv
                        total_dups += rem_dup

                if cleaned_frames:
                    if dry_run:
                        fixes.append(
                            DoctorFixAction(
                                action="clean_ndjson_shapes",
                                path=str(store_path),
                                status="planned",
                                detail=(
                                    f"Would clean {len(cleaned_frames)} frame(s): remove "
                                    f"{total_invalid} invalid/degenerate and {total_dups} duplicate shape(s)."
                                ),
                            )
                        )
                    else:
                        try:
                            bak = (
                                _create_timestamped_backup(store_path)
                                if backup and not store_backed_up
                                else None
                            )
                            store = AnnotationStore(store_path)
                            store.update_frames(cleaned_frames)
                            source_group = (
                                store_path.stem.removesuffix("_annotations")
                                or store_path.parent.name
                            )
                            for frame_num, updated_payload in sorted(
                                cleaned_frames.items()
                            ):
                                store_frame_records[(dir_key, frame_num)] = (
                                    source_group,
                                    store_path,
                                    updated_payload,
                                )
                            resolved_store_shape_errors += total_err_shapes
                            fixes.append(
                                DoctorFixAction(
                                    action="clean_ndjson_shapes",
                                    path=str(store_path),
                                    status="applied",
                                    detail=(
                                        f"Cleaned {len(cleaned_frames)} frame(s): removed "
                                        f"{total_invalid} invalid/degenerate and {total_dups} duplicate shape(s)."
                                    ),
                                    details={
                                        "frames_cleaned": len(cleaned_frames),
                                        "removed_invalid": total_invalid,
                                        "removed_duplicates": total_dups,
                                        "backup_path": str(bak) if bak else None,
                                    },
                                )
                            )
                        except Exception as exc:
                            fixes.append(
                                DoctorFixAction(
                                    action="clean_ndjson_shapes",
                                    path=str(store_path),
                                    status="failed",
                                    detail=str(exc),
                                )
                            )

    return (
        metrics,
        corrupt_lines_by_store,
        store_frame_records,
        resolved_store_shape_errors,
    )


def _evaluate_training_readiness(
    root: Path,
    *,
    disk_records: List[Tuple[str, Path, Optional[int], Dict[str, Any], bool]],
    disk_frame_map: Mapping[Tuple[Path, int], Dict[str, Any]],
    store_frame_records: Mapping[Tuple[Path, int], Tuple[str, Path, Dict[str, Any]]],
    min_class_examples: int,
    collector: _IssueCollector,
    group_regex: Optional[str] = None,
) -> Dict[str, Any]:
    """Audit merged dual-storage annotations for training dataset readiness."""
    label_counts: Counter[str] = Counter()
    source_groups: set[str] = set()
    labeled_frames = 0
    empty_frames = 0
    missing_image_frames = 0
    split_samples: Dict[str, List[Tuple[str, str]]] = {}

    def _detect_labelme_split(json_path: Path) -> Optional[str]:
        try:
            rel_parts = [
                p.lower()
                for p in json_path.resolve().relative_to(root.resolve()).parts[:-1]
            ]
        except (ValueError, OSError):
            rel_parts = [json_path.parent.name.lower()]
        for part in rel_parts:
            if part in {"train", "training"}:
                return "train"
            if part in {"val", "valid", "validation"}:
                return "val"
            if part in {"test", "testing"}:
                return "test"
        return None

    def _consume_payload(
        source_group: str,
        payload: Mapping[str, Any],
        image_missing: bool,
        *,
        json_path: Optional[Path] = None,
    ) -> None:
        nonlocal labeled_frames, empty_frames, missing_image_frames
        raw_shapes = payload.get("shapes")
        valid_labels: List[str] = []
        if isinstance(raw_shapes, list):
            for shape in raw_shapes:
                is_bad, _ = _is_degenerate_or_invalid_shape(shape)
                if is_bad:
                    continue
                lbl = str(shape.get("label") or "").strip()
                if lbl:
                    valid_labels.append(lbl)
        if valid_labels:
            labeled_frames += 1
            source_groups.add(source_group or root.name)
            label_counts.update(valid_labels)
            if image_missing:
                missing_image_frames += 1
            if json_path is not None:
                split_name = _detect_labelme_split(json_path)
                if split_name is not None:
                    img_ref = str(payload.get("imagePath") or json_path.stem)
                    probe_path = json_path.parent / (
                        Path(img_ref).name or json_path.name
                    )
                    inferred = infer_source_group(
                        probe_path,
                        split_root=root,
                        group_regex=group_regex,
                    )
                    split_samples.setdefault(split_name, []).append(
                        (Path(img_ref).name or json_path.stem, inferred)
                    )
        else:
            empty_frames += 1

    for source_group, json_path, _frame_num, payload, image_missing in disk_records:
        _consume_payload(source_group, payload, image_missing, json_path=json_path)

    for key, (source_group, store_path, payload) in sorted(store_frame_records.items()):
        if key in disk_frame_map:
            continue
        _consume_payload(source_group, payload, False, json_path=store_path)

    min_req = max(1, int(min_class_examples))
    imbalance_ratio: Optional[float] = None
    if len(label_counts) >= 2:
        counts = list(label_counts.values())
        imbalance_ratio = round(float(max(counts)) / float(max(1, min(counts))), 3)

    if labeled_frames == 0:
        collector.add(
            DoctorIssue(
                severity="error",
                code="training_no_labeled_frames",
                path=str(root),
                message="No labeled frames with valid shapes found for training.",
            )
        )
    if missing_image_frames > 0:
        collector.add(
            DoctorIssue(
                severity="error",
                code="training_missing_images",
                path=str(root),
                message=(
                    f"{missing_image_frames} labeled JSON file(s) lack both embedded imageData "
                    "and a resolvable imagePath on disk."
                ),
            )
        )
    if labeled_frames > 0 and len(source_groups) < 2:
        collector.add(
            DoctorIssue(
                severity="warning",
                code="training_single_source_group",
                path=str(root),
                message=(
                    f"All {labeled_frames} labeled frame(s) come from 1 source group "
                    f"({sorted(source_groups)[0] if source_groups else 'unknown'}); "
                    "add multiple videos/groups before train/val splitting to avoid data leakage."
                ),
            )
        )
    for lbl, count in sorted(label_counts.items()):
        if count < min_req:
            collector.add(
                DoctorIssue(
                    severity="warning",
                    code="training_rare_class",
                    path=str(root),
                    message=(
                        f"Class {lbl!r} has only {count} valid example(s) "
                        f"(recommended >= {min_req})."
                    ),
                )
            )
    if imbalance_ratio is not None and imbalance_ratio > 20.0:
        collector.add(
            DoctorIssue(
                severity="warning",
                code="training_class_imbalance",
                path=str(root),
                message=(
                    f"Severe class imbalance detected (max/min ratio = {imbalance_ratio:.1f}x > 20x)."
                ),
            )
        )

    leakage_raw_issues: List[Dict[str, Any]] = []
    leakage = check_split_leakage(
        split_samples, root_path=root, issues=leakage_raw_issues
    )
    for raw_issue in leakage_raw_issues:
        collector.add(
            DoctorIssue(
                severity=str(raw_issue["severity"]),
                code=str(raw_issue["code"]),
                path=str(raw_issue["path"]),
                message=str(raw_issue["message"]),
                fixable=bool(raw_issue.get("fixable", False)),
                frame=raw_issue.get("frame"),
                details=dict(raw_issue.get("details") or {}),
            )
        )

    ready = (
        labeled_frames > 0
        and missing_image_frames == 0
        and not leakage["duplicate_stems"]
    )
    return {
        "format": "labelme",
        "ready": ready,
        "total_labeled_frames": labeled_frames,
        "total_empty_frames": empty_frames,
        "missing_image_frames": missing_image_frames,
        "unique_labels": len(label_counts),
        "label_counts": dict(sorted(label_counts.items())),
        "source_groups": sorted(source_groups),
        "source_group_count": len(source_groups),
        "imbalance_ratio": imbalance_ratio,
        "min_class_examples": min_req,
        "splits": {k: len(v) for k, v in sorted(split_samples.items())},
        "split_duplicate_stems": leakage["duplicate_stems"],
        "split_leakage_groups": leakage["leakage_groups"],
    }


def run_project_doctor(
    target_path: str | Path,
    *,
    fix: bool = False,
    compact: bool = False,
    dry_run: bool = False,
    backup: bool = True,
    recursive: bool = True,
    max_issues: int = 500,
    check_images: bool = True,
    training_ready: bool = False,
    min_class_examples: int = 5,
    group_regex: Optional[str] = None,
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> ProjectDoctorReport:
    """Audit a project or results directory for dual-storage and annotation integrity."""
    root = Path(target_path).expanduser()
    collector = _IssueCollector(max_issues=max_issues)
    fixes: List[DoctorFixAction] = []

    if not root.exists():
        collector.add(
            DoctorIssue(
                severity="error",
                code="target_missing",
                path=str(root),
                message=f"Target path does not exist: {root}",
            )
        )
        return ProjectDoctorReport(
            target_path=str(root),
            status="errors",
            summary={
                "error_count": 1,
                "unresolved_error_count": 1,
                "warning_count": 0,
                "info_count": 0,
                "manifests_checked": 0,
                "json_files_checked": 0,
                "json_shapes_checked": 0,
                "stores_checked": 0,
                "store_frames_checked": 0,
                "store_shapes_checked": 0,
                "store_redundant_lines": 0,
                "store_corrupt_lines": 0,
                "dual_source_overlap_frames": 0,
                "dual_source_divergent_frames": 0,
                "stale_temp_files": 0,
                "fixes_applied": 0,
                "fixes_planned": 0,
                "dry_run": bool(dry_run),
            },
            issues=collector.items,
            fixes=fixes,
            truncated_issues=collector.truncated,
        )

    detected_fmt, detected_manifest = (
        detect_training_dataset_format(root) if training_ready else ("labelme", None)
    )
    direct_structured_dataset = bool(
        training_ready and root.is_file() and detected_fmt in {"yolo", "coco"}
    )

    manifests_checked = 0
    json_files = 0
    json_shapes = 0
    disk_frame_map: Dict[Tuple[Path, int], Dict[str, Any]] = {}
    disk_records: List[Tuple[str, Path, Optional[int], Dict[str, Any], bool]] = []
    resolved_json_errors = 0
    store_metrics: Dict[str, int] = {
        "stores_checked": 0,
        "store_frames_checked": 0,
        "store_shapes_checked": 0,
        "store_redundant_lines": 0,
        "store_corrupt_lines": 0,
        "dual_source_overlap_frames": 0,
        "dual_source_divergent_frames": 0,
        "stale_temp_files": 0,
    }
    corrupt_lines_by_store: Dict[str, int] = {}
    store_frame_records: Dict[Tuple[Path, int], Tuple[str, Path, Dict[str, Any]]] = {}
    resolved_store_shape_errors = 0

    if not direct_structured_dataset:
        if progress_cb is not None:
            progress_cb(10, "Checking project manifests...")
        manifests_checked = _check_project_manifests(
            root, recursive=recursive, collector=collector
        )

        if progress_cb is not None:
            progress_cb(35, "Auditing standalone LabelMe JSON annotations...")
        (
            json_files,
            json_shapes,
            disk_frame_map,
            disk_records,
            resolved_json_errors,
        ) = _inspect_disk_json_files(
            root,
            recursive=recursive,
            check_images=check_images,
            fix=fix,
            dry_run=dry_run,
            backup=backup,
            collector=collector,
            fixes=fixes,
            allowed_roots=_normalize_read_roots(allowed_read_roots),
            cancel_check=cancel_check,
        )

        if progress_cb is not None:
            progress_cb(65, "Auditing NDJSON annotation stores...")
        (
            store_metrics,
            corrupt_lines_by_store,
            store_frame_records,
            resolved_store_shape_errors,
        ) = _inspect_and_fix_stores(
            root,
            recursive=recursive,
            fix=fix,
            compact=compact,
            dry_run=dry_run,
            backup=backup,
            disk_frame_map=disk_frame_map,
            collector=collector,
            fixes=fixes,
            cancel_check=cancel_check,
        )

    training_readiness: Optional[Dict[str, Any]] = None
    if training_ready:
        if progress_cb is not None:
            progress_cb(85, "Evaluating pre-training dataset readiness...")
        has_labelme_or_store = bool(
            disk_records or store_frame_records or store_metrics["stores_checked"] > 0
        )
        if direct_structured_dataset or (
            not has_labelme_or_store and detected_fmt in {"yolo", "coco"}
        ):
            structured_audit = audit_dataset_for_training(
                root,
                min_class_examples=min_class_examples,
                check_images=check_images,
                group_regex=group_regex,
                allowed_read_roots=allowed_read_roots,
                cancel_check=cancel_check,
            )
            if structured_audit is not None:
                training_readiness, audit_issues = structured_audit
                for raw_issue in audit_issues:
                    collector.add(
                        DoctorIssue(
                            severity=str(raw_issue["severity"]),
                            code=str(raw_issue["code"]),
                            path=str(raw_issue["path"]),
                            message=str(raw_issue["message"]),
                            fixable=bool(raw_issue.get("fixable", False)),
                            frame=raw_issue.get("frame"),
                            details=dict(raw_issue.get("details") or {}),
                        )
                    )
        if training_readiness is None:
            if (
                has_labelme_or_store
                and detected_fmt in {"yolo", "coco"}
                and detected_manifest is not None
            ):
                collector.add(
                    DoctorIssue(
                        severity="info",
                        code="mixed_dataset_formats_detected",
                        path=str(detected_manifest),
                        message=(
                            f"Directory contains both LabelMe/NDJSON annotations and a "
                            f"{detected_fmt.upper()} manifest ({detected_manifest.name}); "
                            f"audited LabelMe/NDJSON here — pass {detected_manifest.name} "
                            "directly to audit the exported dataset."
                        ),
                    )
                )
            training_readiness = _evaluate_training_readiness(
                root,
                disk_records=disk_records,
                disk_frame_map=disk_frame_map,
                store_frame_records=store_frame_records,
                min_class_examples=min_class_examples,
                collector=collector,
                group_regex=group_regex,
            )

    cancelled = bool(cancel_check is not None and cancel_check())
    fixes_applied = sum(1 for item in fixes if item.status == "applied")
    fixes_planned = sum(1 for item in fixes if item.status == "planned")
    salvaged_stores = {
        item.path
        for item in fixes
        if item.action == "salvage_and_compact_ndjson" and item.status == "applied"
    }
    resolved_corrupt_errors = sum(
        corrupt_lines_by_store.get(store_key, 0) for store_key in salvaged_stores
    )
    unresolved_errors = max(
        0,
        collector.counts["error"]
        - resolved_corrupt_errors
        - resolved_json_errors
        - resolved_store_shape_errors,
    )
    if cancelled:
        status = "cancelled"
    elif unresolved_errors > 0:
        status = "errors"
    elif collector.counts["warning"] > 0:
        status = "warnings"
    else:
        status = "healthy"
    summary: Dict[str, Any] = {
        "error_count": collector.counts["error"],
        "unresolved_error_count": unresolved_errors,
        "warning_count": collector.counts["warning"],
        "info_count": collector.counts["info"],
        "manifests_checked": manifests_checked,
        "json_files_checked": json_files,
        "json_shapes_checked": json_shapes,
        **store_metrics,
        "fixes_applied": fixes_applied,
        "fixes_planned": fixes_planned,
        "dry_run": bool(dry_run),
        "cancelled": cancelled,
    }
    if training_readiness is not None:
        summary["training_readiness"] = training_readiness

    if progress_cb is not None:
        progress_cb(
            100,
            f"Doctor finished ({status}: {summary['error_count']} error(s), {summary['warning_count']} warning(s)).",
        )

    return ProjectDoctorReport(
        target_path=str(root),
        status=status,
        summary=summary,
        issues=collector.items,
        fixes=fixes,
        truncated_issues=collector.truncated,
    )


def format_project_doctor_report(report: ProjectDoctorReport) -> str:
    """Format a ProjectDoctorReport into a readable terminal/GUI summary."""
    s = report.summary
    lines = [
        f"Annolid Project Doctor [{report.status.upper()}]: {report.target_path}",
        (
            f"Summary: errors={s.get('error_count', 0)}, warnings={s.get('warning_count', 0)}, "
            f"info={s.get('info_count', 0)}, json_files={s.get('json_files_checked', 0)}, "
            f"ndjson_stores={s.get('stores_checked', 0)}, "
            f"ndjson_frames={s.get('store_frames_checked', 0)}, "
            f"redundant_rows={s.get('store_redundant_lines', 0)}, "
            f"corrupt_rows={s.get('store_corrupt_lines', 0)}, "
            f"dual_overlap={s.get('dual_source_overlap_frames', 0)}"
        ),
    ]
    tr = s.get("training_readiness")
    if isinstance(tr, Mapping):
        ratio_txt = (
            f"{tr['imbalance_ratio']:.1f}x"
            if tr.get("imbalance_ratio") is not None
            else "n/a"
        )
        fmt_txt = str(tr.get("format") or "labelme").upper()
        leak_groups = tr.get("split_leakage_groups") or []
        dup_stems = tr.get("split_duplicate_stems") or []
        leak_suffix = ""
        if dup_stems or leak_groups:
            leak_suffix = (
                f", split_dups={len(dup_stems)}, leakage_groups={len(leak_groups)}"
            )
        lines.append(
            f"Training Readiness [{'READY' if tr.get('ready') else 'NOT READY'}] ({fmt_txt}): "
            f"labeled_frames={tr.get('total_labeled_frames', 0)}, "
            f"empty_frames={tr.get('total_empty_frames', 0)}, "
            f"classes={tr.get('unique_labels', 0)}, "
            f"source_groups={tr.get('source_group_count', 0)}, "
            f"imbalance={ratio_txt}{leak_suffix}"
        )
    if report.issues:
        lines.append(
            f"Issues ({len(report.issues)} shown, {report.truncated_issues} truncated):"
        )
        for item in report.issues:
            frame_suffix = f" [frame {item.frame}]" if item.frame is not None else ""
            fix_suffix = " (fixable)" if item.fixable else ""
            lines.append(
                f"  - [{item.severity.upper()}] {item.code}{frame_suffix}{fix_suffix}: "
                f"{item.message} ({item.path})"
            )
    if report.fixes:
        label = "Planned Fixes (dry-run)" if s.get("dry_run") else "Fixes"
        lines.append(f"{label} ({len(report.fixes)}):")
        for action in report.fixes:
            lines.append(
                f"  - [{action.status.upper()}] {action.action}: {action.detail} ({action.path})"
            )
    return "\n".join(lines)
