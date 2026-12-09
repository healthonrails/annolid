"""Project and dual-storage health diagnostics with safe atomic repair."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from annolid.infrastructure import AnnotationStore, load_labelme_json
from annolid.services.annotation_ops import (
    discover_annotation_stores,
    salvage_and_compact_store,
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

    for idx, shape in enumerate(raw_shapes):
        if not isinstance(shape, Mapping):
            collector.add(
                DoctorIssue(
                    severity="error",
                    code="invalid_shape_entry",
                    path=source_path,
                    frame=frame,
                    message=f"Shape #{idx} is not a JSON object.",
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
                )
            )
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


def _inspect_disk_json_files(
    root: Path,
    *,
    recursive: bool,
    check_images: bool,
    collector: _IssueCollector,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Tuple[int, int, Dict[Tuple[Path, int], Dict[str, Any]]]:
    """Audit standalone LabelMe ``.json`` files and return ``(files, shapes, frame_map)``."""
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
    disk_frame_map: Dict[Tuple[Path, int], Dict[str, Any]] = {}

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

        if isinstance(payload, dict):
            shapes_checked += _validate_shapes_payload(
                payload,
                source_path=str(json_path),
                frame=frame_num,
                collector=collector,
            )
            if frame_num is not None and not is_stub:
                try:
                    dir_key = json_path.parent.resolve()
                except OSError:
                    dir_key = json_path.parent
                disk_frame_map[(dir_key, int(frame_num))] = payload

            if check_images and not is_stub and not payload.get("imageData"):
                image_path_raw = payload.get("imagePath")
                if isinstance(image_path_raw, str) and image_path_raw.strip():
                    img_rel = Path(image_path_raw)
                    if img_rel.is_absolute():
                        if not img_rel.is_file():
                            collector.add(
                                DoctorIssue(
                                    severity="warning",
                                    code="non_portable_image_path",
                                    path=str(json_path),
                                    frame=frame_num,
                                    message=(
                                        f"imagePath points to a missing absolute path: {image_path_raw!r}."
                                    ),
                                )
                            )
                    else:
                        candidate = json_path.parent / img_rel
                        has_sibling_store = (
                            json_path.parent / f"{json_path.parent.name}{STORE_SUFFIX}"
                        ).is_file()
                        if not candidate.is_file() and not has_sibling_store:
                            collector.add(
                                DoctorIssue(
                                    severity="warning",
                                    code="missing_image_file",
                                    path=str(json_path),
                                    frame=frame_num,
                                    message=f"Referenced imagePath {image_path_raw!r} does not exist next to JSON.",
                                )
                            )
    return files_checked, shapes_checked, disk_frame_map


def _inspect_and_fix_stores(
    root: Path,
    *,
    recursive: bool,
    fix: bool,
    compact: bool,
    backup: bool,
    disk_frame_map: Mapping[Tuple[Path, int], Dict[str, Any]],
    collector: _IssueCollector,
    fixes: List[DoctorFixAction],
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Audit all ``*_annotations.ndjson`` files and optionally apply safe atomic fixes."""
    stores = discover_annotation_stores(root, recursive=recursive)
    corrupt_lines_by_store: Dict[str, int] = {}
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
                        dry_run=False,
                        salvage_corrupt=should_salvage,
                        min_redundant_lines=1,
                    )
                    action_name = (
                        "salvage_and_compact_ndjson"
                        if should_salvage
                        else "compact_ndjson"
                    )
                    fixes.append(
                        DoctorFixAction(
                            action=action_name,
                            path=str(store_path),
                            status="applied" if outcome.rewritten else "skipped",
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

    return metrics, corrupt_lines_by_store


def run_project_doctor(
    target_path: str | Path,
    *,
    fix: bool = False,
    compact: bool = False,
    backup: bool = True,
    recursive: bool = True,
    max_issues: int = 500,
    check_images: bool = True,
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
            },
            issues=collector.items,
            fixes=fixes,
            truncated_issues=collector.truncated,
        )

    if progress_cb is not None:
        progress_cb(10, "Checking project manifests...")
    manifests_checked = _check_project_manifests(
        root, recursive=recursive, collector=collector
    )

    if progress_cb is not None:
        progress_cb(35, "Auditing standalone LabelMe JSON annotations...")
    json_files, json_shapes, disk_frame_map = _inspect_disk_json_files(
        root,
        recursive=recursive,
        check_images=check_images,
        collector=collector,
        cancel_check=cancel_check,
    )

    if progress_cb is not None:
        progress_cb(65, "Auditing NDJSON annotation stores...")
    store_metrics, corrupt_lines_by_store = _inspect_and_fix_stores(
        root,
        recursive=recursive,
        fix=fix,
        compact=compact,
        backup=backup,
        disk_frame_map=disk_frame_map,
        collector=collector,
        fixes=fixes,
        cancel_check=cancel_check,
    )

    cancelled = bool(cancel_check is not None and cancel_check())
    fixes_applied = sum(1 for item in fixes if item.status == "applied")
    salvaged_stores = {
        item.path
        for item in fixes
        if item.action == "salvage_and_compact_ndjson" and item.status == "applied"
    }
    resolved_corrupt_errors = sum(
        corrupt_lines_by_store.get(store_key, 0) for store_key in salvaged_stores
    )
    unresolved_errors = max(0, collector.counts["error"] - resolved_corrupt_errors)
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
        "cancelled": cancelled,
    }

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
        lines.append(f"Fixes ({len(report.fixes)}):")
        for action in report.fixes:
            lines.append(
                f"  - [{action.status.upper()}] {action.action}: {action.detail} ({action.path})"
            )
    return "\n".join(lines)
