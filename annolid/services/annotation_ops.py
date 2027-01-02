"""Dual-storage annotation compaction and run-diff services."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from annolid.infrastructure import (
    AnnotationStore,
    AnnotationStoreError,
    atomic_write_json,
    atomic_write_text,
    iter_dual_source_frame_records,
)
from annolid.services.annotation_snapshots import (
    SNAPSHOT_MANIFEST_NAME,
    RestoreResult,
    SnapshotFileEntry,
    SnapshotResult,
    create_annotation_snapshot,
    format_restore_result,
    format_snapshot_result,
    restore_annotation_snapshot,
)
from annolid.utils.annotation_store_codec import (
    STORE_SUFFIX,
    explicit_frame_for_record,
    frame_number_from_raw_bytes,
)
from annolid.utils.bbox import bbox_iou_xyxy
from annolid.utils.logger import logger

__all__ = [
    "AnnotationDiffReport",
    "CompactionResult",
    "FrameDiffSummary",
    "LabelDiffMetrics",
    "MaterializeResult",
    "MergeConflict",
    "MergeResult",
    "RestoreResult",
    "SNAPSHOT_MANIFEST_NAME",
    "SnapshotFileEntry",
    "SnapshotResult",
    "compact_annotation_stores",
    "create_annotation_snapshot",
    "diff_annotation_runs",
    "discover_annotation_stores",
    "format_annotation_diff_report",
    "format_compaction_results",
    "format_materialize_result",
    "format_merge_result",
    "format_restore_result",
    "format_snapshot_result",
    "load_run_frame_shapes",
    "materialize_annotation_store",
    "merge_annotation_runs",
    "restore_annotation_snapshot",
    "salvage_and_compact_store",
    "write_diff_report_html",
    "write_diff_review_csv",
]

_REGION_SHAPE_TYPES = frozenset(
    {"polygon", "rectangle", "circle", "line", "linestrip", "mask"}
)
_POINT_SHAPE_TYPES = frozenset({"point", "points"})


@dataclass
class CompactionResult:
    """Outcome summary for compacting a single ``*_annotations.ndjson`` store."""

    store_path: str
    exists: bool
    dry_run: bool
    backup_path: Optional[str] = None
    total_lines_before: int = 0
    unique_frames_after: int = 0
    redundant_lines_removed: int = 0
    corrupt_lines_skipped: int = 0
    bytes_before: int = 0
    bytes_after: int = 0
    bytes_saved: int = 0
    sort_by_frame: bool = True
    rewritten: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FrameDiffSummary:
    """Per-frame comparison summary between two annotation runs."""

    frame: int
    status: str
    shapes_a: int
    shapes_b: int
    missing_labels: List[str] = field(default_factory=list)
    extra_labels: List[str] = field(default_factory=list)
    mean_bbox_iou: Optional[float] = None
    mean_mask_iou: Optional[float] = None
    mean_keypoint_distance_px: Optional[float] = None
    mean_keypoint_oks: Optional[float] = None
    divergence_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LabelDiffMetrics:
    """Aggregated spatial and coverage metrics for one label across two runs."""

    label: str
    frames_in_a: int
    frames_in_b: int
    matched_pairs: int
    unmatched_in_a: int = 0
    unmatched_in_b: int = 0
    mean_bbox_iou: Optional[float] = None
    mean_mask_iou: Optional[float] = None
    mean_keypoint_distance_px: Optional[float] = None
    mean_keypoint_oks: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AnnotationDiffReport:
    """Structured comparison between two annotation or tracking runs."""

    run_a: str
    run_b: str
    iou_threshold: float
    summary: Dict[str, Any]
    per_label: List[LabelDiffMetrics] = field(default_factory=list)
    top_divergent_frames: List[FrameDiffSummary] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_a": self.run_a,
            "run_b": self.run_b,
            "iou_threshold": self.iou_threshold,
            "summary": dict(self.summary),
            "per_label": [row.to_dict() for row in self.per_label],
            "top_divergent_frames": [
                row.to_dict() for row in self.top_divergent_frames
            ],
        }

    def format_text(self) -> str:
        return format_annotation_diff_report(self)


def discover_annotation_stores(
    target: str | Path,
    *,
    recursive: bool = True,
) -> List[Path]:
    """Return sorted ``*_annotations.ndjson`` files under ``target`` (or ``[target]``)."""
    root = Path(target).expanduser()
    if not root.exists():
        return []
    if root.is_file():
        if root.name.endswith(STORE_SUFFIX) or root.suffix.lower() == ".ndjson":
            return [root]
        return []
    globber = root.rglob if recursive else root.glob
    return sorted(p for p in globber(f"*{STORE_SUFFIX}") if p.is_file())


def _create_timestamped_backup(path: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = path.with_name(f"{path.name}.{stamp}.bak")
    counter = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.name}.{stamp}.{counter}.bak")
        counter += 1
    shutil.copy2(path, candidate)
    return candidate


def _scan_ndjson_store_lines(
    store_path: Path,
) -> Tuple[int, int, int, Dict[int, bytes], List[bytes]]:
    """Scan raw NDJSON lines returning valid counts, corrupt count, and latest framed bytes."""
    total_non_empty = 0
    corrupt_lines = 0
    frameless_lines: List[bytes] = []
    latest_by_frame: Dict[int, bytes] = {}

    with store_path.open("rb") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped:
                continue
            total_non_empty += 1
            try:
                decoded = json.loads(stripped.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                corrupt_lines += 1
                continue
            if not isinstance(decoded, dict):
                corrupt_lines += 1
                continue
            frame_num = frame_number_from_raw_bytes(stripped)
            if frame_num is None:
                frame_num = explicit_frame_for_record(decoded)
            if frame_num is None:
                frameless_lines.append(stripped)
                continue
            latest_by_frame[int(frame_num)] = stripped

    return (
        total_non_empty,
        len(latest_by_frame) + len(frameless_lines),
        corrupt_lines,
        latest_by_frame,
        frameless_lines,
    )


def _rewrite_ndjson_atomically(
    store_path: Path,
    lines: Iterable[bytes],
) -> int:
    """Atomically replace ``store_path`` with ``lines`` and return bytes written."""
    temp_path: Optional[Path] = None
    written = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(store_path.parent),
            prefix=f"{store_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as destination:
            temp_path = Path(destination.name)
            for raw_line in lines:
                chunk = raw_line if raw_line.endswith(b"\n") else raw_line + b"\n"
                destination.write(chunk)
                written += len(chunk)
            destination.flush()
            try:
                os.fsync(destination.fileno())
            except OSError:
                logger.debug("fsync unavailable for %s", temp_path, exc_info=True)
        try:
            mode = store_path.stat().st_mode & 0o777
            os.chmod(temp_path, mode)
        except OSError:
            pass
        temp_path.replace(store_path)
        AnnotationStore.invalidate_cache(store_path)
        return written
    finally:
        if temp_path is not None and temp_path.exists():
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                logger.debug("Failed cleaning temp file %s", temp_path, exc_info=True)


def salvage_and_compact_store(
    store_path: str | Path,
    *,
    backup: bool = True,
    sort_by_frame: bool = True,
    dry_run: bool = False,
    salvage_corrupt: bool = False,
    min_redundant_lines: int = 1,
) -> CompactionResult:
    """Compact one ``*_annotations.ndjson`` store atomically, optionally salvaging corrupt rows."""
    path = Path(store_path).expanduser()
    if not path.is_file():
        return CompactionResult(
            store_path=str(path),
            exists=False,
            dry_run=dry_run,
            sort_by_frame=sort_by_frame,
        )

    AnnotationStore.flush_active_buffers(path)
    bytes_before = int(path.stat().st_size)
    (
        total_lines,
        unique_valid,
        corrupt_count,
        latest_by_frame,
        frameless_lines,
    ) = _scan_ndjson_store_lines(path)
    valid_lines = total_lines - corrupt_count
    redundant = max(0, valid_lines - unique_valid)

    ordered_keys = (
        sorted(latest_by_frame.keys())
        if sort_by_frame
        else list(latest_by_frame.keys())
    )
    is_unsorted = bool(sort_by_frame and ordered_keys != list(latest_by_frame.keys()))
    projected_lines = [latest_by_frame[k] for k in ordered_keys] + frameless_lines
    projected_bytes = sum(
        len(line) + (0 if line.endswith(b"\n") else 1) for line in projected_lines
    )

    needs_salvage = corrupt_count > 0 and salvage_corrupt
    min_req = max(0, int(min_redundant_lines))
    needs_compact = redundant >= max(1, min_req) or (min_req == 0 and is_unsorted)

    if corrupt_count > 0 and not salvage_corrupt and not dry_run and needs_compact:
        raise AnnotationStoreError(
            f"Annotation store {path} contains {corrupt_count} corrupt JSON line(s); "
            "pass salvage_corrupt=True to salvage valid records while compacting."
        )

    if dry_run or (not needs_salvage and not needs_compact):
        if dry_run and (needs_salvage or needs_compact):
            est_after = projected_bytes
        else:
            est_after = bytes_before
        return CompactionResult(
            store_path=str(path),
            exists=True,
            dry_run=dry_run,
            total_lines_before=total_lines,
            unique_frames_after=unique_valid,
            redundant_lines_removed=redundant
            if (dry_run and (needs_salvage or needs_compact))
            else 0,
            corrupt_lines_skipped=corrupt_count if (dry_run and needs_salvage) else 0,
            bytes_before=bytes_before,
            bytes_after=est_after,
            bytes_saved=max(0, bytes_before - est_after),
            sort_by_frame=sort_by_frame,
            rewritten=False,
        )

    backup_path: Optional[Path] = None
    store = AnnotationStore(path)
    if needs_salvage:
        AnnotationStore.flush_active_buffers(path)
        with store._store_write_lock():
            if backup:
                backup_path = _create_timestamped_backup(path)
            (
                total_lines,
                unique_valid,
                corrupt_count,
                latest_by_frame,
                frameless_lines,
            ) = _scan_ndjson_store_lines(path)
            valid_lines = total_lines - corrupt_count
            redundant = max(0, valid_lines - unique_valid)
            ordered_keys = (
                sorted(latest_by_frame.keys())
                if sort_by_frame
                else list(latest_by_frame.keys())
            )
            projected_lines = [
                latest_by_frame[k] for k in ordered_keys
            ] + frameless_lines
            bytes_after = _rewrite_ndjson_atomically(path, projected_lines)
        store.prewarm_index()
        return CompactionResult(
            store_path=str(path),
            exists=True,
            dry_run=False,
            backup_path=str(backup_path) if backup_path is not None else None,
            total_lines_before=total_lines,
            unique_frames_after=unique_valid,
            redundant_lines_removed=redundant,
            corrupt_lines_skipped=corrupt_count,
            bytes_before=bytes_before,
            bytes_after=bytes_after,
            bytes_saved=max(0, bytes_before - bytes_after),
            sort_by_frame=sort_by_frame,
            rewritten=True,
        )

    if backup:
        backup_path = _create_timestamped_backup(path)

    removed = store.compact(
        min_redundant_lines=min_req,
        min_redundant_ratio=0.0,
        sort_by_frame=sort_by_frame,
    )
    rewritten = removed > 0 or (min_req == 0 and is_unsorted)
    if not rewritten and backup_path is not None:
        try:
            backup_path.unlink(missing_ok=True)
        except OSError:
            logger.debug(
                "Failed removing unused compaction backup %s",
                backup_path,
                exc_info=True,
            )
        backup_path = None
    bytes_after = int(path.stat().st_size) if path.exists() else 0
    return CompactionResult(
        store_path=str(path),
        exists=True,
        dry_run=False,
        backup_path=str(backup_path) if backup_path is not None else None,
        total_lines_before=total_lines,
        unique_frames_after=unique_valid,
        redundant_lines_removed=int(removed),
        corrupt_lines_skipped=0,
        bytes_before=bytes_before,
        bytes_after=bytes_after,
        bytes_saved=max(0, bytes_before - bytes_after),
        sort_by_frame=sort_by_frame,
        rewritten=rewritten,
    )


def compact_annotation_stores(
    target: str | Path,
    *,
    dry_run: bool = False,
    backup: bool = True,
    sort_by_frame: bool = True,
    recursive: bool = True,
    salvage_corrupt: bool = False,
    min_redundant_lines: int = 1,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> List[CompactionResult]:
    """Compact one or more ``*_annotations.ndjson`` stores under ``target``."""
    stores = discover_annotation_stores(target, recursive=recursive)
    results: List[CompactionResult] = []
    total = len(stores)
    for idx, store_path in enumerate(stores, start=1):
        if cancel_check is not None and cancel_check():
            break
        if progress_cb is not None:
            pct = int(((idx - 1) / max(1, total)) * 100)
            progress_cb(pct, f"Compacting {store_path.name} ({idx}/{total})...")
        results.append(
            salvage_and_compact_store(
                store_path,
                backup=backup,
                sort_by_frame=sort_by_frame,
                dry_run=dry_run,
                salvage_corrupt=salvage_corrupt,
                min_redundant_lines=min_redundant_lines,
            )
        )
    if progress_cb is not None:
        progress_cb(100, f"Processed {len(results)} annotation store(s).")
    return results


def _load_run_frames(
    target: str | Path,
    *,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Load canonical frame payloads from a results folder, JSON file, or NDJSON store."""
    path = Path(target).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Annotation run path does not exist: {path}")

    frames: Dict[int, Dict[str, Any]] = {}
    if path.is_file() and (
        path.name.endswith(STORE_SUFFIX) or path.suffix.lower() == ".ndjson"
    ):
        store = AnnotationStore(path)
        records = store.iter_records()
        items = records.items() if isinstance(records, Mapping) else records
        for frame_key, payload in items:
            if cancel_check is not None and cancel_check():
                break
            try:
                frame_num = int(frame_key)
            except (TypeError, ValueError):
                continue
            if isinstance(payload, dict):
                frames[frame_num] = payload
        return frames

    def _collect(recursive: bool) -> Dict[int, Dict[str, Any]]:
        collected: Dict[int, Dict[str, Any]] = {}
        overflow_records: List[Dict[str, Any]] = []
        non_numeric_records: List[Dict[str, Any]] = []
        for _vpath, frame_num, payload, _stat_path in iter_dual_source_frame_records(
            path,
            recursive=recursive,
        ):
            if cancel_check is not None and cancel_check():
                break
            if not isinstance(payload, dict):
                continue
            if "shapes" not in payload and "imagePath" not in payload:
                continue
            if frame_num is None:
                non_numeric_records.append(payload)
            else:
                key = int(frame_num)
                if key not in collected:
                    collected[key] = payload
                elif recursive:
                    overflow_records.append(payload)
        next_synthetic = (max(collected.keys()) + 1) if collected else 0
        for payload in (*overflow_records, *non_numeric_records):
            while next_synthetic in collected:
                next_synthetic += 1
            collected[next_synthetic] = payload
            next_synthetic += 1
        return collected

    frames = _collect(recursive=False)
    if not frames and path.is_dir():
        frames = _collect(recursive=True)
    return frames


def load_run_frame_shapes(
    target: str | Path,
    frame: int,
    *,
    labels: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Load raw LabelMe-style shape dicts for a single frame from a dual-storage run."""
    path = Path(target).expanduser()
    if not path.exists():
        return []
    frame_idx = int(frame)
    allowed = (
        {str(lbl).strip() for lbl in labels if str(lbl).strip()} if labels else None
    )

    payload: Optional[Dict[str, Any]] = None
    if path.is_file() and (
        path.name.endswith(STORE_SUFFIX) or path.suffix.lower() == ".ndjson"
    ):
        rec = AnnotationStore(path).get_frame_fast(frame_idx)
        if isinstance(rec, dict):
            payload = rec
    elif path.is_dir():
        # Prefer canonical disk .json seed if present, else canonical NDJSON store.
        seed_candidates = [
            path / f"{path.name}_{frame_idx:09d}.json",
            path / f"{frame_idx:09d}.json",
        ]
        for cand in seed_candidates:
            if cand.is_file():
                try:
                    loaded = json.loads(cand.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict) and isinstance(
                        loaded.get("shapes"), list
                    ):
                        payload = loaded
                        break
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    logger.debug(
                        "Failed reading disk seed %s for ghost overlay",
                        cand,
                        exc_info=True,
                    )
        canonical_store_checked = False
        if payload is None:
            canonical_store = path / f"{path.name}{STORE_SUFFIX}"
            if canonical_store.is_file():
                canonical_store_checked = True
                rec = AnnotationStore(canonical_store).get_frame_fast(frame_idx)
                if isinstance(rec, dict):
                    payload = rec
        if payload is None and not canonical_store_checked:
            all_frames = _load_run_frames(path)
            payload = all_frames.get(frame_idx)

    if not isinstance(payload, dict):
        return []
    raw_shapes = payload.get("shapes")
    if not isinstance(raw_shapes, list):
        return []

    out: List[Dict[str, Any]] = []
    for shape in raw_shapes:
        if not isinstance(shape, Mapping):
            continue
        label = str(shape.get("label") or "").strip()
        if allowed is not None and label not in allowed:
            continue
        points = _extract_points(shape)
        if not points:
            continue
        entry: Dict[str, Any] = {
            "label": label,
            "shape_type": str(shape.get("shape_type") or "polygon").strip().lower(),
            "points": [[x, y] for x, y in points],
        }
        for opt_key in (
            "group_id",
            "flags",
            "description",
            "point_labels",
            "mask",
            "other_data",
            "score",
        ):
            if opt_key in shape and shape[opt_key] is not None:
                entry[opt_key] = shape[opt_key]
        out.append(entry)
    return out


def _extract_points(shape: Mapping[str, Any]) -> List[Tuple[float, float]]:
    raw_points = shape.get("points")
    if not isinstance(raw_points, list):
        return []
    out: List[Tuple[float, float]] = []
    for pt in raw_points:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            continue
        try:
            x = float(pt[0])
            y = float(pt[1])
        except (TypeError, ValueError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            out.append((x, y))
    return out


def _shape_bbox(
    shape_type: str,
    points: Sequence[Tuple[float, float]],
) -> Optional[Tuple[float, float, float, float]]:
    if not points:
        return None
    if shape_type == "circle" and len(points) >= 2:
        cx, cy = points[0]
        px, py = points[1]
        radius = math.hypot(px - cx, py - cy)
        return (cx - radius, cy - radius, cx + radius, cy + radius)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


def _bbox_iou(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    return bbox_iou_xyxy(box_a, box_b, zero_union_value=1.0 if box_a == box_b else 0.0)


def _polygon_mask_iou(
    pts_a: Sequence[Tuple[float, float]],
    pts_b: Sequence[Tuple[float, float]],
) -> Optional[float]:
    if len(pts_a) < 3 or len(pts_b) < 3:
        return None
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None

    all_x = [p[0] for p in pts_a] + [p[0] for p in pts_b]
    all_y = [p[1] for p in pts_a] + [p[1] for p in pts_b]
    min_x = math.floor(min(all_x))
    min_y = math.floor(min(all_y))
    max_x = math.ceil(max(all_x))
    max_y = math.ceil(max(all_y))
    width = max(1, max_x - min_x + 1)
    height = max(1, max_y - min_y + 1)
    # Keep mask rasterization bounded for huge outlier coordinates.
    scale = 1.0
    max_dim = max(width, height)
    if max_dim > 1024:
        scale = 1024.0 / float(max_dim)
        width = max(1, int(math.ceil(width * scale)))
        height = max(1, int(math.ceil(height * scale)))

    poly_a = np.array(
        [[round((x - min_x) * scale), round((y - min_y) * scale)] for x, y in pts_a],
        dtype=np.int32,
    )
    poly_b = np.array(
        [[round((x - min_x) * scale), round((y - min_y) * scale)] for x, y in pts_b],
        dtype=np.int32,
    )
    mask_a = np.zeros((height, width), dtype=np.uint8)
    mask_b = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask_a, [poly_a], 1)
    cv2.fillPoly(mask_b, [poly_b], 1)
    inter = int(np.logical_and(mask_a > 0, mask_b > 0).sum())
    union = int(np.logical_or(mask_a > 0, mask_b > 0).sum())
    if union <= 0:
        return 0.0
    return float(inter / union)


def _normalize_frame_shapes(
    payload: Mapping[str, Any],
    *,
    allowed_labels: Optional[set[str]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    raw_shapes = payload.get("shapes")
    if not isinstance(raw_shapes, list):
        return grouped
    for shape in raw_shapes:
        if not isinstance(shape, Mapping):
            continue
        label = str(shape.get("label") or "").strip()
        if not label:
            continue
        if allowed_labels is not None and label not in allowed_labels:
            continue
        shape_type = str(shape.get("shape_type") or "polygon").strip().lower()
        points = _extract_points(shape)
        if not points:
            continue
        grouped[label].append(
            {
                "label": label,
                "shape_type": shape_type,
                "points": points,
                "bbox": _shape_bbox(shape_type, points),
            }
        )
    return grouped


def _match_label_shapes(
    shapes_a: Sequence[Dict[str, Any]],
    shapes_b: Sequence[Dict[str, Any]],
    *,
    keypoint_sigma_px: float,
    compute_mask_iou: bool,
) -> Tuple[
    List[float], List[float], List[float], List[float], List[float], int, int, int
]:
    """Greedily match shapes for one label on one frame and compute spatial metrics."""
    bbox_ious: List[float] = []
    mask_ious: List[float] = []
    kp_dists: List[float] = []
    kp_oks_vals: List[float] = []
    pair_agreements: List[float] = []

    candidates: List[
        Tuple[
            float,
            int,
            int,
            Optional[float],
            Optional[float],
            Optional[float],
            Optional[float],
        ]
    ] = []
    sigma = max(1e-6, float(keypoint_sigma_px))

    for i, sa in enumerate(shapes_a):
        for j, sb in enumerate(shapes_b):
            ta = sa["shape_type"]
            tb = sb["shape_type"]
            if ta in _POINT_SHAPE_TYPES and tb in _POINT_SHAPE_TYPES:
                ax, ay = sa["points"][0]
                bx, by = sb["points"][0]
                dist = math.hypot(ax - bx, ay - by)
                oks = math.exp(-(dist * dist) / (2.0 * sigma * sigma))
                candidates.append((oks, i, j, None, None, dist, oks))
            else:
                box_a = sa.get("bbox")
                box_b = sb.get("bbox")
                if box_a is None or box_b is None:
                    continue
                b_iou = _bbox_iou(box_a, box_b)
                m_iou: Optional[float] = None
                if compute_mask_iou and ta == "polygon" and tb == "polygon":
                    # Disjoint bounding boxes have strictly zero mask overlap.
                    if b_iou <= 0.0:
                        m_iou = 0.0
                    else:
                        m_iou = _polygon_mask_iou(sa["points"], sb["points"])
                score = m_iou if m_iou is not None else b_iou
                candidates.append((score, i, j, b_iou, m_iou, None, None))

    candidates.sort(key=lambda item: item[0], reverse=True)
    used_a: set[int] = set()
    used_b: set[int] = set()
    for score, i, j, b_iou, m_iou, dist, oks in candidates:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pair_agreements.append(score)
        if b_iou is not None:
            bbox_ious.append(b_iou)
        if m_iou is not None:
            mask_ious.append(m_iou)
        if dist is not None:
            kp_dists.append(dist)
        if oks is not None:
            kp_oks_vals.append(oks)

    matched = len(used_a)
    unmatched_a = len(shapes_a) - matched
    unmatched_b = len(shapes_b) - matched
    return (
        bbox_ious,
        mask_ious,
        kp_dists,
        kp_oks_vals,
        pair_agreements,
        matched,
        unmatched_a,
        unmatched_b,
    )


def _mean_or_none(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return round(float(sum(values) / len(values)), 6)


def diff_annotation_runs(
    run_a: str | Path,
    run_b: str | Path,
    *,
    iou_threshold: float = 0.5,
    keypoint_sigma_px: float = 10.0,
    top_k: int = 25,
    labels: Optional[Sequence[str]] = None,
    compute_mask_iou: bool = True,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> AnnotationDiffReport:
    """Compare two dual-storage annotation runs and rank the most divergent frames."""
    if progress_cb is not None:
        progress_cb(5, "Loading annotation run A...")
    frames_a = _load_run_frames(run_a, cancel_check=cancel_check)
    if progress_cb is not None:
        progress_cb(25, "Loading annotation run B...")
    frames_b = _load_run_frames(run_b, cancel_check=cancel_check)

    allowed_labels = (
        {str(lbl).strip() for lbl in labels if str(lbl).strip()} if labels else None
    )
    all_frames = sorted(set(frames_a.keys()) | set(frames_b.keys()))
    total_frames = len(all_frames)

    label_stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "frames_a": 0,
            "frames_b": 0,
            "matched": 0,
            "unmatched_a": 0,
            "unmatched_b": 0,
            "bbox_ious": [],
            "mask_ious": [],
            "kp_dists": [],
            "kp_oks": [],
        }
    )

    frame_summaries: List[FrameDiffSummary] = []
    all_bbox_ious: List[float] = []
    all_mask_ious: List[float] = []
    all_kp_dists: List[float] = []
    all_kp_oks: List[float] = []

    only_in_a = 0
    only_in_b = 0
    in_both = 0
    matched_frames = 0
    divergent_frames = 0

    for idx, frame in enumerate(all_frames, start=1):
        if cancel_check is not None and cancel_check():
            break
        if progress_cb is not None and (
            idx == 1 or idx % 50 == 0 or idx == total_frames
        ):
            pct = 30 + int((idx / max(1, total_frames)) * 65)
            progress_cb(pct, f"Comparing frame {frame} ({idx}/{total_frames})...")

        in_a = frame in frames_a
        in_b = frame in frames_b
        grouped_a = (
            _normalize_frame_shapes(frames_a[frame], allowed_labels=allowed_labels)
            if in_a
            else {}
        )
        grouped_b = (
            _normalize_frame_shapes(frames_b[frame], allowed_labels=allowed_labels)
            if in_b
            else {}
        )
        count_a = sum(len(v) for v in grouped_a.values())
        count_b = sum(len(v) for v in grouped_b.values())

        for lbl, items in grouped_a.items():
            label_stats[lbl]["frames_a"] += 1
            if not in_b:
                label_stats[lbl]["unmatched_a"] += len(items)
        for lbl, items in grouped_b.items():
            label_stats[lbl]["frames_b"] += 1
            if not in_a:
                label_stats[lbl]["unmatched_b"] += len(items)

        if in_a and not in_b:
            only_in_a += 1
            div = 1.0 if count_a > 0 else 0.0
            if div > 0.0:
                divergent_frames += 1
            else:
                matched_frames += 1
            frame_summaries.append(
                FrameDiffSummary(
                    frame=frame,
                    status="only_in_a",
                    shapes_a=count_a,
                    shapes_b=0,
                    missing_labels=sorted(grouped_a.keys()),
                    divergence_score=div,
                )
            )
            continue

        if in_b and not in_a:
            only_in_b += 1
            div = 1.0 if count_b > 0 else 0.0
            if div > 0.0:
                divergent_frames += 1
            else:
                matched_frames += 1
            frame_summaries.append(
                FrameDiffSummary(
                    frame=frame,
                    status="only_in_b",
                    shapes_a=0,
                    shapes_b=count_b,
                    extra_labels=sorted(grouped_b.keys()),
                    divergence_score=div,
                )
            )
            continue

        in_both += 1
        frame_labels = sorted(set(grouped_a.keys()) | set(grouped_b.keys()))
        f_bbox_ious: List[float] = []
        f_mask_ious: List[float] = []
        f_kp_dists: List[float] = []
        f_kp_oks: List[float] = []
        f_agreements: List[float] = []
        f_matched = 0
        f_unmatched = 0
        missing_labels: List[str] = []
        extra_labels: List[str] = []

        for lbl in frame_labels:
            sa = grouped_a.get(lbl, [])
            sb = grouped_b.get(lbl, [])
            if sa and not sb:
                missing_labels.append(lbl)
                f_unmatched += len(sa)
                label_stats[lbl]["unmatched_a"] += len(sa)
                continue
            if sb and not sa:
                extra_labels.append(lbl)
                f_unmatched += len(sb)
                label_stats[lbl]["unmatched_b"] += len(sb)
                continue
            (
                b_ious,
                m_ious,
                k_dists,
                k_oks,
                p_agreements,
                matched,
                unmatched_a,
                unmatched_b,
            ) = _match_label_shapes(
                sa,
                sb,
                keypoint_sigma_px=keypoint_sigma_px,
                compute_mask_iou=compute_mask_iou,
            )
            f_matched += matched
            f_unmatched += unmatched_a + unmatched_b
            f_bbox_ious.extend(b_ious)
            f_mask_ious.extend(m_ious)
            f_kp_dists.extend(k_dists)
            f_kp_oks.extend(k_oks)
            f_agreements.extend(p_agreements)

            st = label_stats[lbl]
            st["matched"] += matched
            st["unmatched_a"] += unmatched_a
            st["unmatched_b"] += unmatched_b
            st["bbox_ious"].extend(b_ious)
            st["mask_ious"].extend(m_ious)
            st["kp_dists"].extend(k_dists)
            st["kp_oks"].extend(k_oks)

        all_bbox_ious.extend(f_bbox_ious)
        all_mask_ious.extend(f_mask_ious)
        all_kp_dists.extend(f_kp_dists)
        all_kp_oks.extend(f_kp_oks)

        total_slots = f_matched + f_unmatched
        if total_slots == 0:
            divergence = 0.0
        else:
            unmatched_ratio = float(f_unmatched) / float(total_slots)
            spatial_penalty = (
                1.0 - (sum(f_agreements) / len(f_agreements)) if f_agreements else 0.0
            )
            divergence = round(
                min(1.0, max(0.0, 0.5 * unmatched_ratio + 0.5 * spatial_penalty)),
                6,
            )

        is_divergent = bool(
            missing_labels
            or extra_labels
            or f_unmatched > 0
            or any(score < float(iou_threshold) for score in f_agreements)
        )
        if is_divergent:
            divergent_frames += 1
            status = "divergent"
        else:
            matched_frames += 1
            status = "matched"

        frame_summaries.append(
            FrameDiffSummary(
                frame=frame,
                status=status,
                shapes_a=count_a,
                shapes_b=count_b,
                missing_labels=missing_labels,
                extra_labels=extra_labels,
                mean_bbox_iou=_mean_or_none(f_bbox_ious),
                mean_mask_iou=_mean_or_none(f_mask_ious),
                mean_keypoint_distance_px=_mean_or_none(f_kp_dists),
                mean_keypoint_oks=_mean_or_none(f_kp_oks),
                divergence_score=divergence,
            )
        )

    per_label = [
        LabelDiffMetrics(
            label=lbl,
            frames_in_a=int(st["frames_a"]),
            frames_in_b=int(st["frames_b"]),
            matched_pairs=int(st["matched"]),
            unmatched_in_a=int(st["unmatched_a"]),
            unmatched_in_b=int(st["unmatched_b"]),
            mean_bbox_iou=_mean_or_none(st["bbox_ious"]),
            mean_mask_iou=_mean_or_none(st["mask_ious"]),
            mean_keypoint_distance_px=_mean_or_none(st["kp_dists"]),
            mean_keypoint_oks=_mean_or_none(st["kp_oks"]),
        )
        for lbl, st in sorted(label_stats.items())
    ]

    ranked = sorted(
        (row for row in frame_summaries if row.divergence_score > 0.0),
        key=lambda row: (-row.divergence_score, row.frame),
    )
    limit = max(0, int(top_k))
    top_divergent = ranked[:limit] if limit > 0 else []

    cancelled = bool(cancel_check is not None and cancel_check())
    summary: Dict[str, Any] = {
        "frames_in_a": len(frames_a),
        "frames_in_b": len(frames_b),
        "total_union_frames": total_frames,
        "frames_in_both": in_both,
        "frames_only_in_a": only_in_a,
        "frames_only_in_b": only_in_b,
        "matched_frames": matched_frames,
        "divergent_frames": divergent_frames,
        "mean_bbox_iou": _mean_or_none(all_bbox_ious),
        "mean_mask_iou": _mean_or_none(all_mask_ious),
        "mean_keypoint_distance_px": _mean_or_none(all_kp_dists),
        "mean_keypoint_oks": _mean_or_none(all_kp_oks),
        "label_count": len(per_label),
        "cancelled": cancelled,
    }
    if progress_cb is not None:
        progress_cb(100, f"Compared {total_frames} frame(s).")

    return AnnotationDiffReport(
        run_a=str(Path(run_a).expanduser()),
        run_b=str(Path(run_b).expanduser()),
        iou_threshold=float(iou_threshold),
        summary=summary,
        per_label=per_label,
        top_divergent_frames=top_divergent,
    )


def write_diff_review_csv(
    report: AnnotationDiffReport, output_path: str | Path
) -> Path:
    """Write ``top_divergent_frames`` as a review-queue CSV atomically."""
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "frame",
            "status",
            "divergence_score",
            "shapes_a",
            "shapes_b",
            "mean_bbox_iou",
            "mean_mask_iou",
            "mean_keypoint_distance_px",
            "mean_keypoint_oks",
            "missing_labels",
            "extra_labels",
        ]
    )
    for row in report.top_divergent_frames:
        writer.writerow(
            [
                row.frame,
                row.status,
                row.divergence_score,
                row.shapes_a,
                row.shapes_b,
                "" if row.mean_bbox_iou is None else row.mean_bbox_iou,
                "" if row.mean_mask_iou is None else row.mean_mask_iou,
                (
                    ""
                    if row.mean_keypoint_distance_px is None
                    else row.mean_keypoint_distance_px
                ),
                "" if row.mean_keypoint_oks is None else row.mean_keypoint_oks,
                ";".join(row.missing_labels),
                ";".join(row.extra_labels),
            ]
        )
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out, buf.getvalue())
    return out


def _fmt_html_metric(value: Optional[float], *, digits: int = 3) -> str:
    if value is None:
        return "&mdash;"
    return f"{float(value):.{digits}f}"


def write_diff_report_html(
    report: AnnotationDiffReport, output_path: str | Path
) -> Path:
    """Write a self-contained offline HTML report for an ``AnnotationDiffReport``."""
    s = report.summary
    esc = html.escape
    label_rows = "\n".join(
        f"<tr><td>{esc(row.label)}</td>"
        f"<td>{row.frames_in_a} / {row.frames_in_b}</td>"
        f"<td>{row.matched_pairs}</td>"
        f"<td>{row.unmatched_in_a} / {row.unmatched_in_b}</td>"
        f"<td>{_fmt_html_metric(row.mean_bbox_iou)}</td>"
        f"<td>{_fmt_html_metric(row.mean_mask_iou)}</td>"
        f"<td>{_fmt_html_metric(row.mean_keypoint_distance_px, digits=2)}</td>"
        f"<td>{_fmt_html_metric(row.mean_keypoint_oks)}</td></tr>"
        for row in report.per_label
    )
    frame_rows = "\n".join(
        f"<tr><td>{row.frame}</td>"
        f"<td><span class='badge {esc(row.status)}'>{esc(row.status)}</span></td>"
        f"<td>{row.divergence_score:.3f}</td>"
        f"<td>{row.shapes_a} / {row.shapes_b}</td>"
        f"<td>{_fmt_html_metric(row.mean_bbox_iou)}</td>"
        f"<td>{_fmt_html_metric(row.mean_mask_iou)}</td>"
        f"<td>{_fmt_html_metric(row.mean_keypoint_distance_px, digits=2)}</td>"
        f"<td>{esc(', '.join(row.missing_labels) or '-')}</td>"
        f"<td>{esc(', '.join(row.extra_labels) or '-')}</td></tr>"
        for row in report.top_divergent_frames
    )
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Annolid Annotation Diff Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; color: #1f2937; background: #f9fafb; }}
  h1, h2 {{ color: #111827; }}
  .meta {{ font-size: 0.92rem; color: #4b5563; margin-bottom: 16px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px; }}
  .card .k {{ font-size: 0.78rem; color: #6b7280; text-transform: uppercase; }}
  .card .v {{ font-size: 1.3rem; font-weight: 600; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e5e7eb; margin-bottom: 24px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e5e7eb; font-size: 0.9rem; }}
  th {{ background: #f3f4f6; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.78rem; background: #e5e7eb; }}
  .badge.divergent {{ background: #fee2e2; color: #991b1b; }}
  .badge.only_in_a, .badge.only_in_b {{ background: #fef3c7; color: #92400e; }}
</style>
</head>
<body>
  <h1>Annolid Annotation Diff Report</h1>
  <div class="meta">
    <div><strong>Run A (Baseline):</strong> <code>{esc(report.run_a)}</code></div>
    <div><strong>Run B (Candidate):</strong> <code>{esc(report.run_b)}</code></div>
    <div><strong>IoU Threshold:</strong> {report.iou_threshold:.2f}</div>
  </div>
  <div class="cards">
    <div class="card"><div class="k">Frames A / B</div><div class="v">{s.get("frames_in_a", 0)} / {s.get("frames_in_b", 0)}</div></div>
    <div class="card"><div class="k">Matched Frames</div><div class="v">{s.get("matched_frames", 0)}</div></div>
    <div class="card"><div class="k">Divergent Frames</div><div class="v">{s.get("divergent_frames", 0)}</div></div>
    <div class="card"><div class="k">Mean BBox IoU</div><div class="v">{_fmt_html_metric(s.get("mean_bbox_iou"))}</div></div>
    <div class="card"><div class="k">Mean Mask IoU</div><div class="v">{_fmt_html_metric(s.get("mean_mask_iou"))}</div></div>
    <div class="card"><div class="k">Mean KP OKS</div><div class="v">{_fmt_html_metric(s.get("mean_keypoint_oks"))}</div></div>
  </div>
  <h2>Per-Label Agreement ({len(report.per_label)})</h2>
  <table>
    <thead><tr><th>Label</th><th>Frames A/B</th><th>Matched</th><th>Unmatched A/B</th><th>BBox IoU</th><th>Mask IoU</th><th>KP Dist (px)</th><th>KP OKS</th></tr></thead>
    <tbody>{label_rows or "<tr><td colspan='8'>No labels found.</td></tr>"}</tbody>
  </table>
  <h2>Top Divergent Frames ({len(report.top_divergent_frames)})</h2>
  <table>
    <thead><tr><th>Frame</th><th>Status</th><th>Divergence</th><th>Shapes A/B</th><th>BBox IoU</th><th>Mask IoU</th><th>KP Dist (px)</th><th>Missing Labels</th><th>Extra Labels</th></tr></thead>
    <tbody>{frame_rows or "<tr><td colspan='9'>No divergent frames found.</td></tr>"}</tbody>
  </table>
</body>
</html>
"""
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out, doc)
    return out


@dataclass
class MaterializeResult:
    """Outcome summary for lossless dual-storage NDJSON <-> per-frame JSON sync."""

    direction: str
    source_path: str
    output_path: str
    dry_run: bool
    frames_seen: int = 0
    frames_written: int = 0
    frames_skipped: int = 0
    backup_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _resolve_store_for_materialize(source: Path) -> Path:
    if source.is_file() and (
        source.name.endswith(STORE_SUFFIX) or source.suffix.lower() == ".ndjson"
    ):
        return source
    if source.is_dir():
        canonical = source / f"{source.name}{STORE_SUFFIX}"
        if canonical.is_file():
            return canonical
        stores = discover_annotation_stores(source, recursive=False)
        if stores:
            return stores[0]
    raise FileNotFoundError(f"No *_annotations.ndjson store found at {source}.")


def materialize_annotation_store(
    source: str | Path,
    *,
    direction: str = "to-json",
    output_path: Optional[str | Path] = None,
    overwrite: bool = False,
    dry_run: bool = False,
    backup: bool = True,
    sort_by_frame: bool = True,
    frames: Optional[Sequence[int]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> MaterializeResult:
    """Losslessly sync between ``*_annotations.ndjson`` and per-frame LabelMe ``.json`` files."""
    mode = str(direction or "to-json").strip().lower()
    if mode not in {"to-json", "to-ndjson"}:
        raise ValueError(
            f"Unsupported materialize direction {direction!r}; expected 'to-json' or 'to-ndjson'."
        )
    src = Path(source).expanduser()
    if not src.exists():
        raise FileNotFoundError(f"Source path does not exist: {src}")
    frame_filter = {int(f) for f in frames} if frames is not None else None

    if mode == "to-json":
        store_path = _resolve_store_for_materialize(src)
        out_dir = (
            Path(output_path).expanduser()
            if output_path is not None
            else store_path.parent
        )
        prefix = store_path.name
        if prefix.endswith(STORE_SUFFIX):
            prefix = prefix[: -len(STORE_SUFFIX)]
        elif prefix.endswith(".ndjson"):
            prefix = prefix[: -len(".ndjson")]
        prefix = prefix or out_dir.name

        store = AnnotationStore(store_path)
        records = store.iter_records()
        items = list(records.items()) if isinstance(records, Mapping) else list(records)
        ordered: List[Tuple[int, Dict[str, Any]]] = []
        for frame_key, payload in items:
            try:
                fnum = int(frame_key)
            except (TypeError, ValueError):
                continue
            if frame_filter is not None and fnum not in frame_filter:
                continue
            if isinstance(payload, dict):
                ordered.append((fnum, payload))
        if sort_by_frame:
            ordered.sort(key=lambda pair: pair[0])

        written = 0
        skipped = 0
        total = len(ordered)
        if not dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
        for idx, (fnum, payload) in enumerate(ordered, start=1):
            if cancel_check is not None and cancel_check():
                break
            if progress_cb is not None and (idx == 1 or idx % 50 == 0 or idx == total):
                progress_cb(
                    int((idx / max(1, total)) * 100),
                    f"Materializing frame {fnum} ({idx}/{total})...",
                )
            dest_file = out_dir / f"{prefix}_{fnum:09d}.json"
            if dest_file.exists() and not overwrite:
                skipped += 1
                continue
            if not dry_run:
                out_payload = dict(payload)
                other_data = out_payload.pop("otherData", None)
                if isinstance(other_data, Mapping):
                    for k, v in other_data.items():
                        out_payload.setdefault(k, v)
                atomic_write_json(dest_file, out_payload)
            written += 1
        if progress_cb is not None:
            progress_cb(100, f"Materialized {written} JSON frame(s).")
        return MaterializeResult(
            direction="to-json",
            source_path=str(store_path),
            output_path=str(out_dir),
            dry_run=dry_run,
            frames_seen=len(ordered),
            frames_written=written,
            frames_skipped=skipped,
        )

    # direction == "to-ndjson"
    if not src.is_dir():
        raise ValueError(
            "direction='to-ndjson' requires a directory of per-frame JSON files."
        )
    if output_path is not None:
        out = Path(output_path).expanduser()
        if out.suffix.lower() == ".ndjson" or out.name.endswith(STORE_SUFFIX):
            target_store = out
        else:
            target_store = out / f"{out.name or src.name}{STORE_SUFFIX}"
    else:
        target_store = src / f"{src.name}{STORE_SUFFIX}"

    from annolid.datasets.labelme_collection import is_non_labelme_json

    disk_frames: Dict[int, Dict[str, Any]] = {}
    for json_path in sorted(src.glob("*.json")):
        if cancel_check is not None and cancel_check():
            break
        if (
            json_path.name.endswith(".idx.json")
            or is_non_labelme_json(json_path)
            or json_path.name
            in {
                "project.annolid.json",
                "manifest.json",
                "metadata.json",
                "config.json",
            }
        ):
            continue
        fnum = AnnotationStore.frame_number_from_path(json_path)
        if fnum is None:
            continue
        if frame_filter is not None and int(fnum) not in frame_filter:
            continue
        try:
            raw = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict):
            continue
        if isinstance(raw.get("annotation_store"), str) and "frame" in raw:
            continue
        if not isinstance(raw.get("shapes"), list):
            continue
        disk_frames[int(fnum)] = raw

    existing_frames: set[int] = set()
    if target_store.is_file():
        existing_store = AnnotationStore(target_store)
        existing_records = existing_store.iter_records()
        existing_keys = (
            existing_records.keys()
            if isinstance(existing_records, Mapping)
            else (k for k, _ in existing_records)
        )
        for k in existing_keys:
            try:
                existing_frames.add(int(k))
            except (TypeError, ValueError):
                continue

    to_write: List[Tuple[int, Dict[str, Any]]] = []
    skipped = 0
    for fnum in sorted(disk_frames.keys()):
        if fnum in existing_frames and not overwrite:
            skipped += 1
            continue
        to_write.append((fnum, disk_frames[fnum]))

    backup_path: Optional[Path] = None
    written_count = len(to_write) if dry_run else 0
    if not dry_run and to_write:
        target_store.parent.mkdir(parents=True, exist_ok=True)
        store_existed = target_store.is_file()
        if backup and store_existed:
            backup_path = _create_timestamped_backup(target_store)
        store = AnnotationStore(target_store)
        total = len(to_write)
        cancelled_write = False
        with AnnotationStore.write_session(target_store, auto_compact=False):
            for idx, (fnum, payload) in enumerate(to_write, start=1):
                if cancel_check is not None and cancel_check():
                    cancelled_write = True
                    break
                if progress_cb is not None and (
                    idx == 1 or idx % 50 == 0 or idx == total
                ):
                    progress_cb(
                        int((idx / max(1, total)) * 90),
                        f"Writing frame {fnum} to NDJSON ({idx}/{total})...",
                    )
                store.put_frame(fnum, payload)
                written_count += 1
        AnnotationStore.flush_active_buffers(target_store)
        # Skip compaction if cancelled or if freshly created in sorted order.
        if sort_by_frame and not cancelled_write and store_existed:
            store.compact(
                min_redundant_lines=0,
                min_redundant_ratio=0.0,
                sort_by_frame=True,
            )
    if progress_cb is not None:
        progress_cb(100, f"Synced {written_count} frame(s) into NDJSON store.")
    return MaterializeResult(
        direction="to-ndjson",
        source_path=str(src),
        output_path=str(target_store),
        dry_run=dry_run,
        frames_seen=len(disk_frames),
        frames_written=written_count,
        frames_skipped=skipped,
        backup_path=str(backup_path) if backup_path is not None else None,
    )


def format_materialize_result(result: MaterializeResult) -> str:
    tag = "DRY-RUN" if result.dry_run else "MATERIALIZED"
    lines = [
        f"[{tag}] {result.direction}: {result.source_path} -> {result.output_path}",
        f"Frames: seen={result.frames_seen}, written={result.frames_written}, skipped={result.frames_skipped}",
    ]
    if result.backup_path:
        lines.append(f"Backup: {result.backup_path}")
    return "\n".join(lines)


@dataclass
class MergeConflict:
    """Single overlapping-frame conflict encountered during multi-annotator merge."""

    frame: int
    shapes_a: int
    shapes_b: int
    resolution: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MergeResult:
    """Summary of merging two dual-storage annotation runs."""

    run_a: str
    run_b: str
    output_path: str
    strategy: str
    output_format: str
    dry_run: bool
    frames_in_a: int = 0
    frames_in_b: int = 0
    frames_only_a: int = 0
    frames_only_b: int = 0
    frames_overlapping: int = 0
    frames_conflicted: int = 0
    frames_written: int = 0
    backup_path: Optional[str] = None
    conflicts: List[MergeConflict] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_a": self.run_a,
            "run_b": self.run_b,
            "output_path": self.output_path,
            "strategy": self.strategy,
            "output_format": self.output_format,
            "dry_run": self.dry_run,
            "frames_in_a": self.frames_in_a,
            "frames_in_b": self.frames_in_b,
            "frames_only_a": self.frames_only_a,
            "frames_only_b": self.frames_only_b,
            "frames_overlapping": self.frames_overlapping,
            "frames_conflicted": self.frames_conflicted,
            "frames_written": self.frames_written,
            "backup_path": self.backup_path,
            "conflicts": [c.to_dict() for c in self.conflicts],
        }


def _canonical_json_token(value: Any) -> str:
    if value is None:
        return ""
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        return repr(value)


def _merge_shape_signature(shape: Mapping[str, Any]) -> Tuple[Any, ...]:
    label = str(shape.get("label") or "").strip()
    shape_type = str(shape.get("shape_type") or "polygon").strip().lower()
    group_id = shape.get("group_id")
    pts = tuple((round(x, 3), round(y, 3)) for x, y in _extract_points(shape))
    point_labels_raw = shape.get("point_labels")
    point_labels = tuple(point_labels_raw) if isinstance(point_labels_raw, list) else ()
    flags_tok = (
        _canonical_json_token(shape.get("flags"))
        if isinstance(shape.get("flags"), Mapping) and shape.get("flags")
        else ""
    )
    mask_tok = _canonical_json_token(shape.get("mask"))
    description = str(shape.get("description") or "")
    return (
        label,
        shape_type,
        group_id,
        pts,
        point_labels,
        flags_tok,
        mask_tok,
        description,
    )


def _filter_payload_shapes(
    payload: Mapping[str, Any], allowed_labels: Optional[set[str]]
) -> Dict[str, Any]:
    copied = dict(payload)
    raw_shapes = payload.get("shapes")
    if not isinstance(raw_shapes, list):
        copied["shapes"] = []
        return copied
    if allowed_labels is None:
        copied["shapes"] = [dict(s) for s in raw_shapes if isinstance(s, Mapping)]
    else:
        copied["shapes"] = [
            dict(s)
            for s in raw_shapes
            if isinstance(s, Mapping)
            and str(s.get("label") or "").strip() in allowed_labels
        ]
    return copied


def merge_annotation_runs(
    run_a: str | Path,
    run_b: str | Path,
    output_path: str | Path,
    *,
    strategy: str = "prefer-a",
    output_format: str = "auto",
    labels: Optional[Sequence[str]] = None,
    dry_run: bool = False,
    backup: bool = True,
    max_conflicts: int = 200,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> MergeResult:
    """Merge two dual-storage annotation runs with explicit conflict resolution."""
    merge_strategy = str(strategy or "prefer-a").strip().lower()
    if merge_strategy not in {"prefer-a", "prefer-b", "union"}:
        raise ValueError(
            f"Unsupported merge strategy {strategy!r}; expected 'prefer-a', 'prefer-b', or 'union'."
        )
    out = Path(output_path).expanduser()
    fmt = str(output_format or "auto").strip().lower()
    if fmt == "auto":
        fmt = "ndjson"
    if fmt not in {"ndjson", "json"}:
        raise ValueError(
            f"Unsupported output_format {output_format!r}; expected 'ndjson' or 'json'."
        )

    if progress_cb is not None:
        progress_cb(10, "Loading run A annotations...")
    frames_a = _load_run_frames(run_a, cancel_check=cancel_check)
    if progress_cb is not None:
        progress_cb(30, "Loading run B annotations...")
    frames_b = _load_run_frames(run_b, cancel_check=cancel_check)

    allowed_labels = (
        {str(lbl).strip() for lbl in labels if str(lbl).strip()} if labels else None
    )
    all_frames = sorted(set(frames_a.keys()) | set(frames_b.keys()))
    merged_frames: Dict[int, Dict[str, Any]] = {}
    conflicts: List[MergeConflict] = []
    only_a = 0
    only_b = 0
    overlapping = 0
    conflicted = 0

    for frame in all_frames:
        if cancel_check is not None and cancel_check():
            break
        in_a = frame in frames_a
        in_b = frame in frames_b
        if in_a and not in_b:
            only_a += 1
            merged_frames[frame] = _filter_payload_shapes(
                frames_a[frame], allowed_labels
            )
            continue
        if in_b and not in_a:
            only_b += 1
            merged_frames[frame] = _filter_payload_shapes(
                frames_b[frame], allowed_labels
            )
            continue

        overlapping += 1
        pa = _filter_payload_shapes(frames_a[frame], allowed_labels)
        pb = _filter_payload_shapes(frames_b[frame], allowed_labels)
        sigs_a = {_merge_shape_signature(s) for s in pa["shapes"]}
        sigs_b = {_merge_shape_signature(s) for s in pb["shapes"]}
        differs = sigs_a != sigs_b
        if differs:
            conflicted += 1
            if len(conflicts) < max(1, int(max_conflicts)):
                conflicts.append(
                    MergeConflict(
                        frame=frame,
                        shapes_a=len(pa["shapes"]),
                        shapes_b=len(pb["shapes"]),
                        resolution=merge_strategy,
                    )
                )
        if merge_strategy == "prefer-a":
            merged_frames[frame] = pa
        elif merge_strategy == "prefer-b":
            merged_frames[frame] = pb
        else:
            combined = dict(pa)
            # Merge frame-level flags and otherData with run A taking precedence on key collision.
            if isinstance(pb.get("flags"), Mapping):
                merged_flags = dict(pb["flags"])
                if isinstance(pa.get("flags"), Mapping):
                    merged_flags.update(pa["flags"])
                combined["flags"] = merged_flags
            if isinstance(pb.get("otherData"), Mapping):
                merged_other = dict(pb["otherData"])
                if isinstance(pa.get("otherData"), Mapping):
                    merged_other.update(pa["otherData"])
                combined["otherData"] = merged_other
            seen = set(sigs_a)
            merged_shapes = list(pa["shapes"])
            for shp in pb["shapes"]:
                sig = _merge_shape_signature(shp)
                if sig not in seen:
                    seen.add(sig)
                    merged_shapes.append(shp)
            combined["shapes"] = merged_shapes
            merged_frames[frame] = combined

    if fmt == "ndjson":
        target_path = (
            out
            if (out.suffix.lower() == ".ndjson" or out.name.endswith(STORE_SUFFIX))
            else out / f"{out.name or 'merged'}{STORE_SUFFIX}"
        )
    else:
        target_path = out

    backup_path: Optional[Path] = None
    written = len(merged_frames) if dry_run else 0
    if not dry_run:
        if fmt == "ndjson":
            import uuid

            target_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_store_path = target_path.with_name(
                f".{target_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            )
            cancelled = False
            staged_count = 0
            try:
                tmp_store = AnnotationStore(tmp_store_path)
                total = len(merged_frames)
                with AnnotationStore.write_session(tmp_store_path, auto_compact=False):
                    for idx, (fnum, payload) in enumerate(
                        sorted(merged_frames.items()), start=1
                    ):
                        if cancel_check is not None and cancel_check():
                            cancelled = True
                            break
                        if progress_cb is not None and (
                            idx == 1 or idx % 50 == 0 or idx == total
                        ):
                            progress_cb(
                                40 + int((idx / max(1, total)) * 55),
                                f"Writing merged frame {fnum} ({idx}/{total})...",
                            )
                        tmp_store.put_frame(fnum, payload)
                        staged_count += 1
                AnnotationStore.flush_active_buffers(tmp_store_path)
                if not cancelled:
                    if not tmp_store_path.exists():
                        tmp_store_path.write_bytes(b"")
                    try:
                        with tmp_store_path.open("rb+") as sync_fh:
                            os.fsync(sync_fh.fileno())
                    except OSError:
                        logger.debug(
                            "fsync unavailable for %s", tmp_store_path, exc_info=True
                        )
                    target_store = AnnotationStore(target_path)
                    AnnotationStore.flush_active_buffers(target_path)
                    with target_store._store_write_lock():
                        if backup and target_path.is_file():
                            backup_path = _create_timestamped_backup(target_path)
                        try:
                            if target_path.is_file():
                                os.chmod(
                                    tmp_store_path, target_path.stat().st_mode & 0o777
                                )
                        except OSError:
                            pass
                        os.replace(tmp_store_path, target_path)
                        AnnotationStore.invalidate_cache(target_path)
                    target_store.prewarm_index()
                    written = staged_count
            finally:
                if tmp_store_path.exists():
                    try:
                        tmp_store_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                tmp_idx = tmp_store_path.with_name(f"{tmp_store_path.name}.idx.json")
                if tmp_idx.exists():
                    try:
                        tmp_idx.unlink(missing_ok=True)
                    except OSError:
                        pass
        else:
            target_path.mkdir(parents=True, exist_ok=True)
            prefix = target_path.name or "frame"
            total = len(merged_frames)
            for idx, (fnum, payload) in enumerate(
                sorted(merged_frames.items()), start=1
            ):
                if cancel_check is not None and cancel_check():
                    break
                if progress_cb is not None and (
                    idx == 1 or idx % 50 == 0 or idx == total
                ):
                    progress_cb(
                        40 + int((idx / max(1, total)) * 55),
                        f"Writing merged JSON frame {fnum} ({idx}/{total})...",
                    )
                out_payload = dict(payload)
                other_data = out_payload.pop("otherData", None)
                if isinstance(other_data, Mapping):
                    for k, v in other_data.items():
                        out_payload.setdefault(k, v)
                atomic_write_json(
                    target_path / f"{prefix}_{fnum:09d}.json", out_payload
                )
                written += 1

    if progress_cb is not None:
        progress_cb(100, f"Merged {written} frame(s) ({conflicted} conflict(s)).")

    return MergeResult(
        run_a=str(Path(run_a).expanduser()),
        run_b=str(Path(run_b).expanduser()),
        output_path=str(target_path),
        strategy=merge_strategy,
        output_format=fmt,
        dry_run=dry_run,
        frames_in_a=len(frames_a),
        frames_in_b=len(frames_b),
        frames_only_a=only_a,
        frames_only_b=only_b,
        frames_overlapping=overlapping,
        frames_conflicted=conflicted,
        frames_written=written,
        backup_path=str(backup_path) if backup_path is not None else None,
        conflicts=conflicts,
    )


def format_merge_result(result: MergeResult) -> str:
    tag = "DRY-RUN" if result.dry_run else "MERGED"
    lines = [
        f"[{tag}] ({result.strategy}, {result.output_format}) {result.run_a} + {result.run_b} -> {result.output_path}",
        (
            f"Frames: A={result.frames_in_a}, B={result.frames_in_b}, "
            f"only_A={result.frames_only_a}, only_B={result.frames_only_b}, "
            f"overlap={result.frames_overlapping}, conflicts={result.frames_conflicted}, "
            f"total_merged={result.frames_written}"
        ),
    ]
    if result.backup_path:
        lines.append(f"Backup: {result.backup_path}")
    return "\n".join(lines)


def format_compaction_results(results: Sequence[CompactionResult]) -> str:
    """Format compaction outcomes as a concise human-readable report."""
    if not results:
        return "No *_annotations.ndjson stores found."
    lines: List[str] = []
    total_saved = 0
    total_removed = 0
    for item in results:
        total_saved += item.bytes_saved
        total_removed += item.redundant_lines_removed
        tag = (
            "DRY-RUN" if item.dry_run else ("COMPACTED" if item.rewritten else "CLEAN")
        )
        lines.append(
            f"[{tag}] {item.store_path}: {item.total_lines_before} -> {item.unique_frames_after} lines "
            f"(removed={item.redundant_lines_removed}, corrupt_skipped={item.corrupt_lines_skipped}, "
            f"saved={item.bytes_saved} B)"
        )
        if item.backup_path:
            lines.append(f"  backup: {item.backup_path}")
    lines.append(
        f"Total: {len(results)} store(s), {total_removed} redundant line(s) removed, {total_saved} bytes saved."
    )
    return "\n".join(lines)


def format_annotation_diff_report(report: AnnotationDiffReport) -> str:
    """Format an AnnotationDiffReport as a concise human-readable table."""
    s = report.summary
    lines = [
        f"Annotation Diff: {report.run_a}  vs  {report.run_b}",
        (
            f"Frames: A={s['frames_in_a']}, B={s['frames_in_b']}, "
            f"both={s['frames_in_both']}, only_A={s['frames_only_in_a']}, "
            f"only_B={s['frames_only_in_b']}, matched={s['matched_frames']}, "
            f"divergent={s['divergent_frames']}"
        ),
        (
            f"Agreement: mean_bbox_iou={s['mean_bbox_iou']}, "
            f"mean_mask_iou={s['mean_mask_iou']}, "
            f"mean_kp_dist_px={s['mean_keypoint_distance_px']}, "
            f"mean_kp_oks={s['mean_keypoint_oks']}"
        ),
    ]
    if report.per_label:
        lines.append("Per-label summary:")
        for row in report.per_label:
            lines.append(
                f"  - {row.label}: frames=({row.frames_in_a}/{row.frames_in_b}), "
                f"matched={row.matched_pairs}, unmatched=({row.unmatched_in_a}/{row.unmatched_in_b}), "
                f"bbox_iou={row.mean_bbox_iou}, mask_iou={row.mean_mask_iou}, "
                f"kp_oks={row.mean_keypoint_oks}"
            )
    if report.top_divergent_frames:
        lines.append(
            f"Top divergent frames (showing {len(report.top_divergent_frames)}):"
        )
        for row in report.top_divergent_frames[:15]:
            lines.append(
                f"  - frame {row.frame:6d} [{row.status}] score={row.divergence_score:.3f} "
                f"shapes=({row.shapes_a} vs {row.shapes_b}) bbox_iou={row.mean_bbox_iou}"
            )
    return "\n".join(lines)
