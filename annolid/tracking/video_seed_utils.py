"""Shared video seed resolution, mask lookup, and progress helpers for keypoint trackers."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple

import numpy as np

from annolid.utils.annotation_store import AnnotationStore
from annolid.utils.cancellation import is_stop_requested
from annolid.utils.files import (
    find_manual_labeled_json_files,
    get_frame_number_from_json,
)
from annolid.utils.logger import logger

if TYPE_CHECKING:
    from annolid.tracking.annotation_adapter import AnnotationAdapter
    from annolid.tracking.domain import InstanceRegistry, MaskResult

__all__ = [
    "apply_fallback_masks_to_registry",
    "apply_mask_results_to_registry",
    "collect_manual_annotation_frames",
    "find_latest_tracked_frame_before",
    "is_processor_stop_requested",
    "mask_lookup_from_registry",
    "normalize_tracking_frame_range",
    "release_video_loader",
    "report_processor_progress",
    "resolve_video_fps",
    "safe_load_frame",
    "snapshot_cutie_masks",
]


def normalize_tracking_frame_range(
    *,
    initial_frame: int,
    start_frame: Optional[int],
    end_frame: Optional[int],
    step: int,
    total_frames: int,
) -> Tuple[int, int, int]:
    """Normalize ``(start_frame, end_frame, step)`` against video bounds and seed frame."""
    max_frame = max(0, int(total_frames) - 1)
    resolved_start = (
        int(initial_frame)
        if start_frame is None
        else max(int(initial_frame), int(start_frame))
    )
    resolved_start = max(0, min(resolved_start, max_frame))
    resolved_end = (
        max_frame if end_frame is None or int(end_frame) < 0 else int(end_frame)
    )
    resolved_end = min(resolved_end, max_frame)
    if resolved_start > resolved_end:
        resolved_end = resolved_start
    resolved_step = max(1, abs(int(step)))
    return resolved_start, resolved_end, resolved_step


def collect_manual_annotation_frames(
    video_result_folder: Path,
    *,
    start_frame: int,
    end_frame: int,
) -> Dict[int, Path]:
    """Return manual PNG+JSON seed paths within ``[start_frame, end_frame]``."""
    manual_files = find_manual_labeled_json_files(str(video_result_folder))
    mapping: Dict[int, Path] = {}
    for filename in manual_files:
        try:
            frame_idx = int(get_frame_number_from_json(filename))
        except (ValueError, IndexError):
            logger.warning(
                "Skipping manual annotation with unexpected name: %s",
                filename,
            )
            continue
        if frame_idx < int(start_frame) or frame_idx > int(end_frame):
            continue
        mapping[frame_idx] = video_result_folder / filename
    return mapping


def find_latest_tracked_frame_before(
    video_result_folder: Path,
    *,
    target_frame: int,
    min_frame: int,
) -> Optional[Tuple[int, Path]]:
    """Find the most recent persisted frame strictly between ``min_frame`` and ``target_frame``.

    Checks both the NDJSON ``AnnotationStore`` sidecar (when ``persist_json=False``)
    and per-frame LabelMe JSON files on disk so resuming tracking at ``target_frame``
    maintains frame-to-frame optical flow, Cutie memory, and motion continuity instead
    of jumping directly from an old manual seed at ``min_frame``.
    """
    upper = int(target_frame)
    lower = int(min_frame)
    if upper <= lower + 1:
        return None

    best_frame: Optional[int] = None
    probe_json = video_result_folder / f"{video_result_folder.name}_000000000.json"
    try:
        store = AnnotationStore.for_frame_path(probe_json)
        for frame_idx in store.iter_frame_numbers_fast():
            idx = int(frame_idx)
            if lower < idx < upper and (best_frame is None or idx > best_frame):
                best_frame = idx
    except Exception:
        logger.debug(
            "Unable to inspect AnnotationStore while resolving tracked resume frame.",
            exc_info=True,
        )

    best_disk_path: Optional[Path] = None
    canonical_prefix = f"{video_result_folder.name}_".lower()
    try:
        with os.scandir(video_result_folder) as entries:
            disk_candidates = sorted(
                (entry.name, entry.path)
                for entry in entries
                if entry.is_file() and entry.name.lower().endswith(".json")
            )
    except FileNotFoundError:
        return None

    for name, entry_path in disk_candidates:
        try:
            idx = int(get_frame_number_from_json(name))
        except (ValueError, IndexError):
            continue
        if not (lower < idx < upper):
            continue
        try:
            if os.path.getsize(entry_path) <= 0:
                continue
        except OSError:
            continue
        if best_frame is None or idx > best_frame:
            best_frame = idx
            best_disk_path = Path(entry_path)
        elif idx == best_frame:
            if best_disk_path is None or (
                name.lower().startswith(canonical_prefix)
                and not best_disk_path.name.lower().startswith(canonical_prefix)
            ):
                best_disk_path = Path(entry_path)

    if best_frame is None:
        return None
    if best_disk_path is not None:
        return best_frame, best_disk_path
    candidate_path = (
        video_result_folder / f"{video_result_folder.name}_{best_frame:09d}.json"
    )
    return best_frame, candidate_path


def safe_load_frame(video_loader: Any, frame_number: int) -> Optional[np.ndarray]:
    """Load one video frame, converting ``KeyError``/EOF decode failures to ``None``."""
    try:
        return video_loader.load_frame(int(frame_number))
    except KeyError:
        return None


def release_video_loader(video_loader: Any) -> None:
    """Safely release a video loader if it exposes ``release()``."""
    release_fn = getattr(video_loader, "release", None)
    if callable(release_fn):
        try:
            release_fn()
        except (OSError, RuntimeError, AttributeError):
            logger.debug("Failed releasing video loader.", exc_info=True)


def resolve_video_fps(
    video_loader: Any,
    config: Any = None,
    *,
    fps_attr: str = "tracking_smoother_fps",
    default: float = 30.0,
) -> float:
    """Resolve a positive finite FPS from ``config.<fps_attr>`` or ``video_loader``."""
    if config is not None:
        cfg_fps = getattr(config, fps_attr, None)
        if cfg_fps is not None:
            try:
                val = float(cfg_fps)
                if math.isfinite(val) and val > 0.0:
                    return val
            except (TypeError, ValueError) as exc:
                logger.debug(
                    "Invalid configured FPS on %s (%r): %s",
                    fps_attr,
                    cfg_fps,
                    exc,
                )
    get_fps = getattr(video_loader, "get_fps", None)
    if callable(get_fps):
        try:
            val = float(get_fps())
            if math.isfinite(val) and val > 0.0:
                return val
        except (TypeError, ValueError, RuntimeError, OSError) as exc:
            logger.debug(
                "Unable to read FPS from video loader; falling back to default: %s",
                exc,
            )
    return float(default)


def snapshot_cutie_masks(
    mask_manager: Any,
) -> Dict[str, Tuple[Optional[np.ndarray], Optional[list]]]:
    """Capture a lightweight copy of the last Cutie mask/polygon per instance."""
    if mask_manager is None:
        return {}
    previous: Dict[str, Tuple[Optional[np.ndarray], Optional[list]]] = {}
    last_results = getattr(mask_manager, "_last_results", None)
    if not isinstance(last_results, dict) or not last_results:
        last_results = getattr(mask_manager, "_last_masks", None)
    if not isinstance(last_results, dict):
        return previous
    for label, result in last_results.items():
        raw_bitmap = getattr(result, "mask_bitmap", None)
        if raw_bitmap is None:
            continue
        bitmap = np.array(raw_bitmap, copy=True)
        raw_poly = getattr(result, "polygon", None)
        poly = [(float(x), float(y)) for x, y in raw_poly] if raw_poly else None
        previous[str(label)] = (bitmap, poly)
    return previous


def apply_fallback_masks_to_registry(
    registry: "InstanceRegistry",
    previous_masks: Dict[str, Tuple[Optional[np.ndarray], Optional[list]]],
) -> None:
    """Attach prior tracked masks to instances lacking manual polygons on resume."""
    if not previous_masks:
        return
    for instance in registry:
        has_mask = instance.mask_bitmap is not None and bool(
            np.any(instance.mask_bitmap)
        )
        if has_mask or bool(instance.polygon):
            continue
        fallback = previous_masks.get(instance.label)
        if not fallback:
            continue
        bitmap, poly = fallback
        if bitmap is not None or poly is not None:
            instance.set_mask(bitmap=bitmap, polygon=poly)


def apply_mask_results_to_registry(
    registry: "InstanceRegistry",
    mask_results: Dict[str, "MaskResult"],
) -> None:
    """Update ``InstanceState`` masks and polygons from Cutie ``MaskResult`` outputs."""
    for instance in registry:
        result = mask_results.get(instance.label)
        if not result:
            continue
        instance.set_mask(
            bitmap=result.mask_bitmap,
            polygon=result.polygon,
        )


def mask_lookup_from_registry(
    registry: "InstanceRegistry",
    adapter: "AnnotationAdapter",
) -> Dict[str, np.ndarray]:
    """Build non-empty boolean ``{instance_label: HxW mask}`` lookup from an ``InstanceRegistry``."""
    lookup: Dict[str, np.ndarray] = {}
    for instance in registry:
        mask = instance.mask_bitmap
        if mask is None and instance.polygon:
            mask = adapter.mask_bitmap_from_polygon(instance.polygon)
        if mask is not None:
            mask_bool = np.asarray(mask, dtype=bool)
            if mask_bool.size > 0 and bool(np.any(mask_bool)):
                lookup[instance.label] = mask_bool
    return lookup


def report_processor_progress(
    *,
    processed: int,
    total: int,
    pred_worker: Any = None,
    progress_hook: Optional[Callable[[int, int], None]] = None,
) -> None:
    """Emit bounded percentage progress to GUI worker and optional analytics hook."""
    if total <= 0:
        return
    progress = int(min(100, max(0, (processed / total) * 100)))
    if pred_worker is not None and hasattr(pred_worker, "report_progress"):
        pred_worker.report_progress(progress)
    if progress_hook is not None:
        progress_hook(processed, total)


def is_processor_stop_requested(
    *,
    stop_requested: bool,
    pred_worker: Any = None,
    stop_event: Any = None,
) -> bool:
    """Check cooperative stop flag, worker stop signal, and threading event."""
    if stop_requested:
        return True
    if is_stop_requested(stop_event):
        return True
    if pred_worker is not None:
        worker_event = getattr(pred_worker, "stop_event", None)
        if is_stop_requested(worker_event):
            return True
        is_stopped = getattr(pred_worker, "is_stopped", None)
        if callable(is_stopped) and bool(is_stopped()):
            return True
    return False
