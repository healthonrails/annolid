"""Controller for frame label caches, sparse candidate resolution, prefetching, and tracking shapes."""

from __future__ import annotations

from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Callable, Optional

from annolid.gui.label_file import LabelFile
from annolid.gui.mixins.annotation_shape_loader import (
    build_fast_tracking_bbox_shape,
    generated_store_candidate_path,
    nearest_frame_at_or_before,
    normalize_tracking_row,
)
from annolid.gui.qt_threads import safe_single_shot
from annolid.gui.shape import Shape
from annolid.infrastructure import AnnotationStore
from annolid.postprocessing.quality_control import pred_dict_to_labelme
from annolid.utils.logger import logger

__all__ = ["FrameAnnotationCacheController"]


class FrameAnnotationCacheController:
    """Coordinate per-frame label caches, neighbor prefetching, candidate discovery, and tracking shapes."""

    _DEFAULT_FRAME_LABEL_CACHE_KEY = "_frame_label_cache"
    _DEFAULT_FRAME_LABEL_CACHE_MAX_ENTRIES = 48
    _DEFAULT_FRAME_STORE_HAS_FRAME_CACHE_KEY = "_frame_store_has_frame_cache"
    _DEFAULT_FRAME_STORE_PROBED_RECORD_CACHE_KEY = "_frame_store_probed_record_cache"
    _DEFAULT_FRAME_LABEL_SOURCE_INDEX_CACHE_KEY = "_frame_label_source_index_cache"
    _DEFAULT_FRAME_LABEL_PREFETCH_QUEUE_KEY = "_frame_label_prefetch_queue"
    _DEFAULT_FRAME_LABEL_PREFETCH_ACTIVE_KEY = "_frame_label_prefetch_active"
    _DEFAULT_FRAME_LABEL_PREFETCH_WINDOW = 4
    _DEFAULT_FRAME_LABEL_PREFETCH_BUDGET = 2
    _DEFAULT_TRACKING_SHAPE_CACHE_KEY = "_tracking_shape_cache"
    _DEFAULT_TRACKING_SHAPE_CACHE_MAX_ENTRIES = 128
    _DEFAULT_ZONE_OVERLAY_FILE_CACHE_KEY = "_zone_overlay_file_cache"
    _DEFAULT_ZONE_OVERLAY_DIR_CACHE_KEY = "_zone_overlay_dir_cache"

    def __init__(self, window: Any) -> None:
        self._window = window

    def _attr_name(self, const_name: str, default: str) -> str:
        return str(getattr(self._window, const_name, default))

    def _int_const(self, const_name: str, default: int) -> int:
        return int(getattr(self._window, const_name, default))

    def frame_label_index_cache_get(self, cache_key: tuple, signature: tuple):
        key_attr = self._attr_name(
            "_FRAME_LABEL_SOURCE_INDEX_CACHE_KEY",
            self._DEFAULT_FRAME_LABEL_SOURCE_INDEX_CACHE_KEY,
        )
        cache = getattr(self._window, key_attr, None)
        if not isinstance(cache, dict):
            return None
        cached = cache.get(cache_key)
        if not isinstance(cached, dict):
            return None
        if cached.get("signature") != signature:
            return None
        return cached.get("value")

    def frame_label_index_cache_set(
        self,
        cache_key: tuple,
        signature: tuple,
        value: Any,
    ) -> None:
        key_attr = self._attr_name(
            "_FRAME_LABEL_SOURCE_INDEX_CACHE_KEY",
            self._DEFAULT_FRAME_LABEL_SOURCE_INDEX_CACHE_KEY,
        )
        cache = getattr(self._window, key_attr, None)
        if not isinstance(cache, dict):
            cache = {}
            setattr(self._window, key_attr, cache)
        cache[cache_key] = {
            "signature": signature,
            "value": value,
        }

    def manual_label_frames_for_dir(self, directory: Path) -> dict[int, Path]:
        win = self._window
        try:
            stat_result = directory.stat()
            signature = (
                int(getattr(stat_result, "st_mtime_ns", 0)),
                int(getattr(stat_result, "st_size", 0)),
            )
        except OSError:
            return {}

        cache_key = ("manual_dir", str(directory))
        get_fn = getattr(
            win, "_frame_label_index_cache_get", self.frame_label_index_cache_get
        )
        cached = get_fn(cache_key, signature)
        if isinstance(cached, dict):
            return dict(cached)

        frame_map: dict[int, Path] = {}
        manual_paths_fn = getattr(win, "_manual_pair_json_paths_for_dir", None)
        entries = manual_paths_fn(directory) if callable(manual_paths_fn) else ()
        for entry in entries:
            frame_number = AnnotationStore.frame_number_from_path(entry)
            if frame_number is None:
                continue
            frame_map[int(frame_number)] = entry

        set_fn = getattr(
            win, "_frame_label_index_cache_set", self.frame_label_index_cache_set
        )
        set_fn(cache_key, signature, dict(frame_map))
        return frame_map

    def annotation_store_frames_for_candidate(self, candidate: Path) -> list[int]:
        win = self._window
        try:
            store = AnnotationStore.for_frame_path(candidate)
            store_path = Path(store.store_path)
            if not store_path.exists():
                return []
            stat_result = store_path.stat()
            signature = (
                int(getattr(stat_result, "st_mtime_ns", 0)),
                int(getattr(stat_result, "st_size", 0)),
            )
        except OSError:
            return []

        cache_key = ("store_frames", str(store_path))
        get_fn = getattr(
            win, "_frame_label_index_cache_get", self.frame_label_index_cache_get
        )
        cached = get_fn(cache_key, signature)
        if isinstance(cached, list):
            return [int(frame) for frame in cached]

        try:
            frames = sorted(int(frame) for frame in store.iter_frame_numbers_fast())
        except Exception:
            logger.debug(
                "Failed to index annotation store frames for %s.",
                store_path,
                exc_info=True,
            )
            return []

        set_fn = getattr(
            win, "_frame_label_index_cache_set", self.frame_label_index_cache_set
        )
        set_fn(cache_key, signature, list(frames))
        return frames

    def resolve_sparse_frame_label_candidate(
        self,
        frame_number: int,
        frame_path: Optional[Path],
        label_candidates: list[Path],
    ) -> Optional[Path]:
        win = self._window
        manual_fn = getattr(
            win, "_manual_label_frames_for_dir", self.manual_label_frames_for_dir
        )
        store_frames_fn = getattr(
            win,
            "_annotation_store_frames_for_candidate",
            self.annotation_store_frames_for_candidate,
        )
        nearest_fn = getattr(
            win, "_nearest_frame_at_or_before", nearest_frame_at_or_before
        )
        gen_path_fn = getattr(
            win, "_generated_store_candidate_path", generated_store_candidate_path
        )

        unique_candidates: list[Path] = []
        seen_candidates: set[Path] = set()
        for candidate in list(label_candidates or []):
            try:
                normalized = Path(candidate)
            except (TypeError, ValueError) as exc:
                logger.debug(
                    "Skipping invalid sparse frame label candidate %r: %s",
                    candidate,
                    exc,
                )
                continue
            if normalized in seen_candidates:
                continue
            seen_candidates.add(normalized)
            unique_candidates.append(normalized)

        directories: list[Path] = []
        seen_dirs: set[Path] = set()
        for candidate in unique_candidates:
            directory = candidate.parent
            if directory in seen_dirs:
                continue
            seen_dirs.add(directory)
            directories.append(directory)
        if frame_path is not None:
            frame_dir = Path(frame_path).parent
            if frame_dir not in seen_dirs:
                directories.append(frame_dir)

        best_manual_frame: Optional[int] = None
        best_manual_candidate: Optional[Path] = None
        for directory in directories:
            frame_map = manual_fn(directory)
            resolved_frame = nearest_fn(
                frame_number,
                sorted(frame_map.keys()),
            )
            if resolved_frame is None:
                continue
            if best_manual_frame is None or int(resolved_frame) > int(
                best_manual_frame
            ):
                best_manual_frame = int(resolved_frame)
                best_manual_candidate = frame_map.get(int(resolved_frame))
        if best_manual_candidate is not None:
            return best_manual_candidate

        best_store_frame: Optional[int] = None
        best_store_dir: Optional[Path] = None
        seen_store_dirs: set[Path] = set()
        for candidate in unique_candidates:
            directory = candidate.parent
            if directory in seen_store_dirs:
                continue
            seen_store_dirs.add(directory)
            resolved_frame = nearest_fn(
                frame_number,
                store_frames_fn(candidate),
            )
            if resolved_frame is None:
                continue
            if best_store_frame is None or int(resolved_frame) > int(best_store_frame):
                best_store_frame = int(resolved_frame)
                best_store_dir = directory
        if best_store_dir is not None and best_store_frame is not None:
            return gen_path_fn(
                best_store_dir,
                int(best_store_frame),
            )
        return None

    def label_file_cache_get(self, candidate: Path, token: tuple):
        cache_attr = self._attr_name(
            "_FRAME_LABEL_CACHE_KEY", self._DEFAULT_FRAME_LABEL_CACHE_KEY
        )
        cache = getattr(self._window, cache_attr, None)
        if not isinstance(cache, OrderedDict):
            return None
        key = str(candidate)
        cached = cache.get(key)
        if not isinstance(cached, dict):
            return None
        if cached.get("token") != token:
            return None
        cache.move_to_end(key)
        return cached.get("label_file")

    def label_file_cache_set(
        self, candidate: Path, token: tuple, label_file: Any
    ) -> None:
        cache_attr = self._attr_name(
            "_FRAME_LABEL_CACHE_KEY", self._DEFAULT_FRAME_LABEL_CACHE_KEY
        )
        max_entries = self._int_const(
            "_FRAME_LABEL_CACHE_MAX_ENTRIES",
            self._DEFAULT_FRAME_LABEL_CACHE_MAX_ENTRIES,
        )
        cache = getattr(self._window, cache_attr, None)
        if not isinstance(cache, OrderedDict):
            cache = OrderedDict()
            setattr(self._window, cache_attr, cache)
        key = str(candidate)
        cache[key] = {"token": token, "label_file": label_file}
        cache.move_to_end(key)
        while len(cache) > max_entries:
            cache.popitem(last=False)

    def clear_frame_annotation_caches(self) -> None:
        win = self._window
        for const_name, default_key in (
            ("_FRAME_LABEL_CACHE_KEY", self._DEFAULT_FRAME_LABEL_CACHE_KEY),
            (
                "_FRAME_STORE_HAS_FRAME_CACHE_KEY",
                self._DEFAULT_FRAME_STORE_HAS_FRAME_CACHE_KEY,
            ),
            (
                "_FRAME_STORE_PROBED_RECORD_CACHE_KEY",
                self._DEFAULT_FRAME_STORE_PROBED_RECORD_CACHE_KEY,
            ),
            (
                "_FRAME_LABEL_SOURCE_INDEX_CACHE_KEY",
                self._DEFAULT_FRAME_LABEL_SOURCE_INDEX_CACHE_KEY,
            ),
            ("_TRACKING_SHAPE_CACHE_KEY", self._DEFAULT_TRACKING_SHAPE_CACHE_KEY),
            (
                "_ZONE_OVERLAY_FILE_CACHE_KEY",
                self._DEFAULT_ZONE_OVERLAY_FILE_CACHE_KEY,
            ),
            (
                "_ZONE_OVERLAY_DIR_CACHE_KEY",
                self._DEFAULT_ZONE_OVERLAY_DIR_CACHE_KEY,
            ),
            (
                "_FRAME_LABEL_PREFETCH_QUEUE_KEY",
                self._DEFAULT_FRAME_LABEL_PREFETCH_QUEUE_KEY,
            ),
        ):
            cache_key = self._attr_name(const_name, default_key)
            cache = getattr(win, cache_key, None)
            if hasattr(cache, "clear"):
                try:
                    cache.clear()
                except Exception:
                    setattr(win, cache_key, None)
            else:
                setattr(win, cache_key, None)
        active_key = self._attr_name(
            "_FRAME_LABEL_PREFETCH_ACTIVE_KEY",
            self._DEFAULT_FRAME_LABEL_PREFETCH_ACTIVE_KEY,
        )
        setattr(win, active_key, False)

    def enqueue_neighbor_label_prefetch(
        self, frame_number: int, frame_path: Optional[Path]
    ) -> None:
        win = self._window
        active_video = str(getattr(win, "video_file", "") or "")
        if not active_video:
            return
        total_frames = int(getattr(win, "num_frames", 0) or 0)
        if total_frames <= 0:
            return
        queue_key = self._attr_name(
            "_FRAME_LABEL_PREFETCH_QUEUE_KEY",
            self._DEFAULT_FRAME_LABEL_PREFETCH_QUEUE_KEY,
        )
        active_key = self._attr_name(
            "_FRAME_LABEL_PREFETCH_ACTIVE_KEY",
            self._DEFAULT_FRAME_LABEL_PREFETCH_ACTIVE_KEY,
        )
        queue = getattr(win, queue_key, None)
        if not isinstance(queue, deque):
            queue = deque()
            setattr(win, queue_key, queue)
        window = self._int_const(
            "_FRAME_LABEL_PREFETCH_WINDOW",
            self._DEFAULT_FRAME_LABEL_PREFETCH_WINDOW,
        )
        try:
            frame_idx = int(frame_number)
        except Exception:
            return
        for offset in range(1, max(window, 1) + 1):
            neighbor = frame_idx + offset
            if neighbor < 0 or neighbor >= total_frames:
                continue
            if neighbor not in queue:
                queue.append(neighbor)
        if not bool(getattr(win, active_key, False)):
            setattr(win, active_key, True)
            drain_fn = getattr(
                win, "_drain_label_prefetch_queue", self.drain_label_prefetch_queue
            )
            safe_single_shot(
                win,
                0,
                lambda v=active_video, p=frame_path: drain_fn(p, video_token=v),
            )

    def frame_path_for_index(
        self, frame_index: int, fallback_path: Optional[Path]
    ) -> Optional[Path]:
        win = self._window
        if (
            frame_index == int(getattr(win, "frame_number", 0) or 0)
            and fallback_path is not None
        ):
            return fallback_path
        resolver = getattr(win, "_frame_image_path", None)
        if callable(resolver):
            try:
                return Path(resolver(int(frame_index)))
            except Exception:
                return fallback_path
        return fallback_path

    def prefetch_label_for_frame(
        self,
        frame_index: int,
        fallback_path: Optional[Path],
        *,
        label_file_cls: Any = None,
    ) -> None:
        win = self._window
        path_fn = getattr(win, "_frame_path_for_index", self.frame_path_for_index)
        iter_fn = getattr(
            win, "_iter_frame_label_candidates", self.iter_frame_label_candidates
        )
        cache_get_fn = getattr(win, "_label_file_cache_get", self.label_file_cache_get)
        cache_set_fn = getattr(win, "_label_file_cache_set", self.label_file_cache_set)

        if label_file_cls is None:
            resolver = getattr(win, "_resolve_label_file_cls", None)
            label_file_cls = resolver() if callable(resolver) else LabelFile

        frame_path = path_fn(frame_index, fallback_path)
        candidates = iter_fn(int(frame_index), frame_path)
        seen: set[Path] = set()
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            token = win._label_candidate_cache_token(candidate)
            if token is None:
                continue
            if cache_get_fn(candidate, token) is not None:
                break
            try:
                token_kind = str(token[0]) if token else ""
                if token_kind in {"store_preferred", "store"}:
                    label_file = win._load_store_backed_label_file(candidate)
                    if label_file is None:
                        continue
                else:
                    label_file = label_file_cls(str(candidate), is_video_frame=True)
                cache_set_fn(candidate, token, label_file)
            except Exception as exc:
                logger.debug(
                    "Failed prefetching label candidate %s for frame %s: %s",
                    candidate,
                    frame_index,
                    exc,
                )
                continue
            break

    def drain_label_prefetch_queue(
        self,
        fallback_path: Optional[Path],
        *,
        video_token: Optional[str] = None,
    ) -> None:
        win = self._window
        active_key = self._attr_name(
            "_FRAME_LABEL_PREFETCH_ACTIVE_KEY",
            self._DEFAULT_FRAME_LABEL_PREFETCH_ACTIVE_KEY,
        )
        queue_key = self._attr_name(
            "_FRAME_LABEL_PREFETCH_QUEUE_KEY",
            self._DEFAULT_FRAME_LABEL_PREFETCH_QUEUE_KEY,
        )
        if video_token is not None:
            current_video = str(getattr(win, "video_file", "") or "")
            if current_video != video_token:
                setattr(win, active_key, False)
                return
        queue = getattr(win, queue_key, None)
        if not isinstance(queue, deque):
            setattr(win, active_key, False)
            return
        should_defer_cold = getattr(win, "_should_defer_cold_store_enrichment", None)
        if callable(should_defer_cold):
            try:
                if should_defer_cold(frame_number=0, filename=None):
                    queue.clear()
                    setattr(win, active_key, False)
                    return
            except Exception as exc:
                logger.debug(
                    "Failed checking cold-store deferral in label prefetch queue: %s",
                    exc,
                )
        budget = self._int_const(
            "_FRAME_LABEL_PREFETCH_BUDGET",
            self._DEFAULT_FRAME_LABEL_PREFETCH_BUDGET,
        )
        prefetch_fn = getattr(
            win, "_prefetch_label_for_frame", self.prefetch_label_for_frame
        )
        processed = 0
        while queue and processed < max(1, budget):
            frame_index = queue.popleft()
            prefetch_fn(int(frame_index), fallback_path)
            processed += 1
        if queue:
            drain_fn = getattr(
                win, "_drain_label_prefetch_queue", self.drain_label_prefetch_queue
            )
            safe_single_shot(
                win,
                0,
                lambda v=video_token, p=fallback_path: drain_fn(p, video_token=v),
            )
            return
        setattr(win, active_key, False)

    def annotation_store_frame_count(self) -> int:
        """Return the number of frames currently stored in the annotation store."""
        video_results_folder = getattr(self._window, "video_results_folder", None)
        if not video_results_folder:
            return 0
        try:
            folder_path = Path(video_results_folder)
            store = AnnotationStore.for_frame_path(
                folder_path / f"{folder_path.name}_000000000.json"
            )
            if not store.store_path.exists():
                return 0
            if hasattr(store, "iter_frame_numbers_fast"):
                return sum(1 for _ in store.iter_frame_numbers_fast())
            return len(list(store.iter_frames()))
        except Exception:
            return 0

    def tracking_rows_for_frame(self, frame_number: int) -> list[dict]:
        """Return tracking CSV rows for a frame without scanning the whole table."""
        win = self._window
        controller = getattr(win, "tracking_data_controller", None)
        if controller is not None and hasattr(controller, "tracking_rows_for_frame"):
            try:
                return controller.tracking_rows_for_frame(frame_number)
            except Exception:
                logger.debug(
                    "Tracking controller frame lookup failed for frame %s.",
                    frame_number,
                    exc_info=True,
                )

        df = getattr(win, "_df", None)
        if df is None or getattr(df, "empty", True):
            return []

        frame_index = getattr(win, "_tracking_frame_indices", None)
        try:
            frame_key = int(frame_number)
        except (TypeError, ValueError):
            return []

        if isinstance(frame_index, dict):
            indices = frame_index.get(frame_key)
            if indices:
                try:
                    return df.iloc[list(indices)].to_dict(orient="records")
                except Exception:
                    logger.debug(
                        "Cached tracking frame lookup failed for frame %s.",
                        frame_number,
                        exc_info=True,
                    )

        try:
            return df[df.frame_number == frame_key].to_dict(orient="records")
        except Exception:
            logger.debug(
                "Fallback tracking lookup failed for frame %s.",
                frame_number,
                exc_info=True,
            )
            return []

    def tracking_shape_cache_token(self) -> str:
        win = self._window
        controller = getattr(win, "tracking_data_controller", None)
        csv_path = getattr(controller, "_tracking_csv_path", None)
        if csv_path:
            return str(csv_path)
        video_file = getattr(win, "video_file", None)
        if video_file:
            return f"video:{video_file}"
        df = getattr(win, "_df", None)
        if df is not None:
            return f"df:{id(df)}"
        return "none"

    def tracking_shape_cache_get(
        self, frame_number: int, *, decode_segmentation: bool
    ) -> Optional[list[Shape]]:
        win = self._window
        cache_key = self._attr_name(
            "_TRACKING_SHAPE_CACHE_KEY", self._DEFAULT_TRACKING_SHAPE_CACHE_KEY
        )
        cache = getattr(win, cache_key, None)
        if not isinstance(cache, OrderedDict):
            return None
        token_fn = getattr(
            win, "_tracking_shape_cache_token", self.tracking_shape_cache_token
        )
        key = (
            token_fn(),
            int(frame_number),
            bool(decode_segmentation),
        )
        cached = cache.get(key)
        if not isinstance(cached, list):
            return None
        cache.move_to_end(key)
        return [
            shape.copy() if hasattr(shape, "copy") else shape for shape in list(cached)
        ]

    def tracking_shape_cache_set(
        self, frame_number: int, *, decode_segmentation: bool, shapes: list[Shape]
    ) -> None:
        win = self._window
        cache_key = self._attr_name(
            "_TRACKING_SHAPE_CACHE_KEY", self._DEFAULT_TRACKING_SHAPE_CACHE_KEY
        )
        max_entries = self._int_const(
            "_TRACKING_SHAPE_CACHE_MAX_ENTRIES",
            self._DEFAULT_TRACKING_SHAPE_CACHE_MAX_ENTRIES,
        )
        cache = getattr(win, cache_key, None)
        if not isinstance(cache, OrderedDict):
            cache = OrderedDict()
            setattr(win, cache_key, cache)
        token_fn = getattr(
            win, "_tracking_shape_cache_token", self.tracking_shape_cache_token
        )
        key = (
            token_fn(),
            int(frame_number),
            bool(decode_segmentation),
        )
        cache[key] = [
            shape.copy() if hasattr(shape, "copy") else shape
            for shape in list(shapes or [])
        ]
        cache.move_to_end(key)
        while len(cache) > max_entries:
            cache.popitem(last=False)

    def tracking_shapes_for_frame(
        self,
        frame_number: int,
        *,
        decode_segmentation: bool,
        pred_dict_to_labelme_fn: Callable[..., list[Shape]] | None = None,
    ) -> list[Shape]:
        win = self._window
        get_fn = getattr(
            win, "_tracking_shape_cache_get", self.tracking_shape_cache_get
        )
        set_fn = getattr(
            win, "_tracking_shape_cache_set", self.tracking_shape_cache_set
        )
        rows_fn = getattr(win, "_tracking_rows_for_frame", self.tracking_rows_for_frame)

        cached = get_fn(frame_number, decode_segmentation=decode_segmentation)
        if cached is not None:
            return cached

        frame_rows = rows_fn(frame_number)
        if not frame_rows:
            set_fn(frame_number, decode_segmentation=decode_segmentation, shapes=[])
            return []

        convert_fn = (
            pred_dict_to_labelme_fn
            if pred_dict_to_labelme_fn is not None
            else pred_dict_to_labelme
        )
        frame_label_list: list[Shape] = []
        for raw_row in frame_rows:
            row = normalize_tracking_row(raw_row)
            if not decode_segmentation:
                # Fast playback path: avoid expensive mask decoding but still render
                # robust per-instance overlays from bbox coordinates.
                rect_shape = build_fast_tracking_bbox_shape(row)
                if rect_shape is not None:
                    frame_label_list.append(rect_shape)
                continue
            frame_label_list.extend(
                convert_fn(
                    row,
                    keypoint_area_threshold=int(
                        getattr(win, "_TRACKING_KEYPOINT_AREA_THRESHOLD", 16)
                    ),
                    decode_segmentation=decode_segmentation,
                )
            )
        set_fn(
            frame_number,
            decode_segmentation=decode_segmentation,
            shapes=frame_label_list,
        )
        return frame_label_list

    def iter_frame_label_candidates(
        self, frame_number: int, frame_path: Optional[Path]
    ) -> list[Path]:
        """Return possible annotation paths for a given frame."""
        win = self._window
        candidates: list[Path] = []

        def _append_candidate(path: Optional[Path]) -> None:
            if path is None:
                return
            if path not in candidates:
                candidates.append(path)

        if hasattr(win, "_has_large_image_page_navigation") and bool(
            win._has_large_image_page_navigation()
        ):
            resolver = getattr(win, "_large_image_stack_label_path", None)
            if callable(resolver):
                stack_label_path = resolver(page_index=frame_number)
                if stack_label_path:
                    _append_candidate(Path(stack_label_path))

        if frame_path is not None:
            frame_path = Path(frame_path)
            if frame_path.suffix.lower() == ".json":
                _append_candidate(frame_path)
            else:
                _append_candidate(frame_path.with_suffix(".json"))

            stem = frame_path.stem
            if "_" in stem:
                alt_name = f"{stem.split('_')[-1]}.json"
                _append_candidate(frame_path.parent / alt_name)

        frame_tag = f"{int(frame_number):09}"
        video_results_folder = getattr(win, "video_results_folder", None)
        base_dir: Optional[Path] = None
        if frame_path is not None:
            base_dir = frame_path.parent
        if video_results_folder:
            base_dir = Path(video_results_folder)

        if base_dir is not None:
            if video_results_folder:
                stem_name = Path(video_results_folder).name
            elif frame_path is not None:
                stem_name = frame_path.stem.rsplit("_", 1)[0]
            else:
                stem_name = base_dir.name

            if stem_name:
                _append_candidate(base_dir / f"{stem_name}_{frame_tag}.json")
            _append_candidate(base_dir / f"{frame_tag}.json")

        if video_results_folder:
            folder_path = Path(video_results_folder)
            pred_dir = folder_path / str(
                getattr(win, "_pred_res_folder_suffix", "pred_res")
            )
            if pred_dir.exists():
                stem_name = folder_path.name
                _append_candidate(pred_dir / f"{stem_name}_{frame_tag}.json")
                _append_candidate(pred_dir / f"{frame_tag}.json")

        annotation_dir = getattr(win, "annotation_dir", None)
        if annotation_dir:
            annot_dir = Path(annotation_dir)
            stem_name = annot_dir.name
            _append_candidate(annot_dir / f"{stem_name}_{frame_tag}.json")
            _append_candidate(annot_dir / f"{frame_tag}.json")

        return candidates
