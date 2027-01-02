from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from qtpy import QtCore

from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.frame_annotation_cache_controller import (
    FrameAnnotationCacheController,
)
from annolid.gui.label_file import LabelFile, LabelFileError
from annolid.gui.mixins.annotation_brain3d_mixin import AnnotationBrain3DMixin
from annolid.gui.mixins.annotation_shape_loader import (
    STORE_STANDARD_RECORD_KEYS,
    build_fast_tracking_bbox_shape,
    build_store_backed_label_file,
    generated_store_candidate_path,
    materialize_label_shapes,
    nearest_frame_at_or_before,
    normalize_tracking_row,
)
from annolid.gui.mixins.annotation_zone_overlay_mixin import AnnotationZoneOverlayMixin
from annolid.gui.polygon_tools import (
    infer_polygon_shapes_between_pages,
    is_inferable_polygon,
)
from annolid.gui.shape import Shape
from annolid.gui.shared_vertices import rebuild_polygon_topology
from annolid.gui.widgets.zone_manager_utils import is_zone_shape
from annolid.infrastructure import AnnotationStore
from annolid.postprocessing.quality_control import pred_dict_to_labelme
from annolid.utils.logger import logger


def _frame_annotation_cache_controller_for(
    host: object,
) -> FrameAnnotationCacheController:
    return resolve_window_controller(
        host,
        mixin_cls=AnnotationLoadingMixin,
        prop_name="frame_annotation_cache_controller",
        cache_attr="_frame_annotation_cache_controller",
        factory=FrameAnnotationCacheController,
    )


class AnnotationLoadingMixin(AnnotationZoneOverlayMixin, AnnotationBrain3DMixin):
    """Annotation/label loading workflow for frames and images."""

    @property
    def frame_annotation_cache_controller(self) -> FrameAnnotationCacheController:
        return _frame_annotation_cache_controller_for(self)

    _FRAME_LABEL_CACHE_KEY = "_frame_label_cache"
    _FRAME_LABEL_CACHE_MAX_ENTRIES = 48
    _FRAME_STORE_HAS_FRAME_CACHE_KEY = "_frame_store_has_frame_cache"
    _FRAME_STORE_HAS_FRAME_CACHE_MAX_ENTRIES = 2048
    _FRAME_STORE_PROBED_RECORD_CACHE_KEY = "_frame_store_probed_record_cache"
    _FRAME_STORE_PROBED_RECORD_CACHE_MAX_ENTRIES = 16
    _FRAME_LABEL_SOURCE_INDEX_CACHE_KEY = "_frame_label_source_index_cache"
    _FRAME_LABEL_PREFETCH_QUEUE_KEY = "_frame_label_prefetch_queue"
    _FRAME_LABEL_PREFETCH_ACTIVE_KEY = "_frame_label_prefetch_active"
    _FRAME_LABEL_PREFETCH_WINDOW = 4
    _FRAME_LABEL_PREFETCH_BUDGET = 2
    _TRACKING_SHAPE_CACHE_KEY = "_tracking_shape_cache"
    _TRACKING_SHAPE_CACHE_MAX_ENTRIES = 128
    _TRACKING_KEYPOINT_AREA_THRESHOLD = 16
    _PREFER_ANNOTATION_STORE_OVER_FRAME_JSON = True
    _ENABLE_TRACKING_CSV_SHAPE_FALLBACK = False
    # Correctness-first default: keep label/store probing during playback so
    # frame-specific predictions are not skipped. The tracking fast path remains
    # available as an explicit opt-in for constrained environments.
    _PREFER_TRACKING_OVER_LABEL_IO_DURING_PLAYBACK = False
    _STORE_STANDARD_RECORD_KEYS = STORE_STANDARD_RECORD_KEYS

    def _materialize_label_shapes(self, shapes):
        config = getattr(self, "_config", None)
        label_flags = config.get("label_flags") if isinstance(config, dict) else None
        return materialize_label_shapes(shapes, label_flags=label_flags)

    def loadLabels(self, shapes):
        s = self._materialize_label_shapes(shapes)
        canvas = getattr(self, "canvas", None)
        if canvas is not None and hasattr(canvas, "shapesBackups"):
            # Reset undo baseline to the loaded file state so pressing Undo
            # immediately after opening a labeled image does not wipe all shapes.
            canvas.shapesBackups = []
        if canvas is not None and hasattr(canvas, "shapesRedoBackups"):
            canvas.shapesRedoBackups = []
        self.loadShapes(s)
        return s

    def _large_image_page_baseline_other_data(self) -> dict:
        baseline: dict = {}
        current_other_data = getattr(self, "otherData", None)
        if isinstance(current_other_data, dict):
            for key in (
                "large_image",
                "svg_overlays",
                "label_image_overlay",
                "raster_image_layers",
                "base_raster_visible",
            ):
                if key in current_other_data:
                    baseline[key] = current_other_data[key]
        return baseline

    def _large_image_page_label_file(
        self, page_index: int
    ) -> tuple[Path, LabelFile] | None:
        resolver = getattr(self, "_large_image_stack_label_path", None)
        if not callable(resolver):
            return None
        label_path_str = resolver(page_index=page_index)
        if not label_path_str:
            return None
        label_path = Path(label_path_str)
        if not label_path.exists():
            return None
        try:
            label_file = LabelFile(str(label_path), is_video_frame=True)
        except Exception as exc:
            logger.debug(
                "Unable to load TIFF page label file %s for inference: %s",
                label_path,
                exc,
            )
            return None
        return label_path, label_file

    def _large_image_page_candidate_payload(
        self, page_index: int
    ) -> dict[str, object] | None:
        page = self._large_image_page_label_file(page_index)
        if page is None:
            return None
        label_path, label_file = page
        shapes = self._materialize_label_shapes(
            list(getattr(label_file, "shapes", []) or [])
        )
        if not any(is_inferable_polygon(shape) for shape in shapes):
            return None
        return {
            "page_index": int(page_index),
            "label_path": label_path,
            "label_file": label_file,
            "shapes": shapes,
            "other_data": dict(getattr(label_file, "otherData", {}) or {}),
            "caption": label_file.get_caption(),
        }

    def _large_image_neighbor_page_payloads(self, page_index: int):
        backend = getattr(self, "large_image_backend", None)
        page_count = int(getattr(backend, "get_page_count", lambda: 1)() or 1)
        previous_payload = None
        next_payload = None
        for index in range(int(page_index) - 1, -1, -1):
            previous_payload = self._large_image_page_candidate_payload(index)
            if previous_payload is not None:
                break
        for index in range(int(page_index) + 1, page_count):
            next_payload = self._large_image_page_candidate_payload(index)
            if next_payload is not None:
                break
        return previous_payload, next_payload

    def _infer_large_image_page_annotations(
        self,
        page_index: int,
        *,
        fallback_other_data: Optional[dict] = None,
    ) -> bool:
        previous_payload, next_payload = self._large_image_neighbor_page_payloads(
            page_index
        )
        previous_shapes = (
            list(previous_payload.get("shapes") or []) if previous_payload else []
        )
        next_shapes = list(next_payload.get("shapes") or []) if next_payload else []
        if not previous_shapes and not next_shapes:
            return False

        previous_page = (
            int(previous_payload["page_index"]) if previous_payload else None
        )
        next_page = int(next_payload["page_index"]) if next_payload else None
        inferred_shapes = infer_polygon_shapes_between_pages(
            previous_shapes,
            next_shapes,
            target_page=int(page_index),
            previous_page=previous_page,
            next_page=next_page,
        )
        if not inferred_shapes:
            return False

        baseline_other_data = self._large_image_page_baseline_other_data()
        merged_other_data = dict(baseline_other_data)
        if isinstance(fallback_other_data, dict):
            merged_other_data.update(fallback_other_data)
        merged_other_data["large_image_page"] = {
            "page_index": int(page_index),
            "label_path": str(
                getattr(
                    self,
                    "_large_image_stack_label_path",
                    lambda **kwargs: "",
                )(page_index=page_index)
                or ""
            ),
            "inferred": True,
            "source_pages": [
                int(payload["page_index"])
                for payload in (previous_payload, next_payload)
                if payload is not None
            ],
            "source_label_paths": [
                str(payload["label_path"])
                for payload in (previous_payload, next_payload)
                if payload is not None
            ],
        }
        if previous_payload is not None:
            merged_other_data["large_image_page"]["previous_caption"] = str(
                previous_payload.get("caption") or ""
            )
        if next_payload is not None:
            merged_other_data["large_image_page"]["next_caption"] = str(
                next_payload.get("caption") or ""
            )
        self.labelFile = None
        self.otherData = merged_other_data
        if hasattr(self.canvas, "setNegativeFrame"):
            self.canvas.setNegativeFrame(False)
        if hasattr(self.canvas, "setBehaviorText"):
            self.canvas.setBehaviorText(None)
        if hasattr(self.canvas, "shapesBackups"):
            self.canvas.shapesBackups = []
        if hasattr(self.canvas, "shapesRedoBackups"):
            self.canvas.shapesRedoBackups = []
        self.loadShapes(inferred_shapes, replace=True)
        if getattr(self, "caption_widget", None) is not None:
            self.caption_widget.set_caption("")
            self.caption_widget.set_image_path(
                str(getattr(self, "imagePath", "") or "")
            )
        self._post_window_status(
            self.tr("Loaded inferred polygons for TIFF page %d") % (int(page_index) + 1)
        )
        return True

    def inferCurrentLargeImagePageAnnotations(self) -> bool:
        if not bool(getattr(self, "_has_large_image_page_navigation", lambda: False)()):
            return False
        if not bool(
            getattr(self, "canInferCurrentLargeImagePagePolygons", lambda: False)()
        ):
            return False
        page_index = int(getattr(self, "frame_number", 0) or 0)
        return self._infer_large_image_page_annotations(page_index)

    def _loadLargeImagePageAnnotations(
        self,
        page_index: int,
        *,
        fallback_shapes=None,
        fallback_other_data: Optional[dict] = None,
    ) -> bool:
        resolver = getattr(self, "_large_image_stack_label_path", None)
        if not callable(resolver):
            return False

        label_path_str = resolver(page_index=page_index)
        if not label_path_str:
            return False

        label_path = Path(label_path_str)
        baseline_other_data = self._large_image_page_baseline_other_data()

        def _apply_loaded_shapes(shape_payload):
            if shape_payload and isinstance(shape_payload[0], dict):
                self.loadLabels(shape_payload)
            else:
                canvas_obj = getattr(self, "canvas", None)
                if canvas_obj is not None and hasattr(canvas_obj, "shapesBackups"):
                    canvas_obj.shapesBackups = []
                if canvas_obj is not None and hasattr(canvas_obj, "shapesRedoBackups"):
                    canvas_obj.shapesRedoBackups = []
                self.loadShapes(shape_payload or [], replace=True)

        if label_path.exists():
            try:
                label_file = LabelFile(str(label_path), is_video_frame=True)
            except LabelFileError as exc:
                logger.error(
                    "Failed to load TIFF page label file %s: %s",
                    label_path,
                    exc,
                )
            except Exception as exc:
                logger.error(
                    "Unexpected error loading TIFF page label file %s: %s",
                    label_path,
                    exc,
                )
            else:
                self.labelFile = label_file
                merged_other_data = dict(baseline_other_data)
                merged_other_data.update(
                    dict(getattr(label_file, "otherData", {}) or {})
                )
                merged_other_data["large_image_page"] = {
                    "page_index": int(page_index),
                    "label_path": str(label_path),
                }
                self.otherData = merged_other_data
                if hasattr(self.canvas, "setBehaviorText"):
                    self.canvas.setBehaviorText(None)
                _apply_loaded_shapes(label_file.shapes)
                self.update_flags_from_file(label_file)
                caption = label_file.get_caption()
                if hasattr(self.canvas, "setCaption"):
                    self.canvas.setCaption(caption or "")
                if getattr(self, "caption_widget", None) is not None:
                    if caption:
                        self.caption_widget.set_caption(caption)
                    else:
                        self.caption_widget.set_caption("")
                    self.caption_widget.set_image_path(
                        str(getattr(self, "imagePath", "") or "")
                    )
                return True

        if not fallback_shapes:
            if self._infer_large_image_page_annotations(
                page_index, fallback_other_data=fallback_other_data
            ):
                return True

        self.labelFile = None
        merged_other_data = dict(baseline_other_data)
        if isinstance(fallback_other_data, dict):
            merged_other_data.update(fallback_other_data)
        merged_other_data["large_image_page"] = {
            "page_index": int(page_index),
            "label_path": str(label_path),
        }
        self.otherData = merged_other_data
        if hasattr(self.canvas, "setNegativeFrame"):
            self.canvas.setNegativeFrame(False)
        if hasattr(self.canvas, "setBehaviorText"):
            self.canvas.setBehaviorText(None)
        _apply_loaded_shapes(fallback_shapes or [])
        if hasattr(self.canvas, "setCaption"):
            self.canvas.setCaption("")
        if getattr(self, "caption_widget", None) is not None:
            self.caption_widget.set_caption("")
            self.caption_widget.set_image_path(
                str(getattr(self, "imagePath", "") or "")
            )
        return bool(fallback_shapes)

    def loadShapes(self, shapes, replace=True, *, preserve_caption: bool = False):
        self._noSelectionSlot = True
        if replace:
            self.labelList.clear()
        for shape in shapes:
            if shape.points and not isinstance(shape.points[0], QtCore.QPointF):
                shape.points = [QtCore.QPointF(x, y) for x, y in shape.points]
            self.addLabel(shape, rebuild_unique=False)
        self.labelList.clearSelection()
        self._noSelectionSlot = False
        rebuild_polygon_topology(shapes)
        self.canvas.loadShapes(shapes, replace=replace)
        if getattr(self, "large_image_view", None) is not None:
            self.large_image_view.set_shapes(self.canvas.shapes)
        if hasattr(self, "_refreshVectorOverlayDock"):
            self._refreshVectorOverlayDock()
        if hasattr(self, "_update_polygon_tool_action_state"):
            try:
                self._update_polygon_tool_action_state()
            except Exception as exc:
                logger.debug(
                    "Failed updating polygon tool action state after loadShapes: %s",
                    exc,
                )
        self._rebuild_unique_label_list()
        if preserve_caption:
            return
        try:
            caption = self.labelFile.get_caption() if self.labelFile else None
        except AttributeError:
            caption = None
        if hasattr(self.canvas, "setCaption"):
            self.canvas.setCaption(caption or "")
        if caption is not None and len(caption) > 0:
            if self.caption_widget is None:
                self.openCaption()
            self.caption_widget.set_caption(caption)
            self.caption_widget.set_image_path(self.filename)
        elif (
            self.caption_widget is not None
            and getattr(self, "video_loader", None) is None
        ):
            self.caption_widget.set_caption("")
            if getattr(self, "filename", None):
                self.caption_widget.set_image_path(self.filename)

    def update_flags_from_file(self, label_file):
        """Update flags from label file with proper validation and error handling."""
        if not hasattr(label_file, "flags"):
            logger.warning("Label file has no flags attribute")
            return

        try:
            if isinstance(label_file.flags, dict):
                from annolid.annotation.negative_frames import (
                    is_negative_frame_flags,
                    strip_system_frame_flags,
                )

                is_negative = is_negative_frame_flags(label_file.flags)
                if hasattr(self.canvas, "setNegativeFrame"):
                    self.canvas.setNegativeFrame(is_negative)

                cleaned_flags = strip_system_frame_flags(label_file.flags)
                new_flags = {
                    str(key).strip(): bool(val)
                    for key, val in cleaned_flags.items()
                    if str(key).strip()
                }
                active_flags = sorted(
                    name for name, active in new_flags.items() if active
                )
                flags_in_frame = ",".join(active_flags) if active_flags else None
                flag_widget = getattr(self, "flag_widget", None)
                if flag_widget is not None and hasattr(
                    flag_widget, "_get_existing_flag_names"
                ):
                    _existing_flags = flag_widget._get_existing_flag_names()
                    for _flag in _existing_flags:
                        if _flag not in new_flags:
                            new_flags[_flag] = False
                flags_controller = getattr(self, "flags_controller", None)
                if flags_controller is not None and hasattr(
                    flags_controller, "load_flags"
                ):
                    setattr(self, "_suppress_flags_canvas_sync", True)
                    try:
                        flags_controller.load_flags(new_flags)
                    finally:
                        setattr(self, "_suppress_flags_canvas_sync", False)
                elif flag_widget is not None and hasattr(flag_widget, "loadFlags"):
                    flag_widget.loadFlags(new_flags)
                if hasattr(self.canvas, "setBehaviorText"):
                    self.canvas.setBehaviorText(flags_in_frame)
            else:
                logger.error(f"Invalid flags format: {type(label_file.flags)}")
        except Exception as e:
            logger.error(f"Error updating flags: {e}")

    def _probe_annotation_store_frame(
        self, label_json_file: str | Path
    ) -> tuple[bool, Optional[Path], Optional[tuple[int, ...]]]:
        """Probe whether ``AnnotationStore`` has a record for ``label_json_file``.

        Returns ``(has_frame, store_path, signature)`` using a single ``stat()``
        call, live write-session buffer awareness, and a bounded LRU cache so
        scrubbing long videos stays fast and reflects in-flight writes.
        """
        try:
            path = Path(label_json_file)
            frame_number = AnnotationStore.frame_number_from_path(path)
            if frame_number is None:
                return False, None, None
            store = AnnotationStore.for_frame_path(path)
            store_path = Path(store.store_path)
            buf_count, buf_write_ns = (
                store.active_buffer_signature()
                if hasattr(store, "active_buffer_signature")
                else (0, -1)
            )
            try:
                stat_result = store_path.stat()
                mtime_ns = int(getattr(stat_result, "st_mtime_ns", 0))
                file_size = int(getattr(stat_result, "st_size", 0))
            except OSError:
                if buf_count <= 0:
                    return False, None, None
                mtime_ns = -1
                file_size = -1

            store_signature: tuple[int, ...] = (
                (mtime_ns, file_size)
                if buf_count == 0 and buf_write_ns < 0
                else (mtime_ns, file_size, int(buf_count), int(buf_write_ns))
            )
            cache = getattr(self, self._FRAME_STORE_HAS_FRAME_CACHE_KEY, None)
            if not isinstance(cache, OrderedDict):
                cache = (
                    OrderedDict(cache.items())
                    if isinstance(cache, dict)
                    else OrderedDict()
                )
                setattr(self, self._FRAME_STORE_HAS_FRAME_CACHE_KEY, cache)
            cache_key = (
                str(store_path),
                int(frame_number),
            )
            cached_value = cache.get(cache_key)
            if isinstance(cached_value, bool):
                # Backward-compatible migration for old cache entries.
                cached_value = {
                    "has_frame": bool(cached_value),
                    "signature": None,
                }
            if isinstance(cached_value, dict):
                cached_has_frame = cached_value.get("has_frame")
                cached_signature = cached_value.get("signature")
                if (
                    isinstance(cached_has_frame, bool)
                    and cached_signature == store_signature
                ):
                    cache.move_to_end(cache_key)
                    return cached_has_frame, store_path, store_signature
            record = store.get_frame_fast(frame_number)
            has_frame = bool(record)
            if isinstance(record, dict):
                record_cache = getattr(
                    self, self._FRAME_STORE_PROBED_RECORD_CACHE_KEY, None
                )
                if not isinstance(record_cache, OrderedDict):
                    record_cache = OrderedDict()
                    setattr(
                        self,
                        self._FRAME_STORE_PROBED_RECORD_CACHE_KEY,
                        record_cache,
                    )
                rec_key = (str(store_path), int(frame_number), store_signature)
                record_cache[rec_key] = record
                record_cache.move_to_end(rec_key)
                max_rec_entries = max(
                    1,
                    int(
                        getattr(
                            self,
                            "_FRAME_STORE_PROBED_RECORD_CACHE_MAX_ENTRIES",
                            16,
                        )
                    ),
                )
                while len(record_cache) > max_rec_entries:
                    record_cache.popitem(last=False)
            cache[cache_key] = {
                "has_frame": bool(has_frame),
                "signature": store_signature,
            }
            cache.move_to_end(cache_key)
            max_entries = max(
                1, int(getattr(self, "_FRAME_STORE_HAS_FRAME_CACHE_MAX_ENTRIES", 2048))
            )
            while len(cache) > max_entries:
                cache.popitem(last=False)
            return has_frame, store_path, store_signature
        except Exception:
            return False, None, None

    def _annotation_store_has_frame(self, label_json_file: str) -> bool:
        """Return True if the annotation store contains a record for the given label path."""
        has_frame, _store_path, _sig = self._probe_annotation_store_frame(
            label_json_file
        )
        return has_frame

    def _label_candidate_cache_token(self, candidate: Path) -> tuple | None:
        """Return a freshness token for on-demand frame label loading."""
        is_json = str(candidate.suffix or "").lower() == ".json"
        file_stat = None
        try:
            if candidate.is_file():
                file_stat = candidate.stat()
        except OSError:
            file_stat = None

        if is_json and file_stat is not None:
            try:
                has_sibling_image = any(
                    candidate.with_suffix(ext).exists()
                    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
                )
                if has_sibling_image:
                    return (
                        "file_manual",
                        str(candidate),
                        int(getattr(file_stat, "st_mtime_ns", 0)),
                        int(getattr(file_stat, "st_size", 0)),
                    )
            except Exception:
                logger.debug(
                    "Failed to check manual label candidate %s.",
                    candidate,
                    exc_info=True,
                )

        # Probe AnnotationStore at most once per candidate lookup.
        store_checked = False
        store_has_frame = False
        store_path: Optional[Path] = None
        store_sig: Optional[tuple[int, ...]] = None
        use_fast_probe = (
            type(self)._annotation_store_has_frame
            is AnnotationLoadingMixin._annotation_store_has_frame
        )

        def _ensure_store_probed() -> None:
            nonlocal store_checked, store_has_frame, store_path, store_sig
            if store_checked:
                return
            store_checked = True
            if use_fast_probe:
                store_has_frame, store_path, store_sig = (
                    self._probe_annotation_store_frame(candidate)
                )
            else:
                store_has_frame = bool(self._annotation_store_has_frame(candidate))
                if store_has_frame:
                    store = AnnotationStore.for_frame_path(candidate)
                    cand_store_path = Path(store.store_path)
                    try:
                        st = cand_store_path.stat()
                        store_path = cand_store_path
                        store_sig = (
                            int(getattr(st, "st_mtime_ns", 0)),
                            int(getattr(st, "st_size", 0)),
                        )
                    except OSError:
                        store_path = None
                        store_sig = None

        prefer_store = bool(
            getattr(self, "_PREFER_ANNOTATION_STORE_OVER_FRAME_JSON", True)
        )
        if prefer_store and is_json:
            try:
                _ensure_store_probed()
                if store_has_frame and store_path is not None and store_sig is not None:
                    return (
                        "store_preferred",
                        str(candidate),
                        str(store_path),
                        *store_sig,
                    )
            except Exception:
                logger.debug(
                    "Failed to resolve store-preferred token for %s.",
                    candidate,
                    exc_info=True,
                )

        if file_stat is not None:
            return (
                "file",
                str(candidate),
                int(getattr(file_stat, "st_mtime_ns", 0)),
                int(getattr(file_stat, "st_size", 0)),
            )

        try:
            _ensure_store_probed()
            if not store_has_frame:
                return None
            if store_path is not None and store_sig is not None:
                return (
                    "store",
                    str(candidate),
                    str(store_path),
                    *store_sig,
                )
            return ("store", str(candidate), "unknown")
        except Exception:
            logger.debug(
                "Failed to resolve annotation-store cache token for %s.",
                candidate,
                exc_info=True,
            )
        return None

    def _load_store_backed_label_file(self, candidate: Path):
        try:
            frame_number = AnnotationStore.frame_number_from_path(candidate)
            if frame_number is None:
                return None
            store = AnnotationStore.for_frame_path(candidate)
            record = None
            record_cache = getattr(
                self, self._FRAME_STORE_PROBED_RECORD_CACHE_KEY, None
            )
            if isinstance(record_cache, OrderedDict) and record_cache:
                store_path = Path(store.store_path)
                buf_count, buf_write_ns = (
                    store.active_buffer_signature()
                    if hasattr(store, "active_buffer_signature")
                    else (0, -1)
                )
                try:
                    st = store_path.stat()
                    mtime_ns = int(getattr(st, "st_mtime_ns", 0))
                    file_size = int(getattr(st, "st_size", 0))
                except OSError:
                    mtime_ns = -1
                    file_size = -1
                store_signature: tuple[int, ...] = (
                    (mtime_ns, file_size)
                    if buf_count == 0 and buf_write_ns < 0
                    else (mtime_ns, file_size, int(buf_count), int(buf_write_ns))
                )
                rec_key = (str(store_path), int(frame_number), store_signature)
                cached_record = record_cache.pop(rec_key, None)
                if isinstance(cached_record, dict):
                    record = cached_record
            if record is None:
                record = store.get_frame_fast(frame_number)
            if not isinstance(record, dict):
                return None
            return build_store_backed_label_file(
                record,
                candidate,
                frame_number=frame_number,
                standard_record_keys=self._STORE_STANDARD_RECORD_KEYS,
            )
        except Exception:
            logger.debug(
                "Failed to load store-backed frame payload for %s.",
                candidate,
                exc_info=True,
            )
            return None

    def _frame_label_index_cache_get(self, cache_key: tuple, signature: tuple):
        return _frame_annotation_cache_controller_for(self).frame_label_index_cache_get(
            cache_key, signature
        )

    def _frame_label_index_cache_set(
        self,
        cache_key: tuple,
        signature: tuple,
        value,
    ) -> None:
        _frame_annotation_cache_controller_for(self).frame_label_index_cache_set(
            cache_key, signature, value
        )

    def _manual_label_frames_for_dir(self, directory: Path) -> dict[int, Path]:
        return _frame_annotation_cache_controller_for(self).manual_label_frames_for_dir(
            directory
        )

    def _annotation_store_frames_for_candidate(self, candidate: Path) -> list[int]:
        return _frame_annotation_cache_controller_for(
            self
        ).annotation_store_frames_for_candidate(candidate)

    @staticmethod
    def _nearest_frame_at_or_before(
        frame_number: int,
        candidate_frames: list[int],
    ) -> Optional[int]:
        return nearest_frame_at_or_before(frame_number, candidate_frames)

    @staticmethod
    def _generated_store_candidate_path(directory: Path, frame_number: int) -> Path:
        return generated_store_candidate_path(directory, frame_number)

    def _resolve_sparse_frame_label_candidate(
        self,
        frame_number: int,
        frame_path: Optional[Path],
        label_candidates: list[Path],
    ) -> Optional[Path]:
        return _frame_annotation_cache_controller_for(
            self
        ).resolve_sparse_frame_label_candidate(
            frame_number, frame_path, label_candidates
        )

    def _label_file_cache_get(self, candidate: Path, token: tuple):
        return _frame_annotation_cache_controller_for(self).label_file_cache_get(
            candidate, token
        )

    def _label_file_cache_set(self, candidate: Path, token: tuple, label_file) -> None:
        _frame_annotation_cache_controller_for(self).label_file_cache_set(
            candidate, token, label_file
        )

    def _clear_frame_annotation_caches(self) -> None:
        _frame_annotation_cache_controller_for(self).clear_frame_annotation_caches()

    def _enqueue_neighbor_label_prefetch(
        self, frame_number: int, frame_path: Optional[Path]
    ) -> None:
        _frame_annotation_cache_controller_for(self).enqueue_neighbor_label_prefetch(
            frame_number, frame_path
        )

    def _frame_path_for_index(
        self, frame_index: int, fallback_path: Optional[Path]
    ) -> Optional[Path]:
        return _frame_annotation_cache_controller_for(self).frame_path_for_index(
            frame_index, fallback_path
        )

    def _prefetch_label_for_frame(
        self, frame_index: int, fallback_path: Optional[Path]
    ) -> None:
        _frame_annotation_cache_controller_for(self).prefetch_label_for_frame(
            frame_index,
            fallback_path,
            label_file_cls=LabelFile,
        )

    def _drain_label_prefetch_queue(
        self,
        fallback_path: Optional[Path],
        *,
        video_token: Optional[str] = None,
    ) -> None:
        _frame_annotation_cache_controller_for(self).drain_label_prefetch_queue(
            fallback_path, video_token=video_token
        )

    def _annotation_store_frame_count(self) -> int:
        """Return the number of frames currently stored in the annotation store."""
        return _frame_annotation_cache_controller_for(
            self
        ).annotation_store_frame_count()

    def _tracking_rows_for_frame(self, frame_number: int) -> list[dict]:
        """Return tracking CSV rows for a frame without scanning the whole table."""
        return _frame_annotation_cache_controller_for(self).tracking_rows_for_frame(
            frame_number
        )

    def _tracking_shape_cache_token(self):
        return _frame_annotation_cache_controller_for(self).tracking_shape_cache_token()

    def _tracking_shape_cache_get(
        self, frame_number: int, *, decode_segmentation: bool
    ) -> Optional[list[Shape]]:
        return _frame_annotation_cache_controller_for(self).tracking_shape_cache_get(
            frame_number, decode_segmentation=decode_segmentation
        )

    def _tracking_shape_cache_set(
        self, frame_number: int, *, decode_segmentation: bool, shapes: list[Shape]
    ) -> None:
        _frame_annotation_cache_controller_for(self).tracking_shape_cache_set(
            frame_number, decode_segmentation=decode_segmentation, shapes=shapes
        )

    def _tracking_shapes_for_frame(
        self, frame_number: int, *, decode_segmentation: bool
    ) -> list[Shape]:
        return _frame_annotation_cache_controller_for(self).tracking_shapes_for_frame(
            frame_number,
            decode_segmentation=decode_segmentation,
            pred_dict_to_labelme_fn=pred_dict_to_labelme,
        )

    def _iter_frame_label_candidates(
        self, frame_number: int, frame_path: Optional[Path]
    ) -> list[Path]:
        """Return possible annotation paths for a given frame."""
        return _frame_annotation_cache_controller_for(self).iter_frame_label_candidates(
            frame_number, frame_path
        )

    def loadPredictShapes(self, frame_number, filename):
        if self.caption_widget is not None:
            self.caption_widget.set_image_path(filename)

        frame_path = Path(filename) if filename else None
        persistent_zone_shapes = self._persistent_zone_shapes_for_frame(frame_path)
        label_candidates = self._iter_frame_label_candidates(frame_number, frame_path)
        sparse_candidate = None
        forced_start_frame = getattr(self, "_prediction_forced_start_frame", None)
        config = getattr(self, "_config", {}) or {}
        keep_prev_enabled = bool(config.get("keep_prev", False))
        allow_sparse_fallback = keep_prev_enabled
        try:
            if forced_start_frame is not None and int(frame_number) >= int(
                forced_start_frame
            ):
                allow_sparse_fallback = False
        except Exception:
            allow_sparse_fallback = keep_prev_enabled

        if allow_sparse_fallback:
            sparse_candidate = self._resolve_sparse_frame_label_candidate(
                int(frame_number),
                frame_path,
                label_candidates,
            )
        sparse_label_candidate = None
        if sparse_candidate is not None and sparse_candidate not in label_candidates:
            sparse_label_candidate = sparse_candidate
            label_candidates = [*label_candidates, sparse_candidate]

        seen_candidates: set[Path] = set()
        label_loaded = False
        for candidate in label_candidates:
            if candidate in seen_candidates:
                continue
            seen_candidates.add(candidate)

            cache_token = self._label_candidate_cache_token(candidate)
            if cache_token is None:
                continue

            label_file = self._label_file_cache_get(candidate, cache_token)
            if label_file is None:
                try:
                    token_kind = str(cache_token[0]) if cache_token else ""
                    if token_kind in {"store_preferred", "store"}:
                        label_file = self._load_store_backed_label_file(candidate)
                        if label_file is None:
                            continue
                    else:
                        label_file = LabelFile(
                            str(candidate),
                            is_video_frame=True,
                        )
                except LabelFileError as exc:
                    logger.error(
                        "Failed to load label file %s: %s",
                        candidate,
                        exc,
                    )
                    continue
                except Exception as exc:
                    logger.error(
                        "Unexpected error loading label file %s: %s",
                        candidate,
                        exc,
                    )
                    continue
                self._label_file_cache_set(candidate, cache_token, label_file)

            try:
                self.labelFile = label_file
                self.otherData = dict(getattr(label_file, "otherData", {}) or {})
                self.canvas.setBehaviorText(None)
                frame_shapes = self._materialize_label_shapes(label_file.shapes)
                if (
                    sparse_label_candidate is not None
                    and candidate == sparse_label_candidate
                ):
                    frame_shapes = [
                        shape for shape in frame_shapes if not is_zone_shape(shape)
                    ]
                if any(is_zone_shape(shape) for shape in frame_shapes):
                    self.zone_path = str(candidate)
                if persistent_zone_shapes:
                    frame_shapes = self._merge_persistent_zones_into_shapes(
                        frame_shapes,
                        frame_path,
                        persistent_zone_shapes=persistent_zone_shapes,
                    )
            except Exception:
                logger.debug(
                    "Failed to prepare loaded label payload from %s.",
                    candidate,
                    exc_info=True,
                )
                continue

            canvas = getattr(self, "canvas", None)
            if canvas is not None and hasattr(canvas, "shapesBackups"):
                canvas.shapesBackups = []
            if canvas is not None and hasattr(canvas, "shapesRedoBackups"):
                canvas.shapesRedoBackups = []
            self.loadShapes(frame_shapes)
            label_loaded = True

            try:
                self.update_flags_from_file(label_file)
            except Exception:
                logger.debug(
                    "Failed to update flags from loaded label payload %s.",
                    candidate,
                    exc_info=True,
                )

            try:
                behavior_text = getattr(self.canvas, "current_behavior_text", None)
                if (
                    behavior_text
                    and len(behavior_text) > 1
                    and "other" not in behavior_text.lower()
                ):
                    self.add_highlighted_mark(
                        self.frame_number, mark_type=behavior_text
                    )
            except Exception:
                logger.debug(
                    "Failed to add highlighted mark for loaded label payload %s.",
                    candidate,
                    exc_info=True,
                )

            try:
                caption = label_file.get_caption()
                if hasattr(self.canvas, "setCaption"):
                    self.canvas.setCaption(caption or "")
                if caption is not None and len(caption) > 0:
                    if self.caption_widget is None:
                        self.openCaption()
                    self.caption_widget.set_caption(caption)
                elif self.caption_widget is not None:
                    applied = self._apply_timeline_caption_if_available(
                        frame_number, only_if_empty=False
                    )
                    if not applied:
                        self.caption_widget.set_caption("")
            except Exception:
                logger.debug(
                    "Failed to update caption from loaded label payload %s.",
                    candidate,
                    exc_info=True,
                )
            break

        if label_loaded:
            canvas_obj = getattr(self, "canvas", None)
            if canvas_obj is not None and hasattr(canvas_obj, "recordPoseTrailFrame"):
                try:
                    canvas_obj.recordPoseTrailFrame(frame_number)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug(
                        "Failed recording pose trail frame %s from prediction load: %s",
                        frame_number,
                        exc,
                    )
            self._enqueue_neighbor_label_prefetch(frame_number, frame_path)
            return True

        # Do not fall back to tracking CSV for shape overlays in the frame loader.
        self.labelFile = None
        self.otherData = {}
        fallback_shapes: list[Shape] = []
        if persistent_zone_shapes:
            fallback_shapes = self._merge_persistent_zones_into_shapes(
                fallback_shapes,
                frame_path,
                persistent_zone_shapes=persistent_zone_shapes,
            )
        canvas = getattr(self, "canvas", None)
        if canvas is not None and hasattr(canvas, "setNegativeFrame"):
            canvas.setNegativeFrame(False)
        if canvas is not None and hasattr(canvas, "setBehaviorText"):
            canvas.setBehaviorText(None)
        if canvas is not None and hasattr(canvas, "shapesBackups"):
            canvas.shapesBackups = []
        if canvas is not None and hasattr(canvas, "shapesRedoBackups"):
            canvas.shapesRedoBackups = []
        if hasattr(self, "update_flags_from_file"):
            try:
                self.update_flags_from_file(SimpleNamespace(flags={}))
            except Exception:
                logger.debug(
                    "Failed clearing file flags for unlabeled frame %s.",
                    frame_number,
                    exc_info=True,
                )
        self.loadShapes(fallback_shapes)
        if canvas is not None and hasattr(canvas, "recordPoseTrailFrame"):
            try:
                canvas.recordPoseTrailFrame(frame_number)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug(
                    "Failed recording pose trail frame %s from fallback prediction load: %s",
                    frame_number,
                    exc,
                )
        if self.caption_widget is not None:
            try:
                applied = self._apply_timeline_caption_if_available(
                    frame_number, only_if_empty=False
                )
                if not applied:
                    if canvas is not None and hasattr(canvas, "setCaption"):
                        canvas.setCaption("")
                    self.caption_widget.set_caption("")
            except Exception:
                logger.debug(
                    "Failed to sync caption for unlabeled frame %s.",
                    frame_number,
                    exc_info=True,
                )
        elif canvas is not None and hasattr(canvas, "setCaption"):
            canvas.setCaption("")
        return False

    def _resolve_label_file_cls(self):
        return LabelFile


__all__ = [
    "AnnotationBrain3DMixin",
    "AnnotationLoadingMixin",
    "AnnotationZoneOverlayMixin",
    "STORE_STANDARD_RECORD_KEYS",
    "build_fast_tracking_bbox_shape",
    "build_store_backed_label_file",
    "generated_store_candidate_path",
    "materialize_label_shapes",
    "nearest_frame_at_or_before",
    "normalize_tracking_row",
]
