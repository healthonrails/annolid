from __future__ import annotations

import io
import json
import os
import os.path as osp
import time
from pathlib import Path
from typing import Any, Set

from PIL import Image
from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt

from annolid.annotation.shape_io import serialize_shape
from annolid.annotation.timestamps import convert_frame_number_to_time
from annolid.gui.label_file import LabelFile, LabelFileError
from annolid.gui.window_base import utils
from annolid.infrastructure import (
    AnnotationStore,
    atomic_write_json,
    atomic_write_text,
)
from annolid.infrastructure.filesystem import (
    get_frame_number_from_json,
)
from annolid.utils.logger import logger
from annolid.annotation.negative_frames import (
    NEGATIVE_FRAME_FLAG,
    discover_negative_frame_indices,
    is_negative_frame_payload,
    set_negative_frame_flag,
)
from annolid.utils.zone_shapes import is_zone_shape_payload


class _LabelStatsTaskSignals(QtCore.QObject):
    finished = QtCore.Signal(str, object)


class _LabelStatsTask(QtCore.QRunnable):
    def __init__(self, index_file: str, project_root: str | None) -> None:
        super().__init__()
        self.index_file = str(index_file)
        self.project_root = str(project_root) if project_root else None
        self.signals = _LabelStatsTaskSignals()

    @QtCore.Slot()
    def run(self) -> None:
        try:
            from annolid.datasets.label_index_stats import update_label_stats_snapshot

            result: Any = update_label_stats_snapshot(
                index_file=Path(self.index_file),
                project_root=Path(self.project_root) if self.project_root else None,
            )
        except Exception as exc:
            result = exc
        self.signals.finished.emit(self.index_file, result)


class PersistenceLifecycleMixin:
    """Label persistence, title/state updates, and prediction cleanup helpers."""

    _autosave_timer: QtCore.QTimer | None = None

    def _is_auto_save_enabled(self) -> bool:
        action = getattr(getattr(self, "actions", None), "saveAuto", None)
        if action is not None:
            try:
                return bool(action.isChecked())
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed reading saveAuto checked state: %s", exc)
        return bool((self._config or {}).get("auto_save", False))

    def _ensure_autosave_timer(self) -> QtCore.QTimer:
        timer = getattr(self, "_autosave_timer", None)
        if timer is None:
            timer = QtCore.QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._run_auto_save)
            self._autosave_timer = timer
        return timer

    def _schedule_auto_save(self) -> None:
        if not self.filename:
            return
        timer = self._ensure_autosave_timer()
        # Debounce shape edits so drag/move operations do not spam disk writes.
        timer.start(700)

    def _has_pending_frame_seek(self) -> bool:
        pending = getattr(self, "_pending_frame_seek", None)
        if pending is None:
            return False
        if (
            getattr(self, "video_loader", None) is None
            and getattr(self, "frame_loader", None) is None
        ):
            return False
        return getattr(self, "_last_rendered_frame_number", None) != int(pending)

    def _run_auto_save(self) -> None:
        if not self._is_auto_save_enabled() or not self.filename or not self.dirty:
            return
        if self._has_pending_frame_seek():
            logger.debug(
                "Skipping auto-save while async seek to frame %s is pending.",
                getattr(self, "_pending_frame_seek", None),
            )
            return
        try:
            self.saveFile()
        except Exception as exc:
            logger.debug("Auto-save failed: %s", exc)

    def _cancel_auto_save(self) -> None:
        timer = getattr(self, "_autosave_timer", None)
        if timer is not None:
            timer.stop()

    def _get_pil_image_from_state(self) -> Image.Image | None:
        source_image = self.imageData
        if source_image is None:
            candidate = getattr(self, "image", None)
            if isinstance(candidate, QtGui.QImage) and not candidate.isNull():
                source_image = candidate
            else:
                return None

        if isinstance(source_image, bytes):
            try:
                pil_image = Image.open(io.BytesIO(source_image))
            except Exception as e:
                logger.error(f"Failed to load PIL Image from bytes: {e}")
                return None
        elif isinstance(source_image, Image.Image):
            pil_image = source_image
        elif isinstance(source_image, QtGui.QImage):
            qimage = QtGui.QImage(source_image)
            image_bytes = self._qimage_to_bytes(qimage)
            if image_bytes is None:
                logger.error("Failed to serialize QImage to bytes for saving.")
                return None
            try:
                with io.BytesIO(image_bytes) as buffer:
                    pil_image = Image.open(buffer)
                    pil_image.load()
            except Exception as e:
                logger.error(f"Failed to convert QImage to PIL Image: {e}")
                return None
        else:
            # Some callers may store QImage-like wrappers. Try Qt conversion
            # without importing additional Qt binding helper modules.
            try:
                qimage = QtGui.QImage(source_image)
            except Exception:
                qimage = QtGui.QImage()
            if not qimage.isNull():
                image_bytes = self._qimage_to_bytes(qimage)
                if image_bytes is None:
                    logger.error("Failed to serialize QImage-like object for saving.")
                    return None
                try:
                    with io.BytesIO(image_bytes) as buffer:
                        pil_image = Image.open(buffer)
                        pil_image.load()
                except Exception as e:
                    logger.error(
                        f"Failed to convert QImage-like object to PIL Image: {e}"
                    )
                    return None
                if pil_image.mode != "RGB":
                    return pil_image.convert("RGB")
                return pil_image
            logger.warning(
                f"self.imageData is of an unexpected type ({type(source_image)}). "
                "Cannot convert to PIL.Image for saving."
            )
            return None

        if pil_image.mode != "RGB":
            return pil_image.convert("RGB")

        return pil_image

    def _should_embed_image_data(self, *, save_image_data: bool) -> bool:
        enabled = bool(save_image_data and (self._config or {}).get("store_data", True))
        if bool(getattr(self, "video_file", None)) and not bool(
            (self._config or {}).get("store_video_frame_data", False)
        ):
            enabled = False
        if hasattr(self, "_has_large_image_page_navigation") and bool(
            self._has_large_image_page_navigation()
        ):
            enabled = False
        return enabled

    def saveLabels(self, filename, save_image_data=True, *, _is_backup_copy=False):
        if not _is_backup_copy and self._has_pending_frame_seek():
            logger.warning(
                "Refusing to save labels to %s while async seek to frame %s is still pending.",
                filename,
                getattr(self, "_pending_frame_seek", None),
            )
            if hasattr(self, "status"):
                try:
                    self.status(
                        self.tr("Waiting for frame to finish loading before saving…")
                    )
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed updating status bar while waiting for frame load: %s",
                        exc,
                    )
            return False
        dirty_hook = getattr(self, "_onAnnotationDirty", None)
        if callable(dirty_hook):
            try:
                dirty_hook()
            except Exception:
                logger.debug(
                    "Annotation dirty hook failed before save.",
                    exc_info=True,
                )
        prepare_brain3d_save = getattr(self, "_brain3d_prepare_save", None)
        if callable(prepare_brain3d_save):
            try:
                prepare_brain3d_save(str(filename))
            except Exception:
                logger.debug(
                    "Brain3D pre-save synchronization hook failed.",
                    exc_info=True,
                )
        lf = LabelFile()
        has_zone_shapes = False

        def format_shape(s):
            nonlocal has_zone_shapes
            point_labels = getattr(s, "point_labels", None) or []
            has_non_default_point_labels = any(
                val != 1 for val in point_labels
            ) or bool(getattr(s, "_has_explicit_point_labels", False))
            data = serialize_shape(
                s,
                include_manual_tag=True,
                sanitize_flags=False,
                include_null_mask=True,
                include_point_labels=has_non_default_point_labels,
            )
            if is_zone_shape_payload(data):
                has_zone_shapes = True
            return data

        shapes = [format_shape(item.shape()) for item in self.labelList]
        flags = {}
        if self.flag_widget:
            flags = {
                _flag: True
                for _flag in self.flag_widget._get_existing_flag_names()
                if self.is_behavior_active(self.frame_number, _flag)
            }

        skipped_overlay_labels: set[str] = set()
        skipped_resolver = getattr(
            self, "_behavior_label_skipped_overlay_labels_for_frame", None
        )
        if callable(skipped_resolver):
            try:
                skipped_overlay_labels = {
                    str(lbl).strip()
                    for lbl in (skipped_resolver(self.frame_number) or ())
                    if str(lbl).strip()
                }
            except Exception:
                skipped_overlay_labels = set()
        overlay_items = getattr(self.canvas, "_behavior_overlay_items", None) or ()
        for item in overlay_items:
            if str(getattr(item, "kind", "") or "").strip().lower() == "skipped":
                lbl = str(getattr(item, "label", "") or "").strip()
                if lbl:
                    skipped_overlay_labels.add(lbl)

        if self.canvas.current_behavior_text is not None:
            behaviors = self.canvas.current_behavior_text.split(",")
            for behavior in behaviors:
                cleaned_behavior = behavior.strip()
                if (
                    cleaned_behavior
                    and cleaned_behavior != NEGATIVE_FRAME_FLAG
                    and cleaned_behavior not in skipped_overlay_labels
                ):
                    flags[cleaned_behavior] = True

        is_negative_frame = bool(
            getattr(self.canvas, "isNegativeFrame", lambda: False)()
        )
        flags = set_negative_frame_flag(flags, is_negative_frame)
        try:
            raw_image_source = str(
                getattr(self, "imagePath", "") or getattr(self, "filename", "") or ""
            )
            if raw_image_source and osp.isdir(raw_image_source) and self.filename:
                raw_image_source = str(self.filename)
            label_dir = osp.dirname(osp.abspath(str(filename)))
            serialized_image_path = ""
            if raw_image_source:
                abs_image_source = osp.abspath(raw_image_source)
                if osp.dirname(abs_image_source) == label_dir:
                    serialized_image_path = Path(abs_image_source).name
                else:
                    try:
                        rel_path = osp.relpath(abs_image_source, label_dir)
                        serialized_image_path = (
                            Path(rel_path).as_posix()
                            if rel_path not in {"", "."}
                            else Path(abs_image_source).name
                        )
                    except ValueError:
                        serialized_image_path = Path(abs_image_source).name
            imageData = None
            save_embedded_image_data = self._should_embed_image_data(
                save_image_data=bool(save_image_data)
            )
            if save_embedded_image_data:
                pil_image_to_save = self._get_pil_image_from_state()
                if pil_image_to_save:
                    imageData = utils.img_pil_to_data(pil_image_to_save)

            image_height = self.image.height()
            image_width = self.image.width()
            large_backend = getattr(self, "large_image_backend", None)
            if large_backend is not None:
                try:
                    image_width, image_height = large_backend.get_level_shape(0)
                except Exception as exc:
                    logger.debug(
                        "Failed reading large-image level 0 shape while saving: %s",
                        exc,
                    )

            other_data = dict(self.otherData or {})
            if hasattr(self, "_has_large_image_page_navigation") and bool(
                self._has_large_image_page_navigation()
            ):
                raw_source = str(getattr(self, "imagePath", "") or "")
                rel_source = ""
                if raw_source:
                    try:
                        rel_source = osp.relpath(raw_source, label_dir)
                    except ValueError:
                        rel_source = Path(raw_source).name
                page_meta = dict(other_data.get("large_image_page") or {})
                if isinstance(page_meta.get("source_label_paths"), list):
                    clean_srcs = []
                    for sp in page_meta["source_label_paths"]:
                        sp_str = str(sp or "")
                        if sp_str:
                            try:
                                clean_srcs.append(osp.relpath(sp_str, label_dir))
                            except ValueError:
                                clean_srcs.append(Path(sp_str).name)
                    page_meta["source_label_paths"] = clean_srcs
                page_meta.update(
                    {
                        "page_index": int(getattr(self, "frame_number", 0) or 0),
                        "page_count": int(getattr(self, "num_frames", 1) or 1),
                        "label_path": Path(str(filename)).name,
                        "source_path": rel_source,
                    }
                )
                other_data["large_image_page"] = page_meta

            if osp.dirname(filename) and not osp.exists(osp.dirname(filename)):
                os.makedirs(osp.dirname(filename))
            lf.save(
                filename=filename,
                shapes=shapes,
                imagePath=serialized_image_path,
                imageData=imageData,
                imageHeight=image_height,
                imageWidth=image_width,
                otherData=other_data,
                flags=flags,
                caption=self.canvas.getCaption(),
            )
            if _is_backup_copy:
                return True
            invalidate_zones = getattr(self, "_invalidate_zone_overlay_cache", None)
            if callable(invalidate_zones):
                try:
                    invalidate_zones(Path(filename).parent)
                except Exception as exc:
                    logger.debug(
                        "Failed invalidating zone overlay cache for %s: %s",
                        filename,
                        exc,
                    )
            if has_zone_shapes:
                self.zone_path = filename

            self.labelFile = lf
            items = self.fileListWidget.findItems(self.imagePath, Qt.MatchExactly)
            if not items and self.filename and self.filename != self.imagePath:
                items = self.fileListWidget.findItems(
                    str(self.filename), Qt.MatchExactly
                )
            if len(items) > 0:
                if len(items) != 1:
                    raise RuntimeError("There are duplicate files.")
                file_list_widget = getattr(self, "fileListWidget", None)
                if isinstance(file_list_widget, QtCore.QObject):
                    with QtCore.QSignalBlocker(file_list_widget):
                        items[0].setCheckState(Qt.Checked)
                        items[0].setData(Qt.UserRole, True)
                        items[0].setForeground(QtGui.QBrush())
                else:
                    items[0].setCheckState(Qt.Checked)
                    items[0].setData(Qt.UserRole, True)
                    items[0].setForeground(QtGui.QBrush())
            if (shapes or is_negative_frame) and self.video_file:
                self.video_manager_widget.json_saved.emit(self.video_file, filename)
                logger.debug(
                    f"Emitted VideoManagerWidget.json_saved for video: {self.video_file}, JSON: {filename}"
                )
            frame_num = getattr(self, "frame_number", None)
            if frame_num is not None:
                set_neg_mark = getattr(self, "_set_negative_frame_slider_mark", None)
                if callable(set_neg_mark):
                    try:
                        set_neg_mark(int(frame_num), bool(is_negative_frame))
                    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                        logger.debug(
                            "Failed updating negative frame slider mark for frame %s: %s",
                            frame_num,
                            exc,
                        )
                queue_widget = getattr(self, "frame_selection_queue_widget", None)
                if queue_widget is not None:
                    try:
                        queue_widget.mark_frame_labeled(
                            int(frame_num),
                            labeled=bool(shapes or is_negative_frame),
                            negative=bool(is_negative_frame),
                        )
                    except Exception as exc:
                        logger.debug(
                            "Failed marking frame %s labeled in selection queue: %s",
                            frame_num,
                            exc,
                        )
            return True
        except (LabelFileError, OSError, ValueError) as e:
            self.errorMessage(
                self.tr("Error saving label data"), self.tr("<b>%s</b>") % e
            )
            return False

    def _saveFile(self, filename):
        save_started = time.perf_counter()
        stage_started = save_started
        stage_times: dict[str, float] = {}
        json_saved = self.saveLabels(filename)
        stage_times["json"] = time.perf_counter() - stage_started
        if filename and json_saved:
            stage_started = time.perf_counter()
            self.changed_json_stats[filename] = (
                self.changed_json_stats.get(filename, 0) + 1
            )
            if (
                self.changed_json_stats[filename] >= 1
                and self._pred_res_folder_suffix in filename
            ):
                changed_folder = str(Path(filename).parent)
                if "_edited" not in changed_folder:
                    changed_folder = Path(changed_folder + "_edited")
                else:
                    changed_folder = Path(changed_folder)
                if not changed_folder.exists():
                    changed_folder.mkdir(exist_ok=True, parents=True)
                changed_filename = changed_folder / Path(filename).name
                _ = self.saveLabels(str(changed_filename), _is_backup_copy=True)
                _ = self._saveImageFile(str(changed_filename.with_suffix(".png")))
            stage_times["edited_copy"] = time.perf_counter() - stage_started

            stage_started = time.perf_counter()
            image_filename = self._saveImageFile(filename)
            stage_times["image"] = time.perf_counter() - stage_started

            stage_started = time.perf_counter()
            index_file = self._auto_collect_labelme_pair(filename, image_filename)
            self._schedule_label_stats_update(index_file=index_file)
            stage_times["index"] = time.perf_counter() - stage_started

            stage_started = time.perf_counter()
            self._save_ai_mask_renders(image_filename)
            stage_times["mask_renders"] = time.perf_counter() - stage_started

            stage_started = time.perf_counter()
            self.addRecentFile(filename)
            label_file = self._getLabelFile(filename)
            self._register_saved_file(image_filename, label_file)

            if self.caption_widget is not None:
                self.caption_widget.set_image_path(image_filename)

            auto_advance_queue = False
            if self.video_results_folder:
                try:
                    frame_number = AnnotationStore.frame_number_from_path(filename)
                    add_seed_mark = getattr(
                        self,
                        "_add_manual_seed_slider_mark",
                        None,
                    )
                    if frame_number is not None and callable(add_seed_mark):
                        add_seed_mark(frame_number)
                    is_negative = bool(
                        getattr(
                            getattr(self, "canvas", None),
                            "isNegativeFrame",
                            lambda: False,
                        )()
                    )
                    set_neg_mark = getattr(
                        self,
                        "_set_negative_frame_slider_mark",
                        None,
                    )
                    if frame_number is not None and callable(set_neg_mark):
                        set_neg_mark(frame_number, is_negative)
                    queue_widget = getattr(self, "frame_selection_queue_widget", None)
                    if frame_number is not None and queue_widget is not None:
                        canvas_shapes = getattr(
                            getattr(self, "canvas", None), "shapes", None
                        )
                        has_shapes = bool(canvas_shapes)
                        auto_advance_queue = bool(
                            queue_widget.mark_frame_labeled(
                                int(frame_number),
                                labeled=bool(has_shapes or is_negative),
                                negative=is_negative,
                            )
                        )
                except Exception:
                    logger.debug(
                        "Failed to add manual seed mark after save.",
                        exc_info=True,
                    )

            self.setClean()
            if auto_advance_queue:
                queue_widget = getattr(self, "frame_selection_queue_widget", None)
                if queue_widget is not None:
                    QtCore.QTimer.singleShot(0, queue_widget.jump_to_next_unlabeled)
            stage_times["ui"] = time.perf_counter() - stage_started

        total_elapsed = time.perf_counter() - save_started
        if total_elapsed >= 0.25:
            logger.info(
                "Annotation save completed in %.3fs (%s).",
                total_elapsed,
                ", ".join(
                    f"{name}={elapsed:.3f}s" for name, elapsed in stage_times.items()
                ),
            )

    def _register_saved_file(self, image_filename: str, label_file: str) -> None:
        known_paths = getattr(self, "_known_file_paths", None)
        if isinstance(known_paths, set):
            is_known = image_filename in known_paths
        else:
            is_known = image_filename in self.imageList
        if not is_known:
            self.imageList.append(image_filename)
        self._addItem(image_filename, label_file)

    def _resolve_label_index_file(self) -> str:
        index_file = os.environ.get("ANNOLID_LABEL_INDEX_FILE", "").strip()
        if not index_file:
            index_file = (self.config or {}).get(
                "label_index_file"
            ) or self.settings.value("dataset/label_index_file", "", type=str)
        dataset_root = (
            os.environ.get("ANNOLID_LABEL_COLLECTION_DIR")
            or (self.config or {}).get("label_collection_dir")
            or self.settings.value("dataset/label_collection_dir", "", type=str)
        )
        dataset_root_path = Path(dataset_root).expanduser() if dataset_root else None
        try:
            from annolid.datasets.labelme_collection import (
                default_label_index_path,
                resolve_label_index_path,
            )
        except Exception:
            if not index_file:
                if dataset_root_path is not None:
                    index_file = str(
                        (
                            dataset_root_path.resolve()
                            / "logs"
                            / "label_index"
                            / "annolid_dataset.jsonl"
                        )
                    )
                else:
                    index_file = str(
                        (
                            Path.home()
                            / ".annolid"
                            / "logs"
                            / "label_index"
                            / "annolid_dataset.jsonl"
                        )
                        .expanduser()
                        .resolve()
                    )
            elif (
                dataset_root_path is not None
                and not Path(index_file).expanduser().is_absolute()
            ):
                index_file = str((dataset_root_path.resolve() / index_file).resolve())
        else:
            if not index_file:
                index_file = str(default_label_index_path(dataset_root_path))
            else:
                index_file = str(
                    resolve_label_index_path(Path(index_file), dataset_root_path)
                )
        return index_file

    def _auto_collect_labelme_pair(self, json_path: str, image_path: str) -> str | None:
        manual_only_env = (
            os.environ.get("ANNOLID_LABEL_INDEX_MANUAL_ONLY", "1").strip().lower()
        )
        manual_only = manual_only_env not in {"0", "false", "no", "off"}
        if manual_only and not self._is_manual_label_json(Path(json_path)):
            logger.debug(
                "Skipping auto label indexing for non-manual JSON: %s", json_path
            )
            return None

        index_file = self._resolve_label_index_file()

        include_empty_value = (
            os.environ.get("ANNOLID_LABEL_INDEX_INCLUDE_EMPTY", "0").strip().lower()
        )
        include_empty = include_empty_value in {"1", "true", "yes", "on"}

        try:
            from annolid.datasets.labelme_collection import index_labelme_pair

            index_labelme_pair(
                json_path=Path(json_path),
                index_file=Path(index_file),
                image_path=Path(image_path) if image_path else None,
                include_empty=include_empty,
                source="annolid_gui",
            )
            return index_file
        except Exception as exc:
            logger.warning("Auto label indexing failed for %s: %s", json_path, exc)
            return None

    def _is_manual_label_json(self, json_path: Path) -> bool:
        """Return True when a LabelMe JSON includes explicit manual-label markers."""
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if is_negative_frame_payload(payload):
            return True
        shapes = payload.get("shapes", [])
        if not isinstance(shapes, list) or not shapes:
            return False
        for shape in shapes:
            if not isinstance(shape, dict):
                continue
            description = str(shape.get("description") or "").lower()
            # Keep backward compatibility with existing "manul" marker typo.
            if "manul" in description or "manual" in description:
                return True
        return False

    def _update_label_stats_from_index(self, *, index_file: str | None) -> None:
        if not index_file:
            return

        project_root = self._resolve_label_stats_project_root()
        try:
            from annolid.datasets.label_index_stats import update_label_stats_snapshot

            stats = update_label_stats_snapshot(
                index_file=Path(index_file),
                project_root=project_root,
            )
        except Exception as exc:
            logger.debug("Failed to update label stats snapshot from index: %s", exc)
            stats = None
        self._apply_label_stats_result(index_file=index_file, stats=stats)

    def _resolve_label_stats_project_root(self) -> Path | None:
        project_root = None
        try:
            current_project = self.project_controller.get_current_project_path()
            if current_project:
                project_root = Path(current_project).expanduser().resolve()
        except Exception:
            project_root = None
        return project_root

    def _schedule_label_stats_update(self, *, index_file: str | None) -> None:
        if not index_file:
            return
        index_key = str(Path(index_file).expanduser().resolve())
        tasks = getattr(self, "_label_stats_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._label_stats_tasks = tasks
        pending = getattr(self, "_label_stats_pending", None)
        if not isinstance(pending, set):
            pending = set()
            self._label_stats_pending = pending

        if index_key in tasks:
            pending.add(index_key)
            return

        project_root = self._resolve_label_stats_project_root()
        task = _LabelStatsTask(
            index_key,
            str(project_root) if project_root is not None else None,
        )
        task.signals.finished.connect(
            self._on_label_stats_task_finished,
            Qt.QueuedConnection,
        )
        tasks[index_key] = task
        QtCore.QThreadPool.globalInstance().start(task)

    @QtCore.Slot(str, object)
    def _on_label_stats_task_finished(self, index_file: str, result: object) -> None:
        tasks = getattr(self, "_label_stats_tasks", {})
        if isinstance(tasks, dict):
            tasks.pop(index_file, None)

        stats = None
        if isinstance(result, Exception):
            logger.debug(
                "Failed to update label stats snapshot from index: %s",
                result,
            )
        elif isinstance(result, dict):
            stats = result
        self._apply_label_stats_result(index_file=index_file, stats=stats)

        pending = getattr(self, "_label_stats_pending", set())
        if isinstance(pending, set) and index_file in pending:
            pending.discard(index_file)
            self._schedule_label_stats_update(index_file=index_file)

    def _apply_label_stats_result(
        self,
        *,
        index_file: str,
        stats: dict[str, object] | None,
    ) -> None:
        if isinstance(stats, dict):
            self.label_stats[str(Path(index_file).expanduser().resolve())] = stats
        try:
            dialog = getattr(self, "_labeling_progress_dashboard_dialog", None)
            dashboard = getattr(dialog, "dashboard", None)
            if dashboard is not None:
                if isinstance(stats, dict) and hasattr(
                    dashboard, "apply_index_stats_snapshot"
                ):
                    dashboard.apply_index_stats_snapshot(stats)
                else:
                    dashboard.refresh_stats()
        except Exception:
            logger.debug(
                "Failed to refresh labeling dashboard after save.", exc_info=True
            )

    def getLabelFile(self):
        if str(self.filename).lower().endswith(".json"):
            label_file = str(self.filename)
        else:
            label_file = osp.splitext(str(self.filename))[0] + ".json"

        return label_file

    def popLabelListMenu(self, point):
        try:
            self.menus.labelList.exec_(self.labelList.mapToGlobal(point))
        except AttributeError:
            return

    def setDirty(self):
        self.actions.undo.setEnabled(self.canvas.isShapeRestorable)
        redo_act = getattr(self.actions, "redo", None)
        if redo_act is not None:
            redo_act.setEnabled(bool(getattr(self.canvas, "isShapeRedoable", False)))
        self.dirty = True
        self.actions.save.setEnabled(True)
        title = "Annolid"
        if self.filename is not None:
            title = self.getTitle(clean=False)
        self.setWindowTitle(title)
        if self._is_auto_save_enabled():
            self._schedule_auto_save()

    def getTitle(self, clean=True):
        title = "Annolid"
        if self.caption_widget is not None:
            self.caption_widget.set_image_path(self.filename)
            if getattr(self.caption_widget, "behavior_widget", None) is not None:
                try:
                    self.caption_widget.behavior_widget.set_current_frame(
                        self.frame_number
                    )
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug(
                        "Failed syncing behavior widget frame to %s: %s",
                        self.frame_number,
                        exc,
                    )
        _filename = os.path.basename(self.filename) if self.filename else ""
        if self.video_loader:
            if self.frame_number is not None:
                self._time_stamp = convert_frame_number_to_time(
                    self.frame_number, self.fps
                )
                if clean:
                    title = f"{title}-Video Timestamp:{self._time_stamp}|Events:{self.behavior_controller.events_count}"
                    title = f"{title}|Frame_number:{self.frame_number}"
                else:
                    title = f"{title}|Video Timestamp:{self._time_stamp}"
                    title = f"{title}|Frame_number:{self.frame_number}*"
        elif _filename:
            if clean:
                title = "{} - {}".format(title, _filename)
            else:
                title = "{} - {}*".format(title, _filename)
        canvas = getattr(self, "canvas", None)
        if canvas is not None and bool(
            getattr(canvas, "isNegativeFrame", lambda: False)()
        ):
            title = f"{title} [NEGATIVE FRAME]"
        return title

    def toggleNegativeFrame(
        self,
        _value=False,
        *,
        confirm_clear_shapes: bool = True,
    ) -> bool:
        """Toggle the explicit Negative (Background) Frame marker on the current frame."""
        canvas = getattr(self, "canvas", None)
        if canvas is None or not hasattr(canvas, "setNegativeFrame"):
            return False
        target = not bool(canvas.isNegativeFrame())

        if target:
            current_shapes = list(getattr(canvas, "shapes", ()) or ())
            non_zone_shapes = []
            zone_shapes = []
            for shape in current_shapes:
                payload = {
                    "label": getattr(shape, "label", ""),
                    "flags": getattr(shape, "flags", {}) or {},
                    "other_data": getattr(shape, "other_data", {}) or {},
                    "description": getattr(shape, "description", ""),
                }
                if is_zone_shape_payload(payload):
                    zone_shapes.append(shape)
                else:
                    non_zone_shapes.append(shape)

            if non_zone_shapes:
                if confirm_clear_shapes:
                    reply = QtWidgets.QMessageBox.question(
                        self,
                        self.tr("Mark as Negative (Background) Frame"),
                        self.tr(
                            "This frame currently has %d annotation shape(s).\n\n"
                            "Marking it as a Negative (Background) Frame will remove those "
                            "shapes (zone shapes are preserved). Continue?"
                        )
                        % len(non_zone_shapes),
                        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                        QtWidgets.QMessageBox.No,
                    )
                    if reply != QtWidgets.QMessageBox.Yes:
                        return False
                if hasattr(self, "loadShapes"):
                    self.loadShapes(zone_shapes, replace=True)
                else:
                    canvas.loadShapes(zone_shapes, replace=True)

        canvas.setNegativeFrame(target)

        if hasattr(self, "setDirty"):
            self.setDirty()
        else:
            try:
                self.setWindowTitle(self.getTitle(clean=False))
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed updating window title after toggling negative frame: %s",
                    exc,
                )
        try:
            msg = (
                self.tr("Marked current frame as Negative (Background) Frame.")
                if target
                else self.tr("Cleared Negative (Background) Frame marker.")
            )
            self.statusBar().showMessage(msg, 3500)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed showing negative frame toggle status message: %s", exc)
        return target

    def deleteAllFuturePredictions(self):
        if not self.video_loader or not self.video_results_folder:
            return

        prediction_folder = Path(self.video_results_folder)
        if not prediction_folder.exists():
            return
        cleanup_started = time.perf_counter()

        try:
            # Deleting future predictions is an explicit "resume from here" action.
            # Keep a one-shot hint so the next prediction run starts at N+1 and
            # treats frame N as the latest seed context.
            self._prediction_forced_start_frame = max(0, int(self.frame_number) + 1)
            self._prediction_forced_end_frame = None
        except Exception:
            self._prediction_forced_start_frame = None
            self._prediction_forced_end_frame = None

        deleted_files = 0
        scan_started = time.perf_counter()
        prediction_artifacts, discovered_seed_frames = (
            self._scan_prediction_json_artifacts(prediction_folder)
        )
        scan_elapsed = time.perf_counter() - scan_started
        seed_frames = sorted(discovered_seed_frames)
        try:
            neg_frames, _conflicts = discover_negative_frame_indices(prediction_folder)
        except Exception:
            neg_frames = set()
        protected_frames: Set[int] = set(seed_frames) | set(neg_frames)
        next_seed = next(
            (int(seed) for seed in seed_frames if int(seed) > int(self.frame_number)),
            None,
        )
        delete_start = int(self.frame_number) + 1
        delete_end = int(next_seed) - 1 if next_seed is not None else None
        if delete_end is not None and int(delete_end) >= int(delete_start):
            try:
                self._prediction_forced_end_frame = int(delete_end)
            except Exception:
                self._prediction_forced_end_frame = None

        logger.info(f"Scanning for future predictions in: {prediction_folder}")
        if next_seed is not None:
            logger.info(
                "Future manual seed detected at frame %s; deleting predicted frames in [%s, %s].",
                next_seed,
                delete_start,
                delete_end,
            )
        else:
            logger.info(
                "No future manual seed detected; deleting all predicted frames after frame %s.",
                self.frame_number,
            )

        json_delete_started = time.perf_counter()
        for prediction_path, frame_number in prediction_artifacts:
            if frame_number <= int(self.frame_number):
                continue
            if next_seed is not None and frame_number >= int(next_seed):
                continue
            if frame_number in protected_frames:
                continue
            if frame_number < int(delete_start):
                continue
            if delete_end is not None and frame_number > int(delete_end):
                continue

            try:
                prediction_path.unlink()
                deleted_files += 1
            except OSError as e:
                logger.error("Failed to delete file %s: %s", prediction_path, e)
        json_delete_elapsed = time.perf_counter() - json_delete_started

        store_removed = 0
        store_prune_started = time.perf_counter()
        try:
            store = AnnotationStore.for_frame_path(
                prediction_folder / f"{prediction_folder.name}_000000000.json"
            )
            if delete_end is None:
                store_removed = store.remove_frames_after(
                    int(self.frame_number), protected_frames=protected_frames
                )
            else:
                store_removed = store.remove_frames_in_range(
                    int(delete_start),
                    int(delete_end),
                    protected_frames=protected_frames,
                )
        except Exception as exc:
            logger.error(
                "Failed to prune annotation store in %s: %s",
                prediction_folder,
                exc,
            )
        store_prune_elapsed = time.perf_counter() - store_prune_started

        post_cleanup_started = time.perf_counter()
        if deleted_files or store_removed:
            clear_annotation_caches = getattr(
                self, "_clear_frame_annotation_caches", None
            )
            if callable(clear_annotation_caches):
                clear_annotation_caches()
            logger.info(
                "%s future prediction JSON(s) removed and %s store record(s) pruned.",
                deleted_files,
                store_removed,
            )
            if self.seekbar:
                self.seekbar.removeMarksByType("predicted")
                self.seekbar.removeMarksByType("predicted_existing")
                self.seekbar.removeMarksByType("prediction_progress")
            self.last_known_predicted_frame = -1
            self.prediction_start_timestamp = 0.0
            if hasattr(self, "_update_progress_bar"):
                self._update_progress_bar(0)
            try:
                self._scan_prediction_folder(str(prediction_folder))
            except Exception as exc:
                logger.debug(
                    "Failed to rescan prediction folder after deletion: %s", exc
                )
            try:
                if delete_end is None:
                    self._prune_tracking_stats_frames(
                        prediction_folder,
                        start_frame=int(delete_start),
                        end_frame=None,
                        protected_frames=protected_frames,
                    )
                else:
                    self._prune_tracking_stats_frames(
                        prediction_folder,
                        start_frame=int(delete_start),
                        end_frame=int(delete_end),
                        protected_frames=protected_frames,
                    )
            except Exception:
                logger.debug(
                    "Failed to prune tracking stats after deleting future predictions.",
                    exc_info=True,
                )
            try:
                refresh_missing = getattr(
                    self,
                    "_refresh_missing_instance_slider_marks_from_tracking_stats",
                    None,
                )
                if callable(refresh_missing):
                    refresh_missing(prediction_folder)
            except Exception:
                logger.debug(
                    "Failed to refresh missing-instance slider marks after deletion.",
                    exc_info=True,
                )
        else:
            logger.info("No future prediction files or store records required removal.")
        post_cleanup_elapsed = time.perf_counter() - post_cleanup_started

        cleanup_elapsed = time.perf_counter() - cleanup_started
        if cleanup_elapsed >= 0.25:
            logger.info(
                "Future prediction cleanup completed in %.3fs "
                "(artifact_scan=%.3fs, json_delete=%.3fs, "
                "store_prune=%.3fs, refresh=%.3fs).",
                cleanup_elapsed,
                scan_elapsed,
                json_delete_elapsed,
                store_prune_elapsed,
                post_cleanup_elapsed,
            )

    @staticmethod
    def _scan_prediction_json_artifacts(
        prediction_folder: Path,
    ) -> tuple[list[tuple[Path, int]], Set[int]]:
        json_artifacts: list[tuple[Path, int, str]] = []
        image_stems: Set[str] = set()
        try:
            with os.scandir(prediction_folder) as entries:
                for entry in entries:
                    try:
                        if not entry.is_file():
                            continue
                    except OSError:
                        continue
                    name = entry.name
                    stem, suffix = os.path.splitext(name)
                    suffix = suffix.lower()
                    if suffix in {".png", ".jpg", ".jpeg"}:
                        image_stems.add(stem)
                        continue
                    if suffix != ".json":
                        continue
                    try:
                        frame_number = int(get_frame_number_from_json(name))
                    except (IndexError, TypeError, ValueError):
                        continue
                    json_artifacts.append((Path(entry.path), int(frame_number), stem))
        except OSError as exc:
            logger.debug(
                "Failed to scan prediction artifacts in %s: %s",
                prediction_folder,
                exc,
            )
            return [], set()

        seed_frames = {
            int(frame_number)
            for _path, frame_number, stem in json_artifacts
            if stem in image_stems
        }
        return [
            (path, int(frame_number)) for path, frame_number, _stem in json_artifacts
        ], seed_frames

    def _collect_seed_frames(self, prediction_folder: Path) -> Set[int]:
        _json_artifacts, seed_frames = self._scan_prediction_json_artifacts(
            prediction_folder
        )
        return seed_frames

    def deletePredictionsFromSeedToNext(self):
        if not self.video_loader or not self.video_results_folder:
            return False, None, None

        prediction_folder = Path(self.video_results_folder)
        if not prediction_folder.exists():
            return False, None, None

        prediction_artifacts, discovered_seed_frames = (
            self._scan_prediction_json_artifacts(prediction_folder)
        )
        seed_frames = sorted(discovered_seed_frames)
        try:
            neg_frames, _conflicts = discover_negative_frame_indices(prediction_folder)
        except Exception:
            neg_frames = set()
        protected_frames: Set[int] = set(seed_frames) | set(neg_frames)

        current_seed = None
        if seed_frames:
            for seed in seed_frames:
                if seed <= self.frame_number:
                    current_seed = seed
                else:
                    break
        if current_seed is None:
            current_seed = self.frame_number

        next_seed = None
        for seed in seed_frames:
            if seed > current_seed:
                next_seed = seed
                break

        if next_seed is not None and next_seed - 1 < current_seed:
            return False, current_seed, next_seed

        deleted_files = 0
        logger.info(
            "Deleting predictions from seed frame %s to %s.",
            current_seed,
            next_seed if next_seed is not None else "end",
        )

        for prediction_path, frame_number in prediction_artifacts:
            if frame_number < current_seed:
                continue
            if next_seed is not None and frame_number >= next_seed:
                continue
            if frame_number in protected_frames:
                continue

            try:
                prediction_path.unlink()
                deleted_files += 1
            except OSError as e:
                logger.error("Failed to delete file %s: %s", prediction_path, e)

        store_removed = 0
        try:
            store = AnnotationStore.for_frame_path(
                prediction_folder / f"{prediction_folder.name}_000000000.json"
            )
            store_removed = store.remove_frames_in_range(
                current_seed,
                next_seed - 1 if next_seed is not None else None,
                protected_frames=protected_frames,
            )
        except Exception as exc:
            logger.error(
                "Failed to prune annotation store in %s: %s",
                prediction_folder,
                exc,
            )

        if deleted_files or store_removed:
            clear_annotation_caches = getattr(
                self, "_clear_frame_annotation_caches", None
            )
            if callable(clear_annotation_caches):
                clear_annotation_caches()
            logger.info(
                "%s prediction JSON(s) removed and %s store record(s) pruned.",
                deleted_files,
                store_removed,
            )
            if self.seekbar:
                self.seekbar.removeMarksByType("predicted")
                self.seekbar.removeMarksByType("predicted_existing")
                self.seekbar.removeMarksByType("prediction_progress")
            self.last_known_predicted_frame = -1
            self.prediction_start_timestamp = 0.0
            if hasattr(self, "_update_progress_bar"):
                self._update_progress_bar(0)
            try:
                self._scan_prediction_folder(str(prediction_folder))
            except Exception as exc:
                logger.debug(
                    "Failed to rescan prediction folder after deletion: %s", exc
                )
            try:
                self._prune_tracking_stats_frames(
                    prediction_folder,
                    start_frame=int(current_seed),
                    end_frame=(int(next_seed) - 1) if next_seed is not None else None,
                    protected_frames=protected_frames,
                )
            except Exception:
                logger.debug(
                    "Failed to prune tracking stats after deleting prediction range.",
                    exc_info=True,
                )
            try:
                refresh_missing = getattr(
                    self,
                    "_refresh_missing_instance_slider_marks_from_tracking_stats",
                    None,
                )
                if callable(refresh_missing):
                    refresh_missing(prediction_folder)
            except Exception:
                logger.debug(
                    "Failed to refresh missing-instance slider marks after range deletion.",
                    exc_info=True,
                )
            # Hint the next prediction run to restart from the frame after this
            # seed so tracking uses the updated seed as context.
            try:
                self._prediction_forced_start_frame = max(0, int(current_seed) + 1)
            except Exception:
                self._prediction_forced_start_frame = None
        else:
            logger.info(
                "No predicted files required removal for the current seed range."
            )

        return bool(deleted_files or store_removed), current_seed, next_seed

    def deletePredictionsOutsideRange(
        self,
        start_frame: int,
        end_frame: int,
    ) -> tuple[int, int]:
        """Delete predicted frames outside ``[start_frame, end_frame]`` while protecting seeds & negative frames."""
        if not self.video_results_folder:
            return 0, 0
        prediction_folder = Path(self.video_results_folder)
        if not prediction_folder.exists():
            return 0, 0

        lo = min(int(start_frame), int(end_frame))
        hi = max(int(start_frame), int(end_frame))

        prediction_artifacts, discovered_seed_frames = (
            self._scan_prediction_json_artifacts(prediction_folder)
        )
        try:
            neg_frames, _conflicts = discover_negative_frame_indices(prediction_folder)
        except Exception:
            neg_frames = set()
        protected_frames: Set[int] = set(discovered_seed_frames) | set(neg_frames)

        deleted_files = 0
        for prediction_path, frame_number in prediction_artifacts:
            if lo <= frame_number <= hi:
                continue
            if frame_number in protected_frames:
                continue
            try:
                prediction_path.unlink()
                deleted_files += 1
            except OSError as exc:
                logger.error("Failed to delete file %s: %s", prediction_path, exc)

        store_removed = 0
        try:
            store = AnnotationStore.for_frame_path(
                prediction_folder / f"{prediction_folder.name}_000000000.json"
            )
            store_removed = store.remove_frames_outside_range(
                lo,
                hi,
                protected_frames=protected_frames,
            )
        except Exception as exc:
            logger.error(
                "Failed to prune annotation store outside [%s, %s] in %s: %s",
                lo,
                hi,
                prediction_folder,
                exc,
            )

        if deleted_files or store_removed:
            clear_annotation_caches = getattr(
                self, "_clear_frame_annotation_caches", None
            )
            if callable(clear_annotation_caches):
                clear_annotation_caches()
            if getattr(self, "seekbar", None) is not None:
                self.seekbar.removeMarksByType("predicted")
                self.seekbar.removeMarksByType("predicted_existing")
                self.seekbar.removeMarksByType("prediction_progress")
            self.last_known_predicted_frame = -1
            self.prediction_start_timestamp = 0.0
            try:
                if hasattr(self, "_scan_prediction_folder"):
                    self._scan_prediction_folder(str(prediction_folder))
            except Exception:
                logger.debug(
                    "Failed to rescan prediction folder after outside-range deletion.",
                    exc_info=True,
                )
            try:
                if lo > 0:
                    self._prune_tracking_stats_frames(
                        prediction_folder,
                        start_frame=0,
                        end_frame=lo - 1,
                        protected_frames=protected_frames,
                    )
                self._prune_tracking_stats_frames(
                    prediction_folder,
                    start_frame=hi + 1,
                    end_frame=None,
                    protected_frames=protected_frames,
                )
            except Exception:
                logger.debug(
                    "Failed to prune tracking stats outside [%s, %s].",
                    lo,
                    hi,
                    exc_info=True,
                )
            try:
                refresh_missing = getattr(
                    self,
                    "_refresh_missing_instance_slider_marks_from_tracking_stats",
                    None,
                )
                if callable(refresh_missing):
                    refresh_missing(prediction_folder)
            except Exception as exc:
                logger.debug(
                    "Failed refreshing missing-instance slider marks for %s: %s",
                    prediction_folder,
                    exc,
                )
        return deleted_files, store_removed

    def promptDeletePredictionsOutsideRange(self, _value=False) -> bool:
        """Show a dialog asking for a frame range to keep, deleting predictions outside it."""
        if not self.video_loader or not self.video_results_folder:
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Delete Predictions Outside Frame Range"),
                self.tr("Open a video with predictions first."),
            )
            return False

        max_frame = max(0, int(getattr(self, "num_frames", 1) or 1) - 1)
        cur_frame = max(0, min(max_frame, int(getattr(self, "frame_number", 0) or 0)))

        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle(self.tr("Delete Predictions Outside Frame Range"))
        layout = QtWidgets.QVBoxLayout(dialog)
        info = QtWidgets.QLabel(
            self.tr(
                "Keep predictions only within the inclusive frame range below.\n"
                "Predictions before Start Frame or after End Frame will be removed.\n"
                "Manual seed frames and Negative (Background) frames are always protected."
            )
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        form = QtWidgets.QFormLayout()
        start_spin = QtWidgets.QSpinBox(dialog)
        start_spin.setRange(0, max_frame)
        start_spin.setValue(cur_frame)
        end_spin = QtWidgets.QSpinBox(dialog)
        end_spin.setRange(0, max_frame)
        end_spin.setValue(max_frame)
        form.addRow(self.tr("Keep from frame (inclusive):"), start_spin)
        form.addRow(self.tr("Keep to frame (inclusive):"), end_spin)
        layout.addLayout(form)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
            parent=dialog,
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return False

        lo = min(int(start_spin.value()), int(end_spin.value()))
        hi = max(int(start_spin.value()), int(end_spin.value()))
        deleted_files, store_removed = self.deletePredictionsOutsideRange(lo, hi)
        try:
            self.statusBar().showMessage(
                self.tr(
                    "Deleted %d prediction file(s) and %d store record(s) outside frames [%d, %d]."
                )
                % (deleted_files, store_removed, lo, hi),
                5000,
            )
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug(
                "Failed showing prediction deletion summary in statusBar: %s", exc
            )
        return bool(deleted_files or store_removed)

    @staticmethod
    def _frame_in_prune_window(
        frame: int,
        *,
        start_frame: int,
        end_frame: int | None,
        protected_frames: Set[int],
    ) -> bool:
        if frame in protected_frames:
            return False
        if frame < int(start_frame):
            return False
        if end_frame is not None and frame > int(end_frame):
            return False
        return True

    def _prune_tracking_stats_frames(
        self,
        prediction_folder: Path,
        *,
        start_frame: int,
        end_frame: int | None,
        protected_frames: Set[int],
    ) -> None:
        stats_path = prediction_folder / f"{prediction_folder.name}_tracking_stats.json"
        if not stats_path.exists():
            return
        try:
            with stats_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh) or {}
        except Exception:
            logger.debug(
                "Failed to load tracking stats for prune: %s",
                stats_path,
                exc_info=True,
            )
            return

        changed = False
        frame_stats = payload.get("frame_stats", {})
        if isinstance(frame_stats, dict):
            pruned: dict[str, dict] = {}
            for frame_key, entry in frame_stats.items():
                if not isinstance(entry, dict):
                    continue
                try:
                    frame_idx = int(frame_key)
                except (TypeError, ValueError):
                    pruned[str(frame_key)] = entry
                    continue
                if self._frame_in_prune_window(
                    frame_idx,
                    start_frame=int(start_frame),
                    end_frame=end_frame,
                    protected_frames=protected_frames,
                ):
                    changed = True
                    continue
                pruned[str(frame_key)] = entry
            payload["frame_stats"] = pruned

        bad_shape_events = payload.get("bad_shape_events", [])
        if isinstance(bad_shape_events, list):
            kept_events = []
            for event in bad_shape_events:
                if not isinstance(event, dict):
                    continue
                frame = event.get("frame")
                try:
                    frame_idx = int(frame)
                except (TypeError, ValueError):
                    kept_events.append(event)
                    continue
                if self._frame_in_prune_window(
                    frame_idx,
                    start_frame=int(start_frame),
                    end_frame=end_frame,
                    protected_frames=protected_frames,
                ):
                    changed = True
                    continue
                kept_events.append(event)
            payload["bad_shape_events"] = kept_events

        prediction_segments = payload.get("prediction_segments", [])
        if isinstance(prediction_segments, list):
            kept_segments = []
            range_end = int(end_frame) if end_frame is not None else None
            for segment in prediction_segments:
                if not isinstance(segment, dict):
                    continue
                try:
                    seg_start = int(segment.get("start_frame"))
                    seg_end = int(segment.get("end_frame"))
                except (TypeError, ValueError):
                    kept_segments.append(segment)
                    continue
                overlap = seg_end >= int(start_frame) and (
                    range_end is None or seg_start <= range_end
                )
                if overlap:
                    changed = True
                    continue
                kept_segments.append(segment)
            payload["prediction_segments"] = kept_segments

        if not changed:
            return

        self._recompute_pruned_tracking_stats_summary(payload)
        payload["updated_at"] = QtCore.QDateTime.currentDateTimeUtc().toString(
            QtCore.Qt.ISODate
        )
        try:
            atomic_write_json(stats_path, payload, indent=2, sort_keys=True)
        except Exception:
            logger.debug(
                "Failed to persist pruned tracking stats: %s",
                stats_path,
                exc_info=True,
            )

    @staticmethod
    def _recompute_pruned_tracking_stats_summary(payload: dict) -> None:
        frame_stats = payload.get("frame_stats", {})
        manual_frames: Set[int] = set()
        bad_shape_frames: Set[int] = set()
        bad_shape_failed_frames: Set[int] = set()
        missing_instance_frames: Set[int] = set()
        if isinstance(frame_stats, dict):
            for frame_key, entry in frame_stats.items():
                if not isinstance(entry, dict):
                    continue
                try:
                    frame_idx = int(frame_key)
                except (TypeError, ValueError):
                    continue
                sources = entry.get("sources", [])
                source_set = (
                    {str(source) for source in sources}
                    if isinstance(sources, list)
                    else set()
                )
                if "manual_seed" in source_set or "json" in source_set:
                    manual_frames.add(frame_idx)
                if int(entry.get("bad_shape_count", 0) or 0) > 0:
                    bad_shape_frames.add(frame_idx)
                if int(entry.get("bad_shape_failed_count", 0) or 0) > 0:
                    bad_shape_failed_frames.add(frame_idx)
                if int(entry.get("missing_instance_count", 0) or 0) > 0:
                    missing_instance_frames.add(frame_idx)
        abnormal_segment_events = 0
        prediction_segments = payload.get("prediction_segments", [])
        if isinstance(prediction_segments, list):
            abnormal_segment_events = len(
                [
                    seg
                    for seg in prediction_segments
                    if isinstance(seg, dict)
                    and str(seg.get("status", "")) != "processed"
                ]
            )
        payload["summary"] = {
            "manual_frames": int(len(manual_frames)),
            "manual_segments": [],
            "bad_shape_frames": int(len(bad_shape_frames)),
            "bad_shape_failed_frames": int(len(bad_shape_failed_frames)),
            "missing_instance_frames": int(len(missing_instance_frames)),
            "abnormal_segment_events": int(abnormal_segment_events),
        }

    def deleteFile(self):
        mb = QtWidgets.QMessageBox
        msg = self.tr(
            "You are about to permanently delete this label file, "
            "or delete predicted labels after the current frame. "
            "What would you like to do?"
        )
        msg_box = mb(self)
        msg_box.setIcon(mb.Warning)
        msg_box.setText(msg)
        msg_box.setInformativeText(
            self.tr(
                "Yes: delete the current label file. "
                "Yes to All: delete predicted frames from the next frame onward."
            )
        )
        msg_box.setStandardButtons(mb.No | mb.Yes | mb.YesToAll)
        msg_box.setDefaultButton(mb.No)
        answer = msg_box.exec_()

        if answer == mb.No:
            return
        elif answer == mb.YesToAll:
            self.deleteAllFuturePredictions()
        else:
            label_file = self.getLabelFile()
            removed_any = False
            if label_file and osp.exists(label_file):
                os.remove(label_file)
                removed_any = True
                # Only remove extracted sidecar PNG frames inside a video
                # results folder; never delete a standalone user source PNG.
                results_folder = getattr(self, "video_results_folder", None)
                if getattr(self, "video_file", None) and results_folder:
                    try:
                        label_path = Path(label_file).resolve()
                        results_root = Path(results_folder).resolve()
                        if label_path.parent == results_root:
                            img_path = label_path.with_suffix(".png")
                            if img_path.is_file():
                                img_path.unlink()
                    except OSError:
                        logger.debug(
                            "Failed removing video seed frame sidecar for %s",
                            label_file,
                            exc_info=True,
                        )
                logger.info("Label file is removed: {}".format(label_file))

            frame_num = None
            if getattr(self, "video_file", None) and getattr(
                self, "video_results_folder", None
            ):
                frame_num = getattr(self, "frame_number", None)
                if frame_num is not None and label_file:
                    try:
                        store = AnnotationStore.for_frame_path(Path(label_file))
                        if store is not None and hasattr(
                            store, "remove_frames_in_range"
                        ):
                            pruned = store.remove_frames_in_range(
                                int(frame_num), int(frame_num)
                            )
                            removed_any = removed_any or bool(pruned)
                    except Exception:
                        logger.debug(
                            "Failed pruning AnnotationStore frame %s during deleteFile",
                            frame_num,
                            exc_info=True,
                        )

            if removed_any:
                clear_caches = getattr(self, "_clear_frame_annotation_caches", None)
                if callable(clear_caches):
                    clear_caches()
                if frame_num is not None:
                    set_neg_mark = getattr(
                        self, "_set_negative_frame_slider_mark", None
                    )
                    if callable(set_neg_mark):
                        try:
                            set_neg_mark(int(frame_num), False)
                        except (
                            AttributeError,
                            RuntimeError,
                            TypeError,
                            ValueError,
                        ) as exc:
                            logger.debug(
                                "Failed clearing negative frame slider mark for frame %s: %s",
                                frame_num,
                                exc,
                            )
                    if getattr(self, "seekbar", None) is not None and hasattr(
                        self.seekbar, "removeMark"
                    ):
                        for mtype in ("manual_seed", "negative_frame"):
                            try:
                                self.seekbar.removeMark(int(frame_num), mtype)
                            except (
                                AttributeError,
                                RuntimeError,
                                TypeError,
                                ValueError,
                            ) as exc:
                                logger.debug(
                                    "Failed removing seekbar mark %r for frame %s: %s",
                                    mtype,
                                    frame_num,
                                    exc,
                                )
                    queue_widget = getattr(self, "frame_selection_queue_widget", None)
                    if queue_widget is not None:
                        try:
                            queue_widget.mark_frame_labeled(
                                int(frame_num), labeled=False, negative=False
                            )
                        except Exception as exc:
                            logger.debug(
                                "Failed clearing labeled mark for frame %s in selection queue: %s",
                                frame_num,
                                exc,
                            )
                item = (
                    self.fileListWidget.currentItem()
                    if getattr(self, "fileListWidget", None) is not None
                    else None
                )
                if item:
                    file_list_widget = getattr(self, "fileListWidget", None)
                    if isinstance(file_list_widget, QtCore.QObject):
                        with QtCore.QSignalBlocker(file_list_widget):
                            item.setData(Qt.UserRole, False)
                            item.setForeground(
                                QtGui.QBrush(QtGui.QColor(160, 160, 160))
                            )
                    else:
                        item.setData(Qt.UserRole, False)
                        item.setForeground(QtGui.QBrush(QtGui.QColor(160, 160, 160)))

                self.resetState()

    def setClean(self):
        self._cancel_auto_save()
        self.dirty = False
        self.actions.save.setEnabled(False)
        canvas = getattr(self, "canvas", None)
        is_editing = canvas is None or bool(canvas.editing())
        if is_editing:
            for name in (
                "createMode",
                "createRectangleMode",
                "createOrientedRectangleMode",
                "createCircleMode",
                "createCircle3PMode",
                "createLineMode",
                "createPointMode",
                "createLineStripMode",
            ):
                act = getattr(self.actions, name, None)
                if act is not None:
                    act.setEnabled(True)
        undo_act = getattr(self.actions, "undo", None)
        if undo_act is not None and canvas is not None:
            undo_act.setEnabled(bool(getattr(canvas, "isShapeRestorable", False)))
        redo_act = getattr(self.actions, "redo", None)
        if redo_act is not None and canvas is not None:
            redo_act.setEnabled(bool(getattr(canvas, "isShapeRedoable", False)))
        title = "Annolid"
        if self.filename is not None:
            title = self.getTitle()
        if (
            not callable(getattr(self, "windowTitle", None))
            or self.windowTitle() != title
        ):
            self.setWindowTitle(title)

        if self.hasLabelFile():
            self.actions.deleteFile.setEnabled(True)
        else:
            self.actions.deleteFile.setEnabled(False)

    def _on_auto_save_toggled(self, enabled: bool) -> None:
        self._config["auto_save"] = bool(enabled)
        try:
            self.settings.setValue("app/auto_save", bool(enabled))
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Failed persisting app/auto_save setting: %s", exc)
        if bool(enabled):
            self._schedule_auto_save()
            self.statusBar().showMessage("Auto Save enabled", 2500)
        else:
            self._cancel_auto_save()
            self.statusBar().showMessage("Auto Save disabled", 2500)

    def save_labels(self):
        file_name, extension = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save labels file",
            str(self.here.parent / "annotation"),
            filter="*.txt",
        )
        _ = extension
        if len(file_name) < 1:
            return

        if Path(file_name).is_file() or Path(file_name).parent.is_dir():
            labels_text_list = ["__ignore__", "_background_"]
            for i in range(self.uniqLabelList.count()):
                label_name = self.uniqLabelList.item(i).data(QtCore.Qt.UserRole)
                labels_text_list.append(label_name)

            atomic_write_text(
                Path(file_name),
                "".join(f"{ltl}\n" for ltl in labels_text_list),
                encoding="utf-8",
            )
