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
from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.prediction_pruning_controller import (
    PredictionPruningController,
)
from annolid.gui.label_file import LabelFile, LabelFileError
from annolid.gui.window_base import utils
from annolid.infrastructure import (
    AnnotationStore,
    atomic_write_text,
)
from annolid.gui.qt_threads import safe_single_shot
from annolid.utils.logger import logger
from annolid.annotation.negative_frames import (
    NEGATIVE_FRAME_FLAG,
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


def _prediction_pruning_controller_for(host: object) -> PredictionPruningController:
    return resolve_window_controller(
        host,
        mixin_cls=PersistenceLifecycleMixin,
        prop_name="prediction_pruning_controller",
        cache_attr="_prediction_pruning_controller",
        factory=PredictionPruningController,
    )


class PersistenceLifecycleMixin:
    """Label persistence, title/state updates, and prediction cleanup helpers."""

    @property
    def prediction_pruning_controller(self) -> PredictionPruningController:
        return _prediction_pruning_controller_for(self)

    _autosave_timer: QtCore.QTimer | None = None
    _recovery_draft_timer: QtCore.QTimer | None = None

    def _get_crash_recovery_journal(self):
        journal = getattr(self, "_crash_recovery_journal", None)
        if journal is None:
            from annolid.services.crash_recovery import CrashRecoveryJournal

            journal = CrashRecoveryJournal()
            self._crash_recovery_journal = journal
        return journal

    def _schedule_recovery_draft(self) -> None:
        if not getattr(self, "filename", None):
            return
        if not bool(
            (getattr(self, "_config", None) or {}).get("crash_recovery_journal", True)
        ):
            return
        if not isinstance(self, QtCore.QObject):
            return
        timer = getattr(self, "_recovery_draft_timer", None)
        if timer is None:
            timer = QtCore.QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._capture_recovery_draft)
            self._recovery_draft_timer = timer
        timer.start(2000)

    def _cancel_recovery_draft_timer(self) -> None:
        timer = getattr(self, "_recovery_draft_timer", None)
        if timer is not None:
            timer.stop()

    def _capture_recovery_draft(self) -> Path | None:
        """Persist a non-destructive atomic shadow draft of unsaved shapes."""
        if (
            not bool(getattr(self, "dirty", False))
            or not getattr(self, "filename", None)
            or self._has_pending_frame_seek()
        ):
            return None
        try:
            label_list = getattr(self, "labelList", None)
            if label_list is None:
                return None
            shapes = [
                serialize_shape(
                    item.shape(),
                    include_manual_tag=True,
                    sanitize_flags=False,
                    include_null_mask=True,
                )
                for item in label_list
            ]
            target = (
                self._getLabelFile(self.filename)
                if callable(getattr(self, "_getLabelFile", None))
                else str(self.filename)
            )
            payload = {
                "filename": str(self.filename),
                "frame_number": getattr(self, "frame_number", None),
                "shapes": shapes,
            }
            return self._get_crash_recovery_journal().save_draft(target, payload)
        except Exception as exc:
            logger.debug("Shadow crash-recovery draft skipped: %s", exc)
            return None

    def _discard_recovery_draft(self, target_path: str | Path | None = None) -> bool:
        target = target_path
        if not target and getattr(self, "filename", None):
            target = (
                self._getLabelFile(self.filename)
                if callable(getattr(self, "_getLabelFile", None))
                else str(self.filename)
            )
        if not target:
            return False
        try:
            return bool(self._get_crash_recovery_journal().discard_draft(target))
        except Exception as exc:
            logger.debug("Failed discarding crash-recovery draft: %s", exc)
            return False

    def _notify_recoverable_drafts_nonblocking(self) -> int:
        """Show a non-blocking status-bar hint if recoverable shadow drafts exist."""
        try:
            journal = self._get_crash_recovery_journal()
            journal.prune_expired_drafts()
            drafts = journal.list_recoverable_drafts()
        except Exception as exc:
            logger.debug("Failed checking crash-recovery drafts: %s", exc)
            return 0
        count = len(drafts)
        if count > 0:
            status_fn = getattr(self, "statusBar", None)
            if callable(status_fn):
                try:
                    sb = status_fn()
                    if sb is not None:
                        sb.showMessage(
                            f"{count} unsaved recovery draft(s) available — open File → Recover Unsaved Drafts…",
                            10000,
                        )
                except (AttributeError, RuntimeError, TypeError):
                    pass
        return count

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
                "Deferring auto-save while async seek to frame %s is pending.",
                getattr(self, "_pending_frame_seek", None),
            )
            timer = getattr(self, "_autosave_timer", None)
            if timer is not None:
                timer.start(250)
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
        flags: dict[str, bool] = {}
        existing_lf = getattr(self, "labelFile", None)
        existing_lf_flags = getattr(existing_lf, "flags", None)
        if isinstance(existing_lf_flags, dict):
            for k, v in existing_lf_flags.items():
                if k != NEGATIVE_FRAME_FLAG:
                    flags[str(k)] = bool(v)
        if self.flag_widget:
            for _flag in self.flag_widget._get_existing_flag_names():
                active = bool(self.is_behavior_active(self.frame_number, _flag))
                if active:
                    flags[_flag] = True
                elif _flag in flags:
                    flags[_flag] = False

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
                parent_path = Path(filename).parent
                if not parent_path.name.endswith("_edited"):
                    changed_folder = parent_path.with_name(parent_path.name + "_edited")
                else:
                    changed_folder = parent_path
                if changed_folder != parent_path:
                    if not changed_folder.exists():
                        changed_folder.mkdir(exist_ok=True, parents=True)
                    changed_filename = changed_folder / Path(filename).name
                    backup_image_path = changed_filename.with_suffix(".png")
                    prev_image_path = getattr(self, "imagePath", None)
                    try:
                        self.imagePath = str(backup_image_path)
                        _ = self.saveLabels(str(changed_filename), _is_backup_copy=True)
                    finally:
                        self.imagePath = prev_image_path
                    _ = self._saveImageFile(str(backup_image_path), force_write=True)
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

            self._discard_recovery_draft(filename)
            self.setClean()
            if auto_advance_queue:
                queue_widget = getattr(self, "frame_selection_queue_widget", None)
                if queue_widget is not None:
                    safe_single_shot(
                        queue_widget, 0, queue_widget.jump_to_next_unlabeled
                    )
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
        self._schedule_recovery_draft()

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
                    self.loadShapes(zone_shapes, replace=True, preserve_caption=True)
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
        _prediction_pruning_controller_for(self).delete_all_future_predictions()

    @staticmethod
    def _scan_prediction_json_artifacts(
        prediction_folder: Path,
    ) -> tuple[list[tuple[Path, int]], Set[int]]:
        return PredictionPruningController.scan_prediction_json_artifacts(
            prediction_folder
        )

    def _collect_seed_frames(self, prediction_folder: Path) -> Set[int]:
        return _prediction_pruning_controller_for(self).collect_seed_frames(
            prediction_folder
        )

    def deletePredictionsFromSeedToNext(self):
        return _prediction_pruning_controller_for(
            self
        ).delete_predictions_from_seed_to_next()

    def deletePredictionsOutsideRange(
        self,
        start_frame: int,
        end_frame: int,
    ) -> tuple[int, int]:
        """Delete predicted frames outside ``[start_frame, end_frame]`` while protecting seeds & negative frames."""
        return _prediction_pruning_controller_for(
            self
        ).delete_predictions_outside_range(start_frame, end_frame)

    def promptDeletePredictionsOutsideRange(self, _value=False) -> bool:
        """Show a dialog asking for a frame range to keep, deleting predictions outside it."""
        return _prediction_pruning_controller_for(
            self
        ).prompt_delete_predictions_outside_range(_value)

    @staticmethod
    def _frame_in_prune_window(
        frame: int,
        *,
        start_frame: int,
        end_frame: int | None,
        protected_frames: Set[int],
    ) -> bool:
        return PredictionPruningController.frame_in_prune_window(
            frame,
            start_frame=start_frame,
            end_frame=end_frame,
            protected_frames=protected_frames,
        )

    def _prune_tracking_stats_frames(
        self,
        prediction_folder: Path,
        *,
        start_frame: int,
        end_frame: int | None,
        protected_frames: Set[int],
    ) -> None:
        _prediction_pruning_controller_for(self).prune_tracking_stats_frames(
            prediction_folder,
            start_frame=start_frame,
            end_frame=end_frame,
            protected_frames=protected_frames,
        )

    @staticmethod
    def _recompute_pruned_tracking_stats_summary(payload: dict) -> None:
        PredictionPruningController.recompute_pruned_tracking_stats_summary(payload)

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

            frame_num = getattr(self, "frame_number", None)
            if frame_num is None and label_file:
                frame_num = AnnotationStore.frame_number_from_path(label_file)
            if frame_num is not None and label_file:
                try:
                    store = AnnotationStore.for_frame_path(Path(label_file))
                    if store is not None and store.store_path.exists():
                        existing_rec = (
                            store.get_frame_fast(int(frame_num))
                            if hasattr(store, "get_frame_fast")
                            else store.get_frame(int(frame_num))
                        )
                        existing_other = (
                            existing_rec.get("otherData")
                            if isinstance(existing_rec, dict)
                            and isinstance(existing_rec.get("otherData"), dict)
                            else {}
                        )
                        beh_payload = existing_other.get("annolid_behavior")
                        has_behavior_events = isinstance(beh_payload, dict) and bool(
                            beh_payload.get("events")
                        )
                        if has_behavior_events and hasattr(store, "update_frame"):
                            scrubbed = dict(existing_rec)
                            scrubbed["shapes"] = []
                            scrubbed["flags"] = {}
                            store.update_frame(int(frame_num), scrubbed)
                            removed_any = True
                        elif hasattr(store, "remove_frames_in_range"):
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
                file_list_widget = getattr(self, "fileListWidget", None)
                item = None
                if file_list_widget is not None:
                    target_norm = str(
                        getattr(self, "imagePath", None)
                        or getattr(self, "filename", None)
                        or ""
                    )
                    if target_norm and hasattr(file_list_widget, "count"):
                        for row_idx in range(file_list_widget.count()):
                            cand = file_list_widget.item(row_idx)
                            if cand is not None and cand.text() == target_norm:
                                item = cand
                                break
                    if item is None:
                        item = file_list_widget.currentItem()
                if item:
                    if isinstance(file_list_widget, QtCore.QObject):
                        with QtCore.QSignalBlocker(file_list_widget):
                            item.setData(Qt.UserRole, False)
                            if item.flags() & Qt.ItemIsUserCheckable:
                                item.setCheckState(Qt.Unchecked)
                            item.setForeground(
                                QtGui.QBrush(QtGui.QColor(160, 160, 160))
                            )
                    else:
                        item.setData(Qt.UserRole, False)
                        item.setForeground(QtGui.QBrush(QtGui.QColor(160, 160, 160)))

                saved_filename = getattr(self, "filename", None)
                saved_video_file = getattr(self, "video_file", None)
                saved_frame_num = getattr(self, "frame_number", None)
                self.resetState()
                if saved_video_file and saved_frame_num is not None:
                    setter = getattr(self, "set_frame_number", None)
                    if callable(setter):
                        setter(int(saved_frame_num))
                elif (
                    saved_filename
                    and Path(str(saved_filename)).is_file()
                    and callable(getattr(self, "loadFile", None))
                ):
                    self.loadFile(str(saved_filename))

    def setClean(self):
        self._cancel_auto_save()
        self._cancel_recovery_draft_timer()
        self._discard_recovery_draft()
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
