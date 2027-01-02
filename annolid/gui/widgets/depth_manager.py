from __future__ import annotations

from collections import OrderedDict
import contextlib
import json
from pathlib import Path
import re
import threading
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.managers.settings_manager import (
    coerce_setting_bool,
    read_qsettings_json_dict,
    write_qsettings_json_dict,
)
from annolid.gui.qt_threads import (
    anchor_thread,
    configure_worker_thread_stack,
    retire_thread,
)
from annolid.gui.widgets.depth_settings_dialog import DepthSettingsDialog
from annolid.gui.workers import FlexibleWorker
from annolid.utils.cancellation import InferenceCancelledError
from annolid.utils.coerce import safe_float
from annolid.utils.depth_io import colorize_depth_map, decode_depth_record
from annolid.utils.logger import logger
from annolid.utils.qt2cv import convert_qt_image_to_rgb_cv_image

_MAX_DEPTH_OVERLAY_CACHE = 16
_DEPTH_PERCENTILE_MAX_SAMPLES = 65536
_DEPTH_FRAME_INDEX_BYTES_RE = re.compile(rb'"frame_index"\s*:\s*(-?\d+)')


def _ndjson_matches_video(ndjson_path: Path, video_name: str) -> bool:
    """Return True if the first JSON record in ``ndjson_path`` belongs to ``video_name`` (or omits it)."""
    try:
        with ndjson_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                payload = json.loads(stripped)
                if not isinstance(payload, dict):
                    return False
                rec_video = str(payload.get("video_name") or "").strip()
                return (not rec_video) or (rec_video == video_name)
    except (OSError, ValueError, UnicodeDecodeError):
        return False
    return False


class DepthManager(QtCore.QObject):
    """Encapsulates depth processing (Video-Depth-Anything) and preview overlay logic."""

    # Depth overlay rendering does not need raw frame RGB pixels—only target dimensions.
    requires_frame_rgb: bool = False

    def __init__(self, window) -> None:
        super().__init__(window)
        self.window = window
        # Optional in-memory override + lightweight byte-offset NDJSON index for disk files.
        self._depth_ndjson_records: Dict[int, Dict[str, object]] = {}
        self._depth_record_offsets: Dict[int, int] = {}
        self._depth_ndjson_file: Optional[Path] = None
        self._depth_overlay_cache: OrderedDict[
            Tuple[int, int, int, Optional[int], bool], np.ndarray
        ] = OrderedDict()
        self._overlay_visible: bool = True
        self._video_depth_worker = None
        self._video_depth_worker_thread: Optional[QtCore.QThread] = None
        self._active_output_dir: str = ""
        self._active_video_file: Optional[Path] = None
        self._run_generation: int = 0
        self._active_worker_generation: Optional[int] = None
        self._stop_requested: bool = False
        self._depth_preview_active = False
        self._preview_lock = threading.Lock()
        self._pending_live_preview: Optional[dict] = None
        self._live_preview_queued: bool = False

    # ------------------------------------------------------------------ public actions
    def run_video_depth_anything(self) -> None:
        """Run Video-Depth-Anything using the currently loaded video."""
        w = self.window
        if not w.video_file:
            QtWidgets.QMessageBox.warning(
                w,
                w.tr("No video loaded"),
                w.tr("Please open a video before running Video-Depth-Anything."),
            )
            return

        if (
            self._video_depth_worker_thread
            and self._video_depth_worker_thread.isRunning()
        ):
            reply = QtWidgets.QMessageBox.question(
                w,
                w.tr("Video Depth Anything Running"),
                w.tr(
                    "Video Depth Anything is already processing a video.\n"
                    "Do you want to stop the active run?"
                ),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            if reply == QtWidgets.QMessageBox.Yes:
                self.stop()
                with contextlib.suppress(Exception):
                    w.statusBar().showMessage(
                        w.tr("Video Depth Anything stopped."), 3000
                    )
            return

        video_path = Path(w.video_file).expanduser().resolve()
        if w.canvas:
            with contextlib.suppress(Exception):
                w.canvas.setDepthPreviewOverlay(None)

        depth_cfg = self.resolved_depth_config()
        encoder = str(depth_cfg.get("encoder", "vits") or "vits").strip()
        raw_device = str(depth_cfg.get("device", "auto") or "auto").strip()
        device = (
            None if (not raw_device or raw_device.lower() == "auto") else raw_device
        )
        input_size = depth_cfg.get("input_size", 518)
        max_res = depth_cfg.get("max_res", 1280)
        max_len = depth_cfg.get("max_len", -1)
        target_fps = depth_cfg.get("target_fps", -1)
        metric = coerce_setting_bool(depth_cfg.get("metric"), False)
        fp32 = coerce_setting_bool(depth_cfg.get("fp32"), False)
        grayscale = coerce_setting_bool(depth_cfg.get("grayscale"), False)
        save_npz = coerce_setting_bool(depth_cfg.get("save_npz"), False)
        save_exr = coerce_setting_bool(depth_cfg.get("save_exr"), False)
        streaming = coerce_setting_bool(depth_cfg.get("streaming"), True)
        save_depth_video = coerce_setting_bool(depth_cfg.get("save_depth_video"), False)
        save_depth_frames = coerce_setting_bool(
            depth_cfg.get("save_depth_frames"), False
        )
        save_point_clouds = coerce_setting_bool(
            depth_cfg.get("save_point_clouds"), False
        )
        save_point_cloud_ply = coerce_setting_bool(
            depth_cfg.get("save_point_cloud_ply"), False
        )
        include_region_labels = coerce_setting_bool(
            depth_cfg.get("include_region_labels"), False
        )
        show_preview = coerce_setting_bool(depth_cfg.get("show_preview"), True)
        focal_length_x = safe_float(depth_cfg.get("focal_length_x"), 470.4)
        focal_length_y = safe_float(depth_cfg.get("focal_length_y"), 470.4)

        custom_output = str(depth_cfg.get("output_dir") or "").strip()
        output_dir = (
            Path(custom_output).expanduser().resolve()
            if custom_output
            else video_path.parent / f"{video_path.stem}"
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        from annolid.depth import run_video_depth_anything as depth_run

        self._run_generation += 1
        run_gen = self._run_generation
        self._active_worker_generation = run_gen
        self._stop_requested = False

        worker = FlexibleWorker(
            depth_run,
            str(video_path),
            str(output_dir),
            encoder=encoder,
            input_size=input_size,
            max_res=max_res,
            max_len=max_len,
            target_fps=target_fps,
            metric=metric,
            fp32=fp32,
            grayscale=grayscale,
            save_npz=save_npz,
            save_exr=save_exr,
            focal_length_x=focal_length_x,
            focal_length_y=focal_length_y,
            streaming=streaming,
            save_point_clouds=save_point_clouds,
            save_point_cloud_ply=save_point_cloud_ply,
            include_region_labels=include_region_labels,
            device=device,
            progress_callback=None,
            preview_callback=None,
            save_depth_video=save_depth_video,
            save_depth_frames=save_depth_frames,
        )
        worker._annolid_run_generation = run_gen
        self._active_output_dir = str(output_dir)
        self._active_video_file = video_path
        self._depth_preview_active = bool(show_preview)
        with self._preview_lock:
            self._pending_live_preview = None
            self._live_preview_queued = False
        worker._kwargs["progress_callback"] = (
            lambda percent: worker.progress_signal.emit(percent)
        )
        worker.progress_signal.connect(
            self._on_depth_progress,
            QtCore.Qt.QueuedConnection,
        )
        if show_preview:

            def _enqueue_depth_preview(payload: dict) -> None:
                should_emit = False
                with self._preview_lock:
                    self._pending_live_preview = payload
                    if not self._live_preview_queued:
                        self._live_preview_queued = True
                        should_emit = True
                if should_emit:
                    worker.preview_signal.emit(None)

            worker._kwargs["preview_callback"] = _enqueue_depth_preview
            worker.preview_signal.connect(
                self._handle_depth_preview,
                QtCore.Qt.QueuedConnection,
            )

        worker_thread = configure_worker_thread_stack(QtCore.QThread())
        worker.moveToThread(worker_thread)
        anchor_thread(worker_thread, worker)
        worker.finished_signal.connect(
            self._on_video_depth_finished,
            QtCore.Qt.QueuedConnection,
        )
        worker.finished_signal.connect(
            worker_thread.quit,
            QtCore.Qt.DirectConnection,
        )
        worker_thread.started.connect(worker.run, QtCore.Qt.QueuedConnection)
        worker_thread.start()

        self._video_depth_worker = worker
        self._video_depth_worker_thread = worker_thread

        w.statusBar().showMessage(w.tr("Video Depth Anything running..."), 5000)

    def resolved_depth_config(self) -> Dict[str, object]:
        """Return merged Video-Depth-Anything settings from QSettings and window config."""
        merged: Dict[str, object] = {}
        settings = getattr(self.window, "settings", None)
        merged.update(read_qsettings_json_dict(settings, "video_depth_anything"))
        cfg_block = (getattr(self.window, "_config", None) or {}).get(
            "video_depth_anything", {}
        )
        if isinstance(cfg_block, dict):
            merged.update(cfg_block)
        return merged

    def _is_grayscale_overlay_enabled(self) -> bool:
        try:
            cfg = self.resolved_depth_config()
        except Exception:
            return False
        return coerce_setting_bool(cfg.get("grayscale"), False)

    def invalidate_overlay_cache(self, *, refresh: bool = False) -> None:
        """Drop rendered depth overlay cache entries and optionally repaint the active frame."""
        self._depth_overlay_cache.clear()
        if not refresh:
            return
        frame_num = getattr(self.window, "frame_number", None)
        if frame_num is not None and not self.is_live_running():
            with contextlib.suppress(Exception):
                self.update_overlay_for_frame(int(frame_num))

    def configure_video_depth_settings(self) -> None:
        current = self.resolved_depth_config()
        prev_output_dir = str(current.get("output_dir") or "").strip()
        prev_grayscale = coerce_setting_bool(current.get("grayscale"), False)
        dialog = DepthSettingsDialog(
            parent=self.window,
            config=current,
        )
        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return
        values = dialog.values()
        self.window._config.setdefault("video_depth_anything", {}).update(values)
        write_qsettings_json_dict(
            getattr(self.window, "settings", None),
            "video_depth_anything",
            self.window._config["video_depth_anything"],
        )
        new_output_dir = str(values.get("output_dir") or "").strip()
        new_grayscale = coerce_setting_bool(values.get("grayscale"), False)
        if new_output_dir != prev_output_dir and getattr(
            self.window, "video_file", None
        ):
            self.load_depth_ndjson_records()
            self.invalidate_overlay_cache(refresh=True)
        elif new_grayscale != prev_grayscale:
            self.invalidate_overlay_cache(refresh=True)
        with contextlib.suppress(Exception):
            bar = self.window.statusBar()
            if bar is not None:
                bar.showMessage(self.window.tr("Depth settings updated."), 2500)

    # ------------------------------------------------------------------ overlays and ndjson
    def stop(self, timeout_ms: int = 3000, *, restore_canvas: bool = True) -> None:
        """Cooperatively stop an active background depth worker."""
        was_preview_active = bool(self._depth_preview_active)
        self._stop_requested = True
        self._run_generation += 1
        self._active_worker_generation = None
        self._depth_preview_active = False
        with self._preview_lock:
            self._pending_live_preview = None
            self._live_preview_queued = False

        worker = self._video_depth_worker
        worker_thread = self._video_depth_worker_thread
        if worker is not None:
            with contextlib.suppress(Exception):
                worker.request_stop()
        if worker_thread is not None:
            self._video_depth_worker = None
            self._video_depth_worker_thread = None
            retire_thread(
                worker_thread, worker, wait_ms=int(timeout_ms), delete_later=True
            )
        if restore_canvas and was_preview_active:
            with contextlib.suppress(Exception):
                self._restore_canvas_frame()

    def clear(self) -> None:
        """Stop active depth processing and clear indexed records, caches, and canvas overlay."""
        if (
            self._video_depth_worker_thread is not None
            and self._video_depth_worker_thread.isRunning()
        ):
            self.stop(restore_canvas=False)
        else:
            self._run_generation += 1
            self._active_worker_generation = None
            self._stop_requested = False
            self._depth_preview_active = False
        self._depth_ndjson_records = {}
        self._depth_record_offsets = {}
        self._depth_ndjson_file = None
        self._active_output_dir = ""
        self._active_video_file = None
        self._depth_overlay_cache.clear()
        with self._preview_lock:
            self._pending_live_preview = None
            self._live_preview_queued = False
        with contextlib.suppress(Exception):
            if getattr(self.window, "canvas", None):
                self.window.canvas.setDepthPreviewOverlay(None)

    def is_live_running(self) -> bool:
        return bool(
            self._depth_preview_active
            or (
                self._video_depth_worker_thread is not None
                and self._video_depth_worker_thread.isRunning()
            )
        )

    def is_overlay_visible(self) -> bool:
        return bool(self._overlay_visible)

    def _sync_overlay_visibility_action(self) -> None:
        actions = getattr(self.window, "actions", None)
        action = getattr(actions, "toggle_depth_overlay_visible", None)
        if action is None:
            return
        if isinstance(action, QtCore.QObject):
            with QtCore.QSignalBlocker(action):
                action.setChecked(bool(self._overlay_visible))
            return
        if callable(getattr(action, "setChecked", None)):
            action.setChecked(bool(self._overlay_visible))

    def set_overlay_visible(self, visible: bool) -> None:
        """Show or hide depth overlays without dropping indexed NDJSON offsets."""
        flag = bool(visible)
        if flag == self._overlay_visible:
            self._sync_overlay_visibility_action()
            return
        self._overlay_visible = flag
        self._sync_overlay_visibility_action()
        if not flag:
            if getattr(self.window, "canvas", None):
                self.window.canvas.setDepthPreviewOverlay(None)
            return
        frame_num = getattr(self.window, "frame_number", None)
        if frame_num is not None:
            with contextlib.suppress(Exception):
                self.update_overlay_for_frame(int(frame_num))

    @staticmethod
    def _extract_frame_index_from_raw_bytes(raw_line: bytes) -> Optional[int]:
        """Extract `frame_index` from an NDJSON line without decoding base64 PNG payloads."""
        head = raw_line[:512]
        match = _DEPTH_FRAME_INDEX_BYTES_RE.search(head)
        if match is not None:
            try:
                return int(match.group(1))
            except (TypeError, ValueError):
                return None
        if len(raw_line) > 512:
            tail = raw_line[-512:]
            match = _DEPTH_FRAME_INDEX_BYTES_RE.search(tail)
            if match is not None:
                try:
                    return int(match.group(1))
                except (TypeError, ValueError):
                    return None
        if b'"frame_index"' not in raw_line:
            return None
        try:
            data = json.loads(raw_line.decode("utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        try:
            return int(data.get("frame_index", -1))
        except (TypeError, ValueError):
            return None

    @classmethod
    def index_depth_ndjson_file(
        cls,
        path: Optional[Path],
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[Optional[Path], Dict[int, int], int]:
        """Pure-Python byte-offset indexer safe to invoke off the GUI thread."""
        offsets: Dict[int, int] = {}
        if not path or not path.exists():
            return None, offsets, 0
        bad_lines = 0
        try:
            with path.open("rb") as fh:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        return None, {}, 0
                    offset = fh.tell()
                    raw_line = fh.readline()
                    if not raw_line:
                        break
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    frame_index = cls._extract_frame_index_from_raw_bytes(stripped)
                    if frame_index is None:
                        bad_lines += 1
                        continue
                    if frame_index >= 0:
                        offsets[frame_index] = offset
        except OSError:
            logger.warning(
                "Failed to index depth NDJSON at %s.",
                path,
                exc_info=True,
            )
            return None, {}, bad_lines
        return (path if offsets else None), offsets, bad_lines

    def resolve_depth_ndjson_path(self) -> Optional[Path]:
        """Return the depth NDJSON path for the active video, if any."""
        return self._depth_ndjson_path()

    def apply_indexed_depth_records(
        self,
        path: Optional[Path],
        offsets: Dict[int, int],
        *,
        bad_lines: int = 0,
    ) -> None:
        """Apply precomputed depth NDJSON offsets on the GUI thread."""
        self._depth_ndjson_records = {}
        self._depth_overlay_cache.clear()
        if bad_lines > 0:
            logger.warning(
                "Skipped %d malformed record(s) while indexing depth NDJSON %s.",
                bad_lines,
                path,
            )
        self._depth_record_offsets = dict(offsets or {})
        self._depth_ndjson_file = path if self._depth_record_offsets else None

    def load_depth_ndjson_records(self) -> None:
        """Index depth NDJSON byte offsets without holding base64 PNG payloads in RAM."""
        path = self._depth_ndjson_path()
        resolved_path, offsets, bad_lines = self.index_depth_ndjson_file(path)
        self.apply_indexed_depth_records(resolved_path, offsets, bad_lines=bad_lines)

    def _read_depth_record(self, frame_number: int) -> Optional[Dict[str, object]]:
        if frame_number in self._depth_ndjson_records:
            return self._depth_ndjson_records[frame_number]
        offset = self._depth_record_offsets.get(frame_number)
        path = self._depth_ndjson_file
        if offset is None or path is None or not path.exists():
            return None
        try:
            with path.open("rb") as fh:
                fh.seek(offset)
                raw_line = fh.readline()
            data = json.loads(raw_line.decode("utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            logger.debug(
                "Failed to read depth record for frame %s from %s.",
                frame_number,
                path,
                exc_info=True,
            )
            return None

    def _resolve_target_shape(
        self,
        record: Dict[str, object],
        frame_rgb: Optional[np.ndarray],
        fallback_shape: Tuple[int, int],
    ) -> Tuple[int, int]:
        if frame_rgb is not None and getattr(frame_rgb, "ndim", 0) >= 2:
            return int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
        rec_h = record.get("imageHeight")
        rec_w = record.get("imageWidth")
        try:
            if (
                rec_h is not None
                and rec_w is not None
                and int(rec_h) > 0
                and int(rec_w) > 0
            ):
                return int(rec_h), int(rec_w)
        except (TypeError, ValueError):
            pass
        pixmap = getattr(getattr(self.window, "canvas", None), "pixmap", None)
        if pixmap is not None and not pixmap.isNull():
            return int(pixmap.height()), int(pixmap.width())
        return int(fallback_shape[0]), int(fallback_shape[1])

    def update_overlay_for_frame(
        self, frame_number: int, frame_rgb: Optional[np.ndarray] = None
    ) -> None:
        if not getattr(self.window, "canvas", None):
            return
        if not self._overlay_visible:
            self.window.canvas.setDepthPreviewOverlay(None)
            return
        frame_idx = int(frame_number)
        if not self.has_overlay_for_frame(frame_idx):
            self.window.canvas.setDepthPreviewOverlay(None)
            return

        target_h = (
            int(frame_rgb.shape[0])
            if frame_rgb is not None and frame_rgb.ndim >= 2
            else 0
        )
        target_w = (
            int(frame_rgb.shape[1])
            if frame_rgb is not None and frame_rgb.ndim >= 2
            else 0
        )
        if target_h == 0 or target_w == 0:
            pixmap = getattr(self.window.canvas, "pixmap", None)
            if pixmap is not None and not pixmap.isNull():
                target_h, target_w = int(pixmap.height()), int(pixmap.width())
        record_override = self._depth_ndjson_records.get(frame_idx)
        record_token = id(record_override) if record_override is not None else None
        grayscale = self._is_grayscale_overlay_enabled()
        cache_key = (frame_idx, target_h, target_w, record_token, grayscale)
        cached = self._depth_overlay_cache.get(cache_key)
        if cached is not None:
            self._depth_overlay_cache.move_to_end(cache_key)
            self.window.canvas.setDepthPreviewOverlay(cached)
            return

        record = (
            record_override
            if record_override is not None
            else self._read_depth_record(frame_idx)
        )
        if record is None:
            self.window.canvas.setDepthPreviewOverlay(None)
            return
        overlay = self._load_depth_overlay_from_record(record, frame_rgb)
        if overlay is not None:
            resolved_key = (
                frame_idx,
                int(overlay.shape[0]),
                int(overlay.shape[1]),
                record_token,
                grayscale,
            )
            self._depth_overlay_cache[cache_key] = overlay
            self._depth_overlay_cache[resolved_key] = overlay
            self._depth_overlay_cache.move_to_end(resolved_key)
            while len(self._depth_overlay_cache) > _MAX_DEPTH_OVERLAY_CACHE:
                self._depth_overlay_cache.popitem(last=False)
        self.window.canvas.setDepthPreviewOverlay(overlay)

    def has_overlay_for_frame(self, frame_number: int) -> bool:
        try:
            idx = int(frame_number)
            return (idx in self._depth_record_offsets) or (
                idx in self._depth_ndjson_records
            )
        except Exception:
            return False

    # ------------------------------------------------------------------ internals
    def _is_stale_sender(self) -> bool:
        sender = self.sender()
        if sender is None:
            return False
        sender_gen = getattr(sender, "_annolid_run_generation", None)
        if sender_gen is not None and sender_gen != self._run_generation:
            return True
        if (
            self._video_depth_worker is not None
            and sender is not self._video_depth_worker
        ):
            return True
        return False

    @QtCore.Slot(int)
    def _on_depth_progress(self, percent: int) -> None:
        if self._is_stale_sender():
            return
        with contextlib.suppress(Exception):
            self.window.statusBar().showMessage(
                self.window.tr("Video Depth Anything %d%%") % int(percent), 2000
            )

    @QtCore.Slot(object)
    def _handle_depth_preview(self, payload: object) -> None:
        if self._is_stale_sender():
            return
        if payload is None:
            with self._preview_lock:
                payload = self._pending_live_preview
                self._pending_live_preview = None
                self._live_preview_queued = False
        if not self._overlay_visible:
            return
        try:
            overlay_image = None
            frame_index = None
            if isinstance(payload, dict):
                overlay_image = payload.get("overlay")
                frame_index = payload.get("frame_index")
            depth_stats = (
                payload.get("depth_stats") if isinstance(payload, dict) else None
            )
            if self.window.canvas and overlay_image is not None:
                arr = np.ascontiguousarray(overlay_image, dtype=np.uint8)
                if arr.ndim == 3 and arr.shape[2] in (3, 4):
                    fmt = (
                        QtGui.QImage.Format_RGBA8888
                        if arr.shape[2] == 4
                        else QtGui.QImage.Format_RGB888
                    )
                    qimage = QtGui.QImage(
                        arr.data,
                        arr.shape[1],
                        arr.shape[0],
                        arr.strides[0],
                        fmt,
                    )
                    pixmap = QtGui.QPixmap.fromImage(qimage)
                    self.window.canvas.loadPixmap(pixmap, clear_shapes=True)
            if frame_index is not None:
                self._set_depth_preview_frame(int(frame_index))
                self.window.statusBar().showMessage(
                    self.window.tr("Video Depth Anything frame %d") % int(frame_index),
                    1000,
                )
            if depth_stats is not None and frame_index is not None:
                logger.debug(
                    "Depth preview frame %d stats: min=%.5f max=%.5f mean=%.5f display=[%.5f, %.5f]",
                    frame_index,
                    depth_stats.get("min", 0.0),
                    depth_stats.get("max", 0.0),
                    depth_stats.get("mean", 0.0),
                    depth_stats.get("display_min", 0.0),
                    depth_stats.get("display_max", 0.0),
                )
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            logger.debug("Failed to render live depth preview frame", exc_info=True)

    def _set_depth_preview_frame(self, frame_index: int) -> None:
        self.window.frame_number = frame_index
        seekbar = getattr(self.window, "seekbar", None)
        if seekbar is not None:
            with QtCore.QSignalBlocker(seekbar):
                seekbar.setValue(frame_index)

    def _depth_ndjson_path(self) -> Optional[Path]:
        if not self.window.video_file:
            return None
        video_path = Path(self.window.video_file).expanduser()
        default_path = video_path.parent / video_path.stem / "depth.ndjson"

        # 1. Prefer the active output directory produced for this exact video.
        if self._active_output_dir and self._active_video_file is not None:
            try:
                if video_path.resolve() == self._active_video_file:
                    active_candidate = Path(self._active_output_dir) / "depth.ndjson"
                    if active_candidate.is_file():
                        return active_candidate
            except OSError:
                pass

        # 2. Prefer the canonical per-video sidecar path when present.
        if default_path.is_file():
            return default_path

        # 3. Fall back to a configured custom output directory if it matches this video.
        try:
            custom_output = str(
                self.resolved_depth_config().get("output_dir") or ""
            ).strip()
        except Exception:
            custom_output = ""
        if custom_output:
            custom_candidate = (
                Path(custom_output).expanduser().resolve() / "depth.ndjson"
            )
            if custom_candidate.is_file() and _ndjson_matches_video(
                custom_candidate, video_path.name
            ):
                return custom_candidate

        return default_path

    def _build_depth_overlay(
        self, frame_rgb: Optional[np.ndarray], depth_map: np.ndarray
    ) -> np.ndarray:
        _ = frame_rgb
        grayscale = self._is_grayscale_overlay_enabled()
        rgba, _, _ = colorize_depth_map(
            depth_map,
            grayscale=grayscale,
            alpha=200,
            max_samples=_DEPTH_PERCENTILE_MAX_SAMPLES,
        )
        return rgba

    def _load_depth_overlay_from_record(
        self, record: Dict[str, object], frame_rgb: Optional[np.ndarray] = None
    ) -> Optional[np.ndarray]:
        try:
            depth = decode_depth_record(record)
        except (ValueError, TypeError, OSError):
            logger.debug("Skipping malformed depth overlay record.", exc_info=True)
            return None
        height, width = self._resolve_target_shape(record, frame_rgb, depth.shape[:2])
        if height <= 0 or width <= 0:
            return None
        if depth.shape != (height, width):
            depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)
        return self._build_depth_overlay(frame_rgb, depth)

    def _current_frame_rgb(self) -> Optional[np.ndarray]:
        pixmap = getattr(self.window.canvas, "pixmap", None)
        if pixmap is None or pixmap.isNull():
            return None
        qimg = pixmap.toImage()
        try:
            return convert_qt_image_to_rgb_cv_image(qimg).copy()
        except Exception:
            return None

    def _restore_canvas_frame(self) -> None:
        filename = getattr(self.window, "filename", None)
        canvas = getattr(self.window, "canvas", None)
        load_predict = getattr(self.window, "loadPredictShapes", None)

        if filename:
            qimg = QtGui.QImage(str(filename))
            if not qimg.isNull():
                if canvas is not None:
                    canvas.loadPixmap(QtGui.QPixmap.fromImage(qimg), clear_shapes=False)
                if callable(load_predict):
                    load_predict(self.window.frame_number, filename)
                return

        # Live video mode without extracted disk frame images: request frame reload.
        frame_num = getattr(self.window, "frame_number", None)
        if (
            getattr(self.window, "video_loader", None) is not None
            and frame_num is not None
            and callable(getattr(self.window, "set_frame_number", None))
        ):
            self.window.set_frame_number(int(frame_num))
            return

        cached_image = getattr(self.window, "image", None)
        if (
            isinstance(cached_image, QtGui.QImage)
            and not cached_image.isNull()
            and canvas is not None
        ):
            canvas.loadPixmap(QtGui.QPixmap.fromImage(cached_image), clear_shapes=False)
            if callable(load_predict) and filename:
                load_predict(frame_num, filename)

    @QtCore.Slot(object)
    def _on_video_depth_finished(self, result: object) -> None:
        if self._is_stale_sender():
            return
        self._handle_video_depth_finished(
            result,
            output_dir=self._active_output_dir,
            worker_thread=self._video_depth_worker_thread,
        )

    def _handle_video_depth_finished(
        self,
        result,
        *,
        output_dir: str,
        worker_thread: Optional[QtCore.QThread],
    ) -> None:
        was_preview_active = bool(self._depth_preview_active)
        was_stopped = bool(
            self._stop_requested
            or (
                self._video_depth_worker is not None
                and getattr(self._video_depth_worker, "is_stopped", lambda: False)()
            )
        )
        completed_video = self._active_video_file
        self._stop_requested = False
        self._active_worker_generation = None

        with self._preview_lock:
            self._pending_live_preview = None
            self._live_preview_queued = False
        with contextlib.suppress(Exception):
            if self.window.canvas:
                self.window.canvas.setDepthPreviewOverlay(None)
        worker = self._video_depth_worker
        self._video_depth_worker = None
        self._video_depth_worker_thread = None
        if worker_thread is not None:
            retire_thread(worker_thread, worker, wait_ms=3000, delete_later=True)
        self._depth_preview_active = False

        if (
            was_stopped
            or result == "Stopped"
            or isinstance(result, InferenceCancelledError)
        ):
            if was_preview_active:
                with contextlib.suppress(Exception):
                    self._restore_canvas_frame()
            with contextlib.suppress(Exception):
                self.window.statusBar().showMessage(
                    self.window.tr("Video Depth Anything cancelled."), 3000
                )
            return

        if isinstance(result, Exception):
            if was_preview_active:
                with contextlib.suppress(Exception):
                    self._restore_canvas_frame()
            QtWidgets.QMessageBox.critical(
                self.window,
                self.window.tr("Video Depth Anything"),
                self.window.tr("Video Depth Anything failed:\n%s") % str(result),
            )
            self.window.statusBar().showMessage(
                self.window.tr("Video Depth Anything failed."), 5000
            )
            return

        matches_open_video = True
        open_video = getattr(self.window, "video_file", None)
        if completed_video is not None:
            if not open_video:
                matches_open_video = False
            else:
                try:
                    matches_open_video = (
                        Path(open_video).expanduser().resolve() == completed_video
                    )
                except OSError:
                    matches_open_video = True

        if matches_open_video:
            self.load_depth_ndjson_records()
            self._restore_canvas_frame()
            frame_num = getattr(self.window, "frame_number", None)
            if frame_num is not None:
                with contextlib.suppress(Exception):
                    self.update_overlay_for_frame(int(frame_num))

        QtWidgets.QMessageBox.information(
            self.window,
            self.window.tr("Video Depth Anything"),
            self.window.tr("Depth outputs saved to %s.") % output_dir,
        )
        self.window.statusBar().showMessage(
            self.window.tr("Video Depth Anything complete."), 5000
        )
