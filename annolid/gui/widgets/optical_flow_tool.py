from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import threading
from typing import Dict, Optional, Tuple

import numpy as np
from qtpy import QtCore, QtWidgets

from annolid.gui.qt_threads import (
    anchor_thread,
    configure_worker_thread_stack,
    retire_thread,
)
from annolid.gui.widgets.optical_flow_dialog import FlowOptionsDialog
from annolid.gui.workers import FlexibleWorker
from annolid.motion.flow_runner import (
    decode_flow_component,
    decode_flow_record,
    ensure_rgba_overlay,
    process_video_flow,
    render_flow_overlay,
)
from annolid.motion.optical_flow import (
    OpticalFlowPreferences,
    optical_flow_settings_from,
    resolve_optical_flow_backend_flags,
)
from annolid.utils.logger import logger

FlowPreferences = OpticalFlowPreferences
_MAX_DECODED_FLOW_CACHE = 16
_MAX_RENDERED_OVERLAY_CACHE = 16
_ROBUST_GLOBAL_MAG_MIN_FRAMES = 5
_FLOW_FRAME_INDEX_BYTES_RE = re.compile(rb'"frame_index"\s*:\s*(-?\d+)')
_FLOW_SCALE_LOCAL_BYTES_RE = re.compile(rb'"scale"\s*:\s*\{([^{}]{0,256})\}')
_FLOW_SCALE_P95_BYTES_RE = re.compile(
    rb'"p95"\s*:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)'
)
_FLOW_SCALE_MAX_BYTES_RE = re.compile(
    rb'"max"\s*:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)'
)


def persist_optical_flow_preferences(
    settings: object, prefs: OpticalFlowPreferences
) -> None:
    """Persist `OpticalFlowPreferences` into `QSettings` when available."""
    if not isinstance(settings, QtCore.QSettings):
        return
    for key, value in prefs.qsettings_items():
        settings.setValue(key, value)


@dataclass
class FlowRunSettings(OpticalFlowPreferences):
    video_path: str = ""
    ndjson_path: str = ""
    csv_path: str = ""


class OpticalFlowTool(QtCore.QObject):
    """Encapsulates optical-flow UI, running, and indexed NDJSON overlay playback."""

    def __init__(self, window: QtWidgets.QWidget, manager=None) -> None:
        super().__init__(window)
        self._window = window
        self._manager = manager
        self._worker: Optional[FlexibleWorker] = None
        self._worker_thread: Optional[QtCore.QThread] = None
        self._active_ndjson_path: Optional[Path] = None
        self._live_running: bool = False
        self._stop_requested: bool = False
        self._overlay_visible: bool = True
        # Optional in-memory records override + lightweight byte-offset index for disk files.
        self._records: Dict[int, Dict[str, object]] = {}
        self._record_offsets: Dict[int, int] = {}
        self._indexed_ndjson_path: Optional[Path] = None
        self._decoded_flow_cache: OrderedDict[
            int, Tuple[Optional[object], np.ndarray]
        ] = OrderedDict()
        self._rendered_overlay_cache: OrderedDict[
            Tuple[int, Tuple[object, ...]], np.ndarray
        ] = OrderedDict()
        self._global_mag_max: Optional[float] = None
        self._preview_lock = threading.Lock()
        self._pending_live_preview: Optional[dict] = None
        self._pending_live_preview_generation: Optional[int] = None
        self._live_preview_queued: bool = False
        self._live_preview_frame: Optional[int] = None
        self._live_preview_overlay: Optional[np.ndarray] = None
        self._live_run_opacity: int = 70
        self._live_run_video_path: Optional[Path] = None
        self._live_run_index_out: Optional[dict[str, object]] = None
        self._run_generation: int = 0
        self._active_worker_generation: Optional[int] = None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def run(self) -> None:
        if self._is_processing():
            self._show_already_running_message()
            return

        settings = self._build_run_settings()
        if not settings:
            return
        self._start_worker(settings)

    def stop(self, timeout_ms: int = 3000) -> None:
        """Cooperatively stop an active background optical-flow worker."""
        worker = self._worker
        worker_thread = self._worker_thread
        self._run_generation += 1
        self._live_running = False
        self._active_worker_generation = None
        self._live_preview_frame = None
        self._live_preview_overlay = None
        self._live_run_video_path = None
        self._live_run_index_out = None
        with self._preview_lock:
            self._pending_live_preview = None
            self._pending_live_preview_generation = None
            self._live_preview_queued = False
        if worker is not None:
            self._stop_requested = True
            try:
                worker.request_stop()
            except Exception:
                logger.debug("Failed to request optical-flow stop.", exc_info=True)
        if worker_thread is not None:
            self._worker = None
            self._worker_thread = None
            retire_thread(
                worker_thread, worker, wait_ms=int(timeout_ms), delete_later=True
            )

    def is_live_running(self) -> bool:
        return bool(self._live_running)

    def is_overlay_visible(self) -> bool:
        return bool(self._overlay_visible)

    def _sync_overlay_visibility_action(self) -> None:
        actions = getattr(self._window, "actions", None)
        action = getattr(actions, "toggle_optical_flow_overlay_visible", None)
        if action is None:
            return
        if isinstance(action, QtCore.QObject):
            with QtCore.QSignalBlocker(action):
                action.setChecked(bool(self._overlay_visible))
            return
        if callable(getattr(action, "setChecked", None)):
            action.setChecked(bool(self._overlay_visible))

    def set_overlay_visible(self, visible: bool) -> None:
        """Show or hide the optical-flow overlay without discarding indexed records."""
        flag = bool(visible)
        if flag == self._overlay_visible:
            self._sync_overlay_visibility_action()
            return
        self._overlay_visible = flag
        self._sync_overlay_visibility_action()
        if not flag:
            w = self._window
            try:
                if getattr(w, "canvas", None):
                    w.canvas.setFlowPreviewOverlay(None)
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed clearing flow preview overlay when hiding: %s", exc
                )
            return
        self.refresh_current_frame_overlay()

    def configure(self) -> None:
        """Open a dialog to set optical-flow defaults without starting a run."""
        prefs = self._current_preferences()
        dialog = FlowOptionsDialog.from_preferences(prefs, parent=self._window)
        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return
        updated = dialog.preferences()
        if updated is None:
            return
        manager = self._manager or getattr(self._window, "optical_flow_manager", None)
        if manager is not None and callable(
            getattr(manager, "apply_preferences", None)
        ):
            manager.apply_preferences(updated, persist=True, refresh_overlay=True)
        else:
            self._apply_preferences_to_window(updated)
            self._persist_preferences(updated)
            self.refresh_current_frame_overlay()
        try:
            self._window.statusBar().showMessage(
                self._window.tr("Optical flow settings updated."), 2500
            )
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed showing optical flow settings status message: %s", exc)

    def refresh_current_frame_overlay(self) -> None:
        """Re-render the active frame's flow overlay after settings change."""
        if self._live_running:
            return
        frame_num = getattr(self._window, "frame_number", None)
        if frame_num is None:
            return
        try:
            frame_idx = int(frame_num)
        except (TypeError, ValueError):
            return
        if self.has_overlay_for_frame(frame_idx):
            self.update_overlay_for_frame(frame_idx)

    def clear(self) -> None:
        if self._is_processing():
            self.stop()
        self._run_generation += 1
        self._active_ndjson_path = None
        self._records = {}
        self._record_offsets = {}
        self._indexed_ndjson_path = None
        self._decoded_flow_cache.clear()
        self._rendered_overlay_cache.clear()
        self._global_mag_max = None
        self._live_running = False
        self._stop_requested = False
        self._live_preview_frame = None
        self._live_preview_overlay = None
        self._live_run_video_path = None
        self._live_run_index_out = None
        with self._preview_lock:
            self._pending_live_preview = None
            self._pending_live_preview_generation = None
            self._live_preview_queued = False
        w = self._window
        try:
            if getattr(w, "canvas", None):
                w.canvas.setFlowPreviewOverlay(None)
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed clearing flow preview overlay on reset: %s", exc)

    def resolve_flow_ndjson_path(
        self, video_file: Optional[str] = None
    ) -> Optional[Path]:
        """Return the optical-flow NDJSON path for the active video, if any."""
        return self._flow_ndjson_path(video_file)

    @staticmethod
    def _extract_mag_max_fast(raw_line: bytes) -> Tuple[bool, Optional[float]]:
        """Extract ``scale.p95`` (or legacy ``scale.max``) via bounded C ``bytes.find()``.

        Returns `(resolved, mag_scale)`. When `resolved` is False, the caller falls back
        to full `json.loads()` for non-standard or truncated record structures.
        """
        line_len = len(raw_line)
        for key in (b'"flow_mag_raw"', b'"flow_magnitude"'):
            key_pos = raw_line.find(key)
            if key_pos < 0:
                continue
            colon_pos = raw_line.find(b":", key_pos + len(key))
            if colon_pos < 0:
                return False, None
            val_pos = colon_pos + 1
            while val_pos < line_len and raw_line[val_pos] in (32, 9, 10, 13):
                val_pos += 1
            if val_pos >= line_len:
                return False, None
            if raw_line[val_pos] != 123:  # ord('{')
                continue
            first_close = raw_line.find(b"}", val_pos + 1)
            if first_close < 0:
                return False, None
            scale_pos = raw_line.find(b'"scale"', val_pos + 1, first_close)
            if scale_pos >= 0:
                scale_match = _FLOW_SCALE_LOCAL_BYTES_RE.match(
                    raw_line, scale_pos, min(line_len, scale_pos + 320)
                )
                if scale_match is None:
                    return False, None
                scale_body = scale_match.group(1)
                num_match = _FLOW_SCALE_P95_BYTES_RE.search(
                    scale_body
                ) or _FLOW_SCALE_MAX_BYTES_RE.search(scale_body)
                if num_match is None:
                    return False, None
                try:
                    parsed_val = float(num_match.group(1))
                except (TypeError, ValueError):
                    return True, None
                if np.isfinite(parsed_val) and parsed_val > 0.0:
                    return True, parsed_val
                return True, None
            if raw_line.find(b"{", val_pos + 1, first_close) < 0:
                continue
            return False, None
        return True, None

    @classmethod
    def _extract_flow_index_and_mag_max(
        cls, raw_line: bytes
    ) -> Tuple[Optional[int], Optional[float]]:
        """Extract `(frame_index, mag_scale)` without decoding huge base64 flow payloads."""
        # Fast path only for structurally complete JSON objects containing flow payloads;
        # truncated/corrupt lines fall through to json.loads() so they are rejected cleanly.
        structurally_plausible = (
            len(raw_line) >= 2
            and raw_line[0] == 123  # '{'
            and raw_line[-1] == 125  # '}'
            and (
                b'"flow_dx_raw"' in raw_line
                or b'"flow_dx"' in raw_line
                or b'"otherData"' in raw_line
            )
        )
        frame_index: Optional[int] = None
        if structurally_plausible:
            head = raw_line[:512]
            match = _FLOW_FRAME_INDEX_BYTES_RE.search(head)
            if match is not None:
                try:
                    frame_index = int(match.group(1))
                except (TypeError, ValueError):
                    frame_index = None
            if frame_index is None and len(raw_line) > 512:
                tail = raw_line[-512:]
                match = _FLOW_FRAME_INDEX_BYTES_RE.search(tail)
                if match is not None:
                    try:
                        frame_index = int(match.group(1))
                    except (TypeError, ValueError):
                        frame_index = None

            if frame_index is not None:
                resolved, mag_max = cls._extract_mag_max_fast(raw_line)
                if resolved:
                    return frame_index, mag_max

        try:
            data = json.loads(raw_line.decode("utf-8"))
        except Exception:
            return None, None
        if not isinstance(data, dict):
            return None, None
        try:
            parsed_frame = int(data.get("frame_index", -1))
        except (TypeError, ValueError):
            return None, None
        mag_val: Optional[float] = None
        other = data.get("otherData") or {}
        if isinstance(other, dict):
            mag_info = other.get("flow_mag_raw") or other.get("flow_magnitude") or {}
            scale = mag_info.get("scale") if isinstance(mag_info, dict) else None
            if isinstance(scale, dict):
                raw_scale = scale.get("p95")
                if raw_scale is None:
                    raw_scale = scale.get("max", 0.0)
                try:
                    parsed_max = float(raw_scale)
                    if np.isfinite(parsed_max) and parsed_max > 0.0:
                        mag_val = parsed_max
                except (TypeError, ValueError):
                    mag_val = None
        return parsed_frame, mag_val

    @classmethod
    def index_flow_ndjson_file(
        cls,
        path: Optional[Path],
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[Optional[Path], Dict[int, int], Optional[float], int]:
        """Pure-Python byte-offset indexer safe to invoke off the GUI thread."""
        offsets: Dict[int, int] = {}
        frame_mag_by_idx: Dict[int, float] = {}
        bad_lines = 0
        if not path or not path.exists():
            return None, offsets, None, 0
        try:
            with path.open("rb") as fh:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        return None, {}, None, 0
                    offset = fh.tell()
                    raw_line = fh.readline()
                    if not raw_line:
                        break
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    frame_index, mag_max = cls._extract_flow_index_and_mag_max(stripped)
                    if frame_index is None:
                        bad_lines += 1
                        continue
                    if frame_index >= 0:
                        offsets[frame_index] = offset
                        if mag_max is not None:
                            frame_mag_by_idx[frame_index] = mag_max
        except OSError:
            logger.warning(
                "Failed to index optical-flow NDJSON at %s.",
                path,
                exc_info=True,
            )
            return None, {}, None, bad_lines

        frame_mag_maxes = list(frame_mag_by_idx.values())
        global_mag_max: Optional[float] = None
        if len(frame_mag_maxes) >= _ROBUST_GLOBAL_MAG_MIN_FRAMES:
            global_mag_max = float(np.percentile(frame_mag_maxes, 95.0, method="lower"))
        elif frame_mag_maxes:
            global_mag_max = float(max(frame_mag_maxes))
        resolved_mag_max = (
            global_mag_max
            if (global_mag_max is not None and global_mag_max > 0.0)
            else None
        )
        return (path if offsets else None), offsets, resolved_mag_max, bad_lines

    def apply_indexed_records(
        self,
        path: Optional[Path],
        offsets: Dict[int, int],
        global_mag_max: Optional[float],
        *,
        bad_lines: int = 0,
    ) -> None:
        """Apply precomputed optical-flow NDJSON offsets on the GUI thread."""
        self._records = {}
        self._decoded_flow_cache.clear()
        self._rendered_overlay_cache.clear()
        if bad_lines > 0:
            logger.warning(
                "Skipped %d malformed record(s) while indexing optical-flow NDJSON %s.",
                bad_lines,
                path,
            )
        self._record_offsets = dict(offsets or {})
        self._indexed_ndjson_path = path if self._record_offsets else None
        self._global_mag_max = (
            global_mag_max
            if (global_mag_max is not None and global_mag_max > 0.0)
            else None
        )

    def load_records(self, video_file: Optional[str] = None) -> None:
        path = self._flow_ndjson_path(video_file)
        if not path:
            self.apply_indexed_records(None, {}, None)
            return
        self._load_records_from_path(path)

    def _load_records_from_path(self, path: Path) -> None:
        """Index NDJSON frame byte offsets without holding base64 payloads in RAM."""
        resolved_path, offsets, global_mag_max, bad_lines = self.index_flow_ndjson_file(
            path
        )
        self.apply_indexed_records(
            resolved_path,
            offsets,
            global_mag_max,
            bad_lines=bad_lines,
        )

    def _read_indexed_record(self, frame_number: int) -> Optional[Dict[str, object]]:
        if frame_number in self._records:
            return self._records[frame_number]
        offset = self._record_offsets.get(frame_number)
        path = self._indexed_ndjson_path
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
                "Failed to read optical-flow record for frame %s from %s.",
                frame_number,
                path,
                exc_info=True,
            )
            return None

    def _decoded_flow_for_frame(self, frame_number: int) -> Optional[np.ndarray]:
        record_override = self._records.get(frame_number)
        cached = self._decoded_flow_cache.get(frame_number)
        if cached is not None:
            cached_record, cached_flow = cached
            if cached_record is record_override:
                self._decoded_flow_cache.move_to_end(frame_number)
                return cached_flow
        record = (
            record_override
            if record_override is not None
            else self._read_indexed_record(frame_number)
        )
        if record is None:
            return None
        flow = decode_flow_record(record)
        if flow is None:
            return None
        self._decoded_flow_cache[frame_number] = (record_override, flow)
        self._decoded_flow_cache.move_to_end(frame_number)
        while len(self._decoded_flow_cache) > _MAX_DECODED_FLOW_CACHE:
            self._decoded_flow_cache.popitem(last=False)
        return flow

    def _overlay_cache_signature(
        self,
        prefs: OpticalFlowPreferences,
        frame_idx: int,
    ) -> Tuple[object, ...]:
        global_max = self._global_mag_max if prefs.stable_hsv else None
        record_override = self._records.get(frame_idx)
        return (
            prefs.visualization,
            int(prefs.opacity),
            int(prefs.quiver_step),
            float(prefs.quiver_gain),
            bool(prefs.stable_hsv),
            bool(prefs.show_legend),
            global_max,
            id(record_override) if record_override is not None else None,
            len(record_override) if isinstance(record_override, dict) else None,
        )

    def update_overlay_for_frame(
        self, frame_number: int, frame_rgb: Optional[np.ndarray] = None
    ) -> None:
        _ = frame_rgb
        w = self._window
        if not getattr(w, "canvas", None):
            return
        if self._live_running:
            # During a live run, re-apply the latest live preview overlay when async
            # frame decoding finishes reloading that frame (preventing canvas.resetState()
            # from wiping the live overlay), without touching stale NDJSON records.
            if (
                self._overlay_visible
                and self._live_preview_overlay is not None
                and self._live_preview_frame == int(frame_number)
            ):
                w.canvas.setFlowPreviewOverlay(self._live_preview_overlay)
            return
        if not self._overlay_visible:
            w.canvas.setFlowPreviewOverlay(None)
            return
        frame_idx = int(frame_number)
        if not self.has_overlay_for_frame(frame_idx):
            w.canvas.setFlowPreviewOverlay(None)
            return

        prefs = self._current_preferences()
        cache_key = (frame_idx, self._overlay_cache_signature(prefs, frame_idx))
        cached_overlay = self._rendered_overlay_cache.get(cache_key)
        if cached_overlay is not None:
            self._rendered_overlay_cache.move_to_end(cache_key)
            w.canvas.setFlowPreviewOverlay(cached_overlay)
            return

        flow = self._decoded_flow_for_frame(frame_idx)
        if flow is None:
            w.canvas.setFlowPreviewOverlay(None)
            return
        overlay = self._overlay_from_flow(flow, prefs=prefs)
        if overlay is None:
            w.canvas.setFlowPreviewOverlay(None)
            return
        overlay = ensure_rgba_overlay(overlay, opacity=int(prefs.opacity))
        self._rendered_overlay_cache[cache_key] = overlay
        self._rendered_overlay_cache.move_to_end(cache_key)
        while len(self._rendered_overlay_cache) > _MAX_RENDERED_OVERLAY_CACHE:
            self._rendered_overlay_cache.popitem(last=False)
        w.canvas.setFlowPreviewOverlay(overlay)

    def has_overlay_for_frame(self, frame_number: int) -> bool:
        try:
            idx = int(frame_number)
            return (idx in self._record_offsets) or (idx in self._records)
        except (TypeError, ValueError):
            return False

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _is_processing(self) -> bool:
        return bool(self._worker_thread and self._worker_thread.isRunning())

    def _show_already_running_message(self) -> None:
        w = self._window
        QtWidgets.QMessageBox.information(
            w,
            w.tr("Already running"),
            w.tr("Optical flow is already processing a video."),
        )

    def _build_run_settings(self) -> Optional[FlowRunSettings]:
        video_path = self._resolve_video_path()
        if not video_path:
            return None

        prefs = self._current_preferences()
        self._apply_preferences_to_window(prefs)
        ndjson_path = self._default_ndjson_path(video_path)
        csv_path = (
            str(ndjson_path.with_name(f"{ndjson_path.stem}_stats.csv"))
            if prefs.export_csv
            else ""
        )
        return FlowRunSettings(
            video_path=video_path,
            ndjson_path=str(ndjson_path),
            csv_path=csv_path,
            backend=prefs.backend,
            raft_model=prefs.raft_model,
            dis_preset=prefs.dis_preset,
            visualization=prefs.visualization,
            opacity=int(prefs.opacity),
            quiver_step=int(prefs.quiver_step),
            quiver_gain=float(prefs.quiver_gain),
            stable_hsv=bool(prefs.stable_hsv),
            export_csv=bool(prefs.export_csv),
            show_legend=bool(prefs.show_legend),
            farneback_pyr_scale=float(prefs.farneback_pyr_scale),
            farneback_levels=int(prefs.farneback_levels),
            farneback_winsize=int(prefs.farneback_winsize),
            farneback_iterations=int(prefs.farneback_iterations),
            farneback_poly_n=int(prefs.farneback_poly_n),
            farneback_poly_sigma=float(prefs.farneback_poly_sigma),
        )

    def _resolve_video_path(self) -> Optional[str]:
        w = self._window
        video_path = getattr(w, "video_file", "") or ""
        if not video_path:
            video_path, _ = QtWidgets.QFileDialog.getOpenFileName(
                w,
                w.tr("Select video for optical flow"),
                str(Path.home()),
                w.tr("Video Files (*.mp4 *.avi *.mov *.mkv)"),
            )
        if not video_path:
            return None
        return str(Path(video_path).expanduser().resolve())

    def _apply_preferences_to_window(self, prefs: OpticalFlowPreferences) -> None:
        prefs.apply_to_target(self._window)
        manager = self._manager or getattr(self._window, "optical_flow_manager", None)
        if manager is not None:
            prefs.apply_to_target(manager)
            if hasattr(manager, "_preferences"):
                manager._preferences = prefs

    def _persist_preferences(self, prefs: OpticalFlowPreferences) -> None:
        persist_optical_flow_preferences(getattr(self._window, "settings", None), prefs)

    def _current_preferences(self) -> OpticalFlowPreferences:
        return OpticalFlowPreferences.from_source(self._window)

    def _start_worker(self, settings: FlowRunSettings) -> None:
        w = self._window
        self._run_generation += 1
        run_gen = self._run_generation
        self._active_worker_generation = run_gen
        self._live_running = True
        self._stop_requested = False
        self._live_preview_frame = None
        self._live_preview_overlay = None
        self._live_run_opacity = int(settings.opacity)
        self._live_run_video_path = (
            Path(settings.video_path).expanduser().resolve()
            if settings.video_path
            else None
        )
        run_index_out: dict[str, object] = {}
        self._live_run_index_out = run_index_out
        self._active_ndjson_path = Path(settings.ndjson_path)
        _, use_torch_farneback = resolve_optical_flow_backend_flags(settings.backend)
        use_cpu_only = bool(getattr(w, "use_cpu_only", False))
        runtime_opts = optical_flow_settings_from(w, use_cpu_only=use_cpu_only)
        torch_device = runtime_opts.get("optical_flow_torch_device")
        worker = FlexibleWorker(
            process_video_flow,
            settings.video_path,
            backend=settings.backend,
            dis_preset=settings.dis_preset,
            save_csv=settings.csv_path or None,
            save_ndjson=settings.ndjson_path,
            sample_stride=1,
            visualization=settings.visualization,
            raft_model=settings.raft_model,
            opacity=settings.opacity,
            quiver_step=settings.quiver_step,
            quiver_gain=settings.quiver_gain,
            stable_hsv=settings.stable_hsv,
            use_torch_farneback=use_torch_farneback,
            farneback_pyr_scale=settings.farneback_pyr_scale,
            farneback_levels=settings.farneback_levels,
            farneback_winsize=settings.farneback_winsize,
            farneback_iterations=settings.farneback_iterations,
            farneback_poly_n=settings.farneback_poly_n,
            farneback_poly_sigma=settings.farneback_poly_sigma,
            scale=float(runtime_opts.get("optical_flow_scale", 1.0)),
            max_dim=runtime_opts.get("optical_flow_max_dim"),
            torch_device=torch_device,
            raft_iters=runtime_opts.get("optical_flow_raft_iters"),
            progress_callback=None,
            preview_callback=None,
            preview_as_rgba=True,
            fade_static=True,
            draw_legend=bool(settings.show_legend),
            index_out=run_index_out,
        )
        with self._preview_lock:
            self._pending_live_preview = None
            self._pending_live_preview_generation = None
            self._live_preview_queued = False

        def _enqueue_live_preview(payload: dict) -> None:
            should_emit = False
            with self._preview_lock:
                self._pending_live_preview = payload
                self._pending_live_preview_generation = run_gen
                if not self._live_preview_queued:
                    self._live_preview_queued = True
                    should_emit = True
            if should_emit:
                worker.preview_signal.emit(None)

        worker._annolid_run_generation = run_gen
        worker._kwargs["progress_callback"] = (
            lambda percent: worker.progress_signal.emit(percent)
        )
        worker._kwargs["preview_callback"] = _enqueue_live_preview

        worker.progress_signal.connect(self._on_progress, QtCore.Qt.QueuedConnection)
        worker.preview_signal.connect(self._on_preview, QtCore.Qt.QueuedConnection)
        worker.finished_signal.connect(
            self._on_worker_finished,
            QtCore.Qt.QueuedConnection,
        )

        worker_thread = configure_worker_thread_stack(QtCore.QThread())
        worker.moveToThread(worker_thread)
        if isinstance(worker_thread, QtCore.QObject):
            anchor_thread(worker_thread, worker)
        worker.finished_signal.connect(worker_thread.quit, QtCore.Qt.QueuedConnection)
        worker_thread.started.connect(worker.run, QtCore.Qt.QueuedConnection)
        worker_thread.start()

        self._worker = worker
        self._worker_thread = worker_thread
        try:
            w.statusBar().showMessage(w.tr("Optical flow running..."), 3000)
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed showing optical flow running status message: %s", exc)

    def _opacity_alpha(self) -> int:
        w = self._window
        opacity = float(getattr(w, "flow_opacity", 70))
        return int(np.clip(opacity, 0, 100) / 100.0 * 255.0)

    def _default_ndjson_path(self, video_file: Optional[str] = None) -> Path:
        path = self._flow_ndjson_path(video_file)
        if path:
            return path
        return Path.home() / "flow.ndjson"

    def _flow_ndjson_path(self, video_file: Optional[str] = None) -> Optional[Path]:
        candidate = video_file or getattr(self._window, "video_file", None)
        if not candidate:
            return None
        video_path = Path(candidate).expanduser()
        if video_file is None:
            results_folder = getattr(self._window, "video_results_folder", None)
            if results_folder:
                return (
                    Path(results_folder).expanduser() / f"{video_path.stem}_flow.ndjson"
                )
        if video_path.exists():
            try:
                video_path = video_path.resolve()
            except OSError:
                pass
        flow_dir = video_path.parent / video_path.stem
        return flow_dir / f"{video_path.stem}_flow.ndjson"

    def _decode_flow_component(
        self, comp: Dict[str, object], height: int, width: int
    ) -> Optional[np.ndarray]:
        return decode_flow_component(comp, height, width)

    def _overlay_from_flow(
        self,
        flow: np.ndarray,
        *,
        prefs: Optional[OpticalFlowPreferences] = None,
    ) -> Optional[np.ndarray]:
        active_prefs = prefs or self._current_preferences()
        try:
            global_max = self._global_mag_max if active_prefs.stable_hsv else None
            return render_flow_overlay(
                flow,
                visualization=active_prefs.visualization,
                opacity=active_prefs.opacity,
                quiver_step=active_prefs.quiver_step,
                quiver_gain=active_prefs.quiver_gain,
                max_mag=global_max,
                as_rgba=True,
                fade_static=True,
                draw_legend=bool(active_prefs.show_legend),
            )
        except Exception:
            logger.debug(
                "Failed rendering optical-flow overlay from flow field.", exc_info=True
            )
            return None

    def _overlay_from_record(self, record: Dict[str, object]) -> Optional[np.ndarray]:
        flow = decode_flow_record(record)
        if flow is None:
            return None
        return self._overlay_from_flow(flow)

    @QtCore.Slot(int)
    def _on_progress(self, percent: int) -> None:
        sender = self.sender()
        sender_gen = getattr(sender, "_annolid_run_generation", None)
        if sender_gen is not None and sender_gen != self._run_generation:
            return
        if (
            sender is not None
            and self._worker is not None
            and sender is not self._worker
        ):
            return
        if not self._live_running:
            return
        w = self._window
        try:
            w.statusBar().showMessage(w.tr("Optical flow %d%%") % int(percent), 1500)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Failed updating optical flow progress message: %s", exc)

    @QtCore.Slot(object)
    def _on_preview(self, payload: object) -> None:
        if payload is None:
            with self._preview_lock:
                payload = self._pending_live_preview
                payload_gen = self._pending_live_preview_generation
                self._pending_live_preview = None
                self._pending_live_preview_generation = None
                self._live_preview_queued = False
            if payload_gen is not None and payload_gen != self._run_generation:
                return
            if self._stop_requested:
                return
        elif self._stop_requested:
            return
        if not self._overlay_visible:
            return
        w = self._window
        try:
            overlay = None
            frame_index = None
            mean_flow = None
            if isinstance(payload, dict):
                overlay = payload.get("overlay")
                frame_index = payload.get("frame_index")
                mean_flow = payload.get("mean_flow")
            if overlay is None:
                return
            overlay_arr = np.asarray(overlay, dtype=np.uint8)
            if overlay_arr.ndim != 3 or overlay_arr.shape[2] < 3:
                return
            opacity_pct = int(round(float(getattr(w, "flow_opacity", 70))))
            overlay = ensure_rgba_overlay(
                overlay_arr,
                opacity=opacity_pct,
                rescale_alpha=(opacity_pct != self._live_run_opacity),
                reference_opacity=self._live_run_opacity,
            )
            if frame_index is not None:
                self._live_preview_frame = int(frame_index)
                self._live_preview_overlay = overlay
            else:
                self._live_preview_overlay = overlay

            # Avoid seeking the window if the user has unsaved edits (which would
            # pop a modal Save prompt on every preview frame) or if running on a
            # different external video.
            open_video = getattr(w, "video_file", None)
            same_video = True
            if open_video and self._live_run_video_path is not None:
                try:
                    same_video = (
                        Path(open_video).expanduser().resolve()
                        == self._live_run_video_path
                    )
                except OSError:
                    same_video = True
            if (
                frame_index is not None
                and same_video
                and not bool(getattr(w, "dirty", False))
            ):
                try:
                    w.set_frame_number(int(frame_index))
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug(
                        "Failed syncing frame number during optical flow preview: %s",
                        exc,
                    )
            if same_video and getattr(w, "canvas", None):
                w.canvas.setFlowPreviewOverlay(overlay)
            if isinstance(mean_flow, dict) and "magnitude" in mean_flow:
                try:
                    mag_val = float(mean_flow["magnitude"])
                    if np.isfinite(mag_val) and frame_index is not None:
                        w.statusBar().showMessage(
                            w.tr("Optical flow frame %d (mean mag %.2f px)")
                            % (int(frame_index), mag_val),
                            1500,
                        )
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    pass
            if (
                frame_index is not None
                and getattr(w, "depth_manager", None) is not None
            ):
                try:
                    w._set_depth_preview_frame(int(frame_index))
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug(
                        "Failed syncing depth preview frame during optical flow preview: %s",
                        exc,
                    )
        except Exception as exc:
            logger.debug("Failed rendering optical flow preview frame: %s", exc)

    @QtCore.Slot(object)
    def _on_worker_finished(self, result: object) -> None:
        sender = self.sender()
        sender_gen = getattr(sender, "_annolid_run_generation", None)
        if sender_gen is not None and sender_gen != self._run_generation:
            return
        if (
            sender is not None
            and self._worker is not None
            and sender is not self._worker
        ):
            return
        w = self._window
        worker_gen = self._active_worker_generation
        is_stale_run = worker_gen is not None and worker_gen != self._run_generation
        if is_stale_run:
            self._active_worker_generation = None
            worker = self._worker
            worker_thread = self._worker_thread
            self._worker = None
            self._worker_thread = None
            self._active_ndjson_path = None
            if worker_thread is not None:
                retire_thread(worker_thread, worker, wait_ms=3000, delete_later=True)
            return

        self._active_worker_generation = None
        self._live_running = False
        self._live_preview_frame = None
        self._live_preview_overlay = None
        completed_video_path = self._live_run_video_path
        self._live_run_video_path = None
        completed_index_out = self._live_run_index_out
        self._live_run_index_out = None
        with self._preview_lock:
            self._pending_live_preview = None
            self._pending_live_preview_generation = None
            self._live_preview_queued = False
        was_stopped = self._stop_requested or (
            self._worker is not None
            and bool(getattr(self._worker, "is_stopped", lambda: False)())
        )
        self._stop_requested = False
        ndjson_path = self._active_ndjson_path
        worker = self._worker
        worker_thread = self._worker_thread
        self._worker = None
        self._worker_thread = None
        self._active_ndjson_path = None
        if worker_thread is not None:
            retire_thread(worker_thread, worker, wait_ms=3000, delete_later=True)

        if isinstance(result, Exception):
            QtWidgets.QMessageBox.critical(w, w.tr("Optical flow error"), str(result))
            return

        if was_stopped or result == "Stopped":
            frame_num = getattr(w, "frame_number", None)
            if frame_num is not None and self.has_overlay_for_frame(int(frame_num)):
                self.refresh_current_frame_overlay()
            else:
                try:
                    if getattr(w, "canvas", None):
                        w.canvas.setFlowPreviewOverlay(None)
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed clearing flow preview overlay after stop: %s", exc
                    )
            try:
                w.statusBar().showMessage(w.tr("Optical flow stopped."), 2500)
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed showing optical flow stopped status message: %s", exc
                )
            return

        if ndjson_path is None:
            return
        open_video = getattr(w, "video_file", None)
        matches_open_video = True
        if open_video and completed_video_path is not None:
            try:
                matches_open_video = (
                    Path(open_video).expanduser().resolve() == completed_video_path
                )
            except OSError:
                matches_open_video = True
        if matches_open_video:
            if (
                isinstance(completed_index_out, dict)
                and "offsets" in completed_index_out
                and isinstance(completed_index_out["offsets"], dict)
            ):
                self.apply_indexed_records(
                    completed_index_out.get("path"),
                    completed_index_out["offsets"],
                    completed_index_out.get("global_mag_max"),
                    bad_lines=int(completed_index_out.get("bad_lines", 0) or 0),
                )
            else:
                self._load_records_from_path(ndjson_path)
            self.refresh_current_frame_overlay()
        try:
            w.statusBar().showMessage(w.tr("Optical flow complete."), 3000)
        except (AttributeError, RuntimeError) as exc:
            logger.debug(
                "Failed showing optical flow completion status message: %s", exc
            )
        QtWidgets.QMessageBox.information(
            w,
            w.tr("Optical flow"),
            w.tr("Optical flow completed.\nNDJSON: %s") % str(ndjson_path),
        )
