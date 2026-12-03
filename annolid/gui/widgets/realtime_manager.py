from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import socket
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import cv2
import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

try:
    from annolid.gui.widgets.realtime_control_widget import RealtimeControlWidget
except ModuleNotFoundError:  # pragma: no cover - optional dependency guard

    class RealtimeControlWidget:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            raise ModuleNotFoundError(
                "RealtimeControlWidget requires optional dependency 'pyzmq'."
            )


from annolid.infrastructure.agent_config import load_agent_config as load_config
from annolid.services.realtime_cloud import GoogleDriveTool, GoogleOAuthHelper
from annolid.gui.realtime_launch import (
    _normalize_rtsp_source,
    parse_camera_source,
)
from annolid.gui.shape import MaskShape, Shape
from annolid.gui.widgets.bot_explain import _resolve_chat_widget
from annolid.gui.workers import PerceptionProcessWorker, RealtimeSubscriberWorker
from annolid.realtime.processing import (
    EyeBlinkClassifier,
    RealtimeBotReportThrottle,
    format_realtime_status_event,
)
from annolid.realtime.sources import redact_stream_url_credentials
from annolid.utils.log_paths import resolve_annolid_realtime_logs_root
from annolid.utils.logger import logger

if TYPE_CHECKING:
    from annolid.realtime.config import Config as RealtimeConfig


def _json_default(value: Any) -> Any:
    """Serialize numpy scalars/arrays and Paths safely for NDJSON logs."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


class RealtimeManager(QtCore.QObject):
    """Encapsulates realtime inference dock, workers, telemetry, and overlays."""

    _google_auth_refresh_requested = QtCore.Signal()
    _google_auth_status_ready = QtCore.Signal(str)
    _gdrive_upload_finished = QtCore.Signal(str, bool, str)
    _source_probe_finished = QtCore.Signal(bool, str)

    def __init__(self, window) -> None:
        super().__init__(window)
        self.window = window
        self._disposed = False
        self.destroyed.connect(self._mark_disposed)
        self.realtime_perception_worker = None
        self.realtime_subscriber_worker = None
        self._retiring_workers: List[Any] = []
        self._multi_camera_workers: Dict[str, Dict[str, Any]] = {}
        self._active_display_camera_id = ""
        self.realtime_running = False
        self._stopping = False
        self._handling_error = False
        self._last_start_error = ""
        self._stop_watchdog_timer: Optional[QtCore.QTimer] = None
        self._stop_watchdog_deadline = 0.0
        self._realtime_connect_address: Optional[str] = None
        self._realtime_shapes: List[Shape] = []
        self.realtime_log_enabled = False
        self.realtime_log_fp = None
        self.realtime_log_path: Optional[Path] = None
        self._realtime_log_last_flush_ts = 0.0
        self._realtime_log_flush_interval_sec = 1.0

        # Blink classifier (delegated to pure-NumPy helper while keeping legacy attributes)
        self._blink_classifier = EyeBlinkClassifier()
        self._blink_classifiers: Dict[str, EyeBlinkClassifier] = {}
        self._classify_eye_blinks = False
        self._blink_ear_threshold = 0.21
        self._blink_min_consecutive_frames = 2
        self._blink_state = self._blink_classifier.state

        self._last_realtime_model_name = ""
        self._last_realtime_camera_source = ""
        self._last_realtime_viewer_type = ""
        self._last_realtime_rtsp_transport = "auto"

        # Bot digest throttling
        self._bot_throttle = RealtimeBotReportThrottle()
        self._bot_report_enabled = False
        self._bot_report_interval_sec = 5.0
        self._bot_watch_labels: set[str] = set()
        self._bot_email_report = False
        self._bot_email_to = ""
        self._bot_email_min_interval_sec = 60.0
        self._bot_last_report_ts = 0.0
        self._bot_last_email_request_ts = 0.0
        self._bot_last_attempt_ts = 0.0
        self._bot_last_busy_log_ts = 0.0
        self._bot_report_signature = ""
        self._bot_report_signature_ts = 0.0
        self._bot_report_dedup_window_sec = 20.0
        self._bot_event_log_fp = None
        self._bot_event_log_path: Optional[Path] = None

        # Cloud upload state
        self._gdrive_auto_upload_enabled = False
        self._gdrive_auto_upload_delay_sec = 5.0
        self._gdrive_auto_upload_remote_folder = "annolid/realtime_detect"
        self._gdrive_auto_upload_skip_if_exists = True
        self._gdrive_pending_uploads: set[str] = set()
        self._gdrive_lock = threading.Lock()
        self._probe_in_flight = False

        # Connect internal thread-marshalling signals
        self._google_auth_refresh_requested.connect(self._check_google_auth_status)
        self._google_auth_status_ready.connect(self._on_google_auth_status_ready)
        self._gdrive_upload_finished.connect(self._on_gdrive_upload_finished)
        self._source_probe_finished.connect(self._on_source_probe_finished)
        self._auth_check_in_flight = False
        self._auth_login_in_flight = False

        # Dock + control widget
        self.realtime_control_dock = QtWidgets.QDockWidget(
            window.tr("Realtime Control"), window
        )
        self.realtime_control_dock.setObjectName("realtimeControlDock")
        self.realtime_control_widget = RealtimeControlWidget(
            parent=self.realtime_control_dock,
            config=window._config,
        )
        self.realtime_control_widget.start_requested.connect(
            self._handle_realtime_start_request
        )
        self.realtime_control_widget.stop_requested.connect(
            self.stop_realtime_inference
        )
        self.realtime_control_widget.google_auth_check_requested.connect(
            self._check_google_auth_status
        )
        self.realtime_control_widget.google_auth_login_requested.connect(
            self._start_google_auth_login
        )
        if hasattr(self.realtime_control_widget, "probe_source_requested"):
            self.realtime_control_widget.probe_source_requested.connect(
                self._start_source_probe
            )
        if hasattr(self.realtime_control_widget, "eye_control_toggled"):
            self.realtime_control_widget.eye_control_toggled.connect(
                self._on_live_eye_control_toggled
            )
        if hasattr(self.realtime_control_widget, "hand_control_toggled"):
            self.realtime_control_widget.hand_control_toggled.connect(
                self._on_live_hand_control_toggled
            )
        if hasattr(self.realtime_control_widget, "open_output_folder_requested"):
            self.realtime_control_widget.open_output_folder_requested.connect(
                self._open_realtime_output_folder
            )
        if hasattr(self.realtime_control_widget, "active_camera_changed"):
            self.realtime_control_widget.active_camera_changed.connect(
                self.set_active_display_camera
            )

        self.realtime_control_dock.setWidget(self.realtime_control_widget)
        self.realtime_control_dock.setFeatures(
            QtWidgets.QDockWidget.DockWidgetMovable
            | QtWidgets.QDockWidget.DockWidgetClosable
            | QtWidgets.QDockWidget.DockWidgetFloatable
        )
        self.realtime_control_dock.hide()
        self.realtime_control_widget.set_status_text(window.tr("Realtime idle."))

        self.realtime_control_dock.visibilityChanged.connect(
            self._on_dock_visibility_changed
        )
        self._check_google_auth_status()

    def _mark_disposed(self) -> None:
        self._disposed = True
        timer = getattr(self, "_stop_watchdog_timer", None)
        if timer is not None:
            with contextlib.suppress(Exception):
                timer.stop()

    def _safe_emit(self, signal: Any, *args: Any) -> bool:
        """Emit a Qt signal from any thread without raising if QObject was destroyed."""
        if getattr(self, "_disposed", False):
            return False
        try:
            signal.emit(*args)
            return True
        except RuntimeError:
            return False

    def set_active_display_camera(self, camera_id: str) -> None:
        """Select which camera renders onto the active canvas during multi-camera sessions."""
        self._active_display_camera_id = str(camera_id or "").strip()

    def _on_dock_visibility_changed(self, visible: bool) -> None:
        """Handle dock visibility changes to restore layout when closed."""
        if not visible and not self.realtime_running:
            self.window.set_unrelated_docks_visible(True)

    # ------------------------------------------------------------------ UI helpers
    def show_control_dialog(self) -> None:
        """Show the realtime control dock and hide other docks for focus."""
        self.window.addDockWidget(
            QtCore.Qt.RightDockWidgetArea, self.realtime_control_dock
        )

        if not self.realtime_control_dock.isVisible():
            self.window.set_unrelated_docks_visible(
                False, exclude=[self.realtime_control_dock]
            )
            self.realtime_control_dock.show()

        self.realtime_control_dock.raise_()

    def _on_live_eye_control_toggled(self, enabled: bool) -> None:
        viewer = self._active_realtime_threejs_viewer()
        if viewer is not None and hasattr(viewer, "set_eye_control"):
            with contextlib.suppress(Exception):
                viewer.set_eye_control(bool(enabled))

    def _on_live_hand_control_toggled(self, enabled: bool) -> None:
        viewer = self._active_realtime_threejs_viewer()
        if viewer is not None and hasattr(viewer, "set_hand_control"):
            with contextlib.suppress(Exception):
                viewer.set_hand_control(bool(enabled))

    def _open_realtime_output_folder(self, hint_path: str = "") -> None:
        target: Optional[Path] = None
        for candidate in (
            hint_path,
            str(self.realtime_log_path.parent) if self.realtime_log_path else "",
            str(resolve_annolid_realtime_logs_root()),
        ):
            text = str(candidate or "").strip()
            if not text:
                continue
            path = Path(text).expanduser()
            if path.suffix and not path.is_dir():
                path = path.parent
            target = path
            break

        if target is None:
            return
        with contextlib.suppress(Exception):
            target.mkdir(parents=True, exist_ok=True)
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(target.resolve()))
            )

    # ------------------------------------------------------------------ Source probe
    def _start_source_probe(self, camera_source: str, rtsp_transport: str) -> None:
        if self._probe_in_flight:
            return
        self._probe_in_flight = True

        def _worker() -> None:
            ok, summary = self._probe_camera_source_sync(camera_source, rtsp_transport)
            self._safe_emit(self._source_probe_finished, ok, summary)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

    @staticmethod
    def _probe_camera_source_sync(
        camera_source: str, rtsp_transport: str = "auto", timeout_sec: float = 3.0
    ) -> Tuple[bool, str]:
        source = parse_camera_source(camera_source)
        source = _normalize_rtsp_source(source, rtsp_transport=rtsp_transport)
        safe_source = redact_stream_url_credentials(source)
        cap = None
        try:
            cap = cv2.VideoCapture()
            with contextlib.suppress(Exception):
                open_prop = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
                if isinstance(open_prop, int):
                    cap.set(open_prop, float(timeout_sec) * 1000.0)
                read_prop = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
                if isinstance(read_prop, int):
                    cap.set(read_prop, float(timeout_sec) * 1000.0)

            if not cap.open(source):
                return False, f"Unable to open source: {safe_source}"

            deadline = time.monotonic() + max(0.5, float(timeout_sec))
            frame = None
            for _ in range(5):
                if time.monotonic() > deadline:
                    break
                ret, candidate = cap.read()
                if ret and candidate is not None and candidate.size > 0:
                    frame = candidate
                    break
                time.sleep(0.05)

            if frame is None:
                return (
                    False,
                    f"Opened {safe_source}, but no frame received before timeout.",
                )

            h, w = int(frame.shape[0]), int(frame.shape[1])
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            fps_text = f" @ {fps:.1f} fps" if fps > 0 else ""
            return True, f"Source OK: {w}×{h}{fps_text}"
        except Exception as exc:
            return False, f"Source probe failed: {exc}"
        finally:
            if cap is not None:
                with contextlib.suppress(Exception):
                    cap.release()

    @QtCore.Slot(bool, str)
    def _on_source_probe_finished(self, ok: bool, summary: str) -> None:
        self._probe_in_flight = False
        if getattr(self, "_disposed", False):
            return
        set_probe = getattr(self.realtime_control_widget, "set_probe_result", None)
        if callable(set_probe):
            set_probe(ok, summary)
        self.window.statusBar().showMessage(summary)

    # ------------------------------------------------------------------ Start/Stop
    def _retire_worker(self, worker: Any) -> None:
        """Keep a still-running QThread alive until its finished signal fires."""
        if worker is None:
            return
        is_running = getattr(worker, "isRunning", None)
        if callable(is_running):
            try:
                if not is_running():
                    return
            except Exception:
                return
        else:
            return

        if not hasattr(self, "_retiring_workers") or self._retiring_workers is None:
            self._retiring_workers = []
        if worker in self._retiring_workers:
            return

        for sig_name, slot in (
            ("frame_received", self._on_realtime_frame),
            ("status_received", self._on_realtime_status),
            ("error", self._on_realtime_error),
            ("stopped", self._on_realtime_stopped),
        ):
            sig = getattr(worker, sig_name, None)
            if sig is not None:
                with contextlib.suppress(Exception):
                    sig.disconnect(slot)

        self._retiring_workers.append(worker)

        def _cleanup_retired(w=worker) -> None:
            with contextlib.suppress(ValueError):
                self._retiring_workers.remove(w)
            delete_later = getattr(w, "deleteLater", None)
            if callable(delete_later):
                with contextlib.suppress(Exception):
                    delete_later()

        finished_sig = getattr(worker, "finished", None)
        if finished_sig is not None:
            with contextlib.suppress(Exception):
                finished_sig.connect(_cleanup_retired)

    def _open_realtime_ndjson_log(self, extras: Dict[str, Any]) -> str:
        """Open the session NDJSON log if enabled and return status suffix."""
        if not self.realtime_log_enabled:
            return ""
        try:
            log_path = self._prepare_realtime_log_path(
                str((extras or {}).get("log_path", "") or "")
            )
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self.realtime_log_fp = open(log_path, "a", encoding="utf-8")
            self.realtime_log_path = log_path
            logger.info("Realtime detections will be logged to %s", log_path)
            return f" (logging to {log_path})"
        except Exception as exc:
            logger.error("Failed to open realtime NDJSON log: %s", exc, exc_info=True)
            self.realtime_log_fp = None
            self.realtime_log_path = None
            self.realtime_log_enabled = False
            return self.window.tr(" (logging disabled)")

    def _close_session_logs(self) -> None:
        bot_fp = getattr(self, "_bot_event_log_fp", None)
        if bot_fp:
            with contextlib.suppress(Exception):
                bot_fp.flush()
                bot_fp.close()
            self._bot_event_log_fp = None
            self._bot_event_log_path = None
        rt_fp = getattr(self, "realtime_log_fp", None)
        if rt_fp:
            with contextlib.suppress(Exception):
                rt_fp.flush()
                rt_fp.close()
            self.realtime_log_fp = None
            self.realtime_log_path = None
        self._realtime_log_last_flush_ts = 0.0

    def _reap_finished_workers(self) -> None:
        if hasattr(self, "_retiring_workers") and self._retiring_workers:
            self._retiring_workers = [
                w
                for w in self._retiring_workers
                if not (callable(getattr(w, "isFinished", None)) and w.isFinished())
            ]
        if (
            self.realtime_perception_worker is not None
            and self.realtime_perception_worker.isFinished()
        ):
            self.realtime_perception_worker = None
        if (
            self.realtime_subscriber_worker is not None
            and self.realtime_subscriber_worker.isFinished()
        ):
            self.realtime_subscriber_worker = None
        for camera_id in list(self._multi_camera_workers.keys()):
            session = self._multi_camera_workers.get(camera_id) or {}
            perc = session.get("perception")
            sub = session.get("subscriber")
            if perc is not None and perc.isFinished():
                session["perception"] = None
            if sub is not None and sub.isFinished():
                session["subscriber"] = None
            if session.get("perception") is None and session.get("subscriber") is None:
                self._multi_camera_workers.pop(camera_id, None)

    def _handle_realtime_start_request(
        self,
        realtime_config: "RealtimeConfig",
        extras: Dict[str, Any],
    ) -> bool:
        self._last_start_error = ""
        self._handling_error = False
        self._stopping = False
        self._reap_finished_workers()

        if not bool(extras.get("suppress_control_dock", False)):
            self.show_control_dialog()

        multi_camera_sessions = extras.get("multi_camera_sessions")
        if multi_camera_sessions:
            try:
                self.start_multi_camera_realtime_inference(list(multi_camera_sessions))
                return True
            except Exception as exc:
                self._last_start_error = str(exc)
                logger.error(
                    "Failed to start realtime multi-camera inference: %s",
                    exc,
                    exc_info=True,
                )
                QtWidgets.QMessageBox.critical(
                    self.window,
                    self.window.tr("Realtime Inference"),
                    self.window.tr("Unable to start multi-camera realtime: %s")
                    % str(exc),
                )
                self.realtime_control_widget.set_running(False)
                self._set_widget_state(
                    "error",
                    self.window.tr("Failed to start multi-camera realtime."),
                )
                return False

        if self.realtime_perception_worker is not None or self._multi_camera_workers:
            self._last_start_error = "A realtime session is already running."
            QtWidgets.QMessageBox.information(
                self.window,
                self.window.tr("Realtime Inference"),
                self.window.tr("A realtime session is already running."),
            )
            self.realtime_control_widget.set_running(True)
            self.realtime_control_widget.set_status_text(
                self.window.tr("Realtime session already running.")
            )
            return False

        publisher = realtime_config.publisher_address
        if publisher:
            try:
                host, port = self._resolve_tcp_endpoint(publisher)
                if self._is_tcp_port_in_use(host, port):
                    if not self._wait_for_tcp_port_release(host, port, timeout_sec=6.0):
                        raise RuntimeError(
                            self.window.tr(
                                "Publisher port %1 is already in use."
                            ).replace("%1", str(port))
                        )
            except RuntimeError as exc:
                self._last_start_error = str(exc)
                message = self.window.tr(
                    "Publisher address %1 is already in use."
                ).replace("%1", publisher)
                QtWidgets.QMessageBox.warning(
                    self.window,
                    self.window.tr("Realtime Inference"),
                    message,
                )
                self.realtime_control_widget.set_running(False)
                self._set_widget_state("error", message)
                return False
            except (OSError, ValueError, TypeError):
                logger.debug(
                    "Skipping TCP port availability preflight for %s",
                    publisher,
                    exc_info=True,
                )

        try:
            self.start_realtime_inference(realtime_config, extras)
            return True
        except Exception as exc:
            self._last_start_error = str(exc)
            logger.error("Failed to start realtime inference: %s", exc, exc_info=True)
            self.realtime_running = False
            QtWidgets.QMessageBox.critical(
                self.window,
                self.window.tr("Realtime Inference"),
                self.window.tr("Unable to start realtime inference: %s") % str(exc),
            )
            self.realtime_control_widget.set_running(False)
            self._set_widget_state(
                "error",
                self.window.tr("Failed to start realtime inference."),
            )
            return False

    def _configure_session_options(
        self, realtime_config: "RealtimeConfig", extras: Dict[str, Any]
    ) -> None:
        viewer_only = bool(getattr(realtime_config, "viewer_only", False))
        self.realtime_log_fp = None
        self.realtime_log_path = None
        self._realtime_log_last_flush_ts = 0.0
        self.realtime_log_enabled = (
            False if viewer_only else bool(extras.get("log_enabled", False))
        )

        classify_blinks = (
            False if viewer_only else bool(extras.get("classify_eye_blinks", False))
        )
        ear_threshold = max(
            0.05, min(0.6, float(extras.get("blink_ear_threshold", 0.21)))
        )
        min_frames = max(1, min(30, int(extras.get("blink_min_consecutive_frames", 2))))
        self._blink_classifier.configure(
            enabled=classify_blinks,
            ear_threshold=ear_threshold,
            min_consecutive_frames=min_frames,
        )
        self._blink_classifiers = {}
        self._classify_eye_blinks = self._blink_classifier.enabled
        self._blink_ear_threshold = self._blink_classifier.ear_threshold
        self._blink_min_consecutive_frames = (
            self._blink_classifier.min_consecutive_frames
        )
        self._blink_state = self._blink_classifier.state

        self._bot_throttle.configure(
            enabled=False
            if viewer_only
            else bool(extras.get("bot_report_enabled", False)),
            interval_sec=extras.get("bot_report_interval_sec", 5.0),
            watch_labels=extras.get("bot_watch_labels", []),
            email_report=False
            if viewer_only
            else bool(extras.get("bot_email_report", False)),
            email_to=str(extras.get("bot_email_to", "") or "").strip(),
            email_min_interval_sec=extras.get("bot_email_min_interval_sec", 60.0),
        )
        self._sync_bot_legacy_attrs()

        self._gdrive_auto_upload_enabled = (
            False
            if viewer_only
            else bool(extras.get("gdrive_auto_upload_enabled", False))
        )
        self._gdrive_auto_upload_delay_sec = max(
            0.0, float(extras.get("gdrive_auto_upload_delay_sec", 5.0) or 5.0)
        )
        self._gdrive_auto_upload_remote_folder = str(
            extras.get("gdrive_auto_upload_remote_folder", "annolid/realtime_detect")
            or "annolid/realtime_detect"
        ).strip()
        self._gdrive_auto_upload_skip_if_exists = bool(
            extras.get("gdrive_auto_upload_skip_if_exists", True)
        )

        if self._bot_throttle.enabled:
            if self._bot_throttle.email_report and not self._bot_throttle.email_to:
                logger.warning(
                    "Realtime bot email reporting is enabled but no recipient is set."
                )
            labels_text = (
                ", ".join(sorted(self._bot_throttle.watch_labels))
                if self._bot_throttle.watch_labels
                else "(any detection)"
            )
            logger.info(
                "Realtime bot reporting enabled: interval=%ss labels=%s email=%s recipient=%s email_min_interval=%ss",
                int(self._bot_throttle.interval_sec),
                labels_text,
                "on" if self._bot_throttle.email_report else "off",
                self._bot_throttle.email_to or "(none)",
                int(self._bot_throttle.email_min_interval_sec),
            )
            self._open_bot_event_log()

    def _sync_bot_legacy_attrs(self) -> None:
        t = self._bot_throttle
        self._bot_report_enabled = t.enabled
        self._bot_report_interval_sec = t.interval_sec
        self._bot_watch_labels = t.watch_labels
        self._bot_email_report = t.email_report
        self._bot_email_to = t.email_to
        self._bot_email_min_interval_sec = t.email_min_interval_sec
        self._bot_last_report_ts = t.last_report_ts
        self._bot_last_email_request_ts = t.last_email_request_ts
        self._bot_last_attempt_ts = t.last_attempt_ts
        self._bot_last_busy_log_ts = t.last_busy_log_ts
        self._bot_report_signature = t.report_signature
        self._bot_report_signature_ts = t.report_signature_ts

    def _resolve_model_for_config(self, realtime_config: "RealtimeConfig") -> None:
        if bool(getattr(realtime_config, "viewer_only", False)):
            return
        model_ref = str(realtime_config.model_base_name or "").strip()
        if "mediapipe" in model_ref.lower():
            return
        resolved_model = self._resolve_model_path(model_ref)
        if resolved_model is not None and self._validate_model_file(resolved_model):
            realtime_config.model_base_name = str(resolved_model)
        else:
            logger.info(
                "Realtime model %s not found locally or failed validation; "
                "allowing Ultralytics to resolve it.",
                realtime_config.model_base_name,
            )

    def start_realtime_inference(
        self, realtime_config: "RealtimeConfig", extras: Dict[str, Any]
    ) -> None:
        self._resolve_model_for_config(realtime_config)

        reset_tel = getattr(self.realtime_control_widget, "reset_telemetry", None)
        if callable(reset_tel):
            reset_tel()
        self.realtime_control_widget.set_running(True)
        self._realtime_connect_address = extras.get(
            "subscriber_address", "tcp://127.0.0.1:5555"
        )
        self._last_realtime_model_name = str(realtime_config.model_base_name or "")
        self._last_realtime_camera_source = str(realtime_config.camera_index or "")
        self._last_realtime_viewer_type = str(extras.get("viewer_type", ""))
        self._last_realtime_rtsp_transport = str(
            extras.get("rtsp_transport", "auto") or "auto"
        )

        self.realtime_running = True
        self._stopping = False
        self._handling_error = False
        self._realtime_shapes = []
        self._configure_session_options(realtime_config, extras)

        if getattr(realtime_config, "viewer_only", False):
            status_message = self.window.tr("Realtime viewer starting…")
        else:
            status_message = (
                self.window.tr("Realtime inference starting with %s")
                % realtime_config.model_base_name
            )

        status_message += self._open_realtime_ndjson_log(extras)

        self.window.statusBar().showMessage(status_message)
        self._set_widget_state("starting", status_message)

        self.realtime_perception_worker = PerceptionProcessWorker(
            config=realtime_config,
            parent=self.window,
        )
        self.realtime_perception_worker.error.connect(self._on_realtime_error)
        self.realtime_perception_worker.stopped.connect(self._on_realtime_stopped)
        self.realtime_perception_worker.start()

        self.realtime_subscriber_worker = RealtimeSubscriberWorker(
            self._realtime_connect_address
        )
        self.realtime_subscriber_worker.frame_received.connect(self._on_realtime_frame)
        self.realtime_subscriber_worker.status_received.connect(
            self._on_realtime_status
        )
        self.realtime_subscriber_worker.error.connect(self._on_realtime_error)
        self.realtime_subscriber_worker.start()

        self._activate_realtime_viewer(str(extras.get("viewer_type", "pyqt")), extras)

    def start_multi_camera_realtime_inference(
        self, sessions: List[Tuple["RealtimeConfig", Dict[str, Any]]]
    ) -> None:
        """Start one perception/subscriber worker pair per configured camera."""
        if not sessions:
            raise ValueError("No realtime camera sessions were provided.")
        self._reap_finished_workers()
        if self.realtime_perception_worker is not None or self._multi_camera_workers:
            raise RuntimeError("A realtime session is already running.")

        checked_ports: set[Tuple[str, int]] = set()
        for realtime_config, _extras in sessions:
            publisher = str(realtime_config.publisher_address or "")
            if not publisher:
                continue
            host, port = self._resolve_tcp_endpoint(publisher)
            endpoint = (host, port)
            if endpoint in checked_ports:
                raise RuntimeError(f"Duplicate realtime publisher port: {port}")
            checked_ports.add(endpoint)
            if self._is_tcp_port_in_use(
                host, port
            ) and not self._wait_for_tcp_port_release(host, port, timeout_sec=6.0):
                raise RuntimeError(f"Publisher port {port} is already in use.")

        first_cfg, first_extras = sessions[0]
        if not bool((first_extras or {}).get("suppress_control_dock", False)):
            self.show_control_dialog()

        reset_tel = getattr(self.realtime_control_widget, "reset_telemetry", None)
        if callable(reset_tel):
            reset_tel()
        self.realtime_control_widget.set_running(True)
        self.realtime_running = True
        self._stopping = False
        self._handling_error = False
        self._multi_camera_workers = {}
        self._realtime_shapes = []
        self._realtime_connect_address = None
        self._configure_session_options(first_cfg, first_extras or {})
        log_suffix = self._open_realtime_ndjson_log(first_extras or {})

        started_sessions: List[Dict[str, Any]] = []
        try:
            for idx, (realtime_config, extras) in enumerate(sessions):
                camera_id = str(
                    extras.get("camera_id")
                    or getattr(realtime_config, "camera_id", "")
                    or f"camera{idx}"
                )
                realtime_config.camera_id = camera_id
                self._resolve_model_for_config(realtime_config)

                subscriber_address = str(
                    extras.get("subscriber_address") or "tcp://127.0.0.1:5555"
                )
                perception_worker = PerceptionProcessWorker(
                    config=realtime_config,
                    parent=self.window,
                )
                subscriber_worker = RealtimeSubscriberWorker(subscriber_address)
                perception_worker.error.connect(self._on_realtime_error)
                perception_worker.stopped.connect(
                    lambda camera_id=camera_id,
                    pw=perception_worker: self._on_multi_camera_worker_stopped(
                        camera_id, pw
                    )
                )
                subscriber_worker.frame_received.connect(self._on_realtime_frame)
                subscriber_worker.status_received.connect(self._on_realtime_status)
                subscriber_worker.error.connect(self._on_realtime_error)
                entry = {
                    "perception": perception_worker,
                    "subscriber": subscriber_worker,
                    "config": realtime_config,
                    "extras": dict(extras or {}),
                }
                self._multi_camera_workers[camera_id] = entry
                started_sessions.append(entry)

            for session in started_sessions:
                session["perception"].start()
                session["subscriber"].start()
        except Exception:
            for session in started_sessions:
                sub = session.get("subscriber")
                if sub is not None:
                    with contextlib.suppress(Exception):
                        sub.stop()
                        if not sub.wait(500):
                            self._retire_worker(sub)
                perc = session.get("perception")
                if perc is not None:
                    with contextlib.suppress(Exception):
                        perc.request_stop()
                        if not perc.wait(1000):
                            self._retire_worker(perc)
            self._multi_camera_workers.clear()
            self.realtime_running = False
            self._close_session_logs()
            raise

        self._activate_realtime_viewer(
            str((first_extras or {}).get("viewer_type", "pyqt")),
            first_extras or {},
        )
        camera_ids = list(self._multi_camera_workers.keys())
        self._active_display_camera_id = camera_ids[0] if camera_ids else ""
        set_cams = getattr(self.realtime_control_widget, "set_cameras", None)
        if callable(set_cams):
            set_cams(camera_ids)
        self._last_realtime_model_name = ", ".join(
            str(cfg.model_base_name or "") for cfg, _extras in sessions
        )
        self._last_realtime_camera_source = ", ".join(
            f"{getattr(cfg, 'camera_id', 'camera')}: {redact_stream_url_credentials(cfg.camera_index)}"
            for cfg, _extras in sessions
        )
        message = (
            self.window.tr("Realtime multi-camera inference started: %d cameras")
            % len(sessions)
        ) + log_suffix
        self.window.statusBar().showMessage(message)
        self._set_widget_state("starting", message)

    def _wait_worker_responsive(self, worker: Any, timeout_ms: int = 2000) -> bool:
        """Wait for a QThread to finish while pumping Qt events in short slices."""
        deadline = time.monotonic() + max(0.05, float(timeout_ms) / 1000.0)
        app = QtWidgets.QApplication.instance()
        while time.monotonic() < deadline:
            if worker.wait(50):
                return True
            if app is not None:
                app.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents, 25)
        return bool(worker.isFinished())

    def _start_stop_watchdog(self, timeout_sec: float = 8.0) -> None:
        self._stop_watchdog_deadline = time.monotonic() + max(1.0, float(timeout_sec))
        timer = getattr(self, "_stop_watchdog_timer", None)
        if timer is None:
            timer = QtCore.QTimer(self)
            timer.setInterval(200)
            timer.timeout.connect(self._poll_stop_watchdog)
            self._stop_watchdog_timer = timer
        timer.start()

    def _poll_stop_watchdog(self) -> None:
        timer = getattr(self, "_stop_watchdog_timer", None)
        worker = self.realtime_perception_worker
        if worker is None or worker.isFinished():
            if timer is not None:
                timer.stop()
            self.realtime_perception_worker = None
            self._finalize_realtime_shutdown()
            return
        if time.monotonic() >= float(getattr(self, "_stop_watchdog_deadline", 0.0)):
            if timer is not None:
                timer.stop()
            logger.warning(
                "Realtime worker did not finish before watchdog timeout; unlocking UI controls."
            )
            self._retire_worker(worker)
            self.realtime_perception_worker = None
            self._close_session_logs()
            self._stopping = False
            self.realtime_running = False
            canvas = getattr(self.window, "canvas", None)
            if canvas is not None and hasattr(canvas, "setRealtimeShapes"):
                canvas.setRealtimeShapes([])
            self._realtime_shapes = []
            self.realtime_control_widget.set_running(False)
            self._set_widget_state(
                "error",
                self.window.tr(
                    "Camera/stream teardown timed out; worker is releasing in background."
                ),
            )

    def stop_realtime_inference(self, wait_timeout_ms: int = 2000) -> None:
        if self._multi_camera_workers:
            self._stop_multi_camera_realtime_inference()
            return
        if self.realtime_perception_worker is None and not self.realtime_running:
            self.realtime_control_widget.set_running(False)
            self.realtime_control_widget.set_status_text(
                self.window.tr("Realtime inference stopped.")
            )
            return

        self._stopping = True
        self.realtime_control_widget.set_stopping()
        self.realtime_control_widget.set_status_text(
            self.window.tr("Stopping realtime inference…")
        )
        self.window.statusBar().showMessage(
            self.window.tr("Stopping realtime inference…")
        )
        self._shutdown_realtime_subscriber()

        worker = self.realtime_perception_worker
        if worker is not None:
            worker.request_stop()
            if not self._wait_worker_responsive(worker, timeout_ms=wait_timeout_ms):
                logger.warning(
                    "Realtime perception worker still stopping; starting background watchdog."
                )
                message = self.window.tr(
                    "Stopping realtime… waiting for camera/stream to release."
                )
                self.window.statusBar().showMessage(message)
                self.realtime_control_widget.set_status_text(message)
                self._start_stop_watchdog()
                return
            self.realtime_perception_worker = None

        self._finalize_realtime_shutdown()

    def _stop_multi_camera_realtime_inference(self) -> None:
        self._stopping = True
        self.realtime_control_widget.set_stopping()
        self.realtime_control_widget.set_status_text(
            self.window.tr("Stopping realtime multi-camera inference…")
        )
        # Signal all workers to stop first so they shut down in parallel.
        for session in list(self._multi_camera_workers.values()):
            subscriber = session.get("subscriber")
            if subscriber is not None:
                with contextlib.suppress(Exception):
                    subscriber.stop()
            worker = session.get("perception")
            if worker is not None:
                with contextlib.suppress(Exception):
                    worker.request_stop()

        deadline = time.monotonic() + 2.0
        for camera_id, session in list(self._multi_camera_workers.items()):
            subscriber = session.get("subscriber")
            if subscriber is not None:
                remaining_ms = max(50, int((deadline - time.monotonic()) * 1000))
                with contextlib.suppress(Exception):
                    if not self._wait_worker_responsive(
                        subscriber, timeout_ms=min(500, remaining_ms)
                    ):
                        self._retire_worker(subscriber)
            worker = session.get("perception")
            if worker is not None:
                remaining_ms = max(50, int((deadline - time.monotonic()) * 1000))
                if not self._wait_worker_responsive(worker, timeout_ms=remaining_ms):
                    logger.warning(
                        "Realtime perception worker for %s did not stop gracefully; retiring in background.",
                        camera_id,
                    )
                    self._retire_worker(worker)
        self._multi_camera_workers.clear()
        self._finalize_realtime_shutdown()

    # ------------------------------------------------------------------ Helpers
    def _set_widget_state(self, state: str, message: Optional[str] = None) -> None:
        setter = getattr(self.realtime_control_widget, "set_runtime_state", None)
        if callable(setter):
            setter(state, message)
        elif message is not None:
            self.realtime_control_widget.set_status_text(message)

    def _prepare_realtime_log_path(self, requested_path: str) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if requested_path:
            path = Path(requested_path).expanduser()
            if path.is_dir() or not path.suffix:
                path = path / f"realtime_{timestamp}.ndjson"
        else:
            path = resolve_annolid_realtime_logs_root() / f"realtime_{timestamp}.ndjson"
        return path.resolve()

    def _resolve_tcp_endpoint(self, address: str) -> Tuple[str, int]:
        if not address.startswith("tcp://"):
            raise ValueError(f"Unsupported address format: {address}")
        host_port = address[len("tcp://") :].strip()
        if host_port.startswith("*:"):
            host = "127.0.0.1"
            port_part = host_port[2:]
        elif host_port.count(":") >= 1:
            host, port_part = host_port.rsplit(":", 1)
            if host in ("*", "0.0.0.0"):
                host = "127.0.0.1"
        else:
            raise ValueError(f"Invalid tcp address: {address}")
        port = int(port_part)
        return host, port

    @staticmethod
    def _is_tcp_port_in_use(host: str, port: int) -> bool:
        with contextlib.closing(
            socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        ) as sock:
            sock.settimeout(0.2)
            return sock.connect_ex((host, port)) == 0

    def _wait_for_tcp_port_release(
        self, host: str, port: int, timeout_sec: float = 6.0
    ) -> bool:
        deadline = time.monotonic() + max(0.5, float(timeout_sec))
        shown_waiting = False
        app = QtWidgets.QApplication.instance()
        while time.monotonic() < deadline:
            if not self._is_tcp_port_in_use(host, port):
                return True
            if not shown_waiting:
                msg = self.window.tr(
                    "Waiting for realtime publisher port to be released…"
                )
                self.window.statusBar().showMessage(msg)
                self.realtime_control_widget.set_status_text(msg)
                shown_waiting = True
            if app is not None:
                app.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents, 50)
            time.sleep(0.1)
        return not self._is_tcp_port_in_use(host, port)

    def _activate_realtime_viewer(
        self, viewer_type: str, extras: Dict[str, Any]
    ) -> None:
        viewer = str(viewer_type or "pyqt").strip().lower()
        if viewer != "threejs":
            self.window._set_active_view("canvas")
            return

        threejs_manager = getattr(self.window, "threejs_manager", None)
        if threejs_manager is None:
            ensure_threejs = getattr(self.window, "ensure_threejs_manager", None)
            if callable(ensure_threejs):
                try:
                    threejs_manager = ensure_threejs()
                except Exception as exc:
                    logger.warning(
                        "Failed to initialize Three.js realtime viewer: %s", exc
                    )
                    threejs_manager = None

        if threejs_manager is None:
            logger.warning(
                "Three.js realtime viewer unavailable; falling back to canvas."
            )
            self.window._set_active_view("canvas")
            return

        try:
            viewer_widget = threejs_manager.ensure_threejs_viewer()
            if viewer_widget:
                viewer_widget.init_viewer(
                    enable_eye_control=extras.get("enable_eye_control", False),
                    enable_hand_control=extras.get("enable_hand_control", False),
                )
            self.window._set_active_view("threejs")
        except Exception as exc:
            logger.warning("Failed to activate Three.js realtime viewer: %s", exc)
            self.window._set_active_view("canvas")

    def _resolve_model_path(self, model_name: str) -> Optional[Path]:
        """Find a local model file or bundle directory to avoid network downloads."""
        name = str(model_name or "").strip()
        if not name:
            return None
        from annolid.yolo import get_ultralytics_weights_cache_dir

        home = Path.home()
        candidate_paths = [
            Path(name).expanduser(),
            Path.cwd() / name,
            get_ultralytics_weights_cache_dir() / name,
            home / ".cache" / "ultralytics" / name,
            home / ".cache" / "torch" / "hub" / "checkpoints" / name,
        ]
        for path in candidate_paths:
            if path.exists():
                return path
        return None

    def _validate_model_file(self, path: Path) -> bool:
        """Validate model checkpoint files as well as .mlpackage/OpenVINO directories."""
        try:
            if not path.exists():
                return False
            if path.is_dir():
                if path.suffix.lower() == ".mlpackage":
                    return (path / "Manifest.json").is_file() or any(
                        path.rglob("*.mlmodel")
                    )
                if any(path.glob("*.xml")) and any(path.glob("*.bin")):
                    return True
                return any(
                    child.is_file() and child.stat().st_size >= 100_000
                    for child in path.rglob("*")
                )
            return path.stat().st_size >= 100_000
        except Exception:
            return False

    def _decode_mask(self, mask_data, width: int, height: int):
        if not mask_data:
            return None

        encoding = (mask_data.get("encoding") or "").lower()

        try:
            if encoding in {"coco_rle", "rle"}:
                from pycocotools import mask as maskUtils  # type: ignore

                counts = mask_data.get("counts")
                if counts is None:
                    return None
                rle = {
                    "size": mask_data.get("size") or [height, width],
                    "counts": counts.encode("utf-8")
                    if isinstance(counts, str)
                    else counts,
                }
                mask = maskUtils.decode(rle)
                if mask is None:
                    return None
                if mask.shape[1] != width or mask.shape[0] != height:
                    mask = cv2.resize(
                        mask.astype(np.uint8),
                        (width, height),
                        interpolation=cv2.INTER_NEAREST,
                    )
                return mask.astype(bool)

            if encoding == "polygon":
                points = np.array(mask_data.get("points") or [], dtype=np.float32)
                if points.size == 0:
                    return None
                pts = points.copy()
                pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
                pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
                mask = np.zeros((height, width), dtype=np.uint8)
                cv2.fillPoly(mask, [pts.astype(np.int32)], 1)
                return mask.astype(bool)

            if encoding == "bitmap":
                data = mask_data.get("data")
                if isinstance(data, list):
                    arr = np.array(data, dtype=np.uint8)
                    if arr.size == width * height:
                        return arr.reshape((height, width)).astype(bool)

        except Exception as exc:
            logger.debug("Failed to decode realtime mask: %s", exc, exc_info=True)

        return None

    # ------------------------------------------------------------------ Bot digest helpers
    @staticmethod
    def _normalize_bot_watch_labels(watch_labels: Any) -> set[str]:
        return RealtimeBotReportThrottle.normalize_watch_labels(watch_labels)

    @staticmethod
    def _detection_label(detection: Dict[str, Any]) -> str:
        return RealtimeBotReportThrottle.detection_label(detection)

    def _get_bot_throttle(self) -> RealtimeBotReportThrottle:
        throttle = getattr(self, "_bot_throttle", None)
        if throttle is None:
            throttle = RealtimeBotReportThrottle()
            throttle.enabled = bool(getattr(self, "_bot_report_enabled", False))
            throttle.interval_sec = float(
                getattr(self, "_bot_report_interval_sec", 5.0)
            )
            throttle.watch_labels = set(getattr(self, "_bot_watch_labels", set()))
            throttle.email_report = bool(getattr(self, "_bot_email_report", False))
            throttle.email_to = str(getattr(self, "_bot_email_to", "") or "")
            throttle.email_min_interval_sec = float(
                getattr(self, "_bot_email_min_interval_sec", 60.0)
            )
            self._bot_throttle = throttle
        return throttle

    def _filter_bot_report_detections(
        self, detections: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        return self._get_bot_throttle().filter_detections(detections)

    def _build_detection_signature(self, detections: List[Dict[str, Any]]) -> str:
        return self._get_bot_throttle().build_signature(detections)

    def _should_send_bot_report(
        self, now_ts: float, detections: List[Dict[str, Any]]
    ) -> bool:
        return self._get_bot_throttle().should_send(now_ts, detections)

    def _save_bot_report_frame(self, qimage, frame_index: object) -> Optional[str]:
        if qimage is None:
            return None
        temp_path = ""
        try:
            suffix = f"_frame{frame_index}" if frame_index is not None else ""
            fd, temp_path = tempfile.mkstemp(
                prefix=f"annolid_bot_realtime{suffix}_", suffix=".jpg"
            )
            try:
                if fd >= 0:
                    os.close(fd)
            except OSError:
                logger.debug(
                    "Failed closing temporary bot report frame fd",
                    exc_info=True,
                )
            if qimage.save(temp_path, "JPG", 85):
                return temp_path
            Path(temp_path).unlink(missing_ok=True)
        except Exception as exc:
            if temp_path:
                with contextlib.suppress(Exception):
                    Path(temp_path).unlink(missing_ok=True)
            logger.debug("Failed to save bot report frame: %s", exc, exc_info=True)
        return None

    def _send_detection_report_to_bot(
        self,
        metadata: Dict[str, Any],
        detections: List[Dict[str, Any]],
        qimage: Any,
        *,
        request_email: bool,
    ) -> bool:
        widget, err = _resolve_chat_widget(self.window)
        if widget is None:
            logger.debug("Unable to resolve Annolid Bot widget: %s", err)
            self._write_bot_event_log(
                "bot_unavailable",
                {
                    "error": err,
                    "matched_detections": len(detections),
                    "frame_index": metadata.get("frame_index"),
                },
            )
            return False

        throttle = self._get_bot_throttle()
        if bool(getattr(widget, "is_streaming_chat", False)):
            now_ts = time.time()
            if now_ts - throttle.last_busy_log_ts >= 10.0:
                logger.info(
                    "Annolid Bot is busy; deferring realtime report (matched=%d).",
                    len(detections),
                )
                throttle.last_busy_log_ts = now_ts
                self._bot_last_busy_log_ts = now_ts
            self._write_bot_event_log(
                "bot_busy",
                {
                    "matched_detections": len(detections),
                    "frame_index": metadata.get("frame_index"),
                },
            )
            return False

        prompt_input = getattr(widget, "prompt_text_edit", None)
        send_chat = getattr(widget, "chat_with_model", None)
        set_image_path = getattr(widget, "set_image_path", None)
        register_temp_image = getattr(widget, "register_managed_temp_image", None)
        set_chat_mode = getattr(widget, "set_next_chat_mode", None)
        if prompt_input is None or not callable(send_chat):
            self._write_bot_event_log(
                "bot_input_unavailable",
                {"frame_index": metadata.get("frame_index")},
            )
            return False

        frame_index = metadata.get("frame_index")
        image_path = (
            qimage
            if isinstance(qimage, str)
            else self._save_bot_report_frame(qimage, frame_index)
        )
        prompt, counts = throttle.build_prompt(
            metadata, detections, request_email=request_email
        )

        image_registered = False
        try:
            if image_path and callable(set_image_path):
                set_image_path(image_path)
                if callable(register_temp_image):
                    register_temp_image(image_path)
                    image_registered = True
                if callable(set_chat_mode):
                    set_chat_mode("default")
            prompt_input.setPlainText(prompt)
            prompt_input.setFocus()
            send_chat()
            self._write_bot_event_log(
                "report_sent_to_bot",
                {
                    "frame_index": frame_index,
                    "matched_detections": len(detections),
                    "labels": dict(counts),
                    "image_attached": bool(image_path),
                    "email_requested": bool(request_email),
                    "email_to": throttle.email_to,
                },
            )
            return True
        except Exception as exc:
            if image_path and not image_registered and not isinstance(qimage, str):
                with contextlib.suppress(Exception):
                    Path(image_path).unlink(missing_ok=True)
            logger.debug(
                "Failed to send realtime report to bot: %s", exc, exc_info=True
            )
            self._write_bot_event_log(
                "send_exception",
                {
                    "error": str(exc),
                    "frame_index": frame_index,
                    "matched_detections": len(detections),
                },
            )
            return False

    def _open_bot_event_log(self) -> None:
        if self._bot_event_log_fp is not None:
            return
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = (
                resolve_annolid_realtime_logs_root()
                / f"realtime_bot_events_{timestamp}.ndjson"
            ).resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            self._bot_event_log_fp = open(path, "a", encoding="utf-8")
            self._bot_event_log_path = path
            logger.info("Realtime bot event logging to %s", path)
        except Exception as exc:
            logger.warning("Failed to open realtime bot event log: %s", exc)
            self._bot_event_log_fp = None
            self._bot_event_log_path = None

    def _write_bot_event_log(self, event: str, payload: Dict[str, Any]) -> None:
        fp = getattr(self, "_bot_event_log_fp", None)
        if fp is None:
            return
        try:
            entry = {
                "timestamp": time.time(),
                "event": str(event or "").strip(),
                "payload": payload or {},
            }
            json.dump(entry, fp, default=_json_default)
            fp.write("\n")
            fp.flush()
        except (OSError, TypeError, ValueError):
            logger.debug(
                "Failed writing realtime bot event log entry",
                exc_info=True,
            )

    # ------------------------------------------------------------------ Shape conversion
    @staticmethod
    def _extract_2d_keypoints(keypoints: Any) -> Optional[np.ndarray]:
        """Normalize (N, 2), (N, 3) [x, y, vis/z], or flat [x0, y0, ...] keypoints to (N, 2)."""
        try:
            arr = np.asarray(keypoints, dtype=np.float32)
        except Exception:
            return None
        if arr.size == 0:
            return None
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, :2]
        if arr.ndim == 1 and arr.size % 2 == 0:
            return arr.reshape(-1, 2)
        return None

    def _convert_detections_to_shapes(
        self, detections: List[dict], width: int, height: int
    ) -> List[Shape]:
        shapes: List[Shape] = []
        if not detections:
            return shapes

        for detection in detections:
            label = str(detection.get("behavior", "") or "")
            base_color_rgb = self.window._get_rgb_by_label(label) or (0, 255, 0)
            base_color = QtGui.QColor(
                int(base_color_rgb[0]),
                int(base_color_rgb[1]),
                int(base_color_rgb[2]),
                255,
            )
            fill_color = QtGui.QColor(
                base_color.red(), base_color.green(), base_color.blue(), 60
            )

            bbox_pixels = detection.get("bbox_pixels") or []
            if len(bbox_pixels) != 4:
                bbox_pixels = None

            bbox_norm = detection.get("bbox_normalized") or []
            if len(bbox_norm) != 4:
                bbox_norm = None

            rect_shape = None
            if bbox_pixels or bbox_norm:
                if bbox_pixels:
                    x1 = max(0.0, min(float(width), float(bbox_pixels[0])))
                    y1 = max(0.0, min(float(height), float(bbox_pixels[1])))
                    x2 = max(0.0, min(float(width), float(bbox_pixels[2])))
                    y2 = max(0.0, min(float(height), float(bbox_pixels[3])))
                else:
                    x1 = max(0.0, min(1.0, float(bbox_norm[0]))) * width
                    y1 = max(0.0, min(1.0, float(bbox_norm[1]))) * height
                    x2 = max(0.0, min(1.0, float(bbox_norm[2]))) * width
                    y2 = max(0.0, min(1.0, float(bbox_norm[3]))) * height

                if x2 > x1 and y2 > y1:
                    rect_shape = Shape(
                        label=label,
                        shape_type="rectangle",
                        flags={"source": "realtime"},
                        description="realtime",
                    )
                    rect_shape.points = [
                        QtCore.QPointF(x1, y1),
                        QtCore.QPointF(x2, y2),
                    ]
                    rect_shape.point_labels = [1, 1]
                    rect_shape.fill = True
                    rect_shape.line_color = QtGui.QColor(base_color)
                    rect_shape.fill_color = QtGui.QColor(fill_color)
                    rect_shape.select_line_color = QtGui.QColor(255, 255, 255, 255)
                    rect_shape.select_fill_color = QtGui.QColor(
                        base_color.red(), base_color.green(), base_color.blue(), 160
                    )
                    rect_shape.other_data["confidence"] = float(
                        detection.get("confidence", 0.0)
                    )
                    rect_shape.other_data["source"] = "realtime"
                    rect_shape.other_data["frame_timestamp"] = detection.get(
                        "timestamp"
                    )
                    shapes.append(rect_shape)

            mask_data = detection.get("mask")
            if mask_data:
                mask = self._decode_mask(mask_data, width, height)
                if mask is not None:
                    mask_shape = MaskShape(
                        label=label,
                        flags={"source": "realtime"},
                        description="realtime_mask",
                    )
                    mask_shape.mask_color = np.array(
                        [base_color.red(), base_color.green(), base_color.blue(), 64],
                        dtype=np.uint8,
                    )
                    mask_shape.boundary_color = np.array(
                        [base_color.red(), base_color.green(), base_color.blue(), 180],
                        dtype=np.uint8,
                    )
                    mask_shape.mask = mask
                    mask_shape.scale = 1.0
                    mask_shape.other_data = dict(
                        rect_shape.other_data if rect_shape else {}
                    )
                    mask_shape.other_data["confidence"] = float(
                        detection.get("confidence", 0.0)
                    )
                    shapes.append(mask_shape)

            keypoints_pixels = detection.get("keypoints_pixels")
            keypoints_norm = detection.get("keypoints")
            keypoints = (
                keypoints_pixels if keypoints_pixels is not None else keypoints_norm
            )
            keypoints_are_pixels = keypoints_pixels is not None
            if keypoints:
                kp_array = self._extract_2d_keypoints(keypoints)
                if kp_array is not None and kp_array.size > 0:
                    points_shape = Shape(
                        label=f"{label}_keypoints",
                        shape_type="points",
                        flags={"source": "realtime"},
                        description="realtime_keypoints",
                    )
                    points_shape.points = []
                    points_shape.point_labels = []
                    for point in kp_array:
                        if keypoints_are_pixels:
                            px = max(0.0, min(float(width), float(point[0])))
                            py = max(0.0, min(float(height), float(point[1])))
                        else:
                            px = max(0.0, min(1.0, float(point[0]))) * width
                            py = max(0.0, min(1.0, float(point[1]))) * height
                        points_shape.points.append(QtCore.QPointF(px, py))
                        points_shape.point_labels.append(1)
                    points_shape.line_color = QtGui.QColor(base_color)
                    points_shape.vertex_fill_color = QtGui.QColor(
                        base_color.red(), base_color.green(), base_color.blue(), 255
                    )
                    shapes.append(points_shape)

        return shapes

    # ------------------------------------------------------------------ Blink wrappers
    def _get_blink_classifier(
        self, camera_id: Optional[str] = None
    ) -> EyeBlinkClassifier:
        cam_key = str(camera_id or "").strip()
        multi_workers = getattr(self, "_multi_camera_workers", None) or {}
        if cam_key and len(multi_workers) > 1:
            classifiers = getattr(self, "_blink_classifiers", None)
            if classifiers is None:
                classifiers = {}
                self._blink_classifiers = classifiers
            cam_clf = classifiers.get(cam_key)
            if cam_clf is None:
                cam_clf = EyeBlinkClassifier(
                    enabled=bool(getattr(self, "_classify_eye_blinks", False)),
                    ear_threshold=float(getattr(self, "_blink_ear_threshold", 0.21)),
                    min_consecutive_frames=int(
                        getattr(self, "_blink_min_consecutive_frames", 2)
                    ),
                )
                classifiers[cam_key] = cam_clf
            return cam_clf

        classifier = getattr(self, "_blink_classifier", None)
        if classifier is None:
            classifier = EyeBlinkClassifier(
                enabled=bool(getattr(self, "_classify_eye_blinks", False)),
                ear_threshold=float(getattr(self, "_blink_ear_threshold", 0.21)),
                min_consecutive_frames=int(
                    getattr(self, "_blink_min_consecutive_frames", 2)
                ),
            )
            self._blink_classifier = classifier
        return classifier

    def _classify_eye_blink(
        self, detection: Dict[str, Any], camera_id: Optional[str] = None
    ) -> Dict[str, Any]:
        return self._get_blink_classifier(camera_id=camera_id).classify_detection(
            detection
        )

    def _apply_behavior_classification(
        self, detections: List[dict], camera_id: Optional[str] = None
    ) -> List[dict]:
        if not bool(getattr(self, "_classify_eye_blinks", False)):
            return list(detections or [])
        return self._get_blink_classifier(camera_id=camera_id).apply(detections)

    def _active_realtime_threejs_viewer(self):
        threejs_manager = getattr(self.window, "threejs_manager", None)
        if threejs_manager is None:
            return None
        viewer_widget = getattr(threejs_manager, "viewer_widget", None)
        if not callable(viewer_widget):
            return None
        viewer = viewer_widget()
        if viewer is None:
            return None
        is_visible = getattr(viewer, "isVisible", None)
        if callable(is_visible) and not bool(is_visible()):
            return None
        return viewer

    # ------------------------------------------------------------------ slots
    @QtCore.Slot(object, dict, list)
    def _on_realtime_frame(self, qimage, metadata, detections) -> None:
        if not self.realtime_running:
            return

        metadata = metadata if isinstance(metadata, dict) else {}
        camera_id = str(metadata.get("camera_id") or "camera0")
        effective_detections = self._apply_behavior_classification(
            detections, camera_id=camera_id
        )
        matched_bot_detections = self._filter_bot_report_detections(
            effective_detections
        )

        # In multi-camera sessions, render only the selected display camera to avoid canvas strobe
        # while still logging and bot-reporting detections from every camera.
        multi_workers = getattr(self, "_multi_camera_workers", None) or {}
        active_cam = str(getattr(self, "_active_display_camera_id", "") or "").strip()
        should_render = (
            len(multi_workers) <= 1 or not active_cam or camera_id == active_cam
        )

        shapes: List[Shape] = []
        threejs_viewer = self._active_realtime_threejs_viewer()

        if should_render:
            if qimage is not None and threejs_viewer is None:
                width = int(qimage.width())
                height = int(qimage.height())
                shapes = self._convert_detections_to_shapes(
                    effective_detections, width, height
                )
                if not qimage.isNull():
                    self.window.image = qimage.copy()
                    self.window._active_image_view = "canvas"
                pixmap = QtGui.QPixmap.fromImage(qimage)
                self.window.canvas.loadPixmap(pixmap, clear_shapes=False)
                paint_canvas = getattr(self.window, "paintCanvas", None)
                if callable(paint_canvas):
                    paint_canvas()
                if hasattr(self.window.canvas, "setRealtimeShapes"):
                    self.window.canvas.setRealtimeShapes(shapes)
                self.window.canvas.update()
                self._realtime_shapes = shapes
            elif threejs_viewer is not None:
                self._realtime_shapes = []
                threejs_viewer.update_realtime_data(qimage, effective_detections)
            else:
                self._realtime_shapes = []
                if hasattr(self.window.canvas, "setRealtimeShapes"):
                    self.window.canvas.setRealtimeShapes([])

        if self.realtime_log_fp:
            try:
                now_ts = time.time()
                record = {
                    "timestamp": now_ts,
                    "frame_metadata": metadata,
                    "detections": effective_detections,
                }
                json.dump(record, self.realtime_log_fp, default=_json_default)
                self.realtime_log_fp.write("\n")
                if (
                    now_ts - self._realtime_log_last_flush_ts
                    >= self._realtime_log_flush_interval_sec
                ):
                    self.realtime_log_fp.flush()
                    self._realtime_log_last_flush_ts = now_ts
            except Exception as exc:
                logger.error(
                    "Failed to write realtime NDJSON record: %s", exc, exc_info=True
                )
                with contextlib.suppress(Exception):
                    self.realtime_log_fp.close()
                self.realtime_log_fp = None
                self.realtime_log_path = None
                self.realtime_log_enabled = False

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Realtime detections for camera %s frame %s: %d",
                camera_id,
                metadata.get("frame_index"),
                len(effective_detections),
            )

        frame_index = metadata.get("frame_index")
        viewer_only = bool(metadata.get("viewer_only", False))
        detection_count = len(effective_detections)

        if should_render:
            if viewer_only:
                bar_msg = self.window.tr("Realtime viewer %s frame %s") % (
                    camera_id,
                    frame_index if frame_index is not None else "?",
                )
                dock_msg = self.window.tr("%s frame %s (view only)") % (
                    camera_id,
                    frame_index if frame_index is not None else "?",
                )
            else:
                bar_msg = self.window.tr("Realtime %s frame %s — detections: %d") % (
                    camera_id,
                    frame_index if frame_index is not None else "?",
                    detection_count,
                )
                dock_msg = self.window.tr("%s frame %s — detections: %d") % (
                    camera_id,
                    frame_index if frame_index is not None else "?",
                    detection_count,
                )

            self.window.statusBar().showMessage(bar_msg)
            self.realtime_control_widget.set_status_text(dock_msg)

            update_tel = getattr(self.realtime_control_widget, "update_telemetry", None)
            if callable(update_tel):
                inf_ms = metadata.get("inference_ms")
                src = str(metadata.get("source") or "").upper() or None
                update_tel(
                    latency_ms=f"{float(inf_ms):.1f}" if inf_ms is not None else None,
                    detections=detection_count,
                    source_state=src,
                )
            set_state = getattr(self.realtime_control_widget, "set_runtime_state", None)
            if callable(set_state):
                set_state("running")

        now_ts = time.time()
        throttle = self._get_bot_throttle()
        if throttle.should_send(now_ts, matched_bot_detections):
            throttle.mark_attempt(now_ts)
            self._bot_last_attempt_ts = now_ts
            request_email = throttle.should_request_email(now_ts)
            sent = self._send_detection_report_to_bot(
                metadata,
                matched_bot_detections,
                qimage,
                request_email=request_email,
            )
            if sent:
                throttle.mark_sent(
                    now_ts,
                    matched_bot_detections,
                    email_requested=request_email,
                )
                self._sync_bot_legacy_attrs()
                logger.info(
                    "Realtime report sent to Annolid Bot (frame=%s matched=%d).",
                    frame_index if frame_index is not None else "?",
                    len(matched_bot_detections),
                )

    @QtCore.Slot(dict)
    def _on_realtime_status(self, status) -> None:
        if not isinstance(status, dict):
            return

        event_name = str(status.get("event") or "status")
        if event_name == "detection_segment_saved":
            saved_path = str(status.get("path") or "").strip()
            if saved_path and self._gdrive_auto_upload_enabled:
                self._schedule_gdrive_upload(saved_path)

        message, telemetry = format_realtime_status_event(status)
        self.window.statusBar().showMessage(message)
        self.realtime_control_widget.set_status_text(message)

        update_tel = getattr(self.realtime_control_widget, "update_telemetry", None)
        if callable(update_tel):
            if event_name == "performance_report":
                update_tel(
                    fps=telemetry.get("fps"),
                    latency_ms=telemetry.get("latency_ms"),
                    source_state=telemetry.get("source_state") or None,
                )
            elif event_name == "detection_segment_saved":
                update_tel(increment_segments=True)
            elif telemetry.get("source_state"):
                update_tel(source_state=telemetry.get("source_state"))

        state = telemetry.get("state")
        if state:
            self._set_widget_state(str(state))

    # ------------------------------------------------------------------ Google Drive auth & async upload
    @QtCore.Slot()
    def _check_google_auth_status(self) -> None:
        if getattr(self, "_auth_check_in_flight", False):
            return
        self._auth_check_in_flight = True

        def _worker() -> None:
            try:
                cfg = load_config()
                credentials_file = str(
                    cfg.tools.google_auth.credentials_file or ""
                ).strip()
                token_file = str(cfg.tools.google_auth.token_file or "").strip()
                ready, reason = GoogleOAuthHelper.preflight(
                    credentials_file=credentials_file,
                    token_file=token_file,
                    allow_interactive_auth=True,
                )
                status = (
                    "Google auth: ready"
                    if ready
                    else f"Google auth: not ready ({reason})"
                )
            except Exception as exc:
                status = f"Google auth: check failed ({exc})"
            self._safe_emit(self._google_auth_status_ready, status)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

    @QtCore.Slot(str)
    def _on_google_auth_status_ready(self, status_text: str) -> None:
        self._auth_check_in_flight = False
        if getattr(self, "_disposed", False):
            return
        self.realtime_control_widget.set_google_auth_status(status_text)

    def _start_google_auth_login(self) -> None:
        if getattr(self, "_auth_login_in_flight", False):
            return
        self._auth_login_in_flight = True

        def _worker() -> None:
            try:
                cfg = load_config()
                credentials_file = str(
                    cfg.tools.google_auth.credentials_file or ""
                ).strip()
                token_file = str(cfg.tools.google_auth.token_file or "").strip()
                GoogleOAuthHelper.login_interactive(
                    credentials_file=credentials_file,
                    token_file=token_file,
                    scopes=[GoogleOAuthHelper.DRIVE_SCOPE],
                    merge_existing_scopes=True,
                )
                logger.info("Google auth login completed for realtime upload.")
            except Exception as exc:
                logger.error("Google auth login failed: %s", exc, exc_info=True)
            finally:
                self._auth_login_in_flight = False
                # Signal marshals cleanly onto the GUI thread owning self.
                self._safe_emit(self._google_auth_refresh_requested)

        self.realtime_control_widget.set_google_auth_status(
            "Google auth: login in progress…"
        )
        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

    def _schedule_gdrive_upload(self, saved_path: str) -> None:
        key = str(saved_path).strip()
        if not key:
            return
        with self._gdrive_lock:
            if key in self._gdrive_pending_uploads:
                return
            self._gdrive_pending_uploads.add(key)

        delay_ms = int(max(0.0, self._gdrive_auto_upload_delay_sec) * 1000.0)
        remote_folder = self._gdrive_auto_upload_remote_folder
        skip_if_exists = self._gdrive_auto_upload_skip_if_exists

        def _launch_upload_thread() -> None:
            if getattr(self, "_disposed", False):
                with self._gdrive_lock:
                    self._gdrive_pending_uploads.discard(key)
                return
            thread = threading.Thread(
                target=self._upload_segment_to_gdrive_worker,
                args=(key, remote_folder, skip_if_exists),
                daemon=True,
            )
            thread.start()

        QtCore.QTimer.singleShot(delay_ms, self, _launch_upload_thread)

    def _upload_segment_to_gdrive_worker(
        self, saved_path: str, remote_folder: str, skip_if_exists: bool
    ) -> None:
        try:
            cfg = load_config()
            tool = GoogleDriveTool(
                credentials_file=str(
                    cfg.tools.google_auth.credentials_file or ""
                ).strip(),
                token_file=str(cfg.tools.google_auth.token_file or "").strip(),
                allow_interactive_auth=bool(
                    cfg.tools.google_auth.allow_interactive_auth
                ),
                allowed_local_roots=[Path(saved_path).expanduser().resolve().parent],
            )
            result = asyncio.run(
                tool.execute(
                    action="upload_file",
                    local_path=saved_path,
                    remote_folder_path=remote_folder,
                    skip_if_exists=skip_if_exists,
                )
            )
            logger.info("Realtime segment Drive upload result: %s", result)
            self._safe_emit(
                self._gdrive_upload_finished, saved_path, True, str(result)[:200]
            )
        except Exception as exc:
            logger.error("Realtime segment Drive upload failed: %s", exc, exc_info=True)
            self._safe_emit(self._gdrive_upload_finished, saved_path, False, str(exc))
        finally:
            with self._gdrive_lock:
                self._gdrive_pending_uploads.discard(str(saved_path).strip())

    def _upload_segment_to_gdrive(self, saved_path: str) -> None:
        """Backward-compatible helper that launches the upload asynchronously."""
        key = str(saved_path).strip()
        if not key:
            return
        thread = threading.Thread(
            target=self._upload_segment_to_gdrive_worker,
            args=(
                key,
                self._gdrive_auto_upload_remote_folder,
                self._gdrive_auto_upload_skip_if_exists,
            ),
            daemon=True,
        )
        thread.start()

    @QtCore.Slot(str, bool, str)
    def _on_gdrive_upload_finished(
        self, _saved_path: str, ok: bool, detail: str
    ) -> None:
        if getattr(self, "_disposed", False):
            return
        if ok:
            self.window.statusBar().showMessage(
                self.window.tr("Realtime upload result: %s") % detail
            )
        else:
            self.window.statusBar().showMessage(
                self.window.tr("Realtime upload failed: %s") % detail
            )

    # ------------------------------------------------------------------ Error & stop slots
    @QtCore.Slot(str)
    def _on_realtime_error(self, message: str) -> None:
        logger.error("Realtime error: %s", message)
        if self._handling_error or self._stopping:
            return
        self._handling_error = True
        self._set_widget_state("error", self.window.tr("Realtime error: %s") % message)
        try:
            QtWidgets.QMessageBox.critical(
                self.window,
                self.window.tr("Realtime Inference Error"),
                str(message),
            )
        finally:
            self.stop_realtime_inference()
            self._handling_error = False

    @QtCore.Slot()
    def _on_realtime_stopped(self) -> None:
        sender = self.sender()
        if (
            sender is not None
            and self.realtime_perception_worker is not None
            and sender is not self.realtime_perception_worker
        ):
            return
        if (
            sender is not None
            and self.realtime_perception_worker is None
            and self.realtime_running
        ):
            return
        self.realtime_perception_worker = None
        self._finalize_realtime_shutdown()

    def _on_multi_camera_worker_stopped(
        self, camera_id: str, worker: Any = None
    ) -> None:
        session = self._multi_camera_workers.get(str(camera_id))
        if session is not None:
            current_worker = session.get("perception")
            if (
                worker is not None
                and current_worker is not None
                and worker is not current_worker
            ):
                return
            session["perception"] = None
            subscriber = session.get("subscriber")
            if subscriber is not None:
                with contextlib.suppress(Exception):
                    subscriber.stop()
                    if not subscriber.wait(500):
                        self._retire_worker(subscriber)
                session["subscriber"] = None
        if self._multi_camera_workers and all(
            item.get("perception") is None
            for item in self._multi_camera_workers.values()
        ):
            self._multi_camera_workers.clear()
            self._finalize_realtime_shutdown()

    # ------------------------------------------------------------------ teardown
    def _shutdown_realtime_subscriber(self) -> None:
        if self.realtime_subscriber_worker is not None:
            sub = self.realtime_subscriber_worker
            self.realtime_subscriber_worker = None
            sub.stop()
            if not sub.wait(500):
                self._retire_worker(sub)

    def _finalize_realtime_shutdown(self) -> None:
        timer = getattr(self, "_stop_watchdog_timer", None)
        if timer is not None:
            with contextlib.suppress(Exception):
                timer.stop()
        self._shutdown_realtime_subscriber()
        for session in list(self._multi_camera_workers.values()):
            subscriber = session.get("subscriber")
            if subscriber is not None:
                with contextlib.suppress(Exception):
                    subscriber.stop()
                    if not subscriber.wait(500):
                        self._retire_worker(subscriber)
        self._multi_camera_workers.clear()
        self._active_display_camera_id = ""
        self.realtime_running = False
        self._stopping = False
        self.realtime_perception_worker = None
        self._blink_classifier.configure(enabled=False)
        self._blink_classifiers = {}
        self._classify_eye_blinks = False
        self._blink_state = self._blink_classifier.state
        self._bot_throttle.reset()
        self._sync_bot_legacy_attrs()

        self._close_session_logs()
        self.realtime_control_widget.set_running(False)
        if hasattr(self.window.canvas, "setRealtimeShapes"):
            self.window.canvas.setRealtimeShapes([])
        self._realtime_shapes = []
        message = self.window.tr("Realtime inference stopped.")
        self.window.statusBar().showMessage(message)
        self.realtime_control_widget.set_status_text(message)
        try:
            self.window.loadPredictShapes(
                getattr(self.window, "frame_number", 0),
                getattr(self.window, "filename", None),
            )
        except (RuntimeError, OSError, ValueError, TypeError, AttributeError):
            logger.debug(
                "Failed reloading predicted shapes after stopping realtime inference",
                exc_info=True,
            )
