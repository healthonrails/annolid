"""ZeroMQ subscriber worker thread for live realtime inference previews."""

from __future__ import annotations

import json
import threading
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from qtpy import QtCore, QtGui
from qtpy.QtCore import Signal

try:
    import zmq as _default_zmq
except ImportError:  # Optional dependency (annolid[realtime])
    _default_zmq = None  # type: ignore[assignment]

from annolid.utils.logger import logger


def _resolve_zmq() -> Any:
    """Resolve zmq via annolid.gui.workers.zmq to honor facade overrides."""
    import annolid.gui.workers as workers_mod

    return getattr(workers_mod, "zmq", _default_zmq)


class RealtimeSubscriberWorker(QtCore.QThread):
    """
    Subscribes to perception PUB socket topics and emits Qt signals with the
    decoded payloads for consumption by the GUI thread.
    """

    frame_received = Signal(object, dict, list)
    status_received = Signal(dict)
    error = Signal(str)

    def __init__(
        self,
        address: str,
        parent=None,
        *,
        rcvhwm: int = 16,
        context: Optional[Any] = None,
    ):
        super().__init__(parent)
        self.address = address
        self._rcvhwm = max(4, int(rcvhwm))
        self._stop_event = threading.Event()
        self._running = False
        self._shared_context = context
        self._owns_context = context is None
        self._context: Optional[Any] = None
        self._socket: Optional[Any] = None
        self._detections: Dict[Tuple[str, str, Optional[float]], List[dict]] = {}

    def _make_key(self, frame_index, capture_timestamp, camera_id=None):
        cam = str(camera_id or "")
        if frame_index is not None:
            try:
                return (cam, "idx", float(frame_index))
            except (TypeError, ValueError):
                pass
        if capture_timestamp is not None:
            try:
                return (cam, "ts", round(float(capture_timestamp), 3))
            except (TypeError, ValueError):
                pass
        return (cam, "na", None)

    def _prune_detections(self, max_entries: int = 256):
        if len(self._detections) <= max_entries:
            return
        keys = sorted(
            self._detections.keys(),
            key=lambda item: item[2]
            if isinstance(item[2], (int, float))
            else float("inf"),
        )
        for key in keys[: len(self._detections) - max_entries]:
            self._detections.pop(key, None)

    def _close(self):
        zmq = _resolve_zmq()
        if self._socket is not None:
            try:
                if zmq is not None:
                    self._socket.setsockopt(zmq.LINGER, 0)
                self._socket.close(0)
            except Exception as exc:
                logger.debug("Failed closing ZMQ subscriber socket cleanly: %s", exc)
            finally:
                self._socket = None
        if self._context is not None:
            if self._owns_context:
                try:
                    self._context.term()
                except Exception as exc:
                    logger.debug("Failed terminating ZMQ context cleanly: %s", exc)
            self._context = None

    def stop(self):
        self._running = False
        self._stop_event.set()

    def run(self):
        zmq = _resolve_zmq()
        if zmq is None:
            msg = (
                "Realtime subscriber requires optional dependency 'pyzmq'. "
                'Install with: pip install "annolid[realtime]"'
            )
            logger.error(msg)
            self.error.emit(msg)
            return

        self._stop_event.clear()
        self._running = True
        self._detections = {}

        try:
            self._context = (
                self._shared_context
                if self._shared_context is not None
                else zmq.Context()
            )
            self._socket = self._context.socket(zmq.SUB)
            self._socket.setsockopt(zmq.LINGER, 0)
            try:
                self._socket.setsockopt(zmq.RCVHWM, self._rcvhwm)
            except Exception as exc:
                logger.debug("Failed setting ZMQ RCVHWM=%s: %s", self._rcvhwm, exc)
            self._socket.connect(self.address)
            for topic in ("frames", "detections", "status"):
                self._socket.setsockopt_string(zmq.SUBSCRIBE, topic)

            poller = zmq.Poller()
            poller.register(self._socket, zmq.POLLIN)

            while self._running and not self._stop_event.is_set():
                try:
                    events = dict(poller.poll(timeout=100))
                except zmq.error.ZMQError as exc:
                    if self._running and not self._stop_event.is_set():
                        logger.error(
                            "Realtime subscriber poll error: %s", exc, exc_info=True
                        )
                        self.error.emit(str(exc))
                    break

                if self._socket not in events:
                    continue

                latest_frame_parts = None
                drained = 0
                while self._running and not self._stop_event.is_set() and drained < 32:
                    try:
                        parts = self._socket.recv_multipart(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    except zmq.error.ZMQError as exc:
                        if self._running and not self._stop_event.is_set():
                            logger.error(
                                "Realtime subscriber recv error: %s",
                                exc,
                                exc_info=True,
                            )
                            self.error.emit(str(exc))
                        latest_frame_parts = None
                        self._running = False
                        break

                    drained += 1
                    if not parts:
                        continue

                    topic = parts[0].decode(errors="ignore")
                    if topic == "detections":
                        self._handle_detection(parts)
                    elif topic == "frames":
                        # Keep only the newest queued frame in a burst to avoid UI lag.
                        latest_frame_parts = parts
                    elif topic == "status":
                        self._handle_status(parts)

                if latest_frame_parts is not None and self._running:
                    self._handle_frame(latest_frame_parts)
        except Exception as exc:
            if self._running and not self._stop_event.is_set():
                logger.error("Realtime subscriber error: %s", exc, exc_info=True)
                self.error.emit(str(exc))
        finally:
            self._running = False
            self._close()

    def _handle_detection(self, parts):
        if len(parts) < 2:
            return
        try:
            payload = json.loads(parts[1].decode("utf-8"))
        except Exception as exc:
            logger.debug("Failed to decode detection payload: %s", exc)
            return

        metadata = payload.get("metadata") or {}
        key = self._make_key(
            metadata.get("frame_index"),
            metadata.get("capture_timestamp"),
            metadata.get("camera_id"),
        )
        self._detections.setdefault(key, []).append(payload)
        self._prune_detections()

    def _handle_frame(self, parts):
        if len(parts) < 3:
            return
        try:
            metadata = json.loads(parts[1].decode("utf-8"))
        except Exception:
            metadata = {}

        frame_bytes = parts[2]
        qimage = None
        if frame_bytes:
            try:
                np_buffer = np.frombuffer(frame_bytes, dtype=np.uint8)
                frame = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
                if frame is not None and frame.size > 0:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    height, width, channels = frame_rgb.shape
                    qimage = QtGui.QImage(
                        frame_rgb.data,
                        width,
                        height,
                        channels * width,
                        QtGui.QImage.Format_RGB888,
                    ).copy()
            except Exception as exc:
                logger.debug("Failed to decode realtime frame bytes: %s", exc)
                qimage = None

        key = self._make_key(
            metadata.get("frame_index"),
            metadata.get("capture_timestamp"),
            metadata.get("camera_id"),
        )
        detections = self._detections.pop(key, [])
        self.frame_received.emit(qimage, metadata, detections)
        self._prune_detections()

    def _handle_status(self, parts):
        if len(parts) < 2:
            return
        try:
            status = json.loads(parts[1].decode("utf-8"))
        except Exception as exc:
            logger.debug("Failed to decode status payload: %s", exc)
            return
        self.status_received.emit(status)


__all__ = ["RealtimeSubscriberWorker"]
