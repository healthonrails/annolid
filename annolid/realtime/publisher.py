from __future__ import annotations

import asyncio
import contextlib
import json
import math
import sys
from typing import Any, Dict, Optional

import cv2
import numpy as np
import zmq
import zmq.asyncio

from annolid.realtime.protocol import DetectionResult
from annolid.utils.logger import logger


def _sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _sanitize_json_value(obj.tolist())
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


class DetectionPublisher:
    """ZMQ publisher for detection results, frames, and status telemetry."""

    def __init__(
        self,
        address: str,
        camera_id: str = "camera0",
        *,
        sndhwm: int = 32,
        context: Optional[zmq.asyncio.Context] = None,
    ):
        self.address = address
        self.camera_id = str(camera_id or "camera0")
        self._owns_context = context is None
        self._sndhwm = max(4, int(sndhwm))
        self.context = context if context is not None else zmq.asyncio.Context()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        with contextlib.suppress(Exception):
            self.socket.setsockopt(zmq.SNDHWM, self._sndhwm)
        self._bound = False
        self._send_lock = asyncio.Lock()

    async def bind(self) -> None:
        """Bind the publisher to the address with retries."""
        if self._bound:
            return
        if self.socket is None:
            if self.context is None:
                self.context = zmq.asyncio.Context()
                self._owns_context = True
            self.socket = self.context.socket(zmq.PUB)
            self.socket.setsockopt(zmq.LINGER, 0)
            with contextlib.suppress(Exception):
                self.socket.setsockopt(zmq.SNDHWM, self._sndhwm)

        last_exc = None
        for attempt in range(3):
            try:
                # libzmq sockets are not thread-safe; bind directly on the event-loop thread.
                self.socket.bind(self.address)
                self._bound = True
                logger.info(f"Detection publisher bound to {self.address}")
                return
            except Exception as e:
                last_exc = e
                logger.warning(
                    f"Bind attempt {attempt + 1} failed for {self.address}: {e}"
                )
                if attempt < 2:
                    await asyncio.sleep(0.5)

        logger.error(f"Failed to bind publisher to {self.address} after 3 attempts.")
        self.close_sync()
        if last_exc:
            raise last_exc

    async def _send_topic_json(self, topic: str, payload: Dict[str, Any]) -> None:
        async with self._send_lock:
            if self.socket is None:
                return
            safe_payload = _sanitize_json_value(payload)
            if hasattr(self.socket, "send_multipart"):
                encoded = json.dumps(safe_payload, allow_nan=False).encode("utf-8")
                await self.socket.send_multipart([topic.encode("utf-8"), encoded])
            else:
                await self.socket.send_string(topic, flags=zmq.SNDMORE)
                await self.socket.send_json(safe_payload)

    async def publish_detection(self, detection: DetectionResult) -> None:
        """Publish a detection result."""
        if self.socket is None:
            return
        try:
            payload = detection.to_dict()
            metadata = dict(payload.get("metadata") or {})
            metadata.setdefault("camera_id", self.camera_id)
            payload["metadata"] = metadata
            await self._send_topic_json("detections", payload)
        except Exception as e:
            logger.error(f"Failed to publish detection: {e}")

    async def publish_status(self, status: Dict[str, Any]) -> None:
        """Publish system status."""
        if self.socket is None:
            return
        try:
            payload = dict(status or {})
            payload.setdefault("camera_id", self.camera_id)
            await self._send_topic_json("status", payload)
        except Exception as e:
            logger.error(f"Failed to publish status: {e}")

    async def publish_frame(
        self,
        frame: Optional[np.ndarray],
        metadata: Dict[str, Any],
        encoding: str = "jpg",
        quality: int = 80,
    ) -> None:
        """Publish an encoded frame with associated metadata."""
        if self.socket is None:
            return
        try:
            payload_metadata = dict(metadata or {})
            payload_metadata.setdefault("camera_id", self.camera_id)
            buffer_bytes = b""

            if frame is not None:
                encoding = (encoding or "jpg").lower()
                quality = int(max(1, min(int(quality), 100)))

                encode_params = []
                if encoding in ("jpg", "jpeg"):
                    encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
                elif encoding == "png":
                    encode_params = [cv2.IMWRITE_PNG_COMPRESSION, 3]

                success, buffer = await asyncio.to_thread(
                    cv2.imencode, f".{encoding}", frame, encode_params
                )
                if not success:
                    logger.error("Failed to encode frame for publishing")
                    return

                payload_metadata.setdefault(
                    "encoding", "jpeg" if encoding in ("jpg", "jpeg") else encoding
                )
                payload_metadata.setdefault(
                    "shape", [int(frame.shape[0]), int(frame.shape[1])]
                )
                buffer_bytes = buffer.tobytes()
            else:
                payload_metadata["skip_frame"] = True

            async with self._send_lock:
                if self.socket is None:
                    return
                safe_meta = _sanitize_json_value(payload_metadata)
                if hasattr(self.socket, "send_multipart"):
                    meta_bytes = json.dumps(safe_meta, allow_nan=False).encode("utf-8")
                    await self.socket.send_multipart(
                        [b"frames", meta_bytes, buffer_bytes]
                    )
                else:
                    await self.socket.send_string("frames", flags=zmq.SNDMORE)
                    await self.socket.send_json(safe_meta, flags=zmq.SNDMORE)
                    await self.socket.send(buffer_bytes)
        except Exception as e:
            logger.error(f"Failed to publish frame: {e}")

    def close_sync(self) -> None:
        """Synchronously close socket and owned ZMQ context without blocking."""
        sock = getattr(self, "socket", None)
        self.socket = None
        if sock is not None:
            if getattr(self, "_bound", False):
                with contextlib.suppress(Exception):
                    sock.unbind(self.address)
            with contextlib.suppress(Exception):
                sock.setsockopt(zmq.LINGER, 0)
            with contextlib.suppress(Exception):
                sock.close(0)
        ctx = getattr(self, "context", None)
        self.context = None
        if ctx is not None and getattr(self, "_owns_context", False):
            with contextlib.suppress(Exception):
                ctx.destroy(linger=0)
        self._bound = False

    def __del__(self) -> None:
        if sys.is_finalizing():
            return
        with contextlib.suppress(Exception):
            self.close_sync()

    async def cleanup(self) -> None:
        """Clean up publisher resources."""
        async with self._send_lock:
            if self.socket is None and self.context is None:
                return
            try:
                self.close_sync()
                logger.info("Detection publisher cleaned up")
            except Exception as e:
                logger.error(f"Publisher cleanup error: {e}")
