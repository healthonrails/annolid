from __future__ import annotations

import asyncio
import contextlib
import json
from typing import Any, Dict, Optional

import cv2
import numpy as np
import zmq
import zmq.asyncio

from annolid.realtime.protocol import DetectionResult
from annolid.utils.logger import logger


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
        self.context = context if context is not None else zmq.asyncio.Context()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        with contextlib.suppress(Exception):
            self.socket.setsockopt(zmq.SNDHWM, max(4, int(sndhwm)))
        self._bound = False
        self._send_lock = asyncio.Lock()

    async def bind(self) -> None:
        """Bind the publisher to the address with retries."""
        if self._bound:
            return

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
        if last_exc:
            raise last_exc

    async def _send_topic_json(self, topic: str, payload: Dict[str, Any]) -> None:
        async with self._send_lock:
            if self.socket is None:
                return
            if hasattr(self.socket, "send_multipart"):
                encoded = json.dumps(payload).encode("utf-8")
                await self.socket.send_multipart([topic.encode("utf-8"), encoded])
            else:
                await self.socket.send_string(topic, flags=zmq.SNDMORE)
                await self.socket.send_json(payload)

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
                if hasattr(self.socket, "send_multipart"):
                    meta_bytes = json.dumps(payload_metadata).encode("utf-8")
                    await self.socket.send_multipart(
                        [b"frames", meta_bytes, buffer_bytes]
                    )
                else:
                    await self.socket.send_string("frames", flags=zmq.SNDMORE)
                    await self.socket.send_json(payload_metadata, flags=zmq.SNDMORE)
                    await self.socket.send(buffer_bytes)
        except Exception as e:
            logger.error(f"Failed to publish frame: {e}")

    async def cleanup(self) -> None:
        """Clean up publisher resources."""
        if self.socket is None:
            return
        try:
            if self._bound:
                with contextlib.suppress(Exception):
                    self.socket.unbind(self.address)
            with contextlib.suppress(Exception):
                self.socket.setsockopt(zmq.LINGER, 0)
            self.socket.close(0)
            self.socket = None
            if self.context is not None and self._owns_context:
                self.context.term()
            self.context = None
            self._bound = False
            logger.info("Detection publisher cleaned up")
        except Exception as e:
            logger.error(f"Publisher cleanup error: {e}")
