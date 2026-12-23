from __future__ import annotations

import asyncio
import socket
import struct
import sys
import time
from collections import deque
from enum import Enum, auto
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit, urlunsplit
import re

import cv2
import numpy as np

from annolid.realtime.config import Config
from annolid.realtime.protocol import (
    ColorSpaceConverter,
    NetworkProtocolHandler,
    RecordingState,
    RecordingStateManager,
    _load_ffpyplayer_pic,
)
from annolid.utils.logger import logger

NETWORK_STREAM_SCHEMES = (
    "http://",
    "https://",
    "rtsp://",
    "rtsps://",
    "rtp://",
    "udp://",
    "srt://",
    "tcp://",
)

LOCAL_CAMERA_ALIASES = {"", "default", "camera", "webcam", "cam", "cam0"}

_SENSITIVE_URL_QUERY_RE = re.compile(
    r"(?:^|[_\-.])(pass|password|pwd|token|auth|secret|key|apikey|api_key|sig|signature)(?:$|[_\-.])",
    flags=re.IGNORECASE,
)


def is_network_stream_source(source: object) -> bool:
    """Return True when ``source`` uses a supported network streaming scheme."""
    value = str(source or "").strip().lower()
    return value.startswith(NETWORK_STREAM_SCHEMES)


def redact_stream_url_credentials(source: object) -> str:
    """Redact userinfo credentials and sensitive query parameters from stream URLs."""
    text = str(source if source is not None else "").strip()
    if not text or "://" not in text:
        return text
    try:
        parts = urlsplit(text)
    except Exception:
        return text
    if not parts.netloc:
        return text

    safe_netloc = parts.netloc
    if "@" in safe_netloc:
        host_part = safe_netloc.rsplit("@", 1)[1]
        safe_netloc = f"<redacted>@{host_part}"

    safe_query = parts.query
    if safe_query:
        pairs = parse_qsl(safe_query, keep_blank_values=True)
        changed = False
        redacted_pairs: list[tuple[str, str]] = []
        for k, v in pairs:
            if _SENSITIVE_URL_QUERY_RE.search(str(k or "")):
                redacted_pairs.append((k, "<redacted>"))
                changed = True
            else:
                redacted_pairs.append((k, v))
        if changed:
            safe_query = urlencode(redacted_pairs, doseq=True)

    return urlunsplit(
        (parts.scheme, safe_netloc, parts.path, safe_query, parts.fragment)
    )


class AsyncRemoteVideoPlayer(NetworkProtocolHandler):
    """Async remote video client with safe disconnect and recording state tracking."""

    def __init__(self, config: Config, recording_manager: RecordingStateManager):
        super().__init__()
        self.config = config
        self.recording_manager = recording_manager
        self.reader: Optional[asyncio.StreamReader] = None
        self.writer: Optional[asyncio.StreamWriter] = None
        self.frame_queue: asyncio.Queue = asyncio.Queue(maxsize=5)
        self._listener_task: Optional[asyncio.Task] = None
        self._is_active = False
        self._connection_lock = asyncio.Lock()
        self._frame_processor = ColorSpaceConverter()
        self._paused = False
        self.last_error: Optional[str] = None

    async def connect(self) -> bool:
        """Connect to remote server with proper error handling."""
        async with self._connection_lock:
            if self._is_active:
                return True
            self.last_error = None

            logger.info(
                f"Connecting to {self.config.server_address}:{self.config.server_port}"
            )
            try:
                conn_future = asyncio.open_connection(
                    self.config.server_address, self.config.server_port
                )
                self.reader, self.writer = await asyncio.wait_for(
                    conn_future, timeout=self.config.remote_connect_timeout
                )

                self._is_active = True
                self._listener_task = asyncio.create_task(self._listen_for_messages())
                await self._send_message("started_playing", None)
                logger.info("Successfully connected to remote server")

                # Request current recording state
                await self._send_message("get_recording_state", None)
                return True

            except (OSError, socket.gaierror, asyncio.TimeoutError) as e:
                logger.warning(f"Remote connection failed: {e}")
                self.last_error = str(e)
                await self._cleanup_connection()
                return False

    async def _listen_for_messages(self) -> None:
        """Listen for incoming messages with robust error handling."""
        cancelled = False
        try:
            while self._is_active and self.reader and not self.reader.at_eof():
                try:
                    header_data = await asyncio.wait_for(
                        self.reader.readexactly(8), timeout=5.0
                    )
                    msg_len = struct.unpack(">II", header_data)

                    # Bound allocation size to prevent OOM on malformed headers.
                    total_size = sum(msg_len)
                    max_message_bytes = 64 * 1024 * 1024
                    if total_size > max_message_bytes:
                        logger.error(
                            "Rejecting oversized realtime frame payload (%d bytes > %d limit)",
                            total_size,
                            max_message_bytes,
                        )
                        break
                    if total_size > 0:
                        msg_buff = await asyncio.wait_for(
                            self.reader.readexactly(total_size), timeout=10.0
                        )
                    else:
                        msg_buff = b""

                    msg, value = self.decode_data(msg_buff, msg_len)
                    await self._handle_message(msg, value)

                except asyncio.TimeoutError:
                    logger.warning("Message receive timeout")
                    break
                except (asyncio.IncompleteReadError, ConnectionResetError):
                    logger.info("Remote connection closed")
                    break
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception as e:
            logger.error(f"Listener error: {e}", exc_info=True)
        finally:
            if not cancelled and self._is_active:
                await self.disconnect()

    async def _handle_message(self, msg: str, value: Any) -> None:
        """Handle incoming remote server messages."""
        if msg == "image":
            if not self._paused:
                try:
                    if self.frame_queue.full():
                        try:
                            self.frame_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    self.frame_queue.put_nowait((value, time.time()))
                except asyncio.QueueFull:
                    pass

        elif msg == "started_recording":
            logger.info("Server started recording - resuming frame processing")
            await self.recording_manager.update_state(RecordingState.RECORDING)
            was_paused = self._paused
            self._paused = False
            if was_paused:
                logger.info("Frame processing resumed - ready to accept new frames")

        elif msg == "stopped_recording":
            logger.info(
                "Server stopped recording - processing behavior depends on config"
            )
            await self.recording_manager.update_state(RecordingState.STOPPED)
            if self.config.pause_on_recording_stop:
                self._paused = True
                logger.info("Frame processing paused until recording resumes")
                await self._clear_frame_queue()
            else:
                logger.info("Continuing frame processing despite recording stop")

        elif msg == "recording_state":
            current_state = (
                RecordingState.RECORDING if value else RecordingState.STOPPED
            )
            await self.recording_manager.update_state(current_state)
            old_paused = self._paused
            self._paused = self.config.pause_on_recording_stop and not value

            if old_paused and not self._paused:
                logger.info("Processing resumed based on recording state query")
            elif not old_paused and self._paused:
                logger.info("Processing paused based on recording state query")
                await self._clear_frame_queue()

        else:
            logger.debug(f"Received message: {msg}")

    async def _clear_frame_queue(self) -> None:
        """Clear all frames from the queue."""
        cleared_count = 0
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
                cleared_count += 1
            except asyncio.QueueEmpty:
                break
        if cleared_count > 0:
            logger.debug(f"Cleared {cleared_count} frames from queue")

    async def get_frame(self) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
        """Get frame with timeout handling and recording state awareness."""
        if self._paused:
            await asyncio.sleep(0.1)
            return None

        try:
            raw_frame_data, timestamp = await asyncio.wait_for(
                self.frame_queue.get(), timeout=0.5
            )
            frame, metadata = self._process_raw_frame(raw_frame_data)
            metadata = dict(metadata or {})
            metadata["capture_timestamp"] = timestamp
            metadata["source"] = "remote"
            metadata["recording_state"] = self.recording_manager.state.name
            metadata["paused"] = self._paused
            return frame, metadata
        except asyncio.TimeoutError:
            return None

    def _process_raw_frame(self, raw_frame_data) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Process raw frame data into numpy array with enhanced error handling."""
        try:
            Image, _ = _load_ffpyplayer_pic()
            plane_buffers, pix_fmt, size, linesize, metadata = raw_frame_data
            img = Image(
                plane_buffers=plane_buffers,
                pix_fmt=pix_fmt,
                size=size,
                linesize=linesize,
            )
            frame = self._frame_processor.convert_frame(img)
            return frame, metadata
        except Exception as e:
            logger.error(f"Frame processing error: {e}")
            raise

    async def _send_message(self, key: str, value: Any) -> None:
        """Send message to server."""
        if self.writer and not self.writer.is_closing():
            try:
                message_bytes = self.encode_msg(key, value)
                self.writer.write(message_bytes)
                await self.writer.drain()
            except Exception as e:
                logger.error(f"Failed to send message '{key}': {e}")

    async def _cleanup_connection(self) -> None:
        """Clean up connection resources."""
        if self.writer:
            try:
                self.writer.close()
                await self.writer.wait_closed()
            except (OSError, RuntimeError, AttributeError):
                logger.debug(
                    "Failed to close realtime network writer during cleanup",
                    exc_info=True,
                )
        self.writer = self.reader = None

    async def disconnect(self) -> None:
        """Disconnect with proper cleanup, safely handling calls from the listener task."""
        current_task = asyncio.current_task()
        async with self._connection_lock:
            if (
                not self._is_active
                and self._listener_task is None
                and self.writer is None
            ):
                return

            self._is_active = False
            listener_task = self._listener_task
            self._listener_task = None

        if listener_task is not None and listener_task is not current_task:
            listener_task.cancel()
            try:
                await listener_task
            except asyncio.CancelledError:
                pass

        async with self._connection_lock:
            if not self._is_active:
                await self._cleanup_connection()
                await self._clear_frame_queue()
                logger.info("Remote video player disconnected")


class CameraSource:
    """Local camera, video file, or network stream source."""

    def __init__(self, config: Config, recording_manager: RecordingStateManager):
        self.config = config
        self.recording_manager = recording_manager
        self.cap: Optional[cv2.VideoCapture] = None
        self._lock = asyncio.Lock()
        self.last_error: Optional[str] = None
        self._consecutive_read_failures = 0
        self._stream_reconnect_attempts = 0
        self._stream_reconnect_base_cooldown = max(
            0.5, float(getattr(self.config, "local_reconnect_cooldown", 2.0))
        )
        self._stream_reconnect_max_cooldown = max(
            self._stream_reconnect_base_cooldown,
            float(getattr(self.config, "local_reconnect_max_cooldown", 20.0)),
        )
        self._next_stream_reconnect_time = 0.0

    async def connect(self) -> bool:
        """Connect to local camera or stream."""
        async with self._lock:
            if self.cap and self.cap.isOpened():
                return True

            logger.info(
                "Connecting to camera: %s",
                redact_stream_url_credentials(self.config.camera_index),
            )
            self.last_error = None
            try:
                self.cap = await asyncio.to_thread(self._init_camera)
                if self.cap and self.cap.isOpened():
                    logger.info("Successfully connected to local camera")
                    await self.recording_manager.update_state(RecordingState.RECORDING)
                    self._consecutive_read_failures = 0
                    self._stream_reconnect_attempts = 0
                    self._next_stream_reconnect_time = 0.0
                    return True
                logger.error("Failed to open camera")
                self.last_error = self._build_camera_open_failure_message()
                return False
            except Exception as e:
                logger.error(f"Camera connection error: {e}")
                self.last_error = str(e)
                return False

    def _build_camera_open_failure_message(self) -> str:
        raw_source = str(self.config.camera_index or "").strip() or "0"
        safe_source = redact_stream_url_credentials(raw_source)
        if raw_source.lower().startswith("rtp://"):
            return (
                f"Failed to open RTP stream source: {safe_source}. "
                "Dynamic RTP payloads (e.g., type 96) require an SDP description. "
                "Use an RTSP URL when available, or provide an SDP-backed stream."
            )
        if self._is_network_stream_source(raw_source):
            return (
                f"Failed to open stream source: {safe_source}. "
                "For RTSP try transport=tcp, and verify OpenCV was built with FFmpeg/GStreamer."
            )
        if raw_source.isdigit() and sys.platform == "darwin":
            return (
                "Failed to open camera. On macOS, camera permission must be granted to "
                "Annolid/Python in System Settings > Privacy & Security > Camera. "
                "If running from a worker thread, set OPENCV_AVFOUNDATION_SKIP_AUTH=1 "
                "and request permission in the main app process first."
            )
        return f"Failed to open camera source: {safe_source}"

    @staticmethod
    def _is_network_stream_source(source: object) -> bool:
        return is_network_stream_source(source)

    def _open_capture(self, candidate: object) -> Optional[cv2.VideoCapture]:
        is_network = self._is_network_stream_source(candidate)
        backends: List[int] = []
        if is_network:
            for attr in ("CAP_FFMPEG", "CAP_GSTREAMER", "CAP_ANY"):
                backend = getattr(cv2, attr, None)
                if isinstance(backend, int) and backend not in backends:
                    backends.append(backend)
        else:
            backend = getattr(cv2, "CAP_ANY", None)
            if isinstance(backend, int):
                backends = [backend]

        def _open_with_backend(backend: Optional[int]) -> Optional[cv2.VideoCapture]:
            cap_obj: Optional[cv2.VideoCapture] = None
            open_timeout = int(getattr(self.config, "stream_open_timeout_ms", 5000))
            read_timeout = int(getattr(self.config, "stream_read_timeout_ms", 5000))
            params: List[int] = []
            if is_network:
                open_prop = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
                read_prop = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
                if isinstance(open_prop, int):
                    params.extend([open_prop, max(1000, open_timeout)])
                if isinstance(read_prop, int):
                    params.extend([read_prop, max(1000, read_timeout)])
            try:
                if backend is not None and params:
                    cap_obj = cv2.VideoCapture(candidate, backend, params)
                elif backend is not None:
                    cap_obj = cv2.VideoCapture(candidate, backend)
                else:
                    cap_obj = cv2.VideoCapture(candidate)
            except Exception:
                try:
                    if backend is not None:
                        cap_obj = cv2.VideoCapture(candidate, backend)
                    else:
                        cap_obj = cv2.VideoCapture(candidate)
                except Exception:
                    cap_obj = None

            if cap_obj is None or not cap_obj.isOpened():
                if cap_obj is not None:
                    cap_obj.release()
                return None

            try:
                cap_obj.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
                cap_obj.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
                cap_obj.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except (
                cv2.error,
                OSError,
                RuntimeError,
                ValueError,
                TypeError,
                AttributeError,
            ):
                logger.debug(
                    "Camera backend rejected capture property configuration",
                    exc_info=True,
                )
            return cap_obj

        if backends:
            for backend in backends:
                cap = _open_with_backend(backend)
                if cap is not None:
                    return cap
            return None
        return _open_with_backend(None)

    def _init_camera(self) -> Optional[cv2.VideoCapture]:
        """Initialize camera in worker thread."""
        try:
            candidates = self._build_camera_candidates()

            seen: set[str] = set()
            for candidate in candidates:
                key = str(candidate)
                if key in seen:
                    continue
                seen.add(key)
                cap = self._open_capture(candidate)
                if cap is not None:
                    return cap
            return None
        except Exception as e:
            logger.error(f"Camera initialization failed: {e}")
            return None

    def _build_camera_candidates(self) -> list[object]:
        """Build candidate camera sources, expanding HTTP camera admin URLs when needed."""
        raw_source = str(self.config.camera_index or "").strip()
        lower_source = raw_source.lower()
        candidates: list[object] = []

        if lower_source in LOCAL_CAMERA_ALIASES:
            candidates.extend([0, 1, 2])
        elif raw_source.isdigit():
            idx = int(raw_source)
            candidates.append(idx)
            if idx != 0:
                candidates.append(0)
            candidates.extend([1, 2])
        elif lower_source.startswith(("http://", "https://")):
            # Expand common camera admin page URLs into likely MJPEG stream endpoints.
            candidates.extend(self._expand_http_stream_candidates(raw_source))
        elif self._is_network_stream_source(raw_source):
            # Preserve explicit network stream source and avoid local camera fallback.
            candidates.append(raw_source)
        else:
            candidates.append(self.config.camera_index)
            candidates.extend([0, 1, 2])

        return candidates

    @staticmethod
    def _expand_http_stream_candidates(source: str) -> list[str]:
        value = str(source or "").strip()
        if not value:
            return []
        candidates: list[str] = [value]
        try:
            parts = urlsplit(value)
            path = (parts.path or "").lower()
            query = parse_qs(parts.query or "", keep_blank_values=True)
        except Exception:
            return candidates

        if path.endswith("/img/main.cgi") and (
            query.get("next_file", [""])[0].lower() == "main.htm" or not parts.query
        ):
            for stream_path in (
                "/img/video.mjpeg",
                "/img/mjpeg.cgi",
                "/mjpeg",
                "/video.mjpg",
            ):
                stream_url = urlunsplit(
                    (parts.scheme, parts.netloc, stream_path, "", "")
                )
                if stream_url not in candidates:
                    candidates.append(stream_url)
        return candidates

    async def get_frame(self) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
        """Read frame from camera safely serialized with disconnect/recover."""
        should_recover = False
        try:
            async with self._lock:
                cap = self.cap
                if not cap or not cap.isOpened():
                    return None
                ret, frame = await asyncio.to_thread(cap.read)
                if not ret or frame is None:
                    source = self.config.camera_index
                    if isinstance(source, str) and Path(source).is_file():
                        logger.debug("Local video EOF reached, looping...")
                        await asyncio.to_thread(cap.set, cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, frame = await asyncio.to_thread(cap.read)

            if ret and frame is not None:
                self._consecutive_read_failures = 0
                return frame, {
                    "source": "local",
                    "capture_timestamp": time.time(),
                    "recording_state": self.recording_manager.state.name,
                }
            self._consecutive_read_failures += 1
            if self._is_network_stream_source(self.config.camera_index):
                if self._consecutive_read_failures >= 3:
                    should_recover = True
        except Exception as e:
            logger.error(f"Frame read error: {e}")
            self._consecutive_read_failures += 1
            if self._is_network_stream_source(self.config.camera_index):
                should_recover = True

        if should_recover:
            await self.recover_connection()
        return None

    async def recover_connection(self, *, force: bool = False) -> bool:
        """Attempt to recover an unstable network stream capture in-place."""
        if not self._is_network_stream_source(self.config.camera_index):
            return False
        now = time.monotonic()
        if not force and now < self._next_stream_reconnect_time:
            return False
        cooldown = min(
            self._stream_reconnect_max_cooldown,
            self._stream_reconnect_base_cooldown
            * (2.0**self._stream_reconnect_attempts),
        )
        self._next_stream_reconnect_time = now + cooldown
        self._stream_reconnect_attempts = min(self._stream_reconnect_attempts + 1, 8)
        logger.warning(
            "Local stream read failed %d times; attempting reconnect (cooldown %.1fs).",
            self._consecutive_read_failures,
            cooldown,
        )
        async with self._lock:
            try:
                if self.cap is not None:
                    try:
                        await asyncio.to_thread(self.cap.release)
                    except (cv2.error, OSError, RuntimeError, AttributeError):
                        logger.debug(
                            "Failed to release camera capture before reconnect",
                            exc_info=True,
                        )
                self.cap = await asyncio.to_thread(self._init_camera)
                if self.cap is not None and self.cap.isOpened():
                    logger.info("Recovered local network stream connection.")
                    self._consecutive_read_failures = 0
                    self._stream_reconnect_attempts = 0
                    self._next_stream_reconnect_time = 0.0
                    return True
                self.last_error = self._build_camera_open_failure_message()
                return False
            except Exception as exc:
                self.last_error = str(exc)
                return False

    async def disconnect(self, *, reset_backoff: bool = True) -> None:
        """Release camera resources."""
        async with self._lock:
            if self.cap:
                await asyncio.to_thread(self.cap.release)
                self.cap = None
                logger.info("Camera released")
        self._consecutive_read_failures = 0
        if reset_backoff:
            self._stream_reconnect_attempts = 0
            self._next_stream_reconnect_time = 0.0


class SourceState(Enum):
    DISCONNECTED = auto()
    TRYING_REMOTE = auto()
    USING_REMOTE = auto()
    TRYING_LOCAL = auto()
    USING_LOCAL = auto()


class HybridVideoSource:
    """Hybrid video source with automatic failover and status event reporting."""

    def __init__(self, config: Config, recording_manager: RecordingStateManager):
        self.config = config
        self.recording_manager = recording_manager
        self.remote = AsyncRemoteVideoPlayer(config, recording_manager)
        self.local = CameraSource(config, recording_manager)
        self.state = SourceState.DISCONNECTED
        self.last_remote_attempt = 0.0
        self._remote_retry_cooldown = max(
            1.0, float(getattr(self.config, "remote_retry_cooldown", 10.0))
        )
        self._remote_retry_max_cooldown = max(
            self._remote_retry_cooldown,
            float(getattr(self.config, "remote_retry_max_cooldown", 60.0)),
        )
        self._local_no_frame_tolerance = max(
            1, int(getattr(self.config, "local_no_frame_tolerance", 12))
        )
        self._local_reconnect_cooldown = max(
            0.5, float(getattr(self.config, "local_reconnect_cooldown", 2.0))
        )
        self._consecutive_local_misses = 0
        self._next_local_reconnect_time = 0.0
        self._prefer_local_only = self._is_explicit_local_source(config.camera_index)
        self._state_lock = asyncio.Lock()
        self._status_events: deque = deque(maxlen=256)

    def _emit_status(self, event: str, **payload: Any) -> None:
        sanitized_payload = dict(payload)
        if "source" in sanitized_payload:
            sanitized_payload["source"] = redact_stream_url_credentials(
                sanitized_payload["source"]
            )
        self._status_events.append(
            {
                "event": str(event or "").strip() or "status",
                "timestamp": time.time(),
                **sanitized_payload,
            }
        )

    def pop_status_events(self) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        while self._status_events:
            events.append(dict(self._status_events.popleft()))
        return events

    @staticmethod
    def _is_network_stream_source(source: object) -> bool:
        return is_network_stream_source(source)

    @staticmethod
    def _is_explicit_local_source(source: object) -> bool:
        value = str(source or "").strip()
        lower = value.lower()
        if not value or lower in LOCAL_CAMERA_ALIASES:
            return False
        if value.isdigit():
            return False
        if is_network_stream_source(value):
            return True
        try:
            expanded = Path(value).expanduser()
            return expanded.suffix != "" or expanded.exists()
        except Exception:
            return True

    async def connect(self, *, raise_on_failure: bool = True) -> bool:
        """Initialize connection with fallback strategy."""
        async with self._state_lock:
            if self._prefer_local_only:
                self.state = SourceState.TRYING_LOCAL
                self._emit_status(
                    "reconnect_local_attempt",
                    source=str(self.config.camera_index),
                    reason="explicit_local_source",
                )
                if await self.local.connect():
                    self.state = SourceState.USING_LOCAL
                    logger.info("Connected to explicit local source")
                    self._emit_status(
                        "reconnect_local_success",
                        source=str(self.config.camera_index),
                    )
                    return True
                self.state = SourceState.DISCONNECTED
                self._emit_status(
                    "reconnect_local_failed",
                    source=str(self.config.camera_index),
                    error=str(self.local.last_error or "connect_failed"),
                )
                detail_text = (
                    f"local={self.local.last_error}" if self.local.last_error else ""
                )
                message = (
                    f"Failed to connect to any video source ({detail_text})"
                    if detail_text
                    else "Failed to connect to any video source"
                )
                if raise_on_failure:
                    raise RuntimeError(message)
                logger.warning(message)
                return False

            # Try remote first
            self.state = SourceState.TRYING_REMOTE
            self._emit_status("reconnect_remote_attempt", source="remote")
            if await self.remote.connect():
                self.state = SourceState.USING_REMOTE
                logger.info("Connected to remote source")
                self._emit_status("reconnect_remote_success", source="remote")
                return True
            self._emit_status(
                "reconnect_remote_failed",
                source="remote",
                error=str(self.remote.last_error or "connect_failed"),
            )

            # Fallback to local
            self.state = SourceState.TRYING_LOCAL
            self._emit_status(
                "reconnect_local_attempt",
                source=str(self.config.camera_index),
                reason="remote_unavailable",
            )
            if await self.local.connect():
                self.state = SourceState.USING_LOCAL
                logger.info("Connected to local source")
                self._emit_status(
                    "reconnect_local_success",
                    source=str(self.config.camera_index),
                )
                return True

            # Last-resort hard fallback: force camera index 0 and retry once.
            if str(
                self.config.camera_index
            ).strip() != "0" and not self._is_network_stream_source(
                self.config.camera_index
            ):
                logger.warning(
                    "Local source '%s' unavailable; retrying with fallback camera 0.",
                    redact_stream_url_credentials(self.config.camera_index),
                )
                self.config.camera_index = 0
                self._emit_status(
                    "reconnect_local_attempt",
                    source="0",
                    reason="fallback_camera_0",
                )
                if await self.local.connect():
                    self.state = SourceState.USING_LOCAL
                    logger.info("Connected to fallback local camera 0")
                    self._emit_status("reconnect_local_success", source="0")
                    return True

            self.state = SourceState.DISCONNECTED
            self._emit_status(
                "reconnect_local_failed",
                source=str(self.config.camera_index),
                error=str(self.local.last_error or "connect_failed"),
            )
            details: List[str] = []
            if self.remote.last_error:
                details.append(f"remote={self.remote.last_error}")
            if self.local.last_error:
                details.append(f"local={self.local.last_error}")
            detail_text = "; ".join(details)
            message = (
                f"Failed to connect to any video source ({detail_text})"
                if detail_text
                else "Failed to connect to any video source"
            )
            if raise_on_failure:
                raise RuntimeError(message)
            logger.warning(message)
            return False

    async def get_frame(self) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
        """Get frame with automatic fallback and recovery."""
        if self.state == SourceState.USING_REMOTE:
            result = await self.remote.get_frame()
            if result:
                return result
            if self.remote._is_active:
                return None

            logger.warning(
                "Remote source connection is inactive, falling back to local."
            )
            self._emit_status(
                "reconnect_remote_failed",
                source="remote",
                error="connection_inactive",
            )
            await self.remote.disconnect()
            async with self._state_lock:
                self.state = SourceState.TRYING_LOCAL

        if self.state == SourceState.USING_LOCAL:
            result = await self.local.get_frame()
            if result:
                self._consecutive_local_misses = 0
                await self._try_remote_reconnect()
                return result

            self._consecutive_local_misses += 1
            if self._consecutive_local_misses < self._local_no_frame_tolerance:
                return None
            misses = self._consecutive_local_misses
            if self._is_network_stream_source(self.config.camera_index):
                self._emit_status(
                    "reconnect_local_attempt",
                    source=str(self.config.camera_index),
                    reason="consecutive_misses",
                    misses=int(misses),
                )
                recover_fn = getattr(self.local, "recover_connection", None)
                recovered = await recover_fn() if callable(recover_fn) else False
                self._consecutive_local_misses = 0
                if recovered:
                    self._emit_status(
                        "reconnect_local_success",
                        source=str(self.config.camera_index),
                    )
                    return None
                self._emit_status(
                    "reconnect_local_failed",
                    source=str(self.config.camera_index),
                    error=str(self.local.last_error or "recover_failed"),
                )
            logger.warning(
                "Local source returned no frame %d times; resetting connection state",
                misses,
            )
            self._consecutive_local_misses = 0
            try:
                await self.local.disconnect(reset_backoff=False)
            except TypeError:
                await self.local.disconnect()
            async with self._state_lock:
                self.state = SourceState.DISCONNECTED

        if self.state in (SourceState.TRYING_LOCAL, SourceState.DISCONNECTED):
            now = time.time()
            if now < self._next_local_reconnect_time:
                return None
            self._next_local_reconnect_time = now + self._local_reconnect_cooldown
            if self.state == SourceState.TRYING_LOCAL:
                async with self._state_lock:
                    if await self.local.connect():
                        self.state = SourceState.USING_LOCAL
                    else:
                        self.state = SourceState.DISCONNECTED
            elif self.state == SourceState.DISCONNECTED:
                logger.info("Attempting to recover connection...")
                self._emit_status(
                    "reconnect_attempt",
                    source=str(self.config.camera_index),
                    reason="disconnected",
                )
                await self.connect(raise_on_failure=False)

        return None

    async def _try_remote_reconnect(self) -> None:
        """Periodically attempt remote reconnection."""
        if self._prefer_local_only:
            return
        current_time = time.time()
        if current_time - self.last_remote_attempt > self._remote_retry_cooldown:
            self.last_remote_attempt = current_time
            logger.info("Attempting remote reconnection...")
            self._emit_status(
                "reconnect_remote_attempt",
                source="remote",
                cooldown_sec=float(self._remote_retry_cooldown),
            )

            if await self.remote.connect():
                logger.info("Successfully reconnected to remote source")
                self._remote_retry_cooldown = max(
                    1.0, float(getattr(self.config, "remote_retry_cooldown", 10.0))
                )
                async with self._state_lock:
                    self.state = SourceState.USING_REMOTE
                self._emit_status("reconnect_remote_success", source="remote")
            else:
                self._emit_status(
                    "reconnect_remote_failed",
                    source="remote",
                    error=str(self.remote.last_error or "connect_failed"),
                )
                self._remote_retry_cooldown = min(
                    self._remote_retry_max_cooldown,
                    self._remote_retry_cooldown * 2.0,
                )

    async def cleanup(self) -> None:
        """Clean up all resources."""
        await self.remote.disconnect()
        await self.local.disconnect()
        logger.info("Video source cleanup complete")
