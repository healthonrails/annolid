from __future__ import annotations

import asyncio
from enum import Enum, auto
import struct
import time
import warnings
from functools import partial
from itertools import accumulate
from typing import Any, Dict, List, Optional, Protocol, Tuple

import numpy as np

from annolid.realtime.config import Config
from annolid.utils.logger import logger


class RecordingState(Enum):
    """Server recording states."""

    UNKNOWN = auto()
    RECORDING = auto()
    STOPPED = auto()
    WAITING_FOR_START = auto()


class RecordingStateManager:
    """Manages server recording state and system behavior."""

    def __init__(self, config: Config):
        self.config = config
        self.state = RecordingState.UNKNOWN
        self.last_state_change = time.monotonic()
        self.state_change_callbacks: List[Any] = []
        self._lock = asyncio.Lock()

    async def update_state(self, new_state: RecordingState) -> None:
        """Update recording state and notify callbacks."""
        callbacks: List[Any] = []
        old_state = self.state
        async with self._lock:
            if self.state == new_state:
                return
            old_state = self.state
            self.state = new_state
            self.last_state_change = time.monotonic()
            callbacks = list(self.state_change_callbacks)

        logger.info(f"Recording state changed: {old_state.name} -> {new_state.name}")

        for callback in callbacks:
            try:
                await callback(old_state, new_state)
            except Exception as e:
                logger.error(f"State change callback error: {e}")

    def add_state_change_callback(self, callback) -> None:
        """Add callback for state changes."""
        self.state_change_callbacks.append(callback)

    def should_process_frames(self) -> bool:
        """Determine if frames should be processed based on recording state."""
        if not self.config.pause_on_recording_stop:
            return True

        # Always process when recording or state is unknown (fail-safe)
        return self.state in (
            RecordingState.RECORDING,
            RecordingState.UNKNOWN,
        )

    def get_state_info(self) -> Dict[str, Any]:
        """Get current state information."""
        return {
            "state": self.state.name,
            "time_since_change": max(0.0, time.monotonic() - self.last_state_change),
            "should_process": self.should_process_frames(),
        }


class FrameSource(Protocol):
    """Protocol for frame sources."""

    async def connect(self) -> bool: ...
    async def get_frame(self) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]: ...
    async def disconnect(self) -> None: ...


class DetectionResult:
    """Structured detection result with support for pre-encoded segmentation masks."""

    def __init__(
        self,
        behavior: str,
        confidence: float,
        bbox_normalized: List[float],
        timestamp: float,
        metadata: Dict[str, Any],
        bbox_pixels: Optional[List[float]] = None,
        mask_data: Optional[Dict[str, Any]] = None,
        keypoints_normalized: Optional[List[List[float]]] = None,
        keypoints_pixels: Optional[List[List[float]]] = None,
        keypoint_scores: Optional[List[float]] = None,
        keypoint_labels: Optional[List[str]] = None,
    ):
        self.behavior = behavior
        self.confidence = confidence
        self.bbox_normalized = bbox_normalized
        self.bbox_pixels = bbox_pixels
        self.timestamp = timestamp
        self.metadata = metadata
        self.mask_data = mask_data
        self.keypoints_normalized = keypoints_normalized
        self.keypoints_pixels = keypoints_pixels
        self.keypoint_scores = keypoint_scores
        self.keypoint_labels = keypoint_labels

    def to_dict(self) -> Dict[str, Any]:
        """Converts the result to a dictionary for JSON serialization."""
        result: Dict[str, Any] = {
            "behavior": self.behavior,
            "confidence": self.confidence,
            # Normalized coordinates in [0..1] (x1, y1, x2, y2) for easy transport.
            "bbox_normalized": self.bbox_normalized,
            # Pixel coordinates in the input frame space (x1, y1, x2, y2).
            "bbox_pixels": self.bbox_pixels,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
            "has_mask": self.mask_data is not None,
        }

        if self.mask_data:
            result["mask"] = self.mask_data

        result["has_keypoints"] = (
            self.keypoints_normalized is not None or self.keypoints_pixels is not None
        )

        # Backward compatibility: keep `keypoints` as normalized coordinates.
        if self.keypoints_normalized is not None:
            result["keypoints"] = self.keypoints_normalized
            result["keypoints_normalized"] = self.keypoints_normalized

        if self.keypoints_pixels is not None:
            result["keypoints_pixels"] = self.keypoints_pixels

        if self.keypoint_scores is not None:
            result["keypoint_scores"] = self.keypoint_scores

        if self.keypoint_labels is not None:
            result["keypoint_labels"] = self.keypoint_labels

        return result


_MAX_METADATA_BYTES = 1 * 1024 * 1024  # 1 MiB cap for YAML headers
_MAX_BINARY_BYTES = 128 * 1024 * 1024  # 128 MiB cap for raw image planes


def _load_tree_config_yaml():
    import yaml

    def _to_safe_yaml_obj(obj: Any) -> Any:
        if isinstance(obj, tuple):
            return [_to_safe_yaml_obj(item) for item in obj]
        if isinstance(obj, list):
            return [_to_safe_yaml_obj(item) for item in obj]
        if isinstance(obj, dict):
            return {k: _to_safe_yaml_obj(v) for k, v in obj.items()}
        return obj

    def _safe_yaml_loads(value: str, get_yaml_obj=None):
        del get_yaml_obj
        return yaml.safe_load(value)

    def _safe_yaml_dumps(value: Any, get_yaml_obj=None) -> str:
        del get_yaml_obj
        return yaml.safe_dump(_to_safe_yaml_obj(value))

    return None, _safe_yaml_loads, _safe_yaml_dumps


class NetworkProtocolHandler:
    """Handles network message encoding/decoding with lazy tree_config loading."""

    def __init__(self):
        self._yaml_loads = None
        self._yaml_dumps = None

    def _ensure_yaml_codec(self) -> None:
        if self._yaml_loads is not None and self._yaml_dumps is not None:
            return
        get_yaml, orig_yaml_loads, orig_yaml_dumps = _load_tree_config_yaml()

        def _yaml_loads_fixed(value: str):
            if (
                len(value) >= 12
                and value.startswith("!!binary |\n")
                and value[11] != " "
            ):
                value = value[:11] + " " + value[11:]
            return orig_yaml_loads(value, get_yaml_obj=get_yaml)

        self._yaml_loads = _yaml_loads_fixed
        self._yaml_dumps = partial(orig_yaml_dumps, get_yaml_obj=get_yaml)

    @property
    def yaml_loads(self):
        self._ensure_yaml_codec()
        return self._yaml_loads

    @property
    def yaml_dumps(self):
        self._ensure_yaml_codec()
        return self._yaml_dumps

    def encode_msg(self, msg: str, value) -> bytes:
        """Encodes a message into bytes for network transmission."""
        try:
            bin_data = []
            if msg == "image":
                image, metadata = value
                bin_data = image.to_bytearray()
                data = self.yaml_dumps(
                    (
                        "image",
                        (
                            list(map(len, bin_data)),
                            image.get_pixel_format(),
                            image.get_size(),
                            image.get_linesizes(),
                            metadata,
                        ),
                    )
                )
                data = data.encode("utf8")
            else:
                data = self.yaml_dumps((msg, value))
                data = data.encode("utf8")

            header = struct.pack(">II", len(data), sum(map(len, bin_data)))
            return header + data + b"".join(bin_data)
        except Exception as e:
            logger.error(f"Failed to encode message '{msg}': {e}")
            raise

    def decode_data(self, msg_buff: bytes, msg_len: Tuple[int, int]):
        """Decodes buffer data with validation."""
        n, bin_n = int(msg_len[0]), int(msg_len[1])
        if n <= 0 or bin_n < 0:
            raise ValueError(f"Invalid message lengths (metadata={n}, binary={bin_n}).")
        if n > _MAX_METADATA_BYTES:
            raise ValueError(
                f"Metadata payload ({n} bytes) exceeds safety limit ({_MAX_METADATA_BYTES} bytes)."
            )
        if bin_n > _MAX_BINARY_BYTES:
            raise ValueError(
                f"Binary payload ({bin_n} bytes) exceeds safety limit ({_MAX_BINARY_BYTES} bytes)."
            )
        if not (n + bin_n == len(msg_buff)):
            raise ValueError(
                f"Buffer length mismatch: expected {n + bin_n}, got {len(msg_buff)}"
            )

        try:
            data_str = msg_buff[:n].decode("utf8")
            decoded = self.yaml_loads(data_str)
            if not isinstance(decoded, (list, tuple)) or len(decoded) != 2:
                raise ValueError(
                    "Malformed network message payload: expected 2-element sequence."
                )
            msg, value = decoded

            if msg == "image":
                bin_data = msg_buff[n:]
                if not isinstance(value, (list, tuple)) or len(value) != 5:
                    raise ValueError(
                        "Malformed image message payload: expected 5 fields."
                    )
                planes_sizes, pix_fmt, size, linesize, metadata = value
                if not isinstance(planes_sizes, (list, tuple)) or not planes_sizes:
                    raise ValueError(
                        "Malformed image message payload: invalid planes_sizes."
                    )
                plane_lens = [int(sz) for sz in planes_sizes]
                if any(sz < 0 for sz in plane_lens) or sum(plane_lens) > len(bin_data):
                    raise ValueError(
                        "Malformed image message payload: plane sizes exceed binary payload length."
                    )
                starts = list(accumulate([0] + plane_lens[:-1]))
                ends = accumulate(plane_lens)
                planes = [bin_data[s:e] for s, e in zip(starts, ends)]
                value = (planes, pix_fmt, size, linesize, metadata)

            return msg, value
        except Exception as e:
            logger.error(f"Failed to decode message data: {e}")
            raise


def _load_ffpyplayer_pic():
    """Lazy-load ffpyplayer.pic to avoid FFmpeg dylib conflicts when unused."""
    try:
        from ffpyplayer.pic import Image as _Image, SWScale as _SWScale  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Remote video decoding requires ffpyplayer. "
            "Install Annolid with the `remote_video` extra or use a local "
            "camera/video source."
        ) from exc
    return _Image, _SWScale


class ColorSpaceConverter:
    """Handles color space conversion with caching and error handling."""

    def __init__(self):
        self._converter_cache: Dict[Tuple[int, int, str], Any] = {}
        self._warned_formats: set[str] = set()

    def get_converter(self, width: int, height: int, input_format: str):
        """Get or create a converter with caching."""
        cache_key = (width, height, input_format)

        if cache_key not in self._converter_cache:
            try:
                _, SWScale = _load_ffpyplayer_pic()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    converter = SWScale(width, height, input_format, ofmt="bgr24")
                    self._converter_cache[cache_key] = converter

                    if input_format not in self._warned_formats:
                        self._warned_formats.add(input_format)
                        logger.debug(
                            f"Created converter for {input_format} -> BGR24 "
                            f"(hardware acceleration may not be available)"
                        )
            except Exception as e:
                logger.error(f"Failed to create converter for {input_format}: {e}")
                raise

        return self._converter_cache[cache_key]

    def convert_frame(self, img) -> np.ndarray:
        """Convert image to BGR format."""
        try:
            width, height = img.get_size()
            input_format = img.get_pixel_format()

            converter = self.get_converter(width, height, input_format)
            img_bgr = converter.scale(img)

            return np.frombuffer(img_bgr.to_bytearray()[0], dtype=np.uint8).reshape(
                (height, width, 3)
            )
        except Exception as e:
            logger.error(f"Frame conversion failed: {e}")
            raise
