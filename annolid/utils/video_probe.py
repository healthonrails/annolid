"""Lean OpenCV ``VideoCapture`` lifecycle, metadata probing, and accurate seeking.

Dependency invariant:
    Does not import ``cv2`` at module import time so lean/headless entry points
    and unit tests can import this module without eagerly loading OpenCV.
"""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
from dataclasses import dataclass
import logging
import math
import os
from typing import Any

from annolid.utils.coerce import safe_float, safe_int

__all__ = [
    "VideoMetadata",
    "open_video_capture",
    "probe_capture_metadata",
    "probe_video_metadata",
    "seek_capture_frame",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VideoMetadata:
    """Normalized stream metadata read from an OpenCV ``VideoCapture``."""

    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    codec: Any = 0.0

    @property
    def duration_sec(self) -> float:
        """Duration in seconds, or ``0.0`` when FPS or frame count is unknown."""
        if self.fps > 0.0 and self.frame_count > 0:
            return float(self.frame_count) / float(self.fps)
        return 0.0

    @property
    def duration_ms(self) -> int | None:
        """Duration in integer milliseconds, or ``None`` when unknown."""
        if self.fps > 0.0 and self.frame_count > 0:
            return int((float(self.frame_count) / float(self.fps)) * 1000.0)
        return None


@contextlib.contextmanager
def open_video_capture(
    source: str | os.PathLike[str],
    *,
    raise_on_error: bool = True,
    error_message: str | None = None,
    cv2_module: Any = None,
) -> Iterator[Any]:
    """Open an OpenCV ``VideoCapture`` and guarantee ``release()`` on exit.

    When ``raise_on_error=True`` (default), raises :class:`RuntimeError` if the
    capture cannot be opened. When ``raise_on_error=False``, yields ``None``
    instead.
    """
    if cv2_module is None:
        import cv2 as cv2_module

    source_str = os.fspath(source)
    cap = cv2_module.VideoCapture(source_str)
    try:
        if cap is None or not cap.isOpened():
            if raise_on_error:
                raise RuntimeError(
                    error_message or f"Unable to open video file: {source_str}"
                )
            yield None
            return
        yield cap
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                logger.debug(
                    "Failed releasing VideoCapture for %s", source_str, exc_info=True
                )


def probe_capture_metadata(
    cap: Any,
    source: str | os.PathLike[str] = "",
    *,
    default_fps: float = 0.0,
    min_valid_fps: float = 0.0,
    cv2_module: Any = None,
) -> VideoMetadata:
    """Read normalized video metadata from an already-open ``VideoCapture``."""
    if cv2_module is None:
        import cv2 as cv2_module

    raw_width = safe_int(
        cap.get(cv2_module.CAP_PROP_FRAME_WIDTH),
        0,
        allow_float_str=True,
        min_value=0,
    )
    raw_height = safe_int(
        cap.get(cv2_module.CAP_PROP_FRAME_HEIGHT),
        0,
        allow_float_str=True,
        min_value=0,
    )
    raw_frames = safe_int(
        cap.get(cv2_module.CAP_PROP_FRAME_COUNT),
        0,
        allow_float_str=True,
        min_value=0,
    )
    raw_fps = safe_float(cap.get(cv2_module.CAP_PROP_FPS), 0.0)
    if not math.isfinite(raw_fps) or raw_fps <= float(min_valid_fps):
        resolved_fps = float(default_fps)
    else:
        resolved_fps = float(raw_fps)
    raw_codec = cap.get(cv2_module.CAP_PROP_FOURCC)
    codec = 0.0 if raw_codec is None else raw_codec

    return VideoMetadata(
        path=os.fspath(source) if source else "",
        width=int(raw_width),
        height=int(raw_height),
        fps=resolved_fps,
        frame_count=int(raw_frames),
        codec=codec,
    )


def probe_video_metadata(
    source: str | os.PathLike[str],
    *,
    default_fps: float = 0.0,
    min_valid_fps: float = 0.0,
    cv2_module: Any = None,
) -> VideoMetadata | None:
    """Open ``source`` transiently and return :class:`VideoMetadata`, or ``None`` if unreadable."""
    try:
        with open_video_capture(
            source,
            raise_on_error=False,
            cv2_module=cv2_module,
        ) as cap:
            if cap is None:
                return None
            return probe_capture_metadata(
                cap,
                source,
                default_fps=default_fps,
                min_valid_fps=min_valid_fps,
                cv2_module=cv2_module,
            )
    except Exception:
        logger.debug("Failed probing video metadata for %s", source, exc_info=True)
        return None


def seek_capture_frame(
    cap: Any,
    target_frame: int,
    *,
    cv2_module: Any = None,
) -> bool:
    """Accurately position an OpenCV ``VideoCapture`` at 0-based ``target_frame``.

    Handles H.264/VFR codecs where ``CAP_PROP_POS_FRAMES`` lands on an earlier
    keyframe or overshoots/fails silently by falling back to sequential grabs.
    """
    if cv2_module is None:
        import cv2 as cv2_module

    target = max(0, int(target_frame))
    if target == 0:
        return True

    def _advance_one() -> bool:
        grab_fn = getattr(cap, "grab", None)
        if callable(grab_fn):
            return bool(grab_fn())
        ok_read, _ = cap.read()
        return bool(ok_read)

    try:
        ok = bool(cap.set(cv2_module.CAP_PROP_POS_FRAMES, float(target)))
        actual = int(round(safe_float(cap.get(cv2_module.CAP_PROP_POS_FRAMES), 0.0)))
        if ok and actual == target:
            return True
        if ok and 0 <= actual < target:
            for _ in range(target - actual):
                if not _advance_one():
                    return False
            return True
        # Seek failed or overshot: reset to 0 and advance sequentially.
        cap.set(cv2_module.CAP_PROP_POS_FRAMES, 0.0)
        for _ in range(target):
            if not _advance_one():
                return False
        return True
    except Exception as exc:
        logger.debug(
            "Accurate VideoCapture seek to frame %d failed: %s",
            target,
            exc,
            exc_info=True,
        )
        return False
