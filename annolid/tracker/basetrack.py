"""Base track lifecycle model and state enumeration for multi-object trackers."""

from __future__ import annotations

from collections import OrderedDict
from enum import IntEnum
import threading
from typing import Any

import numpy as np

__all__ = ["BaseTrack", "TrackIdGenerator", "TrackState"]


class TrackState(IntEnum):
    """Lifecycle states for multi-object tracks."""

    New = 0
    Tracked = 1
    Lost = 2
    LongLost = 3
    Removed = 4


class TrackIdGenerator:
    """Thread-safe, per-tracker monotonic track ID allocator."""

    def __init__(self, start: int = 0) -> None:
        self._count = int(start)
        self._lock = threading.Lock()

    def next_id(self) -> int:
        with self._lock:
            self._count += 1
            return self._count

    def reset(self, value: int = 0) -> None:
        with self._lock:
            self._count = int(value)


class BaseTrack:
    """Base class defining shared identity counters and lifecycle transitions."""

    _count: int = 0
    _count_lock = threading.Lock()

    track_id: int = 0
    is_activated: bool = False
    state: TrackState = TrackState.New
    curr_feature: Any = None
    score: float = 0.0
    start_frame: int = 0
    frame_id: int = 0
    time_since_update: int = 0
    location: tuple[float, float] = (float(np.inf), float(np.inf))

    def __init__(self) -> None:
        self.history: OrderedDict[Any, Any] = OrderedDict()
        self.features: Any = []
        self.curr_feature: Any = None
        self.track_id = 0
        self.is_activated = False
        self.state = TrackState.New
        self.score = 0.0
        self.start_frame = 0
        self.frame_id = 0
        self.time_since_update = 0
        self.location = (float(np.inf), float(np.inf))

    @property
    def end_frame(self) -> int:
        """Frame index of the most recent observation."""
        return self.frame_id

    @staticmethod
    def next_id() -> int:
        """Return the next monotonically increasing global track identifier."""
        with BaseTrack._count_lock:
            BaseTrack._count += 1
            return BaseTrack._count

    @staticmethod
    def clear_count() -> None:
        """Reset the global track ID counter back to zero."""
        with BaseTrack._count_lock:
            BaseTrack._count = 0

    def activate(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError

    def predict(self) -> None:
        raise NotImplementedError

    def update(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError

    def mark_lost(self) -> None:
        self.state = TrackState.Lost

    def mark_long_lost(self) -> None:
        self.state = TrackState.LongLost

    def mark_removed(self) -> None:
        self.state = TrackState.Removed
