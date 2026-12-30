from __future__ import annotations

from collections import OrderedDict, deque
import threading
from typing import Any, Generic, Hashable, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class ThreadSafeLRUCache(Generic[K, V]):
    """A thread-safe Least Recently Used (LRU) cache with bounded capacity.

    When the cache exceeds ``max_size``, the least recently used entry is evicted.

    Example:
        >>> cache = ThreadSafeLRUCache(max_size=100)
        >>> cache.put("key1", "value1")
        >>> value = cache.get("key1")
        >>> if cache.contains("key2"):
        ...     value2 = cache.get("key2")
    """

    def __init__(self, max_size: int = 30) -> None:
        """Initialize the cache with a positive maximum number of entries."""
        resolved_max_size = int(max_size)
        if resolved_max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size!r}.")
        self.max_size: int = resolved_max_size
        self.cache_dict: OrderedDict[K, V] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: K) -> V | None:
        """Retrieve a value from the cache, marking it most recently used."""
        with self.lock:
            if key not in self.cache_dict:
                return None
            self.cache_dict.move_to_end(key)
            return self.cache_dict[key]

    def put(self, key: K, value: V) -> None:
        """Insert or update a value, evicting the oldest entry if over capacity."""
        with self.lock:
            self.cache_dict[key] = value
            self.cache_dict.move_to_end(key)
            if len(self.cache_dict) > self.max_size:
                self.cache_dict.popitem(last=False)

    def contains(self, key: K) -> bool:
        """Return True if ``key`` is currently stored in the cache."""
        with self.lock:
            return key in self.cache_dict

    def clear(self) -> None:
        """Remove all entries from the cache."""
        with self.lock:
            self.cache_dict.clear()

    def __len__(self) -> int:
        with self.lock:
            return len(self.cache_dict)

    def __contains__(self, key: object) -> bool:
        with self.lock:
            return key in self.cache_dict


class BboxCache:
    """Thread-safe LRU cache storing a bounded history of bounding boxes per key."""

    def __init__(self, max_size: int = 100) -> None:
        self.cache: ThreadSafeLRUCache[Any, deque[Any]] = ThreadSafeLRUCache(
            max_size=max_size
        )

    def add_bbox(self, key: Any, bbox: Any) -> None:
        """Append a bounding box ``(x1, y1, x2, y2)`` to ``key``'s bounded history.

        Updates LRU recency for ``key`` and evicts the least recently used key
        when the number of tracked keys exceeds ``self.cache.max_size``.
        """
        with self.cache.lock:
            bbox_queue = self.cache.cache_dict.get(key)
            if bbox_queue is None:
                bbox_queue = deque(maxlen=self.cache.max_size)
                self.cache.cache_dict[key] = bbox_queue
            bbox_queue.append(bbox)
            self.cache.cache_dict.move_to_end(key)
            if len(self.cache.cache_dict) > self.cache.max_size:
                self.cache.cache_dict.popitem(last=False)

    def get_bboxes(self, key: Any) -> list[Any]:
        """Return all cached bounding boxes for ``key`` as a list."""
        with self.cache.lock:
            bbox_queue = self.cache.cache_dict.get(key)
            if bbox_queue is None:
                return []
            self.cache.cache_dict.move_to_end(key)
            return list(bbox_queue)

    def contains_key(self, key: Any) -> bool:
        """Return True if ``key`` exists in the cache."""
        return self.cache.contains(key)

    def get_most_recent_bbox(self, key: Any) -> Any | None:
        """Return the most recently recorded bounding box for ``key``, or None."""
        with self.cache.lock:
            bbox_queue = self.cache.cache_dict.get(key)
            if not bbox_queue:
                return None
            self.cache.cache_dict.move_to_end(key)
            return bbox_queue[-1]

    def clear(self) -> None:
        """Remove all cached bounding-box histories."""
        self.cache.clear()
