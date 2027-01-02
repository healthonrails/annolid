from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import logging
import threading
from typing import Callable, Generic, Iterable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")
K = TypeVar("K")


def _is_null_tile(tile: object) -> bool:
    if tile is None:
        return True
    is_null_fn = getattr(tile, "isNull", None)
    if callable(is_null_fn):
        try:
            return bool(is_null_fn())
        except Exception:
            return False
    return False


@dataclass(frozen=True)
class TileRenderPlan(Generic[K]):
    visible_keys: tuple[K, ...] = ()
    prefetch_keys: tuple[K, ...] = ()
    stale_keys: tuple[K, ...] = ()


@dataclass
class TileSchedulerStats:
    visible_requests: int = 0
    prefetch_requests: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    loads_started: int = 0
    loads_completed: int = 0
    stale_skips: int = 0
    outstanding_requests: int = 0


class TileRequestScheduler:
    def __init__(
        self,
        *,
        cache_get: Callable[[K], T | None],
        cache_put: Callable[[K, T], None],
        load_tile: Callable[[K], T],
        async_load: bool = False,
        max_workers: int = 1,
    ) -> None:
        self._cache_get = cache_get
        self._cache_put = cache_put
        self._load_tile = load_tile
        self._async_load = bool(async_load)
        self._generation = 0
        self._reset_generation = 0
        self._shutdown = False
        self._pending: dict[K, tuple[int, Future[T]]] = {}
        self._completed: dict[K, tuple[int, T]] = {}
        self._lock = threading.Lock()
        self._stats = TileSchedulerStats()
        self._executor = (
            ThreadPoolExecutor(
                max_workers=max(1, int(max_workers)),
                thread_name_prefix="annolid_tile",
            )
            if self._async_load
            else None
        )

    def reset(self) -> None:
        with self._lock:
            self._generation += 1
            self._reset_generation = self._generation
            pending_futures = [
                future for _key, (_generation, future) in self._pending.items()
            ]
            self._pending.clear()
            self._completed.clear()
            self._stats = TileSchedulerStats()
        for future in pending_futures:
            future.cancel()

    def has_undrained_work(self) -> bool:
        with self._lock:
            return bool(self._pending or self._completed)

    def stats(self) -> TileSchedulerStats:
        with self._lock:
            stats = TileSchedulerStats(**self._stats.__dict__)
            stats.outstanding_requests = len(self._pending)
        stats.cache_misses = max(
            0,
            int(stats.visible_requests)
            + int(stats.prefetch_requests)
            - int(stats.cache_hits),
        )
        return stats

    def begin_generation(self) -> int:
        with self._lock:
            self._generation += 1
            return self._generation

    def schedule(
        self,
        visible_keys: Iterable[K],
        *,
        prefetch_keys: Iterable[K] = (),
        prime_keys: Iterable[K] = (),
        skip_load_keys: Iterable[K] = (),
    ) -> dict[K, T]:
        with self._lock:
            if self._shutdown:
                return {}
            # Prune any pre-reset completed entries so _completed stays bounded.
            stale_completed = [
                key
                for key, (gen, _tile) in self._completed.items()
                if gen < self._reset_generation
            ]
            for key in stale_completed:
                self._completed.pop(key, None)
            if stale_completed:
                self._stats.stale_skips += len(stale_completed)
        generation = self.begin_generation()
        visible_keys = tuple(visible_keys)
        prefetch_keys = tuple(prefetch_keys)
        prime_set = set(prime_keys)
        skip_load_set = set(skip_load_keys)
        self._cancel_stale_pending(set(visible_keys) | set(prefetch_keys))
        ready: dict[K, T] = {}
        for key in visible_keys:
            result = self._resolve_key(
                key,
                generation=generation,
                prefetch=False,
                force_sync=key in prime_set,
                skip_load=key in skip_load_set,
            )
            if result is not None:
                ready[key] = result
        for key in prefetch_keys:
            self._resolve_key(
                key,
                generation=generation,
                prefetch=True,
                force_sync=False,
                skip_load=key in skip_load_set,
            )
        return ready

    def take_completed(self) -> dict[K, T]:
        ready: dict[K, T] = {}
        with self._lock:
            current_generation = self._generation
            reset_generation = self._reset_generation
            items = list(self._completed.items())
            self._completed.clear()
        stale_count = 0
        for key, (generation, tile) in items:
            if generation < reset_generation or _is_null_tile(tile):
                stale_count += 1
                continue
            self._cache_put(key, tile)
            if generation == current_generation:
                ready[key] = tile
            else:
                stale_count += 1
        if stale_count:
            with self._lock:
                self._stats.stale_skips += stale_count
        return ready

    def shutdown(self) -> None:
        with self._lock:
            self._shutdown = True
            executor = self._executor
            self._executor = None
        self.reset()
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def _cancel_stale_pending(self, active_keys: set[K]) -> None:
        with self._lock:
            candidates = [
                (key, future)
                for key, (_generation, future) in self._pending.items()
                if key not in active_keys
            ]
        cancelled: list[tuple[K, Future[T]]] = []
        for key, future in candidates:
            if future.cancel():
                cancelled.append((key, future))
        if cancelled:
            with self._lock:
                for key, future in cancelled:
                    pending = self._pending.get(key)
                    if pending is not None and pending[1] is future:
                        self._pending.pop(key, None)
                    self._stats.stale_skips += 1

    def _resolve_key(
        self,
        key: K,
        *,
        generation: int,
        prefetch: bool,
        force_sync: bool,
        skip_load: bool = False,
    ) -> T | None:
        cached = self._cache_get(key)
        completed_tile: T | None = None
        has_completed = False
        with self._lock:
            if self._shutdown:
                return None
            if prefetch:
                self._stats.prefetch_requests += 1
            else:
                self._stats.visible_requests += 1
            if cached is not None and not _is_null_tile(cached):
                self._stats.cache_hits += 1
                return cached
            completed_entry = self._completed.pop(key, None)
            if completed_entry is not None:
                comp_generation, comp_tile = completed_entry
                if comp_generation >= self._reset_generation and not _is_null_tile(
                    comp_tile
                ):
                    self._stats.cache_hits += 1
                    completed_tile = comp_tile
                    has_completed = True
                else:
                    self._stats.stale_skips += 1
            if not has_completed:
                if skip_load:
                    return None
                pending_entry = self._pending.get(key)
                if pending_entry is not None:
                    # Keep an in-flight tile eligible for the latest viewport generation
                    # so panning doesn't drop a tile that is still visible when it completes.
                    self._pending[key] = (generation, pending_entry[1])
                    return None
        if has_completed:
            self._cache_put(key, completed_tile)  # type: ignore[arg-type]
            return completed_tile
        if not self._async_load or force_sync or self._executor is None:
            with self._lock:
                if self._shutdown:
                    return None
                self._stats.loads_started += 1
            try:
                tile = self._load_tile(key)
            except Exception:
                logger.debug("Synchronous tile load failed for %r", key, exc_info=True)
                return None
            with self._lock:
                if generation < self._reset_generation or self._shutdown:
                    self._stats.stale_skips += 1
                    return None
                if _is_null_tile(tile):
                    return None
                self._stats.loads_completed += 1
                is_current = generation == self._generation
            self._cache_put(key, tile)
            if not is_current:
                with self._lock:
                    self._stats.stale_skips += 1
                return None
            return tile
        with self._lock:
            if self._shutdown or self._executor is None:
                return None
            self._stats.loads_started += 1
            future = self._executor.submit(self._load_tile, key)
            self._pending[key] = (generation, future)

        def _on_done(
            done: Future[T], *, tile_key: K = key, tile_generation: int = generation
        ) -> None:
            cancelled = done.cancelled()
            tile: T | None = None
            has_tile = False
            if not cancelled:
                try:
                    tile = done.result()
                    has_tile = not _is_null_tile(tile)
                except Exception:
                    logger.debug(
                        "Async tile load failed for %r", tile_key, exc_info=True
                    )
                    has_tile = False
            with self._lock:
                pending = self._pending.get(tile_key)
                if pending is not None and pending[1] is done:
                    effective_generation = pending[0]
                    self._pending.pop(tile_key, None)
                else:
                    effective_generation = tile_generation
                if effective_generation < self._reset_generation or self._shutdown:
                    self._stats.stale_skips += 1
                    return
                if cancelled or not has_tile:
                    return
                self._stats.loads_completed += 1
                self._completed[tile_key] = (effective_generation, tile)  # type: ignore[assignment]

        future.add_done_callback(_on_done)
        return None
