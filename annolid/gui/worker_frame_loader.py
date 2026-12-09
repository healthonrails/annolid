"""Asynchronous video frame loader and LRU cache worker thread."""

from __future__ import annotations

from collections import OrderedDict, deque
import os
import threading
from threading import Lock
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from qtpy import QtCore, QtGui

from annolid.core.media.video import FrameLoadCancelled
from annolid.utils.logger import logger


def _convert_frame_to_qimage(frame: np.ndarray) -> QtGui.QImage:
    """Delegate to annolid.gui.workers._array_to_qimage to honor facade overrides."""
    import annolid.gui.workers as workers_mod

    return workers_mod._array_to_qimage(frame)


class LoadFrameThread(QtCore.QObject):
    """
    Worker for loading video frames with FIFO playback ordering,
    memory-bounded LRU caching, generation-guarded video switching,
    and preemptible idle lookahead prefetching.
    """

    res_frame = QtCore.Signal(int, QtGui.QImage)
    res_frame_sequenced = QtCore.Signal(int, QtGui.QImage, int, int)
    frame_error = QtCore.Signal(int, str)
    frame_error_sequenced = QtCore.Signal(int, str, int, int)
    seek_progress = QtCore.Signal(int, int, int)
    process = QtCore.Signal()
    _prefetch_process = QtCore.Signal()
    _release_retired_signal = QtCore.Signal()

    _DEFAULT_CACHE_MAX_ENTRIES = 32
    _DEFAULT_CACHE_MAX_BYTES = 64 * 1024 * 1024
    _MIN_CACHE_ENTRIES = 1
    _DEFAULT_PREFETCH_AHEAD = 3
    _SCRUB_MAX_FORWARD_GRAB_SKIP = 48

    @classmethod
    def _resolve_default_cache_bytes(cls) -> int:
        raw = os.environ.get("ANNOLID_FRAME_CACHE_MB", "").strip()
        if not raw:
            return cls._DEFAULT_CACHE_MAX_BYTES
        try:
            mb = float(raw)
        except ValueError:
            return cls._DEFAULT_CACHE_MAX_BYTES
        if mb <= 0:
            return cls._DEFAULT_CACHE_MAX_BYTES
        clamped_mb = max(4.0, min(mb, 1024.0))
        return int(clamped_mb * 1024 * 1024)

    def __init__(
        self,
        parent=None,
        *,
        cache_size: int = _DEFAULT_CACHE_MAX_ENTRIES,
        max_cache_bytes: Optional[int] = None,
        prefetch_enabled: bool = True,
        prefetch_ahead: int = _DEFAULT_PREFETCH_AHEAD,
    ):
        """Initialize the frame loader while maintaining original interface."""
        super().__init__(parent)

        # Cross-thread synchronization for queue/cache state.
        self.working_lock = Lock()
        self._video_loader = None

        # Bounded pending demand queue: FIFO for sequential playback,
        # cleared to latest-only for non-sequential scrubbing/jumps.
        self.frame_queue = deque(maxlen=4)
        # Memory-bounded LRU cache for recently decoded frames.
        self._frame_cache: "OrderedDict[int, QtGui.QImage]" = OrderedDict()
        self._timestamp_cache: Dict[int, Optional[float]] = {}
        self._cache_size = max(1, int(cache_size))
        resolved_bytes = (
            self._resolve_default_cache_bytes()
            if max_cache_bytes is None
            else int(max_cache_bytes)
        )
        self._max_cache_bytes = max(1, resolved_bytes)
        self._cache_bytes = 0
        self._last_frame = None  # Keep last frame for error recovery
        self._last_frame_bytes = 0
        self._shutting_down = False
        self._is_processing = False
        self._process_scheduled = False
        self._active_frame_number: Optional[int] = None
        self._active_request_seq = 0
        self._active_generation = -1
        self._generation = 0
        self._scrubbing = False
        self._request_seq = 0
        self._last_emitted_seq = 0
        self._queued_frame_seqs: Dict[int, int] = {}
        self._sync_emit_local = threading.local()
        self._last_async_emit_tokens: "OrderedDict[int, Tuple[int, int]]" = (
            OrderedDict()
        )
        self._last_async_error_tokens: "OrderedDict[int, Tuple[int, int]]" = (
            OrderedDict()
        )

        # Idle lookahead prefetch state (always preempted by demand requests).
        self._prefetch_enabled = bool(prefetch_enabled)
        self._prefetch_ahead = max(0, int(prefetch_ahead))
        self._prefetch_queue: deque[int] = deque()
        self._prefetch_scheduled = False
        self._last_requested_frame: Optional[int] = None
        self._last_request_step: int = 1
        self._retired_loaders: List[Any] = []

        # Ensure frame processing runs on the worker thread event loop.
        self.process.connect(self._optimized_load, type=QtCore.Qt.QueuedConnection)
        self._prefetch_process.connect(
            self._run_prefetch_step, type=QtCore.Qt.QueuedConnection
        )
        self._release_retired_signal.connect(
            self._release_retired_loaders, type=QtCore.Qt.QueuedConnection
        )

    @staticmethod
    def _record_frame_token_locked(
        mapping: "OrderedDict[int, Tuple[int, int]]",
        frame_number: int,
        token: Tuple[int, int],
    ) -> None:
        key = int(frame_number)
        mapping[key] = token
        mapping.move_to_end(key)
        while len(mapping) > 256:
            mapping.popitem(last=False)

    @property
    def current_generation(self) -> int:
        with self.working_lock:
            return int(self._generation)

    def current_sync_emit_token(self) -> Optional[Tuple[int, int]]:
        return getattr(self._sync_emit_local, "token", None)

    def latest_async_emit_token(
        self, frame_number: int, *, for_error: bool = False
    ) -> Optional[Tuple[int, int]]:
        try:
            key = int(frame_number)
        except (TypeError, ValueError):
            return None
        with self.working_lock:
            mapping = (
                self._last_async_error_tokens
                if for_error
                else self._last_async_emit_tokens
            )
            return mapping.get(key)

    @property
    def video_loader(self):
        return self._video_loader

    @video_loader.setter
    def video_loader(self, loader) -> None:
        self.set_video_loader(loader, release_previous=False)

    def set_video_loader(self, loader, *, release_previous: bool = False) -> None:
        """Attach a new video loader and invalidate stale queue/cache state."""
        should_release_retired = False
        with self.working_lock:
            if loader is self._video_loader:
                return
            previous_loader = self._video_loader
            self._video_loader = loader
            self._generation += 1
            self._scrubbing = False
            self._request_seq = 0
            self._last_emitted_seq = 0
            self._active_request_seq = 0
            self._active_generation = -1
            self._queued_frame_seqs.clear()
            self.frame_queue.clear()
            self._prefetch_queue.clear()
            self._frame_cache.clear()
            self._timestamp_cache.clear()
            self._cache_bytes = 0
            self._last_frame = None
            self._last_frame_bytes = 0
            self._last_requested_frame = None
            self._last_request_step = 1
            if (
                release_previous
                and previous_loader is not None
                and hasattr(previous_loader, "release")
            ):
                self._retired_loaders.append(previous_loader)
                should_release_retired = True
        if should_release_retired:
            worker_thread = self.thread()
            if (
                worker_thread is not None
                and worker_thread != QtCore.QThread.currentThread()
                and worker_thread.isRunning()
            ):
                self._release_retired_signal.emit()
            else:
                self._release_retired_loaders()

    def swap_video_loader(
        self, loader, *, release_previous: bool = True
    ) -> Optional[int]:
        """Hot-swap onto a frame-identical seek proxy without blocking the UI thread.

        Preserves already-cached frames, cancels any slow in-flight linear seek on
        the previous reader, immediately re-queues an interrupted demand frame onto
        the new reader, and releases the retired reader on the worker thread.
        """
        interrupted_frame: Optional[int] = None
        should_trigger_process = False
        should_release_retired = False
        with self.working_lock:
            if self._shutting_down or loader is self._video_loader:
                return None
            previous_loader = self._video_loader
            if (
                self._is_processing
                and self._active_frame_number is not None
                and self._active_request_seq > 0
                and self._active_generation == self._generation
            ):
                interrupted_frame = int(self._active_frame_number)
            self._video_loader = loader
            self._generation += 1
            self._prefetch_queue.clear()
            if (
                release_previous
                and previous_loader is not None
                and hasattr(previous_loader, "release")
            ):
                self._retired_loaders.append(previous_loader)
                should_release_retired = True
            if interrupted_frame is not None and not self.frame_queue:
                self._request_seq += 1
                self.frame_queue.append(interrupted_frame)
                self._queued_frame_seqs[interrupted_frame] = self._request_seq
                if not self._is_processing and not self._process_scheduled:
                    self._process_scheduled = True
                    should_trigger_process = True

        if should_trigger_process:
            self.process.emit()
        if should_release_retired:
            self._release_retired_signal.emit()
        return interrupted_frame

    @QtCore.Slot()
    def _release_retired_loaders(self) -> None:
        with self.working_lock:
            retired = list(self._retired_loaders)
            self._retired_loaders.clear()
        for old_loader in retired:
            try:
                if hasattr(old_loader, "release"):
                    old_loader.release()
            except Exception:
                logger.debug(
                    "Failed to release retired video loader after proxy swap.",
                    exc_info=True,
                )

    def set_cache_limits(
        self,
        *,
        max_entries: Optional[int] = None,
        max_bytes: Optional[int] = None,
    ) -> None:
        """Update cache entry/byte limits and evict immediately if over budget."""
        with self.working_lock:
            if max_entries is not None:
                self._cache_size = max(1, int(max_entries))
            if max_bytes is not None:
                self._max_cache_bytes = max(1, int(max_bytes))
            self._evict_cache_locked()

    def trim_cache(self, *, keep_entries: int = 1) -> None:
        """Reclaim cached frame memory while keeping the `keep_entries` newest frames."""
        target = max(0, int(keep_entries))
        with self.working_lock:
            self._prefetch_queue.clear()
            while len(self._frame_cache) > target:
                evicted_key, evicted_img = self._frame_cache.popitem(last=False)
                self._timestamp_cache.pop(evicted_key, None)
                self._cache_bytes = max(
                    0, self._cache_bytes - self._qimage_byte_size(evicted_img)
                )
            if target == 0:
                self._last_frame = None
                self._last_frame_bytes = 0
                self._cache_bytes = 0
            elif self._frame_cache:
                newest = next(reversed(self._frame_cache.values()))
                self._last_frame = newest
                self._last_frame_bytes = self._qimage_byte_size(newest)

    def set_scrubbing(self, active: bool) -> None:
        """Toggle interactive slider-scrubbing mode to prioritize demand seeks over prefetch."""
        flag = bool(active)
        with self.working_lock:
            self._scrubbing = flag
            if flag:
                self._prefetch_queue.clear()

    def clear_cache(self) -> None:
        """Clear cached frames and cancel pending prefetch work."""
        with self.working_lock:
            self._generation += 1
            self._request_seq = 0
            self._last_emitted_seq = 0
            self._active_request_seq = 0
            self._active_generation = -1
            self._queued_frame_seqs.clear()
            self._frame_cache.clear()
            self._timestamp_cache.clear()
            self._cache_bytes = 0
            self._prefetch_queue.clear()
            self._last_frame = None
            self._last_frame_bytes = 0

    def get_cached_frame(self, frame_number: int) -> Optional[QtGui.QImage]:
        """Return a cached QImage for `frame_number` without blocking on decode."""
        try:
            key = int(frame_number)
        except (TypeError, ValueError):
            return None
        with self.working_lock:
            cached = self._frame_cache.get(key)
            if cached is not None:
                self._frame_cache.move_to_end(key)
            return cached

    def get_cached_timestamp(self, frame_number: int) -> Optional[float]:
        """Return cached timestamp (ms) for `frame_number` if decoded."""
        try:
            key = int(frame_number)
        except (TypeError, ValueError):
            return None
        with self.working_lock:
            return self._timestamp_cache.get(key)

    @staticmethod
    def _qimage_byte_size(qimage: QtGui.QImage) -> int:
        if qimage is None:
            return 0
        if hasattr(qimage, "sizeInBytes"):
            try:
                return max(0, int(qimage.sizeInBytes()))
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass
        if hasattr(qimage, "byteCount"):
            try:
                return max(0, int(qimage.byteCount()))
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass
        try:
            return max(0, int(qimage.width()) * int(qimage.height()) * 4)
        except Exception:
            return 0

    def _evict_cache_locked(self) -> None:
        """Evict oldest cached frames until within entry-count and byte budgets."""
        max_entries = max(1, int(self._cache_size))
        min_entries = min(self._MIN_CACHE_ENTRIES, max_entries)
        while len(self._frame_cache) > max_entries or (
            self._cache_bytes > self._max_cache_bytes
            and len(self._frame_cache) > min_entries
        ):
            evicted_key, evicted_img = self._frame_cache.popitem(last=False)
            self._timestamp_cache.pop(evicted_key, None)
            self._cache_bytes = max(
                0, self._cache_bytes - self._qimage_byte_size(evicted_img)
            )
        if not self._frame_cache:
            self._cache_bytes = 0
        elif (
            self._last_frame is not None
            and self._last_frame_bytes * 2 > self._max_cache_bytes
            and self._last_frame not in self._frame_cache.values()
        ):
            # Avoid pinning an evicted oversized frame outside the byte budget.
            newest = next(reversed(self._frame_cache.values()))
            self._last_frame = newest
            self._last_frame_bytes = self._qimage_byte_size(newest)

    def _update_cache_locked(
        self,
        frame_number: int,
        qimage: QtGui.QImage,
        timestamp_ms: Optional[float] = None,
    ) -> None:
        """Update LRU frame cache while enforcing entry-count and byte budgets."""
        key = int(frame_number)
        existing = self._frame_cache.get(key)
        if existing is not None:
            self._cache_bytes = max(
                0, self._cache_bytes - self._qimage_byte_size(existing)
            )
        frame_bytes = self._qimage_byte_size(qimage)
        self._frame_cache[key] = qimage
        self._frame_cache.move_to_end(key)
        self._timestamp_cache[key] = timestamp_ms
        self._cache_bytes += frame_bytes
        if frame_bytes > 0:
            self._last_frame_bytes = frame_bytes
        self._evict_cache_locked()

    def _update_cache(
        self,
        frame_number: int,
        qimage: QtGui.QImage,
        timestamp_ms: Optional[float] = None,
    ):
        """Update frame cache with size and memory-budget management."""
        with self.working_lock:
            self._update_cache_locked(frame_number, qimage, timestamp_ms=timestamp_ms)

    def _enqueue_prefetch_locked(self, base_frame: int) -> bool:
        """Queue idle lookahead frames in the current navigation direction.

        Caller must hold `self.working_lock`. Returns True if `_prefetch_process`
        should be emitted outside the lock.
        """
        if (
            not self._prefetch_enabled
            or self._prefetch_ahead <= 0
            or self._scrubbing
            or self._shutting_down
            or self._video_loader is None
        ):
            return False
        total_frames_fn = getattr(self._video_loader, "total_frames", None)
        if not callable(total_frames_fn):
            return False
        try:
            total_frames = int(total_frames_fn())
        except Exception:
            return False
        if total_frames <= 1:
            return False

        max_entries = max(1, int(self._cache_size))
        affordable_prefetch_slots = max_entries - 1
        if self._last_frame_bytes > 0:
            affordable_total = self._max_cache_bytes // self._last_frame_bytes
            affordable_prefetch_slots = min(
                affordable_prefetch_slots, max(0, affordable_total - 1)
            )
        if affordable_prefetch_slots <= 0:
            # Avoid prefetching when a single frame leaves no room without
            # immediately evicting the currently displayed frame.
            self._prefetch_queue.clear()
            return False

        step = int(self._last_request_step or 1)
        if step == 0:
            step = 1
        if step < 0:
            stats_fn = getattr(self._video_loader, "keyframe_seek_stats", None)
            if callable(stats_fn):
                try:
                    stats = stats_fn()
                    if isinstance(stats, dict) and stats.get("is_sparse"):
                        # Avoid flushing sparse-keyframe captures back to frame 0
                        # during idle backward prefetch.
                        self._prefetch_queue.clear()
                        return False
                except Exception as exc:
                    logger.debug(
                        "Failed reading video loader keyframe seek stats: %s", exc
                    )
        max_steps = self._prefetch_ahead if step > 0 else min(1, self._prefetch_ahead)
        max_steps = min(max_steps, affordable_prefetch_slots)

        self._prefetch_queue.clear()
        for offset in range(1, max_steps + 1):
            candidate = int(base_frame) + (step * offset)
            if candidate < 0 or candidate >= total_frames:
                break
            if candidate in self._frame_cache:
                continue
            self._prefetch_queue.append(candidate)

        if self._prefetch_queue and not self._prefetch_scheduled:
            self._prefetch_scheduled = True
            return True
        return False

    def _decode_frame_from_loader(
        self,
        video_loader,
        frame_number: int,
        *,
        scrubbing: bool = False,
        should_cancel: Optional[Callable[[], bool]] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[QtGui.QImage, Optional[float]]:
        kwargs: Dict[str, Any] = {}
        if scrubbing:
            kwargs["max_forward_grab_skip"] = self._SCRUB_MAX_FORWARD_GRAB_SKIP
        if should_cancel is not None:
            kwargs["should_cancel"] = should_cancel
        if progress_callback is not None:
            kwargs["progress_callback"] = progress_callback

        if kwargs:
            try:
                frame = video_loader.load_frame(frame_number, **kwargs)
            except TypeError as exc:
                msg = str(exc)
                if not any(
                    key in msg
                    for key in (
                        "max_forward_grab_skip",
                        "should_cancel",
                        "progress_callback",
                        "unexpected keyword argument",
                    )
                ):
                    raise
                if scrubbing:
                    try:
                        frame = video_loader.load_frame(
                            frame_number,
                            max_forward_grab_skip=self._SCRUB_MAX_FORWARD_GRAB_SKIP,
                        )
                    except TypeError as exc2:
                        if "max_forward_grab_skip" not in str(exc2):
                            raise
                        frame = video_loader.load_frame(frame_number)
                else:
                    frame = video_loader.load_frame(frame_number)
        else:
            frame = video_loader.load_frame(frame_number)
        timestamp_ms = None
        get_ts = getattr(video_loader, "get_time_stamp", None)
        if callable(get_ts):
            try:
                timestamp_ms = get_ts()
            except Exception:
                timestamp_ms = None
        qimage = _convert_frame_to_qimage(frame)
        return qimage, timestamp_ms

    @QtCore.Slot()
    def _optimized_load(self):
        """Decode the next pending demand frame with FIFO playback ordering."""
        with self.working_lock:
            self._process_scheduled = False
            if self._shutting_down or not self.frame_queue:
                return
            frame_number = int(self.frame_queue.popleft())
            request_seq = int(
                self._queued_frame_seqs.pop(frame_number, self._request_seq)
            )
            video_loader = self._video_loader
            generation = self._generation
            scrubbing = bool(self._scrubbing)
            self._is_processing = True
            self._active_frame_number = frame_number
            self._active_request_seq = request_seq
            self._active_generation = generation

        decoded_ok = False
        try:
            should_emit_cached = False
            emit_seq_cached = request_seq
            with self.working_lock:
                cached_frame = self._frame_cache.get(frame_number)
                if cached_frame is not None:
                    self._frame_cache.move_to_end(frame_number)
                    effective_seq = max(request_seq, self._active_request_seq)
                    if effective_seq >= self._last_emitted_seq:
                        self._last_emitted_seq = effective_seq
                        emit_seq_cached = effective_seq
                        self._record_frame_token_locked(
                            self._last_async_emit_tokens,
                            frame_number,
                            (generation, effective_seq),
                        )
                        should_emit_cached = True

            if cached_frame is not None:
                decoded_ok = True
                if should_emit_cached:
                    self.res_frame.emit(frame_number, cached_frame)
                    self.res_frame_sequenced.emit(
                        frame_number, cached_frame, generation, emit_seq_cached
                    )
            elif video_loader is None:
                logger.debug(
                    "Skipping frame %s load: no active video loader.", frame_number
                )
            else:
                decode_started_ts = time.perf_counter()

                def _should_cancel_demand() -> bool:
                    with self.working_lock:
                        if self._shutting_down or generation != self._generation:
                            return True
                        if self.frame_queue:
                            return True
                        effective = max(request_seq, self._active_request_seq)
                        return self._last_emitted_seq > effective

                def _report_seek_progress(cur_frame: int, target_frame: int) -> None:
                    elapsed_ms = int((time.perf_counter() - decode_started_ts) * 1000.0)
                    if elapsed_ms < 200:
                        return
                    if _should_cancel_demand():
                        return
                    self.seek_progress.emit(
                        int(target_frame), int(cur_frame), int(elapsed_ms)
                    )

                qimage, timestamp_ms = self._decode_frame_from_loader(
                    video_loader,
                    frame_number,
                    scrubbing=scrubbing,
                    should_cancel=_should_cancel_demand,
                    progress_callback=_report_seek_progress,
                )
                should_emit = False
                emit_seq = request_seq
                with self.working_lock:
                    if not self._shutting_down and generation == self._generation:
                        self._update_cache_locked(
                            frame_number, qimage, timestamp_ms=timestamp_ms
                        )
                        self._last_frame = qimage
                        decoded_ok = True
                        effective_seq = max(request_seq, self._active_request_seq)
                        if effective_seq >= self._last_emitted_seq:
                            self._last_emitted_seq = effective_seq
                            emit_seq = effective_seq
                            self._record_frame_token_locked(
                                self._last_async_emit_tokens,
                                frame_number,
                                (generation, effective_seq),
                            )
                            should_emit = True
                if should_emit:
                    self.res_frame.emit(frame_number, qimage)
                    self.res_frame_sequenced.emit(
                        frame_number, qimage, generation, emit_seq
                    )

        except FrameLoadCancelled:
            logger.debug(
                "Cancelled superseded or shutting-down seek for frame %s.",
                frame_number,
            )
        except KeyError as e:
            if not self._shutting_down:
                logger.error(f"Error loading frame {frame_number}: {e}")
                self._handle_error(
                    frame_number,
                    str(e),
                    generation=generation,
                    request_seq=request_seq,
                )
        except Exception as e:
            if not self._shutting_down:
                logger.error(f"Unexpected error loading frame {frame_number}: {e}")
                self._handle_error(
                    frame_number,
                    str(e),
                    generation=generation,
                    request_seq=request_seq,
                )
        finally:
            trigger_next = False
            trigger_prefetch = False
            with self.working_lock:
                self._active_frame_number = None
                self._active_request_seq = 0
                self._active_generation = -1
                self._is_processing = False
                has_more = bool(self.frame_queue) and not self._shutting_down
                if has_more and not self._process_scheduled:
                    self._process_scheduled = True
                    trigger_next = True
                elif (
                    not has_more
                    and not self._shutting_down
                    and decoded_ok
                    and generation == self._generation
                ):
                    trigger_prefetch = self._enqueue_prefetch_locked(frame_number)

            if trigger_next:
                self.process.emit()
            elif trigger_prefetch:
                self._prefetch_process.emit()

    @QtCore.Slot()
    def _run_prefetch_step(self) -> None:
        """Decode at most one lookahead frame while idle; yield to demand requests."""
        with self.working_lock:
            self._prefetch_scheduled = False
            if (
                self._shutting_down
                or self._is_processing
                or self.frame_queue
                or not self._prefetch_queue
            ):
                return
            target_frame = None
            while self._prefetch_queue:
                candidate = int(self._prefetch_queue.popleft())
                if candidate not in self._frame_cache:
                    target_frame = candidate
                    break
            if target_frame is None:
                return
            video_loader = self._video_loader
            generation = self._generation
            if video_loader is None:
                return
            self._is_processing = True
            self._active_frame_number = target_frame
            self._active_request_seq = 0
            self._active_generation = generation

        try:

            def _should_cancel_prefetch() -> bool:
                with self.working_lock:
                    return bool(
                        self._shutting_down
                        or generation != self._generation
                        or self.frame_queue
                        or self._scrubbing
                    )

            qimage, timestamp_ms = self._decode_frame_from_loader(
                video_loader,
                target_frame,
                should_cancel=_should_cancel_prefetch,
            )
            with self.working_lock:
                if not self._shutting_down and generation == self._generation:
                    self._update_cache_locked(
                        target_frame, qimage, timestamp_ms=timestamp_ms
                    )
        except FrameLoadCancelled:
            logger.debug("Idle prefetch cancelled for frame %s.", target_frame)
        except Exception:
            logger.debug(
                "Idle prefetch skipped for frame %s.", target_frame, exc_info=True
            )
            with self.working_lock:
                self._prefetch_queue.clear()
        finally:
            trigger_demand = False
            trigger_more_prefetch = False
            with self.working_lock:
                self._active_frame_number = None
                self._active_request_seq = 0
                self._active_generation = -1
                self._is_processing = False
                if self.frame_queue and not self._shutting_down:
                    if not self._process_scheduled:
                        self._process_scheduled = True
                        trigger_demand = True
                elif (
                    self._prefetch_queue
                    and not self._shutting_down
                    and not self._prefetch_scheduled
                    and generation == self._generation
                ):
                    self._prefetch_scheduled = True
                    trigger_more_prefetch = True

            if trigger_demand:
                self.process.emit()
            elif trigger_more_prefetch:
                self._prefetch_process.emit()

    def _handle_error(
        self,
        frame_number: int,
        message: str = "",
        *,
        generation: Optional[int] = None,
        request_seq: Optional[int] = None,
    ):
        """Handle frame loading errors with fallback and diagnostic signal."""
        with self.working_lock:
            if self._shutting_down:
                return
            if generation is not None and generation != self._generation:
                return
            active_gen = int(self._generation if generation is None else generation)
            if request_seq is not None:
                effective_seq = max(int(request_seq), int(self._active_request_seq))
                if effective_seq < self._last_emitted_seq:
                    return
                self._last_emitted_seq = effective_seq
            else:
                effective_seq = int(self._active_request_seq)
            fallback_frame = self._last_frame
            if message:
                self._record_frame_token_locked(
                    self._last_async_error_tokens,
                    frame_number,
                    (active_gen, effective_seq),
                )
            if fallback_frame is not None:
                self._record_frame_token_locked(
                    self._last_async_emit_tokens,
                    frame_number,
                    (active_gen, effective_seq),
                )
        if message:
            self.frame_error.emit(int(frame_number), str(message))
            self.frame_error_sequenced.emit(
                int(frame_number), str(message), active_gen, effective_seq
            )
        if fallback_frame is not None:
            # Use last successful frame as fallback so canvas does not go blank.
            self.res_frame.emit(int(frame_number), fallback_frame)
            self.res_frame_sequenced.emit(
                int(frame_number), fallback_frame, active_gen, effective_seq
            )

    def request(self, frame_number):
        """Request a frame, serving cache hits immediately and coalescing scrubs."""
        if self._shutting_down:
            return

        frame_number = int(frame_number)
        should_trigger = False
        should_schedule_prefetch = False
        emit_generation = 0
        request_seq = 0
        with self.working_lock:
            if self._shutting_down:
                return
            self._request_seq += 1
            request_seq = self._request_seq
            emit_generation = int(self._generation)
            prev_step = int(self._last_request_step or 1)
            delta = (
                frame_number - self._last_requested_frame
                if self._last_requested_frame is not None
                else None
            )
            if delta is not None and delta != 0 and 1 <= abs(delta) <= 16:
                self._last_request_step = delta
            self._last_requested_frame = frame_number
            self._prefetch_queue.clear()

            # Serve immediately when already cached.
            cached_frame = self._frame_cache.get(frame_number)
            if cached_frame is not None:
                self._frame_cache.move_to_end(frame_number)
                self._last_emitted_seq = max(self._last_emitted_seq, request_seq)
                # Drop any stale uncached demand requests so they cannot overwrite.
                self.frame_queue.clear()
                self._queued_frame_seqs.clear()
                if not self._is_processing:
                    should_schedule_prefetch = self._enqueue_prefetch_locked(
                        frame_number
                    )
            else:
                is_processing = bool(self._is_processing)
                active_frame = (
                    int(self._active_frame_number)
                    if self._active_frame_number is not None
                    else None
                )
                if (
                    is_processing
                    and active_frame == frame_number
                    and self._active_request_seq > 0
                    and self._active_generation == self._generation
                ):
                    # Exact target frame is already being demand-decoded on the worker;
                    # discard any superseded queued frames and bump its sequence so it
                    # emits once when the in-flight decode completes.
                    self.frame_queue.clear()
                    self._queued_frame_seqs.clear()
                    self._active_request_seq = max(
                        self._active_request_seq, request_seq
                    )
                else:
                    is_unit_sequential = (
                        not self._scrubbing
                        and is_processing
                        and active_frame is not None
                        and frame_number > active_frame
                        and (frame_number - active_frame) <= 2
                    )
                    is_strided_sequential = (
                        not self._scrubbing
                        and is_processing
                        and active_frame is not None
                        and prev_step >= 2
                        and delta == prev_step
                        and frame_number > active_frame
                        and (frame_number - active_frame) <= prev_step * 2
                    )
                    is_sequential_playback = is_unit_sequential or is_strided_sequential

                    # During sequential playback, keep near-future requests in FIFO order
                    # so decode stays smooth. For scrubbing/jumps, keep only the latest.
                    if is_sequential_playback:
                        if frame_number not in self.frame_queue:
                            self.frame_queue.append(frame_number)
                        self._queued_frame_seqs[frame_number] = request_seq
                    else:
                        self.frame_queue.clear()
                        self._queued_frame_seqs.clear()
                        self.frame_queue.append(frame_number)
                        self._queued_frame_seqs[frame_number] = request_seq

                    if not is_processing and not self._process_scheduled:
                        self._process_scheduled = True
                        should_trigger = True

        if cached_frame is not None:
            self._sync_emit_local.token = (emit_generation, request_seq)
            try:
                self.res_frame.emit(frame_number, cached_frame)
                self.res_frame_sequenced.emit(
                    frame_number, cached_frame, emit_generation, request_seq
                )
            finally:
                self._sync_emit_local.token = None
            if should_schedule_prefetch:
                self._prefetch_process.emit()
            return

        if should_trigger:
            self.process.emit()

    def request_stop(self) -> None:
        """Signal any in-flight preemptible decode to cancel before blocking shutdown."""
        with self.working_lock:
            self._shutting_down = True
            self._generation += 1
            self._scrubbing = False
            self.frame_queue.clear()
            self._queued_frame_seqs.clear()
            self._prefetch_queue.clear()

    @QtCore.Slot()
    def shutdown(self):
        """Flush pending work and mark loader for deletion."""
        with self.working_lock:
            self._shutting_down = True
            self._generation += 1
            self._scrubbing = False
            self._request_seq = 0
            self._last_emitted_seq = 0
            self._active_request_seq = 0
            self._active_generation = -1
            self._queued_frame_seqs.clear()
            self.frame_queue.clear()
            self._prefetch_queue.clear()
            self._frame_cache.clear()
            self._timestamp_cache.clear()
            self._cache_bytes = 0
            self._last_frame = None
            self._last_frame_bytes = 0
            self._active_frame_number = None
            self._is_processing = False
            self._process_scheduled = False
            self._prefetch_scheduled = False
            video_loader = self._video_loader
            self._video_loader = None
            retired_loaders = list(self._retired_loaders)
            self._retired_loaders.clear()
        for old_loader in retired_loaders:
            if old_loader is not None and hasattr(old_loader, "release"):
                try:
                    old_loader.release()
                except Exception:
                    logger.debug(
                        "Failed to release retired video loader on shutdown.",
                        exc_info=True,
                    )
        if video_loader is not None and hasattr(video_loader, "release"):
            try:
                video_loader.release()
            except Exception:
                logger.debug(
                    "Failed to release video loader on shutdown.", exc_info=True
                )
        self.deleteLater()

    # Maintain original interface name for compatibility
    load = _optimized_load


__all__ = ["LoadFrameThread"]
