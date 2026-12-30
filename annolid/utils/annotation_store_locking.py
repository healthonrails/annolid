"""Cross-process locking, write-behind buffering, and write-session orchestration for AnnotationStore.

Preserves the strict AB-BA deadlock-free lock hierarchy:
``_StoreWriteBuffer._flush_lock`` is ALWAYS acquired outside
``store_write_lock()`` (per-path ``RLock`` + OS file lock), and
``_LIVE_SESSIONS`` / ``_ACTIVE_BUFFERS`` are always guarded by
``_ACTIVE_BUFFERS_LOCK`` (never calling ``buf.flush()`` while holding it).
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import os
import tempfile
import threading
import time
import weakref
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    Mapping,
    Optional,
    Set,
    Tuple,
    Union,
)

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    _fcntl = None

try:
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - POSIX platforms
    _msvcrt = None

from annolid.utils.annotation_store_codec import (
    STORE_SUFFIX,
    AnnotationStoreError,
    derive_store_path,
)
from annolid.utils.logger import logger

if TYPE_CHECKING:
    from annolid.utils.annotation_store import AnnotationStore


_PATH_LOCKS: Dict[Path, threading.RLock] = {}
_PATH_LOCKS_GUARD = threading.Lock()
_THREAD_LOCK_STATE = threading.local()
_THREAD_SESSIONS = threading.local()
_ACTIVE_BUFFERS: Dict[Path, list["_StoreWriteBuffer"]] = {}
_ACTIVE_BUFFERS_LOCK = threading.RLock()
_LIVE_SESSIONS: "weakref.WeakSet[AnnotationStoreWriteSession]" = weakref.WeakSet()


def _canonical_path_key(path: Path) -> Path:
    try:
        return Path(os.path.realpath(os.fspath(path)))
    except (OSError, TypeError, ValueError):
        try:
            return Path(os.path.abspath(os.fspath(path)))
        except (OSError, TypeError, ValueError):
            return path


def _get_path_lock(path: Path) -> threading.RLock:
    key = _canonical_path_key(path)
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[key] = lock
        return lock


def _lock_file_path(path: Path) -> Optional[Path]:
    try:
        uid_part = str(os.getuid()) if hasattr(os, "getuid") else "user"
        lock_dir = Path(tempfile.gettempdir()) / f"annolid_store_locks_{uid_part}"
        if lock_dir.is_symlink():
            return None
        lock_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(lock_dir, 0o700)
        except OSError:
            pass
        if hasattr(os, "getuid"):
            st = lock_dir.lstat()
            if st.st_uid != os.getuid():
                return None
        canonical = os.fspath(_canonical_path_key(path))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
        return lock_dir / f"{digest}.lock"
    except OSError:
        return None


def _acquire_file_lock(fh: Any) -> None:
    if _fcntl is not None:
        _fcntl.flock(fh.fileno(), _fcntl.LOCK_EX)
        return
    if _msvcrt is not None:  # pragma: no cover - Windows only
        fh.seek(0)
        for _ in range(30):
            try:
                _msvcrt.locking(fh.fileno(), _msvcrt.LK_LOCK, 1)
                return
            except OSError:
                time.sleep(0.05)
        _msvcrt.locking(fh.fileno(), _msvcrt.LK_LOCK, 1)


def _release_file_lock(fh: Any) -> None:
    if _fcntl is not None:
        _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)
        return
    if _msvcrt is not None:  # pragma: no cover - Windows only
        fh.seek(0)
        _msvcrt.locking(fh.fileno(), _msvcrt.LK_UNLCK, 1)


@contextlib.contextmanager
def store_write_lock(
    store_path: Path,
    *,
    lock_file_path_fn: Callable[[Path], Optional[Path]] = _lock_file_path,
    acquire_fn: Callable[[Any], None] = _acquire_file_lock,
    release_fn: Callable[[Any], None] = _release_file_lock,
):
    """Serialize mutating store operations across threads and processes (reentrant per thread)."""
    canonical = _canonical_path_key(store_path)
    proc_lock = _get_path_lock(store_path)
    with proc_lock:
        depths = getattr(_THREAD_LOCK_STATE, "depths", None)
        if depths is None:
            depths = {}
            _THREAD_LOCK_STATE.depths = depths
        depth = depths.get(canonical, 0)
        if depth > 0:
            depths[canonical] = depth + 1
            try:
                yield
            finally:
                depths[canonical] = depth
            return

        lock_fh = None
        locked_os = False
        lock_path = lock_file_path_fn(store_path)
        if lock_path is not None:
            try:
                fd = os.open(os.fspath(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
                lock_fh = os.fdopen(fd, "r+b")
                acquire_fn(lock_fh)
                locked_os = True
            except OSError as exc:
                logger.debug(
                    "Cross-process lock unavailable for %s (%s); using in-process lock.",
                    store_path,
                    exc,
                )
                if lock_fh is not None:
                    try:
                        lock_fh.close()
                    except OSError:
                        pass
                    lock_fh = None

        depths[canonical] = 1
        try:
            yield
        finally:
            depths.pop(canonical, None)
            if lock_fh is not None:
                if locked_os:
                    try:
                        release_fn(lock_fh)
                    except OSError:
                        pass
                try:
                    lock_fh.close()
                except OSError:
                    pass


def _resolve_session_store_path(
    target: Optional[Union[str, Path, Any]],
    *,
    store_suffix: str = STORE_SUFFIX,
) -> Optional[Path]:
    if target is None:
        return None
    if not isinstance(target, (str, os.PathLike)) and hasattr(target, "store_path"):
        store_path = target.store_path
        return store_path if isinstance(store_path, Path) else Path(store_path)
    path = Path(target)
    suffix = path.suffix.lower()
    if suffix == ".ndjson":
        return path
    if suffix == ".json":
        return derive_store_path(path, store_suffix=store_suffix)
    return path / f"{path.name}{store_suffix}"


def _get_thread_session_stack() -> list["AnnotationStoreWriteSession"]:
    stack = getattr(_THREAD_SESSIONS, "stack", None)
    if stack is None:
        stack = []
        _THREAD_SESSIONS.stack = stack
    return stack


def _find_active_session_for_path(
    canonical_path: Path,
) -> Optional["AnnotationStoreWriteSession"]:
    stack = getattr(_THREAD_SESSIONS, "stack", None)
    if not stack:
        return None
    for session in reversed(stack):
        if session.matches(canonical_path):
            return session
    return None


def _register_active_buffer(canonical_path: Path, buf: "_StoreWriteBuffer") -> None:
    with _ACTIVE_BUFFERS_LOCK:
        bucket = _ACTIVE_BUFFERS.setdefault(canonical_path, [])
        if buf not in bucket:
            bucket.append(buf)


def _unregister_active_buffer(canonical_path: Path, buf: "_StoreWriteBuffer") -> None:
    with _ACTIVE_BUFFERS_LOCK:
        bucket = _ACTIVE_BUFFERS.get(canonical_path)
        if not bucket:
            return
        try:
            bucket.remove(buf)
        except ValueError:
            pass
        if not bucket:
            _ACTIVE_BUFFERS.pop(canonical_path, None)


def _active_buffers_for_path(path: Path) -> list["_StoreWriteBuffer"]:
    canonical = _canonical_path_key(path)
    with _ACTIVE_BUFFERS_LOCK:
        bucket = _ACTIVE_BUFFERS.get(canonical)
        return list(bucket) if bucket else []


def _active_buffer_signature_for_path(path: Path) -> Tuple[int, int]:
    buffers = _active_buffers_for_path(path)
    if not buffers:
        return (0, -1)
    total_buffered = 0
    latest_ns = -1
    for buf in buffers:
        total_buffered += int(buf.buffered_count)
        write_ns = int(buf.last_write_ns)
        if write_ns > latest_ns:
            latest_ns = write_ns
    return (total_buffered, latest_ns)


def _flush_active_buffers_for_path(path: Path) -> int:
    buffers = _active_buffers_for_path(path)
    if not buffers:
        return 0
    flushed = 0
    for buf in buffers:
        flushed += buf.flush()
    return flushed


def _flush_all_active_buffers() -> int:
    with _ACTIVE_BUFFERS_LOCK:
        all_buffers = [buf for bucket in _ACTIVE_BUFFERS.values() for buf in bucket]
    flushed = 0
    for buf in all_buffers:
        flushed += buf.flush()
    return flushed


def _buffered_mtime_ns_for_path(path: Path) -> int:
    buffers = _active_buffers_for_path(path)
    if not buffers:
        return -1
    return max(buf.last_write_ns for buf in buffers)


def _lookup_buffered_frame_for_path(
    path: Path, frame_key: Any
) -> Optional[Dict[str, Any]]:
    buffers = _active_buffers_for_path(path)
    for buf in reversed(buffers):
        rec = buf.get_frame(frame_key)
        if rec is not None:
            return rec
    return None


def _has_buffered_frame_for_path(path: Path, frame_key: Any) -> bool:
    buffers = _active_buffers_for_path(path)
    for buf in reversed(buffers):
        if buf.has_frame(frame_key):
            return True
    return False


def _snapshot_buffered_records_for_path(path: Path) -> Dict[Any, Dict[str, Any]]:
    buffers = _active_buffers_for_path(path)
    if not buffers:
        return {}
    merged: Dict[Any, Dict[str, Any]] = {}
    for buf in buffers:
        merged.update(buf.snapshot_records())
    return merged


def _snapshot_buffered_frame_numbers_for_path(path: Path) -> Set[int]:
    buffers = _active_buffers_for_path(path)
    if not buffers:
        return set()
    frames: Set[int] = set()
    for buf in buffers:
        frames.update(buf.snapshot_frame_numbers())
    return frames


class _StoreWriteBuffer:
    """Bounded per-store write-behind buffer with in-memory deduplication."""

    def __init__(
        self,
        store: "AnnotationStore",
        *,
        flush_every: int = 32,
        flush_interval_s: float = 0.5,
        max_buffer_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        self.store = store
        self.flush_every = max(1, int(flush_every))
        self.flush_interval_s = max(0.0, float(flush_interval_s))
        self.max_buffer_bytes = max(1, int(max_buffer_bytes))
        self._lock = threading.RLock()
        self._flush_lock = threading.Lock()
        self._pending: Dict[Any, Tuple[Any, Optional[int], Dict[str, Any], bytes]] = {}
        self._flushing: Dict[Any, Dict[str, Any]] = {}
        self._pending_bytes: int = 0
        self._last_flush_monotonic: float = time.monotonic()
        self._last_write_ns: int = -1
        self.flushed_count: int = 0

    @property
    def buffered_count(self) -> int:
        with self._lock:
            return len(self._pending) + len(self._flushing)

    @property
    def last_write_ns(self) -> int:
        with self._lock:
            return self._last_write_ns

    def add_encoded(
        self,
        entries: list[Tuple[Any, Optional[int], Dict[str, Any], bytes]],
    ) -> int:
        if not entries:
            return 0
        now_mono = time.monotonic()
        now_ns = time.time_ns()
        should_flush = False
        with self._lock:
            for entry in entries:
                frame_key, _offset_key, _record, raw_line = entry
                prev = self._pending.pop(frame_key, None)
                if prev is not None:
                    self._pending_bytes -= len(prev[3])
                self._pending[frame_key] = entry
                self._pending_bytes += len(raw_line)
            self._last_write_ns = now_ns
            if (
                len(self._pending) >= self.flush_every
                or self._pending_bytes >= self.max_buffer_bytes
                or (now_mono - self._last_flush_monotonic) >= self.flush_interval_s
            ):
                should_flush = True
        if should_flush:
            self.flush()
        return len(entries)

    def get_frame(self, frame_key: Any) -> Optional[Dict[str, Any]]:
        with self._lock:
            pending_entry = self._pending.get(frame_key)
            if pending_entry is not None:
                return pending_entry[2]
            return self._flushing.get(frame_key)

    def has_frame(self, frame_key: Any) -> bool:
        with self._lock:
            return frame_key in self._pending or frame_key in self._flushing

    def snapshot_records(self) -> Dict[Any, Dict[str, Any]]:
        with self._lock:
            if not self._pending and not self._flushing:
                return {}
            snap = dict(self._flushing)
            for frame_key, entry in self._pending.items():
                snap[frame_key] = entry[2]
            return snap

    def snapshot_frame_numbers(self) -> Set[int]:
        with self._lock:
            if not self._pending and not self._flushing:
                return set()
            frames: Set[int] = set()
            for frame_key in self._flushing:
                if isinstance(frame_key, int):
                    frames.add(frame_key)
            for frame_key in self._pending:
                if isinstance(frame_key, int):
                    frames.add(frame_key)
            return frames

    def flush(self) -> int:
        with self._flush_lock:
            with self._lock:
                if not self._pending:
                    return 0
                entries = list(self._pending.values())
                self._flushing = {
                    frame_key: record for frame_key, _ofk, record, _raw in entries
                }
                self._pending = {}
                self._pending_bytes = 0
            try:
                written = self.store._write_encoded_frames_to_disk(entries)
            except BaseException:
                # Restore un-flushed entries under any newer writes so nothing is lost.
                with self._lock:
                    restored: Dict[
                        Any, Tuple[Any, Optional[int], Dict[str, Any], bytes]
                    ] = {}
                    restored_bytes = 0
                    for entry in entries:
                        fk = entry[0]
                        restored[fk] = entry
                        restored_bytes += len(entry[3])
                    for fk, entry in self._pending.items():
                        prev = restored.get(fk)
                        if prev is not None:
                            restored_bytes -= len(prev[3])
                        restored[fk] = entry
                        restored_bytes += len(entry[3])
                    self._pending = restored
                    self._pending_bytes = restored_bytes
                    self._flushing = {}
                raise
            with self._lock:
                self._flushing = {}
                self._last_flush_monotonic = time.monotonic()
                self.flushed_count += written
            return written


class AnnotationStoreWriteSession:
    """Bounded in-memory write-behind session for tracking/inference runs.

    Buffers ``append_frame`` / ``append_frames`` / ``put_frame`` / ``put_frames``
    writes in memory (deduplicating repeated updates to the same frame before
    hitting disk), flushes periodically by record count, byte budget, or wall
    time so live progress watchers stay responsive, guarantees flushing on
    exit/exception/cancellation, and optionally compacts bloated stores on clean
    completion.
    """

    def __init__(
        self,
        target: Optional[Union[str, Path, "AnnotationStore"]] = None,
        *,
        flush_every: int = 32,
        flush_interval_s: float = 0.5,
        max_buffer_bytes: int = 4 * 1024 * 1024,
        auto_compact: bool = True,
        compact_min_redundant_lines: int = 64,
        compact_min_redundant_ratio: float = 0.25,
        compact_sort_by_frame: bool = False,
    ) -> None:
        self.target_store_path = _resolve_session_store_path(target)
        self.target_canonical: Optional[Path] = (
            _canonical_path_key(self.target_store_path)
            if self.target_store_path is not None
            else None
        )
        self.flush_every = max(1, int(flush_every))
        self.flush_interval_s = max(0.0, float(flush_interval_s))
        self.max_buffer_bytes = max(1, int(max_buffer_bytes))
        self.auto_compact = bool(auto_compact)
        self.compact_min_redundant_lines = max(1, int(compact_min_redundant_lines))
        self.compact_min_redundant_ratio = max(0.0, float(compact_min_redundant_ratio))
        self.compact_sort_by_frame = bool(compact_sort_by_frame)

        self._lock = threading.RLock()
        self._buffers: Dict[Path, _StoreWriteBuffer] = {}
        self._touched_stores: Dict[Path, "AnnotationStore"] = {}
        self._outer_session: Optional[AnnotationStoreWriteSession] = None
        self._active = False
        self._close_pending_cleanup = False
        self.compacted_lines: int = 0

    def matches(self, canonical_path: Path) -> bool:
        return self.target_canonical is None or self.target_canonical == canonical_path

    def _get_or_create_buffer(self, store: "AnnotationStore") -> _StoreWriteBuffer:
        canonical = _canonical_path_key(store.store_path)
        with self._lock:
            buf = self._buffers.get(canonical)
            if buf is None:
                buf = _StoreWriteBuffer(
                    store,
                    flush_every=self.flush_every,
                    flush_interval_s=self.flush_interval_s,
                    max_buffer_bytes=self.max_buffer_bytes,
                )
                self._buffers[canonical] = buf
                self._touched_stores[canonical] = store
                _register_active_buffer(canonical, buf)
            return buf

    @property
    def buffered_count(self) -> int:
        if self._outer_session is not None:
            return self._outer_session.buffered_count
        with self._lock:
            return sum(buf.buffered_count for buf in self._buffers.values())

    @property
    def flushed_count(self) -> int:
        if self._outer_session is not None:
            return self._outer_session.flushed_count
        with self._lock:
            return sum(buf.flushed_count for buf in self._buffers.values())

    def _require_target_store(self) -> "AnnotationStore":
        if self.target_store_path is None:
            raise AnnotationStoreError(
                "Direct writer methods require a target store or directory."
            )
        from annolid.utils.annotation_store import AnnotationStore

        return AnnotationStore(self.target_store_path)

    def append_frame(self, record: Dict[str, Any]) -> None:
        self._require_target_store().append_frame(record)

    def append_frames(self, records: Iterable[Dict[str, Any]]) -> int:
        return self._require_target_store().append_frames(records)

    def put_frame(self, frame: int, record: Dict[str, Any]) -> None:
        self._require_target_store().put_frame(frame, record)

    def put_frames(self, records: Mapping[int, Dict[str, Any]]) -> int:
        return self._require_target_store().put_frames(records)

    def flush(self) -> int:
        if self._outer_session is not None:
            return self._outer_session.flush()
        with self._lock:
            buffers = list(self._buffers.values())
        total = 0
        for buf in buffers:
            total += buf.flush()
        # If a previous close() failed during flush() and left unflushed buffers
        # retained, clean up once a retry flush succeeds for every buffer.
        if self._close_pending_cleanup:
            items_to_unregister: list[Tuple[Path, _StoreWriteBuffer]] = []
            with self._lock:
                if self._close_pending_cleanup and all(
                    buf.buffered_count == 0 for buf in self._buffers.values()
                ):
                    items_to_unregister = list(self._buffers.items())
                    self._buffers.clear()
                    self._touched_stores.clear()
                    self._close_pending_cleanup = False
            for canonical, buf in items_to_unregister:
                _unregister_active_buffer(canonical, buf)
            if items_to_unregister:
                with _ACTIVE_BUFFERS_LOCK:
                    _LIVE_SESSIONS.discard(self)
        return total

    def __enter__(self) -> "AnnotationStoreWriteSession":
        stack = _get_thread_session_stack()
        # Share an active outer session on the same thread when it already covers
        # this target so nested tracking entrypoints coalesce writes cleanly.
        for existing in reversed(stack):
            if existing.target_canonical is None or (
                self.target_canonical is not None
                and existing.target_canonical == self.target_canonical
            ):
                self._outer_session = existing
                self._active = True
                return self

        stack.append(self)
        self._active = True
        with _ACTIVE_BUFFERS_LOCK:
            _LIVE_SESSIONS.add(self)
        return self

    def close(self, *, compact: Optional[bool] = None) -> int:
        with self._lock:
            has_pending_buffers = bool(self._buffers)
        if not self._active and not has_pending_buffers:
            return 0
        self._active = False
        if self._outer_session is not None:
            outer = self._outer_session
            try:
                flushed = outer.flush()
            finally:
                self._outer_session = None
            return flushed

        should_compact = self.auto_compact if compact is None else bool(compact)
        self._close_pending_cleanup = False
        flush_error: Optional[BaseException] = None
        flushed = 0
        try:
            flushed = self.flush()
        except BaseException as exc:
            flush_error = exc
        finally:
            stack = _get_thread_session_stack()
            for idx in range(len(stack) - 1, -1, -1):
                if stack[idx] is self:
                    stack.pop(idx)
                    break
            items_to_unregister: list[Tuple[Path, _StoreWriteBuffer]] = []
            touched: list["AnnotationStore"] = []
            remaining_buffers = False
            with self._lock:
                if flush_error is None:
                    items_to_unregister = list(self._buffers.items())
                    touched = list(self._touched_stores.values())
                    self._buffers.clear()
                    self._touched_stores.clear()
                    self._close_pending_cleanup = False
                else:
                    # Retain buffers that still hold unflushed writes so callers
                    # (or exit hooks) can retry flushing without losing data.
                    for canonical, buf in list(self._buffers.items()):
                        if buf.buffered_count == 0:
                            items_to_unregister.append((canonical, buf))
                            self._buffers.pop(canonical, None)
                            self._touched_stores.pop(canonical, None)
                    remaining_buffers = bool(self._buffers)
                    self._close_pending_cleanup = remaining_buffers
            for canonical, buf in items_to_unregister:
                _unregister_active_buffer(canonical, buf)
            if not remaining_buffers:
                with _ACTIVE_BUFFERS_LOCK:
                    _LIVE_SESSIONS.discard(self)

        if flush_error is not None:
            raise flush_error

        if should_compact:
            for store in touched:
                try:
                    metrics = store.stats()
                    total_lines = int(metrics.get("total_lines", 0))
                    redundant = int(metrics.get("redundant_lines", 0))
                    if (
                        metrics.get("exists")
                        and total_lines > 0
                        and redundant >= self.compact_min_redundant_lines
                        and (float(redundant) / float(total_lines))
                        >= self.compact_min_redundant_ratio
                    ):
                        self.compacted_lines += store.compact(
                            min_redundant_lines=self.compact_min_redundant_lines,
                            min_redundant_ratio=self.compact_min_redundant_ratio,
                            sort_by_frame=self.compact_sort_by_frame,
                        )
                except (AnnotationStoreError, OSError) as exc:
                    logger.warning(
                        "Skipping end-of-session compaction for %s: %s",
                        store.store_path,
                        exc,
                    )
        return flushed

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close(compact=(exc_type is None and self.auto_compact))


def _flush_live_sessions_on_exit() -> None:
    with _ACTIVE_BUFFERS_LOCK:
        sessions = list(_LIVE_SESSIONS)
    for session in sessions:
        try:
            session.flush()
        except (AnnotationStoreError, OSError, RuntimeError, ValueError):
            logger.debug(
                "Failed to flush AnnotationStoreWriteSession during interpreter exit",
                exc_info=True,
            )


atexit.register(_flush_live_sessions_on_exit)


__all__ = [
    "AnnotationStoreWriteSession",
    "_ACTIVE_BUFFERS",
    "_ACTIVE_BUFFERS_LOCK",
    "_LIVE_SESSIONS",
    "_PATH_LOCKS",
    "_PATH_LOCKS_GUARD",
    "_StoreWriteBuffer",
    "_THREAD_LOCK_STATE",
    "_THREAD_SESSIONS",
    "_acquire_file_lock",
    "_active_buffer_signature_for_path",
    "_active_buffers_for_path",
    "_buffered_mtime_ns_for_path",
    "_canonical_path_key",
    "_fcntl",
    "_find_active_session_for_path",
    "_flush_active_buffers_for_path",
    "_flush_all_active_buffers",
    "_flush_live_sessions_on_exit",
    "_get_path_lock",
    "_get_thread_session_stack",
    "_has_buffered_frame_for_path",
    "_lock_file_path",
    "_lookup_buffered_frame_for_path",
    "_msvcrt",
    "_register_active_buffer",
    "_release_file_lock",
    "_resolve_session_store_path",
    "_snapshot_buffered_frame_numbers_for_path",
    "_snapshot_buffered_records_for_path",
    "_unregister_active_buffer",
    "store_write_lock",
]
