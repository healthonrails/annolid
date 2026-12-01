import atexit
import contextlib
import hashlib
import json
import os
import re
import tempfile
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Set, Tuple, Union

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    _fcntl = None

try:
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - POSIX platforms
    _msvcrt = None

from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.logger import logger


class AnnotationStoreError(Exception):
    """Raised when annotation store operations fail."""


_ORIGINAL_JSON_LOAD = json.load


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
            return len(self._pending)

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
            except Exception:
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
        self.target_store_path = AnnotationStore._resolve_session_store_path(target)
        self.target_canonical: Optional[Path] = (
            AnnotationStore._canonical_path_key(self.target_store_path)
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
        self._touched_stores: Dict[Path, AnnotationStore] = {}
        self._outer_session: Optional[AnnotationStoreWriteSession] = None
        self._active = False
        self.compacted_lines: int = 0

    def matches(self, canonical_path: Path) -> bool:
        return self.target_canonical is None or self.target_canonical == canonical_path

    def _get_or_create_buffer(self, store: "AnnotationStore") -> _StoreWriteBuffer:
        canonical = AnnotationStore._canonical_path_key(store.store_path)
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
                AnnotationStore._register_active_buffer(canonical, buf)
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
        return total

    def __enter__(self) -> "AnnotationStoreWriteSession":
        stack = AnnotationStore._get_thread_session_stack()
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
        AnnotationStore._LIVE_SESSIONS.add(self)
        return self

    def close(self, *, compact: Optional[bool] = None) -> int:
        if not self._active:
            return 0
        self._active = False
        if self._outer_session is not None:
            flushed = self._outer_session.flush()
            self._outer_session = None
            return flushed

        should_compact = self.auto_compact if compact is None else bool(compact)
        flush_error: Optional[BaseException] = None
        flushed = 0
        try:
            flushed = self.flush()
        except BaseException as exc:
            flush_error = exc
        finally:
            stack = AnnotationStore._get_thread_session_stack()
            for idx in range(len(stack) - 1, -1, -1):
                if stack[idx] is self:
                    stack.pop(idx)
                    break
            with self._lock:
                items = list(self._buffers.items())
                touched = list(self._touched_stores.values())
                self._buffers.clear()
                self._touched_stores.clear()
            for canonical, buf in items:
                AnnotationStore._unregister_active_buffer(canonical, buf)
            AnnotationStore._LIVE_SESSIONS.discard(self)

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
    for session in list(AnnotationStore._LIVE_SESSIONS):
        try:
            session.flush()
        except Exception:
            pass


atexit.register(_flush_live_sessions_on_exit)


class AnnotationStore:
    """Append-only NDJSON store for per-frame annotations with lazy binary indexing."""

    STORE_SUFFIX = "_annotations.ndjson"
    STUB_VERSION = 1
    _CACHE: Dict[Path, Dict[str, Any]] = {}
    _CACHE_LOCK = threading.RLock()
    _PATH_LOCKS: Dict[Path, threading.RLock] = {}
    _PATH_LOCKS_GUARD = threading.Lock()
    _THREAD_LOCK_STATE = threading.local()
    _THREAD_SESSIONS = threading.local()
    _ACTIVE_BUFFERS: Dict[Path, list[_StoreWriteBuffer]] = {}
    _ACTIVE_BUFFERS_LOCK = threading.RLock()
    _LIVE_SESSIONS: "weakref.WeakSet[AnnotationStoreWriteSession]" = weakref.WeakSet()
    _MAX_CACHE_ENTRIES = 32
    _MAX_FAST_FRAME_CACHE_ENTRIES = 512
    _FRAME_PATTERN = re.compile(r'"frame"\s*:\s*(-?\d+)')
    _FRAME_FIRST_PATTERN = re.compile(r'^\s*\{\s*"frame"\s*:\s*(-?\d+)')
    _FRAME_LAST_PATTERN = re.compile(r',\s*"frame"\s*:\s*(-?\d+)\s*\}\s*$')
    _FRAME_FIRST_BYTES_PATTERN = re.compile(rb'^\s*\{\s*"frame"\s*:\s*(-?\d+)')
    _FRAME_LAST_BYTES_PATTERN = re.compile(rb',\s*"frame"\s*:\s*(-?\d+)\s*\}\s*$')

    def __init__(self, store_path: Union[str, Path]):
        self.store_path = Path(store_path)

    @staticmethod
    def _canonical_path_key(path: Path) -> Path:
        try:
            return Path(os.path.realpath(os.fspath(path)))
        except (OSError, TypeError, ValueError):
            try:
                return Path(os.path.abspath(os.fspath(path)))
            except (OSError, TypeError, ValueError):
                return path

    @classmethod
    def _get_path_lock(cls, path: Path) -> threading.RLock:
        key = cls._canonical_path_key(path)
        with cls._PATH_LOCKS_GUARD:
            lock = cls._PATH_LOCKS.get(key)
            if lock is None:
                lock = threading.RLock()
                cls._PATH_LOCKS[key] = lock
            return lock

    def _path_lock(self) -> threading.RLock:
        return self._get_path_lock(self.store_path)

    @classmethod
    def _lock_file_path(cls, path: Path) -> Optional[Path]:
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
            canonical = os.fspath(cls._canonical_path_key(path))
            digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
            return lock_dir / f"{digest}.lock"
        except OSError:
            return None

    @staticmethod
    def _acquire_os_file_lock(fh) -> None:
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

    @staticmethod
    def _release_os_file_lock(fh) -> None:
        if _fcntl is not None:
            _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)
            return
        if _msvcrt is not None:  # pragma: no cover - Windows only
            fh.seek(0)
            _msvcrt.locking(fh.fileno(), _msvcrt.LK_UNLCK, 1)

    @contextlib.contextmanager
    def _store_write_lock(self):
        """Serialize mutating store operations across threads and processes."""
        canonical = self._canonical_path_key(self.store_path)
        proc_lock = self._get_path_lock(self.store_path)
        with proc_lock:
            depths = getattr(self._THREAD_LOCK_STATE, "depths", None)
            if depths is None:
                depths = {}
                self._THREAD_LOCK_STATE.depths = depths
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
            lock_path = self._lock_file_path(self.store_path)
            if lock_path is not None:
                try:
                    fd = os.open(os.fspath(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
                    lock_fh = os.fdopen(fd, "r+b")
                    self._acquire_os_file_lock(lock_fh)
                    locked_os = True
                except OSError as exc:
                    logger.debug(
                        "Cross-process lock unavailable for %s (%s); using in-process lock.",
                        self.store_path,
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
                            self._release_os_file_lock(lock_fh)
                        except OSError:
                            pass
                    try:
                        lock_fh.close()
                    except OSError:
                        pass

    @classmethod
    def _resolve_session_store_path(
        cls, target: Optional[Union[str, Path, "AnnotationStore"]]
    ) -> Optional[Path]:
        if target is None:
            return None
        if isinstance(target, AnnotationStore):
            return target.store_path
        path = Path(target)
        suffix = path.suffix.lower()
        if suffix == ".ndjson":
            return path
        if suffix == ".json":
            return cls._derive_store_path(path)
        return path / f"{path.name}{cls.STORE_SUFFIX}"

    @classmethod
    def _get_thread_session_stack(cls) -> list[AnnotationStoreWriteSession]:
        stack = getattr(cls._THREAD_SESSIONS, "stack", None)
        if stack is None:
            stack = []
            cls._THREAD_SESSIONS.stack = stack
        return stack

    @classmethod
    def _find_active_session_for_path(
        cls, canonical_path: Path
    ) -> Optional[AnnotationStoreWriteSession]:
        stack = getattr(cls._THREAD_SESSIONS, "stack", None)
        if not stack:
            return None
        for session in reversed(stack):
            if session.matches(canonical_path):
                return session
        return None

    @classmethod
    def _register_active_buffer(
        cls, canonical_path: Path, buf: _StoreWriteBuffer
    ) -> None:
        with cls._ACTIVE_BUFFERS_LOCK:
            bucket = cls._ACTIVE_BUFFERS.setdefault(canonical_path, [])
            if buf not in bucket:
                bucket.append(buf)

    @classmethod
    def _unregister_active_buffer(
        cls, canonical_path: Path, buf: _StoreWriteBuffer
    ) -> None:
        with cls._ACTIVE_BUFFERS_LOCK:
            bucket = cls._ACTIVE_BUFFERS.get(canonical_path)
            if not bucket:
                return
            try:
                bucket.remove(buf)
            except ValueError:
                pass
            if not bucket:
                cls._ACTIVE_BUFFERS.pop(canonical_path, None)

    @classmethod
    def _active_buffers_for_path(cls, path: Path) -> list[_StoreWriteBuffer]:
        canonical = cls._canonical_path_key(path)
        with cls._ACTIVE_BUFFERS_LOCK:
            bucket = cls._ACTIVE_BUFFERS.get(canonical)
            return list(bucket) if bucket else []

    def active_buffer_signature(self) -> Tuple[int, int]:
        """Return ``(buffered_frame_count, max_last_write_ns)`` for live write sessions."""
        buffers = self._active_buffers_for_path(self.store_path)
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

    @classmethod
    def _flush_active_buffers_for_path(cls, path: Path) -> int:
        buffers = cls._active_buffers_for_path(path)
        if not buffers:
            return 0
        flushed = 0
        for buf in buffers:
            flushed += buf.flush()
        return flushed

    @classmethod
    def flush_active_buffers(cls, path: Optional[Union[str, Path]] = None) -> int:
        """Flush buffered writes for one store path or all active write sessions."""
        if path is not None:
            resolved = cls._resolve_session_store_path(path)
            if resolved is None:
                return 0
            return cls._flush_active_buffers_for_path(resolved)
        with cls._ACTIVE_BUFFERS_LOCK:
            all_buffers = [
                buf for bucket in cls._ACTIVE_BUFFERS.values() for buf in bucket
            ]
        flushed = 0
        for buf in all_buffers:
            flushed += buf.flush()
        return flushed

    @classmethod
    def write_session(
        cls,
        target: Optional[Union[str, Path, "AnnotationStore"]] = None,
        *,
        flush_every: int = 32,
        flush_interval_s: float = 0.5,
        max_buffer_bytes: int = 4 * 1024 * 1024,
        auto_compact: bool = True,
        compact_min_redundant_lines: int = 64,
        compact_min_redundant_ratio: float = 0.25,
        compact_sort_by_frame: bool = False,
    ) -> AnnotationStoreWriteSession:
        """Create a bounded write-behind session for tracking/inference runs."""
        return AnnotationStoreWriteSession(
            target,
            flush_every=flush_every,
            flush_interval_s=flush_interval_s,
            max_buffer_bytes=max_buffer_bytes,
            auto_compact=auto_compact,
            compact_min_redundant_lines=compact_min_redundant_lines,
            compact_min_redundant_ratio=compact_min_redundant_ratio,
            compact_sort_by_frame=compact_sort_by_frame,
        )

    def buffered_writer(
        self,
        *,
        flush_every: int = 32,
        flush_interval_s: float = 0.5,
        max_buffer_bytes: int = 4 * 1024 * 1024,
        auto_compact: bool = True,
        compact_min_redundant_lines: int = 64,
        compact_min_redundant_ratio: float = 0.25,
        compact_sort_by_frame: bool = False,
    ) -> AnnotationStoreWriteSession:
        """Return a bounded write-behind session scoped to this store."""
        return AnnotationStore.write_session(
            self,
            flush_every=flush_every,
            flush_interval_s=flush_interval_s,
            max_buffer_bytes=max_buffer_bytes,
            auto_compact=auto_compact,
            compact_min_redundant_lines=compact_min_redundant_lines,
            compact_min_redundant_ratio=compact_min_redundant_ratio,
            compact_sort_by_frame=compact_sort_by_frame,
        )

    def buffered_mtime_ns(self) -> int:
        """Return latest buffered write timestamp (ns) for this store, or -1."""
        buffers = self._active_buffers_for_path(self.store_path)
        if not buffers:
            return -1
        return max(buf.last_write_ns for buf in buffers)

    def _lookup_buffered_frame(self, frame_key: Any) -> Optional[Dict[str, Any]]:
        buffers = self._active_buffers_for_path(self.store_path)
        for buf in reversed(buffers):
            rec = buf.get_frame(frame_key)
            if rec is not None:
                return rec
        return None

    def _has_buffered_frame(self, frame_key: Any) -> bool:
        buffers = self._active_buffers_for_path(self.store_path)
        for buf in reversed(buffers):
            if buf.has_frame(frame_key):
                return True
        return False

    def _snapshot_buffered_records(self) -> Dict[Any, Dict[str, Any]]:
        buffers = self._active_buffers_for_path(self.store_path)
        if not buffers:
            return {}
        merged: Dict[Any, Dict[str, Any]] = {}
        for buf in buffers:
            merged.update(buf.snapshot_records())
        return merged

    def _snapshot_buffered_frame_numbers(self) -> Set[int]:
        buffers = self._active_buffers_for_path(self.store_path)
        if not buffers:
            return set()
        frames: Set[int] = set()
        for buf in buffers:
            frames.update(buf.snapshot_frame_numbers())
        return frames

    @staticmethod
    def _stat_signature(stat_result: os.stat_result) -> Tuple[int, int, int]:
        return (
            int(getattr(stat_result, "st_mtime_ns", int(stat_result.st_mtime * 1e9))),
            int(stat_result.st_size),
            int(getattr(stat_result, "st_ino", 0)),
        )

    @classmethod
    def _cache_matches_stat(
        cls,
        cached: Optional[Dict[str, Any]],
        stat_result: os.stat_result,
        *,
        signature_key: str = "signature",
    ) -> bool:
        if not isinstance(cached, dict):
            return False
        current_sig = cls._stat_signature(stat_result)
        stored_sig = cached.get(signature_key)
        if stored_sig is not None:
            return stored_sig == current_sig
        # Backward compatibility for externally populated or legacy cache entries.
        if signature_key == "signature":
            try:
                return (
                    cached.get("mtime") == stat_result.st_mtime
                    and cached.get("size") == stat_result.st_size
                )
            except Exception:
                return False
        return False

    @classmethod
    def _cache_get_locked(
        cls, path: Path, *, promote: bool = True
    ) -> Optional[Dict[str, Any]]:
        key = cls._canonical_path_key(path)
        entry = cls._CACHE.get(key)
        matched_key = key
        if entry is None and key != path:
            entry = cls._CACHE.get(path)
            matched_key = path
        if entry is not None and promote:
            cls._CACHE.pop(matched_key, None)
            cls._CACHE[key] = entry
        return entry

    @classmethod
    def _cache_get(cls, path: Path) -> Optional[Dict[str, Any]]:
        with cls._CACHE_LOCK:
            return cls._cache_get_locked(path, promote=True)

    @classmethod
    def _cache_set(cls, path: Path, entry: Dict[str, Any]) -> None:
        key = cls._canonical_path_key(path)
        with cls._CACHE_LOCK:
            cls._CACHE.pop(path, None)
            cls._CACHE.pop(key, None)
            cls._CACHE[key] = entry
            while len(cls._CACHE) > cls._MAX_CACHE_ENTRIES:
                oldest = next(iter(cls._CACHE))
                cls._CACHE.pop(oldest, None)

    @classmethod
    def invalidate_cache(cls, path: Optional[Path] = None) -> None:
        with cls._CACHE_LOCK:
            if path is None:
                cls._CACHE.clear()
                return
            cls._CACHE.pop(path, None)
            canonical = cls._canonical_path_key(path)
            if canonical != path:
                cls._CACHE.pop(canonical, None)
            try:
                resolved = Path(path).resolve()
            except OSError:
                resolved = None
            if resolved is not None and resolved not in {path, canonical}:
                cls._CACHE.pop(resolved, None)

    @classmethod
    def _lru_frame_cache_put(
        cls,
        frame_cache: Dict[int, Dict[str, Any]],
        frame_key: int,
        record: Dict[str, Any],
    ) -> None:
        frame_cache.pop(frame_key, None)
        frame_cache[frame_key] = record
        while len(frame_cache) > cls._MAX_FAST_FRAME_CACHE_ENTRIES:
            oldest = next(iter(frame_cache))
            frame_cache.pop(oldest, None)

    def _discover_manual_seed_frames(self) -> Set[int]:
        seeds: Set[int] = set()
        folder = self.store_path.parent
        if not folder.exists() or not folder.is_dir():
            return seeds

        stem_prefix = f"{folder.name}_".lower()
        for png_path in folder.glob("*.png"):
            stem = png_path.stem.lower()
            if not stem.startswith(stem_prefix):
                continue
            suffix = stem[len(stem_prefix) :]
            if len(suffix) != 9 or not suffix.isdigit():
                continue
            if png_path.with_suffix(".json").exists():
                seeds.add(int(suffix))
        return seeds

    def _legacy_frame_for_index(self, record_index: int) -> Optional[int]:
        try:
            target_index = int(record_index)
        except (TypeError, ValueError):
            return None
        if target_index < 0:
            return None

        manual_seeds = self._discover_manual_seed_frames()
        if not manual_seeds:
            return target_index

        # Legacy stores without explicit frame metadata only contain predicted
        # frames. Map row N onto the Nth non-manual frame so manual seed frames
        # are never mistaken for store-backed predictions.
        seen = -1
        frame = -1
        while seen < target_index:
            frame += 1
            if frame in manual_seeds:
                continue
            seen += 1
        return frame

    @staticmethod
    def _explicit_frame_for_record(record: Any) -> Optional[int]:
        if not isinstance(record, dict):
            return None
        frame_value = record.get("frame")
        if isinstance(frame_value, bool):
            return None
        try:
            return int(frame_value)
        except (TypeError, ValueError):
            return None

    def _frame_key_for_record(
        self, record: Dict[str, Any], fallback_index: Optional[int] = None
    ) -> Optional[int]:
        explicit_frame = self._explicit_frame_for_record(record)
        if explicit_frame is not None:
            return explicit_frame

        image_path = record.get("imagePath")
        if image_path:
            inferred = AnnotationStore.frame_number_from_path(image_path)
            if inferred is not None:
                return inferred

        if fallback_index is None:
            return None
        return self._legacy_frame_for_index(fallback_index)

    def _ensure_explicit_frame_metadata(self) -> None:
        self._flush_active_buffers_for_path(self.store_path)
        if not self.store_path.exists():
            return

        with self._store_write_lock():
            if not self.store_path.exists():
                return
            try:
                initial_stat = self.store_path.stat()
            except OSError as exc:
                raise AnnotationStoreError(
                    f"Failed to stat annotation store {self.store_path}: {exc}"
                ) from exc
            initial_signature = self._stat_signature(initial_stat)
            cached = AnnotationStore._cache_get(self.store_path)
            if isinstance(cached, dict) and (
                cached.get("explicit_frame_signature") == initial_signature
            ):
                return

            needs_migration = False
            try:
                with self.store_path.open("rb") as fh:
                    for raw_line in fh:
                        stripped = raw_line.strip()
                        if not stripped:
                            continue
                        if self._frame_number_from_raw_bytes(raw_line) is not None:
                            continue
                        try:
                            record = json.loads(stripped.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            continue
                        if self._explicit_frame_for_record(record) is None:
                            needs_migration = True
                            break
            except OSError as exc:
                raise AnnotationStoreError(
                    f"Failed to read annotation store {self.store_path}: {exc}"
                ) from exc

            if not needs_migration:
                cache_entry = dict(cached) if isinstance(cached, dict) else {}
                cache_entry["mtime"] = initial_stat.st_mtime
                cache_entry["size"] = initial_stat.st_size
                cache_entry["signature"] = initial_signature
                cache_entry["explicit_frame_signature"] = initial_signature
                AnnotationStore._cache_set(self.store_path, cache_entry)
                return

            try:
                raw_lines = self.store_path.read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                raise AnnotationStoreError(
                    f"Failed to read annotation store {self.store_path}: {exc}"
                ) from exc

            rewritten_lines = []
            cache_records: Dict[int, Dict[str, Any]] = {}
            needs_rewrite = False
            record_index = 0
            for raw_line in raw_lines:
                stripped = raw_line.strip()
                if not stripped:
                    rewritten_lines.append(raw_line)
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError:
                    rewritten_lines.append(raw_line)
                    continue
                if not isinstance(record, dict):
                    rewritten_lines.append(raw_line)
                    continue

                explicit_frame = self._explicit_frame_for_record(record)
                if explicit_frame is None:
                    inferred_frame = self._frame_key_for_record(record, record_index)
                    if inferred_frame is None:
                        raise AnnotationStoreError(
                            f"Legacy annotation store row {record_index} in {self.store_path} is missing frame metadata and cannot be inferred."
                        )
                    record = dict(record)
                    record["frame"] = int(inferred_frame)
                    cache_records[int(inferred_frame)] = dict(record)
                    needs_rewrite = True
                else:
                    cache_records[int(explicit_frame)] = dict(record)
                rewritten_lines.append(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                )
                record_index += 1

            if not needs_rewrite:
                return

            def _cache_rewritten_records() -> None:
                try:
                    stat = self.store_path.stat()
                except OSError:
                    return
                AnnotationStore._cache_set(
                    self.store_path,
                    {
                        "mtime": stat.st_mtime,
                        "size": stat.st_size,
                        "signature": self._stat_signature(stat),
                        "records": dict(cache_records),
                        "records_complete": True,
                        "migration_in_memory": True,
                    },
                )

            try:
                lines_with_newline = [f"{line}\n" for line in rewritten_lines]
                self._write_lines_atomically(lines_with_newline)
            except OSError as exc:
                # In concurrent workflows another worker may have completed the same
                # migration first. Re-check the store before failing hard.
                try:
                    latest_lines = self.store_path.read_text(
                        encoding="utf-8"
                    ).splitlines()
                    still_needs_rewrite = False
                    for raw_line in latest_lines:
                        stripped = raw_line.strip()
                        if not stripped:
                            continue
                        try:
                            record = json.loads(stripped)
                        except json.JSONDecodeError:
                            continue
                        if self._explicit_frame_for_record(record) is None:
                            still_needs_rewrite = True
                            break
                    if not still_needs_rewrite:
                        AnnotationStore.invalidate_cache(self.store_path)
                        return
                except Exception:
                    pass

                if isinstance(exc, PermissionError):
                    logger.warning(
                        "Annotation store migration on %s was blocked by a file lock; "
                        "continuing with an in-memory migrated cache.",
                        self.store_path,
                    )
                    _cache_rewritten_records()
                    return

                logger.warning(
                    "Annotation store migration on %s failed (%s); continuing with an in-memory migrated cache.",
                    self.store_path,
                    exc,
                )
                _cache_rewritten_records()
                return

            AnnotationStore.invalidate_cache(self.store_path)
            try:
                stat = self.store_path.stat()
            except OSError:
                return
            new_sig = self._stat_signature(stat)
            AnnotationStore._cache_set(
                self.store_path,
                {
                    "mtime": stat.st_mtime,
                    "size": stat.st_size,
                    "signature": new_sig,
                    "explicit_frame_signature": new_sig,
                },
            )

    @classmethod
    def _frame_number_from_raw_line(cls, raw_line: str) -> Optional[int]:
        head = raw_line[:128]
        match = cls._FRAME_FIRST_PATTERN.search(head)
        if match is not None:
            try:
                return int(match.group(1))
            except (TypeError, ValueError):
                return None
        tail = raw_line[-128:] if len(raw_line) > 128 else raw_line
        match = cls._FRAME_LAST_PATTERN.search(tail)
        if match is not None:
            try:
                return int(match.group(1))
            except (TypeError, ValueError):
                return None

        if '"frame"' not in raw_line:
            return None
        try:
            payload = json.loads(raw_line)
        except json.JSONDecodeError:
            return None
        return cls._explicit_frame_for_record(payload)

    @classmethod
    def _frame_number_from_raw_bytes(cls, raw_line: bytes) -> Optional[int]:
        head = raw_line[:128]
        match = cls._FRAME_FIRST_BYTES_PATTERN.search(head)
        if match is not None:
            try:
                return int(match.group(1))
            except (TypeError, ValueError):
                return None
        tail = raw_line[-128:] if len(raw_line) > 128 else raw_line
        match = cls._FRAME_LAST_BYTES_PATTERN.search(tail)
        if match is not None:
            try:
                return int(match.group(1))
            except (TypeError, ValueError):
                return None

        if b'"frame"' not in raw_line:
            return None
        try:
            payload = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return cls._explicit_frame_for_record(payload)

    def _remove_frames_matching(self, should_remove: Callable[[int], bool]) -> int:
        self._flush_active_buffers_for_path(self.store_path)
        if not self.store_path.exists():
            return 0

        with self._store_write_lock():
            if not self.store_path.exists():
                return 0
            try:
                self._ensure_explicit_frame_metadata()
            except AnnotationStoreError as exc:
                logger.error("%s", exc)
                return 0

            candidates = 0
            try:
                with self.store_path.open("rb") as source:
                    for raw_line in source:
                        frame_number = self._frame_number_from_raw_bytes(raw_line)
                        if frame_number is not None and should_remove(frame_number):
                            candidates += 1
            except OSError as exc:
                logger.error(
                    "Unable to scan annotation store %s for pruning: %s",
                    self.store_path,
                    exc,
                )
                return 0

            if candidates == 0:
                return 0

            removed = 0
            temp_path: Optional[Path] = None
            try:
                with self.store_path.open("rb") as source:
                    with tempfile.NamedTemporaryFile(
                        mode="wb",
                        dir=str(self.store_path.parent),
                        prefix=f"{self.store_path.name}.",
                        suffix=".tmp",
                        delete=False,
                    ) as destination:
                        temp_path = Path(destination.name)
                        for raw_line in source:
                            frame_number = self._frame_number_from_raw_bytes(raw_line)
                            if frame_number is not None and should_remove(frame_number):
                                removed += 1
                                continue
                            destination.write(raw_line)
                        destination.flush()
                        try:
                            os.fsync(destination.fileno())
                        except OSError:
                            pass
            except OSError as exc:
                logger.error(
                    "Unable to prune annotation store %s: %s",
                    self.store_path,
                    exc,
                )
                return 0

            try:
                if removed > 0 and temp_path is not None:
                    temp_path.replace(self.store_path)
                    try:
                        stat = self.store_path.stat()
                    except OSError:
                        AnnotationStore.invalidate_cache(self.store_path)
                    else:
                        new_sig = self._stat_signature(stat)
                        AnnotationStore._cache_set(
                            self.store_path,
                            {
                                "mtime": stat.st_mtime,
                                "size": stat.st_size,
                                "signature": new_sig,
                                "explicit_frame_signature": new_sig,
                            },
                        )
                return removed
            except OSError as exc:
                logger.error(
                    "Failed to rewrite annotation store %s: %s", self.store_path, exc
                )
                return 0
            finally:
                if temp_path is not None and temp_path.exists():
                    try:
                        temp_path.unlink(missing_ok=True)
                    except OSError:
                        pass

    def _write_lines_atomically(self, lines: Iterable[str]) -> None:
        temp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.store_path.parent),
                prefix=f"{self.store_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                temp_path = Path(fh.name)
                fh.writelines(lines)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            temp_path.replace(self.store_path)
        finally:
            if temp_path is not None and temp_path.exists():
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    @classmethod
    def for_frame_path(
        cls, frame_path: Union[str, Path], store_name: Optional[str] = None
    ) -> "AnnotationStore":
        frame_path = Path(frame_path)
        store_path = cls._derive_store_path(frame_path, store_name)
        return cls(store_path)

    @staticmethod
    def _derive_store_path(frame_path: Path, store_name: Optional[str] = None) -> Path:
        directory = frame_path.parent
        if store_name:
            raw_name = str(store_name).strip()
            cand_rel = Path(raw_name)
            if (
                not raw_name
                or cand_rel.is_absolute()
                or "/" in raw_name
                or "\\" in raw_name
                or cand_rel.name != raw_name
                or raw_name in {".", ".."}
            ):
                raise AnnotationStoreError(
                    f"Unsafe annotation_store name {store_name!r}; expected a plain filename inside {directory}."
                )
            resolved_dir = directory.resolve()
            target = (directory / raw_name).resolve()
            if target.parent != resolved_dir:
                raise AnnotationStoreError(
                    f"Annotation store path {target} escapes frame directory {resolved_dir}."
                )
            return directory / raw_name
        return directory / f"{directory.name}{AnnotationStore.STORE_SUFFIX}"

    @staticmethod
    def frame_number_from_path(frame_path: Union[str, Path]) -> Optional[int]:
        frame_path = Path(frame_path)
        parts = frame_path.stem.split("_")
        if not parts:
            return None
        candidate = parts[-1]
        if candidate.isdigit():
            return int(candidate)
        return None

    def append_frame(
        self,
        record: Dict[str, Any],
    ) -> None:
        """Append or update a single frame record."""
        self.append_frames((record,))

    def append_frames(
        self,
        records: Iterable[Dict[str, Any]],
    ) -> int:
        """Append multiple frame records (buffered when inside a write_session)."""
        encoded_entries: list[Tuple[Any, Optional[int], Dict[str, Any], bytes]] = []
        for record in records:
            frame = record.get("frame")
            if frame is None:
                raise AnnotationStoreError("Record must include a 'frame' key.")
            try:
                frame_key: Any = int(frame)
                offset_frame_key: Optional[int] = int(frame_key)
            except (TypeError, ValueError):
                frame_key = frame
                offset_frame_key = None
            first_key = next(iter(record), None)
            if first_key == "frame":
                serializable_record = record
            else:
                serializable_record = {"frame": record["frame"]}
                for k, v in record.items():
                    if k != "frame":
                        serializable_record[k] = v
            raw_line = (
                json.dumps(
                    serializable_record, ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8")
                + b"\n"
            )
            encoded_entries.append((frame_key, offset_frame_key, record, raw_line))

        if not encoded_entries:
            return 0

        canonical = self._canonical_path_key(self.store_path)
        active_session = self._find_active_session_for_path(canonical)
        if active_session is not None:
            buf = active_session._get_or_create_buffer(self)
            return buf.add_encoded(encoded_entries)

        return self._write_encoded_frames_to_disk(encoded_entries)

    def _write_encoded_frames_to_disk(
        self,
        encoded_entries: list[Tuple[Any, Optional[int], Dict[str, Any], bytes]],
    ) -> int:
        """Write pre-encoded NDJSON frame records to disk under the write lock."""
        if not encoded_entries:
            return 0

        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        with self._store_write_lock():
            pre_append_stat: Optional[os.stat_result] = None
            pre_append_signature: Optional[Tuple[int, int, int]] = None
            try:
                pre_append_stat = self.store_path.stat()
                pre_append_signature = self._stat_signature(pre_append_stat)
            except OSError:
                pre_append_stat = None
                pre_append_signature = None

            line_offsets: list[Tuple[Any, Optional[int], Dict[str, Any], int]] = []
            with self.store_path.open("ab+") as fh:
                fh.seek(0, os.SEEK_END)
                cursor = int(fh.tell())
                leading_newline = b""
                if cursor > 0:
                    fh.seek(cursor - 1)
                    if fh.read(1) != b"\n":
                        leading_newline = b"\n"
                        cursor += 1
                    fh.seek(0, os.SEEK_END)

                chunks: list[bytes] = []
                if leading_newline:
                    chunks.append(leading_newline)
                for frame_key, offset_frame_key, record, raw_line in encoded_entries:
                    line_offsets.append((frame_key, offset_frame_key, record, cursor))
                    chunks.append(raw_line)
                    cursor += len(raw_line)
                fh.write(b"".join(chunks))
                fh.flush()

            # Keep the cache in sync without re-reading the entire file (O(K) append).
            with AnnotationStore._CACHE_LOCK:
                cached = AnnotationStore._cache_get_locked(
                    self.store_path, promote=False
                )
                if cached:
                    cache_signature_matches = False
                    if pre_append_stat is not None:
                        cache_signature_matches = self._cache_matches_stat(
                            cached, pre_append_stat, signature_key="signature"
                        ) or self._cache_matches_stat(
                            cached,
                            pre_append_stat,
                            signature_key="latest_offset_signature",
                        )
                    if not cache_signature_matches:
                        AnnotationStore.invalidate_cache(self.store_path)
                        return len(encoded_entries)

                    records_complete = bool(cached.get("records_complete", False))
                    cached_records = cached.get("records")
                    records_map = (
                        cached_records
                        if records_complete and isinstance(cached_records, dict)
                        else None
                    )
                    try:
                        stat = self.store_path.stat()
                    except OSError:
                        AnnotationStore.invalidate_cache(self.store_path)
                        return len(encoded_entries)

                    new_signature = self._stat_signature(stat)
                    updated_cache = dict(cached)
                    updated_cache["mtime"] = stat.st_mtime
                    updated_cache["size"] = stat.st_size
                    updated_cache["signature"] = new_signature
                    updated_cache["records_complete"] = bool(records_complete)
                    if (
                        pre_append_signature is not None
                        and cached.get("explicit_frame_signature")
                        == pre_append_signature
                    ):
                        updated_cache["explicit_frame_signature"] = new_signature

                    latest_offsets = cached.get("latest_frame_offsets")
                    has_offsets = isinstance(latest_offsets, dict)
                    latest_cache = cached.get("latest_frame_cache")
                    has_fast_cache = isinstance(latest_cache, dict)
                    total_lines = cached.get("latest_total_lines")

                    for (
                        frame_key,
                        offset_frame_key,
                        record,
                        line_offset,
                    ) in line_offsets:
                        if records_map is not None:
                            records_map[frame_key] = record
                        if has_offsets and offset_frame_key is not None:
                            latest_offsets[offset_frame_key] = int(line_offset)
                            if has_fast_cache and offset_frame_key in latest_cache:
                                self._lru_frame_cache_put(
                                    latest_cache, offset_frame_key, record
                                )

                    if records_map is not None:
                        updated_cache["records"] = records_map
                    else:
                        updated_cache.pop("records", None)
                    if has_offsets:
                        updated_cache["latest_frame_offsets"] = latest_offsets
                        updated_cache["latest_offset_signature"] = new_signature
                        if isinstance(total_lines, int):
                            updated_cache["latest_total_lines"] = total_lines + len(
                                encoded_entries
                            )
                        if has_fast_cache:
                            updated_cache["latest_frame_cache"] = latest_cache
                    AnnotationStore._cache_set(self.store_path, updated_cache)

        return len(encoded_entries)

    def put_frame(
        self,
        frame: int,
        record: Dict[str, Any],
    ) -> None:
        """Upsert a single frame record in the append-only store."""
        try:
            frame_key = int(frame)
        except (TypeError, ValueError) as exc:
            raise AnnotationStoreError(f"Invalid frame number: {frame!r}") from exc
        payload = dict(record)
        payload["frame"] = frame_key
        self.append_frame(payload)

    def put_frames(
        self,
        records: Mapping[int, Dict[str, Any]],
    ) -> int:
        """Upsert multiple frame records in a single locked append."""
        if not records:
            return 0
        normalized: list[Dict[str, Any]] = []
        for frame, record in records.items():
            try:
                frame_key = int(frame)
            except (TypeError, ValueError) as exc:
                raise AnnotationStoreError(f"Invalid frame number: {frame!r}") from exc
            payload = dict(record)
            payload["frame"] = frame_key
            normalized.append(payload)
        return self.append_frames(normalized)

    def update_frame(
        self,
        frame: int,
        record: Dict[str, Any],
    ) -> None:
        """Replace the stored record for a frame, preserving line order."""
        self.update_frames({frame: record})

    def update_frames(self, updates: Mapping[int, Dict[str, Any]]) -> None:
        """Replace stored records for multiple frames in one streaming atomic rewrite."""
        if not updates:
            return
        self._flush_active_buffers_for_path(self.store_path)
        if not self.store_path.exists():
            raise AnnotationStoreError(f"Annotation store not found: {self.store_path}")

        normalized_updates: Dict[int, Dict[str, Any]] = {}
        for frame, record in updates.items():
            if frame is None:
                raise AnnotationStoreError("Frame is required to update a record.")
            try:
                frame_key = int(frame)
            except (TypeError, ValueError) as exc:
                raise AnnotationStoreError(f"Invalid frame number: {frame!r}") from exc
            replacement = dict(record)
            replacement["frame"] = frame_key
            normalized_updates[frame_key] = replacement

        with self._store_write_lock():
            if not self.store_path.exists():
                raise AnnotationStoreError(
                    f"Annotation store not found: {self.store_path}"
                )

            self._ensure_explicit_frame_metadata()
            try:
                pre_update_stat: Optional[os.stat_result] = self.store_path.stat()
            except OSError:
                pre_update_stat = None

            # Pass 1: locate the latest line index for each updated frame so we
            # preserve canonical order while deduplicating superseded rows.
            last_line_for_update: Dict[int, int] = {}
            try:
                with self.store_path.open("rb") as fh:
                    for line_idx, raw_line in enumerate(fh):
                        if not raw_line.strip():
                            continue
                        payload_frame = self._frame_number_from_raw_bytes(raw_line)
                        if payload_frame is None:
                            try:
                                parsed = json.loads(raw_line.decode("utf-8"))
                            except (UnicodeDecodeError, json.JSONDecodeError):
                                continue
                            payload_frame = self._explicit_frame_for_record(parsed)
                            if payload_frame is None:
                                raise AnnotationStoreError(
                                    f"Frame metadata missing while updating {self.store_path}."
                                )
                        if payload_frame in normalized_updates:
                            last_line_for_update[payload_frame] = line_idx
            except OSError as exc:
                raise AnnotationStoreError(
                    f"Failed to read annotation store {self.store_path}: {exc}"
                ) from exc

            missing_frames = set(normalized_updates) - set(last_line_for_update)
            if missing_frames:
                missing = ", ".join(str(frame) for frame in sorted(missing_frames))
                raise AnnotationStoreError(
                    f"Frame(s) {missing} not present in store {self.store_path}"
                )

            with AnnotationStore._CACHE_LOCK:
                prev_cached = AnnotationStore._cache_get_locked(
                    self.store_path, promote=False
                )
                prev_records = (
                    dict(prev_cached["records"])
                    if pre_update_stat is not None
                    and isinstance(prev_cached, dict)
                    and bool(prev_cached.get("records_complete", False))
                    and isinstance(prev_cached.get("records"), dict)
                    and self._cache_matches_stat(
                        prev_cached, pre_update_stat, signature_key="signature"
                    )
                    else None
                )

            def _iter_updated_lines() -> Iterable[str]:
                with self.store_path.open("r", encoding="utf-8", newline="\n") as fh:
                    for line_idx, raw_line in enumerate(fh):
                        stripped = raw_line.strip()
                        if not stripped:
                            yield (
                                raw_line if raw_line.endswith("\n") else f"{raw_line}\n"
                            )
                            continue
                        payload_frame = self._frame_number_from_raw_line(raw_line)
                        if payload_frame in normalized_updates:
                            if last_line_for_update[payload_frame] == line_idx:
                                yield (
                                    json.dumps(
                                        normalized_updates[payload_frame],
                                        ensure_ascii=False,
                                        separators=(",", ":"),
                                    )
                                    + "\n"
                                )
                            # Drop older superseded rows for updated frames.
                            continue
                        yield raw_line if raw_line.endswith("\n") else f"{raw_line}\n"

            try:
                self._write_lines_atomically(_iter_updated_lines())
            except OSError as exc:
                raise AnnotationStoreError(
                    f"Failed to rewrite annotation store {self.store_path}: {exc}"
                ) from exc

            try:
                stat = self.store_path.stat()
            except OSError:
                AnnotationStore.invalidate_cache(self.store_path)
                return

            new_sig = self._stat_signature(stat)
            if prev_records is not None:
                prev_records.update(normalized_updates)
                AnnotationStore._cache_set(
                    self.store_path,
                    {
                        "mtime": stat.st_mtime,
                        "size": stat.st_size,
                        "signature": new_sig,
                        "explicit_frame_signature": new_sig,
                        "records": prev_records,
                        "records_complete": True,
                    },
                )
            else:
                AnnotationStore._cache_set(
                    self.store_path,
                    {
                        "mtime": stat.st_mtime,
                        "size": stat.st_size,
                        "signature": new_sig,
                        "explicit_frame_signature": new_sig,
                    },
                )

    def compact(
        self,
        *,
        min_redundant_lines: int = 1,
        min_redundant_ratio: float = 0.0,
        sort_by_frame: bool = False,
    ) -> int:
        """Compact superseded duplicate frame rows in a streaming atomic rewrite.

        Returns the number of redundant lines removed.
        """
        self._flush_active_buffers_for_path(self.store_path)
        if not self.store_path.exists():
            return 0

        with self._store_write_lock():
            if not self.store_path.exists():
                return 0
            self._ensure_explicit_frame_metadata()
            try:
                pre_compact_stat: Optional[os.stat_result] = self.store_path.stat()
            except OSError:
                pre_compact_stat = None

            last_line_by_frame: Dict[int, int] = {}
            last_offset_by_frame: Dict[int, int] = {}
            total_valid_lines = 0
            try:
                with self.store_path.open("rb") as fh:
                    line_idx = 0
                    while True:
                        offset = int(fh.tell())
                        raw_line = fh.readline()
                        if raw_line == b"":
                            break
                        if raw_line.strip():
                            frame_num = self._frame_number_from_raw_bytes(raw_line)
                            if frame_num is not None:
                                total_valid_lines += 1
                                last_line_by_frame[frame_num] = line_idx
                                last_offset_by_frame[frame_num] = offset
                        line_idx += 1
            except OSError as exc:
                raise AnnotationStoreError(
                    f"Failed to scan annotation store {self.store_path}: {exc}"
                ) from exc

            unique_frames = len(last_line_by_frame)
            redundant = max(0, total_valid_lines - unique_frames)
            effective_min_redundant = (
                max(0, int(min_redundant_lines))
                if sort_by_frame
                else max(1, int(min_redundant_lines))
            )
            if redundant < effective_min_redundant:
                return 0
            if total_valid_lines > 0 and (
                float(redundant) / float(total_valid_lines)
            ) < float(min_redundant_ratio):
                return 0

            with AnnotationStore._CACHE_LOCK:
                prev_cached = AnnotationStore._cache_get_locked(
                    self.store_path, promote=False
                )
                prev_records = (
                    dict(prev_cached["records"])
                    if pre_compact_stat is not None
                    and isinstance(prev_cached, dict)
                    and bool(prev_cached.get("records_complete", False))
                    and isinstance(prev_cached.get("records"), dict)
                    and self._cache_matches_stat(
                        prev_cached, pre_compact_stat, signature_key="signature"
                    )
                    else None
                )

            keep_indices = set(last_line_by_frame.values())
            new_offsets: Dict[int, int] = {}
            temp_path: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=str(self.store_path.parent),
                    prefix=f"{self.store_path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as destination:
                    temp_path = Path(destination.name)
                    cursor = 0
                    if sort_by_frame:
                        with self.store_path.open("rb") as source:
                            for frame_num in sorted(last_offset_by_frame):
                                source.seek(last_offset_by_frame[frame_num])
                                raw_line = source.readline()
                                if not raw_line.endswith(b"\n"):
                                    raw_line += b"\n"
                                new_offsets[frame_num] = cursor
                                destination.write(raw_line)
                                cursor += len(raw_line)
                    else:
                        with self.store_path.open("rb") as source:
                            for line_idx, raw_line in enumerate(source):
                                if line_idx not in keep_indices:
                                    continue
                                frame_num = self._frame_number_from_raw_bytes(raw_line)
                                if frame_num is None:
                                    continue
                                if not raw_line.endswith(b"\n"):
                                    raw_line += b"\n"
                                new_offsets[frame_num] = cursor
                                destination.write(raw_line)
                                cursor += len(raw_line)
                    destination.flush()
                    try:
                        os.fsync(destination.fileno())
                    except OSError:
                        pass
                temp_path.replace(self.store_path)
            except OSError as exc:
                raise AnnotationStoreError(
                    f"Failed to compact annotation store {self.store_path}: {exc}"
                ) from exc
            finally:
                if temp_path is not None and temp_path.exists():
                    try:
                        temp_path.unlink(missing_ok=True)
                    except OSError:
                        pass

            try:
                stat = self.store_path.stat()
            except OSError:
                AnnotationStore.invalidate_cache(self.store_path)
                return redundant

            new_sig = self._stat_signature(stat)
            cache_payload: Dict[str, Any] = {
                "mtime": stat.st_mtime,
                "size": stat.st_size,
                "signature": new_sig,
                "explicit_frame_signature": new_sig,
                "latest_frame_offsets": new_offsets,
                "latest_offset_signature": new_sig,
                "latest_total_lines": len(new_offsets),
                "latest_frame_cache": {},
                "has_legacy_frameless": False,
            }
            if prev_records is not None:
                cache_payload["records"] = prev_records
                cache_payload["records_complete"] = True
            AnnotationStore._cache_set(self.store_path, cache_payload)
            return redundant

    def _ensure_latest_offsets(
        self,
    ) -> Tuple[
        Optional[Dict[int, int]],
        Optional[Dict[str, Any]],
        Optional[Tuple[int, int, int]],
    ]:
        """Build or reuse a cached frame-to-byte-offset map using binary I/O."""
        if not self.store_path.exists():
            return None, None, None
        try:
            stat = self.store_path.stat()
        except OSError:
            return None, None, None

        signature = self._stat_signature(stat)
        with AnnotationStore._CACHE_LOCK:
            cached_existing = AnnotationStore._cache_get_locked(
                self.store_path, promote=False
            )
            if isinstance(cached_existing, dict):
                latest_offsets = cached_existing.get("latest_frame_offsets")
                if cached_existing.get(
                    "latest_offset_signature"
                ) == signature and isinstance(latest_offsets, dict):
                    if not isinstance(cached_existing.get("latest_frame_cache"), dict):
                        cached_existing["latest_frame_cache"] = {}
                    # Promote LRU position under canonical key.
                    AnnotationStore._cache_get_locked(self.store_path, promote=True)
                    return latest_offsets, cached_existing, signature

        latest_offsets: Dict[int, int] = {}
        total_lines = 0
        has_legacy_frameless = False
        try:
            with self.store_path.open("rb") as fh:
                while True:
                    line_offset = int(fh.tell())
                    raw_line = fh.readline()
                    if raw_line == b"":
                        break
                    line_frame = self._frame_number_from_raw_bytes(raw_line)
                    if line_frame is None:
                        stripped = raw_line.strip()
                        if (
                            not has_legacy_frameless
                            and stripped.startswith(b"{")
                            and b'"frame"' not in stripped
                        ):
                            try:
                                parsed = json.loads(stripped.decode("utf-8"))
                            except (UnicodeDecodeError, json.JSONDecodeError):
                                parsed = None
                            if (
                                isinstance(parsed, dict)
                                and self._explicit_frame_for_record(parsed) is None
                            ):
                                has_legacy_frameless = True
                        continue
                    total_lines += 1
                    latest_offsets[line_frame] = line_offset
        except OSError:
            return None, None, None

        # Only publish into shared cache if the file did not change while scanning.
        try:
            post_stat = self.store_path.stat()
            file_unchanged = self._stat_signature(post_stat) == signature
        except OSError:
            file_unchanged = False

        with AnnotationStore._CACHE_LOCK:
            current = AnnotationStore._cache_get_locked(self.store_path, promote=False)
            if file_unchanged:
                cache_entry = dict(current) if isinstance(current, dict) else {}
                cache_entry["mtime"] = stat.st_mtime
                cache_entry["size"] = stat.st_size
                cache_entry["signature"] = signature
                cache_entry["latest_frame_offsets"] = latest_offsets
                cache_entry["latest_offset_signature"] = signature
                cache_entry["latest_total_lines"] = total_lines
                cache_entry["latest_frame_cache"] = {}
                cache_entry["has_legacy_frameless"] = has_legacy_frameless
                AnnotationStore._cache_set(self.store_path, cache_entry)
                return latest_offsets, cache_entry, signature

        ephemeral_entry: Dict[str, Any] = {
            "mtime": stat.st_mtime,
            "size": stat.st_size,
            "signature": signature,
            "latest_frame_offsets": latest_offsets,
            "latest_offset_signature": signature,
            "latest_total_lines": total_lines,
            "latest_frame_cache": {},
            "has_legacy_frameless": has_legacy_frameless,
        }
        return latest_offsets, ephemeral_entry, signature

    def has_cached_index(self) -> bool:
        """Return True when the store's offset map or full records are already cached."""
        if not self.store_path.exists():
            return True
        try:
            stat = self.store_path.stat()
        except OSError:
            return False
        signature = self._stat_signature(stat)
        with AnnotationStore._CACHE_LOCK:
            cached = AnnotationStore._cache_get_locked(self.store_path, promote=False)
            if not isinstance(cached, dict):
                return False
            if cached.get("migration_in_memory") and isinstance(
                cached.get("records"), dict
            ):
                return True
            if cached.get("records_complete") and self._cache_matches_stat(
                cached, stat, signature_key="signature"
            ):
                return True
            return cached.get("latest_offset_signature") == signature and isinstance(
                cached.get("latest_frame_offsets"), dict
            )

    def prewarm_index(self) -> bool:
        """Build or reuse the lightweight binary offset index (safe on worker threads)."""
        offsets, _entry, _sig = self._ensure_latest_offsets()
        return offsets is not None

    def scan_records_containing_bytes(
        self,
        needles: Iterable[bytes],
        *,
        record_predicate: Optional[Callable[[Dict[str, Any]], bool]] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """Stream-scan latest records containing any byte needle without full JSON parse.

        Preserves exact latest-row semantics: if a later line for the same frame
        no longer contains any needle, the earlier match is cleared. Also warms
        the store's byte-offset cache during the same sequential pass.
        """
        needle_tuple = tuple(bytes(n) for n in needles if n)
        if not needle_tuple:
            return {}

        buffered = self._snapshot_buffered_records()
        cached_records = self._cached_records_or_empty()
        if cached_records:
            matched: Dict[int, Dict[str, Any]] = {}
            for frame_key, rec in cached_records.items():
                if not isinstance(rec, dict):
                    continue
                try:
                    f_int = int(frame_key)
                except (TypeError, ValueError):
                    continue
                if record_predicate is not None:
                    if record_predicate(rec):
                        matched[f_int] = rec
                else:
                    matched[f_int] = rec
            for frame_key, rec in buffered.items():
                if not isinstance(rec, dict):
                    continue
                try:
                    f_int = int(frame_key)
                except (TypeError, ValueError):
                    continue
                if record_predicate is None or record_predicate(rec):
                    matched[f_int] = rec
                else:
                    matched.pop(f_int, None)
            return matched

        if not self.store_path.exists():
            matched = {}
            for frame_key, rec in buffered.items():
                if not isinstance(rec, dict):
                    continue
                try:
                    f_int = int(frame_key)
                except (TypeError, ValueError):
                    continue
                if record_predicate is None or record_predicate(rec):
                    matched[f_int] = rec
            return matched

        try:
            stat = self.store_path.stat()
        except OSError:
            return {}
        signature = self._stat_signature(stat)

        latest_offsets: Dict[int, int] = {}
        matched_latest_offsets: Dict[int, int] = {}
        total_lines = 0
        has_legacy_frameless = False

        try:
            with self.store_path.open("rb") as fh:
                while True:
                    line_offset = int(fh.tell())
                    raw_line = fh.readline()
                    if raw_line == b"":
                        break
                    line_frame = self._frame_number_from_raw_bytes(raw_line)
                    if line_frame is None:
                        stripped = raw_line.strip()
                        if (
                            not has_legacy_frameless
                            and stripped.startswith(b"{")
                            and b'"frame"' not in stripped
                        ):
                            try:
                                parsed = json.loads(stripped.decode("utf-8"))
                            except (UnicodeDecodeError, json.JSONDecodeError):
                                parsed = None
                            if (
                                isinstance(parsed, dict)
                                and self._explicit_frame_for_record(parsed) is None
                            ):
                                has_legacy_frameless = True
                        continue
                    total_lines += 1
                    latest_offsets[line_frame] = line_offset
                    if any(needle in raw_line for needle in needle_tuple):
                        matched_latest_offsets[line_frame] = line_offset
                    else:
                        matched_latest_offsets.pop(line_frame, None)
        except OSError:
            return {}

        if has_legacy_frameless:
            loaded = self._load_records()
            matched = {}
            for frame_key, rec in loaded.items():
                if not isinstance(rec, dict):
                    continue
                try:
                    f_int = int(frame_key)
                except (TypeError, ValueError):
                    continue
                if record_predicate is None or record_predicate(rec):
                    matched[f_int] = rec
            for frame_key, rec in buffered.items():
                if not isinstance(rec, dict):
                    continue
                try:
                    f_int = int(frame_key)
                except (TypeError, ValueError):
                    continue
                if record_predicate is None or record_predicate(rec):
                    matched[f_int] = rec
                else:
                    matched.pop(f_int, None)
            return matched

        # Publish the warmed offset index into the shared cache when unchanged.
        try:
            post_stat = self.store_path.stat()
            file_unchanged = self._stat_signature(post_stat) == signature
        except OSError:
            file_unchanged = False

        if file_unchanged:
            with AnnotationStore._CACHE_LOCK:
                current = AnnotationStore._cache_get_locked(
                    self.store_path, promote=False
                )
                if not (
                    isinstance(current, dict)
                    and current.get("latest_offset_signature") == signature
                    and isinstance(current.get("latest_frame_offsets"), dict)
                ):
                    cache_entry = dict(current) if isinstance(current, dict) else {}
                    cache_entry["mtime"] = stat.st_mtime
                    cache_entry["size"] = stat.st_size
                    cache_entry["signature"] = signature
                    cache_entry["latest_frame_offsets"] = latest_offsets
                    cache_entry["latest_offset_signature"] = signature
                    cache_entry["latest_total_lines"] = total_lines
                    cache_entry["latest_frame_cache"] = {}
                    cache_entry["has_legacy_frameless"] = False
                    AnnotationStore._cache_set(self.store_path, cache_entry)

        results: Dict[int, Dict[str, Any]] = {}
        if matched_latest_offsets:
            seeks = sorted(
                ((offset, frame) for frame, offset in matched_latest_offsets.items()),
                key=lambda item: item[0],
            )
            try:
                with self.store_path.open("rb") as fh:
                    for offset, frame in seeks:
                        fh.seek(offset)
                        raw_line = fh.readline()
                        try:
                            data = json.loads(raw_line.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            continue
                        if not isinstance(data, dict):
                            continue
                        if record_predicate is not None and not record_predicate(data):
                            continue
                        results[int(frame)] = data
            except OSError:
                pass

        for frame_key, rec in buffered.items():
            if not isinstance(rec, dict):
                continue
            try:
                f_int = int(frame_key)
            except (TypeError, ValueError):
                continue
            if record_predicate is None or record_predicate(rec):
                results[f_int] = rec
            else:
                results.pop(f_int, None)
        return results

    def stats(self) -> Dict[str, Any]:
        """Return lightweight store metrics (unique frames, total/redundant lines, size)."""
        self._flush_active_buffers_for_path(self.store_path)
        if not self.store_path.exists():
            return {
                "exists": False,
                "size_bytes": 0,
                "unique_frames": 0,
                "total_lines": 0,
                "redundant_lines": 0,
            }
        offsets, cache_entry, _sig = self._ensure_latest_offsets()
        if offsets is None or cache_entry is None:
            return {
                "exists": False,
                "size_bytes": 0,
                "unique_frames": 0,
                "total_lines": 0,
                "redundant_lines": 0,
            }
        if cache_entry.get("has_legacy_frameless"):
            self._load_records()
            offsets, cache_entry, _sig = self._ensure_latest_offsets()
            if offsets is None or cache_entry is None:
                return {
                    "exists": False,
                    "size_bytes": 0,
                    "unique_frames": 0,
                    "total_lines": 0,
                    "redundant_lines": 0,
                }
        with AnnotationStore._CACHE_LOCK:
            unique_frames = len(offsets)
            total_lines = int(cache_entry.get("latest_total_lines", unique_frames))
            size_bytes = int(cache_entry.get("size", 0))
        return {
            "exists": True,
            "size_bytes": size_bytes,
            "unique_frames": unique_frames,
            "total_lines": total_lines,
            "redundant_lines": max(0, total_lines - unique_frames),
        }

    def get_frame(self, frame: int) -> Optional[Dict[str, Any]]:
        """Return the latest record for a frame if present."""
        records = self._load_records()
        try:
            frame_key = int(frame)
        except (TypeError, ValueError):
            frame_key = frame
        return records.get(frame_key)

    def has_frame_fast(self, frame: int) -> bool:
        """Return whether a frame exists in the store without JSON-decoding records."""
        try:
            frame_key = int(frame)
        except (TypeError, ValueError):
            return False
        if self._has_buffered_frame(frame_key):
            return True
        cached_records = self._cached_records_or_empty()
        if cached_records:
            return frame_key in cached_records
        offsets, cache_entry, _sig = self._ensure_latest_offsets()
        if offsets is None or cache_entry is None:
            return False
        if cache_entry.get("has_legacy_frameless"):
            return frame_key in self._load_records()
        with AnnotationStore._CACHE_LOCK:
            return frame_key in offsets

    def get_frame_fast(self, frame: int) -> Optional[Dict[str, Any]]:
        """Best-effort fast retrieval for a single frame without full-store parse.

        This path is optimized for UI-time lookups when the annotation store can be
        very large. It first checks active write buffers and cache, then builds/reuses
        a lightweight binary frame-to-byte-offset index and only parses the latest
        JSON line for the requested frame.
        """
        try:
            frame_key = int(frame)
        except (TypeError, ValueError):
            return None
        buffered = self._lookup_buffered_frame(frame_key)
        if buffered is not None:
            return buffered
        cached_records = self._cached_records_or_empty()
        if cached_records:
            return cached_records.get(frame_key)
        if not self.store_path.exists():
            return None

        for attempt in range(2):
            latest_offsets, cache_entry, sig = self._ensure_latest_offsets()
            if latest_offsets is None or cache_entry is None:
                return None
            if cache_entry.get("has_legacy_frameless"):
                return self._load_records().get(frame_key)

            with AnnotationStore._CACHE_LOCK:
                latest_cache = cache_entry.get("latest_frame_cache")
                if not isinstance(latest_cache, dict):
                    latest_cache = {}
                    cache_entry["latest_frame_cache"] = latest_cache
                cached_fast = latest_cache.get(frame_key)
                if isinstance(cached_fast, dict):
                    self._lru_frame_cache_put(latest_cache, frame_key, cached_fast)
                    return cached_fast
                offset = latest_offsets.get(frame_key)

            if offset is None:
                return None

            try:
                with self.store_path.open("rb") as fh:
                    fh.seek(int(offset))
                    raw_line = fh.readline()
                data = json.loads(raw_line.decode("utf-8"))
                explicit = self._explicit_frame_for_record(data)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                data = None
                explicit = None

            if explicit == frame_key and isinstance(data, dict):
                with AnnotationStore._CACHE_LOCK:
                    current = AnnotationStore._cache_get_locked(
                        self.store_path, promote=False
                    )
                    if (
                        isinstance(current, dict)
                        and current.get("latest_offset_signature") == sig
                    ):
                        target_cache = current.get("latest_frame_cache")
                        if not isinstance(target_cache, dict):
                            target_cache = {}
                            current["latest_frame_cache"] = target_cache
                        self._lru_frame_cache_put(target_cache, frame_key, data)
                return data

            # Retry once if the store changed on disk (e.g. concurrent compaction).
            if attempt == 0:
                try:
                    current_sig = self._stat_signature(self.store_path.stat())
                except OSError:
                    return None
                if current_sig != sig:
                    AnnotationStore.invalidate_cache(self.store_path)
                    continue
            return None
        return None

    def get_frames_fast(self, frames: Iterable[int]) -> Dict[int, Dict[str, Any]]:
        """Return records for multiple frames using cached offsets and sorted direct seeks."""
        frame_keys: Set[int] = set()
        for frame in frames:
            try:
                frame_keys.add(int(frame))
            except (TypeError, ValueError):
                continue
        if not frame_keys:
            return {}

        results: Dict[int, Dict[str, Any]] = {}
        buffered_records = self._snapshot_buffered_records()
        if buffered_records:
            for frame in list(frame_keys):
                buf_rec = buffered_records.get(frame)
                if isinstance(buf_rec, dict):
                    results[frame] = buf_rec
                    frame_keys.discard(frame)
            if not frame_keys:
                return results

        cached_records = self._cached_records_or_empty()
        if cached_records:
            for frame in frame_keys:
                cached = cached_records.get(frame)
                if isinstance(cached, dict):
                    results[frame] = cached
            return results

        if not self.store_path.exists():
            return results

        for attempt in range(2):
            latest_offsets, cache_entry, sig = self._ensure_latest_offsets()
            if latest_offsets is None or cache_entry is None:
                return results
            if cache_entry.get("has_legacy_frameless"):
                loaded = self._load_records()
                return {
                    frame: loaded[frame]
                    for frame in frame_keys
                    if isinstance(loaded.get(frame), dict)
                }

            pending_seeks: list[Tuple[int, int]] = []
            with AnnotationStore._CACHE_LOCK:
                latest_cache = cache_entry.get("latest_frame_cache")
                if not isinstance(latest_cache, dict):
                    latest_cache = {}
                    cache_entry["latest_frame_cache"] = latest_cache
                for frame in frame_keys:
                    if frame in results:
                        continue
                    cached_fast = latest_cache.get(frame)
                    if isinstance(cached_fast, dict):
                        results[frame] = cached_fast
                        continue
                    offset = latest_offsets.get(frame)
                    if offset is not None:
                        pending_seeks.append((int(offset), frame))

            if not pending_seeks:
                return results

            # Sort by file byte offset for sequential I/O locality.
            pending_seeks.sort(key=lambda item: item[0])
            decoded: list[Tuple[int, Dict[str, Any]]] = []
            saw_mismatch = False
            try:
                with self.store_path.open("rb") as fh:
                    for offset, frame in pending_seeks:
                        fh.seek(offset)
                        raw_line = fh.readline()
                        try:
                            data = json.loads(raw_line.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            saw_mismatch = True
                            continue
                        explicit = self._explicit_frame_for_record(data)
                        if explicit != frame or not isinstance(data, dict):
                            saw_mismatch = True
                            continue
                        results[frame] = data
                        decoded.append((frame, data))
            except OSError:
                saw_mismatch = True

            if decoded:
                with AnnotationStore._CACHE_LOCK:
                    current = AnnotationStore._cache_get_locked(
                        self.store_path, promote=False
                    )
                    if (
                        isinstance(current, dict)
                        and current.get("latest_offset_signature") == sig
                    ):
                        target_cache = current.get("latest_frame_cache")
                        if not isinstance(target_cache, dict):
                            target_cache = {}
                            current["latest_frame_cache"] = target_cache
                        for frame, data in decoded:
                            self._lru_frame_cache_put(target_cache, frame, data)

            if saw_mismatch and attempt == 0:
                try:
                    current_sig = self._stat_signature(self.store_path.stat())
                except OSError:
                    return results
                if current_sig != sig:
                    AnnotationStore.invalidate_cache(self.store_path)
                    continue
            return results

        return results

    def iter_frames(self) -> Iterable[int]:
        records = self._load_records()
        with AnnotationStore._CACHE_LOCK:
            return list(records.keys())

    def iter_records(self) -> Dict[int, Dict[str, Any]]:
        """Return the deduplicated mapping of frame -> latest record."""
        return self._load_records()

    def iter_frame_numbers_fast(self) -> Iterable[int]:
        """Yield frame numbers without fully parsing large annotation records."""
        buffered_frames = self._snapshot_buffered_frame_numbers()
        cached_records = self._cached_records_or_empty()
        if cached_records:
            with AnnotationStore._CACHE_LOCK:
                base_frames = list(cached_records.keys())
            if not buffered_frames:
                return base_frames
            seen = set(base_frames)
            base_frames.extend(f for f in buffered_frames if f not in seen)
            return base_frames
        offsets, cache_entry, _sig = self._ensure_latest_offsets()
        if offsets is None or cache_entry is None:
            return list(buffered_frames)
        if cache_entry.get("has_legacy_frameless"):
            loaded = self._load_records()
            with AnnotationStore._CACHE_LOCK:
                base_frames = list(loaded.keys())
            if not buffered_frames:
                return base_frames
            seen = set(base_frames)
            base_frames.extend(f for f in buffered_frames if f not in seen)
            return base_frames
        with AnnotationStore._CACHE_LOCK:
            base_frames = list(offsets.keys())
        if not buffered_frames:
            return base_frames
        seen = set(base_frames)
        base_frames.extend(f for f in buffered_frames if f not in seen)
        return base_frames

    def _cached_records_or_empty(self) -> Dict[int, Dict[str, Any]]:
        cached = AnnotationStore._cache_get(self.store_path)
        if not (
            cached
            and isinstance(cached.get("records"), dict)
            and (
                bool(cached.get("migration_in_memory", False))
                or bool(cached.get("records_complete", False))
            )
        ):
            return {}
        if bool(cached.get("migration_in_memory", False)):
            return cached["records"]
        try:
            stat = self.store_path.stat()
        except OSError:
            AnnotationStore.invalidate_cache(self.store_path)
            return {}
        if not self._cache_matches_stat(cached, stat, signature_key="signature"):
            AnnotationStore.invalidate_cache(self.store_path)
            return {}
        return cached["records"]

    def _load_records(self, force_reload: bool = False) -> Dict[int, Dict[str, Any]]:
        self._flush_active_buffers_for_path(self.store_path)
        for attempt in range(2):
            if not self.store_path.exists():
                return self._cached_records_or_empty()

            try:
                stat = self.store_path.stat()
            except FileNotFoundError:
                AnnotationStore.invalidate_cache(self.store_path)
                if attempt == 0:
                    continue
                return self._cached_records_or_empty()

            cached = AnnotationStore._cache_get(self.store_path)
            cached_records = (
                cached.get("records")
                if isinstance(cached, dict) and isinstance(cached.get("records"), dict)
                else None
            )
            cached_complete = (
                bool(cached.get("records_complete", False))
                if isinstance(cached, dict)
                else False
            )
            if (
                cached
                and cached.get("migration_in_memory")
                and cached_records is not None
            ):
                return cached_records
            if (
                not force_reload
                and cached
                and cached_records is not None
                and cached_complete
                and self._cache_matches_stat(cached, stat, signature_key="signature")
            ):
                return cached_records

            # Only pay the migration cost when the cache is stale or missing.
            # This avoids re-reading large NDJSON stores on every frame render.
            self._ensure_explicit_frame_metadata()
            cached = AnnotationStore._cache_get(self.store_path)
            cached_records = (
                cached.get("records")
                if isinstance(cached, dict) and isinstance(cached.get("records"), dict)
                else None
            )
            if (
                cached
                and cached.get("migration_in_memory")
                and cached_records is not None
            ):
                return cached_records
            try:
                stat = self.store_path.stat()
            except FileNotFoundError:
                AnnotationStore.invalidate_cache(self.store_path)
                if attempt == 0:
                    continue
                return self._cached_records_or_empty()

            records: Dict[int, Dict[str, Any]] = {}
            try:
                with self.store_path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            logger.warning(
                                "Skipping invalid annotation store line in %s",
                                self.store_path,
                            )
                            continue
                        frame = self._explicit_frame_for_record(data)
                        if frame is None:
                            logger.warning(
                                "Skipping annotation store row without explicit frame in %s",
                                self.store_path,
                            )
                            continue
                        records[int(frame)] = data
            except FileNotFoundError:
                AnnotationStore.invalidate_cache(self.store_path)
                if attempt == 0:
                    continue
                return self._cached_records_or_empty()

            new_sig = self._stat_signature(stat)
            AnnotationStore._cache_set(
                self.store_path,
                {
                    "mtime": stat.st_mtime,
                    "size": stat.st_size,
                    "signature": new_sig,
                    "records": records,
                    "records_complete": True,
                    "explicit_frame_signature": new_sig,
                },
            )
            return records

        return self._cached_records_or_empty()

    @staticmethod
    def _normalize_protected_frames(
        protected_frames: Optional[Iterable[int]],
    ) -> Set[int]:
        protected: Set[int] = set()
        if protected_frames is None:
            return protected
        for frame in protected_frames:
            if frame is None:
                continue
            try:
                protected.add(int(frame))
            except (TypeError, ValueError):
                logger.warning(
                    "Ignoring non-integer protected frame entry %r during store pruning.",
                    frame,
                )
        return protected

    def remove_frames_after(
        self,
        frame_threshold: int,
        protected_frames: Optional[Iterable[int]] = None,
    ) -> int:
        """Remove frames greater than the threshold from the store unless protected.

        Args:
            frame_threshold: Highest frame index to retain. Frames with a value
                greater than this number are removed.
            protected_frames: Optional iterable of frame numbers that should never
                be removed, even if they are greater than ``frame_threshold``.

        Returns:
            The number of store records that were removed.
        """
        protected = self._normalize_protected_frames(protected_frames)

        return self._remove_frames_matching(
            lambda frame_number: (
                frame_number > frame_threshold and frame_number not in protected
            )
        )

    def remove_frames_in_range(
        self,
        start_frame: int,
        end_frame: Optional[int],
        protected_frames: Optional[Iterable[int]] = None,
    ) -> int:
        """Remove frames in a specific inclusive range unless protected.

        Args:
            start_frame: Lowest frame index to remove.
            end_frame: Highest frame index to remove. When None, remove frames
                greater than or equal to ``start_frame``.
            protected_frames: Optional iterable of frame numbers that should never
                be removed, even if they are in range.

        Returns:
            The number of store records that were removed.
        """
        protected = self._normalize_protected_frames(protected_frames)

        def _should_remove(frame_number: int) -> bool:
            if frame_number in protected:
                return False
            if end_frame is None:
                return frame_number >= start_frame
            return start_frame <= frame_number <= end_frame

        return self._remove_frames_matching(_should_remove)

    def remove_frames_outside_range(
        self,
        start_frame: int,
        end_frame: int,
        protected_frames: Optional[Iterable[int]] = None,
    ) -> int:
        """Remove frames strictly outside ``[start_frame, end_frame]`` unless protected.

        Args:
            start_frame: Lowest frame index to retain (inclusive).
            end_frame: Highest frame index to retain (inclusive).
            protected_frames: Optional iterable of frame numbers that should never
                be removed, even if outside ``[start_frame, end_frame]``.

        Returns:
            The number of store records that were removed.
        """
        lo = min(int(start_frame), int(end_frame))
        hi = max(int(start_frame), int(end_frame))
        protected = self._normalize_protected_frames(protected_frames)

        return self._remove_frames_matching(
            lambda frame_number: (
                (frame_number < lo or frame_number > hi)
                and frame_number not in protected
            )
        )

    def write_stub(
        self,
        frame_file: Union[str, Path],
        frame: int,
        record: Dict[str, Any],
    ) -> None:
        frame_file = Path(frame_file)
        stub = {
            "annotation_store": self.store_path.name,
            "frame": frame,
            "version": AnnotationStore.STUB_VERSION,
            "imagePath": record.get("imagePath"),
            "imageHeight": record.get("imageHeight"),
            "imageWidth": record.get("imageWidth"),
        }
        if record.get("caption") is not None:
            stub["caption"] = record["caption"]
        if record.get("flags"):
            stub["flags"] = record["flags"]
        atomic_write_json(
            frame_file,
            stub,
            indent=None,
            ensure_ascii=True,
            separators=(",", ":"),
        )


def _record_to_labelme_payload(record: Dict[str, Any]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "version": record.get("version") or "annolid",
        "flags": record.get("flags", {}),
        "shapes": record.get("shapes", []),
        "imagePath": record.get("imagePath"),
        "imageData": record.get("imageData"),
        "imageHeight": record.get("imageHeight"),
        "imageWidth": record.get("imageWidth"),
        "caption": record.get("caption"),
    }

    for key, value in (record.get("otherData") or {}).items():
        payload[key] = value

    return payload


def _load_from_store(path: Path) -> Dict[str, Any]:
    frame = AnnotationStore.frame_number_from_path(path)
    if frame is None:
        raise AnnotationStoreError(f"Cannot infer frame number from path {path}")
    store = AnnotationStore.for_frame_path(path)
    record = store.get_frame_fast(frame)
    if record is None:
        raise AnnotationStoreError(
            f"Frame {frame} not present in store {store.store_path}"
        )
    return _record_to_labelme_payload(record)


def _resolve_stub(data: Dict[str, Any], source: Union[str, Path]) -> Dict[str, Any]:
    annotation_store = data.get("annotation_store")
    if not annotation_store:
        return data

    frame = data.get("frame")
    if frame is None:
        raise AnnotationStoreError("Annotation stub missing frame identifier.")

    store = AnnotationStore.for_frame_path(source, annotation_store)
    record = store.get_frame_fast(frame)
    if record is None and not isinstance(frame, int):
        try:
            int(frame)
        except (TypeError, ValueError):
            record = store.get_frame(frame)
    if record is None:
        raise AnnotationStoreError(
            f"Frame {frame} not present in store {store.store_path}"
        )

    return _record_to_labelme_payload(record)


def load_labelme_json(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a labelme-style JSON file with annotation store support."""
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = _ORIGINAL_JSON_LOAD(fh)
    except FileNotFoundError:
        return _load_from_store(path)

    if not isinstance(data, dict) or "annotation_store" not in data:
        return data

    return _resolve_stub(data, path)


def _patched_json_load(fp, *args, **kwargs):
    result = _ORIGINAL_JSON_LOAD(fp, *args, **kwargs)
    if (
        not isinstance(result, dict)
        or "annotation_store" not in result
        or "shapes" in result
    ):
        return result
    if os.environ.get("ANNOLID_DISABLE_JSON_LOAD_SHIM", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        return result

    source_name = getattr(fp, "name", None)
    if not source_name or not isinstance(source_name, (str, os.PathLike)):
        return result

    try:
        return _resolve_stub(result, Path(source_name))
    except AnnotationStoreError as exc:
        logger.warning(
            "Failed to resolve annotation store reference for %s: %s", source_name, exc
        )
        return result


if not getattr(json, "_annolid_store_patched", False):
    json._annolid_store_patched = True
    json.load = _patched_json_load
