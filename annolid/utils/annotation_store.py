"""Append-only NDJSON annotation store with lazy binary indexing and write-behind sessions."""

from __future__ import annotations

import json as json
import os
import tempfile
import threading
from pathlib import Path
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    Iterable,
    Mapping,
    Optional,
    Set,
    Tuple,
    Union,
)

from annolid.utils.annotation_store_codec import (
    STORE_SUFFIX as STORE_SUFFIX,
    STUB_VERSION as STUB_VERSION,
    AnnotationStoreError as AnnotationStoreError,
    _FRAME_FIRST_BYTES_PATTERN as _FRAME_FIRST_BYTES_PATTERN,
    _FRAME_FIRST_PATTERN as _FRAME_FIRST_PATTERN,
    _FRAME_LAST_BYTES_PATTERN as _FRAME_LAST_BYTES_PATTERN,
    _FRAME_LAST_PATTERN as _FRAME_LAST_PATTERN,
    _FRAME_PATTERN as _FRAME_PATTERN,
    _ORIGINAL_JSON_LOAD as _ORIGINAL_JSON_LOAD,
    _load_from_store as _load_from_store,
    _patched_json_load as _patched_json_load,
    _record_to_labelme_payload as _record_to_labelme_payload,
    _resolve_stub as _resolve_stub,
    apply_buffered_needle_overlay as apply_buffered_needle_overlay,
    binary_stream_needs_frame_migration as binary_stream_needs_frame_migration,
    build_labelme_stub_payload as build_labelme_stub_payload,
    decode_ndjson_frame_record as decode_ndjson_frame_record,
    derive_store_path as derive_store_path,
    discover_manual_seed_frames as discover_manual_seed_frames,
    encode_frame_record as encode_frame_record,
    encode_frame_records as encode_frame_records,
    explicit_frame_for_record as explicit_frame_for_record,
    filter_records_by_byte_needles as filter_records_by_byte_needles,
    frame_key_for_record as frame_key_for_record,
    frame_number_from_path as frame_number_from_path,
    frame_number_from_raw_bytes as frame_number_from_raw_bytes,
    frame_number_from_raw_line as frame_number_from_raw_line,
    install_labelme_json_store_hook as install_labelme_json_store_hook,
    is_legacy_frameless_raw_bytes as is_legacy_frameless_raw_bytes,
    iter_updated_ndjson_bytes as iter_updated_ndjson_bytes,
    iter_updated_ndjson_lines as iter_updated_ndjson_lines,
    legacy_frame_for_index as legacy_frame_for_index,
    load_labelme_json as load_labelme_json,
    merge_frame_numbers as merge_frame_numbers,
    migrate_raw_lines_with_explicit_frames as migrate_raw_lines_with_explicit_frames,
    normalize_byte_needles as normalize_byte_needles,
    normalize_protected_frames as normalize_protected_frames,
    normalize_put_record as normalize_put_record,
    normalize_put_records as normalize_put_records,
    normalize_update_records as normalize_update_records,
    parse_ndjson_records_stream as parse_ndjson_records_stream,
    raw_bytes_contain_any_needle as raw_bytes_contain_any_needle,
    raw_lines_need_frame_migration as raw_lines_need_frame_migration,
    read_matched_offsets_from_stream as read_matched_offsets_from_stream,
    record_matches_byte_needles as record_matches_byte_needles,
    scan_compaction_index as scan_compaction_index,
    scan_latest_frame_offsets as scan_latest_frame_offsets,
    scan_update_line_indices as scan_update_line_indices,
    serialize_record_line as serialize_record_line,
)
from annolid.utils.annotation_store_locking import (
    AnnotationStoreWriteSession as AnnotationStoreWriteSession,
    _ACTIVE_BUFFERS as _ACTIVE_BUFFERS,
    _ACTIVE_BUFFERS_LOCK as _ACTIVE_BUFFERS_LOCK,
    _LIVE_SESSIONS as _LIVE_SESSIONS,
    _PATH_LOCKS as _PATH_LOCKS,
    _PATH_LOCKS_GUARD as _PATH_LOCKS_GUARD,
    _THREAD_LOCK_STATE as _THREAD_LOCK_STATE,
    _THREAD_SESSIONS as _THREAD_SESSIONS,
    _StoreWriteBuffer as _StoreWriteBuffer,
    _acquire_file_lock as _acquire_file_lock,
    _active_buffer_signature_for_path as _active_buffer_signature_for_path,
    _active_buffers_for_path as _active_buffers_for_path,
    _buffered_mtime_ns_for_path as _buffered_mtime_ns_for_path,
    _canonical_path_key as _canonical_path_key,
    _fcntl as _fcntl,
    _find_active_session_for_path as _find_active_session_for_path,
    _flush_active_buffers_for_path as _flush_active_buffers_for_path,
    _flush_all_active_buffers as _flush_all_active_buffers,
    _flush_live_sessions_on_exit as _flush_live_sessions_on_exit,
    _get_path_lock as _get_path_lock,
    _get_thread_session_stack as _get_thread_session_stack,
    _has_buffered_frame_for_path as _has_buffered_frame_for_path,
    _lock_file_path as _lock_file_path,
    _lookup_buffered_frame_for_path as _lookup_buffered_frame_for_path,
    _msvcrt as _msvcrt,
    _register_active_buffer as _register_active_buffer,
    _release_file_lock as _release_file_lock,
    _resolve_session_store_path as _resolve_session_store_path,
    _snapshot_buffered_frame_numbers_for_path as _snapshot_buffered_frame_numbers_for_path,
    _snapshot_buffered_records_for_path as _snapshot_buffered_records_for_path,
    _unregister_active_buffer as _unregister_active_buffer,
    store_write_lock as store_write_lock,
)
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.logger import logger


class AnnotationStore:
    """Append-only NDJSON store for per-frame annotations with lazy binary indexing."""

    STORE_SUFFIX = STORE_SUFFIX
    STUB_VERSION = STUB_VERSION
    _CACHE: ClassVar[Dict[Path, Dict[str, Any]]] = {}
    _CACHE_LOCK = threading.RLock()
    _PATH_LOCKS = _PATH_LOCKS
    _PATH_LOCKS_GUARD = _PATH_LOCKS_GUARD
    _THREAD_LOCK_STATE = _THREAD_LOCK_STATE
    _THREAD_SESSIONS = _THREAD_SESSIONS
    _ACTIVE_BUFFERS = _ACTIVE_BUFFERS
    _ACTIVE_BUFFERS_LOCK = _ACTIVE_BUFFERS_LOCK
    _LIVE_SESSIONS = _LIVE_SESSIONS
    _MAX_CACHE_ENTRIES = 32
    _MAX_FAST_FRAME_CACHE_ENTRIES = 512
    _FRAME_PATTERN = _FRAME_PATTERN
    _FRAME_FIRST_PATTERN = _FRAME_FIRST_PATTERN
    _FRAME_LAST_PATTERN = _FRAME_LAST_PATTERN
    _FRAME_FIRST_BYTES_PATTERN = _FRAME_FIRST_BYTES_PATTERN
    _FRAME_LAST_BYTES_PATTERN = _FRAME_LAST_BYTES_PATTERN

    def __init__(self, store_path: Union[str, Path]):
        self.store_path = Path(store_path)

    @staticmethod
    def _canonical_path_key(path: Path) -> Path:
        return _canonical_path_key(path)

    @classmethod
    def _get_path_lock(cls, path: Path) -> threading.RLock:
        return _get_path_lock(path)

    def _path_lock(self) -> threading.RLock:
        return self._get_path_lock(self.store_path)

    @classmethod
    def _lock_file_path(cls, path: Path) -> Optional[Path]:
        return _lock_file_path(path)

    @staticmethod
    def _acquire_os_file_lock(fh: Any) -> None:
        _acquire_file_lock(fh)

    @staticmethod
    def _release_os_file_lock(fh: Any) -> None:
        _release_file_lock(fh)

    def _store_write_lock(self):
        """Serialize mutating store operations across threads and processes."""
        return store_write_lock(
            self.store_path,
            lock_file_path_fn=self._lock_file_path,
            acquire_fn=self._acquire_os_file_lock,
            release_fn=self._release_os_file_lock,
        )

    @classmethod
    def _resolve_session_store_path(
        cls, target: Optional[Union[str, Path, "AnnotationStore"]]
    ) -> Optional[Path]:
        return _resolve_session_store_path(target, store_suffix=cls.STORE_SUFFIX)

    @classmethod
    def _get_thread_session_stack(cls) -> list[AnnotationStoreWriteSession]:
        return _get_thread_session_stack()

    @classmethod
    def _find_active_session_for_path(
        cls, canonical_path: Path
    ) -> Optional[AnnotationStoreWriteSession]:
        return _find_active_session_for_path(canonical_path)

    @classmethod
    def _register_active_buffer(
        cls, canonical_path: Path, buf: _StoreWriteBuffer
    ) -> None:
        _register_active_buffer(canonical_path, buf)

    @classmethod
    def _unregister_active_buffer(
        cls, canonical_path: Path, buf: _StoreWriteBuffer
    ) -> None:
        _unregister_active_buffer(canonical_path, buf)

    @classmethod
    def _active_buffers_for_path(cls, path: Path) -> list[_StoreWriteBuffer]:
        return _active_buffers_for_path(path)

    def active_buffer_signature(self) -> Tuple[int, int]:
        """Return ``(buffered_frame_count, max_last_write_ns)`` for live write sessions."""
        return _active_buffer_signature_for_path(self.store_path)

    @classmethod
    def _flush_active_buffers_for_path(cls, path: Path) -> int:
        return _flush_active_buffers_for_path(path)

    @classmethod
    def flush_active_buffers(cls, path: Optional[Union[str, Path]] = None) -> int:
        """Flush buffered writes for one store path or all active write sessions."""
        if path is not None:
            resolved = cls._resolve_session_store_path(path)
            if resolved is None:
                return 0
            return cls._flush_active_buffers_for_path(resolved)
        return _flush_all_active_buffers()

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
        return _buffered_mtime_ns_for_path(self.store_path)

    def _lookup_buffered_frame(self, frame_key: Any) -> Optional[Dict[str, Any]]:
        return _lookup_buffered_frame_for_path(self.store_path, frame_key)

    def _has_buffered_frame(self, frame_key: Any) -> bool:
        return _has_buffered_frame_for_path(self.store_path, frame_key)

    def _snapshot_buffered_records(self) -> Dict[Any, Dict[str, Any]]:
        return _snapshot_buffered_records_for_path(self.store_path)

    def _snapshot_buffered_frame_numbers(self) -> Set[int]:
        return _snapshot_buffered_frame_numbers_for_path(self.store_path)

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
        return discover_manual_seed_frames(self.store_path.parent)

    def _legacy_frame_for_index(self, record_index: int) -> Optional[int]:
        return legacy_frame_for_index(
            record_index, manual_seeds_fn=self._discover_manual_seed_frames
        )

    @staticmethod
    def _explicit_frame_for_record(record: Any) -> Optional[int]:
        return explicit_frame_for_record(record)

    def _frame_key_for_record(
        self, record: Dict[str, Any], fallback_index: Optional[int] = None
    ) -> Optional[int]:
        return frame_key_for_record(
            record,
            fallback_index,
            legacy_frame_fn=self._legacy_frame_for_index,
        )

    def _ensure_explicit_frame_metadata(self, *, _flush_buffers: bool = True) -> None:
        if _flush_buffers:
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

            try:
                with self.store_path.open("rb") as fh:
                    needs_migration = binary_stream_needs_frame_migration(fh)
            except OSError as exc:
                raise AnnotationStoreError(
                    f"Failed to read annotation store {self.store_path}: {exc}"
                ) from exc

            if not needs_migration:
                cache_entry = (
                    dict(cached)
                    if isinstance(cached, dict)
                    and self._cache_matches_stat(
                        cached, initial_stat, signature_key="signature"
                    )
                    else {}
                )
                cache_entry["mtime"] = initial_stat.st_mtime
                cache_entry["size"] = initial_stat.st_size
                cache_entry["signature"] = initial_signature
                cache_entry["explicit_frame_signature"] = initial_signature
                AnnotationStore._cache_set(self.store_path, cache_entry)
                return

            try:
                raw_lines = self.store_path.read_text(
                    encoding="utf-8", errors="surrogateescape"
                ).splitlines()
            except OSError as exc:
                raise AnnotationStoreError(
                    f"Failed to read annotation store {self.store_path}: {exc}"
                ) from exc

            sorted_seeds = sorted(
                int(s) for s in self._discover_manual_seed_frames() if int(s) >= 0
            )

            def _infer_frame_fast(rec: Dict[str, Any], idx: int) -> Optional[int]:
                return frame_key_for_record(
                    rec,
                    idx,
                    legacy_frame_fn=lambda row_idx: legacy_frame_for_index(
                        row_idx, sorted_non_negative_seeds=sorted_seeds
                    ),
                )

            rewritten_lines, cache_records, needs_rewrite = (
                migrate_raw_lines_with_explicit_frames(
                    raw_lines,
                    infer_frame_fn=_infer_frame_fast,
                    store_path=self.store_path,
                )
            )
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
                    if not raw_lines_need_frame_migration(latest_lines):
                        AnnotationStore.invalidate_cache(self.store_path)
                        return
                except (
                    AnnotationStoreError,
                    OSError,
                    UnicodeError,
                    ValueError,
                    TypeError,
                ):
                    logger.debug(
                        "Failed to re-read annotation store %s after concurrent migration conflict",
                        self.store_path,
                        exc_info=True,
                    )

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
        return frame_number_from_raw_line(raw_line)

    @classmethod
    def _frame_number_from_raw_bytes(cls, raw_line: bytes) -> Optional[int]:
        return frame_number_from_raw_bytes(raw_line)

    def _remove_frames_matching(self, should_remove: Callable[[int], bool]) -> int:
        self._flush_active_buffers_for_path(self.store_path)
        if not self.store_path.exists():
            return 0

        with self._store_write_lock():
            if not self.store_path.exists():
                return 0
            try:
                self._ensure_explicit_frame_metadata(_flush_buffers=False)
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
                if removed > 0 and temp_path is not None:
                    self._copy_existing_mode(temp_path)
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
                    "Unable to prune annotation store %s: %s",
                    self.store_path,
                    exc,
                )
                raise AnnotationStoreError(
                    f"Failed to prune annotation store {self.store_path}: {exc}"
                ) from exc
            finally:
                if temp_path is not None and temp_path.exists():
                    try:
                        temp_path.unlink(missing_ok=True)
                    except OSError:
                        pass

    def _copy_existing_mode(self, temp_path: Path) -> None:
        try:
            mode = self.store_path.stat().st_mode & 0o777
            os.chmod(temp_path, mode)
        except OSError:
            pass

    def _write_lines_atomically(self, lines: Iterable[Union[str, bytes]]) -> None:
        temp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(self.store_path.parent),
                prefix=f"{self.store_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                temp_path = Path(fh.name)
                for chunk in lines:
                    if isinstance(chunk, (bytes, bytearray, memoryview)):
                        fh.write(chunk)
                    else:
                        fh.write(str(chunk).encode("utf-8", errors="surrogateescape"))
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            self._copy_existing_mode(temp_path)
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
        return derive_store_path(
            frame_path,
            store_name,
            store_suffix=AnnotationStore.STORE_SUFFIX,
        )

    @staticmethod
    def frame_number_from_path(frame_path: Union[str, Path]) -> Optional[int]:
        return frame_number_from_path(frame_path)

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
        encoded_entries = encode_frame_records(records)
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
                initial_size = int(fh.tell())
                cursor = initial_size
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
                try:
                    fh.write(b"".join(chunks))
                    fh.flush()
                except BaseException:
                    try:
                        fh.seek(initial_size)
                        fh.truncate(initial_size)
                        fh.flush()
                    except OSError:
                        pass
                    AnnotationStore.invalidate_cache(self.store_path)
                    raise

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
        self.append_frame(normalize_put_record(frame, record))

    def put_frames(
        self,
        records: Mapping[int, Dict[str, Any]],
    ) -> int:
        """Upsert multiple frame records in a single locked append."""
        if not records:
            return 0
        return self.append_frames(normalize_put_records(records))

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

        normalized_updates = normalize_update_records(updates)

        with self._store_write_lock():
            if not self.store_path.exists():
                raise AnnotationStoreError(
                    f"Annotation store not found: {self.store_path}"
                )

            self._ensure_explicit_frame_metadata(_flush_buffers=False)
            try:
                pre_update_stat: Optional[os.stat_result] = self.store_path.stat()
            except OSError:
                pre_update_stat = None

            # Pass 1: locate the latest line index for each updated frame so we
            # preserve canonical order while deduplicating superseded rows.
            try:
                with self.store_path.open("rb") as fh:
                    last_line_for_update = scan_update_line_indices(
                        fh, normalized_updates, store_path=self.store_path
                    )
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

            def _iter_updated_bytes() -> Iterable[bytes]:
                with self.store_path.open("rb") as fh:
                    yield from iter_updated_ndjson_bytes(
                        fh, normalized_updates, last_line_for_update
                    )

            try:
                self._write_lines_atomically(_iter_updated_bytes())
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
            self._ensure_explicit_frame_metadata(_flush_buffers=False)
            try:
                pre_compact_stat: Optional[os.stat_result] = self.store_path.stat()
            except OSError:
                pre_compact_stat = None

            try:
                with self.store_path.open("rb") as fh:
                    (
                        last_line_by_frame,
                        last_offset_by_frame,
                        total_valid_lines,
                    ) = scan_compaction_index(fh)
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

            # Stream compacted output in a single pass while validating each kept
            # line inline; only trigger a fallback recovery scan if a corrupt tail
            # line is actually encountered.
            def _write_compacted_temp(
                *, validate_inline: bool
            ) -> Tuple[Path, Dict[int, int], Set[int]]:
                offsets: Dict[int, int] = {}
                bad_frames: Set[int] = set()
                tmp_file: Optional[Path] = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="wb",
                        dir=str(self.store_path.parent),
                        prefix=f"{self.store_path.name}.",
                        suffix=".tmp",
                        delete=False,
                    ) as destination:
                        tmp_file = Path(destination.name)
                        cursor = 0
                        if sort_by_frame:
                            with self.store_path.open("rb") as source:
                                for frame_num in sorted(last_offset_by_frame):
                                    source.seek(last_offset_by_frame[frame_num])
                                    raw_line = source.readline()
                                    if (
                                        validate_inline
                                        and decode_ndjson_frame_record(
                                            raw_line, frame_num
                                        )
                                        is None
                                    ):
                                        bad_frames.add(frame_num)
                                        continue
                                    if not raw_line.endswith(b"\n"):
                                        raw_line += b"\n"
                                    offsets[frame_num] = cursor
                                    destination.write(raw_line)
                                    cursor += len(raw_line)
                        else:
                            keep_indices = set(last_line_by_frame.values())
                            with self.store_path.open("rb") as source:
                                for line_idx, raw_line in enumerate(source):
                                    if line_idx not in keep_indices:
                                        continue
                                    frame_num = self._frame_number_from_raw_bytes(
                                        raw_line
                                    )
                                    if frame_num is None:
                                        continue
                                    if (
                                        validate_inline
                                        and decode_ndjson_frame_record(
                                            raw_line, frame_num
                                        )
                                        is None
                                    ):
                                        bad_frames.add(frame_num)
                                        continue
                                    if not raw_line.endswith(b"\n"):
                                        raw_line += b"\n"
                                    offsets[frame_num] = cursor
                                    destination.write(raw_line)
                                    cursor += len(raw_line)
                        if not bad_frames:
                            destination.flush()
                            try:
                                os.fsync(destination.fileno())
                            except OSError:
                                pass
                    return tmp_file, offsets, bad_frames
                except OSError:
                    if tmp_file is not None and tmp_file.exists():
                        try:
                            tmp_file.unlink(missing_ok=True)
                        except OSError:
                            pass
                    raise

            corrupt_frames: Set[int] = set()
            new_offsets: Dict[int, int] = {}
            temp_path: Optional[Path] = None
            try:
                temp_path, new_offsets, corrupt_frames = _write_compacted_temp(
                    validate_inline=True
                )
                if corrupt_frames:
                    if temp_path.exists():
                        try:
                            temp_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                    temp_path = None
                    valid_line_by_frame: Dict[int, int] = {}
                    valid_offset_by_frame: Dict[int, int] = {}
                    with self.store_path.open("rb") as source:
                        line_idx = 0
                        while True:
                            offset = int(source.tell())
                            raw_line = source.readline()
                            if raw_line == b"":
                                break
                            if raw_line.strip():
                                fnum = self._frame_number_from_raw_bytes(raw_line)
                                if fnum in corrupt_frames and (
                                    decode_ndjson_frame_record(raw_line, fnum)
                                    is not None
                                ):
                                    valid_line_by_frame[fnum] = line_idx
                                    valid_offset_by_frame[fnum] = offset
                            line_idx += 1
                    for fnum in corrupt_frames:
                        if fnum in valid_line_by_frame:
                            last_line_by_frame[fnum] = valid_line_by_frame[fnum]
                            last_offset_by_frame[fnum] = valid_offset_by_frame[fnum]
                        else:
                            last_line_by_frame.pop(fnum, None)
                            last_offset_by_frame.pop(fnum, None)
                    temp_path, new_offsets, _ = _write_compacted_temp(
                        validate_inline=False
                    )
                self._copy_existing_mode(temp_path)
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

            actual_removed = max(0, total_valid_lines - len(new_offsets))
            try:
                stat = self.store_path.stat()
            except OSError:
                AnnotationStore.invalidate_cache(self.store_path)
                return actual_removed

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
            if prev_records is not None and not corrupt_frames:
                cache_payload["records"] = prev_records
                cache_payload["records_complete"] = True
            AnnotationStore._cache_set(self.store_path, cache_payload)
            return actual_removed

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

        try:
            with self.store_path.open("rb") as fh:
                (
                    latest_offsets,
                    _unused_matched,
                    total_lines,
                    has_legacy_frameless,
                ) = scan_latest_frame_offsets(fh)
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
                cache_entry = (
                    dict(current)
                    if isinstance(current, dict)
                    and self._cache_matches_stat(
                        current, stat, signature_key="signature"
                    )
                    else {}
                )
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
            if (
                cached.get("migration_in_memory")
                and isinstance(cached.get("records"), dict)
                and self._cache_matches_stat(cached, stat, signature_key="signature")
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
        needle_tuple = normalize_byte_needles(needles)
        if not needle_tuple:
            return {}

        buffered = self._snapshot_buffered_records()
        cached_records = self._cached_records_or_empty()
        if cached_records:
            return filter_records_by_byte_needles(
                cached_records,
                needle_tuple,
                buffered=buffered,
                record_predicate=record_predicate,
            )

        if not self.store_path.exists():
            return filter_records_by_byte_needles(
                {},
                needle_tuple,
                buffered=buffered,
                record_predicate=record_predicate,
            )

        results: Dict[int, Dict[str, Any]] = {}
        for attempt in range(2):
            try:
                stat = self.store_path.stat()
            except OSError:
                return {}
            signature = self._stat_signature(stat)

            try:
                with self.store_path.open("rb") as fh:
                    (
                        latest_offsets,
                        matched_latest_offsets,
                        total_lines,
                        has_legacy_frameless,
                    ) = scan_latest_frame_offsets(fh, needles=needle_tuple)
                    if has_legacy_frameless:
                        return filter_records_by_byte_needles(
                            self._load_records(),
                            needle_tuple,
                            buffered=buffered,
                            record_predicate=record_predicate,
                        )
                    if matched_latest_offsets:
                        results = read_matched_offsets_from_stream(
                            fh,
                            matched_latest_offsets,
                            record_predicate=record_predicate,
                        )
                    else:
                        results = {}
            except OSError:
                return {}

            try:
                post_stat = self.store_path.stat()
                file_unchanged = self._stat_signature(post_stat) == signature
            except OSError:
                file_unchanged = False

            if not file_unchanged and attempt == 0:
                AnnotationStore.invalidate_cache(self.store_path)
                continue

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
                        cache_entry = (
                            dict(current)
                            if isinstance(current, dict)
                            and self._cache_matches_stat(
                                current, stat, signature_key="signature"
                            )
                            else {}
                        )
                        cache_entry["mtime"] = stat.st_mtime
                        cache_entry["size"] = stat.st_size
                        cache_entry["signature"] = signature
                        cache_entry["latest_frame_offsets"] = latest_offsets
                        cache_entry["latest_offset_signature"] = signature
                        cache_entry["latest_total_lines"] = total_lines
                        cache_entry["latest_frame_cache"] = {}
                        cache_entry["has_legacy_frameless"] = False
                        AnnotationStore._cache_set(self.store_path, cache_entry)
            break

        return apply_buffered_needle_overlay(
            results,
            buffered,
            needle_tuple,
            record_predicate=record_predicate,
        )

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
        with AnnotationStore._CACHE_LOCK:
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
                data = decode_ndjson_frame_record(raw_line, frame_key)
            except OSError:
                data = None

            if data is not None:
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
            # Latest line at offset failed decode even though file did not change:
            # fall back to full scan to recover any earlier valid record for this frame.
            return self._load_records().get(frame_key)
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
                for frame in frame_keys:
                    rec = loaded.get(frame)
                    if isinstance(rec, dict):
                        results[frame] = rec
                return results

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
                        data = decode_ndjson_frame_record(raw_line, frame)
                        if data is None:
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

            if saw_mismatch:
                if attempt == 0:
                    try:
                        current_sig = self._stat_signature(self.store_path.stat())
                    except OSError:
                        return results
                    if current_sig != sig:
                        AnnotationStore.invalidate_cache(self.store_path)
                        continue
                loaded = self._load_records()
                for frame in frame_keys:
                    if frame not in results:
                        rec = loaded.get(frame)
                        if isinstance(rec, dict):
                            results[frame] = rec
            return results

        return results

    def iter_frames(self) -> Iterable[int]:
        records = self._load_records()
        with AnnotationStore._CACHE_LOCK:
            return list(records.keys())

    def iter_records(self) -> Dict[int, Dict[str, Any]]:
        """Return a thread-safe snapshot mapping frame -> latest record."""
        records = self._load_records()
        with AnnotationStore._CACHE_LOCK:
            return dict(records)

    def iter_frame_numbers_fast(self) -> Iterable[int]:
        """Yield frame numbers without fully parsing large annotation records."""
        buffered_frames = self._snapshot_buffered_frame_numbers()
        cached_records = self._cached_records_or_empty()
        if cached_records:
            with AnnotationStore._CACHE_LOCK:
                base_frames = list(cached_records.keys())
            return merge_frame_numbers(base_frames, buffered_frames)
        offsets, cache_entry, _sig = self._ensure_latest_offsets()
        if offsets is None or cache_entry is None:
            return list(buffered_frames)
        if cache_entry.get("has_legacy_frameless"):
            loaded = self._load_records()
            with AnnotationStore._CACHE_LOCK:
                base_frames = list(loaded.keys())
            return merge_frame_numbers(base_frames, buffered_frames)
        with AnnotationStore._CACHE_LOCK:
            base_frames = list(offsets.keys())
        return merge_frame_numbers(base_frames, buffered_frames)

    def _cached_records_or_empty(self) -> Dict[int, Dict[str, Any]]:
        if not AnnotationStore._cache_get(self.store_path):
            return {}
        try:
            stat = self.store_path.stat()
        except OSError:
            AnnotationStore.invalidate_cache(self.store_path)
            return {}
        with AnnotationStore._CACHE_LOCK:
            cached = AnnotationStore._cache_get_locked(self.store_path, promote=True)
            records = cached.get("records") if isinstance(cached, dict) else None
            if not isinstance(records, dict) or not (
                cached.get("migration_in_memory") or cached.get("records_complete")
            ):
                return {}
            if not self._cache_matches_stat(cached, stat, signature_key="signature"):
                AnnotationStore.invalidate_cache(self.store_path)
                return {}
            return dict(records)

    def _load_records(self, force_reload: bool = False) -> Dict[int, Dict[str, Any]]:
        self._flush_active_buffers_for_path(self.store_path)
        for attempt in range(2):
            if not self.store_path.exists():
                AnnotationStore.invalidate_cache(self.store_path)
                return {}

            try:
                stat = self.store_path.stat()
            except FileNotFoundError:
                AnnotationStore.invalidate_cache(self.store_path)
                if attempt == 0:
                    continue
                return {}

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
                not force_reload
                and cached
                and cached.get("migration_in_memory")
                and cached_records is not None
                and self._cache_matches_stat(cached, stat, signature_key="signature")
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
            try:
                stat = self.store_path.stat()
            except FileNotFoundError:
                AnnotationStore.invalidate_cache(self.store_path)
                if attempt == 0:
                    continue
                return {}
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
                and self._cache_matches_stat(cached, stat, signature_key="signature")
            ):
                return cached_records

            try:
                with self.store_path.open("r", encoding="utf-8") as fh:
                    records = parse_ndjson_records_stream(
                        fh, store_path=self.store_path
                    )
            except FileNotFoundError:
                AnnotationStore.invalidate_cache(self.store_path)
                if attempt == 0:
                    continue
                return self._cached_records_or_empty()

            new_sig = self._stat_signature(stat)
            try:
                post_stat = self.store_path.stat()
                file_unchanged = self._stat_signature(post_stat) == new_sig
            except OSError:
                file_unchanged = False
            if not file_unchanged:
                if attempt == 0:
                    AnnotationStore.invalidate_cache(self.store_path)
                    continue
                return records

            with AnnotationStore._CACHE_LOCK:
                existing = AnnotationStore._cache_get_locked(
                    self.store_path, promote=False
                )
                cache_entry = (
                    dict(existing)
                    if isinstance(existing, dict)
                    and self._cache_matches_stat(
                        existing, stat, signature_key="signature"
                    )
                    else {}
                )
                cache_entry["mtime"] = stat.st_mtime
                cache_entry["size"] = stat.st_size
                cache_entry["signature"] = new_sig
                cache_entry["records"] = records
                cache_entry["records_complete"] = True
                cache_entry["explicit_frame_signature"] = new_sig
                AnnotationStore._cache_set(self.store_path, cache_entry)
            return records

        return self._cached_records_or_empty()

    @staticmethod
    def _normalize_protected_frames(
        protected_frames: Optional[Iterable[int]],
    ) -> Set[int]:
        return normalize_protected_frames(protected_frames)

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
        stub = build_labelme_stub_payload(
            self.store_path.name,
            frame,
            record,
            stub_version=AnnotationStore.STUB_VERSION,
        )
        atomic_write_json(
            frame_file,
            stub,
            indent=None,
            ensure_ascii=True,
            separators=(",", ":"),
        )


def iter_annotation_stores_in_dir(
    directory: Union[str, Path],
    *,
    recursive: bool = False,
) -> list[Path]:
    """Return sorted ``*_annotations.ndjson`` store files under *directory*."""
    root = Path(directory)
    if not root.is_dir():
        return []
    globber = root.rglob if recursive else root.glob
    return sorted(p for p in globber(f"*{AnnotationStore.STORE_SUFFIX}") if p.is_file())


def _virtual_json_path_for_store_frame(
    store_path: Path,
    frame_num: int,
    record: Optional[Mapping[str, Any]] = None,
) -> Path:
    store_dir = store_path.parent
    if isinstance(record, Mapping):
        raw_image_path = record.get("imagePath")
        if (
            isinstance(raw_image_path, str)
            and raw_image_path.strip()
            and "/" not in raw_image_path
            and "\\" not in raw_image_path
            and ".." not in raw_image_path
        ):
            candidate = (
                store_dir / Path(raw_image_path.strip()).with_suffix(".json").name
            )
            if AnnotationStore.frame_number_from_path(candidate) == int(frame_num):
                return candidate
    return store_dir / f"{store_dir.name}_{int(frame_num):09d}.json"


def _sorted_int_store_records(
    records: Mapping[Any, Any],
) -> list[Tuple[int, Any]]:
    int_items: list[Tuple[int, Any]] = []
    for raw_key, record in records.items():
        try:
            int_key = int(raw_key)
        except (TypeError, ValueError):
            continue
        int_items.append((int_key, record))
    int_items.sort(key=lambda item: item[0])
    return int_items


def iter_dual_source_frame_paths(
    root: Union[str, Path],
    *,
    recursive: bool = True,
    exclude_json: Optional[Callable[[Path], bool]] = None,
    canonical_store_only: bool = True,
) -> Iterable[Path]:
    """Yield disk ``*.json`` paths followed by NDJSON-only virtual frame paths.

    Disk ``.json`` seeds always take precedence over records with the same
    ``(directory, frame_number)`` in sibling ``*_annotations.ndjson`` stores.
    """
    root_path = Path(root)
    if root_path.is_file() and root_path.suffix.lower() == ".json":
        if exclude_json is None or not exclude_json(root_path):
            yield root_path
        return
    if not root_path.exists():
        return

    globber = root_path.rglob if recursive else root_path.glob
    seen_store_frames: Set[Tuple[Path, int]] = set()
    for path in sorted(globber("*.json")):
        if not path.is_file():
            continue
        if exclude_json is not None and exclude_json(path):
            continue
        frame_num = AnnotationStore.frame_number_from_path(path)
        if frame_num is not None:
            try:
                seen_store_frames.add((path.parent.resolve(), int(frame_num)))
            except OSError:
                seen_store_frames.add((path.parent, int(frame_num)))
        yield path

    for store_path in sorted(globber(f"*{AnnotationStore.STORE_SUFFIX}")):
        if not store_path.is_file():
            continue
        if canonical_store_only:
            expected_name = f"{store_path.parent.name}{AnnotationStore.STORE_SUFFIX}"
            if store_path.name != expected_name:
                continue
        try:
            store_dir_key = store_path.parent.resolve()
        except OSError:
            store_dir_key = store_path.parent
        try:
            records = AnnotationStore(store_path).iter_records()
        except Exception:
            logger.debug(
                "Skipping unreadable annotation store %s during frame scan",
                store_path,
                exc_info=True,
            )
            continue
        for frame_num, record in _sorted_int_store_records(records):
            frame_key = (store_dir_key, frame_num)
            if frame_key in seen_store_frames:
                continue
            seen_store_frames.add(frame_key)
            vpath = _virtual_json_path_for_store_frame(
                store_path,
                frame_num,
                record if isinstance(record, Mapping) else None,
            )
            if exclude_json is not None and exclude_json(vpath):
                continue
            yield vpath


def iter_dual_source_frame_records(
    root: Union[str, Path],
    *,
    recursive: bool = True,
    exclude_json: Optional[Callable[[Path], bool]] = None,
    canonical_store_only: bool = False,
) -> Iterable[Tuple[Path, Optional[int], Dict[str, Any], Path]]:
    """Yield ``(frame_path, frame_num, payload, stat_path)`` across disk JSON + NDJSON.

    Disk ``.json`` seeds are yielded first and take precedence over records with
    the same ``(directory, frame_number)`` in ``*_annotations.ndjson`` stores.
    """
    root_path = Path(root)
    if root_path.is_file() and root_path.suffix.lower() == ".json":
        if exclude_json is not None and exclude_json(root_path):
            return
        try:
            payload = load_labelme_json(root_path)
        except Exception:
            logger.debug(
                "Skipping unreadable LabelMe JSON %s during dual-source scan",
                root_path,
                exc_info=True,
            )
            return
        if isinstance(payload, dict):
            frame_num = AnnotationStore.frame_number_from_path(root_path)
            yield root_path, frame_num, payload, root_path
        return
    if not root_path.exists():
        return

    globber = root_path.rglob if recursive else root_path.glob
    seen_store_frames: Set[Tuple[Path, int]] = set()
    for json_path in sorted(globber("*.json")):
        if not json_path.is_file():
            continue
        if exclude_json is not None and exclude_json(json_path):
            continue
        try:
            payload = load_labelme_json(json_path)
        except Exception:
            logger.debug(
                "Skipping unreadable LabelMe JSON %s during dual-source scan",
                json_path,
                exc_info=True,
            )
            continue
        if not isinstance(payload, dict):
            continue
        frame_num = AnnotationStore.frame_number_from_path(json_path)
        if frame_num is not None and ("shapes" in payload or "imagePath" in payload):
            try:
                seen_store_frames.add((json_path.parent.resolve(), int(frame_num)))
            except OSError:
                seen_store_frames.add((json_path.parent, int(frame_num)))
        yield json_path, frame_num, payload, json_path

    for store_path in sorted(globber(f"*{AnnotationStore.STORE_SUFFIX}")):
        if not store_path.is_file():
            continue
        if canonical_store_only:
            expected_name = f"{store_path.parent.name}{AnnotationStore.STORE_SUFFIX}"
            if store_path.name != expected_name:
                continue
        try:
            store_dir_key = store_path.parent.resolve()
        except OSError:
            store_dir_key = store_path.parent
        try:
            records = AnnotationStore(store_path).iter_records()
        except Exception:
            logger.debug(
                "Skipping unreadable annotation store %s during dual-source scan",
                store_path,
                exc_info=True,
            )
            continue
        for int_frame, payload in _sorted_int_store_records(records):
            if not isinstance(payload, dict):
                continue
            frame_key = (store_dir_key, int_frame)
            if frame_key in seen_store_frames:
                continue
            seen_store_frames.add(frame_key)
            vpath = _virtual_json_path_for_store_frame(store_path, int_frame, payload)
            if exclude_json is not None and exclude_json(vpath):
                continue
            yield vpath, int_frame, payload, store_path


install_labelme_json_store_hook()


__all__ = [
    "AnnotationStore",
    "AnnotationStoreError",
    "AnnotationStoreWriteSession",
    "STORE_SUFFIX",
    "STUB_VERSION",
    "apply_buffered_needle_overlay",
    "binary_stream_needs_frame_migration",
    "build_labelme_stub_payload",
    "decode_ndjson_frame_record",
    "derive_store_path",
    "discover_manual_seed_frames",
    "encode_frame_record",
    "encode_frame_records",
    "explicit_frame_for_record",
    "filter_records_by_byte_needles",
    "frame_key_for_record",
    "frame_number_from_path",
    "frame_number_from_raw_bytes",
    "frame_number_from_raw_line",
    "install_labelme_json_store_hook",
    "is_legacy_frameless_raw_bytes",
    "iter_annotation_stores_in_dir",
    "iter_dual_source_frame_paths",
    "iter_dual_source_frame_records",
    "iter_updated_ndjson_bytes",
    "iter_updated_ndjson_lines",
    "legacy_frame_for_index",
    "load_labelme_json",
    "merge_frame_numbers",
    "migrate_raw_lines_with_explicit_frames",
    "normalize_byte_needles",
    "normalize_protected_frames",
    "normalize_put_record",
    "normalize_put_records",
    "normalize_update_records",
    "parse_ndjson_records_stream",
    "raw_bytes_contain_any_needle",
    "raw_lines_need_frame_migration",
    "read_matched_offsets_from_stream",
    "record_matches_byte_needles",
    "scan_compaction_index",
    "scan_latest_frame_offsets",
    "scan_update_line_indices",
    "serialize_record_line",
    "store_write_lock",
]
