"""High-level orchestration & background prefetch service for Digital Twin asset packs.

Bridges bundled package assets, verified local user caches, and smooth background
downloads from GitHub Releases so GUI, CLI, and Python simulation callers never block
on large downloads and always run with cryptographic SHA-256 verification.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from annolid.infrastructure.digital_twin_assets import (
    DIGITAL_TWIN_ASSET_CATALOG,
    DigitalTwinAssetPack,
    clear_cached_pack,
    download_and_cache_pack,
    get_cached_pack_dir,
    get_digital_twin_cache_dir,
    get_digital_twin_pack_spec,
    is_offline_mode,
    verify_cached_pack,
)
from annolid.simulation.mouse_mujoco import default_bundled_mouse_mujoco_asset_dir
from annolid.utils.logger import logger

_PREFETCH_LOCK = threading.Lock()
_PREFETCH_EXECUTOR: Optional[ThreadPoolExecutor] = None
_IN_FLIGHT_PREFETCH: Dict[Tuple[str, str], Future[Path]] = {}


def _get_prefetch_executor() -> ThreadPoolExecutor:
    global _PREFETCH_EXECUTOR
    if _PREFETCH_EXECUTOR is None:
        _PREFETCH_EXECUTOR = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="annolid-dt-assets",
        )
    return _PREFETCH_EXECUTOR


@dataclass(frozen=True)
class DigitalTwinPackStatus:
    """Resolved local/remote status snapshot for a Digital Twin asset pack."""

    pack_id: str
    title: str
    version: str
    species: str
    size_mb: float
    size_bytes: int
    sha256: str
    url: str
    source: str  # "bundled" | "cached" | "not_downloaded" | "corrupted"
    ready: bool
    local_path: Optional[Path]
    bundled_path: Optional[Path]
    cached_path: Optional[Path]
    downloading: bool
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pack_id": self.pack_id,
            "title": self.title,
            "version": self.version,
            "species": self.species,
            "size_mb": self.size_mb,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "url": self.url,
            "source": self.source,
            "ready": self.ready,
            "local_path": str(self.local_path) if self.local_path else None,
            "bundled_path": str(self.bundled_path) if self.bundled_path else None,
            "cached_path": str(self.cached_path) if self.cached_path else None,
            "downloading": self.downloading,
            "detail": self.detail,
        }


def _resolve_bundled_fallback(pack: DigitalTwinAssetPack) -> Optional[Path]:
    if pack.bundled_fallback_kind == "mouse_mujoco":
        return default_bundled_mouse_mujoco_asset_dir()
    return None


def _is_prefetch_in_flight(pack_id: str, cache_dir: str | Path | None) -> bool:
    cache_key = str(get_digital_twin_cache_dir(cache_dir).expanduser().resolve())
    with _PREFETCH_LOCK:
        fut = _IN_FLIGHT_PREFETCH.get((pack_id, cache_key))
        return fut is not None and not fut.done()


def get_digital_twin_pack_status(
    pack_id: str,
    *,
    cache_dir: str | Path | None = None,
    verify_files: bool = False,
) -> DigitalTwinPackStatus:
    """Inspect local availability (bundled or verified cache) for a Digital Twin pack."""
    pack = get_digital_twin_pack_spec(pack_id)
    bundled = _resolve_bundled_fallback(pack)
    verification = verify_cached_pack(
        pack.pack_id,
        cache_dir=cache_dir,
        verify_file_hashes=verify_files,
    )
    cached_path = (
        Path(str(verification["path"])) if verification.get("verified") else None
    )
    downloading = _is_prefetch_in_flight(pack.pack_id, cache_dir)

    if cached_path is not None:
        source = "cached"
        local_path: Optional[Path] = cached_path
        ready = True
        detail = f"Cached & SHA-256 verified ({pack.size_mb:.1f} MB)"
    elif bundled is not None:
        source = "bundled"
        local_path = bundled
        ready = True
        detail = "Bundled in Annolid package (ready offline)"
    elif verification.get("cached") and not verification.get("verified"):
        source = "corrupted"
        local_path = None
        ready = False
        detail = (
            f"Cache needs repair: {verification.get('reason', 'integrity mismatch')}"
        )
    else:
        source = "not_downloaded"
        local_path = None
        ready = False
        detail = (
            "Downloading in background…"
            if downloading
            else f"Available on GitHub Releases ({pack.size_mb:.1f} MB, SHA-256 verified)"
        )

    return DigitalTwinPackStatus(
        pack_id=pack.pack_id,
        title=pack.title,
        version=pack.version,
        species=pack.species,
        size_mb=pack.size_mb,
        size_bytes=pack.size_bytes,
        sha256=pack.sha256,
        url=pack.url,
        source=source,
        ready=ready,
        local_path=local_path,
        bundled_path=bundled,
        cached_path=cached_path,
        downloading=downloading,
        detail=detail,
    )


def list_digital_twin_packs(
    *,
    cache_dir: str | Path | None = None,
    verify_files: bool = False,
) -> List[DigitalTwinPackStatus]:
    """Return status snapshots for all known Digital Twin asset packs."""
    return [
        get_digital_twin_pack_status(
            pack_id,
            cache_dir=cache_dir,
            verify_files=verify_files,
        )
        for pack_id in DIGITAL_TWIN_ASSET_CATALOG
    ]


def ensure_digital_twin_pack(
    pack_id: str,
    *,
    cache_dir: str | Path | None = None,
    prefer_bundled: bool = True,
    force_redownload: bool = False,
    verify_existing: bool = False,
    offline: Optional[bool] = None,
    timeout: float = 60.0,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    log_callback: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    urlopen_func: Optional[Callable[..., Any]] = None,
) -> Path:
    """Return a ready local directory for ``pack_id``, downloading & verifying if needed."""
    pack = get_digital_twin_pack_spec(pack_id)

    if not force_redownload:
        cached = get_cached_pack_dir(
            pack.pack_id,
            cache_dir=cache_dir,
            verify_file_hashes=verify_existing,
        )
        if cached is not None:
            if progress_callback is not None:
                progress_callback(100, f"{pack.title} ready (cached).")
            return cached
        if prefer_bundled:
            bundled = _resolve_bundled_fallback(pack)
            if bundled is not None:
                if progress_callback is not None:
                    progress_callback(100, f"{pack.title} ready (bundled).")
                return bundled

    return download_and_cache_pack(
        pack.pack_id,
        cache_dir=cache_dir,
        force_redownload=force_redownload,
        verify_existing=verify_existing,
        timeout=timeout,
        offline=offline,
        progress_callback=progress_callback,
        log_callback=log_callback,
        cancel_event=cancel_event,
        urlopen_func=urlopen_func,
    )


def resolve_digital_twin_pack(
    pack_id: str,
    *,
    cache_dir: str | Path | None = None,
    auto_download: bool = False,
    background: bool = False,
    prefer_bundled: bool = True,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    log_callback: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    urlopen_func: Optional[Callable[..., Any]] = None,
) -> Optional[Path]:
    """Resolve local path for ``pack_id`` with optional synchronous or background download.

    When ``background=True`` and the pack is not yet local, starts a deduplicated
    background prefetch (unless offline) and returns ``None`` immediately so callers
    never stall interactive workflows.
    """
    status = get_digital_twin_pack_status(pack_id, cache_dir=cache_dir)
    if status.cached_path is not None:
        return status.cached_path
    if prefer_bundled and status.bundled_path is not None:
        return status.bundled_path
    if not auto_download:
        return None
    if background:
        if not is_offline_mode():
            prefetch_digital_twin_pack_async(
                pack_id,
                cache_dir=cache_dir,
                on_progress=progress_callback,
                urlopen_func=urlopen_func,
            )
        return None
    return ensure_digital_twin_pack(
        pack_id,
        cache_dir=cache_dir,
        prefer_bundled=prefer_bundled,
        progress_callback=progress_callback,
        log_callback=log_callback,
        cancel_event=cancel_event,
        urlopen_func=urlopen_func,
    )


def prefetch_digital_twin_pack_async(
    pack_id: str,
    *,
    cache_dir: str | Path | None = None,
    force_redownload: bool = False,
    on_complete: Optional[Callable[[Path], None]] = None,
    on_error: Optional[Callable[[Exception], None]] = None,
    on_progress: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    urlopen_func: Optional[Callable[..., Any]] = None,
) -> Future[Path]:
    """Download and verify ``pack_id`` smoothly in a background daemon thread.

    Deduplicates concurrent requests for the same ``(pack_id, cache_dir)`` so
    repeated UI/script calls share a single in-flight download future.
    """
    pack = get_digital_twin_pack_spec(pack_id)
    cache_key = str(get_digital_twin_cache_dir(cache_dir).expanduser().resolve())
    flight_key = (pack.pack_id, cache_key)

    def _attach_callbacks(fut: Future[Path]) -> None:
        if on_complete is None and on_error is None:
            return

        def _done(completed: Future[Path]) -> None:
            try:
                path = completed.result()
            except Exception as exc:
                if on_error is not None:
                    try:
                        on_error(exc)
                    except Exception:
                        logger.debug(
                            "Digital twin prefetch on_error failed", exc_info=True
                        )
                return
            if on_complete is not None:
                try:
                    on_complete(path)
                except Exception:
                    logger.debug(
                        "Digital twin prefetch on_complete failed", exc_info=True
                    )

        fut.add_done_callback(_done)

    with _PREFETCH_LOCK:
        existing = _IN_FLIGHT_PREFETCH.get(flight_key)
        if existing is not None and not existing.done() and not force_redownload:
            _attach_callbacks(existing)
            return existing

        def _run() -> Path:
            try:
                return ensure_digital_twin_pack(
                    pack.pack_id,
                    cache_dir=cache_dir,
                    prefer_bundled=not force_redownload,
                    force_redownload=force_redownload,
                    progress_callback=on_progress,
                    cancel_event=cancel_event,
                    urlopen_func=urlopen_func,
                )
            finally:
                with _PREFETCH_LOCK:
                    if _IN_FLIGHT_PREFETCH.get(flight_key) is future:
                        _IN_FLIGHT_PREFETCH.pop(flight_key, None)

        future: Future[Path] = _get_prefetch_executor().submit(_run)
        _IN_FLIGHT_PREFETCH[flight_key] = future
        _attach_callbacks(future)
        return future


def verify_digital_twin_packs(
    pack_id: Optional[str] = None,
    *,
    cache_dir: str | Path | None = None,
) -> List[Dict[str, Any]]:
    """Re-hash and verify one or all cached Digital Twin packs."""
    ids = (
        [get_digital_twin_pack_spec(pack_id).pack_id]
        if pack_id
        else list(DIGITAL_TWIN_ASSET_CATALOG)
    )
    return [
        verify_cached_pack(pid, cache_dir=cache_dir, verify_file_hashes=True)
        for pid in ids
    ]


def clear_digital_twin_cache(
    pack_id: Optional[str] = None,
    *,
    cache_dir: str | Path | None = None,
) -> List[Path]:
    """Delete cached Digital Twin pack(s) safely inside the cache directory."""
    return clear_cached_pack(pack_id, cache_dir=cache_dir)


__all__ = [
    "DIGITAL_TWIN_ASSET_CATALOG",
    "DigitalTwinPackStatus",
    "clear_digital_twin_cache",
    "ensure_digital_twin_pack",
    "get_digital_twin_cache_dir",
    "get_digital_twin_pack_status",
    "list_digital_twin_packs",
    "prefetch_digital_twin_pack_async",
    "resolve_digital_twin_pack",
    "verify_digital_twin_packs",
]
