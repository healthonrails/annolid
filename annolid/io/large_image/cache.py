from __future__ import annotations

import hashlib
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_LARGE_IMAGE_CACHE_MAX_ENTRIES = 12
DEFAULT_LARGE_IMAGE_CACHE_MAX_SIZE_BYTES = 20 * 1024 * 1024 * 1024
DEFAULT_STALE_TMP_MAX_AGE_SECONDS = 3600.0
MAX_CACHE_STEM_LENGTH = 100
_ALLOWED_CACHE_SUFFIXES = (".pyramidal.tif", ".tmp.tif")
_ACTIVE_TMP_LOCK = threading.Lock()
_ACTIVE_TMP_PATHS: set[str] = set()


def large_image_cache_root() -> Path:
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "annolid" / "large_image"


@dataclass(frozen=True)
class LargeImageCacheEntry:
    path: Path
    size_bytes: int
    modified_time: float


def optimized_large_image_cache_path(source_path: str | Path) -> Path:
    source = Path(source_path).expanduser().resolve()
    stat = source.stat()
    fingerprint = hashlib.sha1(
        f"{source}|{stat.st_mtime_ns}|{stat.st_size}".encode("utf-8"),
        usedforsecurity=False,
    ).hexdigest()[:12]
    safe_stem = (
        "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in source.stem)[
            :MAX_CACHE_STEM_LENGTH
        ]
        or "image"
    )
    return large_image_cache_root() / f"{safe_stem}_{fingerprint}.pyramidal.tif"


def sweep_stale_large_image_temp_files(
    cache_root: str | Path | None = None,
    *,
    max_age_seconds: float = DEFAULT_STALE_TMP_MAX_AGE_SECONDS,
    keep_paths: tuple[str | Path, ...] = (),
) -> list[Path]:
    """Remove orphaned ``*.tmp.tif`` files older than ``max_age_seconds``."""
    root = (
        Path(cache_root).expanduser()
        if cache_root is not None
        else large_image_cache_root()
    )
    if not root.exists():
        return []
    protected = {str(Path(path).expanduser().resolve()) for path in keep_paths}
    with _ACTIVE_TMP_LOCK:
        protected.update(_ACTIVE_TMP_PATHS)
    now = time.time()
    min_age = max(0.0, float(max_age_seconds))
    removed: list[Path] = []
    for path in sorted(root.glob("*.tmp.tif")):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            resolved = str(path.expanduser().resolve())
            if resolved in protected:
                continue
            if min_age > 0.0:
                stat = path.stat()
                if (now - float(stat.st_mtime)) < min_age:
                    continue
            path.unlink()
            removed.append(path)
        except OSError:
            continue
    return removed


def resolve_fresh_optimized_large_image_path(source_path: str | Path) -> Path | None:
    try:
        cache_path = optimized_large_image_cache_path(source_path)
    except OSError:
        return None
    if not cache_path.exists() or cache_path.is_symlink() or not cache_path.is_file():
        return None
    try:
        os.utime(cache_path, None)
    except OSError:
        pass
    return cache_path


def list_large_image_cache_entries() -> list[LargeImageCacheEntry]:
    root = large_image_cache_root()
    if not root.exists():
        return []
    entries: list[LargeImageCacheEntry] = []
    for path in root.glob("*.pyramidal.tif"):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            stat = path.stat()
        except OSError:
            continue
        entries.append(
            LargeImageCacheEntry(
                path=path,
                size_bytes=int(stat.st_size),
                modified_time=float(stat.st_mtime),
            )
        )
    entries.sort(key=lambda entry: entry.modified_time, reverse=True)
    return entries


def large_image_cache_size_bytes() -> int:
    total = sum(entry.size_bytes for entry in list_large_image_cache_entries())
    root = large_image_cache_root()
    if root.exists():
        for tmp_path in root.glob("*.tmp.tif"):
            try:
                if not tmp_path.is_symlink() and tmp_path.is_file():
                    total += int(tmp_path.stat().st_size)
            except OSError:
                continue
    return total


def remove_large_image_cache_file(cache_path: str | Path) -> bool:
    path = Path(cache_path).expanduser()
    if path.is_symlink() or not path.exists() or not path.is_file():
        return False
    if not any(path.name.endswith(suffix) for suffix in _ALLOWED_CACHE_SUFFIXES):
        logger.warning(
            "Refusing to remove non-cache file outside allowed suffixes: %s", path
        )
        return False
    try:
        cache_root = large_image_cache_root().expanduser().resolve()
        resolved = path.resolve()
    except OSError:
        return False
    if not resolved.is_relative_to(cache_root):
        logger.warning(
            "Refusing to remove file outside large_image_cache_root: %s", path
        )
        return False
    resolved.unlink()
    return True


def clear_all_large_image_caches() -> int:
    removed = 0
    for entry in list_large_image_cache_entries():
        try:
            entry.path.unlink()
            removed += 1
        except OSError:
            continue
    sweep_stale_large_image_temp_files(max_age_seconds=0.0)
    return removed


def prune_large_image_caches(
    *,
    max_entries: int = DEFAULT_LARGE_IMAGE_CACHE_MAX_ENTRIES,
    max_size_bytes: int = DEFAULT_LARGE_IMAGE_CACHE_MAX_SIZE_BYTES,
    keep_paths: tuple[str | Path, ...] = (),
    stale_tmp_age_seconds: float = DEFAULT_STALE_TMP_MAX_AGE_SECONDS,
) -> list[Path]:
    entries = list_large_image_cache_entries()
    protected = {str(Path(path).expanduser().resolve()) for path in keep_paths}
    survivors = list(entries)
    total_size = sum(entry.size_bytes for entry in survivors)
    removed: list[Path] = []
    limit_entries = max(1, int(max_entries))
    limit_bytes = max(0, int(max_size_bytes))

    for entry in reversed(entries):
        if len(survivors) <= limit_entries and total_size <= limit_bytes:
            break
        try:
            resolved = str(entry.path.expanduser().resolve())
        except OSError:
            resolved = str(entry.path)
        if resolved in protected:
            continue
        try:
            entry.path.unlink()
        except OSError:
            continue
        survivors = [
            candidate for candidate in survivors if candidate.path != entry.path
        ]
        total_size -= entry.size_bytes
        removed.append(entry.path)
    removed.extend(
        sweep_stale_large_image_temp_files(
            max_age_seconds=stale_tmp_age_seconds,
            keep_paths=keep_paths,
        )
    )
    return removed


def format_large_image_cache_size(size_bytes: int) -> str:
    size = float(max(0, int(size_bytes)))
    units = ["B", "KB", "MB", "GB", "TB"]
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024.0


def pyvips_optimization_available() -> tuple[bool, str | None]:
    try:
        from .vips_backend import import_pyvips

        import_pyvips()
        return True, None
    except Exception as exc:
        return False, str(exc)


def optimize_large_tiff_for_viewing(
    source_path: str | Path,
    *,
    output_path: str | Path | None = None,
    tile_size: int = 512,
    jpeg_quality: int = 90,
    max_cache_entries: int = DEFAULT_LARGE_IMAGE_CACHE_MAX_ENTRIES,
    max_cache_size_bytes: int = DEFAULT_LARGE_IMAGE_CACHE_MAX_SIZE_BYTES,
) -> Path:
    from .vips_backend import import_pyvips

    pyvips = import_pyvips()

    source = Path(source_path).expanduser().resolve()
    target = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else optimized_large_image_cache_path(source)
    )
    target.parent.mkdir(parents=True, exist_ok=True)

    import tempfile

    image = pyvips.Image.new_from_file(str(source), access="sequential")
    get_typeof = getattr(image, "get_typeof", None)
    get_field = getattr(image, "get", None)
    if callable(get_typeof) and callable(get_field):
        try:
            n_pages = (
                int(get_field("n-pages") or 1)
                if int(get_typeof("n-pages") or 0) > 0
                else 1
            )
            n_subifds = (
                int(get_field("n-subifds") or 0)
                if int(get_typeof("n-subifds") or 0) > 0
                else 0
            )
            if n_pages > 1 and n_subifds == 0:
                page1 = pyvips.Image.new_from_file(
                    str(source), page=1, access="sequential"
                )
                if int(page1.width) == int(image.width) and int(page1.height) == int(
                    image.height
                ):
                    raise ValueError(
                        "Cannot build single-page pyramidal cache for multi-page TIFF stack "
                        f"({n_pages} pages): {source}"
                    )
        except ValueError:
            raise
        except Exception:
            logger.debug(
                "Could not inspect TIFF page count before optimization for %s",
                source,
                exc_info=True,
            )

    image_format = str(getattr(image, "format", "uchar") or "uchar").lower()
    image_bands = int(getattr(image, "bands", 3) or 3)
    use_jpeg = image_format == "uchar" and image_bands in {1, 3}
    aligned_tile = max(128, ((int(tile_size) + 15) // 16) * 16)
    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp.tif",
        dir=str(target.parent),
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    tmp_resolved = str(tmp_path.resolve())
    with _ACTIVE_TMP_LOCK:
        _ACTIVE_TMP_PATHS.add(tmp_resolved)
    try:
        save_kwargs: dict[str, object] = {
            "tile": True,
            "pyramid": True,
            "subifd": True,
            "bigtiff": True,
            "tile_width": aligned_tile,
            "tile_height": aligned_tile,
            "compression": "jpeg" if use_jpeg else "deflate",
            "properties": True,
        }
        if use_jpeg:
            save_kwargs["Q"] = max(1, min(100, int(jpeg_quality)))
        image.tiffsave(str(tmp_path), **save_kwargs)
        os.replace(str(tmp_path), str(target))
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    finally:
        with _ACTIVE_TMP_LOCK:
            _ACTIVE_TMP_PATHS.discard(tmp_resolved)
    prune_large_image_caches(
        max_entries=max_cache_entries,
        max_size_bytes=max_cache_size_bytes,
        keep_paths=(target,),
    )
    return target
