"""Checksummed annotation snapshot backup and verified atomic restore services."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple
import zipfile

from annolid.infrastructure import AnnotationStore
from annolid.utils.annotation_store_codec import STORE_SUFFIX
from annolid.utils.logger import logger

__all__ = [
    "MAX_SNAPSHOT_MEMBER_BYTES",
    "MAX_SNAPSHOT_TOTAL_BYTES",
    "PROJECT_MANIFEST_NAME",
    "SNAPSHOT_MANIFEST_NAME",
    "SNAPSHOT_SCHEMA_VERSION",
    "RestoreResult",
    "SnapshotFileEntry",
    "SnapshotResult",
    "create_annotation_snapshot",
    "format_restore_result",
    "format_snapshot_result",
    "restore_annotation_snapshot",
]

SNAPSHOT_MANIFEST_NAME = "annolid_snapshot_manifest.json"
SNAPSHOT_SCHEMA_VERSION = 1
PROJECT_MANIFEST_NAME = "project.annolid.json"
MAX_SNAPSHOT_MEMBER_BYTES = 512 * 1024 * 1024
MAX_SNAPSHOT_TOTAL_BYTES = 2 * 1024 * 1024 * 1024

_SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
    }
)


@dataclass
class SnapshotFileEntry:
    """Metadata and integrity checksum for one file inside an annotation snapshot."""

    path: str
    kind: str
    size_bytes: int
    sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SnapshotResult:
    """Outcome summary for creating a checksummed annotation snapshot archive."""

    source_path: str
    archive_path: str
    dry_run: bool
    file_count: int = 0
    ndjson_count: int = 0
    json_count: int = 0
    manifest_count: int = 0
    total_bytes: int = 0
    archive_bytes: int = 0
    created_at_utc: str = ""
    files: List[SnapshotFileEntry] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RestoreResult:
    """Outcome summary for verifying and restoring a checksummed annotation snapshot."""

    archive_path: str
    output_dir: str
    dry_run: bool
    overwrite: bool
    verified_checksums: bool
    file_count: int = 0
    files_restored: int = 0
    files_skipped: int = 0
    backups_created: List[str] = field(default_factory=list)
    restored_paths: List[str] = field(default_factory=list)
    skipped_paths: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _utc_timestamp_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _utc_timestamp_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _validate_snapshot_relpath(raw_name: str) -> str:
    """Validate and normalize a relative POSIX member path inside a snapshot zip."""
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError("Snapshot archive member path must be a non-empty string.")
    if "\x00" in raw_name:
        raise ValueError(f"Snapshot member path contains NUL byte: {raw_name!r}")
    if "\\" in raw_name:
        raise ValueError(
            f"Snapshot member path must use forward slashes only: {raw_name!r}"
        )
    if raw_name.startswith("/"):
        raise ValueError(f"Snapshot member path must be relative: {raw_name!r}")

    posix = PurePosixPath(raw_name)
    parts = posix.parts
    if not parts:
        raise ValueError(f"Snapshot member path is empty: {raw_name!r}")
    for part in parts:
        if part in ("", ".", ".."):
            raise ValueError(
                f"Snapshot member path contains unsafe traversal segment: {raw_name!r}"
            )
        if ":" in part:
            raise ValueError(
                f"Snapshot member path contains unsafe drive/colon segment: {raw_name!r}"
            )
    return "/".join(parts)


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    mode = info.external_attr >> 16
    return bool(mode and stat.S_ISLNK(mode))


def _is_labelme_json_file(path: Path) -> bool:
    name_lower = path.name.lower()
    if (
        not name_lower.endswith(".json")
        or name_lower.endswith(".idx.json")
        or name_lower == SNAPSHOT_MANIFEST_NAME
        or name_lower == PROJECT_MANIFEST_NAME
        or ".bak" in name_lower
    ):
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(payload, dict) and isinstance(payload.get("shapes"), list)


def _classify_source_file(
    path: Path, *, explicit_single_file: bool = False
) -> Optional[str]:
    name = path.name
    if name.endswith(STORE_SUFFIX):
        return "ndjson"
    if name == PROJECT_MANIFEST_NAME:
        return "manifest"
    if name.lower().endswith(".json"):
        if explicit_single_file:
            return "labelme_json"
        if _is_labelme_json_file(path):
            return "labelme_json"
    return None


def _discover_snapshot_files(
    source_path: Path,
    *,
    recursive: bool = True,
    exclude_path: Optional[Path] = None,
) -> List[Tuple[Path, str, str]]:
    """Return sorted ``(absolute_path, rel_posix, kind)`` entries for snapshot packaging."""
    if not source_path.exists():
        raise FileNotFoundError(f"Snapshot source path does not exist: {source_path}")

    resolved_exclude = exclude_path.resolve() if exclude_path is not None else None
    discovered: List[Tuple[Path, str, str]] = []

    if source_path.is_file():
        kind = _classify_source_file(source_path, explicit_single_file=True)
        if kind is None:
            raise ValueError(
                f"Unsupported snapshot input file (expected LabelMe .json, "
                f"{STORE_SUFFIX}, or {PROJECT_MANIFEST_NAME}): {source_path}"
            )
        rel = _validate_snapshot_relpath(source_path.name)
        discovered.append((source_path.resolve(), rel, kind))
        return discovered

    source_root = source_path.resolve()
    candidates: List[Path] = []
    if recursive:
        for dirpath, dirnames, filenames in os.walk(source_root, followlinks=False):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in _SKIP_DIR_NAMES and not (Path(dirpath) / d).is_symlink()
            )
            for fname in sorted(filenames):
                candidates.append(Path(dirpath) / fname)
    else:
        for entry in sorted(source_root.iterdir(), key=lambda p: p.name):
            if entry.is_file() and not entry.is_symlink():
                candidates.append(entry)

    for candidate in candidates:
        if candidate.is_symlink():
            continue
        resolved = candidate.resolve()
        if resolved_exclude is not None and resolved == resolved_exclude:
            continue
        try:
            rel_posix = resolved.relative_to(source_root).as_posix()
        except ValueError:
            continue
        kind = _classify_source_file(resolved, explicit_single_file=False)
        if kind is None:
            continue
        safe_rel = _validate_snapshot_relpath(rel_posix)
        discovered.append((resolved, safe_rel, kind))

    discovered.sort(key=lambda item: item[1])
    return discovered


def _make_backup_copy(target: Path) -> Path:
    stamp = _utc_timestamp_compact()
    candidate = target.with_name(f"{target.name}.{stamp}.bak")
    counter = 1
    while candidate.exists():
        candidate = target.with_name(f"{target.name}.{stamp}.{counter}.bak")
        counter += 1
    shutil.copy2(target, candidate)
    return candidate


def _write_bytes_atomically(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                logger.debug("fsync unavailable for %s", tmp_path, exc_info=True)
        os.replace(tmp_path, target)
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                logger.debug("Failed removing temp file %s", tmp_path, exc_info=True)


def _resolve_safe_destination(dest_root: Path, rel_posix: str) -> Path:
    safe_rel = _validate_snapshot_relpath(rel_posix)
    current = dest_root
    parts = PurePosixPath(safe_rel).parts
    for part in parts[:-1]:
        current = current / part
        if current.is_symlink():
            raise ValueError(
                f"Refusing to restore through symlink directory: {current}"
            )
    target = current / parts[-1]
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink destination: {target}")
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(dest_root)
    except ValueError as exc:
        raise ValueError(
            f"Restore destination escapes output directory: {rel_posix!r}"
        ) from exc
    return target


def _default_archive_path(source_path: Path) -> Path:
    stamp = _utc_timestamp_compact()
    if source_path.is_file():
        return source_path.parent / f"{source_path.stem}_snapshot_{stamp}.zip"
    return source_path / f"{source_path.name}_snapshot_{stamp}.zip"


def create_annotation_snapshot(
    source: str | Path,
    output_path: str | Path | None = None,
    *,
    recursive: bool = True,
    dry_run: bool = False,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> SnapshotResult:
    """Create a portable, SHA-256 checksummed zip snapshot of project annotations."""
    source_path = Path(source).expanduser().resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"Snapshot source path does not exist: {source_path}")

    archive_path = (
        Path(output_path).expanduser().resolve()
        if output_path is not None and str(output_path).strip()
        else _default_archive_path(source_path).resolve()
    )

    if progress_cb is not None:
        progress_cb(5, "Scanning annotation files...")
    discovered = _discover_snapshot_files(
        source_path,
        recursive=recursive,
        exclude_path=archive_path,
    )
    created_at = _utc_timestamp_iso()
    entries: List[SnapshotFileEntry] = []
    payloads: List[Tuple[str, bytes]] = []
    ndjson_count = 0
    json_count = 0
    manifest_count = 0
    total_bytes = 0
    cancelled = False
    total_files = len(discovered)

    for idx, (abs_path, rel_posix, kind) in enumerate(discovered, start=1):
        if cancel_check is not None and cancel_check():
            cancelled = True
            break
        if progress_cb is not None and (
            idx == 1 or idx % 25 == 0 or idx == total_files
        ):
            pct = 10 + int((idx / max(1, total_files)) * (85 if dry_run else 50))
            progress_cb(pct, f"Hashing {rel_posix} ({idx}/{total_files})...")
        if kind == "ndjson":
            AnnotationStore.flush_active_buffers(abs_path)
            ndjson_count += 1
        elif kind == "labelme_json":
            json_count += 1
        elif kind == "manifest":
            manifest_count += 1

        raw = abs_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        size = len(raw)
        total_bytes += size
        entries.append(
            SnapshotFileEntry(
                path=rel_posix,
                kind=kind,
                size_bytes=size,
                sha256=digest,
            )
        )
        if not dry_run:
            payloads.append((rel_posix, raw))

    archive_bytes = 0
    if not dry_run and not cancelled:
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_payload = {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "created_at_utc": created_at,
            "source_name": source_path.name,
            "file_count": len(entries),
            "ndjson_count": ndjson_count,
            "json_count": json_count,
            "manifest_count": manifest_count,
            "total_bytes": total_bytes,
            "files": [entry.to_dict() for entry in entries],
        }
        manifest_bytes = json.dumps(manifest_payload, indent=2, sort_keys=False).encode(
            "utf-8"
        )
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(archive_path.parent),
                prefix=f".{archive_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_fh:
                tmp_path = Path(tmp_fh.name)
            with zipfile.ZipFile(
                tmp_path,
                mode="w",
                compression=zipfile.ZIP_DEFLATED,
            ) as zf:
                zf.writestr(SNAPSHOT_MANIFEST_NAME, manifest_bytes)
                for idx, (rel_posix, raw) in enumerate(payloads, start=1):
                    if cancel_check is not None and cancel_check():
                        cancelled = True
                        break
                    if progress_cb is not None and (
                        idx == 1 or idx % 25 == 0 or idx == len(payloads)
                    ):
                        pct = 60 + int((idx / max(1, len(payloads))) * 35)
                        progress_cb(
                            pct, f"Archiving {rel_posix} ({idx}/{len(payloads)})..."
                        )
                    zf.writestr(rel_posix, raw)
            if not cancelled:
                os.replace(tmp_path, archive_path)
                archive_bytes = int(archive_path.stat().st_size)
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    logger.debug(
                        "Failed removing temp archive %s", tmp_path, exc_info=True
                    )

    if progress_cb is not None and not cancelled:
        progress_cb(100, f"Snapshot ready ({len(entries)} file(s)).")

    return SnapshotResult(
        source_path=str(source_path),
        archive_path=str(archive_path),
        dry_run=bool(dry_run),
        file_count=len(entries),
        ndjson_count=ndjson_count,
        json_count=json_count,
        manifest_count=manifest_count,
        total_bytes=total_bytes,
        archive_bytes=archive_bytes,
        created_at_utc=created_at,
        files=entries,
    )


def _read_bounded_member(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_bytes: int,
) -> bytes:
    if info.file_size > max_bytes:
        raise ValueError(
            f"Snapshot member {info.filename!r} exceeds size limit "
            f"({info.file_size} > {max_bytes} bytes)."
        )
    chunks: List[bytes] = []
    read_total = 0
    with zf.open(info, "r") as stream:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            read_total += len(chunk)
            if read_total > max_bytes:
                raise ValueError(
                    f"Snapshot member {info.filename!r} expanded beyond limit "
                    f"({read_total} > {max_bytes} bytes)."
                )
            chunks.append(chunk)
    return b"".join(chunks)


def restore_annotation_snapshot(
    archive_path: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    dry_run: bool = False,
    backup: bool = True,
    verify_checksums: bool = True,
    max_member_bytes: int = MAX_SNAPSHOT_MEMBER_BYTES,
    max_total_bytes: int = MAX_SNAPSHOT_TOTAL_BYTES,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> RestoreResult:
    """Verify SHA-256 checksums and atomically restore an annotation snapshot archive."""
    src_archive = Path(archive_path).expanduser().resolve()
    if not src_archive.is_file():
        raise FileNotFoundError(f"Snapshot archive does not exist: {src_archive}")

    dest_root = Path(output_dir).expanduser().resolve()
    if dest_root.exists() and not dest_root.is_dir():
        raise ValueError(f"Restore output path is not a directory: {dest_root}")

    if progress_cb is not None:
        progress_cb(5, "Verifying archive structure and checksums...")

    verified_payloads: List[Tuple[str, Path, bytes]] = []
    cancelled = False
    with zipfile.ZipFile(src_archive, mode="r") as zf:
        infos_by_name: Dict[str, zipfile.ZipInfo] = {}
        for info in zf.infolist():
            if _is_zip_symlink(info):
                raise ValueError(
                    f"Refusing snapshot archive containing symlink member: {info.filename!r}"
                )
            if info.is_dir():
                trimmed = info.filename.rstrip("/")
                if trimmed:
                    _validate_snapshot_relpath(trimmed)
                continue
            safe_name = _validate_snapshot_relpath(info.filename)
            if safe_name in infos_by_name:
                raise ValueError(
                    f"Snapshot archive contains duplicate member: {safe_name!r}"
                )
            infos_by_name[safe_name] = info

        manifest_info = infos_by_name.get(SNAPSHOT_MANIFEST_NAME)
        if manifest_info is None:
            raise ValueError(
                f"Snapshot archive is missing required {SNAPSHOT_MANIFEST_NAME}."
            )
        manifest_raw = _read_bounded_member(
            zf, manifest_info, max_bytes=16 * 1024 * 1024
        )
        try:
            manifest = json.loads(manifest_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid snapshot manifest JSON: {exc}") from exc
        if not isinstance(manifest, dict) or not isinstance(
            manifest.get("files"), list
        ):
            raise ValueError(
                "Invalid snapshot manifest structure: missing 'files' list."
            )

        manifest_files = manifest["files"]
        total_manifest = len(manifest_files)
        cumulative_bytes = 0
        seen_manifest_paths: set[str] = set()
        for idx, entry in enumerate(manifest_files, start=1):
            if cancel_check is not None and cancel_check():
                cancelled = True
                break
            if not isinstance(entry, dict):
                raise ValueError("Invalid snapshot manifest file entry.")
            rel_posix = _validate_snapshot_relpath(str(entry.get("path") or ""))
            if rel_posix == SNAPSHOT_MANIFEST_NAME:
                raise ValueError(
                    "Snapshot manifest must not list itself as a data file."
                )
            if rel_posix in seen_manifest_paths:
                raise ValueError(f"Duplicate manifest entry: {rel_posix!r}")
            seen_manifest_paths.add(rel_posix)

            member_info = infos_by_name.get(rel_posix)
            if member_info is None:
                raise ValueError(
                    f"Snapshot archive is missing manifest file: {rel_posix!r}"
                )
            raw = _read_bounded_member(zf, member_info, max_bytes=max_member_bytes)
            cumulative_bytes += len(raw)
            if cumulative_bytes > max_total_bytes:
                raise ValueError(
                    f"Snapshot total extracted size exceeds limit "
                    f"({cumulative_bytes} > {max_total_bytes} bytes)."
                )
            if verify_checksums:
                expected_sha = str(entry.get("sha256") or "").strip().lower()
                expected_size = entry.get("size_bytes")
                actual_sha = hashlib.sha256(raw).hexdigest()
                if not expected_sha or actual_sha != expected_sha:
                    raise ValueError(
                        f"Checksum mismatch for {rel_posix!r}: "
                        f"expected {expected_sha or '<missing>'}, got {actual_sha}."
                    )
                if expected_size is not None and int(expected_size) != len(raw):
                    raise ValueError(
                        f"Size mismatch for {rel_posix!r}: "
                        f"expected {expected_size}, got {len(raw)} bytes."
                    )

            target_path = _resolve_safe_destination(dest_root, rel_posix)
            verified_payloads.append((rel_posix, target_path, raw))
            if progress_cb is not None and (
                idx == 1 or idx % 25 == 0 or idx == total_manifest
            ):
                pct = 10 + int((idx / max(1, total_manifest)) * 45)
                progress_cb(pct, f"Verified {rel_posix} ({idx}/{total_manifest})...")

    backups_created: List[str] = []
    restored_paths: List[str] = []
    skipped_paths: List[str] = []

    if not dry_run and not cancelled:
        dest_root.mkdir(parents=True, exist_ok=True)

    if not cancelled:
        total_verified = len(verified_payloads)
        for idx, (rel_posix, target_path, raw) in enumerate(verified_payloads, start=1):
            if cancel_check is not None and cancel_check():
                cancelled = True
                break
            exists = target_path.exists()
            if exists and not overwrite:
                skipped_paths.append(rel_posix)
                continue
            if dry_run:
                restored_paths.append(rel_posix)
                continue
            if exists and backup:
                backup_path = _make_backup_copy(target_path)
                backups_created.append(str(backup_path))
            _write_bytes_atomically(target_path, raw)
            if target_path.name.endswith(STORE_SUFFIX):
                AnnotationStore.invalidate_cache(target_path)
            restored_paths.append(rel_posix)
            if progress_cb is not None and (
                idx == 1 or idx % 25 == 0 or idx == total_verified
            ):
                pct = 55 + int((idx / max(1, total_verified)) * 40)
                progress_cb(pct, f"Restoring {rel_posix} ({idx}/{total_verified})...")

    if progress_cb is not None and not cancelled:
        progress_cb(
            100,
            f"Restore {'preview' if dry_run else 'complete'} "
            f"({len(restored_paths)} restored, {len(skipped_paths)} skipped).",
        )

    return RestoreResult(
        archive_path=str(src_archive),
        output_dir=str(dest_root),
        dry_run=bool(dry_run),
        overwrite=bool(overwrite),
        verified_checksums=bool(verify_checksums),
        file_count=len(verified_payloads),
        files_restored=len(restored_paths),
        files_skipped=len(skipped_paths),
        backups_created=backups_created,
        restored_paths=restored_paths,
        skipped_paths=skipped_paths,
    )


def format_snapshot_result(result: SnapshotResult) -> str:
    """Format a SnapshotResult as a concise human-readable summary."""
    tag = "DRY-RUN" if result.dry_run else "SNAPSHOT"
    lines = [
        f"[{tag}] {result.source_path} -> {result.archive_path}",
        (
            f"Files: {result.file_count} "
            f"(ndjson={result.ndjson_count}, json={result.json_count}, "
            f"manifest={result.manifest_count}), raw={result.total_bytes} B"
        ),
    ]
    if not result.dry_run:
        lines.append(f"Archive size: {result.archive_bytes} B")
    return "\n".join(lines)


def format_restore_result(result: RestoreResult) -> str:
    """Format a RestoreResult as a concise human-readable summary."""
    tag = "DRY-RUN" if result.dry_run else "RESTORED"
    checksum_note = "SHA-256 verified" if result.verified_checksums else "unverified"
    lines = [
        f"[{tag}] {result.archive_path} -> {result.output_dir} ({checksum_note})",
        (
            f"Files: total={result.file_count}, restored={result.files_restored}, "
            f"skipped={result.files_skipped}, overwrite={result.overwrite}"
        ),
    ]
    if result.backups_created:
        lines.append(f"Backups created: {len(result.backups_created)}")
    return "\n".join(lines)
