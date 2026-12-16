"""Hardened download, SHA-256 verification, and atomic cache storage for Digital Twin asset packs.

Uses only the Python standard library plus Annolid's ``safe_http`` and ``atomic_io``
helpers so lean ``annolid[gui]`` installs and frozen desktop bundles import it with
zero optional dependencies.

Security guarantees:
- HTTPS-only downloads with strict host allowlisting on initial URL and every redirect.
- Anti-SSRF private/loopback IP blocking and DNS IP pinning via ``safe_urlopen``.
- Streaming archive size cap + cooperative cancellation before extraction.
- Mandatory SHA-256 verification (constant-time ``hmac.compare_digest``) before opening zip.
- Safe per-member Zip extraction (never calls ``extractall()``): blocks zip-slip paths,
  symlinks, disallowed extensions, file-count exhaustion, and zip-bomb byte expansion.
- Per-file SHA-256 cross-checking against embedded ``MANIFEST.json`` when present.
- Atomic directory promotion via sibling staging directory and ``.pack_receipt.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import threading
from typing import Any, Callable, Collection, Dict, List, Mapping, Optional, Tuple
import urllib.request
import zipfile

from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.logger import logger
from annolid.utils.safe_http import safe_urlopen

DIGITAL_TWIN_ASSETS_RELEASE_TAG = "v1.8.0"
DIGITAL_TWIN_RELEASE_REPO = "healthonrails/annolid"
PACK_RECEIPT_FILENAME = ".pack_receipt.json"
PACK_MANIFEST_FILENAME = "MANIFEST.json"

TRUSTED_DIGITAL_TWIN_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "github-releases.githubusercontent.com",
    }
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_DOWNLOAD_CHUNK_BYTES = 256 * 1024
_EXTRACT_CHUNK_BYTES = 256 * 1024

_PACK_LOCKS_GUARD = threading.Lock()
_PACK_LOCKS: Dict[Tuple[str, str], threading.Lock] = {}


class DigitalTwinAssetError(RuntimeError):
    """Base error for Digital Twin asset download, extraction, or cache failures."""


class DigitalTwinIntegrityError(DigitalTwinAssetError):
    """Raised when a downloaded or cached Digital Twin asset fails verification."""


class DigitalTwinOfflineError(DigitalTwinAssetError):
    """Raised when a network download is requested while offline mode is active."""


@dataclass(frozen=True)
class DigitalTwinAssetPack:
    """Immutable specification of a verified Digital Twin release asset pack."""

    pack_id: str
    title: str
    version: str
    filename: str
    url: str
    sha256: str
    size_bytes: int
    max_archive_bytes: int
    max_uncompressed_bytes: int
    max_files: int
    allowed_extensions: Tuple[str, ...]
    required_files: Tuple[str, ...]
    description: str
    species: str = "Mus musculus"
    bundled_fallback_kind: Optional[str] = None

    @property
    def size_mb(self) -> float:
        return round(float(self.size_bytes) / (1024.0 * 1024.0), 2)

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "pack_id": self.pack_id,
            "title": self.title,
            "version": self.version,
            "filename": self.filename,
            "url": self.url,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "size_mb": self.size_mb,
            "species": self.species,
            "description": self.description,
            "required_files": list(self.required_files),
            "allowed_extensions": list(self.allowed_extensions),
            "bundled_fallback_kind": self.bundled_fallback_kind,
        }


def _github_release_asset_url(tag: str, filename: str) -> str:
    return (
        f"https://github.com/{DIGITAL_TWIN_RELEASE_REPO}/releases/download/"
        f"{tag}/{filename}"
    )


DIGITAL_TWIN_ASSET_CATALOG: Dict[str, DigitalTwinAssetPack] = {
    "mouse_mujoco_runtime": DigitalTwinAssetPack(
        pack_id="mouse_mujoco_runtime",
        title="Mouse Digital Twin — MuJoCo Runtime Assets",
        version="1.8.0",
        filename="Annolid-Mouse-Digital-Twin-MuJoCo-Assets-v1.8.0.zip",
        url=_github_release_asset_url(
            DIGITAL_TWIN_ASSETS_RELEASE_TAG,
            "Annolid-Mouse-Digital-Twin-MuJoCo-Assets-v1.8.0.zip",
        ),
        sha256="1d6a1134c1c9079fe864f5daef6470768b55c956f789e9cb08a8c02b0bea43c5",
        size_bytes=1_899_810,
        max_archive_bytes=16 * 1024 * 1024,
        max_uncompressed_bytes=32 * 1024 * 1024,
        max_files=64,
        allowed_extensions=(".npz", ".obj", ".png", ".json"),
        required_files=(
            "mouse_body_skin.npz",
            "mouse_fur_agouti.png",
            "mouse_fur_c57bl6.png",
            "mouse_fur_balbc.png",
            "mouse_ear_L.obj",
            "mouse_ear_R.obj",
            "mouse_eye_L.obj",
            "mouse_eye_R.obj",
            "mouse_forepaw_L.obj",
            "mouse_forepaw_R.obj",
            "mouse_hindpaw_L.obj",
            "mouse_hindpaw_R.obj",
            "mouse_rhinarium.obj",
        ),
        description=(
            "Compact Blender-sculpted deformable MuJoCo mouse skin (.npz), 3 strain "
            "fur textures (Agouti, C57BL/6J, BALB/c), and 9 macro anatomical organ "
            "meshes (.obj). Also bundled inside standard Annolid installs."
        ),
        species="Mus musculus",
        bundled_fallback_kind="mouse_mujoco",
    ),
    "mouse_blender_studio": DigitalTwinAssetPack(
        pack_id="mouse_blender_studio",
        title="Mouse Digital Twin — High-Res Blender & GLB Studio Pack",
        version="1.8.0",
        filename="Annolid-Mouse-Digital-Twin-Blender-v1.8.0.zip",
        url=_github_release_asset_url(
            DIGITAL_TWIN_ASSETS_RELEASE_TAG,
            "Annolid-Mouse-Digital-Twin-Blender-v1.8.0.zip",
        ),
        sha256="6caab409830e175bcebb12e6c6884037d61a97a07d254c0170b375e51aa1173f",
        size_bytes=167_937_010,
        max_archive_bytes=512 * 1024 * 1024,
        max_uncompressed_bytes=768 * 1024 * 1024,
        max_files=128,
        allowed_extensions=(".blend", ".glb", ".json", ".png"),
        required_files=(
            "mouse_digital_twin_agouti_female.blend",
            "mouse_digital_twin_agouti.blend",
            "mouse_digital_twin_c57bl6.blend",
            "mouse_digital_twin_balbc.blend",
            "mouse_digital_twin_agouti.glb",
            "agouti_female_anatomy_keypoints.json",
            "agouti_male_anatomy_keypoints.json",
        ),
        description=(
            "High-resolution Blender source digital twins (Agouti Female & Male, "
            "C57BL/6J, BALB/c), portable PBR GLB mesh, 3D anatomical keypoint JSONs, "
            "and macro Cycles reference plates."
        ),
        species="Mus musculus",
        bundled_fallback_kind=None,
    ),
}


def get_digital_twin_pack_spec(pack_id: str) -> DigitalTwinAssetPack:
    """Return the immutable catalog entry for ``pack_id``."""
    key = str(pack_id or "").strip().lower()
    if key not in DIGITAL_TWIN_ASSET_CATALOG:
        supported = ", ".join(sorted(DIGITAL_TWIN_ASSET_CATALOG))
        raise ValueError(
            f"Unknown digital twin asset pack {pack_id!r}. Supported packs: {supported}"
        )
    return DIGITAL_TWIN_ASSET_CATALOG[key]


def is_offline_mode() -> bool:
    """Return True when ``ANNOLID_OFFLINE`` disables network asset downloads."""
    raw = str(os.environ.get("ANNOLID_OFFLINE", "") or "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _has_https_proxy_env() -> bool:
    """Return True when the user environment configures an outbound HTTPS proxy."""
    return any(
        str(os.environ.get(var, "") or "").strip()
        for var in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")
    )


def get_digital_twin_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Resolve the local cache root for downloaded Digital Twin asset packs.

    Precedence:
      1. Explicit ``cache_dir`` argument
      2. ``ANNOLID_DIGITAL_TWIN_CACHE_DIR`` environment variable
      3. ``$XDG_CACHE_HOME/annolid/digital_twins``
      4. ``~/.cache/annolid/digital_twins``
    """
    if cache_dir is not None and str(cache_dir).strip():
        return Path(cache_dir).expanduser()
    env_override = str(
        os.environ.get("ANNOLID_DIGITAL_TWIN_CACHE_DIR", "") or ""
    ).strip()
    if env_override:
        return Path(env_override).expanduser()
    xdg = str(os.environ.get("XDG_CACHE_HOME", "") or "").strip()
    if xdg:
        return Path(xdg).expanduser() / "annolid" / "digital_twins"
    return Path.home() / ".cache" / "annolid" / "digital_twins"


def _validate_safe_segment(value: str, label: str) -> str:
    cleaned = str(value or "").strip()
    if not cleaned or cleaned in {".", ".."} or not _SAFE_SEGMENT_RE.fullmatch(cleaned):
        raise ValueError(f"Unsafe {label}: {value!r}")
    return cleaned


def _normalize_sha256(value: str) -> str:
    digest = str(value or "").strip().lower()
    if not _SHA256_RE.fullmatch(digest):
        raise ValueError(f"Expected 64-character hex SHA-256 digest, got {value!r}")
    return digest


def _get_pack_lock(pack_id: str, version: str) -> threading.Lock:
    key = (pack_id, version)
    with _PACK_LOCKS_GUARD:
        lock = _PACK_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PACK_LOCKS[key] = lock
        return lock


def pack_install_dir(
    pack: DigitalTwinAssetPack,
    *,
    cache_dir: str | Path | None = None,
) -> Path:
    """Return the versioned directory where ``pack`` is cached on disk."""
    root = get_digital_twin_cache_dir(cache_dir).expanduser().resolve()
    safe_id = _validate_safe_segment(pack.pack_id, "pack_id")
    safe_ver = _validate_safe_segment(pack.version, "version")
    target = (root / safe_id / safe_ver).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Pack cache directory escapes root: {target}") from exc
    return target


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a local file in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_zip_member_relpath(
    member_name: str,
    *,
    allowed_extensions: Collection[str],
) -> Path:
    """Validate an archive entry path against zip-slip and extension rules."""
    raw = str(member_name or "")
    if not raw or _CONTROL_CHAR_RE.search(raw):
        raise DigitalTwinIntegrityError(
            f"Archive contains unsafe member name: {member_name!r}"
        )
    if "\\" in raw:
        raise DigitalTwinIntegrityError(
            f"Archive member contains backslash path separator: {member_name!r}"
        )
    if raw.startswith("/") or _WINDOWS_DRIVE_RE.match(raw):
        raise DigitalTwinIntegrityError(
            f"Archive member uses absolute or drive-qualified path: {member_name!r}"
        )
    parts = [part for part in raw.split("/") if part != ""]
    if not parts:
        raise DigitalTwinIntegrityError("Archive contains empty member path.")
    for part in parts:
        if part in {".", ".."}:
            raise DigitalTwinIntegrityError(
                f"Archive member contains path traversal segment: {member_name!r}"
            )
    rel_path = Path(*parts)
    if rel_path.name == PACK_RECEIPT_FILENAME:
        raise DigitalTwinIntegrityError(
            f"Archive member collides with reserved receipt file: {member_name!r}"
        )
    suffix = rel_path.suffix.lower()
    allowed = {str(ext).lower() for ext in allowed_extensions}
    if suffix not in allowed:
        raise DigitalTwinIntegrityError(
            f"Archive member {member_name!r} has disallowed extension {suffix!r} "
            f"(allowed: {sorted(allowed)})."
        )
    return rel_path


def _is_zip_symlink_or_special(info: zipfile.ZipInfo) -> bool:
    unix_mode = (info.external_attr >> 16) & 0o170000
    if unix_mode == 0:
        return False
    return unix_mode not in {stat.S_IFREG, stat.S_IFDIR}


def _safe_extract_zip(
    zip_path: Path,
    staging_dir: Path,
    pack: DigitalTwinAssetPack,
    *,
    cancel_event: Optional[threading.Event] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Safely extract verified ``zip_path`` into ``staging_dir`` without ``extractall()``."""
    staging_root = staging_dir.resolve()
    extracted_files: Dict[str, Dict[str, Any]] = {}
    total_extracted_bytes = 0

    with zipfile.ZipFile(zip_path, mode="r") as zf:
        infos = zf.infolist()
        file_infos = [info for info in infos if not info.is_dir()]
        if len(file_infos) > pack.max_files:
            raise DigitalTwinIntegrityError(
                f"Archive contains {len(file_infos)} files, exceeding limit {pack.max_files}."
            )

        declared_total = 0
        for info in infos:
            if _is_zip_symlink_or_special(info):
                raise DigitalTwinIntegrityError(
                    f"Archive contains symlink or special file entry: {info.filename!r}"
                )
            if info.is_dir():
                continue
            declared_total += max(0, int(info.file_size))
        if declared_total > pack.max_uncompressed_bytes:
            raise DigitalTwinIntegrityError(
                f"Archive declared uncompressed size ({declared_total} bytes) exceeds "
                f"limit ({pack.max_uncompressed_bytes} bytes)."
            )

        total_count = max(1, len(file_infos))
        for idx, info in enumerate(file_infos, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Digital twin asset extraction canceled.")

            rel_path = _validate_zip_member_relpath(
                info.filename, allowed_extensions=pack.allowed_extensions
            )
            rel_posix = rel_path.as_posix()
            if rel_posix in extracted_files:
                raise DigitalTwinIntegrityError(
                    f"Archive contains duplicate member path: {rel_posix!r}"
                )

            dest = (staging_root / rel_path).resolve()
            try:
                dest.relative_to(staging_root)
            except ValueError as exc:
                raise DigitalTwinIntegrityError(
                    f"Archive member escapes staging directory: {info.filename!r}"
                ) from exc

            dest.parent.mkdir(parents=True, exist_ok=True)
            member_hasher = hashlib.sha256()
            member_bytes = 0
            with zf.open(info, mode="r") as src, dest.open("wb") as dst:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError(
                            "Digital twin asset extraction canceled."
                        )
                    chunk = src.read(_EXTRACT_CHUNK_BYTES)
                    if not chunk:
                        break
                    member_bytes += len(chunk)
                    total_extracted_bytes += len(chunk)
                    if total_extracted_bytes > pack.max_uncompressed_bytes:
                        raise DigitalTwinIntegrityError(
                            f"Archive expanded beyond {pack.max_uncompressed_bytes} byte limit."
                        )
                    member_hasher.update(chunk)
                    dst.write(chunk)
            try:
                os.chmod(dest, 0o644)
            except OSError:
                pass

            extracted_files[rel_posix] = {
                "size_bytes": member_bytes,
                "sha256": member_hasher.hexdigest(),
            }
            if progress_callback is not None:
                pct = 85 + int(round((idx / total_count) * 14.0))
                progress_callback(min(99, pct), f"Extracting {rel_path.name}…")

    # Verify required files are present
    missing_required = [
        req for req in pack.required_files if req not in extracted_files
    ]
    if missing_required:
        raise DigitalTwinIntegrityError(
            f"Archive for {pack.pack_id!r} missing required file(s): "
            f"{', '.join(missing_required)}"
        )

    # Cross-check embedded MANIFEST.json if present
    manifest_path = staging_root / PACK_MANIFEST_FILENAME
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DigitalTwinIntegrityError(
                f"Corrupt {PACK_MANIFEST_FILENAME} in archive: {exc}"
            ) from exc
        if isinstance(manifest, Mapping):
            manifest_pack_id = str(manifest.get("pack_id") or "").strip()
            if manifest_pack_id and manifest_pack_id != pack.pack_id:
                raise DigitalTwinIntegrityError(
                    f"Archive manifest pack_id mismatch: expected {pack.pack_id!r}, "
                    f"got {manifest_pack_id!r}"
                )
            for item in manifest.get("files") or ():
                if not isinstance(item, Mapping):
                    continue
                rel = str(item.get("path") or "").strip()
                expected_file_sha = str(item.get("sha256") or "").strip().lower()
                if not rel or not expected_file_sha:
                    continue
                actual = extracted_files.get(rel)
                if actual is None:
                    raise DigitalTwinIntegrityError(
                        f"Manifest entry missing from extracted archive: {rel!r}"
                    )
                if not hmac.compare_digest(str(actual["sha256"]), expected_file_sha):
                    raise DigitalTwinIntegrityError(
                        f"Extracted file checksum mismatch for {rel!r}."
                    )

    return extracted_files


def _load_pack_receipt(install_dir: Path) -> Optional[Dict[str, Any]]:
    receipt_path = install_dir / PACK_RECEIPT_FILENAME
    if not receipt_path.is_file():
        return None
    try:
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def verify_cached_pack(
    pack_id: str,
    *,
    cache_dir: str | Path | None = None,
    verify_file_hashes: bool = True,
) -> Dict[str, Any]:
    """Verify a cached Digital Twin pack's receipt, presence, and (optionally) per-file SHA-256."""
    pack = get_digital_twin_pack_spec(pack_id)
    target_dir = pack_install_dir(pack, cache_dir=cache_dir)
    if not target_dir.is_dir():
        return {
            "pack_id": pack.pack_id,
            "version": pack.version,
            "cached": False,
            "verified": False,
            "path": str(target_dir),
            "reason": "Not downloaded",
            "missing_files": list(pack.required_files),
            "corrupted_files": [],
        }

    receipt = _load_pack_receipt(target_dir)
    if receipt is None:
        return {
            "pack_id": pack.pack_id,
            "version": pack.version,
            "cached": True,
            "verified": False,
            "path": str(target_dir),
            "reason": "Missing or invalid cache receipt",
            "missing_files": [],
            "corrupted_files": [PACK_RECEIPT_FILENAME],
        }

    expected_sha = _normalize_sha256(pack.sha256)
    receipt_sha = str(receipt.get("archive_sha256") or "").strip().lower()
    if (
        receipt.get("pack_id") != pack.pack_id
        or receipt.get("version") != pack.version
        or not _SHA256_RE.fullmatch(receipt_sha)
        or not hmac.compare_digest(receipt_sha, expected_sha)
    ):
        return {
            "pack_id": pack.pack_id,
            "version": pack.version,
            "cached": True,
            "verified": False,
            "path": str(target_dir),
            "reason": "Cached receipt digest/version does not match pinned catalog",
            "missing_files": [],
            "corrupted_files": [PACK_RECEIPT_FILENAME],
        }

    files_map = receipt.get("files")
    if not isinstance(files_map, Mapping):
        return {
            "pack_id": pack.pack_id,
            "version": pack.version,
            "cached": True,
            "verified": False,
            "path": str(target_dir),
            "reason": "Receipt file inventory is malformed",
            "missing_files": [],
            "corrupted_files": [PACK_RECEIPT_FILENAME],
        }

    missing: List[str] = []
    corrupted: List[str] = []
    resolved_root = target_dir.resolve()

    for req in pack.required_files:
        if req not in files_map:
            missing.append(req)

    for rel_posix, meta in files_map.items():
        if not isinstance(meta, Mapping):
            corrupted.append(str(rel_posix))
            continue
        try:
            rel_path = _validate_zip_member_relpath(
                str(rel_posix), allowed_extensions=pack.allowed_extensions
            )
            raw_file_path = resolved_root / rel_path
            if raw_file_path.is_symlink():
                corrupted.append(str(rel_posix))
                continue
            # Also reject any symlinked parent component inside the pack directory.
            probe = raw_file_path.parent
            symlink_ancestor = False
            while probe != resolved_root and probe != probe.parent:
                if probe.is_symlink():
                    symlink_ancestor = True
                    break
                probe = probe.parent
            if symlink_ancestor:
                corrupted.append(str(rel_posix))
                continue
            file_path = raw_file_path.resolve()
            file_path.relative_to(resolved_root)
        except (DigitalTwinIntegrityError, ValueError):
            corrupted.append(str(rel_posix))
            continue
        if not file_path.is_file() or file_path.is_symlink():
            missing.append(str(rel_posix))
            continue
        expected_size = meta.get("size_bytes")
        try:
            actual_size = file_path.stat().st_size
        except OSError:
            missing.append(str(rel_posix))
            continue
        if expected_size is not None:
            try:
                expected_size_int = int(expected_size)
            except (TypeError, ValueError):
                corrupted.append(str(rel_posix))
                continue
            if expected_size_int != actual_size:
                corrupted.append(str(rel_posix))
                continue
        if verify_file_hashes:
            expected_fsha = str(meta.get("sha256") or "").strip().lower()
            if not _SHA256_RE.fullmatch(expected_fsha) or not hmac.compare_digest(
                sha256_file(file_path), expected_fsha
            ):
                corrupted.append(str(rel_posix))

    verified = not missing and not corrupted
    if verified:
        reason = (
            f"Verified ({len(files_map)} files, SHA-256 {expected_sha[:12]}…)"
            if verify_file_hashes
            else f"Cached ({len(files_map)} files, receipt verified)"
        )
    elif missing:
        reason = f"Missing {len(missing)} file(s): {', '.join(missing[:3])}"
    else:
        reason = (
            f"Checksum mismatch on {len(corrupted)} file(s): {', '.join(corrupted[:3])}"
        )

    return {
        "pack_id": pack.pack_id,
        "version": pack.version,
        "cached": True,
        "verified": verified,
        "path": str(target_dir),
        "reason": reason,
        "file_count": len(files_map),
        "missing_files": missing,
        "corrupted_files": corrupted,
    }


def get_cached_pack_dir(
    pack_id: str,
    *,
    cache_dir: str | Path | None = None,
    verify_file_hashes: bool = False,
) -> Optional[Path]:
    """Return the local directory of a verified cached pack, or None if absent/invalid."""
    report = verify_cached_pack(
        pack_id,
        cache_dir=cache_dir,
        verify_file_hashes=verify_file_hashes,
    )
    if report.get("verified"):
        return Path(str(report["path"]))
    return None


def _promote_staging_dir(staging_dir: Path, target_dir: Path) -> None:
    """Atomically promote ``staging_dir`` into ``target_dir`` with rollback on failure."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    backup_dir: Optional[Path] = None
    try:
        if target_dir.exists():
            backup_dir = target_dir.parent / (
                f".{target_dir.name}.old.{os.getpid()}.{threading.get_ident()}"
            )
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
            os.replace(target_dir, backup_dir)
        os.replace(staging_dir, target_dir)
    except BaseException:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            try:
                os.replace(backup_dir, target_dir)
            except OSError:
                pass
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def download_and_cache_pack(
    pack_id: str,
    *,
    cache_dir: str | Path | None = None,
    force_redownload: bool = False,
    verify_existing: bool = False,
    timeout: float = 60.0,
    offline: Optional[bool] = None,
    url_override: Optional[str] = None,
    expected_sha256_override: Optional[str] = None,
    allow_custom_host: bool = False,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    log_callback: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    urlopen_func: Optional[Callable[..., Any]] = None,
) -> Path:
    """Download, SHA-256 verify, safely extract, and atomically cache a Digital Twin pack."""
    pack = get_digital_twin_pack_spec(pack_id)
    effective_url = str(url_override or pack.url).strip()
    effective_sha256 = _normalize_sha256(expected_sha256_override or pack.sha256)
    allowed_hosts: Optional[Collection[str]] = (
        None if allow_custom_host else TRUSTED_DIGITAL_TWIN_HOSTS
    )

    def _emit_log(msg: str) -> None:
        logger.info("DigitalTwinAssets[%s]: %s", pack.pack_id, msg)
        if log_callback is not None:
            log_callback(msg)

    def _emit_progress(pct: int, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(max(0, min(100, int(pct))), msg)

    lock = _get_pack_lock(pack.pack_id, pack.version)
    with lock:
        if not force_redownload:
            existing = get_cached_pack_dir(
                pack.pack_id,
                cache_dir=cache_dir,
                verify_file_hashes=verify_existing,
            )
            if existing is not None:
                _emit_progress(100, f"{pack.title} ready (cached).")
                return existing

        effective_offline = is_offline_mode() if offline is None else bool(offline)
        if effective_offline:
            raise DigitalTwinOfflineError(
                f"Cannot download {pack.pack_id!r} while offline mode is active "
                "(unset ANNOLID_OFFLINE or pre-populate the cache)."
            )

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Digital twin asset download canceled.")

        target_dir = pack_install_dir(pack, cache_dir=cache_dir)
        target_dir.parent.mkdir(parents=True, exist_ok=True)

        _emit_log(
            f"Downloading {pack.filename} ({pack.size_mb:.2f} MB, "
            f"pinned SHA-256 {effective_sha256[:12]}…) from {effective_url}"
        )
        _emit_progress(1, f"Connecting to GitHub Releases for {pack.filename}…")

        part_path: Optional[Path] = None
        staging_dir: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(target_dir.parent),
                prefix=f".{pack.filename}.",
                suffix=".part",
                delete=False,
            ) as tmp_fh:
                part_path = Path(tmp_fh.name)
                req = urllib.request.Request(  # noqa: S310 - validated by safe_urlopen
                    effective_url,
                    headers={"User-Agent": "Annolid-DigitalTwinAssets/1.8"},
                )
                hasher = hashlib.sha256()
                downloaded = 0

                with safe_urlopen(
                    req,
                    timeout=max(5.0, float(timeout)),
                    allowed_schemes=("https",),
                    allowed_hosts=allowed_hosts,
                    allow_private=False,
                    allow_loopback=False,
                    allow_redirects=True,
                    max_redirects=5,
                    trust_env=_has_https_proxy_env(),
                    urlopen_func=urlopen_func,
                ) as resp:
                    headers = getattr(resp, "headers", None)
                    raw_len = headers.get("Content-Length") if headers else None
                    declared_len: Optional[int] = None
                    if raw_len is not None:
                        try:
                            declared_len = int(str(raw_len).strip())
                        except ValueError:
                            declared_len = None
                    if (
                        declared_len is not None
                        and declared_len > pack.max_archive_bytes
                    ):
                        raise DigitalTwinIntegrityError(
                            f"Remote Content-Length ({declared_len} bytes) exceeds "
                            f"maximum allowed archive size ({pack.max_archive_bytes} bytes)."
                        )

                    expected_total = declared_len or pack.size_bytes
                    last_reported_pct = -1

                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            raise InterruptedError(
                                "Digital twin asset download canceled."
                            )
                        chunk = resp.read(_DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        downloaded += len(chunk)
                        if downloaded > pack.max_archive_bytes:
                            raise DigitalTwinIntegrityError(
                                f"Download exceeded maximum allowed archive limit "
                                f"({pack.max_archive_bytes} bytes)."
                            )
                        hasher.update(chunk)
                        tmp_fh.write(chunk)

                        if expected_total > 0:
                            pct = min(
                                80, max(2, int((downloaded / expected_total) * 80.0))
                            )
                            if pct != last_reported_pct:
                                last_reported_pct = pct
                                dl_mb = downloaded / (1024.0 * 1024.0)
                                tot_mb = expected_total / (1024.0 * 1024.0)
                                _emit_progress(
                                    pct,
                                    f"Downloading {pack.filename}: "
                                    f"{dl_mb:.1f} / {tot_mb:.1f} MB…",
                                )

                tmp_fh.flush()
                try:
                    os.fsync(tmp_fh.fileno())
                except OSError:
                    pass

            actual_sha256 = hasher.hexdigest()
            _emit_progress(82, "Verifying SHA-256 cryptographic digest…")
            if not hmac.compare_digest(actual_sha256, effective_sha256):
                raise DigitalTwinIntegrityError(
                    f"SHA-256 verification failed for {pack.filename}: "
                    f"expected {effective_sha256}, got {actual_sha256}. "
                    "Temporary download was deleted."
                )
            _emit_log(
                f"SHA-256 verified ({actual_sha256[:16]}…, {downloaded} bytes). "
                "Extracting safely…"
            )

            staging_dir = Path(
                tempfile.mkdtemp(
                    dir=str(target_dir.parent),
                    prefix=f".{pack.pack_id}-{pack.version}.staging.",
                )
            )
            extracted_files = _safe_extract_zip(
                part_path,
                staging_dir,
                pack,
                cancel_event=cancel_event,
                progress_callback=_emit_progress,
            )

            receipt = {
                "schema_version": 1,
                "pack_id": pack.pack_id,
                "version": pack.version,
                "filename": pack.filename,
                "archive_sha256": actual_sha256,
                "archive_size_bytes": downloaded,
                "source_url": effective_url,
                "files": extracted_files,
            }
            atomic_write_json(staging_dir / PACK_RECEIPT_FILENAME, receipt, indent=2)
            _promote_staging_dir(staging_dir, target_dir)
            staging_dir = None

            _emit_log(
                f"Cached {pack.title} ({len(extracted_files)} verified files) -> {target_dir}"
            )
            _emit_progress(100, f"{pack.title} ready (SHA-256 verified).")
            return target_dir
        finally:
            if part_path is not None:
                try:
                    part_path.unlink(missing_ok=True)
                except OSError:
                    pass
            if staging_dir is not None and staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)


def clear_cached_pack(
    pack_id: Optional[str] = None,
    *,
    cache_dir: str | Path | None = None,
) -> List[Path]:
    """Remove cached Digital Twin pack directory (or all cached packs if ``pack_id`` is None)."""
    root = get_digital_twin_cache_dir(cache_dir).expanduser().resolve()
    removed: List[Path] = []
    if not root.is_dir():
        return removed

    if pack_id is None:
        pack_specs = list(DIGITAL_TWIN_ASSET_CATALOG.values())
    else:
        pack_specs = [get_digital_twin_pack_spec(pack_id)]

    for spec in pack_specs:
        target = pack_install_dir(spec, cache_dir=root)
        try:
            target.relative_to(root)
        except ValueError:
            continue
        with _get_pack_lock(spec.pack_id, spec.version):
            if target.exists():
                shutil.rmtree(target)
                removed.append(target)
                # Clean up empty parent pack_id directory if empty
                try:
                    if target.parent != root and not any(target.parent.iterdir()):
                        target.parent.rmdir()
                except OSError:
                    pass
    return removed


__all__ = [
    "DIGITAL_TWIN_ASSET_CATALOG",
    "DIGITAL_TWIN_ASSETS_RELEASE_TAG",
    "DIGITAL_TWIN_RELEASE_REPO",
    "PACK_MANIFEST_FILENAME",
    "PACK_RECEIPT_FILENAME",
    "TRUSTED_DIGITAL_TWIN_HOSTS",
    "DigitalTwinAssetError",
    "DigitalTwinAssetPack",
    "DigitalTwinIntegrityError",
    "DigitalTwinOfflineError",
    "clear_cached_pack",
    "download_and_cache_pack",
    "get_cached_pack_dir",
    "get_digital_twin_cache_dir",
    "get_digital_twin_pack_spec",
    "is_offline_mode",
    "pack_install_dir",
    "sha256_file",
    "verify_cached_pack",
]
