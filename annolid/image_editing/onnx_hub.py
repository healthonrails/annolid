"""Auto-download and SHA-256 verified caching for published DreamLite2 ONNX bundles.

Downloads pre-converted DreamLite2 ONNX Runtime bundles directly from Annolid's
GitHub Releases into ``~/.annolid/models/<bundle_name>`` (or ``ANNOLID_MODELS_DIR``)
on first use so users can run canvas frame editing and inpainting immediately
without PyTorch, Diffusers, Transformers, or a 2.5 GB Hugging Face download.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import hmac
import logging
import os
from pathlib import Path
import shutil
import tempfile
from typing import Dict, Optional, Tuple
import urllib.parse
import urllib.request

from annolid.image_editing.errors import EditCancelledError, ImageEditingError
from annolid.image_editing.types import DREAMLITE2_WEIGHTS_LICENSE, DreamLite2Variant
from annolid.utils.model_assets import pretrained_models_dir, sha256sum
from annolid.utils.safe_http import safe_urlopen

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, int, int], None]
CancelCheck = Callable[[], bool]

DREAMLITE2_ONNX_GITHUB_REPO = "healthonrails/annolid"
DREAMLITE2_ONNX_RELEASE_TAG = "dreamlite2-onnx-v1"
DREAMLITE2_ONNX_RELEASE_BASE_URL = (
    f"https://github.com/{DREAMLITE2_ONNX_GITHUB_REPO}/releases/download/"
    f"{DREAMLITE2_ONNX_RELEASE_TAG}"
)


@dataclass(frozen=True)
class DreamLite2OnnxAssetSpec:
    """Single file within a published DreamLite2 ONNX release bundle."""

    asset_name: str
    relative_path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class DreamLite2OnnxReleaseSpec:
    """Published GitHub Release specification for a DreamLite2 ONNX bundle."""

    variant: DreamLite2Variant
    precision: str
    bundle_dirname: str
    repo: str
    tag: str
    base_url: str
    license: str
    assets: Tuple[DreamLite2OnnxAssetSpec, ...]

    @property
    def total_size_bytes(self) -> int:
        return sum(int(item.size_bytes) for item in self.assets)

    @property
    def total_size_mb(self) -> float:
        return round(self.total_size_bytes / (1024.0 * 1024.0), 1)


# Download weights and tokenizer first, then write onnx_manifest.json last so an
# interrupted transfer is never mistaken for a complete ONNX bundle.
PUBLISHED_DREAMLITE2_ONNX_RELEASES: Dict[str, DreamLite2OnnxReleaseSpec] = {
    "mobile": DreamLite2OnnxReleaseSpec(
        variant="mobile",
        precision="int8",
        bundle_dirname="dreamlite2-mobile-onnx-int8",
        repo=DREAMLITE2_ONNX_GITHUB_REPO,
        tag=DREAMLITE2_ONNX_RELEASE_TAG,
        base_url=DREAMLITE2_ONNX_RELEASE_BASE_URL,
        license=DREAMLITE2_WEIGHTS_LICENSE,
        assets=(
            DreamLite2OnnxAssetSpec(
                asset_name="dreamlite2-mobile-onnx-int8--vae_encoder.onnx",
                relative_path="vae_encoder.onnx",
                size_bytes=5_380_058,
                sha256="7970dac299cf442b1b3822a031f69a8648c7f5caa5f6be68bf42290bf7a94ab9",
            ),
            DreamLite2OnnxAssetSpec(
                asset_name="dreamlite2-mobile-onnx-int8--vae_decoder.onnx",
                relative_path="vae_decoder.onnx",
                size_bytes=5_381_938,
                sha256="84d2bc963b8b00d29eeb4effda8affe462cef6f2f8739f2a8a28886356ba4831",
            ),
            DreamLite2OnnxAssetSpec(
                asset_name="dreamlite2-mobile-onnx-int8--transformer_down.onnx",
                relative_path="transformer_down.onnx",
                size_bytes=22_472_283,
                sha256="f7de3f37961473f011eea7894ec0e5c19574dfc19d4244b1f3689bc16b1063ed",
            ),
            DreamLite2OnnxAssetSpec(
                asset_name="dreamlite2-mobile-onnx-int8--transformer_core.onnx",
                relative_path="transformer_core.onnx",
                size_bytes=397_943_962,
                sha256="cb004b191fc16582b7e549ed7c2cc791baab1b2e80d5832d135c5ea02415651e",
            ),
            DreamLite2OnnxAssetSpec(
                asset_name="dreamlite2-mobile-onnx-int8--text_encoder.onnx",
                relative_path="text_encoder.onnx",
                size_bytes=1_016_798_678,
                sha256="64ff98e4c74431b92c7544b605aeba1b6f8e75b4dc1705a4d947024237d6fcd9",
            ),
            DreamLite2OnnxAssetSpec(
                asset_name="dreamlite2-mobile-onnx-int8--tokenizer.json",
                relative_path="tokenizer/tokenizer.json",
                size_bytes=12_807_982,
                sha256="5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
            ),
            DreamLite2OnnxAssetSpec(
                asset_name="dreamlite2-mobile-onnx-int8--tokenizer_config.json",
                relative_path="tokenizer/tokenizer_config.json",
                size_bytes=16_709,
                sha256="49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
            ),
            DreamLite2OnnxAssetSpec(
                asset_name="dreamlite2-mobile-onnx-int8--chat_template.jinja",
                relative_path="tokenizer/chat_template.jinja",
                size_bytes=7_755,
                sha256="273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
            ),
            DreamLite2OnnxAssetSpec(
                asset_name="dreamlite2-mobile-onnx-int8--onnx_manifest.json",
                relative_path="onnx_manifest.json",
                size_bytes=2_354,
                sha256="939e479264c370f167db2573f517e0354f0a035646ce0b37db1a8c4c64dc9a3e",
            ),
        ),
    ),
}


def get_published_dreamlite2_onnx_release(
    variant: Optional[str] = "mobile",
) -> Optional[DreamLite2OnnxReleaseSpec]:
    """Return the published GitHub Release ONNX bundle spec for ``variant`` if available."""
    key = str(variant or "mobile").strip().lower()
    return PUBLISHED_DREAMLITE2_ONNX_RELEASES.get(key)


def has_published_dreamlite2_onnx_release(variant: Optional[str] = "mobile") -> bool:
    """Return True when Annolid publishes a pre-converted ONNX bundle for ``variant``."""
    return get_published_dreamlite2_onnx_release(variant) is not None


def is_onnx_auto_download_enabled() -> bool:
    """Return False when the user disabled automatic GitHub ONNX downloads via env var."""
    raw = str(os.environ.get("ANNOLID_DREAMLITE2_ONNX_NO_AUTO_DOWNLOAD", "") or "")
    return raw.strip().lower() not in {"1", "true", "yes", "on"}


def _safe_bundle_target_path(bundle_dir: Path, relative_path: str) -> Path:
    raw = str(relative_path or "").strip()
    if not raw or raw.startswith(("/", "\\")) or "\x00" in raw:
        raise ValueError(f"Unsafe ONNX asset relative path: {relative_path!r}")
    rel = Path(raw)
    if any(part in {"", ".", ".."} for part in rel.parts):
        raise ValueError(f"Unsafe ONNX asset relative path: {relative_path!r}")
    root = bundle_dir.expanduser().resolve()
    dest = (root / rel).resolve()
    dest.relative_to(root)
    return dest


def _validate_download_url(url: str) -> str:
    candidate = str(url or "").strip()
    parsed = urllib.parse.urlparse(candidate)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Unsupported ONNX release download URL: {url!r}")
    return candidate


def _check_download_disk_space(target_dir: Path, required_bytes: int) -> None:
    if required_bytes <= 0:
        return
    probe = target_dir if target_dir.exists() else target_dir.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        usage = shutil.disk_usage(str(probe))
    except OSError:
        return
    margin = 256 * 1024 * 1024
    needed = required_bytes + margin
    if usage.free < needed:
        free_gb = usage.free / float(1024**3)
        needed_gb = needed / float(1024**3)
        raise ImageEditingError(
            f"Insufficient free disk space at {probe}: {free_gb:.2f} GiB available, "
            f"but caching the DreamLite2 ONNX bundle needs at least {needed_gb:.2f} GiB."
        )


def _download_verified_asset(
    *,
    url: str,
    dest: Path,
    expected_sha256: str,
    expected_size_bytes: int,
    file_index: int,
    total_files: int,
    prior_bytes: int,
    total_bytes: int,
    progress_callback: Optional[ProgressCallback],
    cancel_check: Optional[CancelCheck],
    timeout: float = 120.0,
) -> int:
    safe_url = _validate_download_url(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=dest.parent,
        prefix=f".{dest.name}.",
        suffix=".part",
        delete=False,
    ) as tmp_fh:
        part_path = Path(tmp_fh.name)
    max_bytes = max(int(expected_size_bytes) + 4 * 1024 * 1024, 64 * 1024 * 1024)

    req = urllib.request.Request(  # noqa: S310 - validated by safe_urlopen
        safe_url,
        headers={"User-Agent": "Annolid-DreamLite2-ONNX/1.0"},
    )
    digest = hashlib.sha256()
    file_bytes = 0
    last_reported = -1
    report_step = 4 * 1024 * 1024
    total_mb = max(total_bytes, 1) / (1024.0 * 1024.0)

    def _emit_file_progress(force: bool = False) -> None:
        nonlocal last_reported
        if progress_callback is None:
            return
        if not force and (file_bytes - last_reported) < report_step:
            return
        last_reported = file_bytes
        done = min(prior_bytes + file_bytes, total_bytes)
        done_mb = done / (1024.0 * 1024.0)
        pct_step = int(round((done / float(max(total_bytes, 1))) * 100))
        progress_callback(
            f"Downloading DreamLite2 ONNX ({file_index}/{total_files}): "
            f"{dest.name} ({done_mb:.0f} / {total_mb:.0f} MB)…",
            pct_step,
            100,
        )

    try:
        if cancel_check is not None and cancel_check():
            raise EditCancelledError("DreamLite2 ONNX download cancelled.")
        _emit_file_progress(force=True)
        with safe_urlopen(
            req,
            timeout=timeout,
            allow_private=False,
            allow_loopback=False,
        ) as resp:
            headers = getattr(resp, "headers", None)
            raw_len = headers.get("Content-Length") if headers else None
            if raw_len and str(raw_len).strip().isdigit():
                declared = int(str(raw_len).strip())
                if declared > max_bytes:
                    raise ImageEditingError(
                        f"Download for {dest.name} exceeds safety limit "
                        f"({declared} > {max_bytes} bytes)."
                    )
            with part_path.open("wb") as out_fh:
                while True:
                    if cancel_check is not None and cancel_check():
                        raise EditCancelledError("DreamLite2 ONNX download cancelled.")
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    file_bytes += len(chunk)
                    if file_bytes > max_bytes:
                        raise ImageEditingError(
                            f"Download for {dest.name} exceeded safety limit ({max_bytes} bytes)."
                        )
                    digest.update(chunk)
                    out_fh.write(chunk)
                    _emit_file_progress(force=False)
                out_fh.flush()
                try:
                    os.fsync(out_fh.fileno())
                except OSError:
                    pass

        got_sha = digest.hexdigest().lower()
        want_sha = expected_sha256.strip().lower()
        if not hmac.compare_digest(got_sha, want_sha):
            raise ImageEditingError(
                f"Checksum mismatch for downloaded DreamLite2 ONNX asset {dest.name}: "
                f"expected {want_sha[:12]}…, got {got_sha[:12]}…."
            )
        os.replace(part_path, dest)
        _emit_file_progress(force=True)
        return file_bytes
    except Exception:
        try:
            part_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def ensure_dreamlite2_onnx_bundle(
    *,
    variant: Optional[str] = "mobile",
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    base_url: Optional[str] = None,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_check: Optional[CancelCheck] = None,
) -> Path:
    """Ensure a published DreamLite2 ONNX bundle is cached locally, downloading if needed.

    Resumes cleanly if a prior download was interrupted (already-present files
    with matching SHA-256 checksums are skipped) and validates every downloaded
    file before placing it into ``~/.annolid/models/<bundle_dirname>``.
    """
    from annolid.image_editing.dreamlite2.onnx_export import (
        find_local_dreamlite2_onnx_dir,
        is_complete_dreamlite2_onnx_dir,
    )

    release = get_published_dreamlite2_onnx_release(variant)
    if release is None:
        raise ImageEditingError(
            f"No pre-converted DreamLite2 ONNX release is published for variant {variant!r}."
        )

    if cache_dir is None:
        existing = find_local_dreamlite2_onnx_dir(variant=release.variant)
        if existing is not None:
            return existing
        target_dir = (pretrained_models_dir() / release.bundle_dirname).expanduser()
    else:
        target_dir = Path(cache_dir).expanduser()
        if is_complete_dreamlite2_onnx_dir(target_dir, variant=release.variant):
            return target_dir.resolve()

    if local_files_only or not is_onnx_auto_download_enabled():
        raise ImageEditingError(
            f"DreamLite2 ONNX bundle for variant {release.variant!r} is not cached locally "
            f"at {target_dir} and automatic download is disabled (offline mode)."
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_base = (
        str(base_url).strip()
        if base_url
        else (
            str(os.environ.get("ANNOLID_DREAMLITE2_ONNX_BASE_URL", "") or "").strip()
            or release.base_url
        )
    ).rstrip("/")

    # Determine which files are missing or have mismatched checksums (resumable!).
    missing_assets: list[tuple[DreamLite2OnnxAssetSpec, Path]] = []
    already_cached_bytes = 0
    for asset in release.assets:
        dest = _safe_bundle_target_path(target_dir, asset.relative_path)
        if dest.is_file():
            try:
                if dest.stat().st_size == asset.size_bytes and hmac.compare_digest(
                    sha256sum(dest).lower(), asset.sha256.lower()
                ):
                    already_cached_bytes += int(asset.size_bytes)
                    continue
            except OSError:
                pass
        missing_assets.append((asset, dest))

    if not missing_assets:
        return target_dir.resolve()

    missing_bytes = sum(int(a.size_bytes) for a, _ in missing_assets)
    _check_download_disk_space(target_dir, missing_bytes)

    logger.info(
        "Downloading DreamLite2 ONNX bundle (%s, %d/%d file(s), %.1f MB remaining) to %s",
        release.bundle_dirname,
        len(missing_assets),
        len(release.assets),
        missing_bytes / (1024.0 * 1024.0),
        target_dir,
    )

    total_bytes = release.total_size_bytes
    done_bytes = already_cached_bytes
    total_missing = len(missing_assets)

    for idx, (asset, dest) in enumerate(missing_assets, start=1):
        url = f"{resolved_base}/{asset.asset_name}"
        written = _download_verified_asset(
            url=url,
            dest=dest,
            expected_sha256=asset.sha256,
            expected_size_bytes=asset.size_bytes,
            file_index=idx,
            total_files=total_missing,
            prior_bytes=done_bytes,
            total_bytes=total_bytes,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )
        done_bytes += written

    if progress_callback is not None:
        progress_callback(
            f"Cached DreamLite2 ONNX bundle ({release.total_size_mb:.0f} MB).",
            100,
            100,
        )
    return target_dir.resolve()


__all__ = [
    "DREAMLITE2_ONNX_GITHUB_REPO",
    "DREAMLITE2_ONNX_RELEASE_BASE_URL",
    "DREAMLITE2_ONNX_RELEASE_TAG",
    "DreamLite2OnnxAssetSpec",
    "DreamLite2OnnxReleaseSpec",
    "PUBLISHED_DREAMLITE2_ONNX_RELEASES",
    "ensure_dreamlite2_onnx_bundle",
    "get_published_dreamlite2_onnx_release",
    "has_published_dreamlite2_onnx_release",
    "is_onnx_auto_download_enabled",
]
