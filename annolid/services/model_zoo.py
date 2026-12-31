"""Shared service layer for Annolid's Pretrained Model Zoo and local models folder.

Provides catalog loading, local checkpoint discovery under ``~/.annolid/models``
(or ``ANNOLID_MODELS_DIR``), safe checksum-verified downloads, local model
installation, and shareable Model Zoo bundle export.

This module intentionally avoids importing optional ML stacks (PyTorch,
Ultralytics, ONNX Runtime, gdown, etc.) at import time so lean ``annolid[gui]``
installations and frozen bundles remain fast and dependency-isolated.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hmac
import json
import logging
import os
from pathlib import Path
import re
import shutil
import threading
from typing import Any, Callable, Mapping, Sequence
import urllib.parse
import urllib.request

import yaml

from annolid.domain.model_zoo import (
    MODEL_WEIGHT_EXTENSIONS,
    MODEL_ZOO_SCHEMA_VERSION,
    ModelZooArtifact,
    ModelZooEntry,
    ModelZooStatus,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text
from annolid.utils.model_assets import (
    _cached_download,
    _is_google_drive_url,
    _validate_http_download_url,
    annolid_workspace_dir,
    md5sum,
    model_downloads_dir,
    pretrained_models_dir,
    sha256sum,
)

DEFAULT_SHARED_DRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1t1eXxoSN2irKRBJ8I7i3LHkjdGev7whF?usp=sharing"

logger = logging.getLogger(__name__)
DEFAULT_EXAMPLE_COCO_DATASET_URL = (
    "https://drive.google.com/file/d/1fUXCLnoJ5SwXg54mj0NBKGzidsV8ALVR/view?usp=sharing"
)

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _PACKAGE_ROOT.parent
_BUILTIN_CATALOG_PATH = _PACKAGE_ROOT / "configs" / "model_zoo.json"
_MODEL_CARD_FILENAMES = ("model_card.json", "model_card.yaml", "model_card.yml")
_PREVIEW_FILENAMES = ("preview.png", "preview.jpg", "preview.jpeg", "preview.gif")
_ENTRY_ID_RE = re.compile(r"[^a-z0-9._-]+")
_IGNORED_WEIGHT_PREFIXES = (".",)
_IGNORED_WEIGHT_SUFFIXES = (".part", ".tmp", ".download")

ProgressCallback = Callable[[int, int | None, str], None]


@dataclass(frozen=True)
class ModelDownloadResult:
    """Result of downloading a Model Zoo entry into the local models folder."""

    entry_id: str
    target_dir: Path
    files: tuple[Path, ...]
    verified: bool | None
    reused_existing: bool
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "target_dir": str(self.target_dir),
            "files": [str(p) for p in self.files],
            "primary_weight_path": str(self.files[0]) if self.files else None,
            "verified": self.verified,
            "reused_existing": bool(self.reused_existing),
            "warnings": list(self.warnings),
        }


def get_pretrained_models_dir(
    models_dir: str | Path | None = None,
    *,
    create: bool = False,
) -> Path:
    """Resolve the shared local pretrained models folder."""
    root = pretrained_models_dir(models_dir).expanduser()
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


def sanitize_entry_id(raw: str) -> str:
    """Normalize and validate a Model Zoo slug safe for use as a folder name."""
    raw_text = str(raw or "").strip()
    if (
        not raw_text
        or ".." in raw_text
        or "/" in raw_text
        or "\\" in raw_text
        or "\x00" in raw_text
    ):
        raise ValueError(f"Invalid Model Zoo entry id: {raw!r}")
    cleaned = _ENTRY_ID_RE.sub("_", raw_text.lower()).strip("._-")
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError(f"Invalid Model Zoo entry id: {raw!r}")
    return cleaned[:96]


def _validate_safe_filename(file_name: str) -> str:
    raw = str(file_name or "").strip()
    if not raw or raw in {".", ".."} or "/" in raw or "\\" in raw or "\x00" in raw:
        raise ValueError(f"Unsafe model filename: {file_name!r}")
    return raw


def _validate_safe_relpath(rel_path: str) -> Path:
    raw = str(rel_path or "").strip()
    if not raw or raw.startswith(("/", "\\")) or "\x00" in raw or "\\" in raw:
        raise ValueError(f"Unsafe model relative path: {rel_path!r}")
    path = Path(raw)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Unsafe model relative path: {rel_path!r}")
    return path


def _ensure_within_dir(target: Path, root: Path) -> Path:
    resolved_root = root.expanduser().resolve()
    resolved_target = target.expanduser().resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"Path {resolved_target} escapes models directory {resolved_root}"
        ) from exc
    return resolved_target


def _ultralytics_cache_dir_no_import() -> Path:
    env_override = os.getenv("XDG_CACHE_HOME", "").strip()
    cache_root = (
        Path(env_override).expanduser() if env_override else Path.home() / ".cache"
    )
    return cache_root / "annolid" / "ultralytics" / "weights"


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _is_declared_artifact_path(path: Path) -> bool:
    """Return True when ``path`` is an existing file (or ``.mlpackage`` dir) for a declared artifact."""
    name = path.name
    if not name or name.startswith(_IGNORED_WEIGHT_PREFIXES):
        return False
    lower = name.lower()
    if lower.endswith(_IGNORED_WEIGHT_SUFFIXES):
        return False
    if path.suffix.lower() == ".mlpackage":
        return _safe_is_dir(path)
    return _safe_is_file(path)


def _is_weight_path(path: Path) -> bool:
    name = path.name
    if not name or name.startswith(_IGNORED_WEIGHT_PREFIXES):
        return False
    lower = name.lower()
    if lower.endswith(_IGNORED_WEIGHT_SUFFIXES):
        return False
    suffix = path.suffix.lower()
    if suffix == ".mlpackage":
        return _safe_is_dir(path)
    return suffix in MODEL_WEIGHT_EXTENSIONS and _safe_is_file(path)


def _infer_backend_and_task(path: Path) -> tuple[str, str]:
    lower = path.name.lower()
    full_lower = str(path).lower()
    if "cutie" in lower:
        task = (
            "body_part_segmentation"
            if "bodypart" in lower
            else "video_object_segmentation"
        )
        return "cutie", task
    if "tapnext" in lower:
        return "tapnext", "point_tracking"
    if "videomt" in lower:
        return "videomt", "video_object_segmentation"
    if "groundingdino" in lower:
        return "grounding_dino", "object_detection"
    if (
        "countgd" in lower
        or "countgd" in full_lower
        or "checkpoint_best_regular" in lower
    ):
        return "countgd", "object_detection"
    if "efficientvit" in lower or "sam" in lower:
        return "efficientvit_sam", "instance_segmentation"
    if "fastpose" in lower or "fast_pose" in lower:
        return "fastpose", "pose_estimation"
    if "kpseg" in lower or "dino_kpseg" in full_lower:
        return "dino_kpseg", "pose_estimation"
    if "depth" in lower:
        return "video_depth_anything", "depth_estimation"
    if "mediar" in lower or "from_phase" in lower:
        return "mediar", "cell_segmentation"
    if "model_final" in lower or "detectron" in full_lower or "maskrcnn" in full_lower:
        return "detectron2", "instance_segmentation"
    if (
        "yolo" in lower
        or "yolo" in full_lower
        or path.suffix.lower() in {".pt", ".engine", ".mlpackage"}
    ):
        if "pose" in lower or "/pose/" in full_lower:
            return "yolo", "pose_estimation"
        if "seg" in lower or "/segment/" in full_lower:
            return "yolo", "instance_segmentation"
        if "obb" in lower:
            return "yolo", "object_detection"
        if "cls" in lower:
            return "yolo", "classification"
        if "yolo" in lower or "yolo" in full_lower:
            return "yolo", "instance_segmentation"
    if path.suffix.lower() == ".onnx":
        return "onnx", "instance_segmentation"
    return "custom", "instance_segmentation"


def _load_catalog_raw(catalog_path: Path | None = None) -> dict[str, Any]:
    path = catalog_path or _BUILTIN_CATALOG_PATH
    if not path.is_file():
        return {"schema_version": MODEL_ZOO_SCHEMA_VERSION, "models": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {"models": []}


def load_builtin_catalog(catalog_path: Path | None = None) -> list[ModelZooEntry]:
    """Load the curated built-in Model Zoo catalog shipped with Annolid."""
    raw = _load_catalog_raw(catalog_path)
    entries: list[ModelZooEntry] = []
    seen: set[str] = set()
    for item in raw.get("models") or []:
        if not isinstance(item, Mapping):
            continue
        entry = ModelZooEntry.from_dict(item, origin="builtin")
        if not entry.id or entry.id in seen:
            continue
        seen.add(entry.id)
        entries.append(entry)
    return entries


def get_catalog_links(catalog_path: Path | None = None) -> dict[str, str]:
    """Return top-level community links (shared Drive folder, example COCO dataset)."""
    raw = _load_catalog_raw(catalog_path)
    return {
        "shared_drive_folder": str(
            raw.get("shared_drive_folder") or DEFAULT_SHARED_DRIVE_FOLDER_URL
        ),
        "example_coco_dataset": str(
            raw.get("example_coco_dataset") or DEFAULT_EXAMPLE_COCO_DATASET_URL
        ),
    }


def _read_model_card(card_path: Path) -> dict[str, Any] | None:
    try:
        text = card_path.read_text(encoding="utf-8")
        if card_path.suffix.lower() == ".json":
            parsed = json.loads(text)
        else:
            parsed = yaml.safe_load(text)
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def _find_preview_in_dir(entry_dir: Path) -> str:
    for fname in _PREVIEW_FILENAMES:
        cand = entry_dir / fname
        if cand.is_file():
            return str(cand)
    return ""


def _resolve_artifact_candidates(
    entry: ModelZooEntry,
    artifact: ModelZooArtifact,
    *,
    models_root: Path,
) -> list[Path]:
    file_name = artifact.file_name
    local_rel: Path | None = None
    if artifact.local_path:
        try:
            local_rel = _validate_safe_relpath(artifact.local_path)
        except ValueError:
            local_rel = None
    candidates: list[Path] = []
    if entry.local_dir:
        if local_rel is not None:
            candidates.append(Path(entry.local_dir) / local_rel)
        candidates.append(Path(entry.local_dir) / file_name)
    if local_rel is not None:
        candidates.append(models_root / entry.id / local_rel)
    candidates.append(models_root / entry.id / file_name)
    candidates.append(models_root / file_name)
    candidates.append(model_downloads_dir() / file_name)

    if artifact.source_type == "ultralytics":
        candidates.append(_ultralytics_cache_dir_no_import() / file_name)

    ws_dir = annolid_workspace_dir()
    for rel in artifact.relative_search_paths:
        rel_path = Path(rel)
        if rel_path.is_absolute():
            candidates.append(rel_path)
        else:
            candidates.append(models_root / rel_path)
            candidates.append(ws_dir / rel_path)
            candidates.append(_REPO_ROOT / rel_path)
            if rel_path.parts and rel_path.parts[0] == "annolid":
                candidates.append(_PACKAGE_ROOT.joinpath(*rel_path.parts[1:]))

    deduped: list[Path] = []
    seen: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key not in seen:
            seen.add(key)
            deduped.append(cand)
    return deduped


def _path_size_bytes(path: Path) -> int:
    try:
        if path.is_file():
            return int(path.stat().st_size)
        if path.is_dir():
            return sum(
                int(child.stat().st_size)
                for child in path.rglob("*")
                if child.is_file()
            )
    except OSError:
        return 0
    return 0


def _resolve_entry_status(
    entry: ModelZooEntry,
    *,
    models_root: Path,
    verify_checksums: bool = False,
) -> ModelZooStatus:
    found_paths: list[Path] = []
    missing_files: list[str] = []
    warnings: list[str] = []
    verified_states: list[bool] = []

    if entry.artifacts:
        for artifact in entry.artifacts:
            matched: Path | None = None
            for cand in _resolve_artifact_candidates(
                entry, artifact, models_root=models_root
            ):
                if _is_declared_artifact_path(cand):
                    matched = cand.resolve()
                    break
            if matched is None:
                missing_files.append(artifact.file_name)
                continue
            found_paths.append(matched)
            if verify_checksums and matched.is_file():
                if artifact.sha256:
                    ok = hmac.compare_digest(sha256sum(matched), artifact.sha256)
                    verified_states.append(ok)
                    if not ok:
                        warnings.append(
                            f"SHA-256 mismatch for {matched.name}; re-download recommended."
                        )
                elif artifact.md5:
                    ok = hmac.compare_digest(md5sum(matched), artifact.md5)
                    verified_states.append(ok)
                    if not ok:
                        warnings.append(
                            f"MD5 mismatch for {matched.name}; re-download recommended."
                        )
    elif entry.local_dir:
        local_dir = Path(entry.local_dir)
        if local_dir.is_dir():
            for child in sorted(local_dir.iterdir()):
                if _is_weight_path(child):
                    found_paths.append(child.resolve())

    installed = bool(found_paths) and not missing_files
    total_bytes = sum(_path_size_bytes(path) for path in found_paths)
    verified: bool | None = None
    if verified_states:
        verified = all(verified_states)

    if installed:
        primary = found_paths[0]
        try:
            rel_to_models = primary.relative_to(models_root.resolve())
            location_hint = f"models/{rel_to_models.as_posix()}"
        except Exception:
            location_hint = str(primary)
    elif found_paths:
        location_hint = (
            f"Partially installed ({len(found_paths)}/{len(entry.artifacts)} files)"
        )
    else:
        location_hint = f"Not installed (target: {models_root / entry.id})"

    return ModelZooStatus(
        entry=entry,
        installed=installed,
        local_paths=tuple(found_paths),
        missing_files=tuple(missing_files),
        total_size_bytes=total_bytes,
        verified=verified,
        location_hint=location_hint,
        warnings=tuple(warnings),
    )


def discover_local_models(
    models_dir: str | Path | None = None,
    *,
    builtin_ids: set[str] | None = None,
    claimed_paths: set[str] | None = None,
) -> list[ModelZooEntry]:
    """Scan the shared local pretrained models folder for cards and drop-in weights."""
    root = get_pretrained_models_dir(models_dir, create=False)
    if not root.is_dir():
        return []

    builtin_ids = builtin_ids or set()
    claimed = set(claimed_paths or ())
    discovered: list[ModelZooEntry] = []
    seen_ids: set[str] = set(builtin_ids)

    try:
        children = sorted(root.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return []

    # 1. Structured subfolders (<models_dir>/<entry_id>/model_card.{json,yaml} or weights)
    for child in children:
        if child.name.startswith("."):
            continue
        if _safe_is_dir(child) and child.suffix.lower() != ".mlpackage":
            card_data: dict[str, Any] | None = None
            for card_name in _MODEL_CARD_FILENAMES:
                cand = child / card_name
                if _safe_is_file(cand):
                    card_data = _read_model_card(cand)
                    if card_data is not None:
                        break

            try:
                sub_items = sorted(child.iterdir())
            except OSError:
                continue
            weight_files = [item for item in sub_items if _is_weight_path(item)]
            if card_data is not None:
                raw_id = str(card_data.get("id") or child.name).strip()
                try:
                    entry_id = sanitize_entry_id(raw_id)
                except ValueError:
                    continue
                if entry_id in seen_ids:
                    for wf in weight_files:
                        claimed.add(str(wf.resolve()))
                    continue

                card_copy = dict(card_data)
                card_copy["id"] = entry_id
                if not card_copy.get("name"):
                    card_copy["name"] = (
                        child.name.replace("_", " ").replace("-", " ").title()
                    )
                if not card_copy.get("artifacts") and weight_files:
                    card_copy["artifacts"] = [
                        {
                            "file_name": wf.name,
                            "source_type": "local",
                            "size_mb": round(
                                _path_size_bytes(wf) / (1024.0 * 1024.0), 2
                            ),
                        }
                        for wf in weight_files
                    ]
                if not card_copy.get("preview_image"):
                    local_preview = _find_preview_in_dir(child)
                    if local_preview:
                        card_copy["preview_image"] = local_preview

                entry = ModelZooEntry.from_dict(
                    card_copy, origin="local_card", local_dir=child.resolve()
                )
                seen_ids.add(entry.id)
                for wf in weight_files:
                    claimed.add(str(wf.resolve()))
                discovered.append(entry)
                continue

            # Subfolder without a model_card -> treat discovered weights as drop-ins
            for wf in weight_files:
                resolved = str(wf.resolve())
                if resolved in claimed:
                    continue
                backend, task = _infer_backend_and_task(wf)
                try:
                    entry_id = sanitize_entry_id(f"local_{child.name}_{wf.stem}")
                except ValueError:
                    continue
                if entry_id in seen_ids:
                    continue
                seen_ids.add(entry_id)
                claimed.add(resolved)
                discovered.append(
                    ModelZooEntry(
                        id=entry_id,
                        name=f"{child.name} / {wf.name}",
                        paradigm="Local Pretrained Models Folder",
                        species=("custom",),
                        camera_view="any",
                        task=task,
                        backend=backend,
                        training_mode="pretrained_ready",
                        summary=f"Local checkpoint discovered in {child.name}/ inside the shared pretrained models folder.",
                        artifacts=(
                            ModelZooArtifact(
                                file_name=wf.name,
                                source_type="local",
                                size_mb=round(
                                    _path_size_bytes(wf) / (1024.0 * 1024.0), 2
                                ),
                            ),
                        ),
                        preview_image=_find_preview_in_dir(child),
                        tags=("local", backend, task),
                        origin="local_dropin",
                        local_dir=str(child.resolve()),
                    )
                )

    # 2. Flat drop-in weight files directly under <models_dir>/
    for child in children:
        if not _is_weight_path(child):
            continue
        resolved = str(child.resolve())
        if resolved in claimed:
            continue
        backend, task = _infer_backend_and_task(child)
        try:
            entry_id = sanitize_entry_id(f"local_{child.stem}")
        except ValueError:
            continue
        suffix_idx = 2
        unique_id = entry_id
        while unique_id in seen_ids:
            unique_id = f"{entry_id}_{suffix_idx}"
            suffix_idx += 1
        seen_ids.add(unique_id)
        claimed.add(resolved)
        discovered.append(
            ModelZooEntry(
                id=unique_id,
                name=f"Local: {child.stem}",
                paradigm="Local Pretrained Models Folder",
                species=("custom",),
                camera_view="any",
                task=task,
                backend=backend,
                training_mode="pretrained_ready",
                summary=f"Drop-in checkpoint placed directly in {root}.",
                artifacts=(
                    ModelZooArtifact(
                        file_name=child.name,
                        source_type="local",
                        size_mb=round(_path_size_bytes(child) / (1024.0 * 1024.0), 2),
                    ),
                ),
                tags=("local", "dropin", backend, task),
                origin="local_dropin",
                local_dir=str(root.resolve()),
            )
        )

    return discovered


def list_zoo_models(
    models_dir: str | Path | None = None,
    *,
    query: str | None = None,
    paradigm: str | None = None,
    species: str | None = None,
    task: str | None = None,
    backend: str | None = None,
    installed_only: bool = False,
    verify_checksums: bool = False,
    catalog_path: Path | None = None,
) -> list[ModelZooStatus]:
    """List built-in and local Model Zoo entries with resolved installation status."""
    models_root = get_pretrained_models_dir(models_dir, create=False)
    builtins = load_builtin_catalog(catalog_path=catalog_path)

    statuses: list[ModelZooStatus] = []
    claimed_paths: set[str] = set()
    builtin_ids: set[str] = set()

    for entry in builtins:
        builtin_ids.add(entry.id)
        status = _resolve_entry_status(
            entry, models_root=models_root, verify_checksums=verify_checksums
        )
        for p in status.local_paths:
            claimed_paths.add(str(p.resolve()))
        statuses.append(status)

    local_entries = discover_local_models(
        models_root,
        builtin_ids=builtin_ids,
        claimed_paths=claimed_paths,
    )
    for entry in local_entries:
        statuses.append(
            _resolve_entry_status(
                entry, models_root=models_root, verify_checksums=verify_checksums
            )
        )

    q = str(query or "").strip().lower()
    p_filter = str(paradigm or "").strip().lower()
    s_filter = str(species or "").strip().lower()
    t_filter = str(task or "").strip().lower()
    b_filter = str(backend or "").strip().lower()

    filtered: list[ModelZooStatus] = []
    for st in statuses:
        e = st.entry
        if installed_only and not st.installed:
            continue
        if q and q not in e.searchable_text:
            continue
        if p_filter and p_filter not in e.paradigm.lower():
            continue
        if s_filter and not any(s_filter in sp.lower() for sp in e.species):
            continue
        if t_filter and t_filter != e.task.lower() and t_filter not in e.task.lower():
            continue
        if (
            b_filter
            and b_filter != e.backend.lower()
            and b_filter not in e.backend.lower()
        ):
            continue
        filtered.append(st)

    return filtered


def get_zoo_model(
    entry_id: str,
    *,
    models_dir: str | Path | None = None,
    verify_checksums: bool = False,
    catalog_path: Path | None = None,
) -> ModelZooStatus:
    """Look up a single Model Zoo entry by id (case-insensitive)."""
    needle = str(entry_id or "").strip().lower()
    if not needle:
        raise KeyError("Model Zoo entry id must be non-empty.")
    for st in list_zoo_models(
        models_dir=models_dir,
        verify_checksums=verify_checksums,
        catalog_path=catalog_path,
    ):
        if st.entry.id.lower() == needle:
            return st
    raise KeyError(f"Unknown Model Zoo entry: {entry_id!r}")


def resolve_preview_image_path(entry: ModelZooEntry) -> Path | None:
    """Resolve an entry's preview image path on disk if available."""
    raw = str(entry.preview_image or "").strip()
    if not raw:
        return None
    cand = Path(raw).expanduser()
    if _safe_is_file(cand):
        return cand
    if entry.local_dir:
        local_cand = Path(entry.local_dir) / raw
        if _safe_is_file(local_cand):
            return local_cand
    repo_cand = _REPO_ROOT / raw
    if _safe_is_file(repo_cand):
        return repo_cand
    pkg_cand = _PACKAGE_ROOT / raw
    if _safe_is_file(pkg_cand):
        return pkg_cand
    return None


_MAX_MODEL_DOWNLOAD_BYTES = 16 * 1024 * 1024 * 1024  # 16 GiB safety cap


class _DownloadCancelledError(RuntimeError):
    """Raised when a model download is cancelled via ``stop_event``."""


def _stream_http_download(
    url: str,
    target: Path,
    *,
    stop_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
    max_bytes: int = _MAX_MODEL_DOWNLOAD_BYTES,
) -> Path:
    from annolid.utils.safe_http import safe_urlopen

    safe_url = _validate_http_download_url(url)
    target.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(  # noqa: S310 - validated by safe_urlopen
        safe_url,
        headers={"User-Agent": "Annolid-ModelZoo/1.0"},
    )
    downloaded = 0
    try:
        with safe_urlopen(
            req,
            timeout=120,
            allow_private=False,
            allow_loopback=False,
        ) as resp:
            raw_len = resp.headers.get("Content-Length")
            total = int(raw_len) if raw_len and raw_len.isdigit() else None
            if total is not None and total > max_bytes:
                raise ValueError(
                    f"Download for {target.name} exceeds size limit ({total} > {max_bytes} bytes)."
                )
            if progress_callback is not None:
                progress_callback(0, total, f"Downloading {target.name}…")
            with target.open("wb") as fh:
                while True:
                    if stop_event is not None and stop_event.is_set():
                        raise _DownloadCancelledError(
                            f"Download cancelled for {target.name}."
                        )
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    if downloaded > max_bytes:
                        raise ValueError(
                            f"Download for {target.name} exceeded size limit ({max_bytes} bytes)."
                        )
                    fh.write(chunk)
                    if progress_callback is not None:
                        progress_callback(
                            downloaded, total, f"Downloading {target.name}…"
                        )
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return target


def _verify_artifact_file(
    target: Path,
    artifact: ModelZooArtifact,
    *,
    verify_checksum: bool,
    unlink_on_mismatch: bool = True,
) -> bool | None:
    if not verify_checksum:
        return None
    if artifact.sha256:
        actual = sha256sum(target)
        if not hmac.compare_digest(actual, artifact.sha256):
            if unlink_on_mismatch:
                target.unlink(missing_ok=True)
            raise RuntimeError(
                f"Checksum mismatch for {target.name}: "
                f"expected sha256={artifact.sha256}, got sha256={actual}"
            )
        return True
    if artifact.md5:
        actual = md5sum(target)
        if not hmac.compare_digest(actual, artifact.md5):
            if unlink_on_mismatch:
                target.unlink(missing_ok=True)
            raise RuntimeError(
                f"Checksum mismatch for {target.name}: "
                f"expected md5={artifact.md5}, got md5={actual}"
            )
        return True
    return None


def _is_direct_download_url(url: str) -> bool:
    text = str(url or "").strip()
    if not text:
        return False
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return False
    if "drive.google.com/drive/folders/" in text.lower():
        return False
    if parsed.hostname.lower() == "docs.ultralytics.com":
        return False
    return True


def _download_single_artifact(
    artifact: ModelZooArtifact,
    target_dir: Path,
    *,
    force: bool = False,
    verify_checksum: bool = True,
    stop_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[Path, bool | None, bool]:
    file_name = _validate_safe_filename(artifact.file_name)
    if artifact.local_path:
        rel_target = _validate_safe_relpath(artifact.local_path)
        target = _ensure_within_dir(target_dir / rel_target, target_dir)
    else:
        target = _ensure_within_dir(target_dir / file_name, target_dir)
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.is_file() and not force:
        try:
            verified = _verify_artifact_file(
                target, artifact, verify_checksum=verify_checksum
            )
            return target, verified, True
        except RuntimeError:
            # Corrupted cached file; fall through to re-download
            pass

    if stop_event is not None and stop_event.is_set():
        raise RuntimeError(f"Download cancelled for {file_name}.")

    # Ultralytics runtime helper when no direct archive URL is supplied
    if artifact.source_type == "ultralytics" and not _is_direct_download_url(
        artifact.url
    ):
        from annolid.infrastructure.model_downloads import (
            ensure_ultralytics_asset_cached,
        )

        if progress_callback is not None:
            progress_callback(0, None, f"Fetching Ultralytics asset {file_name}…")
        cached = Path(ensure_ultralytics_asset_cached(file_name))
        if not cached.is_file():
            raise RuntimeError(f"Ultralytics asset download failed for {file_name}")
        if cached.resolve() != target.resolve():
            part = target.with_name(f"{target.name}.part")
            try:
                shutil.copy2(cached, part)
                os.replace(part, target)
            except Exception:
                part.unlink(missing_ok=True)
                raise
        verified = _verify_artifact_file(
            target, artifact, verify_checksum=verify_checksum
        )
        return target, verified, False

    urls_to_try = [
        u for u in (artifact.url, artifact.mirror_url) if _is_direct_download_url(u)
    ]
    if not urls_to_try:
        raise ValueError(
            f"No direct download URL configured for artifact {file_name!r}."
        )

    last_error: Exception | None = None
    part_path = target.with_name(f"{target.name}.part")
    for url in urls_to_try:
        if stop_event is not None and stop_event.is_set():
            raise _DownloadCancelledError(f"Download cancelled for {file_name}.")
        part_path.unlink(missing_ok=True)
        try:
            if _is_google_drive_url(url) or artifact.source_type == "google_drive":
                if progress_callback is not None:
                    progress_callback(
                        0, None, f"Downloading {file_name} via Google Drive…"
                    )
                _cached_download(url, part_path, quiet=True, fuzzy=True)
            else:
                _stream_http_download(
                    url,
                    part_path,
                    stop_event=stop_event,
                    progress_callback=progress_callback,
                )
            if not part_path.is_file():
                raise RuntimeError(f"Download did not produce file: {target}")
            verified = _verify_artifact_file(
                part_path,
                artifact,
                verify_checksum=verify_checksum,
                unlink_on_mismatch=True,
            )
            os.replace(part_path, target)
            return target, verified, False
        except _DownloadCancelledError:
            part_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            last_error = exc
            part_path.unlink(missing_ok=True)
            continue

    assert last_error is not None
    raise RuntimeError(f"Failed to download {file_name}: {last_error}") from last_error


def download_zoo_model(
    entry_id: str,
    *,
    models_dir: str | Path | None = None,
    force: bool = False,
    verify_checksum: bool = True,
    stop_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
    catalog_path: Path | None = None,
) -> ModelDownloadResult:
    """Download a Model Zoo entry into ``~/.annolid/models/<entry_id>/``."""
    status = get_zoo_model(entry_id, models_dir=models_dir, catalog_path=catalog_path)
    entry = status.entry
    if not entry.artifacts:
        raise ValueError(f"Model Zoo entry {entry.id!r} has no downloadable artifacts.")

    models_root = get_pretrained_models_dir(models_dir, create=True)
    target_dir = _ensure_within_dir(
        models_root / sanitize_entry_id(entry.id), models_root
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    downloaded_files: list[Path] = []
    verified_flags: list[bool] = []
    reused_all = True
    warnings: list[str] = []
    recorded_artifacts: list[dict[str, Any]] = []

    for artifact in entry.artifacts:
        path, verified, reused = _download_single_artifact(
            artifact,
            target_dir,
            force=force,
            verify_checksum=verify_checksum,
            stop_event=stop_event,
            progress_callback=progress_callback,
        )
        downloaded_files.append(path)
        reused_all = reused_all and reused
        if verified is not None:
            verified_flags.append(verified)
        else:
            warnings.append(
                f"{path.name}: no pinned checksum in catalog; recorded local SHA-256 in model_card.json."
            )
        art_dict = artifact.to_dict()
        if path.is_file():
            art_dict["sha256"] = sha256sum(path)
            art_dict["size_mb"] = round(_path_size_bytes(path) / (1024.0 * 1024.0), 2)
        recorded_artifacts.append(art_dict)

    card_payload = entry.to_dict()
    card_payload["artifacts"] = recorded_artifacts
    card_payload["downloaded_at"] = datetime.now(timezone.utc).isoformat()
    card_payload.pop("local_dir", None)
    atomic_write_json(target_dir / "model_card.json", card_payload, indent=2)

    overall_verified: bool | None = None
    if verified_flags and len(verified_flags) == len(entry.artifacts):
        overall_verified = all(verified_flags)

    return ModelDownloadResult(
        entry_id=entry.id,
        target_dir=target_dir,
        files=tuple(downloaded_files),
        verified=overall_verified,
        reused_existing=reused_all,
        warnings=tuple(warnings),
    )


def _locate_weight_in_source(source: Path) -> tuple[Path, Path | None]:
    """Return ``(weight_path, run_dir_or_none)`` for a file or training run folder."""
    resolved = source.expanduser().resolve()
    if _is_weight_path(resolved):
        run_dir = (
            resolved.parent.parent
            if resolved.parent.name == "weights"
            else resolved.parent
        )
        return resolved, run_dir if run_dir.is_dir() else None

    if resolved.is_dir():
        for rel in (
            "weights/best.pt",
            "weights/last.pt",
            "best.pt",
            "model_final.pth",
            "best.pth",
            "model.onnx",
        ):
            cand = resolved / rel
            if _is_weight_path(cand):
                return cand.resolve(), resolved
        for child in sorted(resolved.iterdir()):
            if _is_weight_path(child):
                return child.resolve(), resolved
        weights_dir = resolved / "weights"
        if weights_dir.is_dir():
            for child in sorted(weights_dir.iterdir()):
                if _is_weight_path(child):
                    return child.resolve(), resolved

    raise FileNotFoundError(
        f"No supported model weight ({', '.join(sorted(MODEL_WEIGHT_EXTENSIONS))}) found at: {source}"
    )


def _extract_classes_from_run_dir(run_dir: Path | None) -> tuple[str, ...]:
    if run_dir is None or not run_dir.is_dir():
        return ()

    # 1. Existing model_card.json
    for card_name in _MODEL_CARD_FILENAMES:
        card_path = run_dir / card_name
        if card_path.is_file():
            data = _read_model_card(card_path)
            if data and data.get("classes"):
                raw = data["classes"]
                if isinstance(raw, list):
                    return tuple(str(x).strip() for x in raw if str(x).strip())

    # 2. Sibling data.yaml or args.yaml -> data
    candidate_yamls: list[Path] = [run_dir / "data.yaml"]
    args_yaml = run_dir / "args.yaml"
    if args_yaml.is_file():
        try:
            args_data = yaml.safe_load(args_yaml.read_text(encoding="utf-8")) or {}
            if isinstance(args_data, dict):
                data_ref = str(args_data.get("data") or "").strip()
                if data_ref:
                    data_path = Path(data_ref).expanduser()
                    if data_path.is_file():
                        candidate_yamls.insert(0, data_path)
                    elif data_path.is_dir() and (data_path / "data.yaml").is_file():
                        candidate_yamls.insert(0, data_path / "data.yaml")
        except (OSError, yaml.YAMLError, ValueError, TypeError, RuntimeError):
            logger.debug(
                "Failed to read dataset reference from %s",
                args_yaml,
                exc_info=True,
            )

    for yml in candidate_yamls:
        if not yml.is_file():
            continue
        try:
            parsed = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
        except Exception:
            continue
        if not isinstance(parsed, dict):
            continue
        names = parsed.get("names")
        if isinstance(names, dict):
            ordered = [
                str(names[k]).strip()
                for k in sorted(
                    names, key=lambda x: int(x) if str(x).isdigit() else str(x)
                )
            ]
            return tuple(x for x in ordered if x)
        if isinstance(names, list):
            return tuple(str(x).strip() for x in names if str(x).strip())

    return ()


def _copy_or_link_weight(src: Path, dst: Path, *, copy: bool) -> None:
    if src.resolve() == dst.resolve():
        return
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    if not copy:
        os.symlink(src, dst)
        return
    if src.is_dir():
        shutil.copytree(src, dst)
        return
    part = dst.with_name(f"{dst.name}.part")
    try:
        shutil.copy2(src, part)
        os.replace(part, dst)
    except Exception:
        part.unlink(missing_ok=True)
        raise


def install_local_model(
    source_path: str | Path,
    *,
    entry_id: str | None = None,
    name: str | None = None,
    paradigm: str = "Custom Lab Paradigm",
    species: Sequence[str] | str = ("mouse",),
    camera_view: str = "any",
    task: str | None = None,
    backend: str | None = None,
    classes: Sequence[str] | str | None = None,
    summary: str = "",
    fine_tune_guide: str = "",
    recommended_imgsz: int | None = None,
    preview_image: str | Path | None = None,
    license_name: str = "",
    citation: str = "",
    tags: Sequence[str] | str = (),
    copy: bool = True,
    models_dir: str | Path | None = None,
) -> ModelZooStatus:
    """Install a local trained checkpoint (or run directory) into ``~/.annolid/models/<id>/``."""
    weight_path, run_dir = _locate_weight_in_source(Path(source_path))
    inferred_backend, inferred_task = _infer_backend_and_task(weight_path)
    resolved_backend = str(backend or "").strip().lower() or inferred_backend
    resolved_task = str(task or "").strip().lower() or inferred_task

    if entry_id and str(entry_id).strip():
        slug = sanitize_entry_id(entry_id)
    else:
        hint = (
            run_dir.name
            if run_dir is not None
            and weight_path.stem in {"best", "last", "model_final"}
            else weight_path.stem
        )
        slug = sanitize_entry_id(hint)

    builtin_ids = {entry.id for entry in load_builtin_catalog()}
    if slug in builtin_ids:
        raise ValueError(
            f"Model ID {slug!r} conflicts with a built-in Model Zoo entry; choose a distinct ID."
        )

    display_name = (
        str(name or "").strip() or slug.replace("_", " ").replace("-", " ").title()
    )
    models_root = get_pretrained_models_dir(models_dir, create=True)
    target_dir = _ensure_within_dir(models_root / slug, models_root)
    target_dir.mkdir(parents=True, exist_ok=True)

    dst_weight = _ensure_within_dir(
        target_dir / _validate_safe_filename(weight_path.name), target_dir
    )
    _copy_or_link_weight(weight_path, dst_weight, copy=copy)

    # Copy optional preview image into the model folder
    preview_rel = ""
    if preview_image is not None and str(preview_image).strip():
        src_preview = Path(preview_image).expanduser().resolve()
        if not src_preview.is_file():
            raise FileNotFoundError(f"Preview image not found: {src_preview}")
        preview_ext = src_preview.suffix.lower() or ".png"
        dst_preview = _ensure_within_dir(
            target_dir / f"preview{preview_ext}", target_dir
        )
        if src_preview != dst_preview.resolve():
            shutil.copy2(src_preview, dst_preview)
        preview_rel = dst_preview.name

    extracted_classes: tuple[str, ...]
    if classes is not None and str(classes).strip():
        if isinstance(classes, str):
            extracted_classes = tuple(
                part.strip() for part in classes.split(",") if part.strip()
            )
        else:
            extracted_classes = tuple(str(x).strip() for x in classes if str(x).strip())
    else:
        extracted_classes = _extract_classes_from_run_dir(run_dir)

    artifact_payload: dict[str, Any] = {
        "file_name": dst_weight.name,
        "source_type": "local",
        "size_mb": round(_path_size_bytes(dst_weight) / (1024.0 * 1024.0), 2),
    }
    if dst_weight.is_file():
        artifact_payload["sha256"] = sha256sum(dst_weight)

    species_list = (
        [s.strip() for s in species.split(",") if s.strip()]
        if isinstance(species, str)
        else [str(s).strip() for s in species if str(s).strip()]
    )
    tags_list = (
        [t.strip() for t in tags.split(",") if t.strip()]
        if isinstance(tags, str)
        else [str(t).strip() for t in tags if str(t).strip()]
    )

    card_payload: dict[str, Any] = {
        "schema_version": MODEL_ZOO_SCHEMA_VERSION,
        "id": slug,
        "name": display_name,
        "paradigm": str(paradigm or "Custom Lab Paradigm").strip(),
        "species": species_list or ["custom"],
        "camera_view": str(camera_view or "any").strip(),
        "task": resolved_task,
        "backend": resolved_backend,
        "classes": list(extracted_classes),
        "training_mode": "pretrained_ready",
        "summary": str(summary or "").strip()
        or f"Installed local {resolved_backend} checkpoint for {paradigm}.",
        "fine_tune_guide": str(fine_tune_guide or "").strip()
        or _default_fine_tune_hint(resolved_backend, dst_weight.name),
        "artifacts": [artifact_payload],
        "tags": sorted(set([*tags_list, "local", resolved_backend, resolved_task])),
        "installed_at": datetime.now(timezone.utc).isoformat(),
    }
    if recommended_imgsz is not None and int(recommended_imgsz) > 0:
        card_payload["recommended_imgsz"] = int(recommended_imgsz)
    if preview_rel:
        card_payload["preview_image"] = preview_rel
    if license_name:
        card_payload["license"] = str(license_name).strip()
    if citation:
        card_payload["citation"] = str(citation).strip()

    atomic_write_json(target_dir / "model_card.json", card_payload, indent=2)
    return get_zoo_model(slug, models_dir=models_root)


def _default_fine_tune_hint(backend: str, weight_name: str) -> str:
    b = str(backend or "").strip().lower()
    if b == "yolo":
        return (
            f"Run inference directly or fine-tune on 20–50 new frames via "
            f"`annolid-run train yolo --data <dataset> --weights {weight_name} --preset small_dataset`."
        )
    if b == "detectron2":
        return (
            "Run inference via Inference Wizard (Detectron2) or fine-tune with "
            "`annolid/configs/runs/detectron2_maskrcnn_finetune.yaml`."
        )
    if b == "cutie":
        return (
            "Select this checkpoint in the GUI toolbar or Advanced Parameters -> Segmentation, "
            "label 1 seed frame, and click Predict."
        )
    if b == "fastpose":
        return (
            "Open AI & Models -> FastPose Studio -> Infer or Train (transfer learning) "
            "to run or adapt this pose checkpoint."
        )
    return "Select this checkpoint from AI & Models -> Pretrained Model Zoo or Inference Wizard."


def format_model_usage_commands(status: ModelZooStatus) -> dict[str, str]:
    """Build concrete CLI snippets for downloading, running, and fine-tuning an entry."""
    entry = status.entry
    weight_ref = (
        str(status.primary_weight_path)
        if status.primary_weight_path is not None
        else (entry.artifacts[0].file_name if entry.artifacts else entry.id)
    )
    commands: dict[str, str] = {}
    if not status.installed and entry.origin == "builtin":
        commands["download"] = f"annolid-run model-zoo download {entry.id}"

    backend = entry.backend.lower()
    if backend == "yolo":
        commands["predict"] = (
            f"annolid-run predict yolo --weights {weight_ref} --source /path/to/video.mp4"
        )
        commands["finetune"] = (
            f"annolid-run train yolo --data /path/to/dataset --weights {weight_ref} "
            f"--preset small_dataset"
        )
    elif backend == "detectron2":
        commands["predict"] = (
            f"annolid-run predict maskrcnn_detectron2 --weights {weight_ref} "
            f"--source /path/to/video.mp4"
        )
        commands["finetune"] = (
            "annolid-run train maskrcnn_detectron2 "
            "--run-config annolid/configs/runs/detectron2_maskrcnn_finetune.yaml"
        )
    elif backend == "cutie":
        commands["predict"] = (
            f"Select '{entry.name}' in the Annolid GUI toolbar, label 1 seed frame, and click Predict."
        )
    elif backend == "fastpose":
        commands["predict"] = (
            f"annolid-run predict fast_pose --weights {weight_ref} --source /path/to/video.mp4"
        )
    elif backend == "dino_kpseg":
        commands["predict"] = (
            f"annolid-run predict dino_kpseg --weights {weight_ref} --source /path/to/video.mp4"
        )
        commands["finetune"] = (
            f"annolid-run train dino_kpseg --data /path/to/dataset --weights {weight_ref}"
        )
    elif backend == "video_depth_anything":
        commands["predict"] = (
            "Open View -> Video Depth Anything... in the Annolid GUI (or prefetch via "
            f"`annolid-run model-zoo download {entry.id}`)."
        )
    else:
        commands["predict"] = (
            f"Open AI & Models -> Pretrained Model Zoo in Annolid and select '{entry.name}'."
        )
    return commands


def export_model_bundle(
    source_path: str | Path,
    output_dir: str | Path,
    *,
    entry_id: str | None = None,
    name: str | None = None,
    paradigm: str = "Open Field",
    species: Sequence[str] | str = ("mouse",),
    camera_view: str = "top-down",
    task: str | None = None,
    backend: str | None = None,
    classes: Sequence[str] | str | None = None,
    summary: str = "",
    fine_tune_guide: str = "",
    recommended_imgsz: int | None = None,
    preview_image: str | Path | None = None,
    dataset_url: str = "",
    video_demo_url: str = "",
    license_name: str = "CC-BY-NC-4.0",
    citation: str = "",
    tags: Sequence[str] | str = (),
    include_weights: bool = True,
) -> dict[str, Any]:
    """Package a trained model into a shareable Annolid Model Zoo folder bundle."""
    weight_path, run_dir = _locate_weight_in_source(Path(source_path))
    inferred_backend, inferred_task = _infer_backend_and_task(weight_path)
    resolved_backend = str(backend or "").strip().lower() or inferred_backend
    resolved_task = str(task or "").strip().lower() or inferred_task

    if entry_id and str(entry_id).strip():
        slug = sanitize_entry_id(entry_id)
    else:
        hint = (
            run_dir.name
            if run_dir is not None
            and weight_path.stem in {"best", "last", "model_final"}
            else weight_path.stem
        )
        slug = sanitize_entry_id(hint)

    display_name = (
        str(name or "").strip() or slug.replace("_", " ").replace("-", " ").title()
    )
    bundle_dir = Path(output_dir).expanduser().resolve()
    bundle_dir.mkdir(parents=True, exist_ok=True)

    weight_sha = sha256sum(weight_path) if weight_path.is_file() else None
    size_mb = round(_path_size_bytes(weight_path) / (1024.0 * 1024.0), 2)

    exported_weight: Path | None = None
    if include_weights:
        dst_weight = _ensure_within_dir(
            bundle_dir / _validate_safe_filename(weight_path.name), bundle_dir
        )
        _copy_or_link_weight(weight_path, dst_weight, copy=True)
        exported_weight = dst_weight

    preview_rel = ""
    if preview_image is not None and str(preview_image).strip():
        src_preview = Path(preview_image).expanduser().resolve()
        if not src_preview.is_file():
            raise FileNotFoundError(f"Preview image not found: {src_preview}")
        preview_ext = src_preview.suffix.lower() or ".png"
        dst_preview = _ensure_within_dir(
            bundle_dir / f"preview{preview_ext}", bundle_dir
        )
        if src_preview != dst_preview.resolve():
            shutil.copy2(src_preview, dst_preview)
        preview_rel = dst_preview.name

    if classes is not None and str(classes).strip():
        class_list = (
            [c.strip() for c in classes.split(",") if c.strip()]
            if isinstance(classes, str)
            else [str(c).strip() for c in classes if str(c).strip()]
        )
    else:
        class_list = list(_extract_classes_from_run_dir(run_dir))

    species_list = (
        [s.strip() for s in species.split(",") if s.strip()]
        if isinstance(species, str)
        else [str(s).strip() for s in species if str(s).strip()]
    ) or ["mouse"]
    tags_list = (
        [t.strip() for t in tags.split(",") if t.strip()]
        if isinstance(tags, str)
        else [str(t).strip() for t in tags if str(t).strip()]
    )

    artifact_dict: dict[str, Any] = {
        "file_name": weight_path.name,
        "url": "",
        "source_type": "http",
        "size_mb": size_mb,
    }
    if weight_sha:
        artifact_dict["sha256"] = weight_sha

    card_payload: dict[str, Any] = {
        "schema_version": MODEL_ZOO_SCHEMA_VERSION,
        "id": slug,
        "name": display_name,
        "paradigm": str(paradigm or "Open Field").strip(),
        "species": species_list,
        "camera_view": str(camera_view or "top-down").strip(),
        "task": resolved_task,
        "backend": resolved_backend,
        "classes": class_list,
        "training_mode": "pretrained_ready",
        "summary": str(summary or "").strip()
        or f"Pretrained {resolved_backend} model for {paradigm} ({', '.join(species_list)}).",
        "fine_tune_guide": str(fine_tune_guide or "").strip()
        or _default_fine_tune_hint(resolved_backend, weight_path.name),
        "artifacts": [artifact_dict],
        "tags": sorted(set([*tags_list, resolved_backend, resolved_task])),
        "license": str(license_name or "CC-BY-NC-4.0").strip(),
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    if recommended_imgsz is not None and int(recommended_imgsz) > 0:
        card_payload["recommended_imgsz"] = int(recommended_imgsz)
    if preview_rel:
        card_payload["preview_image"] = preview_rel
    if dataset_url:
        card_payload["dataset_url"] = str(dataset_url).strip()
    if video_demo_url:
        card_payload["video_demo_url"] = str(video_demo_url).strip()
    if citation:
        card_payload["citation"] = str(citation).strip()

    card_path = bundle_dir / "model_card.json"
    atomic_write_json(card_path, card_payload, indent=2)

    classes_md = (
        ", ".join(f"`{c}`" for c in class_list) if class_list else "_not specified_"
    )
    readme_lines = [
        f"# {display_name}",
        "",
        f"- **Model Zoo ID:** `{slug}`",
        f"- **Behavioral Paradigm:** {card_payload['paradigm']}",
        f"- **Species:** {', '.join(species_list)}",
        f"- **Camera View:** {card_payload['camera_view']}",
        f"- **Task / Backend:** `{resolved_task}` / `{resolved_backend}`",
        f"- **Classes / Keypoints:** {classes_md}",
        f"- **Weight File:** `{weight_path.name}` ({size_mb:.2f} MB)",
    ]
    if weight_sha:
        readme_lines.append(f"- **SHA-256:** `{weight_sha}`")
    if license_name:
        readme_lines.append(f"- **License:** {license_name}")
    if citation:
        readme_lines.append(f"- **Citation:** {citation}")
    if preview_rel:
        readme_lines.extend(["", f"![Example frame for {display_name}]({preview_rel})"])
    readme_lines.extend(
        [
            "",
            "## Summary",
            "",
            card_payload["summary"],
            "",
            "## Install Into Annolid's Local Pretrained Models Folder",
            "",
            "Copy this entire folder into `~/.annolid/models/` (or run):",
            "",
            "```bash",
            f"annolid-run model-zoo install ./{weight_path.name} \\",
            f"  --id {slug} \\",
            f'  --name "{display_name}" \\',
            f'  --paradigm "{card_payload["paradigm"]}"',
            "```",
            "",
            "## Few-Shot Fine-Tuning",
            "",
            card_payload["fine_tune_guide"],
            "",
        ]
    )
    readme_path = bundle_dir / "README.md"
    atomic_write_text(readme_path, "\n".join(readme_lines))

    return {
        "entry_id": slug,
        "bundle_dir": str(bundle_dir),
        "model_card": str(card_path),
        "readme": str(readme_path),
        "weight_path": str(exported_weight) if exported_weight is not None else None,
        "sha256": weight_sha,
        "size_mb": size_mb,
    }


def remove_local_model(
    entry_id: str,
    *,
    models_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Remove a locally installed Model Zoo subfolder or drop-in file inside ``models_dir``."""
    models_root = get_pretrained_models_dir(models_dir, create=False)
    if not models_root.is_dir():
        raise FileNotFoundError(
            f"Pretrained models folder does not exist: {models_root}"
        )

    slug = sanitize_entry_id(entry_id)
    folder_target = _ensure_within_dir(models_root / slug, models_root)
    if folder_target.is_dir():
        shutil.rmtree(folder_target)
        return {"entry_id": slug, "removed": str(folder_target)}

    # Check local card whose directory name differs from card id, or flat drop-in files.
    status = get_zoo_model(slug, models_dir=models_root)
    if status.entry.origin == "local_card" and status.entry.local_dir:
        card_dir = _ensure_within_dir(Path(status.entry.local_dir), models_root)
        if card_dir.is_dir() and not card_dir.is_symlink():
            shutil.rmtree(card_dir)
            return {"entry_id": slug, "removed": str(card_dir)}

    if status.entry.origin != "local_dropin" or not status.local_paths:
        raise FileNotFoundError(
            f"No removable local installation found in {models_root} for {entry_id!r}"
        )

    removed_paths: list[str] = []
    root_resolved = models_root.resolve()
    dropin_candidates: list[Path] = []
    for artifact in status.entry.artifacts:
        cand = models_root / _validate_safe_filename(artifact.file_name)
        if cand.is_symlink() or cand.exists():
            dropin_candidates.append(cand)
    if not dropin_candidates:
        dropin_candidates = list(status.local_paths)

    for path in dropin_candidates:
        if path.is_symlink():
            parent_resolved = path.parent.resolve()
            if (
                parent_resolved != root_resolved
                and root_resolved not in parent_resolved.parents
            ):
                raise ValueError(
                    f"Refusing to remove symlink outside models directory: {path}"
                )
            path.unlink()
            removed_paths.append(str(path))
            continue
        safe_path = _ensure_within_dir(path, models_root)
        if safe_path.is_dir():
            shutil.rmtree(safe_path)
        elif safe_path.exists():
            safe_path.unlink()
        removed_paths.append(str(safe_path))

    return {"entry_id": slug, "removed": removed_paths}


def discover_installed_zoo_weights(
    models_dir: str | Path | None = None,
    *,
    backend: str | None = None,
    include_builtin_managed: bool = True,
) -> list[ModelZooStatus]:
    """Return installed Model Zoo entries suitable for GUI pickers (Toolbar / Wizards)."""
    statuses = list_zoo_models(
        models_dir=models_dir,
        backend=backend,
        installed_only=True,
    )
    if include_builtin_managed:
        return statuses
    return [st for st in statuses if st.entry.origin != "builtin"]


__all__ = [
    "DEFAULT_EXAMPLE_COCO_DATASET_URL",
    "DEFAULT_SHARED_DRIVE_FOLDER_URL",
    "ModelDownloadResult",
    "discover_installed_zoo_weights",
    "discover_local_models",
    "download_zoo_model",
    "export_model_bundle",
    "format_model_usage_commands",
    "get_catalog_links",
    "get_pretrained_models_dir",
    "get_zoo_model",
    "install_local_model",
    "list_zoo_models",
    "load_builtin_catalog",
    "remove_local_model",
    "resolve_preview_image_path",
    "sanitize_entry_id",
]
