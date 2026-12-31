"""Canonical detector checkpoint and bundled tokenizer resolution helpers.

Centralizes local/Model-Zoo/cache lookup and atomic cancellable downloads so
``GroundingDINO``, ``ObjectCounter`` (CountGD), and future detectors share a
single discovery order and never download duplicate weights.

Dependency invariant:
    Uses only the Python standard library at import time so lean
    ``annolid[gui]`` and frozen desktop bundles stay unaffected.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
import threading

from annolid.utils.cancellation import (
    InferenceCancelledError,
    cancellable_download_file,
    default_model_cache_dir,
    is_stop_requested,
)
from annolid.utils.model_assets import model_downloads_dir, pretrained_models_dir

__all__ = [
    "GROUNDING_DINO_SPECIAL_TOKEN_IDS",
    "bundled_bert_tokenizer_path",
    "resolve_detector_checkpoint",
]

# BERT special/separator token IDs used by GroundingDINO and CountGD sub-sentence
# attention masking: [CLS]=101, [SEP]=102, '.'=1012, '?'=1029.
GROUNDING_DINO_SPECIAL_TOKEN_IDS: frozenset[int] = frozenset({101, 102, 1012, 1029})


def bundled_bert_tokenizer_path(
    text_encoder_type: str = "bert-base-uncased",
) -> Path:
    """Return the path to Annolid's wheel-bundled tokenizer JSON for ``text_encoder_type``."""
    cfg_name = str(text_encoder_type or "bert-base-uncased").replace("-", "_")
    if not cfg_name.endswith("_tokenizer.json"):
        cfg_name = f"{cfg_name}_tokenizer.json"
    return Path(__file__).resolve().parent / "configs" / cfg_name


def _is_nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _dedupe_paths(paths: Iterable[Path]) -> list[Path]:
    seen: set[str] = set()
    unique: list[Path] = []
    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def _is_default_checkpoint_request(
    model_path: str | Path | None,
    *,
    default_filename: str,
    local_dirs: Sequence[Path],
) -> bool:
    if model_path is None:
        return True
    raw = str(model_path).strip()
    if not raw or raw == default_filename:
        return True
    candidate = Path(raw).expanduser()
    default_paths: set[Path] = set()
    for base_dir in local_dirs:
        try:
            default_paths.add((base_dir / default_filename).resolve())
        except OSError:
            continue
    try:
        if candidate.is_absolute():
            return candidate.resolve() in default_paths
        for base_dir in local_dirs:
            if (base_dir / candidate).resolve() in default_paths:
                return True
    except OSError:
        return False
    return False


def resolve_detector_checkpoint(
    model_path: str | Path | None,
    *,
    default_filename: str,
    download_url: str,
    cache_subdir: str,
    local_dirs: Sequence[str | Path] = (),
    model_zoo_id: str | None = None,
    md5: str | None = None,
    sha256: str | None = None,
    stop_event: threading.Event | None = None,
    detector_name: str = "Detector",
) -> str:
    """Resolve an existing detector checkpoint or download the default release artifact.

    For default checkpoint requests (``model_path`` is ``None``, empty, or matches
    ``default_filename`` in any ``local_dirs``), searches in deterministic order:
      1. Each directory in ``local_dirs``
      2. Shared Model Zoo folder ``<pretrained_models_dir>/<model_zoo_id>/<default_filename>``
      3. Shared Model Zoo root ``<pretrained_models_dir>/<default_filename>``
      4. Legacy workspace downloads ``<model_downloads_dir>/<default_filename>``
      5. User cache ``<annolid_cache_dir>/<cache_subdir>/<default_filename>``
      6. Atomic, checksum-verified, cancellable download into ``local_dirs[0]``
         (falling back to user cache if read-only).

    For explicit custom paths that do not exist, raises :class:`FileNotFoundError`
    rather than overwriting the custom path with the default weights.
    """
    if is_stop_requested(stop_event):
        raise InferenceCancelledError(f"{detector_name} initialization cancelled.")

    resolved_local_dirs = [Path(d).expanduser().resolve() for d in local_dirs]

    if not _is_default_checkpoint_request(
        model_path,
        default_filename=default_filename,
        local_dirs=resolved_local_dirs,
    ):
        raw_path = Path(str(model_path)).expanduser()
        explicit_candidates = (
            [raw_path]
            if raw_path.is_absolute()
            else [raw_path, *(base / raw_path for base in resolved_local_dirs)]
        )
        for cand in _dedupe_paths(explicit_candidates):
            if _is_nonempty_file(cand):
                return str(cand.resolve())
        raise FileNotFoundError(f"{detector_name} checkpoint not found: {model_path}")

    models_root = pretrained_models_dir()
    search_candidates: list[Path] = [
        *(base / default_filename for base in resolved_local_dirs),
    ]
    if model_zoo_id:
        search_candidates.append(models_root / model_zoo_id / default_filename)
    search_candidates.extend(
        [
            models_root / default_filename,
            model_downloads_dir() / default_filename,
            default_model_cache_dir(cache_subdir) / default_filename,
        ]
    )

    for cand in _dedupe_paths(search_candidates):
        if _is_nonempty_file(cand):
            return str(cand.resolve())

    preferred_dir = (
        resolved_local_dirs[0]
        if resolved_local_dirs
        else default_model_cache_dir(cache_subdir)
    )
    preferred_target = preferred_dir / default_filename
    return cancellable_download_file(
        download_url,
        preferred_target,
        md5=md5,
        sha256=sha256,
        stop_event=stop_event,
        cache_subdir=cache_subdir,
    )
