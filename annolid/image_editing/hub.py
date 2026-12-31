"""Hugging Face Hub and local checkpoint resolution for ByteDance/DreamLite2."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

from .errors import BackendNotAvailableError, ImageEditingError
from .types import (
    DREAMLITE2_REPO_ID,
    DREAMLITE2_VARIANTS,
    DreamLite2Variant,
    DreamLite2VariantSpec,
    VALID_DREAMLITE2_VARIANTS,
)

_SUBFOLDER_TO_VARIANT: dict[str, DreamLite2Variant] = {
    "dreamlite2-mobile": "mobile",
    "mobile": "mobile",
    "dreamlite2-base": "base",
    "base": "base",
}


def normalize_variant(variant: Optional[str]) -> DreamLite2Variant:
    """Normalize a DreamLite2 variant name to ``'mobile'`` or ``'base'``."""
    raw = (variant or "mobile").strip().lower()
    resolved = _SUBFOLDER_TO_VARIANT.get(raw)
    if resolved is None:
        raise ValueError(
            f"Unknown DreamLite2 variant {variant!r}. "
            f"Expected one of: {', '.join(VALID_DREAMLITE2_VARIANTS)}."
        )
    return resolved


def get_variant_spec(variant: Optional[str] = "mobile") -> DreamLite2VariantSpec:
    """Return metadata and default parameters for a DreamLite2 variant."""
    return DREAMLITE2_VARIANTS[normalize_variant(variant)]


def list_variants() -> List[DreamLite2VariantSpec]:
    """Return all supported ByteDance/DreamLite2 variants in preferred order."""
    return [DREAMLITE2_VARIANTS[name] for name in VALID_DREAMLITE2_VARIANTS]


def _validate_safe_rel_token(value: str, label: str) -> str:
    cleaned = (value or "").strip().strip("/")
    if not cleaned:
        raise ValueError(f"{label} must be non-empty")
    parts = cleaned.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Invalid {label}: {value!r}")
    return cleaned


def _infer_variant_from_text(text: str) -> Optional[DreamLite2Variant]:
    lower = (text or "").strip().lower()
    if "dreamlite2-mobile" in lower or lower.endswith("-mobile"):
        return "mobile"
    if "dreamlite2-base" in lower or lower.endswith("-base"):
        return "base"
    return None


def _is_bundle_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "transformer").is_dir()
        and (path / "vae").is_dir()
        and (path / "text_encoder").is_dir()
    )


def parse_model_source(
    model_id: Optional[str],
    *,
    variant: Optional[str] = None,
) -> Tuple[str, DreamLite2Variant, Optional[str]]:
    """Parse ``model_id`` and optional ``variant`` into ``(source, variant, subfolder)``.

    Supports:
    - ``"ByteDance/DreamLite2"`` (selects ``DreamLite2-mobile`` or ``DreamLite2-base``)
    - ``"ByteDance/DreamLite2/DreamLite2-base"`` or ``".../DreamLite2-mobile"``
    - Standalone repos such as ``"echrao/DreamLite2-mobile"``
    - Local bundle directories or local clones of ``ByteDance/DreamLite2``
    """
    raw_source = (
        model_id
        or os.environ.get("ANNOLID_DREAMLITE2_MODEL_ID")
        or os.environ.get("ANNOLID_IMAGE_EDIT_MODEL_ID")
        or DREAMLITE2_REPO_ID
    ).strip()

    candidate_path = Path(raw_source).expanduser()
    if candidate_path.exists():
        inferred = _infer_variant_from_text(candidate_path.name)
        resolved_variant = (
            normalize_variant(variant)
            if variant is not None
            else (inferred or "mobile")
        )
        return str(candidate_path.resolve()), resolved_variant, None

    # Allow Hugging Face README notation: "ByteDance/DreamLite2/DreamLite2-base"
    parts = [p for p in raw_source.strip("/").split("/") if p]
    if len(parts) >= 3 and not raw_source.startswith(("/", ".", "~")):
        repo_id = _validate_safe_rel_token("/".join(parts[:2]), "Hugging Face repo_id")
        subfolder = _validate_safe_rel_token("/".join(parts[2:]), "model subfolder")
        inferred = _infer_variant_from_text(subfolder)
        if variant is not None:
            resolved_variant = normalize_variant(variant)
            if inferred is not None and inferred != resolved_variant:
                raise ValueError(
                    f"Model subfolder {subfolder!r} implies variant {inferred!r}, "
                    f"which conflicts with variant={resolved_variant!r}."
                )
        else:
            resolved_variant = inferred or "mobile"
        return repo_id, resolved_variant, subfolder

    if len(parts) == 2 and not raw_source.startswith(("/", ".", "~")):
        repo_id = _validate_safe_rel_token(raw_source, "Hugging Face repo_id")
        inferred = _infer_variant_from_text(repo_id)
        if variant is not None:
            resolved_variant = normalize_variant(variant)
        else:
            resolved_variant = inferred or "mobile"
        if repo_id.lower() == DREAMLITE2_REPO_ID.lower():
            return (
                repo_id,
                resolved_variant,
                DREAMLITE2_VARIANTS[resolved_variant].subfolder,
            )
        return repo_id, resolved_variant, None

    resolved_variant = normalize_variant(variant) if variant is not None else "mobile"
    return raw_source, resolved_variant, None


def resolve_dreamlite2_model_dir(
    model_id: Optional[str] = None,
    *,
    variant: Optional[str] = None,
    revision: Optional[str] = None,
    local_files_only: bool = False,
    token: Optional[str] = None,
) -> Tuple[Path, DreamLite2VariantSpec]:
    """Resolve a local or Hugging Face ``ByteDance/DreamLite2`` checkpoint bundle."""
    source, resolved_variant, subfolder = parse_model_source(model_id, variant=variant)
    spec = DREAMLITE2_VARIANTS[resolved_variant]

    local_path = Path(source).expanduser()
    if local_path.exists():
        resolved_local = local_path.resolve()
        if _is_bundle_dir(resolved_local):
            return resolved_local, spec
        nested = resolved_local / (subfolder or spec.subfolder)
        if _is_bundle_dir(nested):
            return nested.resolve(), spec
        raise ImageEditingError(
            f"Local DreamLite2 path {resolved_local} does not contain a valid "
            f"bundle (expected transformer/, text_encoder/, vae/ directly or under "
            f"{subfolder or spec.subfolder!r})."
        )

    # Reject paths that look like missing local filesystem paths rather than HF repo IDs.
    if source.startswith(("/", ".", "~")) or "\\" in source or ":" in source:
        raise FileNotFoundError(f"DreamLite2 local model directory not found: {source}")

    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        raise BackendNotAvailableError(
            "Downloading ByteDance/DreamLite2 requires 'huggingface-hub'. "
            "Install with: pip install 'annolid[image_editing]'"
        ) from exc

    allow_patterns = [f"{subfolder}/*"] if subfolder else None
    hf_token = token if token is not None else (os.environ.get("HF_TOKEN") or None)
    try:
        snapshot_dir = Path(
            snapshot_download(
                repo_id=source,
                revision=revision,
                allow_patterns=allow_patterns,
                local_files_only=bool(local_files_only),
                token=hf_token,
            )
        ).resolve()
    except Exception as exc:
        hint = (
            " Disable local-files-only to download from Hugging Face Hub."
            if local_files_only
            else ""
        )
        raise ImageEditingError(
            f"Failed resolving DreamLite2 checkpoint from {source!r}: {exc}.{hint}"
        ) from exc

    if subfolder:
        bundle_dir = (snapshot_dir / subfolder).resolve()
        if _is_bundle_dir(bundle_dir):
            return bundle_dir, spec

    if _is_bundle_dir(snapshot_dir):
        return snapshot_dir, spec

    fallback_nested = (snapshot_dir / spec.subfolder).resolve()
    if _is_bundle_dir(fallback_nested):
        return fallback_nested, spec

    raise ImageEditingError(
        f"Downloaded snapshot at {snapshot_dir} is missing expected DreamLite2 "
        f"components (transformer/, text_encoder/, vae/)."
    )


__all__ = [
    "get_variant_spec",
    "list_variants",
    "normalize_variant",
    "parse_model_source",
    "resolve_dreamlite2_model_dir",
]
