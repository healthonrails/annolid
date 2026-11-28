from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from annolid.image_editing.presets import StableDiffusionCppPreset


def _split_hf_path(path: str) -> Tuple[Optional[str], str]:
    parts = [p for p in (path or "").split("/") if p]
    if len(parts) <= 1:
        return None, (parts[0] if parts else "")
    return "/".join(parts[:-1]), parts[-1]


def hf_download(
    repo_id: str,
    *,
    filename: str,
    revision: Optional[str] = None,
    local_files_only: bool = False,
) -> Path:
    """Download a file from Hugging Face Hub (returns absolute on-disk path)."""
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        raise ImportError(
            "huggingface_hub is required to download model assets. "
            "Install with: pip install huggingface-hub"
        ) from exc

    subfolder, base = _split_hf_path(filename)
    downloaded = hf_hub_download(
        repo_id,
        filename=base,
        subfolder=subfolder,
        revision=revision,
        local_files_only=bool(local_files_only),
    )
    return Path(downloaded).expanduser().resolve()


@dataclass(frozen=True)
class StableDiffusionCppWeights:
    """Resolved on-disk weights for either monolithic or split stable-diffusion.cpp models."""

    model: Optional[Path] = None
    diffusion_model: Optional[Path] = None
    vae: Optional[Path] = None
    clip_l: Optional[Path] = None
    clip_g: Optional[Path] = None
    t5xxl: Optional[Path] = None
    llm: Optional[Path] = None
    llm_vision: Optional[Path] = None


def _maybe_download(
    repo_id: Optional[str],
    filename: Optional[str],
    *,
    revision: Optional[str],
    local_files_only: bool,
) -> Optional[Path]:
    if not repo_id or not filename:
        return None
    return hf_download(
        repo_id,
        filename=filename,
        revision=revision,
        local_files_only=local_files_only,
    )


def download_stable_diffusion_cpp_preset(
    preset: StableDiffusionCppPreset,
    *,
    revision: Optional[str] = None,
    local_files_only: bool = False,
) -> StableDiffusionCppWeights:
    """Download all weight components declared by ``preset``."""
    return StableDiffusionCppWeights(
        model=_maybe_download(
            preset.model_repo_id,
            preset.model_filename,
            revision=revision,
            local_files_only=local_files_only,
        ),
        diffusion_model=_maybe_download(
            preset.diffusion_repo_id,
            preset.diffusion_filename,
            revision=revision,
            local_files_only=local_files_only,
        ),
        vae=_maybe_download(
            preset.vae_repo_id,
            preset.vae_filename,
            revision=revision,
            local_files_only=local_files_only,
        ),
        clip_l=_maybe_download(
            preset.clip_l_repo_id,
            preset.clip_l_filename,
            revision=revision,
            local_files_only=local_files_only,
        ),
        clip_g=_maybe_download(
            preset.clip_g_repo_id,
            preset.clip_g_filename,
            revision=revision,
            local_files_only=local_files_only,
        ),
        t5xxl=_maybe_download(
            preset.t5xxl_repo_id,
            preset.t5xxl_filename,
            revision=revision,
            local_files_only=local_files_only,
        ),
        llm=_maybe_download(
            preset.llm_repo_id,
            preset.llm_filename,
            revision=revision,
            local_files_only=local_files_only,
        ),
        llm_vision=_maybe_download(
            preset.llm_vision_repo_id,
            preset.llm_vision_filename,
            revision=revision,
            local_files_only=local_files_only,
        ),
    )
