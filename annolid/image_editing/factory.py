from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

from annolid.image_editing.backends import (
    DiffusersBackend,
    ImageEditingBackend,
    OpenAICompatImageBackend,
    OpenCVInpaintBackend,
    PillowBackend,
    StableDiffusionCppBackend,
)
from annolid.image_editing.downloads import download_stable_diffusion_cpp_preset
from annolid.image_editing.presets import get_stable_diffusion_cpp_preset

BackendFactory = Callable[..., ImageEditingBackend]
_CUSTOM_BACKENDS: Dict[str, BackendFactory] = {}

_BUILTIN_BACKEND_ALIASES: Dict[str, str] = {
    "pillow": "pillow",
    "opencv": "opencv",
    "cv2": "opencv",
    "classical": "opencv",
    "diffusers": "diffusers",
    "sdcpp": "sdcpp",
    "stable-diffusion.cpp": "sdcpp",
    "openai_compat": "openai_compat",
    "openai-compat": "openai_compat",
    "http": "openai_compat",
    "api": "openai_compat",
}

BUILTIN_BACKENDS: Tuple[str, ...] = (
    "opencv",
    "diffusers",
    "sdcpp",
    "openai_compat",
    "pillow",
)


@dataclass(frozen=True)
class StableDiffusionCppPresetConfig:
    name: str
    quant: Optional[str] = None
    llm_quant: Optional[str] = None


def register_backend(
    name: str,
    factory: BackendFactory,
    *,
    overwrite: bool = True,
) -> None:
    """Register a custom image-editing backend factory under ``name``."""
    key = (name or "").strip().lower()
    if not key:
        raise ValueError("Backend name must be non-empty")
    if not overwrite and (key in _CUSTOM_BACKENDS or key in _BUILTIN_BACKEND_ALIASES):
        raise ValueError(f"Backend {name!r} is already registered")
    _CUSTOM_BACKENDS[key] = factory


def unregister_backend(name: str) -> None:
    """Remove a previously registered custom backend (no-op if absent)."""
    _CUSTOM_BACKENDS.pop((name or "").strip().lower(), None)


def list_backends() -> List[str]:
    """Return all canonical built-in and custom registered backend names."""
    names = set(BUILTIN_BACKENDS)
    names.update(_CUSTOM_BACKENDS.keys())
    return sorted(names)


def resolve_auto_backend(
    *,
    diffusers_model_id: Optional[str] = None,
    sd_cli_path: Optional[str] = None,
    sdcpp_model_path: Optional[str] = None,
    sdcpp_diffusion_model_path: Optional[str] = None,
    sdcpp_preset: Optional[StableDiffusionCppPresetConfig] = None,
    api_model: Optional[str] = None,
    api_base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    api_key_env: Optional[str] = None,
) -> str:
    """Choose the intended backend without silently dropping explicit model flags.

    When explicit model parameters are supplied (Diffusers model ID, sd-cli/weights/preset,
    or API model), route to that backend directly so missing dependencies surface clearly
    rather than silently falling back. When no model is specified, default to zero-ML ``opencv``.
    """
    del api_base_url, api_key, api_key_env
    if (diffusers_model_id or "").strip():
        return "diffusers"
    if (
        sdcpp_preset is not None
        or (sdcpp_model_path or "").strip()
        or (sdcpp_diffusion_model_path or "").strip()
        or (sd_cli_path or "").strip()
    ):
        return "sdcpp"
    if (api_model or "").strip():
        return "openai_compat"
    return "opencv"


def create_backend(
    backend: str,
    *,
    diffusers_model_id: Optional[str] = None,
    diffusers_device: str = "auto",
    diffusers_dtype: str = "auto",
    diffusers_local_files_only: bool = False,
    diffusers_cpu_offload: bool = False,
    diffusers_loader_kwargs: Optional[Dict[str, Any]] = None,
    diffusers_extra_kwargs: Optional[Dict[str, Any]] = None,
    sd_cli_path: Optional[str] = None,
    sdcpp_model_path: Optional[str] = None,
    sdcpp_diffusion_model_path: Optional[str] = None,
    sdcpp_vae_path: Optional[str] = None,
    sdcpp_clip_l_path: Optional[str] = None,
    sdcpp_clip_g_path: Optional[str] = None,
    sdcpp_t5xxl_path: Optional[str] = None,
    sdcpp_llm_path: Optional[str] = None,
    sdcpp_llm_vision_path: Optional[str] = None,
    sdcpp_preset: Optional[StableDiffusionCppPresetConfig] = None,
    sdcpp_local_files_only: bool = False,
    sdcpp_timeout_s: Optional[float] = 600.0,
    sdcpp_extra_args: Tuple[str, ...] = (),
    api_model: Optional[str] = None,
    api_base_url: str = "https://api.openai.com/v1",
    api_key: Optional[str] = None,
    api_key_env: str = "OPENAI_API_KEY",
    api_timeout_s: float = 120.0,
    api_allow_anonymous: bool = False,
    opencv_inpaint_method: str = "telea",
    opencv_inpaint_radius: float = 5.0,
    **extra: Any,
) -> ImageEditingBackend:
    raw_key = (backend or "").strip().lower()
    if raw_key == "auto":
        raw_key = resolve_auto_backend(
            diffusers_model_id=diffusers_model_id,
            sd_cli_path=sd_cli_path,
            sdcpp_model_path=sdcpp_model_path,
            sdcpp_diffusion_model_path=sdcpp_diffusion_model_path,
            sdcpp_preset=sdcpp_preset,
            api_model=api_model,
            api_base_url=api_base_url,
            api_key=api_key,
            api_key_env=api_key_env,
        )

    if raw_key in _CUSTOM_BACKENDS:
        return _CUSTOM_BACKENDS[raw_key](
            diffusers_model_id=diffusers_model_id,
            api_model=api_model,
            api_base_url=api_base_url,
            **extra,
        )

    key = _BUILTIN_BACKEND_ALIASES.get(raw_key, "")

    if key == "pillow":
        return PillowBackend()

    if key == "opencv":
        return OpenCVInpaintBackend(
            inpaint_method=str(opencv_inpaint_method or "telea"),
            inpaint_radius=float(opencv_inpaint_radius),
        )

    if key == "diffusers":
        model_id = (
            diffusers_model_id or os.environ.get("ANNOLID_IMAGE_EDIT_MODEL_ID") or ""
        ).strip()
        if not model_id:
            raise ValueError(
                "diffusers_model_id is required for the diffusers backend "
                "(pass any Hugging Face model id or local checkpoint path, "
                "or set ANNOLID_IMAGE_EDIT_MODEL_ID)."
            )
        return DiffusersBackend(
            model_id=model_id,
            device=diffusers_device,
            dtype=diffusers_dtype,
            local_files_only=bool(diffusers_local_files_only),
            cpu_offload=bool(diffusers_cpu_offload),
            loader_kwargs=dict(diffusers_loader_kwargs or {}),
            extra_kwargs=dict(diffusers_extra_kwargs or {}),
        )

    if key == "openai_compat":
        model_name = (
            api_model or os.environ.get("ANNOLID_IMAGE_EDIT_API_MODEL") or ""
        ).strip()
        if not model_name:
            raise ValueError(
                "api_model is required for the openai_compat backend "
                "(pass any model supported by your endpoint, or set ANNOLID_IMAGE_EDIT_API_MODEL)."
            )
        return OpenAICompatImageBackend(
            model=model_name,
            base_url=str(api_base_url or "https://api.openai.com/v1"),
            api_key=api_key,
            api_key_env=str(api_key_env or "OPENAI_API_KEY"),
            timeout_s=float(api_timeout_s),
            allow_anonymous=bool(api_allow_anonymous),
        )

    if key == "sdcpp":
        if sdcpp_preset is not None:
            preset = get_stable_diffusion_cpp_preset(
                sdcpp_preset.name,
                quant=sdcpp_preset.quant,
                llm_quant=sdcpp_preset.llm_quant,
            )
            weights = download_stable_diffusion_cpp_preset(
                preset, local_files_only=bool(sdcpp_local_files_only)
            )
            extra_args = tuple(preset.extra_args) + tuple(sdcpp_extra_args)
            return StableDiffusionCppBackend(
                sd_cli_path=sd_cli_path,
                model_path=str(weights.model) if weights.model is not None else None,
                diffusion_model_path=(
                    str(weights.diffusion_model)
                    if weights.diffusion_model is not None
                    else None
                ),
                vae_path=str(weights.vae) if weights.vae is not None else None,
                clip_l_path=str(weights.clip_l) if weights.clip_l is not None else None,
                clip_g_path=str(weights.clip_g) if weights.clip_g is not None else None,
                t5xxl_path=str(weights.t5xxl) if weights.t5xxl is not None else None,
                llm_path=str(weights.llm) if weights.llm is not None else None,
                llm_vision_path=(
                    str(weights.llm_vision) if weights.llm_vision is not None else None
                ),
                timeout_s=sdcpp_timeout_s,
                extra_args=extra_args,
            )

        return StableDiffusionCppBackend(
            sd_cli_path=sd_cli_path,
            model_path=sdcpp_model_path,
            diffusion_model_path=sdcpp_diffusion_model_path,
            vae_path=sdcpp_vae_path,
            clip_l_path=sdcpp_clip_l_path,
            clip_g_path=sdcpp_clip_g_path,
            t5xxl_path=sdcpp_t5xxl_path,
            llm_path=sdcpp_llm_path,
            llm_vision_path=sdcpp_llm_vision_path,
            timeout_s=sdcpp_timeout_s,
            extra_args=tuple(sdcpp_extra_args),
        )

    raise ValueError(
        f"Unknown backend {backend!r}. Expected one of: {', '.join(list_backends())}, auto"
    )
