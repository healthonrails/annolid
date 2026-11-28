from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class StableDiffusionCppPreset:
    """Weight bundle specification for stable-diffusion.cpp across model families.

    Supports both monolithic checkpoints (``model_repo_id`` / ``model_filename``)
    and split-component bundles (diffusion model + VAE + CLIP/T5/LLM encoders).
    """

    name: str
    description: str
    family: str = "generic"

    # Monolithic checkpoint (e.g. SD 1.5 / SDXL single-file weights)
    model_repo_id: Optional[str] = None
    model_filename: Optional[str] = None

    # Split weights (e.g. FLUX, SD3.5, Qwen-Image)
    diffusion_repo_id: Optional[str] = None
    diffusion_filename: Optional[str] = None

    vae_repo_id: Optional[str] = None
    vae_filename: Optional[str] = None

    clip_l_repo_id: Optional[str] = None
    clip_l_filename: Optional[str] = None

    clip_g_repo_id: Optional[str] = None
    clip_g_filename: Optional[str] = None

    t5xxl_repo_id: Optional[str] = None
    t5xxl_filename: Optional[str] = None

    llm_repo_id: Optional[str] = None
    llm_filename: Optional[str] = None

    llm_vision_repo_id: Optional[str] = None
    llm_vision_filename: Optional[str] = None

    default_steps: Optional[int] = None
    default_cfg_scale: Optional[float] = None
    extra_args: Tuple[str, ...] = ()


PresetBuilder = Callable[..., StableDiffusionCppPreset]


def _normalize_quant(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    # Users often type "Q2-K" while Hugging Face repos use "Q2_K".
    cleaned = (value or "").strip().replace("-", "_")
    return cleaned or None


def _flux1_schnell_gguf(
    *,
    quant: str = "Q4_K_S",
    llm_quant: str = "Q4_K_M",
) -> StableDiffusionCppPreset:
    quant = _normalize_quant(quant) or "Q4_K_S"
    t5_quant = _normalize_quant(llm_quant) or "Q4_K_M"
    return StableDiffusionCppPreset(
        name="flux1-schnell-gguf",
        description="FLUX.1-schnell GGUF diffusion + CLIP-L + T5-XXL (fast 4-step generation).",
        family="flux",
        diffusion_repo_id="city96/FLUX.1-schnell-gguf",
        diffusion_filename=f"flux1-schnell-{quant}.gguf",
        vae_repo_id="black-forest-labs/FLUX.1-schnell",
        vae_filename="ae.safetensors",
        clip_l_repo_id="comfyanonymous/flux_text_encoders",
        clip_l_filename="clip_l.safetensors",
        t5xxl_repo_id="city96/t5-v1_1-xxl-encoder-gguf",
        t5xxl_filename=f"t5-v1_1-xxl-encoder-{t5_quant}.gguf",
        default_steps=4,
        default_cfg_scale=1.0,
        extra_args=("--diffusion-fa",),
    )


def _sdxl_turbo_safetensors(
    *,
    quant: Optional[str] = None,
    llm_quant: Optional[str] = None,
) -> StableDiffusionCppPreset:
    del quant, llm_quant
    return StableDiffusionCppPreset(
        name="sdxl-turbo",
        description="SDXL Turbo monolithic safetensors checkpoint (fast 1-4 step generation/img2img).",
        family="sdxl",
        model_repo_id="stabilityai/sdxl-turbo",
        model_filename="sd_xl_turbo_1.0_fp16.safetensors",
        default_steps=4,
        default_cfg_scale=1.0,
    )


def _qwen_image_2512_gguf(
    *,
    quant: str = "Q2_K",
    llm_quant: str = "Q2_K",
) -> StableDiffusionCppPreset:
    quant = _normalize_quant(quant) or "Q2_K"
    llm_quant = _normalize_quant(llm_quant) or "Q2_K"
    return StableDiffusionCppPreset(
        name="qwen-image-2512-gguf",
        description="Qwen-Image-2512 diffusion GGUF + Qwen2.5-VL 7B text encoder (stable-diffusion.cpp).",
        family="qwen",
        diffusion_repo_id="unsloth/Qwen-Image-2512-GGUF",
        diffusion_filename=f"qwen-image-2512-{quant}.gguf",
        vae_repo_id="Comfy-Org/Qwen-Image_ComfyUI",
        vae_filename="split_files/vae/qwen_image_vae.safetensors",
        llm_repo_id="unsloth/Qwen2.5-VL-7B-Instruct-GGUF",
        llm_filename=f"Qwen2.5-VL-7B-Instruct-{llm_quant}.gguf",
        llm_vision_repo_id="unsloth/Qwen2.5-VL-7B-Instruct-GGUF",
        llm_vision_filename="mmproj-F16.gguf",
        default_steps=20,
        default_cfg_scale=2.5,
        extra_args=(
            "--diffusion-fa",
            "--flow-shift",
            "3",
        ),
    )


_PRESET_BUILDERS: Dict[str, PresetBuilder] = {
    "flux1-schnell-gguf": _flux1_schnell_gguf,
    "qwen-image-2512-gguf": _qwen_image_2512_gguf,
    "sdxl-turbo": _sdxl_turbo_safetensors,
}


def register_stable_diffusion_cpp_preset(
    name: str,
    builder: PresetBuilder,
    *,
    overwrite: bool = True,
) -> None:
    """Register a custom stable-diffusion.cpp preset builder by name."""
    key = (name or "").strip().lower()
    if not key:
        raise ValueError("Preset name must be non-empty")
    if not overwrite and key in _preset_builders_lower():
        raise ValueError(f"Preset {name!r} is already registered")
    _PRESET_BUILDERS[key] = builder


def list_stable_diffusion_cpp_presets() -> List[str]:
    return sorted(_preset_builders_lower().keys())


def get_stable_diffusion_cpp_preset(
    name: str,
    *,
    quant: Optional[str] = None,
    llm_quant: Optional[str] = None,
) -> StableDiffusionCppPreset:
    key = (name or "").strip().lower()
    builders = _preset_builders_lower()
    if key not in builders:
        raise KeyError(
            f"Unknown preset {name!r}. Available: {', '.join(list_stable_diffusion_cpp_presets())}"
        )
    builder = builders[key]
    norm_quant = _normalize_quant(quant)
    norm_llm = _normalize_quant(llm_quant)
    kwargs: Dict[str, str] = {}
    if norm_quant is not None:
        kwargs["quant"] = norm_quant
    if norm_llm is not None:
        kwargs["llm_quant"] = norm_llm
    try:
        return builder(**kwargs)
    except TypeError:
        return builder()


def _preset_builders_lower() -> Dict[str, PresetBuilder]:
    return {k.lower(): v for k, v in _PRESET_BUILDERS.items()}


def _as_sequence(value: Sequence[str] | None) -> Tuple[str, ...]:
    return tuple(str(v) for v in (value or ()))
