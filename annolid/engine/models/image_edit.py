from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import List, Optional

from annolid.engine.registry import ModelPluginBase, register_model


@register_model
class ImageEditPlugin(ModelPluginBase):
    name = "image-edit"
    description = (
        "Model-agnostic image generation/editing via OpenCV (zero-ML inpaint/filters), "
        "Diffusers (any HF/local checkpoint), stable-diffusion.cpp, OpenAI-compatible HTTP APIs, or Pillow."
    )
    predict_help_sections = (
        (
            "Required inputs",
            (
                "--prompt",
                "--mode",
                "--init-img",
                "--mask",
                "--ref-image",
                "--list-backends",
                "--list-presets",
            ),
        ),
        (
            "Outputs and run location",
            (
                "--output",
                "--num-images",
            ),
        ),
        (
            "Generation and mask controls",
            (
                "--backend",
                "--width",
                "--height",
                "--steps",
                "--cfg-scale",
                "--seed",
                "--strength",
                "--negative-prompt",
                "--mask-dilate",
                "--mask-feather",
                "--preserve-unmasked",
            ),
        ),
        (
            "OpenCV (zero-ML) backend",
            (
                "--inpaint-method",
                "--inpaint-radius",
            ),
        ),
        (
            "Diffusers backend",
            (
                "--model-id",
                "--device",
                "--dtype",
                "--local-files-only",
                "--cpu-offload",
            ),
        ),
        (
            "OpenAI-compatible HTTP API backend",
            (
                "--api-base-url",
                "--api-model",
                "--api-key-env",
                "--api-timeout",
            ),
        ),
        (
            "stable-diffusion.cpp backend",
            (
                "--sd-cli",
                "--preset",
                "--model",
                "--quant",
                "--llm-quant",
                "--diffusion-model",
                "--vae",
                "--clip-l",
                "--clip-g",
                "--t5xxl",
                "--llm",
                "--llm-vision",
                "--extra-arg",
            ),
        ),
    )

    def add_predict_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--backend",
            choices=(
                "auto",
                "opencv",
                "diffusers",
                "sdcpp",
                "openai_compat",
                "pillow",
            ),
            default="auto",
            help=(
                "Execution backend (default: auto — selects diffusers/sdcpp/openai_compat "
                "when configured, otherwise zero-ML opencv)."
            ),
        )
        parser.add_argument(
            "--list-backends",
            action="store_true",
            help="Print available image-editing backends as JSON and exit.",
        )
        parser.add_argument(
            "--list-presets",
            action="store_true",
            help="Print available stable-diffusion.cpp presets as JSON and exit.",
        )
        parser.add_argument(
            "--mode",
            choices=("text_to_image", "image_to_image", "inpaint", "ref_image_edit"),
            default=None,
            help="Edit mode (default: inferred from provided inputs).",
        )
        parser.add_argument(
            "--prompt",
            default=None,
            help="Text prompt/instruction (required unless listing backends/presets).",
        )
        parser.add_argument("--negative-prompt", default="", help="Negative prompt.")
        parser.add_argument("--width", type=int, default=1024)
        parser.add_argument("--height", type=int, default=1024)
        parser.add_argument("--steps", type=int, default=20)
        parser.add_argument("--cfg-scale", type=float, default=5.0)
        parser.add_argument(
            "--seed",
            type=int,
            default=None,
            help="Random seed; omit for random.",
        )
        parser.add_argument(
            "--strength",
            type=float,
            default=0.75,
            help="Strength for img2img/inpaint/color-transfer (0.0-1.0, default: 0.75).",
        )
        parser.add_argument(
            "--num-images",
            type=int,
            default=1,
            help="Number of images to generate (default: 1).",
        )
        parser.add_argument(
            "--output",
            default="output.png",
            help="Output image path (default: output.png). For multiple images, a suffix is added automatically.",
        )

        parser.add_argument(
            "--init-img",
            default=None,
            help="Init image path for img2img/inpaint/ref_image_edit.",
        )
        parser.add_argument(
            "--mask",
            default=None,
            help="Mask image path for inpaint (white = edit).",
        )
        parser.add_argument(
            "--mask-dilate",
            type=int,
            default=0,
            help="Dilate inpaint mask by N pixels before editing (default: 0).",
        )
        parser.add_argument(
            "--mask-feather",
            type=int,
            default=0,
            help="Feather inpaint mask edges with Gaussian radius N px (default: 0).",
        )
        parser.add_argument(
            "--preserve-unmasked",
            action="store_true",
            help="Composite inpaint outputs strictly inside the mask to preserve outside pixels.",
        )
        parser.add_argument(
            "--ref-image",
            action="append",
            default=[],
            help="Reference image path (repeatable) for ref_image_edit.",
        )

        # OpenCV (zero-ML)
        parser.add_argument(
            "--inpaint-method",
            choices=("telea", "ns"),
            default="telea",
            help="OpenCV inpainting algorithm: telea or ns (Navier-Stokes).",
        )
        parser.add_argument(
            "--inpaint-radius",
            type=float,
            default=5.0,
            help="OpenCV inpainting neighborhood radius in pixels (default: 5.0).",
        )

        # Diffusers (model-agnostic)
        parser.add_argument(
            "--model-id",
            default=None,
            help=(
                "Any Hugging Face model id, local Diffusers folder, or single-file "
                ".safetensors/.ckpt path (or set ANNOLID_IMAGE_EDIT_MODEL_ID)."
            ),
        )
        parser.add_argument(
            "--device",
            default="auto",
            help="Diffusers device: auto|cpu|cuda|mps (default: auto).",
        )
        parser.add_argument(
            "--dtype",
            default="auto",
            help="Diffusers dtype: auto|float32|float16|bfloat16 (default: auto).",
        )
        parser.add_argument(
            "--local-files-only",
            action="store_true",
            help="Do not download weights from the Hugging Face Hub.",
        )
        parser.add_argument(
            "--cpu-offload",
            action="store_true",
            help="Enable Diffusers model CPU offloading on CUDA for low-VRAM GPUs.",
        )

        # OpenAI-compatible HTTP API
        parser.add_argument(
            "--api-base-url",
            default="https://api.openai.com/v1",
            help="Base URL for OpenAI-compatible Images API (default: https://api.openai.com/v1).",
        )
        parser.add_argument(
            "--api-model",
            default=None,
            help="Model name for the OpenAI-compatible API endpoint (or set ANNOLID_IMAGE_EDIT_API_MODEL).",
        )
        parser.add_argument(
            "--api-key-env",
            default="OPENAI_API_KEY",
            help="Environment variable holding the API key (default: OPENAI_API_KEY).",
        )
        parser.add_argument(
            "--api-timeout",
            type=float,
            default=120.0,
            help="HTTP timeout in seconds for API requests (default: 120).",
        )

        # stable-diffusion.cpp
        parser.add_argument(
            "--sd-cli",
            default=None,
            help="Path to stable-diffusion.cpp `sd-cli` binary (defaults to PATH discovery).",
        )
        parser.add_argument(
            "--preset",
            default=None,
            help="stable-diffusion.cpp preset name (use --list-presets to inspect).",
        )
        parser.add_argument(
            "--model",
            default=None,
            help="Path to monolithic checkpoint (.safetensors/.gguf) for sdcpp backend.",
        )
        parser.add_argument(
            "--quant",
            default=None,
            help="Preset diffusion quantization (e.g. Q4_K_M) where supported.",
        )
        parser.add_argument(
            "--llm-quant",
            default=None,
            help="Preset text-encoder quantization (e.g. Q8_0) where supported.",
        )
        parser.add_argument(
            "--diffusion-model",
            default=None,
            help="Path to split diffusion model (GGUF/safetensors) for sdcpp backend.",
        )
        parser.add_argument(
            "--vae",
            default=None,
            help="Path to VAE weights for sdcpp backend.",
        )
        parser.add_argument(
            "--clip-l",
            default=None,
            help="Path to CLIP-L text encoder for sdcpp backend (FLUX/SD3/SDXL).",
        )
        parser.add_argument(
            "--clip-g",
            default=None,
            help="Path to CLIP-G text encoder for sdcpp backend (SD3/SDXL).",
        )
        parser.add_argument(
            "--t5xxl",
            default=None,
            help="Path to T5-XXL text encoder for sdcpp backend (FLUX/SD3).",
        )
        parser.add_argument(
            "--llm",
            default=None,
            help="Path to LLM text encoder for sdcpp backend (optional).",
        )
        parser.add_argument(
            "--llm-vision",
            default=None,
            help="Path to LLM vision encoder for sdcpp backend (optional).",
        )
        parser.add_argument(
            "--extra-arg",
            action="append",
            default=[],
            help="Extra sd-cli argument (repeatable).",
        )

    def predict(self, args: argparse.Namespace) -> int:
        from annolid.image_editing.factory import (
            StableDiffusionCppPresetConfig,
            create_backend,
            list_backends,
            resolve_auto_backend,
        )
        from annolid.image_editing.presets import (
            get_stable_diffusion_cpp_preset,
            list_stable_diffusion_cpp_presets,
        )

        if getattr(args, "list_backends", False):
            print(json.dumps({"backends": list_backends()}, indent=2))
            return 0
        if getattr(args, "list_presets", False):
            presets = []
            for name in list_stable_diffusion_cpp_presets():
                p = get_stable_diffusion_cpp_preset(name)
                presets.append(
                    {
                        "name": p.name,
                        "family": p.family,
                        "description": p.description,
                    }
                )
            print(json.dumps({"presets": presets}, indent=2))
            return 0

        if not (getattr(args, "prompt", None) or "").strip():
            print("Error: --prompt is required.", file=sys.stderr)
            return 2

        preset_cfg = None
        if args.preset:
            available = list_stable_diffusion_cpp_presets()
            if str(args.preset).strip().lower() not in available:
                raise ValueError(
                    f"Unknown --preset {args.preset!r}. Available: {', '.join(available)}"
                )
            preset_cfg = StableDiffusionCppPresetConfig(
                name=str(args.preset),
                quant=(str(args.quant) if args.quant else None),
                llm_quant=(str(args.llm_quant) if args.llm_quant else None),
            )

        requested_backend = str(args.backend).strip().lower()
        effective_backend = (
            resolve_auto_backend(
                diffusers_model_id=args.model_id,
                sd_cli_path=args.sd_cli,
                sdcpp_model_path=getattr(args, "model", None),
                sdcpp_diffusion_model_path=args.diffusion_model,
                sdcpp_preset=preset_cfg,
                api_model=getattr(args, "api_model", None),
                api_base_url=getattr(args, "api_base_url", None),
                api_key_env=getattr(args, "api_key_env", "OPENAI_API_KEY"),
            )
            if requested_backend == "auto"
            else requested_backend
        )

        if effective_backend == "diffusers":
            from annolid.infrastructure.capabilities import ensure_capability

            ensure_capability(
                "image_editing",
                reason="annolid-run predict image-edit --backend diffusers",
            )

        from PIL import Image

        from annolid.image_editing.errors import ImageEditingError
        from annolid.image_editing.types import ImageEditRequest

        mode = args.mode
        if not mode:
            if args.ref_image:
                mode = "ref_image_edit"
            elif args.mask:
                mode = "inpaint"
            elif args.init_img:
                mode = "image_to_image"
            else:
                mode = "text_to_image"

        init_image = (
            _load_pil_image(args.init_img, mode="RGB") if args.init_img else None
        )
        mask_image = _load_pil_image(args.mask, mode="L") if args.mask else None
        ref_images: Optional[List[Image.Image]] = None
        if args.ref_image:
            ref_images = [_load_pil_image(p, mode="RGB") for p in args.ref_image]

        try:
            request = ImageEditRequest(
                mode=mode,
                prompt=str(args.prompt),
                negative_prompt=str(args.negative_prompt or ""),
                width=int(args.width),
                height=int(args.height),
                steps=int(args.steps),
                cfg_scale=float(args.cfg_scale),
                seed=(int(args.seed) if args.seed is not None else None),
                strength=float(args.strength),
                init_image=init_image,
                mask_image=mask_image,
                ref_images=ref_images,
                num_images=int(args.num_images),
                mask_dilate=int(getattr(args, "mask_dilate", 0) or 0),
                mask_feather=int(getattr(args, "mask_feather", 0) or 0),
                preserve_unmasked=bool(getattr(args, "preserve_unmasked", False)),
            )

            backend = create_backend(
                effective_backend,
                diffusers_model_id=(str(args.model_id) if args.model_id else None),
                diffusers_device=str(args.device),
                diffusers_dtype=str(args.dtype),
                diffusers_local_files_only=bool(args.local_files_only),
                diffusers_cpu_offload=bool(getattr(args, "cpu_offload", False)),
                sd_cli_path=(str(args.sd_cli) if args.sd_cli else None),
                sdcpp_model_path=(
                    str(args.model) if getattr(args, "model", None) else None
                ),
                sdcpp_diffusion_model_path=(
                    str(args.diffusion_model) if args.diffusion_model else None
                ),
                sdcpp_vae_path=(str(args.vae) if args.vae else None),
                sdcpp_clip_l_path=(
                    str(args.clip_l) if getattr(args, "clip_l", None) else None
                ),
                sdcpp_clip_g_path=(
                    str(args.clip_g) if getattr(args, "clip_g", None) else None
                ),
                sdcpp_t5xxl_path=(
                    str(args.t5xxl) if getattr(args, "t5xxl", None) else None
                ),
                sdcpp_llm_path=(str(args.llm) if args.llm else None),
                sdcpp_llm_vision_path=(
                    str(args.llm_vision) if args.llm_vision else None
                ),
                sdcpp_preset=preset_cfg,
                sdcpp_local_files_only=bool(args.local_files_only),
                sdcpp_extra_args=tuple(args.extra_arg or ()),
                api_model=(
                    str(args.api_model) if getattr(args, "api_model", None) else None
                ),
                api_base_url=str(
                    getattr(args, "api_base_url", "https://api.openai.com/v1")
                ),
                api_key_env=str(getattr(args, "api_key_env", "OPENAI_API_KEY")),
                api_timeout_s=float(getattr(args, "api_timeout", 120.0)),
                opencv_inpaint_method=str(getattr(args, "inpaint_method", "telea")),
                opencv_inpaint_radius=float(getattr(args, "inpaint_radius", 5.0)),
            )

            result = backend.run(request)
        except (ImageEditingError, ValueError, FileNotFoundError) as exc:
            print(str(exc), file=sys.stderr)
            return 1

        out_paths = _save_images(
            result.images,
            output=Path(str(args.output)).expanduser().resolve(),
        )
        summary = {
            "backend": getattr(backend, "name", effective_backend),
            "mode": mode,
            "outputs": [str(p) for p in out_paths],
            "meta": dict(getattr(result, "meta", {}) or {}),
        }
        print(json.dumps(summary, indent=2))
        return 0


def _load_pil_image(path: str, *, mode: str):
    from PIL import Image

    with Image.open(path) as im:
        return im.convert(mode).copy()


def _save_image_atomic(image, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    suffix = dest.suffix or ".png"
    tmp_path = dest.with_name(f".{dest.name}.{os.getpid()}.tmp{suffix}")
    try:
        image.save(tmp_path)
        os.replace(tmp_path, dest)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _save_images(images, *, output: Path) -> List[Path]:
    output.parent.mkdir(parents=True, exist_ok=True)
    if len(images) == 1:
        _save_image_atomic(images[0], output)
        return [output]

    stem = output.stem
    suffix = output.suffix or ".png"
    out_paths: List[Path] = []
    for idx, img in enumerate(images):
        path = output.with_name(f"{stem}_{idx:03d}{suffix}")
        _save_image_atomic(img, path)
        out_paths.append(path)
    return out_paths
