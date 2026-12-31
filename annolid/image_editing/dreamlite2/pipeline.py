# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DreamLite2 Base and Mobile T2I / Edit / Compose pipelines."""

from __future__ import annotations

from collections import OrderedDict
import json
import logging
from pathlib import Path
from typing import Any

from PIL import Image
import torch

from annolid.image_editing.errors import EditCancelledError

from .pipeline_common import (
    VAE_SCALE_FACTOR,
    CancelCheck,
    StepCallback,
    build_scheduler,
    encode_edit_prompts,
    encode_prompts,
    encode_reference_images,
    load_model_config,
    load_qwen,
    load_transformer,
    sample,
    sample_edit,
    select_image_buckets,
    validate_device_backend,
)
from .taef2 import load_taef2

logger = logging.getLogger(__name__)


def _read_vae_config(vae_dir: Path) -> tuple[float, float, int]:
    scaling_factor = 1.137
    shift_factor = 0.0
    latent_channels = 32
    cfg_path = vae_dir / "config.json"
    if cfg_path.is_file():
        try:
            payload = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                scaling_factor = float(payload.get("scaling_factor", scaling_factor))
                shift_factor = float(payload.get("shift_factor", shift_factor))
                latent_channels = int(payload.get("latent_channels", latent_channels))
        except (OSError, ValueError, TypeError):
            logger.debug(
                "Could not parse DreamLite2 VAE config at %s; using defaults",
                cfg_path,
                exc_info=True,
            )
    return scaling_factor, shift_factor, latent_channels


class DreamLite2Pipeline:
    """DreamLite2 Base pipeline (20 steps, T2I CFG + 3-branch Edit/Compose dual-CFG)."""

    default_num_inference_steps: int = 20
    default_guidance_scale: float = 7.5
    default_text_guidance_scale: float = 4.0
    default_image_guidance_scale: float = 1.5
    cfg_free: bool = False

    def __init__(
        self,
        *,
        checkpoint: str | Path,
        qwen_path: str | Path | None = None,
        taef2_path: str | Path | None = None,
        model_config: str | Path | None = None,
        dtype: torch.dtype = torch.bfloat16,
        vae_scaling_factor: float | None = None,
        vae_shift_factor: float | None = None,
        local_files_only: bool = True,
    ) -> None:
        checkpoint_path = Path(checkpoint).expanduser().resolve()
        filename = "diffusion_pytorch_model.safetensors"
        tokenizer_path: Path | None = None
        scheduler_dir: Path | None = None
        vae_dir: Path | None = None

        if (checkpoint_path / "transformer").is_dir():
            model_dir = checkpoint_path
            checkpoint_path = model_dir / "transformer" / filename
            if qwen_path is None:
                qwen_path = model_dir / "text_encoder"
                tokenizer_path = model_dir / "tokenizer"
            if taef2_path is None:
                vae_dir = model_dir / "vae"
                taef2_path = vae_dir / filename
            scheduler_candidate = model_dir / "scheduler"
            if scheduler_candidate.is_dir():
                scheduler_dir = scheduler_candidate
        elif checkpoint_path.is_dir():
            checkpoint_path /= filename
        elif checkpoint_path.is_file() and checkpoint_path.name != filename:
            raise ValueError(f"Checkpoint file must be named {filename}")

        if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty weight file: {checkpoint_path}")
        if qwen_path is None or taef2_path is None:
            raise ValueError(
                "Provide qwen_path and taef2_path for a standalone transformer checkpoint"
            )

        if model_config is None:
            model_config = checkpoint_path.with_name("config.json")
        config, _ = load_model_config(model_config)

        default_scale, default_shift, latent_channels = _read_vae_config(
            vae_dir if vae_dir is not None else Path(taef2_path).parent
        )
        resolved_scale = (
            default_scale if vae_scaling_factor is None else float(vae_scaling_factor)
        )
        resolved_shift = (
            default_shift if vae_shift_factor is None else float(vae_shift_factor)
        )

        with torch.inference_mode():
            self.tokenizer, self.text_encoder = load_qwen(
                str(qwen_path),
                "cpu",
                dtype,
                local_files_only=local_files_only,
                tokenizer_path=tokenizer_path,
            )
            caption_channels = int(config.get("caption_channels", -1))
            qwen_hidden_size = int(
                self.text_encoder.config.get_text_config().hidden_size
            )
            if qwen_hidden_size != caption_channels:
                raise RuntimeError(
                    "Qwen hidden size and DreamLite2 caption_channels differ: "
                    f"{qwen_hidden_size} != {caption_channels}"
                )

            self.transformer = load_transformer(checkpoint_path, config, "cpu", dtype)
            self.vae = load_taef2(
                str(taef2_path),
                scaling_factor=resolved_scale,
                shift_factor=resolved_shift,
                latent_channels=latent_channels,
            ).to(device="cpu", dtype=dtype)
            self.vae.requires_grad_(False).eval()

        self.scheduler = build_scheduler(scheduler_dir)
        self.dtype = dtype
        self.device = "cpu"
        self.negative_embeds: torch.Tensor | None = None
        self.negative_mask: torch.Tensor | None = None
        self._negative_prompt_cached: str | None = None
        self._prompt_cache: OrderedDict[tuple, tuple[torch.Tensor, torch.Tensor]] = (
            OrderedDict()
        )
        self._ready = False

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | Path,
        *,
        qwen_path: str | Path | None = None,
        taef2_path: str | Path | None = None,
        model_config: str | Path | None = None,
        torch_dtype: torch.dtype | None = None,
        dtype: torch.dtype | None = None,
        revision: str | None = None,
        token: str | None = None,
        local_files_only: bool = False,
        **kwargs: Any,
    ) -> DreamLite2Pipeline:
        """Load a local DreamLite2 bundle or Hugging Face ``ByteDance/DreamLite2`` repo."""
        resolved_dtype = (
            dtype
            if dtype is not None
            else (torch_dtype if torch_dtype is not None else torch.bfloat16)
        )
        checkpoint_path: str | Path = checkpoint
        if qwen_path is None and taef2_path is None:
            candidate = Path(checkpoint).expanduser()
            if not candidate.exists() or not (candidate / "transformer").is_dir():
                from annolid.image_editing.hub import resolve_dreamlite2_model_dir

                default_variant = "mobile" if cls.cfg_free else "base"
                bundle_dir, _spec = resolve_dreamlite2_model_dir(
                    str(checkpoint),
                    variant=default_variant,
                    revision=revision,
                    local_files_only=bool(local_files_only),
                    token=token,
                )
                checkpoint_path = bundle_dir

        return cls(
            checkpoint=checkpoint_path,
            model_config=model_config,
            qwen_path=qwen_path,
            taef2_path=taef2_path,
            dtype=resolved_dtype,
            local_files_only=True,
            **kwargs,
        )

    def to(self, device: str) -> DreamLite2Pipeline:
        """Move all inference components to ``device`` and prepare CFG embeddings."""
        resolved_device = validate_device_backend(device)
        with torch.inference_mode():
            self.text_encoder = (
                self.text_encoder.to(resolved_device).requires_grad_(False).eval()
            )
            self.transformer = (
                self.transformer.to(resolved_device).requires_grad_(False).eval()
            )
            self.vae = self.vae.to(resolved_device).requires_grad_(False).eval()
            self.device = resolved_device
            if not self.cfg_free:
                self.negative_embeds, self.negative_mask = encode_prompts(
                    [""],
                    self.tokenizer,
                    self.text_encoder,
                    self.device,
                    self.dtype,
                )
                self._negative_prompt_cached = ""
            else:
                self.negative_embeds = None
                self.negative_mask = None
                self._negative_prompt_cached = None
        self._ready = True
        return self

    def unload(self) -> None:
        """Move components to CPU and drop cached negative tensors."""
        for attr in ("text_encoder", "transformer", "vae"):
            component = getattr(self, attr, None)
            if component is not None:
                try:
                    component.to("cpu")
                except (RuntimeError, OSError, AttributeError):
                    logger.debug(
                        "Failed moving DreamLite2 %s to CPU during unload",
                        attr,
                        exc_info=True,
                    )
        self.negative_embeds = None
        self.negative_mask = None
        self._negative_prompt_cached = None
        self._prompt_cache.clear()
        self._ready = False

    def resolve_num_inference_steps(self, num_inference_steps: int | None) -> int:
        if num_inference_steps is None:
            return self.default_num_inference_steps
        return int(num_inference_steps)

    def _encode_prompts_cached(
        self, prompts: list[str], *, edit_mode: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (bool(edit_mode), self.device, str(self.dtype), tuple(prompts))
        cached = self._prompt_cache.get(key)
        if cached is not None:
            self._prompt_cache.move_to_end(key)
            return cached
        encoder_fn = encode_edit_prompts if edit_mode else encode_prompts
        embeds, mask = encoder_fn(
            prompts,
            self.tokenizer,
            self.text_encoder,
            self.device,
            self.dtype,
        )
        self._prompt_cache[key] = (embeds, mask)
        while len(self._prompt_cache) > 16:
            self._prompt_cache.popitem(last=False)
        return embeds, mask

    def _get_t2i_negative_condition(
        self, negative_prompt: str
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.cfg_free:
            return None, None
        cleaned = (negative_prompt or "").strip()
        if (
            self.negative_embeds is not None
            and self.negative_mask is not None
            and self._negative_prompt_cached == cleaned
        ):
            return self.negative_embeds, self.negative_mask
        neg_embeds, neg_mask = self._encode_prompts_cached([cleaned], edit_mode=False)
        if cleaned == "":
            self.negative_embeds = neg_embeds
            self.negative_mask = neg_mask
            self._negative_prompt_cached = ""
        return neg_embeds, neg_mask

    def __call__(
        self,
        *,
        prompt: str,
        generator: torch.Generator | None = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        output: str = "images",
        image: Any | None = None,
        reference_images: list[Any] | tuple[Any, ...] | None = None,
        negative_prompt: str = "",
        text_guidance_scale: float | None = None,
        image_guidance_scale: float | None = None,
        cancel_check: CancelCheck | None = None,
        step_callback: StepCallback | None = None,
    ) -> list[Image.Image]:
        """Generate T2I, or Edit/Compose when ``image`` is provided."""
        steps = self.resolve_num_inference_steps(num_inference_steps)
        if self.cfg_free:
            resolved_guidance = 1.0
        elif guidance_scale is None:
            resolved_guidance = self.default_guidance_scale
        else:
            resolved_guidance = float(guidance_scale)

        if image is not None:
            references = [image]
            references.extend(list(reference_images or ()))
            return self.edit(
                prompt=prompt,
                images=references,
                generator=generator,
                height=height,
                width=width,
                num_inference_steps=steps,
                text_guidance_scale=text_guidance_scale,
                image_guidance_scale=(
                    self.default_image_guidance_scale
                    if image_guidance_scale is None
                    else float(image_guidance_scale)
                ),
                negative_prompt=negative_prompt,
                output=output,
                cancel_check=cancel_check,
                step_callback=step_callback,
            )

        if reference_images:
            raise ValueError("reference_images requires a base image")
        height = 1024 if height is None else int(height)
        width = 1024 if width is None else int(width)
        if output != "images":
            raise ValueError("Only output='images' is supported")
        if not self._ready:
            raise RuntimeError("Call pipe.to(...) before inference")
        if height <= 0 or width <= 0 or height % 32 or width % 32:
            raise ValueError("height and width must be positive multiples of 32")
        if steps <= 0:
            raise ValueError("num_inference_steps must be positive")

        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise ValueError("prompt must not be empty")
        if cancel_check is not None and cancel_check():
            raise EditCancelledError("DreamLite2 generation cancelled.")

        seed = 0 if generator is None else int(generator.initial_seed())
        prompt_embeds, prompt_mask = self._encode_prompts_cached(
            [cleaned_prompt], edit_mode=False
        )
        neg_embeds, neg_mask = (
            self._get_t2i_negative_condition(negative_prompt)
            if resolved_guidance > 1.0
            else (None, None)
        )
        return sample(
            self.transformer,
            self.vae,
            self.scheduler,
            prompt_embeds,
            prompt_mask,
            neg_embeds,
            neg_mask,
            height=height,
            width=width,
            num_steps=steps,
            guidance_scale=resolved_guidance,
            seed=seed,
            device=self.device,
            dtype=self.dtype,
            vae_scale_factor=VAE_SCALE_FACTOR,
            cancel_check=cancel_check,
            step_callback=step_callback,
        )

    def edit(
        self,
        *,
        prompt: str,
        images: list[Any] | tuple[Any, ...],
        generator: torch.Generator | None = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int | None = None,
        text_guidance_scale: float | None = None,
        image_guidance_scale: float = 1.5,
        negative_prompt: str = "",
        output: str = "images",
        cancel_check: CancelCheck | None = None,
        step_callback: StepCallback | None = None,
    ) -> list[Image.Image]:
        """Edit or compose images at the nearest built-in DreamLite2 bucket."""
        if not self._ready:
            raise RuntimeError("Call pipe.to(...) before inference")
        if output != "images":
            raise ValueError("Only output='images' is supported")
        steps = self.resolve_num_inference_steps(num_inference_steps)
        if steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        resolved_text_cfg = (
            self.default_text_guidance_scale
            if text_guidance_scale is None
            else float(text_guidance_scale)
        )
        resolved_image_cfg = float(image_guidance_scale)
        if resolved_text_cfg < 0 or resolved_image_cfg < 0:
            raise ValueError("Edit guidance scales must be non-negative")

        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise ValueError("Edit prompt must not be empty")
        ordered_images = list(images)
        if not ordered_images:
            raise ValueError("Edit requires a base image")
        if any(not isinstance(item, Image.Image) for item in ordered_images):
            raise TypeError("Edit images must be PIL.Image.Image instances")
        if cancel_check is not None and cancel_check():
            raise EditCancelledError("DreamLite2 editing cancelled.")

        task = "edit" if len(ordered_images) == 1 else "compose"
        target_bucket, reference_buckets = select_image_buckets(
            task,
            [item.size for item in ordered_images],
            height=height,
            width=width,
        )
        target_h, target_w = target_bucket
        prompt_embeds, prompt_mask = self._encode_prompts_cached(
            [cleaned_prompt]
            if self.cfg_free
            else [negative_prompt, negative_prompt, cleaned_prompt],
            edit_mode=True,
        )
        if cancel_check is not None and cancel_check():
            raise EditCancelledError("DreamLite2 editing cancelled.")

        references = encode_reference_images(
            ordered_images,
            self.vae,
            height=target_h,
            width=target_w,
            device=self.device,
            dtype=self.dtype,
            buckets=reference_buckets,
        )
        seed = 0 if generator is None else int(generator.initial_seed())
        return sample_edit(
            self.transformer,
            self.vae,
            self.scheduler,
            prompt_embeds,
            prompt_mask,
            references,
            height=target_h,
            width=target_w,
            num_steps=steps,
            text_guidance_scale=resolved_text_cfg,
            image_guidance_scale=resolved_image_cfg,
            seed=seed,
            device=self.device,
            dtype=self.dtype,
            vae_scale_factor=VAE_SCALE_FACTOR,
            cfg_free=self.cfg_free,
            cancel_check=cancel_check,
            step_callback=step_callback,
        )


class DreamLite2MobilePipeline(DreamLite2Pipeline):
    """Distilled 4-step CFG-free DreamLite2 Mobile pipeline."""

    default_num_inference_steps: int = 4
    default_guidance_scale: float = 1.0
    default_text_guidance_scale: float = 1.0
    default_image_guidance_scale: float = 1.0
    cfg_free: bool = True


__all__ = ["DreamLite2MobilePipeline", "DreamLite2Pipeline"]
