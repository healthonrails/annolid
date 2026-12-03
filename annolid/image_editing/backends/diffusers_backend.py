from __future__ import annotations

import contextlib
import gc
import logging
from pathlib import Path
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image

from annolid.image_editing.backends.base import ImageEditingBackend, filter_kwargs
from annolid.image_editing.errors import BackendNotAvailableError, ImageEditingError
from annolid.image_editing.mask_utils import (
    align_size_to_multiple,
    composite_inpaint_result,
    prepare_edit_mask,
)
from annolid.image_editing.types import ImageEditMode, ImageEditRequest, ImageEditResult

logger = logging.getLogger(__name__)


class EditCancelledError(ImageEditingError):
    """Raised when a Diffusers image editing run is cooperatively cancelled."""


def _resolve_device(device: str) -> str:
    device = (device or "auto").strip().lower()
    if device != "auto":
        return device
    try:
        import torch
    except Exception:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_dtype(dtype: str, *, device: str) -> str:
    dtype = (dtype or "auto").strip().lower()
    if dtype != "auto":
        return dtype
    if device.startswith("cuda"):
        try:
            import torch

            if (
                hasattr(torch.cuda, "is_bf16_supported")
                and torch.cuda.is_bf16_supported()
            ):
                return "bfloat16"
        except (ImportError, RuntimeError, OSError, AttributeError):
            logger.debug(
                "Failed probing CUDA bf16 support; falling back to float16",
                exc_info=True,
            )
        return "float16"
    if device == "mps":
        return "float16"
    return "float32"


def _torch_dtype(dtype: str):
    import torch

    dtype = (dtype or "float32").strip().lower()
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if dtype not in mapping:
        raise ValueError(
            f"Unsupported dtype {dtype!r}. Choose from: {', '.join(sorted(mapping))}"
        )
    return mapping[dtype]


def _pipeline_classes_for_mode(diffusers_mod: Any, mode: ImageEditMode) -> List[Any]:
    """Return ordered Diffusers pipeline loaders best suited to ``mode``."""
    auto_t2i = getattr(diffusers_mod, "AutoPipelineForText2Image", None)
    auto_i2i = getattr(diffusers_mod, "AutoPipelineForImage2Image", None)
    auto_inpaint = getattr(diffusers_mod, "AutoPipelineForInpainting", None)
    generic = getattr(diffusers_mod, "DiffusionPipeline", None)

    if mode == "inpaint":
        ordered = [auto_inpaint, generic, auto_i2i]
    elif mode == "image_to_image":
        ordered = [auto_i2i, generic]
    elif mode == "ref_image_edit":
        ordered = [generic, auto_i2i]
    else:
        ordered = [auto_t2i, generic]

    result: List[Any] = []
    for cls in ordered:
        if cls is not None and cls not in result:
            result.append(cls)
    return result


def _is_single_file_checkpoint(model_id: str) -> bool:
    p = Path(model_id).expanduser()
    return p.is_file() and p.suffix.lower() in {".safetensors", ".ckpt", ".pt", ".bin"}


@dataclass
class DiffusersBackend(ImageEditingBackend):
    """Model-agnostic Diffusers backend supporting T2I, img2img, inpaint, and ref-edit."""

    model_id: str
    device: str = "auto"
    dtype: str = "auto"
    local_files_only: bool = False
    cpu_offload: bool = False
    loader_kwargs: Dict[str, Any] = field(default_factory=dict)
    extra_kwargs: Dict[str, Any] = field(default_factory=dict)

    name: str = "diffusers"

    _pipe: Any = field(default=None, init=False, repr=False)
    _pipes: Dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    _cancel_requested: bool = field(default=False, init=False, repr=False)

    def cancel(self) -> None:
        self._cancel_requested = True

    def unload(self) -> None:
        with self._lock:
            self._pipes.clear()
            self._pipe = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
                and hasattr(torch, "mps")
                and hasattr(torch.mps, "empty_cache")
            ):
                torch.mps.empty_cache()
        except (ImportError, RuntimeError, OSError, AttributeError):
            logger.debug(
                "Failed releasing accelerator cache during Diffusers unload",
                exc_info=True,
            )

    def run(self, request: ImageEditRequest) -> ImageEditResult:
        self._cancel_requested = False
        pipe = self._get_pipe(request.mode)
        if callable(pipe):
            call = pipe
        else:
            pipe_dict = vars(pipe) if hasattr(pipe, "__dict__") else {}
            instance_call = pipe_dict.get("__call__")
            if callable(instance_call):
                call = instance_call
            else:
                raise ImageEditingError(
                    f"Diffusers pipeline {type(pipe).__name__!r} is not callable."
                )

        try:
            import torch
        except ImportError:
            torch = None  # type: ignore[assignment]

        device = _resolve_device(self.device)
        dtype = _resolve_dtype(self.dtype, device=device)

        generator = None
        if request.seed is not None and torch is not None:
            gen_device = (
                device if device.startswith("cuda") and not self.cpu_offload else "cpu"
            )
            gens = [
                torch.Generator(device=gen_device).manual_seed(int(request.seed) + i)
                for i in range(int(request.num_images))
            ]
            generator = gens[0] if len(gens) == 1 else gens

        if self._cancel_requested:
            raise EditCancelledError("Diffusers generation cancelled.")

        scale_factor = int(getattr(pipe, "vae_scale_factor", 8) or 8)
        if scale_factor < 1 or scale_factor > 64:
            scale_factor = 8
        aligned_w, aligned_h = align_size_to_multiple(
            int(request.width), int(request.height), multiple=scale_factor
        )

        kwargs: Dict[str, Any] = {
            "prompt": request.prompt,
            "height": aligned_h,
            "width": aligned_w,
            "num_inference_steps": int(request.steps),
            "guidance_scale": float(request.cfg_scale),
            "generator": generator,
            "num_images_per_prompt": int(request.num_images),
        }
        if request.negative_prompt:
            kwargs["negative_prompt"] = request.negative_prompt

        prepared_mask: Optional[Image.Image] = None
        init_rgb: Optional[Image.Image] = None

        if request.mode == "ref_image_edit" and request.ref_images:
            refs = [img.convert("RGB") for img in request.ref_images]
            kwargs["image"] = refs[0] if len(refs) == 1 else refs
            kwargs["ref_images"] = refs
        elif request.init_image is not None:
            init_rgb = request.init_image.convert("RGB")
            work_w, work_h = align_size_to_multiple(
                init_rgb.width, init_rgb.height, multiple=scale_factor
            )
            work_init = (
                init_rgb
                if init_rgb.size == (work_w, work_h)
                else init_rgb.resize((work_w, work_h), Image.Resampling.LANCZOS)
            )
            kwargs["image"] = work_init
            kwargs["width"] = work_w
            kwargs["height"] = work_h
            if request.mode in ("image_to_image", "inpaint"):
                kwargs["strength"] = float(request.strength)

        if request.mask_image is not None:
            orig_sz = init_rgb.size if init_rgb is not None else (aligned_w, aligned_h)
            prepared_mask = prepare_edit_mask(
                request.mask_image,
                orig_sz,
                dilate_px=request.mask_dilate,
                feather_px=request.mask_feather,
            )
            work_mask_sz = (int(kwargs["width"]), int(kwargs["height"]))
            work_mask = (
                prepared_mask
                if prepared_mask.size == work_mask_sz
                else prepared_mask.resize(work_mask_sz, Image.Resampling.BILINEAR)
            )
            kwargs["mask_image"] = work_mask

        # Cooperative step-level cancellation for modern Diffusers pipelines.
        def _step_callback(pipeline_obj, _step, _timestep, callback_kwargs):
            if self._cancel_requested:
                setattr(pipeline_obj, "_interrupt", True)
                raise EditCancelledError("Diffusers generation cancelled.")
            return callback_kwargs

        kwargs["callback_on_step_end"] = _step_callback

        if self.extra_kwargs:
            kwargs.update(self.extra_kwargs)

        call_kwargs = filter_kwargs(call, kwargs)

        infer_ctx = (
            torch.inference_mode()
            if torch is not None and hasattr(torch, "inference_mode")
            else contextlib.nullcontext()
        )
        try:
            with infer_ctx:
                out = call(**call_kwargs)
        except EditCancelledError:
            raise
        except TypeError as exc:
            raise ImageEditingError(
                f"Diffusers pipeline did not accept provided arguments: {exc}"
            ) from exc
        except Exception as exc:
            if self._cancel_requested:
                raise EditCancelledError("Diffusers generation cancelled.") from exc
            if "out of memory" in str(exc).lower():
                if torch is not None and hasattr(torch, "cuda"):
                    try:
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except (RuntimeError, OSError, AttributeError):
                        logger.debug(
                            "Failed clearing CUDA cache after Diffusers OOM",
                            exc_info=True,
                        )
                raise ImageEditingError(
                    "Diffusers ran out of GPU memory. Try enabling --cpu-offload "
                    "(or CPU offload in the dock), reducing image dimensions, or choosing a smaller model."
                ) from exc
            raise ImageEditingError(f"Diffusers inference failed: {exc}") from exc

        if self._cancel_requested:
            raise EditCancelledError("Diffusers generation cancelled.")

        images: Optional[Sequence[Image.Image]] = None
        if hasattr(out, "images"):
            images = out.images
        elif isinstance(out, dict) and "images" in out:
            images = out["images"]
        if not images:
            raise ImageEditingError(
                "Diffusers pipeline returned no images (unexpected output format)."
            )

        out_images = [img.convert("RGB") for img in images]
        if init_rgb is not None and request.mode in ("image_to_image", "inpaint"):
            out_images = [
                img
                if img.size == init_rgb.size
                else img.resize(init_rgb.size, Image.Resampling.LANCZOS)
                for img in out_images
            ]
        if (
            request.mode == "inpaint"
            and request.preserve_unmasked
            and init_rgb is not None
            and prepared_mask is not None
        ):
            out_images = [
                composite_inpaint_result(init_rgb, img, prepared_mask)
                for img in out_images
            ]

        return ImageEditResult(
            images=out_images,
            meta={
                "backend": self.name,
                "model_id": self.model_id,
                "mode": request.mode,
                "pipeline_class": type(pipe).__name__,
                "device": device,
                "dtype": dtype,
            },
        )

    def _get_pipe(self, mode: ImageEditMode = "text_to_image"):
        with self._lock:
            cached = self._pipes.get(mode)
            if cached is not None:
                return cached
            # Honor pre-injected self._pipe (e.g. unit tests) when no mode-specific pipe exists.
            if self._pipe is not None and not self._pipes:
                self._pipes[mode] = self._pipe
                return self._pipe

            try:
                import diffusers  # type: ignore
            except Exception as exc:
                raise BackendNotAvailableError(
                    "Diffusers backend requires the optional dependency 'diffusers'. "
                    "Install with: pip install 'annolid[image_editing]'"
                ) from exc

            try:
                import torch  # noqa: F401
            except Exception as exc:
                raise BackendNotAvailableError(
                    "Diffusers backend requires 'torch' to run inference. "
                    "Install with: pip install 'annolid[image_editing]'"
                ) from exc

            device = _resolve_device(self.device)
            dtype = _resolve_dtype(self.dtype, device=device)
            torch_dt = _torch_dtype(dtype)
            loaders = _pipeline_classes_for_mode(diffusers, mode)
            if not loaders:
                raise BackendNotAvailableError(
                    "Installed diffusers package does not expose DiffusionPipeline."
                )

            # Reuse already-loaded model weights across modes via zero-copy from_pipe().
            existing = next(iter(self._pipes.values()), self._pipe)
            if existing is not None:
                for cls in loaders:
                    from_pipe = getattr(cls, "from_pipe", None)
                    if callable(from_pipe):
                        try:
                            switched = from_pipe(existing)
                        except Exception:
                            continue
                        # Do not re-run _configure_pipe() here: existing weights/hooks
                        # (e.g. device placement or CPU offload) are already configured,
                        # and failing inside _configure_pipe would fall through to a
                        # duplicate multi-GB reload via _load_from_source().
                        pb_fn = getattr(switched, "set_progress_bar_config", None)
                        if callable(pb_fn):
                            try:
                                pb_fn(disable=True)
                            except (
                                TypeError,
                                ValueError,
                                RuntimeError,
                                AttributeError,
                            ):
                                logger.debug(
                                    "Failed disabling progress bar on switched Diffusers pipeline",
                                    exc_info=True,
                                )
                        self._pipes[mode] = switched
                        self._pipe = switched
                        return switched

            pipe = self._load_from_source(
                loaders=loaders,
                torch_dt=torch_dt,
                device=device,
            )
            self._pipes[mode] = pipe
            self._pipe = pipe
            return pipe

    def _load_from_source(
        self,
        *,
        loaders: Sequence[Any],
        torch_dt: Any,
        device: str,
    ) -> Any:
        single_file = _is_single_file_checkpoint(self.model_id)
        load_opts: Dict[str, Any] = {
            "torch_dtype": torch_dt,
            "local_files_only": bool(self.local_files_only),
        }
        if self.loader_kwargs:
            load_opts.update(self.loader_kwargs)

        last_exc: Optional[Exception] = None
        for cls in loaders:
            for dtype_key in ("torch_dtype", "dtype"):
                opts = dict(load_opts)
                if dtype_key != "torch_dtype":
                    opts.pop("torch_dtype", None)
                    opts["dtype"] = torch_dt
                try:
                    if single_file and hasattr(cls, "from_single_file"):
                        pipe = cls.from_single_file(
                            str(Path(self.model_id).expanduser()),
                            **opts,
                        )
                    else:
                        pipe = cls.from_pretrained(self.model_id, **opts)
                    self._configure_pipe(pipe, device=device)
                    return pipe
                except TypeError as exc:
                    last_exc = exc
                    if "torch_dtype" in str(exc) and dtype_key == "torch_dtype":
                        continue
                    break
                except Exception as exc:
                    last_exc = exc
                    break

        raise ImageEditingError(
            f"Failed to load Diffusers model {self.model_id!r}: {last_exc}"
        ) from last_exc

    def _configure_pipe(self, pipe: Any, *, device: str) -> None:
        if self.cpu_offload and device.startswith("cuda"):
            offload_fn = getattr(pipe, "enable_model_cpu_offload", None)
            if callable(offload_fn):
                offload_fn()
            else:
                pipe.to(device)
        else:
            pipe.to(device)

        for method_name, args, kwargs in (
            ("set_progress_bar_config", (), {"disable": True}),
            ("enable_attention_slicing", (), {}),
            ("enable_vae_slicing", (), {}),
        ):
            fn = getattr(pipe, method_name, None)
            if callable(fn):
                try:
                    fn(*args, **kwargs)
                except (
                    TypeError,
                    ValueError,
                    RuntimeError,
                    AttributeError,
                    NotImplementedError,
                ):
                    logger.debug(
                        "Optional Diffusers pipeline hook %s failed",
                        method_name,
                        exc_info=True,
                    )
