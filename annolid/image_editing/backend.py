"""High-level ByteDance/DreamLite2 image generation and editing backend."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import importlib.util
import logging
from pathlib import Path
import random
import threading
from typing import Any, Dict, List, Optional
import warnings

from PIL import Image

from annolid.utils.devices import clear_device_cache, resolve_device_str

from .errors import (
    BackendNotAvailableError,
    EditCancelledError,
    ImageEditingError,
)
from .hub import (
    get_variant_spec,
    normalize_variant,
    parse_model_source,
    resolve_dreamlite2_model_dir,
)
from .mask_utils import (
    align_size_to_multiple,
    composite_inpaint_result,
    prepare_edit_mask,
)
from .types import (
    DREAMLITE2_REPO_ID,
    DreamLite2Variant,
    DreamLite2VariantSpec,
    ImageEditRequest,
    ImageEditResult,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, int, int], None]


def resolve_dreamlite2_device(device: str) -> str:
    """Resolve ``auto|cuda|mps|cpu|ascend`` for DreamLite2 execution."""
    raw = (device or "auto").strip().lower()
    if raw in {"ascend", "npu"} or raw.startswith("npu:"):
        return raw
    return resolve_device_str(device)


def resolve_dreamlite2_dtype(dtype: str, *, device: str) -> str:
    """Select an optimal precision string for ``device`` when ``dtype='auto'``."""
    cleaned = (dtype or "auto").strip().lower()
    aliases = {
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "fp16": "float16",
        "float16": "float16",
        "fp32": "float32",
        "float32": "float32",
        "auto": "auto",
    }
    if cleaned not in aliases:
        raise ValueError(
            f"Unsupported dtype {dtype!r}. Choose from: auto, bfloat16, float16, float32."
        )
    normalized = aliases[cleaned]
    if normalized != "auto":
        return normalized
    if device.startswith("cuda") or device in {"ascend", "npu"}:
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


def _to_torch_dtype(dtype_name: str):
    import torch

    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported torch dtype {dtype_name!r}")
    return mapping[dtype_name]


def _check_runtime_dependencies() -> None:
    """Verify required optional ML libraries for DreamLite2 are importable."""
    missing: List[str] = []
    for mod_name in ("torch", "diffusers", "transformers", "safetensors"):
        try:
            __import__(mod_name)
        except Exception:
            missing.append(mod_name)
    if missing:
        raise BackendNotAvailableError(
            "ByteDance/DreamLite2 requires optional dependencies: "
            f"{', '.join(missing)}. Install with: pip install 'annolid[image_editing]'"
        )
    import transformers

    if not (
        hasattr(transformers, "Qwen3_5ForConditionalGeneration")
        or hasattr(transformers, "AutoModelForImageTextToText")
    ):
        raise BackendNotAvailableError(
            "ByteDance/DreamLite2 requires transformers>=5.16.1 for "
            "Qwen3_5ForConditionalGeneration support. "
            "Upgrade with: pip install 'transformers>=5.16.1'"
        )


def _resize_if_needed(image: Image.Image, target_size: tuple[int, int]) -> Image.Image:
    rgb = image.convert("RGB")
    if rgb.size == target_size:
        return rgb
    return rgb.resize(target_size, Image.Resampling.LANCZOS)


def _is_onnx_runtime_importable() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None


def _is_pytorch_dreamlite2_importable() -> bool:
    return all(
        importlib.util.find_spec(mod) is not None
        for mod in ("torch", "diffusers", "transformers", "safetensors")
    )


def resolve_dreamlite2_onnx_source(
    model_id: str,
    *,
    variant: Optional[DreamLite2Variant] = None,
    runtime: str = "auto",
) -> Optional[str]:
    """Resolve a local DreamLite2 ONNX bundle path for ``model_id`` and ``runtime``.

    Returns ``None`` when ``runtime == 'pytorch'`` or when no matching local
    ONNX bundle exists. When ``model_id`` points to the canonical
    ``ByteDance/DreamLite2`` repository ID, searches standard local ONNX bundle
    directories (``ANNOLID_DREAMLITE2_ONNX_DIR``, ``~/.annolid/models``,
    ``./output/models``, and CWD) so exported ONNX models are used automatically
    instead of triggering a redundant Hugging Face download.
    """
    mode = (runtime or "auto").strip().lower()
    if mode == "pytorch":
        return None
    from .dreamlite2.onnx_export import (
        find_local_dreamlite2_onnx_dir,
        is_complete_dreamlite2_onnx_dir,
        is_dreamlite2_onnx_dir,
    )

    cleaned = (model_id or DREAMLITE2_REPO_ID).strip()
    if is_dreamlite2_onnx_dir(cleaned):
        if variant is None or is_complete_dreamlite2_onnx_dir(cleaned, variant=variant):
            return str(Path(cleaned).expanduser().resolve())
        if mode == "onnx":
            return str(Path(cleaned).expanduser().resolve())
        return None

    repo_or_path, resolved_variant, _ = parse_model_source(cleaned, variant=variant)
    if repo_or_path.lower() == DREAMLITE2_REPO_ID.lower():
        discovered = find_local_dreamlite2_onnx_dir(variant=resolved_variant)
        if discovered is not None:
            return str(discovered)
    return None


@dataclass
class DreamLite2Backend:
    """Unified image generation, editing, inpainting, and composition via DreamLite2."""

    variant: Optional[DreamLite2Variant] = None
    model_id: str = DREAMLITE2_REPO_ID
    device: str = "auto"
    dtype: str = "auto"
    local_files_only: bool = False
    revision: Optional[str] = None
    token: Optional[str] = None
    runtime: str = "auto"
    onnx_provider: str = "auto"

    name: str = "dreamlite2"

    _pipe: Any = field(default=None, init=False, repr=False)
    _resolved_spec: Optional[DreamLite2VariantSpec] = field(
        default=None, init=False, repr=False
    )
    _resolved_model_dir: Optional[str] = field(default=None, init=False, repr=False)
    _resolved_device: Optional[str] = field(default=None, init=False, repr=False)
    _resolved_dtype: Optional[str] = field(default=None, init=False, repr=False)
    _resolved_runtime: Optional[str] = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    _cancel_requested: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.model_id = (self.model_id or DREAMLITE2_REPO_ID).strip()
        self.runtime = (self.runtime or "auto").strip().lower()
        if self.runtime not in {"auto", "pytorch", "onnx"}:
            raise ValueError(
                f"Unsupported runtime {self.runtime!r}. Choose from: auto, pytorch, onnx."
            )
        self.onnx_provider = (self.onnx_provider or "auto").strip().lower()
        _, resolved_variant, _ = parse_model_source(self.model_id, variant=self.variant)
        self.variant = resolved_variant

    def cancel(self) -> None:
        """Request cooperative cancellation at the next inference step boundary."""
        self._cancel_requested = True

    def _is_cancelled(self) -> bool:
        return bool(self._cancel_requested)

    def unload(self) -> None:
        """Unload cached DreamLite2 weights and release accelerator memory."""
        with self._lock:
            pipe = self._pipe
            self._pipe = None
            self._resolved_model_dir = None
            self._resolved_runtime = None
        if pipe is not None:
            unload_fn = getattr(pipe, "unload", None)
            if callable(unload_fn):
                try:
                    unload_fn()
                except (RuntimeError, OSError, AttributeError):
                    logger.debug(
                        "Failed calling DreamLite2 pipeline unload()", exc_info=True
                    )
        clear_device_cache(collect_gc=True)

    def _get_pipe(
        self, *, progress_callback: Optional[ProgressCallback] = None
    ) -> tuple[Any, DreamLite2VariantSpec, str, str]:
        with self._lock:
            if (
                self._pipe is not None
                and self._resolved_spec is not None
                and self._resolved_device is not None
                and self._resolved_dtype is not None
            ):
                return (
                    self._pipe,
                    self._resolved_spec,
                    self._resolved_device,
                    self._resolved_dtype,
                )

            resolved_onnx = resolve_dreamlite2_onnx_source(
                self.model_id, variant=self.variant, runtime=self.runtime
            )
            if (
                resolved_onnx is None
                and self.runtime in {"auto", "onnx"}
                and not self.local_files_only
            ):
                repo_or_path, resolved_variant, _ = parse_model_source(
                    self.model_id, variant=self.variant
                )
                if repo_or_path.lower() == DREAMLITE2_REPO_ID.lower():
                    from .onnx_hub import (
                        ensure_dreamlite2_onnx_bundle,
                        has_published_dreamlite2_onnx_release,
                        is_onnx_auto_download_enabled,
                    )

                    if (
                        is_onnx_auto_download_enabled()
                        and has_published_dreamlite2_onnx_release(resolved_variant)
                        and (self.runtime == "onnx" or _is_onnx_runtime_importable())
                    ):
                        try:
                            downloaded = ensure_dreamlite2_onnx_bundle(
                                variant=resolved_variant,
                                local_files_only=self.local_files_only,
                                progress_callback=progress_callback,
                                cancel_check=self._is_cancelled,
                            )
                            resolved_onnx = str(downloaded)
                        except EditCancelledError:
                            raise
                        except Exception as exc:
                            if self.runtime == "onnx" or not (
                                _is_pytorch_dreamlite2_importable()
                            ):
                                raise BackendNotAvailableError(
                                    f"Failed downloading pre-converted DreamLite2 ONNX "
                                    f"bundle from GitHub Releases: {exc}"
                                ) from exc
                            logger.warning(
                                "DreamLite2 ONNX auto-download failed (%s); falling back to PyTorch.",
                                exc,
                            )

            use_onnx = self.runtime == "onnx" or (
                self.runtime == "auto" and resolved_onnx is not None
            )
            if use_onnx:
                if resolved_onnx is None:
                    raise BackendNotAvailableError(
                        f"ONNX runtime requested, but {self.model_id!r} is not an "
                        "exported DreamLite2 ONNX bundle (missing onnx_manifest.json) "
                        "and no local ONNX bundle was found in ~/.annolid/models. "
                        "Export one with: annolid-run predict image-edit "
                        "--export-onnx ~/.annolid/models/dreamlite2-mobile-onnx-int8 --precision int8"
                    )
                logger.info("Loading local DreamLite2 ONNX bundle: %s", resolved_onnx)
                if progress_callback is not None:
                    progress_callback("Loading DreamLite2 ONNX sessions…", 0, 0)
                from .dreamlite2.onnx_pipeline import DreamLite2OnnxPipeline

                provider = self.onnx_provider
                if provider == "auto" and self.device in {
                    "cpu",
                    "cuda",
                    "coreml",
                    "dml",
                }:
                    provider = self.device
                pipe = DreamLite2OnnxPipeline.from_pretrained(
                    resolved_onnx, provider=provider
                )
                spec = get_variant_spec(pipe.variant)
                device = pipe.device
                dtype_name = f"onnx-{pipe.precision}"
                self._pipe = pipe
                self._resolved_spec = spec
                self._resolved_model_dir = str(pipe.onnx_dir)
                self._resolved_device = device
                self._resolved_dtype = dtype_name
                self._resolved_runtime = "onnx"
                return pipe, spec, device, dtype_name

            _check_runtime_dependencies()

            if progress_callback is not None:
                progress_callback(f"Resolving DreamLite2 ({self.variant})…", 0, 0)

            model_dir, spec = resolve_dreamlite2_model_dir(
                self.model_id,
                variant=self.variant,
                revision=self.revision,
                local_files_only=self.local_files_only,
                token=self.token,
            )

            if self._is_cancelled():
                raise EditCancelledError("DreamLite2 loading cancelled.")

            device = resolve_dreamlite2_device(self.device)
            dtype_name = resolve_dreamlite2_dtype(self.dtype, device=device)
            torch_dtype = _to_torch_dtype(dtype_name)

            if device.startswith("cuda"):
                try:
                    import torch

                    if hasattr(torch, "set_float32_matmul_precision"):
                        torch.set_float32_matmul_precision("high")
                except (ImportError, RuntimeError, AttributeError):
                    pass

            if progress_callback is not None:
                progress_callback(
                    f"Loading {spec.subfolder} on {device} ({dtype_name})…", 0, 0
                )

            from .dreamlite2.pipeline import (
                DreamLite2MobilePipeline,
                DreamLite2Pipeline,
            )

            pipeline_cls = (
                DreamLite2MobilePipeline if spec.cfg_free else DreamLite2Pipeline
            )
            pipe = pipeline_cls.from_pretrained(
                model_dir,
                dtype=torch_dtype,
                local_files_only=True,
            )
            pipe.to(device)

            self._pipe = pipe
            self._resolved_spec = spec
            self._resolved_model_dir = str(model_dir)
            self._resolved_device = device
            self._resolved_dtype = dtype_name
            self._resolved_runtime = "pytorch"
            return pipe, spec, device, dtype_name

    def run(
        self,
        request: ImageEditRequest,
        *,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> ImageEditResult:
        """Execute a DreamLite2 generation, edit, inpaint, or compose request."""
        self._cancel_requested = False
        pipe, spec, device, dtype_name = self._get_pipe(
            progress_callback=progress_callback
        )

        if self._is_cancelled():
            raise EditCancelledError("DreamLite2 run cancelled.")

        is_onnx_runtime = self._resolved_runtime == "onnx"
        torch_mod: Any = None
        if not is_onnx_runtime:
            try:
                import torch as torch_mod
            except ImportError as exc:
                raise BackendNotAvailableError(
                    "PyTorch is required to run ByteDance/DreamLite2 (or point model_id to an ONNX bundle)."
                ) from exc

        steps = int(request.steps if request.steps is not None else spec.default_steps)
        cfg_scale = float(
            request.cfg_scale
            if request.cfg_scale is not None
            else spec.default_guidance_scale
        )
        text_guidance_scale = float(
            request.text_guidance_scale
            if request.text_guidance_scale is not None
            else spec.default_text_guidance_scale
        )
        image_guidance_scale = float(
            request.image_guidance_scale
            if request.image_guidance_scale is not None
            else spec.default_image_guidance_scale
        )
        base_seed = (
            int(request.seed)
            if request.seed is not None
            else random.SystemRandom().randrange(0, 2**31)
        )

        init_rgb: Optional[Image.Image] = (
            request.init_image.convert("RGB")
            if request.init_image is not None
            else None
        )
        prepared_mask: Optional[Image.Image] = None
        ordered_images: List[Image.Image] = []

        if request.mode == "text_to_image":
            target_w = int(request.width) if request.width is not None else 1024
            target_h = int(request.height) if request.height is not None else 1024
            infer_w, infer_h = align_size_to_multiple(
                target_w, target_h, multiple=32, minimum=32
            )
        elif request.mode == "image_to_image":
            assert init_rgb is not None
            ordered_images = [init_rgb]
            target_w = (
                int(request.width) if request.width is not None else init_rgb.width
            )
            target_h = (
                int(request.height) if request.height is not None else init_rgb.height
            )
            infer_w, infer_h = target_w, target_h
        elif request.mode == "inpaint":
            assert init_rgb is not None and request.mask_image is not None
            ordered_images = [init_rgb]
            if request.ref_images:
                ordered_images.extend(img.convert("RGB") for img in request.ref_images)
            prepared_mask = prepare_edit_mask(
                request.mask_image,
                init_rgb.size,
                dilate_px=request.mask_dilate,
                feather_px=request.mask_feather,
            )
            target_w, target_h = init_rgb.size
            infer_w, infer_h = target_w, target_h
        else:
            # ref_image_edit (ordered multi-reference composition)
            assert request.ref_images
            refs_rgb = [img.convert("RGB") for img in request.ref_images]
            if init_rgb is not None:
                ordered_images = [init_rgb, *refs_rgb]
            else:
                ordered_images = refs_rgb
            base_ref = ordered_images[0]
            target_w = (
                int(request.width) if request.width is not None else base_ref.width
            )
            target_h = (
                int(request.height) if request.height is not None else base_ref.height
            )
            infer_w, infer_h = target_w, target_h

        total_images = int(request.num_images)
        out_images: List[Image.Image] = []

        try:
            for img_idx in range(total_images):
                if self._is_cancelled():
                    raise EditCancelledError("DreamLite2 run cancelled.")

                img_seed = base_seed + img_idx
                generator = (
                    torch_mod.Generator(device="cpu").manual_seed(img_seed)
                    if torch_mod is not None
                    else None
                )
                seed_kw: Dict[str, Any] = {"seed": img_seed} if is_onnx_runtime else {}

                def _on_step(
                    step_idx: int, total_steps: int, *, _img_idx: int = img_idx
                ) -> None:
                    if progress_callback is not None:
                        prefix = (
                            f"[{_img_idx + 1}/{total_images}] "
                            if total_images > 1
                            else ""
                        )
                        rt_label = "ONNX " if is_onnx_runtime else ""
                        progress_callback(
                            f"{prefix}DreamLite2 {rt_label}({spec.name}) step {step_idx}/{total_steps}…",
                            step_idx,
                            total_steps,
                        )

                if progress_callback is not None:
                    prefix = (
                        f"[{img_idx + 1}/{total_images}] " if total_images > 1 else ""
                    )
                    rt_label = "ONNX " if is_onnx_runtime else ""
                    progress_callback(
                        f"{prefix}Running DreamLite2 {rt_label}({spec.name})…", 0, steps
                    )

                if request.mode == "text_to_image":
                    generated = pipe(
                        prompt=request.prompt,
                        negative_prompt=request.negative_prompt,
                        generator=generator,
                        height=infer_h,
                        width=infer_w,
                        num_inference_steps=steps,
                        guidance_scale=cfg_scale,
                        output="images",
                        cancel_check=self._is_cancelled,
                        step_callback=_on_step,
                        **seed_kw,
                    )
                else:
                    generated = pipe.edit(
                        prompt=request.prompt,
                        images=ordered_images,
                        negative_prompt=request.negative_prompt,
                        generator=generator,
                        height=infer_h,
                        width=infer_w,
                        num_inference_steps=steps,
                        text_guidance_scale=text_guidance_scale,
                        image_guidance_scale=image_guidance_scale,
                        output="images",
                        cancel_check=self._is_cancelled,
                        step_callback=_on_step,
                        **seed_kw,
                    )

                if not generated:
                    raise ImageEditingError("DreamLite2 returned no output images.")

                img_out = _resize_if_needed(generated[0], (target_w, target_h))
                if (
                    request.mode == "inpaint"
                    and request.preserve_unmasked
                    and init_rgb is not None
                    and prepared_mask is not None
                ):
                    img_out = composite_inpaint_result(init_rgb, img_out, prepared_mask)
                out_images.append(img_out)
        except EditCancelledError:
            raise
        except Exception as exc:
            if self._is_cancelled():
                raise EditCancelledError("DreamLite2 run cancelled.") from exc
            if "out of memory" in str(exc).lower():
                clear_device_cache(torch_module=torch_mod)
                raise ImageEditingError(
                    "DreamLite2 ran out of accelerator memory. Try the faster "
                    "'mobile' variant, INT8 ONNX bundle, smaller dimensions, or device='cpu'."
                ) from exc
            if isinstance(exc, ImageEditingError):
                raise
            raise ImageEditingError(f"DreamLite2 inference failed: {exc}") from exc

        meta: Dict[str, Any] = {
            "backend": self.name,
            "runtime": self._resolved_runtime or "pytorch",
            "model_id": self.model_id,
            "resolved_model_dir": self._resolved_model_dir,
            "variant": spec.name,
            "subfolder": spec.subfolder,
            "mode": request.mode,
            "steps": steps,
            "cfg_free": spec.cfg_free,
            "seed": base_seed,
            "width": target_w,
            "height": target_h,
            "device": device,
            "dtype": dtype_name,
        }
        if not spec.cfg_free:
            if request.mode == "text_to_image":
                meta["guidance_scale"] = cfg_scale
            else:
                meta["text_guidance_scale"] = text_guidance_scale
                meta["image_guidance_scale"] = image_guidance_scale

        return ImageEditResult(images=out_images, meta=meta)


_LEGACY_REMOVED_BACKENDS = frozenset(
    {
        "sdcpp",
        "stable-diffusion.cpp",
        "openai_compat",
        "openai-compat",
        "http",
        "api",
        "opencv",
        "cv2",
        "classical",
        "pillow",
    }
)


def list_backends() -> List[str]:
    """Return available image-editing backend names (compatibility helper)."""
    return ["dreamlite2"]


def create_backend(
    backend: Optional[str] = None,
    *,
    variant: Optional[DreamLite2Variant] = None,
    model_id: Optional[str] = None,
    device: str = "auto",
    dtype: str = "auto",
    local_files_only: bool = False,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    runtime: str = "auto",
    onnx_provider: str = "auto",
    diffusers_model_id: Optional[str] = None,
    diffusers_device: Optional[str] = None,
    diffusers_dtype: Optional[str] = None,
    diffusers_local_files_only: Optional[bool] = None,
) -> DreamLite2Backend:
    """Create a configured ``DreamLite2Backend`` instance.

    Accepts deprecated ``backend`` (``"auto"`` / ``"diffusers"``) and
    ``diffusers_*`` keyword aliases with a ``DeprecationWarning`` for
    backward compatibility with earlier scripts.
    """
    if backend is not None:
        key = backend.strip().lower()
        if key in {"", "dreamlite2", "dreamlite"}:
            pass
        elif key in {"auto", "diffusers"}:
            warnings.warn(
                f"Backend {backend!r} is deprecated; Annolid image editing now uses "
                "ByteDance/DreamLite2 directly.",
                DeprecationWarning,
                stacklevel=2,
            )
        elif key in _LEGACY_REMOVED_BACKENDS:
            raise ValueError(
                f"Legacy image-editing backend {backend!r} has been replaced by "
                "ByteDance/DreamLite2. Use create_backend(variant='mobile'|'base')."
            )
        else:
            raise ValueError(
                f"Unknown image-editing backend {backend!r}. Expected 'dreamlite2'."
            )

    if diffusers_model_id is not None:
        warnings.warn(
            "diffusers_model_id is deprecated; pass model_id= instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if model_id is None:
            model_id = diffusers_model_id
    if diffusers_device is not None:
        warnings.warn(
            "diffusers_device is deprecated; pass device= instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if device == "auto":
            device = diffusers_device
    if diffusers_dtype is not None:
        warnings.warn(
            "diffusers_dtype is deprecated; pass dtype= instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if dtype == "auto":
            dtype = diffusers_dtype
    if diffusers_local_files_only is not None:
        warnings.warn(
            "diffusers_local_files_only is deprecated; pass local_files_only= instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        local_files_only = bool(local_files_only or diffusers_local_files_only)

    return DreamLite2Backend(
        variant=(normalize_variant(variant) if variant is not None else None),
        model_id=(model_id or DREAMLITE2_REPO_ID).strip(),
        device=device,
        dtype=dtype,
        local_files_only=bool(local_files_only),
        revision=revision,
        token=token,
        runtime=runtime,
        onnx_provider=onnx_provider,
    )


__all__ = [
    "DreamLite2Backend",
    "ProgressCallback",
    "create_backend",
    "list_backends",
    "resolve_dreamlite2_device",
    "resolve_dreamlite2_dtype",
    "resolve_dreamlite2_onnx_source",
]
