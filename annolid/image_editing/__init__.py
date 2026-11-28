"""Model-agnostic image editing & generation backends for Annolid."""

from .errors import (
    BackendNotAvailableError,
    ExternalCommandError,
    ImageEditingError,
    InvalidRequestError,
)
from .factory import (
    BUILTIN_BACKENDS,
    StableDiffusionCppPresetConfig,
    create_backend,
    list_backends,
    register_backend,
    resolve_auto_backend,
    unregister_backend,
)
from .mask_utils import (
    align_size_to_multiple,
    composite_inpaint_result,
    mask_to_openai_rgba_png,
    pil_to_png_bytes,
    prepare_edit_mask,
)
from .presets import (
    StableDiffusionCppPreset,
    get_stable_diffusion_cpp_preset,
    list_stable_diffusion_cpp_presets,
    register_stable_diffusion_cpp_preset,
)
from .types import (
    VALID_IMAGE_EDIT_MODES,
    ImageEditMode,
    ImageEditRequest,
    ImageEditResult,
)

__all__ = [
    "BUILTIN_BACKENDS",
    "BackendNotAvailableError",
    "ExternalCommandError",
    "ImageEditMode",
    "ImageEditRequest",
    "ImageEditResult",
    "ImageEditingError",
    "InvalidRequestError",
    "StableDiffusionCppPreset",
    "StableDiffusionCppPresetConfig",
    "VALID_IMAGE_EDIT_MODES",
    "align_size_to_multiple",
    "composite_inpaint_result",
    "create_backend",
    "get_stable_diffusion_cpp_preset",
    "list_backends",
    "list_stable_diffusion_cpp_presets",
    "mask_to_openai_rgba_png",
    "pil_to_png_bytes",
    "prepare_edit_mask",
    "register_backend",
    "register_stable_diffusion_cpp_preset",
    "resolve_auto_backend",
    "unregister_backend",
]
