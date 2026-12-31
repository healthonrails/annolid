"""ByteDance/DreamLite2 image generation, editing, and composition for Annolid."""

from __future__ import annotations

from .backend import (
    DreamLite2Backend,
    ProgressCallback,
    create_backend,
    list_backends,
    resolve_dreamlite2_device,
    resolve_dreamlite2_dtype,
)
from .errors import (
    BackendNotAvailableError,
    EditCancelledError,
    ImageEditingError,
    InvalidRequestError,
)
from .hub import (
    get_variant_spec,
    list_variants,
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
    DREAMLITE2_MAX_REFERENCE_IMAGES,
    DREAMLITE2_REPO_ID,
    DREAMLITE2_REPO_URL,
    DREAMLITE2_RESOLUTION_BUCKETS,
    DREAMLITE2_VARIANTS,
    DREAMLITE2_WEIGHTS_LICENSE,
    VALID_DREAMLITE2_VARIANTS,
    VALID_IMAGE_EDIT_MODES,
    DreamLite2Variant,
    DreamLite2VariantSpec,
    ImageEditMode,
    ImageEditRequest,
    ImageEditResult,
)

__all__ = [
    "DREAMLITE2_MAX_REFERENCE_IMAGES",
    "DREAMLITE2_REPO_ID",
    "DREAMLITE2_REPO_URL",
    "DREAMLITE2_RESOLUTION_BUCKETS",
    "DREAMLITE2_VARIANTS",
    "DREAMLITE2_WEIGHTS_LICENSE",
    "VALID_DREAMLITE2_VARIANTS",
    "VALID_IMAGE_EDIT_MODES",
    "BackendNotAvailableError",
    "DreamLite2Backend",
    "DreamLite2OnnxExportConfig",
    "DreamLite2OnnxExportReport",
    "DreamLite2OnnxPipeline",
    "DreamLite2Variant",
    "DreamLite2VariantSpec",
    "EditCancelledError",
    "ImageEditMode",
    "ImageEditRequest",
    "ImageEditResult",
    "ImageEditingError",
    "InvalidRequestError",
    "ProgressCallback",
    "align_size_to_multiple",
    "composite_inpaint_result",
    "create_backend",
    "ensure_dreamlite2_onnx_bundle",
    "export_dreamlite2_to_onnx",
    "get_variant_spec",
    "has_published_dreamlite2_onnx_release",
    "is_dreamlite2_onnx_dir",
    "list_backends",
    "list_variants",
    "normalize_variant",
    "parse_model_source",
    "prepare_edit_mask",
    "resolve_dreamlite2_device",
    "resolve_dreamlite2_dtype",
    "resolve_dreamlite2_model_dir",
]


def __getattr__(name: str):
    if name in {
        "ensure_dreamlite2_onnx_bundle",
        "has_published_dreamlite2_onnx_release",
    }:
        from . import onnx_hub

        return getattr(onnx_hub, name)
    if name in {
        "DreamLite2OnnxExportConfig",
        "DreamLite2OnnxExportReport",
        "DreamLite2OnnxPipeline",
        "export_dreamlite2_to_onnx",
        "is_dreamlite2_onnx_dir",
    }:
        from . import dreamlite2

        return getattr(dreamlite2, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
