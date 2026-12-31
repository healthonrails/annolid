"""Core types and constants for ByteDance/DreamLite2 image editing in Annolid."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Literal, Optional, Tuple

from PIL import Image

from .errors import InvalidRequestError

DREAMLITE2_REPO_ID = "ByteDance/DreamLite2"
DREAMLITE2_REPO_URL = "https://huggingface.co/ByteDance/DreamLite2"
DREAMLITE2_WEIGHTS_LICENSE = "CC BY-NC 4.0 (non-commercial use only)"
DREAMLITE2_MAX_REFERENCE_IMAGES = 3

DreamLite2Variant = Literal["mobile", "base"]
VALID_DREAMLITE2_VARIANTS: Tuple[DreamLite2Variant, ...] = ("mobile", "base")

ImageEditMode = Literal[
    "text_to_image",
    "image_to_image",
    "inpaint",
    "ref_image_edit",
]

VALID_IMAGE_EDIT_MODES: Tuple[ImageEditMode, ...] = (
    "text_to_image",
    "image_to_image",
    "inpaint",
    "ref_image_edit",
)

# Native (height, width) buckets trained for DreamLite2 Edit & Compose.
DREAMLITE2_RESOLUTION_BUCKETS: Tuple[Tuple[int, int], ...] = (
    (1024, 1024),
    (928, 1088),
    (832, 1184),
    (768, 1280),
    (704, 1408),
    (640, 1536),
    (608, 1696),
    (544, 1824),
    (512, 2048),
    (1088, 928),
    (1184, 832),
    (1280, 768),
    (1408, 704),
    (1536, 640),
    (1696, 608),
    (1824, 544),
    (2048, 512),
)


@dataclass(frozen=True)
class DreamLite2VariantSpec:
    """Metadata and recommended defaults for a ByteDance/DreamLite2 checkpoint."""

    name: DreamLite2Variant
    label: str
    subfolder: str
    default_steps: int
    cfg_free: bool
    default_guidance_scale: float
    default_text_guidance_scale: float
    default_image_guidance_scale: float
    description: str


DREAMLITE2_VARIANTS: Dict[DreamLite2Variant, DreamLite2VariantSpec] = {
    "mobile": DreamLite2VariantSpec(
        name="mobile",
        label="DreamLite2 Mobile (4-step, Fast, CFG-free)",
        subfolder="DreamLite2-mobile",
        default_steps=4,
        cfg_free=True,
        default_guidance_scale=1.0,
        default_text_guidance_scale=1.0,
        default_image_guidance_scale=1.0,
        description=(
            "Distilled 4-step CFG-free hybrid DiT (0.39B) for fast on-device "
            "text-to-image, single-image editing, and multi-reference composition."
        ),
    ),
    "base": DreamLite2VariantSpec(
        name="base",
        label="DreamLite2 Base (20-step, High Fidelity, Dual-CFG)",
        subfolder="DreamLite2-base",
        default_steps=20,
        cfg_free=False,
        default_guidance_scale=7.5,
        default_text_guidance_scale=4.0,
        default_image_guidance_scale=1.5,
        description=(
            "Full 20-step hybrid DiT (0.39B) with standard T2I CFG and "
            "three-branch dual-CFG for instruction-guided image editing."
        ),
    ),
}


@dataclass(frozen=True)
class ImageEditRequest:
    """Image generation, editing, inpainting, and composition request for DreamLite2."""

    mode: ImageEditMode
    prompt: str
    negative_prompt: str = ""

    width: Optional[int] = None
    height: Optional[int] = None
    steps: Optional[int] = None
    cfg_scale: Optional[float] = None
    text_guidance_scale: Optional[float] = None
    image_guidance_scale: Optional[float] = None
    seed: Optional[int] = None

    init_image: Optional[Image.Image] = None
    mask_image: Optional[Image.Image] = None
    ref_images: Optional[List[Image.Image]] = None

    num_images: int = 1
    mask_dilate: int = 0
    mask_feather: int = 0
    preserve_unmasked: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        prompt = (self.prompt or "").strip()
        if not prompt:
            raise InvalidRequestError("prompt must be non-empty")
        if (self.width is None) != (self.height is None):
            raise InvalidRequestError("width and height must be provided together")
        if self.width is not None and self.height is not None:
            if int(self.width) <= 0 or int(self.height) <= 0:
                raise InvalidRequestError("width and height must be positive")
        if self.steps is not None and int(self.steps) <= 0:
            raise InvalidRequestError("steps must be positive")

        for field_name in (
            "cfg_scale",
            "text_guidance_scale",
            "image_guidance_scale",
        ):
            val = getattr(self, field_name)
            if val is not None:
                numeric = float(val)
                if not math.isfinite(numeric) or numeric < 0.0:
                    raise InvalidRequestError(f"{field_name} must be finite and >= 0")

        if int(self.num_images) <= 0:
            raise InvalidRequestError("num_images must be positive")
        if int(self.mask_dilate) < 0:
            raise InvalidRequestError("mask_dilate must be >= 0")
        if int(self.mask_feather) < 0:
            raise InvalidRequestError("mask_feather must be >= 0")

        if self.mode == "text_to_image":
            return

        if self.mode == "image_to_image":
            if self.init_image is None:
                raise InvalidRequestError(
                    "init_image is required for image_to_image mode"
                )
            return

        if self.mode == "inpaint":
            if self.init_image is None or self.mask_image is None:
                raise InvalidRequestError(
                    "init_image and mask_image are required for inpaint mode"
                )
            return

        if self.mode == "ref_image_edit":
            if not self.ref_images:
                raise InvalidRequestError(
                    "ref_images is required for ref_image_edit mode"
                )
            return

        raise InvalidRequestError(f"Unknown mode: {self.mode!r}")


@dataclass(frozen=True)
class ImageEditResult:
    """Output images and execution metadata from DreamLite2 image editing."""

    images: List[Image.Image]
    meta: Dict[str, Any] = field(default_factory=dict)
