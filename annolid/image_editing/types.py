from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Literal, Optional

from PIL import Image

from .errors import InvalidRequestError

ImageEditMode = Literal[
    "text_to_image",
    "image_to_image",
    "inpaint",
    "ref_image_edit",
]

VALID_IMAGE_EDIT_MODES = (
    "text_to_image",
    "image_to_image",
    "inpaint",
    "ref_image_edit",
)


@dataclass(frozen=True)
class ImageEditRequest:
    """Model-agnostic image generation and editing request."""

    mode: ImageEditMode
    prompt: str
    negative_prompt: str = ""

    width: int = 512
    height: int = 512
    steps: int = 20
    cfg_scale: float = 7.0
    seed: Optional[int] = None
    strength: float = 0.75

    init_image: Optional[Image.Image] = None
    mask_image: Optional[Image.Image] = None
    ref_images: Optional[List[Image.Image]] = None

    num_images: int = 1
    mask_dilate: int = 0
    mask_feather: int = 0
    preserve_unmasked: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        prompt = (self.prompt or "").strip()
        if not prompt:
            raise InvalidRequestError("prompt must be non-empty")
        if int(self.width) <= 0 or int(self.height) <= 0:
            raise InvalidRequestError("width and height must be positive")
        if int(self.steps) <= 0:
            raise InvalidRequestError("steps must be positive")
        cfg = float(self.cfg_scale)
        if not math.isfinite(cfg) or cfg < 0.0:
            raise InvalidRequestError("cfg_scale must be finite and >= 0")
        strength = float(self.strength)
        if not math.isfinite(strength) or not (0.0 <= strength <= 1.0):
            raise InvalidRequestError("strength must be between 0.0 and 1.0")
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
    """Output images and execution metadata from an image-editing backend."""

    images: List[Image.Image]
    meta: Dict[str, Any] = field(default_factory=dict)
