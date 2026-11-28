"""Zero-ML classical OpenCV/Pillow image editing & scientific inpainting backend."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from annolid.image_editing.backends.base import ImageEditingBackend
from annolid.image_editing.mask_utils import (
    composite_inpaint_result,
    prepare_edit_mask,
)
from annolid.image_editing.types import ImageEditRequest, ImageEditResult


def _has_word(prompt_lower: str, *words: str) -> bool:
    for word in words:
        if re.search(rf"\b{re.escape(word)}\b", prompt_lower):
            return True
    return False


def _transfer_color_lab(
    source_rgb: np.ndarray, reference_rgb: np.ndarray, strength: float
) -> np.ndarray:
    """Reinhard Lab mean/std color transfer from ``reference_rgb`` onto ``source_rgb``."""
    src_lab = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    out_lab = src_lab.copy()
    for ch in range(3):
        src_mean, src_std = (
            float(src_lab[..., ch].mean()),
            float(src_lab[..., ch].std()),
        )
        ref_mean, ref_std = (
            float(ref_lab[..., ch].mean()),
            float(ref_lab[..., ch].std()),
        )
        if src_std > 1e-4:
            out_lab[..., ch] = (src_lab[..., ch] - src_mean) * (
                ref_std / src_std
            ) + ref_mean
        else:
            out_lab[..., ch] = src_lab[..., ch] + (ref_mean - src_mean)

    out_lab = np.clip(out_lab, 0.0, 255.0).astype(np.uint8)
    matched = cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)
    alpha = max(0.0, min(1.0, float(strength)))
    if alpha >= 0.999:
        return matched
    return cv2.addWeighted(matched, alpha, source_rgb, 1.0 - alpha, 0.0)


def _apply_classical_prompt_ops(
    image: Image.Image, prompt: str, strength: float
) -> tuple[Image.Image, List[str]]:
    """Apply deterministic classical filters inferred from prompt keywords."""
    base = image.convert("RGB")
    edited = base.copy()
    lower = (prompt or "").strip().lower()
    ops: List[str] = []

    if _has_word(lower, "invert", "negative"):
        edited = ImageOps.invert(edited)
        ops.append("invert")
    if _has_word(lower, "grayscale", "greyscale", "grey", "gray", "monochrome"):
        edited = ImageOps.grayscale(edited).convert("RGB")
        ops.append("grayscale")
    if _has_word(lower, "autocontrast", "equalize", "clahe", "enhance"):
        arr_lab = cv2.cvtColor(np.asarray(edited, dtype=np.uint8), cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        arr_lab[..., 0] = clahe.apply(arr_lab[..., 0])
        edited = Image.fromarray(cv2.cvtColor(arr_lab, cv2.COLOR_LAB2RGB), mode="RGB")
        ops.append("clahe")
    if _has_word(lower, "denoise", "smooth"):
        arr = np.asarray(edited, dtype=np.uint8)
        denoised = cv2.bilateralFilter(arr, d=7, sigmaColor=45, sigmaSpace=45)
        edited = Image.fromarray(denoised, mode="RGB")
        ops.append("denoise")
    if _has_word(lower, "blur", "defocus", "anonymize", "redact", "pixelate"):
        arr = np.asarray(edited, dtype=np.uint8)
        k = max(3, int(round(15 * max(0.25, strength))) | 1)
        blurred = cv2.GaussianBlur(arr, (k, k), 0)
        edited = Image.fromarray(blurred, mode="RGB")
        ops.append("blur")
    if _has_word(lower, "sharpen", "crisp"):
        edited = ImageEnhance.Sharpness(edited).enhance(1.0 + 1.5 * max(0.2, strength))
        ops.append("sharpen")
    if _has_word(lower, "brighten", "brighter", "lighten"):
        edited = ImageEnhance.Brightness(edited).enhance(
            1.0 + 0.45 * max(0.2, strength)
        )
        ops.append("brighten")
    if _has_word(lower, "darken", "darker", "dim"):
        edited = ImageEnhance.Brightness(edited).enhance(
            max(0.25, 1.0 - 0.45 * max(0.2, strength))
        )
        ops.append("darken")
    if _has_word(lower, "contrast"):
        edited = ImageEnhance.Contrast(edited).enhance(1.0 + 0.6 * max(0.2, strength))
        ops.append("contrast")
    if _has_word(lower, "edges", "canny", "outline"):
        gray = cv2.cvtColor(np.asarray(edited, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 80, 180)
        edited = Image.fromarray(cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB), mode="RGB")
        ops.append("edges")

    if not ops:
        # Mild adaptive contrast enhancement when no specific filter keyword is given.
        edited = ImageOps.autocontrast(edited, cutoff=1)
        ops.append("autocontrast")

    alpha = max(0.0, min(1.0, float(strength)))
    if alpha < 0.999:
        edited = Image.blend(base, edited, alpha)
    return edited, ops


@dataclass
class OpenCVInpaintBackend(ImageEditingBackend):
    """Fast, zero-ML OpenCV backend for real inpainting, color matching, and local edits."""

    inpaint_method: str = "telea"  # "telea" or "ns" (Navier-Stokes)
    inpaint_radius: float = 5.0
    name: str = "opencv"

    def run(self, request: ImageEditRequest) -> ImageEditResult:
        images: List[Image.Image] = []
        ops_applied: List[str] = []

        for idx in range(int(request.num_images)):
            img, ops = self._render_one(request, variant=idx)
            images.append(img)
            if idx == 0:
                ops_applied = ops

        meta: Dict[str, Any] = {
            "backend": self.name,
            "mode": request.mode,
            "operations": ops_applied,
            "inpaint_method": self._resolve_method_name(request.prompt),
        }
        return ImageEditResult(images=images, meta=meta)

    def _resolve_method_name(self, prompt: str) -> str:
        lower = (prompt or "").lower()
        if _has_word(lower, "ns", "navier", "navier-stokes"):
            return "ns"
        if _has_word(lower, "telea"):
            return "telea"
        method = (self.inpaint_method or "telea").strip().lower()
        return "ns" if method in {"ns", "navier", "navier_stokes"} else "telea"

    def _render_one(
        self, request: ImageEditRequest, *, variant: int
    ) -> tuple[Image.Image, List[str]]:
        if request.mode == "inpaint":
            assert request.init_image is not None and request.mask_image is not None
            return self._render_inpaint(request, variant=variant)

        if request.mode == "image_to_image":
            assert request.init_image is not None
            strength = max(
                0.0, min(1.0, float(request.strength) * (1.0 - 0.1 * min(variant, 4)))
            )
            return _apply_classical_prompt_ops(
                request.init_image, request.prompt, strength
            )

        if request.mode == "ref_image_edit":
            assert request.ref_images
            target = (
                request.init_image.convert("RGB")
                if request.init_image is not None
                else request.ref_images[0].convert("RGB")
            )
            ref = request.ref_images[-1].convert("RGB")
            src_arr = np.asarray(target, dtype=np.uint8)
            ref_arr = np.asarray(ref, dtype=np.uint8)
            strength = max(
                0.0, min(1.0, float(request.strength) * (1.0 - 0.1 * min(variant, 4)))
            )
            matched = _transfer_color_lab(src_arr, ref_arr, strength)
            return Image.fromarray(matched, mode="RGB"), ["lab_color_transfer"]

        # Deterministic cross-process procedural gradient backdrop for text_to_image.
        w, h = int(request.width), int(request.height)
        if request.seed is not None:
            seed = (int(request.seed) + variant) % (2**31)
        else:
            digest = hashlib.sha256(request.prompt.encode("utf-8")).digest()
            seed = (int.from_bytes(digest[:4], "little") + variant) % (2**31)
        rng = np.random.default_rng(seed)
        c1 = rng.integers(40, 220, size=3, dtype=np.int32)
        c2 = rng.integers(40, 220, size=3, dtype=np.int32)
        t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        grad = np.clip(c1 * (1.0 - t) + c2 * t, 0, 255).astype(np.uint8)
        canvas = np.broadcast_to(grad, (h, w, 3)).copy()
        return Image.fromarray(canvas, mode="RGB"), ["procedural_gradient"]

    def _render_inpaint(
        self, request: ImageEditRequest, *, variant: int
    ) -> tuple[Image.Image, List[str]]:
        base = request.init_image.convert("RGB")
        mask_l = prepare_edit_mask(
            request.mask_image,
            base.size,
            dilate_px=request.mask_dilate,
            feather_px=request.mask_feather,
        )
        lower = (request.prompt or "").strip().lower()

        # Support mask-scoped local filter edits (e.g. "blur", "redact", "darken")
        # alongside true OpenCV object-removal inpainting.
        local_filter_keywords = (
            "blur",
            "redact",
            "anonymize",
            "invert",
            "grayscale",
            "greyscale",
            "darken",
            "brighten",
            "sharpen",
        )
        if _has_word(lower, *local_filter_keywords) and not _has_word(
            lower, "remove", "erase", "inpaint", "fill", "clean"
        ):
            filtered, ops = _apply_classical_prompt_ops(
                base, request.prompt, float(request.strength)
            )
            return composite_inpaint_result(base, filtered, mask_l), [
                f"masked_{op}" for op in ops
            ]

        base_bgr = cv2.cvtColor(np.asarray(base, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        hard_mask = np.where(np.asarray(mask_l, dtype=np.uint8) > 0, 255, 0).astype(
            np.uint8
        )
        method_name = self._resolve_method_name(request.prompt)
        if hard_mask.max() == 0:
            return base.copy(), [f"cv2_inpaint_{method_name}_noop"]
        if hard_mask.min() == 255:
            # Fully masked frame has no exterior boundary pixels; smooth cleanly instead of blacking out.
            mean_rgb = tuple(int(round(v)) for v in np.asarray(base).mean(axis=(0, 1)))
            filled = Image.new("RGB", base.size, mean_rgb)
            return composite_inpaint_result(base, filled, mask_l), [
                "cv2_inpaint_full_mask_fill"
            ]
        flag = cv2.INPAINT_NS if method_name == "ns" else cv2.INPAINT_TELEA
        radius = max(1.0, float(self.inpaint_radius) + 2.0 * variant)
        inpainted_bgr = cv2.inpaint(base_bgr, hard_mask, radius, flag)
        inpainted_rgb = Image.fromarray(
            cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB), mode="RGB"
        )
        blended = composite_inpaint_result(base, inpainted_rgb, mask_l)
        return blended, [f"cv2_inpaint_{method_name}"]
