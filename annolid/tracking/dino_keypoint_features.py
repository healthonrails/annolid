"""Patch-feature debiasing, ROI coordinate transforms, and mask cache mixin for DinoKeypointTracker."""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from annolid.tracking.dino_keypoint_scoring import (
    avg_pool_descriptor_map,
    compute_context_map,
    normalize_descriptor,
    positionally_debias_feature_grid,
    prepare_matching_feature_grid,
    resolve_instance_region_feats,
    sample_point_descriptor,
)
from annolid.tracking.dino_mask_roi import (
    apply_mask_descriptor,
    build_mask_cache,
    compute_mask_descriptor,
    crop_masks_for_roi,
    determine_roi,
    dilate_patch_mask,
    mask_similarity_bonus,
    mask_to_patch,
    patch_to_pixel,
    pixel_to_patch,
)

if TYPE_CHECKING:
    import torch

__all__ = ["DinoKeypointFeatureMixin"]

_MAX_SVD_BASIS_CACHE_ENTRIES = 32


class DinoKeypointFeatureMixin:
    """Feature grid normalization/debiasing, ROI crops, and mask descriptor helpers."""

    @staticmethod
    def _normalize_descriptor(
        descriptor: torch.Tensor,
        *,
        clone: bool = True,
    ) -> torch.Tensor:
        return normalize_descriptor(descriptor, clone=clone)

    @staticmethod
    def _normalize_feature_grid(feats: torch.Tensor) -> torch.Tensor:
        from annolid.features.dinov3_feature_grid import normalize_feature_grid

        return normalize_feature_grid(feats)

    def _prepare_matching_feature_grid(self, feats: torch.Tensor) -> torch.Tensor:
        return prepare_matching_feature_grid(
            feats,
            self.runtime_config,
            normalize_fn=self._normalize_feature_grid,
            debias_fn=self._positionally_debias_feature_grid,
        )

    def _positionally_debias_feature_grid(
        self,
        feats: torch.Tensor,
        *,
        components: int,
        strength: float,
    ) -> torch.Tensor:
        """Suppress low-dimensional positional DINO responses."""
        return positionally_debias_feature_grid(
            feats,
            components=components,
            strength=strength,
            svd_basis_fn=self._svd_positional_debias_basis,
            apply_channel_basis_fn=self._apply_channel_debias_basis,
            normalize_fn=self._normalize_feature_grid,
        )

    def _svd_positional_debias_basis(
        self,
        feats: torch.Tensor,
        *,
        components: int,
    ) -> Optional[torch.Tensor]:
        """Build an INSID3-style channel basis from a blank DINO response."""
        channels, grid_h, grid_w = feats.shape
        roi_w, roi_h = self._roi_size
        if roi_w <= 0 or roi_h <= 0:
            roi_w = max(1, int(grid_w * self.patch_size))
            roi_h = max(1, int(grid_h * self.patch_size))
        from annolid.features.dinov3_feature_grid import svd_positional_basis

        model_key = str(getattr(getattr(self.extractor, "cfg", None), "model_name", ""))
        basis = svd_positional_basis(
            extractor=self.extractor,
            feature_shape=(int(channels), int(grid_h), int(grid_w)),
            patch_size=int(self.patch_size),
            components=int(components),
            cache=self._svd_positional_basis_cache,
            model_key=model_key,
            image_size=(int(roi_w), int(roi_h)),
        )
        while len(self._svd_positional_basis_cache) > _MAX_SVD_BASIS_CACHE_ENTRIES:
            if isinstance(self._svd_positional_basis_cache, OrderedDict):
                self._svd_positional_basis_cache.popitem(last=False)
            else:
                self._svd_positional_basis_cache.pop(
                    next(iter(self._svd_positional_basis_cache))
                )
        if basis is None:
            return None
        return basis.to(device=feats.device, dtype=feats.dtype)

    def _apply_channel_debias_basis(
        self,
        feats: torch.Tensor,
        basis: torch.Tensor,
        *,
        strength: float,
    ) -> torch.Tensor:
        from annolid.features.dinov3_feature_grid import apply_channel_debias_basis

        return apply_channel_debias_basis(feats, basis, strength=strength)

    @staticmethod
    def _avg_pool_descriptor_map(
        feats: torch.Tensor,
        radius: int,
    ) -> torch.Tensor:
        return avg_pool_descriptor_map(feats, radius)

    def _compute_context_map(
        self,
        normalized_feats: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        return compute_context_map(
            normalized_feats,
            self.runtime_config,
            avg_pool_fn=self._avg_pool_descriptor_map,
            normalize_fn=self._normalize_feature_grid,
        )

    def _resolve_instance_region_feats(
        self,
        matching_feats: torch.Tensor,
        mask_cache: Dict[str, Dict[str, object]],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        return resolve_instance_region_feats(
            matching_feats, mask_cache, self.runtime_config
        )

    def _sample_point_descriptor(
        self,
        feats: torch.Tensor,
        *,
        xy: Tuple[float, float],
        patch_rc: Tuple[int, int],
        scale_x: float,
        scale_y: float,
        grid_hw: Tuple[int, int],
        patch_mask: Optional[np.ndarray] = None,
    ) -> torch.Tensor:
        return sample_point_descriptor(
            feats,
            xy=xy,
            patch_rc=patch_rc,
            scale_x=scale_x,
            scale_y=scale_y,
            grid_hw=grid_hw,
            roi_offset=self._roi_offset,
            roi_size=self._roi_size,
            patch_size=self.patch_size,
            runtime_config=self.runtime_config,
            patch_mask=patch_mask,
        )

    def _extract_features(self, image: Image.Image) -> torch.Tensor:
        from annolid.features.dinov3_feature_grid import extract_feature_grid

        return extract_feature_grid(self.extractor, image)

    def _prepare_roi_inputs(
        self,
        image: Image.Image,
        mask_lookup: Optional[Dict[str, np.ndarray]],
        polygons: Optional[List[List[Tuple[float, float]]]] = None,
    ) -> Tuple[torch.Tensor, float, float, Tuple[int, int]]:
        width, height = image.size
        roi = self._determine_roi(
            width=width,
            height=height,
            mask_lookup=mask_lookup,
            polygons=polygons,
        )
        if self._roi_box != roi:
            self._last_patch_masks = {}
            self._mask_miss_counts = {}
        left, top, right, bottom = roi
        cropped_image = image.crop((left, top, right, bottom))
        feats = self._extract_features(cropped_image)
        new_h, new_w = self.extractor._compute_resized_hw(*cropped_image.size)
        roi_w = max(1, cropped_image.width)
        roi_h = max(1, cropped_image.height)
        scale_x = new_w / roi_w
        scale_y = new_h / roi_h
        self._roi_offset = (float(left), float(top))
        self._roi_box = roi
        self._roi_size = (roi_w, roi_h)
        return feats, scale_x, scale_y, feats.shape[1:]

    def _determine_roi(
        self,
        width: int,
        height: int,
        mask_lookup: Optional[Dict[str, np.ndarray]],
        polygons: Optional[List[List[Tuple[float, float]]]],
    ) -> Tuple[int, int, int, int]:
        return determine_roi(
            width,
            height,
            mask_lookup,
            polygons,
            patch_size=self.patch_size,
            prev_roi_box=self._roi_box,
            has_tracks=bool(self.tracks),
        )

    def _crop_masks_for_roi(
        self,
        mask_lookup: Optional[Dict[str, np.ndarray]],
    ) -> Dict[str, np.ndarray]:
        return crop_masks_for_roi(mask_lookup, self._roi_box)

    def _pixel_to_patch(
        self,
        x: float,
        y: float,
        scale_x: float,
        scale_y: float,
        grid_hw: Tuple[int, int],
    ) -> Tuple[int, int]:
        return pixel_to_patch(
            x,
            y,
            scale_x,
            scale_y,
            grid_hw,
            roi_offset=self._roi_offset,
            roi_size=self._roi_size,
            patch_size=self.patch_size,
        )

    def _patch_to_pixel(
        self,
        patch_rc: Tuple[int, int],
        scale_x: float,
        scale_y: float,
    ) -> Tuple[float, float]:
        return patch_to_pixel(
            patch_rc,
            scale_x,
            scale_y,
            roi_offset=self._roi_offset,
            patch_size=self.patch_size,
        )

    def _build_mask_cache(
        self,
        feats: torch.Tensor,
        mask_lookup: Optional[Dict[str, np.ndarray]],
        grid_hw: Tuple[int, int],
        *,
        allow_fallback: bool,
    ) -> Dict[str, Dict[str, object]]:
        return build_mask_cache(
            feats,
            mask_lookup,
            grid_hw,
            allow_fallback=allow_fallback,
            runtime_config=self.runtime_config,
            mask_descriptor_weight=self.mask_descriptor_weight,
            last_patch_masks=self._last_patch_masks,
            mask_miss_counts=self._mask_miss_counts,
        )

    def _mask_to_patch(self, mask: np.ndarray, grid_hw: Tuple[int, int]) -> np.ndarray:
        return mask_to_patch(mask, grid_hw)

    def _dilate_patch_mask(
        self,
        patch_mask: np.ndarray,
        kernel_size: int,
        iterations: int,
    ) -> np.ndarray:
        return dilate_patch_mask(patch_mask, kernel_size, iterations)

    def _compute_mask_descriptor(
        self,
        feats: torch.Tensor,
        patch_mask: np.ndarray,
    ) -> Optional[torch.Tensor]:
        return compute_mask_descriptor(feats, patch_mask)

    def _apply_mask_descriptor(
        self,
        descriptor: torch.Tensor,
        mask_descriptor: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return apply_mask_descriptor(
            descriptor, mask_descriptor, self.mask_descriptor_weight
        )

    def _mask_similarity_bonus(self, misses: int) -> float:
        return mask_similarity_bonus(
            misses, float(self.runtime_config.mask_similarity_bonus)
        )
