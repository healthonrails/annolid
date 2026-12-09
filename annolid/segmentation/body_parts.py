"""Hierarchical, ROI-cropped body-part segmentation inside tracked animal instances.

This module segments anatomical sub-regions (e.g., ``head``, ``torso``, ``tail``,
``limbs``, ``wings``) strictly inside tracked whole-instance masks. Operating on
tight per-instance crops preserves fine anatomical detail on small animals while
avoiding full-frame background compute and preventing cross-animal bleed during
close social contact.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import re
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from annolid.annotation.polygon_constraints import make_instance_masks_exclusive
from annolid.segmentation.body_parts_geometry import (
    _FullFrameInstanceTrack,
    _InstanceCrop,
    _bridge_disconnected_mask_islands as _bridge_disconnected_mask_islands,
    _build_csr_geodesic_graph as _build_csr_geodesic_graph,
    _clean_part_components,
    _compute_crop_edge_strength as _compute_crop_edge_strength,
    _l2_normalize_channels as _l2_normalize_channels,
    _l2_normalize_vec,
    _largest_valid_polygon as _largest_valid_polygon,
    _mask_to_largest_polygon,
    _polygonize_crop_parts,
    _prepare_instance_crop,
    _rasterize_polygon as _rasterize_polygon,
    _scale_keypoints_to_work,
    _split_merged_parent_blob,
    compute_masked_geodesic_distances,
    parse_frame_instances_and_seed_parts,
)
from annolid.segmentation.body_parts_pose import (
    BodyFramePose,
    _compute_geodesic_spine_pair as _compute_geodesic_spine_pair,
    _estimate_intrinsic_appearance_dipole as _estimate_intrinsic_appearance_dipole,
    _trace_medial_bone_on_canvas as _trace_medial_bone_on_canvas,
    estimate_body_frame_pose,
)
from annolid.segmentation.body_parts_scoring import (
    BodyPartPrototype,
    _FAST_CHROMA_STRUCT_WEIGHTS as _FAST_CHROMA_STRUCT_WEIGHTS,
    _TemporalInstanceState,
    _UNASSIGNED_PART,
    _apply_area_guardrail_and_disjoint_assignment,
    _build_prototype_from_mask,
    _default_unsupervised_part_names,
    _extract_fast_crop_features,
    _fit_ridge_seed_probe,
    _foreground_lab_l_mean,
    _merge_posture_archetypes,
    _merge_prototype_lists,
    _postprocess_dino_crop_tensor,
    _potts_smooth_probabilities as _potts_smooth_probabilities,
    _project_temporal_prior,
    _prototype_pixel_similarity as _prototype_pixel_similarity,
    _score_keypoint_guided_parts,
    _score_seeded_parts,
    _score_unsupervised_parts,
    _select_diverse_prototypes,
    guided_filter_probabilities,
)
from annolid.utils.annotation_store import (
    AnnotationStore,
    AnnotationStoreError,
    load_labelme_json,
)
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.body_part_shapes import (
    build_body_part_shape_dict,
    extract_body_part_label,
    extract_body_part_parent_instance,
    is_body_part_shape_payload,
    keypoint_axial_polarity,
)
from annolid.utils.mask_geometry import tight_mask_bbox
from annolid.utils.zone_shapes import is_zone_shape_payload

logger = logging.getLogger(__name__)

VALID_MODES = (
    "auto",
    "seeded",
    "keypoint_guided",
    "unsupervised",
    "atlas_3d_syn",
    "morph_net",
    "atlas_hybrid",
)
VALID_FEATURE_BACKENDS = ("fast", "dino", "hybrid")
VALID_GRANULARITIES = ("coarse", "fine", "per_keypoint")

__all__ = [
    "BodyFramePose",
    "BodyPartPrototype",
    "BodyPartSegmentationConfig",
    "InstanceBodyPartSegmenter",
    "InstanceBodyPartVideoProcessor",
    "PartPrediction",
    "VALID_FEATURE_BACKENDS",
    "VALID_GRANULARITIES",
    "VALID_MODES",
    "compute_masked_geodesic_distances",
    "estimate_body_frame_pose",
    "guided_filter_probabilities",
    "parse_frame_instances_and_seed_parts",
]


@dataclass(slots=True)
class BodyPartSegmentationConfig:
    """Configuration for intra-instance body-part segmentation."""

    mode: str = "auto"
    feature_backend: str = "fast"
    model_name: str = "facebook/dinov3-vits16-pretrain-lvd1689m"
    crop_size: int = 224
    crop_padding_ratio: float = 0.12
    num_parts: int = 3
    part_names: Tuple[str, ...] = ()
    keypoint_granularity: str = "coarse"
    keypoint_part_map: Dict[str, str] = field(default_factory=dict)
    partition_full_instance: Optional[bool] = None
    share_seed_across_instances: bool = True
    appearance_weight: float = 1.0
    canonical_prior_weight: float = 0.55
    temporal_prior_weight: float = 0.25
    keypoint_boost_weight: float = 0.45
    geodesic_edge_weight: float = 3.5
    max_part_area_growth: float = 2.5
    min_part_area_px: int = 6
    ema_alpha: float = 0.12
    ema_min_confidence: float = 0.65
    boundary_refine: bool = True
    guided_radius: int = 4
    guided_eps: float = 1e-3
    potts_refine: bool = True
    potts_iterations: int = 2
    potts_weight: float = 0.25
    use_ridge_seed_probe: bool = True
    ridge_probe_weight: float = 0.45
    crf_refine: bool = False
    crf_backend: str = "opencv"
    crf_band_px: int = 8
    crf_iterations: int = 6
    polygon_epsilon: float = 1.0
    split_merged_parent_masks: bool = True
    recover_missing_merged_instances: bool = True
    merged_area_ratio_threshold: float = 1.50
    merged_max_gap_frames: int = 5
    anomalous_area_ema_freeze_ratio: float = 1.45
    qualify_label_with_instance: bool = False
    persist_json: bool = False
    device: Optional[str] = None
    # 3D Mouse Atlas ANTs SyN & MousePartMorphNet options (additive, backward-compatible)
    atlas_camera_view: str = "auto"
    atlas_granularity: str = "semantic"
    atlas_tail_mode: str = "auto"
    atlas_polarity_override: str = "auto"
    atlas_work_size: int = 96
    atlas_syn_iterations: Tuple[int, ...] = (18, 12)
    atlas_syn_grad_sigma: float = 2.6
    morph_net_checkpoint: Optional[str] = None
    morph_net_preset: str = "micro"
    auto_bootstrap_morph_net: bool = True
    emit_estimated_keypoints: bool = False

    def __post_init__(self) -> None:
        self.mode = str(self.mode or "auto").strip().lower()
        if self.mode not in VALID_MODES:
            raise ValueError(
                f"Unsupported body-part segmentation mode '{self.mode}'. "
                f"Expected one of {VALID_MODES}."
            )
        self.feature_backend = str(self.feature_backend or "fast").strip().lower()
        if self.feature_backend not in VALID_FEATURE_BACKENDS:
            raise ValueError(
                f"Unsupported feature_backend '{self.feature_backend}'. "
                f"Expected one of {VALID_FEATURE_BACKENDS}."
            )
        self.keypoint_granularity = (
            str(self.keypoint_granularity or "coarse").strip().lower()
        )
        if self.keypoint_granularity not in VALID_GRANULARITIES:
            raise ValueError(
                f"Unsupported keypoint_granularity '{self.keypoint_granularity}'. "
                f"Expected one of {VALID_GRANULARITIES}."
            )
        self.crop_size = max(32, int(self.crop_size))
        self.crop_padding_ratio = max(0.0, float(self.crop_padding_ratio))
        self.num_parts = max(2, int(self.num_parts))
        self.part_names = tuple(
            str(name).strip() for name in self.part_names if str(name).strip()
        )
        self.keypoint_part_map = {
            str(k).strip().lower(): str(v).strip()
            for k, v in (self.keypoint_part_map or {}).items()
            if str(k).strip() and str(v).strip()
        }
        self.min_part_area_px = max(1, int(self.min_part_area_px))
        self.max_part_area_growth = max(1.05, float(self.max_part_area_growth))
        self.polygon_epsilon = max(0.0, float(self.polygon_epsilon))
        self.merged_area_ratio_threshold = max(
            1.15, float(self.merged_area_ratio_threshold)
        )
        self.merged_max_gap_frames = max(1, int(self.merged_max_gap_frames))
        self.anomalous_area_ema_freeze_ratio = max(
            1.10, float(self.anomalous_area_ema_freeze_ratio)
        )


@dataclass(slots=True)
class PartPrediction:
    """Predicted intra-instance body-part mask and polygon in full-frame coordinates."""

    part_label: str
    parent_instance: str
    crop_mask: np.ndarray  # bool (crop_h, crop_w)
    crop_bbox: Tuple[int, int, int, int]  # (cx0, cy0, cx1, cy1) in full frame
    polygon: List[Tuple[float, float]]
    confidence: float
    area_px: int
    area_ratio: float
    group_id: Optional[int | str] = None
    polygons: Tuple[List[Tuple[float, float]], ...] = ()

    def to_full_mask(self, height: int, width: int) -> np.ndarray:
        """Materialize a full-frame boolean mask ``(height, width)`` on demand."""
        full = np.zeros((int(height), int(width)), dtype=bool)
        cx0, cy0, cx1, cy1 = self.crop_bbox
        sub_h = max(0, min(int(height), cy1) - max(0, cy0))
        sub_w = max(0, min(int(width), cx1) - max(0, cx0))
        if sub_h > 0 and sub_w > 0:
            full[cy0 : cy0 + sub_h, cx0 : cx0 + sub_w] = self.crop_mask[:sub_h, :sub_w]
        return full


class InstanceBodyPartSegmenter:
    """Robust, ROI-cropped intra-instance body-part segmenter."""

    def __init__(
        self,
        config: Optional[BodyPartSegmentationConfig] = None,
        *,
        extractor: Optional[Any] = None,
    ) -> None:
        self.config = config or BodyPartSegmentationConfig()
        self._extractor = extractor
        self._crf_refiner: Optional[Any] = None
        self._atlas_registrar: Optional[Any] = None
        self._morph_predictor: Optional[Any] = None
        self._last_registration_by_instance: Dict[str, Any] = {}
        self._instance_prototypes: Dict[str, List[BodyPartPrototype]] = {}
        self._shared_prototypes: List[BodyPartPrototype] = []
        self._unsupervised_prototypes: Dict[str, List[BodyPartPrototype]] = {}
        self._instance_ridge_probes: Dict[
            str, Tuple[Tuple[str, ...], np.ndarray, float]
        ] = {}
        self._temporal_states: Dict[str, _TemporalInstanceState] = {}
        self._full_frame_tracks: Dict[str, _FullFrameInstanceTrack] = {}
        self.last_frame_diagnostics: Dict[str, Any] = {}

    @property
    def extractor(self) -> Optional[Any]:
        if self._extractor is None and self.config.feature_backend in {
            "dino",
            "hybrid",
        }:
            from annolid.features import Dinov3Config, Dinov3FeatureExtractor

            self._extractor = Dinov3FeatureExtractor(
                Dinov3Config(
                    model_name=self.config.model_name,
                    short_side=max(128, int(self.config.crop_size)),
                    device=self.config.device,
                    use_amp=True,
                    return_layer="all",
                    layers=(-2, -1),
                )
            )
        return self._extractor

    @property
    def crf_refiner(self) -> Optional[Any]:
        if not self.config.crf_refine:
            return None
        if self._crf_refiner is None:
            from annolid.segmentation.crf_refinement import (
                CrfMaskRefiner,
                CrfRefinementConfig,
            )

            self._crf_refiner = CrfMaskRefiner(
                CrfRefinementConfig(
                    enabled=True,
                    backend=self.config.crf_backend,
                    band_px=self.config.crf_band_px,
                    iterations=self.config.crf_iterations,
                )
            )
        return self._crf_refiner

    def reset_temporal_state(self) -> None:
        """Clear frame-to-frame temporal priors while retaining fitted seed prototypes."""
        self._temporal_states.clear()
        self._full_frame_tracks.clear()
        self._last_registration_by_instance.clear()
        if self._atlas_registrar is not None and hasattr(
            self._atlas_registrar, "reset_temporal_state"
        ):
            self._atlas_registrar.reset_temporal_state()
        if self._morph_predictor is not None and hasattr(
            self._morph_predictor, "reset_temporal_state"
        ):
            self._morph_predictor.reset_temporal_state()
        self.last_frame_diagnostics = {}

    @property
    def atlas_registrar(self) -> Any:
        if self._atlas_registrar is None:
            from annolid.segmentation.ants_registration import (
                ANTsMouseAtlasRegistrar,
                ANTsRegistrationConfig,
            )

            syn_iters = tuple(
                int(v) for v in (self.config.atlas_syn_iterations or (18, 12))
            )
            work_sz = max(32, int(self.config.atlas_work_size))
            pyr = (
                (max(32, work_sz // 2), work_sz) if len(syn_iters) >= 2 else (work_sz,)
            )
            self._atlas_registrar = ANTsMouseAtlasRegistrar(
                ANTsRegistrationConfig(
                    camera_view=self.config.atlas_camera_view,
                    granularity=self.config.atlas_granularity,
                    work_size=work_sz,
                    pyramid_sizes=pyr,
                    syn_iterations=syn_iters[: len(pyr)],
                    syn_grad_sigma=float(self.config.atlas_syn_grad_sigma),
                    tail_mode=self.config.atlas_tail_mode,
                    polarity_override=self.config.atlas_polarity_override,
                )
            )
        return self._atlas_registrar

    @property
    def morph_predictor(self) -> Optional[Any]:
        if self._morph_predictor is None:
            ckpt = self.config.morph_net_checkpoint
            if (
                not ckpt
                and self.config.auto_bootstrap_morph_net
                and self.config.mode
                in {
                    "morph_net",
                    "atlas_hybrid",
                }
            ):
                from annolid.segmentation.mouse_part_network import (
                    ensure_default_morph_net_checkpoint,
                )

                ckpt_path = ensure_default_morph_net_checkpoint(
                    preset=self.config.morph_net_preset,
                    granularity=self.config.atlas_granularity,
                    camera_view=self.config.atlas_camera_view,
                    device=self.config.device,
                )
                ckpt = str(ckpt_path)
                self.config.morph_net_checkpoint = ckpt
            if ckpt:
                from annolid.segmentation.mouse_part_network import (
                    MousePartMorphNetPredictor,
                )

                self._morph_predictor = MousePartMorphNetPredictor.from_checkpoint(
                    ckpt,
                    device=self.config.device,
                )
        return self._morph_predictor

    def _score_atlas_or_morph_parts(
        self,
        active_mode: str,
        inst_label: str,
        crop: _InstanceCrop,
        kps_work: Mapping[str, Tuple[float, float]],
        *,
        velocity_xy: Optional[Tuple[float, float]] = None,
    ) -> Tuple[List[str], np.ndarray]:
        """Score intra-instance parts via 3D Mouse Atlas SyN, MorphNet, or Hybrid."""
        vel_work: Optional[Tuple[float, float]] = (
            (
                float(velocity_xy[0]) * crop.scale_x,
                float(velocity_xy[1]) * crop.scale_y,
            )
            if velocity_xy is not None
            else None
        )
        if active_mode == "morph_net":
            pred = self.morph_predictor
            if pred is None:
                raise ValueError(
                    "mode='morph_net' requires a trained checkpoint path in "
                    "BodyPartSegmentationConfig.morph_net_checkpoint (or set "
                    "auto_bootstrap_morph_net=True)."
                )
            res = pred.predict_crop(
                crop,
                instance_label=inst_label,
                polarity_override=self.config.atlas_polarity_override,
                velocity_xy=vel_work,
            )
            self._last_registration_by_instance[inst_label] = res
            return list(res.part_names), res.work_part_probs

        if active_mode == "atlas_hybrid":
            pred = self.morph_predictor
            syn_res = self.atlas_registrar.register_crop(
                crop,
                instance_label=inst_label,
                keypoints_work=kps_work,
                velocity_xy=vel_work,
            )
            if pred is not None and tuple(pred.cfg.part_names) == tuple(
                syn_res.part_names
            ):
                nn_res = pred.predict_crop(
                    crop,
                    instance_label=inst_label,
                    polarity_override=self.config.atlas_polarity_override,
                    velocity_xy=vel_work,
                )
                fused = (
                    0.55 * nn_res.work_part_probs + 0.45 * syn_res.work_part_probs
                ).astype(np.float32)
                fused[:, ~crop.work_mask] = 0.0
                denom = np.sum(fused, axis=0, keepdims=True)
                fused = np.where(
                    denom > 1e-6,
                    fused / np.maximum(denom, 1e-6),
                    syn_res.work_part_probs,
                ).astype(np.float32)
                syn_res.work_part_probs = fused
            self._last_registration_by_instance[inst_label] = syn_res
            return list(syn_res.part_names), syn_res.work_part_probs

        # Default: "atlas_3d_syn"
        res = self.atlas_registrar.register_crop(
            crop,
            instance_label=inst_label,
            keypoints_work=kps_work,
            velocity_xy=vel_work,
        )
        self._last_registration_by_instance[inst_label] = res
        return list(res.part_names), res.work_part_probs

    def _postprocess_dino_crop_tensor(
        self, raw_feats: Any, crop: _InstanceCrop
    ) -> np.ndarray:
        return _postprocess_dino_crop_tensor(
            raw_feats, crop, feature_backend=self.config.feature_backend
        )

    def _extract_crop_features(self, crop: _InstanceCrop) -> np.ndarray:
        backend = self.config.feature_backend
        if backend == "fast":
            return _extract_fast_crop_features(crop.work_rgb, crop.work_mask)

        from PIL import Image

        extractor = self.extractor
        if extractor is None:
            return _extract_fast_crop_features(crop.work_rgb, crop.work_mask)

        pil_img = Image.fromarray(crop.work_rgb)
        raw_feats = extractor.extract(pil_img, return_layer="all", normalize=True)
        return self._postprocess_dino_crop_tensor(raw_feats, crop)

    def _extract_crops_features_batch(
        self, crops: Mapping[str, _InstanceCrop]
    ) -> Dict[str, np.ndarray]:
        if not crops:
            return {}
        backend = self.config.feature_backend
        if backend == "fast" or len(crops) == 1:
            return {lbl: self._extract_crop_features(c) for lbl, c in crops.items()}
        extractor = self.extractor
        if extractor is None or not hasattr(extractor, "extract_batch"):
            return {lbl: self._extract_crop_features(c) for lbl, c in crops.items()}
        labels = list(crops.keys())
        rgb_list = [crops[lbl].work_rgb for lbl in labels]
        raw_list = extractor.extract_batch(
            rgb_list,
            return_layer="all",
            normalize=True,
        )
        return {
            lbl: self._postprocess_dino_crop_tensor(raw_f, crops[lbl])
            for lbl, raw_f in zip(labels, raw_list)
        }

    @staticmethod
    def _fit_ridge_seed_probe(
        feats: np.ndarray,
        pose: BodyFramePose,
        work_mask: np.ndarray,
        part_labels: Sequence[str],
        seed_mask_by_label: Mapping[str, np.ndarray],
    ) -> Optional[np.ndarray]:
        """Fit closed-form L2-regularized linear probe ``W`` ``(K, C+4)`` over seed pixels."""
        return _fit_ridge_seed_probe(
            feats, pose, work_mask, part_labels, seed_mask_by_label
        )

    @staticmethod
    def _scale_keypoints_to_work(
        keypoints: Optional[Mapping[str, Tuple[float, float]]],
        crop: _InstanceCrop,
    ) -> Dict[str, Tuple[float, float]]:
        return _scale_keypoints_to_work(keypoints, crop)

    def _build_prototype_from_mask(
        self,
        *,
        part_label: str,
        part_work_mask: np.ndarray,
        instance_work_mask: np.ndarray,
        features: np.ndarray,
        pose: BodyFramePose,
        is_unassigned: bool = False,
        coat_l_mean: float = 128.0,
    ) -> Optional[BodyPartPrototype]:
        return _build_prototype_from_mask(
            part_label=part_label,
            part_work_mask=part_work_mask,
            instance_work_mask=instance_work_mask,
            features=features,
            pose=pose,
            is_unassigned=is_unassigned,
            coat_l_mean=coat_l_mean,
        )

    def fit_seed_frame(
        self,
        frame_rgb: np.ndarray,
        instance_masks: Mapping[str, np.ndarray],
        seed_parts_by_instance: Mapping[str, Mapping[str, np.ndarray]],
        *,
        keypoints_by_instance: Optional[
            Mapping[str, Mapping[str, Tuple[float, float]]]
        ] = None,
    ) -> int:
        """Register or merge manual body-part seed masks inside parent ``instance_masks``.

        Returns the number of part prototypes built on this frame.
        """
        built_count = 0
        shared_accum: Dict[str, List[BodyPartPrototype]] = defaultdict(list)

        crops_to_fit: Dict[str, _InstanceCrop] = {}
        for inst_label, inst_mask in instance_masks.items():
            part_map = seed_parts_by_instance.get(inst_label)
            if not part_map:
                continue
            crop = _prepare_instance_crop(
                frame_rgb,
                inst_mask,
                crop_size=self.config.crop_size,
                padding_ratio=self.config.crop_padding_ratio,
            )
            if crop is not None:
                crops_to_fit[inst_label] = crop

        feats_by_inst = self._extract_crops_features_batch(crops_to_fit)

        for inst_label, crop in crops_to_fit.items():
            part_map = seed_parts_by_instance.get(inst_label)
            if not part_map:
                continue
            cx0, cy0, cx1, cy1 = crop.crop_bbox
            wh, ww = crop.work_mask.shape
            kps_work = self._scale_keypoints_to_work(
                (keypoints_by_instance or {}).get(inst_label), crop
            )
            feats = feats_by_inst[inst_label]

            # Convert part masks to work-crop resolution and enforce mutual exclusion.
            ordered_names = list(part_map.keys())
            crop_part_masks: List[np.ndarray] = []
            for pname in ordered_names:
                full_pmask = np.asarray(part_map[pname], dtype=bool)
                sub_p = full_pmask[cy0:cy1, cx0:cx1] & crop.crop_mask
                if (wh, ww) != sub_p.shape:
                    wp = (
                        cv2.resize(
                            sub_p.astype(np.uint8),
                            (ww, wh),
                            interpolation=cv2.INTER_NEAREST,
                        )
                        > 0
                    ) & crop.work_mask
                    if not np.any(wp) and np.any(sub_p):
                        ys_p, xs_p = np.nonzero(sub_p)
                        py_w = min(
                            wh - 1,
                            max(0, int(round(float(ys_p.mean()) * crop.scale_y))),
                        )
                        px_w = min(
                            ww - 1,
                            max(0, int(round(float(xs_p.mean()) * crop.scale_x))),
                        )
                        wp[py_w, px_w] = True
                else:
                    wp = sub_p
                crop_part_masks.append(wp)

            exclusive_parts = make_instance_masks_exclusive(crop_part_masks)

            # Supplement pose keypoints with manual seed part centroids when they carry
            # unambiguous anatomical polarity (e.g. "head", "snout", "tail") so circular
            # or coiled seed frames orient u > 0 directly toward the anterior seed!
            pose_kps = dict(kps_work)
            if not pose_kps:
                for pname, wp in zip(ordered_names, exclusive_parts):
                    if np.any(wp) and abs(keypoint_axial_polarity(pname)) > 0.0:
                        py_s, px_s = np.nonzero(wp)
                        pose_kps[pname] = (float(px_s.mean()), float(py_s.mean()))

            inst_l_mean = _foreground_lab_l_mean(crop.work_rgb, crop.work_mask)
            pose = estimate_body_frame_pose(
                crop.work_mask,
                keypoints_work=pose_kps,
                keypoint_part_map=self.config.keypoint_part_map,
                prev_pose=(
                    self._temporal_states[inst_label].pose
                    if inst_label in self._temporal_states
                    else None
                ),
                features=feats,
                work_l_mean=inst_l_mean,
            )
            inst_protos: List[BodyPartPrototype] = []
            union_seeded = np.zeros_like(crop.work_mask, dtype=bool)
            for pname, wp in zip(ordered_names, exclusive_parts):
                proto = self._build_prototype_from_mask(
                    part_label=pname,
                    part_work_mask=wp,
                    instance_work_mask=crop.work_mask,
                    features=feats,
                    pose=pose,
                    is_unassigned=False,
                    coat_l_mean=inst_l_mean,
                )
                if proto is not None:
                    inst_protos.append(proto)
                    shared_accum[pname].append(proto)
                    union_seeded |= wp
                    built_count += 1

            if not inst_protos:
                continue

            seeded_coverage = float(np.count_nonzero(union_seeded)) / float(
                max(1, int(np.count_nonzero(crop.work_mask)))
            )
            full_partition = (
                bool(self.config.partition_full_instance)
                if self.config.partition_full_instance is not None
                else (seeded_coverage >= 0.75)
            )
            if not full_partition:
                remainder = crop.work_mask & ~union_seeded
                if int(np.count_nonzero(remainder)) >= 4:
                    rem_proto = self._build_prototype_from_mask(
                        part_label=_UNASSIGNED_PART,
                        part_work_mask=remainder,
                        instance_work_mask=crop.work_mask,
                        features=feats,
                        pose=pose,
                        is_unassigned=True,
                        coat_l_mean=inst_l_mean,
                    )
                    if rem_proto is not None:
                        inst_protos.append(rem_proto)
                        shared_accum[_UNASSIGNED_PART].append(rem_proto)

            self._instance_prototypes[inst_label] = self._merge_prototype_lists(
                self._instance_prototypes.get(inst_label, []), inst_protos
            )
            merged_inst = self._instance_prototypes[inst_label]
            seed_mask_by_label: Dict[str, np.ndarray] = {
                pname: wp for pname, wp in zip(ordered_names, exclusive_parts)
            }
            if not full_partition:
                seed_mask_by_label[_UNASSIGNED_PART] = crop.work_mask & ~union_seeded
            seed_probs = np.zeros(
                (len(merged_inst), *crop.work_mask.shape), dtype=np.float32
            )
            for idx_m, m_proto in enumerate(merged_inst):
                pm_s = seed_mask_by_label.get(m_proto.part_label)
                if pm_s is not None:
                    seed_probs[idx_m][pm_s] = 1.0
            self._temporal_states[inst_label] = _TemporalInstanceState(
                pose=pose,
                part_labels=tuple(p.part_label for p in merged_inst),
                work_probs=seed_probs,
                u_grid=pose.u_map,
                v_grid=pose.v_map,
            )
            if self.config.use_ridge_seed_probe:
                merged_labels = tuple(p.part_label for p in merged_inst)
                w_ridge = self._fit_ridge_seed_probe(
                    feats,
                    pose,
                    crop.work_mask,
                    merged_labels,
                    seed_mask_by_label,
                )
                if w_ridge is not None:
                    prev_probe = self._instance_ridge_probes.get(inst_label)
                    if (
                        prev_probe is not None
                        and prev_probe[0] == merged_labels
                        and prev_probe[1].shape == w_ridge.shape
                    ):
                        w_ridge = 0.5 * (prev_probe[1] + w_ridge)
                    self._instance_ridge_probes[inst_label] = (
                        merged_labels,
                        w_ridge,
                        float(inst_l_mean),
                    )

        if shared_accum:
            merged_shared: List[BodyPartPrototype] = []
            for pname, plist in shared_accum.items():
                all_seed_vecs = np.concatenate(
                    [p.seed_prototypes for p in plist], axis=0
                )
                if all_seed_vecs.shape[0] > 6:
                    all_seed_vecs = _select_diverse_prototypes(all_seed_vecs.T, 6)
                mean_work = _l2_normalize_vec(
                    np.mean([p.working_prototype for p in plist], axis=0)
                )
                combined_archs: Tuple[
                    Tuple[float, float, float, float, float, float, float], ...
                ] = ()
                for p in plist:
                    combined_archs = _merge_posture_archetypes(
                        combined_archs, p.posture_archetypes
                    )
                merged_shared.append(
                    BodyPartPrototype(
                        part_label=pname,
                        seed_prototypes=all_seed_vecs,
                        working_prototype=mean_work,
                        mean_u=float(np.mean([p.mean_u for p in plist])),
                        std_u=float(np.mean([p.std_u for p in plist])),
                        mean_v=float(np.mean([p.mean_v for p in plist])),
                        std_v=float(np.mean([p.std_v for p in plist])),
                        mean_thickness=float(
                            np.mean([p.mean_thickness for p in plist])
                        ),
                        std_thickness=float(np.mean([p.std_thickness for p in plist])),
                        seed_area_ratio=float(
                            np.mean([p.seed_area_ratio for p in plist])
                        ),
                        is_unassigned=any(p.is_unassigned for p in plist),
                        coat_l_mean=float(np.mean([p.coat_l_mean for p in plist])),
                        inherited_cross_instance=True,
                        working_adapted=False,
                        seed_aspect_ratio=float(
                            np.mean([p.seed_aspect_ratio for p in plist])
                        ),
                        seed_tortuosity=float(
                            np.mean([p.seed_tortuosity for p in plist])
                        ),
                        posture_archetypes=combined_archs,
                    )
                )
            self._shared_prototypes = self._merge_prototype_lists(
                self._shared_prototypes, merged_shared
            )
        return built_count

    @staticmethod
    def _merge_prototype_lists(
        existing: Sequence[BodyPartPrototype],
        incoming: Sequence[BodyPartPrototype],
    ) -> List[BodyPartPrototype]:
        return _merge_prototype_lists(existing, incoming)

    def _resolve_mode_for_instance(
        self,
        inst_label: str,
        keypoints: Optional[Mapping[str, Tuple[float, float]]],
    ) -> str:
        has_seed = bool(self._instance_prototypes.get(inst_label)) or (
            self.config.share_seed_across_instances and bool(self._shared_prototypes)
        )
        has_kps = bool(keypoints)
        if self.config.mode in {"atlas_3d_syn", "morph_net", "atlas_hybrid"}:
            return self.config.mode
        if self.config.mode == "seeded":
            return "seeded" if has_seed else "unsupervised"
        if self.config.mode == "keypoint_guided":
            return (
                "keypoint_guided"
                if has_kps
                else ("seeded" if has_seed else "unsupervised")
            )
        if self.config.mode == "unsupervised":
            return "unsupervised"
        # "auto"
        if has_seed:
            return "seeded"
        if has_kps:
            return "keypoint_guided"
        return "unsupervised"

    def _project_temporal_prior(
        self,
        inst_label: str,
        part_labels: Sequence[str],
        pose: BodyFramePose,
        work_mask: np.ndarray,
    ) -> Optional[np.ndarray]:
        return _project_temporal_prior(
            self._temporal_states.get(inst_label),
            part_labels,
            pose,
            work_mask,
            temporal_prior_weight=self.config.temporal_prior_weight,
        )

    def _score_seeded_parts(
        self,
        inst_label: str,
        crop: _InstanceCrop,
        feats: np.ndarray,
        pose: BodyFramePose,
        kps_work: Mapping[str, Tuple[float, float]],
    ) -> Tuple[List[str], np.ndarray, Optional[List[BodyPartPrototype]]]:
        return _score_seeded_parts(
            inst_label,
            crop,
            feats,
            pose,
            kps_work,
            config=self.config,
            instance_prototypes=self._instance_prototypes,
            shared_prototypes=self._shared_prototypes,
            instance_ridge_probes=self._instance_ridge_probes,
            temporal_states=self._temporal_states,
        )

    def _score_keypoint_guided_parts(
        self,
        inst_label: str,
        crop: _InstanceCrop,
        feats: np.ndarray,
        pose: BodyFramePose,
        kps_work: Mapping[str, Tuple[float, float]],
        skeleton_edges: Optional[Sequence[Tuple[str, str]]] = None,
    ) -> Tuple[List[str], np.ndarray]:
        return _score_keypoint_guided_parts(
            inst_label,
            crop,
            feats,
            pose,
            kps_work,
            config=self.config,
            temporal_states=self._temporal_states,
            skeleton_edges=skeleton_edges,
        )

    def _default_unsupervised_part_names(self, k: int) -> List[str]:
        return _default_unsupervised_part_names(k, self.config.part_names)

    def _score_unsupervised_parts(
        self,
        inst_label: str,
        crop: _InstanceCrop,
        feats: np.ndarray,
        pose: BodyFramePose,
    ) -> Tuple[List[str], np.ndarray]:
        return _score_unsupervised_parts(
            inst_label,
            crop,
            feats,
            pose,
            config=self.config,
            unsupervised_prototypes=self._unsupervised_prototypes,
            temporal_states=self._temporal_states,
        )

    def _apply_area_guardrail_and_disjoint_assignment(
        self,
        part_labels: Sequence[str],
        crop_probs: np.ndarray,
        crop_rgb: np.ndarray,
        crop_mask: np.ndarray,
        prototypes: Optional[Sequence[BodyPartPrototype]],
        *,
        full_partition: bool,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        """Convert probability maps on ``(crop_h, crop_w)`` into mutually exclusive masks inside ``crop_mask``."""
        return _apply_area_guardrail_and_disjoint_assignment(
            part_labels,
            crop_probs,
            crop_rgb,
            crop_mask,
            prototypes,
            config=self.config,
            full_partition=full_partition,
            crf_refiner=self.crf_refiner,
        )

    @staticmethod
    def _clean_part_components(
        mask: np.ndarray,
        score_map: np.ndarray,
        *,
        min_area_px: int,
    ) -> np.ndarray:
        return _clean_part_components(mask, score_map, min_area_px=min_area_px)

    def _polygonize_crop_parts(
        self,
        part_masks: Mapping[str, np.ndarray],
        confidences: Mapping[str, float],
        crop_mask: np.ndarray,
        crop_bbox: Tuple[int, int, int, int],
        *,
        parent_polygon: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> Dict[str, List[List[Tuple[float, float]]]]:
        """Extract simplified, non-overlapping polygons strictly inside the parent geometry."""
        return _polygonize_crop_parts(
            part_masks,
            confidences,
            crop_mask,
            crop_bbox,
            min_part_area_px=self.config.min_part_area_px,
            polygon_epsilon=self.config.polygon_epsilon,
            parent_polygon=parent_polygon,
        )

    @staticmethod
    def _mask_to_largest_polygon(
        mask: np.ndarray,
        *,
        epsilon: float = 1.0,
    ) -> List[Tuple[float, float]]:
        return _mask_to_largest_polygon(mask, epsilon=epsilon)

    def _split_merged_parent_blob(
        self,
        frame_rgb: np.ndarray,
        merged_mask: np.ndarray,
        members: Sequence[str],
        *,
        keypoints_by_instance: Optional[
            Mapping[str, Mapping[str, Tuple[float, float]]]
        ] = None,
    ) -> Optional[Dict[str, np.ndarray]]:
        """Partition a merged multi-animal parent mask via edge-weighted geodesics + area balance."""
        return _split_merged_parent_blob(
            frame_rgb,
            merged_mask,
            members,
            full_frame_tracks=self._full_frame_tracks,
            min_part_area_px=self.config.min_part_area_px,
            geodesic_edge_weight=self.config.geodesic_edge_weight,
            keypoints_by_instance=keypoints_by_instance,
        )

    def segment_instance(
        self,
        frame_rgb: np.ndarray,
        instance_label: str,
        instance_mask: np.ndarray,
        *,
        keypoints: Optional[Mapping[str, Tuple[float, float]]] = None,
        skeleton_edges: Optional[Sequence[Tuple[str, str]]] = None,
        parent_polygon: Optional[Sequence[Tuple[float, float]]] = None,
        group_id: Optional[int | str] = None,
        freeze_ema: bool = False,
        precomputed_crop: Optional[_InstanceCrop] = None,
        precomputed_features: Optional[np.ndarray] = None,
        velocity_xy: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, PartPrediction]:
        """Segment body parts strictly inside a single tracked ``instance_mask``."""
        crop = (
            precomputed_crop
            if precomputed_crop is not None
            else _prepare_instance_crop(
                frame_rgb,
                instance_mask,
                crop_size=self.config.crop_size,
                padding_ratio=self.config.crop_padding_ratio,
            )
        )
        if crop is None:
            return {}

        inst_area_px = int(np.count_nonzero(crop.crop_mask))
        if inst_area_px < self.config.min_part_area_px:
            return {}

        kps_work = self._scale_keypoints_to_work(keypoints, crop)
        feats = (
            precomputed_features
            if precomputed_features is not None
            else self._extract_crop_features(crop)
        )
        active_mode = self._resolve_mode_for_instance(instance_label, kps_work)

        if active_mode == "seeded":
            candidate_protos = self._instance_prototypes.get(instance_label) or (
                self._shared_prototypes
                if self.config.share_seed_across_instances
                else None
            )
        elif active_mode == "unsupervised":
            candidate_protos = self._unsupervised_prototypes.get(instance_label)
        else:
            candidate_protos = None

        prev_pose = (
            self._temporal_states[instance_label].pose
            if instance_label in self._temporal_states
            else None
        )
        work_l_mean = _foreground_lab_l_mean(crop.work_rgb, crop.work_mask)
        pose = estimate_body_frame_pose(
            crop.work_mask,
            keypoints_work=kps_work,
            keypoint_part_map=self.config.keypoint_part_map,
            prev_pose=prev_pose,
            features=feats,
            prototypes=candidate_protos,
            work_l_mean=work_l_mean,
        )

        used_protos: Optional[List[BodyPartPrototype]] = None
        if active_mode in {"atlas_3d_syn", "morph_net", "atlas_hybrid"}:
            part_labels, work_probs = self._score_atlas_or_morph_parts(
                active_mode,
                instance_label,
                crop,
                kps_work,
                velocity_xy=velocity_xy,
            )
        elif active_mode == "seeded":
            part_labels, work_probs, used_protos = self._score_seeded_parts(
                instance_label, crop, feats, pose, kps_work
            )
        elif active_mode == "keypoint_guided":
            part_labels, work_probs = self._score_keypoint_guided_parts(
                instance_label,
                crop,
                feats,
                pose,
                kps_work,
                skeleton_edges=skeleton_edges,
            )
        else:
            part_labels, work_probs = self._score_unsupervised_parts(
                instance_label, crop, feats, pose
            )
            used_protos = self._unsupervised_prototypes.get(instance_label)

        if not part_labels or work_probs.shape[0] == 0:
            return {}

        # Update temporal state and EMA working prototypes (when high confidence and non-anomalous).
        self._temporal_states[instance_label] = _TemporalInstanceState(
            pose=pose,
            part_labels=tuple(part_labels),
            work_probs=work_probs.copy(),
            u_grid=pose.u_map,
            v_grid=pose.v_map,
        )
        if not freeze_ema and used_protos and self.config.ema_alpha > 0.0:
            work_winners = np.argmax(work_probs, axis=0)
            for idx, proto in enumerate(used_protos):
                pm_w = crop.work_mask & (work_winners == idx)
                if int(np.count_nonzero(pm_w)) < 3:
                    continue
                conf_w = float(work_probs[idx][pm_w].mean())
                if conf_w >= self.config.ema_min_confidence:
                    obs_vec = _l2_normalize_vec(feats[:, pm_w].mean(axis=1))
                    alpha = (
                        max(self.config.ema_alpha, 0.55)
                        if (
                            proto.inherited_cross_instance and not proto.working_adapted
                        )
                        else self.config.ema_alpha
                    )
                    proto.working_prototype = _l2_normalize_vec(
                        (1.0 - alpha) * proto.working_prototype + alpha * obs_vec
                    )
                    proto.working_adapted = True

        # Upsample work_probs -> native crop resolution (crop_h, crop_w).
        ch, cw = crop.crop_mask.shape
        wh, ww = crop.work_mask.shape
        if (wh, ww) != (ch, cw):
            crop_probs = np.zeros((len(part_labels), ch, cw), dtype=np.float32)
            for idx in range(len(part_labels)):
                crop_probs[idx] = cv2.resize(
                    work_probs[idx], (cw, ch), interpolation=cv2.INTER_LINEAR
                )
            crop_probs[:, ~crop.crop_mask] = 0.0
        else:
            crop_probs = work_probs

        full_partition = (
            bool(self.config.partition_full_instance)
            if self.config.partition_full_instance is not None
            else (_UNASSIGNED_PART not in part_labels)
        )
        part_masks, confidences = self._apply_area_guardrail_and_disjoint_assignment(
            part_labels,
            crop_probs,
            crop.crop_rgb,
            crop.crop_mask,
            used_protos,
            full_partition=full_partition,
        )
        polygons = self._polygonize_crop_parts(
            part_masks,
            confidences,
            crop.crop_mask,
            crop.crop_bbox,
            parent_polygon=parent_polygon,
        )

        predictions: Dict[str, PartPrediction] = {}
        for pname, pmask in part_masks.items():
            poly_list = polygons.get(pname)
            if not poly_list:
                continue
            area_px = int(np.count_nonzero(pmask))
            predictions[pname] = PartPrediction(
                part_label=pname,
                parent_instance=instance_label,
                crop_mask=pmask,
                crop_bbox=crop.crop_bbox,
                polygon=poly_list[0],
                polygons=tuple(poly_list),
                confidence=float(confidences.get(pname, 1.0)),
                area_px=area_px,
                area_ratio=float(area_px) / float(max(1, inst_area_px)),
                group_id=group_id,
            )
        return predictions

    def segment_frame(
        self,
        frame_rgb: np.ndarray,
        instance_masks: Mapping[str, np.ndarray],
        *,
        keypoints_by_instance: Optional[
            Mapping[str, Mapping[str, Tuple[float, float]]]
        ] = None,
        skeleton_edges: Optional[Sequence[Tuple[str, str]]] = None,
        parent_polygons: Optional[Mapping[str, Sequence[Tuple[float, float]]]] = None,
        group_ids: Optional[Mapping[str, Optional[int | str]]] = None,
        allow_merge_split: bool = True,
        velocities_by_instance: Optional[Mapping[str, Tuple[float, float]]] = None,
    ) -> Dict[str, Dict[str, PartPrediction]]:
        """Segment body parts inside every tracked instance on ``frame_rgb``."""
        self.last_frame_diagnostics = {
            "split_sources": [],
            "recovered_parent_instances": [],
            "anomalous_area_instances": [],
            "resolved_parent_polygons": {},
            "resolved_group_ids": {},
        }
        if not instance_masks:
            for trk in self._full_frame_tracks.values():
                trk.frames_missing += 1
            return {}

        ordered_labels = list(instance_masks.keys())
        raw_masks = [
            np.asarray(instance_masks[lbl], dtype=bool) for lbl in ordered_labels
        ]
        exclusive_parents = make_instance_masks_exclusive(raw_masks)

        active_masks: Dict[str, np.ndarray] = {}
        active_polys: Dict[str, List[Tuple[float, float]]] = {}
        active_gids: Dict[str, Optional[int | str]] = dict(group_ids or {})
        for lbl, raw_m, excl_m in zip(ordered_labels, raw_masks, exclusive_parents):
            if not np.any(excl_m):
                continue
            active_masks[lbl] = excl_m
            orig_poly = list((parent_polygons or {}).get(lbl) or [])
            # Recompute exterior parent polygon whenever overlap carving modified the mask.
            if (
                int(np.count_nonzero(excl_m)) < int(np.count_nonzero(raw_m))
                or not orig_poly
            ):
                active_polys[lbl] = self._mask_to_largest_polygon(
                    excl_m, epsilon=self.config.polygon_epsilon
                )
            else:
                active_polys[lbl] = [(float(x), float(y)) for x, y in orig_poly]

        ema_frozen: set[str] = set()
        split_sources: List[str] = []
        recovered_instances: List[str] = []

        # Detect and split merged multi-animal parent masks during close-contact occlusion.
        if self.config.split_merged_parent_masks and allow_merge_split and active_masks:
            missing_tracks = {
                lbl: trk
                for lbl, trk in self._full_frame_tracks.items()
                if lbl not in active_masks
                and trk.frames_missing < self.config.merged_max_gap_frames
            }
            claimed_missing: set[str] = set()
            for lbl_a in list(active_masks.keys()):
                mask_a = active_masks[lbl_a]
                area_a = int(np.count_nonzero(mask_a))
                H_m, W_m = mask_a.shape
                partners: List[str] = []

                # Trigger 1: Unobserved instance has keypoints directly inside mask_a while lbl_a also has keypoints.
                kps_map = keypoints_by_instance or {}
                kps_a_in = [
                    (kx, ky)
                    for kx, ky in (kps_map.get(lbl_a) or {}).values()
                    if 0 <= int(round(ky)) < H_m
                    and 0 <= int(round(kx)) < W_m
                    and mask_a[int(round(ky)), int(round(kx))]
                ]
                if kps_a_in:
                    for cand_lbl, cand_kps in kps_map.items():
                        if (
                            cand_lbl == lbl_a
                            or cand_lbl in active_masks
                            or cand_lbl in claimed_missing
                        ):
                            continue
                        if any(
                            0 <= int(round(ky)) < H_m
                            and 0 <= int(round(kx)) < W_m
                            and mask_a[int(round(ky)), int(round(kx))]
                            for kx, ky in (cand_kps or {}).values()
                        ):
                            partners.append(cand_lbl)

                # Trigger 2: Area surge on lbl_a coinciding with a recently tracked missing neighbor.
                trk_a = self._full_frame_tracks.get(lbl_a)
                if (
                    trk_a is not None
                    and area_a
                    >= self.config.merged_area_ratio_threshold
                    * max(16.0, trk_a.ema_area)
                ):
                    ys_a, xs_a = np.nonzero(mask_a)
                    for lbl_b, trk_b in missing_tracks.items():
                        if lbl_b in claimed_missing or lbl_b in partners:
                            continue
                        px_b = trk_b.centroid_x + trk_b.vel_x
                        py_b = trk_b.centroid_y + trk_b.vel_y
                        px_i = int(np.clip(round(px_b), 0, W_m - 1))
                        py_i = int(np.clip(round(py_b), 0, H_m - 1))
                        if mask_a[py_i, px_i]:
                            dist_b = 0.0
                        else:
                            dist_b = float(
                                np.sqrt(np.min((xs_a - px_b) ** 2 + (ys_a - py_b) ** 2))
                            )
                        reach_b = 0.65 * math.sqrt(max(16.0, trk_b.ema_area))
                        if dist_b <= reach_b and area_a >= 0.70 * (
                            trk_a.ema_area + trk_b.ema_area
                        ):
                            partners.append(lbl_b)

                if not partners:
                    continue

                split_res = self._split_merged_parent_blob(
                    frame_rgb,
                    mask_a,
                    [lbl_a, *partners],
                    keypoints_by_instance=keypoints_by_instance,
                )
                if split_res is None:
                    ema_frozen.add(lbl_a)
                    continue

                active_masks[lbl_a] = split_res[lbl_a]
                active_polys[lbl_a] = self._mask_to_largest_polygon(
                    split_res[lbl_a], epsilon=self.config.polygon_epsilon
                )
                ema_frozen.add(lbl_a)
                split_sources.append(lbl_a)
                for lbl_b in partners:
                    claimed_missing.add(lbl_b)
                    if self.config.recover_missing_merged_instances:
                        active_masks[lbl_b] = split_res[lbl_b]
                        active_polys[lbl_b] = self._mask_to_largest_polygon(
                            split_res[lbl_b], epsilon=self.config.polygon_epsilon
                        )
                        if (
                            lbl_b not in active_gids
                            and lbl_b in self._full_frame_tracks
                        ):
                            active_gids[lbl_b] = self._full_frame_tracks[
                                lbl_b
                            ].last_group_id
                        ema_frozen.add(lbl_b)
                        recovered_instances.append(lbl_b)

        # Anomalous parent area guardrail: freeze prototype EMA on abrupt unsplit jumps/occlusions.
        anomalous_instances: List[str] = []
        for lbl, msk in active_masks.items():
            trk = self._full_frame_tracks.get(lbl)
            if trk is None or trk.ema_area <= 8.0:
                continue
            ratio = float(np.count_nonzero(msk)) / float(trk.ema_area)
            min_ratio = 1.0 / max(
                1.1, self.config.anomalous_area_ema_freeze_ratio * 1.55
            )
            if (
                ratio >= self.config.anomalous_area_ema_freeze_ratio
                or ratio <= min_ratio
            ):
                ema_frozen.add(lbl)
                if lbl not in split_sources and lbl not in recovered_instances:
                    anomalous_instances.append(lbl)

        frame_crops: Dict[str, _InstanceCrop] = {}
        for lbl, excl_mask in active_masks.items():
            if not np.any(excl_mask):
                continue
            c_obj = _prepare_instance_crop(
                frame_rgb,
                excl_mask,
                crop_size=self.config.crop_size,
                padding_ratio=self.config.crop_padding_ratio,
            )
            if (
                c_obj is not None
                and int(np.count_nonzero(c_obj.crop_mask))
                >= self.config.min_part_area_px
            ):
                frame_crops[lbl] = c_obj

        frame_feats = self._extract_crops_features_batch(frame_crops)

        results: Dict[str, Dict[str, PartPrediction]] = {}
        all_part_confs: List[float] = []
        for lbl, excl_mask in active_masks.items():
            if lbl not in frame_crops:
                results[lbl] = {}
                continue
            c_mask_lbl = frame_crops[lbl].crop_mask
            n_cc_lbl, _ = cv2.connectedComponents(
                c_mask_lbl.astype(np.uint8), connectivity=8
            )
            has_single_explicit_parent = bool(
                (parent_polygons and parent_polygons.get(lbl))
                or lbl in split_sources
                or lbl in recovered_instances
            )
            eff_parent_poly = (
                None
                if (n_cc_lbl > 2 and not has_single_explicit_parent)
                else active_polys.get(lbl)
            )
            eff_vel = (
                velocities_by_instance.get(lbl)
                if velocities_by_instance is not None
                else None
            )
            if eff_vel is None and lbl in self._full_frame_tracks:
                prev_trk_v = self._full_frame_tracks[lbl]
                ys_v, xs_v = np.nonzero(excl_mask)
                if xs_v.size > 0:
                    dt_v = float(max(1, prev_trk_v.frames_missing + 1))
                    ivx = (float(xs_v.mean()) - prev_trk_v.centroid_x) / dt_v
                    ivy = (float(ys_v.mean()) - prev_trk_v.centroid_y) / dt_v
                    eff_vel = (
                        0.45 * prev_trk_v.vel_x + 0.55 * ivx,
                        0.45 * prev_trk_v.vel_y + 0.55 * ivy,
                    )
            preds_i = self.segment_instance(
                frame_rgb,
                lbl,
                excl_mask,
                keypoints=(keypoints_by_instance or {}).get(lbl),
                skeleton_edges=skeleton_edges,
                parent_polygon=eff_parent_poly,
                group_id=active_gids.get(lbl),
                freeze_ema=(lbl in ema_frozen),
                precomputed_crop=frame_crops[lbl],
                precomputed_features=frame_feats.get(lbl),
                velocity_xy=eff_vel,
            )
            results[lbl] = preds_i
            for pr in preds_i.values():
                all_part_confs.append(float(pr.confidence))

        # Update full-frame geometry & Lab appearance history for subsequent frames.
        for lbl, trk in list(self._full_frame_tracks.items()):
            if lbl not in active_masks:
                trk.frames_missing += 1

        for lbl, msk in active_masks.items():
            ys_i, xs_i = np.nonzero(msk)
            if xs_i.size == 0:
                continue
            cx_cur = float(xs_i.mean())
            cy_cur = float(ys_i.mean())
            area_cur = float(xs_i.size)
            bbox_i = tight_mask_bbox(msk)
            if bbox_i is not None:
                bx0, by0, bx1, by1 = bbox_i
                sub_lab = cv2.cvtColor(
                    np.asarray(frame_rgb[by0:by1, bx0:bx1], dtype=np.uint8),
                    cv2.COLOR_RGB2LAB,
                ).astype(np.float32)
                mean_lab = sub_lab[msk[by0:by1, bx0:bx1]].mean(axis=0)
            else:
                mean_lab = np.array([128.0, 128.0, 128.0], dtype=np.float32)

            prev_trk = self._full_frame_tracks.get(lbl)
            if prev_trk is None:
                self._full_frame_tracks[lbl] = _FullFrameInstanceTrack(
                    centroid_x=cx_cur,
                    centroid_y=cy_cur,
                    vel_x=0.0,
                    vel_y=0.0,
                    ema_area=area_cur,
                    mean_lab=mean_lab.astype(np.float32),
                    last_group_id=active_gids.get(lbl),
                    frames_missing=0,
                )
            else:
                step_dt = max(1, prev_trk.frames_missing + 1)
                inst_vx = (cx_cur - prev_trk.centroid_x) / float(step_dt)
                inst_vy = (cy_cur - prev_trk.centroid_y) / float(step_dt)
                vel_blend = 0.25 if lbl in ema_frozen else 0.55
                prev_trk.vel_x = (
                    1.0 - vel_blend
                ) * prev_trk.vel_x + vel_blend * inst_vx
                prev_trk.vel_y = (
                    1.0 - vel_blend
                ) * prev_trk.vel_y + vel_blend * inst_vy
                prev_trk.centroid_x = cx_cur
                prev_trk.centroid_y = cy_cur
                if lbl not in ema_frozen:
                    prev_trk.ema_area = 0.80 * prev_trk.ema_area + 0.20 * area_cur
                    prev_trk.mean_lab = (
                        0.85 * prev_trk.mean_lab + 0.15 * mean_lab
                    ).astype(np.float32)
                if active_gids.get(lbl) is not None:
                    prev_trk.last_group_id = active_gids.get(lbl)
                prev_trk.frames_missing = 0

        polarity_ambiguous_instances: List[str] = []
        polarity_margins: List[float] = []
        for lbl in active_masks:
            reg_i = self._last_registration_by_instance.get(lbl)
            if reg_i is not None and hasattr(reg_i, "metrics"):
                m_i = reg_i.metrics
                polarity_margins.append(float(getattr(m_i, "polarity_margin", 1.0)))
                if bool(getattr(m_i, "polarity_ambiguous", False)):
                    polarity_ambiguous_instances.append(lbl)

        mean_conf = float(np.mean(all_part_confs)) if all_part_confs else 1.0
        min_conf = float(np.min(all_part_confs)) if all_part_confs else 1.0
        uncertainty = float(
            np.clip(
                (1.0 - 0.55 * min_conf - 0.45 * mean_conf)
                + (0.25 if anomalous_instances else 0.0)
                + (0.25 if polarity_ambiguous_instances else 0.0),
                0.0,
                1.0,
            )
        )
        self.last_frame_diagnostics = {
            "split_sources": split_sources,
            "recovered_parent_instances": recovered_instances,
            "anomalous_area_instances": anomalous_instances,
            "polarity_ambiguous_instances": polarity_ambiguous_instances,
            "min_polarity_margin": (
                round(float(min(polarity_margins)), 4) if polarity_margins else 1.0
            ),
            "resolved_parent_polygons": active_polys,
            "resolved_group_ids": active_gids,
            "mean_part_confidence": round(mean_conf, 4),
            "min_part_confidence": round(min_conf, 4),
            "uncertainty_score": round(uncertainty, 4),
        }
        return results


def _runtime_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "y"}:
        return True
    if text in {"0", "false", "no", "off", "n"}:
        return False
    return default


class InstanceBodyPartVideoProcessor:
    """Video processor that segments body parts inside tracked instances across a video."""

    _RUNTIME_KWARG_EXCLUDE: ClassVar[set[str]] = {
        "results_folder",
        "start_frame",
        "end_frame",
        "step",
        "mem_every",
        "point_tracking",
        "has_occlusion",
        "save_video_with_color_mask",
        "is_cutie",
        "is_new_segment",
        "pred_worker",
        "stop_event",
    }

    def __init__(self, video_path: str, *args: Any, **kwargs: Any) -> None:
        _ = args
        from annolid.data.videos import CV2Video
        from annolid.features.dino_models import (
            DEFAULT_DINOV3_MODEL_ID,
            resolve_dino_model_from_runtime,
        )

        self.video_path = str(video_path)
        self.video_loader = CV2Video(self.video_path)
        self.num_frames = int(self.video_loader.total_frames())
        self.video_height = int(self.video_loader.get_height())
        self.video_width = int(self.video_loader.get_width())
        self.results_folder = Path(
            kwargs.get("results_folder") or Path(video_path).with_suffix("")
        )
        self.results_folder.mkdir(parents=True, exist_ok=True)
        self.pred_worker: Optional[Any] = kwargs.get("pred_worker")
        self._stop_event: Optional[Any] = kwargs.get("stop_event")
        self.skeleton_edges: Tuple[Tuple[str, str], ...] = tuple(
            kwargs.get("skeleton_edges") or ()
        )

        runtime = {
            k: v for k, v in kwargs.items() if k not in self._RUNTIME_KWARG_EXCLUDE
        }
        explicit_config = runtime.get("body_part_config")
        if isinstance(explicit_config, BodyPartSegmentationConfig):
            self.config = explicit_config
        else:
            model_name = resolve_dino_model_from_runtime(
                runtime, fallback=DEFAULT_DINOV3_MODEL_ID
            )
            part_names_raw = runtime.get(
                "body_part_names", runtime.get("part_names", ())
            )
            if isinstance(part_names_raw, str):
                part_names = tuple(
                    p.strip() for p in part_names_raw.split(",") if p.strip()
                )
            else:
                part_names = tuple(
                    str(p).strip() for p in (part_names_raw or ()) if str(p).strip()
                )

            part_full_raw = runtime.get(
                "body_part_partition_full_instance",
                runtime.get("partition_full_instance", None),
            )
            part_full = None if part_full_raw is None else _runtime_bool(part_full_raw)
            self.config = BodyPartSegmentationConfig(
                mode=str(runtime.get("body_part_mode", runtime.get("mode", "auto"))),
                feature_backend=str(
                    runtime.get(
                        "body_part_feature_backend",
                        runtime.get("feature_backend", "fast"),
                    )
                ),
                model_name=model_name,
                crop_size=int(
                    runtime.get("body_part_crop_size", runtime.get("crop_size", 224))
                ),
                crop_padding_ratio=float(
                    runtime.get(
                        "body_part_crop_padding_ratio",
                        runtime.get("crop_padding_ratio", 0.12),
                    )
                ),
                num_parts=int(
                    runtime.get("body_part_num_parts", runtime.get("num_parts", 3))
                ),
                part_names=part_names,
                keypoint_granularity=str(
                    runtime.get(
                        "body_part_keypoint_granularity",
                        runtime.get("keypoint_granularity", "coarse"),
                    )
                ),
                keypoint_part_map=dict(runtime.get("keypoint_part_map") or {}),
                partition_full_instance=part_full,
                share_seed_across_instances=_runtime_bool(
                    runtime.get("share_seed_across_instances", True), default=True
                ),
                appearance_weight=float(runtime.get("appearance_weight", 1.0)),
                canonical_prior_weight=float(
                    runtime.get("canonical_prior_weight", 0.55)
                ),
                temporal_prior_weight=float(runtime.get("temporal_prior_weight", 0.25)),
                geodesic_edge_weight=float(runtime.get("geodesic_edge_weight", 3.5)),
                max_part_area_growth=float(runtime.get("max_part_area_growth", 2.5)),
                min_part_area_px=int(runtime.get("min_part_area_px", 6)),
                boundary_refine=_runtime_bool(
                    runtime.get("boundary_refine", True), default=True
                ),
                crf_refine=_runtime_bool(
                    runtime.get(
                        "body_part_crf_refine", runtime.get("crf_refine", False)
                    )
                ),
                crf_backend=str(runtime.get("crf_backend", "opencv")),
                polygon_epsilon=float(
                    runtime.get(
                        "epsilon_for_polygon", runtime.get("polygon_epsilon", 1.0)
                    )
                ),
                split_merged_parent_masks=_runtime_bool(
                    runtime.get("split_merged_parent_masks", True), default=True
                ),
                recover_missing_merged_instances=_runtime_bool(
                    runtime.get("recover_missing_merged_instances", True), default=True
                ),
                qualify_label_with_instance=_runtime_bool(
                    runtime.get("qualify_label_with_instance", False)
                ),
                persist_json=_runtime_bool(runtime.get("persist_json", False)),
                device=(
                    "cpu"
                    if _runtime_bool(runtime.get("use_cpu_only", False))
                    else runtime.get("device")
                ),
                atlas_camera_view=str(
                    runtime.get(
                        "atlas_camera_view",
                        runtime.get("camera_view", "auto"),
                    )
                ),
                atlas_granularity=str(runtime.get("atlas_granularity", "semantic")),
                atlas_tail_mode=str(runtime.get("atlas_tail_mode", "auto")),
                atlas_polarity_override=str(
                    runtime.get("atlas_polarity_override", "auto")
                ),
                atlas_work_size=int(runtime.get("atlas_work_size", 96)),
                morph_net_checkpoint=(
                    str(runtime["morph_net_checkpoint"]).strip()
                    if runtime.get("morph_net_checkpoint")
                    else None
                ),
                emit_estimated_keypoints=_runtime_bool(
                    runtime.get("emit_estimated_keypoints", False)
                ),
            )
        self.segmenter = InstanceBodyPartSegmenter(
            config=self.config,
            extractor=kwargs.get("extractor"),
        )
        self.last_summary: Dict[str, Any] = {}

    def set_pred_worker(self, pred_worker: Any) -> None:
        self.pred_worker = pred_worker

    def get_total_frames(self) -> int:
        return int(self.num_frames)

    def cleanup(self) -> None:
        try:
            self.video_loader.release()
        except (AttributeError, OSError, RuntimeError, cv2.error):
            logger.debug(
                "Failed to release video loader during cleanup",
                exc_info=True,
            )

    def _resolve_stop_event(self) -> Optional[Any]:
        if self._stop_event is not None:
            return self._stop_event
        worker = self.pred_worker
        if worker is not None:
            ev = getattr(worker, "stop_event", None)
            if ev is not None:
                return ev
            return getattr(worker, "_stop_event", None)
        return None

    def _should_stop(self) -> bool:
        ev = self._resolve_stop_event()
        if ev is not None and hasattr(ev, "is_set") and ev.is_set():
            return True
        worker = self.pred_worker
        if worker is not None:
            for attr in ("is_stopped", "is_stop_requested"):
                fn = getattr(worker, attr, None)
                if callable(fn):
                    try:
                        if bool(fn()):
                            return True
                    except (AttributeError, RuntimeError, TypeError, ValueError):
                        logger.debug(
                            "Failed to query worker stop state via %s",
                            attr,
                            exc_info=True,
                        )
        return False

    def _report_progress(self, percent: int, message: str = "") -> None:
        worker = self.pred_worker
        if worker is None:
            return
        sig = getattr(worker, "progress_reported", None)
        if sig is not None and hasattr(sig, "emit"):
            try:
                sig.emit(int(max(0, min(100, percent))))
            except (AttributeError, RuntimeError, TypeError):
                logger.debug(
                    "Failed to emit progress_reported signal",
                    exc_info=True,
                )
        if message:
            msg_sig = getattr(worker, "message_reported", None)
            if msg_sig is not None and hasattr(msg_sig, "emit"):
                try:
                    msg_sig.emit(str(message))
                except (AttributeError, RuntimeError, TypeError):
                    logger.debug(
                        "Failed to emit message_reported signal",
                        exc_info=True,
                    )

    def _discover_annotated_frames(self) -> Dict[int, Path]:
        frames: Dict[int, Path] = {}
        stem = self.results_folder.name
        for name in sorted(os.listdir(self.results_folder)):
            if not name.lower().endswith(".json"):
                continue
            m = re.search(r"(\d+)(?=\.json$)", name)
            if m is None:
                continue
            fnum = int(m.group(1))
            if fnum >= 0 and (self.num_frames <= 0 or fnum < self.num_frames):
                frames[fnum] = self.results_folder / name

        store = AnnotationStore.for_frame_path(
            self.results_folder / f"{stem}_000000000.json"
        )
        if store.store_path.exists():
            for fnum in store.iter_frame_numbers_fast():
                idx = int(fnum)
                if idx >= 0 and (self.num_frames <= 0 or idx < self.num_frames):
                    frames.setdefault(
                        idx, self.results_folder / f"{stem}_{idx:09d}.json"
                    )
        return dict(sorted(frames.items()))

    def _write_updated_frame_payload(
        self,
        frame_number: int,
        frame_path: Path,
        payload: Dict[str, Any],
    ) -> None:
        import json as _json

        store = AnnotationStore.for_frame_path(frame_path)
        record = dict(payload)
        record["frame"] = int(frame_number)
        if not record.get("imagePath"):
            record["imagePath"] = f"{self.results_folder.name}_{frame_number:09d}.png"

        if frame_path.exists():
            is_stub = False
            try:
                raw_disk = _json.loads(frame_path.read_text(encoding="utf-8"))
                is_stub = isinstance(raw_disk, dict) and "annotation_store" in raw_disk
            except (OSError, TypeError, ValueError):
                logger.debug(
                    "Failed to inspect existing frame JSON stub at %s",
                    frame_path,
                    exc_info=True,
                )
                is_stub = False

            if is_stub:
                store.put_frame(int(frame_number), record)
                store.write_stub(frame_path, int(frame_number), record)
            else:
                atomic_write_json(frame_path, payload, indent=2, ensure_ascii=False)
                if store.store_path.exists():
                    store.put_frame(int(frame_number), record)
            return

        store.put_frame(int(frame_number), record)
        if self.config.persist_json:
            atomic_write_json(frame_path, payload, indent=2, ensure_ascii=False)

    def process_video(self, *args: Any, **kwargs: Any) -> str:
        """Alias compatible with keypoint/second-pass video processors."""
        return self.process_video_frames(*args, **kwargs)

    def process_video_frames(self, *args: Any, **kwargs: Any) -> str:
        with AnnotationStore.write_session(self.results_folder):
            return self._process_video_frames_impl(*args, **kwargs)

    def _process_video_frames_impl(self, *args: Any, **kwargs: Any) -> str:
        _ = args
        if kwargs.get("stop_event") is not None:
            self._stop_event = kwargs["stop_event"]
        if kwargs.get("pred_worker") is not None and self.pred_worker is None:
            self.pred_worker = kwargs["pred_worker"]
        if self._should_stop():
            return "Body-part segmentation stopped by user."

        frame_paths = self._discover_annotated_frames()
        if not frame_paths:
            return (
                f"No tracked instance annotations found in '{self.results_folder}'. "
                "Track instances first (e.g. with Cutie, SAM2/SAM3, or YOLO), then segment body parts."
            )

        start_frame = max(0, int(kwargs.get("start_frame", min(frame_paths))))
        end_arg = kwargs.get("end_frame")
        if end_arg is None:
            end_frame = max(frame_paths)
        elif int(end_arg) < 0:
            end_frame = (
                max(0, self.num_frames - 1) if self.num_frames > 0 else max(frame_paths)
            )
        else:
            end_frame = (
                min(self.num_frames - 1, int(end_arg))
                if self.num_frames > 0
                else int(end_arg)
            )
        step = max(1, int(kwargs.get("step", 1) or 1))

        stop_event = self._resolve_stop_event()
        from annolid.utils.cancellation import torch_cancellable_forward

        backbone = (
            getattr(self.segmenter._extractor, "model", None)
            if self.segmenter._extractor is not None
            else None
        )

        # Pass 1: Fit seed frames that contain manual/explicit body-part polygons.
        seed_frames_fitted = 0
        seed_snapshots: Dict[int, Dict[str, _TemporalInstanceState]] = {}
        if self.config.mode in {"auto", "seeded"}:
            for fnum, fpath in frame_paths.items():
                if self._should_stop():
                    return "Body-part segmentation stopped by user."
                has_png = fpath.with_suffix(".png").exists()
                try:
                    payload = load_labelme_json(fpath)
                except (FileNotFoundError, AnnotationStoreError, ValueError):
                    continue
                shapes_raw = payload.get("shapes") or []
                has_explicit_part = any(
                    isinstance(s, Mapping) and is_body_part_shape_payload(s)
                    for s in shapes_raw
                )
                if not has_png and not has_explicit_part:
                    continue
                (
                    p_masks,
                    _p_polys,
                    _p_gids,
                    s_parts,
                    s_kps,
                ) = parse_frame_instances_and_seed_parts(
                    payload,
                    default_height=self.video_height,
                    default_width=self.video_width,
                    infer_nested_seeds=has_png,
                )
                if not p_masks or not s_parts:
                    continue
                frame_rgb = self.video_loader.load_frame(int(fnum))
                if backbone is None and self.config.feature_backend in {
                    "dino",
                    "hybrid",
                }:
                    backbone = getattr(self.segmenter.extractor, "model", None)
                with torch_cancellable_forward(backbone, stop_event):
                    built = self.segmenter.fit_seed_frame(
                        frame_rgb,
                        p_masks,
                        s_parts,
                        keypoints_by_instance=s_kps,
                    )
                if built > 0:
                    seed_frames_fitted += 1
                    seed_snapshots[int(fnum)] = {
                        k_s: _TemporalInstanceState(
                            pose=st_s.pose,
                            part_labels=st_s.part_labels,
                            work_probs=st_s.work_probs.copy(),
                            u_grid=st_s.u_grid,
                            v_grid=st_s.v_grid,
                        )
                        for k_s, st_s in self.segmenter._temporal_states.items()
                    }

        # Pass 2: Segment body parts inside tracked instances across target frame range.
        target_frames = [
            fnum
            for fnum in frame_paths
            if start_frame <= fnum <= end_frame and ((fnum - start_frame) % step == 0)
        ]
        if not target_frames:
            return "No tracked frames matched the requested frame range."

        # Pre-scan Cutie trajectories for 3D atlas / MorphNet modes so forward-in-time
        # locomotion velocities & the highest-confidence polarity anchor frame drive
        # bidirectional outward propagation.
        forward_velocities_by_frame: Dict[int, Dict[str, Tuple[float, float]]] = {}
        polarity_anchor_frame: Optional[int] = None
        atlas_anchor_poses: Dict[str, Any] = {}
        morph_anchor_headings: Dict[str, Tuple[float, float]] = {}

        if (
            self.config.mode in {"atlas_3d_syn", "morph_net", "atlas_hybrid"}
            and len(target_frames) >= 2
            and self.config.atlas_polarity_override == "auto"
        ):
            from annolid.segmentation.ants_registration import (
                prescan_atlas_polarity_anchor_and_velocities,
            )

            (
                polarity_anchor_frame,
                forward_velocities_by_frame,
                prescan_stopped,
            ) = prescan_atlas_polarity_anchor_and_velocities(
                target_frames,
                frame_paths,
                video_height=self.video_height,
                video_width=self.video_width,
                should_stop=self._should_stop,
            )
            if prescan_stopped:
                return "Body-part segmentation stopped by user."

        # Bidirectional outward propagation when the earliest seed frame or polarity anchor
        # frame occurs after start_frame: sweep forward from pivot -> end, then backward!
        in_range_seeds = sorted(f for f in seed_snapshots if f in set(target_frames))
        if in_range_seeds and in_range_seeds[0] > target_frames[0]:
            pivot_seed = in_range_seeds[0]
            forward_pass = [f for f in target_frames if f >= pivot_seed]
            backward_pass = [f for f in reversed(target_frames) if f < pivot_seed]
            ordered_sweeps: List[Tuple[Optional[int], List[int]]] = [
                (pivot_seed, forward_pass),
                (pivot_seed, backward_pass),
            ]
        elif (
            polarity_anchor_frame is not None
            and polarity_anchor_frame > target_frames[0]
        ):
            forward_pass = [f for f in target_frames if f >= polarity_anchor_frame]
            backward_pass = [
                f for f in reversed(target_frames) if f < polarity_anchor_frame
            ]
            ordered_sweeps = [
                (None, forward_pass),
                (polarity_anchor_frame, backward_pass),
            ]
        else:
            ordered_sweeps = [(None, target_frames)]

        self.segmenter.reset_temporal_state()
        frames_processed = 0
        instances_segmented = 0
        parts_emitted = 0
        merged_parent_splits = 0
        recovered_parent_instances = 0
        anomalous_parent_frames = 0
        polarity_ambiguous_frames = 0
        part_counts: Dict[str, int] = defaultdict(int)
        modes_used: set[str] = set()
        frame_uncertainties: List[Tuple[float, int]] = []
        reg_dice_values: List[float] = []
        keypoints_emitted = 0

        total_targets = max(1, len(target_frames))
        done_count = 0
        for anchor_seed, sweep_frames in ordered_sweeps:
            if not sweep_frames:
                continue
            self.segmenter.reset_temporal_state()
            if anchor_seed is not None and anchor_seed in seed_snapshots:
                for k_s, st_s in seed_snapshots[anchor_seed].items():
                    self.segmenter._temporal_states[k_s] = _TemporalInstanceState(
                        pose=st_s.pose,
                        part_labels=st_s.part_labels,
                        work_probs=st_s.work_probs.copy(),
                        u_grid=st_s.u_grid,
                        v_grid=st_s.v_grid,
                    )
            elif (
                anchor_seed is not None
                and polarity_anchor_frame is not None
                and anchor_seed == polarity_anchor_frame
            ):
                if self.segmenter._atlas_registrar is not None and atlas_anchor_poses:
                    for k_a, p_a in atlas_anchor_poses.items():
                        self.segmenter._atlas_registrar._last_pose_by_instance[k_a] = (
                            p_a
                        )
                if (
                    self.segmenter._morph_predictor is not None
                    and morph_anchor_headings
                ):
                    for k_m, h_m in morph_anchor_headings.items():
                        self.segmenter._morph_predictor._last_heading_by_instance[
                            k_m
                        ] = h_m
            for fnum in sweep_frames:
                done_count += 1
                idx = done_count
                if self._should_stop():
                    return "Body-part segmentation stopped by user."
                fpath = frame_paths[fnum]
                try:
                    payload = load_labelme_json(fpath)
                except (FileNotFoundError, AnnotationStoreError, ValueError):
                    continue

                has_png = fpath.with_suffix(".png").exists()
                parse_payload = payload
                raw_shapes_for_parse = payload.get("shapes")
                if isinstance(raw_shapes_for_parse, list) and any(
                    isinstance(sh, Mapping)
                    and str(sh.get("description") or "") == "Mouse3DAtlasKeypoint"
                    for sh in raw_shapes_for_parse
                ):
                    parse_payload = dict(payload)
                    parse_payload["shapes"] = [
                        sh
                        for sh in raw_shapes_for_parse
                        if not (
                            isinstance(sh, Mapping)
                            and str(sh.get("description") or "")
                            == "Mouse3DAtlasKeypoint"
                        )
                    ]
                (
                    p_masks,
                    p_polys,
                    p_gids,
                    s_parts,
                    kps_by_inst,
                ) = parse_frame_instances_and_seed_parts(
                    parse_payload,
                    default_height=self.video_height,
                    default_width=self.video_width,
                    infer_nested_seeds=has_png,
                )
                if not p_masks:
                    continue

                frame_rgb = self.video_loader.load_frame(int(fnum))
                if backbone is None and self.config.feature_backend in {
                    "dino",
                    "hybrid",
                }:
                    backbone = getattr(self.segmenter.extractor, "model", None)

                with torch_cancellable_forward(backbone, stop_event):
                    preds_by_inst = self.segmenter.segment_frame(
                        frame_rgb,
                        p_masks,
                        keypoints_by_instance=kps_by_inst,
                        skeleton_edges=self.skeleton_edges,
                        parent_polygons=p_polys,
                        group_ids=p_gids,
                        allow_merge_split=not has_png,
                        velocities_by_instance=forward_velocities_by_frame.get(
                            int(fnum)
                        ),
                    )
                if self._should_stop():
                    return "Body-part segmentation stopped by user."

                # Snapshot anchor-frame 3D pose & MorphNet heading for the backward pass!
                if (
                    polarity_anchor_frame is not None
                    and int(fnum) == polarity_anchor_frame
                    and not atlas_anchor_poses
                    and not morph_anchor_headings
                ):
                    if self.segmenter._atlas_registrar is not None:
                        from annolid.segmentation.mouse_3d_atlas import Mouse3DPose

                        for (
                            k_a,
                            p_a,
                        ) in self.segmenter._atlas_registrar._last_pose_by_instance.items():
                            atlas_anchor_poses[k_a] = Mouse3DPose(**p_a.to_dict())
                    if self.segmenter._morph_predictor is not None:
                        morph_anchor_headings.update(
                            self.segmenter._morph_predictor._last_heading_by_instance
                        )

                diag = self.segmenter.last_frame_diagnostics
                split_sources_set = set(diag.get("split_sources") or ())
                rec_parents_list = list(diag.get("recovered_parent_instances") or ())
                resolved_polys = diag.get("resolved_parent_polygons") or {}
                resolved_gids = diag.get("resolved_group_ids") or {}
                if split_sources_set:
                    merged_parent_splits += len(split_sources_set)
                if rec_parents_list:
                    recovered_parent_instances += len(rec_parents_list)
                if diag.get("anomalous_area_instances"):
                    anomalous_parent_frames += 1
                if diag.get("polarity_ambiguous_instances"):
                    polarity_ambiguous_frames += 1
                unc_val = float(diag.get("uncertainty_score") or 0.0)
                if unc_val >= 0.25 and not has_png:
                    frame_uncertainties.append((unc_val, int(fnum)))

                for inst_lbl in preds_by_inst:
                    modes_used.add(
                        self.segmenter._resolve_mode_for_instance(
                            inst_lbl, kps_by_inst.get(inst_lbl)
                        )
                    )

                # Merge predicted body-part shapes while preserving non-body-part shapes & manual seeds!
                existing_shapes = payload.get("shapes") or []
                kept_shapes: List[Dict[str, Any]] = []
                for shape in existing_shapes:
                    if not isinstance(shape, Mapping):
                        continue
                    if is_body_part_shape_payload(shape):
                        # On manual seed frames, preserve manual seed parts if user drew them;
                        # on predicted frames, replace body parts cleanly.
                        if (
                            has_png
                            and str(shape.get("description") or "")
                            != "InstanceBodyPartSeg"
                        ):
                            kept_shapes.append(dict(shape))
                        continue
                    if (
                        self.config.emit_estimated_keypoints
                        and str(shape.get("description") or "")
                        == "Mouse3DAtlasKeypoint"
                    ):
                        continue
                    # If a shape on a manual frame was auto-inferred as a nested seed part, keep it
                    # promoted with proper body-part metadata so downstream tools treat it cleanly!
                    if has_png and s_parts:
                        raw_lbl = str(shape.get("label") or "").strip()
                        matched_parent = next(
                            (
                                p_name
                                for p_name, part_dict in s_parts.items()
                                if raw_lbl in part_dict and raw_lbl != p_name
                            ),
                            None,
                        )
                        if (
                            matched_parent is not None
                            and str(shape.get("shape_type") or "").lower() == "polygon"
                        ):
                            promoted = dict(shape)
                            promoted.update(
                                build_body_part_shape_dict(
                                    points=list(shape.get("points") or []),
                                    parent_instance=matched_parent,
                                    part_label=raw_lbl,
                                    group_id=(
                                        shape.get("group_id")
                                        if shape.get("group_id") is not None
                                        else p_gids.get(matched_parent)
                                    ),
                                    confidence=1.0,
                                    mode="manual_seed",
                                    description=str(
                                        shape.get("description") or "manual_seed"
                                    ),
                                )
                            )
                            kept_shapes.append(promoted)
                            continue

                    shape_copy = dict(shape)
                    if (
                        not has_png
                        and split_sources_set
                        and not is_zone_shape_payload(shape_copy)
                        and str(shape_copy.get("shape_type") or "polygon").lower()
                        == "polygon"
                    ):
                        s_inst = str(
                            shape_copy.get("instance_label")
                            or shape_copy.get("label")
                            or ""
                        ).strip()
                        matched_split = s_inst if s_inst in split_sources_set else None
                        if (
                            matched_split is None
                            and shape_copy.get("group_id") is not None
                        ):
                            s_gid = str(shape_copy.get("group_id")).strip()
                            matched_split = next(
                                (
                                    src
                                    for src in split_sources_set
                                    if p_gids.get(src) is not None
                                    and str(p_gids.get(src)).strip() == s_gid
                                ),
                                None,
                            )
                        if matched_split is not None and resolved_polys.get(
                            matched_split
                        ):
                            shape_copy["points"] = [
                                [float(x), float(y)]
                                for x, y in resolved_polys[matched_split]
                            ]
                    kept_shapes.append(shape_copy)

                if not has_png and rec_parents_list:
                    for rec_lbl in rec_parents_list:
                        rec_poly = resolved_polys.get(rec_lbl)
                        if not rec_poly or len(rec_poly) < 3:
                            continue
                        kept_shapes.append(
                            {
                                "label": rec_lbl,
                                "instance_label": rec_lbl,
                                "group_id": resolved_gids.get(rec_lbl),
                                "shape_type": "polygon",
                                "points": [[float(x), float(y)] for x, y in rec_poly],
                                "flags": {"recovered_merged_parent": True},
                                "description": "RecoveredMergedParent",
                            }
                        )

                # Build set of (parent, part) already covered by preserved manual seed shapes on this frame.
                manual_covered = {
                    (
                        extract_body_part_parent_instance(s),
                        extract_body_part_label(s),
                    )
                    for s in kept_shapes
                    if is_body_part_shape_payload(s)
                }

                new_part_shapes: List[Dict[str, Any]] = []
                for inst_lbl, part_preds in preds_by_inst.items():
                    if part_preds:
                        instances_segmented += 1
                    for part_lbl, pred in part_preds.items():
                        if (inst_lbl, part_lbl) in manual_covered:
                            continue
                        label_override = (
                            f"{inst_lbl}:{part_lbl}"
                            if self.config.qualify_label_with_instance
                            else part_lbl
                        )
                        mode_used = self.segmenter._resolve_mode_for_instance(
                            inst_lbl, kps_by_inst.get(inst_lbl)
                        )
                        part_polys = pred.polygons if pred.polygons else (pred.polygon,)
                        for sub_poly in part_polys:
                            new_part_shapes.append(
                                build_body_part_shape_dict(
                                    points=[[float(x), float(y)] for x, y in sub_poly],
                                    parent_instance=inst_lbl,
                                    part_label=part_lbl,
                                    group_id=pred.group_id,
                                    label_override=label_override,
                                    confidence=pred.confidence,
                                    area_ratio=pred.area_ratio,
                                    mode=mode_used,
                                )
                            )
                        parts_emitted += 1
                        part_counts[part_lbl] += 1

                    reg_res = self.segmenter._last_registration_by_instance.get(
                        inst_lbl
                    )
                    if reg_res is not None:
                        reg_dice_values.append(float(reg_res.metrics.dice_final))
                        if self.config.emit_estimated_keypoints and part_preds:
                            sample_pred = next(iter(part_preds.values()))
                            cx0, cy0, cx1, cy1 = sample_pred.crop_bbox
                            ch_b = max(1, cy1 - cy0)
                            cw_b = max(1, cx1 - cx0)
                            wh_b, ww_b = reg_res.work_part_probs.shape[1:]
                            inv_sx = float(cw_b) / float(max(1, ww_b))
                            inv_sy = float(ch_b) / float(max(1, wh_b))
                            kps_emit = dict(reg_res.keypoints_work)
                            if not kps_emit:
                                # Fallback: derive canonical 7 mouse keypoints from predicted part masks
                                from annolid.postprocessing.body_part_to_pose import (
                                    extract_pose_from_part_masks,
                                )

                                pm_dict = {
                                    pl: pr.crop_mask for pl, pr in part_preds.items()
                                }
                                derived_kps, _ = extract_pose_from_part_masks(pm_dict)
                                for kname, kpt in derived_kps.items():
                                    kps_emit[kname] = (
                                        float(kpt.x) / max(1e-6, inv_sx),
                                        float(kpt.y) / max(1e-6, inv_sy),
                                    )
                            for kname, (kwx, kwy) in kps_emit.items():
                                fx = float(cx0) + float(kwx) * inv_sx
                                fy = float(cy0) + float(kwy) * inv_sy
                                kp_label = (
                                    f"{inst_lbl}:{kname}"
                                    if self.config.qualify_label_with_instance
                                    else kname
                                )
                                new_part_shapes.append(
                                    {
                                        "label": kp_label,
                                        "points": [[round(fx, 2), round(fy, 2)]],
                                        "group_id": sample_pred.group_id,
                                        "shape_type": "point",
                                        "flags": {},
                                        "visible": True,
                                        "description": "Mouse3DAtlasKeypoint",
                                        "display_label": kname,
                                        "instance_label": inst_lbl,
                                        "score": round(
                                            float(reg_res.metrics.confidence), 4
                                        ),
                                    }
                                )
                                keypoints_emitted += 1

                # Re-anchor temporal state when passing through a subsequent manual seed frame!
                if fnum in seed_snapshots:
                    for k_s, st_s in seed_snapshots[fnum].items():
                        self.segmenter._temporal_states[k_s] = _TemporalInstanceState(
                            pose=st_s.pose,
                            part_labels=st_s.part_labels,
                            work_probs=st_s.work_probs.copy(),
                            u_grid=st_s.u_grid,
                            v_grid=st_s.v_grid,
                        )

                updated_payload = dict(payload)
                updated_payload["shapes"] = kept_shapes + new_part_shapes
                updated_payload.setdefault("imageHeight", self.video_height)
                updated_payload.setdefault("imageWidth", self.video_width)
                self._write_updated_frame_payload(fnum, fpath, updated_payload)
                frames_processed += 1
                self._report_progress(int(round(100.0 * idx / total_targets)))

        frame_uncertainties.sort(key=lambda item: (-item[0], item[1]))
        top_uncertain_frames = [f for _u, f in frame_uncertainties[:5]]

        self.last_summary = {
            "frames_processed": frames_processed,
            "seed_frames_fitted": seed_frames_fitted,
            "instances_segmented": instances_segmented,
            "parts_emitted": parts_emitted,
            "keypoints_emitted": keypoints_emitted,
            "mean_registration_dice": (
                round(float(np.mean(reg_dice_values)), 4) if reg_dice_values else None
            ),
            "merged_parent_splits": merged_parent_splits,
            "recovered_parent_instances": recovered_parent_instances,
            "anomalous_parent_frames": anomalous_parent_frames,
            "polarity_ambiguous_frames": polarity_ambiguous_frames,
            "polarity_anchor_frame": polarity_anchor_frame,
            "uncertain_frames": top_uncertain_frames,
            "part_counts": dict(sorted(part_counts.items())),
            "modes_used": sorted(modes_used),
        }
        return (
            f"Segmented {parts_emitted} body-part polygon(s) across "
            f"{frames_processed} frame(s) ({instances_segmented} instance observation(s))."
        )
