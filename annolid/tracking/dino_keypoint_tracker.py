"""Cutie + DINO tracker that outputs unified keypoint and mask annotations."""

from __future__ import annotations

from collections import OrderedDict
import math
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from annolid.data.videos import CV2Video as CV2Video
from annolid.features.dino_models import (
    DEFAULT_DINO_FEATURE_MODEL_ID,
    resolve_dino_model_from_runtime,
    resolve_dino_model_id,
    set_dino_model_on_runtime,
    supports_matryoshka_truncation,
)
from annolid.tracking.annotation_adapter import AnnotationAdapter as AnnotationAdapter
from annolid.tracking.configuration import CutieDinoTrackerConfig
from annolid.tracking.cutie_mask_manager import (
    CutieMaskManager as CutieMaskManager,
    MaskResult as MaskResult,
)
from annolid.tracking.dino_keypoint_geometry import (
    filter_candidates_by_tracking_constraints,
    handle_rejected_track_update,
    handle_track_miss_limits,
    initialize_structural_refs,
    initialize_symmetry_refs,
    refine_assigned_keypoint,
    refine_keypoint_xy,
    refine_keypoint_xy_from_connected_peak,
    resolve_track_motion_and_prior,
    satisfies_tracking_constraints,
    skeletal_stretch_ratio,
    structural_penalty,
    symmetry_penalty,
    update_symmetry_midpoints,
)
from annolid.tracking.dino_keypoint_processor import (
    DinoKeypointVideoProcessor,
    _register_tracker_namespace,
    build_keypoint_smoother,
    resolve_video_fps,
)
from annolid.tracking.dino_keypoint_scoring import (
    RegionCandidateBatch,
    UpdateScoringConfig,
    appearance_score,
    apply_external_correction_batch,
    avg_pool_descriptor_map,
    backward_consistency_score,
    backward_consistency_scores_batch,
    baseline_penalty,
    candidate_preselect_count,
    collect_appearance_codebook,
    compute_context_map,
    evaluate_region_candidates,
    evaluate_track_visibility_gates,
    initialize_seed_tracks,
    is_secondary_assignment_track,
    manual_anchor_weight,
    normalize_descriptor,
    part_shared_descriptor,
    part_shared_key,
    part_shared_weight,
    positionally_debias_feature_grid,
    prepare_matching_feature_grid,
    preselect_region_candidates,
    reference_descriptor,
    refresh_support_probes,
    resolve_assignments,
    resolve_assignments_greedy,
    resolve_assignments_hungarian,
    resolve_homologous_seed_descriptor,
    resolve_instance_region_feats,
    sample_point_descriptor,
    sample_support_probes,
    support_score,
    support_scores_batch,
    track_cell_key,
    update_accepted_track_state,
    update_appearance_codebook,
    update_manual_anchor_codebook,
    update_part_shared_descriptor,
    update_support_probe_mask_flags,
)
from annolid.tracking.dino_keypoint_types import (
    BodyPrior,
    Candidate,
    FrameMotionEstimate,
    KeypointTrack,
    MotionPrior,
    PixelFlowEstimate,
    PixelRefineOptions,
    RefineRegion,
    SupportProbe,
)
from annolid.tracking.dino_mask_roi import (
    apply_mask_descriptor,
    body_prior_penalty,
    build_mask_cache,
    compute_active_mask_relations,
    compute_body_prior,
    compute_body_priors,
    compute_instance_ref_spans,
    compute_mask_descriptor,
    crop_masks_for_roi,
    determine_roi,
    dilate_patch_mask,
    mask_similarity_bonus,
    mask_to_patch,
    multi_animal_instance_penalty,
    patch_to_pixel,
    pixel_to_patch,
    point_in_mask,
    prepare_multi_animal_instance_context,
    should_accept_body_prior,
    snap_point_to_mask,
)
from annolid.tracking.dino_motion_flow import (
    apply_pixel_flow_refinement,
    apply_pixel_region_template_refinement,
    compute_dense_optical_flow,
    compute_procrustes_angle,
    estimate_frame_motion,
    estimate_instance_constellation_rotations,
    intra_instance_crowding_penalty,
    motion_prior_penalty,
    predict_constellation_xy,
    prepare_motion_prior,
    procrustes_rotation_for_instance,
    should_accept_jump,
    track_pixel_flow,
    track_pixel_flow_batch,
)
from annolid.tracking.domain import InstanceRegistry
from annolid.tracking.gaussian_region import (
    GaussianPixelTemplate,
    extract_gaussian_pixel_template as extract_gaussian_pixel_template,
    match_gaussian_pixel_template_oriented as match_gaussian_pixel_template_oriented,
    refine_patch_region_gaussian,
)
from annolid.tracking.kpseg_smoothing import KeypointSmoother as KeypointSmoother
from annolid.utils.files import (
    find_manual_labeled_json_files as find_manual_labeled_json_files,
    get_frame_number_from_json as get_frame_number_from_json,
)
from annolid.utils.logger import logger

if TYPE_CHECKING:
    import torch

# Lazy/monkeypatchable DINO feature extractor sentinels (resolved on demand
# when None so lean `annolid[gui]` installs never import torch at module load).
Dinov3Config: Any = None
Dinov3FeatureExtractor: Any = None


def _resolve_dinov3_classes() -> Tuple[Any, Any]:
    cfg_cls = Dinov3Config
    ext_cls = Dinov3FeatureExtractor
    if cfg_cls is None or ext_cls is None:
        from annolid.features import (
            Dinov3Config as _Dinov3Config,
            Dinov3FeatureExtractor as _Dinov3FeatureExtractor,
        )

        if cfg_cls is None:
            cfg_cls = _Dinov3Config
        if ext_cls is None:
            ext_cls = _Dinov3FeatureExtractor
    return cfg_cls, ext_cls


_register_tracker_namespace(globals())

__all__ = [
    "BodyPrior",
    "Candidate",
    "DinoKeypointTracker",
    "DinoKeypointVideoProcessor",
    "FrameMotionEstimate",
    "KeypointTrack",
    "MotionPrior",
    "PixelFlowEstimate",
    "PixelRefineOptions",
    "RefineRegion",
    "RegionCandidateBatch",
    "SupportProbe",
    "UpdateScoringConfig",
    "appearance_score",
    "apply_external_correction_batch",
    "apply_mask_descriptor",
    "apply_pixel_flow_refinement",
    "apply_pixel_region_template_refinement",
    "avg_pool_descriptor_map",
    "backward_consistency_score",
    "backward_consistency_scores_batch",
    "baseline_penalty",
    "body_prior_penalty",
    "build_keypoint_smoother",
    "build_mask_cache",
    "candidate_preselect_count",
    "collect_appearance_codebook",
    "compute_active_mask_relations",
    "compute_body_prior",
    "compute_body_priors",
    "compute_context_map",
    "compute_dense_optical_flow",
    "compute_instance_ref_spans",
    "compute_mask_descriptor",
    "compute_procrustes_angle",
    "crop_masks_for_roi",
    "determine_roi",
    "dilate_patch_mask",
    "estimate_frame_motion",
    "estimate_instance_constellation_rotations",
    "evaluate_region_candidates",
    "evaluate_track_visibility_gates",
    "filter_candidates_by_tracking_constraints",
    "handle_rejected_track_update",
    "handle_track_miss_limits",
    "initialize_seed_tracks",
    "initialize_structural_refs",
    "initialize_symmetry_refs",
    "intra_instance_crowding_penalty",
    "is_secondary_assignment_track",
    "manual_anchor_weight",
    "mask_similarity_bonus",
    "mask_to_patch",
    "motion_prior_penalty",
    "multi_animal_instance_penalty",
    "normalize_descriptor",
    "part_shared_descriptor",
    "part_shared_key",
    "part_shared_weight",
    "patch_to_pixel",
    "pixel_to_patch",
    "point_in_mask",
    "positionally_debias_feature_grid",
    "predict_constellation_xy",
    "prepare_matching_feature_grid",
    "prepare_motion_prior",
    "prepare_multi_animal_instance_context",
    "preselect_region_candidates",
    "procrustes_rotation_for_instance",
    "reference_descriptor",
    "refine_assigned_keypoint",
    "refine_keypoint_xy",
    "refine_keypoint_xy_from_connected_peak",
    "refresh_support_probes",
    "resolve_assignments",
    "resolve_assignments_greedy",
    "resolve_assignments_hungarian",
    "resolve_homologous_seed_descriptor",
    "resolve_instance_region_feats",
    "resolve_track_motion_and_prior",
    "resolve_video_fps",
    "sample_point_descriptor",
    "sample_support_probes",
    "satisfies_tracking_constraints",
    "should_accept_body_prior",
    "should_accept_jump",
    "skeletal_stretch_ratio",
    "snap_point_to_mask",
    "structural_penalty",
    "support_score",
    "support_scores_batch",
    "symmetry_penalty",
    "track_cell_key",
    "track_pixel_flow",
    "track_pixel_flow_batch",
    "update_accepted_track_state",
    "update_appearance_codebook",
    "update_manual_anchor_codebook",
    "update_part_shared_descriptor",
    "update_support_probe_mask_flags",
    "update_symmetry_midpoints",
]


_MAX_SVD_BASIS_CACHE_ENTRIES = 32


def _pil_to_gray(image: Image.Image) -> np.ndarray:
    """Convert any PIL image mode (RGB, RGBA, L, P, etc.) safely to 2D uint8 gray."""
    if image.mode == "L":
        return np.asarray(image, dtype=np.uint8)
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    return cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)


class DinoKeypointTracker:
    """Patch descriptor tracker with optional mask-aware constraints."""

    def __init__(
        self,
        model_name: str,
        *,
        short_side: int = 768,
        device: Optional[str] = None,
        runtime_config: Optional[CutieDinoTrackerConfig] = None,
        search_radius: int = 2,
        min_similarity: float = 0.2,
        momentum: float = 0.2,
        reference_weight: float = 0.7,
        reference_support_radius: int = 0,
        reference_center_weight: float = 1.0,
    ) -> None:
        self.runtime_config = runtime_config or CutieDinoTrackerConfig()
        model_name = self._resolve_model_name(model_name, self.runtime_config)
        requested_mdim = getattr(self.runtime_config, "embedding_matryoshka_dim", None)
        strict_mrl = bool(
            getattr(self.runtime_config, "embedding_matryoshka_strict_mrl", True)
        )
        if (
            requested_mdim is not None
            and strict_mrl
            and not supports_matryoshka_truncation(model_name)
        ):
            logger.info(
                "Ignoring embedding_matryoshka_dim=%s for non-Matryoshka model '%s' "
                "(set embedding_matryoshka_strict_mrl=False to force orthonormal compression).",
                requested_mdim,
                model_name,
            )
            effective_mdim = None
        else:
            effective_mdim = requested_mdim
        cfg_cls, extractor_cls = _resolve_dinov3_classes()
        cfg = cfg_cls(
            model_name=model_name,
            short_side=short_side,
            device=device,
            layers=(-2, -1),
            matryoshka_dim=effective_mdim,
        )
        self.extractor = extractor_cls(cfg)
        self.search_radius = max(1, int(search_radius))
        self.min_similarity = float(min_similarity)
        self.momentum = float(np.clip(momentum, 0.0, 1.0))
        self.reference_weight = float(np.clip(reference_weight, 0.0, 1.0))
        self.reference_support_radius = max(0, int(reference_support_radius))
        self.reference_center_weight = float(np.clip(reference_center_weight, 0.0, 1.0))
        self.mask_descriptor_weight = float(
            np.clip(self.runtime_config.mask_descriptor_weight, 0.0, 1.0)
        )
        self.restrict_to_mask = bool(self.runtime_config.restrict_to_initial_mask)
        self.mask_enforce_position = bool(
            getattr(self.runtime_config, "mask_enforce_position", True)
        )
        snap_radius = getattr(
            self.runtime_config,
            "mask_enforce_snap_radius",
            getattr(self.runtime_config, "mask_enforce_search_radius", 12),
        )
        self.mask_enforce_snap_radius = max(1, int(snap_radius))
        self.mask_enforce_reject_outside = bool(
            getattr(self.runtime_config, "mask_enforce_reject_outside", True)
        )
        self.tracks: Dict[str, KeypointTrack] = {}
        self.patch_size = self.extractor.patch_size
        self.max_misses = 8
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_scale: Tuple[float, float] = (1.0, 1.0)
        self._last_patch_masks: Dict[str, np.ndarray] = {}
        self._mask_miss_counts: Dict[str, int] = {}
        self.max_candidates = max(1, int(self.runtime_config.max_candidate_tracks))
        self._is_fresh_start = False
        self._roi_offset: Tuple[float, float] = (0.0, 0.0)
        self._roi_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
        self._roi_size: Tuple[int, int] = (0, 0)
        self._instance_body_axes: Dict[str, Tuple[float, float]] = {}
        self._instance_ref_span: Dict[str, float] = {}
        self._manual_anchor_codebooks: Dict[str, torch.Tensor] = {}
        self._manual_pixel_templates: Dict[str, GaussianPixelTemplate] = {}
        self._part_shared_descriptors: Dict[str, torch.Tensor] = {}
        self._part_shared_counts: Dict[str, int] = {}
        self._last_norm_feats: Optional[torch.Tensor] = None
        self._last_grid_hw: Optional[Tuple[int, int]] = None
        self._prev_matching_feats: Optional[torch.Tensor] = None
        self._svd_positional_basis_cache: OrderedDict[
            Tuple[str, int, int, int, int], torch.Tensor
        ] = OrderedDict()
        self._stop_requested = False
        self.keypoint_refine_radius = max(
            0, int(getattr(self.runtime_config, "keypoint_refine_radius", 0))
        )
        self.keypoint_refine_sigma = max(
            1e-4, float(getattr(self.runtime_config, "keypoint_refine_sigma", 1.25))
        )
        self.keypoint_refine_temperature = max(
            1e-4,
            float(getattr(self.runtime_config, "keypoint_refine_temperature", 0.35)),
        )
        self.pixel_refine_options = PixelRefineOptions.from_runtime(self.runtime_config)
        self.reset_state()

    @staticmethod
    def _resolve_model_name(
        model_name: object,
        runtime_config: CutieDinoTrackerConfig,
    ) -> str:
        """
        Resolve the DINO feature backbone at the tracker boundary.

        Explicit non-default constructor values win, while a default/empty
        constructor value defers to the selected runtime config model. This
        keeps GUI Advanced Parameters selections effective even if an older
        caller still passes the historical default model string.
        """
        constructor_model = resolve_dino_model_id(model_name)
        runtime_model = resolve_dino_model_from_runtime(
            runtime_config,
            fallback=constructor_model,
        )
        selected = (
            runtime_model
            if constructor_model == DEFAULT_DINO_FEATURE_MODEL_ID
            else constructor_model
        )
        return set_dino_model_on_runtime(runtime_config, selected)

    def _get_pixel_refine_options(self) -> PixelRefineOptions:
        options = getattr(self, "pixel_refine_options", None)
        if isinstance(options, PixelRefineOptions):
            return options
        runtime_config = getattr(self, "runtime_config", CutieDinoTrackerConfig())
        options = PixelRefineOptions.from_runtime(runtime_config)
        self.pixel_refine_options = options
        return options

    def request_stop(self) -> None:
        """Request cooperative cancellation at the next tracker boundary."""
        self._stop_requested = True

    def is_stopped(self) -> bool:
        """Return whether cooperative cancellation has been requested."""
        return bool(self._stop_requested)

    def reset_state(self, *, preserve_manual_anchors: bool = False) -> None:
        """Restore tracker state to a clean slate prior to (re)starting."""
        self.tracks.clear()
        if not preserve_manual_anchors:
            self._stop_requested = False
        self.prev_gray = None
        self.prev_scale = (1.0, 1.0)
        self._last_patch_masks = {}
        self._mask_miss_counts = {}

        self._is_fresh_start = False
        self._roi_offset = (0.0, 0.0)
        self._roi_box = (0, 0, 0, 0)
        self._roi_size = (0, 0)
        self._instance_body_axes = {}
        self._instance_ref_span = {}
        if not preserve_manual_anchors:
            self._manual_anchor_codebooks = {}
            self._manual_pixel_templates = {}
        self._part_shared_descriptors = {}
        self._part_shared_counts = {}
        self._last_norm_feats = None
        self._last_grid_hw = None
        self._prev_matching_feats = None

    def release_transient_caches(self) -> None:
        """Release transient per-frame tensors and bounded SVD basis caches."""
        self._last_norm_feats = None
        self._last_grid_hw = None
        self._prev_matching_feats = None
        self.prev_gray = None
        self._svd_positional_basis_cache.clear()

    def start(
        self,
        image: Image.Image,
        registry: InstanceRegistry,
        mask_lookup: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        if self._stop_requested:
            return
        self.reset_state(preserve_manual_anchors=True)
        self._is_fresh_start = True  # Signal that the next update is the first

        import torch

        with torch.inference_mode():
            polygons: List[List[Tuple[float, float]]] = [
                [(float(x), float(y)) for x, y in instance.polygon]
                for instance in registry
                if instance.polygon
            ]

            feats, scale_x, scale_y, grid_hw = self._prepare_roi_inputs(
                image=image,
                mask_lookup=mask_lookup,
                polygons=polygons,
            )
            if self._stop_requested:
                return
            matching_feats = self._prepare_matching_feature_grid(feats)
            context_map = self._compute_context_map(matching_feats)
            cropped_masks = self._crop_masks_for_roi(mask_lookup)
            self._last_patch_masks = {}
            self._mask_miss_counts = {}
            mask_cache = self._build_mask_cache(
                matching_feats,
                cropped_masks,
                grid_hw,
                allow_fallback=False,
            )
            default_region_feats, instance_region_feats = (
                self._resolve_instance_region_feats(matching_feats, mask_cache)
            )
            self._prev_matching_feats = default_region_feats.detach()
            body_priors: Dict[str, BodyPrior] = {}
            if float(self.runtime_config.structural_consistency_weight) > 0.0:
                body_priors = self._compute_body_priors(mask_cache)

            frame_gray = _pil_to_gray(image)
            self.prev_scale = (scale_x, scale_y)
            self.tracks = initialize_seed_tracks(
                registry=registry,
                default_region_feats=default_region_feats,
                instance_region_feats=instance_region_feats,
                mask_cache=mask_cache,
                context_map=context_map,
                body_priors=body_priors,
                frame_gray=frame_gray,
                runtime_config=self.runtime_config,
                manual_anchor_codebooks=self._manual_anchor_codebooks,
                manual_pixel_templates=self._manual_pixel_templates,
                scale_x=scale_x,
                scale_y=scale_y,
                grid_hw=grid_hw,
                pixel_to_patch_fn=self._pixel_to_patch,
                sample_point_descriptor_fn=self._sample_point_descriptor,
                reference_descriptor_fn=self._reference_descriptor,
                update_manual_anchor_fn=self._update_manual_anchor_codebook,
                apply_mask_descriptor_fn=self._apply_mask_descriptor,
                collect_appearance_codebook_fn=self._collect_appearance_codebook,
                sample_support_probes_fn=self._sample_support_probes,
                update_part_shared_fn=self._update_part_shared_descriptor,
                resolve_homologous_fn=self._resolve_homologous_seed_descriptor,
                normalize_descriptor_fn=self._normalize_descriptor,
            )

            self.prev_gray = frame_gray
            self._initialize_structural_refs(registry)
            self._initialize_symmetry_refs(registry)
            self._initialize_instance_spans(registry, mask_lookup)

    def _prepare_update_frame_context(
        self,
        image: Image.Image,
        mask_lookup: Optional[Dict[str, np.ndarray]],
    ) -> Optional[Dict[str, Any]]:
        prev_roi_box = self._roi_box
        feats, scale_x, scale_y, grid_hw = self._prepare_roi_inputs(
            image=image,
            mask_lookup=mask_lookup,
            polygons=None,
        )
        if self._stop_requested:
            return None
        roi_changed = self._roi_box != prev_roi_box
        grid_h, grid_w = grid_hw
        prev_matching_feats = self._prev_matching_feats
        if (
            roi_changed
            or prev_matching_feats is None
            or tuple(prev_matching_feats.shape[1:]) != tuple(grid_hw)
        ):
            prev_matching_feats = None
        matching_feats = self._prepare_matching_feature_grid(feats)
        context_map = self._compute_context_map(matching_feats)
        inv_scale_x = 1.0 / max(scale_x, 1e-6)
        inv_scale_y = 1.0 / max(scale_y, 1e-6)
        patch_size = float(self.patch_size)
        patch_centers_x = (
            np.arange(grid_w, dtype=np.float32) + 0.5
        ) * patch_size * inv_scale_x + self._roi_offset[0]
        patch_centers_y = (
            np.arange(grid_h, dtype=np.float32) + 0.5
        ) * patch_size * inv_scale_y + self._roi_offset[1]
        cropped_masks = self._crop_masks_for_roi(mask_lookup)
        mask_cache = self._build_mask_cache(
            matching_feats,
            cropped_masks,
            grid_hw,
            allow_fallback=True,
        )
        default_region_feats, instance_region_feats = (
            self._resolve_instance_region_feats(matching_feats, mask_cache)
        )
        self._last_norm_feats = default_region_feats
        self._last_grid_hw = grid_hw
        body_priors: Dict[str, BodyPrior] = {}
        if float(self.runtime_config.structural_consistency_weight) > 0.0:
            body_priors = self._compute_body_priors(mask_cache)
        active_masks, exclusive_other_masks, collapsed_masks = (
            compute_active_mask_relations(mask_lookup, self._instance_ref_span)
        )

        frame_gray = _pil_to_gray(image)
        prev_gray = self.prev_gray
        dense_flow_cache: Optional[np.ndarray] = None
        dense_flow_computed = False

        def get_dense_flow() -> Optional[np.ndarray]:
            nonlocal dense_flow_cache, dense_flow_computed
            if dense_flow_computed:
                return dense_flow_cache
            dense_flow_computed = True
            dense_flow_cache = compute_dense_optical_flow(prev_gray, frame_gray)
            return dense_flow_cache

        batched_lk_by_track: Optional[Dict[str, Optional[PixelFlowEstimate]]] = None
        if (
            prev_gray is not None
            and len(self.tracks) > 1
            and self._is_default_pixel_flow_method()
        ):
            batched_lk_by_track = self._track_pixel_flow_batch(
                prev_gray, frame_gray, list(self.tracks.values())
            )

        self.prev_gray = frame_gray
        self.prev_scale = (scale_x, scale_y)
        previous_positions = {
            track.key: track.last_position for track in self.tracks.values()
        }
        scoring = UpdateScoringConfig.from_runtime(
            self.runtime_config,
            min_similarity=self.min_similarity,
            has_prev_matching_feats=prev_matching_feats is not None,
        )
        prev_matching_flat = (
            prev_matching_feats.reshape(prev_matching_feats.shape[0], -1)
            if scoring.use_backward_consistency and prev_matching_feats is not None
            else None
        )
        instance_context: Dict[str, Dict[str, object]] = (
            self._prepare_multi_animal_instance_context(
                previous_positions, active_masks
            )
            if scoring.tracking_enabled
            else {}
        )
        return {
            "feats": feats,
            "scale_x": scale_x,
            "scale_y": scale_y,
            "grid_hw": grid_hw,
            "roi_changed": roi_changed,
            "prev_matching_feats": prev_matching_feats,
            "prev_matching_flat": prev_matching_flat,
            "context_map": context_map,
            "patch_centers_x": patch_centers_x,
            "patch_centers_y": patch_centers_y,
            "mask_cache": mask_cache,
            "default_region_feats": default_region_feats,
            "instance_region_feats": instance_region_feats,
            "body_priors": body_priors,
            "active_masks": active_masks,
            "exclusive_other_masks": exclusive_other_masks,
            "collapsed_masks": collapsed_masks,
            "frame_gray": frame_gray,
            "prev_gray": prev_gray,
            "get_dense_flow": get_dense_flow,
            "batched_lk_by_track": batched_lk_by_track,
            "previous_positions": previous_positions,
            "scoring": scoring,
            "instance_context": instance_context,
        }

    def _collect_update_candidates(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        feats = ctx["feats"]
        scale_x, scale_y = ctx["scale_x"], ctx["scale_y"]
        grid_hw = ctx["grid_hw"]
        grid_h, grid_w = grid_hw
        roi_changed = ctx["roi_changed"]
        scoring = ctx["scoring"]
        context_map = ctx["context_map"]
        patch_centers_x = ctx["patch_centers_x"]
        patch_centers_y = ctx["patch_centers_y"]
        mask_cache = ctx["mask_cache"]
        default_region_feats = ctx["default_region_feats"]
        instance_region_feats = ctx["instance_region_feats"]
        body_priors = ctx["body_priors"]
        active_masks = ctx["active_masks"]
        exclusive_other_masks = ctx["exclusive_other_masks"]
        collapsed_masks = ctx["collapsed_masks"]
        previous_positions = ctx["previous_positions"]
        prev_matching_feats = ctx["prev_matching_feats"]
        prev_matching_flat = ctx["prev_matching_flat"]
        instance_context = ctx["instance_context"]

        track_candidates: Dict[str, List[Candidate]] = {}
        refine_regions: Dict[str, RefineRegion] = {}
        mask_descriptors: Dict[str, Optional[torch.Tensor]] = {}
        mask_patches: Dict[str, Optional[np.ndarray]] = {}
        mask_pixels_by_track: Dict[str, Optional[np.ndarray]] = {}
        base_positions: Dict[str, Tuple[float, float]] = {}
        motion_priors: Dict[str, MotionPrior] = {}
        pixel_flow_by_track: Dict[str, Optional[PixelFlowEstimate]] = {}

        for track in self.tracks.values():
            manual_codebook = track.manual_codebook
            if manual_codebook is not None and manual_codebook.device != feats.device:
                manual_codebook = manual_codebook.to(feats.device)
                track.manual_codebook = manual_codebook
            manual_weight = self._manual_anchor_weight(track)
            shared_key, shared_descriptor = self._part_shared_descriptor(
                track, feats.device
            )
            shared_weight = self._part_shared_weight(track, shared_key)
            use_context = (
                scoring.context_weight > 0.0
                and context_map is not None
                and track.context_descriptor is not None
            )

            prev_r, prev_c = track.patch_rc
            if (
                roi_changed
                or prev_r < 0
                or prev_r >= grid_h
                or prev_c < 0
                or prev_c >= grid_w
            ):
                prev_r, prev_c = self._pixel_to_patch(
                    track.last_position[0],
                    track.last_position[1],
                    scale_x,
                    scale_y,
                    grid_hw,
                )
                track.patch_rc = (prev_r, prev_c)
            base_x = float(patch_centers_x[prev_c])
            base_y = float(patch_centers_y[prev_r])
            mask_pixels = active_masks.get(track.instance_label)
            mask_pixels_by_track[track.key] = mask_pixels

            base_x, base_y, pflow, prior = resolve_track_motion_and_prior(
                track=track,
                base_x=base_x,
                base_y=base_y,
                mask_pixels=mask_pixels,
                collapsed_masks=collapsed_masks,
                previous_positions=previous_positions,
                prev_gray=ctx["prev_gray"],
                frame_gray=ctx["frame_gray"],
                dense_flow_provider=ctx["get_dense_flow"],
                batched_lk_by_track=ctx["batched_lk_by_track"],
                scale_x=scale_x,
                scale_y=scale_y,
                grid_hw=grid_hw,
                predict_constellation_fn=self._predict_constellation_xy,
                estimate_frame_motion_fn=self._estimate_frame_motion,
                snap_point_to_mask_fn=self.snap_point_to_mask,
                pixel_to_patch_fn=self._pixel_to_patch,
                prepare_motion_prior_fn=self._prepare_motion_prior,
            )
            pixel_flow_by_track[track.key] = pflow
            motion_priors[track.key] = prior
            predicted_r, predicted_c = prior.predicted_rc
            radius = prior.radius
            r_min = max(0, predicted_r - radius)
            r_max = min(grid_h - 1, predicted_r + radius)
            c_min = max(0, predicted_c - radius)
            c_max = min(grid_w - 1, predicted_c + radius)

            mask_entry = mask_cache.get(track.instance_label)
            patch_mask = mask_entry.get("patch_mask") if mask_entry else None
            mask_descriptor = mask_entry.get("descriptor") if mask_entry else None
            similarity_bonus = (
                mask_entry.get("similarity_bonus", 0.0) if mask_entry else 0.0
            )
            mask_descriptors[track.key] = mask_descriptor
            mask_patches[track.key] = patch_mask
            base_positions[track.key] = (base_x, base_y)

            use_appearance = (
                scoring.appearance_weight > 0.0
                and track.appearance_codebook is not None
            )
            if use_appearance and track.appearance_codebook is not None:
                if track.appearance_codebook.device != feats.device:
                    track.appearance_codebook = track.appearance_codebook.to(
                        feats.device
                    )
            if use_context and track.context_descriptor is not None:
                if track.context_descriptor.device != feats.device:
                    track.context_descriptor = track.context_descriptor.to(feats.device)

            track_feats = instance_region_feats.get(
                track.instance_label, default_region_feats
            )
            batch = preselect_region_candidates(
                track=track,
                track_feats=track_feats,
                r_min=r_min,
                r_max=r_max,
                c_min=c_min,
                c_max=c_max,
                shared_weight=shared_weight,
                shared_descriptor=shared_descriptor,
                manual_weight=manual_weight,
                manual_codebook=manual_codebook,
                patch_mask=patch_mask,
                restrict_to_mask=self.restrict_to_mask,
                similarity_bonus=float(similarity_bonus),
                context_map=context_map,
                use_context=use_context,
                use_appearance=use_appearance,
                appearance_weight=scoring.appearance_weight,
                preselect_count_fn=self._candidate_preselect_count,
                build_refine_region=(
                    self.keypoint_refine_radius > 0 or scoring.use_cluster_refine
                ),
                collapsed_masks=collapsed_masks,
            )
            num_sel = len(batch.candidate_indices_list)
            use_support = scoring.support_weight > 0.0 and bool(track.support_probes)
            support_scores_np = (
                self._support_scores_batch(
                    track,
                    batch.cand_rows_np,
                    batch.cand_cols_np,
                    track_feats,
                    patch_mask,
                )
                if use_support and num_sel > 0
                else None
            )
            backward_scores_np = (
                self._backward_consistency_scores_batch(
                    batch.candidate_descs,
                    previous_flat=prev_matching_flat,
                    previous_grid_hw=prev_matching_feats.shape[1:],
                    previous_rc=(prev_r, prev_c),
                )
                if scoring.use_backward_consistency
                and prev_matching_feats is not None
                and prev_matching_flat is not None
                and num_sel > 0
                else None
            )

            candidate_list = evaluate_region_candidates(
                track=track,
                batch=batch,
                scoring=scoring,
                restrict_to_mask=self.restrict_to_mask,
                similarity_bonus=float(similarity_bonus),
                patch_centers_x=patch_centers_x,
                patch_centers_y=patch_centers_y,
                use_struct_penalty=(
                    scoring.struct_weight > 0.0
                    and bool(track.struct_refs)
                    and not self._is_fresh_start
                ),
                use_symmetry_penalty=scoring.symmetry_weight > 0.0,
                use_motion_penalty=scoring.motion_penalty_weight > 0.0,
                is_fresh_start=self._is_fresh_start,
                previous_positions=previous_positions,
                body_prior=body_priors.get(track.instance_label),
                motion_prior=motion_priors.get(track.key),
                support_scores_np=support_scores_np,
                backward_scores_np=backward_scores_np,
                instance_context=instance_context,
                exclusive_other_mask=exclusive_other_masks.get(track.instance_label),
                structural_penalty_fn=self._structural_penalty,
                crowding_penalty_fn=self._intra_instance_crowding_penalty,
                body_prior_penalty_fn=self._body_prior_penalty,
                symmetry_penalty_fn=self._symmetry_penalty,
                motion_prior_penalty_fn=self._motion_prior_penalty,
                multi_animal_penalty_fn=self._multi_animal_instance_penalty,
            )

            if scoring.tracking_enabled and not self._is_fresh_start and candidate_list:
                candidate_list = self._filter_candidates_by_tracking_constraints(
                    track,
                    candidate_list,
                    previous_positions,
                )
            candidate_list.sort(key=lambda c: c.score, reverse=True)
            track_candidates[track.key] = candidate_list[: self.max_candidates]
            if batch.refine_region is not None:
                refine_regions[track.key] = batch.refine_region

        return {
            "track_candidates": track_candidates,
            "refine_regions": refine_regions,
            "mask_descriptors": mask_descriptors,
            "mask_patches": mask_patches,
            "mask_pixels_by_track": mask_pixels_by_track,
            "base_positions": base_positions,
            "motion_priors": motion_priors,
            "pixel_flow_by_track": pixel_flow_by_track,
        }

    def _finalize_update_assignments(
        self,
        ctx: Dict[str, Any],
        cand_state: Dict[str, Any],
    ) -> List[Dict[str, object]]:
        scoring = ctx["scoring"]
        assignments = self._resolve_assignments(cand_state["track_candidates"])
        instance_rotations = (
            self._estimate_instance_constellation_rotations(
                assignments, scoring.effective_min_similarity
            )
            if scoring.use_pixel_region
            else {}
        )

        ordered_tracks = sorted(
            self.tracks.values(),
            key=lambda t: (1 if (t.seeded_occluded or t.misses > 0) else 0),
        )
        accepted_visible_by_inst: Dict[str, List[Tuple[str, float, float]]] = {}
        current_visible_positions: Dict[str, Tuple[float, float]] = dict(
            ctx["previous_positions"]
        )
        results_by_key: Dict[str, Dict[str, object]] = {}

        for track in ordered_tracks:
            base_x, base_y = cand_state["base_positions"].get(track.key, (0.0, 0.0))
            assignment = assignments.get(track.key)
            mask_descriptor = cand_state["mask_descriptors"].get(track.key)
            patch_mask = cand_state["mask_patches"].get(track.key)
            mask_pixels = cand_state["mask_pixels_by_track"].get(track.key)
            other_excl = ctx["exclusive_other_masks"].get(track.instance_label)
            pixel_flow = cand_state["pixel_flow_by_track"].get(track.key)
            assignment_prior = cand_state["motion_priors"].get(track.key)

            quality = float(assignment.similarity) if assignment else -1.0
            if (
                assignment is None
                or not math.isfinite(quality)
                or quality < scoring.effective_min_similarity
            ):
                track.misses += 1
                visible = False
                const_xy = self._predict_constellation_xy(
                    track, current_visible_positions
                )
                if const_xy is not None and (
                    track.seeded_occluded or track.misses >= 2
                ):
                    x, y = const_xy
                    track.last_position = (float(x), float(y))
                    track.patch_rc = self._pixel_to_patch(
                        float(x),
                        float(y),
                        ctx["scale_x"],
                        ctx["scale_y"],
                        ctx["grid_hw"],
                    )
                else:
                    x, y = base_x, base_y
                self._handle_track_miss_limits(
                    track, tracking_enabled=scoring.tracking_enabled
                )
            else:
                x, y, aux_conf = refine_assigned_keypoint(
                    track=track,
                    assignment=assignment,
                    quality=quality,
                    keypoint_refine_radius=self.keypoint_refine_radius,
                    use_cluster_refine=scoring.use_cluster_refine,
                    use_pixel_region=scoring.use_pixel_region,
                    refine_region=cand_state["refine_regions"].get(track.key),
                    patch_centers_x=ctx["patch_centers_x"],
                    patch_centers_y=ctx["patch_centers_y"],
                    pixel_flow=pixel_flow,
                    assignment_prior=assignment_prior,
                    frame_gray=ctx["frame_gray"],
                    instance_angle_rad=instance_rotations.get(track.instance_label),
                    refine_from_region_fn=self._refine_keypoint_xy_from_region,
                    refine_from_connected_peak_fn=self._refine_keypoint_xy_from_connected_peak,
                    apply_pixel_flow_fn=self._apply_pixel_flow_refinement,
                    apply_pixel_template_fn=self._apply_pixel_region_template_refinement,
                )

                (
                    x,
                    y,
                    candidate_visible,
                    similarity_conf,
                    body_prior_rejected,
                ) = evaluate_track_visibility_gates(
                    track=track,
                    x=x,
                    y=y,
                    quality=quality,
                    effective_min_similarity=scoring.effective_min_similarity,
                    mask_pixels=mask_pixels,
                    other_excl=other_excl,
                    collapsed_masks=ctx["collapsed_masks"],
                    mask_enforce_position=self.mask_enforce_position,
                    mask_enforce_snap_radius=self.mask_enforce_snap_radius,
                    mask_enforce_reject_outside=self.mask_enforce_reject_outside,
                    accepted_visible_by_inst=accepted_visible_by_inst,
                    assignment_prior=assignment_prior,
                    tracking_enabled=scoring.tracking_enabled,
                    is_fresh_start=self._is_fresh_start,
                    current_visible_positions=current_visible_positions,
                    instance_context=ctx["instance_context"],
                    body_prior=ctx["body_priors"].get(track.instance_label),
                    scale_x=ctx["scale_x"],
                    scale_y=ctx["scale_y"],
                    grid_hw=ctx["grid_hw"],
                    point_in_mask_fn=self._point_in_mask,
                    enforce_mask_position_fn=self._enforce_mask_position,
                    should_accept_jump_fn=self._should_accept_jump,
                    satisfies_tracking_constraints_fn=self._satisfies_tracking_constraints,
                    pixel_to_patch_fn=self._pixel_to_patch,
                    should_accept_body_prior_fn=self._should_accept_body_prior,
                )

                if not candidate_visible:
                    x, y, visible, quality = handle_rejected_track_update(
                        track=track,
                        body_prior_rejected=body_prior_rejected,
                        current_visible_positions=current_visible_positions,
                        mask_pixels=mask_pixels,
                        other_excl=other_excl,
                        tracking_enabled=scoring.tracking_enabled,
                        predict_constellation_fn=self._predict_constellation_xy,
                        point_in_mask_fn=self._point_in_mask,
                        snap_point_to_mask_fn=self.snap_point_to_mask,
                        handle_miss_limits_fn=self._handle_track_miss_limits,
                        pixel_to_patch_fn=self._pixel_to_patch,
                        scale_x=ctx["scale_x"],
                        scale_y=ctx["scale_y"],
                        grid_hw=ctx["grid_hw"],
                    )
                else:
                    visible = True
                    track_feats = ctx["instance_region_feats"].get(
                        track.instance_label, ctx["default_region_feats"]
                    )
                    update_accepted_track_state(
                        track=track,
                        x=x,
                        y=y,
                        similarity_conf=similarity_conf,
                        aux_conf=aux_conf,
                        momentum=self.momentum,
                        reference_weight=self.reference_weight,
                        velocity_smoothing=scoring.velocity_smoothing,
                        track_feats=track_feats,
                        context_map=ctx["context_map"],
                        mask_descriptor=mask_descriptor,
                        patch_mask=patch_mask,
                        body_prior=ctx["body_priors"].get(track.instance_label),
                        frame_gray=ctx["frame_gray"],
                        use_pixel_region=scoring.use_pixel_region,
                        runtime_config=self.runtime_config,
                        scale_x=ctx["scale_x"],
                        scale_y=ctx["scale_y"],
                        grid_hw=ctx["grid_hw"],
                        pixel_to_patch_fn=self._pixel_to_patch,
                        sample_point_descriptor_fn=self._sample_point_descriptor,
                        apply_mask_descriptor_fn=self._apply_mask_descriptor,
                        sample_support_probes_fn=self._sample_support_probes,
                        update_part_shared_fn=self._update_part_shared_descriptor,
                        update_appearance_codebook_fn=self._update_appearance_codebook,
                        refresh_support_probes_fn=self._refresh_support_probes,
                        update_support_probe_mask_flags_fn=self._update_support_probe_mask_flags,
                        instance_angle_rad=instance_rotations.get(track.instance_label),
                    )
                    accepted_visible_by_inst.setdefault(
                        track.instance_label, []
                    ).append((track.display_label, float(x), float(y)))
                    current_visible_positions[track.key] = (float(x), float(y))

            quality = (
                float(np.clip(quality, 0.0, 1.0)) if math.isfinite(quality) else 0.0
            )
            results_by_key[track.key] = {
                "id": track.key,
                "label": track.storage_label,
                "x": float(x),
                "y": float(y),
                "visible": visible,
                "instance_label": track.instance_label,
                "velocity": track.velocity,
                "misses": track.misses,
                "quality": quality,
                "confidence": quality,
                "symmetry_partner": track.symmetry_partner,
                "symmetry_sign": track.symmetry_sign,
            }
            if visible:
                track.last_position = (float(x), float(y))
            track.quality = quality

        return [results_by_key[k] for k in self.tracks if k in results_by_key]

    def update(
        self,
        image: Image.Image,
        mask_lookup: Optional[Dict[str, np.ndarray]] = None,
    ) -> List[Dict[str, object]]:
        if self._stop_requested or not self.tracks:
            return []

        import torch

        with torch.inference_mode():
            ctx = self._prepare_update_frame_context(image, mask_lookup)
            if ctx is None:
                return []
            cand_state = self._collect_update_candidates(ctx)
            results = self._finalize_update_assignments(ctx, cand_state)
            self._update_symmetry_midpoints()

            if self._is_fresh_start:
                self._is_fresh_start = False  # Clear the fresh start flag
            self._prev_matching_feats = ctx["default_region_feats"].detach()
            return results

    def apply_external_corrections(
        self,
        corrections: Dict[str, Tuple[float, float]],
        *,
        blend_alpha: Optional[float] = None,
        clear_cache: bool = True,
    ) -> None:
        """Adjust tracker state to externally corrected keypoints."""
        if not corrections:
            return
        feats = self._last_norm_feats
        grid_hw = self._last_grid_hw
        if feats is None or grid_hw is None:
            return
        scale_x, scale_y = self.prev_scale
        import torch

        with torch.inference_mode():
            apply_external_correction_batch(
                tracks=self.tracks,
                corrections=corrections,
                feats=feats,
                grid_hw=grid_hw,
                scale_x=scale_x,
                scale_y=scale_y,
                blend_alpha=blend_alpha,
                runtime_config=self.runtime_config,
                last_patch_masks=self._last_patch_masks,
                prev_gray=self.prev_gray,
                manual_pixel_templates=self._manual_pixel_templates,
                pixel_to_patch_fn=self._pixel_to_patch,
                sample_point_descriptor_fn=self._sample_point_descriptor,
                normalize_descriptor_fn=self._normalize_descriptor,
                update_appearance_codebook_fn=self._update_appearance_codebook,
                procrustes_rotation_fn=self._procrustes_rotation_for_instance,
            )
        if clear_cache:
            self._last_norm_feats = None
            self._last_grid_hw = None

    def _refine_keypoint_xy(
        self,
        *,
        center_rc: Tuple[int, int],
        fallback_xy: Tuple[float, float],
        candidate_cloud: List[
            Tuple[Tuple[int, int], Tuple[float, float], float, float]
        ],
    ) -> Tuple[float, float, float]:
        return refine_keypoint_xy(
            center_rc=center_rc,
            fallback_xy=fallback_xy,
            candidate_cloud=candidate_cloud,
            radius=int(self.keypoint_refine_radius),
            sigma=float(self.keypoint_refine_sigma),
            temperature=float(self.keypoint_refine_temperature),
        )

    def _refine_keypoint_xy_from_region(
        self,
        *,
        center_rc: Tuple[int, int],
        fallback_xy: Tuple[float, float],
        refine_region: Optional[RefineRegion],
        patch_centers_x: np.ndarray,
        patch_centers_y: np.ndarray,
    ) -> Tuple[float, float, float]:
        radius = int(self.keypoint_refine_radius)
        if radius <= 0 or refine_region is None:
            return fallback_xy[0], fallback_xy[1], 0.0
        return refine_patch_region_gaussian(
            refine_region.logits,
            center_rc=center_rc,
            r_min=refine_region.r_min,
            c_min=refine_region.c_min,
            valid_mask=refine_region.valid_mask,
            radius=radius,
            sigma=float(self.keypoint_refine_sigma),
            temperature=float(self.keypoint_refine_temperature),
            patch_centers_x=patch_centers_x,
            patch_centers_y=patch_centers_y,
            fallback_xy=fallback_xy,
        )

    def _refine_keypoint_xy_from_connected_peak(
        self,
        *,
        center_rc: Tuple[int, int],
        fallback_xy: Tuple[float, float],
        refine_region: Optional[RefineRegion],
        patch_centers_x: np.ndarray,
        patch_centers_y: np.ndarray,
    ) -> Tuple[float, float, float]:
        return refine_keypoint_xy_from_connected_peak(
            center_rc=center_rc,
            fallback_xy=fallback_xy,
            refine_region=refine_region,
            patch_centers_x=patch_centers_x,
            patch_centers_y=patch_centers_y,
            radius=int(
                getattr(self.runtime_config, "keypoint_cluster_refine_radius", 0)
            ),
            drop=float(
                getattr(self.runtime_config, "keypoint_cluster_refine_drop", 0.1)
            ),
            sigma=float(
                getattr(
                    self,
                    "keypoint_refine_sigma",
                    getattr(self.runtime_config, "keypoint_refine_sigma", 1.25),
                )
            ),
            temperature=float(self.keypoint_refine_temperature),
        )

    def _backward_consistency_score(
        self,
        candidate_desc: torch.Tensor,
        *,
        previous_feats: torch.Tensor,
        previous_rc: Tuple[int, int],
    ) -> float:
        return backward_consistency_score(
            candidate_desc,
            previous_feats=previous_feats,
            previous_rc=previous_rc,
            weight=float(
                getattr(self.runtime_config, "dinov3_backward_consistency_weight", 0.0)
            ),
            tolerance=int(
                getattr(self.runtime_config, "dinov3_backward_consistency_tolerance", 1)
            ),
            search_radius=int(self.search_radius),
        )

    def _backward_consistency_scores_batch(
        self,
        candidate_descs: torch.Tensor,
        *,
        previous_flat: torch.Tensor,
        previous_grid_hw: Tuple[int, int],
        previous_rc: Tuple[int, int],
    ) -> np.ndarray:
        return backward_consistency_scores_batch(
            candidate_descs,
            previous_flat=previous_flat,
            previous_grid_hw=previous_grid_hw,
            previous_rc=previous_rc,
            weight=float(
                getattr(self.runtime_config, "dinov3_backward_consistency_weight", 0.0)
            ),
            tolerance=int(
                getattr(self.runtime_config, "dinov3_backward_consistency_tolerance", 1)
            ),
            search_radius=int(self.search_radius),
        )

    def _is_default_pixel_flow_method(self) -> bool:
        return (
            "_track_pixel_flow" not in self.__dict__
            and getattr(type(self), "_track_pixel_flow", None)
            is DinoKeypointTracker._track_pixel_flow
        )

    def _track_pixel_flow_batch(
        self,
        prev_gray: Optional[np.ndarray],
        frame_gray: np.ndarray,
        tracks: List[KeypointTrack],
    ) -> Dict[str, Optional[PixelFlowEstimate]]:
        return track_pixel_flow_batch(
            prev_gray, frame_gray, tracks, self._get_pixel_refine_options()
        )

    def _estimate_frame_motion(
        self,
        track: KeypointTrack,
        *,
        prev_gray: Optional[np.ndarray],
        frame_gray: np.ndarray,
        dense_flow: Optional[np.ndarray] = None,
        dense_flow_provider: Optional[Callable[[], Optional[np.ndarray]]] = None,
        precomputed_pixel_flow: Optional[
            Tuple[bool, Optional[PixelFlowEstimate]]
        ] = None,
    ) -> FrameMotionEstimate:
        """Estimate the current point without counting the same motion twice."""
        return estimate_frame_motion(
            track,
            prev_gray=prev_gray,
            frame_gray=frame_gray,
            pixel_flow_fn=self._track_pixel_flow,
            dense_flow=dense_flow,
            dense_flow_provider=dense_flow_provider,
            precomputed_pixel_flow=precomputed_pixel_flow,
        )

    def _track_pixel_flow(
        self,
        prev_gray: Optional[np.ndarray],
        frame_gray: np.ndarray,
        xy: Tuple[float, float],
    ) -> Optional[PixelFlowEstimate]:
        return track_pixel_flow(
            prev_gray, frame_gray, xy, self._get_pixel_refine_options()
        )

    def _apply_pixel_flow_refinement(
        self,
        *,
        dino_xy: Tuple[float, float],
        flow_estimate: PixelFlowEstimate,
        patch_px: float,
        similarity: float,
    ) -> Tuple[float, float, float]:
        return apply_pixel_flow_refinement(
            dino_xy=dino_xy,
            flow_estimate=flow_estimate,
            patch_px=patch_px,
            similarity=similarity,
            options=self._get_pixel_refine_options(),
        )

    @staticmethod
    def _compute_procrustes_angle(
        pairs: List[Tuple[Tuple[float, float], Tuple[float, float]]],
    ) -> Optional[float]:
        """Compute 2D rigid constellation rotation ``angle_rad`` from seed -> current."""
        return compute_procrustes_angle(pairs)

    def _procrustes_rotation_for_instance(self, instance_label: str) -> Optional[float]:
        return procrustes_rotation_for_instance(self.tracks, instance_label)

    def _estimate_instance_constellation_rotations(
        self,
        assignments: Dict[str, Candidate],
        min_similarity: float,
    ) -> Dict[str, float]:
        """Estimate per-instance 2D body rotation relative to seed constellation."""
        return estimate_instance_constellation_rotations(
            self.tracks, assignments, min_similarity
        )

    def _apply_pixel_region_template_refinement(
        self,
        *,
        frame_gray: np.ndarray,
        template: GaussianPixelTemplate,
        current_xy: Tuple[float, float],
        track: Optional[KeypointTrack] = None,
        instance_angle_rad: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        return apply_pixel_region_template_refinement(
            frame_gray=frame_gray,
            template=template,
            current_xy=current_xy,
            runtime_config=self.runtime_config,
            track=track,
            instance_angle_rad=instance_angle_rad,
        )

    def _should_accept_jump(
        self,
        track: KeypointTrack,
        *,
        candidate_xy: Tuple[float, float],
        prior: Optional[MotionPrior],
        similarity_confidence: float,
    ) -> bool:
        return should_accept_jump(
            track,
            candidate_xy=candidate_xy,
            prior=prior,
            similarity_confidence=similarity_confidence,
            runtime_config=self.runtime_config,
        )

    @staticmethod
    def _point_in_mask(
        x: float,
        y: float,
        mask: Optional[np.ndarray],
    ) -> bool:
        return point_in_mask(x, y, mask)

    def _resolve_homologous_seed_descriptor(
        self,
        *,
        instance_label: str,
        display_label: str,
        track_key: str,
        visible_part_descs: Dict[str, List[torch.Tensor]],
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Resolve a clean descriptor for an occluded seed keypoint from visible homologs."""
        return resolve_homologous_seed_descriptor(
            instance_label=instance_label,
            display_label=display_label,
            track_key=track_key,
            visible_part_descs=visible_part_descs,
            manual_anchor_codebooks=self._manual_anchor_codebooks,
            part_shared_descriptors=self._part_shared_descriptors,
            device=device,
            normalize_fn=self._normalize_descriptor,
        )

    def _predict_constellation_xy(
        self,
        track: KeypointTrack,
        positions: Dict[str, Tuple[float, float]],
    ) -> Optional[Tuple[float, float]]:
        """Predict keypoint position from its nearest visible intra-instance anchors."""
        return predict_constellation_xy(track, self.tracks, positions)

    def _intra_instance_crowding_penalty(
        self,
        track: KeypointTrack,
        candidate_xy: Tuple[float, float],
        previous_positions: Dict[str, Tuple[float, float]],
    ) -> float:
        """Discourage distinct anatomical landmarks from collapsing onto occupied siblings."""
        return intra_instance_crowding_penalty(
            track, self.tracks, candidate_xy, previous_positions
        )

    def _should_accept_body_prior(
        self,
        track: KeypointTrack,
        *,
        candidate_rc: Tuple[int, int],
        body_prior: Optional[BodyPrior],
        candidate_xy: Optional[Tuple[float, float]] = None,
        prior: Optional[MotionPrior] = None,
    ) -> bool:
        return should_accept_body_prior(
            track,
            candidate_rc=candidate_rc,
            body_prior=body_prior,
            structural_consistency_weight=float(
                self.runtime_config.structural_consistency_weight
            ),
            candidate_xy=candidate_xy,
            prior=prior,
        )

    def _body_prior_penalty(
        self,
        track: KeypointTrack,
        candidate_rc: Tuple[int, int],
        body_prior: Optional[BodyPrior],
    ) -> float:
        return body_prior_penalty(
            track,
            candidate_rc,
            body_prior,
            structural_consistency_weight=float(
                self.runtime_config.structural_consistency_weight
            ),
        )

    def _compute_body_priors(
        self,
        mask_cache: Dict[str, Dict[str, object]],
    ) -> Dict[str, BodyPrior]:
        return compute_body_priors(mask_cache, self._instance_body_axes)

    def _compute_body_prior(
        self,
        *,
        label: str,
        patch_mask: np.ndarray,
    ) -> Optional[BodyPrior]:
        return compute_body_prior(
            label=label,
            patch_mask=patch_mask,
            instance_body_axes=self._instance_body_axes,
        )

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

    def _initialize_structural_refs(self, registry: InstanceRegistry) -> None:
        initialize_structural_refs(registry, self.tracks)

    def _initialize_symmetry_refs(self, registry: InstanceRegistry) -> None:
        initialize_symmetry_refs(registry, self.tracks, self.runtime_config)

    def _structural_penalty(
        self,
        track: KeypointTrack,
        candidate_xy: Tuple[float, float],
        previous_positions: Dict[str, Tuple[float, float]],
    ) -> float:
        return structural_penalty(
            track,
            self.tracks,
            candidate_xy,
            previous_positions,
            weight=float(self.runtime_config.structural_consistency_weight),
            is_fresh_start=self._is_fresh_start,
        )

    def _symmetry_penalty(
        self,
        track: KeypointTrack,
        candidate_xy: Tuple[float, float],
    ) -> float:
        return symmetry_penalty(
            track,
            candidate_xy,
            penalty=float(self.runtime_config.symmetry_penalty),
            is_fresh_start=self._is_fresh_start,
        )

    def _appearance_score(
        self, track: KeypointTrack, candidate_desc: torch.Tensor
    ) -> float:
        return appearance_score(
            track,
            candidate_desc,
            weight=float(self.runtime_config.appearance_bundle_weight),
        )

    def _support_score(
        self,
        track: KeypointTrack,
        candidate_rc: Tuple[int, int],
        feats: torch.Tensor,
        patch_mask: Optional[np.ndarray],
        *,
        normalized_feats: Optional[torch.Tensor] = None,
    ) -> float:
        return support_score(
            track,
            candidate_rc,
            feats,
            patch_mask,
            weight=float(self.runtime_config.support_probe_weight),
            mask_bonus=float(self.runtime_config.support_probe_mask_bonus),
            normalized_feats=normalized_feats,
            normalize_fn=self._normalize_descriptor,
        )

    def _support_scores_batch(
        self,
        track: KeypointTrack,
        candidate_rows: np.ndarray,
        candidate_cols: np.ndarray,
        normalized_feats: torch.Tensor,
        patch_mask: Optional[np.ndarray],
    ) -> np.ndarray:
        return support_scores_batch(
            track,
            candidate_rows,
            candidate_cols,
            normalized_feats,
            patch_mask,
            weight=float(self.runtime_config.support_probe_weight),
            mask_bonus=float(self.runtime_config.support_probe_mask_bonus),
        )

    def _prepare_motion_prior(
        self,
        track: KeypointTrack,
        *,
        base_xy: Tuple[float, float],
        predicted_xy: Tuple[float, float],
        predicted_rc: Tuple[int, int],
        flow_vec: Optional[Tuple[float, float]],
        scale_x: float,
        scale_y: float,
    ) -> MotionPrior:
        return prepare_motion_prior(
            track,
            base_xy=base_xy,
            predicted_xy=predicted_xy,
            predicted_rc=predicted_rc,
            flow_vec=flow_vec,
            scale_x=scale_x,
            scale_y=scale_y,
            search_radius=self.search_radius,
            patch_size=self.patch_size,
            runtime_config=self.runtime_config,
        )

    def _motion_prior_penalty(
        self,
        track: KeypointTrack,
        candidate_xy: Tuple[float, float],
        prior: Optional[MotionPrior],
        *,
        similarity: Optional[float] = None,
    ) -> float:
        return motion_prior_penalty(
            track,
            candidate_xy,
            prior,
            runtime_config=self.runtime_config,
            similarity=similarity,
        )

    def _baseline_penalty(self, track: KeypointTrack, similarity: float) -> float:
        return baseline_penalty(
            track,
            similarity,
            weight=float(self.runtime_config.baseline_similarity_weight),
        )

    @staticmethod
    def snap_point_to_mask(
        x: float,
        y: float,
        mask: np.ndarray,
        *,
        search_radius: int,
    ) -> Tuple[float, float, bool]:
        return snap_point_to_mask(x, y, mask, search_radius=search_radius)

    def _enforce_mask_position(
        self,
        x: float,
        y: float,
        mask: np.ndarray,
        *,
        search_radius: int,
    ) -> Tuple[float, float, bool]:
        return self.snap_point_to_mask(x, y, mask, search_radius=search_radius)

    def _collect_appearance_codebook(
        self,
        feats: torch.Tensor,
        patch_rc: Tuple[int, int],
    ) -> Optional[torch.Tensor]:
        return collect_appearance_codebook(
            feats,
            patch_rc,
            radius=int(self.runtime_config.appearance_bundle_radius),
            max_samples=int(self.runtime_config.appearance_bundle_size),
            normalize_fn=self._normalize_descriptor,
        )

    def _sample_support_probes(
        self,
        track_key: str,
        feats: torch.Tensor,
        patch_rc: Tuple[int, int],
        grid_hw: Tuple[int, int],
        patch_mask: Optional[np.ndarray],
    ) -> List[SupportProbe]:
        return sample_support_probes(
            track_key,
            feats,
            patch_rc,
            grid_hw,
            patch_mask,
            self.runtime_config,
            normalize_fn=self._normalize_descriptor,
        )

    def _refresh_support_probes(
        self,
        track: KeypointTrack,
        feats: torch.Tensor,
        *,
        normalized_feats: Optional[torch.Tensor] = None,
    ) -> None:
        refresh_support_probes(
            track,
            feats,
            normalized_feats=normalized_feats,
            normalize_fn=self._normalize_descriptor,
        )

    def _update_support_probe_mask_flags(
        self,
        track: KeypointTrack,
        patch_mask: Optional[np.ndarray],
    ) -> None:
        update_support_probe_mask_flags(track, patch_mask)

    def _update_appearance_codebook(
        self,
        track: KeypointTrack,
        descriptor: torch.Tensor,
    ) -> None:
        update_appearance_codebook(
            track,
            descriptor,
            max_samples=int(self.runtime_config.appearance_bundle_size),
            normalize_fn=self._normalize_descriptor,
        )

    def _update_manual_anchor_codebook(
        self, track_key: str, descriptor: torch.Tensor
    ) -> None:
        update_manual_anchor_codebook(
            self._manual_anchor_codebooks,
            track_key,
            descriptor,
            max_samples=int(self.runtime_config.appearance_bundle_size),
            normalize_fn=self._normalize_descriptor,
        )

    def _manual_anchor_weight(self, track: KeypointTrack) -> float:
        return manual_anchor_weight(track, reference_weight=self.reference_weight)

    def _part_shared_key(self, track: KeypointTrack) -> Optional[str]:
        return part_shared_key(track)

    def _part_shared_descriptor(
        self,
        track: KeypointTrack,
        device: torch.device,
    ) -> Tuple[Optional[str], Optional[torch.Tensor]]:
        return part_shared_descriptor(track, self._part_shared_descriptors, device)

    def _part_shared_weight(self, track: KeypointTrack, key: Optional[str]) -> float:
        return part_shared_weight(
            track, key, self._part_shared_counts, self.runtime_config
        )

    def _update_part_shared_descriptor(
        self,
        track: KeypointTrack,
        descriptor: torch.Tensor,
        *,
        confidence: float,
    ) -> None:
        update_part_shared_descriptor(
            track,
            descriptor,
            self._part_shared_descriptors,
            self._part_shared_counts,
            self.runtime_config,
            confidence=confidence,
            normalize_fn=self._normalize_descriptor,
        )

    def _candidate_preselect_count(self, track: KeypointTrack, region_size: int) -> int:
        return candidate_preselect_count(
            track,
            region_size,
            max_candidates=self.max_candidates,
            runtime_config=self.runtime_config,
        )

    def _initialize_instance_spans(
        self,
        registry: InstanceRegistry,
        mask_lookup: Optional[Dict[str, np.ndarray]],
    ) -> None:
        self._instance_ref_span = compute_instance_ref_spans(registry, mask_lookup)

    def _prepare_multi_animal_instance_context(
        self,
        previous_positions: Dict[str, Tuple[float, float]],
        active_masks: Dict[str, Optional[np.ndarray]],
    ) -> Dict[str, Dict[str, object]]:
        return prepare_multi_animal_instance_context(
            self.tracks, previous_positions, active_masks, self._instance_ref_span
        )

    def _multi_animal_instance_penalty(
        self,
        track: KeypointTrack,
        candidate_xy: Tuple[float, float],
        instance_context: Dict[str, Dict[str, object]],
    ) -> float:
        return multi_animal_instance_penalty(
            track, candidate_xy, instance_context, self.runtime_config
        )

    def _skeletal_stretch_ratio(
        self,
        track: KeypointTrack,
        candidate_xy: Tuple[float, float],
        previous_positions: Dict[str, Tuple[float, float]],
    ) -> Optional[float]:
        return skeletal_stretch_ratio(
            track, self.tracks, candidate_xy, previous_positions
        )

    def _filter_candidates_by_tracking_constraints(
        self,
        track: KeypointTrack,
        candidates: List[Candidate],
        previous_positions: Dict[str, Tuple[float, float]],
    ) -> List[Candidate]:
        return filter_candidates_by_tracking_constraints(
            track,
            self.tracks,
            candidates,
            previous_positions,
            self.runtime_config,
            skeletal_stretch_fn=self._skeletal_stretch_ratio,
        )

    def _satisfies_tracking_constraints(
        self,
        track: KeypointTrack,
        *,
        candidate_xy: Tuple[float, float],
        previous_positions: Dict[str, Tuple[float, float]],
        instance_context: Dict[str, Dict[str, object]],
    ) -> bool:
        return satisfies_tracking_constraints(
            track,
            self.tracks,
            candidate_xy=candidate_xy,
            previous_positions=previous_positions,
            instance_context=instance_context,
            runtime_config=self.runtime_config,
            skeletal_stretch_fn=self._skeletal_stretch_ratio,
        )

    def _handle_track_miss_limits(
        self,
        track: KeypointTrack,
        *,
        tracking_enabled: bool,
    ) -> None:
        handle_track_miss_limits(
            track,
            max_misses=self.max_misses,
            tracking_enabled=tracking_enabled,
            runtime_config=self.runtime_config,
        )

    def _track_cell_key(
        self, track_key: str, rc: Tuple[int, int]
    ) -> Tuple[str, int, int]:
        return track_cell_key(getattr(self, "tracks", None), track_key, rc)

    def _is_secondary_assignment_track(self, track_key: str) -> bool:
        return is_secondary_assignment_track(getattr(self, "tracks", None), track_key)

    def _resolve_assignments(
        self, track_candidates: Dict[str, List[Candidate]]
    ) -> Dict[str, Optional[Candidate]]:
        use_hungarian = (
            bool(getattr(self.runtime_config, "tracking_enable", False))
            and str(
                getattr(self.runtime_config, "tracking_matcher_algorithm", "greedy")
            )
            .strip()
            .lower()
            == "hungarian"
        )
        return resolve_assignments(
            track_candidates,
            use_hungarian=use_hungarian,
            is_secondary_fn=self._is_secondary_assignment_track,
            track_cell_key_fn=self._track_cell_key,
            greedy_solver=self._resolve_assignments_greedy,
            hungarian_solver=self._resolve_assignments_hungarian,
        )

    def _resolve_assignments_greedy(
        self, track_candidates: Dict[str, List[Candidate]]
    ) -> Dict[str, Optional[Candidate]]:
        return resolve_assignments_greedy(
            track_candidates,
            track_cell_key_fn=self._track_cell_key,
        )

    def _resolve_assignments_hungarian(
        self, track_candidates: Dict[str, List[Candidate]]
    ) -> Dict[str, Optional[Candidate]]:
        return resolve_assignments_hungarian(
            track_candidates,
            track_cell_key_fn=self._track_cell_key,
        )

    def _update_symmetry_midpoints(self) -> None:
        update_symmetry_midpoints(self.tracks, self.runtime_config)

    def _reference_descriptor(
        self,
        feats: torch.Tensor,
        patch_rc: Tuple[int, int],
        grid_hw: Tuple[int, int],
        base_desc: torch.Tensor,
    ) -> torch.Tensor:
        return reference_descriptor(
            feats,
            patch_rc,
            grid_hw,
            base_desc,
            support_radius=self.reference_support_radius,
            center_weight=self.reference_center_weight,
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
