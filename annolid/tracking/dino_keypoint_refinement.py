"""Sub-pixel refinement, optical flow, priors, codebooks, and assignment mixin for DinoKeypointTracker."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

import numpy as np

from annolid.tracking.dino_keypoint_geometry import (
    filter_candidates_by_tracking_constraints,
    handle_track_miss_limits,
    initialize_structural_refs,
    initialize_symmetry_refs,
    refine_keypoint_xy,
    refine_keypoint_xy_from_connected_peak,
    satisfies_tracking_constraints,
    skeletal_stretch_ratio,
    structural_penalty,
    symmetry_penalty,
    update_symmetry_midpoints,
)
from annolid.tracking.dino_keypoint_scoring import (
    appearance_score,
    backward_consistency_score,
    backward_consistency_scores_batch,
    baseline_penalty,
    candidate_preselect_count,
    collect_appearance_codebook,
    is_secondary_assignment_track,
    manual_anchor_weight,
    part_shared_descriptor,
    part_shared_key,
    part_shared_weight,
    reference_descriptor,
    refresh_support_probes,
    resolve_assignments,
    resolve_assignments_greedy,
    resolve_assignments_hungarian,
    resolve_homologous_seed_descriptor,
    sample_support_probes,
    support_score,
    support_scores_batch,
    track_cell_key,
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
    RefineRegion,
    SupportProbe,
)
from annolid.tracking.dino_mask_roi import (
    body_prior_penalty,
    compute_body_prior,
    compute_body_priors,
    compute_instance_ref_spans,
    multi_animal_instance_penalty,
    point_in_mask,
    prepare_multi_animal_instance_context,
    should_accept_body_prior,
    snap_point_to_mask,
)
from annolid.tracking.dino_motion_flow import (
    apply_pixel_flow_refinement,
    apply_pixel_region_template_refinement,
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
    refine_patch_region_gaussian,
)

if TYPE_CHECKING:
    import torch

__all__ = ["DinoKeypointRefinementMixin"]


class DinoKeypointRefinementMixin:
    """Refinement, motion/body/structural priors, codebooks, and assignment helpers."""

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
            is DinoKeypointRefinementMixin._track_pixel_flow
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
