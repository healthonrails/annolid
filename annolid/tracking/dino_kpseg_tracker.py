"""Cutie + DinoKPSEG tracker that outputs instance polygons + keypoints."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import math

from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    set_visibility_flags,
)
from annolid.data.videos import CV2Video
from annolid.tracking.annotation_adapter import AnnotationAdapter
from annolid.tracking.configuration import CutieDinoTrackerConfig
from annolid.tracking.cutie_mask_manager import CutieMaskManager, MaskResult
from annolid.tracking.frame_skip import (
    build_seeded_frame_index,
    remove_seeded_frame,
    should_skip_finished_frame_between_adjacent_seeded_frames,
)
from annolid.tracking.dino_kpseg_annotations import (
    DinoKPSEGAnnotationParser,
    ManualAnnotation,
)
from annolid.tracking.domain import (
    InstanceRegistry,
    KeypointState,
    normalize_group_id,
)
from annolid.tracking.dino_keypoint_tracker import DinoKeypointTracker
from annolid.tracking.kpseg_smoothing import KeypointSmoother
from annolid.tracking.video_seed_utils import (
    apply_fallback_masks_to_registry,
    apply_mask_results_to_registry,
    collect_manual_annotation_frames,
    find_latest_tracked_frame_before,
    is_processor_stop_requested,
    mask_lookup_from_registry,
    normalize_tracking_frame_range,
    release_video_loader,
    report_processor_progress,
    resolve_video_fps,
    safe_load_frame,
    snapshot_cutie_masks,
)
from annolid.utils.annotation_store import AnnotationStore, AnnotationStoreError
from annolid.utils.files import (
    find_manual_labeled_json_files,
    get_frame_number_from_json,
)
from annolid.utils.logger import logger
from PIL import Image

# Lazy/monkeypatchable DinoKPSEG runtime sentinels (resolved on demand when None
# so lean `annolid[gui]` installs never import torch at module load).
DinoKPSEGPredictor: Any = None
TemporalFusionConfig: Any = None
build_instance_crops: Any = None
mask_bbox: Any = None
predict_on_instance_crops: Any = None


def _resolve_kpseg_predictor_classes() -> Tuple[Any, Any]:
    pred_cls = DinoKPSEGPredictor
    fusion_cls = TemporalFusionConfig
    if pred_cls is None or fusion_cls is None:
        from annolid.segmentation.dino_kpseg import (
            DinoKPSEGPredictor as _DinoKPSEGPredictor,
            TemporalFusionConfig as _TemporalFusionConfig,
        )

        if pred_cls is None:
            pred_cls = _DinoKPSEGPredictor
        if fusion_cls is None:
            fusion_cls = _TemporalFusionConfig
    return pred_cls, fusion_cls


def _resolve_kpseg_inference_helpers() -> Tuple[Any, Any, Any]:
    build_fn = build_instance_crops
    bbox_fn = mask_bbox
    predict_fn = predict_on_instance_crops
    if build_fn is None or bbox_fn is None or predict_fn is None:
        from annolid.segmentation.dino_kpseg.inference_utils import (
            build_instance_crops as _build_instance_crops,
            mask_bbox as _mask_bbox,
            predict_on_instance_crops as _predict_on_instance_crops,
        )

        if build_fn is None:
            build_fn = _build_instance_crops
        if bbox_fn is None:
            bbox_fn = _mask_bbox
        if predict_fn is None:
            predict_fn = _predict_on_instance_crops
    return build_fn, bbox_fn, predict_fn


@dataclass(slots=True)
class _KPSEGInstanceContext:
    gid: int
    instance_key: str
    instance: object
    mask: Optional[np.ndarray]
    max_jump_px: float
    mask_points_xy: Optional[np.ndarray]
    mask_centroid_xy: Optional[Tuple[float, float]]


class DinoKPSEGVideoProcessor:
    """Video orchestrator: Cutie polygons + DinoKPSEG keypoints per instance."""

    allow_force_thread_terminate = False

    def __init__(
        self,
        video_path: str,
        *,
        result_folder: Optional[Path],
        kpseg_weights: str | Path,
        tracker_model_name: Optional[str] = None,
        device: Optional[str] = None,
        runtime_config: Optional[CutieDinoTrackerConfig] = None,
        bbox_padding_px: int = 8,
    ) -> None:
        self.video_path = str(video_path)
        self.video_loader = CV2Video(self.video_path)
        self._video_released = False
        try:
            first_frame = self.video_loader.get_first_frame()
            if first_frame is None:
                raise RuntimeError("Video contains no frames.")
            self.video_height, self.video_width = first_frame.shape[:2]
            self.total_frames = self.video_loader.total_frames()

            self.video_result_folder = (
                Path(result_folder)
                if result_folder
                else Path(self.video_path).with_suffix("")
            )
            self.video_result_folder.mkdir(parents=True, exist_ok=True)

            self.config = (
                replace(runtime_config)
                if runtime_config is not None
                else CutieDinoTrackerConfig()
            )
            # This processor is the "Cutie + DinoKPSEG" pipeline: ensure Cutie is on and
            # keypoints are produced for each tracked polygon without mutating caller config.
            self.config.use_cutie_tracking = True
            if (
                str(getattr(self.config, "kpseg_apply_mode", "never") or "never")
                .strip()
                .lower()
                == "never"
            ):
                self.config.kpseg_apply_mode = "always"
            # Cutie + DinoKPSEG contract: keypoints must stay inside instance polygons.
            # Force inside-mask tracking/search and inside-mask kpseg fusion gates.
            self.config.restrict_to_initial_mask = True
            self.config.kpseg_use_mask_gate = True
            self.config.mask_enforce_position = True
            self.config.mask_enforce_reject_outside = True
            self.config.normalize()
            self.adapter = AnnotationAdapter(
                image_height=self.video_height,
                image_width=self.video_width,
                persist_json=self.config.persist_labelme_json,
                ambiguous_point_policy=str(
                    getattr(self.config, "ambiguous_point_policy", "withhold")
                    or "withhold"
                ),
            )
            self.mask_manager = CutieMaskManager(
                Path(self.video_path),
                adapter=self.adapter,
                config=self.config,
            )
            if hasattr(self.mask_manager, "results_folder"):
                self.mask_manager.results_folder = self.video_result_folder
            predictor_cls, temporal_fusion_cls = _resolve_kpseg_predictor_classes()
            temporal_cfg = temporal_fusion_cls(
                enable=bool(self.config.kpseg_temporal_fusion_enable),
                alpha=float(self.config.kpseg_temporal_fusion_alpha),
                low_conf_threshold=float(
                    self.config.kpseg_temporal_fusion_low_conf_threshold
                ),
                max_instances=int(self.config.kpseg_temporal_fusion_max_instances),
            )
            try:
                self.predictor = predictor_cls(
                    kpseg_weights,
                    device=device,
                    temporal_fusion=temporal_cfg,
                )
            except TypeError:
                # Backward compatibility for monkeypatched predictor doubles.
                self.predictor = predictor_cls(kpseg_weights, device=device)
                set_fusion = getattr(self.predictor, "set_temporal_fusion_config", None)
                if callable(set_fusion):
                    set_fusion(temporal_cfg)
            self.keypoint_names = list(self.predictor.keypoint_names or [])
            tracker_name = (
                tracker_model_name
                if tracker_model_name
                else getattr(self.predictor.meta, "model_name", None)
            )
            tracker_device = (
                getattr(self.predictor, "device", None) if device is None else device
            )
            self._tracker_name: str = str(tracker_name) if tracker_name else ""
            self._tracker_device: Optional[str] = (
                str(tracker_device) if tracker_device is not None else None
            )
            self._keypoint_tracker: Optional[DinoKeypointTracker] = None
            self._keypoint_tracker_started = False

            fps = resolve_video_fps(
                self.video_loader,
                self.config,
                fps_attr="kpseg_smoothing_fps",
                default=30.0,
            )
            self._kpseg_smoother = KeypointSmoother(
                mode=str(self.config.kpseg_smoothing or "none"),
                fps=float(fps),
                ema_alpha=float(self.config.kpseg_smoothing_alpha),
                min_score=float(self.config.kpseg_smoothing_min_score),
                one_euro_min_cutoff=float(self.config.kpseg_one_euro_min_cutoff),
                one_euro_beta=float(self.config.kpseg_one_euro_beta),
                one_euro_d_cutoff=float(self.config.kpseg_one_euro_d_cutoff),
                kalman_process_noise=float(self.config.kpseg_kalman_process_noise),
                kalman_measurement_noise=float(
                    self.config.kpseg_kalman_measurement_noise
                ),
            )

            self.pred_worker = None
            self._bbox_padding_px = max(0, int(bbox_padding_px))
            self._instance_display_labels: Dict[str, str] = {}
            self._instance_numeric_id_by_label: Dict[str, int] = {}
            self._instance_label_by_numeric_id: Dict[int, str] = {}
            self._next_instance_numeric_id: int = 0
            self.annotation_parser = DinoKPSEGAnnotationParser(
                image_height=self.video_height,
                image_width=self.video_width,
                adapter=self.adapter,
            )
            self._kpseg_enabled_by_instance: Dict[str, bool] = {}
            self._kpseg_good_streak: Dict[str, int] = {}
            self._kpseg_bad_streak: Dict[str, int] = {}
            self._stop_requested = False
        except Exception:
            release_video_loader(self.video_loader)
            self._video_released = True
            raise

    def _reset_instance_id_state(self) -> None:
        self._instance_numeric_id_by_label = {}
        self._instance_label_by_numeric_id = {}
        self._next_instance_numeric_id = 0

    def _reserve_instance_numeric_id(
        self,
        *,
        instance_label: str,
        preferred: Optional[int] = None,
    ) -> int:
        label = str(instance_label)
        existing = self._instance_numeric_id_by_label.get(label)
        if existing is not None:
            return int(existing)

        if preferred is not None:
            candidate = int(preferred)
            owner = self._instance_label_by_numeric_id.get(candidate)
            if owner is None or owner == label:
                self._instance_numeric_id_by_label[label] = int(candidate)
                self._instance_label_by_numeric_id[int(candidate)] = label
                self._next_instance_numeric_id = max(
                    int(self._next_instance_numeric_id), int(candidate) + 1
                )
                return int(candidate)

        candidate = int(self._next_instance_numeric_id)
        while candidate in self._instance_label_by_numeric_id:
            candidate += 1
        self._instance_numeric_id_by_label[label] = int(candidate)
        self._instance_label_by_numeric_id[int(candidate)] = label
        self._next_instance_numeric_id = int(candidate) + 1
        return int(candidate)

    def _resolve_instance_numeric_id(self, instance_label: str) -> int:
        preferred = self._normalize_group_id(instance_label)
        return self._reserve_instance_numeric_id(
            instance_label=str(instance_label),
            preferred=(int(preferred) if preferred is not None else None),
        )

    def _ensure_keypoint_tracker(self) -> DinoKeypointTracker:
        if self._keypoint_tracker is None:
            self._keypoint_tracker = DinoKeypointTracker(
                model_name=str(self._tracker_name or ""),
                short_side=int(self.predictor.meta.short_side),
                device=self._tracker_device,
                runtime_config=self.config,
            )
        return self._keypoint_tracker

    def _reset_kpseg_auto_gate(self) -> None:
        self._kpseg_enabled_by_instance.clear()
        self._kpseg_good_streak.clear()
        self._kpseg_bad_streak.clear()

    def set_pred_worker(self, pred_worker) -> None:
        self.pred_worker = pred_worker

    def request_stop(self) -> None:
        """Request cooperative cancellation without killing the Qt worker thread."""
        self._stop_requested = True
        tracker = getattr(self, "_keypoint_tracker", None)
        request_tracker_stop = getattr(tracker, "request_stop", None)
        if callable(request_tracker_stop):
            request_tracker_stop()

    def allows_force_terminate(self) -> bool:
        """DINO/Transformers/MPS work is not safe to kill with QThread.terminate()."""
        return False

    def process_video(
        self,
        *,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
        step: int = 1,
        pred_worker: Optional[object] = None,
    ) -> str:
        if pred_worker is not None:
            self.set_pred_worker(pred_worker)
        if getattr(self, "_video_released", False):
            self.video_loader = CV2Video(self.video_path)
            self._video_released = False
        try:
            with AnnotationStore.write_session(self.video_result_folder):
                return self._process_video_impl(
                    start_frame=start_frame,
                    end_frame=end_frame,
                    step=step,
                )
        except Exception as exc:  # pragma: no cover - top-level guard
            logger.exception("DinoKPSEG tracking failed")
            if self.config.error_hook:
                self.config.error_hook(exc)
            raise
        finally:
            release_video_loader(self.video_loader)
            self._video_released = True
            if self._keypoint_tracker is not None:
                release_caches = getattr(
                    self._keypoint_tracker, "release_transient_caches", None
                )
                if callable(release_caches):
                    release_caches()
            try:
                from annolid.utils.devices import clear_device_cache

                clear_device_cache()
            except Exception:
                logger.debug(
                    "Unable to clear accelerator cache after DinoKPSEG tracking",
                    exc_info=True,
                )

    def _process_video_impl(
        self,
        *,
        start_frame: Optional[int],
        end_frame: Optional[int],
        step: int,
    ) -> str:
        manual_seed = self._resolve_initial_seed(start_frame=start_frame)
        start_frame, end_frame, step = normalize_tracking_frame_range(
            initial_frame=manual_seed.frame_number,
            start_frame=start_frame,
            end_frame=end_frame,
            step=step,
            total_frames=self.total_frames,
        )

        manual_frames = self._manual_annotation_frames(
            start_frame=start_frame,
            end_frame=end_frame,
        )
        manual_frames.pop(manual_seed.frame_number, None)
        manual_frames = self._filter_valid_manual_frames(manual_frames)
        seeded_frames = build_seeded_frame_index(
            manual_seed.frame_number,
            manual_frames.keys(),
        )
        finished_frame_cache: Dict[int, bool] = {}
        self._reset_instance_id_state()
        self._reset_kpseg_auto_gate()

        self.mask_manager.reset_state()
        self.predictor.reset_state()
        if self._keypoint_tracker is not None:
            self._keypoint_tracker.reset_state()
        self._keypoint_tracker_started = False
        self._kpseg_smoother.reset()

        seed_frame_rgb = safe_load_frame(self.video_loader, manual_seed.frame_number)
        if seed_frame_rgb is None:
            raise RuntimeError(
                "Unable to load the initial seed frame for DinoKPSEG tracking."
            )
        if self._should_stop():
            logger.info("DinoKPSEG tracking stopped before predictor initialization.")
            return "Cutie + DinoKPSEG tracking stopped early."
        self._instance_display_labels.update(manual_seed.display_labels)
        if self.mask_manager.enabled:
            self.mask_manager.prime(
                manual_seed.frame_number, seed_frame_rgb, manual_seed.registry
            )
        if self._should_stop():
            logger.info("DinoKPSEG tracking stopped before keypoint initialization.")
            return "Cutie + DinoKPSEG tracking stopped early."
        mask_lookup = self._mask_lookup_from_registry(manual_seed.registry)
        has_seed_keypoints = any(
            bool(points)
            for points in (manual_seed.keypoints_by_instance or {}).values()
        )
        if has_seed_keypoints:
            tracker = self._ensure_keypoint_tracker()
            tracker.start(
                Image.fromarray(seed_frame_rgb),
                manual_seed.registry,
                mask_lookup,
            )
            self._keypoint_tracker_started = True
        if self._should_stop():
            logger.info("DinoKPSEG tracking stopped before predictor seeding.")
            return "Cutie + DinoKPSEG tracking stopped early."
        self._seed_predictor_from_manual(
            seed_frame_rgb,
            manual_seed.registry,
            manual_seed.keypoints_by_instance,
        )

        frame_numbers = list(range(start_frame, end_frame + 1, step))
        frames_to_process = [
            frame for frame in frame_numbers if frame != manual_seed.frame_number
        ]
        total_steps = max(1, len(frames_to_process))
        processed = 0
        stopped_early = False

        registry = manual_seed.registry
        for frame_number in frame_numbers:
            if frame_number == manual_seed.frame_number:
                continue
            if self._should_stop():
                stopped_early = True
                break

            manual_path = manual_frames.get(frame_number)
            if manual_path is not None:
                manual_frames.pop(frame_number, None)
                frame_rgb = safe_load_frame(self.video_loader, frame_number)
                if frame_rgb is None:
                    logger.warning(
                        "Manual resume skipped for frame %s: frame unavailable",
                        frame_number,
                    )
                    remove_seeded_frame(seeded_frames, frame_number)
                else:
                    resume = self._resume_from_manual_annotation(
                        frame_number, manual_path, prior_registry=registry
                    )
                    if resume is not None:
                        registry = resume.registry
                        self._instance_display_labels.update(resume.display_labels)
                        if self._should_stop():
                            stopped_early = True
                            break
                        if self.mask_manager.enabled:
                            self.mask_manager.prime(frame_number, frame_rgb, registry)
                        if self._should_stop():
                            stopped_early = True
                            break
                        mask_lookup = self._mask_lookup_from_registry(registry)
                        has_seed_keypoints = any(
                            bool(points)
                            for points in (resume.keypoints_by_instance or {}).values()
                        )
                        self._keypoint_tracker_started = False
                        if has_seed_keypoints:
                            tracker = self._ensure_keypoint_tracker()
                            tracker.start(
                                Image.fromarray(frame_rgb),
                                registry,
                                mask_lookup,
                            )
                            self._keypoint_tracker_started = True
                        if self._should_stop():
                            stopped_early = True
                            break
                        self._seed_predictor_from_manual(
                            frame_rgb, registry, resume.keypoints_by_instance
                        )
                        processed += 1
                        self._report_progress(processed, total_steps)
                        if self.config.analytics_hook:
                            self.config.analytics_hook(
                                {
                                    "frame": frame_number,
                                    "keypoints": len(registry.keypoint_payload()),
                                    "masks": len(mask_lookup),
                                }
                            )
                        continue
                    # Invalid manual seed file: process this frame normally and
                    # remove it from seeded boundaries for skip decisions.
                    remove_seeded_frame(seeded_frames, frame_number)

            if should_skip_finished_frame_between_adjacent_seeded_frames(
                frame_number=frame_number,
                seeded_frames=seeded_frames,
                video_result_folder=self.video_result_folder,
                finished_frame_cache=finished_frame_cache,
            ):
                processed += 1
                self._report_progress(processed, total_steps)
                continue

            frame_rgb = safe_load_frame(self.video_loader, frame_number)
            if frame_rgb is None:
                logger.warning("Skipping missing frame %s", frame_number)
                continue

            mask_results = self.mask_manager.update_masks(
                frame_number, frame_rgb, registry
            )
            if self._should_stop():
                stopped_early = True
                break
            if mask_results:
                self._apply_mask_results(registry, mask_results)

            mask_lookup = self._mask_lookup_from_registry(registry)
            if self._keypoint_tracker_started and self._keypoint_tracker is not None:
                tracker_results = self._keypoint_tracker.update(
                    Image.fromarray(frame_rgb),
                    mask_lookup,
                )
                if tracker_results:
                    registry.apply_tracker_results(
                        tracker_results, frame_number=frame_number
                    )
                if self._should_stop():
                    stopped_early = True
                    break

            frame_bgr = frame_rgb[:, :, ::-1]
            self._maybe_apply_kpseg(frame_bgr, registry, frame_number=frame_number)
            if self._should_stop():
                stopped_early = True
                break
            self._write_annotation(frame_number, registry)

            processed += 1
            self._report_progress(processed, total_steps)
            if self.config.analytics_hook:
                self.config.analytics_hook(
                    {
                        "frame": frame_number,
                        "keypoints": len(registry.keypoint_payload()),
                        "masks": len(mask_lookup),
                    }
                )

        message = "Cutie + DinoKPSEG tracking completed."
        if stopped_early:
            message = "Cutie + DinoKPSEG tracking stopped early."
        logger.info(message)
        return message

    def _report_progress(self, processed: int, total: int) -> None:
        report_processor_progress(
            processed=processed,
            total=total,
            pred_worker=self.pred_worker,
            progress_hook=self.config.progress_hook,
        )

    def _should_stop(self) -> bool:
        return is_processor_stop_requested(
            stop_requested=self._stop_requested,
            pred_worker=self.pred_worker,
        )

    def _manual_annotation_frames(
        self,
        *,
        start_frame: int,
        end_frame: int,
    ) -> Dict[int, Path]:
        return collect_manual_annotation_frames(
            self.video_result_folder,
            start_frame=start_frame,
            end_frame=end_frame,
        )

    def _filter_valid_manual_frames(
        self, manual_frames: Dict[int, Path]
    ) -> Dict[int, Path]:
        valid: Dict[int, Path] = {}
        for frame_number, manual_path in manual_frames.items():
            try:
                self.annotation_parser.read_manual_annotation(frame_number, manual_path)
            except Exception as exc:
                logger.warning(
                    "Ignoring invalid manual seed frame %s (%s): %s",
                    frame_number,
                    manual_path,
                    exc,
                )
                continue
            valid[int(frame_number)] = manual_path
        return valid

    def _resolve_initial_seed(self, *, start_frame: Optional[int]) -> ManualAnnotation:
        manual_seed = self._load_initial_state(self.video_result_folder)
        if start_frame is None:
            return manual_seed

        try:
            requested = int(start_frame)
        except (TypeError, ValueError) as exc:
            logger.debug(
                "Invalid start_frame %r for DinoKPSEG; using initial seed (%s)",
                start_frame,
                exc,
            )
            return manual_seed
        requested = max(0, min(int(requested), int(self.total_frames) - 1))
        requested_path = (
            self.video_result_folder
            / f"{self.video_result_folder.name}_{requested:09d}.json"
        )

        try:
            resolved = self.annotation_parser.read_manual_annotation(
                requested,
                requested_path,
                prior_registry=(
                    manual_seed.registry
                    if int(requested) != int(manual_seed.frame_number)
                    else None
                ),
            )
            if (
                resolved.registry.instances_with_masks()
                or resolved.registry.keypoint_payload()
            ):
                logger.info(
                    "Using requested seed frame %s for DinoKPSEG tracking.", requested
                )
                return resolved
        except (
            AnnotationStoreError,
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
        ):
            logger.debug(
                "Requested seed frame %s could not be loaded for DinoKPSEG tracking",
                requested,
                exc_info=True,
            )

        base_seed = manual_seed
        available_frames: List[int] = []
        for filename in find_manual_labeled_json_files(str(self.video_result_folder)):
            try:
                available_frames.append(int(get_frame_number_from_json(filename)))
            except (TypeError, ValueError) as exc:
                logger.debug(
                    "Skipping manual label file with non-numeric frame %s: %s",
                    filename,
                    exc,
                )
                continue
        if available_frames:
            lower_or_equal = [frame for frame in available_frames if frame <= requested]
            candidate = max(lower_or_equal) if lower_or_equal else min(available_frames)
            if int(candidate) != int(manual_seed.frame_number):
                candidate_path = (
                    self.video_result_folder
                    / f"{self.video_result_folder.name}_{int(candidate):09d}.json"
                )
                try:
                    base_seed = self.annotation_parser.read_manual_annotation(
                        int(candidate), candidate_path
                    )
                except (
                    AnnotationStoreError,
                    OSError,
                    RuntimeError,
                    ValueError,
                    TypeError,
                    KeyError,
                ):
                    logger.debug(
                        "Candidate seed frame %s could not be loaded for DinoKPSEG tracking",
                        candidate,
                        exc_info=True,
                    )

        tracked_candidate = find_latest_tracked_frame_before(
            self.video_result_folder,
            target_frame=requested,
            min_frame=int(base_seed.frame_number),
        )
        if tracked_candidate is not None:
            tracked_frame, tracked_path = tracked_candidate
            try:
                tracked_seed = self.annotation_parser.read_manual_annotation(
                    int(tracked_frame),
                    tracked_path,
                    prior_registry=base_seed.registry,
                )
                if tracked_seed.registry.instances_with_masks():
                    logger.info(
                        "Resuming DinoKPSEG tracking from persisted frame %s before requested frame %s.",
                        tracked_frame,
                        requested,
                    )
                    return tracked_seed
            except Exception:
                logger.debug(
                    "Failed to parse persisted DinoKPSEG frame %s; falling back to manual seed %s.",
                    tracked_path,
                    base_seed.frame_number,
                    exc_info=True,
                )

        logger.info(
            "Requested seed frame %s unavailable; using nearest manual frame %s.",
            requested,
            int(base_seed.frame_number),
        )
        return base_seed

    def _load_initial_state(self, annotation_dir: Path) -> ManualAnnotation:
        json_files = find_manual_labeled_json_files(str(annotation_dir))
        if not json_files:
            raise RuntimeError(
                "No labeled JSON files found. Provide an initial polygon annotation for the first frame."
            )
        store = AnnotationStore.for_frame_path(
            annotation_dir / f"{annotation_dir.name}_000000000.json"
        )
        store_mtime: Optional[float] = None
        if store.store_path.exists():
            try:
                store_mtime = store.store_path.stat().st_mtime
            except OSError:
                store_mtime = None
        candidates: List[Tuple[float, int, Path]] = []
        for name in json_files:
            path = annotation_dir / name
            try:
                frame_idx = int(get_frame_number_from_json(name))
            except (TypeError, ValueError):
                continue
            try:
                mtime = path.stat().st_mtime
            except FileNotFoundError:
                if store_mtime is not None and store.has_frame_fast(frame_idx):
                    mtime = store_mtime
                else:
                    continue
            candidates.append((mtime, frame_idx, path))
        if not candidates:
            raise RuntimeError(
                "No labeled JSON files found. Provide an initial polygon annotation for the first frame."
            )
        _, frame_number, latest_json = max(
            candidates, key=lambda item: (item[0], item[1])
        )
        return self.annotation_parser.read_manual_annotation(frame_number, latest_json)

    def _resume_from_manual_annotation(
        self,
        frame_number: int,
        manual_path: Path,
        *,
        prior_registry: Optional[InstanceRegistry] = None,
    ) -> Optional[ManualAnnotation]:
        previous_masks = snapshot_cutie_masks(self.mask_manager)

        try:
            manual = self.annotation_parser.read_manual_annotation(
                frame_number,
                manual_path,
                prior_registry=prior_registry,
            )
        except Exception as exc:
            logger.warning(
                "Manual resume skipped for frame %s: failed to read %s (%s)",
                frame_number,
                manual_path,
                exc,
            )
            return None

        apply_fallback_masks_to_registry(manual.registry, previous_masks)

        self.mask_manager.reset_state()
        self.predictor.reset_state()
        if self._keypoint_tracker is not None:
            try:
                self._keypoint_tracker.reset_state(preserve_manual_anchors=True)
            except TypeError:
                self._keypoint_tracker.reset_state()
        self._keypoint_tracker_started = False
        self._kpseg_smoother.reset()
        self._reset_kpseg_auto_gate()
        return manual

    @staticmethod
    def _normalize_group_id(value: object) -> Optional[int]:
        return normalize_group_id(value)

    def _apply_mask_results(
        self,
        registry: InstanceRegistry,
        mask_results: Dict[str, MaskResult],
    ) -> None:
        apply_mask_results_to_registry(registry, mask_results)

    def _mask_lookup_from_registry(
        self,
        registry: InstanceRegistry,
    ) -> Dict[str, np.ndarray]:
        return mask_lookup_from_registry(registry, self.adapter)

    def _seed_predictor_from_manual(
        self,
        frame_rgb: np.ndarray,
        registry: InstanceRegistry,
        keypoints_by_instance: Dict[str, Dict[str, Tuple[float, float]]],
    ) -> None:
        if not self.keypoint_names:
            return
        frame_bgr = frame_rgb[:, :, ::-1]
        for instance in registry:
            if self._should_stop():
                return
            gid = self._resolve_instance_numeric_id(str(instance.label))
            manual_points = keypoints_by_instance.get(instance.label, {})
            if not manual_points:
                continue

            bbox = self._bbox_from_instance_mask(instance)
            if bbox is None:
                continue
            x1, y1, x2, y2 = bbox
            if x2 <= x1 or y2 <= y1:
                continue
            crop_bgr = frame_bgr[y1:y2, x1:x2]
            crop_mask = self._crop_mask_for_instance(instance, x1, y1, x2, y2)
            try:
                pred = self.predictor.predict(
                    crop_bgr,
                    mask=crop_mask,
                    stabilize_lr=False,
                    instance_id=int(gid),
                    offset_xy=(float(x1), float(y1)),
                )
            except TypeError:
                pred = self.predictor.predict(
                    crop_bgr,
                    mask=crop_mask,
                    stabilize_lr=False,
                    instance_id=int(gid),
                )
            coords = [
                (float(x) + float(x1), float(y) + float(y1))
                for x, y in (getattr(pred, "keypoints_xy", None) or ())
            ]
            raw_scores = list(getattr(pred, "keypoint_scores", None) or ())
            scores = [
                float(raw_scores[i]) if i < len(raw_scores) else 0.0
                for i in range(len(coords))
            ]
            while len(coords) < len(self.keypoint_names):
                coords.append((float(x1 + x2) * 0.5, float(y1 + y2) * 0.5))
                scores.append(0.0)

            for idx, name in enumerate(self.keypoint_names):
                manual_xy = manual_points.get(name)
                if manual_xy is None:
                    continue
                mx, my = float(manual_xy[0]), float(manual_xy[1])
                if not (math.isfinite(mx) and math.isfinite(my)):
                    continue
                coords[idx] = (mx, my)
                scores[idx] = 1.0

            self.predictor.seed_instance_state(
                int(gid),
                keypoints_xy=coords,
                keypoint_scores=scores,
            )

    def _bbox_from_instance_mask(
        self,
        instance,
    ) -> Optional[Tuple[int, int, int, int]]:
        mask = instance.mask_bitmap
        if mask is None and instance.polygon is not None:
            mask = self.adapter.mask_bitmap_from_polygon(instance.polygon)
        if mask is None:
            return None
        _, mask_bbox_fn, _ = _resolve_kpseg_inference_helpers()
        return mask_bbox_fn(
            mask.astype(bool),
            pad_px=int(self._bbox_padding_px),
            image_hw=(int(self.video_height), int(self.video_width)),
        )

    def _crop_mask_for_instance(
        self,
        instance,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> Optional[np.ndarray]:
        mask = instance.mask_bitmap
        if mask is None and instance.polygon is not None:
            mask = self.adapter.mask_bitmap_from_polygon(instance.polygon)
        if mask is None:
            return None
        return mask[y1:y2, x1:x2]

    @staticmethod
    def _keypoint_key(instance_label: str, keypoint_label: str) -> str:
        return f"{instance_label}:{keypoint_label}"

    def _build_kpseg_instance_contexts(
        self,
        registry: InstanceRegistry,
        *,
        use_mask_gate: bool,
    ) -> Tuple[Dict[int, _KPSEGInstanceContext], List[Tuple[int, np.ndarray]]]:
        contexts: Dict[int, _KPSEGInstanceContext] = {}
        instance_masks: List[Tuple[int, np.ndarray]] = []

        for instance in registry:
            if self._should_stop():
                return
            gid = self._resolve_instance_numeric_id(str(instance.label))
            mask = instance.mask_bitmap
            if mask is None and instance.polygon is not None:
                mask = self.adapter.mask_bitmap_from_polygon(instance.polygon)
            if mask is None:
                continue

            mask_bool = mask.astype(bool)
            if not np.any(mask_bool):
                continue

            ys, xs = np.nonzero(mask_bool)
            if xs.size == 0 or ys.size == 0:
                continue

            points_xy = np.column_stack((xs, ys)).astype(np.float32)
            centroid_xy = (float(xs.mean()), float(ys.mean()))
            max_jump_px = float(getattr(self.config, "kpseg_max_jump_px", 0.0))
            if max_jump_px <= 0.0:
                max_jump_px = self._resolve_max_jump_px(mask_bool)

            context = _KPSEGInstanceContext(
                gid=int(gid),
                instance_key=str(instance.label),
                instance=instance,
                mask=(mask_bool if use_mask_gate else None),
                max_jump_px=float(max_jump_px),
                mask_points_xy=points_xy,
                mask_centroid_xy=centroid_xy,
            )
            contexts[int(gid)] = context
            instance_masks.append((int(gid), mask_bool))

        return contexts, instance_masks

    def _project_coord_to_instance_mask(
        self,
        coord: Tuple[float, float],
        context: _KPSEGInstanceContext,
        *,
        fallback_xy: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, float]:
        cx, cy = float(coord[0]), float(coord[1])
        finite_coord = math.isfinite(cx) and math.isfinite(cy)
        mask = context.mask
        if mask is None:
            if finite_coord:
                return (cx, cy)
            if (
                fallback_xy is not None
                and math.isfinite(fallback_xy[0])
                and math.isfinite(fallback_xy[1])
            ):
                return (float(fallback_xy[0]), float(fallback_xy[1]))
            if context.mask_centroid_xy is not None:
                return (
                    float(context.mask_centroid_xy[0]),
                    float(context.mask_centroid_xy[1]),
                )
            return (0.0, 0.0)

        if finite_coord and self._point_in_mask((cx, cy), mask):
            return (cx, cy)
        if fallback_xy is not None and self._point_in_mask(fallback_xy, mask):
            return (float(fallback_xy[0]), float(fallback_xy[1]))

        if finite_coord:
            points = context.mask_points_xy
            if points is not None and points.size > 0:
                target = np.asarray([cx, cy], dtype=np.float32)
                deltas = points - target[None, :]
                d2 = np.einsum("ij,ij->i", deltas, deltas)
                best = points[int(np.argmin(d2))]
                return (float(best[0]), float(best[1]))

        if context.mask_centroid_xy is not None:
            return (
                float(context.mask_centroid_xy[0]),
                float(context.mask_centroid_xy[1]),
            )
        return (cx, cy) if finite_coord else (0.0, 0.0)

    def _align_predictions_to_schema(
        self,
        *,
        context: _KPSEGInstanceContext,
        coords: List[Tuple[float, float]],
        scores: List[float],
        project: bool = False,
    ) -> Tuple[List[Tuple[float, float]], List[float]]:
        aligned_coords: List[Tuple[float, float]] = []
        aligned_scores: List[float] = []

        for idx, label in enumerate(self.keypoint_names):
            key = self._keypoint_key(context.instance_key, str(label))
            prev = context.instance.keypoints.get(key)
            fallback_prev = (float(prev.x), float(prev.y)) if prev is not None else None

            if idx < len(coords):
                coord = (float(coords[idx][0]), float(coords[idx][1]))
                score = float(scores[idx]) if idx < len(scores) else 0.0
            elif prev is not None:
                coord = fallback_prev
                score = float(prev.confidence)
            elif context.mask_centroid_xy is not None:
                coord = (
                    float(context.mask_centroid_xy[0]),
                    float(context.mask_centroid_xy[1]),
                )
                score = 0.0
            else:
                coord = (0.0, 0.0)
                score = 0.0

            if project:
                coord = self._project_coord_to_instance_mask(
                    coord, context, fallback_xy=fallback_prev
                )
            aligned_coords.append(coord)
            aligned_scores.append(score)

        return aligned_coords, aligned_scores

    def _is_kpseg_measurement_reliable(
        self,
        *,
        context: _KPSEGInstanceContext,
        coord: Tuple[float, float],
        score: float,
        prev: Optional[KeypointState],
        min_score: float,
        instance_fallback: bool,
    ) -> bool:
        if instance_fallback:
            return False
        cx, cy = float(coord[0]), float(coord[1])
        fscore = float(score)
        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(fscore)):
            return False
        if fscore < float(min_score):
            return False
        if context.mask is not None and not self._point_in_mask((cx, cy), context.mask):
            return False
        if prev is not None and float(context.max_jump_px) > 0.0:
            dx = cx - float(prev.x)
            dy = cy - float(prev.y)
            if (dx * dx + dy * dy) > float(context.max_jump_px) * float(
                context.max_jump_px
            ):
                return False
        return True

    def _maybe_apply_kpseg(
        self,
        frame_bgr: np.ndarray,
        registry: InstanceRegistry,
        *,
        frame_number: int,
    ) -> None:
        mode = (
            str(getattr(self.config, "kpseg_apply_mode", "never") or "never")
            .strip()
            .lower()
        )
        if mode not in ("never", "auto", "always"):
            mode = "never"
        if mode == "never":
            return

        if not self.keypoint_names:
            pred = self.predictor.predict(frame_bgr, stabilize_lr=False)
            self.keypoint_names = [str(i) for i in range(len(pred.keypoints_xy))]
            self.predictor.reset_state()

        corrections: Dict[str, Tuple[float, float]] = {}
        # Pipeline guarantee: keypoint search/estimation happens inside instance masks.
        use_mask_gate = True
        context_by_gid, instance_masks = self._build_kpseg_instance_contexts(
            registry,
            use_mask_gate=use_mask_gate,
        )
        if not context_by_gid:
            return

        build_crops_fn, _, predict_crops_fn = _resolve_kpseg_inference_helpers()
        crops = build_crops_fn(
            frame_bgr,
            instance_masks,
            pad_px=int(self._bbox_padding_px),
            use_mask_gate=use_mask_gate,
        )
        preds_by_id = {
            int(idx): pred
            for idx, pred in predict_crops_fn(
                self.predictor,
                crops,
                stabilize_lr=True,
            )
        }

        smoother_mode = "none"
        if self._kpseg_smoother is not None:
            smoother_mode = (
                str(getattr(self._kpseg_smoother, "mode", "none") or "none")
                .strip()
                .lower()
            )
        use_temporal_correction = smoother_mode not in ("", "none")
        min_score = float(getattr(self.config, "kpseg_min_score", 0.25))
        blend_alpha = float(getattr(self.config, "kpseg_blend_alpha", 0.7))
        fallback_mode = (
            str(
                getattr(self.config, "kpseg_fallback_mode", "per_keypoint")
                or "per_keypoint"
            )
            .strip()
            .lower()
        )
        fallback_ratio = float(getattr(self.config, "kpseg_fallback_ratio", 0.5))
        fallback_to_track = bool(getattr(self.config, "kpseg_fallback_to_track", True))

        for gid, context in context_by_gid.items():
            pred = preds_by_id.get(int(gid))
            if pred is None:
                continue
            instance = context.instance
            instance_key = context.instance_key
            enabled = (
                True
                if mode == "always"
                else bool(self._kpseg_enabled_by_instance.get(instance_key, False))
            )

            raw_coords = [(float(x), float(y)) for x, y in pred.keypoints_xy]
            raw_scores = [float(s) for s in pred.keypoint_scores]
            coords, scores = self._align_predictions_to_schema(
                context=context,
                coords=raw_coords,
                scores=raw_scores,
            )
            reliability_ratio = self._kpseg_reliability_ratio(
                context=context,
                coords=coords,
                scores=scores,
                min_score=min_score,
            )

            if mode == "auto":
                target = float(getattr(self.config, "kpseg_reliable_ratio", 0.6))
                min_frames = int(getattr(self.config, "kpseg_min_reliable_frames", 5))
                disable_patience = int(
                    getattr(self.config, "kpseg_disable_patience", 5)
                )

                if not enabled:
                    if reliability_ratio >= target:
                        self._kpseg_good_streak[instance_key] = (
                            int(self._kpseg_good_streak.get(instance_key, 0)) + 1
                        )
                    else:
                        self._kpseg_good_streak[instance_key] = 0
                    if int(self._kpseg_good_streak[instance_key]) >= max(1, min_frames):
                        enabled = True
                        self._kpseg_enabled_by_instance[instance_key] = True
                        self._kpseg_bad_streak[instance_key] = 0
                else:
                    if reliability_ratio < target:
                        self._kpseg_bad_streak[instance_key] = (
                            int(self._kpseg_bad_streak.get(instance_key, 0)) + 1
                        )
                    else:
                        self._kpseg_bad_streak[instance_key] = 0
                    if int(self._kpseg_bad_streak[instance_key]) >= max(
                        1, disable_patience
                    ):
                        enabled = False
                        self._kpseg_enabled_by_instance[instance_key] = False
                        self._kpseg_good_streak[instance_key] = 0
                        self._kpseg_bad_streak[instance_key] = 0

            if not enabled:
                continue

            instance_fallback = (
                fallback_mode == "instance"
                and reliability_ratio is not None
                and float(reliability_ratio) < float(fallback_ratio)
            )

            if not use_temporal_correction:
                final_coords, final_scores, measured_ok = self._combine_pred_with_track(
                    context=context,
                    coords=coords,
                    scores=scores,
                    reliability_ratio=reliability_ratio,
                    min_score=min_score,
                    blend_alpha=blend_alpha,
                    fallback_to_track=fallback_to_track,
                    fallback_mode=fallback_mode,
                    fallback_ratio=fallback_ratio,
                )
            else:
                final_coords = []
                final_scores = []
                measured_ok = []
                for idx, (coord, score) in enumerate(zip(coords, scores)):
                    label = (
                        self.keypoint_names[idx]
                        if idx < len(self.keypoint_names)
                        else str(idx)
                    )
                    key = self._keypoint_key(context.instance_key, str(label))
                    prev = instance.keypoints.get(key)
                    prev_xy = (
                        (float(prev.x), float(prev.y)) if prev is not None else None
                    )
                    ok = self._is_kpseg_measurement_reliable(
                        context=context,
                        coord=coord,
                        score=float(score),
                        prev=prev,
                        min_score=min_score,
                        instance_fallback=instance_fallback,
                    )
                    projected = self._project_coord_to_instance_mask(
                        coord,
                        context,
                        fallback_xy=(prev_xy if fallback_to_track else None),
                    )

                    input_coord = projected
                    if ok and prev is not None and blend_alpha < 1.0:
                        x = blend_alpha * float(projected[0]) + (
                            1.0 - blend_alpha
                        ) * float(prev.x)
                        y = blend_alpha * float(projected[1]) + (
                            1.0 - blend_alpha
                        ) * float(prev.y)
                        input_coord = (float(x), float(y))
                    elif (not ok) and fallback_to_track and prev is not None:
                        input_coord = prev_xy or input_coord

                    try:
                        smooth_coord = self._kpseg_smoother.smooth(
                            key,
                            input_coord,
                            score=float(score),
                            mask_ok=bool(ok),
                            frame_index=int(frame_number),
                        )
                    except TypeError:
                        smooth_coord = self._kpseg_smoother.smooth(
                            key,
                            input_coord,
                            score=float(score),
                            mask_ok=bool(ok),
                        )
                    smooth_coord = self._project_coord_to_instance_mask(
                        smooth_coord,
                        context,
                        fallback_xy=(prev_xy if fallback_to_track else None),
                    )
                    final_coords.append(smooth_coord)
                    if ok:
                        final_scores.append(float(score))
                    elif prev is not None:
                        final_scores.append(float(prev.confidence))
                    else:
                        final_scores.append(
                            float(max(0.0, min(float(score), min_score)))
                        )
                    measured_ok.append(bool(ok))

            self.predictor.seed_instance_state(
                int(gid),
                keypoints_xy=final_coords,
                keypoint_scores=final_scores,
            )

            for idx, (kpt_label, (x, y), score) in enumerate(
                zip(self.keypoint_names, final_coords, final_scores)
            ):
                fx, fy = float(x), float(y)
                if not (math.isfinite(fx) and math.isfinite(fy)):
                    continue
                fscore = float(score) if math.isfinite(float(score)) else 0.0
                key = self._keypoint_key(context.instance_key, str(kpt_label))
                prev = instance.keypoints.get(key)
                if prev is not None:
                    vx = fx - float(prev.x)
                    vy = fy - float(prev.y)
                    misses = int(prev.misses)
                else:
                    vx, vy = 0.0, 0.0
                    misses = 0
                if measured_ok is not None:
                    if idx < len(measured_ok) and not bool(measured_ok[idx]):
                        misses += 1
                    else:
                        misses = 0
                state = KeypointState(
                    key=key,
                    instance_label=str(context.instance_key),
                    label=str(kpt_label),
                    x=fx,
                    y=fy,
                    visible=True
                    if context.mask is None
                    else bool(self._point_in_mask((fx, fy), context.mask)),
                    confidence=fscore,
                    velocity_x=float(vx),
                    velocity_y=float(vy),
                    misses=misses,
                )
                registry.register_keypoint(state)
                if measured_ok is None or (
                    idx < len(measured_ok) and bool(measured_ok[idx])
                ):
                    corrections[key] = (fx, fy)
            instance.last_updated_frame = int(frame_number)

        if (
            corrections
            and bool(getattr(self.config, "kpseg_update_tracker_state", True))
            and mode in ("always", "auto")
        ):
            if self._keypoint_tracker_started and self._keypoint_tracker is not None:
                self._keypoint_tracker.apply_external_corrections(corrections)

    def _kpseg_reliability_ratio(
        self,
        *,
        context: _KPSEGInstanceContext,
        coords: List[Tuple[float, float]],
        scores: List[float],
        min_score: float,
    ) -> float:
        if not coords or not self.keypoint_names:
            return 0.0

        reliable = 0
        total = min(len(coords), len(self.keypoint_names))
        if total <= 0:
            return 0.0
        for idx in range(total):
            label = self.keypoint_names[idx]
            key = self._keypoint_key(context.instance_key, str(label))
            prev = context.instance.keypoints.get(key)
            score = float(scores[idx]) if idx < len(scores) else 0.0
            ok = self._is_kpseg_measurement_reliable(
                context=context,
                coord=coords[idx],
                score=score,
                prev=prev,
                min_score=min_score,
                instance_fallback=False,
            )
            if ok:
                reliable += 1
        return float(reliable) / float(total)

    def _write_annotation(self, frame_number: int, registry: InstanceRegistry) -> None:
        from annolid.annotation.keypoints import save_labels
        from annolid.gui.shape import Shape

        json_path = (
            self.video_result_folder
            / f"{self.video_result_folder.name}_{frame_number:09d}.json"
        )
        shapes: List[Any] = []
        for instance in registry:
            group_id = int(self._resolve_instance_numeric_id(str(instance.label)))
            display = self._instance_display_labels.get(
                instance.label, str(instance.label)
            )

            if instance.polygon:
                mask_shape = Shape(
                    label=display,
                    shape_type="polygon",
                    flags={"instance_id": group_id},
                    group_id=group_id,
                    description="Cutie",
                    visible=True,
                )
                mask_shape.points = [[float(x), float(y)] for x, y in instance.polygon]
                shapes.append(mask_shape)

            for keypoint in instance.keypoints.values():
                point_flags: Dict[str, object] = {
                    "score": float(keypoint.confidence),
                    "instance_id": group_id,
                }
                set_visibility_flags(
                    point_flags,
                    int(
                        KeypointVisibility.VISIBLE
                        if keypoint.visible
                        else KeypointVisibility.OCCLUDED
                    ),
                )
                point_shape = Shape(
                    label=str(keypoint.label),
                    shape_type="point",
                    flags=point_flags,
                    group_id=group_id,
                    description="dinokpseg",
                    visible=bool(keypoint.visible),
                )
                point_shape.points = [[float(keypoint.x), float(keypoint.y)]]
                shapes.append(point_shape)

        save_labels(
            filename=str(json_path),
            imagePath="",
            label_list=shapes,
            height=int(self.video_height),
            width=int(self.video_width),
            save_image_to_json=False,
            persist_json=self.config.persist_labelme_json,
        )

    def _combine_pred_with_track(
        self,
        *,
        context: _KPSEGInstanceContext,
        coords: List[Tuple[float, float]],
        scores: List[float],
        reliability_ratio: Optional[float] = None,
        min_score: float,
        blend_alpha: float,
        fallback_to_track: bool,
        fallback_mode: str,
        fallback_ratio: float,
    ) -> Tuple[List[Tuple[float, float]], List[float], List[bool]]:
        instance_fallback = (
            fallback_mode == "instance"
            and reliability_ratio is not None
            and float(reliability_ratio) < float(fallback_ratio)
        )

        final_coords: List[Tuple[float, float]] = []
        final_scores: List[float] = []
        measured_ok: List[bool] = []

        for idx, (coord, score) in enumerate(zip(coords, scores)):
            label = (
                self.keypoint_names[idx] if idx < len(self.keypoint_names) else str(idx)
            )
            key = self._keypoint_key(context.instance_key, str(label))
            prev = context.instance.keypoints.get(key)
            prev_xy = (float(prev.x), float(prev.y)) if prev is not None else None
            reliable = self._is_kpseg_measurement_reliable(
                context=context,
                coord=coord,
                score=float(score),
                prev=prev,
                min_score=min_score,
                instance_fallback=instance_fallback,
            )
            projected = self._project_coord_to_instance_mask(
                coord,
                context,
                fallback_xy=(prev_xy if fallback_to_track else None),
            )

            if not reliable and fallback_to_track and prev is not None:
                coord = prev_xy or projected
                score = float(prev.confidence)
            elif reliable and prev is not None and blend_alpha < 1.0:
                x = blend_alpha * float(projected[0]) + (1.0 - blend_alpha) * float(
                    prev.x
                )
                y = blend_alpha * float(projected[1]) + (1.0 - blend_alpha) * float(
                    prev.y
                )
                coord = (float(x), float(y))
            elif not reliable:
                coord = self._project_coord_to_instance_mask(
                    projected,
                    context,
                    fallback_xy=(prev_xy if fallback_to_track else None),
                )
                score = float(max(0.0, min(float(score), min_score)))
            else:
                coord = projected

            final_coords.append((float(coord[0]), float(coord[1])))
            final_scores.append(float(score))
            measured_ok.append(bool(reliable))

        return final_coords, final_scores, measured_ok

    @staticmethod
    def _point_in_mask(
        coord: Tuple[float, float],
        mask: np.ndarray,
    ) -> bool:
        if mask is None:
            return True
        if mask.ndim != 2 or mask.size == 0:
            return False
        cx, cy = float(coord[0]), float(coord[1])
        if not (math.isfinite(cx) and math.isfinite(cy)):
            return False
        x, y = int(round(cx)), int(round(cy))
        if x < 0 or y < 0:
            return False
        if y >= int(mask.shape[0]) or x >= int(mask.shape[1]):
            return False
        return bool(mask[y, x])

    @staticmethod
    def _resolve_max_jump_px(mask: Optional[np.ndarray]) -> float:
        if mask is None:
            return 0.0
        if not np.any(mask):
            return 0.0
        ys, xs = np.nonzero(mask)
        if xs.size == 0 or ys.size == 0:
            return 0.0
        w = int(xs.max() - xs.min() + 1)
        h = int(ys.max() - ys.min() + 1)
        diag = math.sqrt(float(w * w + h * h))
        return max(6.0, 0.25 * diag)
