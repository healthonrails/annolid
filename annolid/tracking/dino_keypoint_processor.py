"""Video-level orchestration for Cutie + DINO keypoint tracking."""

from __future__ import annotations

from dataclasses import is_dataclass, replace
import inspect
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
from PIL import Image

from annolid.data.videos import CV2Video as _DefaultCV2Video
from annolid.tracking.annotation_adapter import (
    AnnotationAdapter as _DefaultAnnotationAdapter,
)
from annolid.tracking.configuration import CutieDinoTrackerConfig
from annolid.tracking.domain import InstanceRegistry
from annolid.tracking.frame_skip import (
    build_seeded_frame_index,
    remove_seeded_frame,
    should_skip_finished_frame_between_adjacent_seeded_frames,
)
from annolid.tracking.kpseg_smoothing import (
    KeypointSmoother as _DefaultKeypointSmoother,
)
from annolid.tracking.video_seed_utils import (
    apply_fallback_masks_to_registry,
    release_video_loader,
    resolve_video_fps as _shared_resolve_video_fps,
    safe_load_frame,
    snapshot_cutie_masks,
)
from annolid.utils.annotation_store import AnnotationStore
from annolid.utils.files import (
    find_manual_labeled_json_files as _default_find_manual_labeled_json_files,
    get_frame_number_from_json as _default_get_frame_number_from_json,
)
from annolid.utils.logger import logger

if TYPE_CHECKING:
    from annolid.tracking.cutie_mask_manager import MaskResult

__all__ = [
    "DinoKeypointVideoProcessor",
    "build_keypoint_smoother",
    "resolve_video_fps",
]

# Module-level seams preserved for direct monkeypatching on this module as well
# as on ``annolid.tracking.dino_keypoint_tracker``.
CV2Video: Any = _DefaultCV2Video
AnnotationAdapter: Any = _DefaultAnnotationAdapter
KeypointSmoother: Any = _DefaultKeypointSmoother
CutieMaskManager: Any = None
DinoKeypointTracker: Any = None
find_manual_labeled_json_files: Any = _default_find_manual_labeled_json_files
get_frame_number_from_json: Any = _default_get_frame_number_from_json

_LOCAL_DEFAULTS: Dict[str, Any] = {
    "CV2Video": _DefaultCV2Video,
    "AnnotationAdapter": _DefaultAnnotationAdapter,
    "KeypointSmoother": _DefaultKeypointSmoother,
    "CutieMaskManager": None,
    "DinoKeypointTracker": None,
    "find_manual_labeled_json_files": _default_find_manual_labeled_json_files,
    "get_frame_number_from_json": _default_get_frame_number_from_json,
}


_tracker_namespace: Optional[Mapping[str, Any]] = None


def _register_tracker_namespace(namespace: Optional[Mapping[str, Any]]) -> None:
    """Register the parent tracker module namespace for runtime symbol resolution."""
    global _tracker_namespace
    _tracker_namespace = namespace


def _resolve_runtime_symbol(name: str, default_loader: Callable[[], Any]) -> Any:
    """Resolve a runtime dependency while honoring monkeypatches on either module."""
    local_val = globals().get(name)
    default_local = _LOCAL_DEFAULTS.get(name)
    if local_val is not None and local_val is not default_local:
        return local_val
    if _tracker_namespace is not None and name in _tracker_namespace:
        return _tracker_namespace[name]
    if local_val is not None:
        return local_val
    return default_loader()


def _load_default_cutie_mask_manager() -> Any:
    from annolid.tracking.cutie_mask_manager import (
        CutieMaskManager as _CutieMaskManager,
    )

    return _CutieMaskManager


def _load_default_dino_keypoint_tracker() -> Any:
    from annolid.tracking.dino_keypoint_tracker import (
        DinoKeypointTracker as _DinoKeypointTracker,
    )

    return _DinoKeypointTracker


def resolve_video_fps(
    video_loader: object,
    config: CutieDinoTrackerConfig,
) -> float:
    """Resolve valid positive FPS from ``video_loader`` and ``config``."""
    return _shared_resolve_video_fps(
        video_loader,
        config,
        fps_attr="tracking_smoother_fps",
        default=30.0,
    )


def build_keypoint_smoother(
    config: CutieDinoTrackerConfig,
    *,
    fps: float,
    smoother_cls: Optional[Any] = None,
) -> Optional[Any]:
    """Instantiate a configured temporal keypoint smoother when enabled."""
    if not bool(getattr(config, "tracking_smoother_enable", False)):
        return None
    cls = smoother_cls or _resolve_runtime_symbol(
        "KeypointSmoother", lambda: _DefaultKeypointSmoother
    )
    return cls(
        mode=str(getattr(config, "tracking_smoother_mode", "one_euro") or "one_euro"),
        fps=float(fps),
        ema_alpha=float(getattr(config, "tracking_smoother_ema_alpha", 0.7)),
        min_score=float(getattr(config, "tracking_smoother_min_conf", 0.25)),
        one_euro_min_cutoff=float(
            getattr(config, "tracking_smoother_one_euro_min_cutoff", 1.0)
        ),
        one_euro_beta=float(getattr(config, "tracking_smoother_one_euro_beta", 0.0)),
        kalman_process_noise=float(
            getattr(
                config,
                "tracking_smoother_kalman_process_noise",
                getattr(config, "tracking_smoother_process_noise", 1e-2),
            )
        ),
        kalman_measurement_noise=float(
            getattr(
                config,
                "tracking_smoother_kalman_measurement_noise",
                getattr(config, "tracking_smoother_measurement_noise", 1e-1),
            )
        ),
        kalman_gate_sigma=float(getattr(config, "tracking_smoother_gate_sigma", 4.5)),
        max_jump_px=float(getattr(config, "tracking_smoother_max_jump_px", 0.0)),
    )


class DinoKeypointVideoProcessor:
    """Video orchestrator coordinating instances, masks, and serialization."""

    allow_force_thread_terminate = False

    def __init__(
        self,
        video_path: str,
        *,
        result_folder: Optional[Path],
        model_name: str,
        short_side: int = 768,
        device: Optional[str] = None,
        runtime_config: Optional[CutieDinoTrackerConfig] = None,
    ) -> None:
        self.video_path = str(video_path)
        video_cls = _resolve_runtime_symbol("CV2Video", lambda: _DefaultCV2Video)
        self._video_cls = video_cls
        self.video_loader = video_cls(self.video_path)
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

            if runtime_config is None:
                self.config = CutieDinoTrackerConfig()
            elif is_dataclass(runtime_config):
                self.config = replace(runtime_config)
            else:
                self.config = runtime_config
            adapter_cls = _resolve_runtime_symbol(
                "AnnotationAdapter", lambda: _DefaultAnnotationAdapter
            )
            self.adapter = adapter_cls(
                image_height=self.video_height,
                image_width=self.video_width,
                persist_json=self.config.persist_labelme_json,
                ambiguous_point_policy=str(
                    getattr(self.config, "ambiguous_point_policy", "withhold")
                    or "withhold"
                ),
            )
            mask_manager_cls = _resolve_runtime_symbol(
                "CutieMaskManager", _load_default_cutie_mask_manager
            )
            self.mask_manager = mask_manager_cls(
                Path(self.video_path),
                adapter=self.adapter,
                config=self.config,
            )
            if hasattr(self.mask_manager, "results_folder"):
                self.mask_manager.results_folder = self.video_result_folder
            tracker_cls = _resolve_runtime_symbol(
                "DinoKeypointTracker", _load_default_dino_keypoint_tracker
            )
            self.tracker = tracker_cls(
                model_name=model_name,
                short_side=short_side,
                device=device,
                runtime_config=self.config,
            )
            fps = resolve_video_fps(self.video_loader, self.config)
            self._smoother: Optional[Any] = build_keypoint_smoother(
                self.config,
                fps=fps,
            )
            self.pred_worker = None
            self._stop_requested = False
        except Exception:
            release_video_loader(self.video_loader)
            self._video_released = True
            raise

    def set_pred_worker(self, pred_worker) -> None:
        self.pred_worker = pred_worker

    def request_stop(self) -> None:
        """Request cooperative cancellation without killing the Qt worker thread."""
        self._stop_requested = True
        request_tracker_stop = getattr(self.tracker, "request_stop", None)
        if callable(request_tracker_stop):
            request_tracker_stop()

    def allows_force_terminate(self) -> bool:
        """DINO/Transformers/MPS work is not safe to kill with QThread.terminate()."""
        return False

    def _reset_tracker_state(self, *, preserve_manual_anchors: bool = False) -> None:
        reset_state = getattr(self.tracker, "reset_state", None)
        if not callable(reset_state):
            return
        if preserve_manual_anchors:
            try:
                accepts_manual_anchors = (
                    "preserve_manual_anchors"
                    in inspect.signature(reset_state).parameters
                )
            except (TypeError, ValueError):
                accepts_manual_anchors = False
            if accepts_manual_anchors:
                reset_state(preserve_manual_anchors=True)
                return
        reset_state()

    def _seed_smoother_from_registry(
        self,
        registry: InstanceRegistry,
        *,
        frame_number: Optional[int] = None,
    ) -> None:
        if self._smoother is None:
            return
        self._smoother.reset()
        for instance in registry:
            for kp in instance.keypoints.values():
                if kp.visible:
                    if frame_number is not None:
                        try:
                            self._smoother.smooth(
                                kp.key,
                                (float(kp.x), float(kp.y)),
                                score=1.0,
                                mask_ok=True,
                                frame_index=int(frame_number),
                            )
                            continue
                        except TypeError:
                            pass
                    self._smoother.smooth(
                        kp.key,
                        (float(kp.x), float(kp.y)),
                        score=1.0,
                        mask_ok=True,
                    )

    def _apply_smoother_to_results(
        self,
        tracker_results: List[Dict[str, object]],
        mask_lookup: Dict[str, np.ndarray],
        registry: InstanceRegistry,
        *,
        frame_number: Optional[int] = None,
    ) -> None:
        if self._smoother is None or not tracker_results:
            return
        for item in tracker_results:
            key = str(item.get("id", ""))
            if not key:
                continue
            kp_state = registry.get_keypoint(key)
            raw_x = float(item.get("x", kp_state.x if kp_state else 0.0))  # type: ignore[arg-type]
            raw_y = float(item.get("y", kp_state.y if kp_state else 0.0))  # type: ignore[arg-type]
            finite_xy = math.isfinite(raw_x) and math.isfinite(raw_y)
            visible = bool(item.get("visible", True)) and finite_xy
            raw_conf = float(item.get("confidence", item.get("quality", 1.0)))  # type: ignore[arg-type]
            confidence = raw_conf if math.isfinite(raw_conf) else 0.0
            mask_ok = visible
            if mask_ok and kp_state is not None:
                inst_mask = mask_lookup.get(kp_state.instance_label)
                if (
                    inst_mask is not None
                    and inst_mask.ndim == 2
                    and bool(self.config.mask_enforce_position)
                ):
                    px = int(round(raw_x))
                    py = int(round(raw_y))
                    mask_ok = (
                        0 <= py < int(inst_mask.shape[0])
                        and 0 <= px < int(inst_mask.shape[1])
                        and bool(inst_mask[py, px])
                    )
            if frame_number is not None:
                try:
                    sx, sy = self._smoother.smooth(
                        key,
                        (raw_x, raw_y),
                        score=(confidence if visible else 0.0),
                        mask_ok=mask_ok,
                        frame_index=int(frame_number),
                    )
                except TypeError:
                    sx, sy = self._smoother.smooth(
                        key,
                        (raw_x, raw_y),
                        score=(confidence if visible else 0.0),
                        mask_ok=mask_ok,
                    )
            else:
                sx, sy = self._smoother.smooth(
                    key,
                    (raw_x, raw_y),
                    score=(confidence if visible else 0.0),
                    mask_ok=mask_ok,
                )
            if math.isfinite(float(sx)) and math.isfinite(float(sy)):
                item["x"] = float(sx)
                item["y"] = float(sy)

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
            self.video_loader = self._video_cls(self.video_path)
            self._video_released = False
        try:
            with AnnotationStore.write_session(self.video_result_folder):
                return self._process_video_impl(
                    start_frame=start_frame,
                    end_frame=end_frame,
                    step=step,
                )
        except Exception as exc:  # pragma: no cover - top-level guard
            logger.exception("DINO tracking failed")
            if self.config.error_hook:
                self.config.error_hook(exc)
            raise
        finally:
            release_video_loader(self.video_loader)
            self._video_released = True
            release_caches = getattr(self.tracker, "release_transient_caches", None)
            if callable(release_caches):
                release_caches()
            try:
                from annolid.utils.devices import clear_device_cache

                clear_device_cache()
            except Exception:
                logger.debug(
                    "Unable to clear accelerator cache after DINO tracking",
                    exc_info=True,
                )

    def _process_video_impl(
        self,
        *,
        start_frame: Optional[int],
        end_frame: Optional[int],
        step: int,
    ) -> str:
        from annolid.tracking.video_seed_utils import (
            collect_manual_annotation_frames,
            normalize_tracking_frame_range,
        )

        (
            initial_frame,
            registry,
            is_tracked_resume,
            anchor_seed,
        ) = self._resolve_initial_state_with_resume(start_frame=start_frame)
        start_frame, end_frame, step = normalize_tracking_frame_range(
            initial_frame=initial_frame,
            start_frame=start_frame,
            end_frame=end_frame,
            step=step,
            total_frames=self.total_frames,
        )

        manual_frames = collect_manual_annotation_frames(
            self.video_result_folder,
            start_frame=start_frame,
            end_frame=end_frame,
        )
        manual_frames.pop(initial_frame, None)
        manual_frames = self._filter_valid_manual_frames(manual_frames)
        seeded_frames = build_seeded_frame_index(initial_frame, manual_frames.keys())
        finished_frame_cache: Dict[int, bool] = {}

        self.mask_manager.reset_state()
        self._reset_tracker_state(preserve_manual_anchors=False)

        # When resuming from an intermediate tracked frame (e.g., frame 59 before
        # predicting frame 60+), seed long-term manual anchor codebooks from the
        # originating manual frame first so appearance anchoring stays grounded.
        if is_tracked_resume and anchor_seed is not None:
            anchor_frame, anchor_registry = anchor_seed
            if self._should_stop():
                logger.info("DINO tracking stopped before anchor codebook seeding.")
                return "Cutie + DINO tracking stopped early."
            anchor_array = safe_load_frame(self.video_loader, anchor_frame)
            if anchor_array is not None and anchor_registry.keypoint_payload():
                anchor_masks = self._mask_lookup_from_registry(anchor_registry)
                self.tracker.start(
                    Image.fromarray(anchor_array),
                    anchor_registry,
                    anchor_masks,
                )
                self._reset_tracker_state(preserve_manual_anchors=True)

        initial_frame_array = safe_load_frame(self.video_loader, initial_frame)
        if initial_frame_array is None:
            raise RuntimeError("Unable to load the initial frame for tracking.")
        if self._should_stop():
            logger.info("DINO tracking stopped before tracker initialization.")
            return "Cutie + DINO tracking stopped early."

        initial_mask_lookup = self._mask_lookup_from_registry(registry)
        if self.mask_manager.enabled:
            self.mask_manager.prime(initial_frame, initial_frame_array, registry)
        if self._should_stop():
            logger.info("DINO tracking stopped before DINO feature extraction.")
            return "Cutie + DINO tracking stopped early."
        self.tracker.start(
            Image.fromarray(initial_frame_array),
            registry,
            initial_mask_lookup,
        )
        self._seed_smoother_from_registry(registry, frame_number=initial_frame)
        if self._should_stop():
            logger.info("DINO tracking stopped after tracker initialization.")
            return "Cutie + DINO tracking stopped early."
        if not is_tracked_resume:
            self.adapter.write_annotation(
                frame_number=initial_frame,
                registry=registry,
                output_dir=self.video_result_folder,
            )

        frame_numbers = list(range(start_frame, end_frame + 1, step))
        frames_to_process = [frame for frame in frame_numbers if frame != initial_frame]
        total_steps = max(1, len(frames_to_process))
        processed = 0
        stopped_early = False

        for frame_number in frame_numbers:
            if frame_number == initial_frame:
                continue
            if self._should_stop():
                stopped_early = True
                break

            manual_path = manual_frames.get(frame_number)
            if manual_path is not None:
                resume_result = self._resume_from_manual_annotation(
                    frame_number,
                    manual_path,
                    prior_registry=registry,
                )
                manual_frames.pop(frame_number, None)
                if self._should_stop():
                    stopped_early = True
                    break
                if resume_result is not None:
                    registry, manual_mask_lookup = resume_result
                    self._seed_smoother_from_registry(
                        registry, frame_number=frame_number
                    )
                    processed += 1
                    self._report_progress(processed, total_steps)
                    if self.config.analytics_hook:
                        self.config.analytics_hook(
                            {
                                "frame": frame_number,
                                "keypoints": len(registry.keypoint_payload()),
                                "masks": len(manual_mask_lookup),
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

            frame = safe_load_frame(self.video_loader, frame_number)
            if frame is None:
                logger.warning("Skipping missing frame %s", frame_number)
                continue

            mask_results = self.mask_manager.update_masks(frame_number, frame, registry)
            if self._should_stop():
                stopped_early = True
                break
            if mask_results:
                self._apply_mask_results(registry, mask_results)
            mask_lookup = self._mask_lookup_from_registry(registry)

            tracker_results = self.tracker.update(
                Image.fromarray(frame),
                mask_lookup,
            )
            if self._should_stop():
                stopped_early = True
                break
            if tracker_results:
                self._apply_smoother_to_results(
                    tracker_results,
                    mask_lookup,
                    registry,
                    frame_number=frame_number,
                )
                registry.apply_tracker_results(
                    tracker_results, frame_number=frame_number
                )
            self.adapter.write_annotation(
                frame_number=frame_number,
                registry=registry,
                output_dir=self.video_result_folder,
            )

            processed += 1
            self._report_progress(processed, total_steps)
            if self.config.analytics_hook:
                self.config.analytics_hook(
                    {
                        "frame": frame_number,
                        "keypoints": len(tracker_results),
                        "masks": len(mask_lookup),
                    }
                )

        message = "Cutie + DINO tracking completed."
        if stopped_early:
            message = "Cutie + DINO tracking stopped early."
        logger.info(message)
        return message

    def _resolve_initial_state(
        self,
        *,
        start_frame: Optional[int],
    ) -> Tuple[int, InstanceRegistry]:
        seed_frame, registry, _, _ = self._resolve_initial_state_with_resume(
            start_frame=start_frame
        )
        return seed_frame, registry

    def _resolve_initial_state_with_resume(
        self,
        *,
        start_frame: Optional[int],
    ) -> Tuple[
        int,
        InstanceRegistry,
        bool,
        Optional[Tuple[int, InstanceRegistry]],
    ]:
        from annolid.tracking.video_seed_utils import find_latest_tracked_frame_before

        initial_frame, registry = self.adapter.load_initial_state(
            self.video_result_folder
        )
        if start_frame is None:
            return int(initial_frame), registry, False, None

        try:
            requested = int(start_frame)
        except (TypeError, ValueError) as exc:
            logger.debug(
                "Invalid start_frame %r; falling back to initial frame %s (%s)",
                start_frame,
                initial_frame,
                exc,
            )
            return int(initial_frame), registry, False, None
        requested = max(0, min(int(requested), int(self.total_frames) - 1))

        requested_path = (
            self.video_result_folder
            / f"{self.video_result_folder.name}_{requested:09d}.json"
        )
        find_manual_fn = _resolve_runtime_symbol(
            "find_manual_labeled_json_files",
            lambda: _default_find_manual_labeled_json_files,
        )
        get_frame_fn = _resolve_runtime_symbol(
            "get_frame_number_from_json",
            lambda: _default_get_frame_number_from_json,
        )
        available_frames: List[int] = []
        for filename in find_manual_fn(str(self.video_result_folder)):
            try:
                available_frames.append(int(get_frame_fn(filename)))
            except (TypeError, ValueError) as exc:
                logger.debug(
                    "Skipping manual label file with non-numeric frame index %s (%s)",
                    filename,
                    exc,
                )
                continue
        manual_frame_set = set(available_frames)

        base_frame = int(initial_frame)
        base_registry = registry
        if available_frames:
            lower_or_equal = [frame for frame in available_frames if frame <= requested]
            candidate = max(lower_or_equal) if lower_or_equal else min(available_frames)
            if int(candidate) != int(initial_frame):
                candidate_path = (
                    self.video_result_folder
                    / f"{self.video_result_folder.name}_{int(candidate):09d}.json"
                )
                try:
                    candidate_registry = self.adapter.read_annotation(candidate_path)
                    base_frame = int(candidate)
                    base_registry = candidate_registry
                except Exception as exc:
                    logger.debug(
                        "Failed to read manual candidate seed %s (%s); keeping initial frame %s.",
                        candidate_path,
                        exc,
                        base_frame,
                    )

        try:
            requested_registry = self.adapter.read_annotation(
                requested_path,
                prior_registry=(
                    base_registry if int(requested) != int(base_frame) else None
                ),
            )
            if (
                requested_registry.keypoint_payload()
                or requested_registry.instances_with_masks()
            ):
                is_manual_requested = int(requested) in manual_frame_set or int(
                    requested
                ) == int(initial_frame)
                if not is_manual_requested and int(requested) > int(base_frame):
                    logger.info(
                        "Resuming keypoint tracking from persisted requested frame %s (manual anchor %s).",
                        requested,
                        base_frame,
                    )
                    return (
                        int(requested),
                        requested_registry,
                        True,
                        (base_frame, base_registry),
                    )
                logger.info(
                    "Using requested seed frame %s for keypoint tracking.", requested
                )
                return int(requested), requested_registry, False, None
        except Exception as exc:
            logger.debug(
                "Requested seed frame %s unavailable at %s (%s); searching nearby frames.",
                requested,
                requested_path,
                exc,
            )

        # If resuming further down the video (requested > base_frame + 1), prefer the
        # latest persisted tracked frame right before `requested` so Cutie memory and
        # optical flow do not teleport across dozens of already-tracked frames.
        tracked_candidate = find_latest_tracked_frame_before(
            self.video_result_folder,
            target_frame=requested,
            min_frame=base_frame,
        )
        if tracked_candidate is not None:
            tracked_frame, tracked_path = tracked_candidate
            try:
                tracked_registry = self.adapter.read_annotation(
                    tracked_path,
                    prior_registry=base_registry,
                )
                if (
                    tracked_registry.keypoint_payload()
                    or tracked_registry.instances_with_masks()
                ):
                    logger.info(
                        "Resuming keypoint tracking from persisted frame %s before requested frame %s (manual anchor %s).",
                        tracked_frame,
                        requested,
                        base_frame,
                    )
                    return (
                        int(tracked_frame),
                        tracked_registry,
                        True,
                        (base_frame, base_registry),
                    )
            except Exception:
                logger.debug(
                    "Failed to read persisted frame %s; falling back to manual seed %s.",
                    tracked_path,
                    base_frame,
                    exc_info=True,
                )

        logger.info(
            "Requested seed frame %s unavailable; using nearest manual frame %s.",
            requested,
            int(base_frame),
        )
        return int(base_frame), base_registry, False, None

    def _manual_annotation_frames(
        self,
        *,
        start_frame: int,
        end_frame: int,
    ) -> Dict[int, Path]:
        from annolid.tracking.video_seed_utils import collect_manual_annotation_frames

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
                self.adapter.read_annotation(manual_path)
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

    def _resume_from_manual_annotation(
        self,
        frame_number: int,
        manual_path: Path,
        *,
        prior_registry: Optional[InstanceRegistry] = None,
    ) -> Optional[Tuple[InstanceRegistry, Dict[str, np.ndarray]]]:
        previous_masks = snapshot_cutie_masks(self.mask_manager)

        try:
            registry = self.adapter.read_annotation(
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

        apply_fallback_masks_to_registry(registry, previous_masks)

        frame_array = safe_load_frame(self.video_loader, frame_number)
        if frame_array is None:
            logger.warning(
                "Manual resume skipped for frame %s: frame unavailable",
                frame_number,
            )
            return None
        if self._should_stop():
            return None

        for instance in registry:
            instance.last_updated_frame = frame_number

        self.mask_manager.reset_state()
        self._reset_tracker_state(preserve_manual_anchors=True)

        mask_lookup = self._mask_lookup_from_registry(registry)
        if self.mask_manager.enabled:
            self.mask_manager.prime(frame_number, frame_array, registry)
        if self._should_stop():
            return None

        self.tracker.start(
            Image.fromarray(frame_array),
            registry,
            mask_lookup,
        )

        return registry, mask_lookup

    def _apply_mask_results(
        self,
        registry: InstanceRegistry,
        mask_results: Dict[str, MaskResult],
    ) -> None:
        from annolid.tracking.video_seed_utils import apply_mask_results_to_registry

        apply_mask_results_to_registry(registry, mask_results)

    def _mask_lookup_from_registry(
        self, registry: InstanceRegistry
    ) -> Dict[str, np.ndarray]:
        from annolid.tracking.video_seed_utils import mask_lookup_from_registry

        return mask_lookup_from_registry(registry, self.adapter)

    def _report_progress(self, processed: int, total: int) -> None:
        from annolid.tracking.video_seed_utils import report_processor_progress

        report_processor_progress(
            processed=processed,
            total=total,
            pred_worker=self.pred_worker,
            progress_hook=self.config.progress_hook,
        )

    def _should_stop(self) -> bool:
        from annolid.tracking.video_seed_utils import is_processor_stop_requested

        return is_processor_stop_requested(
            stop_requested=self._stop_requested,
            pred_worker=self.pred_worker,
        )
