"""Controller for video processor factories, tracker configs, and seed validation."""

from __future__ import annotations

import copy
import functools
import json
from pathlib import Path
from typing import Any

from qtpy import QtWidgets

from annolid.features.dino_models import resolve_dino_model_from_runtime
from annolid.gui.models_registry import PATCH_SIMILARITY_DEFAULT_MODEL
from annolid.infrastructure.filesystem import (
    find_manual_labeled_json_files,
    get_frame_number_from_json,
)
from annolid.utils.logger import logger

__all__ = ["PredictionProcessorController"]


class PredictionProcessorController:
    """Build video prediction/tracking processors and validate manual keypoint seeds."""

    def __init__(self, window: Any) -> None:
        self._window = window

    def _tr(self, text: str) -> str:
        tr_fn = getattr(self._window, "tr", None)
        return str(tr_fn(text)) if callable(tr_fn) else text

    def _parent_widget(self) -> QtWidgets.QWidget | None:
        return self._window if isinstance(self._window, QtWidgets.QWidget) else None

    def requires_legacy_seed_shapes(
        self,
        model_config: Any,
        model_name: Any,
        model_weight: Any,
        text_prompt: Any,
    ) -> bool:
        win = self._window
        return not (
            win._is_yolo_model(model_name, model_weight)
            or win._is_dino_kpseg_tracker_model(model_name, model_weight)
            or win._is_dino_kpseg_model(model_name, model_weight)
            or (
                not win._is_cutie_tracking_model(model_name)
                and win.sam3_manager.is_sam3_model(model_name, model_weight)
                and text_prompt
            )
            or (model_config is not None and not model_config.requires_seed_shapes)
        )

    def build_fresh_tracker_config(self) -> Any:
        win = self._window
        fresh_tracker_config = copy.deepcopy(win.tracker_runtime_config)
        if not getattr(fresh_tracker_config, "cutie_weights_path", None):
            effective_cutie_weight = win._resolve_effective_cutie_weights_path(None)
            if effective_cutie_weight:
                fresh_tracker_config.cutie_weights_path = effective_cutie_weight
        apply_pose = getattr(
            win,
            "_apply_pose_schema_to_tracker_config",
            self.apply_pose_schema_to_tracker_config,
        )
        apply_pose(fresh_tracker_config)
        return fresh_tracker_config

    def resolve_pose_schema_args(self) -> tuple[list[str] | None, object | None]:
        win = self._window
        pose_keypoint_names = None
        pose_schema_path = None
        if getattr(win, "_pose_schema", None) is not None and getattr(
            win._pose_schema, "keypoints", None
        ):
            pose_keypoint_names = list(win._pose_schema.keypoints)
        if getattr(win, "_pose_schema_path", None):
            pose_schema_path = win._pose_schema_path
        return pose_keypoint_names, pose_schema_path

    def build_dino_kpseg_tracker_processor(self, model_weight: Any) -> bool:
        from annolid.tracking.dino_kpseg_tracker import DinoKPSEGVideoProcessor

        win = self._window
        resolved = win._resolve_dino_kpseg_weight(model_weight)
        if resolved is None:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("Cutie + DINO Keypoint Segmentation"),
                self._tr(
                    "No DinoKPSEG checkpoint found. Train a model first or select a valid checkpoint."
                ),
            )
            return False
        build_cfg = getattr(
            win, "_build_fresh_tracker_config", self.build_fresh_tracker_config
        )
        fresh_tracker_config = build_cfg()
        try:
            win.video_processor = DinoKPSEGVideoProcessor(
                video_path=win.video_file,
                result_folder=win.video_results_folder,
                kpseg_weights=resolved,
                tracker_model_name=str(
                    resolve_dino_model_from_runtime(
                        fresh_tracker_config,
                        fallback=PATCH_SIMILARITY_DEFAULT_MODEL,
                    )
                    or PATCH_SIMILARITY_DEFAULT_MODEL
                ),
                device=None,
                runtime_config=fresh_tracker_config,
            )
        except Exception as exc:
            logger.error(
                "Failed to initialize Cutie + DINO keypoint segmentation: %s",
                exc,
                exc_info=True,
            )
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("Cutie + DINO Keypoint Segmentation"),
                self._tr(
                    "Failed to initialize tracker:\n%(error)s\n\n"
                    "If using RADIO features, install optional dependency:\n"
                    "pip install open-clip-torch"
                )
                % {"error": str(exc)},
            )
            return False
        return True

    def build_dino_keypoint_processor(self) -> bool:
        from annolid.tracking.dino_keypoint_tracker import DinoKeypointVideoProcessor

        win = self._window
        build_cfg = getattr(
            win, "_build_fresh_tracker_config", self.build_fresh_tracker_config
        )
        fresh_tracker_config = build_cfg()
        patch_model = getattr(win, "patch_similarity_model", None)
        dino_model = str(
            resolve_dino_model_from_runtime(
                fresh_tracker_config,
                fallback=patch_model or PATCH_SIMILARITY_DEFAULT_MODEL,
            )
            or patch_model
            or PATCH_SIMILARITY_DEFAULT_MODEL
        )
        try:
            win.video_processor = DinoKeypointVideoProcessor(
                video_path=win.video_file,
                result_folder=win.video_results_folder,
                model_name=dino_model,
                short_side=768,
                device=None,
                runtime_config=fresh_tracker_config,
            )
        except Exception as exc:
            logger.error(
                "Failed to initialize DINO keypoint tracker '%s': %s",
                dino_model,
                exc,
                exc_info=True,
            )
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("DINO Keypoint Tracker"),
                self._tr(
                    "Failed to initialize model '%(model)s'.\n\n%(error)s\n\n"
                    "If you selected a RADIO model, install its optional dependency:\n"
                    "pip install open-clip-torch"
                )
                % {"model": dino_model, "error": str(exc)},
            )
            return False
        return True

    def build_yolo_video_processor(self, model_weight: Any) -> dict:
        from annolid.segmentation.yolos import InferenceProcessor
        from annolid.yolo import is_prompt_free_yoloe as _is_prompt_free_yoloe

        win = self._window
        weight_lower = (model_weight or "").lower()
        is_prompt_free_yoloe = _is_prompt_free_yoloe(model_weight)

        visual_prompts: dict = {}
        class_names = None
        prompt_class_names = None
        yoloe_text_prompt = True
        if not is_prompt_free_yoloe:
            visual_prompts = win.extract_visual_prompts_from_canvas()
            if visual_prompts:
                logger.info("Extracted visual prompts for YOLOE: %s", visual_prompts)

            if visual_prompts and "yoloe" in weight_lower:
                prompt_class_names = (
                    list(win.class_mapping.keys())
                    if hasattr(win, "class_mapping")
                    else None
                )
                yoloe_text_prompt = False
            else:
                from annolid.utils.prompts import parse_text_prompt

                text_prompt = win._current_text_prompt() or ""
                parsed_prompt = parse_text_prompt(text_prompt)
                class_names = list(parsed_prompt.queries)
                if parsed_prompt.labels != parsed_prompt.queries:
                    prompt_class_names = list(parsed_prompt.labels)
                if class_names:
                    logger.info(
                        "Extracted class names from text prompt: %s",
                        class_names,
                    )
        resolve_pose = getattr(
            win, "_resolve_pose_schema_args", self.resolve_pose_schema_args
        )
        pose_keypoint_names, pose_schema_path = resolve_pose()

        yolo_cache_key = (
            str(model_weight or ""),
            tuple(class_names or ()),
            tuple(prompt_class_names or ()),
            bool(yoloe_text_prompt),
            tuple(pose_keypoint_names or ()),
            str(pose_schema_path or ""),
        )
        cached_yolo = getattr(win, "_yolo_inference_processor", None)
        if (
            cached_yolo is not None
            and getattr(win, "_yolo_inference_processor_key", None) == yolo_cache_key
        ):
            win.video_processor = cached_yolo
        else:
            win.video_processor = InferenceProcessor(
                model_name=model_weight,
                model_type="yolo",
                class_names=class_names,
                keypoint_names=pose_keypoint_names,
                pose_schema_path=pose_schema_path,
                yoloe_text_prompt=bool(yoloe_text_prompt),
                prompt_class_names=prompt_class_names,
            )
            win._yolo_inference_processor = win.video_processor
            win._yolo_inference_processor_key = yolo_cache_key
        return visual_prompts

    def build_dino_kpseg_video_processor(self, model_weight: Any) -> bool:
        from annolid.segmentation.yolos import InferenceProcessor

        win = self._window
        resolve_pose = getattr(
            win, "_resolve_pose_schema_args", self.resolve_pose_schema_args
        )
        pose_keypoint_names, pose_schema_path = resolve_pose()

        resolved = win._resolve_dino_kpseg_weight(model_weight)
        if not resolved:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("DINO Keypoint Segmentation"),
                self._tr(
                    "No DinoKPSEG checkpoint found.\n\n"
                    "Train a DinoKPSEG model first (Train Models → DINO KPSEG), "
                    "or ensure the best checkpoint exists under your runs folder."
                ),
            )
            return False

        try:
            resolved_path = str(Path(resolved).expanduser().resolve())
            dino_infer_cfg = win._dino_kpseg_gui_inference_config()
            cached = getattr(win, "_dinokpseg_inference_processor", None)
            if (
                cached is not None
                and getattr(cached, "model_type", "").lower() == "dinokpseg"
                and str(getattr(cached, "model_name", "")) == resolved_path
            ):
                cached.keypoint_names = pose_keypoint_names or getattr(
                    cached, "keypoint_names", None
                )
                try:
                    cached.set_dino_kpseg_inference_config(dino_infer_cfg)
                except Exception as exc:
                    logger.debug(
                        "Failed updating cached DinoKPSEG inference config: %s",
                        exc,
                        exc_info=True,
                    )
                win.video_processor = cached
            else:
                win.video_processor = InferenceProcessor(
                    model_name=resolved_path,
                    model_type="dinokpseg",
                    keypoint_names=pose_keypoint_names,
                    pose_schema_path=pose_schema_path,
                    dino_kpseg_inference_config=dino_infer_cfg,
                )
                win._dinokpseg_inference_processor = win.video_processor
        except Exception as exc:
            logger.error(
                "Failed to load DINO keypoint segmentation model '%s': %s",
                model_weight,
                exc,
                exc_info=True,
            )
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("DINO Keypoint Segmentation"),
                self._tr(f"Failed to load model:\n{exc}"),
            )
            return False
        return True

    def build_tracking_service_video_processor(
        self, model_name: Any, model_weight: Any
    ) -> bool:
        from annolid.motion.optical_flow import optical_flow_settings_from
        from annolid.services.tracking import build_tracking_video_processor

        win = self._window
        flow_source = getattr(win, "optical_flow_manager", None) or win
        flow_settings = optical_flow_settings_from(
            flow_source,
            use_cpu_only=bool(getattr(win, "use_cpu_only", False)),
        )
        processor_kwargs = dict(
            save_image_to_disk=False,
            epsilon_for_polygon=win.epsilon_for_polygon,
            t_max_value=win.t_max_value,
            use_cpu_only=win.use_cpu_only,
            auto_recovery_missing_instances=win.auto_recovery_missing_instances,
            automatic_pause_enabled=win.automatic_pause_enabled,
            save_video_with_color_mask=win.save_video_with_color_mask,
            videomt_mask_threshold=float(getattr(win, "videomt_mask_threshold", 0.5)),
            videomt_logit_threshold=float(
                getattr(win, "videomt_logit_threshold", -2.0)
            ),
            videomt_seed_iou_threshold=float(
                getattr(win, "videomt_seed_iou_threshold", 0.01)
            ),
            videomt_window=int(getattr(win, "videomt_window", 8)),
            videomt_input_height=int(getattr(win, "videomt_input_height", 0)),
            videomt_input_width=int(getattr(win, "videomt_input_width", 0)),
            **flow_settings,
            results_folder=str(win.video_results_folder)
            if win.video_results_folder
            else None,
            persist_json=bool(
                getattr(
                    getattr(win, "tracker_runtime_config", None),
                    "persist_labelme_json",
                    False,
                )
            ),
        )
        if win._is_cutie_tracking_model(model_name):
            processor_kwargs.update(win._cutie_brightness_contrast_kwargs())
            effective_cutie_weight = win._resolve_effective_cutie_weights_path(
                model_weight
            )
            if effective_cutie_weight:
                processor_kwargs["model_weights_path"] = effective_cutie_weight
        if win._is_tapnext_model(model_name, model_weight):
            processor_kwargs["tapnext_model_path"] = model_weight
        if win._is_body_part_seg_model(model_name, model_weight):
            pose_schema = getattr(win, "_pose_schema", None)
            raw_edges = getattr(pose_schema, "skeleton", None) or ()
            if raw_edges:
                processor_kwargs["skeleton_edges"] = tuple(
                    (str(a), str(b)) for a, b in raw_edges
                )
            if "mouse_3d_atlas" in str(model_name or "").lower() or (
                "mouse_3d_atlas" in str(model_weight or "").lower()
            ):
                processor_kwargs["body_part_mode"] = "atlas_3d_syn"
                processor_kwargs["atlas_granularity"] = "semantic"
        dino_model_kwargs = win._dino_model_kwargs_for_tracking_processor(
            model_name,
            model_weight,
        )
        if dino_model_kwargs:
            processor_kwargs.update(dino_model_kwargs)
            logger.info(
                "Using DINO feature model '%s' for INSID3 video prediction.",
                dino_model_kwargs["patch_model_name"],
            )
        try:
            processor_cache_key = win._tracking_processor_cache_key(
                win.video_file,
                model_name,
                processor_kwargs,
            )
            can_reuse_cutie_processor = (
                win._is_cutie_tracking_model(model_name)
                and getattr(win, "_tracking_processor_cache_key_value", None)
                == processor_cache_key
                and getattr(win, "video_processor", None) is not None
                and hasattr(win.video_processor, "process_video_frames")
            )
            if can_reuse_cutie_processor:
                logger.info(
                    "Reusing CUTIE tracking processor for video '%s'.",
                    win.video_file,
                )
            else:
                win.video_processor = build_tracking_video_processor(
                    video_path=win.video_file,
                    model_name=model_name,
                    **processor_kwargs,
                )
                win._tracking_processor_cache_key_value = processor_cache_key
        except Exception as exc:
            logger.error(
                "Failed to initialize tracking model '%s': %s",
                model_name,
                exc,
                exc_info=True,
            )
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("Tracking Model Initialization Failed"),
                self._tr(f"Failed to load tracking model:\n{exc}"),
            )
            return False
        if win._is_cowtracker_model(model_name, model_weight):
            # In the predict-next workflow, advance CowTracker windows one
            # frame at a time to reduce temporal jumps.
            win.video_processor.stride = 1
        return True

    def prepare_legacy_video_processor(
        self, model_name: Any, model_weight: Any, text_prompt: Any
    ) -> tuple[bool, dict]:
        win = self._window
        visual_prompts: dict = {}
        if win._is_dino_kpseg_tracker_model(model_name, model_weight):
            fn = getattr(
                win,
                "_build_dino_kpseg_tracker_processor",
                self.build_dino_kpseg_tracker_processor,
            )
            return fn(model_weight), visual_prompts
        if win._is_dino_keypoint_model(model_name, model_weight):
            fn = getattr(
                win,
                "_build_dino_keypoint_processor",
                self.build_dino_keypoint_processor,
            )
            return fn(), visual_prompts
        if win._is_efficienttam_model(model_name, model_weight):
            from annolid.segmentation.SAM.sam_v2 import process_video_efficienttam

            model_key = Path(model_weight).stem if model_weight else "efficienttam_s"
            logger.info(
                "Using EfficientTAM model '%s' for video '%s'",
                model_key,
                win.video_file,
            )
            win.video_processor = functools.partial(
                process_video_efficienttam,
                video_path=win.video_file,
                model_key=model_key,
                epsilon_for_polygon=win.epsilon_for_polygon,
            )
            return True, visual_prompts
        if not win._is_cutie_tracking_model(
            model_name
        ) and win.sam2_manager.is_sam2_model(model_name, model_weight):
            processor = win.sam2_manager.build_video_processor(
                model_name=model_name,
                model_weight=model_weight,
                epsilon_for_polygon=win.epsilon_for_polygon,
            )
            if processor is None:
                return False, visual_prompts
            win.video_processor = processor
            return True, visual_prompts
        if not win._is_cutie_tracking_model(
            model_name
        ) and win.sam3_manager.is_sam3_model(model_name, model_weight):
            processor = win.sam3_manager.build_video_processor(
                model_name=model_name,
                model_weight=model_weight,
                text_prompt=text_prompt,
            )
            if processor is None:
                return False, visual_prompts
            win.video_processor = processor
            return True, visual_prompts
        if win._is_yolo_model(model_name, model_weight):
            fn = getattr(
                win,
                "_build_yolo_video_processor",
                self.build_yolo_video_processor,
            )
            return True, fn(model_weight)
        if win._is_dino_kpseg_model(model_name, model_weight):
            fn = getattr(
                win,
                "_build_dino_kpseg_video_processor",
                self.build_dino_kpseg_video_processor,
            )
            return fn(model_weight), visual_prompts
        fn = getattr(
            win,
            "_build_tracking_service_video_processor",
            self.build_tracking_service_video_processor,
        )
        return fn(model_name, model_weight), visual_prompts

    def apply_pose_schema_to_tracker_config(self, tracker_config: object) -> None:
        """Propagate loaded PoseSchema symmetry pairs into runtime tracker config."""
        pose_schema = getattr(self._window, "_pose_schema", None)
        if pose_schema is None or tracker_config is None:
            return
        raw_pairs = list(getattr(pose_schema, "symmetry_pairs", None) or [])
        keypoints = list(getattr(pose_schema, "keypoints", None) or [])
        if not raw_pairs and keypoints and hasattr(pose_schema, "infer_symmetry_pairs"):
            raw_pairs = list(pose_schema.infer_symmetry_pairs(keypoints))
        if not raw_pairs:
            return

        merged_pairs: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()

        def _add(left: str, right: str) -> None:
            l_clean = str(left or "").strip()
            r_clean = str(right or "").strip()
            if not l_clean or not r_clean or l_clean == r_clean:
                return
            key = (l_clean.lower(), r_clean.lower())
            rev = (r_clean.lower(), l_clean.lower())
            if key in seen or rev in seen:
                return
            seen.add(key)
            merged_pairs.append((l_clean, r_clean))

        for left, right in raw_pairs:
            _add(left, right)
        instances = list(getattr(pose_schema, "instances", None) or [])
        if instances and hasattr(pose_schema, "instance_prefix"):
            for inst in instances:
                prefix = pose_schema.instance_prefix(inst)
                if prefix:
                    for left, right in raw_pairs:
                        _add(f"{prefix}{left}", f"{prefix}{right}")
        for left, right in getattr(tracker_config, "symmetry_pairs", ()) or ():
            _add(left, right)

        tracker_config.symmetry_pairs = tuple(merged_pairs)
        normalize = getattr(tracker_config, "normalize", None)
        if callable(normalize):
            normalize()

    def find_first_ambiguous_keypoint_seed(
        self,
        results_dir: Path,
    ) -> tuple[int, list[dict[str, object]]] | None:
        """Return ``(frame_number, ambiguous_points)`` for the first unresolved manual seed."""
        if not results_dir.exists() or not results_dir.is_dir():
            return None
        manual_names = find_manual_labeled_json_files(str(results_dir))
        if not manual_names:
            return None

        processor = getattr(self._window, "video_processor", None)
        height = int(getattr(processor, "video_height", 0) or 0)
        width = int(getattr(processor, "video_width", 0) or 0)
        if height <= 0 or width <= 0:
            height = 1080
            width = 1920

        from annolid.tracking.annotation_adapter import AnnotationAdapter

        seed_items: list[tuple[int, Path]] = []
        for name in manual_names:
            try:
                frame_idx = int(get_frame_number_from_json(name))
            except Exception:
                continue
            seed_items.append((frame_idx, results_dir / name))
        seed_items.sort(key=lambda item: item[0])

        for frame_idx, json_path in seed_items:
            try:
                payload = json.loads(json_path.read_text(encoding="utf-8"))
                img_h = int(payload.get("imageHeight") or height)
                img_w = int(payload.get("imageWidth") or width)
            except Exception:
                img_h, img_w = height, width
            adapter = AnnotationAdapter(
                image_height=max(1, img_h),
                image_width=max(1, img_w),
                persist_json=False,
            )
            try:
                adapter.read_annotation(json_path)
            except Exception:
                continue
            if adapter.last_ambiguous_points:
                return frame_idx, list(adapter.last_ambiguous_points)
        return None

    def confirm_or_jump_on_ambiguous_keypoint_seeds(
        self,
        model_name: str,
        model_weight: str,
    ) -> bool:
        """Offer to jump to any manual seed frame with unresolved overlapping keypoints."""
        win = self._window
        try:
            if not getattr(win, "video_results_folder", None):
                return True
            if not (
                win._is_dino_kpseg_tracker_model(model_name, model_weight)
                or win._is_dino_keypoint_model(model_name, model_weight)
            ):
                return True
            find_fn = getattr(
                win,
                "_find_first_ambiguous_keypoint_seed",
                self.find_first_ambiguous_keypoint_seed,
            )
            found = find_fn(Path(win.video_results_folder))
            if found is None:
                return True
            ambig_frame, ambig_points = found
            point_labels = ", ".join(
                sorted(
                    {
                        str(item.get("label") or item.get("keypoint_label") or "point")
                        for item in ambig_points
                    }
                )
            )
            poly_instances = ", ".join(
                sorted(
                    {
                        str(inst)
                        for item in ambig_points
                        for inst in (item.get("containing_instances") or [])
                    }
                )
            )
            answer = QtWidgets.QMessageBox.question(
                self._parent_widget(),
                self._tr("Ambiguous Overlapping Keypoints"),
                self._tr(
                    "Manual seed frame {frame} contains keypoint(s) ({labels}) inside "
                    "overlapping polygons ({instances}) without a matching group_id or "
                    "instance_label.\n\n"
                    "Jump to frame {frame} now to assign their polygon owner before tracking?"
                ).format(
                    frame=int(ambig_frame),
                    labels=point_labels,
                    instances=poly_instances,
                ),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.Yes,
            )
            if answer == QtWidgets.QMessageBox.Yes:
                try:
                    win._show_frame_on_canvas(int(ambig_frame))
                except Exception as exc:
                    logger.debug(
                        "Failed jumping to ambiguous keypoint seed frame %s: %s",
                        ambig_frame,
                        exc,
                        exc_info=True,
                    )
                return False
            return True
        except Exception:
            logger.debug(
                "Pre-flight overlapping keypoint seed check skipped.", exc_info=True
            )
            return True
