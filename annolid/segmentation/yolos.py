from collections import defaultdict
import math
import os
from pathlib import Path
import tempfile
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

if TYPE_CHECKING:  # pragma: no cover
    pass  # type: ignore

from annolid.annotation.keypoints import save_labels
from annolid.annotation.polygons import simplify_polygons
from annolid.gui.shape import Shape
from annolid.utils.logger import logger
from annolid.annotation.pose_schema import PoseSchema
from annolid.yolo import (
    build_ultralytics_infer_kwargs,
    configure_ultralytics_cache,
    import_ultralytics_symbol,
    infer_keypoint_names_from_data_yaml_payload,
    infer_yolo_task,
    is_exported_yolo_model,
    is_yoloe_model,
    reset_ultralytics_tracker,
    resolve_keypoint_names_from_mapping,
    resolve_weight_path,
    validate_yolo_weight_source,
)
from annolid.utils.annotation_store import AnnotationStore
from annolid.segmentation.dino_kpseg.inference_bridge import (
    extract_results as extract_dino_kpseg_results,
    instance_masks_from_shapes,
    load_prompt_shapes as load_dino_kpseg_prompt_shapes,
    sanitize_inference_config as sanitize_dino_kpseg_inference_config,
)

_IMAGE_FILE_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)


class InferenceProcessor:
    def __init__(
        self,
        model_name: str,
        model_type: str,
        class_names: Optional[list] = None,
        *,
        keypoint_names: Optional[list] = None,
        pose_schema_path: Optional[str] = None,
        persist_json: bool = False,
        yoloe_text_prompt: bool = True,
        prompt_class_names: Optional[list] = None,
        dino_kpseg_inference_config: Optional[dict] = None,
        device: Optional[str] = None,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        max_det: Optional[int] = None,
        half: Optional[bool] = None,
        retina_masks: Optional[bool] = None,
        agnostic_nms: Optional[bool] = None,
        augment: Optional[bool] = None,
        classes: Optional[Sequence[int]] = None,
        kpt_conf: Optional[float] = None,
    ) -> None:
        """
        Initializes the InferenceProcessor with a specified model.

        Args:
            model_name (str): Path or identifier for the model file.
            model_type (str): Type of model ('yolo', 'sam', or 'dinokpseg').
            class_names (list, optional): List of class names for YOLO.
                                          Only provided if the model doesn't have
                                          built-in classes.
        """
        self.model_type = (model_type or "").strip().lower()
        validate_yolo_weight_source(model_name)
        configure_ultralytics_cache()
        self.model_path = resolve_weight_path(model_name)
        validate_yolo_weight_source(self.model_path)
        self.model_name = str(self.model_path)
        self._is_coreml = self._detect_coreml_export(self.model_name)
        self._yoloe_text_prompt: bool = bool(yoloe_text_prompt)
        self.device: Optional[str] = (
            str(device).strip() if device is not None and str(device).strip() else None
        )
        self.conf: Optional[float] = float(conf) if conf is not None else None
        self.iou: Optional[float] = float(iou) if iou is not None else None
        self.imgsz: Optional[int] = int(imgsz) if imgsz is not None else None
        self.max_det: Optional[int] = int(max_det) if max_det is not None else None
        self.half: Optional[bool] = bool(half) if half is not None else None
        self.retina_masks: Optional[bool] = (
            bool(retina_masks) if retina_masks is not None else None
        )
        self.agnostic_nms: Optional[bool] = (
            bool(agnostic_nms) if agnostic_nms is not None else None
        )
        self.augment: Optional[bool] = bool(augment) if augment is not None else None
        self.classes: Optional[List[int]] = (
            [int(c) for c in classes] if classes is not None else None
        )
        self.kpt_conf: Optional[float] = (
            float(kpt_conf) if kpt_conf is not None else None
        )
        self.class_names: Optional[list] = [
            str(c).strip() for c in (class_names or []) if str(c).strip()
        ] or None
        self.prompt_class_names: Optional[list] = [
            str(c).strip() for c in (prompt_class_names or []) if str(c).strip()
        ] or None
        self._dino_kpseg_inference_config = self._sanitize_dino_kpseg_inference_config(
            dino_kpseg_inference_config
        )
        self.model = self._load_model(class_names)
        self._apply_prompt_names_to_model()
        self.frame_count: int = 0
        self.detection_count: int = 0
        self.last_run_summary: Dict[str, Any] = {}
        self.track_history = defaultdict(list)
        self.pose_schema: Optional[PoseSchema] = None
        self._instance_label_to_gid: Dict[str, int] = {}
        self.keypoint_names = self._resolve_keypoint_names(
            keypoint_names=keypoint_names,
            pose_schema_path=pose_schema_path,
        )
        self.persist_json: bool = bool(persist_json)

    @staticmethod
    def _sanitize_dino_kpseg_inference_config(
        cfg: Optional[dict],
    ) -> Dict[str, object]:
        return sanitize_dino_kpseg_inference_config(cfg)

    def set_dino_kpseg_inference_config(self, cfg: Optional[dict]) -> None:
        self._dino_kpseg_inference_config = self._sanitize_dino_kpseg_inference_config(
            cfg
        )

    def _apply_prompt_names_to_model(self) -> None:
        """Apply prompt class name mapping to Ultralytics models (used by YOLOE visual prompting)."""
        if not getattr(self, "prompt_class_names", None):
            return
        if "yoloe" not in str(getattr(self, "model_name", "")).lower():
            return

        try:
            names = list(self.prompt_class_names or [])
        except Exception:
            return
        if not names:
            return

        mapping = {int(i): str(name) for i, name in enumerate(names)}
        for target in (
            getattr(self, "model", None),
            getattr(getattr(self, "model", None), "model", None),
        ):
            if target is None:
                continue
            try:
                setattr(target, "names", mapping)
            except (AttributeError, TypeError) as exc:
                logger.debug(
                    "Could not assign prompt class names on %s: %s",
                    type(target).__name__,
                    exc,
                    exc_info=True,
                )

    def _resolve_keypoint_names(
        self,
        *,
        keypoint_names: Optional[list],
        pose_schema_path: Optional[str],
    ) -> Optional[list]:
        if keypoint_names:
            cleaned = [
                str(k).strip()
                for k in keypoint_names
                if isinstance(k, str) and k.strip()
            ]
            if cleaned:
                return cleaned

        if pose_schema_path:
            try:
                schema = PoseSchema.load(pose_schema_path)
                self.pose_schema = schema
                if schema.keypoints:
                    return list(schema.keypoints)
            except Exception as exc:
                logger.debug(
                    "Failed loading pose schema from %s: %s",
                    pose_schema_path,
                    exc,
                    exc_info=True,
                )

        inferred = self._infer_keypoint_names_from_training_artifacts()
        if inferred:
            return inferred

        inferred = self._infer_keypoint_names_from_model()
        if inferred:
            return inferred

        # Only fall back to COCO-style defaults when the model's keypoint count matches.
        inferred_count = self._infer_keypoint_count()
        if inferred_count:
            default_names = self._load_default_keypoint_names()
            if default_names and len(default_names) == inferred_count:
                return default_names

        return None

    def _infer_keypoint_count(self) -> Optional[int]:
        for candidate in (self.model, getattr(self.model, "model", None)):
            if candidate is None:
                continue
            kpt_shape = getattr(candidate, "kpt_shape", None)
            if isinstance(kpt_shape, (list, tuple)) and kpt_shape:
                try:
                    return int(kpt_shape[0])
                except Exception:
                    continue
        return None

    def _load_default_keypoint_names(self) -> Optional[list]:
        try:
            from annolid.utils.config import get_config

            cfg_folder = Path(__file__).resolve().parent.parent
            keypoint_config_file = cfg_folder / "configs" / "keypoints.yaml"
            keypoint_config = get_config(keypoint_config_file)
            names = keypoint_config.get("KEYPOINTS")
            if isinstance(names, str):
                items = [k.strip() for k in names.split(" ") if k.strip()]
                return items or None
            if isinstance(names, list):
                items = [str(k).strip() for k in names if str(k).strip()]
                return items or None
        except Exception:
            return None
        return None

    def _infer_keypoint_names_from_training_artifacts(self) -> Optional[list]:
        model_path = Path(self.model_name)
        candidates = []
        for parent in [
            model_path.parent,
            model_path.parent.parent,
            model_path.parent.parent.parent,
        ]:
            args_path = parent / "args.yaml"
            if args_path.exists():
                candidates.append(args_path)
        for args_path in candidates:
            try:
                args = yaml.safe_load(args_path.read_text(encoding="utf-8")) or {}
            except Exception:
                continue
            if not isinstance(args, dict):
                continue
            data_path = args.get("data")
            if not data_path:
                continue
            try:
                data_yaml = Path(str(data_path)).expanduser()
                if not data_yaml.is_absolute():
                    data_yaml = (args_path.parent / data_yaml).resolve()
                if not data_yaml.exists():
                    continue
                return self._infer_keypoint_names_from_data_yaml(data_yaml)
            except Exception:
                continue
        return None

    @staticmethod
    def _infer_keypoint_names_from_data_yaml(data_yaml: Path) -> Optional[list]:
        try:
            payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        return infer_keypoint_names_from_data_yaml_payload(payload)

    def _infer_keypoint_names_from_model(self) -> Optional[list]:
        for container in (self.model, getattr(self.model, "model", None)):
            if container is None:
                continue
            for attr in ("names_kpt", "kpt_names", "kpt_labels"):
                resolved = resolve_keypoint_names_from_mapping(
                    getattr(container, attr, None)
                )
                if resolved:
                    return resolved
        return None

    @staticmethod
    def _detect_coreml_export(model_name: str) -> bool:
        """
        Detect whether the provided model reference points to a CoreML export.
        """
        path = Path(model_name)
        suffix = path.suffix.lower()
        if suffix == ".mlpackage":
            return True
        # Handle cases where the path might not yet exist on disk but still ends with .mlpackage
        return str(model_name).lower().endswith(".mlpackage")

    def _load_model(self, class_names: Optional[list] = None):
        """
        Loads the specified model based on the model_type.

        Returns:
            The loaded model instance.
        """
        filtered_classes = []
        if class_names:
            filtered_classes = [
                cls for cls in class_names if isinstance(cls, str) and cls.strip()
            ]

        model_ref = str(self.model_path)
        validate_yolo_weight_source(model_ref)
        model_name_lower = Path(model_ref).name.lower()

        if self.model_type == "yolo":
            if is_yoloe_model(model_ref):
                YOLOE = import_ultralytics_symbol("YOLOE", purpose="YOLOE inference")
                model = YOLOE(model_ref)
                if filtered_classes and bool(getattr(self, "_yoloe_text_prompt", True)):
                    # YOLOE text prompting requires a TorchScript text encoder asset
                    # (`mobileclip2_b.ts` for YOLOE-26, `mobileclip_blt.ts` for YOLOE-11/v8).
                    # Prefetch into Annolid's cache so Ultralytics does not download into CWD.
                    from annolid.yolo import ensure_ultralytics_asset_cached

                    if "yoloe-26" in model_name_lower:
                        ensure_ultralytics_asset_cached("mobileclip2_b.ts")
                    else:
                        ensure_ultralytics_asset_cached("mobileclip_blt.ts")
                    try:
                        import torch

                        with torch.inference_mode():
                            text_pe = model.get_text_pe(filtered_classes)
                    except ImportError:
                        text_pe = model.get_text_pe(filtered_classes)
                    model.set_classes(filtered_classes, text_pe)
            else:
                YOLO = import_ultralytics_symbol("YOLO", purpose="YOLO inference")
                model = YOLO(model_ref)
                model_task = str(
                    getattr(model, "task", "") or infer_yolo_task(model_ref) or ""
                ).lower()
                if filtered_classes and model_task not in {
                    "pose",
                    "segment",
                    "seg",
                    "obb",
                    "classify",
                    "cls",
                }:
                    if hasattr(model, "set_classes"):
                        model.set_classes(filtered_classes)
                    else:
                        logger.warning(
                            "Custom class assignment requested, but model '%s' does not support set_classes.",
                            model_ref,
                        )
            return model
        if self.model_type == "sam":
            SAM = import_ultralytics_symbol(
                "SAM",
                purpose=(
                    "SAM inference via `annolid.segmentation.yolos.InferenceProcessor`"
                ),
            )
            model = SAM(model_ref)
            if not is_exported_yolo_model(model_ref) and hasattr(model, "info"):
                try:
                    model.info()
                except Exception:
                    logger.debug("SAM.info() skipped for %s", model_ref, exc_info=True)
            return model
        if self.model_type == "dinokpseg":
            from annolid.segmentation.dino_kpseg import DinoKPSEGPredictor

            return DinoKPSEGPredictor(model_ref)

        raise ValueError("Unsupported model type. Use 'yolo', 'sam', or 'dinokpseg'.")

    def _validate_visual_prompts(self, visual_prompts: dict) -> bool:
        required_keys = {"bboxes", "cls"}
        if not required_keys.issubset(visual_prompts.keys()):
            logger.error("Visual prompts must contain keys: %s", required_keys)
            return False

        bboxes = visual_prompts["bboxes"]
        cls = visual_prompts["cls"]
        if not isinstance(bboxes, np.ndarray) or not isinstance(cls, np.ndarray):
            logger.error(
                "Both 'bboxes' and 'cls' must be numpy arrays after normalization."
            )
            return False

        if bboxes.ndim != 2 or bboxes.shape[1] != 4 or bboxes.shape[0] == 0:
            logger.error(
                "Visual prompts 'bboxes' must have shape (N, 4) with N > 0, got %s.",
                getattr(bboxes, "shape", None),
            )
            return False
        if cls.ndim != 1 or cls.shape[0] != bboxes.shape[0]:
            logger.error(
                "Mismatch: %d bboxes vs %s classes.",
                bboxes.shape[0],
                getattr(cls, "shape", None),
            )
            return False
        if np.issubdtype(cls.dtype, np.bool_) or np.any(cls < 0):
            logger.error("Visual prompts 'cls' must be non-negative integer class IDs.")
            return False
        if not np.all(np.isfinite(bboxes)):
            logger.error("Visual prompts 'bboxes' contain non-finite coordinates.")
            return False

        instance_ids = visual_prompts.get("instance_ids")
        if instance_ids is not None:
            try:
                num_ids = int(len(instance_ids))
            except Exception:
                logger.error("Visual prompts 'instance_ids' must be array-like.")
                return False
            if num_ids != int(bboxes.shape[0]):
                logger.error(
                    "Mismatch: %d bboxes vs %d instance_ids.",
                    bboxes.shape[0],
                    num_ids,
                )
                return False

        return True

    @staticmethod
    def _should_save_pose_bbox(
        has_keypoints: bool, save_pose_bbox: Optional[bool]
    ) -> bool:
        if not has_keypoints:
            return False
        if save_pose_bbox is None:
            return True
        return bool(save_pose_bbox)

    @classmethod
    def _should_save_yolo_bbox(cls, result, save_pose_bbox: Optional[bool]) -> bool:
        has_keypoints = getattr(result, "keypoints", None) is not None
        if has_keypoints:
            return cls._should_save_pose_bbox(True, save_pose_bbox)
        if getattr(result, "obb", None) is not None:
            return False
        # Detection models have no mask or keypoint geometry to export.
        return getattr(result, "masks", None) is None

    @staticmethod
    def _make_stop_checker(pred_worker=None, stop_event=None):
        """Return a callable that checks stop_event, pred_worker, and Qt thread interruption."""

        def should_stop() -> bool:
            try:
                if stop_event is not None and stop_event.is_set():
                    return True
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Stop-event check failed: %s", exc, exc_info=True)
            try:
                if (
                    pred_worker is not None
                    and hasattr(pred_worker, "is_stopped")
                    and pred_worker.is_stopped()
                ):
                    return True
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Worker stop-state check failed: %s", exc, exc_info=True)
            try:
                from qtpy import QtCore  # Optional dependency for GUI runs

                thread = QtCore.QThread.currentThread()
                if thread is not None and thread.isInterruptionRequested():
                    return True
            except (ImportError, AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Qt thread interruption check unavailable: %s", exc, exc_info=True
                )
            return False

        return should_stop

    @staticmethod
    def _invoke_progress_callback(
        progress_callback, done: int, total: int, *, context: str
    ) -> None:
        if not (progress_callback and total):
            return
        try:
            progress_callback(done, total)
        except Exception as exc:
            logger.debug(
                "Progress callback failed during %s (%s/%s): %s",
                context,
                done,
                total,
                exc,
                exc_info=True,
            )

    def reset_tracker(self, *, clear_callbacks: bool = False) -> None:
        """Reset Ultralytics persistent tracker state and optionally clear tracker callbacks."""
        reset_ultralytics_tracker(
            getattr(self, "model", None),
            clear_callbacks=clear_callbacks,
        )

    def _effective_yolo_task(self) -> str:
        task = (
            str(getattr(getattr(self, "model", None), "task", "") or "").strip().lower()
        )
        if task:
            return task
        inferred = infer_yolo_task(getattr(self, "model_name", None))
        return str(inferred or "").strip().lower()

    def _build_ultralytics_infer_kwargs(
        self,
        *,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        max_det: Optional[int] = None,
        device: Optional[str] = None,
        half: Optional[bool] = None,
        retina_masks: Optional[bool] = None,
        agnostic_nms: Optional[bool] = None,
        augment: Optional[bool] = None,
        classes: Optional[Sequence[int]] = None,
        stream: bool = False,
    ) -> Dict[str, object]:
        eff_conf = conf if conf is not None else getattr(self, "conf", None)
        eff_iou = iou if iou is not None else getattr(self, "iou", None)
        eff_imgsz = imgsz if imgsz is not None else getattr(self, "imgsz", None)
        eff_max_det = max_det if max_det is not None else getattr(self, "max_det", None)
        eff_device = (
            str(device).strip()
            if device is not None and str(device).strip()
            else getattr(self, "device", None)
        )
        eff_half = half if half is not None else getattr(self, "half", None)
        eff_retina = (
            retina_masks
            if retina_masks is not None
            else getattr(self, "retina_masks", None)
        )
        eff_agnostic = (
            agnostic_nms
            if agnostic_nms is not None
            else getattr(self, "agnostic_nms", None)
        )
        eff_augment = augment if augment is not None else getattr(self, "augment", None)
        eff_classes = classes if classes is not None else getattr(self, "classes", None)

        kwargs: Dict[str, object] = build_ultralytics_infer_kwargs(
            conf=eff_conf,
            iou=eff_iou,
            imgsz=eff_imgsz,
            max_det=eff_max_det,
            device=eff_device,
            half=eff_half,
            is_coreml=bool(getattr(self, "_is_coreml", False)),
            retina_masks=eff_retina,
            agnostic_nms=eff_agnostic,
            augment=eff_augment,
            classes=eff_classes,
            verbose=False,
        )
        if stream:
            kwargs["stream"] = True
        return kwargs

    @staticmethod
    def _seek_capture_to_frame(cap: Any, target_frame: int) -> bool:
        """Accurately position an OpenCV VideoCapture at 0-based *target_frame*.

        Handles H.264/VFR codecs where ``CAP_PROP_POS_FRAMES`` lands on an earlier
        keyframe or overshoots/fails silently.
        """
        import cv2

        target = max(0, int(target_frame))
        if target == 0:
            return True

        def _advance_one() -> bool:
            grab_fn = getattr(cap, "grab", None)
            if callable(grab_fn):
                return bool(grab_fn())
            ok_read, _ = cap.read()
            return bool(ok_read)

        try:
            ok = bool(cap.set(cv2.CAP_PROP_POS_FRAMES, float(target)))
            actual = int(round(float(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0.0)))
            if ok and actual == target:
                return True
            if ok and 0 <= actual < target:
                for _ in range(target - actual):
                    if not _advance_one():
                        return False
                return True
            # Seek failed or overshot: reset to 0 and advance sequentially.
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
            for _ in range(target):
                if not _advance_one():
                    return False
            return True
        except Exception as exc:
            logger.debug(
                "Accurate VideoCapture seek to frame %d failed: %s",
                target,
                exc,
                exc_info=True,
            )
            return False

    @staticmethod
    def _release_predictor_handles(model: Any) -> None:
        """Release any open VideoCapture/VideoWriter held by an aborted Ultralytics predictor."""
        from annolid.yolo import release_ultralytics_predictor_handles

        release_ultralytics_predictor_handles(model)

    @staticmethod
    def _load_yoloe_vp_predictor():
        return import_ultralytics_symbol(
            "YOLOEVPSegPredictor",
            module_name="ultralytics.models.yolo.yoloe",
            purpose="YOLOE visual prompt inference",
        )

    @staticmethod
    def _probe_video_frame_count(source: str) -> int:
        try:
            src_path = Path(str(source))
            if src_path.is_file() and src_path.suffix.lower() in {
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".tif",
                ".tiff",
                ".webp",
            }:
                return 1
        except (OSError, TypeError, ValueError) as exc:
            logger.debug(
                "Could not inspect source path %r as image file: %s",
                source,
                exc,
                exc_info=True,
            )
        try:
            import cv2

            cap = cv2.VideoCapture(str(source))
            try:
                if not cap.isOpened():
                    return 0
                return max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0)
            finally:
                cap.release()
        except Exception:
            return 0

    def _has_any_existing_outputs(self, output_dir: Path) -> bool:
        try:
            store = AnnotationStore.for_frame_path(
                self._labelme_json_path(output_dir, frame_index=0)
            )
            if store.store_path.exists() and store.store_path.stat().st_size > 0:
                return True
        except (OSError, RuntimeError, ValueError) as exc:
            logger.debug(
                "Could not inspect annotation store in %s: %s",
                output_dir,
                exc,
                exc_info=True,
            )
        try:
            return any(output_dir.glob("*.json"))
        except OSError:
            return False

    def _frame_is_already_processed(
        self, output_dir: Path, *, frame_index: int
    ) -> bool:
        if self._frame_has_existing_output(output_dir, frame_index=int(frame_index)):
            return True
        return self._frame_has_existing_store_record(
            output_dir, frame_index=int(frame_index)
        )

    def _run_ultralytics_call(
        self,
        source_or_frame,
        *,
        infer_kwargs: Dict[str, object],
        enable_tracking: bool,
        tracker: Optional[str],
        visual_prompts: Optional[dict],
        vp_predictor=None,
        persist_tracker: bool = True,
    ):
        """Dispatch predict() or track() consistently across streaming and frame loops."""
        task = self._effective_yolo_task()
        if visual_prompts is not None and is_yoloe_model(self.model_name):
            self.reset_tracker(clear_callbacks=True)
            predictor = vp_predictor or self._load_yoloe_vp_predictor()
            return self.model.predict(
                source_or_frame,
                visual_prompts=visual_prompts,
                predictor=predictor,
                **infer_kwargs,
            )

        if task in {"classify", "cls"} and enable_tracking:
            if not getattr(self, "_warned_classify_tracking", False):
                logger.warning(
                    "Classification model '%s' does not support tracking; using predict().",
                    self.model_name,
                )
                self._warned_classify_tracking = True
            enable_tracking = False

        if bool(getattr(self, "_is_coreml", False)) or not enable_tracking:
            # Strip any tracker callbacks left behind by a prior model.track() call.
            self.reset_tracker(clear_callbacks=True)
            return self.model.predict(source_or_frame, **infer_kwargs)

        is_stream = bool(infer_kwargs.get("stream", False))

        def _maybe_prime(result_obj: Any) -> Any:
            if not is_stream or not hasattr(result_obj, "__next__"):
                return result_obj
            try:
                first_item = next(result_obj)
            except StopIteration:
                return iter(())

            def _gen():
                try:
                    yield first_item
                    yield from result_obj
                finally:
                    close_fn = getattr(result_obj, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            logger.debug(
                                "Failed closing primed Ultralytics stream",
                                exc_info=True,
                            )

            return _gen()

        track_kwargs = dict(infer_kwargs)
        track_kwargs["persist"] = bool(persist_tracker)
        if tracker:
            track_kwargs["tracker"] = tracker
        try:
            return _maybe_prime(self.model.track(source_or_frame, **track_kwargs))
        except Exception as exc:
            self._release_predictor_handles(getattr(self, "model", None))
            self.reset_tracker(clear_callbacks=True)
            if tracker:
                logger.warning(
                    "Tracker '%s' failed; falling back to default tracker. Error: %s",
                    tracker,
                    exc,
                )
                track_kwargs.pop("tracker", None)
                try:
                    return _maybe_prime(
                        self.model.track(source_or_frame, **track_kwargs)
                    )
                except Exception as fallback_exc:
                    self._release_predictor_handles(getattr(self, "model", None))
                    self.reset_tracker(clear_callbacks=True)
                    if task == "pose" or "pose" in str(self.model_name).lower():
                        logger.warning(
                            "Tracking unavailable for pose model '%s'; falling back to predict(). Error: %s",
                            self.model_name,
                            fallback_exc,
                        )
                        return self.model.predict(source_or_frame, **infer_kwargs)
                    raise
            if task == "pose" or "pose" in str(self.model_name).lower():
                logger.warning(
                    "Tracking unavailable for pose model '%s'; falling back to predict(). Error: %s",
                    self.model_name,
                    exc,
                )
                return self.model.predict(source_or_frame, **infer_kwargs)
            raise

    @staticmethod
    def _extract_classification_metadata(
        detection_result: Any,
    ) -> Tuple[Optional[Dict[str, bool]], Optional[Dict[str, Any]]]:
        """Extract LabelMe frame flags + structured metadata from Ultralytics ``result.probs``."""
        probs = getattr(detection_result, "probs", None)
        if probs is None:
            return None, None
        names = getattr(detection_result, "names", {}) or {}

        def _name_for(idx: int) -> str:
            if isinstance(names, dict):
                return str(names.get(idx, names.get(str(idx), idx)))
            if isinstance(names, (list, tuple)) and 0 <= idx < len(names):
                return str(names[idx])
            return str(idx)

        try:
            top1_idx = int(getattr(probs, "top1"))
            top1_conf_raw = getattr(probs, "top1conf", None)
            if hasattr(top1_conf_raw, "item"):
                top1_conf = float(top1_conf_raw.item())
            elif top1_conf_raw is not None:
                top1_conf = float(top1_conf_raw)
            else:
                top1_conf = 1.0
        except Exception:
            return None, None

        top1_label = _name_for(top1_idx)
        top5_entries: List[Dict[str, Any]] = []
        raw_top5 = getattr(probs, "top5", None)
        raw_top5conf = getattr(probs, "top5conf", None)
        if raw_top5 is not None:
            try:
                idxs = list(raw_top5)
                confs = (
                    raw_top5conf.cpu().tolist()
                    if hasattr(raw_top5conf, "cpu")
                    else (list(raw_top5conf) if raw_top5conf is not None else [])
                )
                for rank_i, cls_idx in enumerate(idxs):
                    c_i = int(cls_idx)
                    c_val = float(confs[rank_i]) if rank_i < len(confs) else None
                    top5_entries.append(
                        {"class_id": c_i, "label": _name_for(c_i), "score": c_val}
                    )
            except Exception:
                top5_entries = []

        flags = {top1_label: True}
        other_data: Dict[str, Any] = {
            "classification": {
                "top1_id": top1_idx,
                "top1_label": top1_label,
                "top1_conf": top1_conf,
                "top5": top5_entries,
            }
        }
        return flags, other_data

    def run_inference(
        self,
        source: str,
        visual_prompts: dict = None,
        *,
        pred_worker=None,
        stop_event=None,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        step: int = 1,
        skip_existing: bool = True,
        output_directory: Optional[Path] = None,
        progress_callback=None,
        enable_tracking: bool = True,
        tracker: Optional[str] = None,
        save_pose_bbox: Optional[bool] = None,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        max_det: Optional[int] = None,
        device: Optional[str] = None,
        half: Optional[bool] = None,
        retina_masks: Optional[bool] = None,
        agnostic_nms: Optional[bool] = None,
        augment: Optional[bool] = None,
        classes: Optional[Sequence[int]] = None,
        kpt_conf: Optional[float] = None,
        batch_size: int = 1,
        save_video_path: Optional[Path] = None,
    ) -> str:
        """
        Runs inference on the given source and writes results into Annolid's annotation store.

        When `self.persist_json=True`, per-frame LabelMe-compatible JSON files are also written
        alongside the store entries (without overwriting manually labeled frames).

        Args:
            source (str): Path to the video or image file.

        Returns:
            A string message indicating the completion and frame count.
        """
        started_mono = time.monotonic()
        output_directory = (
            Path(output_directory) if output_directory else Path(source).with_suffix("")
        )
        output_directory.mkdir(parents=True, exist_ok=True)
        start_frame = max(0, int(start_frame))
        end_frame = (
            None if (end_frame is None or int(end_frame) < 0) else int(end_frame)
        )
        step = max(1, abs(int(step)))
        skip_existing = bool(skip_existing)
        batch_size = max(1, int(batch_size or 1))
        self.frame_count = 0
        self.detection_count = 0
        self.last_run_summary = {}
        self._warned_classify_tracking = False
        self.track_history.clear()
        if hasattr(self, "_instance_label_to_gid") and isinstance(
            self._instance_label_to_gid, dict
        ):
            self._instance_label_to_gid.clear()
        # Reset persistent tracker state before starting a new source so prior videos
        # never leak Kalman filter states or track IDs into this run.
        self.reset_tracker(clear_callbacks=True)

        should_stop = self._make_stop_checker(
            pred_worker=pred_worker, stop_event=stop_event
        )

        if visual_prompts is not None:
            try:
                raw_prompts = dict(visual_prompts)
                bboxes = np.asarray(visual_prompts.get("bboxes", []), dtype=float)
                cls = np.asarray(visual_prompts.get("cls", []), dtype=int)
                visual_prompts = {"bboxes": bboxes, "cls": cls}
                if "instance_ids" in raw_prompts:
                    visual_prompts["instance_ids"] = np.asarray(
                        raw_prompts.get("instance_ids", []), dtype=object
                    )
            except Exception as exc:
                logger.error(
                    "Failed to normalize visual prompts; proceeding without them: %s",
                    exc,
                )
                visual_prompts = None

        if visual_prompts is not None and not self._validate_visual_prompts(
            visual_prompts
        ):
            logger.error("Invalid visual prompts; proceeding without them.")
            visual_prompts = None

        if self.model_type == "dinokpseg":
            with AnnotationStore.write_session(output_directory):
                return self._run_dino_kpseg_inference(
                    source,
                    output_directory=output_directory,
                    pred_worker=pred_worker,
                    stop_event=stop_event,
                    visual_prompts=visual_prompts,
                    start_frame=start_frame,
                    end_frame=end_frame,
                    step=step,
                    skip_existing=skip_existing,
                    progress_callback=progress_callback,
                )

        # For GUI-driven video inference we need stable, correct frame indices for:
        # - progress watcher (expects <folder>_000000123.json)
        # - resuming from an arbitrary frame after stopping
        # - batched non-tracking video inference and annotated video export
        try:
            source_path = Path(source)
        except Exception:
            source_path = None

        is_single_image = bool(
            source_path is not None
            and source_path.is_file()
            and source_path.suffix.lower() in _IMAGE_FILE_SUFFIXES
        )
        use_cv2_loop = bool(
            source_path is not None
            and source_path.is_file()
            and not is_single_image
            and (
                start_frame != 0
                or end_frame is not None
                or step != 1
                or batch_size > 1
                or save_video_path is not None
                or (skip_existing and self._has_any_existing_outputs(output_directory))
            )
        )
        if use_cv2_loop:
            with AnnotationStore.write_session(output_directory):
                return self._run_yolo_video_inference_cv2(
                    source,
                    output_directory=output_directory,
                    pred_worker=pred_worker,
                    stop_event=stop_event,
                    visual_prompts=visual_prompts,
                    start_frame=start_frame,
                    end_frame=end_frame,
                    step=step,
                    skip_existing=skip_existing,
                    progress_callback=progress_callback,
                    enable_tracking=enable_tracking,
                    tracker=tracker,
                    save_pose_bbox=save_pose_bbox,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    max_det=max_det,
                    device=device,
                    half=half,
                    retina_masks=retina_masks,
                    agnostic_nms=agnostic_nms,
                    augment=augment,
                    classes=classes,
                    kpt_conf=kpt_conf,
                    batch_size=batch_size,
                    save_video_path=save_video_path,
                )

        infer_kwargs = self._build_ultralytics_infer_kwargs(
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=max_det,
            device=device,
            half=half,
            retina_masks=retina_masks,
            agnostic_nms=agnostic_nms,
            augment=augment,
            classes=classes,
            stream=True,
        )

        vp_predictor = None
        if visual_prompts is not None and is_yoloe_model(self.model_name):
            try:
                vp_predictor = self._load_yoloe_vp_predictor()
                logger.info("Running prediction with visual prompts.")
            except Exception as exc:
                logger.error("Error during visual prompt prediction: %s", exc)
                return f"Error: {exc}"

        try:
            results = self._run_ultralytics_call(
                source,
                infer_kwargs=infer_kwargs,
                enable_tracking=enable_tracking,
                tracker=tracker,
                visual_prompts=visual_prompts,
                vp_predictor=vp_predictor,
                persist_tracker=False,
            )
        except Exception as exc:
            self.reset_tracker(clear_callbacks=True)
            if visual_prompts is not None and is_yoloe_model(self.model_name):
                logger.error("Error during visual prompt prediction: %s", exc)
                return f"Error: {exc}"
            raise

        total_frames = (
            self._probe_video_frame_count(source)
            if (progress_callback and source_path is not None and source_path.is_file())
            else 0
        )

        stopped = False
        single_image_name = source_path.name if is_single_image and source_path else ""
        try:
            with AnnotationStore.write_session(output_directory):
                for result in results:
                    if should_stop():
                        stopped = True
                        break
                    frame_shape = (result.orig_shape[0], result.orig_shape[1], 3)
                    annotations = self.extract_yolo_results(
                        result,
                        save_bbox=self._should_save_yolo_bbox(result, save_pose_bbox),
                        kpt_conf=kpt_conf,
                    )
                    cls_flags, cls_other = self._extract_classification_metadata(result)
                    self.save_yolo_to_labelme(
                        annotations,
                        frame_shape,
                        output_directory,
                        image_path=single_image_name,
                        flags=cls_flags,
                        other_data=cls_other,
                    )
                    self.frame_count += 1
                    self._invoke_progress_callback(
                        progress_callback,
                        self.frame_count,
                        total_frames,
                        context="streaming YOLO inference",
                    )
        finally:
            try:
                close = getattr(results, "close", None)
                if callable(close):
                    close()
            except Exception as exc:
                logger.debug(
                    "Failed closing Ultralytics streaming results iterator: %s",
                    exc,
                    exc_info=True,
                )
            self._release_predictor_handles(getattr(self, "model", None))
            self.reset_tracker(clear_callbacks=True)

        elapsed = max(0.0, time.monotonic() - started_mono)
        self.last_run_summary = {
            "processed_frames": int(self.frame_count),
            "skipped_frames": 0,
            "failed_frames": 0,
            "total_detections": int(self.detection_count),
            "stopped": bool(stopped),
            "task": self._effective_yolo_task() or "detect",
            "elapsed_sec": elapsed,
        }
        if stopped:
            return f"Stopped#{self.frame_count}"
        return f"Done#{self.frame_count}"

    run_inference.allow_force_thread_terminate = False

    def _run_dino_kpseg_inference(
        self,
        source: str,
        *,
        output_directory: Path,
        pred_worker=None,
        stop_event=None,
        visual_prompts: dict = None,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        step: int = 1,
        skip_existing: bool = True,
        progress_callback=None,
    ) -> str:
        import cv2

        should_stop = self._make_stop_checker(
            pred_worker=pred_worker, stop_event=stop_event
        )

        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            return f"Error: unable to open {source}"

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        start_frame = max(0, int(start_frame))
        end_frame = (
            None if (end_frame is None or int(end_frame) < 0) else int(end_frame)
        )
        if total_frames > 0 and end_frame is not None:
            end_frame = min(end_frame, total_frames - 1)
        if end_frame is not None:
            max_frames = max(0, end_frame - start_frame + 1)
        elif total_frames > 0:
            max_frames = max(0, total_frames - start_frame)
        else:
            max_frames = 0
        step = max(1, abs(int(step)))
        total_steps = max(1, (max_frames + step - 1) // step) if max_frames else 0
        processed_steps = 0

        stopped = False
        try:
            if int(start_frame) > 0:
                if not self._seek_capture_to_frame(cap, int(start_frame)):
                    logger.warning(
                        "Could not seek DinoKPSEG capture to start_frame=%d (total_frames=%d); aborting to avoid misaligned frame indices.",
                        int(start_frame),
                        total_frames,
                    )
                    if total_frames > 0 and int(start_frame) < total_frames:
                        return (
                            f"Error: failed seeking to start frame {int(start_frame)}"
                        )
                    return f"Done#{self.frame_count}"
            frame_index = int(start_frame)
            while True:
                if should_stop():
                    stopped = True
                    break
                if end_frame is not None and frame_index > int(end_frame):
                    break
                if bool(skip_existing) and self._frame_is_already_processed(
                    output_directory, frame_index=int(frame_index)
                ):
                    ok = cap.grab()
                    if not ok:
                        break
                    self.frame_count += 1
                    processed_steps += 1
                    self._invoke_progress_callback(
                        progress_callback,
                        processed_steps,
                        total_steps,
                        context="skipped DinoKPSEG frame",
                    )
                    if int(step) > 1:
                        for _ in range(int(step) - 1):
                            frame_index += 1
                            if end_frame is not None and frame_index > int(end_frame):
                                break
                            if should_stop():
                                stopped = True
                                break
                            if not cap.grab():
                                break
                        if stopped:
                            break
                    frame_index += 1
                    continue
                ok, frame = cap.read()
                if not ok:
                    break
                frame_shape = (frame.shape[0], frame.shape[1], 3)
                bboxes = None
                instance_ids = None
                if visual_prompts is not None:
                    bboxes = visual_prompts.get("bboxes")
                    instance_ids = visual_prompts.get("instance_ids")
                prompt_shapes = self._load_prompt_shapes(
                    output_directory, frame_index=int(frame_index)
                )
                instance_masks = self._instance_masks_from_shapes(
                    prompt_shapes, frame_hw=(int(frame_shape[0]), int(frame_shape[1]))
                )
                annotations = self.extract_dino_kpseg_results(
                    frame,
                    bboxes=bboxes,
                    instance_masks=instance_masks,
                    instance_ids=instance_ids,
                )
                self.save_yolo_to_labelme(
                    annotations,
                    frame_shape,
                    output_directory,
                    frame_index=frame_index,
                )
                self.frame_count += 1
                processed_steps += 1
                self._invoke_progress_callback(
                    progress_callback,
                    processed_steps,
                    total_steps,
                    context="DinoKPSEG inference",
                )

                if int(step) > 1:
                    for _ in range(int(step) - 1):
                        frame_index += 1
                        if end_frame is not None and frame_index > int(end_frame):
                            break
                        if should_stop():
                            stopped = True
                            break
                        ok = cap.grab()
                        if not ok:
                            break
                    if stopped:
                        break
                frame_index += 1
        finally:
            cap.release()

        if stopped:
            return f"Stopped#{self.frame_count}"
        return f"Done#{self.frame_count}"

    @staticmethod
    def _render_annotated_frame(frame_bgr: np.ndarray, result_obj: Any) -> np.ndarray:
        import cv2

        rendered = (
            result_obj.plot()
            if result_obj is not None and hasattr(result_obj, "plot")
            else frame_bgr
        )
        if rendered is None:
            return frame_bgr
        if not isinstance(rendered, np.ndarray):
            # Ultralytics classification plot() can return a PIL.Image.
            return cv2.cvtColor(np.asarray(rendered.convert("RGB")), cv2.COLOR_RGB2BGR)
        return rendered

    @staticmethod
    def _finalize_annotated_video(
        writer: Any,
        tmp_video_path: Optional[Path],
        video_out_path: Optional[Path],
        *,
        completed_cleanly: bool,
        stopped: bool,
    ) -> None:
        if writer is not None:
            try:
                writer.release()
            except Exception as exc:
                logger.debug(
                    "Failed releasing annotated video writer: %s",
                    exc,
                    exc_info=True,
                )
        if tmp_video_path is None or video_out_path is None:
            return
        if completed_cleanly and not stopped and tmp_video_path.is_file():
            try:
                os.replace(tmp_video_path, video_out_path)
            except OSError:
                logger.warning(
                    "Failed atomically replacing annotated video %s; removing temp file %s",
                    video_out_path,
                    tmp_video_path,
                    exc_info=True,
                )
                try:
                    tmp_video_path.unlink(missing_ok=True)
                except OSError as exc:
                    logger.debug(
                        "Failed removing temporary annotated video %s: %s",
                        tmp_video_path,
                        exc,
                    )
        else:
            try:
                tmp_video_path.unlink(missing_ok=True)
            except OSError as exc:
                logger.debug(
                    "Failed removing temporary annotated video %s: %s",
                    tmp_video_path,
                    exc,
                )

    def _run_yolo_video_inference_cv2(
        self,
        source: str,
        *,
        output_directory: Path,
        pred_worker=None,
        stop_event=None,
        visual_prompts: dict = None,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        step: int = 1,
        skip_existing: bool = True,
        progress_callback=None,
        enable_tracking: bool = True,
        tracker: Optional[str] = None,
        save_pose_bbox: Optional[bool] = None,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        max_det: Optional[int] = None,
        device: Optional[str] = None,
        half: Optional[bool] = None,
        retina_masks: Optional[bool] = None,
        agnostic_nms: Optional[bool] = None,
        augment: Optional[bool] = None,
        classes: Optional[Sequence[int]] = None,
        kpt_conf: Optional[float] = None,
        batch_size: int = 1,
        save_video_path: Optional[Path] = None,
    ) -> str:
        import cv2

        started_mono = time.monotonic()
        should_stop = self._make_stop_checker(
            pred_worker=pred_worker, stop_event=stop_event
        )

        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            return f"Error: unable to open {source}"

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        start_frame = max(0, int(start_frame))
        end_frame = (
            None if (end_frame is None or int(end_frame) < 0) else int(end_frame)
        )
        if total_frames > 0 and end_frame is not None:
            end_frame = min(end_frame, total_frames - 1)
        if end_frame is not None:
            max_frames = max(0, end_frame - start_frame + 1)
        elif total_frames > 0:
            max_frames = max(0, total_frames - start_frame)
        else:
            max_frames = 0
        step = max(1, abs(int(step)))
        total_steps = max(1, (max_frames + step - 1) // step) if max_frames else 0
        processed_steps = 0
        out_fps = max(1.0, fps / float(step))

        infer_kwargs = self._build_ultralytics_infer_kwargs(
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=max_det,
            device=device,
            half=half,
            retina_masks=retina_masks,
            agnostic_nms=agnostic_nms,
            augment=augment,
            classes=classes,
            stream=False,
        )

        # Cache visual prompt predictor class once instead of importing every frame.
        vp_predictor = None
        if visual_prompts is not None and is_yoloe_model(self.model_name):
            try:
                vp_predictor = self._load_yoloe_vp_predictor()
            except Exception as exc:
                logger.warning(
                    "YOLOE visual prompt predictor unavailable; falling back to plain predict(): %s",
                    exc,
                )
                visual_prompts = None

        exported_static = is_exported_yolo_model(getattr(self, "model_name", ""))
        use_batching = (
            int(batch_size or 1) > 1
            and not enable_tracking
            and not bool(getattr(self, "_is_coreml", False))
            and not exported_static
            and visual_prompts is None
        )
        effective_batch = max(1, int(batch_size or 1)) if use_batching else 1

        writer = None
        video_out_path = Path(save_video_path) if save_video_path is not None else None
        tmp_video_path: Optional[Path] = None
        video_writer_failed = False

        def _write_annotated_frame(frame_bgr: np.ndarray, result_obj) -> None:
            nonlocal writer, tmp_video_path, video_writer_failed
            if video_out_path is None or video_writer_failed:
                return
            try:
                rendered = self._render_annotated_frame(frame_bgr, result_obj)
                if writer is None:
                    video_out_path.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(
                        dir=str(video_out_path.parent),
                        prefix=f".{video_out_path.stem}.",
                        suffix=video_out_path.suffix or ".mp4",
                        delete=False,
                    ) as handle:
                        tmp_video_path = Path(handle.name)
                    h, w = rendered.shape[:2]
                    writer = cv2.VideoWriter(
                        str(tmp_video_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        out_fps,
                        (w, h),
                    )
                    if not writer.isOpened():
                        logger.warning(
                            "Unable to open annotated video writer at %s",
                            video_out_path,
                        )
                        writer.release()
                        writer = None
                        video_writer_failed = True
                        try:
                            tmp_video_path.unlink(missing_ok=True)
                        except OSError as exc:
                            logger.debug(
                                "Failed removing unopened temp video %s: %s",
                                tmp_video_path,
                                exc,
                            )
                        tmp_video_path = None
                        return
                if writer is not None and writer.isOpened():
                    writer.write(rendered)
            except Exception as exc:
                logger.debug("Failed to write annotated video frame: %s", exc)

        processed_ok = 0
        skipped_frames = 0
        failed_frames = 0
        consecutive_failures = 0
        last_error: Optional[str] = None
        fatal_error: Optional[str] = None

        def _flush_batch(pending: List[Tuple[int, np.ndarray]]) -> None:
            nonlocal \
                processed_steps, \
                processed_ok, \
                failed_frames, \
                consecutive_failures, \
                last_error, \
                fatal_error
            if not pending:
                return
            batch_frames = [item[1] for item in pending]
            batch_results: List[object] = []
            batch_failed = False
            try:
                raw_results = self.model.predict(batch_frames, **infer_kwargs)
                if isinstance(raw_results, (list, tuple)):
                    batch_results = list(raw_results)
                else:
                    batch_results = list(raw_results or [])
            except Exception as exc:
                batch_failed = True
                last_error = str(exc)
                logger.error(
                    "Batched YOLO inference failed for frames %s..%s: %s",
                    pending[0][0],
                    pending[-1][0],
                    exc,
                    exc_info=True,
                )
                if isinstance(exc, (MemoryError, ValueError, TypeError)):
                    fatal_error = last_error
                batch_results = [None] * len(pending)

            for idx_in_batch, (f_idx, f_bgr) in enumerate(pending):
                frame_shape = (f_bgr.shape[0], f_bgr.shape[1], 3)
                res_obj = (
                    batch_results[idx_in_batch]
                    if idx_in_batch < len(batch_results)
                    else None
                )
                frame_failed = batch_failed or (res_obj is None)
                annotations = []
                cls_flags = None
                cls_other = None
                if not frame_failed and res_obj is not None:
                    try:
                        annotations = self.extract_yolo_results(
                            res_obj,
                            save_bbox=self._should_save_yolo_bbox(
                                res_obj, save_pose_bbox
                            ),
                            kpt_conf=kpt_conf,
                        )
                        cls_flags, cls_other = self._extract_classification_metadata(
                            res_obj
                        )
                    except Exception as exc:
                        frame_failed = True
                        last_error = str(exc)
                        logger.error(
                            "Failed extracting YOLO results at frame %s: %s",
                            f_idx,
                            exc,
                            exc_info=True,
                        )
                _write_annotated_frame(f_bgr, res_obj)
                if not frame_failed:
                    save_kwargs: Dict[str, Any] = {"frame_index": f_idx}
                    if cls_flags is not None:
                        save_kwargs["flags"] = cls_flags
                    if cls_other is not None:
                        save_kwargs["other_data"] = cls_other
                    self.save_yolo_to_labelme(
                        annotations,
                        frame_shape,
                        output_directory,
                        **save_kwargs,
                    )
                    processed_ok += 1
                    consecutive_failures = 0
                else:
                    failed_frames += 1
                    consecutive_failures += 1
                self.frame_count += 1
                processed_steps += 1
                self._invoke_progress_callback(
                    progress_callback,
                    processed_steps,
                    total_steps,
                    context="batched YOLO inference",
                )
            pending.clear()
            if consecutive_failures >= 5 and processed_ok == 0 and last_error:
                fatal_error = last_error

        stopped = False
        pending_batch: List[Tuple[int, np.ndarray]] = []
        last_inferred_frame: Optional[int] = None
        completed_cleanly = False
        try:
            if int(start_frame) > 0:
                if not self._seek_capture_to_frame(cap, int(start_frame)):
                    logger.warning(
                        "Could not seek YOLO capture to start_frame=%d (total_frames=%d); aborting to avoid misaligned frame indices.",
                        int(start_frame),
                        total_frames,
                    )
                    if total_frames > 0 and int(start_frame) < total_frames:
                        fatal_error = (
                            f"Failed seeking video to start frame {int(start_frame)}"
                        )
                    else:
                        completed_cleanly = True
            frame_index = int(start_frame)
            while not completed_cleanly:
                if fatal_error is not None:
                    break
                if should_stop():
                    stopped = True
                    break
                if end_frame is not None and frame_index > int(end_frame):
                    break
                if bool(skip_existing) and self._frame_is_already_processed(
                    output_directory, frame_index=int(frame_index)
                ):
                    ok = cap.grab()
                    if not ok:
                        break
                    skipped_frames += 1
                    self.frame_count += 1
                    processed_steps += 1
                    self._invoke_progress_callback(
                        progress_callback,
                        processed_steps,
                        total_steps,
                        context="skipped YOLO frame",
                    )
                    if step > 1:
                        for _ in range(step - 1):
                            frame_index += 1
                            if end_frame is not None and frame_index > int(end_frame):
                                break
                            if should_stop():
                                stopped = True
                                break
                            if not cap.grab():
                                break
                        if stopped:
                            break
                    frame_index += 1
                    continue

                ok, frame = cap.read()
                if not ok:
                    break

                if use_batching:
                    pending_batch.append((int(frame_index), frame))
                    if len(pending_batch) >= effective_batch:
                        _flush_batch(pending_batch)
                else:
                    # Reset tracker across non-contiguous frame skips so Kalman filter
                    # velocity predictions do not jump across skipped gaps.
                    if (
                        enable_tracking
                        and last_inferred_frame is not None
                        and (int(frame_index) - int(last_inferred_frame)) > step
                    ):
                        self.reset_tracker(clear_callbacks=False)

                    frame_shape = (frame.shape[0], frame.shape[1], 3)
                    annotations = []
                    cls_flags = None
                    cls_other = None
                    res_obj = None
                    frame_failed = False
                    try:
                        results = self._run_ultralytics_call(
                            frame,
                            infer_kwargs=infer_kwargs,
                            enable_tracking=enable_tracking,
                            tracker=tracker,
                            visual_prompts=visual_prompts,
                            vp_predictor=vp_predictor,
                            persist_tracker=True,
                        )
                        if isinstance(results, (list, tuple)) and results:
                            res_obj = results[0]
                            annotations = self.extract_yolo_results(
                                res_obj,
                                save_bbox=self._should_save_yolo_bbox(
                                    res_obj, save_pose_bbox
                                ),
                                kpt_conf=kpt_conf,
                            )
                            cls_flags, cls_other = (
                                self._extract_classification_metadata(res_obj)
                            )
                    except Exception as exc:
                        frame_failed = True
                        last_error = str(exc)
                        logger.error(
                            "YOLO inference failed at frame %s: %s",
                            frame_index,
                            exc,
                            exc_info=True,
                        )
                        if isinstance(exc, (MemoryError, ValueError, TypeError)):
                            fatal_error = last_error
                        annotations = []

                    _write_annotated_frame(frame, res_obj)
                    # Only mark the frame as processed when inference succeeded so
                    # skip_existing=True resumes retry failed frames instead of skipping them.
                    if not frame_failed:
                        save_kwargs = {"frame_index": frame_index}
                        if cls_flags is not None:
                            save_kwargs["flags"] = cls_flags
                        if cls_other is not None:
                            save_kwargs["other_data"] = cls_other
                        self.save_yolo_to_labelme(
                            annotations,
                            frame_shape,
                            output_directory,
                            **save_kwargs,
                        )
                        processed_ok += 1
                        consecutive_failures = 0
                        last_inferred_frame = int(frame_index)
                    else:
                        failed_frames += 1
                        consecutive_failures += 1
                        if consecutive_failures >= 5 and processed_ok == 0:
                            fatal_error = last_error
                    self.frame_count += 1
                    processed_steps += 1
                    self._invoke_progress_callback(
                        progress_callback,
                        processed_steps,
                        total_steps,
                        context="YOLO frame inference",
                    )

                if step > 1:
                    for _ in range(step - 1):
                        frame_index += 1
                        if end_frame is not None and frame_index > int(end_frame):
                            break
                        if should_stop():
                            stopped = True
                            break
                        ok = cap.grab()
                        if not ok:
                            break
                    if stopped:
                        break
                frame_index += 1

            if pending_batch and not stopped and fatal_error is None:
                _flush_batch(pending_batch)
            completed_cleanly = (fatal_error is None) and not (
                failed_frames > 0 and processed_ok == 0 and skipped_frames == 0
            )
        finally:
            cap.release()
            self.reset_tracker(clear_callbacks=True)
            self._finalize_annotated_video(
                writer,
                tmp_video_path,
                video_out_path,
                completed_cleanly=completed_cleanly,
                stopped=stopped,
            )

        elapsed = max(0.0, time.monotonic() - started_mono)
        self.last_run_summary = {
            "processed_frames": int(processed_ok),
            "skipped_frames": int(skipped_frames),
            "failed_frames": int(failed_frames),
            "total_detections": int(self.detection_count),
            "stopped": bool(stopped),
            "task": self._effective_yolo_task() or "detect",
            "elapsed_sec": elapsed,
            "last_error": last_error,
        }

        if fatal_error is not None or (
            failed_frames > 0 and processed_ok == 0 and skipped_frames == 0
        ):
            return f"Error: YOLO inference failed ({last_error or 'unknown error'})"
        if stopped:
            return f"Stopped#{self.frame_count}"
        return f"Done#{self.frame_count}"

    @staticmethod
    def _legacy_labelme_json_path(output_dir: Path, *, frame_index: int) -> Path:
        return output_dir / f"{int(frame_index):09d}.json"

    @classmethod
    def _frame_has_existing_output(cls, output_dir: Path, *, frame_index: int) -> bool:
        # Support both the current "<folder>_000000123.json" and the legacy "000000123.json".
        candidates = (
            cls._labelme_json_path(output_dir, frame_index=int(frame_index)),
            cls._legacy_labelme_json_path(output_dir, frame_index=int(frame_index)),
        )
        for path in candidates:
            try:
                if path.exists() and path.stat().st_size > 0:
                    return True
            except Exception:
                continue
        return False

    def _frame_has_existing_store_record(
        self, output_dir: Path, *, frame_index: int
    ) -> bool:
        store = AnnotationStore.for_frame_path(
            self._labelme_json_path(output_dir, frame_index=int(frame_index))
        )
        try:
            return store.has_frame_fast(int(frame_index))
        except Exception:
            return False

    def _load_prompt_shapes(
        self,
        output_directory: Path,
        *,
        frame_index: int,
    ) -> List[Dict[str, object]]:
        return load_dino_kpseg_prompt_shapes(
            output_directory,
            frame_index=int(frame_index),
            labelme_json_path=self._labelme_json_path,
            legacy_labelme_json_path=self._legacy_labelme_json_path,
        )

    def _instance_masks_from_shapes(
        self,
        shapes: Sequence[Dict[str, object]],
        *,
        frame_hw: Tuple[int, int],
    ) -> List[Tuple[int, np.ndarray]]:
        return instance_masks_from_shapes(
            shapes,
            frame_hw=(int(frame_hw[0]), int(frame_hw[1])),
            pose_schema=getattr(self, "pose_schema", None),
            instance_label_to_gid=getattr(self, "_instance_label_to_gid", {}),
        )

    def extract_dino_kpseg_results(
        self,
        frame_bgr: np.ndarray,
        *,
        bboxes: Optional[np.ndarray] = None,
        instance_masks: Optional[Sequence[Tuple[int, np.ndarray]]] = None,
        instance_ids: Optional[Sequence[object]] = None,
    ) -> list:
        return extract_dino_kpseg_results(
            frame_bgr=frame_bgr,
            model=self.model,
            model_type=self.model_type,
            keypoint_names=self.keypoint_names,
            inference_config=getattr(self, "_dino_kpseg_inference_config", {}),
            bboxes=bboxes,
            instance_masks=instance_masks,
            instance_ids=instance_ids,
            shape_factory=Shape,
            log=logger,
        )

    @staticmethod
    def _extract_finite_track_ids(track_tensor: Any, num_instances: int) -> List[int]:
        fallback = list(range(num_instances))
        if track_tensor is None or num_instances <= 0:
            return fallback
        try:
            raw = (
                track_tensor.cpu().tolist()
                if hasattr(track_tensor, "cpu")
                else track_tensor
            )
            if not isinstance(raw, list):
                raw = [raw]
            if len(raw) != num_instances:
                return fallback
            out: List[int] = []
            for idx, val in enumerate(raw):
                fval = float(val)
                out.append(int(round(fval)) if math.isfinite(fval) else idx)
            return out
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug(
                "Failed extracting YOLO track IDs; using sequential group IDs: %s",
                exc,
                exc_info=True,
            )
            return fallback

    def _extract_obb_results(
        self,
        obb_obj: Any,
        *,
        names: Any,
        resolve_class_name,
    ) -> List[Shape]:
        annotations: List[Shape] = []
        corners_tensor = getattr(obb_obj, "xyxyxyxy", None)
        if corners_tensor is None:
            return annotations
        try:
            corners_list = (
                corners_tensor.cpu().tolist()
                if hasattr(corners_tensor, "cpu")
                else list(corners_tensor)
            )
        except Exception:
            return annotations
        if not isinstance(corners_list, list) or not corners_list:
            return annotations

        num_instances = len(corners_list)
        xywhr_tensor = getattr(obb_obj, "xywhr", None)
        xywhr_list = None
        if xywhr_tensor is not None:
            try:
                raw_r = (
                    xywhr_tensor.cpu().tolist()
                    if hasattr(xywhr_tensor, "cpu")
                    else list(xywhr_tensor)
                )
                if isinstance(raw_r, list):
                    xywhr_list = raw_r
            except Exception:
                xywhr_list = None

        conf_tensor = getattr(obb_obj, "conf", None)
        conf_list = None
        if conf_tensor is not None:
            try:
                raw_c = (
                    conf_tensor.cpu().tolist()
                    if hasattr(conf_tensor, "cpu")
                    else list(conf_tensor)
                )
                conf_list = raw_c if isinstance(raw_c, list) else [raw_c]
            except Exception:
                conf_list = None

        cls_ids: List[int] = []
        cls_tensor = getattr(obb_obj, "cls", None)
        if cls_tensor is not None:
            try:
                raw_cls = (
                    cls_tensor.int().cpu().tolist()
                    if hasattr(cls_tensor, "cpu")
                    else list(cls_tensor)
                )
                cls_ids = (
                    [int(c) for c in raw_cls]
                    if isinstance(raw_cls, list)
                    else [int(raw_cls)]
                )
            except Exception:
                cls_ids = []

        group_ids = self._extract_finite_track_ids(
            getattr(obb_obj, "id", None), num_instances
        )
        class_names = [
            resolve_class_name(cls_ids[idx], names) if idx < len(cls_ids) else ""
            for idx in range(num_instances)
        ]
        class_name_counts = {k: class_names.count(k) for k in set(class_names) if k}

        for idx in range(num_instances):
            pts = corners_list[idx]
            if not isinstance(pts, (list, tuple)) or len(pts) < 4:
                continue
            clean_pts: List[List[float]] = []
            valid = True
            for pt in pts[:4]:
                if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                    valid = False
                    break
                px, py = float(pt[0]), float(pt[1])
                if not (math.isfinite(px) and math.isfinite(py)):
                    valid = False
                    break
                clean_pts.append([px, py])
            if not valid or len(clean_pts) < 4:
                continue
            group_id = int(group_ids[idx])
            class_name = class_names[idx] or "object"
            instance_label = class_name
            if class_names[idx] and class_name_counts.get(class_names[idx], 0) > 1:
                instance_label = f"{class_names[idx]}_{group_id}"
            obb_shape = Shape(
                class_name,
                shape_type="polygon",
                description=self.model_type,
                flags={},
                group_id=group_id,
                visible=True,
            )
            obb_shape.points = clean_pts
            obb_shape.other_data["instance_id"] = int(group_id)
            obb_shape.other_data["instance_label"] = instance_label
            obb_shape.other_data["obb"] = True
            if conf_list is not None and idx < len(conf_list):
                cval = float(conf_list[idx])
                if math.isfinite(cval):
                    obb_shape.other_data["score"] = cval
            if xywhr_list is not None and idx < len(xywhr_list):
                row = xywhr_list[idx]
                if isinstance(row, (list, tuple)) and len(row) >= 5:
                    vals = [float(v) for v in row[:5]]
                    if all(math.isfinite(v) for v in vals):
                        obb_shape.other_data["obb_xywhr"] = vals
                        obb_shape.other_data["angle_rad"] = vals[4]
            annotations.append(obb_shape)

        self.detection_count = int(getattr(self, "detection_count", 0)) + len(
            annotations
        )
        return annotations

    def extract_yolo_results(
        self,
        detection_result,
        save_bbox: bool = False,
        save_track: bool = False,
        *,
        kpt_conf: Optional[float] = None,
    ) -> list:
        """
        Extracts YOLO results from a single detection result, returning a list of Shape objects.

        Supports Detection (``boxes``), Instance Segmentation (``masks``), Pose Estimation
        (``keypoints``), and Oriented Bounding Boxes (``obb``).
        """
        annotations: List[Shape] = []
        eff_kpt_conf = (
            float(kpt_conf) if kpt_conf is not None else getattr(self, "kpt_conf", None)
        )

        def _resolve_class_name(cls_id: int, names_obj: object) -> str:
            prompt_names = getattr(self, "prompt_class_names", None)
            if isinstance(prompt_names, list) and 0 <= int(cls_id) < len(prompt_names):
                name = str(prompt_names[int(cls_id)]).strip()
                if name:
                    return name
            if isinstance(names_obj, dict):
                return str(
                    names_obj.get(int(cls_id), names_obj.get(str(int(cls_id)), cls_id))
                )
            if isinstance(names_obj, (list, tuple)) and 0 <= int(cls_id) < len(
                names_obj
            ):
                return str(names_obj[int(cls_id)])
            return str(cls_id)

        names = getattr(detection_result, "names", {}) or {}
        boxes_obj = getattr(detection_result, "boxes", None)
        obb_obj = getattr(detection_result, "obb", None)
        if boxes_obj is None and obb_obj is not None:
            return self._extract_obb_results(
                obb_obj, names=names, resolve_class_name=_resolve_class_name
            )

        def _safe_tolist(obj: Any) -> Any:
            if obj is None:
                return None
            val = obj.detach() if hasattr(obj, "detach") else obj
            val = val.cpu() if hasattr(val, "cpu") else val
            if hasattr(val, "tolist"):
                return val.tolist()
            return list(val)

        boxes_xywh = (
            _safe_tolist(getattr(boxes_obj, "xywh", None))
            if boxes_obj is not None
            else []
        )
        boxes_xywh_list = boxes_xywh if isinstance(boxes_xywh, list) else None
        boxes_conf = getattr(boxes_obj, "conf", None) if boxes_obj is not None else None
        boxes_conf_list = None
        if boxes_conf is not None:
            try:
                raw_conf = _safe_tolist(boxes_conf)
                if isinstance(raw_conf, list):
                    boxes_conf_list = raw_conf
                else:
                    boxes_conf_list = [raw_conf]
            except Exception:
                boxes_conf_list = None

        keypoints = getattr(detection_result, "keypoints", None)
        kpts_xy = getattr(keypoints, "xy", None) if keypoints is not None else None
        kpts_conf = getattr(keypoints, "conf", None) if keypoints is not None else None

        num_instances = 0
        try:
            num_instances = (
                len(boxes_xywh_list)
                if boxes_xywh_list is not None
                else int(len(boxes_xywh))
            )
        except Exception:
            num_instances = 0
        if num_instances == 0 and kpts_xy is not None:
            try:
                shape_k = getattr(kpts_xy, "shape", None)
                if shape_k is not None and len(shape_k) >= 2 and int(shape_k[1]) > 0:
                    num_instances = int(shape_k[0])
            except Exception:
                num_instances = 0

        group_ids: List[int] = self._extract_finite_track_ids(
            getattr(boxes_obj, "id", None) if boxes_obj is not None else None,
            num_instances,
        )

        masks = getattr(detection_result, "masks", None)
        cls_ids: List[int] = []
        if boxes_obj is not None:
            cls_tensor = getattr(boxes_obj, "cls", None)
            if cls_tensor is not None:
                try:
                    raw_cls = cls_tensor.int().cpu().tolist()
                    if isinstance(raw_cls, list):
                        cls_ids = [int(c) for c in raw_cls]
                    else:
                        cls_ids = [int(raw_cls)]
                except Exception:
                    cls_ids = []
            if not cls_ids:
                try:
                    cls_ids = [int(box.cls) for box in boxes_obj]
                except Exception:
                    cls_ids = []
        class_names: List[str] = []
        for idx in range(num_instances):
            name = ""
            if idx < len(cls_ids):
                name = _resolve_class_name(cls_ids[idx], names)
            class_names.append(name)
        class_name_counts = {k: class_names.count(k) for k in set(class_names) if k}

        # Process each detection instance (bbox/mask/keypoints share the same index).
        for idx in range(num_instances):
            group_id = int(group_ids[idx])
            class_name = class_names[idx] if idx < len(class_names) else ""
            safe_label = class_name or "object"
            instance_label = safe_label
            if class_name and class_name_counts.get(class_name, 0) > 1:
                instance_label = f"{class_name}_{group_id}"

            if kpts_xy is not None:
                try:
                    xy_row = _safe_tolist(kpts_xy[idx]) or []
                except Exception:
                    xy_row = []
                conf_row = None
                if kpts_conf is not None:
                    try:
                        conf_row = _safe_tolist(kpts_conf[idx])
                    except Exception:
                        conf_row = None

                for kpt_id, kpt in enumerate(xy_row):
                    if not isinstance(kpt, (list, tuple)) or len(kpt) < 2:
                        continue
                    kx, ky = float(kpt[0]), float(kpt[1])
                    if not (math.isfinite(kx) and math.isfinite(ky)):
                        continue
                    conf_val = (
                        float(conf_row[kpt_id])
                        if conf_row is not None and kpt_id < len(conf_row)
                        else None
                    )
                    if conf_val is not None and not math.isfinite(conf_val):
                        if eff_kpt_conf is not None:
                            continue
                        conf_val = None
                    # Ultralytics encodes undetected keypoints as (0.0, 0.0) with conf == 0.0.
                    # Do not emit them as visible keypoints at the image origin.
                    if (
                        kx == 0.0
                        and ky == 0.0
                        and (conf_val is None or conf_val <= 0.0)
                    ):
                        continue
                    if (
                        eff_kpt_conf is not None
                        and conf_val is not None
                        and conf_val < float(eff_kpt_conf)
                    ):
                        continue
                    if self.keypoint_names and kpt_id < len(self.keypoint_names):
                        kpt_label = str(self.keypoint_names[kpt_id])
                    else:
                        kpt_label = str(kpt_id)
                    keypoint_shape = Shape(
                        kpt_label,
                        shape_type="point",
                        description=self.model_type,
                        flags={},
                        group_id=group_id,
                    )
                    keypoint_shape.points = [[kx, ky]]
                    if conf_val is not None:
                        keypoint_shape.other_data["score"] = conf_val
                    keypoint_shape.other_data["instance_id"] = int(group_id)
                    keypoint_shape.other_data["instance_label"] = instance_label
                    if class_name:
                        keypoint_shape.other_data["class_name"] = class_name
                    annotations.append(keypoint_shape)

            box_coords = None
            if boxes_xywh_list is not None and idx < len(boxes_xywh_list):
                box_coords = boxes_xywh_list[idx]
            elif boxes_xywh is not None and idx < len(boxes_xywh):
                box_coords = boxes_xywh[idx].tolist()

            if save_bbox and box_coords is not None:
                x, y, w, h = [float(v) for v in box_coords[:4]]
                if all(math.isfinite(v) for v in (x, y, w, h)):
                    x1, y1 = x - w / 2, y - h / 2
                    x2, y2 = x + w / 2, y + h / 2
                    bbox_shape = Shape(
                        safe_label,
                        shape_type="rectangle",
                        description=self.model_type,
                        flags={},
                        group_id=group_id,
                    )
                    bbox_shape.points = [[x1, y1], [x2, y2]]
                    bbox_shape.other_data["instance_id"] = int(group_id)
                    bbox_shape.other_data["instance_label"] = instance_label
                    if boxes_conf_list is not None and idx < len(boxes_conf_list):
                        bbox_shape.other_data["score"] = float(boxes_conf_list[idx])
                    annotations.append(bbox_shape)

            if save_track and box_coords is not None:
                x, y, w, h = [float(v) for v in box_coords[:4]]
                if math.isfinite(x) and math.isfinite(y):
                    track_key = str(group_id)
                    track = self.track_history[track_key]
                    track.append((x, y))
                    if len(track) > 30:
                        track.pop(0)
                    if len(track) > 1:
                        shape_track = Shape(
                            f"track_{track_key}",
                            shape_type="linestrip",
                            description=self.model_type,
                            flags={},
                            group_id=group_id,
                            visible=True,
                        )
                        shape_track.points = np.array(track).tolist()
                        shape_track.other_data["instance_id"] = int(group_id)
                        shape_track.other_data["instance_label"] = instance_label
                        annotations.append(shape_track)

            if masks is not None:
                try:
                    mask = masks[idx]
                except Exception:
                    mask = None
                if mask is not None:
                    try:
                        import cv2

                        raw_xy = [
                            poly
                            for poly in (getattr(mask, "xy", None) or [])
                            if poly is not None and len(poly) > 0
                        ]
                        polygons = simplify_polygons(raw_xy)
                        emitted_any = False
                        for poly_idx, polygon in enumerate(polygons):
                            contour_points = polygon.tolist()
                            if len(contour_points) <= 2 and poly_idx < len(raw_xy):
                                # Small masks can collapse below 3 vertices after approxPolyDP;
                                # fall back to the unsimplified contour before dropping.
                                raw_pts = np.asarray(raw_xy[poly_idx], dtype=np.float32)
                                if raw_pts.ndim == 2 and len(raw_pts) >= 3:
                                    contour_points = raw_pts.tolist()
                            if len(contour_points) <= 2:
                                continue
                            area = float(
                                cv2.contourArea(
                                    np.asarray(contour_points, dtype=np.float32)
                                )
                            )
                            if not math.isfinite(area) or area <= 0.0:
                                continue
                            segmentation_shape = Shape(
                                safe_label,
                                shape_type="polygon",
                                description=self.model_type,
                                flags={},
                                group_id=group_id,
                                visible=True,
                            )
                            segmentation_shape.points = contour_points
                            segmentation_shape.other_data["instance_id"] = int(group_id)
                            segmentation_shape.other_data["instance_label"] = (
                                instance_label
                            )
                            if boxes_conf_list is not None and idx < len(
                                boxes_conf_list
                            ):
                                segmentation_shape.other_data["score"] = float(
                                    boxes_conf_list[idx]
                                )
                            annotations.append(segmentation_shape)
                            emitted_any = True
                        if not emitted_any and box_coords is not None and not save_bbox:
                            # Preserve detection via bbox fallback when mask contour was degenerate.
                            x, y, w, h = [float(v) for v in box_coords[:4]]
                            if (
                                all(math.isfinite(v) for v in (x, y, w, h))
                                and w > 0
                                and h > 0
                            ):
                                fb_shape = Shape(
                                    safe_label,
                                    shape_type="rectangle",
                                    description=self.model_type,
                                    flags={},
                                    group_id=group_id,
                                )
                                fb_shape.points = [
                                    [x - w / 2, y - h / 2],
                                    [x + w / 2, y + h / 2],
                                ]
                                fb_shape.other_data["instance_id"] = int(group_id)
                                fb_shape.other_data["instance_label"] = instance_label
                                if boxes_conf_list is not None and idx < len(
                                    boxes_conf_list
                                ):
                                    fb_shape.other_data["score"] = float(
                                        boxes_conf_list[idx]
                                    )
                                annotations.append(fb_shape)
                    except Exception as exc:
                        logger.error("Error processing mask: %s", exc)

        self.detection_count = int(getattr(self, "detection_count", 0)) + int(
            num_instances
        )
        return annotations

    @staticmethod
    def _labelme_json_path(output_dir: Path, *, frame_index: int) -> Path:
        return output_dir / f"{output_dir.name}_{int(frame_index):09d}.json"

    def save_yolo_to_labelme(
        self,
        annotations: list,
        frame_shape: tuple,
        output_dir: Path,
        *,
        frame_index: Optional[int] = None,
        image_path: str = "",
        flags: Optional[Dict[str, Any]] = None,
        other_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Append YOLO annotations to the per-folder annotation store, and (optionally) write a LabelMe JSON file.

        Args:
            annotations (list): List of Shape objects.
            frame_shape (tuple): Tuple containing (height, width, channels).
            output_dir (Path): Output directory where JSON will be saved.
        """
        height, width, _ = frame_shape
        if frame_index is None:
            frame_index = int(self.frame_count)
        output_path = self._labelme_json_path(output_dir, frame_index=int(frame_index))
        save_labels(
            filename=str(output_path),
            imagePath=str(image_path or ""),
            label_list=annotations,
            height=height,
            width=width,
            save_image_to_json=False,
            flags=flags,
            otherData=other_data,
            persist_json=bool(getattr(self, "persist_json", False)),
        )
        # `frame_count` is a processed-frame counter; the JSON file encodes the
        # actual frame index for the progress watcher / resume logic.


if __name__ == "__main__":
    video_path = str(Path.home() / "Downloads" / "people-detection.mp4")
    processor = InferenceProcessor("yolo11n-seg.pt", model_type="yolo")
    result_message = processor.run_inference(video_path)
    logger.info(result_message)
