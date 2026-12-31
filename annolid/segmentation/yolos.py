from collections import defaultdict
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

import numpy as np
import yaml

if TYPE_CHECKING:  # pragma: no cover
    pass  # type: ignore

from annolid.annotation.pose_schema import PoseSchema
from annolid.segmentation.dino_kpseg.inference_bridge import (
    sanitize_inference_config as sanitize_dino_kpseg_inference_config,
)
from annolid.segmentation.yolo_result_extractors import YoloResultExtractionMixin
from annolid.segmentation.yolo_video_runner import YoloVideoRunnerMixin
from annolid.utils.annotation_store import AnnotationStore
from annolid.utils.logger import logger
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

__all__ = [
    "InferenceProcessor",
    "YoloResultExtractionMixin",
    "YoloVideoRunnerMixin",
]

_IMAGE_FILE_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)


class InferenceProcessor(YoloVideoRunnerMixin, YoloResultExtractionMixin):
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
        from annolid.utils.video_probe import seek_capture_frame

        return seek_capture_frame(cap, target_frame)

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
        from annolid.utils.video_probe import probe_video_metadata

        meta = probe_video_metadata(str(source))
        return int(meta.frame_count) if meta is not None else 0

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
