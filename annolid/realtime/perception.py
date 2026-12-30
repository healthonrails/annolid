from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import signal
import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, AsyncIterator, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from annolid.realtime.config import Config
from annolid.realtime.protocol import (
    ColorSpaceConverter,
    DetectionResult,
    FrameSource,
    NetworkProtocolHandler,
    RecordingState,
    RecordingStateManager,
    _load_ffpyplayer_pic,
)
from annolid.realtime.publisher import DetectionPublisher
from annolid.realtime.recorder import DetectionSegmentRecorder, PerformanceMetrics
from annolid.realtime.sources import (
    AsyncRemoteVideoPlayer,
    CameraSource,
    HybridVideoSource,
    SourceState,
    redact_stream_url_credentials,
)
from annolid.utils.logger import logger
from annolid.yolo import (
    build_ultralytics_infer_kwargs,
    configure_ultralytics_cache,
    import_ultralytics_symbol,
    infer_yolo_task,
    is_exported_yolo_model,
    reset_ultralytics_tracker,
    resolve_keypoint_names_from_mapping,
    resolve_weight_path,
    unpad_and_resize_mask,
    validate_yolo_weight_source,
)

if TYPE_CHECKING:
    from ultralytics import YOLO
    from ultralytics.engine.results import Masks

    from annolid.realtime.mediapipe_engine import MediaPipeEngine


def _load_ultralytics_yolo_class():
    return import_ultralytics_symbol("YOLO", purpose="realtime YOLO inference")


class PerceptionProcess:
    """Main perception process orchestrator with recording state management."""

    def __init__(self, config: Config):
        self.config = config
        self.model: Optional[Union["YOLO", "MediaPipeEngine"]] = None
        self.class_names: Optional[Union[Dict[int, str], List[str]]] = None
        self.keypoint_labels: Optional[List[str]] = None

        inferred_task = (
            None
            if self.config.viewer_only
            else infer_yolo_task(str(self.config.model_base_name))
        )
        if not self.config.viewer_only and inferred_task == "pose":
            self.config.enable_pose = True

        if self.config.enable_pose and self.config.enable_segmentation:
            logger.info(
                "Pose mode detected; disabling segmentation processing for compatibility."
            )
            self.config.enable_segmentation = False

        self.recording_manager = RecordingStateManager(config)
        self.video_source = HybridVideoSource(config, self.recording_manager)
        self.metrics = PerformanceMetrics()
        self.segment_recorder = DetectionSegmentRecorder(config)
        self.publisher = DetectionPublisher(
            config.publisher_address,
            camera_id=str(getattr(config, "camera_id", "") or "camera0"),
        )
        self.running = True
        self._shutdown_event = asyncio.Event()
        self._shutdown_complete = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._resolved_model_path: str = ""
        self._was_paused_or_disconnected: bool = False
        self._frame_index = 0

        self.recording_manager.add_state_change_callback(
            self._on_recording_state_change
        )

    def _resolve_class_name(self, class_id: int) -> str:
        from annolid.yolo import resolve_yolo_class_name

        return resolve_yolo_class_name(
            self.class_names, class_id, default=str(class_id)
        )

    def _matches_target_behavior(self, class_name: str) -> bool:
        target_behaviors = self.config.target_behaviors or []
        if not target_behaviors or "*" in target_behaviors:
            return True
        lowered = str(class_name or "").strip().lower()
        return any(
            str(target or "").strip().lower() == lowered for target in target_behaviors
        )

    async def _sleep_or_stop(self, duration: float) -> None:
        if duration <= 0 or not self.running or self._shutdown_event.is_set():
            return
        try:
            await asyncio.wait_for(self._shutdown_event.wait(), timeout=duration)
        except asyncio.TimeoutError:
            pass

    def _extract_keypoint_labels(self, model: "YOLO") -> Optional[List[str]]:
        """Attempt to extract keypoint labels from the loaded YOLO model."""
        try:
            overrides = getattr(model, "overrides", None)
            if isinstance(overrides, dict):
                for key in ("kpt_names", "kpt_labels", "kpt_label"):
                    labels = resolve_keypoint_names_from_mapping(overrides.get(key))
                    if labels:
                        return labels

            candidate_attrs = ("kpt_names", "kpt_labels", "kpt_label", "names_kpt")
            for container in (
                model,
                getattr(model, "model", None),
                getattr(getattr(model, "model", None), "model", None),
            ):
                if container is None:
                    continue
                for attr in candidate_attrs:
                    labels = resolve_keypoint_names_from_mapping(
                        getattr(container, attr, None)
                    )
                    if labels:
                        return labels
        except Exception as exc:
            logger.debug("Unable to extract keypoint labels: %s", exc)

        return None

    async def _on_recording_state_change(
        self, old_state: RecordingState, new_state: RecordingState
    ) -> None:
        """Handle recording state changes."""
        state_info = self.recording_manager.get_state_info()
        logger.info(
            "Recording state: %s -> %s (Processing: %s)",
            old_state.name,
            new_state.name,
            "ENABLED" if state_info["should_process"] else "DISABLED",
        )

        await self.publisher.publish_status(
            {
                "event": "recording_state_change",
                "old_state": old_state.name,
                "new_state": new_state.name,
                "should_process": state_info["should_process"],
                "timestamp": time.time(),
            }
        )

    @asynccontextmanager
    async def _model_context(self) -> AsyncIterator[Union["YOLO", "MediaPipeEngine"]]:
        """Context manager for perception model."""
        model = None
        try:
            model_ref = str(self.config.model_base_name)
            if "mediapipe" in model_ref.lower():
                from annolid.realtime.mediapipe_engine import MediaPipeEngine

                if not MediaPipeEngine.is_installed():
                    raise ImportError(
                        "MediaPipe is not installed. Install it explicitly with "
                        "`pip install mediapipe` before using a MediaPipe realtime model."
                    )

                logger.info("Loading MediaPipe engine: %s", model_ref)
                model = await asyncio.to_thread(
                    MediaPipeEngine,
                    model_ref,
                    confidence_threshold=self.config.confidence_threshold,
                )
                self.class_names = list(model.names.values())
                self.keypoint_labels = model.landmark_names
                self.config.enable_pose = True
                yield model
            else:
                YOLO = _load_ultralytics_yolo_class()
                validate_yolo_weight_source(model_ref)
                model_ref = str(resolve_weight_path(model_ref))
                validate_yolo_weight_source(model_ref)
                self._resolved_model_path = model_ref
                logger.info("Loading YOLO model: %s", model_ref)
                model = await asyncio.to_thread(YOLO, model_ref)
                # Avoid accessing `model.names` eagerly on non-.pt exports (ONNX/OpenVINO/TRT/CoreML),
                # which otherwise instantiates a throwaway AutoBackend and loads the engine twice.
                if not is_exported_yolo_model(model_ref):
                    self.class_names = getattr(model, "names", None)
                else:
                    self.class_names = None
                model_task = str(getattr(model, "task", "") or "").strip().lower()
                if model_task == "pose":
                    self.config.enable_pose = True
                    if self.config.enable_segmentation:
                        self.config.enable_segmentation = False
                elif model_task in {"detect", "obb", "classify"}:
                    self.config.enable_segmentation = False
                keypoint_labels = self._extract_keypoint_labels(model)
                if keypoint_labels:
                    if not self.config.enable_pose:
                        logger.info("Pose metadata detected; enabling pose processing.")
                    self.config.enable_pose = True
                    self.keypoint_labels = keypoint_labels
                    if self.config.enable_segmentation:
                        logger.info(
                            "Disabling segmentation because pose keypoints are present."
                        )
                        self.config.enable_segmentation = False
                logger.info("YOLO model loaded successfully")
                yield model
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
        finally:
            if model is not None:
                with contextlib.suppress(Exception):
                    reset_ultralytics_tracker(model, clear_callbacks=True)
            if model is not None and hasattr(model, "close"):
                with contextlib.suppress(Exception):
                    model.close()
            logger.info("Model context closed")

    async def setup(self) -> None:
        """Setup the perception process without duplicating model loads."""
        logger.info("Setting up perception process...")
        with contextlib.suppress(RuntimeError):
            self._loop = asyncio.get_running_loop()

        if self._shutdown_event.is_set() or not self.running:
            return

        if not self.config.viewer_only:
            model_ref = str(self.config.model_base_name or "").strip()
            if "mediapipe" not in model_ref.lower():
                configure_ultralytics_cache()
                # Validate dependency availability upfront without double-loading weights.
                _load_ultralytics_yolo_class()
        else:
            logger.info("Viewer-only mode enabled; skipping model setup.")

        if self._shutdown_event.is_set() or not self.running:
            return

        await self.publisher.bind()

        if self._shutdown_event.is_set() or not self.running:
            return

        # Keep process alive on startup failures so get_frame() can continue reconnection.
        await self.video_source.connect(raise_on_failure=False)
        logger.info("Setup complete")

    async def run(self) -> None:
        """Main processing loop with recording state awareness."""
        await self.setup()
        if not self.running or self._shutdown_event.is_set():
            return

        safe_fps = max(0.1, float(self.config.max_fps or 30.0))
        frame_interval = 1.0 / safe_fps
        if self.config.viewer_only:
            await self._run_viewer_only_loop(frame_interval)
            return

        async with self._model_context() as model:
            self.model = model

            while self.running and not self._shutdown_event.is_set():
                loop_mono = time.monotonic()
                loop_wall = time.time()

                try:
                    await self._publish_source_status_events()
                    frame_data = await self.video_source.get_frame()
                    await self._publish_source_status_events()
                    if not frame_data:
                        if (
                            not self._was_paused_or_disconnected
                            and self.model is not None
                        ):
                            with contextlib.suppress(Exception):
                                reset_ultralytics_tracker(
                                    self.model, clear_callbacks=False
                                )
                        self._was_paused_or_disconnected = True
                        await self._sleep_or_stop(0.1)
                        continue

                    frame, metadata = frame_data
                    metadata = dict(metadata or {})
                    metadata.setdefault("capture_timestamp", time.time())
                    metadata["frame_index"] = self._frame_index
                    metadata["camera_id"] = str(
                        getattr(self.config, "camera_id", "") or "camera0"
                    )

                    processing_active = self.recording_manager.should_process_frames()
                    if not processing_active:
                        if (
                            not self._was_paused_or_disconnected
                            and self.model is not None
                        ):
                            with contextlib.suppress(Exception):
                                reset_ultralytics_tracker(
                                    self.model, clear_callbacks=False
                                )
                        self._was_paused_or_disconnected = True
                        self.metrics.record_skipped_frame()
                        await self._sleep_or_stop(0.05)
                        continue
                    self._was_paused_or_disconnected = False

                    try:
                        infer_start = time.monotonic()
                        results = await self._run_inference(frame)
                        inference_time = max(0.0, time.monotonic() - infer_start)

                        (
                            detection_count,
                            matched_classes,
                        ) = await self._process_detections(results, loop_wall, metadata)
                        await asyncio.to_thread(
                            self.segment_recorder.update,
                            frame,
                            loop_mono,
                            matched_classes,
                            wall_timestamp=loop_wall,
                        )
                        completed_segments = (
                            self.segment_recorder.pop_completed_segments()
                        )
                        for segment in completed_segments:
                            await self.publisher.publish_status(
                                {
                                    "event": "detection_segment_saved",
                                    "path": str(segment.get("path") or ""),
                                    "duration_sec": float(
                                        segment.get("duration_sec") or 0.0
                                    ),
                                    "labels": list(segment.get("labels") or []),
                                    "timestamp": float(
                                        segment.get("timestamp") or time.time()
                                    ),
                                }
                            )

                        self.metrics.record_frame(inference_time, detection_count)

                        annotated_frame = None
                        if (
                            self.config.visualize
                            or self.config.publish_annotated_frames
                        ):
                            annotated_frame = self._visualize_results(
                                results, frame, show_window=self.config.visualize
                            )

                        if self.metrics.should_report():
                            report = self.metrics.generate_report(
                                self.video_source.state.name,
                                self.recording_manager.state.name,
                            )
                            logger.info(f"Performance: {json.dumps(report)}")
                            await self.publisher.publish_status(
                                {
                                    "event": "performance_report",
                                    **report,
                                    "timestamp": time.time(),
                                }
                            )

                        if self.config.publish_frames:
                            frame_to_publish = (
                                annotated_frame
                                if (
                                    self.config.publish_annotated_frames
                                    and annotated_frame is not None
                                )
                                else frame
                            )
                        else:
                            frame_to_publish = None

                        await self.publisher.publish_frame(
                            frame_to_publish,
                            {
                                "frame_index": metadata["frame_index"],
                                "capture_timestamp": metadata.get("capture_timestamp"),
                                "camera_id": metadata.get("camera_id"),
                                "source": metadata.get("source"),
                                "recording_state": self.recording_manager.state.name,
                                "processing": processing_active,
                                "detection_count": detection_count,
                                "inference_ms": inference_time * 1000.0,
                            },
                            encoding=self.config.frame_encoding,
                            quality=self.config.frame_quality,
                        )
                    finally:
                        self._frame_index += 1

                except Exception as e:
                    logger.error(f"Processing error: {e}", exc_info=True)
                    self.metrics.record_error()

                elapsed = time.monotonic() - loop_mono
                await self._sleep_or_stop(max(0.0, frame_interval - elapsed))

    async def _run_viewer_only_loop(self, frame_interval: float) -> None:
        """Publish raw frames without loading or running a perception model."""
        while self.running and not self._shutdown_event.is_set():
            loop_mono = time.monotonic()
            try:
                await self._publish_source_status_events()
                frame_data = await self.video_source.get_frame()
                await self._publish_source_status_events()
                if not frame_data:
                    await self._sleep_or_stop(0.1)
                    continue

                frame, metadata = frame_data
                metadata = dict(metadata or {})
                metadata.setdefault("capture_timestamp", time.time())
                metadata["frame_index"] = self._frame_index
                metadata["camera_id"] = str(
                    getattr(self.config, "camera_id", "") or "camera0"
                )

                self.metrics.record_frame(0.0, 0)
                if self.metrics.should_report():
                    report = self.metrics.generate_report(
                        self.video_source.state.name,
                        self.recording_manager.state.name,
                    )
                    logger.info(f"Performance: {json.dumps(report)}")
                    await self.publisher.publish_status(
                        {
                            "event": "performance_report",
                            **report,
                            "timestamp": time.time(),
                        }
                    )

                if self.config.publish_frames:
                    await self.publisher.publish_frame(
                        frame,
                        {
                            "frame_index": metadata["frame_index"],
                            "capture_timestamp": metadata.get("capture_timestamp"),
                            "camera_id": metadata.get("camera_id"),
                            "source": metadata.get("source"),
                            "recording_state": self.recording_manager.state.name,
                            "processing": False,
                            "viewer_only": True,
                            "detection_count": 0,
                            "inference_ms": 0.0,
                        },
                        encoding=self.config.frame_encoding,
                        quality=self.config.frame_quality,
                    )
                self._frame_index += 1
            except Exception as e:
                logger.error(f"Viewer-only processing error: {e}", exc_info=True)
                self.metrics.record_error()

            elapsed = time.monotonic() - loop_mono
            await self._sleep_or_stop(max(0.0, frame_interval - elapsed))

    async def _publish_source_status_events(self) -> None:
        pop_fn = getattr(self.video_source, "pop_status_events", None)
        if not callable(pop_fn):
            return
        events = pop_fn()
        if not events:
            return
        for event in events:
            payload = dict(event or {})
            payload.setdefault("recording_state", self.recording_manager.state.name)
            await self.publisher.publish_status(payload)

    async def _run_inference(self, frame: np.ndarray):
        """Run YOLO or MediaPipe inference on frame."""
        try:
            is_mediapipe = (
                "mediapipe" in str(getattr(self.config, "model_base_name", "")).lower()
            )
            if is_mediapipe:
                results = await asyncio.to_thread(
                    self.model,
                    frame,
                    stream=False,
                    conf=self.config.confidence_threshold,
                    verbose=False,
                )
                return results[0]

            infer_kwargs = build_ultralytics_infer_kwargs(
                conf=self.config.confidence_threshold,
                iou=getattr(self.config, "iou_threshold", None),
                imgsz=getattr(self.config, "imgsz", None),
                device=getattr(self.config, "device", None),
                half=(True if bool(getattr(self.config, "half", False)) else None),
                is_coreml=str(getattr(self.config, "model_base_name", ""))
                .lower()
                .endswith(".mlpackage"),
                retina_masks=(
                    bool(getattr(self.config, "retina_masks", True))
                    if getattr(self.config, "enable_segmentation", False)
                    else None
                ),
                verbose=False,
                resolve_auto_device=True,
            )
            infer_kwargs["stream"] = False
            model_task = str(getattr(self.model, "task", "") or "").strip().lower()
            resolved_ref = str(
                getattr(self, "_resolved_model_path", "")
                or getattr(self.config, "model_base_name", "")
            ).lower()
            is_coreml_model = resolved_ref.endswith(".mlpackage")
            if is_coreml_model and infer_kwargs.get("half") is True:
                infer_kwargs.pop("half", None)
            can_track = (
                bool(getattr(self.config, "enable_tracking", False))
                and hasattr(self.model, "track")
                and model_task not in {"classify", "cls"}
                and not is_coreml_model
            )
            if can_track:
                track_kwargs = dict(infer_kwargs)
                track_kwargs["persist"] = True
                tracker_cfg = getattr(self.config, "tracker", None)
                if tracker_cfg:
                    track_kwargs["tracker"] = str(tracker_cfg).strip()
                results = await asyncio.to_thread(
                    self.model.track, frame, **track_kwargs
                )
            else:
                results = await asyncio.to_thread(self.model, frame, **infer_kwargs)
            res = results[0]
            if self.class_names is None:
                res_names = getattr(res, "names", None)
                if res_names:
                    self.class_names = res_names
            return res
        except Exception as e:
            logger.error(f"Inference error: {e}")
            raise

    def _encode_mask(
        self, masks_obj: "Masks", detection_index: int
    ) -> Optional[Dict[str, Any]]:
        """Encode a single mask from a Masks object based on configured strategy."""
        encoding_type = self.config.mask_encoding
        threshold = float(getattr(self.config, "mask_confidence_threshold", 0.5))

        try:
            if encoding_type == "polygon":
                xy_list = getattr(masks_obj, "xy", None)
                if xy_list is None or detection_index >= len(xy_list):
                    return None
                polygon_pixels = xy_list[detection_index]
                if polygon_pixels is None or len(polygon_pixels) < 3:
                    return None
                return {
                    "encoding": "polygon",
                    "points": polygon_pixels.tolist(),
                }

            if encoding_type == "rle":
                from pycocotools import mask as maskUtils

                masks_data = getattr(masks_obj, "data", None)
                if masks_data is None or (
                    hasattr(masks_data, "__len__")
                    and detection_index >= len(masks_data)
                ):
                    return None
                mask_tensor = masks_data[detection_index]
                raw_mask = (
                    mask_tensor.detach().cpu().numpy()
                    if hasattr(mask_tensor, "detach")
                    else (
                        mask_tensor.cpu().numpy()
                        if hasattr(mask_tensor, "cpu")
                        else np.asarray(mask_tensor)
                    )
                )
                target_shape = getattr(masks_obj, "orig_shape", None)
                if target_shape and raw_mask.shape[:2] != tuple(target_shape):
                    mask_bitmap = unpad_and_resize_mask(
                        raw_mask,
                        (int(target_shape[0]), int(target_shape[1])),
                        threshold=threshold,
                    )
                else:
                    mask_bitmap = (raw_mask > threshold).astype(np.uint8)
                mask_fortran = np.asfortranarray(mask_bitmap)
                rle = maskUtils.encode(mask_fortran)
                if isinstance(rle["counts"], bytes):
                    rle["counts"] = rle["counts"].decode("utf-8")

                return {
                    "encoding": "coco_rle",
                    "size": rle["size"],
                    "counts": rle["counts"],
                }

            if encoding_type == "bitmap":
                logger.warning(
                    "Bitmap encoding is not recommended for network transmission."
                )
                return None

            logger.warning(
                f"Unknown mask_encoding type: '{encoding_type}'. No mask will be sent."
            )
            return None

        except Exception as e:
            logger.error(f"Failed to encode mask with strategy '{encoding_type}': {e}")
            return None

    async def _process_detections(
        self, result, timestamp: float, metadata: Dict[str, Any]
    ) -> Tuple[int, List[str]]:
        """Process detection results and publish with mask, pose, OBB, and classification support."""
        from annolid.realtime.mediapipe_engine import MediaPipeResult

        if isinstance(result, MediaPipeResult):
            return await self._process_mediapipe_detections(result, timestamp, metadata)

        if self.class_names is None:
            res_names = getattr(result, "names", None)
            if res_names:
                self.class_names = res_names

        boxes = getattr(result, "boxes", None)
        obb = getattr(result, "obb", None)
        probs = getattr(result, "probs", None)

        if (boxes is None or len(boxes) == 0) and obb is not None and len(obb) > 0:
            detection_count = 0
            matched_classes: List[str] = []
            orig_shape = getattr(result, "orig_shape", None)
            orig_h = (
                float(orig_shape[0]) if orig_shape and len(orig_shape) >= 2 else 1.0
            )
            orig_w = (
                float(orig_shape[1]) if orig_shape and len(orig_shape) >= 2 else 1.0
            )
            for i in range(len(obb)):
                try:
                    class_id = int(obb.cls[i])
                    class_name = self._resolve_class_name(class_id)
                    if not self._matches_target_behavior(class_name):
                        continue
                    corners_raw = obb.xyxyxyxy[i]
                    corners = (
                        corners_raw.detach().cpu().numpy().tolist()
                        if hasattr(corners_raw, "detach")
                        else (
                            corners_raw.cpu().numpy().tolist()
                            if hasattr(corners_raw, "cpu")
                            else np.asarray(corners_raw).tolist()
                        )
                    )
                    xs = [float(p[0]) for p in corners]
                    ys = [float(p[1]) for p in corners]
                    bbox_px = [min(xs), min(ys), max(xs), max(ys)]
                    bbox_norm = [
                        max(0.0, min(1.0, bbox_px[0] / max(orig_w, 1.0))),
                        max(0.0, min(1.0, bbox_px[1] / max(orig_h, 1.0))),
                        max(0.0, min(1.0, bbox_px[2] / max(orig_w, 1.0))),
                        max(0.0, min(1.0, bbox_px[3] / max(orig_h, 1.0))),
                    ]
                    det_meta = dict(metadata or {})
                    obb_ids = getattr(obb, "id", None)
                    if obb_ids is not None and i < len(obb_ids):
                        try:
                            tid_val = float(obb_ids[i])
                            if np.isfinite(tid_val):
                                det_meta["track_id"] = int(tid_val)
                        except (TypeError, ValueError):
                            pass
                    if getattr(obb, "xywhr", None) is not None and i < len(obb.xywhr):
                        xywhr_item = obb.xywhr[i]
                        det_meta["obb_xywhr"] = (
                            xywhr_item.detach().cpu().numpy().tolist()
                            if hasattr(xywhr_item, "detach")
                            else (
                                xywhr_item.cpu().numpy().tolist()
                                if hasattr(xywhr_item, "cpu")
                                else np.asarray(xywhr_item).tolist()
                            )
                        )
                    detection = DetectionResult(
                        behavior=class_name,
                        confidence=float(obb.conf[i]),
                        bbox_normalized=bbox_norm,
                        timestamp=timestamp,
                        metadata=det_meta,
                        bbox_pixels=bbox_px,
                        mask_data={"encoding": "polygon", "points": corners},
                    )
                    await self.publisher.publish_detection(detection)
                    detection_count += 1
                    matched_classes.append(class_name)
                except Exception as e:
                    logger.error(f"OBB detection processing error: {e}", exc_info=True)
            return detection_count, matched_classes

        if (boxes is None or len(boxes) == 0) and probs is not None:
            try:
                top1_idx = int(getattr(probs, "top1"))
                top1_conf_raw = getattr(probs, "top1conf", 1.0)
                top1_conf = (
                    float(top1_conf_raw.item())
                    if hasattr(top1_conf_raw, "item")
                    else float(top1_conf_raw)
                )
                class_name = self._resolve_class_name(top1_idx)
                if top1_conf >= float(
                    getattr(self.config, "confidence_threshold", 0.0)
                ) and self._matches_target_behavior(class_name):
                    orig_shape = getattr(result, "orig_shape", None) or (
                        getattr(self.config, "frame_height", 480),
                        getattr(self.config, "frame_width", 640),
                    )
                    detection = DetectionResult(
                        behavior=class_name,
                        confidence=top1_conf,
                        bbox_normalized=[0.0, 0.0, 1.0, 1.0],
                        timestamp=timestamp,
                        metadata=dict(metadata or {}),
                        bbox_pixels=[
                            0.0,
                            0.0,
                            float(orig_shape[1]),
                            float(orig_shape[0]),
                        ],
                    )
                    await self.publisher.publish_detection(detection)
                    return 1, [class_name]
            except Exception as e:
                logger.error(
                    f"Classification detection processing error: {e}", exc_info=True
                )
            return 0, []

        if not boxes or len(boxes) == 0:
            return 0, []

        def _to_list(data):
            if data is None:
                return None
            processed = data
            if hasattr(processed, "cpu"):
                processed = processed.cpu()
            if hasattr(processed, "numpy"):
                processed = processed.numpy()
            if hasattr(processed, "tolist"):
                return processed.tolist()
            return list(processed)

        detection_count = 0
        matched_classes: List[str] = []
        boxes = result.boxes

        masks = (
            result.masks
            if self.config.enable_segmentation
            and hasattr(result, "masks")
            and result.masks is not None
            else None
        )
        keypoints_obj = (
            result.keypoints
            if hasattr(result, "keypoints") and result.keypoints is not None
            else None
        )

        for i in range(len(boxes)):
            try:
                class_id = int(boxes.cls[i])
                class_name = self._resolve_class_name(class_id)

                if not self._matches_target_behavior(class_name):
                    continue

                encoded_mask_data = None
                if masks:
                    encoded_mask_data = self._encode_mask(masks, i)

                keypoints_normalized = None
                keypoints_pixels = None
                keypoint_scores = None

                if keypoints_obj is not None:
                    keypoints_data_norm = getattr(keypoints_obj, "xyn", None)
                    if keypoints_data_norm is not None and i < len(keypoints_data_norm):
                        keypoints_normalized = _to_list(keypoints_data_norm[i])

                    keypoints_data_px = getattr(keypoints_obj, "xy", None)
                    if keypoints_data_px is not None and i < len(keypoints_data_px):
                        keypoints_pixels = _to_list(keypoints_data_px[i])

                    conf_data = getattr(keypoints_obj, "conf", None)
                    if conf_data is not None and i < len(conf_data):
                        keypoint_scores = _to_list(conf_data[i])

                keypoint_labels = (
                    self.keypoint_labels
                    if self.keypoint_labels
                    and (
                        keypoints_pixels is not None or keypoints_normalized is not None
                    )
                    else None
                )

                det_meta = dict(metadata or {})
                box_ids = getattr(boxes, "id", None)
                if box_ids is not None and i < len(box_ids):
                    try:
                        tid_val = float(box_ids[i])
                        if np.isfinite(tid_val):
                            det_meta["track_id"] = int(tid_val)
                    except (TypeError, ValueError):
                        pass

                detection = DetectionResult(
                    behavior=class_name,
                    confidence=float(boxes.conf[i]),
                    bbox_normalized=_to_list(boxes.xyxyn[i]),
                    timestamp=timestamp,
                    metadata=det_meta,
                    bbox_pixels=_to_list(boxes.xyxy[i]),
                    mask_data=encoded_mask_data,
                    keypoints_normalized=keypoints_normalized,
                    keypoints_pixels=keypoints_pixels,
                    keypoint_scores=keypoint_scores,
                    keypoint_labels=keypoint_labels,
                )

                await self.publisher.publish_detection(detection)
                detection_count += 1
                matched_classes.append(class_name)

            except Exception as e:
                logger.error(f"Detection processing error: {e}", exc_info=True)
        return detection_count, matched_classes

    async def _process_mediapipe_detections(
        self, result: Any, timestamp: float, metadata: Dict[str, Any]
    ) -> Tuple[int, List[str]]:
        """Process native MediaPipe detections."""
        detection_count = 0
        matched_classes: List[str] = []
        h, w = result.orig_img.shape[:2]

        for obj_norm_lms in result.norm_landmarks:
            try:
                if not obj_norm_lms:
                    continue
                xs = [p[0] for p in obj_norm_lms]
                ys = [p[1] for p in obj_norm_lms]
                bbox_norm = [min(xs), min(ys), max(xs), max(ys)]
                bbox_pixels = [
                    bbox_norm[0] * w,
                    bbox_norm[1] * h,
                    bbox_norm[2] * w,
                    bbox_norm[3] * h,
                ]

                if isinstance(self.class_names, list) and self.class_names:
                    class_name = str(self.class_names[0])
                elif isinstance(self.class_names, dict) and 0 in self.class_names:
                    class_name = str(self.class_names[0])
                else:
                    class_name = str(result.model_type)

                payload_metadata = dict(metadata or {})
                if result.distance_cm is not None:
                    payload_metadata["distance_cm"] = result.distance_cm
                if hasattr(result, "metadata") and result.metadata:
                    payload_metadata.update(result.metadata)

                detection = DetectionResult(
                    behavior=class_name,
                    confidence=0.9,
                    bbox_normalized=bbox_norm,
                    timestamp=timestamp,
                    metadata=payload_metadata,
                    bbox_pixels=bbox_pixels,
                    keypoints_normalized=obj_norm_lms,
                    keypoints_pixels=[[p[0] * w, p[1] * h, p[2]] for p in obj_norm_lms],
                    keypoint_labels=self.keypoint_labels,
                )
                await self.publisher.publish_detection(detection)
                detection_count += 1
                matched_classes.append(class_name)
            except Exception as e:
                logger.error(f"MediaPipe detection error: {e}")
        return detection_count, matched_classes

    def _visualize_results(
        self, result, frame: np.ndarray, show_window: bool = True
    ) -> np.ndarray:
        """Create an annotated frame and optionally display it locally."""
        try:
            if hasattr(result, "plot"):
                annotated_frame = result.plot()
                if not isinstance(annotated_frame, np.ndarray):
                    annotated_frame = cv2.cvtColor(
                        np.asarray(annotated_frame.convert("RGB")), cv2.COLOR_RGB2BGR
                    )
            else:
                annotated_frame = frame.copy()

            mask_threshold = float(
                getattr(self.config, "mask_confidence_threshold", 0.5)
            )
            if (
                self.config.enable_segmentation
                and hasattr(result, "masks")
                and result.masks is not None
                and getattr(result.masks, "data", None) is not None
                and getattr(result, "boxes", None) is not None
            ):
                masks_raw = result.masks.data
                if hasattr(masks_raw, "detach"):
                    masks_raw = masks_raw.detach()
                if hasattr(masks_raw, "cpu"):
                    masks_raw = masks_raw.cpu()
                masks = (
                    masks_raw.numpy()
                    if hasattr(masks_raw, "numpy")
                    else np.asarray(masks_raw)
                )
                boxes = result.boxes

                mask_overlay = np.zeros_like(annotated_frame)
                combined_mask = np.zeros(annotated_frame.shape[:2], dtype=bool)
                colors = [
                    (255, 0, 0),
                    (0, 255, 0),
                    (0, 0, 255),
                    (255, 255, 0),
                    (255, 0, 255),
                ]

                for i, mask in enumerate(masks):
                    if i < len(boxes):
                        class_id = int(boxes.cls[i])
                        class_name = self._resolve_class_name(class_id)
                        if self._matches_target_behavior(class_name):
                            color = colors[i % len(colors)]
                            mask_resized = unpad_and_resize_mask(
                                mask,
                                (annotated_frame.shape[0], annotated_frame.shape[1]),
                                interpolation=cv2.INTER_NEAREST,
                            )
                            mask_bool = mask_resized > mask_threshold
                            if np.any(mask_bool):
                                mask_overlay[mask_bool] = color
                                combined_mask |= mask_bool

                if np.any(combined_mask):
                    alpha = 0.3
                    blended = (
                        annotated_frame[combined_mask].astype(np.float32)
                        * (1.0 - alpha)
                        + mask_overlay[combined_mask].astype(np.float32) * alpha
                    )
                    annotated_frame[combined_mask] = np.clip(
                        np.rint(blended), 0, 255
                    ).astype(annotated_frame.dtype)

            fps_text = (
                f"FPS: {self.metrics.fps_history[-1]:.1f}"
                if self.metrics.fps_history
                else "FPS: N/A"
            )
            source_text = f"Source: {self.video_source.state.name}"
            recording_text = f"Recording: {self.recording_manager.state.name}"
            recording_color = (
                (0, 255, 0)
                if self.recording_manager.state == RecordingState.RECORDING
                else (0, 165, 255)
            )
            processing_text = (
                "PROCESSING"
                if self.recording_manager.should_process_frames()
                else "PAUSED"
            )
            processing_color = (
                (0, 255, 0)
                if self.recording_manager.should_process_frames()
                else (0, 0, 255)
            )

            cv2.putText(
                annotated_frame,
                fps_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                annotated_frame,
                source_text,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                annotated_frame,
                recording_text,
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                recording_color,
                2,
            )
            cv2.putText(
                annotated_frame,
                processing_text,
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                processing_color,
                2,
            )

            if (
                self.config.enable_segmentation
                and hasattr(result, "masks")
                and result.masks is not None
            ):
                seg_text = f"Masks: {len(result.masks.data)}"
                cv2.putText(
                    annotated_frame,
                    seg_text,
                    (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2,
                )

            if show_window:
                cv2.imshow("Perception System", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    self.running = False
                    self._shutdown_event.set()

            return annotated_frame

        except Exception as e:
            logger.error(f"Visualization error: {e}")
            return frame

    async def shutdown(self) -> None:
        """Graceful shutdown."""
        if self._shutdown_complete:
            return

        logger.info("Shutting down perception process...")
        self.running = False
        self._shutdown_event.set()

        cleanup_errors = []
        with contextlib.suppress(Exception):
            self.segment_recorder.close()
        completed_segments = []
        with contextlib.suppress(Exception):
            completed_segments = self.segment_recorder.pop_completed_segments()
        for segment in completed_segments:
            try:
                await self.publisher.publish_status(
                    {
                        "event": "detection_segment_saved",
                        "path": str(segment.get("path") or ""),
                        "duration_sec": float(segment.get("duration_sec") or 0.0),
                        "labels": list(segment.get("labels") or []),
                        "timestamp": float(segment.get("timestamp") or time.time()),
                    }
                )
            except Exception as e:
                logger.warning("Failed to publish final segment status: %s", e)
        try:
            await self.video_source.cleanup()
        except Exception as e:
            cleanup_errors.append(e)
            logger.error(f"Video source cleanup error: {e}", exc_info=True)
        try:
            await self.publisher.cleanup()
        except Exception as e:
            cleanup_errors.append(e)
            logger.error(f"Publisher cleanup error: {e}", exc_info=True)

        if self.config.visualize:
            try:
                import platform

                if platform.system() == "Darwin":
                    logger.debug(
                        "Skipping cv2.destroyAllWindows() on macOS to avoid crash."
                    )
                else:
                    cv2.destroyAllWindows()
            except (cv2.error, RuntimeError, OSError, AttributeError):
                logger.debug(
                    "Failed to close OpenCV visualization windows during shutdown",
                    exc_info=True,
                )

        if cleanup_errors:
            logger.error(
                "Shutdown completed with %d cleanup error(s).", len(cleanup_errors)
            )
        else:
            logger.info("Shutdown complete")
        self._shutdown_complete = True

    def request_stop(self) -> None:
        """Request a prompt stop from another thread without awaiting shutdown."""
        self.running = False
        loop = getattr(self, "_loop", None)
        if loop is not None and not loop.is_closed():
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            if running_loop is loop:
                self._shutdown_event.set()
            else:
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(self._shutdown_event.set)
                return
        self._shutdown_event.set()


def create_config_from_args(argv: Optional[List[str]] = None) -> Config:
    """Create configuration from command line arguments."""
    parser = argparse.ArgumentParser(
        description="Enhanced Computer Vision Perception System"
    )

    parser.add_argument(
        "--camera-index", type=str, default="0", help="Camera index or video file path"
    )
    parser.add_argument(
        "--camera-id",
        type=str,
        default="camera0",
        help="Logical camera identifier attached to published frames and events",
    )
    parser.add_argument(
        "--server-address", type=str, default="localhost", help="Remote server address"
    )
    parser.add_argument(
        "--server-port", type=int, default=5002, help="Remote server port"
    )
    parser.add_argument(
        "--model", type=str, default="yolo11n-seg.pt", help="YOLO model file name"
    )
    parser.add_argument(
        "--publisher",
        type=str,
        default="tcp://127.0.0.1:5555",
        help="ZeroMQ publisher address",
    )
    parser.add_argument(
        "--targets", type=str, nargs="+", default=["mouse"], help="Target class names"
    )
    parser.add_argument(
        "--confidence", type=float, default=0.25, help="Confidence threshold"
    )
    parser.add_argument("--device", type=str, default=None, help="Inference device")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference image size")
    parser.add_argument("--iou", type=float, default=None, help="NMS IoU threshold")
    parser.add_argument(
        "--half", action="store_true", help="Enable FP16 inference on CUDA"
    )
    parser.add_argument(
        "--retina-masks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use high-resolution retina masks for segmentation models.",
    )
    parser.add_argument(
        "--track", action="store_true", help="Enable Ultralytics realtime tracking"
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default=None,
        help="Tracker config for --track (e.g. botsort.yaml, bytetrack.yaml)",
    )
    parser.add_argument("--width", type=int, default=640, help="Frame width")
    parser.add_argument("--height", type=int, default=480, help="Frame height")
    parser.add_argument("--max-fps", type=float, default=30.0, help="Maximum FPS")
    parser.add_argument("--visualize", action="store_true", help="Enable visualization")
    parser.add_argument(
        "--viewer-only",
        action="store_true",
        help="Publish raw frames without loading a model or running inference.",
    )
    parser.add_argument(
        "--publish-annotated",
        action="store_true",
        help="Publish annotated frames instead of raw frames",
    )
    parser.add_argument(
        "--mask-encoding",
        type=str,
        choices=["rle", "polygon"],
        default="rle",
        help="Mask serialization format for published detections.",
    )
    parser.add_argument(
        "--continue-on-stop",
        action="store_true",
        help="Continue processing when recording stops (default: pause)",
    )
    parser.add_argument(
        "--recording-timeout",
        type=float,
        default=30.0,
        help="Timeout for recording state changes",
    )
    parser.add_argument(
        "--save-detection-segments",
        action="store_true",
        help="Save MP4 segments when target classes are detected.",
    )
    parser.add_argument(
        "--detection-segment-targets",
        type=str,
        nargs="+",
        default=["animal", "car", "person"],
        help="Target labels for segment recording (supports animal/car/person aliases).",
    )
    parser.add_argument(
        "--detection-segment-output-dir",
        type=str,
        default="",
        help="Directory for saved detection segments.",
    )
    parser.add_argument(
        "--detection-segment-prebuffer-sec",
        type=float,
        default=2.0,
        help="Seconds of video to include before first detection.",
    )
    parser.add_argument(
        "--detection-segment-postbuffer-sec",
        type=float,
        default=3.0,
        help="Seconds of video to keep after last detection.",
    )
    parser.add_argument(
        "--detection-segment-min-duration-sec",
        type=float,
        default=1.0,
        help="Minimum clip duration to keep on disk.",
    )
    parser.add_argument(
        "--detection-segment-max-duration-sec",
        type=float,
        default=120.0,
        help="Maximum clip duration before forced rollover.",
    )

    args = parser.parse_args(argv)

    camera_index: Union[int, str] = (
        int(args.camera_index) if args.camera_index.isdigit() else args.camera_index
    )

    inferred_task = None if args.viewer_only else infer_yolo_task(args.model)
    is_pose_model = inferred_task == "pose"

    return Config(
        camera_index=camera_index,
        camera_id=str(args.camera_id or "camera0").strip() or "camera0",
        server_address=args.server_address,
        server_port=args.server_port,
        model_base_name=args.model,
        publisher_address=args.publisher,
        target_behaviors=args.targets,
        confidence_threshold=args.confidence,
        iou_threshold=args.iou,
        device=args.device,
        imgsz=args.imgsz,
        half=bool(args.half),
        retina_masks=bool(getattr(args, "retina_masks", True)),
        enable_tracking=bool(args.track),
        tracker=args.tracker,
        frame_width=args.width,
        frame_height=args.height,
        max_fps=max(0.1, float(args.max_fps)),
        visualize=args.visualize,
        publish_annotated_frames=False if args.viewer_only else args.publish_annotated,
        viewer_only=bool(args.viewer_only),
        pause_on_recording_stop=not args.continue_on_stop,
        recording_state_timeout=args.recording_timeout,
        enable_segmentation=not is_pose_model,
        mask_encoding=str(args.mask_encoding or "rle"),
        enable_pose=is_pose_model,
        save_detection_segments=False
        if args.viewer_only
        else bool(args.save_detection_segments),
        detection_segment_targets=list(args.detection_segment_targets or []),
        detection_segment_output_dir=str(args.detection_segment_output_dir or ""),
        detection_segment_prebuffer_sec=max(
            0.0, float(args.detection_segment_prebuffer_sec)
        ),
        detection_segment_postbuffer_sec=max(
            0.0, float(args.detection_segment_postbuffer_sec)
        ),
        detection_segment_min_duration_sec=max(
            0.0, float(args.detection_segment_min_duration_sec)
        ),
        detection_segment_max_duration_sec=max(
            1.0, float(args.detection_segment_max_duration_sec)
        ),
    )


async def main() -> None:
    """Main entry point with enhanced error handling."""
    perception = None
    try:
        config = create_config_from_args()

        logger.info("Starting Enhanced Computer Vision Perception System")
        logger.info(
            "Recording behavior: %s",
            "Pause on stop" if config.pause_on_recording_stop else "Continue on stop",
        )

        perception = PerceptionProcess(config)

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, perception.request_stop)

        await perception.run()

    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
    except Exception as e:
        logger.error(f"Critical error: {e}", exc_info=True)
    finally:
        if perception:
            await perception.shutdown()
        logger.info("Application terminated")


__all__ = [
    "AsyncRemoteVideoPlayer",
    "CameraSource",
    "ColorSpaceConverter",
    "Config",
    "DetectionPublisher",
    "DetectionResult",
    "DetectionSegmentRecorder",
    "FrameSource",
    "HybridVideoSource",
    "NetworkProtocolHandler",
    "PerceptionProcess",
    "PerformanceMetrics",
    "RecordingState",
    "RecordingStateManager",
    "SourceState",
    "_load_ffpyplayer_pic",
    "_load_ultralytics_yolo_class",
    "create_config_from_args",
    "main",
    "redact_stream_url_credentials",
]


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Application terminated by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
