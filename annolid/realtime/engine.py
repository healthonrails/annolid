from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from annolid.utils.logger import logger
from annolid.yolo import (
    configure_ultralytics_cache,
    is_exported_yolo_model,
    load_yolo_model,
    select_backend,
    unpad_and_resize_mask,
)


def _to_numpy_array(val: object) -> np.ndarray:
    if hasattr(val, "detach"):
        val = val.detach()
    if hasattr(val, "cpu"):
        val = val.cpu()
    if hasattr(val, "numpy"):
        return val.numpy()
    return np.asarray(val)


_engine_cache: Dict[str, "InferenceEngine"] = {}


def get_engine(model_name_base: str = "yolo11n-seg") -> "InferenceEngine":
    """
    Return a cached InferenceEngine for the requested model.

    The cache key is the resolved weight path chosen by Annolid's shared YOLO
    backend selection logic, ensuring consistent reuse across call sites.
    """
    configure_ultralytics_cache()
    spec = select_backend(model_name_base)
    cache_key = str(spec.weight_path)

    cached = _engine_cache.get(cache_key)
    if cached is not None:
        logger.debug("Returning cached InferenceEngine for %s", cache_key)
        return cached

    logger.info("Creating new InferenceEngine instance for %s", cache_key)
    engine = InferenceEngine(model_name_base)
    _engine_cache[cache_key] = engine
    return engine


class InferenceEngine:
    """Hardware-agnostic realtime inference wrapper around Ultralytics YOLO."""

    def __init__(self, model_name_base: str):
        configure_ultralytics_cache()
        model, spec = load_yolo_model(model_name_base)

        self.model = model
        self.model_path = str(spec.weight_path)
        self.device = spec.device
        self.model_type = spec.backend
        self.class_names = (
            getattr(self.model, "names", None)
            if not is_exported_yolo_model(spec.weight_path)
            else None
        )

        logger.info(
            "InferenceEngine initialized with %s on device '%s'.",
            self.model_type,
            self.device,
        )
        self._warmup()

    def _warmup(self) -> None:
        """Run a single dummy inference to reduce first-frame latency."""
        dummy_image = np.zeros((640, 640, 3), dtype=np.uint8)
        try:
            self.infer_single_frame(dummy_image)
        except Exception as exc:
            logger.debug("Warmup inference failed: %s", exc, exc_info=True)

    def infer_single_frame(
        self,
        frame: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]]:
        """
        Run inference on a single BGR frame.

        Returns:
            (boxes_xyxy, masks, class_ids, scores), or (None, None, None, None) when no detections.
        """
        try:
            try:
                import torch

                with torch.inference_mode():
                    results = self.model(
                        frame,
                        stream=False,
                        verbose=False,
                        device=self.device,
                    )
            except ImportError:
                results = self.model(
                    frame,
                    stream=False,
                    verbose=False,
                    device=self.device,
                )
            result = results[0]
            if self.class_names is None:
                self.class_names = getattr(result, "names", None)

            boxes_obj = getattr(result, "boxes", None)
            obb_obj = getattr(result, "obb", None)
            probs_obj = getattr(result, "probs", None)

            if boxes_obj is not None and len(boxes_obj) > 0:
                boxes = _to_numpy_array(boxes_obj.xyxy)
                masks_obj = getattr(result, "masks", None)
                masks = None
                if (
                    masks_obj is not None
                    and getattr(masks_obj, "data", None) is not None
                ):
                    raw_masks = _to_numpy_array(masks_obj.data)
                    orig_hw = getattr(result, "orig_shape", None) or frame.shape[:2]
                    if (
                        raw_masks.ndim == 3
                        and raw_masks.shape[0] > 0
                        and orig_hw is not None
                        and raw_masks.shape[1:] != (int(orig_hw[0]), int(orig_hw[1]))
                    ):
                        masks = np.stack(
                            [
                                unpad_and_resize_mask(
                                    m, (int(orig_hw[0]), int(orig_hw[1]))
                                )
                                for m in raw_masks
                            ],
                            axis=0,
                        )
                    else:
                        masks = raw_masks
                class_ids = _to_numpy_array(boxes_obj.cls).astype(np.int32)
                scores = _to_numpy_array(boxes_obj.conf)
                return boxes, masks, class_ids, scores

            if obb_obj is not None and len(obb_obj) > 0:
                corners = _to_numpy_array(obb_obj.xyxyxyxy)
                xs = corners[..., 0]
                ys = corners[..., 1]
                boxes = np.stack(
                    [
                        xs.min(axis=-1),
                        ys.min(axis=-1),
                        xs.max(axis=-1),
                        ys.max(axis=-1),
                    ],
                    axis=-1,
                )
                class_ids = _to_numpy_array(obb_obj.cls).astype(np.int32)
                scores = _to_numpy_array(obb_obj.conf)
                return boxes, None, class_ids, scores

            if probs_obj is not None:
                top1 = int(getattr(probs_obj, "top1"))
                top1_conf_raw = getattr(probs_obj, "top1conf", 1.0)
                top1_conf = (
                    float(top1_conf_raw.item())
                    if hasattr(top1_conf_raw, "item")
                    else float(top1_conf_raw)
                )
                h, w = frame.shape[:2]
                boxes = np.array([[0.0, 0.0, float(w), float(h)]], dtype=np.float32)
                class_ids = np.array([top1], dtype=np.int32)
                scores = np.array([top1_conf], dtype=np.float32)
                return boxes, None, class_ids, scores

            return None, None, None, None
        except Exception as exc:
            logger.error(
                "An error occurred during single-frame inference: %s",
                exc,
                exc_info=True,
            )
            return None, None, None, None
