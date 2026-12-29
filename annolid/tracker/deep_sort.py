"""DeepSORT multi-object tracker wrapper built on Annolid's shared tracking stack."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from annolid.tracker.match import NearestNeighborDistanceMetric, non_max_suppression
from annolid.tracker.track import Detection, Tracker
from annolid.utils.bbox import xywh_to_tlwh

__all__ = ["DeepSort"]


class DeepSort:
    """Appearance-assisted DeepSORT tracker over ``(cx, cy, w, h)`` detections."""

    def __init__(
        self,
        model_path: str | Path | None,
        max_dist: float = 0.2,
        min_confidence: float = 0.3,
        nms_max_overlap: float = 1.0,
        max_iou_distance: float = 0.7,
        max_age: int = 70,
        n_init: int = 3,
        nn_budget: int = 100,
        use_cuda: bool = True,
        *,
        extractor: Callable[[list[np.ndarray]], np.ndarray] | None = None,
    ) -> None:
        self.min_confidence = float(min_confidence)
        self.nms_max_overlap = float(nms_max_overlap)
        self.height = 0
        self.width = 0

        if extractor is not None:
            self.extractor = extractor
        else:
            from annolid.tracker.features import Extractor

            if model_path is None:
                raise ValueError(
                    "DeepSort requires either `model_path` or a custom `extractor`."
                )
            self.extractor = Extractor(model_path, use_cuda=use_cuda)

        metric = NearestNeighborDistanceMetric("cosine", float(max_dist), nn_budget)
        self.tracker = Tracker(
            metric,
            max_iou_distance=max_iou_distance,
            max_age=max_age,
            n_init=n_init,
        )

    def update(
        self,
        bbox_xywh: Any,
        confidences: Any,
        ori_img: np.ndarray,
    ) -> np.ndarray | list[Any]:
        """Update tracker state for one frame and return ``(K, 5)`` ``[x1, y1, x2, y2, id]``."""
        self.height, self.width = int(ori_img.shape[0]), int(ori_img.shape[1])

        conf_arr = np.asarray(confidences, dtype=np.float64)
        keep_indices = [
            i for i, conf in enumerate(conf_arr) if conf > self.min_confidence
        ]

        if keep_indices:
            boxes_arr = np.asarray(bbox_xywh, dtype=np.float64)
            kept_xywh = boxes_arr[keep_indices]
            kept_tlwh = self._xywh_to_tlwh(kept_xywh)
            features = self._get_features(kept_xywh, ori_img)
            detections = [
                Detection(kept_tlwh[k], float(conf_arr[orig_i]), features[k])
                for k, orig_i in enumerate(keep_indices)
            ]

            boxes = np.asarray([d.tlwh for d in detections], dtype=np.float64)
            scores = np.asarray([d.confidence for d in detections], dtype=np.float64)
            indices = non_max_suppression(boxes, self.nms_max_overlap, scores)
            detections = [detections[i] for i in indices]
        else:
            detections = []

        self.tracker.predict()
        self.tracker.update(detections)

        outputs = []
        for track in self.tracker.tracks:
            if not track.is_confirmed() or track.time_since_update > 1:
                continue
            x1, y1, x2, y2 = self._tlwh_to_xyxy(track.to_tlwh())
            outputs.append(np.array([x1, y1, x2, y2, track.track_id], dtype=int))
        if outputs:
            return np.stack(outputs, axis=0)
        return outputs

    @staticmethod
    def _xywh_to_tlwh(bbox_xywh: Any) -> Any:
        """Convert ``(cx, cy, w, h)`` boxes to ``(x1, y1, w, h)``."""
        return xywh_to_tlwh(bbox_xywh)

    def _xywh_to_xyxy(self, bbox_xywh: Any) -> tuple[int, int, int, int]:
        x, y, w, h = bbox_xywh
        x1 = max(int(x - w / 2), 0)
        x2 = min(int(x + w / 2), max(0, self.width - 1))
        y1 = max(int(y - h / 2), 0)
        y2 = min(int(y + h / 2), max(0, self.height - 1))
        return x1, y1, x2, y2

    def _tlwh_to_xyxy(self, bbox_tlwh: Any) -> tuple[int, int, int, int]:
        x, y, w, h = bbox_tlwh
        x1 = max(int(x), 0)
        x2 = min(int(x + w), max(0, self.width - 1))
        y1 = max(int(y), 0)
        y2 = min(int(y + h), max(0, self.height - 1))
        return x1, y1, x2, y2

    @staticmethod
    def _xyxy_to_tlwh(bbox_xyxy: Any) -> tuple[Any, Any, int, int]:
        x1, y1, x2, y2 = bbox_xyxy
        return x1, y1, int(x2 - x1), int(y2 - y1)

    def _get_features(self, bbox_xywh: Any, ori_img: np.ndarray) -> np.ndarray:
        """Crop bounding-box patches safely and extract appearance embeddings."""
        im_crops: list[np.ndarray] = []
        channels = int(ori_img.shape[2]) if ori_img.ndim == 3 else 3
        for box in bbox_xywh:
            x1, y1, x2, y2 = self._xywh_to_xyxy(box)
            if x2 <= x1 or y2 <= y1:
                im = np.zeros((1, 1, channels), dtype=ori_img.dtype)
            else:
                im = ori_img[y1:y2, x1:x2]
            im_crops.append(im)
        if not im_crops:
            return np.array([])
        return self.extractor(im_crops)
