"""Standalone IOU-based bounding-box tracker for Annolid.

Uses Annolid's shared :func:`annolid.utils.bbox.pairwise_iou_tlbr` kernel and
:class:`~annolid.tracker.simple_instances.SimpleInstances`, avoiding
``detectron2``, ``torchvision``, and eager ``torch`` dependencies.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from annolid.tracker.simple_instances import SimpleInstances, _is_torch_tensor
from annolid.utils.bbox import pairwise_iou_tlbr

__all__ = ["BBoxIOUTracker"]


class BBoxIOUTracker:
    """Greedy IoU tracker that assigns persistent IDs to frame detections.

    Pairs above ``track_iou_threshold`` are matched greedily in descending IoU
    order, preserving previous track IDs. Unmatched detections receive fresh IDs.
    """

    def __init__(
        self,
        *,
        video_height: int,
        video_width: int,
        max_num_instances: int = 200,
        max_lost_frame_count: int = 0,
        min_box_rel_dim: float = 0.02,
        min_instance_period: int = 1,
        track_iou_threshold: float = 0.5,
    ) -> None:
        self._video_height = max(1, int(video_height))
        self._video_width = max(1, int(video_width))
        self._max_num_instances = max_num_instances
        self._max_lost_frame_count = max_lost_frame_count
        self._min_box_rel_dim = min_box_rel_dim
        self._min_instance_period = min_instance_period
        self._track_iou_threshold = track_iou_threshold

        self._prev_instances: SimpleInstances | None = None
        self._matched_idx: set[int] = set()
        self._matched_ID: set[int] = set()
        self._untracked_prev_idx: set[int] = set()
        self._id_count: int = 0

    @staticmethod
    def _as_box_array(boxes: Any) -> np.ndarray:
        if _is_torch_tensor(boxes):
            if boxes.numel() == 0:
                return np.empty((0, 4), dtype=np.float64)
            return (
                boxes.detach()
                .cpu()
                .numpy()
                .reshape(-1, 4)
                .astype(np.float64, copy=False)
            )
        arr = np.asarray(boxes, dtype=np.float64)
        if arr.size == 0:
            return np.empty((0, 4), dtype=np.float64)
        return arr.reshape(-1, 4)

    @staticmethod
    def _clone_value(val: Any) -> Any:
        if _is_torch_tensor(val):
            return val.detach().clone()
        if isinstance(val, np.ndarray):
            return val.copy()
        if isinstance(val, list):
            return list(val)
        return copy.deepcopy(val)

    @classmethod
    def _snapshot_instances(cls, instances: SimpleInstances) -> SimpleInstances:
        snap = SimpleInstances(image_size=instances.image_size)
        snap.set("pred_boxes", cls._clone_value(instances.pred_boxes))
        for field_name in ("pred_classes", "scores"):
            if instances.has(field_name):
                snap.set(field_name, cls._clone_value(getattr(instances, field_name)))
        for list_field in ("ID", "ID_period", "lost_frame_count"):
            if instances.has(list_field):
                snap.set(list_field, list(getattr(instances, list_field)))
        if instances.has("pred_masks"):
            masks = instances.pred_masks
            snap.set("pred_masks", masks.detach() if _is_torch_tensor(masks) else masks)
        return snap

    def update(self, instances: SimpleInstances) -> SimpleInstances:
        """Assign tracking IDs to *instances* for the current frame."""
        instances = self._initialize_extra_fields(instances)

        if self._prev_instances is not None:
            self._reset_fields()
            cur_boxes = self._as_box_array(instances.pred_boxes)
            prev_boxes = self._as_box_array(self._prev_instances.pred_boxes)
            if cur_boxes.shape[0] > 0 and prev_boxes.shape[0] > 0:
                iou_all = pairwise_iou_tlbr(cur_boxes, prev_boxes)
                bbox_pairs = self._create_prediction_pairs(instances, iou_all)
                for pair in bbox_pairs:
                    idx = pair["idx"]
                    prev_id = pair["prev_id"]
                    if (
                        idx in self._matched_idx
                        or prev_id in self._matched_ID
                        or pair["IoU"] < self._track_iou_threshold
                    ):
                        continue
                    instances.ID[idx] = prev_id
                    instances.ID_period[idx] = pair["prev_period"] + 1
                    instances.lost_frame_count[idx] = 0
                    self._matched_idx.add(idx)
                    self._matched_ID.add(prev_id)
                    self._untracked_prev_idx.discard(pair["prev_idx"])

            instances = self._assign_new_id(instances)
            instances = self._merge_untracked_instances(instances)

        self._prev_instances = self._snapshot_instances(instances)
        return instances

    def _create_prediction_pairs(
        self,
        instances: SimpleInstances,
        iou_all: Any,
    ) -> list[dict[str, Any]]:
        del instances
        iou_np = (
            iou_all.detach().cpu().numpy()
            if _is_torch_tensor(iou_all)
            else np.asarray(iou_all, dtype=np.float64)
        )
        rows, cols = np.nonzero(iou_np >= float(self._track_iou_threshold))
        if rows.size == 0 or self._prev_instances is None:
            return []
        prev_ids = self._prev_instances.ID
        prev_periods = self._prev_instances.ID_period
        pairs = [
            {
                "idx": int(i),
                "prev_idx": int(j),
                "prev_id": prev_ids[int(j)],
                "IoU": float(iou_np[int(i), int(j)]),
                "prev_period": prev_periods[int(j)],
            }
            for i, j in zip(rows.tolist(), cols.tolist())
        ]
        pairs.sort(key=lambda p: (-p["IoU"], p["idx"], p["prev_idx"]))
        return pairs

    def _initialize_extra_fields(self, instances: SimpleInstances) -> SimpleInstances:
        if not instances.has("ID"):
            instances.set("ID", [None] * len(instances))
        if not instances.has("ID_period"):
            instances.set("ID_period", [None] * len(instances))
        if not instances.has("lost_frame_count"):
            instances.set("lost_frame_count", [None] * len(instances))
        if self._prev_instances is None:
            instances.ID = list(range(len(instances)))
            self._id_count += len(instances)
            instances.ID_period = [1] * len(instances)
            instances.lost_frame_count = [0] * len(instances)
        return instances

    def _reset_fields(self) -> None:
        self._matched_idx = set()
        self._matched_ID = set()
        self._untracked_prev_idx = (
            set(range(len(self._prev_instances)))
            if self._prev_instances is not None
            else set()
        )

    def _assign_new_id(self, instances: SimpleInstances) -> SimpleInstances:
        for idx in range(len(instances)):
            if idx in self._matched_idx:
                continue
            instances.ID[idx] = self._id_count
            self._id_count += 1
            instances.ID_period[idx] = 1
            instances.lost_frame_count[idx] = 0
        return instances

    def _merge_untracked_instances(self, instances: SimpleInstances) -> SimpleInstances:
        """Keep previously-tracked instances that were not matched this frame."""
        if (
            self._prev_instances is None
            or not self._untracked_prev_idx
            or self._max_lost_frame_count <= 0
        ):
            return instances
        untracked = SimpleInstances(image_size=instances.image_size)
        untracked.set("pred_boxes", [])
        has_classes = self._prev_instances.has("pred_classes") and instances.has(
            "pred_classes"
        )
        has_scores = self._prev_instances.has("scores") and instances.has("scores")
        if has_classes:
            untracked.set("pred_classes", [])
        if has_scores:
            untracked.set("scores", [])
        untracked.set("ID", [])
        untracked.set("ID_period", [])
        untracked.set("lost_frame_count", [])

        prev_boxes = self._prev_instances.pred_boxes
        prev_classes = self._prev_instances.pred_classes if has_classes else None
        prev_scores = self._prev_instances.scores if has_scores else None
        prev_id_period = self._prev_instances.ID_period

        has_masks = instances.has("pred_masks") and self._prev_instances.has(
            "pred_masks"
        )
        prev_masks = self._prev_instances.pred_masks if has_masks else None
        if has_masks:
            untracked.set("pred_masks", [])

        for idx in sorted(self._untracked_prev_idx):
            box = prev_boxes[idx]
            if _is_torch_tensor(box):
                x_left, y_top, x_right, y_bot = box.detach().cpu().tolist()
            else:
                x_left, y_top, x_right, y_bot = box

            if (
                (x_right - x_left) / self._video_width < self._min_box_rel_dim
                or (y_bot - y_top) / self._video_height < self._min_box_rel_dim
                or self._prev_instances.lost_frame_count[idx]
                >= self._max_lost_frame_count
                or prev_id_period[idx] <= self._min_instance_period
            ):
                continue

            untracked.pred_boxes.append([x_left, y_top, x_right, y_bot])
            if has_classes and prev_classes is not None:
                untracked.pred_classes.append(int(prev_classes[idx]))
            if has_scores and prev_scores is not None:
                untracked.scores.append(float(prev_scores[idx]))
            untracked.ID.append(self._prev_instances.ID[idx])
            untracked.ID_period.append(self._prev_instances.ID_period[idx])
            untracked.lost_frame_count.append(
                self._prev_instances.lost_frame_count[idx] + 1
            )
            if has_masks and prev_masks is not None:
                mask = prev_masks[idx]
                if _is_torch_tensor(mask):
                    mask = mask.detach().cpu().numpy().astype(np.uint8)
                untracked.pred_masks.append(mask)

        if len(untracked.pred_boxes) == 0:
            return instances

        use_torch = _is_torch_tensor(instances.pred_boxes) or _is_torch_tensor(
            getattr(instances, "scores", None)
        )
        if use_torch:
            import torch

            target_device = (
                instances.pred_boxes.device
                if _is_torch_tensor(instances.pred_boxes)
                else torch.device("cpu")
            )
            classes_dtype = (
                instances.pred_classes.dtype
                if _is_torch_tensor(getattr(instances, "pred_classes", None))
                else torch.int32
            )
            untracked.pred_boxes = torch.tensor(
                untracked.pred_boxes, dtype=torch.float32, device=target_device
            )
            if has_classes:
                untracked.pred_classes = torch.tensor(
                    untracked.pred_classes, dtype=classes_dtype, device=target_device
                )
            if has_scores:
                untracked.scores = torch.tensor(
                    untracked.scores, dtype=torch.float32, device=target_device
                )
            if has_masks and len(untracked.pred_masks) > 0:
                mask_dtype = (
                    instances.pred_masks.dtype
                    if _is_torch_tensor(instances.pred_masks)
                    else torch.uint8
                )
                untracked.pred_masks = torch.as_tensor(
                    np.stack(untracked.pred_masks), device=target_device
                ).to(dtype=mask_dtype)
            elif instances.has("pred_masks"):
                inst_masks = instances.pred_masks
                if _is_torch_tensor(inst_masks) and inst_masks.ndim >= 3:
                    untracked.set(
                        "pred_masks",
                        torch.zeros(
                            (len(untracked.pred_boxes), *inst_masks.shape[1:]),
                            dtype=inst_masks.dtype,
                            device=target_device,
                        ),
                    )
        else:
            untracked.pred_boxes = np.asarray(untracked.pred_boxes, dtype=np.float32)
            if has_classes:
                untracked.pred_classes = np.asarray(
                    untracked.pred_classes, dtype=np.int32
                )
            if has_scores:
                untracked.scores = np.asarray(untracked.scores, dtype=np.float32)
            if has_masks and len(untracked.pred_masks) > 0:
                untracked.pred_masks = np.stack(untracked.pred_masks)
            elif instances.has("pred_masks"):
                inst_masks = instances.pred_masks
                if isinstance(inst_masks, np.ndarray) and inst_masks.ndim >= 3:
                    untracked.set(
                        "pred_masks",
                        np.zeros(
                            (len(untracked.pred_boxes), *inst_masks.shape[1:]),
                            dtype=inst_masks.dtype,
                        ),
                    )

        if len(instances) == 0:
            return untracked
        return SimpleInstances.cat([instances, untracked])
