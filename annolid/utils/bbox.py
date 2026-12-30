"""Canonical 2D bounding-box geometry, format conversion, IoU, and NMS helpers.

Single source of truth shared across Annolid's trackers, postprocessing QC,
prompt utilities, agent track stores, and evaluators.

Dependency invariant:
    Uses only the Python standard library and NumPy so it can be imported from
    any layer (including lean ``annolid[gui]`` and frozen desktop bundles)
    without pulling in PyTorch, Torchvision, SciPy, or OpenCV.

Supported bounding-box conventions:
    * ``tlbr`` / ``xyxy``: ``(x1, y1, x2, y2)`` — top-left and bottom-right corners.
    * ``tlwh``: ``(x1, y1, w, h)`` — top-left corner, width, and height.
    * ``xywh``: ``(cx, cy, w, h)`` — center coordinates, width, and height.
    * ``xyah``: ``(cx, cy, aspect_ratio, h)`` — center, ``w / h``, and height.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "bbox_area_xyxy",
    "bbox_iou_xyxy",
    "clip_xyxy",
    "expand_tlbr",
    "nms_tlwh",
    "nms_xyxy",
    "normalized_xywh_to_xyxy",
    "pairwise_iou_tlbr",
    "pairwise_iou_tlwh",
    "tlbr_to_tlwh",
    "tlbr_to_xywh",
    "tlwh_to_tlbr",
    "tlwh_to_xyah",
    "tlwh_to_xywh",
    "xyah_to_tlwh",
    "xywh_to_tlbr",
    "xywh_to_tlwh",
]


def _is_torch_tensor(value: Any) -> bool:
    """Detect a PyTorch tensor without importing ``torch``."""
    cls = type(value)
    return cls.__module__.split(".", 1)[0] == "torch" and hasattr(value, "clone")


def bbox_area_xyxy(box: Sequence[float]) -> float:
    """Return non-negative area of a single ``(x1, y1, x2, y2)`` bounding box."""
    return max(0.0, float(box[2]) - float(box[0])) * max(
        0.0, float(box[3]) - float(box[1])
    )


def bbox_iou_xyxy(
    box_a: Sequence[float],
    box_b: Sequence[float],
    *,
    zero_union_value: float = 0.0,
) -> float:
    """Compute scalar 2D IoU between two ``(x1, y1, x2, y2)`` bounding boxes."""
    ax1, ay1, ax2, ay2 = (
        float(box_a[0]),
        float(box_a[1]),
        float(box_a[2]),
        float(box_a[3]),
    )
    bx1, by1, bx2, by2 = (
        float(box_b[0]),
        float(box_b[1]),
        float(box_b[2]),
        float(box_b[3]),
    )

    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return float(zero_union_value)
    return float(inter_area / union)


def clip_xyxy(
    box: Sequence[float],
    width: int | float,
    height: int | float,
    *,
    inclusive_max: bool = True,
) -> tuple[float, float, float, float]:
    """Clamp ``(x1, y1, x2, y2)`` coordinates to image bounds."""
    max_x = max(0.0, float(width) - (1.0 if inclusive_max else 0.0))
    max_y = max(0.0, float(height) - (1.0 if inclusive_max else 0.0))
    x1 = min(max(float(box[0]), 0.0), max_x)
    y1 = min(max(float(box[1]), 0.0), max_y)
    x2 = min(max(float(box[2]), 0.0), max_x)
    y2 = min(max(float(box[3]), 0.0), max_y)
    return x1, y1, x2, y2


def _as_float_boxes(boxes: Any) -> np.ndarray:
    arr = (
        boxes.copy()
        if isinstance(boxes, np.ndarray)
        else np.asarray(boxes, dtype=np.float64)
    )
    if arr.size == 0:
        return arr.astype(np.float64, copy=False) if arr.dtype != np.float64 else arr
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float64, copy=True)
    return arr.copy()


def tlwh_to_tlbr(boxes: Any) -> np.ndarray:
    """Convert ``(..., 4)`` boxes from ``(x1, y1, w, h)`` to ``(x1, y1, x2, y2)``."""
    ret = _as_float_boxes(boxes)
    if ret.size == 0:
        return ret
    ret[..., 2:] += ret[..., :2]
    return ret


def tlbr_to_tlwh(boxes: Any) -> np.ndarray:
    """Convert ``(..., 4)`` boxes from ``(x1, y1, x2, y2)`` to ``(x1, y1, w, h)``."""
    ret = _as_float_boxes(boxes)
    if ret.size == 0:
        return ret
    ret[..., 2:] -= ret[..., :2]
    return ret


def tlwh_to_xywh(boxes: Any) -> np.ndarray:
    """Convert ``(..., 4)`` boxes from ``(x1, y1, w, h)`` to ``(cx, cy, w, h)``."""
    ret = _as_float_boxes(boxes)
    if ret.size == 0:
        return ret
    ret[..., :2] += ret[..., 2:] / 2.0
    return ret


def xywh_to_tlwh(boxes: Any) -> Any:
    """Convert ``(..., 4)`` boxes from ``(cx, cy, w, h)`` to ``(x1, y1, w, h)``.

    Preserves PyTorch tensors without importing ``torch`` eagerly.
    """
    if _is_torch_tensor(boxes):
        ret = boxes.clone() if boxes.is_floating_point() else boxes.float()
        if ret.numel() == 0:
            return ret
        if ret.ndim == 1:
            ret[0] = ret[0] - ret[2] / 2.0
            ret[1] = ret[1] - ret[3] / 2.0
        else:
            ret[..., 0] = ret[..., 0] - ret[..., 2] / 2.0
            ret[..., 1] = ret[..., 1] - ret[..., 3] / 2.0
        return ret

    ret = _as_float_boxes(boxes)
    if ret.size == 0:
        return ret
    ret[..., :2] -= ret[..., 2:] / 2.0
    return ret


def tlwh_to_xyah(boxes: Any) -> np.ndarray:
    """Convert ``(..., 4)`` boxes from ``(x1, y1, w, h)`` to ``(cx, cy, w/h, h)``.

    Zero-height boxes safely map aspect ratio ``a`` to ``0.0``.
    """
    ret = _as_float_boxes(boxes)
    if ret.size == 0:
        return ret
    ret[..., :2] += ret[..., 2:] / 2.0
    heights = ret[..., 3]
    safe_heights = np.where(heights != 0.0, heights, 1.0)
    ret[..., 2] = np.where(heights != 0.0, ret[..., 2] / safe_heights, 0.0)
    return ret


def xyah_to_tlwh(boxes: Any) -> np.ndarray:
    """Convert ``(..., 4)`` boxes from ``(cx, cy, w/h, h)`` to ``(x1, y1, w, h)``."""
    ret = _as_float_boxes(boxes)
    if ret.size == 0:
        return ret
    ret[..., 2] *= ret[..., 3]
    ret[..., :2] -= ret[..., 2:] / 2.0
    return ret


def tlbr_to_xywh(boxes: Any) -> np.ndarray:
    """Convert ``(..., 4)`` boxes from ``(x1, y1, x2, y2)`` to ``(cx, cy, w, h)``."""
    return tlwh_to_xywh(tlbr_to_tlwh(boxes))


def xywh_to_tlbr(boxes: Any) -> np.ndarray:
    """Convert ``(..., 4)`` boxes from ``(cx, cy, w, h)`` to ``(x1, y1, x2, y2)``."""
    return tlwh_to_tlbr(xywh_to_tlwh(boxes))


def normalized_xywh_to_xyxy(
    boxes: Any,
    image_height: int | float,
    image_width: int | float,
    *,
    clip: bool = True,
) -> np.ndarray:
    """Convert normalized ``(cx, cy, w, h)`` boxes in ``[0, 1]`` to pixel ``(x1, y1, x2, y2)``."""
    arr = _as_box_matrix(boxes)
    if arr.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float64)

    w = max(0.0, float(image_width))
    h = max(0.0, float(image_height))
    scaled = arr * np.array([w, h, w, h], dtype=np.float64)
    xyxy = xywh_to_tlbr(scaled)
    if clip:
        xyxy[:, 0] = np.clip(xyxy[:, 0], 0.0, w)
        xyxy[:, 2] = np.clip(xyxy[:, 2], 0.0, w)
        xyxy[:, 1] = np.clip(xyxy[:, 1], 0.0, h)
        xyxy[:, 3] = np.clip(xyxy[:, 3], 0.0, h)
    return xyxy


def expand_tlbr(
    tlbr: np.ndarray | Sequence[float],
    scale: float = 1.2,
    *,
    copy: bool = True,
) -> np.ndarray:
    """Expand a ``(x1, y1, x2, y2)`` bounding box symmetrically by ``scale``."""
    box = (
        np.array(tlbr, dtype=np.float64, copy=True)
        if copy or not isinstance(tlbr, np.ndarray)
        else tlbr
    )
    w = box[2] - box[0]
    h = box[3] - box[1]
    half_scale = 0.5 * float(scale)
    box[0] -= half_scale * w
    box[1] -= half_scale * h
    box[2] += half_scale * w
    box[3] += half_scale * h
    return box


def _as_box_matrix(boxes: Any) -> np.ndarray:
    if isinstance(boxes, np.ndarray):
        arr = boxes.astype(np.float64, copy=False)
    elif hasattr(boxes, "detach") and hasattr(boxes, "cpu") and hasattr(boxes, "numpy"):
        arr = boxes.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        arr = np.asarray(boxes, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 4), dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != 4:
            raise ValueError(f"Expected box of length 4, got shape {arr.shape}")
        return arr.reshape(1, 4)
    return arr.reshape(-1, 4)


def pairwise_iou_tlbr(boxes_a: Any, boxes_b: Any) -> np.ndarray:
    """Compute vectorized pairwise IoU matrix of shape ``(N, M)`` for ``tlbr`` boxes.

    Zero-area or disjoint pairs yield ``0.0`` without division-by-zero warnings.
    """
    a = _as_box_matrix(boxes_a)
    b = _as_box_matrix(boxes_b)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)

    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    safe_union = np.where(union > 0.0, union, 1.0)
    return np.where(union > 0.0, inter / safe_union, 0.0)


def pairwise_iou_tlwh(boxes_a: Any, boxes_b: Any) -> np.ndarray:
    """Compute vectorized pairwise IoU matrix of shape ``(N, M)`` for ``tlwh`` boxes."""
    a = _as_box_matrix(boxes_a)
    b = _as_box_matrix(boxes_b)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
    return pairwise_iou_tlbr(tlwh_to_tlbr(a), tlwh_to_tlbr(b))


def nms_tlwh(
    boxes: Any,
    max_overlap: float,
    scores: Any = None,
    *,
    pixel_inclusive: bool = True,
) -> list[int]:
    """Greedy non-maximum suppression over ``(x, y, w, h)`` bounding boxes.

    Overlap is measured as intersection area divided by the candidate box area,
    matching standard tracking NMS behavior.
    """
    box_arr = _as_box_matrix(boxes)
    if box_arr.shape[0] == 0:
        return []

    pad = 1.0 if pixel_inclusive else 0.0
    x1 = box_arr[:, 0]
    y1 = box_arr[:, 1]
    x2 = box_arr[:, 0] + box_arr[:, 2]
    y2 = box_arr[:, 1] + box_arr[:, 3]

    areas = np.maximum(0.0, x2 - x1 + pad) * np.maximum(0.0, y2 - y1 + pad)
    if scores is not None:
        order = np.argsort(np.asarray(scores, dtype=np.float64))
    else:
        order = np.argsort(y2)

    kept: list[int] = []
    while order.size > 0:
        last = order.size - 1
        idx = int(order[last])
        kept.append(idx)

        rest = order[:last]
        if rest.size == 0:
            break

        xx1 = np.maximum(x1[idx], x1[rest])
        yy1 = np.maximum(y1[idx], y1[rest])
        xx2 = np.minimum(x2[idx], x2[rest])
        yy2 = np.minimum(y2[idx], y2[rest])

        inter_w = np.maximum(0.0, xx2 - xx1 + pad)
        inter_h = np.maximum(0.0, yy2 - yy1 + pad)
        denom = np.where(areas[rest] > 0.0, areas[rest], 1.0)
        overlap = np.where(areas[rest] > 0.0, (inter_w * inter_h) / denom, 0.0)

        keep_mask = overlap <= float(max_overlap)
        order = rest[keep_mask]

    return kept


def nms_xyxy(
    boxes: Any,
    scores: Any,
    iou_threshold: float,
) -> list[int]:
    """Greedy IoU non-maximum suppression over ``(x1, y1, x2, y2)`` boxes.

    Matches ``torchvision.ops.nms`` semantics (descending score order, keep boxes
    whose IoU with higher-scoring kept boxes is ``<= iou_threshold``) using pure NumPy.
    """
    box_arr = _as_box_matrix(boxes)
    if box_arr.shape[0] == 0:
        return []

    score_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    if score_arr.shape[0] != box_arr.shape[0]:
        raise ValueError(
            f"Expected {box_arr.shape[0]} scores to match boxes, got {score_arr.shape[0]}"
        )

    order = np.argsort(-score_arr, kind="mergesort")
    x1 = box_arr[:, 0]
    y1 = box_arr[:, 1]
    x2 = box_arr[:, 2]
    y2 = box_arr[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    kept: list[int] = []
    thresh = float(iou_threshold)
    while order.size > 0:
        idx = int(order[0])
        kept.append(idx)
        rest = order[1:]
        if rest.size == 0:
            break

        xx1 = np.maximum(x1[idx], x1[rest])
        yy1 = np.maximum(y1[idx], y1[rest])
        xx2 = np.minimum(x2[idx], x2[rest])
        yy2 = np.minimum(y2[idx], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[idx] + areas[rest] - inter
        safe_union = np.where(union > 0.0, union, 1.0)
        iou = np.where(union > 0.0, inter / safe_union, 0.0)
        order = rest[iou <= thresh]

    return kept
