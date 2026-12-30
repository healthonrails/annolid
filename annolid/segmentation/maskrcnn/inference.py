"""Pretrained COCO Mask R-CNN image inference to LabelMe JSON."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import cv2
import numpy as np
import torch
import yaml

from annolid.annotation.keypoints import save_labels
from annolid.annotation.masks import mask_to_polygons
from annolid.segmentation.maskrcnn.model import predict_coco

here = Path(__file__).parent


def get_coco_labels(
    config_file: str | Path = str(here.parent.parent / "configs/coco_labels.yaml"),
) -> List[str]:
    """Load ordered COCO class labels from YAML (or newline-delimited fallback)."""
    with open(config_file, "r", encoding="utf-8") as cfg:
        raw_text = cfg.read()
    parsed = yaml.safe_load(raw_text)
    if isinstance(parsed, list):
        return [str(item).strip() for item in parsed if str(item).strip()]
    return [line.strip() for line in raw_text.splitlines() if line.strip()]


def _polygon_area_flat(poly_flat: Any) -> float:
    coords = np.asarray(poly_flat, dtype=np.float64).reshape(-1, 2)
    if coords.shape[0] < 3:
        return 0.0
    xs = coords[:, 0]
    ys = coords[:, 1]
    return float(0.5 * abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))


def predict_mask_to_labelme(
    img_path: str | Path | None = None,
    score_threshold: float = 0.29,
    *,
    mask_threshold: float = 0.5,
    device: Any = None,
    model: Optional[torch.nn.Module] = None,
    output_json: str | Path | None = None,
) -> str:
    """Run COCO Mask R-CNN on ``img_path`` and write polygon annotations to LabelMe JSON."""
    if not img_path:
        raise ValueError("img_path is required for Mask R-CNN inference.")
    img_path_str = str(img_path)
    img = cv2.imread(img_path_str)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path_str}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    ny, nx = img_rgb.shape[:2]

    img_tensor = (
        torch.from_numpy(img_rgb).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
    )
    preds = predict_coco(img_tensor, device=device, model=model)
    pred0 = preds[0]
    labels = pred0["labels"].detach().cpu().numpy()
    scores = pred0["scores"].detach().cpu().numpy()
    masks = pred0["masks"]

    coco_labels = get_coco_labels()
    # Import Shape lazily so headless callers can import this module without Qt.
    from annolid.gui.shape import Shape

    label_list = []
    mask_thr = float(mask_threshold)
    score_thr = float(score_threshold)

    for i, raw_mask in enumerate(masks):
        score = float(scores[i])
        if score < score_thr:
            continue
        i_mask = (raw_mask[0].detach().cpu().numpy() > mask_thr).astype(np.uint8) * 255
        polys, _has_holes = mask_to_polygons(i_mask)
        if not polys:
            continue
        best_poly = max(polys, key=_polygon_area_flat)
        cls_id = int(labels[i])
        cls_name = (
            coco_labels[cls_id] if 0 <= cls_id < len(coco_labels) else f"cls_{cls_id}"
        )
        shape = Shape(label=cls_name, shape_type="polygon", flags={})
        for x, y in zip(best_poly[0::2], best_poly[1::2]):
            shape.addPoint((float(x), float(y)))
        label_list.append(shape)

    dst_json = (
        str(output_json)
        if output_json is not None
        else str(Path(img_path_str).with_suffix(".json"))
    )
    save_labels(
        dst_json,
        img_path_str,
        label_list,
        ny,
        nx,
    )
    return dst_json
