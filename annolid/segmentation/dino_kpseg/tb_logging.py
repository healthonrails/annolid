"""TensorBoard image/overlay rendering, loss curves, histograms, and projector logging.

Centralizes matplotlib-free loss-curve rendering, padded image stacking,
keypoint overlay drawing, batch-0 qualitative/histogram logging, dataset audit
reporting, and TensorBoard embedding projector exports for
:mod:`annolid.segmentation.dino_kpseg.train`.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from annolid.segmentation.dino_kpseg.data import (
    DinoKPSEGAugmentConfig,
    DinoKPSEGPoseDataset,
)
from annolid.utils.logger import logger

__all__ = [
    "compute_resize_hw",
    "draw_loss_curve_image",
    "grid_images",
    "log_dataset_audit_to_tb",
    "log_epoch_val_metrics_and_overlays",
    "log_example_images",
    "log_initial_projector_embeddings",
    "log_train_batch0_qualitative",
    "log_training_config_and_model",
    "overlay_keypoints",
    "pil_to_tensor_rgb",
    "sanitize_tb_image_tensor",
    "stack_chw_images_with_padding",
    "tb_add_image",
    "tb_add_images",
]


def grid_images(
    images: torch.Tensor,
    *,
    nrow: int,
    pad: int = 2,
    pad_value: float = 0.0,
) -> torch.Tensor:
    """Create a simple grid tensor without torchvision.

    Args:
        images: Tensor of shape [N, C, H, W] on CPU.
    Returns:
        Tensor of shape [C, H_grid, W_grid].
    """
    if images.ndim != 4:
        raise ValueError("Expected images in NCHW format")
    n, c, h, w = images.shape
    if n == 0:
        raise ValueError("No images to grid")
    nrow = max(1, int(nrow))
    ncol = (n + nrow - 1) // nrow
    grid_h = ncol * h + pad * (ncol - 1)
    grid_w = nrow * w + pad * (nrow - 1)
    grid = torch.full((c, grid_h, grid_w), float(pad_value), dtype=images.dtype)
    for idx in range(n):
        r = idx // nrow
        col = idx % nrow
        y0 = r * (h + pad)
        x0 = col * (w + pad)
        grid[:, y0 : y0 + h, x0 : x0 + w] = images[idx]
    return grid


def stack_chw_images_with_padding(
    images: Sequence[torch.Tensor],
    *,
    pad_value: float = 0.0,
) -> torch.Tensor:
    """Stack a list of CHW tensors, padding to the max H/W.

    TensorBoard's `add_images` requires a single (N,C,H,W) tensor; in DinoKPSEG
    we sometimes log overlays for different samples with different cropped
    extents (e.g. varying resized_w), so we pad instead of failing.
    """
    if not images:
        raise ValueError("images must be non-empty")
    max_h = 0
    max_w = 0
    for img in images:
        if not isinstance(img, torch.Tensor) or img.ndim != 3:
            raise ValueError("Expected CHW torch.Tensor images")
        _, h, w = img.shape
        max_h = max(max_h, int(h))
        max_w = max(max_w, int(w))
    padded: List[torch.Tensor] = []
    for img in images:
        _c, h, w = img.shape
        pad_h = max_h - int(h)
        pad_w = max_w - int(w)
        if pad_h < 0 or pad_w < 0:
            raise ValueError("Negative padding computed unexpectedly")
        if pad_h or pad_w:
            # Pad format: (left, right, top, bottom) for last two dims.
            img = F.pad(img, (0, pad_w, 0, pad_h), value=float(pad_value))
        padded.append(img)
    return torch.stack(padded, dim=0)


def overlay_keypoints(
    image: torch.Tensor,
    *,
    pred_idx_xy: Sequence[Tuple[int, float, float]],
    gt_idx_xy: Sequence[Tuple[int, float, float]],
    radius: int = 3,
) -> torch.Tensor:
    if image.ndim != 3 or int(image.shape[0]) != 3:
        raise ValueError("Expected image in CHW format with 3 channels")
    img = image.detach().float().cpu().clamp(0.0, 1.0)
    arr = (img.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8, copy=True)
    height, width = int(arr.shape[0]), int(arr.shape[1])

    colors = [
        (255, 0, 0),  # Red
        (0, 255, 0),  # Green
        (0, 0, 255),  # Blue
        (255, 255, 0),  # Yellow
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Cyan
        (255, 165, 0),  # Orange
        (128, 0, 128),  # Purple
        (0, 128, 128),  # Teal
        (128, 128, 0),  # Olive
    ]

    def _draw(points: Sequence[Tuple[int, float, float]], is_gt: bool) -> None:
        for idx, x, y in points:
            if not np.isfinite(x) or not np.isfinite(y):
                continue
            cx = int(round(float(x)))
            cy = int(round(float(y)))
            if cx < 0 or cy < 0 or cx >= width or cy >= height:
                continue

            base_color = colors[int(idx) % len(colors)]
            if is_gt:
                # Dim the GT color and draw a hollow circle (or small cross)
                color = (base_color[0] // 2, base_color[1] // 2, base_color[2] // 2)
                draw_r = radius - 1
            else:
                color = base_color
                draw_r = radius

            for dy in range(-draw_r, draw_r + 1):
                yy = cy + dy
                if yy < 0 or yy >= height:
                    continue
                for dx in range(-draw_r, draw_r + 1):
                    xx = cx + dx
                    if xx < 0 or xx >= width:
                        continue
                    # For GT, make it a cross or diamond pattern
                    if is_gt and abs(dx) + abs(dy) > draw_r:
                        continue
                    arr[yy, xx, 0] = int(color[0])
                    arr[yy, xx, 1] = int(color[1])
                    arr[yy, xx, 2] = int(color[2])

    _draw(gt_idx_xy, is_gt=True)
    _draw(pred_idx_xy, is_gt=False)
    out = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
    return out


def draw_loss_curve_image(
    csv_path: Path, *, width: int = 720, height: int = 420
) -> Optional[torch.Tensor]:
    """Draw a loss curve PNG as a CHW float tensor in [0,1] without matplotlib."""
    try:
        text = csv_path.read_text(encoding="utf-8")
    except OSError:
        logger.debug("Failed to read loss curve CSV %s", csv_path, exc_info=True)
        return None
    try:
        rows = list(csv.DictReader(text.splitlines()))
    except (csv.Error, ValueError):
        logger.debug("Failed to parse loss curve CSV %s", csv_path, exc_info=True)
        return None
    if not rows:
        return None

    xs = []
    train_ys = []
    val_ys = []
    for row in rows:
        try:
            epoch = int(float(row.get("epoch") or 0))
        except (TypeError, ValueError):
            continue
        tr = row.get("train_loss") or ""
        va = row.get("val_loss") or ""
        try:
            tr_v = float(tr)
        except (TypeError, ValueError):
            tr_v = None
        if tr_v is not None and not math.isfinite(float(tr_v)):
            tr_v = None
        try:
            va_v = float(va)
        except (TypeError, ValueError):
            va_v = None
        if va_v is not None and not math.isfinite(float(va_v)):
            va_v = None
        if tr_v is None and va_v is None:
            continue
        xs.append(epoch)
        train_ys.append(tr_v)
        val_ys.append(va_v)

    if not xs:
        return None

    all_vals = [
        float(v) for v in train_ys + val_ys if v is not None and math.isfinite(float(v))
    ]
    if not all_vals:
        return None
    y_min = min(all_vals)
    y_max = max(all_vals)
    if abs(y_max - y_min) < 1e-12:
        y_max = y_min + 1.0

    try:
        from PIL import Image, ImageDraw
    except ImportError:
        logger.debug(
            "Pillow unavailable; skipping loss curve image rendering", exc_info=True
        )
        return None

    img = Image.new("RGB", (int(width), int(height)), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    margin = 48
    x0, y0 = margin, margin
    x1, y1 = int(width) - margin, int(height) - margin

    draw.rectangle([x0, y0, x1, y1], outline=(80, 80, 80), width=2)
    draw.text((x0, 10), "DinoKPSEG loss curve", fill=(20, 20, 20))

    x_min = min(xs)
    x_max = max(xs)
    if x_max == x_min:
        x_max = x_min + 1

    def to_xy(epoch: int, loss: float) -> tuple[int, int]:
        xf = (epoch - x_min) / (x_max - x_min)
        yf = (loss - y_min) / (y_max - y_min)
        px = int(x0 + xf * (x1 - x0))
        py = int(y1 - yf * (y1 - y0))
        return px, py

    def draw_series(values: Sequence[Optional[float]], color: Tuple[int, int, int]):
        pts = []
        for epoch, loss in zip(xs, values):
            if loss is None:
                pts.append(None)
                continue
            if not math.isfinite(float(loss)):
                pts.append(None)
                continue
            pts.append(to_xy(epoch, float(loss)))
        last = None
        for pt in pts:
            if pt is None:
                last = None
                continue
            if last is not None:
                draw.line([last, pt], fill=color, width=2)
            last = pt

    draw_series(train_ys, (35, 99, 229))
    if any(v is not None for v in val_ys):
        draw_series(val_ys, (229, 57, 53))

    # Legend
    draw.rectangle([x0 + 8, y0 + 8, x0 + 18, y0 + 18], fill=(35, 99, 229))
    draw.text((x0 + 24, y0 + 6), "train", fill=(20, 20, 20))
    draw.rectangle([x0 + 80, y0 + 8, x0 + 90, y0 + 18], fill=(229, 57, 53))
    draw.text((x0 + 96, y0 + 6), "val", fill=(20, 20, 20))

    arr = np.array(img, dtype=np.uint8, copy=True)
    tens = torch.from_numpy(arr).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
    return tens


def sanitize_tb_image_tensor(image: torch.Tensor) -> torch.Tensor:
    """Clamp and denoise tensorboard image tensors to avoid NaN cast warnings."""
    if not isinstance(image, torch.Tensor):
        raise TypeError("Expected a torch.Tensor image")
    out = image.detach().float().cpu()
    out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
    return out.clamp(0.0, 1.0)


def tb_add_image(
    tb_writer: SummaryWriter, tag: str, image: torch.Tensor, step: int
) -> None:
    tb_writer.add_image(tag, sanitize_tb_image_tensor(image), int(step))


def tb_add_images(
    tb_writer: SummaryWriter,
    tag: str,
    images: torch.Tensor,
    step: int,
) -> None:
    tb_writer.add_images(tag, sanitize_tb_image_tensor(images), int(step))


def compute_resize_hw(
    *, width: int, height: int, short_side: int, patch_size: int
) -> tuple[int, int]:
    if height <= width:
        scale = float(short_side) / max(1, int(height))
    else:
        scale = float(short_side) / max(1, int(width))
    new_w = max(
        int(patch_size),
        int(((width * scale) + patch_size - 1) // patch_size) * int(patch_size),
    )
    new_h = max(
        int(patch_size),
        int(((height * scale) + patch_size - 1) // patch_size) * int(patch_size),
    )
    return int(new_h), int(new_w)


def pil_to_tensor_rgb(pil: Any, *, out_hw: tuple[int, int]) -> Optional[torch.Tensor]:
    try:
        from PIL import ImageOps

        pil = ImageOps.exif_transpose(pil.convert("RGB"))
        out_h, out_w = int(out_hw[0]), int(out_hw[1])
        pil = pil.resize((out_w, out_h))
        arr = np.array(pil, dtype=np.uint8, copy=True)
        if arr.ndim != 3 or arr.shape[2] < 3:
            return None
        arr = arr[..., :3]
        return torch.from_numpy(arr).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        logger.debug("Failed to convert PIL image to RGB tensor", exc_info=True)
        return None


def log_example_images(
    tb_writer: SummaryWriter,
    *,
    tag: str,
    image_paths: list[Path],
    short_side: int,
    patch_size: int,
    max_images: int = 8,
) -> None:
    if not image_paths:
        return
    selected = image_paths[: max(0, int(max_images))]
    tensors = []
    for p in selected:
        try:
            from PIL import Image

            pil = Image.open(p)
        except (ImportError, OSError, ValueError):
            logger.debug("Failed to open example image %s", p, exc_info=True)
            continue
        out_hw = compute_resize_hw(
            width=pil.size[0],
            height=pil.size[1],
            short_side=int(short_side),
            patch_size=int(patch_size),
        )
        tens = pil_to_tensor_rgb(pil, out_hw=out_hw)
        if tens is None:
            continue
        tensors.append(tens.clamp(0.0, 1.0))

    if not tensors:
        return

    try:
        imgs = torch.stack(tensors, dim=0)
        grid = grid_images(imgs, nrow=min(4, int(imgs.shape[0])), pad=2, pad_value=0.0)
        tb_add_image(tb_writer, tag, grid, 0)
    except (RuntimeError, ValueError):
        logger.debug(
            "Failed to build uniform grid for %s; logging example images individually",
            tag,
            exc_info=True,
        )
        for idx, img in enumerate(tensors):
            tb_add_image(tb_writer, f"{tag}/{idx}", img, 0)


def log_training_config_and_model(
    tb_writer: SummaryWriter,
    *,
    head: torch.nn.Module,
    in_dim: int,
    config_entries: Sequence[Tuple[str, str]],
    tb_add_graph: bool,
) -> None:
    """Log training configuration text, model architecture, parameter counts, and optional graph."""
    for tag, value in config_entries:
        tb_writer.add_text(tag, value, 0)
    tb_writer.add_text("model/architecture", f"```\n{head}\n```", 0)
    try:
        total_params = int(sum(p.numel() for p in head.parameters()))
        trainable_params = int(
            sum(p.numel() for p in head.parameters() if p.requires_grad)
        )
        tb_writer.add_scalar("model/params_total", total_params, 0)
        tb_writer.add_scalar("model/params_trainable", trainable_params, 0)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        logger.debug(
            "Failed to log model parameter counts to TensorBoard", exc_info=True
        )
    # Optional: export the computation graph (can be expensive / crash-prone on some builds).
    if bool(tb_add_graph) or os.environ.get(
        "ANNOLID_TB_ADD_GRAPH", ""
    ).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        try:
            cpu_head = copy.deepcopy(head).cpu().eval()
            dummy = torch.zeros((1, int(in_dim), 2, 2), dtype=torch.float32)
            tb_writer.add_graph(cpu_head, dummy)
            tb_writer.add_text(
                "model/graph", "Graph exported via SummaryWriter.add_graph()", 0
            )
        except Exception as exc:
            logger.debug("TensorBoard add_graph export failed", exc_info=True)
            tb_writer.add_text("model/graph_error", f"{type(exc).__name__}: {exc}", 0)


def log_dataset_audit_to_tb(
    tb_writer: SummaryWriter,
    *,
    output_dir: Path,
    source_yaml: Path,
    label_format: str,
    instance_mode: str,
    bbox_scale: float,
    train_images: Sequence[Path],
    val_images: Sequence[Path],
    kpt_count: int,
    kpt_dims: int,
    keypoint_names: Optional[Sequence[str]],
    seed: int,
) -> None:
    """Run YOLO pose dataset audit and log summary/health overlays to TensorBoard."""
    try:
        from annolid.segmentation.dino_kpseg.dataset_tools import (
            audit_yolo_pose_dataset,
            log_dataset_health,
        )

        if label_format != "yolo":
            raise RuntimeError("Dataset audit currently requires a YOLO pose dataset.")

        audit_report = audit_yolo_pose_dataset(
            source_yaml,
            split="both",
            instance_mode=str(instance_mode),
            bbox_scale=float(bbox_scale),
        )
        audit_path = output_dir / "dataset_audit.json"
        audit_path.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
        tb_writer.add_text(
            "dataset/audit_summary",
            json.dumps(audit_report.get("splits", {}), indent=2),
            0,
        )
        log_dataset_health(
            tb_writer=tb_writer,
            report=audit_report,
            split_name="train",
            image_paths=list(train_images),
            kpt_count=int(kpt_count),
            kpt_dims=int(kpt_dims),
            keypoint_names=list(keypoint_names or []),
            max_images=12,
            seed=int(seed),
            tag_prefix="dataset",
        )
        if val_images:
            log_dataset_health(
                tb_writer=tb_writer,
                report=audit_report,
                split_name="val",
                image_paths=list(val_images),
                kpt_count=int(kpt_count),
                kpt_dims=int(kpt_dims),
                keypoint_names=list(keypoint_names or []),
                max_images=12,
                seed=int(seed),
                tag_prefix="dataset",
            )
    except Exception as exc:
        logger.debug("Dataset audit logging failed", exc_info=True)
        tb_writer.add_text(
            "dataset/audit_error",
            f"{type(exc).__name__}: {exc}",
            0,
        )


def log_initial_projector_embeddings(
    tb_writer: SummaryWriter,
    *,
    tb_dir: Path,
    tb_projector_split: str,
    train_images: Sequence[Path],
    val_images: Sequence[Path],
    train_label_paths: Optional[List[Optional[Path]]],
    val_label_paths: Optional[List[Optional[Path]]],
    has_val: bool,
    kpt_count: int,
    kpt_dims: int,
    radius_px: float,
    extractor: Any,
    label_format: str,
    keypoint_names: Optional[Sequence[str]],
    flip_idx: Optional[Sequence[int]],
    cache_dir: Optional[Path],
    mask_type: str,
    heatmap_sigma_px: Optional[float],
    instance_mode: str,
    bbox_scale: float,
    feature_merge: str,
    tb_projector_max_images: int,
    tb_projector_max_patches: int,
    tb_projector_per_image_per_keypoint: int,
    tb_projector_pos_threshold: float,
    tb_projector_add_negatives: bool,
    tb_projector_neg_threshold: float,
    tb_projector_negatives_per_image: int,
    tb_projector_crop_px: int,
    tb_projector_sprite_border_px: int,
    seed: int,
) -> None:
    """Export initial non-augmented patch embeddings to TensorBoard Projector."""
    try:
        from annolid.segmentation.dino_kpseg.tensorboard_embeddings import (
            add_dino_kpseg_projector_embeddings,
        )

        kpt_names = (
            list(keypoint_names)
            if keypoint_names
            else [f"kpt_{i}" for i in range(int(kpt_count))]
        )
        split_pref = str(tb_projector_split or "val").strip().lower()
        splits: list[tuple[str, list[Path], Optional[List[Optional[Path]]]]] = []
        if split_pref == "both":
            splits = [("train", list(train_images), train_label_paths)]
            if has_val:
                splits.append(("val", list(val_images), val_label_paths))
        elif split_pref == "train":
            splits = [("train", list(train_images), train_label_paths)]
        else:
            splits = [
                (
                    "val",
                    list(val_images) if has_val else list(train_images),
                    val_label_paths if has_val else train_label_paths,
                )
            ]

        for split_name, paths, split_label_paths in splits:
            if not paths:
                continue
            # Use a deterministic, non-augmented dataset for embeddings even
            # when training uses augmentations; this keeps the projector view
            # stable and allows feature caching when enabled.
            ds_obj = DinoKPSEGPoseDataset(
                list(paths),
                kpt_count=kpt_count,
                kpt_dims=kpt_dims,
                radius_px=radius_px,
                extractor=extractor,
                label_format=str(label_format),
                label_paths=split_label_paths,
                keypoint_names=list(keypoint_names) if keypoint_names else None,
                flip_idx=flip_idx,
                augment=DinoKPSEGAugmentConfig(enabled=False),
                cache_dir=cache_dir,
                mask_type=str(mask_type),
                heatmap_sigma_px=heatmap_sigma_px,
                instance_mode=str(instance_mode),
                bbox_scale=float(bbox_scale),
                return_images=True,
                feature_merge=str(feature_merge),
            )
            add_dino_kpseg_projector_embeddings(
                tb_writer,
                log_dir=tb_dir,
                split=str(split_name),
                ds=ds_obj,
                keypoint_names=kpt_names,
                max_images=int(tb_projector_max_images),
                max_patches=int(tb_projector_max_patches),
                per_image_per_keypoint=int(tb_projector_per_image_per_keypoint),
                pos_threshold=float(tb_projector_pos_threshold),
                add_negatives=bool(tb_projector_add_negatives),
                neg_threshold=float(tb_projector_neg_threshold),
                negatives_per_image=int(tb_projector_negatives_per_image),
                crop_px=int(tb_projector_crop_px),
                sprite_border_px=int(tb_projector_sprite_border_px),
                seed=int(seed),
                tag=f"dino_kpseg/patch_embeddings/{split_name}",
                predict_probs_patch=None,
                write_csv=True,
            )
    except Exception as exc:
        logger.debug("Initial TensorBoard projector export failed", exc_info=True)
        tb_writer.add_text(
            "tensorboard/projector_error",
            f"{type(exc).__name__}: {exc}",
            0,
        )


def log_train_batch0_qualitative(
    tb_writer: SummaryWriter,
    *,
    epoch: int,
    logits: torch.Tensor,
    probs: torch.Tensor,
    masks: torch.Tensor,
    image_batch: Any,
) -> float:
    """Log batch-0 dice scalars, histograms, heatmaps, and overlay previews; return mean dice."""
    with torch.no_grad():
        probs0 = torch.sigmoid(logits[0]).detach()
        masks0 = masks[0].detach()
        preds = (probs0 >= 0.5).to(dtype=masks0.dtype)
        inter = (preds * masks0).sum(dim=(1, 2))
        denom = preds.sum(dim=(1, 2)) + masks0.sum(dim=(1, 2))
        dice = (2.0 * inter) / torch.clamp(denom, min=1e-8)
        dice_mean_val = float(dice.mean().item())
        tb_writer.add_scalar("metrics/dice_mean_train_batch0", dice_mean_val, epoch)
        tb_writer.add_scalar(
            "metrics/dice_min_train_batch0", float(dice.min().item()), epoch
        )
        tb_writer.add_scalar(
            "metrics/dice_max_train_batch0", float(dice.max().item()), epoch
        )

        # Histograms (bounded to first batch per epoch)
        try:
            tb_writer.add_histogram(
                "debug/logits",
                logits[0].detach().float().cpu(),
                epoch,
            )
            tb_writer.add_histogram(
                "debug/probs",
                probs[0].detach().float().cpu(),
                epoch,
            )
        except (RuntimeError, TypeError, ValueError):
            logger.debug(
                "Failed to log batch0 TensorBoard histograms at epoch=%d",
                int(epoch),
                exc_info=True,
            )

        # Images: keypoint heatmaps at patch resolution.
        k = int(min(8, int(masks0.shape[0])))
        try:
            imgs = torch.cat([masks0[:k], probs0[:k]], dim=0).detach().float().cpu()
            imgs = imgs.unsqueeze(1).clamp(0.0, 1.0)  # (2k,1,H,W)
            grid = grid_images(imgs, nrow=k, pad=2, pad_value=0.0)
            tb_add_image(tb_writer, "qual/gt_then_pred_batch0", grid, epoch)
        except (RuntimeError, TypeError, ValueError):
            logger.debug(
                "Failed to log batch0 heatmap grid at epoch=%d",
                int(epoch),
                exc_info=True,
            )

        # Example input image + overlays (if available from the dataset).
        if isinstance(image_batch, torch.Tensor) and image_batch.ndim == 4:
            img0 = image_batch[0].detach().float().cpu().clamp(0.0, 1.0)  # 3HW
            tb_add_image(tb_writer, "qual/image_batch0", img0, epoch)

            prob_mean = probs0.detach().float().cpu().mean(dim=0)  # HW
            pmin = float(prob_mean.min().item())
            pmax = float(prob_mean.max().item())
            prob_norm = (prob_mean - pmin) / max(pmax - pmin, 1e-6)

            gt_sum = masks0.detach().float().cpu().sum(dim=0)
            gmin = float(gt_sum.min().item())
            gmax = float(gt_sum.max().item())
            gt_norm = (gt_sum - gmin) / max(gmax - gmin, 1e-6)

            tb_add_image(
                tb_writer, "qual/pred_mean_batch0", prob_norm.unsqueeze(0), epoch
            )
            tb_add_image(tb_writer, "qual/gt_sum_batch0", gt_norm.unsqueeze(0), epoch)

            # Upsample patch-grid maps to image resolution for overlays.
            try:
                target_hw = (int(img0.shape[1]), int(img0.shape[2]))
                prob_up = F.interpolate(
                    prob_norm.unsqueeze(0).unsqueeze(0),
                    size=target_hw,
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].clamp(0.0, 1.0)
                gt_up = F.interpolate(
                    gt_norm.unsqueeze(0).unsqueeze(0),
                    size=target_hw,
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].clamp(0.0, 1.0)
                tb_add_image(
                    tb_writer, "qual/pred_mean_up_batch0", prob_up.unsqueeze(0), epoch
                )
                tb_add_image(
                    tb_writer, "qual/gt_sum_up_batch0", gt_up.unsqueeze(0), epoch
                )
            except (RuntimeError, ValueError):
                logger.debug(
                    "Failed to upsample batch0 probability overlay at epoch=%d",
                    int(epoch),
                    exc_info=True,
                )
                prob_up = prob_norm

            overlay = img0.clone()
            alpha = (0.55 * prob_up).clamp(0.0, 0.55)  # HW
            overlay[0] = overlay[0] * (1.0 - alpha) + alpha * 1.0
            overlay[1] = overlay[1] * (1.0 - alpha)
            overlay[2] = overlay[2] * (1.0 - alpha)
            tb_add_image(
                tb_writer,
                "qual/overlay_pred_mean_batch0",
                overlay.clamp(0.0, 1.0),
                epoch,
            )
    return dice_mean_val


def log_epoch_val_metrics_and_overlays(
    tb_writer: SummaryWriter,
    *,
    epoch: int,
    epochs: int,
    val_loss: float,
    dice_mean: float,
    iou_mean: float,
    precision_mean: float,
    recall_mean: float,
    peak_dist_px_mean: float,
    map50: Optional[float],
    map5095: Optional[float],
    precision_pose_mean: Optional[float],
    recall_pose_mean: Optional[float],
    valid_kpt: torch.Tensor,
    pck_summary: Optional[Mapping[str, Any]],
    pck_thresholds: Sequence[float],
    swap_rate: Optional[float],
    keypoint_names: Optional[Sequence[str]],
    kpt_count: int,
    dice: torch.Tensor,
    iou: torch.Tensor,
    coord_err_sum: torch.Tensor,
    coord_err_count: torch.Tensor,
    error_samples: List[Tuple[float, torch.Tensor]],
    pred_overlays: Sequence[torch.Tensor],
    tb_projector: bool,
    val_ds: Optional[Any],
    tb_dir: Path,
    device_str: str,
    head: torch.nn.Module,
    ema_head: Optional[torch.nn.Module],
    tb_projector_max_images: int,
    tb_projector_max_patches: int,
    tb_projector_per_image_per_keypoint: int,
    tb_projector_pos_threshold: float,
    tb_projector_add_negatives: bool,
    tb_projector_neg_threshold: float,
    tb_projector_negatives_per_image: int,
    tb_projector_crop_px: int,
    tb_projector_sprite_border_px: int,
    seed: int,
) -> None:
    """Log validation scalars, per-keypoint breakdown, overlays, and periodic embeddings."""
    tb_writer.add_scalar("loss/val", val_loss, epoch)
    tb_writer.add_scalar("val/dice_mean", dice_mean, epoch)
    tb_writer.add_scalar("val/iou_mean", iou_mean, epoch)
    tb_writer.add_scalar("val/precision_mean", precision_mean, epoch)
    tb_writer.add_scalar("val/recall_mean", recall_mean, epoch)
    tb_writer.add_scalar("val/peak_dist_px_mean", peak_dist_px_mean, epoch)
    if map50 is not None and map5095 is not None:
        tb_writer.add_scalar("metrics/mAP50(P)", float(map50), epoch)
        tb_writer.add_scalar("metrics/mAP50-95(P)", float(map5095), epoch)
    if precision_pose_mean is not None and recall_pose_mean is not None:
        tb_writer.add_scalar("metrics/precision(P)", float(precision_pose_mean), epoch)
        tb_writer.add_scalar("metrics/recall(P)", float(recall_pose_mean), epoch)
    tb_writer.add_scalar(
        "val/keypoints_present_frac",
        float(valid_kpt.float().mean().item()),
        epoch,
    )
    if pck_summary:
        pck_vals: Dict[str, Any] = dict(pck_summary.get("pck") or {})
        for thr in pck_thresholds:
            key = str(float(thr))
            if key in pck_vals and pck_vals[key] is not None:
                tb_writer.add_scalar(
                    f"val/pck@{int(thr)}px",
                    float(pck_vals[key]),
                    epoch,
                )
        if swap_rate is not None:
            tb_writer.add_scalar("val/swap_rate", float(swap_rate), epoch)
        per_kpt = (
            pck_summary.get("per_keypoint")
            if isinstance(pck_summary, Mapping)
            else None
        )
        if isinstance(per_kpt, Mapping):
            for name, stats in per_kpt.items():
                if not isinstance(stats, Mapping):
                    continue
                for thr in pck_thresholds:
                    key = str(float(thr))
                    pck_k = (stats.get("pck") or {}).get(key)
                    if pck_k is None:
                        continue
                    tb_writer.add_scalar(
                        f"val/pck@{int(thr)}px/{name}",
                        float(pck_k),
                        epoch,
                    )
    # Per-keypoint metrics
    names = list(keypoint_names or [])
    for i in range(int(kpt_count)):
        name = names[i] if i < len(names) else f"kp_{i}"
        tb_writer.add_scalar(f"val/dice/{name}", float(dice[i].item()), epoch)
        tb_writer.add_scalar(f"val/iou/{name}", float(iou[i].item()), epoch)
        if coord_err_count[i] > 0:
            tb_writer.add_scalar(
                f"val/coord_error_px/{name}",
                float((coord_err_sum[i] / coord_err_count[i]).item()),
                epoch,
            )
    if error_samples:
        error_samples.sort(key=lambda x: x[0], reverse=True)
        overlay_stack = stack_chw_images_with_padding(
            [sample[1] for sample in error_samples],
            pad_value=0.0,
        ).clamp(0.0, 1.0)
        tb_add_images(tb_writer, "val/error_overlays", overlay_stack, epoch)
    if pred_overlays:
        tb_add_images(
            tb_writer,
            "val/pred_overlays",
            stack_chw_images_with_padding(pred_overlays, pad_value=0.0).clamp(0.0, 1.0),
            epoch,
        )
    if bool(tb_projector) and val_ds is not None:
        interval = 5
        if (
            int(epoch) == 1
            or int(epoch) % int(interval) == 0
            or int(epoch) == int(epochs)
        ):
            try:
                from annolid.segmentation.dino_kpseg.tensorboard_embeddings import (
                    add_dino_kpseg_projector_embeddings,
                )

                def _predict_probs_patch(feats: torch.Tensor) -> torch.Tensor:
                    x = feats.unsqueeze(0).to(device_str, dtype=torch.float32)
                    model_for_pred = ema_head if ema_head is not None else head
                    logits = model_for_pred(x)
                    logits = logits[0].to("cpu")
                    return torch.sigmoid(logits)

                split_tag = f"val_epoch_{int(epoch):03d}"
                add_dino_kpseg_projector_embeddings(
                    tb_writer,
                    log_dir=tb_dir,
                    split=split_tag,
                    ds=val_ds,
                    keypoint_names=(
                        list(keypoint_names)
                        if keypoint_names
                        else [f"kpt_{i}" for i in range(int(kpt_count))]
                    ),
                    max_images=min(int(tb_projector_max_images), 32),
                    max_patches=min(int(tb_projector_max_patches), 2000),
                    per_image_per_keypoint=int(tb_projector_per_image_per_keypoint),
                    pos_threshold=float(tb_projector_pos_threshold),
                    add_negatives=bool(tb_projector_add_negatives),
                    neg_threshold=float(tb_projector_neg_threshold),
                    negatives_per_image=int(tb_projector_negatives_per_image),
                    crop_px=int(tb_projector_crop_px),
                    sprite_border_px=int(tb_projector_sprite_border_px),
                    seed=int(seed),
                    tag=f"dino_kpseg/patch_embeddings/{split_tag}",
                    predict_probs_patch=_predict_probs_patch,
                    write_csv=True,
                    global_step=int(epoch),
                )
            except Exception as exc:
                logger.debug(
                    "Epoch %d TensorBoard projector export failed",
                    int(epoch),
                    exc_info=True,
                )
                tb_writer.add_text(
                    "tensorboard/projector_error",
                    f"{type(exc).__name__}: {exc}",
                    epoch,
                )


# Backward-compatible underscore aliases used by train.py and callers/tests.
_grid_images = grid_images
_stack_chw_images_with_padding = stack_chw_images_with_padding
_overlay_keypoints = overlay_keypoints
_draw_loss_curve_image = draw_loss_curve_image
_sanitize_tb_image_tensor = sanitize_tb_image_tensor
_tb_add_image = tb_add_image
_tb_add_images = tb_add_images
_compute_resize_hw = compute_resize_hw
_pil_to_tensor_rgb = pil_to_tensor_rgb
_log_example_images = log_example_images
