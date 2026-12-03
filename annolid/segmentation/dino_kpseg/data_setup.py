"""Dataset/DataLoader setup, head/EMA construction, runtime utilities, and run metadata.

Centralizes runtime device/seed/thread helpers, padded batch collation,
dataset label preflight validation, feature-cache fingerprinting,
dataset/DataLoader assembly, DinoKPSEG head + EMA construction,
and ``args.yaml`` / TensorBoard config serialization for
:mod:`annolid.segmentation.dino_kpseg.train`.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import os
from pathlib import Path
import random
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from annolid.segmentation.dino_kpseg import defaults as dino_defaults
from annolid.segmentation.dino_kpseg.data import (
    DinoKPSEGAugmentConfig,
    DinoKPSEGPoseDataset,
    summarize_labelme_pose_labels,
    summarize_yolo_pose_labels,
)
from annolid.segmentation.dino_kpseg.model import (
    DinoKPSEGAlignedHead,
    DinoKPSEGHRNetHead,
    DinoKPSEGMultiTaskHead,
    DinoKPSEGRelationalHead,
)
from annolid.segmentation.dino_kpseg.schedules import (
    resolve_dataloader_persistence,
    resolve_dataloader_workers,
)
from annolid.utils.atomic_io import atomic_write_text
from annolid.utils.logger import logger

__all__ = [
    "build_feature_cache_dir",
    "build_kpseg_head_and_ema",
    "build_pose_dataloaders",
    "build_pose_datasets",
    "build_tb_config_entries",
    "build_training_args_yaml_text",
    "clear_device_cache",
    "configure_torch_threads",
    "default_device",
    "dinokpseg_worker_init_fn",
    "ensure_dir",
    "is_oom_error",
    "pad_collate",
    "set_global_seed",
    "validate_pose_dataset_labels",
    "write_run_config_and_dataset_snapshot",
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def pad_collate(samples: list[dict], *, patch_size: int) -> dict:
    if not samples:
        raise ValueError("No samples to collate")

    feats0 = samples[0].get("feats")
    masks0 = samples[0].get("masks")
    if not isinstance(feats0, torch.Tensor) or feats0.ndim != 3:
        raise ValueError("Sample feats must be a CHW torch.Tensor")
    if not isinstance(masks0, torch.Tensor) or masks0.ndim != 3:
        raise ValueError("Sample masks must be a KHW torch.Tensor")

    b = len(samples)
    c = int(feats0.shape[0])
    k = int(masks0.shape[0])
    hs: List[int] = []
    ws: List[int] = []
    for s in samples:
        feats = s.get("feats")
        masks = s.get("masks")
        if not isinstance(feats, torch.Tensor) or feats.ndim != 3:
            raise ValueError("Sample feats must be a CHW torch.Tensor")
        if not isinstance(masks, torch.Tensor) or masks.ndim != 3:
            raise ValueError("Sample masks must be a KHW torch.Tensor")
        if int(feats.shape[0]) != c:
            raise ValueError("Mismatched feature channels in batch")
        if int(masks.shape[0]) != k:
            raise ValueError("Mismatched keypoint count in batch")
        hs.append(int(feats.shape[1]))
        ws.append(int(feats.shape[2]))

    h_max = max(1, max(hs))
    w_max = max(1, max(ws))
    feats_bchw = torch.zeros((b, c, h_max, w_max), dtype=feats0.dtype)
    masks_bkhw = torch.zeros((b, k, h_max, w_max), dtype=masks0.dtype)
    valid_mask = torch.zeros((b, 1, h_max, w_max), dtype=torch.bool)

    coords_list: List[torch.Tensor] = []
    coord_mask_list: List[torch.Tensor] = []

    have_images = any(isinstance(s.get("image"), torch.Tensor) for s in samples)
    images_bchw = None
    if have_images:
        images_bchw = torch.zeros(
            (b, 3, h_max * int(patch_size), w_max * int(patch_size)),
            dtype=torch.float32,
        )

    have_gt = any("gt_instances" in s for s in samples)
    have_hw = any("image_hw" in s for s in samples)
    gt_instances_batch: list[list[np.ndarray]] = []
    image_hw_batch: list[tuple[int, int]] = []

    for idx, s in enumerate(samples):
        feats = s["feats"]
        masks = s["masks"]
        h_i = int(feats.shape[1])
        w_i = int(feats.shape[2])
        feats_bchw[idx, :, :h_i, :w_i] = feats
        masks_bkhw[idx, :, :h_i, :w_i] = masks
        valid_mask[idx, 0, :h_i, :w_i] = True

        coords = s.get("coords")
        coord_mask = s.get("coord_mask")
        if isinstance(coords, torch.Tensor):
            coords_list.append(coords)
        else:
            coords_list.append(torch.zeros((k, 2), dtype=torch.float32))
        if isinstance(coord_mask, torch.Tensor):
            coord_mask_list.append(coord_mask)
        else:
            coord_mask_list.append(torch.zeros((k,), dtype=torch.float32))

        if images_bchw is not None:
            img = s.get("image")
            if (
                isinstance(img, torch.Tensor)
                and img.ndim == 3
                and int(img.shape[0]) == 3
            ):
                images_bchw[idx, :, : int(img.shape[1]), : int(img.shape[2])] = img.to(
                    dtype=torch.float32
                )
        if have_gt:
            gt_instances = s.get("gt_instances")
            if isinstance(gt_instances, list):
                gt_instances_batch.append(gt_instances)
            else:
                gt_instances_batch.append([])
        if have_hw:
            image_hw = s.get("image_hw")
            parsed = None
            if isinstance(image_hw, (list, tuple)) and len(image_hw) == 2:
                parsed = (int(image_hw[0]), int(image_hw[1]))
            elif isinstance(image_hw, np.ndarray) and int(image_hw.size) == 2:
                flat = image_hw.reshape(-1).tolist()
                parsed = (int(flat[0]), int(flat[1]))
            elif isinstance(image_hw, torch.Tensor) and int(image_hw.numel()) == 2:
                flat = image_hw.reshape(-1).detach().cpu().tolist()
                parsed = (int(flat[0]), int(flat[1]))
            if parsed is None:
                image_hw_batch.append((0, 0))
            else:
                image_hw_batch.append((int(parsed[0]), int(parsed[1])))

    coords_bk2 = torch.stack(coords_list, dim=0).to(dtype=torch.float32)
    coord_mask_bk = torch.stack(coord_mask_list, dim=0).to(dtype=torch.float32)
    key_padding_mask = (~valid_mask.view(b, -1)).contiguous()

    batch: Dict[str, Any] = {
        "feats": feats_bchw,
        "masks": masks_bkhw,
        "coords": coords_bk2,
        "coord_mask": coord_mask_bk,
        "valid_mask": valid_mask,
        "key_padding_mask": key_padding_mask,
    }
    if images_bchw is not None:
        batch["image"] = images_bchw
    if have_gt:
        batch["gt_instances"] = gt_instances_batch
    if have_hw:
        batch["image_hw"] = image_hw_batch
    return batch


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_global_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    try:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except (AttributeError, RuntimeError):
        logger.debug("Unable to configure cuDNN deterministic flags", exc_info=True)


def configure_torch_threads(
    *,
    max_cpu_threads: int,
    max_interop_threads: int,
) -> tuple[int, int]:
    cpu_cap = max(1, int(max_cpu_threads))
    interop_cap = max(1, int(max_interop_threads))
    cpu_count = int(os.cpu_count() or 1)
    num_threads = max(1, min(cpu_count, cpu_cap))
    try:
        torch.set_num_threads(int(num_threads))
    except (RuntimeError, ValueError):
        logger.debug(
            "Failed to set torch intra-op thread count to %d",
            int(num_threads),
            exc_info=True,
        )
    try:
        torch.set_num_interop_threads(int(interop_cap))
    except (RuntimeError, ValueError):
        # This may fail when interop threads were already configured.
        logger.debug(
            "Failed to set torch inter-op thread count to %d",
            int(interop_cap),
            exc_info=True,
        )
    return int(num_threads), int(interop_cap)


def dinokpseg_worker_init_fn(worker_id: int) -> None:
    """Ensure each DataLoader worker gets an independent deterministic RNG."""
    _ = worker_id
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is None:
        return
    dataset = worker_info.dataset
    if hasattr(dataset, "rng"):
        dataset.rng = np.random.default_rng(int(worker_info.seed))


def is_oom_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return ("out of memory" in text) or ("cuda oom" in text)


def clear_device_cache(device_str: str) -> None:
    try:
        gc.collect()
    except (OSError, RuntimeError):
        logger.debug("gc.collect() failed while clearing device cache", exc_info=True)
    if str(device_str).startswith("cuda"):
        try:
            torch.cuda.empty_cache()
        except (AttributeError, RuntimeError):
            logger.debug(
                "Failed to clear CUDA cache for %s",
                device_str,
                exc_info=True,
            )
    if str(device_str).startswith("mps"):
        try:
            torch.mps.empty_cache()
        except (AttributeError, RuntimeError):
            logger.debug(
                "Failed to clear MPS cache for %s",
                device_str,
                exc_info=True,
            )


def validate_pose_dataset_labels(
    *,
    data_format_norm: str,
    train_images: Sequence[Path],
    train_label_paths: Optional[Sequence[Optional[Path]]],
    keypoint_names: Optional[Sequence[str]],
    kpt_count: int,
    kpt_dims: int,
) -> None:
    """Validate that training split contains at least one usable pose annotation."""
    if data_format_norm == "labelme":
        summary_lm = summarize_labelme_pose_labels(
            list(train_images),
            label_paths=(
                list(train_label_paths) if train_label_paths is not None else None
            ),
            keypoint_names=list(keypoint_names or []),
            kpt_dims=kpt_dims,
            max_issues=8,
        )
        if summary_lm.images_with_pose_instances <= 0:
            details = (
                "\n".join(summary_lm.example_issues)
                if summary_lm.example_issues
                else "(no details)"
            )
            raise ValueError(
                "No valid LabelMe pose labels found for DinoKPSEG training.\n\n"
                f"- images_total: {summary_lm.images_total}\n"
                f"- label_files_found: {summary_lm.label_files_found}\n"
                f"- images_with_pose_instances: {summary_lm.images_with_pose_instances}\n"
                f"- invalid_shapes_total: {summary_lm.invalid_shapes_total}\n\n"
                f"Examples:\n{details}\n\n"
                "Expected LabelMe JSON shapes with:\n"
                "  - point shapes: keypoints (label must match keypoint name)\n"
                "  - polygon shapes: optional instance segmentation (used for bbox crops)\n"
                "  - group_id: to associate shapes into instances\n"
            )
        if summary_lm.label_files_found < summary_lm.images_total:
            logger.warning(
                "DinoKPSEG dataset has %d/%d images missing LabelMe JSONs (first few issues: %s)",
                summary_lm.images_total - summary_lm.label_files_found,
                summary_lm.images_total,
                "; ".join(summary_lm.example_issues[:3]),
            )
        return

    summary = summarize_yolo_pose_labels(
        list(train_images),
        kpt_count=kpt_count,
        kpt_dims=kpt_dims,
        max_issues=8,
    )
    if summary.images_with_pose_instances <= 0:
        details = (
            "\n".join(summary.example_issues)
            if summary.example_issues
            else "(no details)"
        )
        raise ValueError(
            "No valid YOLO pose labels found for DinoKPSEG training.\n\n"
            f"- images_total: {summary.images_total}\n"
            f"- label_files_found: {summary.label_files_found}\n"
            f"- images_with_pose_instances: {summary.images_with_pose_instances}\n"
            f"- invalid_lines_total: {summary.invalid_lines_total}\n\n"
            f"Examples:\n{details}\n\n"
            "Expected each label file to contain YOLO pose lines:\n"
            "  cls x y w h (kpt_count * kpt_dims)\n"
        )
    if summary.label_files_found < summary.images_total:
        logger.warning(
            "DinoKPSEG dataset has %d/%d images missing label files (first few issues: %s)",
            summary.images_total - summary.label_files_found,
            summary.images_total,
            "; ".join(summary.example_issues[:3]),
        )


def build_feature_cache_dir(
    *,
    model_name: str,
    short_side: int,
    layers: Tuple[int, ...],
    feature_merge: str,
    cache_features: bool = True,
    cache_root: Optional[Path] = None,
) -> Optional[Path]:
    """Compute and create the fingerprinted feature cache directory."""
    if not bool(cache_features):
        return None
    root = (
        Path(cache_root)
        if cache_root is not None
        else Path.home() / ".cache" / "annolid" / "dinokpseg" / "features"
    )
    cache_fingerprint = hashlib.sha1(
        f"{model_name}|{short_side}|{layers}|{feature_merge}".encode(
            "utf-8", errors="ignore"
        ),
        usedforsecurity=False,
    ).hexdigest()[:12]
    cache_dir = root / cache_fingerprint
    ensure_dir(cache_dir)
    return cache_dir


def build_pose_datasets(
    *,
    train_images: Sequence[Path],
    val_images: Sequence[Path],
    kpt_count: int,
    kpt_dims: int,
    radius_px: float,
    extractor: Any,
    label_format: str,
    train_label_paths: Optional[Sequence[Optional[Path]]],
    val_label_paths: Optional[Sequence[Optional[Path]]],
    keypoint_names: Optional[Sequence[str]],
    flip_idx: Optional[Sequence[int]],
    augment_cfg: DinoKPSEGAugmentConfig,
    cache_dir: Optional[Path],
    mask_type: str,
    heatmap_sigma_px: Optional[float],
    instance_mode: str,
    bbox_scale: float,
    feature_merge: str,
) -> Tuple[DinoKPSEGPoseDataset, Optional[DinoKPSEGPoseDataset]]:
    """Build training and optional validation :class:`DinoKPSEGPoseDataset` instances."""
    train_ds = DinoKPSEGPoseDataset(
        list(train_images),
        kpt_count=kpt_count,
        kpt_dims=kpt_dims,
        radius_px=radius_px,
        extractor=extractor,
        label_format=str(label_format),
        label_paths=list(train_label_paths) if train_label_paths is not None else None,
        keypoint_names=list(keypoint_names) if keypoint_names is not None else None,
        flip_idx=list(flip_idx) if flip_idx is not None else None,
        augment=augment_cfg,
        cache_dir=cache_dir,
        mask_type=str(mask_type),
        heatmap_sigma_px=heatmap_sigma_px,
        instance_mode=str(instance_mode),
        bbox_scale=float(bbox_scale),
        return_images=True,
        feature_merge=str(feature_merge),
    )
    val_ds = (
        DinoKPSEGPoseDataset(
            list(val_images),
            kpt_count=kpt_count,
            kpt_dims=kpt_dims,
            radius_px=radius_px,
            extractor=extractor,
            label_format=str(label_format),
            label_paths=list(val_label_paths) if val_label_paths is not None else None,
            keypoint_names=list(keypoint_names) if keypoint_names is not None else None,
            flip_idx=list(flip_idx) if flip_idx is not None else None,
            augment=DinoKPSEGAugmentConfig(enabled=False),
            cache_dir=cache_dir,
            mask_type=str(mask_type),
            heatmap_sigma_px=heatmap_sigma_px,
            instance_mode=str(instance_mode),
            bbox_scale=float(bbox_scale),
            return_images=True,
            return_keypoints=True,
            feature_merge=str(feature_merge),
        )
        if val_images
        else None
    )
    return train_ds, val_ds


def build_pose_dataloaders(
    *,
    train_ds: Any,
    val_ds: Optional[Any],
    batch_size: int,
    patch_size: int,
    dataloader_workers: int,
    configured_threads: int,
    radius_schedule: str,
    augment_enabled: bool,
    aug_start_epoch: int,
    aug_stop_epoch: int,
    no_aug_epoch: int,
    device_str: str,
) -> Tuple[DataLoader, Optional[DataLoader], int, int, bool]:
    """Construct padded train/val DataLoaders with safe worker persistence policy."""

    def collate_fn(batch: list[dict]) -> dict:
        return pad_collate(batch, patch_size=int(patch_size))

    train_workers = resolve_dataloader_workers(
        requested_workers=int(dataloader_workers),
        dataset_len=len(train_ds),
        cpu_threads=int(configured_threads),
    )
    val_workers = resolve_dataloader_workers(
        requested_workers=int(dataloader_workers),
        dataset_len=(len(val_ds) if val_ds is not None else 0),
        cpu_threads=int(configured_threads),
    )
    train_persistent, val_persistent = resolve_dataloader_persistence(
        radius_schedule=str(radius_schedule or "none"),
        augment_enabled=bool(augment_enabled),
        aug_start_epoch=int(aug_start_epoch),
        aug_stop_epoch=int(aug_stop_epoch),
        no_aug_epoch=int(no_aug_epoch),
    )
    pin_memory = str(device_str).startswith("cuda")
    train_loader_kwargs: Dict[str, Any] = {
        "batch_size": max(1, int(batch_size)),
        "shuffle": True,
        "num_workers": int(train_workers),
        "collate_fn": collate_fn,
        "pin_memory": bool(pin_memory),
    }
    if int(train_workers) > 0:
        train_loader_kwargs["persistent_workers"] = bool(train_persistent)
        train_loader_kwargs["prefetch_factor"] = 2
        train_loader_kwargs["worker_init_fn"] = dinokpseg_worker_init_fn
    train_loader = DataLoader(train_ds, **train_loader_kwargs)

    val_loader_kwargs: Dict[str, Any] = {
        "batch_size": max(1, int(batch_size)),
        "shuffle": False,
        "num_workers": int(val_workers),
        "collate_fn": collate_fn,
        "pin_memory": bool(pin_memory),
    }
    if int(val_workers) > 0:
        val_loader_kwargs["persistent_workers"] = bool(val_persistent)
        val_loader_kwargs["prefetch_factor"] = 2
    val_loader = DataLoader(val_ds, **val_loader_kwargs) if val_ds is not None else None
    return train_loader, val_loader, int(train_workers), int(val_workers), pin_memory


def build_kpseg_head_and_ema(
    *,
    head_type_norm: str,
    in_dim: int,
    feature_align_dim: int,
    hidden_dim: int,
    kpt_count: int,
    attn_heads: int,
    attn_layers: int,
    orientation_anchor_idx: Sequence[int],
    device_str: str,
    use_ema: bool,
    ema_decay: float,
) -> Tuple[torch.nn.Module, Optional[torch.nn.Module], bool, float]:
    """Build the DinoKPSEG head (with optional feature alignment) and optional EMA copy."""
    core_in_dim = int(in_dim)
    if int(feature_align_dim) > 0 and int(feature_align_dim) != int(in_dim):
        core_in_dim = int(feature_align_dim)

    if head_type_norm == "relational":
        core_head: torch.nn.Module = DinoKPSEGRelationalHead(
            in_dim=int(core_in_dim),
            hidden_dim=int(hidden_dim),
            num_parts=int(kpt_count),
            num_heads=int(attn_heads),
            num_layers=int(attn_layers),
            orientation_anchor_idx=list(orientation_anchor_idx),
        )
    elif head_type_norm == "multitask":
        core_head = DinoKPSEGMultiTaskHead(
            in_dim=int(core_in_dim),
            hidden_dim=int(hidden_dim),
            num_parts=int(kpt_count),
        )
    else:
        core_head = DinoKPSEGHRNetHead(
            in_dim=int(core_in_dim),
            hidden_dim=int(hidden_dim),
            num_parts=int(kpt_count),
        )

    if int(feature_align_dim) > 0 and int(feature_align_dim) != int(in_dim):
        head: torch.nn.Module = DinoKPSEGAlignedHead(
            base_head=core_head,
            in_dim=int(in_dim),
            feature_dim=int(feature_align_dim),
        ).to(device_str)
    else:
        head = core_head.to(device_str)

    ema_enabled = bool(use_ema)
    resolved_ema_decay = float(ema_decay)
    if resolved_ema_decay <= 0.0 or resolved_ema_decay >= 1.0:
        resolved_ema_decay = float(dino_defaults.EMA_DECAY)
    ema_head: Optional[torch.nn.Module] = None
    if ema_enabled:
        ema_head = copy.deepcopy(head).to(device_str).eval()
        for p in ema_head.parameters():
            p.requires_grad_(False)
    return head, ema_head, ema_enabled, resolved_ema_decay


def build_training_args_yaml_text(
    *,
    data_yaml: Path,
    source_yaml: Path,
    output_dir: Path,
    data_format_norm: str,
    swap_ambiguity_frac: Optional[float],
    model_name: str,
    short_side: int,
    layers: Sequence[int],
    feature_merge: str,
    feature_align_dim: int,
    radius_px: float,
    radius_schedule: str,
    radius_start_px: Optional[float],
    radius_end_px: Optional[float],
    mask_type: str,
    heatmap_sigma_px: Optional[float],
    instance_mode: str,
    bbox_scale: float,
    head_type_norm: str,
    attn_heads: int,
    attn_layers: int,
    hidden_dim: int,
    bce_type: str,
    focal_alpha: float,
    focal_gamma: float,
    lr: float,
    batch_size: int,
    accumulate: int,
    grad_clip: float,
    balanced_bce: bool,
    max_pos_weight: float,
    cos_lr: bool,
    warmup_epochs: int,
    flat_epoch: int,
    lr_decay_start_epoch: int,
    scheduler_name: str,
    lr_final_frac: float,
    epochs: int,
    schedule_profile_norm: str,
    threshold: float,
    early_stop_patience: int,
    early_stop_min_delta: float,
    early_stop_min_epochs: int,
    best_metric: str,
    early_stop_metric: Optional[str],
    pck_weighted_weights: Sequence[float],
    coord_warmup_epochs: int,
    overfit_n: int,
    seed: Optional[int],
    tb_add_graph: bool,
    tb_projector: bool,
    tb_projector_split: str,
    tb_projector_max_images: int,
    tb_projector_max_patches: int,
    tb_projector_per_image_per_keypoint: int,
    tb_projector_pos_threshold: float,
    tb_projector_crop_px: int,
    tb_projector_sprite_border_px: int,
    tb_projector_add_negatives: bool,
    tb_projector_neg_threshold: float,
    tb_projector_negatives_per_image: int,
    dice_loss_weight: float,
    coord_loss_weight: float,
    coord_loss_type: str,
    obj_loss_weight: float,
    box_loss_weight: float,
    inst_loss_weight: float,
    multitask_aux_warmup_epochs: int,
    ema_enabled: bool,
    ema_decay: float,
    lr_pair_loss_weight: float,
    lr_pair_margin_px: float,
    lr_side_loss_weight: float,
    lr_side_loss_margin: float,
    lr_canonicalize_enabled: bool,
    log_every_steps: int,
    dataloader_workers: int,
    max_cpu_threads: int,
    max_interop_threads: int,
    auto_safe_mode: bool,
    freeze_bn_enabled: bool,
    augment_cfg: DinoKPSEGAugmentConfig,
    aug_start_epoch: int,
    aug_stop_epoch: int,
    no_aug_epoch: int,
    change_matcher: bool,
    matcher_change_epoch: int,
    iou_order_alpha: float,
) -> str:
    """Format the YOLO-compatible ``args.yaml`` payload for a DinoKPSEG run."""
    return "\n".join(
        [
            "mode: train",
            "task: dino_kpseg",
            f"data: {str(data_yaml)}",
            f"resolved_data: {str(source_yaml)}",
            f"resolved_data_snapshot: {str(output_dir / 'data_resolved.yaml')}",
            f"data_format: {str(data_format_norm)}",
            f"swap_ambiguity_frac: {swap_ambiguity_frac}",
            f"model_name: {model_name}",
            f"short_side: {short_side}",
            f"layers: {list(layers)}",
            f"feature_merge: {str(feature_merge)}",
            f"feature_align_dim: {int(feature_align_dim)}",
            f"radius_px: {radius_px}",
            f"radius_schedule: {str(radius_schedule)}",
            f"radius_start_px: {radius_start_px}",
            f"radius_end_px: {radius_end_px}",
            f"mask_type: {str(mask_type)}",
            f"heatmap_sigma_px: {heatmap_sigma_px}",
            f"instance_mode: {str(instance_mode)}",
            f"bbox_scale: {float(bbox_scale)}",
            f"head_type: {head_type_norm}",
            f"attn_heads: {int(attn_heads)}",
            f"attn_layers: {int(attn_layers)}",
            f"hidden_dim: {hidden_dim}",
            f"bce_type: {str(bce_type)}",
            f"focal_alpha: {float(focal_alpha)}",
            f"focal_gamma: {float(focal_gamma)}",
            f"lr0: {lr}",
            f"batch: {int(batch_size)}",
            f"accumulate: {int(accumulate)}",
            f"grad_clip: {float(grad_clip)}",
            f"balanced_bce: {bool(balanced_bce)}",
            f"max_pos_weight: {float(max_pos_weight)}",
            f"cos_lr: {bool(cos_lr)}",
            f"warmup_epochs: {int(warmup_epochs)}",
            f"flat_epoch: {int(flat_epoch)}",
            f"lr_decay_start_epoch: {int(lr_decay_start_epoch)}",
            f"lr_scheduler: {str(scheduler_name)}",
            f"lr_final_frac: {float(lr_final_frac)}",
            f"epochs: {epochs}",
            f"schedule_profile: {schedule_profile_norm}",
            f"threshold: {threshold}",
            f"early_stop_patience: {int(early_stop_patience)}",
            f"early_stop_min_delta: {float(early_stop_min_delta)}",
            f"early_stop_min_epochs: {int(early_stop_min_epochs)}",
            f"best_metric: {str(best_metric)}",
            f"early_stop_metric: {str(early_stop_metric) if early_stop_metric is not None else ''}",
            f"pck_weighted_weights: {','.join(str(float(w)) for w in pck_weighted_weights)}",
            f"coord_warmup_epochs: {int(coord_warmup_epochs)}",
            f"overfit_n: {int(overfit_n)}",
            f"seed: {seed}",
            f"tb_add_graph: {bool(tb_add_graph)}",
            f"tb_projector: {bool(tb_projector)}",
            f"tb_projector_split: {str(tb_projector_split)}",
            f"tb_projector_max_images: {int(tb_projector_max_images)}",
            f"tb_projector_max_patches: {int(tb_projector_max_patches)}",
            f"tb_projector_per_image_per_keypoint: {int(tb_projector_per_image_per_keypoint)}",
            f"tb_projector_pos_threshold: {float(tb_projector_pos_threshold)}",
            f"tb_projector_crop_px: {int(tb_projector_crop_px)}",
            f"tb_projector_sprite_border_px: {int(tb_projector_sprite_border_px)}",
            f"tb_projector_add_negatives: {bool(tb_projector_add_negatives)}",
            f"tb_projector_neg_threshold: {float(tb_projector_neg_threshold)}",
            f"tb_projector_negatives_per_image: {int(tb_projector_negatives_per_image)}",
            f"dice_loss_weight: {float(dice_loss_weight)}",
            f"coord_loss_weight: {float(coord_loss_weight)}",
            f"coord_loss_type: {str(coord_loss_type)}",
            f"obj_loss_weight: {float(obj_loss_weight)}",
            f"box_loss_weight: {float(box_loss_weight)}",
            f"inst_loss_weight: {float(inst_loss_weight)}",
            f"multitask_aux_warmup_epochs: {int(multitask_aux_warmup_epochs)}",
            f"use_ema: {bool(ema_enabled)}",
            f"ema_decay: {float(ema_decay)}",
            f"lr_pair_loss_weight: {float(lr_pair_loss_weight)}",
            f"lr_pair_margin_px: {float(lr_pair_margin_px)}",
            f"lr_side_loss_weight: {float(lr_side_loss_weight)}",
            f"lr_side_loss_margin: {float(lr_side_loss_margin)}",
            f"lr_canonicalize: {bool(lr_canonicalize_enabled)}",
            f"log_every_steps: {int(log_every_steps)}",
            f"dataloader_workers: {int(dataloader_workers)}",
            f"max_cpu_threads: {int(max_cpu_threads)}",
            f"max_interop_threads: {int(max_interop_threads)}",
            f"auto_safe_mode: {bool(auto_safe_mode)}",
            f"freeze_bn: {bool(freeze_bn_enabled)}",
            f"augment: {bool(augment_cfg.enabled)}",
            f"aug_start_epoch: {int(aug_start_epoch)}",
            f"aug_stop_epoch: {int(aug_stop_epoch)}",
            f"no_aug_epoch: {int(no_aug_epoch)}",
            f"change_matcher: {bool(change_matcher)}",
            f"matcher_change_epoch: {int(matcher_change_epoch)}",
            f"iou_order_alpha: {float(iou_order_alpha)}",
            f"hflip: {float(augment_cfg.hflip_prob)}",
            f"degrees: {float(augment_cfg.degrees)}",
            f"translate: {float(augment_cfg.translate)}",
            f"scale: {float(augment_cfg.scale)}",
            f"brightness: {float(augment_cfg.brightness)}",
            f"contrast: {float(augment_cfg.contrast)}",
            f"saturation: {float(augment_cfg.saturation)}",
            "",
        ]
    )


def write_run_config_and_dataset_snapshot(
    *,
    output_dir: Path,
    source_yaml: Path,
    args_text: str,
) -> None:
    """Persist ``args.yaml`` atomically and snapshot ``data_resolved.yaml``."""
    args_path = output_dir / "args.yaml"
    atomic_write_text(args_path, args_text, encoding="utf-8")
    dataset_snapshot = output_dir / "data_resolved.yaml"
    try:
        if Path(source_yaml).exists():
            shutil.copy2(Path(source_yaml), dataset_snapshot)
    except (OSError, shutil.Error):
        logger.debug(
            "shutil.copy2 failed for %s -> %s; falling back to text copy",
            source_yaml,
            dataset_snapshot,
            exc_info=True,
        )
        try:
            atomic_write_text(
                dataset_snapshot,
                Path(source_yaml).read_text(encoding="utf-8"),
                encoding="utf-8",
            )
        except OSError:
            logger.debug(
                "Failed to snapshot resolved dataset YAML %s to %s",
                source_yaml,
                dataset_snapshot,
                exc_info=True,
            )


def build_tb_config_entries(
    *,
    data_yaml: Path,
    source_yaml: Path,
    model_name: str,
    layers: Sequence[int],
    feature_merge: str,
    feature_align_dim: int,
    device_str: str,
    short_side: int,
    patch_size: int,
    mask_type: str,
    bce_type: str,
    focal_alpha: float,
    focal_gamma: float,
    coord_warmup_epochs: int,
    radius_schedule: str,
    radius_start_px: Optional[float],
    radius_end_px: Optional[float],
    schedule_profile_norm: str,
    flat_epoch: int,
    lr_decay_start_epoch: int,
    scheduler_name: str,
    aug_start_epoch: int,
    aug_stop_epoch: int,
    no_aug_epoch: int,
    change_matcher: bool,
    matcher_change_epoch: int,
    iou_order_alpha: float,
    overfit_n: int,
    seed: Optional[int],
    heatmap_sigma_px: Optional[float],
    instance_mode: str,
    bbox_scale: float,
    pck_thresholds: Sequence[float],
    patience: int,
    min_delta: float,
    min_epochs: int,
    desired_best_metric: str,
    best_higher_is_better: bool,
    pck_weighted_weights: Sequence[float],
    desired_early_stop_metric: str,
    early_stop_higher_is_better: bool,
    tb_add_graph: bool,
    tb_projector: bool,
    tb_projector_split: str,
    dataloader_workers: int,
    max_cpu_threads: int,
    max_interop_threads: int,
    auto_safe_mode: bool,
    freeze_bn_enabled: bool,
    head_type_norm: str,
    attn_heads: int,
    attn_layers: int,
    orientation_anchor_idx: Sequence[int],
    dice_loss_weight: float,
    coord_loss_weight: float,
    coord_loss_type: str,
    obj_loss_weight: float,
    box_loss_weight: float,
    inst_loss_weight: float,
    multitask_aux_warmup_epochs: int,
    ema_enabled: bool,
    ema_decay: float,
    lr_pair_loss_weight: float,
    lr_pair_margin_px: float,
    lr_side_loss_weight: float,
    lr_side_loss_margin: float,
    lr_canonicalize_enabled: bool,
) -> List[Tuple[str, str]]:
    """Build key/value text entries logged to TensorBoard at training startup."""
    entries: List[Tuple[str, str]] = [
        ("config/data_yaml", str(data_yaml)),
    ]
    if source_yaml != data_yaml:
        entries.append(("config/data_yaml_resolved", str(source_yaml)))
    entries.extend(
        [
            ("config/model_name", str(model_name)),
            ("config/layers", str(list(layers))),
            ("config/feature_merge", str(feature_merge)),
            ("config/feature_align_dim", str(int(feature_align_dim))),
            ("config/device", str(device_str)),
            ("config/short_side", str(short_side)),
            ("config/patch_size", str(int(patch_size))),
            ("config/mask_type", str(mask_type)),
            ("config/bce_type", str(bce_type)),
            ("config/focal_alpha", str(float(focal_alpha))),
            ("config/focal_gamma", str(float(focal_gamma))),
            ("config/coord_warmup_epochs", str(int(coord_warmup_epochs))),
            ("config/radius_schedule", str(radius_schedule)),
            ("config/radius_start_px", str(radius_start_px)),
            ("config/radius_end_px", str(radius_end_px)),
            ("config/schedule_profile", str(schedule_profile_norm)),
            ("config/flat_epoch", str(int(flat_epoch))),
            ("config/lr_decay_start_epoch", str(int(lr_decay_start_epoch))),
            ("config/lr_scheduler", str(scheduler_name)),
            ("config/aug_start_epoch", str(int(aug_start_epoch))),
            ("config/aug_stop_epoch", str(int(aug_stop_epoch))),
            ("config/no_aug_epoch", str(int(no_aug_epoch))),
            ("config/change_matcher", str(bool(change_matcher))),
            ("config/matcher_change_epoch", str(int(matcher_change_epoch))),
            ("config/iou_order_alpha", str(float(iou_order_alpha))),
            ("config/overfit_n", str(int(overfit_n))),
        ]
    )
    if seed is not None:
        entries.append(("config/seed", str(int(seed))))
    entries.extend(
        [
            ("config/heatmap_sigma_px", str(heatmap_sigma_px)),
            ("config/instance_mode", str(instance_mode)),
            ("config/bbox_scale", str(float(bbox_scale))),
            (
                "config/pck_thresholds_px",
                ",".join(str(float(x)) for x in pck_thresholds),
            ),
            ("config/early_stop_patience", str(patience)),
            ("config/early_stop_min_delta", str(min_delta)),
            ("config/early_stop_min_epochs", str(min_epochs)),
            ("config/best_metric", str(desired_best_metric)),
            (
                "config/best_metric_mode",
                "max" if best_higher_is_better else "min",
            ),
            (
                "config/pck_weighted_weights",
                ",".join(str(float(w)) for w in pck_weighted_weights),
            ),
            ("config/early_stop_metric", str(desired_early_stop_metric)),
            (
                "config/early_stop_mode",
                "max" if early_stop_higher_is_better else "min",
            ),
            ("config/tb_add_graph", str(bool(tb_add_graph))),
            ("config/tb_projector", str(bool(tb_projector))),
            ("config/tb_projector_split", str(tb_projector_split)),
            ("config/dataloader_workers", str(int(dataloader_workers))),
            ("config/max_cpu_threads", str(int(max_cpu_threads))),
            ("config/max_interop_threads", str(int(max_interop_threads))),
            ("config/auto_safe_mode", str(bool(auto_safe_mode))),
            ("config/freeze_bn", str(bool(freeze_bn_enabled))),
            ("config/head_type", str(head_type_norm)),
            ("config/attn_heads", str(int(attn_heads))),
            ("config/attn_layers", str(int(attn_layers))),
            ("config/orientation_anchor_idx", str(list(orientation_anchor_idx))),
            ("config/dice_loss_weight", str(float(dice_loss_weight))),
            ("config/coord_loss_weight", str(float(coord_loss_weight))),
            ("config/coord_loss_type", str(coord_loss_type)),
            ("config/obj_loss_weight", str(float(obj_loss_weight))),
            ("config/box_loss_weight", str(float(box_loss_weight))),
            ("config/inst_loss_weight", str(float(inst_loss_weight))),
            (
                "config/multitask_aux_warmup_epochs",
                str(int(multitask_aux_warmup_epochs)),
            ),
            ("config/use_ema", str(bool(ema_enabled))),
            ("config/ema_decay", str(float(ema_decay))),
            ("config/lr_pair_loss_weight", str(float(lr_pair_loss_weight))),
            ("config/lr_pair_margin_px", str(float(lr_pair_margin_px))),
            ("config/lr_side_loss_weight", str(float(lr_side_loss_weight))),
            ("config/lr_side_loss_margin", str(float(lr_side_loss_margin))),
            ("config/lr_canonicalize", str(bool(lr_canonicalize_enabled))),
        ]
    )
    return entries


# Backward-compatible underscore aliases used by train.py and existing tests.
_ensure_dir = ensure_dir
_pad_collate = pad_collate
_default_device = default_device
_set_global_seed = set_global_seed
_configure_torch_threads = configure_torch_threads
_dinokpseg_worker_init_fn = dinokpseg_worker_init_fn
_is_oom_error = is_oom_error
_clear_device_cache = clear_device_cache
