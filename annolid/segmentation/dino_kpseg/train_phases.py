"""Phase helpers for DinoKPSEG training setup, TensorBoard initialization, and epoch loop."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch.utils.tensorboard import SummaryWriter

from annolid.segmentation.dino_kpseg.cli_utils import normalize_device
from annolid.segmentation.dino_kpseg.data import (
    DinoKPSEGAugmentConfig,
    build_extractor,
)
from annolid.segmentation.dino_kpseg.data_setup import (
    _configure_torch_threads,
    build_feature_cache_dir,
    build_kpseg_head_and_ema,
    build_pose_datasets,
    build_tb_config_entries,
    validate_pose_dataset_labels,
)
from annolid.segmentation.dino_kpseg.dataset_resolution import (
    resolve_pose_dataset,
)
from annolid.segmentation.dino_kpseg.eval_checkpoint import (
    RESULTS_CSV_FIELDNAMES,
    CheckpointManager,
    ValidationResult,
    evaluate_validation_epoch,
    format_results_csv_row,
    update_checkpoints_and_early_stopping,
)
from annolid.segmentation.dino_kpseg.keypoints import (
    infer_left_right_pairs,
    infer_orientation_anchor_indices,
    symmetric_pairs_from_flip_idx,
)
from annolid.segmentation.dino_kpseg.model import DinoKPSEGCheckpointMeta
from annolid.segmentation.dino_kpseg.schedules import (
    _apply_data_aware_augmentation_defaults,
    _apply_data_aware_lr_regularizer_defaults,
    _apply_data_aware_small_data_profile,
    _canonicalize_head_type,
    _estimate_swap_ambiguity_frac,
    _resolve_feature_align_dim,
    _resolve_hrnet_protocol_params,
    _should_enable_lr_canonicalize,
    build_lr_scheduler,
    compute_epoch_schedule_state,
)
from annolid.segmentation.dino_kpseg.tb_logging import (
    _log_example_images,
    log_dataset_audit_to_tb,
    log_epoch_val_metrics_and_overlays,
    log_initial_projector_embeddings,
    log_training_config_and_model,
)
from annolid.utils.logger import logger

__all__ = [
    "_PreparedTrainingData",
    "_TrainingModelBundle",
    "_log_initial_tensorboard_run_artifacts",
    "_prepare_training_dataset",
    "_run_training_epoch_loop",
    "_setup_training_model_bundle",
]


@dataclass
class _PreparedTrainingData:
    data_format_norm: str
    source_yaml: Path
    label_format: str
    train_images: List[Path]
    val_images: List[Path]
    train_label_paths: Optional[List[Path]]
    val_label_paths: Optional[List[Path]]
    keypoint_names: Optional[List[str]]
    flip_idx: Any
    kpt_count: int
    kpt_dims: int
    swap_ambiguity_frac: Optional[float]
    lr_pair_loss_weight: float
    lr_side_loss_weight: float
    head_type: str
    feature_align_dim: int
    lr: float
    early_stop_patience: int
    coord_warmup_epochs: int
    device_str: str
    configured_threads: int
    augment_cfg: DinoKPSEGAugmentConfig
    extractor: Any
    cache_dir: Optional[Path]
    train_ds: Any
    val_ds: Any
    in_dim: int


@dataclass
class _TrainingModelBundle:
    head_type_norm: str
    lr: float
    epochs: int
    freeze_bn_enabled: bool
    orientation_anchor_idx: List[int]
    head: Any
    ema_head: Any
    ema_enabled: bool
    ema_decay: float
    base_lr: float
    opt: Any
    scheduler: Any
    scheduler_name: str
    warmup_epochs: int
    lr_decay_start_epoch: int
    lr_final_frac: float
    meta: DinoKPSEGCheckpointMeta
    symmetric_pairs: List[Tuple[int, int]]
    lr_pairs: List[Tuple[int, int]]
    lr_canonicalize_enabled: bool


def _prepare_training_dataset(
    *,
    data_yaml: Path,
    data_format: str,
    output_dir: Path,
    model_name: str,
    short_side: int,
    layers: Tuple[int, ...],
    feature_merge: str,
    feature_align_dim: object,
    radius_px: float,
    mask_type: str,
    heatmap_sigma_px: Optional[float],
    instance_mode: str,
    bbox_scale: float,
    hidden_dim: int,
    lr: float,
    head_type: str,
    early_stop_patience: int,
    coord_warmup_epochs: int,
    lr_pair_loss_weight: float,
    lr_side_loss_weight: float,
    device: Optional[str],
    cache_features: bool,
    augment: Optional[DinoKPSEGAugmentConfig],
    overfit_n: int,
    seed: Optional[int],
    dataloader_workers: int,
    max_cpu_threads: int,
    max_interop_threads: int,
) -> _PreparedTrainingData:
    dataset_spec = resolve_pose_dataset(
        data_yaml=Path(data_yaml),
        data_format=str(data_format or "auto"),
        coco_staging_dir=(output_dir / "dataset_coco_yolo").resolve(),
        coco_temp_prefix="dino_kpseg_train_coco_",
    )
    data_format_norm = str(dataset_spec.data_format)
    source_yaml = Path(dataset_spec.source_yaml)
    label_format = str(dataset_spec.label_format)
    train_images = list(dataset_spec.train_images)
    val_images = list(dataset_spec.val_images)
    train_label_paths = (
        list(dataset_spec.train_label_paths)
        if dataset_spec.train_label_paths is not None
        else None
    )
    val_label_paths = (
        list(dataset_spec.val_label_paths)
        if dataset_spec.val_label_paths is not None
        else None
    )
    keypoint_names = (
        list(dataset_spec.keypoint_names)
        if dataset_spec.keypoint_names is not None
        else None
    )
    flip_idx = dataset_spec.flip_idx
    kpt_count = int(dataset_spec.kpt_count)
    kpt_dims = int(dataset_spec.kpt_dims)
    if not train_images:
        raise ValueError(
            "No training images found. "
            f"data_yaml={source_yaml} train={dataset_spec.raw_train_entry!r}"
        )
    logger.info(
        (
            "[dino_kpseg] Dataset preflight: requested=%s resolved=%s label_format=%s "
            "train=%d val=%d kpt_count=%d kpt_dims=%d data_yaml=%s source_yaml=%s"
        ),
        str(data_format or "auto"),
        data_format_norm,
        label_format,
        len(train_images),
        len(val_images),
        int(kpt_count),
        int(kpt_dims),
        str(data_yaml),
        str(source_yaml),
    )

    swap_ambiguity_frac = _estimate_swap_ambiguity_frac(
        source_yaml=Path(source_yaml),
        label_format=str(label_format),
        flip_idx=flip_idx,
        instance_mode=str(instance_mode),
        bbox_scale=float(bbox_scale),
    )
    if swap_ambiguity_frac is not None:
        logger.info(
            "DinoKPSEG train split swap ambiguity fraction: %.3f",
            float(swap_ambiguity_frac),
        )
    lr_pair_loss_weight, lr_side_loss_weight = (
        _apply_data_aware_lr_regularizer_defaults(
            ambiguous_frac=swap_ambiguity_frac,
            lr_pair_loss_weight=float(lr_pair_loss_weight),
            lr_side_loss_weight=float(lr_side_loss_weight),
        )
    )
    head_type, feature_align_dim, lr, early_stop_patience, coord_warmup_override = (
        _apply_data_aware_small_data_profile(
            num_train_images=len(train_images),
            ambiguous_frac=swap_ambiguity_frac,
            head_type=str(head_type),
            feature_align_dim=feature_align_dim,
            lr=float(lr),
            early_stop_patience=int(early_stop_patience),
        )
    )
    if coord_warmup_override is not None:
        coord_warmup_epochs = int(coord_warmup_override)

    validate_pose_dataset_labels(
        data_format_norm=data_format_norm,
        train_images=train_images,
        train_label_paths=train_label_paths,
        keypoint_names=keypoint_names,
        kpt_count=kpt_count,
        kpt_dims=kpt_dims,
    )

    device_str = normalize_device(device)
    configured_threads, configured_interop = _configure_torch_threads(
        max_cpu_threads=int(max_cpu_threads),
        max_interop_threads=int(max_interop_threads),
    )
    logger.info("Training DinoKPSEG on %s with device=%s", data_yaml, device_str)
    logger.info(
        "Runtime limits: torch_threads=%d interop_threads=%d dataloader_workers(requested)=%d",
        int(configured_threads),
        int(configured_interop),
        int(dataloader_workers),
    )

    augment_cfg = augment or DinoKPSEGAugmentConfig(enabled=False)
    augment_cfg = _apply_data_aware_augmentation_defaults(
        ambiguous_frac=swap_ambiguity_frac,
        augment_cfg=augment_cfg,
        num_train_images=len(train_images),
    )
    if augment_cfg.enabled and cache_features:
        logger.info(
            "DinoKPSEG augmentations enabled: training split will skip feature "
            "cache; non-augmented splits still use cache."
        )

    if overfit_n > 0:
        rng = random.Random(int(seed or 0))
        indices = list(range(len(train_images)))
        rng.shuffle(indices)
        indices = indices[:overfit_n]
        train_images = [train_images[i] for i in indices]
        val_images = list(train_images)
        if train_label_paths is not None:
            train_label_paths = [train_label_paths[i] for i in indices]
            val_label_paths = list(train_label_paths)
        logger.info("DinoKPSEG overfit mode enabled: %d images", len(train_images))

    extractor = build_extractor(
        model_name=model_name,
        short_side=short_side,
        layers=layers,
        device=device_str,
    )
    cache_dir = (
        build_feature_cache_dir(
            model_name=model_name,
            short_side=short_side,
            layers=layers,
            feature_merge=feature_merge,
        )
        if cache_features
        else None
    )

    train_ds, val_ds = build_pose_datasets(
        train_images=train_images,
        val_images=val_images,
        kpt_count=kpt_count,
        kpt_dims=kpt_dims,
        radius_px=radius_px,
        extractor=extractor,
        label_format=label_format,
        train_label_paths=train_label_paths,
        val_label_paths=val_label_paths,
        keypoint_names=keypoint_names,
        flip_idx=flip_idx,
        augment_cfg=augment_cfg,
        cache_dir=cache_dir,
        mask_type=mask_type,
        heatmap_sigma_px=heatmap_sigma_px,
        instance_mode=instance_mode,
        bbox_scale=bbox_scale,
        feature_merge=feature_merge,
    )

    sample = train_ds[0]
    in_dim = int(sample["feats"].shape[0])
    resolved_feature_align_dim = _resolve_feature_align_dim(
        feature_align_dim,
        in_dim=int(in_dim),
        hidden_dim=int(hidden_dim),
    )
    return _PreparedTrainingData(
        data_format_norm=data_format_norm,
        source_yaml=source_yaml,
        label_format=label_format,
        train_images=train_images,
        val_images=val_images,
        train_label_paths=train_label_paths,
        val_label_paths=val_label_paths,
        keypoint_names=keypoint_names,
        flip_idx=flip_idx,
        kpt_count=kpt_count,
        kpt_dims=kpt_dims,
        swap_ambiguity_frac=swap_ambiguity_frac,
        lr_pair_loss_weight=float(lr_pair_loss_weight),
        lr_side_loss_weight=float(lr_side_loss_weight),
        head_type=str(head_type),
        feature_align_dim=int(resolved_feature_align_dim),
        lr=float(lr),
        early_stop_patience=int(early_stop_patience),
        coord_warmup_epochs=int(coord_warmup_epochs),
        device_str=device_str,
        configured_threads=int(configured_threads),
        augment_cfg=augment_cfg,
        extractor=extractor,
        cache_dir=cache_dir,
        train_ds=train_ds,
        val_ds=val_ds,
        in_dim=in_dim,
    )


def _setup_training_model_bundle(
    *,
    prep: _PreparedTrainingData,
    model_name: str,
    short_side: int,
    layers: Tuple[int, ...],
    feature_merge: str,
    radius_px: float,
    threshold: float,
    hidden_dim: int,
    epochs: int,
    cos_lr: bool,
    warmup_epochs: int,
    flat_epoch: int,
    lr_final_frac: float,
    attn_heads: int,
    attn_layers: int,
    use_ema: bool,
    ema_decay: float,
    lr_canonicalize: Optional[bool],
    freeze_bn: Optional[bool],
) -> _TrainingModelBundle:
    head_type_requested = str(prep.head_type or "conv").strip().lower()
    head_type_norm = _canonicalize_head_type(head_type_requested)
    if head_type_norm not in ("conv", "multitask", "relational"):
        raise ValueError(
            "Unsupported head_type: "
            f"{prep.head_type!r} (expected 'conv', 'relational', or 'multitask')"
        )

    resolved_lr, resolved_epochs, freeze_bn_enabled = _resolve_hrnet_protocol_params(
        head_type_norm=str(head_type_norm),
        num_train_images=len(prep.train_images),
        requested_lr=float(prep.lr),
        requested_epochs=int(epochs),
        freeze_bn=freeze_bn,
    )
    if abs(float(resolved_lr) - float(prep.lr)) > 1e-12:
        logger.info(
            "Applying HRNet protocol LR override: lr %.6g -> %.6g",
            float(prep.lr),
            float(resolved_lr),
        )
    if int(resolved_epochs) != int(epochs):
        logger.info(
            "Applying HRNet protocol epoch override: epochs %d -> %d",
            int(epochs),
            int(resolved_epochs),
        )
    if bool(freeze_bn_enabled):
        logger.info(
            "BatchNorm running stats freeze enabled (head_type=%s train_images=%d).",
            str(head_type_norm),
            int(len(prep.train_images)),
        )
    lr = float(resolved_lr)
    epochs = int(resolved_epochs)

    orientation_anchor_idx = (
        infer_orientation_anchor_indices(list(prep.keypoint_names or []))
        if prep.keypoint_names
        else []
    )
    if orientation_anchor_idx:
        logger.info("DinoKPSEG orientation anchors (idx): %s", orientation_anchor_idx)

    head, ema_head, ema_enabled, resolved_ema_decay = build_kpseg_head_and_ema(
        head_type_norm=head_type_norm,
        in_dim=int(prep.in_dim),
        feature_align_dim=int(prep.feature_align_dim),
        hidden_dim=int(hidden_dim),
        kpt_count=int(prep.kpt_count),
        attn_heads=int(attn_heads),
        attn_layers=int(attn_layers),
        orientation_anchor_idx=orientation_anchor_idx,
        device_str=prep.device_str,
        use_ema=bool(use_ema),
        ema_decay=float(ema_decay),
    )

    base_lr = float(lr)
    opt = torch.optim.AdamW(head.parameters(), lr=base_lr, weight_decay=1e-4)
    (
        scheduler,
        scheduler_name,
        resolved_warmup_epochs,
        lr_decay_start_epoch,
        resolved_lr_final_frac,
    ) = build_lr_scheduler(
        opt,
        head_type_norm=str(head_type_norm),
        cos_lr=bool(cos_lr),
        base_lr=float(base_lr),
        epochs=int(epochs),
        warmup_epochs=int(warmup_epochs),
        flat_epoch=int(flat_epoch),
        lr_final_frac=float(lr_final_frac),
    )

    meta = DinoKPSEGCheckpointMeta(
        model_name=model_name,
        short_side=int(short_side),
        layers=tuple(int(x) for x in layers),
        num_parts=int(prep.kpt_count),
        radius_px=float(radius_px),
        threshold=float(threshold),
        in_dim=prep.in_dim,
        hidden_dim=int(hidden_dim),
        keypoint_names=list(prep.keypoint_names) if prep.keypoint_names else None,
        flip_idx=list(prep.flip_idx) if prep.flip_idx else None,
        head_type=head_type_norm,
        attn_heads=int(attn_heads),
        attn_layers=int(attn_layers),
        orientation_anchor_idx=(
            orientation_anchor_idx if orientation_anchor_idx else None
        ),
        feature_merge=str(feature_merge),
        feature_align_dim=int(prep.feature_align_dim),
        multitask=bool(head_type_norm == "multitask"),
    )
    symmetric_pairs = (
        symmetric_pairs_from_flip_idx(prep.flip_idx) if prep.flip_idx else []
    )
    lr_pairs = (
        infer_left_right_pairs(list(prep.keypoint_names or []), flip_idx=prep.flip_idx)
        if prep.keypoint_names and prep.flip_idx
        else []
    )
    if symmetric_pairs:
        logger.info("DinoKPSEG symmetric keypoint pairs: %s", symmetric_pairs)
    if lr_pairs:
        logger.info("DinoKPSEG left/right keypoint pairs: %s", lr_pairs)
    lr_canonicalize_enabled = _should_enable_lr_canonicalize(
        requested=lr_canonicalize,
        swap_ambiguity_frac=prep.swap_ambiguity_frac,
        num_train_images=len(prep.train_images),
        lr_pairs=lr_pairs,
        orientation_anchor_idx=orientation_anchor_idx,
    )
    if lr_canonicalize is not None and not lr_canonicalize_enabled:
        logger.info(
            "Left/right canonicalization explicitly disabled via lr_canonicalize=%s.",
            bool(lr_canonicalize),
        )
    elif lr_canonicalize_enabled:
        logger.info(
            "Left/right canonicalization enabled: orientation_anchor_idx=%s lr_pairs=%s",
            orientation_anchor_idx[:2],
            lr_pairs,
        )

    return _TrainingModelBundle(
        head_type_norm=head_type_norm,
        lr=lr,
        epochs=epochs,
        freeze_bn_enabled=bool(freeze_bn_enabled),
        orientation_anchor_idx=orientation_anchor_idx,
        head=head,
        ema_head=ema_head,
        ema_enabled=bool(ema_enabled),
        ema_decay=float(resolved_ema_decay),
        base_lr=base_lr,
        opt=opt,
        scheduler=scheduler,
        scheduler_name=scheduler_name,
        warmup_epochs=int(resolved_warmup_epochs),
        lr_decay_start_epoch=int(lr_decay_start_epoch),
        lr_final_frac=float(resolved_lr_final_frac),
        meta=meta,
        symmetric_pairs=symmetric_pairs,
        lr_pairs=lr_pairs,
        lr_canonicalize_enabled=bool(lr_canonicalize_enabled),
    )


def _log_initial_tensorboard_run_artifacts(
    tb_writer: SummaryWriter,
    *,
    prep: _PreparedTrainingData,
    bundle: _TrainingModelBundle,
    ckpt_manager: CheckpointManager,
    data_yaml: Path,
    output_dir: Path,
    tb_dir: Path,
    model_name: str,
    short_side: int,
    patch_size: int,
    layers: Tuple[int, ...],
    feature_merge: str,
    radius_px: float,
    mask_type: str,
    bce_type: str,
    focal_alpha: float,
    focal_gamma: float,
    radius_schedule: str,
    radius_start_px: Optional[float],
    radius_end_px: Optional[float],
    schedule_profile_norm: str,
    flat_epoch: int,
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
    pck_thresholds: Tuple[float, ...],
    pck_weighted_weights: Tuple[float, float, float, float],
    tb_add_graph: bool,
    tb_projector: bool,
    tb_projector_split: str,
    tb_projector_max_images: int,
    tb_projector_max_patches: int,
    tb_projector_per_image_per_keypoint: int,
    tb_projector_pos_threshold: float,
    tb_projector_add_negatives: bool,
    tb_projector_neg_threshold: float,
    tb_projector_negatives_per_image: int,
    tb_projector_crop_px: int,
    tb_projector_sprite_border_px: int,
    dataloader_workers: int,
    max_cpu_threads: int,
    max_interop_threads: int,
    auto_safe_mode: bool,
    attn_heads: int,
    attn_layers: int,
    dice_loss_weight: float,
    coord_loss_weight: float,
    coord_loss_type: str,
    obj_loss_weight: float,
    box_loss_weight: float,
    inst_loss_weight: float,
    multitask_aux_warmup_epochs: int,
    lr_pair_margin_px: float,
    lr_side_loss_margin: float,
) -> int:
    tb_config_entries = build_tb_config_entries(
        data_yaml=Path(data_yaml),
        source_yaml=prep.source_yaml,
        model_name=model_name,
        layers=layers,
        feature_merge=feature_merge,
        feature_align_dim=int(prep.feature_align_dim),
        device_str=prep.device_str,
        short_side=short_side,
        patch_size=patch_size,
        mask_type=mask_type,
        bce_type=bce_type,
        focal_alpha=focal_alpha,
        focal_gamma=focal_gamma,
        coord_warmup_epochs=prep.coord_warmup_epochs,
        radius_schedule=radius_schedule,
        radius_start_px=radius_start_px,
        radius_end_px=radius_end_px,
        schedule_profile_norm=schedule_profile_norm,
        flat_epoch=flat_epoch,
        lr_decay_start_epoch=bundle.lr_decay_start_epoch,
        scheduler_name=bundle.scheduler_name,
        aug_start_epoch=aug_start_epoch,
        aug_stop_epoch=aug_stop_epoch,
        no_aug_epoch=no_aug_epoch,
        change_matcher=change_matcher,
        matcher_change_epoch=matcher_change_epoch,
        iou_order_alpha=iou_order_alpha,
        overfit_n=overfit_n,
        seed=seed,
        heatmap_sigma_px=heatmap_sigma_px,
        instance_mode=instance_mode,
        bbox_scale=bbox_scale,
        pck_thresholds=pck_thresholds,
        patience=ckpt_manager.patience,
        min_delta=ckpt_manager.min_delta,
        min_epochs=ckpt_manager.min_epochs,
        desired_best_metric=ckpt_manager.desired_best_metric,
        best_higher_is_better=ckpt_manager.best_higher_is_better,
        pck_weighted_weights=pck_weighted_weights,
        desired_early_stop_metric=ckpt_manager.desired_early_stop_metric,
        early_stop_higher_is_better=ckpt_manager.early_stop_higher_is_better,
        tb_add_graph=tb_add_graph,
        tb_projector=tb_projector,
        tb_projector_split=tb_projector_split,
        dataloader_workers=dataloader_workers,
        max_cpu_threads=max_cpu_threads,
        max_interop_threads=max_interop_threads,
        auto_safe_mode=auto_safe_mode,
        freeze_bn_enabled=bundle.freeze_bn_enabled,
        head_type_norm=bundle.head_type_norm,
        attn_heads=attn_heads,
        attn_layers=attn_layers,
        orientation_anchor_idx=bundle.orientation_anchor_idx,
        dice_loss_weight=dice_loss_weight,
        coord_loss_weight=coord_loss_weight,
        coord_loss_type=coord_loss_type,
        obj_loss_weight=obj_loss_weight,
        box_loss_weight=box_loss_weight,
        inst_loss_weight=inst_loss_weight,
        multitask_aux_warmup_epochs=multitask_aux_warmup_epochs,
        ema_enabled=bundle.ema_enabled,
        ema_decay=bundle.ema_decay,
        lr_pair_loss_weight=prep.lr_pair_loss_weight,
        lr_pair_margin_px=lr_pair_margin_px,
        lr_side_loss_weight=prep.lr_side_loss_weight,
        lr_side_loss_margin=lr_side_loss_margin,
        lr_canonicalize_enabled=bundle.lr_canonicalize_enabled,
    )
    log_training_config_and_model(
        tb_writer,
        head=bundle.head,
        in_dim=int(prep.in_dim),
        config_entries=tb_config_entries,
        tb_add_graph=bool(tb_add_graph),
    )
    _log_example_images(
        tb_writer,
        tag="samples/train_images",
        image_paths=list(prep.train_images),
        short_side=int(short_side),
        patch_size=int(patch_size),
    )
    _log_example_images(
        tb_writer,
        tag="samples/val_images",
        image_paths=list(prep.val_images),
        short_side=int(short_side),
        patch_size=int(patch_size),
    )
    tb_seed = int(prep.augment_cfg.seed) if prep.augment_cfg.seed is not None else 0
    log_dataset_audit_to_tb(
        tb_writer,
        output_dir=output_dir,
        source_yaml=prep.source_yaml,
        label_format=str(prep.label_format),
        instance_mode=str(instance_mode),
        bbox_scale=float(bbox_scale),
        train_images=prep.train_images,
        val_images=prep.val_images,
        kpt_count=int(prep.kpt_count),
        kpt_dims=int(prep.kpt_dims),
        keypoint_names=prep.keypoint_names,
        seed=tb_seed,
    )
    if bool(tb_projector):
        log_initial_projector_embeddings(
            tb_writer,
            tb_dir=tb_dir,
            tb_projector_split=str(tb_projector_split),
            train_images=prep.train_images,
            val_images=prep.val_images,
            train_label_paths=prep.train_label_paths,
            val_label_paths=prep.val_label_paths,
            has_val=(prep.val_ds is not None),
            kpt_count=int(prep.kpt_count),
            kpt_dims=int(prep.kpt_dims),
            radius_px=float(radius_px),
            extractor=prep.extractor,
            label_format=str(prep.label_format),
            keypoint_names=prep.keypoint_names,
            flip_idx=prep.flip_idx,
            cache_dir=prep.cache_dir,
            mask_type=str(mask_type),
            heatmap_sigma_px=heatmap_sigma_px,
            instance_mode=str(instance_mode),
            bbox_scale=float(bbox_scale),
            feature_merge=str(feature_merge),
            tb_projector_max_images=int(tb_projector_max_images),
            tb_projector_max_patches=int(tb_projector_max_patches),
            tb_projector_per_image_per_keypoint=int(
                tb_projector_per_image_per_keypoint
            ),
            tb_projector_pos_threshold=float(tb_projector_pos_threshold),
            tb_projector_add_negatives=bool(tb_projector_add_negatives),
            tb_projector_neg_threshold=float(tb_projector_neg_threshold),
            tb_projector_negatives_per_image=int(tb_projector_negatives_per_image),
            tb_projector_crop_px=int(tb_projector_crop_px),
            tb_projector_sprite_border_px=int(tb_projector_sprite_border_px),
            seed=tb_seed,
        )
    return tb_seed


def _run_training_epoch_loop(
    *,
    prep: _PreparedTrainingData,
    bundle: _TrainingModelBundle,
    ckpt_manager: CheckpointManager,
    train_loader: Any,
    val_loader: Any,
    csv_path: Path,
    tb_dir: Path,
    tb_writer: SummaryWriter,
    tb_seed: int,
    patch_size: int,
    radius_px: float,
    radius_schedule: str,
    radius_start_px: Optional[float],
    radius_end_px: Optional[float],
    threshold: float,
    accumulate: int,
    grad_clip: float,
    bce_type: str,
    balanced_bce: bool,
    max_pos_weight: float,
    focal_alpha: float,
    focal_gamma: float,
    dice_loss_weight: float,
    coord_loss_weight: float,
    coord_loss_type: str,
    inst_loss_weight: float,
    obj_loss_weight: float,
    box_loss_weight: float,
    multitask_aux_warmup_epochs: int,
    lr_pair_margin_px: float,
    lr_side_loss_margin: float,
    aug_start_epoch: int,
    aug_stop_epoch: int,
    no_aug_epoch: int,
    pck_thresholds: Tuple[float, ...],
    pck_weighted_weights: Tuple[float, float, float, float],
    kpt_oks_sigmas: Any,
    log_interval: int,
    tb_projector: bool,
    tb_projector_max_images: int,
    tb_projector_max_patches: int,
    tb_projector_per_image_per_keypoint: int,
    tb_projector_pos_threshold: float,
    tb_projector_add_negatives: bool,
    tb_projector_neg_threshold: float,
    tb_projector_negatives_per_image: int,
    tb_projector_crop_px: int,
    tb_projector_sprite_border_px: int,
    sync_epoch_schedule_fn: Callable[..., Optional[bool]],
    run_single_epoch_fn: Callable[..., Dict[str, Any]],
    log_epoch_train_scalars_fn: Callable[..., None],
    advance_scheduler_fn: Callable[..., None],
) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(RESULTS_CSV_FIELDNAMES))
        writer.writeheader()
        prev_aug_enabled: Optional[bool] = None

        for epoch in range(1, int(bundle.epochs) + 1):
            epoch_sched = compute_epoch_schedule_state(
                epoch=int(epoch),
                epochs=int(bundle.epochs),
                radius_px=float(radius_px),
                radius_schedule=str(radius_schedule or "none"),
                radius_start_px=radius_start_px,
                radius_end_px=radius_end_px,
                coord_loss_weight=float(coord_loss_weight),
                coord_warmup_epochs=int(prep.coord_warmup_epochs),
                multitask_aux_warmup_epochs=int(multitask_aux_warmup_epochs),
                lr_pair_loss_weight=float(prep.lr_pair_loss_weight),
                lr_side_loss_weight=float(prep.lr_side_loss_weight),
                augment_enabled=bool(prep.augment_cfg.enabled),
                aug_start_epoch=int(aug_start_epoch),
                aug_stop_epoch=int(aug_stop_epoch),
                no_aug_epoch=int(no_aug_epoch),
                base_lr=float(bundle.base_lr),
                warmup_epochs=int(bundle.warmup_epochs),
            )
            prev_aug_enabled = sync_epoch_schedule_fn(
                epoch=int(epoch),
                epochs=int(bundle.epochs),
                epoch_sched=epoch_sched,
                prev_aug_enabled=prev_aug_enabled,
                lr_decay_start_epoch=int(bundle.lr_decay_start_epoch),
                train_ds=prep.train_ds,
                val_ds=prep.val_ds,
                augment_cfg=prep.augment_cfg,
                tb_writer=tb_writer,
            )
            train_metrics = run_single_epoch_fn(
                epoch=int(epoch),
                epochs=int(bundle.epochs),
                head=bundle.head,
                ema_head=bundle.ema_head,
                ema_decay=float(bundle.ema_decay),
                opt=bundle.opt,
                train_loader=train_loader,
                device_str=prep.device_str,
                freeze_bn_enabled=bool(bundle.freeze_bn_enabled),
                epoch_sched=epoch_sched,
                accumulate=int(accumulate),
                grad_clip=float(grad_clip),
                patch_size=int(patch_size),
                kpt_count=int(prep.kpt_count),
                bce_type=str(bce_type),
                balanced_bce=bool(balanced_bce),
                max_pos_weight=float(max_pos_weight),
                focal_alpha=float(focal_alpha),
                focal_gamma=float(focal_gamma),
                dice_loss_weight=float(dice_loss_weight),
                coord_loss_type=str(coord_loss_type),
                inst_loss_weight=float(inst_loss_weight),
                obj_loss_weight=float(obj_loss_weight),
                box_loss_weight=float(box_loss_weight),
                symmetric_pairs=bundle.symmetric_pairs,
                lr_pairs=bundle.lr_pairs,
                orientation_anchor_idx=bundle.orientation_anchor_idx,
                lr_pair_margin_px=float(lr_pair_margin_px),
                lr_side_loss_margin=float(lr_side_loss_margin),
                lr_canonicalize_enabled=bool(bundle.lr_canonicalize_enabled),
                log_interval=int(log_interval),
                tb_writer=tb_writer,
            )
            t0 = float(train_metrics["t0"])
            train_loss = float(train_metrics["train_loss"])
            train_loss_total = float(train_metrics["train_loss_total"])
            batch_dice_sum = float(train_metrics["batch_dice_sum"])
            batch_dice_count = int(train_metrics["batch_dice_count"])

            val_result: Optional[ValidationResult] = None
            if val_loader is not None:
                eval_head = (
                    bundle.ema_head if bundle.ema_head is not None else bundle.head
                )
                val_result = evaluate_validation_epoch(
                    eval_head=eval_head,
                    val_loader=val_loader,
                    device_str=prep.device_str,
                    epoch=int(epoch),
                    epochs=int(bundle.epochs),
                    kpt_count=int(prep.kpt_count),
                    patch_size=int(patch_size),
                    threshold=float(threshold),
                    pck_thresholds=pck_thresholds,
                    keypoint_names=prep.keypoint_names,
                    kpt_oks_sigmas=kpt_oks_sigmas,
                    bce_type=str(bce_type),
                    balanced_bce=bool(balanced_bce),
                    max_pos_weight=float(max_pos_weight),
                    focal_alpha=float(focal_alpha),
                    focal_gamma=float(focal_gamma),
                    dice_loss_weight=float(dice_loss_weight),
                    coord_loss_weight=float(coord_loss_weight),
                    coord_loss_type=str(coord_loss_type),
                    inst_loss_weight=float(inst_loss_weight),
                    obj_loss_weight=float(obj_loss_weight),
                    box_loss_weight=float(box_loss_weight),
                    lr_canonicalize_enabled=bool(bundle.lr_canonicalize_enabled),
                    lr_pairs=bundle.lr_pairs,
                    orientation_anchor_idx=bundle.orientation_anchor_idx,
                    log_interval=int(log_interval),
                )
                tb_writer.add_scalar(
                    "val/oom_batches_skipped",
                    float(val_result.oom_val_batches),
                    epoch,
                )
                tb_writer.add_scalar(
                    "val/lr_canonical_swaps_targets",
                    float(val_result.lr_canonical_swaps_val),
                    epoch,
                )
                tb_writer.add_scalar(
                    "val/lr_canonical_swaps_gt_instances",
                    float(val_result.lr_canonical_swaps_gt),
                    epoch,
                )

            val_loss = val_result.val_loss if val_result is not None else None
            precision_pose_mean = (
                val_result.precision_pose_mean if val_result is not None else None
            )
            recall_pose_mean = (
                val_result.recall_pose_mean if val_result is not None else None
            )
            map50 = val_result.map50 if val_result is not None else None
            map5095 = val_result.map5095 if val_result is not None else None
            pck_vals = val_result.pck_vals if val_result is not None else {}
            swap_rate = val_result.swap_rate if val_result is not None else None

            elapsed = float(time.time() - t0)
            row = format_results_csv_row(
                epoch=epoch,
                train_loss_total=train_loss_total,
                val_loss=val_loss,
                precision_pose_mean=precision_pose_mean,
                recall_pose_mean=recall_pose_mean,
                map50=map50,
                map5095=map5095,
                pck_vals=pck_vals,
                swap_rate=swap_rate,
                elapsed=elapsed,
            )
            writer.writerow(row)
            fh.flush()

            log_epoch_train_scalars_fn(
                tb_writer, epoch=int(epoch), train_metrics=train_metrics
            )
            if val_result is not None and val_result.val_loss is not None:
                log_epoch_val_metrics_and_overlays(
                    tb_writer,
                    epoch=int(epoch),
                    epochs=int(bundle.epochs),
                    val_loss=float(val_result.val_loss),
                    dice_mean=float(val_result.dice_mean),
                    iou_mean=float(val_result.iou_mean),
                    precision_mean=float(val_result.precision_mean),
                    recall_mean=float(val_result.recall_mean),
                    peak_dist_px_mean=float(val_result.peak_dist_px_mean),
                    map50=val_result.map50,
                    map5095=val_result.map5095,
                    precision_pose_mean=val_result.precision_pose_mean,
                    recall_pose_mean=val_result.recall_pose_mean,
                    valid_kpt=val_result.valid_kpt,
                    pck_summary=val_result.pck_summary,
                    pck_thresholds=pck_thresholds,
                    swap_rate=val_result.swap_rate,
                    keypoint_names=prep.keypoint_names,
                    kpt_count=int(prep.kpt_count),
                    dice=val_result.dice,
                    iou=val_result.iou,
                    coord_err_sum=val_result.coord_err_sum,
                    coord_err_count=val_result.coord_err_count,
                    error_samples=val_result.error_samples,
                    pred_overlays=val_result.pred_overlays,
                    tb_projector=bool(tb_projector),
                    val_ds=prep.val_ds,
                    tb_dir=tb_dir,
                    device_str=str(prep.device_str),
                    head=bundle.head,
                    ema_head=bundle.ema_head,
                    tb_projector_max_images=int(tb_projector_max_images),
                    tb_projector_max_patches=int(tb_projector_max_patches),
                    tb_projector_per_image_per_keypoint=int(
                        tb_projector_per_image_per_keypoint
                    ),
                    tb_projector_pos_threshold=float(tb_projector_pos_threshold),
                    tb_projector_add_negatives=bool(tb_projector_add_negatives),
                    tb_projector_neg_threshold=float(tb_projector_neg_threshold),
                    tb_projector_negatives_per_image=int(
                        tb_projector_negatives_per_image
                    ),
                    tb_projector_crop_px=int(tb_projector_crop_px),
                    tb_projector_sprite_border_px=int(tb_projector_sprite_border_px),
                    seed=tb_seed,
                )
            tb_writer.add_scalar("time/epoch_seconds", elapsed, epoch)
            if batch_dice_count:
                tb_writer.add_scalar(
                    "metrics/dice_mean_train_epoch0",
                    batch_dice_sum / max(1, batch_dice_count),
                    epoch,
                )

            should_stop, _stop_reason, _selected_best, _metric_for_stop = (
                update_checkpoints_and_early_stopping(
                    ckpt_manager,
                    epoch=int(epoch),
                    head=bundle.head,
                    ema_head=bundle.ema_head,
                    meta=bundle.meta,
                    train_loss_total=float(train_loss_total),
                    val_loss=val_loss,
                    pck_vals=pck_vals,
                    pck_weighted_weights=pck_weighted_weights,
                    tb_writer=tb_writer,
                )
            )
            if should_stop:
                break

            logger.info(
                "Epoch %d/%d - train_loss=%.6f val_loss=%s mAP50-95(P)=%s time=%.2fs",
                epoch,
                bundle.epochs,
                train_loss,
                f"{val_loss:.6f}" if val_loss is not None else "NA",
                f"{map5095:.4f}" if map5095 is not None else "NA",
                elapsed,
            )
            tb_writer.flush()
            advance_scheduler_fn(
                scheduler=bundle.scheduler,
                epoch=int(epoch),
                lr_decay_start_epoch=int(bundle.lr_decay_start_epoch),
                device_str=prep.device_str,
            )
