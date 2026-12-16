"""Zero-boilerplate FastPose training pipeline with EMA, cosine warmup, and val evaluation."""

from __future__ import annotations

import copy
import csv
from dataclasses import asdict, dataclass, field
import logging
import math
import os
from pathlib import Path
import random
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from annolid.annotation.pose_interop.model import PoseDataset
from annolid.annotation.pose_schema import PoseSchema
from annolid.pose.dataset import (
    FastPoseTorchDataset,
    PoseAugmentConfig,
    PoseSample,
    adapt_augment_config_for_samples,
    infer_pose_metadata,
    load_pose_samples,
    split_pose_samples,
)
from annolid.pose.losses import (
    FastPoseLoss,
    compute_fastpose_kd_loss,
    teacher_udp_flip_tta_forward,
)
from annolid.pose.model import (
    FastPoseConfig,
    FastPoseNet,
    decode_multi_animal,
    decode_single_animal,
)
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.devices import get_device

logger = logging.getLogger(__name__)


def _atomic_torch_save(payload: Any, dest: Path) -> None:
    """Write a PyTorch checkpoint atomically via a same-directory temp file."""
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


__all__ = [
    "FastPoseTrainConfig",
    "FastPoseTrainResult",
    "resolve_torch_device",
    "sync_torch_device",
    "train_fastpose",
]


@dataclass(frozen=True)
class FastPoseTrainConfig:
    """Training hyperparameters for FastPoseNet v2 (all have smart zero-tuning defaults)."""

    variant: str = "small"  # "nano" | "small" | "base"
    backbone: str = "repres"  # "repres" | "resnet18"
    pretrained: bool = False
    mode: str = "auto"  # "auto" | "single" | "multi"
    input_size: Tuple[int, int] = (256, 256)
    kp_stride: int = 2
    use_sppf: bool = True
    bone_loss_weight: Optional[float] = None
    auto_orient_augment: bool = True
    epochs: int = 40
    batch_size: int = 16
    lr: float = 2.0e-3
    backbone_lr_mult: float = 0.25
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    val_fraction: float = 0.2
    ema_decay: float = 0.99
    ema_every: int = 2
    grad_clip: float = 2.0
    device: str = "auto"
    num_workers: int = 0
    seed: int = 42
    augment: PoseAugmentConfig = field(default_factory=PoseAugmentConfig)
    export_onnx: bool = True
    early_stop_patience: int = 0  # 0 = disabled
    val_interval: int = (
        0  # 0 = auto (~8 validation checks across training + final epoch)
    )
    sigma_center: float = 1.6
    sigma_kp: Optional[float] = None
    adaptive_target_sigma: bool = True
    kp_offset_radius: int = 1
    center_offset_beta: float = 0.012
    # FastPose v2.3 SuperAnimal-inspired panoptic & continual fine-tuning options:
    init_weights: Optional[str] = None
    init_mode: str = (
        "finetune"  # "finetune" (encoder+FPN+head) | "transfer" (encoder+FPN only)
    )
    memory_replay: bool = False
    replay_threshold: float = 0.65
    freeze_bn_stats: Optional[bool] = (
        None  # None = auto-freeze when init_weights is set and len(train) < 64
    )
    balanced_group_sampling: bool = False
    balanced_group_power: float = 1.0
    center_keypoint_indices: Optional[Tuple[int, ...]] = None
    keypoint_map: Optional[Dict[str, str]] = None
    preprocess_mode: str = "standard"  # "standard" | "clahe" | "clahe_blend"
    # FastPose v3 model, target, loss & zero-val-leakage options (v2 defaults preserved):
    kp_offset_max: float = 0.75
    predict_scale: bool = False
    fuse_hrnet_s32: bool = False
    subpixel_mode: str = "centroid"
    unbiased_gaussian: bool = False
    center_mode: str = "bbox"  # "bbox" | "anatomical_centroid"
    scale_normalized_loss: bool = False
    oks_weight: float = 0.0
    oks_sigma: float = 0.10
    scale_weight: float = 0.0
    select_best_on_val: bool = True  # False -> deterministic last.pt (zero val leakage)
    # FastPose v4 edge-accuracy, adaptive EMA & teacher distillation options:
    head_act: str = "silu"  # "silu" | "relu"
    use_repvgg_heads: bool = (
        False  # True -> TrueRepConv3x3 fused into 1x 3x3 at inference
    )
    compact_heads: bool = False  # True -> leaner edge heads
    single_v4_loss: bool = False  # True -> conflict-free v4 single-animal loss
    adaptive_ema: bool = (
        True  # scales EMA time constant to updates/epoch to prevent small-N lag
    )
    teacher_weights: Optional[str] = (
        None  # optional frozen FastPose .pt teacher for DWPose/CWD KD
    )
    distill_weight: float = 0.5
    distill_flip_tta: bool = True
    distill_cwd_weight: float = 1.5


@dataclass(frozen=True)
class FastPoseTrainResult:
    """Summary artifact produced after training a FastPoseNet model."""

    output_dir: Path
    best_checkpoint: Path
    last_checkpoint: Path
    onnx_path: Optional[Path]
    pose_schema_path: Path
    config: FastPoseConfig
    epochs_trained: int
    best_epoch: int
    best_val_loss: float
    best_val_rmse_px: Optional[float]
    train_seconds: float
    num_parameters: int
    history: Tuple[Dict[str, float], ...] = ()
    cancelled: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "best_checkpoint": str(self.best_checkpoint),
            "last_checkpoint": str(self.last_checkpoint),
            "onnx_path": str(self.onnx_path) if self.onnx_path is not None else None,
            "pose_schema_path": str(self.pose_schema_path),
            "config": self.config.to_dict(),
            "epochs_trained": int(self.epochs_trained),
            "best_epoch": int(self.best_epoch),
            "best_val_loss": round(float(self.best_val_loss), 6),
            "best_val_rmse_px": (
                round(float(self.best_val_rmse_px), 4)
                if self.best_val_rmse_px is not None
                else None
            ),
            "train_seconds": round(float(self.train_seconds), 3),
            "num_parameters": int(self.num_parameters),
            "history": list(self.history),
            "cancelled": bool(self.cancelled),
        }


def resolve_torch_device(requested: Optional[str]) -> torch.device:
    """Honor explicit ``device='cpu'`` or auto-select best available accelerator."""
    req = str(requested or "auto").strip().lower()
    if req in ("", "auto"):
        return torch.device(get_device())
    if req == "cpu":
        return torch.device("cpu")
    return torch.device(req)


def sync_torch_device(device: torch.device) -> None:
    """Synchronize asynchronous CUDA or Apple Silicon MPS streams for accurate timing."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif (
        device.type == "mps"
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "synchronize")
    ):
        torch.mps.synchronize()


class _ModelEMA:
    """Vectorized Exponential Moving Average shadow copy for fast MPS/CUDA updates."""

    def __init__(
        self, model: FastPoseNet, decay: float = 0.99, *, tau_warmup: float = 20.0
    ) -> None:
        self.decay = float(decay)
        self.tau_warmup = max(1.0, float(tau_warmup))
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.updates = 0
        self._ema_float: List[torch.Tensor] = []
        self._src_float: List[torch.Tensor] = []
        self._pairs_other: List[Tuple[torch.Tensor, torch.Tensor]] = []
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k]
            if v.dtype.is_floating_point:
                self._ema_float.append(v)
                self._src_float.append(src)
            else:
                self._pairs_other.append((v, src))

    @torch.no_grad()
    def update(self, model: FastPoseNet) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-float(self.updates) / self.tau_warmup))
        if self._ema_float:
            try:
                torch._foreach_mul_(self._ema_float, d)
                torch._foreach_add_(self._ema_float, self._src_float, alpha=1.0 - d)
            except Exception:
                for dst, src in zip(self._ema_float, self._src_float):
                    dst.mul_(d).add_(src.detach(), alpha=1.0 - d)
        for dst, src in self._pairs_other:
            dst.copy_(src)


def _build_decoupled_param_groups(
    model: FastPoseNet,
    *,
    lr: float,
    backbone_lr_mult: float,
    weight_decay: float,
    use_split_lr: bool,
    extra_decay_params: Sequence[torch.nn.Parameter] = (),
) -> List[Dict[str, Any]]:
    """Build AdamW param groups that exempt 1D biases and normalization scales from weight decay."""
    bb_ids = {id(p) for p in model.backbone_parameters()} if use_split_lr else set()
    bb_decay, bb_nodecay, hd_decay, hd_nodecay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nodecay = p.ndim < 2 or name.endswith(".bias")
        if id(p) in bb_ids:
            (bb_nodecay if is_nodecay else bb_decay).append(p)
        else:
            (hd_nodecay if is_nodecay else hd_decay).append(p)
    for p in extra_decay_params:
        if p.requires_grad:
            (hd_nodecay if p.ndim < 2 else hd_decay).append(p)
    groups: List[Dict[str, Any]] = []
    bb_lr = float(lr) * float(backbone_lr_mult)
    if bb_decay:
        groups.append(
            {"params": bb_decay, "lr": bb_lr, "weight_decay": float(weight_decay)}
        )
    if bb_nodecay:
        groups.append({"params": bb_nodecay, "lr": bb_lr, "weight_decay": 0.0})
    if hd_decay:
        groups.append(
            {"params": hd_decay, "lr": float(lr), "weight_decay": float(weight_decay)}
        )
    if hd_nodecay:
        groups.append({"params": hd_nodecay, "lr": float(lr), "weight_decay": 0.0})
    return groups


def _quick_val_rmse(
    model: FastPoseNet,
    val_loader: DataLoader,
    criterion: FastPoseLoss,
    device: torch.device,
) -> Tuple[float, Optional[float]]:
    """Evaluate validation loss and quick input-space pixel RMSE under inference_mode."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    sq_errs: List[float] = []
    input_hw = model.config.input_size

    with torch.inference_mode():
        for batch in val_loader:
            imgs = batch["image"].to(device, non_blocking=False)
            targets = {
                k: v.to(device, non_blocking=False) for k, v in batch["targets"].items()
            }
            outputs = model(imgs)
            loss, _ = criterion(outputs, targets)
            total_loss += float(loss.item())
            n_batches += 1

            if model.mode == "single":
                preds = decode_single_animal(
                    outputs,
                    input_hw=input_hw,
                    score_threshold=0.0,
                    min_present_keypoints=0,
                    subpixel_mode=model.config.subpixel_mode,
                )
                gt_coords = batch["targets"]["coords"].numpy()
                gt_valid = batch["targets"]["valid"].numpy()
                for bi, pred_kps in enumerate(preds):
                    if not pred_kps:
                        continue
                    for ki in range(gt_coords.shape[1]):
                        if gt_valid[bi, ki] <= 0.5:
                            continue
                        px, py, _sc = pred_kps[ki]
                        if math.isfinite(px) and math.isfinite(py):
                            dx = px - float(gt_coords[bi, ki, 0])
                            dy = py - float(gt_coords[bi, ki, 1])
                            sq_errs.append(dx * dx + dy * dy)
            else:
                # For multi-animal validation RMSE, match decoded instances to GT center peaks.
                preds_batch = decode_multi_animal(
                    outputs,
                    input_hw=input_hw,
                    center_threshold=0.35,
                    subpixel_mode=model.config.subpixel_mode,
                    adaptive_snap=model.config.predict_scale
                    or (model.config.subpixel_mode == "dark"),
                )
                gt_chm = batch["targets"]["center_hm"].numpy()
                gt_coff = batch["targets"]["center_offsets"].numpy()
                gt_cval = batch["targets"]["center_kp_valid"].numpy()
                _b, k_cnt, hc, wc = gt_cval.shape
                c_stride_x = float(input_hw[1]) / float(max(1, wc))
                c_stride_y = float(input_hw[0]) / float(max(1, hc))
                for bi, pred_insts in enumerate(preds_batch):
                    if not pred_insts:
                        continue
                    ys, xs = (gt_chm[bi, 0] >= 0.999).nonzero()
                    if len(ys) == 0:
                        continue
                    gt_insts: List[Dict[int, Tuple[float, float]]] = []
                    for cy_i, cx_i in zip(ys, xs):
                        kp_map: Dict[int, Tuple[float, float]] = {}
                        for ki in range(k_cnt):
                            if gt_cval[bi, ki, cy_i, cx_i] <= 0.5:
                                continue
                            gx_px = (
                                float(cx_i)
                                + float(gt_coff[bi, 2 * ki, cy_i, cx_i])
                                + 0.5
                            ) * c_stride_x
                            gy_px = (
                                float(cy_i)
                                + float(gt_coff[bi, 2 * ki + 1, cy_i, cx_i])
                                + 0.5
                            ) * c_stride_y
                            kp_map[ki] = (gx_px, gy_px)
                        if kp_map:
                            gt_insts.append(kp_map)
                    if not gt_insts:
                        continue
                    used_gt: set[int] = set()
                    for pred_inst in pred_insts:
                        pred_kps = pred_inst.get("keypoints") or []
                        best_gi: Optional[int] = None
                        best_mean_d = float("inf")
                        best_errs: List[float] = []
                        for gi, gt_map in enumerate(gt_insts):
                            if gi in used_gt:
                                continue
                            pair_sq: List[float] = []
                            for ki, (gx, gy) in gt_map.items():
                                if ki >= len(pred_kps):
                                    continue
                                px, py, _sc = pred_kps[ki]
                                if math.isfinite(px) and math.isfinite(py):
                                    dx = px - gx
                                    dy = py - gy
                                    pair_sq.append(dx * dx + dy * dy)
                            if not pair_sq:
                                continue
                            mean_d = sum(math.sqrt(e) for e in pair_sq) / len(pair_sq)
                            if mean_d < best_mean_d:
                                best_mean_d = mean_d
                                best_gi = gi
                                best_errs = pair_sq
                        if best_gi is not None:
                            used_gt.add(best_gi)
                            sq_errs.extend(best_errs)

    if n_batches == 0:
        return float("inf"), None
    mean_loss = total_loss / float(n_batches)
    rmse = float(math.sqrt(sum(sq_errs) / len(sq_errs))) if sq_errs else None
    return mean_loss, rmse


def _build_pose_loaders(
    tr_list: Sequence[PoseSample],
    va_list: Sequence[PoseSample],
    *,
    cfg: FastPoseTrainConfig,
    model_cfg: FastPoseConfig,
    sym_indices: Tuple[Tuple[int, int], ...],
) -> Tuple[FastPoseTorchDataset, DataLoader, Optional[DataLoader]]:
    """Construct training/validation FastPose datasets and DataLoaders."""
    eff_aug = (
        adapt_augment_config_for_samples(
            tr_list, cfg.augment, symmetry_pairs=sym_indices
        )
        if bool(cfg.auto_orient_augment)
        else cfg.augment
    )
    common_ds_kwargs: Dict[str, Any] = {
        "mode": model_cfg.mode,
        "num_keypoints": model_cfg.num_keypoints,
        "input_hw": model_cfg.input_size,
        "stride": model_cfg.stride,
        "kp_stride": model_cfg.kp_stride,
        "symmetry_pairs": sym_indices,
        "sigma_center": float(cfg.sigma_center),
        "sigma_kp": cfg.sigma_kp,
        "adaptive_sigma": bool(cfg.adaptive_target_sigma),
        "kp_offset_radius": int(cfg.kp_offset_radius),
        "center_keypoint_indices": cfg.center_keypoint_indices,
        "preprocess_mode": model_cfg.preprocess_mode,
        "unbiased_gaussian": bool(cfg.unbiased_gaussian),
        "center_mode": str(cfg.center_mode or "bbox"),
        "kp_offset_max": float(cfg.kp_offset_max),
    }
    train_ds = FastPoseTorchDataset(
        tr_list,
        augment=eff_aug,
        seed=int(cfg.seed),
        **common_ds_kwargs,
    )
    val_ds = FastPoseTorchDataset(
        va_list,
        augment=None,
        seed=int(cfg.seed) + 1000,
        **common_ds_kwargs,
    )

    eff_batch = max(1, min(int(cfg.batch_size), len(train_ds)))
    train_sampler = None
    if bool(cfg.balanced_group_sampling) and len(tr_list) > 1:
        from annolid.pose.panoptic import compute_balanced_group_weights

        weights = compute_balanced_group_weights(
            tr_list, power=float(cfg.balanced_group_power)
        )
        gen = torch.Generator()
        gen.manual_seed(int(cfg.seed))
        train_sampler = WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(tr_list),
            replacement=True,
            generator=gen,
        )
    train_loader = DataLoader(
        train_ds,
        batch_size=eff_batch,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=int(cfg.num_workers),
        drop_last=False,
    )
    val_loader: Optional[DataLoader] = (
        DataLoader(
            val_ds,
            batch_size=max(1, min(int(cfg.batch_size), len(val_ds))),
            shuffle=False,
            num_workers=int(cfg.num_workers),
            drop_last=False,
        )
        if len(val_ds) > 0
        else None
    )
    return train_ds, train_loader, val_loader


def _resolve_training_samples(
    data_source: Optional[str | Path | PoseDataset],
    *,
    pose_schema: Optional[PoseSchema | str | Path],
    source_format: str,
    train_samples: Optional[Sequence[PoseSample]],
    val_samples: Optional[Sequence[PoseSample]],
    cfg: FastPoseTrainConfig,
) -> Tuple[List[PoseSample], List[PoseSample], PoseSchema]:
    """Load or unpack explicit train/val pose samples and their resolved schema."""
    if train_samples is not None and val_samples is not None:
        if not isinstance(pose_schema, PoseSchema):
            if pose_schema is not None:
                schema = PoseSchema.load(pose_schema)
            else:
                raise ValueError(
                    "pose_schema is required when passing explicit train_samples/val_samples."
                )
        else:
            schema = pose_schema
        return list(train_samples), list(val_samples), schema

    if data_source is None:
        raise ValueError(
            "data_source is required when train_samples/val_samples are not given."
        )
    all_samples, schema = load_pose_samples(
        data_source, pose_schema=pose_schema, source_format=source_format
    )
    if not all_samples:
        raise ValueError(f"No valid pose samples found in: {data_source}")
    tr_list, va_list = split_pose_samples(
        all_samples, val_fraction=float(cfg.val_fraction), seed=int(cfg.seed)
    )
    return tr_list, va_list, schema


def _setup_ema_and_teacher(
    cfg: FastPoseTrainConfig,
    model: FastPoseNet,
    *,
    mode: str,
    num_keypoints: int,
    steps_per_epoch: int,
    device: torch.device,
) -> Tuple[
    int,
    Optional[_ModelEMA],
    Optional[FastPoseNet],
    Optional[torch.nn.Module],
    Optional[Tuple[int, int]],
]:
    """Build optional EMA tracker and frozen same-schema distillation teacher."""
    ema_every = max(1, int(cfg.ema_every))
    if cfg.ema_decay > 0.0:
        if bool(cfg.adaptive_ema):
            updates_per_ep = max(1.0, float(steps_per_epoch) / float(ema_every))
            max_tau = 1.0 / max(1e-4, 1.0 - min(0.9999, float(cfg.ema_decay)))
            tau_upd = max(4.0, min(max_tau, 1.2 * updates_per_ep))
            eff_ema_decay = 1.0 - 1.0 / tau_upd
            ema: Optional[_ModelEMA] = _ModelEMA(
                model, decay=eff_ema_decay, tau_warmup=max(4.0, 0.5 * tau_upd)
            )
        else:
            ema = _ModelEMA(model, decay=float(cfg.ema_decay), tau_warmup=20.0)
    else:
        ema = None

    teacher_model: Optional[FastPoseNet] = None
    cwd_proj: Optional[torch.nn.Module] = None
    teacher_hw: Optional[Tuple[int, int]] = None
    if cfg.teacher_weights and float(cfg.distill_weight) > 0.0:
        from annolid.utils.safe_torch_load import safe_torch_load

        t_payload = safe_torch_load(
            Path(cfg.teacher_weights).expanduser().resolve(), map_location="cpu"
        )
        if (
            not isinstance(t_payload, dict)
            or "config" not in t_payload
            or "model_state" not in t_payload
        ):
            raise ValueError(f"Invalid teacher checkpoint: {cfg.teacher_weights}")
        t_cfg = FastPoseConfig.from_dict(t_payload["config"])
        if t_cfg.mode != mode or int(t_cfg.num_keypoints) != int(num_keypoints):
            raise ValueError(
                f"Teacher checkpoint ({t_cfg.mode}, K={t_cfg.num_keypoints}) does not match "
                f"student ({mode}, K={num_keypoints})."
            )
        teacher_model = FastPoseNet(t_cfg)
        teacher_model.load_state_dict(t_payload["model_state"])
        teacher_model.eval().to(device)
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        teacher_hw = t_cfg.input_size
        if float(cfg.distill_cwd_weight) > 0.0:
            s_ctx_ch = int(model.lat1.conv.out_channels)
            t_ctx_ch = int(teacher_model.lat1.conv.out_channels)
            cwd_proj = torch.nn.Conv2d(
                s_ctx_ch, t_ctx_ch, kernel_size=1, bias=False
            ).to(device)
    return ema_every, ema, teacher_model, cwd_proj, teacher_hw


def train_fastpose(
    data_source: Optional[str | Path | PoseDataset],
    output_dir: str | Path,
    *,
    config: Optional[FastPoseTrainConfig] = None,
    pose_schema: Optional[PoseSchema | str | Path] = None,
    source_format: str = "auto",
    train_samples: Optional[Sequence[PoseSample]] = None,
    val_samples: Optional[Sequence[PoseSample]] = None,
    progress_callback: Optional[Callable[[int, int, Dict[str, float]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> FastPoseTrainResult:
    """Train a FastPoseNet model with smart defaults, EMA, and optional fused ONNX export."""
    t0 = time.perf_counter()
    cfg = config or FastPoseTrainConfig()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Seed RNGs deterministically.
    random.seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))

    tr_list, va_list, schema = _resolve_training_samples(
        data_source,
        pose_schema=pose_schema,
        source_format=source_format,
        train_samples=train_samples,
        val_samples=val_samples,
        cfg=cfg,
    )

    all_for_meta = tr_list + va_list
    mode, kp_names, edge_indices, sym_indices = infer_pose_metadata(
        all_for_meta, schema, requested_mode=cfg.mode
    )

    h_in = max(64, (int(cfg.input_size[0]) // 16) * 16)
    w_in = max(64, (int(cfg.input_size[1]) // 16) * 16)
    model_cfg = FastPoseConfig(
        num_keypoints=len(kp_names),
        mode=mode,
        variant=str(cfg.variant).lower(),
        input_size=(h_in, w_in),
        keypoint_names=kp_names,
        skeleton_edges=edge_indices,
        symmetry_pairs=sym_indices,
        stride=4,
        kp_stride=int(cfg.kp_stride),
        backbone=str(cfg.backbone).lower(),
        pretrained=bool(cfg.pretrained),
        use_sppf=bool(cfg.use_sppf),
        preprocess_mode=str(cfg.preprocess_mode or "standard").strip().lower(),
        kp_offset_max=float(cfg.kp_offset_max),
        predict_scale=bool(cfg.predict_scale),
        fuse_hrnet_s32=bool(cfg.fuse_hrnet_s32),
        subpixel_mode=str(cfg.subpixel_mode or "centroid").strip().lower(),
        head_act=str(cfg.head_act or "silu").strip().lower(),
        use_repvgg_heads=bool(cfg.use_repvgg_heads),
        compact_heads=bool(cfg.compact_heads),
    )

    schema_path = out_dir / "pose_schema.json"
    schema.save(schema_path)
    atomic_write_json(
        out_dir / "train_config.json",
        {
            "task": "fast_pose",
            "model": f"fastpose_{model_cfg.backbone}_{model_cfg.variant}",
            "backbone": model_cfg.backbone,
            "variant": model_cfg.variant,
            "mode": model_cfg.mode,
            "input_size": list(model_cfg.input_size),
            "epochs": int(cfg.epochs),
            "batch_size": int(cfg.batch_size),
            "lr": float(cfg.lr),
            "pretrained": bool(cfg.pretrained),
            "device": str(cfg.device),
            "seed": int(cfg.seed),
            "preprocess_mode": model_cfg.preprocess_mode,
            "keypoints": list(kp_names),
        },
        indent=2,
    )

    device = resolve_torch_device(cfg.device)
    model = FastPoseNet(model_cfg).to(device)

    init_info: Optional[Dict[str, Any]] = None
    replay_info: Optional[Dict[str, Any]] = None
    if cfg.init_weights:
        from annolid.pose.panoptic import (
            build_memory_replay_samples,
            load_fastpose_init_weights,
        )

        init_info = load_fastpose_init_weights(
            model,
            cfg.init_weights,
            init_mode=str(cfg.init_mode or "finetune"),
            target_keypoint_names=kp_names,
            keypoint_map=cfg.keypoint_map,
        )
        if bool(cfg.memory_replay):
            tr_list, replay_info = build_memory_replay_samples(
                tr_list,
                init_weights=cfg.init_weights,
                target_schema=schema,
                device=str(cfg.device),
                replay_threshold=float(cfg.replay_threshold),
                batch_size=max(1, int(cfg.batch_size)),
            )

    should_freeze_bn = (
        bool(cfg.freeze_bn_stats)
        if cfg.freeze_bn_stats is not None
        else (bool(cfg.init_weights) and len(tr_list) < 64)
    )

    train_ds, train_loader, val_loader = _build_pose_loaders(
        tr_list,
        va_list,
        cfg=cfg,
        model_cfg=model_cfg,
        sym_indices=sym_indices,
    )

    ema_every, ema, teacher_model, cwd_proj, teacher_hw = _setup_ema_and_teacher(
        cfg,
        model,
        mode=mode,
        num_keypoints=len(kp_names),
        steps_per_epoch=len(train_loader),
        device=device,
    )

    criterion = FastPoseLoss(
        mode=mode,
        skeleton_edges=edge_indices,
        input_hw=(h_in, w_in),
        stride=model_cfg.stride,
        bone_weight=cfg.bone_loss_weight,
        center_offset_beta=float(cfg.center_offset_beta),
        scale_normalized_loss=bool(cfg.scale_normalized_loss),
        oks_weight=float(cfg.oks_weight),
        oks_sigma=float(cfg.oks_sigma),
        scale_weight=float(cfg.scale_weight),
        symmetry_pairs=sym_indices,
        single_v4_loss=bool(cfg.single_v4_loss) or bool(cfg.compact_heads),
    )

    use_split_lr = (
        bool(cfg.pretrained) and str(cfg.backbone).lower() != "repres"
    ) or bool(cfg.init_weights)
    param_groups = _build_decoupled_param_groups(
        model,
        lr=float(cfg.lr),
        backbone_lr_mult=float(cfg.backbone_lr_mult),
        weight_decay=float(cfg.weight_decay),
        use_split_lr=use_split_lr,
        extra_decay_params=list(cwd_proj.parameters()) if cwd_proj is not None else (),
    )

    optimizer = torch.optim.AdamW(param_groups, lr=float(cfg.lr))
    total_epochs = max(1, int(cfg.epochs))
    warmup_ep = max(0, min(int(cfg.warmup_epochs), total_epochs - 1))

    def _lr_lambda(ep: int) -> float:
        if warmup_ep > 0 and ep < warmup_ep:
            return float(ep + 1) / float(warmup_ep + 1)
        prog = float(ep - warmup_ep) / float(max(1, total_epochs - warmup_ep))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_val_loss = float("inf")
    best_val_rmse: Optional[float] = None
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, float]] = []
    no_improve = 0
    val_every = (
        int(cfg.val_interval)
        if int(cfg.val_interval) > 0
        else (1 if total_epochs <= 10 else max(1, total_epochs // 8))
    )

    csv_path = out_dir / "training_log.csv"
    csv_fields = ["epoch", "lr", "train_loss", "val_loss", "val_rmse_px"]
    csv_fh = None
    csv_writer = None
    try:
        csv_fh = csv_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.DictWriter(csv_fh, fieldnames=csv_fields)
        csv_writer.writeheader()
        csv_fh.flush()
    except OSError:
        csv_fh = None
        csv_writer = None

    def _forward_and_loss(
        batch_imgs: torch.Tensor, batch_targets: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        if teacher_model is not None:
            f_kp, f_ctx = model.forward_features(batch_imgs)
            if mode == "single":
                outputs_i = model.head(
                    f_kp,
                    f_ctx,
                    input_hw=(int(batch_imgs.shape[2]), int(batch_imgs.shape[3])),
                )
            else:
                outputs_i = model.head(f_kp, f_ctx)
            base_loss, _m = criterion(outputs_i, batch_targets)
            t_out, t_ctx = teacher_udp_flip_tta_forward(
                teacher_model,
                batch_imgs,
                sym_indices,
                use_flip_tta=bool(cfg.distill_flip_tta),
                teacher_hw=teacher_hw,
            )
            kd_loss = compute_fastpose_kd_loss(
                outputs_i,
                t_out,
                batch_targets,
                mode=mode,
                student_ctx=f_ctx,
                teacher_ctx=t_ctx,
                cwd_proj=cwd_proj,
                cwd_weight=float(cfg.distill_cwd_weight),
            )
            return base_loss + float(cfg.distill_weight) * kd_loss
        outputs_i = model(batch_imgs)
        base_loss, _m = criterion(outputs_i, batch_targets)
        return base_loss

    global_step = 0
    was_cancelled = False
    try:
        for epoch in range(1, total_epochs + 1):
            if cancel_event is not None and cancel_event.is_set():
                was_cancelled = True
                break
            train_ds.set_epoch(epoch)
            model.train()
            if should_freeze_bn:
                from annolid.pose.panoptic import _freeze_batchnorm_stats

                _freeze_batchnorm_stats(model)
            running_loss = 0.0
            n_steps = 0

            for batch in train_loader:
                if cancel_event is not None and cancel_event.is_set():
                    was_cancelled = True
                    break
                imgs = batch["image"].to(device, non_blocking=False)
                targets = {
                    k: v.to(device, non_blocking=False)
                    for k, v in batch["targets"].items()
                }
                optimizer.zero_grad(set_to_none=True)

                if use_amp and scaler is not None:
                    with torch.amp.autocast("cuda"):
                        loss = _forward_and_loss(imgs, targets)
                    scaler.scale(loss).backward()
                    if cfg.grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), float(cfg.grad_clip)
                        )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss = _forward_and_loss(imgs, targets)
                    loss.backward()
                    if cfg.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), float(cfg.grad_clip)
                        )
                    optimizer.step()

                global_step += 1
                if ema is not None and (
                    global_step % ema_every == 0 or epoch == total_epochs
                ):
                    ema.update(model)
                running_loss += float(loss.detach().item())
                n_steps += 1

            if was_cancelled:
                break

            scheduler.step()
            train_loss = running_loss / max(1, n_steps)

            should_validate = (
                val_loader is not None
                and bool(cfg.select_best_on_val)
                and (
                    epoch == total_epochs
                    or epoch == 1
                    or (epoch % val_every == 0)
                    or cfg.early_stop_patience > 0
                )
            )
            row: Dict[str, float] = {
                "epoch": float(epoch),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": round(train_loss, 6),
            }
            if should_validate and val_loader is not None:
                eval_model = (
                    ema.ema
                    if (
                        ema is not None
                        and ema.updates > 0
                        and epoch >= max(3, warmup_ep + 1)
                    )
                    else model
                )
                val_loss, val_rmse = _quick_val_rmse(
                    eval_model, val_loader, criterion, device
                )
                if math.isfinite(val_loss):
                    row["val_loss"] = round(val_loss, 6)
                if val_rmse is not None:
                    row["val_rmse_px"] = round(val_rmse, 4)

                selection_loss = val_loss if math.isfinite(val_loss) else train_loss
                if selection_loss < best_val_loss:
                    best_val_loss = selection_loss
                    best_val_rmse = val_rmse
                    best_epoch = epoch
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in eval_model.state_dict().items()
                    }
                    no_improve = 0
                else:
                    no_improve += 1
            history.append(row)
            if csv_writer is not None and csv_fh is not None:
                try:
                    csv_writer.writerow(
                        {
                            "epoch": int(epoch),
                            "lr": row["lr"],
                            "train_loss": row["train_loss"],
                            "val_loss": row.get("val_loss", ""),
                            "val_rmse_px": row.get("val_rmse_px", ""),
                        }
                    )
                    csv_fh.flush()
                except OSError:
                    pass

            if progress_callback is not None:
                progress_callback(epoch, total_epochs, row)

            if cfg.early_stop_patience > 0 and no_improve >= int(
                cfg.early_stop_patience
            ):
                break
    finally:
        if csv_fh is not None:
            try:
                csv_fh.flush()
                csv_fh.close()
            except OSError:
                pass

    final_model = ema.ema if (ema is not None and ema.updates > 0) else model
    last_state = {
        k: v.detach().cpu().clone() for k, v in final_model.state_dict().items()
    }
    if best_state is None or not bool(cfg.select_best_on_val):
        best_state = last_state
        best_epoch = len(history)

    best_ckpt = out_dir / "best.pt"
    last_ckpt = out_dir / "last.pt"
    base_payload = {
        "format": "annolid_fastpose_v1",
        "config": model_cfg.to_dict(),
        "schema": schema.to_dict(),
        "train_config": asdict(cfg),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "best_val_rmse_px": best_val_rmse,
        "init_info": init_info,
        "memory_replay_info": replay_info,
        "freeze_bn_stats": bool(should_freeze_bn),
    }
    _atomic_torch_save({**base_payload, "model_state": best_state}, best_ckpt)
    _atomic_torch_save({**base_payload, "model_state": last_state}, last_ckpt)

    onnx_path: Optional[Path] = None
    if cfg.export_onnx and not was_cancelled:
        try:
            from annolid.pose.export import export_fastpose_onnx

            onnx_path = export_fastpose_onnx(best_ckpt, out_dir / "best.onnx")
        except Exception as exc:
            logger.warning("Optional post-training ONNX export failed: %s", exc)
            onnx_path = None

    sync_torch_device(device)
    elapsed = time.perf_counter() - t0
    result = FastPoseTrainResult(
        output_dir=out_dir,
        best_checkpoint=best_ckpt,
        last_checkpoint=last_ckpt,
        onnx_path=onnx_path,
        pose_schema_path=schema_path,
        config=model_cfg,
        epochs_trained=len(history),
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_val_rmse_px=best_val_rmse,
        train_seconds=elapsed,
        num_parameters=model.count_parameters(),
        history=tuple(history),
        cancelled=was_cancelled,
    )
    atomic_write_json(out_dir / "train_summary.json", result.to_dict(), indent=2)
    return result
