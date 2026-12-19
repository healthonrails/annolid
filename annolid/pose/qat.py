"""Activation-range-bounded Quantization-Aware Training (QAT) for FastPoseNet.

Rescues wide-dynamic-range mobile backbones (especially ``mobilenet_v3_small``
whose ImageNet-pretrained stem + Hardswish / Squeeze-Excite layers exhibit
``[-91, +96]`` activation outliers that collapse static PTQ ``A8W8``) so they
export cleanly to compact, fast full-``A8W8`` QDQ INT8 ONNX models without
altering the underlying ``FastPoseNet`` architecture or checkpoint format.

Key mechanisms:
1. Per-channel symmetric INT8 STE fake-quantization on ``Conv2d`` weights
   (matching ONNX Runtime ``QuantType.QInt8, per_channel=True``).
2. Per-tensor asymmetric UINT8 STE fake-quantization on fused-equivalent
   activation boundaries (``BatchNorm2d``, activations, standalone ``Conv2d``s,
   and Squeeze-Excite / residual blocks).
3. Smooth hidden-layer activation-range regularization
   ``lambda * mean(relu(|x| - clip_bound)^2)`` that pulls extreme outlier
   channels (e.g. ``96.1 -> <= 6.0``) into an 8-bit-friendly dynamic range.
4. Optional dense logit distillation from the frozen FP32 teacher checkpoint
   so small lab training sets (``N=200``) retain FP32 localization fidelity.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from annolid.annotation.pose_schema import PoseSchema
from annolid.pose.dataset import (
    FastPoseTorchDataset,
    PoseAugmentConfig,
    PoseSample,
)
from annolid.pose.export import export_fastpose_onnx, quantize_fastpose_onnx_int8
from annolid.pose.losses import FastPoseLoss
from annolid.pose.model import FastPoseConfig, FastPoseNet, TrueRepConv3x3
from annolid.pose.trainer import (
    _atomic_torch_save,
    _quick_val_rmse,
    resolve_torch_device,
    sync_torch_device,
)
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.safe_torch_load import safe_torch_load

__all__ = [
    "FastPoseQATConfig",
    "FastPoseQATResult",
    "apply_cross_layer_equalization",
    "measure_max_hidden_activation",
    "finetune_fastpose_qat",
]


def _scale_conv_out_bn(
    conv: nn.Conv2d, bn: Optional[nn.BatchNorm2d], scale: torch.Tensor
) -> None:
    """Scale effective output channel ``c`` by ``1 / scale[c]``."""
    inv = (1.0 / scale).to(conv.weight.device, conv.weight.dtype)
    if bn is not None:
        if bn.weight is not None:
            bn.weight.data.mul_(inv)
        if bn.bias is not None:
            bn.bias.data.mul_(inv)
    else:
        conv.weight.data.mul_(inv.view(-1, 1, 1, 1))
        if conv.bias is not None:
            conv.bias.data.mul_(inv)


def _scale_conv_in(conv: nn.Conv2d, scale: torch.Tensor) -> None:
    """Compensate input channel ``c`` by multiplying incoming weights by ``scale[c]``."""
    s = scale.to(conv.weight.device, conv.weight.dtype)
    if conv.groups == conv.in_channels == conv.out_channels:
        conv.weight.data.mul_(s.view(-1, 1, 1, 1))
    elif conv.groups == 1:
        conv.weight.data.mul_(s.view(1, -1, 1, 1))


@torch.no_grad()
def apply_cross_layer_equalization(
    model: FastPoseNet,
    calib_x: torch.Tensor,
    *,
    target_peak: float = 6.0,
) -> Dict[str, Any]:
    """Approximate Cross-Layer Equalization (CLE) for MobileNetV3-Small activation outliers.

    Redistributes extreme per-channel BN/Conv scales (e.g. ImageNet-pretrained stem
    ``[-91, +96]`` spikes) into downstream depthwise, Squeeze-Excite, and FPN lateral
    weights in zero training epochs (approximate under non-homogeneous ``Hardswish``,
    serving as pre-QAT initialization) so 8-bit activation quantization operates over a
    compact dynamic range. Safe no-op on non-MobileNetV3 backbones.
    """
    was_training = model.training
    model.eval()
    enc = model.encoder
    if not hasattr(enc, "s2_block") or not hasattr(enc, "s4_block"):
        if was_training:
            model.train()
        return {"scaled_layers": 0, "before_max": 0.0, "after_max": 0.0}

    ch_peaks: Dict[str, torch.Tensor] = {}
    hooks: List[Any] = []

    def _reg(name: str, mod: nn.Module) -> None:
        def _fn(_m: nn.Module, _i: Any, out: Any) -> None:
            if isinstance(out, torch.Tensor) and out.ndim == 4:
                p = out.detach().float().abs().amax(dim=(0, 2, 3))
                ch_peaks[name] = (
                    torch.maximum(ch_peaks[name], p) if name in ch_peaks else p
                )

        hooks.append(mod.register_forward_hook(_fn))

    _reg("s2", enc.s2_block)
    inv_blocks: List[Tuple[str, nn.Module]] = []
    for n, m in enc.named_modules():
        if m.__class__.__name__ == "InvertedResidual":
            inv_blocks.append((n, m))
            for bi, sub in enumerate(m.block):
                _reg(f"{n}.block.{bi}", sub)

    try:
        with torch.inference_mode():
            model(calib_x)
    finally:
        for h in hooks:
            h.remove()
        hooks.clear()

    before_max = (
        max(float(v.max().item()) for v in ch_peaks.values()) if ch_peaks else 0.0
    )
    scaled_layers = 0

    # 1. Equalize stem s2_block -> (s4_block.block[0][0], lat0.conv)
    if (
        "s2" in ch_peaks
        and isinstance(enc.s2_block, nn.Sequential)
        and len(enc.s2_block) >= 2
        and isinstance(enc.s2_block[0], nn.Conv2d)
        and isinstance(enc.s2_block[1], nn.BatchNorm2d)
    ):
        p = ch_peaks["s2"]
        scale = torch.clamp(p / max(1.0, float(target_peak)), min=1.0)
        if float(scale.max().item()) > 1.05:
            _scale_conv_out_bn(enc.s2_block[0], enc.s2_block[1], scale)
            s4_first = getattr(enc.s4_block, "block", None)
            if (
                s4_first is not None
                and len(s4_first) > 0
                and isinstance(s4_first[0], nn.Sequential)
                and isinstance(s4_first[0][0], nn.Conv2d)
            ):
                _scale_conv_in(s4_first[0][0], scale)
            if model.lat0 is not None and isinstance(
                getattr(model.lat0, "conv", None), nn.Conv2d
            ):
                _scale_conv_in(model.lat0.conv, scale)
            scaled_layers += 1

    # Re-measure InvertedResidual peaks after stem scaling so downstream factors are exact.
    ch_peaks.clear()
    for n, m in inv_blocks:
        for bi, sub in enumerate(m.block):
            _reg(f"{n}.block.{bi}", sub)
    try:
        with torch.inference_mode():
            model(calib_x)
    finally:
        for h in hooks:
            h.remove()
        hooks.clear()

    # 2. Equalize expand -> depthwise and depthwise (+ exact SE compensation) -> project.
    for n, m in inv_blocks:
        subs = list(m.block)
        for i in range(len(subs) - 1):
            cur = subs[i]
            nxt = subs[i + 1]
            if not (
                isinstance(cur, nn.Sequential)
                and len(cur) >= 2
                and isinstance(cur[0], nn.Conv2d)
                and isinstance(cur[1], nn.BatchNorm2d)
            ):
                continue
            p = ch_peaks.get(f"{n}.block.{i}")
            if p is None:
                continue
            scale = torch.clamp(p / max(1.0, float(target_peak)), min=1.0)
            if float(scale.max().item()) <= 1.05:
                continue
            if (
                isinstance(nxt, nn.Sequential)
                and len(nxt) >= 1
                and isinstance(nxt[0], nn.Conv2d)
            ):
                _scale_conv_out_bn(cur[0], cur[1], scale)
                _scale_conv_in(nxt[0], scale)
                scaled_layers += 1
            elif (
                nxt.__class__.__name__ == "SqueezeExcitation"
                and (i + 2) < len(subs)
                and isinstance(subs[i + 2], nn.Sequential)
                and isinstance(subs[i + 2][0], nn.Conv2d)
                and isinstance(getattr(nxt, "fc1", None), nn.Conv2d)
            ):
                _scale_conv_out_bn(cur[0], cur[1], scale)
                _scale_conv_in(nxt.fc1, scale)
                _scale_conv_in(subs[i + 2][0], scale)
                scaled_layers += 1

    # Measure final post-CLE peak across encoder block outputs.
    ch_peaks.clear()
    _reg("s2", enc.s2_block)
    for n, m in inv_blocks:
        for bi, sub in enumerate(m.block):
            _reg(f"{n}.block.{bi}", sub)
    try:
        with torch.inference_mode():
            model(calib_x)
    finally:
        for h in hooks:
            h.remove()
    after_max = (
        max(float(v.max().item()) for v in ch_peaks.values()) if ch_peaks else 0.0
    )
    if was_training:
        model.train()
    return {
        "scaled_layers": int(scaled_layers),
        "before_max": round(before_max, 3),
        "after_max": round(after_max, 3),
    }


@dataclass(frozen=True)
class FastPoseQATConfig:
    """Hyperparameters for lightweight activation-bounded QAT fine-tuning."""

    epochs: int = 10
    batch_size: int = 8
    lr: float = 5.0e-4
    weight_decay: float = 1e-4
    grad_clip: float = 2.0
    device: str = "auto"
    seed: int = 42
    act_clip_bound: float = 6.0
    act_range_weight: float = 0.02
    kd_weight: float = 0.50
    apply_cle: bool = True
    cle_target_peak: float = 5.5
    ema_observer_momentum: float = 0.10
    freeze_bn_last_epochs: int = 3
    quantize_output_heads: bool = False
    export_onnx: bool = True
    quantize_onnx_a8w8: bool = True
    exclude_heads_only_onnx: bool = True
    calibration_method: str = "minmax"
    calibration_percentile: float = 99.9
    max_calibration_samples: int = 32
    select_best_on_val: bool = True


@dataclass(frozen=True)
class FastPoseQATResult:
    """Artifacts and diagnostic activation-range metrics from QAT fine-tuning."""

    output_dir: Path
    best_checkpoint: Path
    fp32_onnx_path: Optional[Path]
    int8_a8w8_onnx_path: Optional[Path]
    epochs_trained: int
    best_epoch: int
    best_val_loss: float
    best_val_rmse_px: Optional[float]
    max_hidden_act_before: float
    max_hidden_act_after: float
    train_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "best_checkpoint": str(self.best_checkpoint),
            "fp32_onnx_path": (
                str(self.fp32_onnx_path) if self.fp32_onnx_path is not None else None
            ),
            "int8_a8w8_onnx_path": (
                str(self.int8_a8w8_onnx_path)
                if self.int8_a8w8_onnx_path is not None
                else None
            ),
            "epochs_trained": int(self.epochs_trained),
            "best_epoch": int(self.best_epoch),
            "best_val_loss": round(float(self.best_val_loss), 6),
            "best_val_rmse_px": (
                round(float(self.best_val_rmse_px), 4)
                if self.best_val_rmse_px is not None
                else None
            ),
            "max_hidden_act_before": round(float(self.max_hidden_act_before), 3),
            "max_hidden_act_after": round(float(self.max_hidden_act_after), 3),
            "train_seconds": round(float(self.train_seconds), 3),
        }


def _fake_quant_weight_per_channel_sym8(w: torch.Tensor) -> torch.Tensor:
    """Per-output-channel symmetric INT8 STE fake quantization (``[-127, 127]``)."""
    # w shape: (C_out, C_in/g, kH, kW)
    abs_max = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
    scale = abs_max / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    w_q = q * scale
    return w + (w_q - w).detach()


class _ActObserverState:
    """Running EMA asymmetric UINT8 observer for one activation tensor."""

    def __init__(self, *, momentum: float = 0.10) -> None:
        self.momentum = float(momentum)
        self.min_val: Optional[float] = None
        self.max_val: Optional[float] = None
        self.frozen: bool = False

    def fake_quant(self, x: torch.Tensor) -> torch.Tensor:
        if not self.frozen:
            with torch.no_grad():
                flat = x.detach().float()
                b_min = float(flat.min().item())
                b_max = float(flat.max().item())
                if self.min_val is None or self.max_val is None:
                    self.min_val = min(0.0, b_min)
                    self.max_val = max(0.0, b_max)
                else:
                    m = self.momentum
                    self.min_val = (1.0 - m) * self.min_val + m * min(0.0, b_min)
                    self.max_val = (1.0 - m) * self.max_val + m * max(0.0, b_max)

        lo = float(self.min_val if self.min_val is not None else -6.0)
        hi = float(self.max_val if self.max_val is not None else 6.0)
        if hi - lo < 1e-5:
            return x
        scale = (hi - lo) / 255.0
        zp = round(-lo / scale)
        zp = max(0.0, min(255.0, float(zp)))
        q = torch.clamp(torch.round(x / scale + zp), 0.0, 255.0)
        x_q = (q - zp) * scale
        return x + (x_q - x).detach()


def _is_output_head_module(name: str) -> bool:
    leaf_markers = (
        "head.center_hm",
        "head.center_offsets",
        "head.center_kp_vis",
        "head.center_scale",
        "head.kp_hm",
        "head.kp_offsets",
        "head.hm_head",
        "head.offset_head",
        "head.simcc_x_net",
        "head.simcc_y_net",
        "head.simcc_x_fc",
        "head.simcc_y_fc",
        "head.vis_fc",
    )
    return any(name.startswith(m) for m in leaf_markers)


class _FastPoseQATHooks:
    """Manages non-invasive weight + activation fake-quantization hooks on ``FastPoseNet``."""

    def __init__(
        self,
        model: FastPoseNet,
        *,
        act_clip_bound: float = 6.0,
        observer_momentum: float = 0.10,
        quantize_output_heads: bool = False,
    ) -> None:
        self.model = model
        self.act_clip_bound = float(act_clip_bound)
        self.quantize_output_heads = bool(quantize_output_heads)
        self.handles: List[Any] = []
        self.observers: Dict[str, _ActObserverState] = {}
        self._orig_weights: Dict[int, torch.Tensor] = {}
        self.range_penalties: List[torch.Tensor] = []
        self.enabled: bool = True

        # Find Conv2d modules immediately paired with BatchNorm2d (fused at ONNX export).
        bn_paired_convs: set[int] = set()
        for mod in model.modules():
            if isinstance(mod, nn.Sequential):
                kids = list(mod.children())
                for i in range(len(kids) - 1):
                    if isinstance(kids[i], nn.Conv2d) and isinstance(
                        kids[i + 1], nn.BatchNorm2d
                    ):
                        bn_paired_convs.add(id(kids[i]))
            else:
                for cname, bname in (
                    ("conv", "bn"),
                    ("conv1", "bn1"),
                    ("conv2", "bn2"),
                    ("conv3", "bn3"),
                ):
                    conv_attr = getattr(mod, cname, None)
                    bn_attr = getattr(mod, bname, None)
                    if isinstance(conv_attr, nn.Conv2d) and isinstance(
                        bn_attr, nn.BatchNorm2d
                    ):
                        bn_paired_convs.add(id(conv_attr))

        act_types = (
            nn.BatchNorm2d,
            nn.ReLU,
            nn.ReLU6,
            nn.SiLU,
            nn.Hardswish,
            nn.Hardsigmoid,
        )

        # Collect internal TrueRepConv3x3 branch modules so QAT never attaches separate
        # pre-sum activation observers to parallel conv3/bn3/conv1/bn1/bn_id branches
        # (which collapse algebraically into a single 3x3 conv at deployment).
        rep_branch_mods: set[int] = set()
        for mod in model.modules():
            if isinstance(mod, TrueRepConv3x3):
                for child_attr in ("conv3", "bn3", "conv1", "bn1", "bn_id", "act"):
                    child = getattr(mod, child_attr, None)
                    if child is not None:
                        rep_branch_mods.add(id(child))

        for name, mod in model.named_modules():
            is_head = _is_output_head_module(name)
            if is_head and not self.quantize_output_heads:
                continue

            if isinstance(mod, TrueRepConv3x3):
                obs = _ActObserverState(momentum=observer_momentum)
                self.observers[name] = obs
                self.handles.append(
                    mod.register_forward_hook(
                        self._make_act_hook(obs, apply_range_penalty=(not is_head))
                    )
                )
                continue

            if isinstance(mod, nn.Conv2d):
                # Per-channel symmetric INT8 weight fake-quant (pre/post forward hook).
                self.handles.append(
                    mod.register_forward_pre_hook(self._make_weight_pre_hook(mod))
                )
                self.handles.append(
                    mod.register_forward_hook(self._make_weight_post_hook(mod))
                )
                # Standalone Conv2d (not immediately followed by BN): fake-quant its output too.
                if id(mod) not in bn_paired_convs and id(mod) not in rep_branch_mods:
                    obs = _ActObserverState(momentum=observer_momentum)
                    self.observers[f"{name}.out"] = obs
                    self.handles.append(
                        mod.register_forward_hook(
                            self._make_act_hook(obs, apply_range_penalty=(not is_head))
                        )
                    )
            elif isinstance(mod, act_types) and id(mod) not in rep_branch_mods:
                obs = _ActObserverState(momentum=observer_momentum)
                self.observers[name] = obs
                self.handles.append(
                    mod.register_forward_hook(
                        self._make_act_hook(obs, apply_range_penalty=(not is_head))
                    )
                )

    def _make_weight_pre_hook(self, conv: nn.Conv2d):
        key = id(conv)

        def _pre(_mod: nn.Module, _inp: Any) -> None:
            if not self.enabled:
                return
            self._orig_weights[key] = conv.weight
            # Temporarily shadow conv.weight with STE fake-quantized tensor for forward.
            q_w = _fake_quant_weight_per_channel_sym8(conv.weight)
            conv._parameters["weight"] = q_w  # type: ignore[assignment]

        return _pre

    def _make_weight_post_hook(self, conv: nn.Conv2d):
        key = id(conv)

        def _post(_mod: nn.Module, _inp: Any, _out: Any) -> None:
            orig = self._orig_weights.pop(key, None)
            if orig is not None:
                conv._parameters["weight"] = orig  # type: ignore[assignment]

        return _post

    def _make_act_hook(self, obs: _ActObserverState, *, apply_range_penalty: bool):
        bound = self.act_clip_bound

        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            if not self.enabled or not isinstance(out, torch.Tensor):
                return out
            if apply_range_penalty and out.requires_grad and out.numel() > 0:
                abs_out = out.abs()
                excess = F.relu(abs_out - bound)
                peak_excess = F.relu(abs_out.max() - bound)
                self.range_penalties.append(
                    (excess * excess).mean() + 0.01 * (peak_excess * peak_excess)
                )
            return obs.fake_quant(out)

        return _hook

    def reset_penalties(self) -> None:
        self.range_penalties.clear()

    def total_range_penalty(self, device: torch.device) -> torch.Tensor:
        if not self.range_penalties:
            return torch.zeros((), device=device)
        return torch.stack(self.range_penalties).sum()

    def freeze_observers(self, frozen: bool = True) -> None:
        for obs in self.observers.values():
            obs.frozen = bool(frozen)

    def remove(self) -> None:
        # Restore any in-flight shadowed weights defensively.
        for mod in self.model.modules():
            if isinstance(mod, nn.Conv2d):
                orig = self._orig_weights.pop(id(mod), None)
                if orig is not None:
                    mod._parameters["weight"] = orig  # type: ignore[assignment]
        for h in self.handles:
            h.remove()
        self.handles.clear()


@torch.no_grad()
def measure_max_hidden_activation(
    model: FastPoseNet,
    loader: DataLoader,
    device: torch.device,
    *,
    max_batches: int = 4,
) -> float:
    """Measure peak absolute activation magnitude at fused-equivalent inference boundaries."""
    was_training = model.training
    model.eval()
    peak = 0.0
    handles = []

    # Skip pre-BN Conv2d modules that fold into BatchNorm2d during ONNX export;
    # measuring post-BN / activation / standalone-Conv outputs matches fused ONNX ranges.
    bn_paired_convs: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, nn.Sequential):
            kids = list(mod.children())
            for i in range(len(kids) - 1):
                if isinstance(kids[i], nn.Conv2d) and isinstance(
                    kids[i + 1], nn.BatchNorm2d
                ):
                    bn_paired_convs.add(id(kids[i]))
        else:
            for cname, bname in (
                ("conv", "bn"),
                ("conv1", "bn1"),
                ("conv2", "bn2"),
                ("conv3", "bn3"),
            ):
                conv_attr = getattr(mod, cname, None)
                bn_attr = getattr(mod, bname, None)
                if isinstance(conv_attr, nn.Conv2d) and isinstance(
                    bn_attr, nn.BatchNorm2d
                ):
                    bn_paired_convs.add(id(conv_attr))

    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        nonlocal peak
        if isinstance(out, torch.Tensor) and out.numel() > 0:
            v = float(out.detach().abs().max().item())
            if v > peak:
                peak = v

    for name, mod in model.named_modules():
        if _is_output_head_module(name):
            continue
        if isinstance(mod, nn.Conv2d) and id(mod) in bn_paired_convs:
            continue
        if isinstance(
            mod,
            (
                nn.Conv2d,
                nn.BatchNorm2d,
                nn.Hardswish,
                nn.Hardsigmoid,
                nn.ReLU,
                nn.SiLU,
            ),
        ):
            handles.append(mod.register_forward_hook(_hook))

    try:
        with torch.inference_mode():
            for bi, batch in enumerate(loader):
                if bi >= int(max_batches):
                    break
                imgs = batch["image"].to(device)
                model(imgs)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()
    return float(peak)


def _compute_teacher_kd_loss(
    student_out: Dict[str, torch.Tensor],
    teacher_out: Dict[str, torch.Tensor],
    mode: str,
) -> torch.Tensor:
    """Dense logit/offset MSE distillation from the FP32 teacher."""
    losses: List[torch.Tensor] = []
    if mode == "single":
        for key in ("hm_logits", "simcc_x", "simcc_y", "vis_logits"):
            if key in student_out and key in teacher_out:
                losses.append(F.mse_loss(student_out[key], teacher_out[key].detach()))
    else:
        for key in (
            "center_logits",
            "kp_logits",
            "center_kp_vis",
            "center_offsets",
            "kp_offsets",
        ):
            if key in student_out and key in teacher_out:
                w = 0.25 if "offsets" in key else 1.0
                losses.append(
                    w * F.mse_loss(student_out[key], teacher_out[key].detach())
                )
        if "center_scale" in student_out and "center_scale" in teacher_out:
            s_log = torch.log(torch.clamp(student_out["center_scale"], min=1.0))
            t_log = torch.log(
                torch.clamp(teacher_out["center_scale"].detach(), min=1.0)
            )
            losses.append(0.5 * F.mse_loss(s_log, t_log))
    if not losses:
        return torch.zeros((), device=next(iter(student_out.values())).device)
    return torch.stack(losses).mean()


def _freeze_batchnorm_layers(model: nn.Module) -> None:
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.eval()


def finetune_fastpose_qat(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    train_samples: Sequence[PoseSample],
    val_samples: Sequence[PoseSample],
    calibration_images_rgb: Optional[Sequence[np.ndarray]] = None,
    config: Optional[FastPoseQATConfig] = None,
    augment: Optional[PoseAugmentConfig] = None,
) -> FastPoseQATResult:
    """Run lightweight activation-bounded QAT fine-tuning and optional A8W8 ONNX export."""
    t0 = time.perf_counter()
    qcfg = config or FastPoseQATConfig()
    ckpt_path = Path(checkpoint_path).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(int(qcfg.seed))
    np.random.seed(int(qcfg.seed))
    torch.manual_seed(int(qcfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(qcfg.seed))

    payload = safe_torch_load(ckpt_path, map_location="cpu")
    if (
        not isinstance(payload, dict)
        or "config" not in payload
        or "model_state" not in payload
    ):
        raise ValueError(f"Not a valid FastPose checkpoint: {ckpt_path}")

    model_cfg = FastPoseConfig.from_dict(payload["config"])
    raw_schema = payload.get("schema")
    schema = (
        PoseSchema.from_dict(raw_schema)
        if isinstance(raw_schema, dict) and raw_schema.get("keypoints")
        else PoseSchema(version="1.0", keypoints=list(model_cfg.keypoint_names))
    )
    schema.save(out_dir / "pose_schema.json")

    device = resolve_torch_device(qcfg.device)
    model = FastPoseNet(model_cfg).to(device)
    model.load_state_dict(payload["model_state"])

    teacher: Optional[FastPoseNet] = None
    if float(qcfg.kd_weight) > 0.0:
        teacher = copy.deepcopy(model).to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    tr_cfg = (
        payload.get("train_config")
        if isinstance(payload.get("train_config"), dict)
        else {}
    )
    unbiased_gaussian = bool(
        tr_cfg.get("unbiased_gaussian", model_cfg.subpixel_mode == "dark")
    )
    center_mode = str(
        tr_cfg.get(
            "center_mode",
            "anatomical_centroid" if model_cfg.predict_scale else "bbox",
        )
    )
    kp_offset_max = float(tr_cfg.get("kp_offset_max", model_cfg.kp_offset_max))
    sigma_center = float(tr_cfg.get("sigma_center", 1.6))
    sigma_kp = tr_cfg.get("sigma_kp", None)
    adaptive_sigma = bool(tr_cfg.get("adaptive_target_sigma", True))
    kp_offset_radius = int(tr_cfg.get("kp_offset_radius", 1))
    center_keypoint_indices = tr_cfg.get("center_keypoint_indices", None)

    tr_aug_cfg = (
        tr_cfg.get("augment") if isinstance(tr_cfg.get("augment"), dict) else {}
    )
    eff_aug = augment or PoseAugmentConfig(
        rotation_deg=180.0 if model_cfg.mode == "multi" else 45.0,
        gamma_jitter=0.25,
        polarity_invert_prob=float(
            tr_aug_cfg.get(
                "polarity_invert_prob", tr_cfg.get("polarity_invert_prob", 0.0)
            )
        ),
        bg_washout_prob=float(
            tr_aug_cfg.get("bg_washout_prob", tr_cfg.get("bg_washout_prob", 0.0))
        ),
    )
    train_ds = FastPoseTorchDataset(
        list(train_samples),
        mode=model_cfg.mode,
        num_keypoints=model_cfg.num_keypoints,
        input_hw=model_cfg.input_size,
        stride=model_cfg.stride,
        kp_stride=model_cfg.kp_stride,
        symmetry_pairs=model_cfg.symmetry_pairs,
        augment=eff_aug,
        seed=int(qcfg.seed),
        sigma_center=sigma_center,
        sigma_kp=sigma_kp,
        adaptive_sigma=adaptive_sigma,
        kp_offset_radius=kp_offset_radius,
        center_keypoint_indices=center_keypoint_indices,
        preprocess_mode=model_cfg.preprocess_mode,
        unbiased_gaussian=unbiased_gaussian,
        center_mode=center_mode,
        kp_offset_max=kp_offset_max,
    )
    val_ds = FastPoseTorchDataset(
        list(val_samples) if val_samples else list(train_samples)[:16],
        mode=model_cfg.mode,
        num_keypoints=model_cfg.num_keypoints,
        input_hw=model_cfg.input_size,
        stride=model_cfg.stride,
        kp_stride=model_cfg.kp_stride,
        symmetry_pairs=model_cfg.symmetry_pairs,
        augment=None,
        seed=int(qcfg.seed) + 1000,
        sigma_center=sigma_center,
        sigma_kp=sigma_kp,
        adaptive_sigma=adaptive_sigma,
        kp_offset_radius=kp_offset_radius,
        center_keypoint_indices=center_keypoint_indices,
        preprocess_mode=model_cfg.preprocess_mode,
        unbiased_gaussian=unbiased_gaussian,
        center_mode=center_mode,
        kp_offset_max=kp_offset_max,
    )
    bs = max(1, min(int(qcfg.batch_size), len(train_ds)))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=False)
    calib_ds = FastPoseTorchDataset(
        list(train_samples),
        mode=model_cfg.mode,
        num_keypoints=model_cfg.num_keypoints,
        input_hw=model_cfg.input_size,
        stride=model_cfg.stride,
        kp_stride=model_cfg.kp_stride,
        symmetry_pairs=model_cfg.symmetry_pairs,
        augment=None,
        seed=int(qcfg.seed),
        sigma_center=sigma_center,
        sigma_kp=sigma_kp,
        adaptive_sigma=adaptive_sigma,
        kp_offset_radius=kp_offset_radius,
        center_keypoint_indices=center_keypoint_indices,
        preprocess_mode=model_cfg.preprocess_mode,
        unbiased_gaussian=unbiased_gaussian,
        center_mode=center_mode,
        kp_offset_max=kp_offset_max,
    )
    calib_loader = DataLoader(
        calib_ds,
        batch_size=max(1, min(bs, len(calib_ds))),
        shuffle=False,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=max(1, min(bs, len(val_ds))), shuffle=False, drop_last=False
    )

    max_act_before = measure_max_hidden_activation(model, calib_loader, device)

    # Cross-Layer Equalization (CLE) initialization before QAT using train calibration data
    # (never validation data) to prevent calibration leakage.
    if bool(qcfg.apply_cle):
        calib_batches: List[torch.Tensor] = []
        for bi, batch in enumerate(calib_loader):
            if bi >= 2:
                break
            calib_batches.append(batch["image"].to(device))
        if calib_batches:
            apply_cross_layer_equalization(
                model,
                torch.cat(calib_batches, dim=0),
                target_peak=float(qcfg.cle_target_peak),
            )

    criterion = FastPoseLoss(
        mode=model_cfg.mode,
        skeleton_edges=model_cfg.skeleton_edges,
        input_hw=model_cfg.input_size,
        stride=model_cfg.stride,
        bone_weight=tr_cfg.get("bone_loss_weight", None),
        center_offset_beta=float(tr_cfg.get("center_offset_beta", 0.012)),
        scale_normalized_loss=bool(
            tr_cfg.get("scale_normalized_loss", model_cfg.predict_scale)
        ),
        oks_weight=float(tr_cfg.get("oks_weight", 0.0)),
        oks_sigma=float(tr_cfg.get("oks_sigma", 0.10)),
        scale_weight=float(
            tr_cfg.get("scale_weight", 0.25 if model_cfg.predict_scale else 0.0)
        ),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(qcfg.lr),
        weight_decay=float(qcfg.weight_decay),
    )
    total_epochs = max(1, int(qcfg.epochs))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_epochs, eta_min=max(1e-6, float(qcfg.lr) * 0.05)
    )

    qat_hooks = _FastPoseQATHooks(
        model,
        act_clip_bound=float(qcfg.act_clip_bound),
        observer_momentum=float(qcfg.ema_observer_momentum),
        quantize_output_heads=bool(qcfg.quantize_output_heads),
    )

    best_val_loss = float("inf")
    best_val_rmse: Optional[float] = None
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None

    try:
        # 1-batch observer warmup on train calibration data (never val data).
        model.eval()
        with torch.inference_mode():
            for bi, batch in enumerate(calib_loader):
                if bi >= 2:
                    break
                model(batch["image"].to(device))

        for epoch in range(1, total_epochs + 1):
            train_ds.set_epoch(epoch)
            model.train()
            freeze_bn = epoch > max(1, total_epochs - int(qcfg.freeze_bn_last_epochs))
            if freeze_bn:
                _freeze_batchnorm_layers(model)
            if epoch > max(1, total_epochs - 2):
                qat_hooks.freeze_observers(True)

            for batch in train_loader:
                imgs = batch["image"].to(device)
                targets = {k: v.to(device) for k, v in batch["targets"].items()}
                optimizer.zero_grad(set_to_none=True)
                qat_hooks.reset_penalties()

                outputs = model(imgs)
                sup_loss, _ = criterion(outputs, targets)
                range_loss = qat_hooks.total_range_penalty(device)
                total_loss = sup_loss + float(qcfg.act_range_weight) * range_loss

                if teacher is not None and float(qcfg.kd_weight) > 0.0:
                    with torch.no_grad():
                        t_out = teacher(imgs)
                    kd_loss = _compute_teacher_kd_loss(outputs, t_out, model_cfg.mode)
                    total_loss = total_loss + float(qcfg.kd_weight) * kd_loss

                total_loss.backward()
                if float(qcfg.grad_clip) > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float(qcfg.grad_clip)
                    )
                optimizer.step()

            scheduler.step()

            # Validate WITH fake-quant hooks active (but observers frozen so val never updates EMA).
            if bool(qcfg.select_best_on_val):
                prev_frozen = all(obs.frozen for obs in qat_hooks.observers.values())
                qat_hooks.freeze_observers(True)
                try:
                    val_loss, val_rmse = _quick_val_rmse(
                        model, val_loader, criterion, device
                    )
                finally:
                    if not prev_frozen:
                        qat_hooks.freeze_observers(False)
                if math.isfinite(val_loss) and (
                    val_loss < best_val_loss or best_state is None
                ):
                    best_val_loss = val_loss
                    best_val_rmse = val_rmse
                    best_epoch = epoch
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    }
    finally:
        qat_hooks.remove()

    if best_state is None or not bool(qcfg.select_best_on_val):
        best_state = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
        best_epoch = total_epochs

    model.load_state_dict(best_state)
    max_act_after = measure_max_hidden_activation(model, calib_loader, device)

    best_ckpt = out_dir / "best_qat.pt"
    out_payload = {
        **payload,
        "model_state": best_state,
        "qat_config": asdict(qcfg),
        "qat_max_hidden_act_before": float(max_act_before),
        "qat_max_hidden_act_after": float(max_act_after),
        "qat_best_epoch": int(best_epoch),
    }
    _atomic_torch_save(out_payload, best_ckpt)

    fp32_onnx_path: Optional[Path] = None
    int8_a8w8_onnx_path: Optional[Path] = None
    if bool(qcfg.export_onnx):
        fp32_onnx_path = export_fastpose_onnx(best_ckpt, out_dir / "best_qat.onnx")
        if bool(qcfg.quantize_onnx_a8w8):
            calib_rgbs: List[np.ndarray] = []
            if calibration_images_rgb:
                calib_rgbs = list(calibration_images_rgb)
            else:
                import cv2

                for s in list(train_samples):
                    if len(calib_rgbs) >= int(qcfg.max_calibration_samples):
                        break
                    if s.image_rgb is not None:
                        calib_rgbs.append(s.image_rgb)
                    elif s.image_path is not None and s.image_path.is_file():
                        bgr = cv2.imread(str(s.image_path), cv2.IMREAD_COLOR)
                        if bgr is not None:
                            calib_rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if calib_rgbs:
                int8_a8w8_onnx_path = quantize_fastpose_onnx_int8(
                    fp32_onnx_path,
                    out_dir / "best_qat_a8w8.onnx",
                    calibration_images_rgb=calib_rgbs,
                    max_calibration_samples=int(qcfg.max_calibration_samples),
                    exclude_sensitive_ops=False,
                    exclude_heads_only=bool(qcfg.exclude_heads_only_onnx),
                    per_channel=True,
                    activation_bits=8,
                    calibration_method=str(qcfg.calibration_method),
                    calibration_percentile=float(qcfg.calibration_percentile),
                )

    sync_torch_device(device)
    elapsed = time.perf_counter() - t0
    res = FastPoseQATResult(
        output_dir=out_dir,
        best_checkpoint=best_ckpt,
        fp32_onnx_path=fp32_onnx_path,
        int8_a8w8_onnx_path=int8_a8w8_onnx_path,
        epochs_trained=total_epochs,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_val_rmse_px=best_val_rmse,
        max_hidden_act_before=max_act_before,
        max_hidden_act_after=max_act_after,
        train_seconds=elapsed,
    )
    atomic_write_json(out_dir / "qat_summary.json", res.to_dict(), indent=2)
    return res
