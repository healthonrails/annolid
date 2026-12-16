"""FastPoseNet v2: high-speed, shift-equivariant, stride-2 sub-pixel pose network.

Design principles validated on real lab videos (Apple Silicon MPS, CUDA, CPU, ONNX/CoreML):
1. **Hardware-Friendly Dense Reparameterizable Backbone (`repres`) & Optional Pretrained `resnet18`**:
   - Dense 3x3 RepResBlocks (`groups=1`) map directly onto GPU/MPS/CoreML matrix engines
     (2.6x-3.1x faster on Apple Silicon MPS than depthwise-separable ConvNeXt blocks) while
     collapsing parallel 3x3 + 1x1 + BatchNorm branches into single Conv2d layers via
     ``fuse_for_inference()``.
   - Optional ImageNet-pretrained ``resnet18`` encoder (truncated at stride-16 + SPPF) gives
     instant visual transfer on small real-world lab training sets (~200-400 frames).
2. **Shift-Equivariant Stride-2 + Stride-4 Dual-Resolution FPN with SPPF Context**:
   - Fast Spatial Pyramid Pooling (SPPF) at stride-16 provides global full-frame context so
     multi-animal torso centers accurately see distant extremities (nose, tail_base).
   - Pure translation-equivariant features (no absolute CoordConv shortcuts) prevent spatial
     overfitting on tethered / head-fixed setups.
   - Stride-2 high-resolution feature fusion (`p2`) doubles spatial localization precision
     for closely spaced landmarks (ears, insect joints, rodent snouts) using static
     scale-factor upsampling for single-partition CoreML / ONNX Runtime compatibility.
3. **Unified Single-Stage Heads (zero two-stage centroid/crop training)**:
   - ``single`` mode: Stride-2 **2D Spatial Soft-Argmax (DSNT) + 1D SimCC Hybrid Head**
     with explicit presence scoring for negative background frames.
   - ``multi`` mode: **Stride-4 Dilated-Context CenterPose + Stride-2 Local Keypoint
     Heatmap & Sub-Pixel Offset Snap** with exclusive cross-instance peak assignment
     to prevent chimera swaps during close social interactions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "FASTPOSE_VARIANTS",
    "FastPoseConfig",
    "RepConvBlock",
    "TrueRepConv3x3",
    "RepResBlock",
    "DWConvNeXtBlock",
    "FastPoseNet",
    "decode_single_animal",
    "decode_multi_animal",
]

FASTPOSE_VARIANTS: Dict[str, Dict[str, Any]] = {
    "nano": {
        "channels": (24, 48, 96, 160),
        "depths": (1, 2, 2),
        "fpn_dim": 64,
        "p2_dim": 32,
        # Legacy v1 DWConvNeXt specs kept for backward-compat loading of v1 checkpoints.
        "dw_channels": (32, 64, 112),
        "dw_depths": (2, 2, 2),
        "kernel_size": 5,
        "expand_ratio": 2.0,
    },
    "small": {
        "channels": (32, 64, 128, 224),
        "depths": (2, 2, 3),
        "fpn_dim": 80,
        "p2_dim": 40,
        "dw_channels": (40, 80, 144),
        "dw_depths": (2, 3, 3),
        "kernel_size": 5,
        "expand_ratio": 2.0,
    },
    "base": {
        "channels": (48, 96, 192, 320),
        "depths": (2, 3, 3),
        "fpn_dim": 112,
        "p2_dim": 48,
        "dw_channels": (56, 112, 208),
        "dw_depths": (3, 4, 4),
        "kernel_size": 5,
        "expand_ratio": 2.5,
    },
}


@dataclass(frozen=True)
class FastPoseConfig:
    """Architecture configuration for :class:`FastPoseNet`."""

    num_keypoints: int
    mode: str = "single"  # "single" | "multi"
    variant: str = "small"  # "nano" | "small" | "base"
    input_size: Tuple[int, int] = (256, 256)  # (height, width), divisible by 16
    in_channels: int = 3
    keypoint_names: Tuple[str, ...] = ()
    skeleton_edges: Tuple[Tuple[int, int], ...] = ()
    symmetry_pairs: Tuple[Tuple[int, int], ...] = ()
    stride: int = 4  # center map stride (multi) or legacy stride
    kp_stride: int = 2  # keypoint heatmap stride (2 for v2 high-res, 4 for legacy v1)
    backbone: str = "repres"  # "repres" | "resnet18" | "shufflenet_v2" | "mobilenet_v3_small" | "hrnet_w18_small_v2" | "hrnet_w32"
    pretrained: bool = False
    use_sppf: bool = True
    preprocess_mode: str = "standard"  # "standard" | "clahe" | "clahe_blend"
    # FastPose v3 upgrades (all default to v2 values for full checkpoint compatibility):
    kp_offset_max: float = (
        0.75  # v3 uses 1.55 so 3x3 neighbor offsets are never clipped
    )
    predict_scale: bool = (
        False  # v3 adds 2-ch stride-4 (w_grid, h_grid) instance scale head
    )
    fuse_hrnet_s32: bool = False  # v3 fuses HRNet stage-4 stride-32 branch into s16
    subpixel_mode: str = (
        "centroid"  # "centroid" (v2) | "dark" (v3 quadratic Taylor + UDP flip)
    )
    # FastPose v4 edge-accuracy & reparameterization options (default to v2/v3 values):
    head_act: str = "silu"  # "silu" | "relu"
    use_repvgg_heads: bool = (
        False  # True -> TrueRepConv3x3 (3x3+1x1+IdBN) fused to 1x 3x3 Conv at inference
    )
    compact_heads: bool = False  # True -> leaner edge heads (single: 1-conv refine + shared SimCC + no DSNT; multi: 2-conv center + 1-conv kp)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_keypoints": int(self.num_keypoints),
            "mode": str(self.mode),
            "variant": str(self.variant),
            "input_size": [int(self.input_size[0]), int(self.input_size[1])],
            "in_channels": int(self.in_channels),
            "keypoint_names": list(self.keypoint_names),
            "skeleton_edges": [[int(a), int(b)] for a, b in self.skeleton_edges],
            "symmetry_pairs": [[int(a), int(b)] for a, b in self.symmetry_pairs],
            "stride": int(self.stride),
            "kp_stride": int(self.kp_stride),
            "backbone": str(self.backbone),
            "pretrained": bool(self.pretrained),
            "use_sppf": bool(self.use_sppf),
            "preprocess_mode": str(self.preprocess_mode),
            "kp_offset_max": float(self.kp_offset_max),
            "predict_scale": bool(self.predict_scale),
            "fuse_hrnet_s32": bool(self.fuse_hrnet_s32),
            "subpixel_mode": str(self.subpixel_mode),
            "head_act": str(self.head_act),
            "use_repvgg_heads": bool(self.use_repvgg_heads),
            "compact_heads": bool(self.compact_heads),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FastPoseConfig":
        raw_size = data.get("input_size") or [256, 256]
        # Legacy v1 checkpoints did not store "backbone" or "kp_stride".
        is_legacy_v1 = "backbone" not in data and "kp_stride" not in data
        default_backbone = "convnext_dw" if is_legacy_v1 else "repres"
        default_kp_stride = int(data.get("stride", 4)) if is_legacy_v1 else 2
        return cls(
            num_keypoints=int(data["num_keypoints"]),
            mode=str(data.get("mode", "single")),
            variant=str(data.get("variant", "small")),
            input_size=(int(raw_size[0]), int(raw_size[1])),
            in_channels=int(data.get("in_channels", 3)),
            keypoint_names=tuple(str(k) for k in (data.get("keypoint_names") or ())),
            skeleton_edges=tuple(
                (int(e[0]), int(e[1])) for e in (data.get("skeleton_edges") or ())
            ),
            symmetry_pairs=tuple(
                (int(p[0]), int(p[1])) for p in (data.get("symmetry_pairs") or ())
            ),
            stride=int(data.get("stride", 4)),
            kp_stride=int(data.get("kp_stride", default_kp_stride)),
            backbone=str(data.get("backbone", default_backbone)),
            pretrained=bool(data.get("pretrained", False)),
            use_sppf=bool(data.get("use_sppf", True)),
            preprocess_mode=str(data.get("preprocess_mode", "standard")),
            kp_offset_max=float(data.get("kp_offset_max", 0.75)),
            predict_scale=bool(data.get("predict_scale", False)),
            fuse_hrnet_s32=bool(data.get("fuse_hrnet_s32", False)),
            subpixel_mode=str(data.get("subpixel_mode", "centroid")),
            head_act=str(data.get("head_act", "silu")),
            use_repvgg_heads=bool(data.get("use_repvgg_heads", False)),
            compact_heads=bool(data.get("compact_heads", False)),
        )


def _fuse_conv1d_bn1d_weights(
    conv: nn.Conv1d, bn: nn.BatchNorm1d
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold ``Conv1d + BatchNorm1d`` into equivalent ``(weight, bias)`` tensors."""
    w = conv.weight
    b = conv.bias if conv.bias is not None else torch.zeros(w.shape[0], device=w.device)
    gamma = bn.weight
    beta = bn.bias
    mean = bn.running_mean
    var = bn.running_var
    eps = bn.eps
    std = torch.sqrt(var + eps)
    scale = gamma / std
    w_fused = w * scale.reshape(-1, 1, 1)
    b_fused = (b - mean) * scale + beta
    return w_fused, b_fused


def _fuse_conv_bn_weights(
    conv: nn.Conv2d, bn: nn.BatchNorm2d
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold ``Conv2d + BatchNorm2d`` into equivalent ``(weight, bias)`` tensors."""
    w = conv.weight
    b = conv.bias if conv.bias is not None else torch.zeros(w.shape[0], device=w.device)
    gamma = bn.weight
    beta = bn.bias
    mean = bn.running_mean
    var = bn.running_var
    eps = bn.eps
    std = torch.sqrt(var + eps)
    scale = gamma / std
    w_fused = w * scale.reshape(-1, 1, 1, 1)
    b_fused = (b - mean) * scale + beta
    return w_fused, b_fused


class RepConvBlock(nn.Module):
    """RepVGG-style 3x3 + 1x1 parallel conv block that fuses into one 3x3 Conv2d."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        stride: int = 1,
        groups: int = 1,
        act: bool = True,
    ) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.stride = int(stride)
        self.groups = int(groups)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

        self.conv3 = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=groups,
            bias=False,
        )
        self.bn3 = nn.BatchNorm2d(out_ch)
        self.conv1 = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=1,
            stride=stride,
            padding=0,
            groups=groups,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.fused_conv: Optional[nn.Conv2d] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused_conv is not None:
            return self.act(self.fused_conv(x))
        out = self.bn3(self.conv3(x)) + self.bn1(self.conv1(x))
        return self.act(out)

    @torch.no_grad()
    def fuse(self) -> None:
        if self.fused_conv is not None:
            return
        w3, b3 = _fuse_conv_bn_weights(self.conv3, self.bn3)
        w1, b1 = _fuse_conv_bn_weights(self.conv1, self.bn1)
        w1_pad = F.pad(w1, (1, 1, 1, 1))
        fused = nn.Conv2d(
            self.in_ch,
            self.out_ch,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            groups=self.groups,
            bias=True,
        ).to(device=w3.device, dtype=w3.dtype)
        fused.weight.copy_(w3 + w1_pad)
        fused.bias.copy_(b3 + b1)
        self.fused_conv = fused
        del self.conv3, self.bn3, self.conv1, self.bn1


def _make_activation(act_type: str = "silu") -> nn.Module:
    norm = str(act_type or "silu").strip().lower()
    if norm == "relu":
        return nn.ReLU(inplace=True)
    if norm == "none":
        return nn.Identity()
    return nn.SiLU(inplace=True)


class TrueRepConv3x3(nn.Module):
    """Full RepVGG 3x3 + 1x1 + Identity-BN block that fuses algebraically into ONE 3x3 Conv2d.

    Gives multi-branch gradient flow and small-sample generalization during training while
    collapsing to a single bias-enabled 3x3 Conv2d + activation at inference (zero extra FLOPs).
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        act_type: str = "silu",
        use_identity: bool = True,
    ) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.use_id = bool(use_identity and self.in_ch == self.out_ch)
        self.conv3 = nn.Conv2d(self.in_ch, self.out_ch, 3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.out_ch)
        self.conv1 = nn.Conv2d(self.in_ch, self.out_ch, 1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(self.out_ch)
        self.bn_id: Optional[nn.BatchNorm2d] = (
            nn.BatchNorm2d(self.out_ch) if self.use_id else None
        )
        self.act = _make_activation(act_type)
        self.fused_conv: Optional[nn.Conv2d] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused_conv is not None:
            return self.act(self.fused_conv(x))
        out = self.bn3(self.conv3(x)) + self.bn1(self.conv1(x))
        if self.bn_id is not None:
            out = out + self.bn_id(x)
        return self.act(out)

    @torch.no_grad()
    def fuse(self) -> None:
        if self.fused_conv is not None:
            return
        w3, b3 = _fuse_conv_bn_weights(self.conv3, self.bn3)
        w1, b1 = _fuse_conv_bn_weights(self.conv1, self.bn1)
        w_tot = w3 + F.pad(w1, (1, 1, 1, 1))
        b_tot = b3 + b1
        if self.bn_id is not None:
            c = self.in_ch
            id_w = torch.zeros((c, c, 3, 3), device=w3.device, dtype=w3.dtype)
            idx = torch.arange(c, device=w3.device)
            id_w[idx, idx, 1, 1] = 1.0
            std = torch.sqrt(self.bn_id.running_var + self.bn_id.eps)
            scale = self.bn_id.weight / std
            w_tot = w_tot + id_w * scale.reshape(-1, 1, 1, 1)
            b_tot = b_tot + (0.0 - self.bn_id.running_mean) * scale + self.bn_id.bias
        fused = nn.Conv2d(
            self.in_ch, self.out_ch, kernel_size=3, padding=1, bias=True
        ).to(device=w_tot.device, dtype=w_tot.dtype)
        fused.weight.copy_(w_tot)
        fused.bias.copy_(b_tot)
        self.fused_conv = fused
        del self.conv3, self.bn3, self.conv1, self.bn1
        self.bn_id = None


class ConvBNAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + activation block with algebraic BN fusion."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        kernel_size: int = 1,
        stride: int = 1,
        padding: Optional[int] = None,
        dilation: int = 1,
        groups: int = 1,
        act: bool = True,
        act_type: str = "silu",
    ) -> None:
        super().__init__()
        pad = (
            ((int(kernel_size) - 1) * int(dilation)) // 2
            if padding is None
            else int(padding)
        )
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            dilation=dilation,
            groups=groups,
            bias=False,
        )
        self.bn: Optional[nn.BatchNorm2d] = nn.BatchNorm2d(out_ch)
        self.act = _make_activation(act_type) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.bn is not None:
            y = self.bn(y)
        return self.act(y)

    @torch.no_grad()
    def fuse(self) -> None:
        if self.bn is None:
            return
        w, b = _fuse_conv_bn_weights(self.conv, self.bn)
        fused = nn.Conv2d(
            self.conv.in_channels,
            self.conv.out_channels,
            kernel_size=self.conv.kernel_size,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
            bias=True,
        ).to(device=w.device, dtype=w.dtype)
        fused.weight.copy_(w)
        fused.bias.copy_(b)
        self.conv = fused
        self.bn = None


class RepResBlock(nn.Module):
    """Hardware-friendly dense 3x3 residual block with algebraic BN fusion (2 Conv2ds)."""

    def __init__(
        self, channels: int, *, act_type: str = "silu", use_rep: bool = False
    ) -> None:
        super().__init__()
        if use_rep:
            self.conv1: nn.Module = TrueRepConv3x3(
                channels, channels, act_type=act_type, use_identity=True
            )
            self.conv2: nn.Module = TrueRepConv3x3(
                channels, channels, act_type="none", use_identity=False
            )
        else:
            self.conv1 = ConvBNAct(
                channels, channels, kernel_size=3, stride=1, act=True, act_type=act_type
            )
            self.conv2 = ConvBNAct(
                channels, channels, kernel_size=3, stride=1, act=False
            )
        self.act = _make_activation(act_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class SPPFBlock(nn.Module):
    """Fast Spatial Pyramid Pooling for global full-frame receptive field at stride-16."""

    def __init__(
        self, channels: int, pool_size: int = 5, *, act_type: str = "silu"
    ) -> None:
        super().__init__()
        mid = max(16, int(channels) // 2)
        self.cv1 = ConvBNAct(channels, mid, kernel_size=1, act=True, act_type=act_type)
        self.pool = nn.MaxPool2d(
            kernel_size=int(pool_size), stride=1, padding=int(pool_size) // 2
        )
        self.cv2 = ConvBNAct(
            mid * 4, channels, kernel_size=1, act=True, act_type=act_type
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y0 = self.cv1(x)
        y1 = self.pool(y0)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        return self.cv2(torch.cat([y0, y1, y2, y3], dim=1))


class ChannelAttention(nn.Module):
    """Lightweight Squeeze-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, int(channels) // max(1, int(reduction)))
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3), keepdim=True)
        w = F.silu(self.fc1(w), inplace=True)
        w = torch.sigmoid(self.fc2(w))
        return x * w


class DWConvNeXtBlock(nn.Module):
    """Legacy v1 depthwise-separable ConvNeXt block (retained for v1 checkpoint loading)."""

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int = 5,
        expand_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        hidden = max(channels, int(round(channels * float(expand_ratio))))
        self.dw = ConvBNAct(
            channels,
            channels,
            kernel_size=kernel_size,
            stride=1,
            groups=channels,
            act=False,
        )
        self.pw1 = ConvBNAct(channels, hidden, kernel_size=1, act=True)
        self.attn = ChannelAttention(hidden, reduction=4)
        self.pw2 = ConvBNAct(hidden, channels, kernel_size=1, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dw(x)
        out = self.pw1(out)
        out = self.attn(out)
        out = self.pw2(out)
        return x + out


class _ResNet18TruncatedEncoder(nn.Module):
    """ResNet-18 truncated at stride-16 (layer3) returning ``(s2, s4, s8, s16)``."""

    def __init__(self, *, pretrained: bool = True, in_channels: int = 3) -> None:
        super().__init__()
        import torchvision.models as tvm

        weights = None
        if pretrained and int(in_channels) == 3:
            try:
                weights = tvm.ResNet18_Weights.IMAGENET1K_V1
            except Exception:
                weights = None
        try:
            net = tvm.resnet18(weights=weights)
        except Exception:
            # Offline fallback when pretrained weights are not cached locally.
            net = tvm.resnet18(weights=None)

        if int(in_channels) != 3:
            self.conv1 = nn.Conv2d(
                int(in_channels), 64, kernel_size=7, stride=2, padding=3, bias=False
            )
        else:
            self.conv1 = net.conv1
        self.bn1: Optional[nn.BatchNorm2d] = net.bn1
        self.relu = net.relu
        self.maxpool = net.maxpool
        self.layer1 = net.layer1  # stride 4, 64 ch
        self.layer2 = net.layer2  # stride 8, 128 ch
        self.layer3 = net.layer3  # stride 16, 256 ch
        self.out_channels = (64, 64, 128, 256)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        y = self.conv1(x)
        if self.bn1 is not None:
            y = self.bn1(y)
        s2 = self.relu(y)
        s4 = self.layer1(self.maxpool(s2))
        s8 = self.layer2(s4)
        s16 = self.layer3(s8)
        return s2, s4, s8, s16

    @torch.no_grad()
    def fuse(self) -> None:
        if self.bn1 is not None:
            w, b = _fuse_conv_bn_weights(self.conv1, self.bn1)
            fused = nn.Conv2d(
                self.conv1.in_channels,
                self.conv1.out_channels,
                kernel_size=self.conv1.kernel_size,
                stride=self.conv1.stride,
                padding=self.conv1.padding,
                bias=True,
            ).to(device=w.device, dtype=w.dtype)
            fused.weight.copy_(w)
            fused.bias.copy_(b)
            self.conv1 = fused
            self.bn1 = None
        for layer in (self.layer1, self.layer2, self.layer3):
            for block in layer:
                for cname, bname in (("conv1", "bn1"), ("conv2", "bn2")):
                    conv = getattr(block, cname, None)
                    bn = getattr(block, bname, None)
                    if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                        w, b = _fuse_conv_bn_weights(conv, bn)
                        fconv = nn.Conv2d(
                            conv.in_channels,
                            conv.out_channels,
                            kernel_size=conv.kernel_size,
                            stride=conv.stride,
                            padding=conv.padding,
                            bias=True,
                        ).to(device=w.device, dtype=w.dtype)
                        fconv.weight.copy_(w)
                        fconv.bias.copy_(b)
                        setattr(block, cname, fconv)
                        setattr(block, bname, nn.Identity())
                ds = getattr(block, "downsample", None)
                if (
                    isinstance(ds, nn.Sequential)
                    and len(ds) == 2
                    and isinstance(ds[0], nn.Conv2d)
                    and isinstance(ds[1], nn.BatchNorm2d)
                ):
                    w, b = _fuse_conv_bn_weights(ds[0], ds[1])
                    fconv = nn.Conv2d(
                        ds[0].in_channels,
                        ds[0].out_channels,
                        kernel_size=ds[0].kernel_size,
                        stride=ds[0].stride,
                        padding=ds[0].padding,
                        bias=True,
                    ).to(device=w.device, dtype=w.dtype)
                    fconv.weight.copy_(w)
                    fconv.bias.copy_(b)
                    block.downsample = nn.Sequential(fconv)


@torch.no_grad()
def _fuse_sequential_conv_bns(root: nn.Module) -> None:
    """Fold adjacent ``(Conv2d, BatchNorm2d)`` pairs inside any ``nn.Sequential`` container."""
    for mod in root.modules():
        if not isinstance(mod, nn.Sequential) or len(mod) < 2:
            continue
        children = list(mod.named_children())
        i = 0
        while i + 1 < len(children):
            cname, cmod = children[i]
            bname, bmod = children[i + 1]
            if isinstance(cmod, nn.Conv2d) and isinstance(bmod, nn.BatchNorm2d):
                w, b = _fuse_conv_bn_weights(cmod, bmod)
                fused = nn.Conv2d(
                    cmod.in_channels,
                    cmod.out_channels,
                    kernel_size=cmod.kernel_size,
                    stride=cmod.stride,
                    padding=cmod.padding,
                    dilation=cmod.dilation,
                    groups=cmod.groups,
                    bias=True,
                ).to(device=w.device, dtype=w.dtype)
                fused.weight.copy_(w)
                fused.bias.copy_(b)
                setattr(mod, cname, fused)
                setattr(mod, bname, nn.Identity())
                i += 2
            else:
                i += 1


class _ShuffleNetV2TruncatedEncoder(nn.Module):
    """CPU-optimized ShuffleNetV2-x1.0 truncated at stride-16 returning ``(s2, s4, s8, s16)``."""

    def __init__(self, *, pretrained: bool = True, in_channels: int = 3) -> None:
        super().__init__()
        import torchvision.models as tvm

        weights = None
        if pretrained and int(in_channels) == 3:
            try:
                weights = tvm.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1
            except Exception:
                weights = None
        try:
            net = tvm.shufflenet_v2_x1_0(weights=weights)
        except Exception:
            net = tvm.shufflenet_v2_x1_0(weights=None)

        if int(in_channels) != 3:
            self.conv1: nn.Module = nn.Sequential(
                nn.Conv2d(
                    int(in_channels), 24, kernel_size=3, stride=2, padding=1, bias=False
                ),
                nn.BatchNorm2d(24),
                nn.ReLU(inplace=True),
            )
        else:
            self.conv1 = net.conv1
        self.maxpool = net.maxpool
        self.stage2 = net.stage2  # stride 8, 116 ch
        self.stage3 = net.stage3  # stride 16, 232 ch
        self.out_channels = (24, 24, 116, 232)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s2 = self.conv1(x)
        s4 = self.maxpool(s2)
        s8 = self.stage2(s4)
        s16 = self.stage3(s8)
        return s2, s4, s8, s16

    @torch.no_grad()
    def fuse(self) -> None:
        _fuse_sequential_conv_bns(self)


class _MobileNetV3SmallTruncatedEncoder(nn.Module):
    """Ultra-light MobileNetV3-Small truncated at stride-16 returning ``(s2, s4, s8, s16)``."""

    def __init__(self, *, pretrained: bool = True, in_channels: int = 3) -> None:
        super().__init__()
        import torchvision.models as tvm

        weights = None
        if pretrained and int(in_channels) == 3:
            try:
                weights = tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            except Exception:
                weights = None
        try:
            feats = tvm.mobilenet_v3_small(weights=weights).features
        except Exception:
            feats = tvm.mobilenet_v3_small(weights=None).features

        if int(in_channels) != 3:
            self.s2_block: nn.Module = nn.Sequential(
                nn.Conv2d(
                    int(in_channels), 16, kernel_size=3, stride=2, padding=1, bias=False
                ),
                nn.BatchNorm2d(16),
                nn.Hardswish(inplace=True),
            )
        else:
            self.s2_block = feats[0]
        self.s4_block = feats[1]  # stride 4, 16 ch
        self.s8_block = nn.Sequential(feats[2], feats[3])  # stride 8, 24 ch
        self.s16_block = nn.Sequential(
            feats[4], feats[5], feats[6], feats[7], feats[8]
        )  # stride 16, 48 ch
        self.out_channels = (16, 16, 24, 48)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s2 = self.s2_block(x)
        s4 = self.s4_block(s2)
        s8 = self.s8_block(s4)
        s16 = self.s16_block(s8)
        return s2, s4, s8, s16

    @torch.no_grad()
    def fuse(self) -> None:
        _fuse_sequential_conv_bns(self)


class _HRNetEncoder(nn.Module):
    """True 4-stage parallel multi-resolution HRNet encoder (``hrnet_w32`` / ``hrnet_w18_small_v2``).

    Strips ImageNet classification head modules (``incre_modules``, ``downsamp_modules``,
    ``final_layer``, ``classifier``) and returns ``(s2, s4, s8, s16)`` for :class:`FastPoseNet`
    plus ``forward_stage4(x) -> [s4, s8, s16, s32]`` for :class:`TopDownPoseNet`.
    """

    def __init__(
        self,
        *,
        arch: str = "hrnet_w32",
        pretrained: bool = True,
        in_channels: int = 3,
        fuse_s32: bool = False,
    ) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                f"HRNet backbone {arch!r} requires optional dependency 'timm'. "
                "Install it with `pip install timm` (or `pip install 'annolid[all]'`)."
            ) from exc

        arch_norm = str(arch).strip().lower()
        if arch_norm not in {"hrnet_w32", "hrnet_w18_small_v2", "hrnet_w18"}:
            raise ValueError(
                f"Unsupported HRNet variant {arch!r}; expected 'hrnet_w32', "
                "'hrnet_w18_small_v2', or 'hrnet_w18'."
            )
        self.arch = arch_norm
        try:
            net = timm.create_model(
                arch_norm,
                pretrained=bool(pretrained and int(in_channels) == 3),
            )
        except Exception:
            # Offline fallback when pretrained weights are not cached locally.
            net = timm.create_model(arch_norm, pretrained=False)

        if int(in_channels) != 3:
            self.conv1: nn.Conv2d = nn.Conv2d(
                int(in_channels), 64, kernel_size=3, stride=2, padding=1, bias=False
            )
        else:
            self.conv1 = net.conv1
        self.bn1: nn.Module = net.bn1
        self.act1: nn.Module = net.act1
        self.conv2: nn.Conv2d = net.conv2
        self.bn2: nn.Module = net.bn2
        self.act2: nn.Module = net.act2
        self.layer1: nn.Module = net.layer1
        self.transition1: nn.ModuleList = net.transition1
        self.stage2: nn.Module = net.stage2
        self.transition2: nn.ModuleList = net.transition2
        self.stage3: nn.Module = net.stage3
        self.transition3: nn.ModuleList = net.transition3
        self.stage4: nn.Module = net.stage4

        if arch_norm == "hrnet_w32":
            self.stage4_channels = (32, 64, 128, 256)
        elif arch_norm in {"hrnet_w18_small_v2", "hrnet_w18"}:
            self.stage4_channels = (18, 36, 72, 144)
        self.out_channels = (
            64,
            self.stage4_channels[0],
            self.stage4_channels[1],
            self.stage4_channels[2],
        )
        self.fuse_s32 = bool(fuse_s32)
        if self.fuse_s32:
            self.s32_proj: Optional[ConvBNAct] = ConvBNAct(
                self.stage4_channels[3],
                self.stage4_channels[2],
                kernel_size=1,
                act=False,
            )
        else:
            self.s32_proj = None

    def _run_stages(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        in_h, in_w = int(x.shape[2]), int(x.shape[3])
        pad_h = (32 - (in_h % 32)) % 32
        pad_w = (32 - (in_w % 32)) % 32
        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        else:
            x_in = x

        s2 = self.act1(self.bn1(self.conv1(x_in)))
        y = self.act2(self.bn2(self.conv2(s2)))
        y = self.layer1(y)
        xl = [t(y) for t in self.transition1]
        yl = self.stage2(xl)
        xl = [
            t(yl[-1]) if not isinstance(t, nn.Identity) else yl[i]
            for i, t in enumerate(self.transition2)
        ]
        yl = self.stage3(xl)
        xl = [
            t(yl[-1]) if not isinstance(t, nn.Identity) else yl[i]
            for i, t in enumerate(self.transition3)
        ]
        yl = self.stage4(xl)
        out_streams = list(yl)
        if pad_h > 0 or pad_w > 0:
            s2 = s2[:, :, : max(1, (in_h + 1) // 2), : max(1, (in_w + 1) // 2)]
            strides = (4, 8, 16, 32)
            for idx, st in enumerate(strides):
                if idx < len(out_streams):
                    th = max(1, (in_h + st - 1) // st)
                    tw = max(1, (in_w + st - 1) // st)
                    out_streams[idx] = out_streams[idx][:, :, :th, :tw]
        return s2, out_streams

    def forward_stage4(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return all four stage-4 parallel multi-resolution streams ``[s4, s8, s16, s32]``."""
        _s2, yl = self._run_stages(x)
        return yl

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s2, yl = self._run_stages(x)
        s16 = yl[2]
        if self.fuse_s32 and self.s32_proj is not None and len(yl) >= 4:
            s32_p = self.s32_proj(yl[3])
            h32, w32 = int(s32_p.shape[2]), int(s32_p.shape[3])
            h16, w16 = int(s16.shape[2]), int(s16.shape[3])
            if h32 * 2 == h16 and w32 * 2 == w16:
                s32_up = F.interpolate(
                    s32_p, scale_factor=2.0, mode="bilinear", align_corners=False
                )
            else:
                s32_up = F.interpolate(
                    s32_p,
                    size=(h16, w16),
                    mode="bilinear",
                    align_corners=False,
                )
            s16 = s16 + s32_up
        return s2, yl[0], yl[1], s16

    @torch.no_grad()
    def fuse(self) -> None:
        """Algebraically fold every Conv2d + BatchNorm2d pair across all 4 HRNet stages."""
        for mod in self.modules():
            for cname, bname in (
                ("conv1", "bn1"),
                ("conv2", "bn2"),
                ("conv3", "bn3"),
            ):
                conv = getattr(mod, cname, None)
                bn = getattr(mod, bname, None)
                if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                    w, b = _fuse_conv_bn_weights(conv, bn)
                    fused = nn.Conv2d(
                        conv.in_channels,
                        conv.out_channels,
                        kernel_size=conv.kernel_size,
                        stride=conv.stride,
                        padding=conv.padding,
                        dilation=conv.dilation,
                        groups=conv.groups,
                        bias=True,
                    ).to(device=w.device, dtype=w.dtype)
                    fused.weight.copy_(w)
                    fused.bias.copy_(b)
                    setattr(mod, cname, fused)
                    setattr(mod, bname, nn.Identity())
        _fuse_sequential_conv_bns(self)


class _RepResEncoder(nn.Module):
    """Hardware-friendly dense 3x3 RepRes encoder returning ``(s2, s4, s8, s16)``."""

    def __init__(
        self,
        in_channels: int,
        channels: Tuple[int, int, int, int],
        depths: Tuple[int, int, int],
    ) -> None:
        super().__init__()
        c0, c1, c2, c3 = channels
        d1, d2, d3 = depths
        self.stem2 = RepConvBlock(in_channels, c0, stride=2, act=True)
        self.stem4 = RepConvBlock(c0, c1, stride=2, act=True)
        self.stage1 = nn.Sequential(*[RepResBlock(c1) for _ in range(d1)])
        self.down2 = RepConvBlock(c1, c2, stride=2, act=True)
        self.stage2 = nn.Sequential(*[RepResBlock(c2) for _ in range(d2)])
        self.down3 = RepConvBlock(c2, c3, stride=2, act=True)
        self.stage3 = nn.Sequential(*[RepResBlock(c3) for _ in range(d3)])
        self.out_channels = (c0, c1, c2, c3)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s2 = self.stem2(x)
        s4 = self.stage1(self.stem4(s2))
        s8 = self.stage2(self.down2(s4))
        s16 = self.stage3(self.down3(s8))
        return s2, s4, s8, s16


class _SingleAnimalHead(nn.Module):
    """Stride-2 Hybrid 2D Heatmap + 1D SimCC head (CoreML-native, optional compact v4 edge path)."""

    def __init__(
        self,
        kp_ch: int,
        ctx_ch: int,
        num_keypoints: int,
        *,
        kp_stride: int = 2,
        act_type: str = "silu",
        use_rep: bool = False,
        compact: bool = False,
    ) -> None:
        super().__init__()
        self.num_keypoints = int(num_keypoints)
        self.kp_stride = int(kp_stride)
        self.compact = bool(compact)

        def _blk3(c: int) -> nn.Module:
            if use_rep:
                return TrueRepConv3x3(c, c, act_type=act_type, use_identity=True)
            return ConvBNAct(c, c, kernel_size=3, act=True, act_type=act_type)

        if self.compact:
            self.refine = nn.Sequential(_blk3(kp_ch))
        else:
            self.refine = nn.Sequential(_blk3(kp_ch), _blk3(kp_ch))
        self.hm_head = nn.Conv2d(kp_ch, self.num_keypoints, kernel_size=1, bias=True)
        nn.init.constant_(self.hm_head.bias, -2.19)

        if not self.compact:
            self.offset_head: Optional[nn.Conv2d] = nn.Conv2d(
                kp_ch, self.num_keypoints * 2, kernel_size=1, bias=True
            )
            nn.init.zeros_(self.offset_head.weight)
            nn.init.zeros_(self.offset_head.bias)
            # 1D SimCC branches (upsample by kp_stride -> full pixel resolution with static factor).
            self.simcc_proj: Optional[nn.Module] = _blk3(kp_ch)
        else:
            self.offset_head = None
            self.simcc_proj = None

        self.simcc_x_net = nn.Sequential(
            nn.Conv1d(kp_ch, kp_ch, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(kp_ch),
            _make_activation(act_type),
            nn.Conv1d(kp_ch, self.num_keypoints, kernel_size=1, bias=True),
        )
        self.simcc_y_net = nn.Sequential(
            nn.Conv1d(kp_ch, kp_ch, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(kp_ch),
            _make_activation(act_type),
            nn.Conv1d(kp_ch, self.num_keypoints, kernel_size=1, bias=True),
        )

        self.vis_fc = nn.Sequential(
            nn.Linear(ctx_ch, max(32, ctx_ch // 2)),
            _make_activation(act_type),
            nn.Linear(max(32, ctx_ch // 2), self.num_keypoints),
        )

    def forward(
        self,
        feat_kp: torch.Tensor,
        feat_ctx: torch.Tensor,
        *,
        input_hw: Tuple[int, int],
    ) -> Dict[str, torch.Tensor]:
        h_in, w_in = int(input_hw[0]), int(input_hw[1])
        f = self.refine(feat_kp)
        hm_logits = self.hm_head(f)  # (B, K, H_k, W_k)

        coords_dsnt: Optional[torch.Tensor] = None
        if not self.compact and self.offset_head is not None:
            offsets = torch.tanh(self.offset_head(f)) * 0.75  # (B, 2K, H_k, W_k)

            b, k, hk, wk = hm_logits.shape
            if torch.onnx.is_in_onnx_export():
                hk_i = max(1, h_in // self.kp_stride)
                wk_i = max(1, w_in // self.kp_stride)
            else:
                hk_i = max(1, int(hk))
                wk_i = max(1, int(wk))

            probs = F.softmax(hm_logits.reshape(b, k, hk_i * wk_i), dim=-1).reshape(
                b, k, hk_i, wk_i
            )
            stride_x = float(w_in) / float(wk_i)
            stride_y = float(h_in) / float(hk_i)
            xs = (torch.arange(wk_i, device=f.device, dtype=f.dtype) + 0.5) * stride_x
            ys = (torch.arange(hk_i, device=f.device, dtype=f.dtype) + 0.5) * stride_y
            exp_x = (probs.sum(dim=2) * xs.view(1, 1, wk_i)).sum(dim=-1)
            exp_y = (probs.sum(dim=3) * ys.view(1, 1, hk_i)).sum(dim=-1)

            off_xy = offsets.reshape(b, k, 2, hk_i, wk_i)
            dx = (probs * off_xy[:, :, 0]).sum(dim=(2, 3)) * stride_x
            dy = (probs * off_xy[:, :, 1]).sum(dim=(2, 3)) * stride_y
            coords_dsnt = torch.stack([exp_x + dx, exp_y + dy], dim=-1)

        # 1D SimCC marginal logits with static scale_factor upsampling (CoreML-friendly).
        sf = self.simcc_proj(f) if self.simcc_proj is not None else f
        feat_x = sf.mean(dim=2) + sf.amax(dim=2)
        feat_y = sf.mean(dim=3) + sf.amax(dim=3)
        up_factor = float(self.kp_stride)
        feat_x_up = F.interpolate(
            feat_x, scale_factor=up_factor, mode="linear", align_corners=False
        )
        feat_y_up = F.interpolate(
            feat_y, scale_factor=up_factor, mode="linear", align_corners=False
        )
        hm_x_up = F.interpolate(
            hm_logits.amax(dim=2),
            scale_factor=up_factor,
            mode="linear",
            align_corners=False,
        )
        hm_y_up = F.interpolate(
            hm_logits.amax(dim=3),
            scale_factor=up_factor,
            mode="linear",
            align_corners=False,
        )
        simcc_x = self.simcc_x_net(feat_x_up) + hm_x_up
        simcc_y = self.simcc_y_net(feat_y_up) + hm_y_up

        pooled = feat_ctx.mean(dim=(2, 3)) + feat_ctx.amax(dim=(2, 3))
        vis_logits = self.vis_fc(pooled)

        out = {
            "hm_logits": hm_logits,
            "simcc_x": simcc_x,
            "simcc_y": simcc_y,
            "vis_logits": vis_logits,
        }
        if coords_dsnt is not None:
            out["coords_dsnt"] = coords_dsnt
        return out


class _MultiAnimalHead(nn.Module):
    """Stride-4 Context CenterPose + Stride-2/4 Local Keypoint Heatmap & Offset head."""

    def __init__(
        self,
        kp_ch: int,
        ctx_ch: int,
        num_keypoints: int,
        *,
        kp_offset_max: float = 0.75,
        predict_scale: bool = False,
        act_type: str = "silu",
        use_rep: bool = False,
        compact: bool = False,
    ) -> None:
        super().__init__()
        self.num_keypoints = int(num_keypoints)
        self.kp_offset_max = float(kp_offset_max)
        self.predict_scale = bool(predict_scale)

        def _blk3(c: int) -> nn.Module:
            if use_rep:
                return TrueRepConv3x3(c, c, act_type=act_type, use_identity=True)
            return ConvBNAct(c, c, kernel_size=3, act=True, act_type=act_type)

        # Branch 1 (stride-4): fast dense residual tower on FPN features.
        if compact:
            self.center_tower = nn.Sequential(
                RepResBlock(ctx_ch, act_type=act_type, use_rep=use_rep)
            )
        else:
            self.center_tower = nn.Sequential(
                RepResBlock(ctx_ch, act_type=act_type, use_rep=use_rep),
                _blk3(ctx_ch),
            )
        self.center_hm = nn.Conv2d(ctx_ch, 1, kernel_size=1, bias=True)
        nn.init.constant_(self.center_hm.bias, -2.19)

        self.center_offsets = nn.Conv2d(
            ctx_ch, self.num_keypoints * 2, kernel_size=1, bias=True
        )
        nn.init.zeros_(self.center_offsets.bias)

        self.center_kp_vis = nn.Conv2d(
            ctx_ch, self.num_keypoints, kernel_size=1, bias=True
        )
        nn.init.constant_(self.center_kp_vis.bias, 0.0)

        if self.predict_scale:
            self.center_scale: Optional[nn.Conv2d] = nn.Conv2d(
                ctx_ch, 2, kernel_size=1, bias=True
            )
            nn.init.zeros_(self.center_scale.weight)
            nn.init.constant_(self.center_scale.bias, 1.5)
        else:
            self.center_scale = None

        # Branch 2 (stride-2/4): lean high-resolution local keypoint heatmaps + sub-pixel offsets.
        if compact:
            self.kp_tower = nn.Sequential(_blk3(kp_ch))
        else:
            self.kp_tower = nn.Sequential(_blk3(kp_ch), _blk3(kp_ch))
        self.kp_hm = nn.Conv2d(kp_ch, self.num_keypoints, kernel_size=1, bias=True)
        nn.init.constant_(self.kp_hm.bias, -2.19)

        self.kp_offsets = nn.Conv2d(
            kp_ch, self.num_keypoints * 2, kernel_size=1, bias=True
        )
        nn.init.zeros_(self.kp_offsets.weight)
        nn.init.zeros_(self.kp_offsets.bias)

    def forward(
        self, feat_kp: torch.Tensor, feat_ctx: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        cf = self.center_tower(feat_ctx)
        kf = self.kp_tower(feat_kp)
        out = {
            "center_logits": self.center_hm(cf),
            "center_offsets": self.center_offsets(cf),
            "center_kp_vis": self.center_kp_vis(cf),
            "kp_logits": self.kp_hm(kf),
            "kp_offsets": torch.tanh(self.kp_offsets(kf)) * self.kp_offset_max,
        }
        if self.predict_scale and self.center_scale is not None:
            out["center_scale"] = F.softplus(self.center_scale(cf)) + 1.0
        return out


class FastPoseNet(nn.Module):
    """Annolid FastPose v2 network supporting ``single`` and ``multi`` animal modes."""

    def __init__(self, config: FastPoseConfig) -> None:
        super().__init__()
        self.config = config
        spec = FASTPOSE_VARIANTS.get(str(config.variant).lower())
        if spec is None:
            raise ValueError(
                f"Unknown FastPose variant {config.variant!r}; expected one of {sorted(FASTPOSE_VARIANTS)}"
            )
        fpn_dim = int(spec["fpn_dim"])
        p2_dim = int(spec["p2_dim"])
        bb_name = str(config.backbone or "repres").strip().lower()

        if bb_name == "resnet18":
            self.encoder: nn.Module = _ResNet18TruncatedEncoder(
                pretrained=bool(config.pretrained), in_channels=int(config.in_channels)
            )
            c0, c1, c2, c3 = self.encoder.out_channels
            fpn_dim = max(fpn_dim, 80)
            p2_dim = max(p2_dim, 40)
        elif bb_name == "shufflenet_v2":
            self.encoder = _ShuffleNetV2TruncatedEncoder(
                pretrained=bool(config.pretrained), in_channels=int(config.in_channels)
            )
            c0, c1, c2, c3 = self.encoder.out_channels
            if str(config.variant).lower() == "nano":
                fpn_dim = min(fpn_dim, 48)
                p2_dim = min(p2_dim, 24)
        elif bb_name == "mobilenet_v3_small":
            self.encoder = _MobileNetV3SmallTruncatedEncoder(
                pretrained=bool(config.pretrained), in_channels=int(config.in_channels)
            )
            c0, c1, c2, c3 = self.encoder.out_channels
            if str(config.variant).lower() == "nano":
                fpn_dim = min(fpn_dim, 48)
                p2_dim = min(p2_dim, 24)
        elif bb_name in {"hrnet_w32", "hrnet_w18_small_v2", "hrnet_w18"}:
            self.encoder = _HRNetEncoder(
                arch=bb_name,
                pretrained=bool(config.pretrained),
                in_channels=int(config.in_channels),
                fuse_s32=bool(config.fuse_hrnet_s32),
            )
            c0, c1, c2, c3 = self.encoder.out_channels
            fpn_dim = max(fpn_dim, 96 if bb_name == "hrnet_w32" else 64)
            p2_dim = max(p2_dim, 48 if bb_name == "hrnet_w32" else 32)
        elif bb_name == "repres":
            self.encoder = _RepResEncoder(
                in_channels=int(config.in_channels),
                channels=tuple(spec["channels"]),
                depths=tuple(spec["depths"]),
            )
            c0, c1, c2, c3 = self.encoder.out_channels
        elif bb_name == "convnext_dw":
            raise ValueError(
                "Legacy FastPose v1 ('convnext_dw') checkpoints are not supported in "
                "FastPose v2+. Please retrain with a v2 backbone ('repres', 'resnet18', "
                "'shufflenet_v2', 'mobilenet_v3_small', 'hrnet_w18_small_v2', or 'hrnet_w32')."
            )
        else:
            raise ValueError(
                f"Unsupported FastPose backbone {config.backbone!r}; expected 'repres', "
                "'resnet18', 'shufflenet_v2', 'mobilenet_v3_small', 'hrnet_w18_small_v2', or 'hrnet_w32'."
            )

        head_act = str(getattr(config, "head_act", "silu") or "silu").strip().lower()
        use_rep_heads = bool(getattr(config, "use_repvgg_heads", False))
        compact_heads = bool(getattr(config, "compact_heads", False))

        def _fpn_smooth(ch: int) -> nn.Module:
            if use_rep_heads:
                return TrueRepConv3x3(ch, ch, act_type=head_act, use_identity=True)
            return ConvBNAct(ch, ch, kernel_size=3, act=True, act_type=head_act)

        # Global receptive field pyramid pooling at stride-16 (toggleable for ablations).
        self.sppf: nn.Module = (
            SPPFBlock(c3, pool_size=5, act_type=head_act)
            if bool(config.use_sppf)
            else nn.Identity()
        )

        # Shift-equivariant dual-resolution FPN (stride-4 context + stride-2 high-res).
        self.lat3 = ConvBNAct(c3, fpn_dim, kernel_size=1, act=False)
        self.lat2 = ConvBNAct(c2, fpn_dim, kernel_size=1, act=False)
        self.lat1 = ConvBNAct(c1, fpn_dim, kernel_size=1, act=False)
        self.fpn_smooth2 = _fpn_smooth(fpn_dim)
        self.fpn_smooth1 = _fpn_smooth(fpn_dim)

        self.use_p2 = int(config.kp_stride) <= 2
        if self.use_p2:
            self.lat0 = ConvBNAct(c0, p2_dim, kernel_size=1, act=False)
            self.p4_to_p2 = ConvBNAct(fpn_dim, p2_dim, kernel_size=1, act=False)
            self.fpn_smooth0: Optional[nn.Module] = _fpn_smooth(p2_dim)
            kp_head_dim = p2_dim
            eff_kp_stride = 2
        else:
            self.lat0 = None
            self.p4_to_p2 = None
            self.fpn_smooth0 = None
            kp_head_dim = fpn_dim
            eff_kp_stride = 4

        mode = str(config.mode or "single").strip().lower()
        if mode not in {"single", "multi"}:
            raise ValueError(
                f"Unsupported mode {config.mode!r}; expected 'single' or 'multi'."
            )
        self.mode = mode
        if mode == "single":
            self.head: nn.Module = _SingleAnimalHead(
                kp_head_dim,
                fpn_dim,
                config.num_keypoints,
                kp_stride=eff_kp_stride,
                act_type=head_act,
                use_rep=use_rep_heads,
                compact=compact_heads,
            )
        else:
            self.head = _MultiAnimalHead(
                kp_head_dim,
                fpn_dim,
                config.num_keypoints,
                kp_offset_max=float(config.kp_offset_max),
                predict_scale=bool(config.predict_scale),
                act_type=head_act,
                use_rep=use_rep_heads,
                compact=compact_heads,
            )

        self._is_fused = False

    def backbone_parameters(self) -> List[nn.Parameter]:
        return list(self.encoder.parameters())

    def head_parameters(self) -> List[nn.Parameter]:
        bb_ids = {id(p) for p in self.encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids]

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s2, s4, s8, s16 = self.encoder(x)
        s16 = self.sppf(s16)

        p16 = self.lat3(s16)
        p8 = self.fpn_smooth2(
            self.lat2(s8)
            + F.interpolate(p16, scale_factor=2.0, mode="bilinear", align_corners=False)
        )
        p4 = self.fpn_smooth1(
            self.lat1(s4)
            + F.interpolate(p8, scale_factor=2.0, mode="bilinear", align_corners=False)
        )
        if (
            self.use_p2
            and self.lat0 is not None
            and self.p4_to_p2 is not None
            and self.fpn_smooth0 is not None
        ):
            p2 = self.fpn_smooth0(
                self.lat0(s2)
                + F.interpolate(
                    self.p4_to_p2(p4),
                    scale_factor=2.0,
                    mode="bilinear",
                    align_corners=False,
                )
            )
            return p2, p4
        return p4, p4

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat_kp, feat_ctx = self.forward_features(x)
        if self.mode == "single":
            if torch.onnx.is_in_onnx_export():
                input_hw = self.config.input_size
            else:
                input_hw = (int(x.shape[2]), int(x.shape[3]))
            return self.head(feat_kp, feat_ctx, input_hw=input_hw)
        return self.head(feat_kp, feat_ctx)

    @torch.no_grad()
    def fuse_for_inference(self) -> "FastPoseNet":
        """Algebraically fuse all RepConv, Conv2d+BN2d, Conv1d+BN1d, and encoder BN blocks."""
        self.eval()
        if hasattr(self.encoder, "fuse"):
            self.encoder.fuse()
        for mod in self.modules():
            if isinstance(mod, (RepConvBlock, TrueRepConv3x3, ConvBNAct)):
                mod.fuse()
            elif isinstance(mod, nn.Sequential):
                for idx in range(len(mod) - 1):
                    if isinstance(mod[idx], nn.Conv1d) and isinstance(
                        mod[idx + 1], nn.BatchNorm1d
                    ):
                        conv1d = mod[idx]
                        bn1d = mod[idx + 1]
                        w, b = _fuse_conv1d_bn1d_weights(conv1d, bn1d)
                        fused = nn.Conv1d(
                            conv1d.in_channels,
                            conv1d.out_channels,
                            kernel_size=conv1d.kernel_size,
                            stride=conv1d.stride,
                            padding=conv1d.padding,
                            dilation=conv1d.dilation,
                            groups=conv1d.groups,
                            bias=True,
                        ).to(device=w.device, dtype=w.dtype)
                        fused.weight.copy_(w)
                        fused.bias.copy_(b)
                        mod[idx] = fused
                        mod[idx + 1] = nn.Identity()
        self._is_fused = True
        return self

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def decode_single_animal(
    outputs: Dict[str, torch.Tensor],
    *,
    input_hw: Tuple[int, int],
    score_threshold: float = 0.25,
    min_present_keypoints: int = 1,
    subpixel_mode: str = "centroid",
) -> List[List[Tuple[float, float, float]]]:
    """Decode single-animal outputs using Local-Window Soft-Argmax or DARK + peak-constrained SimCC."""
    import numpy as np

    from annolid.pose.predictor import _decode_single_np

    np_outputs = {
        k: np.ascontiguousarray(v.detach().cpu().contiguous().numpy())
        for k, v in outputs.items()
    }
    return _decode_single_np(
        np_outputs,
        input_hw=input_hw,
        score_threshold=score_threshold,
        min_present_keypoints=min_present_keypoints,
        subpixel_mode=subpixel_mode,
    )


def decode_multi_animal(
    outputs: Dict[str, torch.Tensor],
    *,
    input_hw: Tuple[int, int],
    center_threshold: float = 0.35,
    kp_threshold: float = 0.15,
    snap_radius_px: float = 18.0,
    max_instances: int = 16,
    nms_radius_px: float = 4.5,
    claim_penalty: float = 0.25,
    use_kp_snap: bool = True,
    exclusive_assignment: str = "hungarian",
    pose_nms_oks: float = 0.70,
    subpixel_mode: str = "centroid",
    adaptive_snap: bool = False,
    rescore_alpha: Optional[float] = None,
    lever_arm_beta: float = 0.25,
    subpixel_center: bool = True,
) -> List[List[Dict[str, Any]]]:
    """Decode Stride-4 CenterPose + Stride-2/4 Local Keypoint Snap with Hungarian matching & Pose-OKS NMS."""
    import numpy as np

    from annolid.pose.predictor import _decode_multi_np

    np_outputs = {
        k: np.ascontiguousarray(v.detach().cpu().contiguous().numpy())
        for k, v in outputs.items()
    }
    return _decode_multi_np(
        np_outputs,
        input_hw=input_hw,
        center_threshold=center_threshold,
        kp_threshold=kp_threshold,
        snap_radius_px=snap_radius_px,
        max_instances=max_instances,
        nms_radius_px=nms_radius_px,
        claim_penalty=claim_penalty,
        use_kp_snap=use_kp_snap,
        exclusive_assignment=exclusive_assignment,
        pose_nms_oks=pose_nms_oks,
        subpixel_mode=subpixel_mode,
        adaptive_snap=adaptive_snap,
        rescore_alpha=rescore_alpha,
        lever_arm_beta=lever_arm_beta,
        subpixel_center=subpixel_center,
    )
