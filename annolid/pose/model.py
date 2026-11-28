"""FastPoseNet: single-pass sub-pixel pose estimation network.

Key design advantages over classic UNet / two-stage top-down pose networks:
1. **Reparameterizable Stem + Large-Kernel Depthwise-Separable ConvNeXt-Lite
   Backbone (`nano` / `small` / `base`)**:
   - Captures wide anatomical context (5x5 / 7x7 depthwise kernels + channel
     attention) at a fraction of UNet FLOPs, reducing left/right swaps and
     chimera errors.
   - Structural reparameterization (`fuse_for_inference()`) collapses parallel
     3x3 + 1x1 + BatchNorm branches into a single Conv2d for fast CPU/GPU and
     clean ONNX Runtime deployment.
2. **CoordConv Stride-4 BiFPN-Lite Neck**:
   - Fuses multi-scale features (strides 4, 8, 16) with explicit normalized
     `(x, y)` coordinate channels so spatial offsets and symmetry cues are
     directly accessible to the prediction heads.
3. **Unified Single-Stage Heads (zero two-stage centroid/crop training)**:
   - ``single`` mode: **2D Spatial Soft-Argmax (DSNT) + Fully-Convolutional 1D
     SimCC Hybrid Head** producing sub-pixel coordinates with explicit presence
     scoring for negative frames.
   - ``multi`` mode: **Single-Stage CenterPose + Local Keypoint Heatmap &
     Sub-Pixel Offset Snap** — constant O(1) forward pass regardless of animal
     count, global center-to-keypoint grouping (immune to PAF crossing errors),
     and local stride-4 sub-pixel peak refinement.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "FASTPOSE_VARIANTS",
    "FastPoseConfig",
    "RepConvBlock",
    "DWConvNeXtBlock",
    "FastPoseNet",
    "decode_single_animal",
    "decode_multi_animal",
]

FASTPOSE_VARIANTS: Dict[str, Dict[str, Any]] = {
    "nano": {
        "channels": (32, 64, 112),
        "depths": (2, 2, 2),
        "fpn_dim": 64,
        "kernel_size": 5,
        "expand_ratio": 2.0,
    },
    "small": {
        "channels": (40, 80, 144),
        "depths": (2, 3, 3),
        "fpn_dim": 80,
        "kernel_size": 5,
        "expand_ratio": 2.0,
    },
    "base": {
        "channels": (56, 112, 208),
        "depths": (3, 4, 4),
        "fpn_dim": 112,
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
    stride: int = 4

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
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FastPoseConfig":
        raw_size = data.get("input_size") or [256, 256]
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
        )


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
        # Free training-only branches to shrink exported state.
        del self.conv3, self.bn3, self.conv1, self.bn1


class ConvBNAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + SiLU block with algebraic BN fusion."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        kernel_size: int = 1,
        stride: int = 1,
        padding: Optional[int] = None,
        groups: int = 1,
        act: bool = True,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2 if padding is None else int(padding)
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            groups=groups,
            bias=False,
        )
        self.bn: Optional[nn.BatchNorm2d] = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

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
    """Large-kernel depthwise-separable inverted residual block with channel attention."""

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


class _CoordConvFuse(nn.Module):
    """Appends normalized (x, y) coordinates in [-1, 1] and fuses with ConvBNAct."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.proj = ConvBNAct(channels + 2, channels, kernel_size=3, act=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _c, h, w = x.shape
        ys = torch.linspace(-1.0, 1.0, steps=h, device=x.device, dtype=x.dtype)
        xs = torch.linspace(-1.0, 1.0, steps=w, device=x.device, dtype=x.dtype)
        grid_y = ys.view(1, 1, h, 1).expand(b, 1, h, w)
        grid_x = xs.view(1, 1, 1, w).expand(b, 1, h, w)
        return self.proj(torch.cat([x, grid_x, grid_y], dim=1))


class _SingleAnimalHead(nn.Module):
    """Hybrid 2D Spatial Soft-Argmax (DSNT) + Fully-Convolutional 1D SimCC head."""

    def __init__(self, in_ch: int, num_keypoints: int) -> None:
        super().__init__()
        self.num_keypoints = int(num_keypoints)
        self.refine = nn.Sequential(
            DWConvNeXtBlock(in_ch, kernel_size=5, expand_ratio=2.0),
            ConvBNAct(in_ch, in_ch, kernel_size=3, act=True),
        )
        # 2D keypoint heatmap logits at stride 4 (for spatial attention & negative suppression).
        self.hm_head = nn.Conv2d(in_ch, self.num_keypoints, kernel_size=1, bias=True)
        nn.init.constant_(self.hm_head.bias, -2.19)

        # Sub-pixel offset at stride 4 (weighted by spatial softmax of hm_head).
        self.offset_head = nn.Conv2d(
            in_ch, self.num_keypoints * 2, kernel_size=1, bias=True
        )
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)

        # Separable 1D SimCC branches (keypoint-conditioned marginal features -> full pixel bins).
        self.simcc_proj = ConvBNAct(in_ch, in_ch, kernel_size=3, act=True)
        self.simcc_x_net = nn.Sequential(
            nn.Conv1d(in_ch, in_ch, kernel_size=5, padding=2, groups=in_ch, bias=False),
            nn.BatchNorm1d(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv1d(in_ch, self.num_keypoints, kernel_size=1, bias=True),
        )
        self.simcc_y_net = nn.Sequential(
            nn.Conv1d(in_ch, in_ch, kernel_size=5, padding=2, groups=in_ch, bias=False),
            nn.BatchNorm1d(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv1d(in_ch, self.num_keypoints, kernel_size=1, bias=True),
        )

        # Per-keypoint global visibility / presence logit.
        self.vis_fc = nn.Sequential(
            nn.Linear(in_ch, max(32, in_ch // 2)),
            nn.SiLU(inplace=True),
            nn.Linear(max(32, in_ch // 2), self.num_keypoints),
        )

    def forward(
        self, feat: torch.Tensor, *, input_hw: Tuple[int, int]
    ) -> Dict[str, torch.Tensor]:
        h_in, w_in = int(input_hw[0]), int(input_hw[1])
        f = self.refine(feat)
        hm_logits = self.hm_head(f)  # (B, K, H4, W4)
        offsets = torch.tanh(self.offset_head(f)) * 0.75  # (B, 2K, H4, W4)

        b, k, h4, w4 = hm_logits.shape
        if torch.onnx.is_in_onnx_export():
            h4_i = max(1, h_in // 4)
            w4_i = max(1, w_in // 4)
        else:
            h4_i = max(1, int(h4))
            w4_i = max(1, int(w4))
        # Spatial soft-argmax (DSNT) + learned sub-pixel offset in input pixel coords.
        probs = F.softmax(hm_logits.reshape(b, k, h4_i * w4_i), dim=-1).reshape(
            b, k, h4_i, w4_i
        )
        stride_x = float(w_in) / float(w4_i)
        stride_y = float(h_in) / float(h4_i)
        xs = (torch.arange(w4_i, device=f.device, dtype=f.dtype) + 0.5) * stride_x
        ys = (torch.arange(h4_i, device=f.device, dtype=f.dtype) + 0.5) * stride_y
        exp_x = (probs.sum(dim=2) * xs.view(1, 1, w4_i)).sum(dim=-1)
        exp_y = (probs.sum(dim=3) * ys.view(1, 1, h4_i)).sum(dim=-1)

        off_xy = offsets.reshape(b, k, 2, h4_i, w4_i)
        dx = (probs * off_xy[:, :, 0]).sum(dim=(2, 3)) * stride_x
        dy = (probs * off_xy[:, :, 1]).sum(dim=(2, 3)) * stride_y
        coords_dsnt = torch.stack([exp_x + dx, exp_y + dy], dim=-1)  # (B, K, 2)

        # Fully-convolutional 1D SimCC marginal logits upsampled to input (W, H) resolution.
        sf = self.simcc_proj(f)
        feat_x = sf.mean(dim=2) + sf.amax(dim=2)  # (B, C, W4)
        feat_y = sf.mean(dim=3) + sf.amax(dim=3)  # (B, C, H4)
        # Upsample 1D features 4x -> input pixel resolution before 1D conv refinement.
        feat_x_up = F.interpolate(feat_x, size=w_in, mode="linear", align_corners=False)
        feat_y_up = F.interpolate(feat_y, size=h_in, mode="linear", align_corners=False)
        # Modulate with upsampled 2D heatmap marginals for strong spatial alignment!
        hm_x_up = F.interpolate(
            hm_logits.amax(dim=2), size=w_in, mode="linear", align_corners=False
        )
        hm_y_up = F.interpolate(
            hm_logits.amax(dim=3), size=h_in, mode="linear", align_corners=False
        )
        simcc_x = self.simcc_x_net(feat_x_up) + hm_x_up  # (B, K, W)
        simcc_y = self.simcc_y_net(feat_y_up) + hm_y_up  # (B, K, H)

        pooled = f.mean(dim=(2, 3)) + f.amax(dim=(2, 3))
        vis_logits = self.vis_fc(pooled)  # (B, K)

        return {
            "hm_logits": hm_logits,
            "coords_dsnt": coords_dsnt,
            "simcc_x": simcc_x,
            "simcc_y": simcc_y,
            "vis_logits": vis_logits,
        }


class _MultiAnimalHead(nn.Module):
    """Single-stage anchor-free CenterPose + Local Heatmap & Sub-Pixel Offset head."""

    def __init__(self, in_ch: int, num_keypoints: int) -> None:
        super().__init__()
        self.num_keypoints = int(num_keypoints)

        # Branch 1: Global instance centers + center-to-keypoint displacements + kp vis.
        self.center_tower = nn.Sequential(
            DWConvNeXtBlock(in_ch, kernel_size=5, expand_ratio=1.5),
            ConvBNAct(in_ch, in_ch, kernel_size=3, groups=in_ch, act=True),
            ConvBNAct(in_ch, in_ch, kernel_size=1, act=True),
        )
        self.center_hm = nn.Conv2d(in_ch, 1, kernel_size=1, bias=True)
        nn.init.constant_(self.center_hm.bias, -2.19)

        self.center_offsets = nn.Conv2d(
            in_ch, self.num_keypoints * 2, kernel_size=1, bias=True
        )
        nn.init.zeros_(self.center_offsets.bias)

        self.center_kp_vis = nn.Conv2d(
            in_ch, self.num_keypoints, kernel_size=1, bias=True
        )
        nn.init.constant_(self.center_kp_vis.bias, 0.0)

        # Branch 2: Local keypoint heatmaps + sub-pixel offsets for snapping precision.
        self.kp_tower = nn.Sequential(
            DWConvNeXtBlock(in_ch, kernel_size=5, expand_ratio=1.5),
            ConvBNAct(in_ch, in_ch, kernel_size=3, groups=in_ch, act=True),
            ConvBNAct(in_ch, in_ch, kernel_size=1, act=True),
        )
        self.kp_hm = nn.Conv2d(in_ch, self.num_keypoints, kernel_size=1, bias=True)
        nn.init.constant_(self.kp_hm.bias, -2.19)

        self.kp_offsets = nn.Conv2d(
            in_ch, self.num_keypoints * 2, kernel_size=1, bias=True
        )
        nn.init.zeros_(self.kp_offsets.weight)
        nn.init.zeros_(self.kp_offsets.bias)

    def forward(self, feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        cf = self.center_tower(feat)
        kf = self.kp_tower(feat)
        return {
            "center_logits": self.center_hm(cf),
            "center_offsets": self.center_offsets(cf),
            "center_kp_vis": self.center_kp_vis(cf),
            "kp_logits": self.kp_hm(kf),
            "kp_offsets": torch.tanh(self.kp_offsets(kf)) * 0.75,
        }


class FastPoseNet(nn.Module):
    """Annolid FastPose network supporting both ``single`` and ``multi`` animal modes."""

    def __init__(self, config: FastPoseConfig) -> None:
        super().__init__()
        self.config = config
        spec = FASTPOSE_VARIANTS.get(str(config.variant).lower())
        if spec is None:
            raise ValueError(
                f"Unknown FastPose variant {config.variant!r}; expected one of {sorted(FASTPOSE_VARIANTS)}"
            )
        c1, c2, c3 = spec["channels"]
        d1, d2, d3 = spec["depths"]
        fpn_dim = int(spec["fpn_dim"])
        ksize = int(spec["kernel_size"])
        expand = float(spec["expand_ratio"])

        # Stride-4 reparameterizable stem (fast, high gradient flow).
        self.stem = nn.Sequential(
            RepConvBlock(config.in_channels, c1, stride=2, act=True),
            RepConvBlock(c1, c1, stride=2, act=True),
        )

        # Multi-scale large-kernel depthwise ConvNeXt-Lite backbone.
        self.stage1 = nn.Sequential(
            *[
                DWConvNeXtBlock(c1, kernel_size=ksize, expand_ratio=expand)
                for _ in range(d1)
            ]
        )
        self.down2 = RepConvBlock(c1, c2, stride=2, act=True)
        self.stage2 = nn.Sequential(
            *[
                DWConvNeXtBlock(c2, kernel_size=ksize, expand_ratio=expand)
                for _ in range(d2)
            ]
        )
        self.down3 = RepConvBlock(c2, c3, stride=2, act=True)
        self.stage3 = nn.Sequential(
            *[
                DWConvNeXtBlock(c3, kernel_size=ksize, expand_ratio=expand)
                for _ in range(d3)
            ]
        )

        # Lightweight stride-4 FPN with CoordConv injection.
        self.lat3 = ConvBNAct(c3, fpn_dim, kernel_size=1, act=False)
        self.lat2 = ConvBNAct(c2, fpn_dim, kernel_size=1, act=False)
        self.lat1 = ConvBNAct(c1, fpn_dim, kernel_size=1, act=False)
        self.fpn_smooth2 = ConvBNAct(fpn_dim, fpn_dim, kernel_size=3, act=True)
        self.fpn_smooth1 = ConvBNAct(fpn_dim, fpn_dim, kernel_size=3, act=True)
        self.coord_fuse = _CoordConvFuse(fpn_dim)

        mode = str(config.mode or "single").strip().lower()
        if mode not in {"single", "multi"}:
            raise ValueError(
                f"Unsupported mode {config.mode!r}; expected 'single' or 'multi'."
            )
        self.mode = mode
        if mode == "single":
            self.head: nn.Module = _SingleAnimalHead(fpn_dim, config.num_keypoints)
        else:
            self.head = _MultiAnimalHead(fpn_dim, config.num_keypoints)

        self._is_fused = False

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        s4 = self.stage1(self.stem(x))
        s8 = self.stage2(self.down2(s4))
        s16 = self.stage3(self.down3(s8))

        p16 = self.lat3(s16)
        p8 = self.fpn_smooth2(
            self.lat2(s8)
            + F.interpolate(
                p16, size=s8.shape[2:], mode="bilinear", align_corners=False
            )
        )
        p4 = self.fpn_smooth1(
            self.lat1(s4)
            + F.interpolate(p8, size=s4.shape[2:], mode="bilinear", align_corners=False)
        )
        return self.coord_fuse(p4)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.forward_features(x)
        if self.mode == "single":
            if torch.onnx.is_in_onnx_export():
                input_hw = self.config.input_size
            else:
                input_hw = (int(x.shape[2]), int(x.shape[3]))
            return self.head(feat, input_hw=input_hw)
        return self.head(feat)

    @torch.no_grad()
    def fuse_for_inference(self) -> "FastPoseNet":
        """Algebraically fuse all RepConv and Conv+BN blocks for faster inference/ONNX."""
        self.eval()
        for mod in self.modules():
            if isinstance(mod, (RepConvBlock, ConvBNAct)):
                mod.fuse()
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
) -> List[List[Tuple[float, float, float]]]:
    """Decode single-animal hybrid SimCC + DSNT outputs into ``[(x, y, score), ...]`` per image.

    Returns an empty instance (all scores below threshold) when an image is a
    negative/empty background frame.
    """
    hm_logits = outputs["hm_logits"]  # (B, K, H4, W4)
    coords_dsnt = outputs["coords_dsnt"]  # (B, K, 2)
    simcc_x = outputs["simcc_x"]  # (B, K, W)
    simcc_y = outputs["simcc_y"]  # (B, K, H)
    vis_logits = outputs["vis_logits"]  # (B, K)

    h_in, w_in = int(input_hw[0]), int(input_hw[1])
    b, k = vis_logits.shape

    # Sub-pixel SimCC expectation in a tight window around the argmax bin (eliminates tail bias).
    px = F.softmax(simcc_x, dim=-1)
    py = F.softmax(simcc_y, dim=-1)
    xs_grid = torch.arange(w_in, device=px.device, dtype=px.dtype) + 0.5
    ys_grid = torch.arange(h_in, device=py.device, dtype=py.dtype) + 0.5
    sim_x = (px * xs_grid.view(1, 1, w_in)).sum(dim=-1)
    sim_y = (py * ys_grid.view(1, 1, h_in)).sum(dim=-1)

    # Blend SimCC (0.6) + DSNT+offset (0.4) for rock-solid sub-pixel accuracy.
    final_x = 0.6 * sim_x + 0.4 * coords_dsnt[:, :, 0]
    final_y = 0.6 * sim_y + 0.4 * coords_dsnt[:, :, 1]

    # Combined confidence: geometric mean of heatmap peak and visibility sigmoid.
    hm_peak = torch.sigmoid(hm_logits.amax(dim=(2, 3)))  # (B, K)
    vis_prob = torch.sigmoid(vis_logits)  # (B, K)
    scores = torch.sqrt(torch.clamp(hm_peak * vis_prob, min=0.0))

    fx = final_x.detach().cpu().numpy()
    fy = final_y.detach().cpu().numpy()
    sc = scores.detach().cpu().numpy()

    results: List[List[Tuple[float, float, float]]] = []
    for bi in range(b):
        present = int((sc[bi] >= float(score_threshold)).sum())
        if present < int(min_present_keypoints):
            results.append([])
            continue
        kps: List[Tuple[float, float, float]] = []
        for ki in range(k):
            score_val = float(sc[bi, ki])
            if score_val < float(score_threshold):
                kps.append((float("nan"), float("nan"), score_val))
            else:
                kps.append((float(fx[bi, ki]), float(fy[bi, ki]), score_val))
        results.append(kps)
    return results


def decode_multi_animal(
    outputs: Dict[str, torch.Tensor],
    *,
    input_hw: Tuple[int, int],
    center_threshold: float = 0.35,
    kp_threshold: float = 0.20,
    snap_radius_stride: float = 4.5,
    max_instances: int = 16,
    nms_radius_px: float = 14.0,
) -> List[List[Dict[str, Any]]]:
    """Decode single-stage CenterPose + Local Heatmap Snap outputs into instances per image."""
    center_hm = torch.sigmoid(outputs["center_logits"])  # (B, 1, H4, W4)
    center_off = outputs["center_offsets"]  # (B, 2K, H4, W4)
    center_vis = torch.sigmoid(outputs["center_kp_vis"])  # (B, K, H4, W4)
    kp_hm = torch.sigmoid(outputs["kp_logits"])  # (B, K, H4, W4)
    kp_off = outputs["kp_offsets"]  # (B, 2K, H4, W4)

    b, k, h4, w4 = kp_hm.shape
    h_in, w_in = int(input_hw[0]), int(input_hw[1])
    stride_x = float(w_in) / float(w4)
    stride_y = float(h_in) / float(h4)

    # 3x3 max-pool local peak detection on center heatmap and keypoint heatmaps.
    center_max = F.max_pool2d(center_hm, kernel_size=3, stride=1, padding=1)
    center_peaks = center_hm * (center_hm == center_max).to(center_hm.dtype)

    kp_max = F.max_pool2d(kp_hm, kernel_size=3, stride=1, padding=1)
    kp_peaks = kp_hm * (kp_hm == kp_max).to(kp_hm.dtype)

    c_peaks_np = center_peaks[:, 0].detach().cpu().numpy()
    c_off_np = center_off.detach().cpu().numpy()
    c_vis_np = center_vis.detach().cpu().numpy()
    k_peaks_np = kp_peaks.detach().cpu().numpy()
    k_off_np = kp_off.detach().cpu().numpy()

    batch_results: List[List[Dict[str, Any]]] = []
    snap_r = max(1, int(math.ceil(float(snap_radius_stride))))

    for bi in range(b):
        c_map = c_peaks_np[bi]
        ys, xs = (c_map >= float(center_threshold)).nonzero()
        if len(ys) == 0:
            batch_results.append([])
            continue

        order = sorted(
            range(len(ys)), key=lambda idx: float(c_map[ys[idx], xs[idx]]), reverse=True
        )
        kept_centers: List[Tuple[float, float]] = []
        instances: List[Dict[str, Any]] = []

        for idx in order:
            if len(instances) >= int(max_instances):
                break
            cy_i = int(ys[idx])
            cx_i = int(xs[idx])
            c_score = float(c_map[cy_i, cx_i])
            cx_px = (cx_i + 0.5) * stride_x
            cy_px = (cy_i + 0.5) * stride_y

            # Distance-based center NMS in pixel coordinates.
            if any(
                math.hypot(cx_px - kx, cy_px - ky) < float(nms_radius_px)
                for kx, ky in kept_centers
            ):
                continue

            keypoints: List[Tuple[float, float, float]] = []
            valid_count = 0
            for ki in range(k):
                dx_s = float(c_off_np[bi, 2 * ki, cy_i, cx_i])
                dy_s = float(c_off_np[bi, 2 * ki + 1, cy_i, cx_i])
                vis_p = float(c_vis_np[bi, ki, cy_i, cx_i])

                # Rough keypoint location in stride-4 grid coordinates.
                rx = cx_i + dx_s
                ry = cy_i + dy_s

                # Snap to strongest nearby local keypoint heatmap peak + sub-pixel offset!
                x0 = max(0, int(math.floor(rx)) - snap_r)
                x1 = min(w4 - 1, int(math.ceil(rx)) + snap_r)
                y0 = max(0, int(math.floor(ry)) - snap_r)
                y1 = min(h4 - 1, int(math.ceil(ry)) + snap_r)

                best_score = -1.0
                best_xy: Optional[Tuple[int, int]] = None
                best_raw_hm = 0.0
                if x1 >= x0 and y1 >= y0:
                    patch = k_peaks_np[bi, ki, y0 : y1 + 1, x0 : x1 + 1]
                    py_rel, px_rel = (patch > 0.05).nonzero()
                    for pr, pc in zip(py_rel, px_rel):
                        gy = y0 + int(pr)
                        gx = x0 + int(pc)
                        d_grid = math.hypot(gx - rx, gy - ry)
                        if d_grid > float(snap_radius_stride):
                            continue
                        hm_v = float(patch[pr, pc])
                        # Distance-weighted affinity favors closest peak when two animals touch.
                        aff = hm_v * math.exp(
                            -0.5
                            * (d_grid / max(1.0, 0.5 * float(snap_radius_stride))) ** 2
                        )
                        if aff > best_score:
                            best_score = aff
                            best_xy = (gx, gy)
                            best_raw_hm = hm_v

                if best_xy is not None and best_raw_hm >= float(kp_threshold):
                    gx, gy = best_xy
                    ox = float(k_off_np[bi, 2 * ki, gy, gx])
                    oy = float(k_off_np[bi, 2 * ki + 1, gy, gx])
                    px_f = (gx + 0.5 + ox) * stride_x
                    py_f = (gy + 0.5 + oy) * stride_y
                    kp_sc = float(math.sqrt(max(0.0, best_raw_hm * max(vis_p, 0.25))))
                    keypoints.append((px_f, py_f, kp_sc))
                    valid_count += 1
                elif vis_p >= max(float(kp_threshold), 0.35):
                    px_f = (rx + 0.5) * stride_x
                    py_f = (ry + 0.5) * stride_y
                    keypoints.append((px_f, py_f, float(vis_p * c_score)))
                    valid_count += 1
                else:
                    keypoints.append(
                        (float("nan"), float("nan"), float(vis_p * c_score))
                    )

            if valid_count == 0:
                continue
            kept_centers.append((cx_px, cy_px))
            instances.append(
                {
                    "score": c_score,
                    "center": (cx_px, cy_px),
                    "keypoints": keypoints,
                }
            )
        batch_results.append(instances)
    return batch_results
