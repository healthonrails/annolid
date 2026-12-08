from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import nn
import torch.nn.functional as F


def _groupnorm_groups(num_channels: int, *, max_groups: int = 8) -> int:
    num_channels = int(num_channels)
    max_groups = max(1, int(max_groups))
    for g in range(min(max_groups, num_channels), 0, -1):
        if num_channels % g == 0:
            return g
    return 1


@dataclass(frozen=True)
class DinoKPSEGCheckpointMeta:
    model_name: str
    short_side: int
    layers: tuple[int, ...]
    num_parts: int
    radius_px: float
    threshold: float
    in_dim: int
    hidden_dim: int
    keypoint_names: Optional[list[str]] = None
    flip_idx: Optional[list[int]] = None
    head_type: str = "conv"
    attn_heads: int = 4
    attn_layers: int = 1
    attn_dropout: float = 0.0
    attn_pos_scale: float = 0.2
    attn_token_norm: bool = True
    attn_proj_norm: bool = True
    attn_anchor_kv_norm: bool = True
    orientation_anchor_idx: Optional[list[int]] = None
    feature_merge: str = "concat"
    feature_align_dim: int = 0
    multitask: bool = False


class DinoKPSEGHead(nn.Module):
    """Small conv head mapping frozen DINO patch features -> per-keypoint logits."""

    def __init__(self, *, in_dim: int, hidden_dim: int, num_parts: int) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_parts = int(num_parts)

        self.net = nn.Sequential(
            nn.Conv2d(self.in_dim, self.hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.GroupNorm(
                num_groups=_groupnorm_groups(self.hidden_dim, max_groups=8),
                num_channels=self.hidden_dim,
            ),
            nn.Conv2d(
                self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1, groups=1
            ),
            nn.GELU(),
            nn.Conv2d(self.hidden_dim, self.num_parts, kernel_size=1),
        )

    def forward(self, feats_bchw: torch.Tensor) -> torch.Tensor:
        if feats_bchw.ndim != 4:
            raise ValueError("Expected feats in BCHW format")
        return self.net(feats_bchw)


def freeze_batchnorm_running_stats(module: nn.Module) -> int:
    """Set all BatchNorm layers to eval() so running stats stay fixed.

    Returns:
        Number of BatchNorm modules affected.
    """
    count = 0
    for child in module.modules():
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            child.eval()
            count += 1
    return int(count)


class _HRNetConvBlock(nn.Module):
    """Depthwise-separable conv block with residual for HRNet branches.

    Supports dilated convolutions (inspired by DEKR) to increase receptive
    field in lower-resolution branches without extra parameters.
    """

    def __init__(self, dim: int, dilation: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            int(dim),
            int(dim),
            kernel_size=3,
            padding=int(dilation),
            dilation=int(dilation),
            groups=int(dim),
            bias=False,
        )
        self.pw = nn.Conv2d(int(dim), int(dim), kernel_size=1)
        self.norm = nn.GroupNorm(
            num_groups=_groupnorm_groups(int(dim), max_groups=8),
            num_channels=int(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dw(x)
        x = self.act(x)
        x = self.pw(x)
        x = self.norm(x)
        return x + residual


class _HRNetFusionModule(nn.Module):
    """Cross-scale fusion: exchange information between resolution branches.

    Uses ConvTranspose2d (learned upsampling, inspired by DeepLabCut's
    DeconvModule) instead of bilinear interpolation for sharper feature fusion.
    """

    def __init__(self, dims: list[int], scale_factors: list[int]) -> None:
        super().__init__()
        n = len(dims)
        self.projs = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(n):
            row = nn.ModuleList()
            up_row = nn.ModuleList()
            for j in range(n):
                # Projection: 1×1 conv to match channel dims
                if dims[j] != dims[i]:
                    row.append(nn.Conv2d(dims[j], dims[i], kernel_size=1, bias=False))
                else:
                    row.append(nn.Identity())
                # Upsampler: ConvTranspose2d when source is lower-res than target
                src_scale = scale_factors[j]
                tgt_scale = scale_factors[i]
                if src_scale > tgt_scale:
                    # Need to upsample: ratio = src_scale / tgt_scale
                    ratio = src_scale // tgt_scale
                    layers: list[nn.Module] = []
                    current_dim = dims[i]
                    while ratio > 1:
                        layers.append(
                            nn.ConvTranspose2d(
                                current_dim,
                                current_dim,
                                kernel_size=4,
                                stride=2,
                                padding=1,
                                bias=False,
                            )
                        )
                        layers.append(nn.GELU())
                        ratio //= 2
                    up_row.append(nn.Sequential(*layers) if layers else nn.Identity())
                else:
                    up_row.append(nn.Identity())
            self.projs.append(row)
            self.upsamplers.append(up_row)
            self.norms.append(
                nn.GroupNorm(
                    num_groups=_groupnorm_groups(dims[i], max_groups=8),
                    num_channels=dims[i],
                )
            )
        self.act = nn.GELU()
        self.n = n
        self.scale_factors = scale_factors

    def forward(self, branches: list[torch.Tensor]) -> list[torch.Tensor]:
        target_sizes = [(int(b.shape[2]), int(b.shape[3])) for b in branches]
        out = []
        for i in range(self.n):
            fused = torch.zeros_like(branches[i])
            for j in range(self.n):
                src = self.projs[i][j](branches[j])
                src_scale = self.scale_factors[j]
                tgt_scale = self.scale_factors[i]
                if src_scale > tgt_scale:
                    # Upsample with learned ConvTranspose2d
                    src = self.upsamplers[i][j](src)
                    # Center-preserving resize when odd spatial dimensions differ
                    # (avoids asymmetric bottom-right coordinate drift from slicing).
                    if src.shape[2:] != branches[i].shape[2:]:
                        src = F.interpolate(
                            src,
                            size=target_sizes[i],
                            mode="bilinear",
                            align_corners=False,
                        )
                elif src_scale < tgt_scale:
                    # Downsample with adaptive avg pool
                    src = F.adaptive_avg_pool2d(src, target_sizes[i])
                fused = fused + src
            out.append(self.act(self.norms[i](fused)))
        return out


class DinoKPSEGHRNetHead(nn.Module):
    """HRNet-style multi-resolution head for pose estimation.

    Inspired by DeepLabCut's SOTA animal pose estimation architecture:
    - Multi-resolution branches (1×, ½×, ¼×) with cross-scale fusion
    - Dilated convolutions in lower-res branches (from DEKR)
    - Learned upsampling via ConvTranspose2d (from DeconvModule)
    - Iterative heatmap refinement (from DLCRNet)

    Constructor signature matches DinoKPSEGHead for drop-in replacement.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        num_parts: int,
        num_stages: int = 2,
        blocks_per_branch: int = 2,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_parts = int(num_parts)
        self.num_stages = int(num_stages)

        dim = self.hidden_dim
        # Input projection: in_dim → hidden_dim at 1× resolution
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_dim, dim, kernel_size=1),
            nn.GELU(),
            nn.GroupNorm(
                num_groups=_groupnorm_groups(dim, max_groups=8),
                num_channels=dim,
            ),
        )

        # Create branch heads for ½× and ¼× via strided convolutions
        self.down_half = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
            nn.GroupNorm(
                num_groups=_groupnorm_groups(dim, max_groups=8),
                num_channels=dim,
            ),
        )
        self.down_quarter = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
            nn.GroupNorm(
                num_groups=_groupnorm_groups(dim, max_groups=8),
                num_channels=dim,
            ),
        )

        # Per-stage processing: conv blocks + fusion
        # Branch 1 (1×): dilation=1, Branch 2 (½×): dilation=2, Branch 3 (¼×): dilation=2
        branch_dilations = [1, 2, 2]
        self.stage_blocks = nn.ModuleList()
        self.stage_fusions = nn.ModuleList()
        for _ in range(self.num_stages):
            stage = nn.ModuleList()
            for br_idx in range(3):
                branch = nn.Sequential(
                    *[
                        _HRNetConvBlock(dim, dilation=branch_dilations[br_idx])
                        for _ in range(blocks_per_branch)
                    ]
                )
                stage.append(branch)
            self.stage_blocks.append(stage)
            # scale_factors: 1× = 1, ½× = 2, ¼× = 4
            self.stage_fusions.append(
                _HRNetFusionModule([dim, dim, dim], scale_factors=[1, 2, 4])
            )

        # Learned upsampling for final concat (½→1×, ¼→1×)
        self.up_half_to_full = nn.Sequential(
            nn.ConvTranspose2d(
                dim, dim, kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.GELU(),
        )
        self.up_quarter_to_full = nn.Sequential(
            nn.ConvTranspose2d(
                dim, dim, kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.GELU(),
            nn.ConvTranspose2d(
                dim, dim, kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.GELU(),
        )

        # Initial heatmap projection
        self.initial_proj = nn.Sequential(
            nn.Conv2d(dim * 3, dim, kernel_size=1),
            nn.GELU(),
            nn.GroupNorm(
                num_groups=_groupnorm_groups(dim, max_groups=8),
                num_channels=dim,
            ),
            nn.Conv2d(dim, self.num_parts, kernel_size=1),
        )

        # Iterative refinement (inspired by DLCRNet): concat initial logits
        # with fused features, refine with residual connection
        self.refine_conv = nn.Sequential(
            nn.Conv2d(dim * 3 + self.num_parts, dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.GroupNorm(
                num_groups=_groupnorm_groups(dim, max_groups=8),
                num_channels=dim,
            ),
            nn.Conv2d(dim, self.num_parts, kernel_size=1),
        )

    def forward(self, feats_bchw: torch.Tensor) -> torch.Tensor:
        if feats_bchw.ndim != 4:
            raise ValueError("Expected feats in BCHW format")

        # Stem → 1× features
        x1 = self.stem(feats_bchw)
        # Create ½× and ¼× branches
        x2 = self.down_half(x1)
        x4 = self.down_quarter(x2)

        branches = [x1, x2, x4]

        # Multi-stage processing with cross-scale fusion
        for stage_idx in range(self.num_stages):
            blocks = self.stage_blocks[stage_idx]
            branches = [blocks[i](branches[i]) for i in range(3)]
            branches = self.stage_fusions[stage_idx](branches)

        # Upsample all branches to 1× using learned ConvTranspose2d
        target_h, target_w = int(branches[0].shape[2]), int(branches[0].shape[3])
        br_half = self.up_half_to_full(branches[1])
        br_quarter = self.up_quarter_to_full(branches[2])
        # Center-preserving resize on odd spatial grids (zero coordinate shift).
        if br_half.shape[2:] != (target_h, target_w):
            br_half = F.interpolate(
                br_half, size=(target_h, target_w), mode="bilinear", align_corners=False
            )
        if br_quarter.shape[2:] != (target_h, target_w):
            br_quarter = F.interpolate(
                br_quarter,
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
            )

        fused = torch.cat([branches[0], br_half, br_quarter], dim=1)

        # Initial heatmap prediction
        initial_logits = self.initial_proj(fused)

        # DLCRNet-style iterative refinement: concat initial logits with
        # fused features and refine with residual connection
        refine_input = torch.cat([fused, initial_logits], dim=1)
        refined_logits = self.refine_conv(refine_input) + initial_logits

        return refined_logits


def _positional_encoding_2d_sincos(
    *,
    h: int,
    w: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return [1, HW, dim] 2D sine/cosine positional embedding."""
    if int(dim) % 4 != 0:
        raise ValueError("positional embedding dim must be divisible by 4")
    h = int(h)
    w = int(w)
    dim = int(dim)

    y = torch.arange(h, device=device, dtype=dtype)
    x = torch.arange(w, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    yy = yy.reshape(-1)  # [HW]
    xx = xx.reshape(-1)  # [HW]

    half = dim // 2
    quarter = half // 2
    omega = torch.arange(quarter, device=device, dtype=dtype)
    omega = 1.0 / (10000 ** (omega / max(1.0, float(quarter))))

    y_out = yy[:, None] * omega[None, :]  # [HW, quarter]
    x_out = xx[:, None] * omega[None, :]  # [HW, quarter]

    pos = torch.cat(
        [torch.sin(y_out), torch.cos(y_out), torch.sin(x_out), torch.cos(x_out)],
        dim=1,
    )
    return pos[None, :, :].to(dtype=dtype)


class _FFN(nn.Module):
    def __init__(
        self, dim: int, *, mlp_ratio: float = 4.0, dropout: float = 0.0
    ) -> None:
        super().__init__()
        hidden = max(1, int(float(dim) * float(mlp_ratio)))
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, dim),
            nn.Dropout(float(dropout)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _VideoMTScaleRefineBlock(nn.Module):
    """Lightweight depthwise refinement block inspired by VideoMT scale blocks."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            int(dim),
            int(dim),
            kernel_size=3,
            padding=1,
            groups=int(dim),
            bias=False,
        )
        self.act = nn.GELU()
        self.pw = nn.Conv2d(int(dim), int(dim), kernel_size=1)
        self.norm = nn.GroupNorm(
            num_groups=_groupnorm_groups(int(dim), max_groups=8),
            num_channels=int(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dw(x)
        x = self.act(x)
        x = self.pw(x)
        x = self.norm(x)
        return x + residual


class DinoKPSEGVideoMTHead(nn.Module):
    """VideoMT-inspired query-to-mask head for keypoint segmentation.

    Design goals:
      - Query tokens model keypoint relations via cross/self-attention.
      - Mask logits are decoded via einsum(mask_embed, spatial_features).
      - Spatial features are refined with lightweight depthwise blocks.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        num_parts: int,
        num_heads: int = 4,
        num_layers: int = 1,
        orientation_anchor_idx: Optional[list[int]] = None,
        dropout: float = 0.0,
        pos_scale: float = 0.2,
        token_norm: bool = True,
        proj_norm: bool = True,
        anchor_kv_norm: bool = True,
        anchor_gate_init: float = -4.0,
        refine_blocks: int = 1,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_parts = int(num_parts)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.pos_scale = float(pos_scale)
        self.token_norm = bool(token_norm)
        self.proj_norm = bool(proj_norm)
        self.anchor_kv_norm = bool(anchor_kv_norm)

        if self.hidden_dim % max(1, self.num_heads) != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if self.hidden_dim % 4 != 0:
            raise ValueError(
                "hidden_dim must be divisible by 4 for sin/cos positional encoding"
            )

        self.spatial_proj = nn.Conv2d(self.in_dim, self.hidden_dim, kernel_size=1)
        self.spatial_act = nn.GELU()
        self.spatial_norm = nn.GroupNorm(
            num_groups=_groupnorm_groups(self.hidden_dim, max_groups=8),
            num_channels=self.hidden_dim,
            affine=False,
        )
        self.refine = nn.Sequential(
            *[
                _VideoMTScaleRefineBlock(self.hidden_dim)
                for _ in range(max(1, int(refine_blocks)))
            ]
        )

        self.query_embed = nn.Parameter(
            torch.randn(self.num_parts, self.hidden_dim) * 0.02
        )
        self.query_updater = nn.Linear(self.hidden_dim, self.hidden_dim)

        self.cross_attn = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    self.hidden_dim,
                    self.num_heads,
                    dropout=float(dropout),
                    batch_first=True,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.self_attn = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    self.hidden_dim,
                    self.num_heads,
                    dropout=float(dropout),
                    batch_first=True,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.norm_q1 = nn.ModuleList(
            [nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers)]
        )
        self.norm_q2 = nn.ModuleList(
            [nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers)]
        )
        self.norm_q3 = nn.ModuleList(
            [nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers)]
        )
        self.ffn = nn.ModuleList(
            [
                _FFN(self.hidden_dim, dropout=float(dropout))
                for _ in range(self.num_layers)
            ]
        )

        anchors: list[int] = []
        if orientation_anchor_idx:
            for idx in orientation_anchor_idx:
                try:
                    idx_i = int(idx)
                except Exception:
                    continue
                if 0 <= idx_i < self.num_parts and idx_i not in anchors:
                    anchors.append(idx_i)
        self.orientation_anchor_idx = anchors

        self.anchor_attn = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    self.hidden_dim,
                    self.num_heads,
                    dropout=float(dropout),
                    batch_first=True,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.norm_q_anchor = nn.ModuleList(
            [nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers)]
        )
        self.anchor_gate = nn.Parameter(
            torch.full((self.num_layers,), float(anchor_gate_init), dtype=torch.float32)
        )

        self.mask_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        feats_bchw: torch.Tensor,
        *,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if feats_bchw.ndim != 4:
            raise ValueError("Expected feats in BCHW format")
        b, _, h, w = feats_bchw.shape
        if key_padding_mask is not None:
            if not isinstance(key_padding_mask, torch.Tensor):
                raise ValueError("key_padding_mask must be a torch.Tensor")
            key_padding_mask = key_padding_mask.to(dtype=torch.bool)
            if (
                key_padding_mask.ndim != 2
                or key_padding_mask.shape[0] != b
                or key_padding_mask.shape[1] != (h * w)
            ):
                raise ValueError("key_padding_mask must be shaped [B, H*W]")

        spatial = self.spatial_proj(feats_bchw)
        if self.proj_norm:
            spatial = self.spatial_act(spatial)
            spatial = self.spatial_norm(spatial)
        spatial = self.refine(spatial)

        tokens = spatial.flatten(2).transpose(1, 2)  # [B, HW, D]
        if self.pos_scale != 0.0:
            tokens = tokens + _positional_encoding_2d_sincos(
                h=h, w=w, dim=self.hidden_dim, device=tokens.device, dtype=tokens.dtype
            ) * float(self.pos_scale)
        if self.token_norm:
            tokens = F.layer_norm(tokens, (self.hidden_dim,))

        q = self.query_embed[None, :, :].expand(b, -1, -1)  # [B, K, D]
        context = tokens.mean(dim=1, keepdim=True)  # [B, 1, D]
        q = q + self.query_updater(context).expand(-1, self.num_parts, -1)

        for layer in range(self.num_layers):
            q_norm = self.norm_q1[layer](q)
            attn_out, _ = self.cross_attn[layer](
                q_norm,
                tokens,
                tokens,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            q = q + attn_out

            if self.orientation_anchor_idx:
                q_anchor = self.norm_q_anchor[layer](q)
                if self.anchor_kv_norm:
                    anchors = q_anchor[:, self.orientation_anchor_idx, :]
                else:
                    anchors = q[:, self.orientation_anchor_idx, :]
                anchor_out, _ = self.anchor_attn[layer](
                    q_anchor, anchors, anchors, need_weights=False
                )
                gate = torch.sigmoid(self.anchor_gate[layer]).to(dtype=q.dtype)
                q = q + anchor_out * gate

            q_norm = self.norm_q2[layer](q)
            attn_out, _ = self.self_attn[layer](
                q_norm, q_norm, q_norm, need_weights=False
            )
            q = q + attn_out

            q_norm = self.norm_q3[layer](q)
            q = q + self.ffn[layer](q_norm)

        q = F.layer_norm(q, (self.hidden_dim,))
        mask_embed = self.mask_head(q)
        mask_embed = F.layer_norm(mask_embed, (self.hidden_dim,))

        scale = torch.clamp(self.logit_scale.exp(), 0.1, 10.0)
        logits = torch.einsum("bkc,bchw->bkhw", mask_embed, spatial) * (
            scale / (self.hidden_dim**0.5)
        )
        if key_padding_mask is not None:
            mask_hw = key_padding_mask.view(b, h, w)
            logits = logits.masked_fill(mask_hw[:, None, :, :], -20.0)
        # Guard against rare non-finite values to keep training stable.
        logits = torch.nan_to_num(logits, nan=-20.0, posinf=20.0, neginf=-20.0)
        return logits


class DinoKPSEGRelationalHead(DinoKPSEGVideoMTHead):
    """Canonical relational attention head (alias of VideoMT-inspired implementation)."""


class DinoKPSEGAttentionHead(nn.Module):
    """Attention-based head that models keypoint relationships."""

    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        num_parts: int,
        num_heads: int = 4,
        num_layers: int = 1,
        orientation_anchor_idx: Optional[list[int]] = None,
        dropout: float = 0.0,
        pos_scale: float = 0.2,
        token_norm: bool = True,
        proj_norm: bool = True,
        anchor_kv_norm: bool = True,
        anchor_gate_init: float = -4.0,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_parts = int(num_parts)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.pos_scale = float(pos_scale)
        self.token_norm = bool(token_norm)
        self.proj_norm = bool(proj_norm)
        self.anchor_kv_norm = bool(anchor_kv_norm)

        if self.hidden_dim % max(1, self.num_heads) != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if self.hidden_dim % 4 != 0:
            raise ValueError(
                "hidden_dim must be divisible by 4 for sin/cos positional encoding"
            )

        self.proj = nn.Conv2d(self.in_dim, self.hidden_dim, kernel_size=1)
        self.proj_act = nn.GELU()
        self.proj_gn = nn.GroupNorm(
            num_groups=_groupnorm_groups(self.hidden_dim, max_groups=8),
            num_channels=self.hidden_dim,
            affine=False,
        )
        self.query_embed = nn.Parameter(
            torch.randn(self.num_parts, self.hidden_dim) * 0.02
        )

        self.cross_attn = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    self.hidden_dim,
                    self.num_heads,
                    dropout=float(dropout),
                    batch_first=True,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.self_attn = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    self.hidden_dim,
                    self.num_heads,
                    dropout=float(dropout),
                    batch_first=True,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.norm_q1 = nn.ModuleList(
            [nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers)]
        )
        self.norm_q2 = nn.ModuleList(
            [nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers)]
        )
        self.norm_q3 = nn.ModuleList(
            [nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers)]
        )
        self.ffn = nn.ModuleList(
            [
                _FFN(self.hidden_dim, dropout=float(dropout))
                for _ in range(self.num_layers)
            ]
        )

        self.logit_scale = nn.Parameter(torch.tensor(0.0))

        anchors: list[int] = []
        if orientation_anchor_idx:
            for idx in orientation_anchor_idx:
                try:
                    idx_i = int(idx)
                except Exception:
                    continue
                if 0 <= idx_i < self.num_parts and idx_i not in anchors:
                    anchors.append(idx_i)
        self.orientation_anchor_idx = anchors

        self.anchor_attn = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    self.hidden_dim,
                    self.num_heads,
                    dropout=float(dropout),
                    batch_first=True,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.norm_q_anchor = nn.ModuleList(
            [nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers)]
        )
        self.anchor_gate = nn.Parameter(
            torch.full((self.num_layers,), float(anchor_gate_init), dtype=torch.float32)
        )

    def forward(
        self,
        feats_bchw: torch.Tensor,
        *,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if feats_bchw.ndim != 4:
            raise ValueError("Expected feats in BCHW format")
        b, _, h, w = feats_bchw.shape
        if key_padding_mask is not None:
            if not isinstance(key_padding_mask, torch.Tensor):
                raise ValueError("key_padding_mask must be a torch.Tensor")
            key_padding_mask = key_padding_mask.to(dtype=torch.bool)
            if (
                key_padding_mask.ndim != 2
                or key_padding_mask.shape[0] != b
                or key_padding_mask.shape[1] != (h * w)
            ):
                raise ValueError("key_padding_mask must be shaped [B, H*W]")

        tokens = self.proj(feats_bchw)  # [B, D, H, W]
        if self.proj_norm:
            tokens = self.proj_act(tokens)
            tokens = self.proj_gn(tokens)
        tokens = tokens.flatten(2).transpose(1, 2)  # [B, HW, D]
        if self.pos_scale != 0.0:
            tokens = tokens + _positional_encoding_2d_sincos(
                h=h, w=w, dim=self.hidden_dim, device=tokens.device, dtype=tokens.dtype
            ) * float(self.pos_scale)
        if self.token_norm:
            tokens = F.layer_norm(tokens, (self.hidden_dim,))

        q = self.query_embed[None, :, :].expand(b, -1, -1)  # [B, K, D]

        for layer in range(self.num_layers):
            q_norm = self.norm_q1[layer](q)
            attn_out, _ = self.cross_attn[layer](
                q_norm,
                tokens,
                tokens,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            q = q + attn_out

            # Cross-attention from all keypoints to orientation anchors (if available).
            if self.orientation_anchor_idx:
                q_anchor = self.norm_q_anchor[layer](q)
                if self.anchor_kv_norm:
                    # [B, A, D]
                    anchors = q_anchor[:, self.orientation_anchor_idx, :]
                else:
                    anchors = q[:, self.orientation_anchor_idx, :]  # [B, A, D]
                anchor_out, _ = self.anchor_attn[layer](
                    q_anchor, anchors, anchors, need_weights=False
                )
                gate = torch.sigmoid(self.anchor_gate[layer]).to(dtype=q.dtype)
                q = q + anchor_out * gate

            q_norm = self.norm_q2[layer](q)
            attn_out, _ = self.self_attn[layer](
                q_norm, q_norm, q_norm, need_weights=False
            )
            q = q + attn_out

            q_norm = self.norm_q3[layer](q)
            q = q + self.ffn[layer](q_norm)

        q = F.layer_norm(q, (self.hidden_dim,))
        scale = torch.clamp(self.logit_scale.exp(), 0.1, 10.0)
        logits_flat = torch.matmul(q, tokens.transpose(1, 2)) * (
            scale / (self.hidden_dim**0.5)
        )
        logits = logits_flat.view(b, self.num_parts, h, w)
        if key_padding_mask is not None:
            mask_hw = key_padding_mask.view(b, h, w)
            logits = logits.masked_fill(mask_hw[:, None, :, :], -20.0)
        return logits


class DinoKPSEGHybridHead(nn.Module):
    """Hybrid head: conv locality + attention relations.

    The conv branch provides strong local inductive bias for tight keypoint masks,
    while the attention branch can learn cross-keypoint constraints (e.g., symmetry).
    Outputs are combined by a learnable per-keypoint mixing weight (initialized to
    favor the conv branch).
    """

    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        num_parts: int,
        num_heads: int = 4,
        num_layers: int = 1,
        orientation_anchor_idx: Optional[list[int]] = None,
        dropout: float = 0.0,
        pos_scale: float = 0.2,
        token_norm: bool = True,
        proj_norm: bool = True,
        anchor_kv_norm: bool = True,
        mix_init: float = -2.0,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_parts = int(num_parts)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)

        self.conv = DinoKPSEGHead(
            in_dim=self.in_dim, hidden_dim=self.hidden_dim, num_parts=self.num_parts
        )
        self.attn = DinoKPSEGAttentionHead(
            in_dim=self.in_dim,
            hidden_dim=self.hidden_dim,
            num_parts=self.num_parts,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            orientation_anchor_idx=orientation_anchor_idx,
            dropout=float(dropout),
            pos_scale=float(pos_scale),
            token_norm=bool(token_norm),
            proj_norm=bool(proj_norm),
            anchor_kv_norm=bool(anchor_kv_norm),
        )
        self.mix_logit = nn.Parameter(
            torch.full((self.num_parts,), float(mix_init), dtype=torch.float32)
        )

    def forward(
        self,
        feats_bchw: torch.Tensor,
        *,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits_conv = self.conv(feats_bchw)
        logits_attn = self.attn(feats_bchw, key_padding_mask=key_padding_mask)
        mix = torch.sigmoid(self.mix_logit).to(dtype=logits_conv.dtype)[
            None, :, None, None
        ]
        logits = logits_conv * (1.0 - mix) + logits_attn * mix
        if key_padding_mask is not None:
            if feats_bchw.ndim != 4:
                return logits
            b, _, h, w = feats_bchw.shape
            mask_hw = key_padding_mask.to(dtype=torch.bool).view(b, h, w)
            logits = logits.masked_fill(mask_hw[:, None, :, :], -20.0)
        return logits


class DinoKPSEGAlignedHead(nn.Module):
    """Optional feature-alignment adapter before a DinoKPSEG head.

    When enabled, this projects backbone features from `in_dim` to
    `feature_dim` using a lightweight 1x1 conv block.
    """

    def __init__(
        self,
        *,
        base_head: nn.Module,
        in_dim: int,
        feature_dim: int,
    ) -> None:
        super().__init__()
        self.base_head = base_head
        self.in_dim = int(in_dim)
        self.feature_dim = int(feature_dim)
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be > 0")
        if self.in_dim == self.feature_dim:
            self.adapter = nn.Identity()
        else:
            self.adapter = nn.Sequential(
                nn.Conv2d(self.in_dim, self.feature_dim, kernel_size=1),
                nn.GELU(),
                nn.GroupNorm(
                    num_groups=_groupnorm_groups(self.feature_dim, max_groups=8),
                    num_channels=self.feature_dim,
                ),
            )

    def forward(
        self,
        feats_bchw: torch.Tensor,
        *,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.adapter(feats_bchw)
        try:
            return self.base_head(x, key_padding_mask=key_padding_mask)
        except TypeError:
            return self.base_head(x)


class DinoKPSEGMultiTaskHead(nn.Module):
    """Single-stage multitask head with shared trunk and auxiliary branches.

    Branches:
      - keypoint logits (K,H,W) used by existing DinoKPSEG pipeline
      - objectness logits (1,H,W)
      - box logits (4,H,W) for coarse box regression
      - instance-mask logits (1,H,W)
    """

    def __init__(self, *, in_dim: int, hidden_dim: int, num_parts: int) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_parts = int(num_parts)

        self.trunk = nn.Sequential(
            nn.Conv2d(self.in_dim, self.hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.GroupNorm(
                num_groups=_groupnorm_groups(self.hidden_dim, max_groups=8),
                num_channels=self.hidden_dim,
            ),
            nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.kpt_head = nn.Conv2d(self.hidden_dim, self.num_parts, kernel_size=1)
        self.obj_head = nn.Conv2d(self.hidden_dim, 1, kernel_size=1)
        self.box_head = nn.Conv2d(self.hidden_dim, 4, kernel_size=1)
        self.inst_head = nn.Conv2d(self.hidden_dim, 1, kernel_size=1)

    def forward_all(
        self,
        feats_bchw: torch.Tensor,
        *,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if feats_bchw.ndim != 4:
            raise ValueError("Expected feats in BCHW format")
        b, _, h, w = feats_bchw.shape
        if key_padding_mask is not None:
            mask_hw = key_padding_mask.to(dtype=torch.bool).view(b, h, w)
        else:
            mask_hw = None

        x = self.trunk(feats_bchw)
        kpt_logits = self.kpt_head(x)
        obj_logits = self.obj_head(x)
        box_logits = self.box_head(x)
        inst_logits = self.inst_head(x)
        if mask_hw is not None:
            invalid = mask_hw[:, None, :, :]
            kpt_logits = kpt_logits.masked_fill(invalid, -20.0)
            obj_logits = obj_logits.masked_fill(invalid, -20.0)
            inst_logits = inst_logits.masked_fill(invalid, -20.0)
            box_logits = box_logits.masked_fill(invalid, 0.0)
        return {
            "kpt_logits": kpt_logits,
            "obj_logits": obj_logits,
            "box_logits": box_logits,
            "inst_logits": inst_logits,
        }

    def forward(
        self,
        feats_bchw: torch.Tensor,
        *,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward_all(feats_bchw, key_padding_mask=key_padding_mask)[
            "kpt_logits"
        ]


def checkpoint_pack(
    *,
    head: nn.Module,
    meta: DinoKPSEGCheckpointMeta,
) -> Dict[str, object]:
    return {
        "format": "annolid.dino_kpseg.v2",
        "meta": {
            "model_name": meta.model_name,
            "short_side": meta.short_side,
            "layers": list(meta.layers),
            "num_parts": meta.num_parts,
            "radius_px": meta.radius_px,
            "threshold": meta.threshold,
            "in_dim": meta.in_dim,
            "hidden_dim": meta.hidden_dim,
            "keypoint_names": meta.keypoint_names,
            "flip_idx": meta.flip_idx,
            "head_type": meta.head_type,
            "attn_heads": int(meta.attn_heads),
            "attn_layers": int(meta.attn_layers),
            "attn_dropout": float(meta.attn_dropout),
            "attn_pos_scale": float(meta.attn_pos_scale),
            "attn_token_norm": bool(meta.attn_token_norm),
            "attn_proj_norm": bool(meta.attn_proj_norm),
            "attn_anchor_kv_norm": bool(meta.attn_anchor_kv_norm),
            "orientation_anchor_idx": meta.orientation_anchor_idx,
            "feature_merge": str(meta.feature_merge),
            "feature_align_dim": int(meta.feature_align_dim),
            "multitask": bool(meta.multitask),
        },
        "state_dict": head.state_dict(),
    }


def checkpoint_unpack(
    payload: Dict[str, object],
) -> tuple[nn.Module, DinoKPSEGCheckpointMeta]:
    fmt = payload.get("format")
    if fmt not in ("annolid.dino_kpseg.v1", "annolid.dino_kpseg.v2"):
        raise ValueError(f"Unsupported checkpoint format: {fmt!r}")
    meta_raw = payload.get("meta") or {}
    if not isinstance(meta_raw, dict):
        raise ValueError("Invalid checkpoint meta")

    layers = meta_raw.get("layers") or []
    if not isinstance(layers, (list, tuple)):
        layers = [layers]

    keypoint_names = meta_raw.get("keypoint_names")
    if keypoint_names is not None and not isinstance(keypoint_names, list):
        keypoint_names = None

    flip_idx = meta_raw.get("flip_idx")
    if flip_idx is not None:
        if not isinstance(flip_idx, list):
            flip_idx = None
        else:
            try:
                flip_idx = [int(v) for v in flip_idx]
            except Exception:
                flip_idx = None

    head_type = str(meta_raw.get("head_type") or "conv").strip().lower()
    if head_type in {"attn", "hybrid", "videomt"}:
        head_type = "relational"
    if head_type not in ("conv", "multitask", "relational"):
        head_type = "conv"

    try:
        attn_heads = int(meta_raw.get("attn_heads") or 4)
    except Exception:
        attn_heads = 4
    try:
        attn_layers = int(meta_raw.get("attn_layers") or 1)
    except Exception:
        attn_layers = 1

    attn_dropout = meta_raw.get("attn_dropout")
    if attn_dropout is None:
        attn_dropout = 0.0
    try:
        attn_dropout = float(attn_dropout)
    except Exception:
        attn_dropout = 0.0

    attn_pos_scale = meta_raw.get("attn_pos_scale")
    if attn_pos_scale is None:
        attn_pos_scale = 1.0
    try:
        attn_pos_scale = float(attn_pos_scale)
    except Exception:
        attn_pos_scale = 1.0

    def _parse_bool(value: object, *, default: bool) -> bool:
        if isinstance(value, bool):
            return value
        if value is None:
            return bool(default)
        if isinstance(value, (int, float)):
            return bool(int(value) != 0)
        text = str(value).strip().lower()
        if text in {"1", "true", "yes", "y", "on"}:
            return True
        if text in {"0", "false", "no", "n", "off"}:
            return False
        return bool(default)

    # Newer (v2+) optional attention head behavior flags; default to the legacy behavior
    # when missing to preserve old checkpoint outputs.
    attn_token_norm = _parse_bool(meta_raw.get("attn_token_norm"), default=False)
    attn_proj_norm = _parse_bool(meta_raw.get("attn_proj_norm"), default=False)
    attn_anchor_kv_norm = _parse_bool(
        meta_raw.get("attn_anchor_kv_norm"), default=False
    )

    orientation_anchor_idx = meta_raw.get("orientation_anchor_idx")
    if orientation_anchor_idx is not None:
        if not isinstance(orientation_anchor_idx, list):
            orientation_anchor_idx = None
        else:
            try:
                orientation_anchor_idx = [int(v) for v in orientation_anchor_idx]
            except Exception:
                orientation_anchor_idx = None

    feature_merge = str(meta_raw.get("feature_merge") or "concat").strip().lower()
    if feature_merge not in {"concat", "mean", "max"}:
        feature_merge = "concat"
    try:
        feature_align_dim = int(meta_raw.get("feature_align_dim") or 0)
    except Exception:
        feature_align_dim = 0
    feature_align_dim = max(0, int(feature_align_dim))
    multitask = _parse_bool(meta_raw.get("multitask"), default=head_type == "multitask")

    meta = DinoKPSEGCheckpointMeta(
        model_name=str(meta_raw.get("model_name")),
        short_side=int(meta_raw.get("short_side")),
        layers=tuple(int(x) for x in layers),
        num_parts=int(meta_raw.get("num_parts")),
        radius_px=float(meta_raw.get("radius_px")),
        threshold=float(meta_raw.get("threshold")),
        in_dim=int(meta_raw.get("in_dim")),
        hidden_dim=int(meta_raw.get("hidden_dim")),
        keypoint_names=keypoint_names,
        flip_idx=flip_idx,
        head_type=head_type,
        attn_heads=int(attn_heads),
        attn_layers=int(attn_layers),
        attn_dropout=float(attn_dropout),
        attn_pos_scale=float(attn_pos_scale),
        attn_token_norm=bool(attn_token_norm),
        attn_proj_norm=bool(attn_proj_norm),
        attn_anchor_kv_norm=bool(attn_anchor_kv_norm),
        orientation_anchor_idx=orientation_anchor_idx,
        feature_merge=feature_merge,
        feature_align_dim=feature_align_dim,
        multitask=bool(multitask),
    )

    core_in_dim = int(meta.in_dim)
    if int(meta.feature_align_dim) > 0 and int(meta.feature_align_dim) != int(
        meta.in_dim
    ):
        core_in_dim = int(meta.feature_align_dim)

    if meta.head_type == "relational":
        head = DinoKPSEGRelationalHead(
            in_dim=int(core_in_dim),
            hidden_dim=meta.hidden_dim,
            num_parts=meta.num_parts,
            num_heads=int(meta.attn_heads),
            num_layers=int(meta.attn_layers),
            orientation_anchor_idx=meta.orientation_anchor_idx,
            dropout=float(meta.attn_dropout),
            pos_scale=float(meta.attn_pos_scale),
            token_norm=bool(meta.attn_token_norm),
            proj_norm=bool(meta.attn_proj_norm),
            anchor_kv_norm=bool(meta.attn_anchor_kv_norm),
        )
    elif meta.head_type == "multitask":
        head = DinoKPSEGMultiTaskHead(
            in_dim=int(core_in_dim),
            hidden_dim=meta.hidden_dim,
            num_parts=meta.num_parts,
        )
    else:
        # Auto-detect old conv head vs new HRNet head from checkpoint keys.
        state = payload.get("state_dict") or {}
        _is_hrnet = any(
            "stem." in str(k) or "stage_blocks." in str(k)
            for k in (state if isinstance(state, dict) else {})
        )
        if _is_hrnet:
            head = DinoKPSEGHRNetHead(
                in_dim=int(core_in_dim),
                hidden_dim=meta.hidden_dim,
                num_parts=meta.num_parts,
            )
        else:
            head = DinoKPSEGHead(
                in_dim=int(core_in_dim),
                hidden_dim=meta.hidden_dim,
                num_parts=meta.num_parts,
            )
    if int(meta.feature_align_dim) > 0 and int(meta.feature_align_dim) != int(
        meta.in_dim
    ):
        head = DinoKPSEGAlignedHead(
            base_head=head,
            in_dim=int(meta.in_dim),
            feature_dim=int(meta.feature_align_dim),
        )

    state = payload.get("state_dict") or {}
    if not isinstance(state, dict):
        raise ValueError("Invalid checkpoint state_dict")
    head.load_state_dict(state)
    return head, meta
