"""
RAFT: Recurrent All Pairs Field Transforms for Optical Flow
ECCV 2020
Zachary Teed and Jia Deng
https://github.com/princeton-vl/RAFT/blob/master/core/raft.py
"""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from .corr import AlternateCorrBlock, CorrBlock
from .extractor import BasicEncoder, SmallEncoder
from .update import BasicUpdateBlock, SmallUpdateBlock
from .utils import coords_grid, upflow8


def _autocast_cuda(enabled: bool):
    if not enabled or not torch.cuda.is_available():
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def _normalize_raft_args(args: Any) -> SimpleNamespace:
    """Copy RAFT configuration into a clean namespace without mutating caller inputs."""
    if args is None:
        getter = lambda _k, default=None: default  # noqa: E731
    elif isinstance(args, Mapping):
        getter = args.get
    else:
        getter = lambda k, default=None: getattr(args, k, default)  # noqa: E731

    is_small = bool(getter("small", False))
    default_levels = 4
    default_radius = 3 if is_small else 4
    corr_levels = getter("corr_levels", None)
    corr_radius = getter("corr_radius", None)
    return SimpleNamespace(
        small=is_small,
        corr_levels=default_levels if corr_levels is None else int(corr_levels),
        corr_radius=default_radius if corr_radius is None else int(corr_radius),
        dropout=float(getter("dropout", 0.0) or 0.0),
        alternate_corr=bool(getter("alternate_corr", False)),
        mixed_precision=bool(getter("mixed_precision", False)),
    )


class RAFT(nn.Module):
    def __init__(self, args: Any = None):
        super().__init__()
        self.args = _normalize_raft_args(args)

        is_small = bool(self.args.small)
        if is_small:
            self.hidden_dim = hdim = 96
            self.context_dim = cdim = 64
        else:
            self.hidden_dim = hdim = 128
            self.context_dim = cdim = 128

        # feature network, context network, and update block
        if is_small:
            self.fnet = SmallEncoder(
                output_dim=128, norm_fn="instance", dropout=self.args.dropout
            )
            self.cnet = SmallEncoder(
                output_dim=hdim + cdim, norm_fn="none", dropout=self.args.dropout
            )
            self.update_block = SmallUpdateBlock(self.args, hidden_dim=hdim)

        else:
            self.fnet = BasicEncoder(
                output_dim=256, norm_fn="instance", dropout=self.args.dropout
            )
            self.cnet = BasicEncoder(
                output_dim=hdim + cdim, norm_fn="batch", dropout=self.args.dropout
            )
            self.update_block = BasicUpdateBlock(self.args, hidden_dim=hdim)

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def initialize_flow(self, img):
        """Flow is represented as difference between two coordinate grids flow = coords1 - coords0"""
        N, C, H, W = img.shape
        coords0 = coords_grid(N, H // 8, W // 8, device=img.device)
        coords1 = coords0.clone()

        # optical flow computed as difference: flow = coords1 - coords0
        return coords0, coords1

    def upsample_flow(self, flow, mask):
        """Upsample flow field [H/8, W/8, 2] -> [H, W, 2] using convex combination"""
        N, _, H, W = flow.shape
        mask = mask.view(N, 1, 9, 8, 8, H, W)
        mask = torch.softmax(mask, dim=2)

        up_flow = F.unfold(8 * flow, [3, 3], padding=1)
        up_flow = up_flow.view(N, 2, 9, 1, 1, H, W)

        up_flow = torch.sum(mask * up_flow, dim=2)
        up_flow = up_flow.permute(0, 1, 4, 2, 5, 3)
        return up_flow.reshape(N, 2, 8 * H, 8 * W)

    def forward(
        self, image1, image2, iters=12, flow_init=None, upsample=True, test_mode=False
    ):
        """Estimate optical flow between pair of frames."""
        if image1.dim() != 4 or image2.dim() != 4:
            raise ValueError(
                f"RAFT expects 4D (N, 3, H, W) tensors, got {tuple(image1.shape)} and {tuple(image2.shape)}"
            )
        if image1.shape != image2.shape:
            raise ValueError(
                f"RAFT input shapes must match, got {tuple(image1.shape)} and {tuple(image2.shape)}"
            )
        _, c, h, w = image1.shape
        if c != 3:
            raise ValueError(f"RAFT expects 3-channel RGB inputs, got {c} channels.")
        if h < 16 or w < 16 or (h % 8) != 0 or (w % 8) != 0:
            raise ValueError(
                f"RAFT expects height and width >= 16 and divisible by 8 (use InputPadder), got ({h}, {w})."
            )

        image1_f = image1.float()
        image2_f = image2.float()
        if not torch.isfinite(image1_f).all():
            image1_f = torch.nan_to_num(image1_f, nan=0.0, posinf=255.0, neginf=0.0)
        if not torch.isfinite(image2_f).all():
            image2_f = torch.nan_to_num(image2_f, nan=0.0, posinf=255.0, neginf=0.0)
        image1 = 2 * (image1_f / 255.0) - 1.0
        image2 = 2 * (image2_f / 255.0) - 1.0

        image1 = image1.contiguous()
        image2 = image2.contiguous()

        hdim = self.hidden_dim
        cdim = self.context_dim

        # run the feature network
        with _autocast_cuda(self.args.mixed_precision):
            fmap1, fmap2 = self.fnet([image1, image2])

        fmap1 = fmap1.float()
        fmap2 = fmap2.float()
        if self.args.alternate_corr:
            corr_fn = AlternateCorrBlock(
                fmap1,
                fmap2,
                num_levels=self.args.corr_levels,
                radius=self.args.corr_radius,
            )
        else:
            corr_fn = CorrBlock(
                fmap1,
                fmap2,
                num_levels=self.args.corr_levels,
                radius=self.args.corr_radius,
            )

        # run the context network
        with _autocast_cuda(self.args.mixed_precision):
            cnet = self.cnet(image1)
            net, inp = torch.split(cnet, [hdim, cdim], dim=1)
            net = torch.tanh(net)
            inp = torch.relu(inp)

        coords0, coords1 = self.initialize_flow(image1)

        if flow_init is not None:
            init_t = flow_init.to(device=coords1.device, dtype=coords1.dtype)
            if init_t.shape != coords1.shape:
                raise ValueError(
                    f"flow_init shape {tuple(init_t.shape)} does not match low-res flow shape {tuple(coords1.shape)}"
                )
            coords1 = coords1 + init_t

        iters = max(1, int(iters))
        flow_predictions = []
        flow_up = None
        for _itr in range(iters):
            coords1 = coords1.detach()
            corr = corr_fn(coords1)  # index correlation volume

            flow = coords1 - coords0
            with _autocast_cuda(self.args.mixed_precision):
                net, up_mask, delta_flow = self.update_block(net, inp, corr, flow)

            # F(t+1) = F(t) + \Delta(t)
            coords1 = coords1 + delta_flow

            flow_low = coords1 - coords0
            if not upsample:
                flow_up = flow_low
            elif up_mask is None:
                flow_up = upflow8(flow_low)
            else:
                flow_up = self.upsample_flow(flow_low, up_mask)

            flow_predictions.append(flow_up)

        if test_mode:
            return coords1 - coords0, flow_up

        return flow_predictions
