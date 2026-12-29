"""
RAFT: Recurrent All Pairs Field Transforms for Optical Flow
ECCV 2020
Zachary Teed and Jia Deng
https://github.com/princeton-vl/RAFT/blob/master/core/corr.py
"""

import math
import torch
import torch.nn.functional as F
from annolid.motion.utils import bilinear_sampler

try:
    import alt_cuda_corr
except ImportError:
    # alt_cuda_corr is not compiled
    alt_cuda_corr = None


class CorrBlock:
    def __init__(self, fmap1, fmap2, num_levels=4, radius=4):
        self.num_levels = num_levels
        self.radius = radius
        self.corr_pyramid = []

        # all pairs correlation
        corr = CorrBlock.corr(fmap1, fmap2)

        batch, h1, w1, dim, h2, w2 = corr.shape
        corr = corr.reshape(batch * h1 * w1, dim, h2, w2)

        self.corr_pyramid.append(corr)
        for _ in range(self.num_levels - 1):
            corr = F.avg_pool2d(corr, 2, stride=2)
            self.corr_pyramid.append(corr)

        # Precompute lookup offset grid on target device once per pair.
        r = self.radius
        dx = torch.linspace(-r, r, 2 * r + 1, device=fmap1.device, dtype=fmap1.dtype)
        dy = torch.linspace(-r, r, 2 * r + 1, device=fmap1.device, dtype=fmap1.dtype)
        grid_y, grid_x = torch.meshgrid(dy, dx, indexing="ij")
        self._delta_lvl = torch.stack((grid_y, grid_x), dim=-1).view(
            1, 2 * r + 1, 2 * r + 1, 2
        )

    def __call__(self, coords):
        coords = coords.permute(0, 2, 3, 1)
        batch, h1, w1, _ = coords.shape
        delta_lvl = self._delta_lvl.to(device=coords.device, dtype=coords.dtype)

        out_pyramid = []
        base_centroid = coords.reshape(batch * h1 * w1, 1, 1, 2)
        for i in range(self.num_levels):
            corr = self.corr_pyramid[i]
            centroid_lvl = base_centroid if i == 0 else (base_centroid / (2**i))
            coords_lvl = centroid_lvl + delta_lvl

            corr = bilinear_sampler(corr, coords_lvl)
            corr = corr.view(batch, h1, w1, -1)
            out_pyramid.append(corr)

        out = torch.cat(out_pyramid, dim=-1)
        return out.permute(0, 3, 1, 2).contiguous().float()

    @staticmethod
    def corr(fmap1, fmap2):
        batch, dim, ht, wd = fmap1.shape
        fmap1 = fmap1.view(batch, dim, ht * wd)
        fmap2 = fmap2.view(batch, dim, ht * wd)

        corr = torch.matmul(fmap1.transpose(1, 2), fmap2)
        corr = corr.view(batch, ht, wd, 1, ht, wd)
        return corr / math.sqrt(float(dim))


class AlternateCorrBlock:
    def __init__(self, fmap1, fmap2, num_levels=4, radius=4):
        if alt_cuda_corr is None:
            raise ImportError(
                "AlternateCorrBlock requires the compiled 'alt_cuda_corr' CUDA extension."
            )
        self.num_levels = num_levels
        self.radius = radius

        self.pyramid = [(fmap1, fmap2)]
        for _ in range(self.num_levels):
            fmap1 = F.avg_pool2d(fmap1, 2, stride=2)
            fmap2 = F.avg_pool2d(fmap2, 2, stride=2)
            self.pyramid.append((fmap1, fmap2))

    def __call__(self, coords):
        coords = coords.permute(0, 2, 3, 1)
        B, H, W, _ = coords.shape
        dim = self.pyramid[0][0].shape[1]

        corr_list = []
        for i in range(self.num_levels):
            r = self.radius
            fmap1_i = self.pyramid[0][0].permute(0, 2, 3, 1).contiguous()
            fmap2_i = self.pyramid[i][1].permute(0, 2, 3, 1).contiguous()

            coords_i = (coords / (2**i)).reshape(B, 1, H, W, 2).contiguous()
            (corr,) = alt_cuda_corr.forward(fmap1_i, fmap2_i, coords_i, r)
            corr_list.append(corr.squeeze(1))

        corr = torch.stack(corr_list, dim=1)
        corr = corr.reshape(B, -1, H, W)
        return corr / math.sqrt(float(dim))
