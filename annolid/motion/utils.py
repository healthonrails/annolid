"""
RAFT: Recurrent All Pairs Field Transforms for Optical Flow
ECCV 2020
Zachary Teed and Jia Deng
https://github.com/princeton-vl/RAFT/blob/master/core/utils.py
"""

import torch
import torch.nn.functional as F
import numpy as np


class InputPadder:
    """Pads images such that dimensions are divisible by ``divisor`` and >= ``min_size``."""

    def __init__(self, dims, mode="sintel", *, divisor: int = 8, min_size: int = 0):
        self.ht, self.wd = int(dims[-2]), int(dims[-1])
        if self.ht <= 0 or self.wd <= 0:
            raise ValueError(
                f"InputPadder expects positive spatial dims, got ({self.ht}, {self.wd})"
            )
        div = max(1, int(divisor))
        min_dim = max(0, int(min_size))
        target_ht = max(min_dim, ((self.ht + div - 1) // div) * div)
        target_wd = max(min_dim, ((self.wd + div - 1) // div) * div)
        pad_ht = target_ht - self.ht
        pad_wd = target_wd - self.wd
        if mode == "sintel":
            self._pad = [
                pad_wd // 2,
                pad_wd - pad_wd // 2,
                pad_ht // 2,
                pad_ht - pad_ht // 2,
            ]
        else:
            self._pad = [pad_wd // 2, pad_wd - pad_wd // 2, 0, pad_ht]

    def pad(self, *inputs):
        return [F.pad(x, self._pad, mode="replicate") for x in inputs]

    def unpad(self, x):
        ht, wd = x.shape[-2:]
        c = [self._pad[2], ht - self._pad[3], self._pad[0], wd - self._pad[1]]
        return x[..., c[0] : c[1], c[2] : c[3]]


def _nearest_grid_fallback(x1, y1, vals, ht, wd):
    """Full-grid Voronoi nearest-neighbor fallback when scipy is unavailable."""
    import cv2

    out = np.zeros((ht, wd), dtype=np.float32)
    mask = np.zeros((ht, wd), dtype=bool)
    xi = np.clip(np.rint(x1).astype(np.int64), 0, wd - 1)
    yi = np.clip(np.rint(y1).astype(np.int64), 0, ht - 1)
    out[yi, xi] = vals.astype(np.float32, copy=False)
    mask[yi, xi] = True
    if bool(mask.all()) or not bool(mask.any()):
        return out
    inv = (~mask).astype(np.uint8)
    _dist, labels = cv2.distanceTransformWithLabels(
        inv, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    valid_y, valid_x = np.nonzero(mask)
    if valid_y.size > 0:
        missing = ~mask
        idx = np.clip(labels[missing] - 1, 0, valid_y.size - 1)
        out[missing] = out[valid_y[idx], valid_x[idx]]
    return out


def forward_interpolate(flow):
    flow_np = flow.detach().cpu().numpy()
    dx, dy = flow_np[0], flow_np[1]

    ht, wd = dx.shape
    x0, y0 = np.meshgrid(np.arange(wd), np.arange(ht))

    x1 = (x0 + dx).reshape(-1)
    y1 = (y0 + dy).reshape(-1)
    dx_flat = dx.reshape(-1)
    dy_flat = dy.reshape(-1)

    valid = (
        np.isfinite(x1)
        & np.isfinite(y1)
        & np.isfinite(dx_flat)
        & np.isfinite(dy_flat)
        & (x1 >= 0)
        & (x1 < wd)
        & (y1 >= 0)
        & (y1 < ht)
    )
    x1 = x1[valid]
    y1 = y1[valid]
    dx_flat = dx_flat[valid]
    dy_flat = dy_flat[valid]

    if x1.size == 0:
        return torch.zeros((2, ht, wd), dtype=torch.float32)

    try:
        from scipy import interpolate

        flow_x = interpolate.griddata(
            (x1, y1), dx_flat, (x0, y0), method="nearest", fill_value=0
        )
        flow_y = interpolate.griddata(
            (x1, y1), dy_flat, (x0, y0), method="nearest", fill_value=0
        )
    except ImportError:
        flow_x = _nearest_grid_fallback(x1, y1, dx_flat, ht, wd)
        flow_y = _nearest_grid_fallback(x1, y1, dy_flat, ht, wd)

    out = np.stack([flow_x, flow_y], axis=0)
    return torch.from_numpy(out).float()


def bilinear_sampler(img, coords, mode="bilinear", mask=False):
    """Wrapper for grid_sample, uses pixel coordinates"""
    H, W = img.shape[-2:]
    xgrid, ygrid = coords.split([1, 1], dim=-1)
    xgrid = 2 * xgrid / max(W - 1, 1) - 1
    ygrid = 2 * ygrid / max(H - 1, 1) - 1

    grid = torch.cat([xgrid, ygrid], dim=-1)
    img = F.grid_sample(img, grid, mode=mode, align_corners=True)

    if mask:
        mask = (xgrid > -1) & (ygrid > -1) & (xgrid < 1) & (ygrid < 1)
        return img, mask.float()

    return img


def coords_grid(batch, ht, wd, device=None, dtype=torch.float32):
    coords = torch.meshgrid(
        torch.arange(ht, device=device),
        torch.arange(wd, device=device),
        indexing="ij",
    )
    coords = torch.stack(coords[::-1], dim=0).to(dtype=dtype)
    return coords[None].repeat(batch, 1, 1, 1)


def upflow8(flow, mode="bilinear"):
    new_size = (8 * flow.shape[2], 8 * flow.shape[3])
    return 8 * F.interpolate(flow, size=new_size, mode=mode, align_corners=True)
