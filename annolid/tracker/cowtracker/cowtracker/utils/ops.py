# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Common operations for tracking: bilinear sampling, coordinate grids, etc."""

import cv2
import torch
import torch.nn.functional as F
import numpy as np

from annolid.motion.utils import (
    bilinear_sampler as bilinear_sampler,
    coords_grid as coords_grid,
    forward_interpolate as forward_interpolate,
    upflow8 as upflow8,
)


def load_ckpt(model, path):
    """Load checkpoint."""
    from annolid.utils.safe_torch_load import safe_torch_load

    state_dict = safe_torch_load(path, map_location=torch.device("cpu"))
    model.load_state_dict(state_dict, strict=False)


def resize_data(img1, img2, flow, factor=1.0):
    _, _, h, w = img1.shape
    h = int(h * factor)
    w = int(w * factor)
    img1 = F.interpolate(img1, (h, w), mode="area")
    img2 = F.interpolate(img2, (h, w), mode="area")
    flow = F.interpolate(flow, (h, w), mode="area") * factor
    return img1, img2, flow


class Padder:
    """Pads images such that dimensions are divisible by factor."""

    def __init__(self, dims, mode="sintel", factor=32):
        self.ht, self.wd = dims[-2:]
        pad_ht = (((self.ht + 8) // factor) + 1) * factor - self.ht
        pad_wd = (((self.wd + 8) // factor) + 1) * factor - self.wd
        if mode == "sintel":
            self._pad = [
                pad_wd // 2,
                pad_wd - pad_wd // 2,
                pad_ht // 2,
                pad_ht - pad_ht // 2,
            ]
        else:
            self._pad = [pad_wd // 2, pad_wd - pad_wd // 2, 0, pad_ht]

    def pad(self, x):
        return F.pad(x, self._pad, mode="constant", value=0)

    def unpad(self, x):
        ht, wd = x.shape[-2:]
        c = [self._pad[2], ht - self._pad[3], self._pad[0], wd - self._pad[1]]
        return x[..., c[0] : c[1], c[2] : c[3]]


def transform(T, p):
    assert T.shape == (4, 4)
    return np.einsum("H W j, i j -> H W i", p, T[:3, :3]) + T[:3, 3]


def from_homog(x):
    return x[..., :-1] / x[..., [-1]]


def reproject(depth1, pose1, pose2, K1, K2):
    H, W = depth1.shape
    x, y = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")
    img_1_coords = np.stack((x, y, np.ones_like(x)), axis=-1).astype(np.float64)
    cam1_coords = np.einsum(
        "H W, H W j, i j -> H W i", depth1, img_1_coords, np.linalg.inv(K1)
    )
    rel_pose = pose2 @ np.linalg.inv(pose1)
    cam2_coords = transform(rel_pose, cam1_coords)
    return from_homog(np.einsum("H W j, i j -> H W i", cam2_coords, K2))


def induced_flow(depth0, depth1, data):
    H, W = depth0.shape
    coords1 = reproject(depth0, data["T0"], data["T1"], data["K0"], data["K1"])
    x, y = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")
    coords0 = np.stack([x, y], axis=-1)
    flow_01 = coords1 - coords0
    H, W = depth1.shape
    coords1 = reproject(depth1, data["T1"], data["T0"], data["K1"], data["K0"])
    x, y = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")
    coords0 = np.stack([x, y], axis=-1)
    flow_10 = coords1 - coords0
    return flow_01, flow_10


def check_cycle_consistency(flow_01, flow_10):
    H, W = flow_01.shape[:2]
    new_coords = flow_01 + np.stack(
        np.meshgrid(np.arange(W), np.arange(H), indexing="xy"), axis=-1
    )
    flow_reprojected = cv2.remap(
        flow_10, new_coords.astype(np.float32), None, interpolation=cv2.INTER_LINEAR
    )
    cycle = flow_reprojected + flow_01
    cycle = np.linalg.norm(cycle, axis=-1)
    mask = (cycle < 0.1 * min(H, W)).astype(np.float32)
    return mask
