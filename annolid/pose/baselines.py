"""Faithful SLEAP-style UNet baselines (Single-Animal UNet & Two-Stage Top-Down UNet).

Used for apples-to-apples speed and accuracy benchmarking against FastPoseNet
on identical splits, augmentations, hardware, and evaluation metrics.
"""

from __future__ import annotations

import math
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.annotation.pose_schema import PoseSchema
from annolid.pose.dataset import (
    PoseAugmentConfig,
    PoseSample,
    augment_pose_sample,
    draw_gaussian_2d,
    letterbox_image_and_keypoints,
    normalize_rgb_to_chw,
    unletterbox_keypoints,
)
from annolid.pose.trainer import resolve_torch_device, sync_torch_device

__all__ = [
    "SleapUNet",
    "train_and_eval_sleap_single",
    "train_and_eval_sleap_topdown",
]


class _UNetDoubleConv(nn.Module):
    """Standard SLEAP-style Conv3x3 -> ReLU -> Conv3x3 -> ReLU block."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SleapUNet(nn.Module):
    """Faithful SLEAP default UNet (filters=24, filters_rate=2, max_stride=16, out_stride=2)."""

    def __init__(
        self,
        out_channels: int,
        *,
        in_channels: int = 3,
        base_filters: int = 24,
        output_stride: int = 2,
    ) -> None:
        super().__init__()
        self.output_stride = int(output_stride)
        f = int(base_filters)
        self.enc1 = _UNetDoubleConv(in_channels, f)  # stride 1
        self.enc2 = _UNetDoubleConv(f, f * 2)  # stride 2
        self.enc3 = _UNetDoubleConv(f * 2, f * 4)  # stride 4
        self.enc4 = _UNetDoubleConv(f * 4, f * 8)  # stride 8
        self.bottleneck = _UNetDoubleConv(f * 8, f * 16)  # stride 16

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.dec4 = _UNetDoubleConv(f * 16 + f * 8, f * 8)  # stride 8
        self.dec3 = _UNetDoubleConv(f * 8 + f * 4, f * 4)  # stride 4
        self.dec2 = (
            _UNetDoubleConv(f * 4 + f * 2, f * 2) if self.output_stride <= 2 else None
        )
        head_in = f * 2 if self.output_stride <= 2 else f * 4
        self.head = nn.Conv2d(head_in, int(out_channels), kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(
            torch.cat(
                [
                    F.interpolate(
                        b, size=e4.shape[2:], mode="bilinear", align_corners=False
                    ),
                    e4,
                ],
                dim=1,
            )
        )
        d3 = self.dec3(
            torch.cat(
                [
                    F.interpolate(
                        d4, size=e3.shape[2:], mode="bilinear", align_corners=False
                    ),
                    e3,
                ],
                dim=1,
            )
        )
        if self.dec2 is not None:
            d2 = self.dec2(
                torch.cat(
                    [
                        F.interpolate(
                            d3, size=e2.shape[2:], mode="bilinear", align_corners=False
                        ),
                        e2,
                    ],
                    dim=1,
                )
            )
            return self.head(d2)
        return self.head(d3)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _subpixel_peak_from_hm(hm: np.ndarray, stride: float) -> Tuple[float, float, float]:
    """SLEAP-style argmax + 3x3 local integral/centroid subpixel refinement."""
    h, w = int(hm.shape[0]), int(hm.shape[1])
    flat_idx = int(np.argmax(hm))
    py, px = divmod(flat_idx, w)
    peak_val = float(hm[py, px])

    x0 = max(0, px - 1)
    x1 = min(w - 1, px + 1)
    y0 = max(0, py - 1)
    y1 = min(h - 1, py + 1)
    patch = np.maximum(hm[y0 : y1 + 1, x0 : x1 + 1], 0.0)
    w_sum = float(patch.sum())
    if w_sum > 1e-6:
        xs = np.arange(x0, x1 + 1, dtype=np.float32)
        ys = np.arange(y0, y1 + 1, dtype=np.float32)
        rx = float((patch * xs[None, :]).sum() / w_sum)
        ry = float((patch * ys[:, None]).sum() / w_sum)
    else:
        rx, ry = float(px), float(py)
    return (rx + 0.5) * float(stride), (ry + 0.5) * float(stride), peak_val


def _read_sample_rgb(sample: PoseSample) -> np.ndarray:
    if sample.image_rgb is not None:
        return sample.image_rgb
    assert sample.image_path is not None
    bgr = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Unable to read image: {sample.image_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class _SleapSingleDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[PoseSample],
        *,
        num_keypoints: int,
        input_hw: Tuple[int, int],
        output_stride: int,
        sigma: float,
        symmetry_pairs: Sequence[Tuple[int, int]],
        augment: Optional[PoseAugmentConfig],
        seed: int = 42,
    ) -> None:
        self.samples = list(samples)
        self.num_keypoints = int(num_keypoints)
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.output_stride = int(output_stride)
        self.sigma = float(sigma)
        self.symmetry_pairs = tuple(symmetry_pairs)
        self.augment = augment
        self._lbs = [
            letterbox_image_and_keypoints(
                _read_sample_rgb(s), s.keypoints_xyv, self.input_hw
            )[:2]
            for s in self.samples
        ]
        self._rng = np.random.default_rng(int(seed))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img, kps = self._lbs[idx]
        if self.augment is not None and self.augment.enabled:
            img, kps = augment_pose_sample(
                img,
                kps,
                cfg=self.augment,
                symmetry_pairs=self.symmetry_pairs,
                rng=self._rng,
            )

        h_out = self.input_hw[0] // self.output_stride
        w_out = self.input_hw[1] // self.output_stride
        hm = np.zeros((self.num_keypoints, h_out, w_out), dtype=np.float32)
        if kps.shape[0] > 0:
            best_i = int(np.argmax((kps[:, :, 2] > 0).sum(axis=1)))
            inst = kps[best_i]
            for ki in range(self.num_keypoints):
                if inst[ki, 2] <= 0:
                    continue
                gx = float(inst[ki, 0]) / float(self.output_stride) - 0.5
                gy = float(inst[ki, 1]) / float(self.output_stride) - 0.5
                draw_gaussian_2d(hm[ki], gx, gy, self.sigma)
        return (
            torch.from_numpy(normalize_rgb_to_chw(img)),
            torch.from_numpy(hm),
        )


def train_and_eval_sleap_single(
    train_samples: Sequence[PoseSample],
    val_samples: Sequence[PoseSample],
    schema: PoseSchema,
    *,
    input_size: Tuple[int, int] = (256, 256),
    epochs: int = 25,
    batch_size: int = 16,
    lr: float = 1e-3,
    base_filters: int = 24,
    device_name: str = "auto",
    seed: int = 42,
    score_threshold: float = 0.25,
) -> Dict[str, Any]:
    """Train and benchmark a faithful SLEAP Single-Animal UNet (stride-2 MSE heatmaps)."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))

    kp_names = tuple(schema.keypoints)
    kp_to_idx = {n: i for i, n in enumerate(kp_names)}
    sym_idx = [
        (kp_to_idx[a], kp_to_idx[b])
        for a, b in (schema.symmetry_pairs or PoseSchema.infer_symmetry_pairs(kp_names))
        if a in kp_to_idx and b in kp_to_idx
    ]
    device = resolve_torch_device(device_name)

    t0 = time.perf_counter()
    model = SleapUNet(
        len(kp_names), base_filters=int(base_filters), output_stride=2
    ).to(device)
    ds_tr = _SleapSingleDataset(
        train_samples,
        num_keypoints=len(kp_names),
        input_hw=input_size,
        output_stride=2,
        sigma=2.5,
        symmetry_pairs=sym_idx,
        augment=PoseAugmentConfig(),
        seed=seed,
    )
    loader = DataLoader(
        ds_tr,
        batch_size=max(1, min(int(batch_size), len(ds_tr))),
        shuffle=True,
        num_workers=0,
    )
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.05
    )

    for _ep in range(max(1, int(epochs))):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            opt.step()
        sched.step()
    sync_torch_device(device)
    train_seconds = time.perf_counter() - t0

    # Benchmark inference latency at batch=1 and batch=8, and produce PoseDataset on val_samples.
    model.eval()
    val_rgbs = [_read_sample_rgb(s) for s in val_samples]
    empty_kps = np.zeros((0, len(kp_names), 3), dtype=np.float32)

    def _run_val(bs: int) -> Tuple[List[List[PoseInstance]], float]:
        if val_rgbs:
            lb0, _, _ = letterbox_image_and_keypoints(
                val_rgbs[0], empty_kps, input_size
            )
            x0 = torch.from_numpy(normalize_rgb_to_chw(lb0))[None].to(device)
            with torch.inference_mode():
                _ = model(x0)
        sync_torch_device(device)

        preds_all: List[List[PoseInstance]] = []
        t_inf = time.perf_counter()
        with torch.inference_mode():
            for start in range(0, len(val_rgbs), max(1, bs)):
                chunk = val_rgbs[start : start + max(1, bs)]
                xs = []
                metas = []
                for rgb in chunk:
                    lb, _, meta = letterbox_image_and_keypoints(
                        rgb, empty_kps, input_size
                    )
                    xs.append(normalize_rgb_to_chw(lb))
                    metas.append(meta)
                x_t = torch.from_numpy(np.stack(xs, axis=0)).to(device)
                hms = model(x_t).detach().cpu().numpy()
                for bi, meta in enumerate(metas):
                    xy_raw = np.zeros((len(kp_names), 2), dtype=np.float32)
                    scores = np.zeros((len(kp_names),), dtype=np.float32)
                    for ki in range(len(kp_names)):
                        px, py, sc = _subpixel_peak_from_hm(hms[bi, ki], stride=2.0)
                        xy_raw[ki, 0] = px
                        xy_raw[ki, 1] = py
                        scores[ki] = sc
                    if int((scores >= float(score_threshold)).sum()) == 0:
                        preds_all.append([])
                        continue
                    xy_orig = unletterbox_keypoints(xy_raw, meta)
                    kp_dict = {}
                    valid_sc = []
                    for ki, name in enumerate(kp_names):
                        if float(scores[ki]) >= float(score_threshold):
                            kp_dict[name] = PosePoint(
                                x=float(xy_orig[ki, 0]),
                                y=float(xy_orig[ki, 1]),
                                score=float(scores[ki]),
                                visibility=int(KeypointVisibility.VISIBLE),
                            )
                            valid_sc.append(float(scores[ki]))
                    if kp_dict:
                        preds_all.append(
                            [
                                PoseInstance(
                                    instance_name="mouse_1",
                                    keypoints=kp_dict,
                                    track_id=1,
                                    score=float(np.mean(valid_sc)),
                                    is_predicted=True,
                                )
                            ]
                        )
                    else:
                        preds_all.append([])
        sync_torch_device(device)
        elapsed = max(1e-9, time.perf_counter() - t_inf)
        return preds_all, elapsed

    preds_b1, sec_b1 = _run_val(1)
    _preds_b8, sec_b8 = _run_val(8)

    frames = [
        PoseFrame(
            frame_index=int(s.frame_index),
            instances=insts,
            image_path=s.image_path.name if s.image_path else "",
            image_width=int(rgb.shape[1]),
            image_height=int(rgb.shape[0]),
        )
        for s, insts, rgb in zip(val_samples, preds_b1, val_rgbs)
    ]
    pred_ds = PoseDataset(
        frames=frames,
        keypoints=list(kp_names),
        edges=list(schema.base_edges()),
        symmetry_pairs=list(schema.symmetry_pairs),
        multi_animal=False,
        source_format="sleap_unet_baseline",
    )
    n_val = max(1, len(val_samples))
    n_params = model.count_parameters()
    return {
        "name": f"SLEAP-UNet (f={base_filters}, stride=2)",
        "pred_dataset": pred_ds,
        "train_seconds": float(train_seconds),
        "num_parameters": int(n_params),
        "model_size_mb": float(n_params * 4) / (1024.0 * 1024.0),
        "ms_per_frame_b1": float(1000.0 * sec_b1 / n_val),
        "fps_b1": float(n_val / sec_b1),
        "ms_per_frame_b8": float(1000.0 * sec_b8 / n_val),
        "fps_b8": float(n_val / sec_b8),
    }


def _crop_centered_patch(
    img_rgb: np.ndarray,
    cx: float,
    cy: float,
    crop_size: int,
) -> Tuple[np.ndarray, float, float]:
    """Extract a zero/border-padded square crop centered at ``(cx, cy)``."""
    h, w = int(img_rgb.shape[0]), int(img_rgb.shape[1])
    half = crop_size // 2
    x0 = int(round(cx)) - half
    y0 = int(round(cy)) - half
    x1 = x0 + crop_size
    y1 = y0 + crop_size

    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - w)
    pad_b = max(0, y1 - h)
    if pad_l or pad_t or pad_r or pad_b:
        padded = cv2.copyMakeBorder(
            img_rgb, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_REFLECT_101
        )
    else:
        padded = img_rgb
    sx0 = x0 + pad_l
    sy0 = y0 + pad_t
    crop = padded[sy0 : sy0 + crop_size, sx0 : sx0 + crop_size]
    return crop, float(x0), float(y0)


class _SleapCentroidDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[PoseSample],
        *,
        input_hw: Tuple[int, int],
        output_stride: int,
        sigma: float,
        symmetry_pairs: Sequence[Tuple[int, int]],
        augment: Optional[PoseAugmentConfig],
        seed: int = 42,
    ) -> None:
        self.samples = list(samples)
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.output_stride = int(output_stride)
        self.sigma = float(sigma)
        self.symmetry_pairs = tuple(symmetry_pairs)
        self.augment = augment
        self._lbs = [
            letterbox_image_and_keypoints(
                _read_sample_rgb(s), s.keypoints_xyv, self.input_hw
            )[:2]
            for s in self.samples
        ]
        self._rng = np.random.default_rng(int(seed))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img, kps = self._lbs[idx]
        if self.augment is not None and self.augment.enabled:
            img, kps = augment_pose_sample(
                img,
                kps,
                cfg=self.augment,
                symmetry_pairs=self.symmetry_pairs,
                rng=self._rng,
            )
        h_out = self.input_hw[0] // self.output_stride
        w_out = self.input_hw[1] // self.output_stride
        hm = np.zeros((1, h_out, w_out), dtype=np.float32)
        for i in range(kps.shape[0]):
            valid = kps[i, :, 2] > 0
            if not np.any(valid):
                continue
            xs = kps[i, valid, 0]
            ys = kps[i, valid, 1]
            cx = 0.5 * (float(xs.min()) + float(xs.max()))
            cy = 0.5 * (float(ys.min()) + float(ys.max()))
            draw_gaussian_2d(
                hm[0],
                cx / float(self.output_stride) - 0.5,
                cy / float(self.output_stride) - 0.5,
                self.sigma,
            )
        return torch.from_numpy(normalize_rgb_to_chw(img)), torch.from_numpy(hm)


class _SleapCenteredInstanceDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[PoseSample],
        *,
        num_keypoints: int,
        crop_size: int = 128,
        crop_window_px: Optional[int] = None,
        output_stride: int = 2,
        sigma: float = 2.5,
        symmetry_pairs: Sequence[Tuple[int, int]] = (),
        seed: int = 42,
    ) -> None:
        self.num_keypoints = int(num_keypoints)
        self.crop_size = int(crop_size)
        self.crop_window_px = int(crop_window_px or crop_size)
        self.crop_scale = float(self.crop_size) / float(max(1, self.crop_window_px))
        self.output_stride = int(output_stride)
        self.sigma = float(sigma)
        self.symmetry_pairs = tuple(symmetry_pairs)
        self._rng = np.random.default_rng(int(seed))
        self._aug = PoseAugmentConfig(
            rotation_deg=180.0,
            scale_range=(0.88, 1.12),
            translate_frac=0.05,
            cutout_prob=0.15,
        )
        # Flatten every animal instance into a centered crop example (auto-scaled to crop_size).
        self._items: List[Tuple[np.ndarray, np.ndarray]] = []
        for s in samples:
            if s.keypoints_xyv.shape[0] == 0:
                continue
            rgb = _read_sample_rgb(s)
            for i in range(s.keypoints_xyv.shape[0]):
                inst = s.keypoints_xyv[i]
                valid = inst[:, 2] > 0
                if not np.any(valid):
                    continue
                cx = 0.5 * (float(inst[valid, 0].min()) + float(inst[valid, 0].max()))
                cy = 0.5 * (float(inst[valid, 1].min()) + float(inst[valid, 1].max()))
                crop, x0, y0 = _crop_centered_patch(rgb, cx, cy, self.crop_window_px)
                if self.crop_window_px != self.crop_size:
                    crop = cv2.resize(
                        crop,
                        (self.crop_size, self.crop_size),
                        interpolation=cv2.INTER_AREA
                        if self.crop_scale < 1.0
                        else cv2.INTER_LINEAR,
                    )
                local = inst.copy()
                local[valid, 0] = (local[valid, 0] - x0) * self.crop_scale
                local[valid, 1] = (local[valid, 1] - y0) * self.crop_scale
                self._items.append((crop, local[None, :, :]))

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        crop, kps = self._items[idx]
        crop_aug, kps_aug = augment_pose_sample(
            crop,
            kps,
            cfg=self._aug,
            symmetry_pairs=self.symmetry_pairs,
            rng=self._rng,
        )
        h_out = self.crop_size // self.output_stride
        w_out = self.crop_size // self.output_stride
        hm = np.zeros((self.num_keypoints, h_out, w_out), dtype=np.float32)
        inst = kps_aug[0]
        for ki in range(self.num_keypoints):
            if inst[ki, 2] <= 0:
                continue
            gx = float(inst[ki, 0]) / float(self.output_stride) - 0.5
            gy = float(inst[ki, 1]) / float(self.output_stride) - 0.5
            draw_gaussian_2d(hm[ki], gx, gy, self.sigma)
        return torch.from_numpy(normalize_rgb_to_chw(crop_aug)), torch.from_numpy(hm)


def train_and_eval_sleap_topdown(
    train_samples: Sequence[PoseSample],
    val_samples: Sequence[PoseSample],
    schema: PoseSchema,
    *,
    input_size: Tuple[int, int] = (256, 256),
    crop_size: int = 128,
    epochs: int = 25,
    batch_size: int = 16,
    lr: float = 1e-3,
    base_filters: int = 24,
    device_name: str = "auto",
    seed: int = 42,
    centroid_threshold: float = 0.30,
    kp_threshold: float = 0.20,
) -> Dict[str, Any]:
    """Train & benchmark SLEAP's default 2-stage Top-Down pipeline (Centroid + Centered-Instance UNets)."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))

    kp_names = tuple(schema.keypoints)
    kp_to_idx = {n: i for i, n in enumerate(kp_names)}
    sym_idx = [
        (kp_to_idx[a], kp_to_idx[b])
        for a, b in (schema.symmetry_pairs or PoseSchema.infer_symmetry_pairs(kp_names))
        if a in kp_to_idx and b in kp_to_idx
    ]
    device = resolve_torch_device(device_name)

    t0 = time.perf_counter()
    # Stage 1: Centroid UNet (stride 4)
    centroid_net = SleapUNet(1, base_filters=int(base_filters), output_stride=4).to(
        device
    )
    ds_c = _SleapCentroidDataset(
        train_samples,
        input_hw=input_size,
        output_stride=4,
        sigma=2.0,
        symmetry_pairs=sym_idx,
        augment=PoseAugmentConfig(),
        seed=seed,
    )
    loader_c = DataLoader(
        ds_c,
        batch_size=max(1, min(int(batch_size), len(ds_c))),
        shuffle=True,
        num_workers=0,
    )
    opt_c = torch.optim.Adam(centroid_net.parameters(), lr=float(lr))
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_c, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.05
    )
    for _ep in range(max(1, int(epochs))):
        centroid_net.train()
        for xb, yb in loader_c:
            xb, yb = xb.to(device), yb.to(device)
            opt_c.zero_grad(set_to_none=True)
            loss = F.mse_loss(centroid_net(xb), yb)
            loss.backward()
            opt_c.step()
        sched_c.step()

    # Infer fair SLEAP crop window from 95th-percentile animal extent so large-resolution
    # animals (e.g. 220px mice in 1024x570 frames) are never clipped by a fixed 128px crop.
    extents: List[float] = []
    for s in train_samples:
        for i in range(s.keypoints_xyv.shape[0]):
            valid = s.keypoints_xyv[i, :, 2] > 0
            if int(np.count_nonzero(valid)) >= 2:
                bw = float(
                    s.keypoints_xyv[i, valid, 0].max()
                    - s.keypoints_xyv[i, valid, 0].min()
                )
                bh = float(
                    s.keypoints_xyv[i, valid, 1].max()
                    - s.keypoints_xyv[i, valid, 1].min()
                )
                extents.append(max(bw, bh))
    p95_extent = float(np.percentile(extents, 95.0)) if extents else float(crop_size)
    crop_window_px = max(
        int(crop_size), int(math.ceil((1.35 * p95_extent) / 16.0)) * 16
    )
    crop_scale = float(crop_size) / float(max(1, crop_window_px))
    inv_crop_scale = 1.0 / max(crop_scale, 1e-6)
    center_nms_px = max(12.0, min(32.0, 0.14 * p95_extent))

    # Stage 2: Centered-Instance UNet (stride 2 on crop_size x crop_size)
    inst_net = SleapUNet(
        len(kp_names), base_filters=int(base_filters), output_stride=2
    ).to(device)
    ds_i = _SleapCenteredInstanceDataset(
        train_samples,
        num_keypoints=len(kp_names),
        crop_size=int(crop_size),
        crop_window_px=crop_window_px,
        output_stride=2,
        sigma=2.5,
        symmetry_pairs=sym_idx,
        seed=seed + 17,
    )
    loader_i = DataLoader(
        ds_i,
        batch_size=max(1, min(int(batch_size), max(1, len(ds_i)))),
        shuffle=True,
        num_workers=0,
    )
    opt_i = torch.optim.Adam(inst_net.parameters(), lr=float(lr))
    sched_i = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_i, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.05
    )
    for _ep in range(max(1, int(epochs))):
        inst_net.train()
        for xb, yb in loader_i:
            xb, yb = xb.to(device), yb.to(device)
            opt_i.zero_grad(set_to_none=True)
            loss = F.mse_loss(inst_net(xb), yb)
            loss.backward()
            opt_i.step()
        sched_i.step()

    sync_torch_device(device)
    train_seconds = time.perf_counter() - t0

    centroid_net.eval()
    inst_net.eval()
    val_rgbs = [_read_sample_rgb(s) for s in val_samples]
    empty_kps = np.zeros((0, len(kp_names), 3), dtype=np.float32)

    def _run_val(bs: int) -> Tuple[List[List[PoseInstance]], float]:
        if val_rgbs:
            lb0, _, _ = letterbox_image_and_keypoints(
                val_rgbs[0], empty_kps, input_size
            )
            with torch.inference_mode():
                _ = centroid_net(
                    torch.from_numpy(normalize_rgb_to_chw(lb0))[None].to(device)
                )
                _ = inst_net(
                    torch.zeros((1, 3, int(crop_size), int(crop_size)), device=device)
                )
        sync_torch_device(device)

        preds_all: List[List[PoseInstance]] = []
        t_inf = time.perf_counter()
        with torch.inference_mode():
            for start in range(0, len(val_rgbs), max(1, bs)):
                chunk = val_rgbs[start : start + max(1, bs)]
                xs = []
                metas = []
                for rgb in chunk:
                    lb, _, meta = letterbox_image_and_keypoints(
                        rgb, empty_kps, input_size
                    )
                    xs.append(normalize_rgb_to_chw(lb))
                    metas.append(meta)
                c_t = centroid_net(torch.from_numpy(np.stack(xs, axis=0)).to(device))
                c_max = F.max_pool2d(c_t, kernel_size=3, stride=1, padding=1)
                c_peaks = (
                    (c_t * (c_t == c_max).to(c_t.dtype))[:, 0].detach().cpu().numpy()
                )

                for bi, (rgb, meta) in enumerate(zip(chunk, metas)):
                    cmap = c_peaks[bi]
                    ys, xs_p = (cmap >= float(centroid_threshold)).nonzero()
                    if len(ys) == 0:
                        preds_all.append([])
                        continue
                    order = sorted(
                        range(len(ys)),
                        key=lambda i: float(cmap[ys[i], xs_p[i]]),
                        reverse=True,
                    )
                    centers_orig: List[Tuple[float, float, float]] = []
                    for oi in order:
                        if len(centers_orig) >= 12:
                            break
                        gx = float(xs_p[oi])
                        gy = float(ys[oi])
                        sc = float(cmap[int(gy), int(gx)])
                        c_lb = np.array(
                            [[(gx + 0.5) * 4.0, (gy + 0.5) * 4.0]], dtype=np.float32
                        )
                        c_orig = unletterbox_keypoints(c_lb, meta)[0]
                        cx_o, cy_o = float(c_orig[0]), float(c_orig[1])
                        if any(
                            math.hypot(cx_o - px, cy_o - py) < center_nms_px
                            for px, py, _ in centers_orig
                        ):
                            continue
                        centers_orig.append((cx_o, cy_o, sc))

                    if not centers_orig:
                        preds_all.append([])
                        continue

                    crops_np = []
                    crop_origins = []
                    for cx_o, cy_o, _sc in centers_orig:
                        crop, x0, y0 = _crop_centered_patch(
                            rgb, cx_o, cy_o, crop_window_px
                        )
                        if crop_window_px != int(crop_size):
                            crop = cv2.resize(
                                crop,
                                (int(crop_size), int(crop_size)),
                                interpolation=cv2.INTER_AREA
                                if crop_scale < 1.0
                                else cv2.INTER_LINEAR,
                            )
                        crops_np.append(normalize_rgb_to_chw(crop))
                        crop_origins.append((x0, y0))

                    # Stage 2: run centered-instance UNet on all detected animal crops.
                    k_hms = (
                        inst_net(
                            torch.from_numpy(np.stack(crops_np, axis=0)).to(device)
                        )
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    frame_insts: List[PoseInstance] = []
                    for ci, ((_cx, _cy, c_sc), (x0, y0)) in enumerate(
                        zip(centers_orig, crop_origins)
                    ):
                        kp_dict: Dict[str, PosePoint] = {}
                        for ki, name in enumerate(kp_names):
                            lx, ly, ksc = _subpixel_peak_from_hm(
                                k_hms[ci, ki], stride=2.0
                            )
                            if ksc >= float(kp_threshold):
                                kp_dict[name] = PosePoint(
                                    x=float(lx * inv_crop_scale + x0),
                                    y=float(ly * inv_crop_scale + y0),
                                    score=float(ksc),
                                    visibility=int(KeypointVisibility.VISIBLE),
                                )
                        if kp_dict:
                            frame_insts.append(
                                PoseInstance(
                                    instance_name=f"mouse_{ci + 1}",
                                    keypoints=kp_dict,
                                    track_id=ci + 1,
                                    score=float(c_sc),
                                    is_predicted=True,
                                )
                            )
                    preds_all.append(frame_insts)
        sync_torch_device(device)
        elapsed = max(1e-9, time.perf_counter() - t_inf)
        return preds_all, elapsed

    preds_b1, sec_b1 = _run_val(1)
    _preds_b8, sec_b8 = _run_val(8)

    frames = [
        PoseFrame(
            frame_index=int(s.frame_index),
            instances=insts,
            image_path=s.image_path.name if s.image_path else "",
            image_width=int(rgb.shape[1]),
            image_height=int(rgb.shape[0]),
        )
        for s, insts, rgb in zip(val_samples, preds_b1, val_rgbs)
    ]
    pred_ds = PoseDataset(
        frames=frames,
        keypoints=list(kp_names),
        edges=list(schema.base_edges()),
        symmetry_pairs=list(schema.symmetry_pairs),
        multi_animal=True,
        source_format="sleap_topdown_baseline",
    )
    n_val = max(1, len(val_samples))
    n_params = centroid_net.count_parameters() + inst_net.count_parameters()
    return {
        "name": f"SLEAP-TopDown-UNet (2-stage, f={base_filters})",
        "pred_dataset": pred_ds,
        "train_seconds": float(train_seconds),
        "num_parameters": int(n_params),
        "model_size_mb": float(n_params * 4) / (1024.0 * 1024.0),
        "ms_per_frame_b1": float(1000.0 * sec_b1 / n_val),
        "fps_b1": float(n_val / sec_b1),
        "ms_per_frame_b8": float(1000.0 * sec_b8 / n_val),
        "fps_b8": float(n_val / sec_b8),
    }
