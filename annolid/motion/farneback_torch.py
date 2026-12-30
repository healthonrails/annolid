"""
Minimal PyTorch Farneback optical flow (CPU/GPU) with optional OpenCV fallback.
- farneback_prepare_gaussian: matches OpenCV FarnebackPrepareGaussian (moment matrix + Cholesky inverse)
- farneback_polyexp: matches OpenCV FarnebackPolyExp structure (even/odd vertical + horizontal)
- farneback_update_matrices: includes OpenCV-exact border attenuation behavior
- _box_blur5: matches OpenCV FarnebackUpdateFlow_Blur blur stage (running sums, float64 accumulators)
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading
import warnings
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from annolid.motion.optical_flow import to_grayscale
from annolid.utils.devices import clear_device_cache
from annolid.utils.logger import logger

_MAX_CACHE_ENTRIES = 64
_OPENCV_FARNEBACK_MIN_PYR_SIZE = 32
_CACHE_LOCK = threading.RLock()
_CPU_THREADS_LOCK = threading.Lock()


def _cache_put(cache: OrderedDict, key, value) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > _MAX_CACHE_ENTRIES:
        cache.popitem(last=False)


def _to_gray_f32(img: np.ndarray) -> np.ndarray:
    """
    Convert input image to contiguous single-channel float32 (OpenCV-compatible).
    Handles 2D, (H,W,1), (H,W,3) BGR, and (H,W,4) BGRA without float64 temporaries.
    """
    return to_grayscale(img, dtype=np.float32)


def _torch_gray(x: np.ndarray, device: torch.device) -> torch.Tensor:
    """(H,W) float32 numpy -> (1,1,H,W) float32 tensor."""
    t = torch.from_numpy(x).to(device=device, dtype=torch.float32)
    if t.ndim != 2:
        raise ValueError("Expected (H,W) gray image.")
    return t.unsqueeze(0).unsqueeze(0)


def _torch_gray_pair(x: np.ndarray, device: torch.device) -> torch.Tensor:
    """(2,H,W) float32 numpy -> (2,1,H,W) float32 tensor."""
    t = torch.from_numpy(x).to(device=device, dtype=torch.float32)
    if t.ndim != 3 or t.shape[0] != 2:
        raise ValueError("Expected paired gray images with shape (2,H,W).")
    return t.unsqueeze(1)


def _acc_dtype_for_device(device: torch.device) -> torch.dtype:
    """
    Preserve float64 accumulation for CPU OpenCV parity. Accelerators use
    float32 because consumer GPUs have poor float64 throughput and MPS does not
    support it consistently.
    """
    return torch.float64 if device.type == "cpu" else torch.float32


_BORDER_SCALE_CACHE: OrderedDict[tuple[str, int, int, int], torch.Tensor] = (
    OrderedDict()
)
_BORDER_SCALE_SQ_CACHE: OrderedDict[tuple[str, int, int, int], torch.Tensor] = (
    OrderedDict()
)
_BASE_COORDS_CACHE: OrderedDict[
    tuple[str, int, int, int], tuple[torch.Tensor, torch.Tensor]
] = OrderedDict()
_GAUSS_BLUR_KERNEL_CACHE: OrderedDict[
    tuple[str, int, int, torch.dtype], tuple[torch.Tensor, torch.Tensor]
] = OrderedDict()
_WARMED_MPS_DEVICES: set[tuple[str, int]] = set()
_LOGGED_DEVICE_FALLBACKS: set[tuple[str, str]] = set()
_LOGGED_ACTIVE_DEVICES: set[str] = set()


def _device_key(device: torch.device) -> tuple[str, int]:
    return (device.type, device.index if device.index is not None else -1)


def clear_farneback_torch_caches(
    device: Optional[str | torch.device] = None,
) -> None:
    """Evict cached Torch Farneback tensors globally or for a single device."""
    target_key: Optional[tuple[str, int]] = None
    match_any_index = False
    if device is not None:
        dev = device if isinstance(device, torch.device) else torch.device(str(device))
        target_key = _device_key(dev)
        match_any_index = dev.index is None

    caches = (
        _BORDER_SCALE_CACHE,
        _BORDER_SCALE_SQ_CACHE,
        _BASE_COORDS_CACHE,
        _GAUSS_KERNEL_CACHE,
        _GAUSS_BLUR_KERNEL_CACHE,
    )
    with _CACHE_LOCK:
        if target_key is None:
            for cache in caches:
                cache.clear()
            _WARMED_MPS_DEVICES.clear()
        else:
            for cache in caches:
                if match_any_index:
                    stale_keys = [
                        key for key in cache.keys() if key[0] == target_key[0]
                    ]
                else:
                    stale_keys = [key for key in cache.keys() if key[:2] == target_key]
                for key in stale_keys:
                    cache.pop(key, None)
            if match_any_index:
                stale_warm = {k for k in _WARMED_MPS_DEVICES if k[0] == target_key[0]}
                _WARMED_MPS_DEVICES.difference_update(stale_warm)
            else:
                _WARMED_MPS_DEVICES.discard(target_key)


def resolve_torch_optical_flow_device(device: Optional[str] = None) -> torch.device:
    """Resolve an available Torch device, preferring CUDA, then MPS, then CPU."""
    from annolid.utils.devices import resolve_torch_device

    requested_value = str(device).strip() if device is not None else ""
    requested = (
        None
        if not requested_value or requested_value.lower() == "auto"
        else torch.device(requested_value)
    )
    resolved = resolve_torch_device(
        requested, fallback_to_auto=True, torch_module=torch
    )
    if requested is not None and resolved != requested:
        key = (str(requested), str(resolved))
        should_log = False
        with _CACHE_LOCK:
            if key not in _LOGGED_DEVICE_FALLBACKS:
                _LOGGED_DEVICE_FALLBACKS.add(key)
                should_log = True
        if should_log:
            logger.warning(
                "Torch optical-flow device %s is unavailable; using %s.",
                requested,
                resolved,
            )
    return resolved


def _mps_synchronize() -> None:
    mps_mod = getattr(torch, "mps", None)
    if mps_mod is not None and hasattr(mps_mod, "synchronize"):
        mps_mod.synchronize()


def _to_device_safe(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type != "mps":
        return x.to(device=device)
    x = x.contiguous()
    dst = torch.empty_like(x, device=device)
    dst.copy_(x, non_blocking=False)
    _mps_synchronize()
    return dst


def _get_border_scale_numpy(H: int, W: int) -> np.ndarray:
    BORDER = 5
    border = np.array([0.14, 0.14, 0.4472, 0.4472, 0.4472], dtype=np.float32)
    xs_i = np.arange(W, dtype=np.int64)
    ys_i = np.arange(H, dtype=np.int64)

    fx = np.ones((W,), dtype=np.float32)
    fy = np.ones((H,), dtype=np.float32)

    mxL = xs_i < BORDER
    if np.any(mxL):
        fx[mxL] *= border[xs_i[mxL]]
    mxR = xs_i >= (W - BORDER)
    if np.any(mxR):
        fx[mxR] *= border[np.clip(W - xs_i[mxR] - 1, 0, BORDER - 1)]

    myT = ys_i < BORDER
    if np.any(myT):
        fy[myT] *= border[ys_i[myT]]
    myB = ys_i >= (H - BORDER)
    if np.any(myB):
        fy[myB] *= border[np.clip(H - ys_i[myB] - 1, 0, BORDER - 1)]

    return (fy.reshape(H, 1) * fx.reshape(1, W)).astype(np.float32)


def _get_border_scale(H: int, W: int, device: torch.device) -> torch.Tensor:
    key = (*_device_key(device), H, W)
    with _CACHE_LOCK:
        scale = _BORDER_SCALE_CACHE.get(key)
        if scale is not None:
            _BORDER_SCALE_CACHE.move_to_end(key)
            return scale

    BORDER = 5
    if device.type == "mps":
        scale_np = _get_border_scale_numpy(H, W)
        scale = torch.from_numpy(scale_np).to(device=device)
        with _CACHE_LOCK:
            _cache_put(_BORDER_SCALE_CACHE, key, scale)
        return scale

    border = torch.tensor(
        [0.14, 0.14, 0.4472, 0.4472, 0.4472], device=device, dtype=torch.float32
    )

    xs_i = torch.arange(W, device=device, dtype=torch.int64)
    ys_i = torch.arange(H, device=device, dtype=torch.int64)

    fx = torch.ones((W,), device=device, dtype=torch.float32)
    fy = torch.ones((H,), device=device, dtype=torch.float32)

    mxL = xs_i < BORDER
    if mxL.any():
        fx[mxL] *= border[xs_i[mxL]]
    mxR = xs_i >= (W - BORDER)
    if mxR.any():
        fx[mxR] *= border[(W - xs_i[mxR] - 1).clamp(min=0, max=BORDER - 1)]

    myT = ys_i < BORDER
    if myT.any():
        fy[myT] *= border[ys_i[myT]]
    myB = ys_i >= (H - BORDER)
    if myB.any():
        fy[myB] *= border[(H - ys_i[myB] - 1).clamp(min=0, max=BORDER - 1)]

    scale = (fy.view(H, 1) * fx.view(1, W)).contiguous()
    with _CACHE_LOCK:
        _cache_put(_BORDER_SCALE_CACHE, key, scale)
    return scale


def _get_border_scale_sq(H: int, W: int, device: torch.device) -> torch.Tensor:
    """Return cached `(H, W, 1)` squared border attenuation map for quadratic `matM`."""
    key = (*_device_key(device), H, W)
    with _CACHE_LOCK:
        scale_sq = _BORDER_SCALE_SQ_CACHE.get(key)
        if scale_sq is not None:
            _BORDER_SCALE_SQ_CACHE.move_to_end(key)
            return scale_sq
    scale = _get_border_scale(H, W, device)
    scale_sq = (scale * scale).unsqueeze(-1).contiguous()
    with _CACHE_LOCK:
        _cache_put(_BORDER_SCALE_SQ_CACHE, key, scale_sq)
    return scale_sq


def _get_base_coords(
    H: int, W: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (*_device_key(device), H, W)
    with _CACHE_LOCK:
        coords = _BASE_COORDS_CACHE.get(key)
        if coords is not None:
            _BASE_COORDS_CACHE.move_to_end(key)
            return coords

    ys = torch.arange(H, device=device, dtype=torch.float32)
    xs = torch.arange(W, device=device, dtype=torch.float32)
    coords = (ys, xs)
    with _CACHE_LOCK:
        _cache_put(_BASE_COORDS_CACHE, key, coords)
    return coords


@dataclass(frozen=True)
class FarnebackGaussKernels:
    n: int
    sigma: float
    g: torch.Tensor  # (2n+1) for offsets [-n..n], indexed by offset+n
    xg: torch.Tensor  # (2n+1)
    xxg: torch.Tensor  # (2n+1)
    ig11: float
    ig03: float
    ig33: float
    ig55: float
    kv_f32: torch.Tensor  # (3,1,2n+1,1)
    kh_f32: torch.Tensor  # (6,3,1,2n+1)
    kv_f64: Optional[torch.Tensor]
    kh_f64: Optional[torch.Tensor]
    kh0_f32: torch.Tensor  # (3,1,1,2n+1) -> [g, xg, xxg] for row ch0
    kh1_f32: torch.Tensor  # (2,1,1,2n+1) -> [g, xg] for row ch1
    kh2_f32: torch.Tensor  # (1,1,1,2n+1) -> [g] for row ch2
    kh0_f64: Optional[torch.Tensor]
    kh1_f64: Optional[torch.Tensor]
    kh2_f64: Optional[torch.Tensor]


# ---------------------------
# OpenCV-parity core
# ---------------------------

_GAUSS_KERNEL_CACHE: OrderedDict[tuple[str, int, int, float], FarnebackGaussKernels] = (
    OrderedDict()
)


def farneback_prepare_gaussian(
    n: int, sigma: float, device: torch.device
) -> FarnebackGaussKernels:
    """
    Matches OpenCV FarnebackPrepareGaussian (optflowgf.cpp):
    - build g/xg/xxg over [-n..n]
    - build moment sums analytically via separable 1D moments
    - invert analytically using the matrix's block structure (avoids LAPACK/Accelerate)
    """
    n = int(n)
    if n < 1:
        raise ValueError(f"poly_n must be >= 1, got {n}")
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma < 1e-7:
        sigma = float(n) * 0.3

    cache_key = (*_device_key(device), n, sigma)
    with _CACHE_LOCK:
        cached = _GAUSS_KERNEL_CACHE.get(cache_key)
        if cached is not None:
            _GAUSS_KERNEL_CACHE.move_to_end(cache_key)
            return cached

    xs = np.arange(-n, n + 1, dtype=np.float64)
    g = np.exp(-(xs * xs) / (2.0 * sigma * sigma)).astype(np.float64)
    g /= g.sum()
    xg = (xs * g).astype(np.float64)
    xxg = (xs * xs * g).astype(np.float64)

    # OpenCV builds a structured 6x6 moment matrix G but only four unique sums
    # are needed (which factorize into 1D moments because w(x,y) = g(x) * g(y)).
    m0 = float(g.sum())
    m2 = float((g * xs * xs).sum())
    m4 = float((g * (xs**4)).sum())
    A = m0 * m0
    B = m0 * m2
    C = m0 * m4
    D = m2 * m2

    det2 = A * (C + D) - 2.0 * (B * B)
    if B <= 1e-18 or D <= 1e-18 or abs(C - D) <= 1e-18 or abs(det2) <= 1e-18:
        raise ValueError(
            f"poly_sigma={sigma} is too small for poly_n={n} (degenerate Gaussian moment matrix)"
        )

    # Indices 1 and 2 are independent 1x1 blocks (value B), and index 5 is an
    # independent 1x1 block (value D).
    ig11 = 1.0 / B
    ig55 = 1.0 / D

    # For the (0,3,4) 3x3 block:
    #   [[A, B, B],
    #    [B, C, D],
    #    [B, D, C]]
    # In a symmetric/antisymmetric basis it becomes (C-D) ⊕ [[A, √2 B],[√2 B, C+D]].
    ig03 = -B / det2
    ig33 = 0.5 * (A / det2 + 1.0 / (C - D))

    g_cpu = torch.from_numpy(g.astype(np.float32))
    xg_cpu = torch.from_numpy(xg.astype(np.float32))
    xxg_cpu = torch.from_numpy(xxg.astype(np.float32))

    klen = 2 * n + 1
    kv_cpu = torch.stack([g_cpu, xg_cpu, xxg_cpu], dim=0).view(3, 1, klen, 1)
    kh_cpu = torch.zeros((6, 3, 1, klen), dtype=torch.float32)
    kh_cpu[0, 0, 0, :] = g_cpu
    kh_cpu[1, 0, 0, :] = xg_cpu
    kh_cpu[2, 1, 0, :] = g_cpu
    kh_cpu[3, 0, 0, :] = xxg_cpu
    kh_cpu[4, 2, 0, :] = g_cpu
    kh_cpu[5, 1, 0, :] = xg_cpu

    # Sparse per-channel 1D horizontal kernels (3x fewer FLOPs than dense 6x3 conv).
    kh0_cpu = torch.stack([g_cpu, xg_cpu, xxg_cpu], dim=0).view(3, 1, 1, klen)
    kh1_cpu = torch.stack([g_cpu, xg_cpu], dim=0).view(2, 1, 1, klen)
    kh2_cpu = g_cpu.view(1, 1, 1, klen)

    g_t = _to_device_safe(g_cpu, device)
    xg_t = _to_device_safe(xg_cpu, device)
    xxg_t = _to_device_safe(xxg_cpu, device)
    kv_f32 = _to_device_safe(kv_cpu, device)
    kh_f32 = _to_device_safe(kh_cpu, device)
    kh0_f32 = _to_device_safe(kh0_cpu, device)
    kh1_f32 = _to_device_safe(kh1_cpu, device)
    kh2_f32 = _to_device_safe(kh2_cpu, device)

    kv_f64: Optional[torch.Tensor] = None
    kh_f64: Optional[torch.Tensor] = None
    kh0_f64: Optional[torch.Tensor] = None
    kh1_f64: Optional[torch.Tensor] = None
    kh2_f64: Optional[torch.Tensor] = None
    if _acc_dtype_for_device(device) == torch.float64:
        kv_f64 = kv_f32.to(torch.float64)
        kh_f64 = kh_f32.to(torch.float64)
        kh0_f64 = kh0_f32.to(torch.float64)
        kh1_f64 = kh1_f32.to(torch.float64)
        kh2_f64 = kh2_f32.to(torch.float64)

    kernels = FarnebackGaussKernels(
        n=n,
        sigma=float(sigma),
        g=g_t,
        xg=xg_t,
        xxg=xxg_t,
        ig11=ig11,
        ig03=ig03,
        ig33=ig33,
        ig55=ig55,
        kv_f32=kv_f32,
        kh_f32=kh_f32,
        kv_f64=kv_f64,
        kh_f64=kh_f64,
        kh0_f32=kh0_f32,
        kh1_f32=kh1_f32,
        kh2_f32=kh2_f32,
        kh0_f64=kh0_f64,
        kh1_f64=kh1_f64,
        kh2_f64=kh2_f64,
    )
    with _CACHE_LOCK:
        _cache_put(_GAUSS_KERNEL_CACHE, cache_key, kernels)
    return kernels


def _farneback_polyexp_batched(
    img_b1hw: torch.Tensor, kernels: FarnebackGaussKernels
) -> torch.Tensor:
    """Batched OpenCV-compatible polynomial expansion with shape (B,H,W,5)."""
    if img_b1hw.ndim != 4 or img_b1hw.shape[1] != 1:
        raise ValueError("Expected (B,1,H,W)")
    if img_b1hw.dtype != torch.float32:
        raise ValueError("Expected float32")

    n = kernels.n
    ig11 = kernels.ig11
    ig03 = kernels.ig03
    ig33 = kernels.ig33
    ig55 = kernels.ig55

    batch_size, _, H, W = img_b1hw.shape
    dev = img_b1hw.device
    acc_dtype = _acc_dtype_for_device(dev)

    if acc_dtype == torch.float32:
        src_4d = img_b1hw
        kv = kernels.kv_f32
        kh0 = kernels.kh0_f32
        kh1 = kernels.kh1_f32
        kh2 = kernels.kh2_f32
    else:
        src_4d = img_b1hw.to(dtype=acc_dtype)
        kv = (
            kernels.kv_f64
            if kernels.kv_f64 is not None
            else kernels.kv_f32.to(dtype=acc_dtype)
        )
        kh0 = (
            kernels.kh0_f64
            if kernels.kh0_f64 is not None
            else kernels.kh0_f32.to(dtype=acc_dtype)
        )
        kh1 = (
            kernels.kh1_f64
            if kernels.kh1_f64 is not None
            else kernels.kh1_f32.to(dtype=acc_dtype)
        )
        kh2 = (
            kernels.kh2_f64
            if kernels.kh2_f64 is not None
            else kernels.kh2_f32.to(dtype=acc_dtype)
        )

    # Vertical stage: replicate padding then 1D conv over Y -> (B,3,H,W).
    src_pad_v = F.pad(src_4d, (0, 0, n, n), mode="replicate")
    row = F.conv2d(src_pad_v, kv)

    # Horizontal stage: sparse per-channel 1D convs over X (avoids 12/18 zero slices).
    row_pad = F.pad(row, (n, n, 0, 0), mode="replicate")
    b124 = F.conv2d(row_pad[:, 0:1], kh0)
    b36 = F.conv2d(row_pad[:, 1:2], kh1)
    b5 = F.conv2d(row_pad[:, 2:3], kh2)[:, 0]
    b1, b2, b4 = b124[:, 0], b124[:, 1], b124[:, 2]
    b3, b6 = b36[:, 0], b36[:, 1]

    dst = torch.empty((batch_size, H, W, 5), device=dev, dtype=torch.float32)
    dst[..., 0] = (b3 * ig11).float()
    dst[..., 1] = (b2 * ig11).float()
    dst[..., 2] = (b1 * ig03 + b5 * ig33).float()
    dst[..., 3] = (b1 * ig03 + b4 * ig33).float()
    dst[..., 4] = (b6 * ig55).float()

    return dst.contiguous()


def farneback_polyexp(
    img_1x1hw: torch.Tensor, kernels: FarnebackGaussKernels
) -> torch.Tensor:
    """
    Matches OpenCV FarnebackPolyExp output layout: (H,W,5).
    """
    if img_1x1hw.ndim != 4 or img_1x1hw.shape[0] != 1 or img_1x1hw.shape[1] != 1:
        raise ValueError("Expected (1,1,H,W)")
    if img_1x1hw.dtype != torch.float32:
        raise ValueError("Expected float32")
    return _farneback_polyexp_batched(img_1x1hw, kernels)[0]


def farneback_update_matrices(
    R0_hw5: torch.Tensor, R1_hw5: torch.Tensor, flow_hw2: torch.Tensor
) -> torch.Tensor:
    """
    Builds matM (H,W,5) like OpenCV FarnebackUpdateMatrices.

    Includes OpenCV-exact border attenuation:
        scale = (x<B ? border[x] : 1) * (x>=W-B ? border[W-x-1] : 1) * ...
    """
    R0_hw5, R1_hw5, flow_hw2, H, W = _normalize_flow_hw2(R0_hw5, R1_hw5, flow_hw2)
    device = R0_hw5.device
    if R0_hw5.dtype != torch.float32:
        raise ValueError(f"Expected float32 R0_hw5, got {R0_hw5.dtype}")

    ys_1d, xs_1d = _get_base_coords(H, W, device)
    dx = flow_hw2[..., 0]
    dy = flow_hw2[..., 1]
    fx = xs_1d.view(1, W) + dx
    fy = ys_1d.view(H, 1) + dy

    valid = (fx >= 0) & (fx < W - 1) & (fy >= 0) & (fy < H - 1)
    R1w = _grid_sample_R1(R1_hw5, fx, fy)

    # When OOB, OpenCV uses r2=r3=0, R0 terms for r4/r5, and r6=R0*0.5.
    r2, r3, r4, r5, r6 = R1w.unbind(dim=-1)
    R0_0, R0_1, R0_2, R0_3, R0_4 = R0_hw5.unbind(dim=-1)

    r4 = torch.where(valid, (R0_2 + r4) * 0.5, R0_2)
    r5 = torch.where(valid, (R0_3 + r5) * 0.5, R0_3)
    r6 = torch.where(valid, (R0_4 + r6) * 0.25, R0_4 * 0.5)

    r2 = torch.where(valid, (R0_0 - r2) * 0.5, R0_0 * 0.5)
    r3 = torch.where(valid, (R0_1 - r3) * 0.5, R0_1 * 0.5)

    r2 = r2 + r4 * dy + r6 * dx
    r3 = r3 + r6 * dy + r5 * dx

    matM = torch.stack(
        [
            r4 * r4 + r6 * r6,  # G(1,1)
            (r4 + r5) * r6,  # G(1,2)
            r5 * r5 + r6 * r6,  # G(2,2)
            r4 * r2 + r6 * r3,  # h(1)
            r6 * r2 + r5 * r3,  # h(2)
        ],
        dim=-1,
    )

    # matM is homogeneous quadratic in (r2..r6), so scaling once by scale^2
    # matches OpenCV border attenuation with 1 broadcast multiply instead of 5.
    if H > 0 and W > 0:
        matM = matM * _get_border_scale_sq(H, W, device)
    return matM.contiguous()


def _normalize_flow_hw2(
    R0_hw5: torch.Tensor,
    R1_hw5: torch.Tensor,
    flow_hw2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    H, W, C = R0_hw5.shape
    if C != 5:
        raise ValueError("Expected R0_hw5 with last dim=5")

    # Normalize flow to (H,W,2)
    if flow_hw2.ndim == 4 and flow_hw2.shape[0] == 1:
        flow_hw2 = flow_hw2.squeeze(0)
    if flow_hw2.ndim == 3 and flow_hw2.shape[0] == 2 and flow_hw2.shape[-1] != 2:
        flow_hw2 = flow_hw2.permute(1, 2, 0).contiguous()
    fH, fW = flow_hw2.shape[:2]
    if (H, W) != (fH, fW):
        Hc = min(H, fH)
        Wc = min(W, fW)
        R0_hw5 = R0_hw5[:Hc, :Wc, :]
        R1_hw5 = R1_hw5[:Hc, :Wc, :]
        flow_hw2 = flow_hw2[:Hc, :Wc, :]
        H, W = Hc, Wc
    if flow_hw2.shape != (H, W, 2):
        raise ValueError(
            f"Expected flow shape {(H, W, 2)}, got {tuple(flow_hw2.shape)}"
        )
    return R0_hw5, R1_hw5, flow_hw2, H, W


def _grid_sample_R1(
    R1_hw5: torch.Tensor, fx: torch.Tensor, fy: torch.Tensor
) -> torch.Tensor:
    """Bilinear sampling of R1 via F.grid_sample (works across CPU, CUDA, and MPS)."""
    source_h, source_w = R1_hw5.shape[:2]
    if source_w > 1:
        x_norm = fx * (2.0 / (source_w - 1)) - 1.0
    else:
        x_norm = torch.zeros_like(fx)
    if source_h > 1:
        y_norm = fy * (2.0 / (source_h - 1)) - 1.0
    else:
        y_norm = torch.zeros_like(fy)
    grid = torch.stack((x_norm, y_norm), dim=-1).unsqueeze(0)
    R1_t = R1_hw5.permute(2, 0, 1).unsqueeze(0)
    R1w = F.grid_sample(
        R1_t,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return R1w.squeeze(0).permute(1, 2, 0).contiguous()


def farneback_update_flow_blur(matM_hw5: torch.Tensor) -> torch.Tensor:
    """
    Per-pixel solve (same as OpenCV after blur):
        flow_x = (g11*h2 - g12*h1) / det
        flow_y = (g22*h1 - g12*h2) / det
    """
    g11, g12, g22, h1, h2 = matM_hw5.unbind(dim=-1)
    idet = 1.0 / (g11 * g22 - g12 * g12 + 1e-3)
    fx = (g11 * h2 - g12 * h1) * idet
    fy = (g22 * h1 - g12 * h2) * idet
    return torch.stack([fx, fy], dim=-1).contiguous()


def _vector_norm_chw(flow_chw: torch.Tensor) -> torch.Tensor:
    """
    MPS has had stability issues with torch.linalg; use a float32-safe norm there.
    """
    if flow_chw.device.type == "mps":
        return torch.sqrt((flow_chw * flow_chw).sum(dim=1, keepdim=True))
    return torch.linalg.vector_norm(flow_chw, dim=1, keepdim=True)


# Flag constant
OPTFLOW_FARNEBACK_GAUSSIAN = 256


def _box_blur5(matM_hw5: torch.Tensor, winsize: int) -> torch.Tensor:
    """
    5-channel OpenCV-style box blur over matM (H,W,5), matching FarnebackUpdateFlow_Blur.

    OpenCV sums symmetrically over ``[-m, +m]`` where ``m = winsize // 2`` (kernel
    width ``k = 2*m + 1``) and scales by ``1 / winsize`` per axis (``1 / winsize^2``
    overall), which matches even and odd ``winsize`` identically to ``optflowgf.cpp``.

    Uses O(1)-per-pixel separable prefix sums when accumulating in float64 (CPU)
    for >10x speedup with exact parity, and O(k) separable 1D avg_pool2d when
    accumulating in float32 (CUDA/MPS) to avoid float32 prefix-sum cancellation.
    """
    winsize = int(winsize)
    m = winsize // 2
    if m <= 0:
        return matM_hw5
    _, _, C = matM_hw5.shape
    if C != 5:
        raise ValueError("Expected matM_hw5 with last dim=5")

    k = 2 * m + 1
    acc_dtype = _acc_dtype_for_device(matM_hw5.device)
    mat = matM_hw5.permute(2, 0, 1).unsqueeze(0).to(acc_dtype)  # (1,5,H,W)

    if acc_dtype == torch.float64:
        inv_w = 1.0 / float(winsize)
        # Horizontal pass via cumulative sum over symmetric [-m, +m].
        x_h = F.pad(mat, (m + 1, m, 0, 0), mode="replicate")
        x_h[..., 0] = 0.0
        cs_h = torch.cumsum(x_h, dim=3)
        x_h = (cs_h[..., k:] - cs_h[..., :-k]) * inv_w
        # Vertical pass via cumulative sum over symmetric [-m, +m].
        x_v = F.pad(x_h, (0, 0, m + 1, m), mode="replicate")
        x_v[:, :, 0, :] = 0.0
        cs_v = torch.cumsum(x_v, dim=2)
        out = (cs_v[:, :, k:, :] - cs_v[:, :, :-k, :]) * inv_w
    else:
        # Separable 1D avg_pool2d cuts FLOPs from O(k^2) to O(k) without float32 cancellation.
        x_h = F.pad(mat, (m, m, 0, 0), mode="replicate")
        x_h = F.avg_pool2d(x_h, kernel_size=(1, k), stride=1)
        x_v = F.pad(x_h, (0, 0, m, m), mode="replicate")
        out = F.avg_pool2d(x_v, kernel_size=(k, 1), stride=1)
        if k != winsize:
            scale_ratio = float(k) / float(winsize)
            out = out * (scale_ratio * scale_ratio)

    return out.squeeze(0).permute(1, 2, 0).contiguous().to(torch.float32)


def _get_gaussian_blur5_kernels(
    m: int, device: torch.device, acc_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (*_device_key(device), m, acc_dtype)
    with _CACHE_LOCK:
        cached = _GAUSS_BLUR_KERNEL_CACHE.get(key)
        if cached is not None:
            _GAUSS_BLUR_KERNEL_CACHE.move_to_end(key)
            return cached

    sigma = max(float(m) * 0.3, 1e-6)
    xs = np.arange(-m, m + 1, dtype=np.float64)
    g = np.exp(-(xs * xs) / (2.0 * sigma * sigma))
    g /= g.sum()
    g_cpu = torch.from_numpy(g).to(dtype=acc_dtype)
    g_t = _to_device_safe(g_cpu, device)
    klen = 2 * m + 1
    kh = g_t.view(1, 1, 1, klen).expand(5, 1, 1, klen).contiguous()
    kv = g_t.view(1, 1, klen, 1).expand(5, 1, klen, 1).contiguous()
    pair = (kh, kv)
    with _CACHE_LOCK:
        _cache_put(_GAUSS_BLUR_KERNEL_CACHE, key, pair)
    return pair


def _gaussian_blur5(matM_hw5: torch.Tensor, winsize: int) -> torch.Tensor:
    """
    5-channel separable Gaussian blur matching OpenCV FarnebackUpdateFlow_GaussianBlur.
    """
    m = int(winsize) // 2
    if m <= 0:
        return matM_hw5
    _, _, C = matM_hw5.shape
    if C != 5:
        raise ValueError("Expected matM_hw5 with last dim=5")

    dev = matM_hw5.device
    acc_dtype = _acc_dtype_for_device(dev)
    kh, kv = _get_gaussian_blur5_kernels(m, dev, acc_dtype)
    mat = matM_hw5.permute(2, 0, 1).unsqueeze(0).to(acc_dtype)
    x_h = F.conv2d(F.pad(mat, (m, m, 0, 0), mode="replicate"), kh, groups=5)
    out = F.conv2d(F.pad(x_h, (0, 0, m, m), mode="replicate"), kv, groups=5)
    return out.squeeze(0).permute(1, 2, 0).contiguous().to(torch.float32)


def calc_optical_flow_farneback_torch(
    prev: np.ndarray,
    nxt: np.ndarray,
    pyr_scale: float = 0.5,
    levels: int = 1,
    winsize: int = 15,
    iterations: int = 3,
    poly_n: int = 5,
    poly_sigma: float = 1.1,
    flags: int = 0,
    device: Optional[str] = None,
    clip_percentile: Optional[float] = None,
    max_magnitude: Optional[float] = None,
    outlier_ksize: int = 0,
    outlier_ratio: float = 25.0,
    outlier_min_magnitude: float = 10.0,
    cpu_num_threads: Optional[int] = None,
) -> np.ndarray:
    """
    PyTorch Farneback that aims to numerically match OpenCV's CPU implementation.
    Optionally clamps extreme flow magnitudes by percentile to suppress outliers.

    Strict OpenCV parity is the default. Outlier filtering and magnitude
    clipping remain available as explicit opt-in postprocessing.

    Supports both box-window (`flags=0`) and Gaussian-window
    (`flags=OPTFLOW_FARNEBACK_GAUSSIAN`) Farneback updates across CPU, CUDA, and MPS.

    cpu_num_threads: Optional override for torch CPU thread count (None keeps default).
    """
    if prev is None or nxt is None:
        raise ValueError("prev and nxt frames must be non-None arrays.")
    if prev.ndim not in (2, 3) or nxt.ndim not in (2, 3):
        raise ValueError(
            f"Expected 2D or 3D image arrays, got {prev.shape} and {nxt.shape}"
        )
    if prev.shape[:2] != nxt.shape[:2]:
        raise ValueError(
            f"prev and nxt frames must share spatial shape, got {prev.shape} vs {nxt.shape}"
        )
    if prev.shape[0] <= 0 or prev.shape[1] <= 0:
        raise ValueError(
            f"Frames must have positive spatial dimensions, got {prev.shape}"
        )

    levels = max(1, int(levels))
    iterations = max(1, int(iterations))
    winsize = max(1, int(winsize))
    poly_n = max(1, int(poly_n))
    pyr_scale = float(pyr_scale)
    if not (0.0 < pyr_scale < 1.0):
        raise ValueError(f"pyr_scale must be in (0, 1), got {pyr_scale}")

    dev = resolve_torch_optical_flow_device(device)
    device_name = str(dev)
    should_log_device = False
    with _CACHE_LOCK:
        if device_name not in _LOGGED_ACTIVE_DEVICES:
            _LOGGED_ACTIVE_DEVICES.add(device_name)
            should_log_device = True
    if should_log_device:
        logger.info(
            "Torch Farneback optical flow is using %s with %s accumulators.",
            device_name,
            str(_acc_dtype_for_device(dev)).removeprefix("torch."),
        )

    prev_f = _to_gray_f32(prev)
    nxt_f = _to_gray_f32(nxt)
    if not np.isfinite(prev_f).all():
        prev_f = np.nan_to_num(prev_f, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.isfinite(nxt_f).all():
        nxt_f = np.nan_to_num(nxt_f, nan=0.0, posinf=0.0, neginf=0.0)
    image_pair = np.stack((prev_f, nxt_f), axis=-1)

    # Match OpenCV's pyramid depth cap (optflowgf.cpp: min_size = 32) so coarse
    # levels never shrink below 32 px and diverge from cv2.calcOpticalFlowFarneback.
    H0, W0 = prev_f.shape[:2]
    effective_levels = 0
    pyr_probe_scale = 1.0
    for lvl_idx in range(levels):
        pyr_probe_scale *= pyr_scale
        if (
            W0 * pyr_probe_scale < _OPENCV_FARNEBACK_MIN_PYR_SIZE
            or H0 * pyr_probe_scale < _OPENCV_FARNEBACK_MIN_PYR_SIZE
        ):
            break
        effective_levels = lvl_idx + 1

    # OpenCV pyramid: blur original with sigma(level), then resize.
    # Processing prev/nxt as a 2-channel array avoids duplicate OpenCV calls and
    # feeds directly into batched polynomial expansion on both CPU and GPU.
    pyramid_pairs: list[np.ndarray] = []
    for lvl in range(0, effective_levels + 1):
        scale = pyr_scale**lvl
        sigma = (1.0 / scale - 1.0) * 0.5 if scale > 0 else 0.0
        smooth_sz = max(int(round(sigma * 5.0)) | 1, 3)
        w = max(1, int(round(W0 * scale)))
        h = max(1, int(round(H0 * scale)))
        pair_blur = cv2.GaussianBlur(
            image_pair,
            (smooth_sz, smooth_sz),
            sigmaX=sigma,
            sigmaY=sigma,
        )
        pair_resized = (
            pair_blur
            if (h == H0 and w == W0)
            else cv2.resize(pair_blur, (w, h), interpolation=cv2.INTER_LINEAR)
        )
        pyramid_pairs.append(
            np.ascontiguousarray(
                np.moveaxis(pair_resized, -1, 0),
                dtype=np.float32,
            )
        )

    use_gaussian = (int(flags) & OPTFLOW_FARNEBACK_GAUSSIAN) != 0
    blur_fn = _gaussian_blur5 if use_gaussian else _box_blur5

    def _run_torch(dev_run: torch.device) -> torch.Tensor:
        if dev_run.type == "mps":
            dev_key = _device_key(dev_run)
            with _CACHE_LOCK:
                needs_warmup = dev_key not in _WARMED_MPS_DEVICES
            if needs_warmup:
                _ = torch.zeros(1, device=dev_run)
                _mps_synchronize()
                with _CACHE_LOCK:
                    _WARMED_MPS_DEVICES.add(dev_key)

        prev_threads: Optional[int] = None
        acquired_threads_lock = False
        if dev_run.type == "cpu" and cpu_num_threads is not None:
            try:
                threads = int(cpu_num_threads)
                if threads > 0:
                    _CPU_THREADS_LOCK.acquire()
                    acquired_threads_lock = True
                    prev_threads = int(torch.get_num_threads())
                    torch.set_num_threads(threads)
            except Exception:
                prev_threads = None
                if acquired_threads_lock:
                    _CPU_THREADS_LOCK.release()
                    acquired_threads_lock = False

        try:
            with torch.inference_mode():
                kernels = farneback_prepare_gaussian(poly_n, poly_sigma, dev_run)
                flow_t: Optional[torch.Tensor] = None

                for lvl in reversed(range(effective_levels + 1)):
                    level_pair = pyramid_pairs[lvl]
                    H, W = level_pair.shape[1:]

                    if flow_t is None:
                        flow_t = torch.zeros(
                            (H, W, 2), device=dev_run, dtype=torch.float32
                        )
                    else:
                        flow_t = flow_t.permute(2, 0, 1).unsqueeze(0)
                        flow_t = F.interpolate(
                            flow_t, size=(H, W), mode="bilinear", align_corners=False
                        )
                        flow_t = flow_t.squeeze(0).permute(1, 2, 0).contiguous()
                        flow_t = flow_t * (1.0 / pyr_scale)

                    polynomial_pair = _farneback_polyexp_batched(
                        _torch_gray_pair(level_pair, dev_run),
                        kernels,
                    )
                    R0, R1 = polynomial_pair.unbind(dim=0)

                    matM = farneback_update_matrices(R0, R1, flow_t)
                    for it in range(iterations):
                        matM_blur = blur_fn(matM, winsize)
                        flow_t = farneback_update_flow_blur(matM_blur)
                        if it < iterations - 1:
                            matM = farneback_update_matrices(R0, R1, flow_t)

                if flow_t is None:
                    raise RuntimeError("Torch Farneback produced no flow.")

                # Spatial outlier suppression: replace isolated spikes with local mean flow.
                if outlier_ksize and outlier_ksize > 1:
                    k = int(outlier_ksize)
                    if k % 2 == 0:
                        k += 1
                    flow_chw = flow_t.permute(2, 0, 1).unsqueeze(0)  # (1,2,H,W)
                    flow_mean = F.avg_pool2d(
                        flow_chw,
                        kernel_size=k,
                        stride=1,
                        padding=k // 2,
                        count_include_pad=False,
                    )
                    mag = _vector_norm_chw(flow_chw)
                    mag_mean = F.avg_pool2d(
                        mag,
                        kernel_size=k,
                        stride=1,
                        padding=k // 2,
                        count_include_pad=False,
                    )
                    ratio = mag / (mag_mean + 1e-6)
                    mask = (ratio > float(outlier_ratio)) & (
                        mag > float(outlier_min_magnitude)
                    )
                    flow_chw = torch.where(mask, flow_mean, flow_chw)
                    flow_t = flow_chw.squeeze(0).permute(1, 2, 0).contiguous()

                return flow_t
        finally:
            if prev_threads is not None and dev_run.type == "cpu":
                try:
                    torch.set_num_threads(prev_threads)
                except (RuntimeError, TypeError, ValueError):
                    logger.debug(
                        "Could not restore PyTorch CPU thread count to %s",
                        prev_threads,
                        exc_info=True,
                    )
            if acquired_threads_lock:
                _CPU_THREADS_LOCK.release()

    if dev.type == "mps":
        try:
            flow_t = _run_torch(dev)
        except Exception as exc:
            clear_farneback_torch_caches(dev)
            clear_device_cache(torch_module=torch, device=dev)
            logger.exception("MPS Farneback failed; retrying on CPU.")
            warnings.warn(
                f"MPS Farneback failed ({exc}); retrying on CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            flow_t = _run_torch(torch.device("cpu"))
    else:
        try:
            flow_t = _run_torch(dev)
        except Exception:
            if dev.type != "cpu":
                clear_farneback_torch_caches(dev)
                clear_device_cache(torch_module=torch, device=dev)
            raise

    flow = flow_t.cpu().numpy().astype(np.float32, copy=False)
    if not np.isfinite(flow).all():
        flow = np.nan_to_num(flow, nan=0.0, posinf=0.0, neginf=0.0)

    # Global clipping (optional) to bound remaining extremes.
    if clip_percentile is not None:
        clip_q = float(clip_percentile)
        if np.isfinite(clip_q) and 0.0 < clip_q < 100.0:
            mag_np = np.linalg.norm(flow, axis=2)
            thresh = float(np.percentile(mag_np, clip_q))
            if np.isfinite(thresh) and thresh > 0.0:
                scale_np = np.minimum(mag_np, thresh) / (mag_np + 1e-9)
                flow = flow * scale_np[..., None]

    if max_magnitude is not None:
        max_mag_f = float(max_magnitude)
        if not np.isfinite(max_mag_f) or max_mag_f < 0.0:
            raise ValueError(
                f"max_magnitude must be a finite non-negative number, got {max_magnitude}"
            )
        if max_mag_f == 0.0:
            flow = np.zeros_like(flow)
        else:
            mag_np = np.linalg.norm(flow, axis=2)
            scale_np = np.minimum(mag_np, max_mag_f) / (mag_np + 1e-9)
            flow = flow * scale_np[..., None]

    return flow
