"""Canonical pose evaluation metrics (COCO OKS and default per-keypoint sigmas).

This module is pure Python/math with zero optional ML/scientific dependencies so
it remains safe to import in lean ``annolid[gui]`` and frozen desktop installs.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

_NOSE_TOKENS = ("nose", "snout", "muzzle")


def default_oks_sigma_for_name(name: str) -> float:
    """Return the default COCO-style OKS sigma for a keypoint name."""
    token = str(name or "").strip().lower()
    if any(part in token for part in _NOSE_TOKENS):
        return 0.026
    return 0.067


def default_oks_sigmas(
    *,
    kpt_count: int,
    keypoint_names: Optional[Sequence[str]] = None,
) -> list[float]:
    """Return default per-keypoint OKS sigmas for ``kpt_count`` keypoints."""
    count = max(0, int(kpt_count))
    sigmas: list[float] = []
    for idx in range(count):
        name = (
            str(keypoint_names[idx])
            if keypoint_names is not None and idx < len(keypoint_names)
            else ""
        )
        sigmas.append(default_oks_sigma_for_name(name))
    return sigmas


def oks_from_squared_error(
    d2: float,
    area: float,
    sigma: float,
) -> float:
    """Compute standard COCO OKS from squared Euclidean error and object area.

    Standard COCO OKS uses ``denom = 2 * area * (2 * sigma)^2`` (= ``8 * s^2 * k^2``),
    where ``area = s^2`` and ``sigma = k``.
    """
    sq_err = max(0.0, float(d2))
    safe_area = max(1e-12, float(area))
    k = max(1e-6, float(sigma))
    denom = max(2.0 * safe_area * ((2.0 * k) ** 2), 1e-9)
    return float(math.exp(-sq_err / denom))


def oks_from_error(
    error_px: float,
    scale_px: float,
    sigma: float,
) -> float:
    """Compute standard COCO OKS from pixel error ``error_px`` and scale ``scale_px``.

    Standard COCO OKS formula: ``exp(-d^2 / (2 * s^2 * (2 * sigma)^2))``.
    """
    err = max(0.0, float(error_px))
    s = max(1e-6, float(scale_px))
    k = max(1e-6, float(sigma))
    denom = 2.0 * (s**2) * ((2.0 * k) ** 2)
    return float(math.exp(-(err**2) / denom))


__all__ = [
    "default_oks_sigma_for_name",
    "default_oks_sigmas",
    "oks_from_error",
    "oks_from_squared_error",
]
