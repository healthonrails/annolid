"""Shared lean helpers and constants for Annolid SAM / SAM2 / EfficientTAM / SAM3 wrappers.

Dependency invariant:
    Uses only the Python standard library and NumPy at import time so GUI
    startup paths, model-identifier checks, and lean ``annolid[gui]`` installs
    never pull in ``torch``, ``hydra``, ``onnxruntime``, or ``qtpy``.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "SAM_PIXEL_MEAN",
    "SAM_PIXEL_MEAN_F32",
    "SAM_PIXEL_STD",
    "SAM_PIXEL_STD_F32",
    "configure_hydra_config_module",
    "is_sam2_model",
    "is_sam3_model",
    "json_safe_strict",
    "parse_frame_index_from_path",
]

logger = logging.getLogger(__name__)

# Canonical SAM image normalization constants in [0, 255] pixel scale.
SAM_PIXEL_MEAN: tuple[float, float, float] = (123.675, 116.28, 103.53)
SAM_PIXEL_STD: tuple[float, float, float] = (58.395, 57.12, 57.375)

SAM_PIXEL_MEAN_F32: np.ndarray = np.array(SAM_PIXEL_MEAN, dtype=np.float32)
SAM_PIXEL_MEAN_F32.flags.writeable = False

SAM_PIXEL_STD_F32: np.ndarray = np.array(SAM_PIXEL_STD, dtype=np.float32)
SAM_PIXEL_STD_F32.flags.writeable = False


def is_sam2_model(identifier: str | None, weight: str | None) -> bool:
    """Return ``True`` when ``(identifier, weight)`` selects a SAM2 model."""
    key = f"{identifier or ''} {weight or ''}".lower()
    if "cutie" in key:
        return False
    return "sam2_hiera" in key


def is_sam3_model(identifier: str | None, weight: str | None) -> bool:
    """Return ``True`` when ``(identifier, weight)`` selects a SAM3 model."""
    key = f"{identifier or ''} {weight or ''}".lower()
    if "cutie" in key:
        return False
    return "sam3" in key


def parse_frame_index_from_path(
    path: str | os.PathLike[str],
    *,
    default: int = 0,
) -> int:
    """Extract a trailing integer frame index from a LabelMe/frame filename."""
    stem = Path(path).stem
    token = stem.rsplit("_", 1)[-1] if "_" in stem else stem
    try:
        return int(token)
    except (TypeError, ValueError):
        return int(default)


def configure_hydra_config_module(
    module_name: str,
    *,
    version_base: str = "1.2",
) -> None:
    """Reset any existing GlobalHydra state and initialize ``module_name``."""
    from hydra import initialize_config_module
    from hydra.core.global_hydra import GlobalHydra

    try:
        GlobalHydra.instance().clear()
    except Exception:
        logger.debug(
            "GlobalHydra clear skipped before initializing %s",
            module_name,
            exc_info=True,
        )
    initialize_config_module(module_name, version_base=version_base)


def json_safe_strict(value: Any) -> Any:
    """Recursively convert values (including NumPy arrays and Torch tensors) into strict JSON."""
    if isinstance(value, dict):
        return {str(k): json_safe_strict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe_strict(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe_strict(value.tolist())
    if isinstance(value, np.generic):
        return json_safe_strict(value.item())
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "tolist"):
        try:
            return json_safe_strict(value.detach().cpu().tolist())
        except Exception:
            pass
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    return value
