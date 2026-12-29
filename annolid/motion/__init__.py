"""Dense optical-flow computation, visualization, and video streaming utilities.

Exports are loaded lazily via PEP 562 ``__getattr__`` so importing
``annolid.motion`` stays lightweight and never pulls optional ML extras.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "OPTICAL_FLOW_BACKENDS": ("annolid.motion.optical_flow", "OPTICAL_FLOW_BACKENDS"),
    "OPTICAL_FLOW_BACKEND_LABELS": (
        "annolid.motion.optical_flow",
        "OPTICAL_FLOW_BACKEND_LABELS",
    ),
    "OPTICAL_FLOW_VISUALIZATIONS": (
        "annolid.motion.optical_flow",
        "OPTICAL_FLOW_VISUALIZATIONS",
    ),
    "OpticalFlowPreferences": (
        "annolid.motion.optical_flow",
        "OpticalFlowPreferences",
    ),
    "compute_mask_motion_index": (
        "annolid.motion.optical_flow",
        "compute_mask_motion_index",
    ),
    "compute_optical_flow": ("annolid.motion.optical_flow", "compute_optical_flow"),
    "compute_optical_flow_field": (
        "annolid.motion.optical_flow",
        "compute_optical_flow_field",
    ),
    "flow_hsv_to_bgr": ("annolid.motion.optical_flow", "flow_hsv_to_bgr"),
    "flow_polar_to_hsv_bgr": (
        "annolid.motion.optical_flow",
        "flow_polar_to_hsv_bgr",
    ),
    "flow_to_hsv_map": ("annolid.motion.optical_flow", "flow_to_hsv_map"),
    "to_grayscale": ("annolid.motion.optical_flow", "to_grayscale"),
    "normalize_optical_flow_backend": (
        "annolid.motion.optical_flow",
        "normalize_optical_flow_backend",
    ),
    "optical_flow_compute_kwargs": (
        "annolid.motion.optical_flow",
        "optical_flow_compute_kwargs",
    ),
    "optical_flow_settings_from": (
        "annolid.motion.optical_flow",
        "optical_flow_settings_from",
    ),
    "resolve_optical_flow_backend_flags": (
        "annolid.motion.optical_flow",
        "resolve_optical_flow_backend_flags",
    ),
    "decode_flow_component": ("annolid.motion.flow_runner", "decode_flow_component"),
    "decode_flow_record": ("annolid.motion.flow_runner", "decode_flow_record"),
    "encode_flow_array": ("annolid.motion.flow_runner", "encode_flow_array"),
    "ensure_rgba_overlay": ("annolid.motion.flow_runner", "ensure_rgba_overlay"),
    "flow_to_color": ("annolid.motion.flow_runner", "flow_to_color"),
    "flow_to_colorwheel": ("annolid.motion.flow_runner", "flow_to_colorwheel"),
    "flow_to_quiver_rgba": ("annolid.motion.flow_runner", "flow_to_quiver_rgba"),
    "process_video_flow": ("annolid.motion.flow_runner", "process_video_flow"),
    "render_flow_overlay": ("annolid.motion.flow_runner", "render_flow_overlay"),
}

__all__ = [
    "OPTICAL_FLOW_BACKENDS",
    "OPTICAL_FLOW_BACKEND_LABELS",
    "OPTICAL_FLOW_VISUALIZATIONS",
    "OpticalFlowPreferences",
    "compute_mask_motion_index",
    "compute_optical_flow",
    "compute_optical_flow_field",
    "decode_flow_component",
    "decode_flow_record",
    "encode_flow_array",
    "ensure_rgba_overlay",
    "flow_hsv_to_bgr",
    "flow_polar_to_hsv_bgr",
    "flow_to_color",
    "flow_to_colorwheel",
    "flow_to_hsv_map",
    "flow_to_quiver_rgba",
    "normalize_optical_flow_backend",
    "optical_flow_compute_kwargs",
    "optical_flow_settings_from",
    "process_video_flow",
    "render_flow_overlay",
    "resolve_optical_flow_backend_flags",
    "to_grayscale",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
