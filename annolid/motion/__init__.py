"""Dense optical-flow computation, visualization, and video streaming utilities.

Exports are loaded lazily via PEP 562 ``__getattr__`` so importing
``annolid.motion`` stays lightweight and never pulls optional ML extras.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "DIS_OPTICAL_FLOW_PRESETS": (
        "annolid.motion.optical_flow",
        "DIS_OPTICAL_FLOW_PRESETS",
    ),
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
    "RAFTOpticalFlow": ("annolid.motion.raft_wrapper", "RAFTOpticalFlow"),
    "clear_raft_model_cache": (
        "annolid.motion.raft_wrapper",
        "clear_raft_model_cache",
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
    "compute_optical_flow_raft": (
        "annolid.motion.optical_flow",
        "compute_optical_flow_raft",
    ),
    "compute_raft_flow": ("annolid.motion.raft_wrapper", "compute_raft_flow"),
    "get_raft_model": ("annolid.motion.raft_wrapper", "get_raft_model"),
    "flow_hsv_to_bgr": ("annolid.motion.optical_flow", "flow_hsv_to_bgr"),
    "flow_polar_to_hsv_bgr": (
        "annolid.motion.optical_flow",
        "flow_polar_to_hsv_bgr",
    ),
    "flow_to_hsv_map": ("annolid.motion.optical_flow", "flow_to_hsv_map"),
    "to_grayscale": ("annolid.motion.optical_flow", "to_grayscale"),
    "to_uint8_grayscale": ("annolid.motion.optical_flow", "to_uint8_grayscale"),
    "resolve_dis_preset": ("annolid.motion.optical_flow", "resolve_dis_preset"),
    "compute_fb_consistency": ("annolid.motion.flow_ops", "compute_fb_consistency"),
    "compute_mask_motion_from_flow_ndjson": (
        "annolid.motion.flow_ops",
        "compute_mask_motion_from_flow_ndjson",
    ),
    "iter_flow_ndjson": ("annolid.motion.flow_ops", "iter_flow_ndjson"),
    "read_flo": ("annolid.motion.flow_ops", "read_flo"),
    "summarize_mask_optical_flow": (
        "annolid.motion.flow_ops",
        "summarize_mask_optical_flow",
    ),
    "warp_image_with_flow": ("annolid.motion.flow_ops", "warp_image_with_flow"),
    "warp_mask_with_flow": ("annolid.motion.flow_ops", "warp_mask_with_flow"),
    "write_flo": ("annolid.motion.flow_ops", "write_flo"),
    "make_colorwheel_legend": ("annolid.motion.flow_viz", "make_colorwheel_legend"),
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
    "DIS_OPTICAL_FLOW_PRESETS",
    "OPTICAL_FLOW_BACKENDS",
    "OPTICAL_FLOW_BACKEND_LABELS",
    "OPTICAL_FLOW_VISUALIZATIONS",
    "OpticalFlowPreferences",
    "RAFTOpticalFlow",
    "clear_raft_model_cache",
    "compute_fb_consistency",
    "compute_mask_motion_from_flow_ndjson",
    "compute_mask_motion_index",
    "compute_optical_flow",
    "compute_optical_flow_field",
    "compute_optical_flow_raft",
    "compute_raft_flow",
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
    "get_raft_model",
    "iter_flow_ndjson",
    "make_colorwheel_legend",
    "normalize_optical_flow_backend",
    "optical_flow_compute_kwargs",
    "optical_flow_settings_from",
    "process_video_flow",
    "read_flo",
    "render_flow_overlay",
    "resolve_dis_preset",
    "resolve_optical_flow_backend_flags",
    "summarize_mask_optical_flow",
    "to_grayscale",
    "to_uint8_grayscale",
    "warp_image_with_flow",
    "warp_mask_with_flow",
    "write_flo",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
