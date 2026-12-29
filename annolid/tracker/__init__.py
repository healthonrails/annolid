"""Annolid tracker package with PEP 562 lazy exports for lean installs."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "AssignmentResult": ("annolid.tracker.association", "AssignmentResult"),
    "BBoxIOUTracker": ("annolid.tracker.bbox_iou_tracker", "BBoxIOUTracker"),
    "BaseBoTSORT": ("annolid.tracker.bot_sort_common", "BaseBoTSORT"),
    "BaseBoTSORTTrack": ("annolid.tracker.bot_sort_common", "BaseBoTSORTTrack"),
    "BasePointTracker": ("annolid.tracker.base", "BasePointTracker"),
    "BasePointTrackingProcessor": (
        "annolid.tracker.point_tracking_processor",
        "BasePointTrackingProcessor",
    ),
    "BaseTrack": ("annolid.tracker.basetrack", "BaseTrack"),
    "BoTSORT": ("annolid.tracker.bot_sort", "BoTSORT"),
    "BoTSORTConfig": ("annolid.tracker.bot_sort_common", "BoTSORTConfig"),
    "ClassicBgSubConfig": ("annolid.tracker.classic_bgsub", "ClassicBgSubConfig"),
    "DeepSort": ("annolid.tracker.deep_sort", "DeepSort"),
    "GMC": ("annolid.tracker.gmc", "GMC"),
    "KalmanFilter": ("annolid.tracker.kalman_filter", "KalmanFilter"),
    "MCBoTSORT": ("annolid.tracker.mc_bot_sort", "BoTSORT"),
    "NearestNeighborDistanceMetric": (
        "annolid.tracker.association",
        "NearestNeighborDistanceMetric",
    ),
    "PointTrackVisualizer": (
        "annolid.tracker.track_visualizer",
        "PointTrackVisualizer",
    ),
    "SimpleInstances": ("annolid.tracker.simple_instances", "SimpleInstances"),
    "TrackIdGenerator": ("annolid.tracker.basetrack", "TrackIdGenerator"),
    "TrackState": ("annolid.tracker.basetrack", "TrackState"),
    "resolve_tracking_processor_class": (
        "annolid.tracker.processor_registry",
        "resolve_tracking_processor_class",
    ),
    "solve_linear_assignment": (
        "annolid.tracker.association",
        "solve_linear_assignment",
    ),
}

__all__ = [
    "AssignmentResult",
    "BBoxIOUTracker",
    "BaseBoTSORT",
    "BaseBoTSORTTrack",
    "BasePointTracker",
    "BasePointTrackingProcessor",
    "BaseTrack",
    "BoTSORT",
    "BoTSORTConfig",
    "ClassicBgSubConfig",
    "DeepSort",
    "GMC",
    "KalmanFilter",
    "MCBoTSORT",
    "NearestNeighborDistanceMetric",
    "PointTrackVisualizer",
    "SimpleInstances",
    "TrackIdGenerator",
    "TrackState",
    "resolve_tracking_processor_class",
    "solve_linear_assignment",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
