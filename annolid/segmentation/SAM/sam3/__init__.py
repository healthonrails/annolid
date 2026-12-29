"""SAM3 inference wrapper package housed under annolid.segmentation.SAM.

Keep package imports lightweight so test collection can import submodules
without forcing optional SAM3 runtime dependencies up front.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, str] = {
    "AgentConfig": "annolid.segmentation.SAM.sam3.agent_video_orchestrator",
    "TrackingConfig": "annolid.segmentation.SAM.sam3.agent_video_orchestrator",
    "process_video_with_agent": "annolid.segmentation.SAM.sam3.adapter",
    "run_agent_seeded_sam3_video": "annolid.segmentation.SAM.sam3.agent_video_orchestrator",
}

__all__ = [
    "AgentConfig",
    "TrackingConfig",
    "process_video_with_agent",
    "run_agent_seeded_sam3_video",
]


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
