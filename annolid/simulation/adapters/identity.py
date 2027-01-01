from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

from annolid.simulation.types import (
    Pose2DFrame,
    Pose3DFrame,
    SimulationAdapter,
    SimulationFrameResult,
    SimulationRunResult,
)


class IdentitySimulationAdapter(SimulationAdapter):
    """Lightweight backend for validating simulation IO and mappings."""

    name = "identity"

    def __init__(self) -> None:
        self._config: Dict[str, Any] = {}

    def configure(self, config: Mapping[str, Any]) -> None:
        self._config = dict(config)

    def initialize(self) -> None:
        return None

    def close(self) -> None:
        return None

    def fit_2d(self, observations: Sequence[Pose2DFrame]) -> SimulationRunResult:
        keypoint_to_site = dict(self._config.get("keypoint_to_site") or {})
        default_z = float(self._config.get("default_z", 0.0))
        frames = []
        for frame in observations:
            mapped_sites = {
                keypoint_to_site.get(label, label): [point[0], point[1], default_z]
                for label, point in frame.points.items()
            }
            frames.append(
                SimulationFrameResult(
                    frame_index=frame.frame_index,
                    timestamp_sec=frame.timestamp_sec,
                    state={
                        "backend": self.name,
                        "site_targets": mapped_sites,
                    },
                    diagnostics={
                        "input_points": len(frame.points),
                        "mapped_sites": len(mapped_sites),
                    },
                )
            )
        return SimulationRunResult(
            frames=frames,
            metadata={"backend": self.name, "frames": len(frames)},
        )

    def fit_3d(self, observations: Sequence[Pose3DFrame]) -> SimulationRunResult:
        keypoint_to_site = dict(self._config.get("keypoint_to_site") or {})
        frames = []
        for frame in observations:
            mapped_sites = {
                keypoint_to_site.get(label, label): [point[0], point[1], point[2]]
                for label, point in frame.points.items()
            }
            frames.append(
                SimulationFrameResult(
                    frame_index=frame.frame_index,
                    timestamp_sec=frame.timestamp_sec,
                    state={
                        "backend": self.name,
                        "site_targets": mapped_sites,
                    },
                    diagnostics={
                        "input_points": len(frame.points),
                        "mapped_sites": len(mapped_sites),
                    },
                )
            )
        return SimulationRunResult(
            frames=frames,
            metadata={"backend": self.name, "frames": len(frames)},
        )
