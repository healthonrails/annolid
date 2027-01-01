"""Annolid ``SimulationAdapter`` for physically simulated *Mus musculus* MuJoCo tasks."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from annolid.simulation.mouse_mujoco import (
    MOUSE_KEYPOINT_NAMES,
    MOUSE_KEYPOINT_TO_SITE,
    MOUSE_MUJOCO_METADATA,
    MOUSE_SKELETON_EDGES,
    normalize_mouse_strain,
)
from annolid.simulation.mouse_mujoco_tasks import (
    SUPPORTED_MOUSE_TASKS,
    MouseBehaviorTaskConfig,
    normalize_mouse_task,
    run_mouse_behavior_task,
)
from annolid.simulation.types import (
    Pose2DFrame,
    Pose3DFrame,
    SimulationAdapter,
    SimulationFrameResult,
    SimulationRunResult,
)


class MouseMuJoCoAdapter(SimulationAdapter):
    """SimulationAdapter bridging Annolid workflows to the live MuJoCo mouse digital twin."""

    name = "mouse_mujoco"

    def __init__(self) -> None:
        self._config: Dict[str, Any] = {}
        self._initialized: bool = False

    def configure(self, config: Mapping[str, Any]) -> None:
        self._config = dict(config)
        self._initialized = False

    def initialize(self) -> None:
        self._initialized = True

    def close(self) -> None:
        self._initialized = False

    def _map_points_to_sites(
        self,
        points: Mapping[str, Sequence[float]],
        *,
        default_z: float = 0.0,
    ) -> Dict[str, list[float]]:
        custom_map = dict(self._config.get("keypoint_to_site") or {})
        mapped: Dict[str, list[float]] = {}
        for kp_name, coords in points.items():
            if not isinstance(coords, (list, tuple)) or len(coords) < 2:
                continue
            site_name = str(
                custom_map.get(kp_name)
                or MOUSE_KEYPOINT_TO_SITE.get(kp_name)
                or kp_name
            )
            x = float(coords[0])
            y = float(coords[1])
            z = float(coords[2]) if len(coords) >= 3 else float(default_z)
            mapped[site_name] = [x, y, z]
        return mapped

    def _fit_frames(
        self,
        observations: Sequence[Pose2DFrame] | Sequence[Pose3DFrame],
        *,
        is_3d: bool,
    ) -> SimulationRunResult:
        if not self._initialized:
            self.initialize()
        default_z = float(self._config.get("default_z", 0.0242))
        prev_root: np.ndarray | None = None
        prev_ts: float | None = None
        frames: list[SimulationFrameResult] = []
        for idx, obs in enumerate(observations):
            site_targets = self._map_points_to_sites(obs.points, default_z=default_z)
            spine = site_targets.get("kp_spine_mid") or site_targets.get("spine_mid")
            nose = site_targets.get("kp_nose") or site_targets.get("nose")
            tail_b = site_targets.get("kp_tail_base") or site_targets.get("tail_base")

            if spine is not None:
                root = np.asarray(spine[:3], dtype=np.float64)
            elif site_targets:
                root = np.mean(
                    np.asarray(list(site_targets.values()), dtype=np.float64), axis=0
                )
            else:
                root = np.array([0.0, 0.0, default_z], dtype=np.float64)

            yaw = 0.0
            if nose is not None and tail_b is not None:
                dx = float(nose[0]) - float(tail_b[0])
                dy = float(nose[1]) - float(tail_b[1])
                if abs(dx) > 1e-6 or abs(dy) > 1e-6:
                    yaw = math.atan2(dy, dx)

            default_fps = float(self._config.get("fps", 30.0) or 30.0)
            fallback_dt = 1.0 / (
                default_fps
                if math.isfinite(default_fps) and default_fps > 0.0
                else 30.0
            )
            raw_dt = (
                float(obs.timestamp_sec) - prev_ts
                if (obs.timestamp_sec is not None and prev_ts is not None)
                else fallback_dt
            )
            dt = raw_dt if (math.isfinite(raw_dt) and raw_dt > 1e-6) else fallback_dt
            speed = (
                float(np.linalg.norm(root[:2] - prev_root[:2]) / dt)
                if prev_root is not None
                else 0.0
            )
            prev_root = root
            prev_ts = (
                float(obs.timestamp_sec) if obs.timestamp_sec is not None else None
            )

            frames.append(
                SimulationFrameResult(
                    frame_index=int(
                        obs.frame_index if obs.frame_index is not None else idx
                    ),
                    timestamp_sec=obs.timestamp_sec,
                    state={
                        "dry_run": bool(self._config.get("dry_run", False)),
                        "site_targets": site_targets,
                        "root_pos": [round(float(v), 6) for v in root],
                        "root_yaw": round(yaw, 5),
                        "strain": normalize_mouse_strain(
                            self._config.get("strain") or self._config.get("coat")
                        ),
                    },
                    diagnostics={
                        "mapped_site_count": len(site_targets),
                        "estimated_speed_mps": round(speed, 5),
                        "mode": "fit_3d" if is_3d else "fit_2d",
                    },
                )
            )
        return SimulationRunResult(
            frames=frames,
            metadata={
                "adapter": self.name,
                "model": dict(MOUSE_MUJOCO_METADATA),
                "viewer_edges": [list(edge) for edge in MOUSE_SKELETON_EDGES],
                "supported_tasks": list(SUPPORTED_MOUSE_TASKS),
            },
        )

    def fit_2d(self, observations: Sequence[Pose2DFrame]) -> SimulationRunResult:
        return self._fit_frames(observations, is_3d=False)

    def fit_3d(self, observations: Sequence[Pose3DFrame]) -> SimulationRunResult:
        return self._fit_frames(observations, is_3d=True)

    def rollout(
        self, initial_state: Mapping[str, Any], steps: int
    ) -> SimulationRunResult:
        if not self._initialized:
            self.initialize()

        n_steps = max(1, int(steps))
        raw_task = (
            initial_state.get("task")
            or initial_state.get("behavior")
            or self._config.get("task")
            or self._config.get("behavior")
            or "open_field"
        )
        # Gracefully map generic simulation workflow default "walk_imitation" -> "open_field"
        if str(raw_task).strip().lower() in {"walk_imitation", "trot", "walk"}:
            task = "open_field"
        else:
            task = normalize_mouse_task(str(raw_task))

        strain = normalize_mouse_strain(
            str(
                initial_state.get("strain")
                or self._config.get("strain")
                or initial_state.get("coat")
                or self._config.get("coat")
                or "agouti"
            )
        )
        partner_strain = normalize_mouse_strain(
            str(
                initial_state.get("partner_strain")
                or self._config.get("partner_strain")
                or "c57bl6"
            )
        )
        control_dt = float(initial_state.get("dt") or self._config.get("dt") or 0.02)
        if not math.isfinite(control_dt) or control_dt <= 0.0:
            raise ValueError(
                f"control_dt must be finite and positive, got {control_dt!r}"
            )
        seed = int(initial_state.get("seed", self._config.get("seed", 7)))
        mesh_dir = initial_state.get("mesh_dir") or self._config.get("mesh_dir")
        partner_mesh_dir = initial_state.get("partner_mesh_dir") or self._config.get(
            "partner_mesh_dir"
        )
        baited_arm = str(
            initial_state.get("baited_arm") or self._config.get("baited_arm") or "left"
        )
        controller_mode = str(
            initial_state.get("controller_mode")
            or self._config.get("controller_mode")
            or "heuristic"
        )

        if bool(self._config.get("dry_run", False)):
            dry_frames = [
                SimulationFrameResult(
                    frame_index=i,
                    timestamp_sec=round(i * control_dt, 4),
                    state={
                        "dry_run": True,
                        "task": task,
                        "strain": strain,
                        "site_targets": {
                            f"kp_{kp}": [0.0, 0.0, 0.0242]
                            for kp in MOUSE_KEYPOINT_NAMES
                        },
                    },
                    diagnostics={"behavior": "dry_run", "speed_mps": 0.0},
                )
                for i in range(n_steps)
            ]
            return SimulationRunResult(
                frames=dry_frames,
                metadata={
                    "adapter": self.name,
                    "dry_run": True,
                    "task": task,
                    "strain": strain,
                    "viewer_edges": [list(e) for e in MOUSE_SKELETON_EDGES],
                },
            )

        cfg = MouseBehaviorTaskConfig(
            task=task,
            strain=strain,
            partner_strain=partner_strain,
            duration_sec=n_steps * control_dt,
            control_dt=control_dt,
            seed=seed,
            mesh_dir=str(mesh_dir) if mesh_dir else None,
            partner_mesh_dir=str(partner_mesh_dir) if partner_mesh_dir else None,
            baited_arm=baited_arm,
            controller_mode=controller_mode,
        )
        result = run_mouse_behavior_task(cfg)
        sim_frames: list[SimulationFrameResult] = []
        for f in result.frames:
            state: Dict[str, Any] = {
                "dry_run": False,
                "task": result.task,
                "strain": result.strain,
                "behavior": f["behavior"],
                "root_pos": f["root_pos"],
                "root_euler": f["root_euler"],
                "site_targets": f["keypoints_3d"],
                "body_poses": f["body_poses"],
                "qpos": f["qpos"],
            }
            if "agents" in f:
                state["agents"] = f["agents"]
            if "brain" in f:
                state["brain"] = f["brain"]
            sim_frames.append(
                SimulationFrameResult(
                    frame_index=int(f["frame_index"]),
                    timestamp_sec=float(f["time_sec"]),
                    state=state,
                    diagnostics={
                        "behavior": f["behavior"],
                        "speed_mps": f["speed_mps"],
                        "contacts": f["contacts"],
                        "whisker_ranges_m": f["whisker_ranges_m"],
                    },
                )
            )

        return SimulationRunResult(
            frames=sim_frames,
            metadata={
                "adapter": self.name,
                "model": dict(MOUSE_MUJOCO_METADATA),
                "task": result.task,
                "strain": result.strain,
                "partner_strain": result.partner_strain,
                "arena": getattr(result, "arena", None),
                "control_dt": float(control_dt),
                "metrics": result.metrics,
                "ethogram_bouts": result.ethogram_bouts,
                "viewer_edges": [list(edge) for edge in MOUSE_SKELETON_EDGES],
            },
        )


__all__ = ["MouseMuJoCoAdapter"]
