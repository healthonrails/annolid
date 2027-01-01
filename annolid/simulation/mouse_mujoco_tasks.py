"""Rodent neuroscience behavior tasks, closed-loop policies, scoring & video renderer.

Provides 8 physically simulated *Mus musculus* behavioral assays built on
``annolid.simulation.mouse_mujoco``:
  1. ``open_field``          — Open-Field Test (thigmotaxis, center exploration, rearing, grooming)
  2. ``novel_object``        — Novel Object Recognition (familiar vs. novel object sniffing & DI)
  3. ``foraging``            — Multi-pellet goal-directed olfactory foraging & consumption
  4. ``elevated_plus_maze``  — Elevated Plus Maze (closed vs. open arms, edge head-dipping)
  5. ``t_maze``              — T-Maze spatial choice with Vicarious Trial-and-Error (VTE) scanning
  6. ``social_dyad``         — Two-mouse resident-intruder social interaction (nose-nose, anogenital, follow)
  7. ``fpct_competition``    — Food Pellet Competition Test (1-DOF sliding transparent block & central trough)
  8. ``tube_test``           — Dominance Tube Test (narrow head-to-head corridor push, resist & retreat)

All imports of ``mujoco``, ``cv2``, and ``imageio`` are strictly lazy so lean Annolid
installs import this module cleanly.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from annolid.simulation.mouse_mujoco import (
    MOUSE_KEYPOINT_NAMES,
    MOUSE_SKELETON_EDGES,
    MouseAgentSpec,
    MouseMotorCommand,
    MouseSpinalCPGController,
    build_mouse_mjcf,
    compile_mouse_mj_model,
    extract_mouse_body_poses,
    extract_mouse_keypoints_3d,
    normalize_mouse_strain,
    require_mujoco,
    resolve_mouse_handles,
    step_mice_physics,
)

from annolid.simulation.mouse_mujoco_dominance import (
    FPCTCompetitionPolicy,
    TubeTestPolicy,
    build_dominance_task_scene_spec,
    build_standard_arena_meta,
    build_task_frame_record,
    compute_dominance_whole_brain_cues,
    finalize_dominance_task_metrics_and_arena,
)

SUPPORTED_MOUSE_TASKS: Tuple[str, ...] = (
    "open_field",
    "novel_object",
    "foraging",
    "elevated_plus_maze",
    "t_maze",
    "social_dyad",
    "fpct_competition",
    "tube_test",
)

MULTI_AGENT_MOUSE_TASKS: Tuple[str, ...] = (
    "social_dyad",
    "fpct_competition",
    "tube_test",
)

SUPPORTED_MOUSE_CONTROLLERS: Tuple[str, ...] = (
    "heuristic",
    "whole_brain_rate_ei",
    "whole_brain_spiking_lif",
    "whole_brain_lsnr_silenced",
    "whole_brain_dead_brain",
)

MOUSE_CONTROLLER_DISPLAY_NAMES: Dict[str, str] = {
    "heuristic": "Heuristic Baseline Policy",
    "whole_brain_rate_ei": "Allen Whole-Brain (Rate E/I, 38-Region)",
    "whole_brain_spiking_lif": "Allen Whole-Brain (Spiking LIF, 1,520 N)",
    "whole_brain_lsnr_silenced": "Allen Whole-Brain (Unilateral L-SNr Silenced)",
    "whole_brain_dead_brain": "Allen Whole-Brain (Dead-Brain Control)",
}


def normalize_mouse_controller(controller_mode: str | None) -> str:
    """Normalize a mouse behavioral controller identifier."""
    raw = (
        str(controller_mode or "heuristic")
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )
    aliases = {
        "heuristic": "heuristic",
        "policy": "heuristic",
        "default": "heuristic",
        "whole_brain": "whole_brain_rate_ei",
        "whole_brain_rate_ei": "whole_brain_rate_ei",
        "rate_ei": "whole_brain_rate_ei",
        "brain": "whole_brain_rate_ei",
        "whole_brain_spiking_lif": "whole_brain_spiking_lif",
        "spiking_lif": "whole_brain_spiking_lif",
        "spiking": "whole_brain_spiking_lif",
        "lif": "whole_brain_spiking_lif",
        "whole_brain_lsnr_silenced": "whole_brain_lsnr_silenced",
        "lsnr_silenced": "whole_brain_lsnr_silenced",
        "snr_silenced": "whole_brain_lsnr_silenced",
        "whole_brain_dead_brain": "whole_brain_dead_brain",
        "dead_brain": "whole_brain_dead_brain",
    }
    if raw not in aliases:
        raise ValueError(
            f"Unsupported mouse controller_mode {controller_mode!r}. "
            f"Supported: {', '.join(SUPPORTED_MOUSE_CONTROLLERS)}"
        )
    return aliases[raw]


MOUSE_TASK_DESCRIPTIONS: Dict[str, str] = {
    "open_field": "Open-Field Test (40x40 cm): thigmotaxis, center exploration, sniffing, rearing & grooming.",
    "novel_object": "Novel Object Recognition (NOR): familiar vs. novel landmark investigation & Discrimination Index.",
    "foraging": "Goal-Directed Pellet Foraging: sequential olfactory search, approach & pellet consumption.",
    "elevated_plus_maze": "Elevated Plus Maze (EPM): elevated open vs. closed arms anxiety assay & edge head-dipping.",
    "t_maze": "T-Maze Spatial Choice: corridor traversal, choice-point VTE head scanning & baited-arm reward.",
    "social_dyad": "Resident-Intruder Social Dyad: two physically simulated mice (nose-to-nose, anogenital & follow).",
    "fpct_competition": "Food Pellet Competition Test (FPCT): two mice contest a 1-DOF sliding transparent barrier over a central food pellet.",
    "tube_test": "Dominance Tube Test: two mice meet head-to-head in a narrow corridor (push, resist & retreat bouts).",
}


def normalize_mouse_task(task: str | None) -> str:
    raw = str(task or "open_field").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "open_field": "open_field",
        "oft": "open_field",
        "openfield": "open_field",
        "explore": "open_field",
        "novel_object": "novel_object",
        "nor": "novel_object",
        "object": "novel_object",
        "foraging": "foraging",
        "forage": "foraging",
        "pellet": "foraging",
        "elevated_plus_maze": "elevated_plus_maze",
        "epm": "elevated_plus_maze",
        "plus_maze": "elevated_plus_maze",
        "t_maze": "t_maze",
        "tmaze": "t_maze",
        "maze": "t_maze",
        "social_dyad": "social_dyad",
        "social": "social_dyad",
        "dyad": "social_dyad",
        "two_mice": "social_dyad",
        "fpct_competition": "fpct_competition",
        "fpct": "fpct_competition",
        "food_competition": "fpct_competition",
        "food_pellet_competition": "fpct_competition",
        "tube_test": "tube_test",
        "tube": "tube_test",
        "dominance_tube": "tube_test",
        "corridor_dominance": "tube_test",
    }
    if raw not in aliases:
        raise ValueError(
            f"Unsupported mouse MuJoCo task {task!r}. "
            f"Supported tasks: {', '.join(SUPPORTED_MOUSE_TASKS)}"
        )
    return aliases[raw]


def _wrap_angle(rad: float) -> float:
    return (float(rad) + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _steer_toward(
    pos_xy: np.ndarray,
    yaw: float,
    target_xy: Sequence[float],
    *,
    max_speed: float = 0.22,
    slow_radius: float = 0.065,
    mode: str = "trot",
) -> Tuple[MouseMotorCommand, float, float]:
    """Compute closed-loop steering command toward a 2D target point."""
    dx = float(target_xy[0]) - float(pos_xy[0])
    dy = float(target_xy[1]) - float(pos_xy[1])
    dist = math.hypot(dx, dy)
    desired_yaw = math.atan2(dy, dx)
    yaw_err = _wrap_angle(desired_yaw - yaw)

    turn_rate = _clamp(2.8 * yaw_err, -3.2, 3.2)
    align_factor = max(0.22, math.cos(min(abs(yaw_err), math.pi * 0.55)))
    dist_factor = _clamp(dist / max(slow_radius, 1e-4), 0.25, 1.0)
    speed = max_speed * align_factor * dist_factor
    eff_mode = mode if speed >= 0.11 else "walk"
    cmd = MouseMotorCommand(
        mode=eff_mode,
        target_speed_mps=speed,
        turn_rate_rad_s=turn_rate,
        head_yaw_bias=_clamp(yaw_err * 0.45, -0.45, 0.45),
    )
    return cmd, dist, yaw_err


def _wall_box_xml(
    half: float = 0.20, height: float = 0.10, thick: float = 0.008
) -> str:
    """Build 4 enclosing arena walls with translucent front wall for unobstructed cameras."""
    h2 = height * 0.5
    t2 = thick * 0.5
    span = half + t2
    return f"""    <geom name="wall_north" type="box" pos="0 {span:.4f} {h2:.4f}" size="{span:.4f} {t2:.4f} {h2:.4f}" material="mat_wall" friction="0.4 0.01 0.005"/>
    <geom name="wall_south" type="box" pos="0 {-span:.4f} {h2:.4f}" size="{span:.4f} {t2:.4f} {h2:.4f}" material="mat_wall_clear" friction="0.4 0.01 0.005"/>
    <geom name="wall_east" type="box" pos="{span:.4f} 0 {h2:.4f}" size="{t2:.4f} {span:.4f} {h2:.4f}" material="mat_wall" friction="0.4 0.01 0.005"/>
    <geom name="wall_west" type="box" pos="{-span:.4f} 0 {h2:.4f}" size="{t2:.4f} {span:.4f} {h2:.4f}" material="mat_wall_clear" friction="0.4 0.01 0.005"/>"""


def _atomic_write_text(path: Path, text: str) -> None:
    from annolid.utils.atomic_io import atomic_write_text

    atomic_write_text(path, text)


@dataclass
class MouseBehaviorTaskConfig:
    """Configuration for executing a MuJoCo rodent neuroscience behavior assay."""

    task: str = "open_field"
    strain: str = "agouti"
    partner_strain: str = "c57bl6"  # used for social_dyad
    duration_sec: float = 12.0
    control_dt: float = 0.02
    seed: int = 7
    mesh_dir: str | None = None
    partner_mesh_dir: str | None = None
    baited_arm: str = "left"  # used for t_maze ("left" | "right")
    randomize_episode: bool = False  # randomize start pose/waypoints/arm from seed
    controller_mode: str = "heuristic"
    brain_state: str = "active_engaged"


@dataclass
class MouseTaskResult:
    """Complete physical rollout, 14-keypoint trajectories, ethogram, and assay metrics."""

    task: str
    strain: str
    partner_strain: str | None
    duration_sec: float
    control_dt: float
    seed: int
    agents: List[str]
    metadata: Dict[str, Any]
    metrics: Dict[str, Any]
    ethogram_bouts: List[Dict[str, Any]]
    frames: List[Dict[str, Any]]
    xml: str = field(repr=False)


# ---------------------------------------------------------------------------
# Arena & Apparatus MJCF Builders per Behavior Task
# ---------------------------------------------------------------------------


def build_task_scene_spec(
    cfg: MouseBehaviorTaskConfig,
) -> Tuple[List[MouseAgentSpec], str, Dict[str, Any]]:
    """Return ``(agent_specs, mjcf_xml, task_context)`` for a neuroscience assay."""
    task = normalize_mouse_task(cfg.task)
    strain = normalize_mouse_strain(cfg.strain)
    partner_strain = normalize_mouse_strain(cfg.partner_strain)
    rng = np.random.default_rng(int(cfg.seed))

    if task == "open_field":
        half = 0.22
        center_half = 0.10
        world_xml = (
            _wall_box_xml(half=half, height=0.10)
            + f'\n    <geom name="zone_center_mark" type="box" pos="0 0 0.0003" '
            f'size="{center_half:.4f} {center_half:.4f} 0.0003" '
            f'rgba="0.52 0.68 0.78 0.22" contype="0" conaffinity="0"/>'
        )
        if cfg.randomize_episode:
            sx = float(rng.uniform(-0.12, 0.12))
            sy = float(rng.uniform(-0.12, 0.12))
            syaw = float(rng.uniform(-math.pi, math.pi))
        else:
            sx, sy, syaw = -0.085, -0.105, 0.18
        agents = [
            MouseAgentSpec(
                name="mouse",
                strain=strain,
                start_pos=(sx, sy, 0.0242),
                start_yaw=syaw,
                mesh_dir=cfg.mesh_dir,
            )
        ]
        xml = build_mouse_mjcf(
            agents, world_body_xml=world_xml, floor_size=(0.34, 0.34)
        )
        ctx = {
            "half": half,
            "center_half": center_half,
            "randomize_episode": bool(cfg.randomize_episode),
        }
        return agents, xml, ctx

    if task == "novel_object":
        half = 0.22
        swap_objs = bool(cfg.randomize_episode and rng.random() < 0.5)
        fam_xy = (0.090, 0.075) if swap_objs else (-0.090, 0.075)
        nov_xy = (-0.090, 0.075) if swap_objs else (0.090, 0.075)
        world_xml = (
            _wall_box_xml(half=half, height=0.10)
            + f"""
    <!-- Familiar object: smooth blue cylinder -->
    <body name="object_familiar" pos="{fam_xy[0]:.4f} {fam_xy[1]:.4f} 0.024">
      <geom name="geom_familiar" type="cylinder" size="0.020 0.024" material="mat_obj_familiar" friction="0.6 0.01 0.005"/>
      <site name="site_familiar" pos="0 0 0" size="0.003" rgba="0.2 0.5 0.9 0.0"/>
    </body>
    <!-- Novel object: warm red-orange sculptural hourglass beacon -->
    <body name="object_novel" pos="{nov_xy[0]:.4f} {nov_xy[1]:.4f} 0.0">
      <geom name="geom_novel_base" type="box" pos="0 0 0.012" size="0.018 0.018 0.012" euler="0 0 0.785" material="mat_obj_novel" friction="0.6 0.01 0.005"/>
      <geom name="geom_novel_top" type="sphere" pos="0 0 0.036" size="0.016" material="mat_obj_novel" friction="0.6 0.01 0.005"/>
      <site name="site_novel" pos="0 0 0.018" size="0.003" rgba="0.9 0.3 0.2 0.0"/>
    </body>"""
        )
        if cfg.randomize_episode:
            sx = float(rng.uniform(-0.11, 0.11))
            sy = float(rng.uniform(-0.13, -0.04))
            syaw = float(rng.uniform(-math.pi, math.pi))
        else:
            sx, sy, syaw = 0.0, -0.090, math.pi * 0.5
        agents = [
            MouseAgentSpec(
                name="mouse",
                strain=strain,
                start_pos=(sx, sy, 0.0242),
                start_yaw=syaw,
                mesh_dir=cfg.mesh_dir,
            )
        ]
        xml = build_mouse_mjcf(
            agents, world_body_xml=world_xml, floor_size=(0.34, 0.34)
        )
        ctx = {
            "half": half,
            "familiar_xy": fam_xy,
            "novel_xy": nov_xy,
            "investigate_radius": 0.072,
            "randomize_episode": bool(cfg.randomize_episode),
        }
        return agents, xml, ctx

    if task == "foraging":
        half = 0.22
        if cfg.randomize_episode:
            jittered = [
                (
                    round(float(rng.uniform(-0.13, 0.13)), 4),
                    round(float(rng.uniform(-0.13, 0.13)), 4),
                )
                for _ in range(3)
            ]
            sx = float(rng.uniform(-0.12, 0.12))
            sy = float(rng.uniform(-0.12, 0.12))
            syaw = float(rng.uniform(-math.pi, math.pi))
        else:
            pellets = [
                (0.085, -0.075),
                (0.095, 0.095),
                (-0.095, 0.080),
            ]
            jittered = [
                (
                    round(px + float(rng.uniform(-0.015, 0.015)), 4),
                    round(py + float(rng.uniform(-0.015, 0.015)), 4),
                )
                for px, py in pellets
            ]
            sx, sy, syaw = -0.090, -0.095, 0.15
        pellet_xml_parts = []
        for idx, (px, py) in enumerate(jittered):
            pellet_xml_parts.append(
                f'    <body name="pellet_{idx}" pos="{px:.4f} {py:.4f} 0.0065">\n'
                f'      <geom name="geom_pellet_{idx}" type="sphere" size="0.0065" material="mat_pellet" contype="0" conaffinity="0"/>\n'
                f'      <geom name="ring_pellet_{idx}" type="cylinder" pos="0 0 -0.0060" size="0.014 0.0005" rgba="0.86 0.62 0.24 0.35" contype="0" conaffinity="0"/>\n'
                f"    </body>"
            )
        world_xml = (
            _wall_box_xml(half=half, height=0.10) + "\n" + "\n".join(pellet_xml_parts)
        )
        agents = [
            MouseAgentSpec(
                name="mouse",
                strain=strain,
                start_pos=(sx, sy, 0.0242),
                start_yaw=syaw,
                mesh_dir=cfg.mesh_dir,
            )
        ]
        xml = build_mouse_mjcf(
            agents, world_body_xml=world_xml, floor_size=(0.34, 0.34)
        )
        ctx = {
            "half": half,
            "pellets": jittered,
            "collect_radius": 0.052,
            "randomize_episode": bool(cfg.randomize_episode),
        }
        return agents, xml, ctx

    if task == "elevated_plus_maze":
        elev = 0.14
        arm_len = 0.19
        arm_w = 0.036  # half-width -> 7.2 cm corridor width (classic murine EPM)
        deck_t = 0.008
        wall_h = 0.085
        wall_t = 0.005
        # Closed arms run along X (West/East); Open arms run along Y (North/South)
        world_xml = f"""
    <!-- Central support pedestal -->
    <geom name="epm_pillar" type="cylinder" pos="0 0 {elev * 0.5 - deck_t:.4f}" size="0.024 {elev * 0.5:.4f}" rgba="0.45 0.46 0.48 1.0"/>
    <!-- Closed-arm runway along X (-arm_len .. +arm_len) -->
    <geom name="epm_deck_x" type="box" pos="0 0 {elev - deck_t:.4f}" size="{arm_len + arm_w:.4f} {arm_w:.4f} {deck_t:.4f}" material="mat_epm_closed" friction="1.25 0.015 0.004"/>
    <!-- Open-arm runway along Y (-arm_len .. +arm_len) -->
    <geom name="epm_deck_y" type="box" pos="0 0 {elev - deck_t:.4f}" size="{arm_w:.4f} {arm_len + arm_w:.4f} {deck_t:.4f}" material="mat_epm_open" friction="1.25 0.015 0.004"/>
    <!-- Closed arm walls (East & West arms) -->
    <geom name="epm_wall_en" type="box" pos="{arm_w + arm_len * 0.5:.4f} {arm_w + wall_t:.4f} {elev + wall_h * 0.5:.4f}" size="{arm_len * 0.5:.4f} {wall_t:.4f} {wall_h * 0.5:.4f}" material="mat_wall"/>
    <geom name="epm_wall_es" type="box" pos="{arm_w + arm_len * 0.5:.4f} {-arm_w - wall_t:.4f} {elev + wall_h * 0.5:.4f}" size="{arm_len * 0.5:.4f} {wall_t:.4f} {wall_h * 0.5:.4f}" material="mat_wall_clear"/>
    <geom name="epm_wall_eend" type="box" pos="{arm_w + arm_len + wall_t:.4f} 0 {elev + wall_h * 0.5:.4f}" size="{wall_t:.4f} {arm_w + 2 * wall_t:.4f} {wall_h * 0.5:.4f}" material="mat_wall"/>
    <geom name="epm_wall_wn" type="box" pos="{-(arm_w + arm_len * 0.5):.4f} {arm_w + wall_t:.4f} {elev + wall_h * 0.5:.4f}" size="{arm_len * 0.5:.4f} {wall_t:.4f} {wall_h * 0.5:.4f}" material="mat_wall"/>
    <geom name="epm_wall_ws" type="box" pos="{-(arm_w + arm_len * 0.5):.4f} {-arm_w - wall_t:.4f} {elev + wall_h * 0.5:.4f}" size="{arm_len * 0.5:.4f} {wall_t:.4f} {wall_h * 0.5:.4f}" material="mat_wall_clear"/>
    <geom name="epm_wall_wend" type="box" pos="{-(arm_w + arm_len + wall_t):.4f} 0 {elev + wall_h * 0.5:.4f}" size="{wall_t:.4f} {arm_w + 2 * wall_t:.4f} {wall_h * 0.5:.4f}" material="mat_wall"/>
    <!-- Subtle 4 mm safety lip along open arms (standard murine EPM Plexiglas edge) -->
    <geom name="epm_lip_nw" type="box" pos="{-arm_w:.4f} {arm_w + arm_len * 0.5:.4f} {elev + 0.002:.4f}" size="0.002 {arm_len * 0.5:.4f} 0.002" rgba="0.72 0.78 0.84 0.5"/>
    <geom name="epm_lip_ne" type="box" pos="{arm_w:.4f} {arm_w + arm_len * 0.5:.4f} {elev + 0.002:.4f}" size="0.002 {arm_len * 0.5:.4f} 0.002" rgba="0.72 0.78 0.84 0.5"/>
    <geom name="epm_lip_sw" type="box" pos="{-arm_w:.4f} {-(arm_w + arm_len * 0.5):.4f} {elev + 0.002:.4f}" size="0.002 {arm_len * 0.5:.4f} 0.002" rgba="0.72 0.78 0.84 0.5"/>
    <geom name="epm_lip_se" type="box" pos="{arm_w:.4f} {-(arm_w + arm_len * 0.5):.4f} {elev + 0.002:.4f}" size="0.002 {arm_len * 0.5:.4f} 0.002" rgba="0.72 0.78 0.84 0.5"/>"""
        extra_cams = f"""    <camera name="cam_epm_iso" pos="0.34 -0.34 {elev + 0.28:.4f}" xyaxes="0.71 0.71 0 -0.36 0.36 0.86" fovy="46"/>"""
        if cfg.randomize_episode:
            side = 1.0 if rng.random() < 0.5 else -1.0
            sx = side * float(rng.uniform(0.085, 0.135))
            syaw = (math.pi if side > 0 else 0.0) + float(rng.uniform(-0.25, 0.25))
        else:
            sx, syaw = -0.11, 0.0
        agents = [
            MouseAgentSpec(
                name="mouse",
                strain=strain,
                start_pos=(sx, 0.0, elev + 0.0242),
                start_yaw=syaw,
                mesh_dir=cfg.mesh_dir,
            )
        ]
        xml = build_mouse_mjcf(
            agents,
            world_body_xml=world_xml,
            extra_cameras_xml=extra_cams,
            floor_size=(0.60, 0.60),
            floor_z=0.0,
        )
        ctx = {
            "elev": elev,
            "arm_len": arm_len,
            "arm_w": arm_w,
            "randomize_episode": bool(cfg.randomize_episode),
            "seed": int(cfg.seed),
        }
        return agents, xml, ctx

    if task == "t_maze":
        arm_w = 0.046  # half-width -> 9.2 cm corridor width (clean turning clearance)
        stem_len = 0.28
        goal_len = 0.19
        wall_h = 0.095
        wt = 0.006
        if cfg.randomize_episode:
            baited = "right" if rng.random() < 0.5 else "left"
            sy = float(rng.uniform(-0.215, -0.135))
            syaw = math.pi * 0.5 + float(rng.uniform(-0.32, 0.32))
        else:
            baited = (
                "right"
                if str(cfg.baited_arm).strip().lower().startswith("r")
                else "left"
            )
            sy = -0.175
            syaw = math.pi * 0.5
        reward_x = goal_len - 0.040 if baited == "right" else -(goal_len - 0.040)
        reward_y = 0.0
        world_xml = f"""
    <!-- T-Maze walls: stem (-stem_len..0 along Y), left/right goal arms (-goal_len..+goal_len along X) -->
    <geom name="tmaze_top" type="box" pos="0 {arm_w + wt:.4f} {wall_h * 0.5:.4f}" size="{goal_len + wt * 2:.4f} {wt:.4f} {wall_h * 0.5:.4f}" material="mat_wall"/>
    <geom name="tmaze_left_end" type="box" pos="{-(goal_len + wt):.4f} 0 {wall_h * 0.5:.4f}" size="{wt:.4f} {arm_w + wt * 2:.4f} {wall_h * 0.5:.4f}" material="mat_wall"/>
    <geom name="tmaze_right_end" type="box" pos="{goal_len + wt:.4f} 0 {wall_h * 0.5:.4f}" size="{wt:.4f} {arm_w + wt * 2:.4f} {wall_h * 0.5:.4f}" material="mat_wall"/>
    <geom name="tmaze_arm_l_bot" type="box" pos="{-(arm_w + goal_len) * 0.5:.4f} {-(arm_w + wt):.4f} {wall_h * 0.5:.4f}" size="{(goal_len - arm_w) * 0.5 + wt:.4f} {wt:.4f} {wall_h * 0.5:.4f}" material="mat_wall_clear"/>
    <geom name="tmaze_arm_r_bot" type="box" pos="{(arm_w + goal_len) * 0.5:.4f} {-(arm_w + wt):.4f} {wall_h * 0.5:.4f}" size="{(goal_len - arm_w) * 0.5 + wt:.4f} {wt:.4f} {wall_h * 0.5:.4f}" material="mat_wall_clear"/>
    <geom name="tmaze_stem_l" type="box" pos="{-(arm_w + wt):.4f} {-(arm_w + stem_len * 0.5):.4f} {wall_h * 0.5:.4f}" size="{wt:.4f} {stem_len * 0.5:.4f} {wall_h * 0.5:.4f}" material="mat_wall_clear"/>
    <geom name="tmaze_stem_r" type="box" pos="{arm_w + wt:.4f} {-(arm_w + stem_len * 0.5):.4f} {wall_h * 0.5:.4f}" size="{wt:.4f} {stem_len * 0.5:.4f} {wall_h * 0.5:.4f}" material="mat_wall"/>
    <geom name="tmaze_stem_end" type="box" pos="0 {-(arm_w + stem_len + wt):.4f} {wall_h * 0.5:.4f}" size="{arm_w + wt * 2:.4f} {wt:.4f} {wall_h * 0.5:.4f}" material="mat_wall_clear"/>
    <!-- Baited reward pellet & goal cue -->
    <body name="reward_pellet" pos="{reward_x:.4f} {reward_y:.4f} 0.0070">
      <geom name="geom_reward_pellet" type="sphere" size="0.0070" material="mat_pellet" contype="0" conaffinity="0"/>
      <geom name="ring_reward_pellet" type="cylinder" pos="0 0 -0.0065" size="0.018 0.0005" rgba="0.86 0.62 0.24 0.42" contype="0" conaffinity="0"/>
    </body>"""
        agents = [
            MouseAgentSpec(
                name="mouse",
                strain=strain,
                start_pos=(0.0, sy, 0.0242),
                start_yaw=syaw,
                mesh_dir=cfg.mesh_dir,
            )
        ]
        xml = build_mouse_mjcf(
            agents, world_body_xml=world_xml, floor_size=(0.38, 0.38)
        )
        ctx = {
            "baited_arm": baited,
            "reward_xy": (reward_x, reward_y),
            "arm_w": arm_w,
            "goal_len": goal_len,
            "randomize_episode": bool(cfg.randomize_episode),
            "seed": int(cfg.seed),
        }
        return agents, xml, ctx

    if task in ("fpct_competition", "tube_test"):
        return build_dominance_task_scene_spec(
            task,
            strain=strain,
            partner_strain=partner_strain,
            cfg=cfg,
            rng=rng,
        )

    # social_dyad: two distinct physically simulated mice!
    half = 0.21
    world_xml = _wall_box_xml(half=half, height=0.10)
    if cfg.randomize_episode:
        ang0 = float(rng.uniform(-math.pi, math.pi))
        rad0 = float(rng.uniform(0.090, 0.125))
        r_pos = (rad0 * math.cos(ang0), rad0 * math.sin(ang0), 0.0242)
        i_pos = (-rad0 * math.cos(ang0), -rad0 * math.sin(ang0), 0.0242)
        r_yaw = float(rng.uniform(-math.pi, math.pi))
        i_yaw = float(rng.uniform(-math.pi, math.pi))
    else:
        r_pos, r_yaw = (-0.105, -0.030, 0.0242), 0.18
        i_pos, i_yaw = (0.105, 0.030, 0.0242), math.pi + 0.18
    agents = [
        MouseAgentSpec(
            name="resident",
            strain=strain,
            start_pos=r_pos,
            start_yaw=r_yaw,
            mesh_dir=cfg.mesh_dir,
        ),
        MouseAgentSpec(
            name="intruder",
            strain=partner_strain,
            start_pos=i_pos,
            start_yaw=i_yaw,
            mesh_dir=cfg.partner_mesh_dir,
        ),
    ]
    xml = build_mouse_mjcf(agents, world_body_xml=world_xml, floor_size=(0.32, 0.32))
    ctx = {
        "half": half,
        "randomize_episode": bool(cfg.randomize_episode),
        "seed": int(cfg.seed),
    }
    return agents, xml, ctx


# ---------------------------------------------------------------------------
# Closed-Loop Ethological Behavior Policies
# ---------------------------------------------------------------------------


class _OpenFieldPolicy:
    """Thigmotaxis, center crossing, sniffing, wall-supported rearing, and grooming."""

    def __init__(self, ctx: Mapping[str, Any], seed: int) -> None:
        self.half = float(ctx["half"])
        self.rng = np.random.default_rng(seed + 101)
        # Perimeter thigmotaxis circuit punctuated by curious center excursions
        m = self.half - 0.085
        self.waypoints: List[Tuple[float, float, str]] = [
            (m, -m, "wall_run"),
            (m, 0.03, "wall_rear"),
            (m, m, "wall_run"),
            (0.01, 0.02, "center_sniff"),
            (-m, m, "wall_run"),
            (-m, -0.02, "groom_pause"),
            (-m, -m, "wall_run"),
            (-0.02, -0.01, "center_sniff"),
        ]
        self.wp_idx = 0
        if bool(ctx.get("randomize_episode", False)):
            perm = self.rng.permutation(len(self.waypoints))
            self.waypoints = [
                (
                    float(
                        np.clip(
                            self.waypoints[int(k)][0]
                            + float(self.rng.uniform(-0.028, 0.028)),
                            -m,
                            m,
                        )
                    ),
                    float(
                        np.clip(
                            self.waypoints[int(k)][1]
                            + float(self.rng.uniform(-0.028, 0.028)),
                            -m,
                            m,
                        )
                    ),
                    self.waypoints[int(k)][2],
                )
                for k in perm
            ]
        self.state = "travel"
        self.state_timer = 0.0

    def step(
        self, pose: Mapping[str, Any], t_sec: float, dt: float
    ) -> Tuple[MouseMotorCommand, str]:
        pos_xy = pose["pos"][:2]
        yaw = float(pose["yaw"])

        if self.state != "travel":
            self.state_timer -= dt
            if self.state_timer <= 0.0:
                self.state = "travel"
                self.wp_idx = (self.wp_idx + 1) % len(self.waypoints)
            elif self.state == "rear":
                return MouseMotorCommand(mode="rear", rear_height=0.90), "rear"
            elif self.state == "groom":
                return MouseMotorCommand(mode="groom"), "groom"
            else:
                return MouseMotorCommand(mode="sniff", target_speed_mps=0.0), "sniff"

        tx, ty, action = self.waypoints[self.wp_idx]
        cmd, dist, _ = _steer_toward(pos_xy, yaw, (tx, ty), max_speed=0.22)
        if dist < 0.048:
            if action == "wall_rear":
                self.state = "rear"
                self.state_timer = 1.25
                return MouseMotorCommand(mode="rear", rear_height=0.90), "rear"
            if action == "center_sniff":
                self.state = "sniff"
                self.state_timer = 1.15
                return MouseMotorCommand(mode="sniff"), "sniff"
            if action == "groom_pause":
                self.state = "groom"
                self.state_timer = 1.35
                return MouseMotorCommand(mode="groom"), "groom"
            self.wp_idx = (self.wp_idx + 1) % len(self.waypoints)

        label = "trot" if cmd.target_speed_mps >= 0.12 else "walk"
        return cmd, label


class _NovelObjectPolicy:
    """Novel Object Recognition policy with natural murine preference for novel landmark."""

    def __init__(self, ctx: Mapping[str, Any], seed: int) -> None:
        self.fam = np.asarray(ctx["familiar_xy"], dtype=np.float64)
        self.nov = np.asarray(ctx["novel_xy"], dtype=np.float64)
        # Schedule: explore -> novel sniff + rear -> familiar brief sniff -> novel revisit
        self.schedule: List[Tuple[Tuple[float, float], str, float]] = [
            (
                (float(self.nov[0]) - 0.045, float(self.nov[1]) - 0.048),
                "sniff_novel",
                2.1,
            ),
            (
                (float(self.nov[0]) - 0.045, float(self.nov[1]) - 0.048),
                "rear_novel",
                1.1,
            ),
            ((0.0, -0.04), "explore", 0.0),
            (
                (float(self.fam[0]) + 0.045, float(self.fam[1]) - 0.048),
                "sniff_familiar",
                1.1,
            ),
            ((-0.02, 0.13), "explore", 0.0),
            (
                (float(self.nov[0]) - 0.010, float(self.nov[1]) + 0.055),
                "sniff_novel",
                2.2,
            ),
            ((0.02, -0.09), "explore", 0.0),
        ]
        self.idx = 0
        if bool(ctx.get("randomize_episode", False)):
            rng_n = np.random.default_rng(int(seed) + 211)
            self.idx = int(rng_n.integers(0, len(self.schedule)))
            self.schedule = [
                (
                    (
                        float(wxy[0] + rng_n.uniform(-0.025, 0.025)),
                        float(wxy[1] + rng_n.uniform(-0.025, 0.025)),
                    ),
                    act,
                    float(dur * rng_n.uniform(0.65, 1.35)) if dur > 0 else 0.0,
                )
                for wxy, act, dur in self.schedule
            ]
        self.dwell = 0.0
        self.dwelling = False

    def step(
        self, pose: Mapping[str, Any], t_sec: float, dt: float
    ) -> Tuple[MouseMotorCommand, str]:
        pos_xy = pose["pos"][:2]
        yaw = float(pose["yaw"])
        wp_xy, action, dur = self.schedule[self.idx % len(self.schedule)]

        if self.dwelling:
            self.dwell -= dt
            obj_xy = self.nov if "novel" in action else self.fam
            desired_yaw = math.atan2(obj_xy[1] - pos_xy[1], obj_xy[0] - pos_xy[0])
            yaw_err = _wrap_angle(desired_yaw - yaw)
            if self.dwell <= 0.0:
                self.dwelling = False
                self.idx += 1
            elif action == "rear_novel":
                return (
                    MouseMotorCommand(
                        mode="rear",
                        rear_height=0.88,
                        head_yaw_bias=_clamp(yaw_err, -0.5, 0.5),
                    ),
                    "rear",
                )
            else:
                return (
                    MouseMotorCommand(
                        mode="sniff",
                        turn_rate_rad_s=_clamp(2.2 * yaw_err, -2.5, 2.5),
                        head_yaw_bias=_clamp(yaw_err * 0.6, -0.5, 0.5),
                    ),
                    "sniff",
                )

        cmd, dist, _ = _steer_toward(pos_xy, yaw, wp_xy, max_speed=0.22)
        if dist < 0.042:
            if dur > 0.0:
                self.dwelling = True
                self.dwell = dur
                return MouseMotorCommand(mode="sniff"), "sniff"
            self.idx += 1
        return cmd, ("trot" if cmd.target_speed_mps >= 0.12 else "walk")


class _ForagingPolicy:
    """Sequential olfactory pellet search, deceleration, sniffing & reward collection."""

    def __init__(self, ctx: Mapping[str, Any]) -> None:
        self.pellets = [np.asarray(p, dtype=np.float64) for p in ctx["pellets"]]
        self.collect_radius = float(ctx["collect_radius"])
        self.collected = [False] * len(self.pellets)
        self.collection_times: List[float] = []
        self.pellet_collected_times: List[Optional[float]] = [None] * len(self.pellets)
        self.eat_timer = 0.0
        self.done_roam_angle = 0.0

    def step(
        self,
        pose: Mapping[str, Any],
        t_sec: float,
        dt: float,
        model: Any,
        data: Any,
    ) -> Tuple[MouseMotorCommand, str]:
        mujoco = require_mujoco()
        pos_xy = pose["pos"][:2]
        nose_xy = pose["nose_pos"][:2]
        yaw = float(pose["yaw"])

        if self.eat_timer > 0.0:
            self.eat_timer -= dt
            return MouseMotorCommand(mode="sniff", head_pitch_bias=0.22), "sniff"

        # Find nearest uncollected pellet
        best_i = -1
        best_d = float("inf")
        for i, p_xy in enumerate(self.pellets):
            if self.collected[i]:
                continue
            d = float(np.linalg.norm(nose_xy - p_xy))
            if d < best_d:
                best_d = d
                best_i = i

        if best_i >= 0:
            if best_d < self.collect_radius:
                self.collected[best_i] = True
                t_collected = round(float(t_sec), 3)
                self.collection_times.append(t_collected)
                self.pellet_collected_times[best_i] = t_collected
                self.eat_timer = 0.90
                # Visually hide consumed pellet below floor inside MuJoCo
                bid = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_BODY, f"pellet_{best_i}"
                )
                if bid >= 0:
                    model.body_pos[bid, 2] = -0.50
                    mujoco.mj_forward(model, data)
                return MouseMotorCommand(mode="sniff", head_pitch_bias=0.25), "sniff"

            cmd, _, _ = _steer_toward(
                pos_xy, yaw, self.pellets[best_i], max_speed=0.24, slow_radius=0.055
            )
            return cmd, ("trot" if cmd.target_speed_mps >= 0.12 else "walk")

        # After collecting all pellets, perform relaxed post-prandial grooming / roaming
        self.done_roam_angle += 0.35 * dt
        if int(self.done_roam_angle) % 2 == 0:
            return MouseMotorCommand(mode="groom"), "groom"
        tgt = (
            0.08 * math.cos(self.done_roam_angle),
            0.08 * math.sin(self.done_roam_angle),
        )
        cmd, _, _ = _steer_toward(pos_xy, yaw, tgt, max_speed=0.14)
        return cmd, "walk"


class _ElevatedPlusMazePolicy:
    """Safe elevated arm traversal with open-arm approach-avoidance & edge head-dipping."""

    def __init__(self, ctx: Mapping[str, Any]) -> None:
        # Careful centerline waypoints: West closed -> Center -> North open (head-dip!) ->
        # Center -> East closed (brief pause) -> Center -> South open (head-dip!) -> West closed
        self.waypoints: List[Tuple[float, float, str, float]] = [
            (0.0, 0.0, "center_scan", 0.55),
            (0.0, 0.125, "head_dip", 1.35),
            (0.0, 0.0, "transit", 0.0),
            (0.125, 0.0, "closed_pause", 1.15),
            (0.0, 0.0, "center_scan", 0.50),
            (0.0, -0.125, "head_dip", 1.25),
            (0.0, 0.0, "transit", 0.0),
            (-0.125, 0.0, "closed_pause", 1.00),
        ]
        self.idx = 0
        if bool(ctx.get("randomize_episode", False)):
            rng_e = np.random.default_rng(int(ctx.get("seed", 0)) + 307)
            if rng_e.random() < 0.5:
                self.waypoints = list(reversed(self.waypoints))
            self.idx = int(rng_e.integers(0, len(self.waypoints)))
        self.dwell = 0.0
        self.dwelling = False
        self.head_dip_bouts = 0

    def step(
        self, pose: Mapping[str, Any], t_sec: float, dt: float
    ) -> Tuple[MouseMotorCommand, str]:
        pos_xy = pose["pos"][:2]
        yaw = float(pose["yaw"])
        tx, ty, action, dur = self.waypoints[self.idx % len(self.waypoints)]

        if self.dwelling:
            self.dwell -= dt
            if self.dwell <= 0.0:
                self.dwelling = False
                self.idx += 1
            elif action == "head_dip":
                # Lean head gently down & slightly sideways over open-arm edge!
                return (
                    MouseMotorCommand(
                        mode="sniff",
                        head_pitch_bias=0.38,
                        head_yaw_bias=0.35 * math.sin(t_sec * 3.5),
                    ),
                    "head_dip",
                )
            elif action == "center_scan":
                return MouseMotorCommand(mode="vte_scan"), "sniff"
            else:
                return MouseMotorCommand(mode="pause"), "pause"

        # Careful slower speed on narrow elevated beams so the mouse stays safely centered!
        cmd, dist, yaw_err = _steer_toward(
            pos_xy, yaw, (tx, ty), max_speed=0.14, slow_radius=0.045, mode="walk"
        )
        # Rotate cleanly in place before advancing down a perpendicular arm
        if abs(yaw_err) > 0.65:
            cmd = MouseMotorCommand(
                mode="walk",
                target_speed_mps=0.03,
                turn_rate_rad_s=_clamp(2.8 * yaw_err, -2.8, 2.8),
                head_yaw_bias=_clamp(yaw_err * 0.4, -0.45, 0.45),
            )
        if dist < 0.032:
            if dur > 0.0:
                self.dwelling = True
                self.dwell = dur
                if action == "head_dip":
                    self.head_dip_bouts += 1
                    return MouseMotorCommand(
                        mode="sniff", head_pitch_bias=0.38
                    ), "head_dip"
                return MouseMotorCommand(mode="sniff"), "sniff"
            self.idx += 1
        return cmd, ("trot" if cmd.target_speed_mps >= 0.11 else "walk")


class _TMazePolicy:
    """Corridor stem traversal -> choice-point VTE head scanning -> baited-arm commitment."""

    def __init__(self, ctx: Mapping[str, Any]) -> None:
        self.baited_arm = str(ctx["baited_arm"])
        self.reward_xy = np.asarray(ctx["reward_xy"], dtype=np.float64)
        self.phase = "stem"  # stem -> vte -> turn_arm -> goal_arm -> reward
        self.vte_timer = (
            float(
                np.random.default_rng(int(ctx.get("seed", 0)) + 409).uniform(0.75, 2.15)
            )
            if bool(ctx.get("randomize_episode", False))
            else 1.65
        )
        self.vte_elapsed = 0.0
        self.choice_time: Optional[float] = None
        self.reward_collected = False
        self.reward_collected_time: Optional[float] = None

    def step(
        self,
        pose: Mapping[str, Any],
        t_sec: float,
        dt: float,
        model: Any,
        data: Any,
    ) -> Tuple[MouseMotorCommand, str]:
        mujoco = require_mujoco()
        pos_xy = pose["pos"][:2]
        nose_xy = pose["nose_pos"][:2]
        yaw = float(pose["yaw"])

        if self.phase == "stem":
            cmd, dist, _ = _steer_toward(
                pos_xy, yaw, (0.0, -0.015), max_speed=0.19, slow_radius=0.05
            )
            if dist < 0.036 or pos_xy[1] > -0.025:
                self.phase = "vte"
                return MouseMotorCommand(mode="vte_scan"), "vte_scan"
            return cmd, ("trot" if cmd.target_speed_mps >= 0.12 else "walk")

        if self.phase == "vte":
            self.vte_timer -= dt
            self.vte_elapsed += dt
            if self.vte_timer <= 0.0:
                self.phase = "goal_arm"
                self.choice_time = round(float(t_sec), 3)
            return MouseMotorCommand(mode="vte_scan"), "vte_scan"

        if self.phase == "goal_arm":
            d_rew = float(np.linalg.norm(nose_xy - self.reward_xy))
            if d_rew < 0.038:
                self.phase = "reward"
                self.reward_collected = True
                self.reward_collected_time = round(float(t_sec), 3)
                bid = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_BODY, "reward_pellet"
                )
                if bid >= 0:
                    model.body_pos[bid, 2] = -0.50
                    mujoco.mj_forward(model, data)
                return MouseMotorCommand(mode="sniff", head_pitch_bias=0.22), "sniff"

            cmd, _, yaw_err = _steer_toward(
                pos_xy, yaw, self.reward_xy, max_speed=0.18, slow_radius=0.05
            )
            if abs(yaw_err) > 0.65:
                cmd = MouseMotorCommand(
                    mode="walk",
                    target_speed_mps=0.03,
                    turn_rate_rad_s=_clamp(3.0 * yaw_err, -3.0, 3.0),
                )
            return cmd, ("trot" if cmd.target_speed_mps >= 0.12 else "walk")

        post_mode = "groom" if t_sec > (self.choice_time or 0.0) + 2.5 else "sniff"
        return MouseMotorCommand(mode=post_mode), post_mode


class _SocialDyadPolicy:
    """Two-mouse interactive social behavior: nose-to-nose, anogenital sniff & following."""

    def __init__(self, ctx: Mapping[str, Any]) -> None:
        self.half = float(ctx["half"])
        self.intruder_waypoints = [
            (0.02, 0.01),
            (0.11, 0.10),
            (-0.10, 0.11),
            (-0.10, -0.09),
            (0.09, -0.09),
        ]
        self.intr_idx = 0
        if bool(ctx.get("randomize_episode", False)):
            rng_s = np.random.default_rng(int(ctx.get("seed", 0)) + 503)
            perm_s = rng_s.permutation(len(self.intruder_waypoints))
            self.intruder_waypoints = [
                (
                    float(
                        np.clip(
                            self.intruder_waypoints[int(k)][0]
                            + rng_s.uniform(-0.03, 0.03),
                            -0.14,
                            0.14,
                        )
                    ),
                    float(
                        np.clip(
                            self.intruder_waypoints[int(k)][1]
                            + rng_s.uniform(-0.03, 0.03),
                            -0.14,
                            0.14,
                        )
                    ),
                )
                for k in perm_s
            ]

    def step(
        self,
        poses: Sequence[Mapping[str, Any]],
        kps_list: Sequence[Mapping[str, Sequence[float]]],
        t_sec: float,
        dt: float,
    ) -> Tuple[List[MouseMotorCommand], List[str]]:
        res_p, int_p = poses[0], poses[1]
        res_kp, int_kp = kps_list[0], kps_list[1]

        res_xy = res_p["pos"][:2]
        int_xy = int_p["pos"][:2]
        res_nose = np.asarray(res_kp["nose"][:2], dtype=np.float64)
        int_nose = np.asarray(int_kp["nose"][:2], dtype=np.float64)
        int_tail_base = np.asarray(int_kp["tail_base"][:2], dtype=np.float64)

        d_nose_nose = float(np.linalg.norm(res_nose - int_nose))
        d_res_ano = float(np.linalg.norm(res_nose - int_tail_base))
        d_bodies = float(np.linalg.norm(res_xy - int_xy))

        # Phased ethological social interaction script driven by real live positions:
        # 0..3.5s: mutual approach -> nose-to-nose sniffing
        # 3.5..7.5s: intruder moves around arena while resident actively follows & performs anogenital sniffing
        # 7.5..12s+: exploratory circle, brief rear & re-investigation
        if t_sec < 3.5:
            if d_nose_nose < 0.048 or d_bodies < 0.095:
                y_r = _wrap_angle(
                    math.atan2(int_nose[1] - res_xy[1], int_nose[0] - res_xy[0])
                    - res_p["yaw"]
                )
                y_i = _wrap_angle(
                    math.atan2(res_nose[1] - int_xy[1], res_nose[0] - int_xy[0])
                    - int_p["yaw"]
                )
                return (
                    [
                        MouseMotorCommand(
                            mode="sniff",
                            turn_rate_rad_s=_clamp(2.2 * y_r, -2.4, 2.4),
                            head_yaw_bias=_clamp(y_r * 0.5, -0.45, 0.45),
                        ),
                        MouseMotorCommand(
                            mode="sniff",
                            turn_rate_rad_s=_clamp(2.2 * y_i, -2.4, 2.4),
                            head_yaw_bias=_clamp(y_i * 0.5, -0.45, 0.45),
                        ),
                    ],
                    ["social_nose_sniff", "social_nose_sniff"],
                )
            cmd_r, _, _ = _steer_toward(res_xy, res_p["yaw"], int_nose, max_speed=0.18)
            cmd_i, _, _ = _steer_toward(int_xy, int_p["yaw"], res_nose, max_speed=0.16)
            return [cmd_r, cmd_i], ["approach", "approach"]

        # Intruder explores perimeter waypoints while resident tracks tail base (follow + anogenital)
        tgt_i = self.intruder_waypoints[self.intr_idx % len(self.intruder_waypoints)]
        cmd_i, dist_i, _ = _steer_toward(int_xy, int_p["yaw"], tgt_i, max_speed=0.16)
        if dist_i < 0.048:
            self.intr_idx += 1
        lbl_i = "trot" if cmd_i.target_speed_mps >= 0.12 else "walk"
        if 8.2 <= t_sec <= 9.4:
            cmd_i = MouseMotorCommand(mode="rear", rear_height=0.86)
            lbl_i = "rear"

        if d_res_ano < 0.052:
            y_r = _wrap_angle(
                math.atan2(int_tail_base[1] - res_xy[1], int_tail_base[0] - res_xy[0])
                - res_p["yaw"]
            )
            cmd_r = MouseMotorCommand(
                mode="sniff",
                turn_rate_rad_s=_clamp(2.5 * y_r, -2.5, 2.5),
                head_yaw_bias=_clamp(y_r * 0.5, -0.45, 0.45),
            )
            lbl_r = "social_anogenital"
        else:
            # Aim slightly behind intruder's tail base for realistic murine following
            cmd_r, _, _ = _steer_toward(
                res_xy, res_p["yaw"], int_tail_base, max_speed=0.20, slow_radius=0.06
            )
            lbl_r = "social_follow" if d_bodies < 0.16 else "approach"

        return [cmd_r, cmd_i], [lbl_r, lbl_i]


# ---------------------------------------------------------------------------
# Ethogram Bout Segmentation & Neuroscience Assay Metric Computation
# ---------------------------------------------------------------------------


def segment_ethogram_bouts(
    labels: Sequence[str], dt: float, subject: str = "mouse"
) -> List[Dict[str, Any]]:
    """Collapse per-frame behavioral labels into clean BORIS-compatible start/stop bouts."""
    if not labels:
        return []
    bouts: List[Dict[str, Any]] = []
    cur_label = str(labels[0])
    start_idx = 0
    for i in range(1, len(labels) + 1):
        nxt = str(labels[i]) if i < len(labels) else None
        if nxt != cur_label:
            start_s = start_idx * dt
            end_s = i * dt
            bouts.append(
                {
                    "subject": subject,
                    "behavior": cur_label,
                    "start_sec": round(start_s, 3),
                    "stop_sec": round(end_s, 3),
                    "duration_sec": round(end_s - start_s, 3),
                    "start_frame": start_idx,
                    "stop_frame": i - 1,
                }
            )
            if nxt is not None:
                cur_label = nxt
                start_idx = i
    return bouts


def _compute_behavior_fractions(labels: Sequence[str]) -> Dict[str, float]:
    n = max(1, len(labels))
    counts: Dict[str, int] = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    return {k: round(v / n, 4) for k, v in sorted(counts.items())}


class _WholeBrainTaskController:
    """Closed-loop Allen-connectome whole-brain driver for MuJoCo behavior tasks.

    Lazily imports ``annolid.simulation.mouse_brain`` so lean installs remain unaffected
    unless a ``whole_brain_*`` controller mode is explicitly requested.
    """

    HUD_REGIONS: Tuple[str, ...] = (
        "VISp",
        "SSp",
        "RSP",
        "MOs",
        "MOp",
        "ACA",
        "CA1",
        "CP",
        "SNr",
        "LGd",
        "SCm",
        "MRN",
    )

    def __init__(
        self,
        *,
        task: str,
        controller_mode: str,
        brain_state: str,
        n_mice: int,
        ctx: Mapping[str, Any],
        seed: int,
    ) -> None:
        from annolid.simulation.mouse_brain import (
            MouseBrainMuJoCoController,
            MouseBrainState,
            MouseWholeBrainSimulator,
            OptogeneticPerturbation,
            build_canonical_mouse_connectome,
        )

        self.task = task
        self.controller_mode = controller_mode
        self.n_mice = int(n_mice)
        self.ctx = dict(ctx)
        self.conn = build_canonical_mouse_connectome("core_38")
        self.hud_idx = [self.conn.index_of(r) for r in self.HUD_REGIONS]

        dynamics = (
            "spiking_lif" if controller_mode == "whole_brain_spiking_lif" else "rate_ei"
        )
        st = MouseBrainState.from_name(brain_state)

        self.brains = [
            MouseWholeBrainSimulator(
                connectome=self.conn,
                dynamics=dynamics,
                bilateral=True,
                seed=int(seed) + i,
            )
            for i in range(self.n_mice)
        ]
        self.bctrls = [
            MouseBrainMuJoCoController(self.brains[i], state=st)
            for i in range(self.n_mice)
        ]

        if controller_mode == "whole_brain_lsnr_silenced":
            self.perturbations: Tuple[Any, ...] = (
                OptogeneticPerturbation(
                    region="SNr",
                    mode="silence",
                    hemisphere="left",
                    strength=1.0,
                    start_sec=0.25,
                ),
            )
        elif controller_mode == "whole_brain_dead_brain":
            self.perturbations = tuple(
                OptogeneticPerturbation(rg.acronym, "silence", "bilateral", 1.0)
                for rg in self.conn.regions
            )
        else:
            self.perturbations = ()

        # Task-specific interactive object tracking (mirroring heuristic policies)
        self.pellets = [
            np.asarray(p, dtype=np.float64) for p in self.ctx.get("pellets", [])
        ]
        self.collect_radius = float(self.ctx.get("collect_radius", 0.055))
        self.collected = [False] * len(self.pellets)
        self.collection_times: List[float] = []
        self.pellet_collected_times: List[Optional[float]] = [None] * len(self.pellets)
        self.eat_timer = 0.0

        self.baited_arm = str(self.ctx.get("baited_arm", "left"))
        self.reward_xy = np.asarray(
            self.ctx.get("reward_xy", (-0.16, 0.10)), dtype=np.float64
        )
        self.reward_collected = False
        self.reward_collected_time: Optional[float] = None
        self.vte_elapsed = 0.0
        self.choice_time: Optional[float] = None
        self._tmaze_vte_done = False
        self._tmaze_vte_timer = 0.0
        self.head_dip_bouts = 0
        self._in_open_edge = False
        self.last_brain_diag: Dict[str, Any] = {}

        # Natural murine exploratory schedules (all routed strictly via peripheral sensory cues)
        half = float(self.ctx.get("half", 0.21))
        margin = max(0.065, half - 0.068)
        self._of_waypoints = [
            (margin, -margin),
            (margin, margin),
            (0.0, 0.02),
            (-margin, margin),
            (-margin, -margin),
            (0.04, -0.03),
        ]
        self._of_wp_idx = 0
        self._of_pause_timer = 0.0
        self._nor_phase_idx = 0
        self._nor_dwell_timer = 0.0
        self._epm_waypoints = [
            (0.0, 0.0),
            (0.0, 0.135),
            (0.0, 0.0),
            (0.14, 0.0),
            (0.0, 0.0),
            (-0.14, 0.0),
        ]
        self._epm_wp_idx = 0
        self._epm_dwell_timer = 0.0
        self._social_dwell_timer = 0.0
        self._partner_waypoints = [
            (0.04, 0.04),
            (-0.04, 0.09),
            (-0.08, -0.02),
            (0.06, -0.07),
        ]
        self._partner_wp_idx = 0
        self.dominant_side = str(self.ctx.get("dominant_side", "left"))
        self.pellet_harvested = False
        self.pellet_harvest_latency_sec: Optional[float] = None
        self.pellet_harvester: Optional[str] = None
        self.first_contact_time: Optional[float] = None

    def step(
        self,
        poses: Sequence[Mapping[str, Any]],
        t_sec: float,
        dt: float,
        model: Any,
        data: Any,
    ) -> Tuple[List[MouseMotorCommand], List[str], Dict[str, Any]]:
        mujoco = require_mujoco()
        cmds: List[MouseMotorCommand] = []
        lbls: List[str] = []
        bout0: Optional[Dict[str, Any]] = None

        for i in range(self.n_mice):
            p = poses[i]
            px, py = float(p["pos"][0]), float(p["pos"][1])
            nose_xy = np.asarray(p.get("nose_pos", p["pos"])[:2], dtype=np.float64)
            yaw = float(p["yaw"])
            vis_l = vis_r = olf_l = olf_r = threat = novelty = goal_b = 0.0
            near_target = False

            if self.task == "open_field":
                # Natural intermittent murine exploration (perimeter thigmotaxis + center visits)
                # Note: under L-SNr silencing, leave goal_bearing_rad=0 so spontaneous basal-ganglia
                # disinhibition asymmetry is cleanly observable without external target bias.
                dist_c = math.hypot(px, py)
                threat = max(0.0, (0.18 - dist_c) / 0.18) * 0.22
                novelty = 0.28
                if self.controller_mode not in (
                    "whole_brain_lsnr_silenced",
                    "whole_brain_dead_brain",
                ):
                    if self._of_pause_timer > 0.0:
                        self._of_pause_timer = max(0.0, self._of_pause_timer - dt)
                        olf_l = olf_r = (
                            2.0  # triggers natural brief sniff pause via OLF
                        )
                        near_target = True
                    else:
                        tx, ty = self._of_waypoints[
                            self._of_wp_idx % len(self._of_waypoints)
                        ]
                        dx, dy = tx - px, ty - py
                        d_wp = math.hypot(dx, dy)
                        if d_wp < 0.055:
                            self._of_wp_idx += 1
                            self._of_pause_timer = 0.45
                        else:
                            goal_b = _wrap_angle(math.atan2(dy, dx) - yaw)
            elif self.task == "novel_object":
                # Alternate investigation between novel & familiar objects with stronger novel salience
                nov = np.asarray(
                    self.ctx.get("novel_xy", (0.10, 0.05)), dtype=np.float64
                )
                fam = np.asarray(
                    self.ctx.get("familiar_xy", (-0.10, 0.05)), dtype=np.float64
                )
                is_nov = (self._nor_phase_idx % 3) != 1
                obj = nov if is_nov else fam
                dx, dy = float(obj[0]) - px, float(obj[1]) - py
                d_body = math.hypot(dx, dy)
                d_nose = float(np.linalg.norm(nose_xy - obj))
                goal_b = _wrap_angle(math.atan2(dy, dx) - yaw)
                novelty = float(np.clip(1.0 - d_body / 0.34, 0.15, 1.0)) * (
                    1.0 if is_nov else 0.55
                )
                if self._nor_dwell_timer > 0.0:
                    self._nor_dwell_timer = max(0.0, self._nor_dwell_timer - dt)
                    olf_l = olf_r = (
                        2.1  # authentic investigative sniffing pause via OLF
                    )
                    near_target = True
                    if self._nor_dwell_timer <= 0.0:
                        self._nor_phase_idx += 1
                elif d_nose < 0.068:
                    self._nor_dwell_timer = 1.35 if is_nov else 0.65
                    olf_l = olf_r = 2.1
                    near_target = True
                else:
                    olf_l = olf_r = float(np.clip((0.12 - d_nose) / 0.12, 0.0, 0.40))
            elif self.task == "foraging":
                best_i = -1
                best_d = float("inf")
                for pi, p_xy in enumerate(self.pellets):
                    if self.collected[pi]:
                        continue
                    d_p = float(np.linalg.norm(nose_xy - p_xy))
                    if d_p < best_d:
                        best_d = d_p
                        best_i = pi
                if best_i >= 0 and best_d < max(self.collect_radius, 0.052):
                    self.collected[best_i] = True
                    t_col = round(float(t_sec), 3)
                    self.collection_times.append(t_col)
                    self.pellet_collected_times[best_i] = t_col
                    self.eat_timer = 0.70
                    bid = mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_BODY, f"pellet_{best_i}"
                    )
                    if bid >= 0:
                        model.body_pos[bid, 2] = -0.50
                        mujoco.mj_forward(model, data)
                if self.eat_timer > 0.0 and i == 0:
                    self.eat_timer = max(0.0, self.eat_timer - dt)
                    near_target = True
                    olf_l = olf_r = 2.15  # authentic pellet eating/sniffing pause
                elif best_i >= 0:
                    tgt = self.pellets[best_i]
                    dx, dy = float(tgt[0]) - px, float(tgt[1]) - py
                    d = math.hypot(dx, dy)
                    goal_b = _wrap_angle(math.atan2(dy, dx) - yaw)
                    olf_l = olf_r = float(np.clip((0.10 - d) / 0.10, 0.0, 0.35))
                    novelty = 0.35
                    near_target = d < 0.060
                else:
                    # All pellets eaten: calm post-foraging arena exploration
                    tx, ty = self._of_waypoints[
                        self._of_wp_idx % len(self._of_waypoints)
                    ]
                    if math.hypot(tx - px, ty - py) < 0.06:
                        self._of_wp_idx += 1
                    goal_b = _wrap_angle(math.atan2(ty - py, tx - px) - yaw)
                    novelty = 0.20
            elif self.task == "elevated_plus_maze":
                arm_w = float(self.ctx.get("arm_w", 0.036))
                if abs(py) > arm_w and abs(px) < arm_w * 1.4:
                    threat = min(0.42, abs(py) / 0.35)
                    if abs(py) > 0.115:
                        if not self._in_open_edge:
                            self.head_dip_bouts += 1
                            self._in_open_edge = True
                    else:
                        self._in_open_edge = False
                else:
                    novelty = 0.28
                    self._in_open_edge = False
                if self._epm_dwell_timer > 0.0:
                    self._epm_dwell_timer = max(0.0, self._epm_dwell_timer - dt)
                    olf_l = olf_r = 2.05
                    near_target = True
                else:
                    tx, ty = self._epm_waypoints[
                        self._epm_wp_idx % len(self._epm_waypoints)
                    ]
                    d_wp = math.hypot(tx - px, ty - py)
                    if d_wp < 0.036:
                        self._epm_wp_idx += 1
                        if abs(ty) > 0.10:
                            self._epm_dwell_timer = (
                                0.75  # cautious open-arm head-dip pause
                            )
                    else:
                        goal_b = _wrap_angle(math.atan2(ty - py, tx - px) - yaw)
            elif self.task == "t_maze":
                if not self.reward_collected:
                    d_rew = float(np.linalg.norm(nose_xy - self.reward_xy))
                    if d_rew < 0.052:
                        self.reward_collected = True
                        self.reward_collected_time = round(float(t_sec), 3)
                        bid = mujoco.mj_name2id(
                            model, mujoco.mjtObj.mjOBJ_BODY, "reward_pellet"
                        )
                        if bid >= 0:
                            model.body_pos[bid, 2] = -0.50
                            mujoco.mj_forward(model, data)
                if self.reward_collected:
                    olf_l = olf_r = 2.15  # eat reward pellet at goal arm
                    near_target = True
                elif not self._tmaze_vte_done and py >= -0.025:
                    # Deliberate VTE head scanning pause at choice point (CA1-driven)
                    if self._tmaze_vte_timer <= 0.0:
                        self._tmaze_vte_timer = 0.90
                    self._tmaze_vte_timer = max(0.0, self._tmaze_vte_timer - dt)
                    self.vte_elapsed += dt
                    novelty = 2.6  # elevates CA1 above VTE threshold naturally
                    if self._tmaze_vte_timer <= 0.0:
                        self._tmaze_vte_done = True
                        self.choice_time = round(float(t_sec), 3)
                else:
                    if py < -0.015:
                        tx, ty = 0.0, 0.015
                    else:
                        tx, ty = float(self.reward_xy[0]), float(self.reward_xy[1])
                    dx, dy = tx - px, ty - py
                    goal_b = _wrap_angle(math.atan2(dy, dx) - yaw)
                    novelty = 0.35 if abs(py) < 0.05 else 0.22
                    olf_l = olf_r = 0.28 if py >= -0.02 else 0.10
            elif self.task == "social_dyad" and self.n_mice >= 2:
                other = poses[1 - i]
                other_nose = np.asarray(
                    other.get("nose_pos", other["pos"])[:2], dtype=np.float64
                )
                dx = float(other["pos"][0]) - px
                dy = float(other["pos"][1]) - py
                d_body = math.hypot(dx, dy)
                d_nn = float(np.linalg.norm(nose_xy - other_nose))
                novelty = float(np.clip(1.0 - d_body / 0.34, 0.20, 1.0))
                if i == 0:
                    # Resident approaches smoothly, pauses for 1.6s nose-to-nose greeting,
                    # then transitions gracefully into reciprocal social following.
                    if (
                        d_nn < 0.062 or d_body < 0.095
                    ) and self._social_dwell_timer < 1.6:
                        self._social_dwell_timer += dt
                        goal_b = _wrap_angle(
                            math.atan2(other_nose[1] - py, other_nose[0] - px) - yaw
                        )
                        olf_l = olf_r = (
                            2.1  # respectful sniffing pause (prevents crash!)
                        )
                        near_target = True
                    else:
                        if d_body > 0.16:
                            self._social_dwell_timer = 0.0
                        # Follow toward partner's flank/rump during social following
                        tgt_xy = (
                            other["pos"][:2]
                            if self._social_dwell_timer >= 1.6
                            else other_nose
                        )
                        goal_b = _wrap_angle(
                            math.atan2(float(tgt_xy[1]) - py, float(tgt_xy[0]) - px)
                            - yaw
                        )
                        olf_l = olf_r = float(
                            np.clip((0.13 - d_body) / 0.13, 0.0, 0.25)
                        )
                else:
                    # Partner greets briefly when very close, then roams so resident can follow
                    if (
                        d_nn < 0.064 or d_body < 0.092
                    ) and self._social_dwell_timer < 1.5:
                        goal_b = _wrap_angle(
                            math.atan2(other_nose[1] - py, other_nose[0] - px) - yaw
                        )
                        olf_l = olf_r = 2.1
                        near_target = True
                    else:
                        tx, ty = self._partner_waypoints[
                            self._partner_wp_idx % len(self._partner_waypoints)
                        ]
                        if math.hypot(tx - px, ty - py) < 0.055:
                            self._partner_wp_idx += 1
                        goal_b = _wrap_angle(math.atan2(ty - py, tx - px) - yaw)
                        olf_l = olf_r = 0.12
            elif self.task in ("fpct_competition", "tube_test") and self.n_mice >= 2:
                (
                    olf_l,
                    olf_r,
                    threat,
                    novelty,
                    goal_b,
                    near_target,
                ) = compute_dominance_whole_brain_cues(
                    self,
                    agent_idx=i,
                    poses=poses,
                    t_sec=t_sec,
                    model=model,
                    data=data,
                )

            cmd, bout = self.bctrls[i].step_and_decode(
                p,
                visual_left=vis_l,
                visual_right=vis_r,
                olfactory_left=olf_l,
                olfactory_right=olf_r,
                threat_level=threat,
                novelty_level=novelty,
                goal_bearing_rad=goal_b,
                perturbations=self.perturbations if i == 0 else (),
                control_dt=dt,
                enable_wall_reflex=(self.task not in ("fpct_competition", "tube_test")),
            )
            cmds.append(cmd)
            if i == 0:
                bout0 = bout

            spd = float(p.get("horiz_speed", 0.0))
            if self.controller_mode == "whole_brain_dead_brain":
                lbl = "freeze"
            elif cmd.mode == "vte_scan":
                lbl = "vte_scan"
            elif self.task in ("fpct_competition", "tube_test"):
                if (
                    self.task == "fpct_competition"
                    and self.pellet_harvested
                    and near_target
                ):
                    lbl = "eat_pellet"
                elif threat >= 0.65:
                    lbl = "retreat"
                elif cmd.mode == "sniff" or (near_target and spd < 0.04):
                    lbl = (
                        "barrier_sniff"
                        if self.task == "fpct_competition"
                        else "retreat"
                    )
                elif spd >= 0.03:
                    lbl = "push" if abs(px) < 0.115 else "approach"
                else:
                    lbl = "rest"
            elif cmd.mode == "sniff" or (near_target and spd < 0.05):
                lbl = (
                    "head_dip"
                    if (self._in_open_edge and self.task == "elevated_plus_maze")
                    else ("nose_sniff" if self.task == "social_dyad" else "sniff")
                )
            elif self._in_open_edge and self.task == "elevated_plus_maze":
                lbl = "head_dip"
            elif self.task == "social_dyad" and spd >= 0.04:
                lbl = "social_follow"
            elif spd >= 0.11:
                lbl = "trot"
            elif spd >= 0.025:
                lbl = "walk"
            else:
                lbl = "rest"
            lbls.append(lbl)

        assert bout0 is not None
        re0 = np.asarray(bout0["rates_e"], dtype=np.float64)
        rates_top = {
            reg: round(0.5 * (float(re0[0, idx]) + float(re0[1, idx])), 4)
            for reg, idx in zip(self.HUD_REGIONS, self.hud_idx)
        }
        snr_idx = self.conn.index_of("SNr")
        scm_idx = self.conn.index_of("SCm")
        mrn_idx = self.conn.index_of("MRN")
        diag = {
            "controller_mode": self.controller_mode,
            "dynamics": self.brains[0].dynamics,
            "rates_top12": rates_top,
            "left_snr": round(float(re0[0, snr_idx]), 4),
            "right_snr": round(float(re0[1, snr_idx]), 4),
            "left_scm": round(float(re0[0, scm_idx]), 4),
            "right_scm": round(float(re0[1, scm_idx]), 4),
            "left_mrn": round(float(re0[0, mrn_idx]), 4),
            "right_mrn": round(float(re0[1, mrn_idx]), 4),
            "spikes_this_step": int(bout0.get("spikes_this_step", 0)),
            "total_spikes": int(bout0.get("total_spikes", 0)),
        }
        self.last_brain_diag = diag
        return cmds, lbls, diag


def run_mouse_behavior_task(
    config: MouseBehaviorTaskConfig | None = None,
    *,
    frame_callback: Optional[Callable[[int, Any, Any, Dict[str, Any]], None]] = None,
) -> MouseTaskResult:
    """Run a complete closed-loop MuJoCo physics rollout for one rodent behavior task."""
    mujoco = require_mujoco()
    cfg = config or MouseBehaviorTaskConfig()
    task = normalize_mouse_task(cfg.task)
    controller_mode = normalize_mouse_controller(cfg.controller_mode)
    strain = normalize_mouse_strain(cfg.strain)
    partner_strain = (
        normalize_mouse_strain(cfg.partner_strain)
        if task in MULTI_AGENT_MOUSE_TASKS
        else None
    )

    agents, xml, ctx = build_task_scene_spec(cfg)
    model = compile_mouse_mj_model(xml, agents)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    multi = len(agents) > 1
    handles = [resolve_mouse_handles(model, spec, multi_agent=multi) for spec in agents]
    controllers = [
        MouseSpinalCPGController(seed=int(cfg.seed) + idx * 31)
        for idx in range(len(agents))
    ]

    raw_dt = float(cfg.control_dt)
    raw_duration = float(cfg.duration_sec)
    if not math.isfinite(raw_dt) or raw_dt <= 0.0:
        raise ValueError(
            f"control_dt must be a finite positive number, got {cfg.control_dt!r}."
        )
    if not math.isfinite(raw_duration) or raw_duration <= 0.0:
        raise ValueError(
            f"duration_sec must be a finite positive number, got {cfg.duration_sec!r}."
        )
    dt = max(0.004, raw_dt)
    n_steps = max(1, int(round(raw_duration / dt)))

    # Instantiate task policy or Allen whole-brain controller
    brain_controller = (
        _WholeBrainTaskController(
            task=task,
            controller_mode=controller_mode,
            brain_state=cfg.brain_state,
            n_mice=len(agents),
            ctx=ctx,
            seed=int(cfg.seed),
        )
        if controller_mode != "heuristic"
        else None
    )
    of_policy = (
        _OpenFieldPolicy(ctx, cfg.seed)
        if (brain_controller is None and task == "open_field")
        else None
    )
    nor_policy = (
        _NovelObjectPolicy(ctx, cfg.seed)
        if (brain_controller is None and task == "novel_object")
        else None
    )
    forage_policy = (
        _ForagingPolicy(ctx)
        if (brain_controller is None and task == "foraging")
        else None
    )
    epm_policy = (
        _ElevatedPlusMazePolicy(ctx)
        if (brain_controller is None and task == "elevated_plus_maze")
        else None
    )
    tmaze_policy = (
        _TMazePolicy(ctx) if (brain_controller is None and task == "t_maze") else None
    )
    social_policy = (
        _SocialDyadPolicy(ctx)
        if (brain_controller is None and task == "social_dyad")
        else None
    )
    fpct_policy = (
        FPCTCompetitionPolicy(ctx, _steer_toward)
        if (brain_controller is None and task == "fpct_competition")
        else None
    )
    tube_policy = (
        TubeTestPolicy(ctx, _steer_toward)
        if (brain_controller is None and task == "tube_test")
        else None
    )
    block_body_id = (
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "movable_block")
        if task == "fpct_competition"
        else -1
    )

    frames: List[Dict[str, Any]] = []
    primary_labels: List[str] = []
    partner_labels: List[str] = []

    # Accumulators for assay-specific quantitative neuroscience metrics
    prev_xy: Optional[np.ndarray] = None
    total_dist_m = 0.0
    speeds: List[float] = []
    center_frames = 0
    thigmo_frames = 0
    novel_frames = 0
    familiar_frames = 0
    min_d_novel = float("inf")
    min_d_familiar = float("inf")
    epm_open_frames = 0
    epm_closed_frames = 0
    epm_center_frames = 0
    epm_prev_zone = "closed"
    epm_open_entries = 0
    epm_closed_entries = 0
    epm_min_z = float("inf")
    tmaze_chosen: Optional[str] = None
    social_dists: List[float] = []
    social_nose_frames = 0
    social_ano_frames = 0
    social_prox_frames = 0
    social_follow_frames = 0
    fpct_block_xs: List[float] = []
    fpct_left_push_frames = 0
    fpct_right_push_frames = 0
    tube_mid_xs: List[float] = []
    tube_first_contact: Optional[float] = None
    tube_left_start_x = float(ctx.get("left_start_x", -0.125))
    tube_right_start_x = float(ctx.get("right_start_x", 0.125))

    for step_idx in range(n_steps):
        t_sec = step_idx * dt
        cur_poses = [ctrl.read_pose(data, h) for ctrl, h in zip(controllers, handles)]
        cur_kps = [extract_mouse_keypoints_3d(data, h) for h in handles]

        brain_diag: Optional[Dict[str, Any]] = None
        if brain_controller is not None:
            cmds, lbls, brain_diag = brain_controller.step(
                cur_poses, t_sec, dt, model, data
            )
        elif task == "open_field" and of_policy is not None:
            cmd0, lbl0 = of_policy.step(cur_poses[0], t_sec, dt)
            cmds, lbls = [cmd0], [lbl0]
        elif task == "novel_object" and nor_policy is not None:
            cmd0, lbl0 = nor_policy.step(cur_poses[0], t_sec, dt)
            cmds, lbls = [cmd0], [lbl0]
        elif task == "foraging" and forage_policy is not None:
            cmd0, lbl0 = forage_policy.step(cur_poses[0], t_sec, dt, model, data)
            cmds, lbls = [cmd0], [lbl0]
        elif task == "elevated_plus_maze" and epm_policy is not None:
            cmd0, lbl0 = epm_policy.step(cur_poses[0], t_sec, dt)
            cmds, lbls = [cmd0], [lbl0]
        elif task == "t_maze" and tmaze_policy is not None:
            cmd0, lbl0 = tmaze_policy.step(cur_poses[0], t_sec, dt, model, data)
            cmds, lbls = [cmd0], [lbl0]
        elif task == "fpct_competition" and fpct_policy is not None:
            cur_block_x = (
                float(data.xpos[block_body_id, 0]) if block_body_id >= 0 else 0.0
            )
            cmds, lbls = fpct_policy.step(
                cur_poses, t_sec, dt, cur_block_x, model, data
            )
        elif task == "tube_test" and tube_policy is not None:
            cmds, lbls = tube_policy.step(cur_poses, t_sec, dt)
        else:
            assert social_policy is not None
            cmds, lbls = social_policy.step(cur_poses, cur_kps, t_sec, dt)

        post_poses = step_mice_physics(
            model, data, controllers, handles, cmds, control_dt=dt
        )
        post_kps = [extract_mouse_keypoints_3d(data, h) for h in handles]
        body_poses = [extract_mouse_body_poses(model, data, h) for h in handles]

        p0 = post_poses[0]
        pos0_xy = p0["pos"][:2]
        nose0_xy = p0["nose_pos"][:2]
        if prev_xy is not None:
            total_dist_m += float(np.linalg.norm(pos0_xy - prev_xy))
        prev_xy = pos0_xy.copy()
        speeds.append(float(p0["horiz_speed"]))
        primary_labels.append(lbls[0])
        if multi:
            partner_labels.append(lbls[1])

        # Task-specific quantitative telemetry
        if task == "open_field":
            ch = float(ctx["center_half"])
            if abs(pos0_xy[0]) <= ch and abs(pos0_xy[1]) <= ch:
                center_frames += 1
            elif max(abs(pos0_xy[0]), abs(pos0_xy[1])) >= float(ctx["half"]) - 0.075:
                thigmo_frames += 1
        elif task == "novel_object":
            dn = float(np.linalg.norm(nose0_xy - np.asarray(ctx["novel_xy"])))
            df = float(np.linalg.norm(nose0_xy - np.asarray(ctx["familiar_xy"])))
            min_d_novel = min(min_d_novel, dn)
            min_d_familiar = min(min_d_familiar, df)
            r_inv = float(ctx["investigate_radius"])
            if dn < r_inv:
                novel_frames += 1
            if df < r_inv:
                familiar_frames += 1
        elif task == "elevated_plus_maze":
            aw = float(ctx["arm_w"])
            epm_min_z = min(epm_min_z, float(p0["pos"][2]))
            if abs(pos0_xy[0]) <= aw and abs(pos0_xy[1]) <= aw:
                zone = "center"
                epm_center_frames += 1
            elif abs(pos0_xy[1]) > abs(pos0_xy[0]):
                zone = "open"
                epm_open_frames += 1
            else:
                zone = "closed"
                epm_closed_frames += 1
            if zone != epm_prev_zone:
                if zone == "open":
                    epm_open_entries += 1
                elif zone == "closed":
                    epm_closed_entries += 1
                epm_prev_zone = zone
        elif task == "t_maze":
            if tmaze_chosen is None and abs(nose0_xy[0]) > 0.080:
                tmaze_chosen = "right" if nose0_xy[0] > 0.0 else "left"
        elif task == "social_dyad":
            p1 = post_poses[1]
            d_b = float(np.linalg.norm(p0["pos"][:2] - p1["pos"][:2]))
            d_nn = float(
                np.linalg.norm(
                    np.asarray(post_kps[0]["nose"][:2])
                    - np.asarray(post_kps[1]["nose"][:2])
                )
            )
            d_ano = float(
                np.linalg.norm(
                    np.asarray(post_kps[0]["nose"][:2])
                    - np.asarray(post_kps[1]["tail_base"][:2])
                )
            )
            social_dists.append(d_b)
            if d_b < 0.14:
                social_prox_frames += 1
            if d_nn < 0.055:
                social_nose_frames += 1
            if d_ano < 0.058:
                social_ano_frames += 1
            if lbls[0] == "social_follow":
                social_follow_frames += 1
        elif task == "fpct_competition":
            post_block_x = (
                float(data.xpos[block_body_id, 0]) if block_body_id >= 0 else 0.0
            )
            fpct_block_xs.append(post_block_x)
            if lbls[0] == "push":
                fpct_left_push_frames += 1
            if multi and lbls[1] == "push":
                fpct_right_push_frames += 1
        elif task == "tube_test":
            p1 = post_poses[1]
            tube_mid_xs.append(0.5 * (float(p0["pos"][0]) + float(p1["pos"][0])))
            d_nn = float(
                np.linalg.norm(
                    np.asarray(post_kps[0]["nose"][:2])
                    - np.asarray(post_kps[1]["nose"][:2])
                )
            )
            if tube_first_contact is None and d_nn < 0.075:
                tube_first_contact = round(float(t_sec), 3)

        frame_rec = build_task_frame_record(
            step_idx=step_idx,
            t_sec=t_sec,
            task=task,
            agents=agents,
            lbls=lbls,
            post_poses=post_poses,
            post_kps=post_kps,
            body_poses=body_poses,
            qpos=data.qpos,
            brain_diag=brain_diag,
            movable_block_x=fpct_block_xs[-1] if fpct_block_xs else None,
        )
        frames.append(frame_rec)

        if frame_callback is not None:
            frame_callback(step_idx, model, data, frame_rec)

    ethogram_bouts = segment_ethogram_bouts(primary_labels, dt, subject=agents[0].name)
    if multi:
        ethogram_bouts.extend(
            segment_ethogram_bouts(partner_labels, dt, subject=agents[1].name)
        )

    metrics: Dict[str, Any] = {
        "task": task,
        "controller_mode": controller_mode,
        "duration_sec": round(n_steps * dt, 3),
        "n_frames": n_steps,
        "total_distance_m": round(total_dist_m, 4),
        "mean_speed_mps": round(float(np.mean(speeds)) if speeds else 0.0, 4),
        "peak_speed_mps": round(float(np.max(speeds)) if speeds else 0.0, 4),
        "behavior_fractions": _compute_behavior_fractions(primary_labels),
        "n_ethogram_bouts": len(ethogram_bouts),
    }
    if brain_controller is not None:
        metrics["brain_dynamics"] = brain_controller.brains[0].dynamics
        metrics["dale_violations"] = int(
            brain_controller.brains[0].count_dale_violations()
        )
        metrics["total_spikes"] = int(brain_controller.brains[0].total_spikes)

    if task == "open_field":
        metrics.update(
            {
                "center_time_pct": round(100.0 * center_frames / n_steps, 2),
                "thigmotaxis_pct": round(100.0 * thigmo_frames / n_steps, 2),
                "rear_bouts": sum(1 for b in ethogram_bouts if b["behavior"] == "rear"),
                "groom_bouts": sum(
                    1 for b in ethogram_bouts if b["behavior"] == "groom"
                ),
                "sniff_bouts": sum(
                    1 for b in ethogram_bouts if b["behavior"] == "sniff"
                ),
            }
        )
    elif task == "novel_object":
        t_nov = novel_frames * dt
        t_fam = familiar_frames * dt
        di = (t_nov - t_fam) / max(t_nov + t_fam, 1e-6)
        metrics.update(
            {
                "novel_investigation_sec": round(t_nov, 3),
                "familiar_investigation_sec": round(t_fam, 3),
                "discrimination_index": round(di, 4),
                "min_dist_novel_m": (
                    round(min_d_novel, 4) if math.isfinite(min_d_novel) else None
                ),
                "min_dist_familiar_m": (
                    round(min_d_familiar, 4) if math.isfinite(min_d_familiar) else None
                ),
            }
        )
    elif task == "foraging":
        f_src = forage_policy if forage_policy is not None else brain_controller
        if f_src is not None:
            collected_n = sum(f_src.collected)
            metrics.update(
                {
                    "pellets_collected": collected_n,
                    "total_pellets": len(f_src.pellets),
                    "collection_times_sec": list(f_src.collection_times),
                    "first_pellet_latency_sec": (
                        f_src.collection_times[0] if f_src.collection_times else None
                    ),
                }
            )
    elif task == "elevated_plus_maze":
        e_src = epm_policy if epm_policy is not None else brain_controller
        elev = float(ctx["elev"])
        metrics.update(
            {
                "open_arm_time_pct": round(100.0 * epm_open_frames / n_steps, 2),
                "closed_arm_time_pct": round(100.0 * epm_closed_frames / n_steps, 2),
                "center_time_pct": round(100.0 * epm_center_frames / n_steps, 2),
                "open_arm_entries": epm_open_entries,
                "closed_arm_entries": epm_closed_entries,
                "head_dip_bouts": int(getattr(e_src, "head_dip_bouts", 0)),
                "stayed_on_maze": bool(epm_min_z > elev - 0.02),
            }
        )
    elif task == "t_maze":
        t_src = tmaze_policy if tmaze_policy is not None else brain_controller
        baited = str(getattr(t_src, "baited_arm", ctx.get("baited_arm", "left")))
        metrics.update(
            {
                "baited_arm": baited,
                "chosen_arm": tmaze_chosen,
                "correct_choice": bool(tmaze_chosen == baited),
                "vte_duration_sec": round(float(getattr(t_src, "vte_elapsed", 0.0)), 3),
                "choice_latency_sec": getattr(t_src, "choice_time", None),
                "reward_collected": bool(getattr(t_src, "reward_collected", False)),
            }
        )
    elif task == "social_dyad":
        metrics.update(
            {
                "mean_inter_mouse_dist_m": round(
                    float(np.mean(social_dists)) if social_dists else 0.0, 4
                ),
                "min_inter_mouse_dist_m": round(
                    float(np.min(social_dists)) if social_dists else 0.0, 4
                ),
                "nose_to_nose_sec": round(social_nose_frames * dt, 3),
                "anogenital_sniff_sec": round(social_ano_frames * dt, 3),
                "social_proximity_pct": round(100.0 * social_prox_frames / n_steps, 2),
                "following_sec": round(social_follow_frames * dt, 3),
                "partner_behavior_fractions": _compute_behavior_fractions(
                    partner_labels
                ),
            }
        )
    elif task in ("fpct_competition", "tube_test"):
        dom_metrics, arena_meta = finalize_dominance_task_metrics_and_arena(
            task,
            ctx=ctx,
            dt=dt,
            frames=frames,
            ethogram_bouts=ethogram_bouts,
            partner_fractions=_compute_behavior_fractions(partner_labels),
            fpct_src=fpct_policy if fpct_policy is not None else brain_controller,
            fpct_block_xs=fpct_block_xs,
            fpct_left_push_frames=fpct_left_push_frames,
            fpct_right_push_frames=fpct_right_push_frames,
            tube_mid_xs=tube_mid_xs,
            tube_first_contact=tube_first_contact,
            tube_left_start_x=tube_left_start_x,
            tube_right_start_x=tube_right_start_x,
        )
        metrics.update(dom_metrics)
    else:
        arena_meta = {"task": task}

    if task not in ("fpct_competition", "tube_test"):
        arena_meta = build_standard_arena_meta(
            task,
            ctx=ctx,
            forage_src=forage_policy if forage_policy is not None else brain_controller,
            tmaze_src=tmaze_policy if tmaze_policy is not None else brain_controller,
        )

    return MouseTaskResult(
        task=task,
        strain=strain,
        partner_strain=partner_strain,
        duration_sec=round(n_steps * dt, 3),
        control_dt=dt,
        seed=int(cfg.seed),
        agents=[spec.name for spec in agents],
        metadata={
            "species": "Mus musculus",
            "task": task,
            "controller_mode": controller_mode,
            "task_description": MOUSE_TASK_DESCRIPTIONS[task],
            "strain": strain,
            "partner_strain": partner_strain,
            "seed": int(cfg.seed),
            "arena": arena_meta,
            "keypoints": list(MOUSE_KEYPOINT_NAMES),
            "skeleton_edges": [list(e) for e in MOUSE_SKELETON_EDGES],
            "physics_dt": float(model.opt.timestep),
            "control_dt": dt,
            "total_mass_kg": round(float(model.body_mass.sum()), 5),
        },
        metrics=metrics,
        ethogram_bouts=ethogram_bouts,
        frames=frames,
        xml=xml,
    )


# ---------------------------------------------------------------------------
# Annolid / BORIS Exporters & Offscreen Multi-Camera Video Renderer
# ---------------------------------------------------------------------------


def export_ethogram_boris_csv(result: MouseTaskResult, out_path: str | Path) -> Path:
    """Atomically write BORIS-compatible behavioral ethogram CSV from a task rollout."""
    target = Path(out_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "Observation id",
                    "Subject",
                    "Behavior",
                    "Start (s)",
                    "Stop (s)",
                    "Duration (s)",
                    "Start frame",
                    "Stop frame",
                ]
            )
            obs_id = f"mouse_mujoco_{result.task}_{result.strain}_s{result.seed}"
            for b in result.ethogram_bouts:
                writer.writerow(
                    [
                        obs_id,
                        b["subject"],
                        b["behavior"],
                        f"{b['start_sec']:.3f}",
                        f"{b['stop_sec']:.3f}",
                        f"{b['duration_sec']:.3f}",
                        b["start_frame"],
                        b["stop_frame"],
                    ]
                )
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def export_task_report_json(result: MouseTaskResult, out_path: str | Path) -> Path:
    """Atomically export task metadata, quantitative neuroscience metrics & ethogram JSON."""
    target = Path(out_path).expanduser().resolve()
    payload = {
        "metadata": result.metadata,
        "metrics": result.metrics,
        "ethogram_bouts": result.ethogram_bouts,
    }
    _atomic_write_text(target, json.dumps(payload, indent=2) + "\n")
    return target


def export_task_annolid_ndjson(result: MouseTaskResult, out_path: str | Path) -> Path:
    """Atomically export 14-keypoint 3D simulation frames as Annolid NDJSON."""
    target = Path(out_path).expanduser().resolve()
    run_meta = {
        "format": "annolid-simulation-ndjson-v1",
        "adapter": "mouse_mujoco",
        "task": result.task,
        "controller_mode": str(result.metadata.get("controller_mode") or "heuristic"),
        "strain": result.strain,
        "partner_strain": result.partner_strain,
        "arena": result.metadata.get("arena") or {"task": result.task},
        "metrics": result.metrics,
        "viewer_edges": [list(e) for e in MOUSE_SKELETON_EDGES],
    }
    lines: List[str] = []
    for f in result.frames:
        rec = {
            "version": "Annolid",
            "video_name": f"mouse_mujoco_{result.task}_{result.strain}",
            "frame_index": f["frame_index"],
            "timestamp_sec": f["time_sec"],
            "otherData": {
                "simulation": {
                    "adapter": "mouse_mujoco",
                    "run_metadata": run_meta,
                    "behavior": f["behavior"],
                    "state": {
                        "root_pos": f["root_pos"],
                        "root_euler": f["root_euler"],
                        "site_targets": f["keypoints_3d"],
                        "body_poses": f["body_poses"],
                        "qpos": f["qpos"],
                    },
                    "diagnostics": {
                        "behavior": f["behavior"],
                        "speed_mps": f["speed_mps"],
                        "contacts": f["contacts"],
                        "whisker_ranges_m": f["whisker_ranges_m"],
                    },
                }
            },
        }
        if "agents" in f:
            rec["otherData"]["simulation"]["agents"] = f["agents"]
        if "brain" in f:
            rec["otherData"]["simulation"]["diagnostics"]["brain"] = f["brain"]
        if "movable_block_x_m" in f:
            bx = float(f["movable_block_x_m"])
            rec["otherData"]["simulation"]["movable_block_x_m"] = bx
            rec["otherData"]["simulation"]["diagnostics"]["movable_block_x_m"] = bx
        lines.append(json.dumps(rec))
    _atomic_write_text(target, "\n".join(lines) + "\n")
    return target


def _draw_hud(
    frame_rgb: np.ndarray,
    *,
    task: str,
    strain: str,
    t_sec: float,
    behavior: str,
    speed_mps: float,
    extra_note: str = "",
) -> np.ndarray:
    """Stamp clean neuroscience telemetry HUD onto rendered video frames."""
    try:
        import cv2  # type: ignore
    except ImportError:
        return frame_rgb

    img = frame_rgb.copy()
    h, w = img.shape[:2]
    bar_h = max(40, int(h * 0.085))
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.76, img, 0.24, 0.0, img)

    title = f"Mus musculus MuJoCo | {task.replace('_', ' ').title()} ({strain})"
    status = f"t={t_sec:5.2f}s  state={behavior.upper()}  v={speed_mps * 100:4.1f} cm/s"
    if extra_note:
        status += f"  |  {extra_note}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale_t = max(0.45, w / 1500.0)
    cv2.putText(
        img,
        title,
        (14, int(bar_h * 0.45)),
        font,
        scale_t,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        status,
        (14, int(bar_h * 0.84)),
        font,
        scale_t * 0.88,
        (142, 228, 175),
        1,
        cv2.LINE_AA,
    )
    return img


def render_mouse_task_video(
    config: MouseBehaviorTaskConfig,
    *,
    out_video: str | Path | None = None,
    keyframe_dir: str | Path | None = None,
    camera: str = "cam_iso",
    split_overhead: bool = True,
    width: int = 960,
    height: int = 540,
    fps: int = 25,
    annotate_hud: bool = True,
) -> Tuple[MouseTaskResult, List[Path]]:
    """Run a MuJoCo mouse behavior task while rendering offscreen MP4 video & keyframe PNGs."""
    mujoco = require_mujoco()
    import imageio.v2 as imageio  # type: ignore

    if not math.isfinite(float(config.control_dt)) or float(config.control_dt) <= 0.0:
        raise ValueError(f"control_dt must be positive, got {config.control_dt!r}")
    eff_dt = max(0.004, float(config.control_dt))
    stride = max(1, int(round(1.0 / (max(1, fps) * eff_dt))))
    panel_w = width // 2 if split_overhead else width
    panel_h = height

    renderer_holder: Dict[str, Any] = {}
    frames_out: List[np.ndarray] = []
    saved_paths: List[Path] = []

    def on_frame(step_idx: int, model: Any, data: Any, rec: Dict[str, Any]) -> None:
        if step_idx % stride != 0:
            return
        if "r" not in renderer_holder:
            renderer_holder["r"] = mujoco.Renderer(model, height=panel_h, width=panel_w)
            opt = mujoco.MjvOption()
            opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
            opt.geomgroup[3] = 0
            opt.geomgroup[4] = 0
            renderer_holder["opt"] = opt
        r = renderer_holder["r"]
        opt = renderer_holder["opt"]
        cam_main = (
            "cam_epm_iso"
            if (
                config.task == "elevated_plus_maze"
                and camera == "cam_iso"
                and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_epm_iso")
                >= 0
            )
            else camera
        )
        r.update_scene(data, camera=cam_main, scene_option=opt)
        img_left = r.render()
        if split_overhead:
            r.update_scene(data, camera="cam_overhead", scene_option=opt)
            img_right = r.render()
            comp = np.concatenate([img_left, img_right], axis=1)
        else:
            comp = img_left

        if annotate_hud:
            extra = ""
            if "agents" in rec:
                agent_items = list(rec["agents"].items())
                if len(agent_items) >= 2:
                    partner_name, partner_info = agent_items[1]
                    b2 = str(partner_info.get("behavior", ""))
                    extra = f"{partner_name}={b2.upper()}"
            if "movable_block_x_m" in rec:
                bx_cm = float(rec["movable_block_x_m"]) * 100.0
                extra = f"{extra}  blk={bx_cm:+.1f}cm".strip()
            comp = _draw_hud(
                comp,
                task=normalize_mouse_task(config.task),
                strain=normalize_mouse_strain(config.strain),
                t_sec=float(rec["time_sec"]),
                behavior=str(rec["behavior"]),
                speed_mps=float(rec["speed_mps"]),
                extra_note=extra,
            )
        frames_out.append(comp)

    try:
        result = run_mouse_behavior_task(config, frame_callback=on_frame)
    finally:
        r_obj = renderer_holder.get("r")
        if r_obj is not None:
            r_obj.close()

    if out_video is not None and frames_out:
        vpath = Path(out_video).expanduser().resolve()
        vpath.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(vpath), frames_out, fps=fps)
        saved_paths.append(vpath)

    if keyframe_dir is not None and frames_out:
        kdir = Path(keyframe_dir).expanduser().resolve()
        kdir.mkdir(parents=True, exist_ok=True)
        # Save 3 representative frames (early, mid, peak/late) plus a 2x2 contact sheet!
        n_f = len(frames_out)
        picks = sorted(
            {min(n_f - 1, max(0, int(n_f * frac))) for frac in (0.15, 0.42, 0.68, 0.88)}
        )
        for pi, fi in enumerate(picks):
            kp = kdir / f"{result.task}_{result.strain}_kf{pi + 1}.png"
            imageio.imwrite(str(kp), frames_out[fi])
            saved_paths.append(kp)
        if len(picks) >= 4:
            top_row = np.concatenate(
                [frames_out[picks[0]], frames_out[picks[1]]], axis=1
            )
            bot_row = np.concatenate(
                [frames_out[picks[2]], frames_out[picks[3]]], axis=1
            )
            sheet = np.concatenate([top_row, bot_row], axis=0)
            sp = kdir / f"{result.task}_{result.strain}_contact_sheet.png"
            imageio.imwrite(str(sp), sheet)
            saved_paths.append(sp)

    return result, saved_paths


__all__ = [
    "MOUSE_CONTROLLER_DISPLAY_NAMES",
    "MOUSE_TASK_DESCRIPTIONS",
    "MULTI_AGENT_MOUSE_TASKS",
    "SUPPORTED_MOUSE_CONTROLLERS",
    "SUPPORTED_MOUSE_TASKS",
    "MouseBehaviorTaskConfig",
    "MouseTaskResult",
    "build_task_scene_spec",
    "export_ethogram_boris_csv",
    "export_task_annolid_ndjson",
    "export_task_report_json",
    "normalize_mouse_controller",
    "normalize_mouse_task",
    "render_mouse_task_video",
    "run_mouse_behavior_task",
    "segment_ethogram_bouts",
]
