"""MuJoCo dominance competition tasks (FPCT & Tube Test): scenes, policies & metrics.

Kept as a focused sibling of ``annolid.simulation.mouse_mujoco_tasks`` so all
simulation modules remain modular and within repository LOC caps. All ``mujoco``
imports are strictly lazy for lean Annolid installs.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from annolid.simulation.mouse_mujoco import (
    MouseAgentSpec,
    MouseMotorCommand,
    build_mouse_mjcf,
    require_mujoco,
)


def _wrap_angle(rad: float) -> float:
    return (float(rad) + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def build_dominance_task_scene_spec(
    task: str,
    *,
    strain: str,
    partner_strain: str,
    cfg: Any,
    rng: np.random.Generator,
) -> Tuple[List[MouseAgentSpec], str, Dict[str, Any]]:
    """Return ``(agent_specs, mjcf_xml, task_context)`` for ``fpct_competition`` or ``tube_test``."""
    if task == "fpct_competition":
        corridor_half = 0.24
        corridor_w = 0.044  # 8.8 cm wide corridor (Liu, Chen & Chen 2025 FPCT)
        wall_h = 0.088
        wt = 0.005
        block_half_x = 0.014
        block_half_y = 0.036
        block_range = 0.095
        if cfg.randomize_episode:
            dominant_side = "left" if rng.random() < 0.5 else "right"
            lx = -0.130 + float(rng.uniform(-0.015, 0.015))
            rx = 0.130 + float(rng.uniform(-0.015, 0.015))
            ly = float(rng.uniform(-0.006, 0.006))
            ry = float(rng.uniform(-0.006, 0.006))
            lyaw = float(rng.uniform(-0.10, 0.10))
            ryaw = math.pi + float(rng.uniform(-0.10, 0.10))
        else:
            dominant_side = "left" if (int(cfg.seed) % 2 == 1) else "right"
            lx, ly, lyaw = -0.130, 0.0, 0.0
            rx, ry, ryaw = 0.130, 0.0, math.pi

        world_xml = f"""
    <!-- FPCT linear acrylic corridor (translucent front wall for side-view inspection) -->
    <geom name="fpct_wall_north" type="box" pos="0 {corridor_w + wt:.4f} {wall_h * 0.5:.4f}" size="{corridor_half + wt * 2:.4f} {wt:.4f} {wall_h * 0.5:.4f}" material="mat_wall" friction="0.35 0.01 0.005"/>
    <geom name="fpct_wall_south" type="box" pos="0 {-(corridor_w + wt):.4f} {wall_h * 0.5:.4f}" size="{corridor_half + wt * 2:.4f} {wt:.4f} {wall_h * 0.5:.4f}" material="mat_wall_clear" friction="0.35 0.01 0.005"/>
    <geom name="fpct_wall_west" type="box" pos="{-(corridor_half + wt):.4f} 0 {wall_h * 0.5:.4f}" size="{wt:.4f} {corridor_w + wt * 2:.4f} {wall_h * 0.5:.4f}" material="mat_wall" friction="0.35 0.01 0.005"/>
    <geom name="fpct_wall_east" type="box" pos="{corridor_half + wt:.4f} 0 {wall_h * 0.5:.4f}" size="{wt:.4f} {corridor_w + wt * 2:.4f} {wall_h * 0.5:.4f}" material="mat_wall" friction="0.35 0.01 0.005"/>
    <!-- Central food trough floor marker & contested pellet -->
    <geom name="fpct_trough_mark" type="box" pos="0 0 0.0004" size="0.022 0.022 0.0004" rgba="0.88 0.72 0.34 0.35" contype="0" conaffinity="0"/>
    <body name="fpct_pellet" pos="0 0 0.0050">
      <geom name="geom_fpct_pellet" type="sphere" size="0.0055" material="mat_pellet" contype="0" conaffinity="0"/>
    </body>
    <!-- 1-DOF prismatic sliding transparent acrylic barrier block -->
    <body name="movable_block" pos="0 0 0.028">
      <inertial pos="0 0 0" mass="0.015" diaginertia="1.2e-5 1.0e-5 1.4e-5"/>
      <joint name="block_slide_x" type="slide" axis="1 0 0" range="{-block_range:.4f} {block_range:.4f}" damping="0.45" frictionloss="0.012"/>
      <geom name="geom_movable_block" type="box" size="{block_half_x:.4f} {block_half_y:.4f} 0.022" rgba="0.72 0.86 0.96 0.42" friction="0.35 0.01 0.005"/>
      <geom name="geom_block_rail_top" type="box" pos="0 0 0.021" size="{block_half_x + 0.0005:.4f} {block_half_y + 0.0005:.4f} 0.002" rgba="0.30 0.52 0.74 0.85" contype="0" conaffinity="0"/>
      <site name="site_movable_block" pos="0 0 0" size="0.003" rgba="0.2 0.6 0.9 0.0"/>
    </body>"""
        extra_cams = """    <camera name="cam_corridor_side" pos="0.0 -0.44 0.14" xyaxes="1 0 0 0 0.26 0.96" fovy="42"/>"""
        agents = [
            MouseAgentSpec(
                name="contender_left",
                strain=strain,
                start_pos=(lx, ly, 0.0242),
                start_yaw=lyaw,
                mesh_dir=cfg.mesh_dir,
            ),
            MouseAgentSpec(
                name="contender_right",
                strain=partner_strain,
                start_pos=(rx, ry, 0.0242),
                start_yaw=ryaw,
                mesh_dir=cfg.partner_mesh_dir,
            ),
        ]
        xml = build_mouse_mjcf(
            agents,
            world_body_xml=world_xml,
            extra_cameras_xml=extra_cams,
            floor_size=(0.36, 0.26),
        )
        ctx = {
            "corridor_half": corridor_half,
            "corridor_w": corridor_w,
            "block_half_x": block_half_x,
            "block_range": block_range,
            "pellet_xy": (0.0, 0.0),
            "dominant_side": dominant_side,
            "randomize_episode": bool(cfg.randomize_episode),
            "seed": int(cfg.seed),
        }
        return agents, xml, ctx

    # tube_test
    corridor_half = 0.24
    corridor_w = 0.025  # 5.0 cm narrow dominance tube corridor (strict head-to-head)
    wall_h = 0.072
    wt = 0.005
    if cfg.randomize_episode:
        dominant_side = "left" if rng.random() < 0.5 else "right"
        lx = -0.125 + float(rng.uniform(-0.015, 0.015))
        rx = 0.125 + float(rng.uniform(-0.015, 0.015))
        ly = float(rng.uniform(-0.004, 0.004))
        ry = float(rng.uniform(-0.004, 0.004))
        lyaw = float(rng.uniform(-0.08, 0.08))
        ryaw = math.pi + float(rng.uniform(-0.08, 0.08))
    else:
        dominant_side = "left" if (int(cfg.seed) % 2 == 1) else "right"
        lx, ly, lyaw = -0.125, 0.0, 0.0
        rx, ry, ryaw = 0.125, 0.0, math.pi

    world_xml = f"""
    <!-- Dominance Tube Test narrow transparent corridor -->
    <geom name="tube_wall_north" type="box" pos="0 {corridor_w + wt:.4f} {wall_h * 0.5:.4f}" size="{corridor_half + wt * 2:.4f} {wt:.4f} {wall_h * 0.5:.4f}" material="mat_wall" friction="0.30 0.01 0.005"/>
    <geom name="tube_wall_south" type="box" pos="0 {-(corridor_w + wt):.4f} {wall_h * 0.5:.4f}" size="{corridor_half + wt * 2:.4f} {wt:.4f} {wall_h * 0.5:.4f}" material="mat_wall_clear" friction="0.30 0.01 0.005"/>
    <geom name="tube_wall_west" type="box" pos="{-(corridor_half + wt):.4f} 0 {wall_h * 0.5:.4f}" size="{wt:.4f} {corridor_w + wt * 2:.4f} {wall_h * 0.5:.4f}" material="mat_wall" friction="0.30 0.01 0.005"/>
    <geom name="tube_wall_east" type="box" pos="{corridor_half + wt:.4f} 0 {wall_h * 0.5:.4f}" size="{wt:.4f} {corridor_w + wt * 2:.4f} {wall_h * 0.5:.4f}" material="mat_wall" friction="0.30 0.01 0.005"/>
    <!-- Midline threshold stripe -->
    <geom name="tube_midline_mark" type="box" pos="0 0 0.0004" size="0.003 {corridor_w:.4f} 0.0004" rgba="0.86 0.36 0.28 0.55" contype="0" conaffinity="0"/>"""
    extra_cams = """    <camera name="cam_corridor_side" pos="0.0 -0.42 0.13" xyaxes="1 0 0 0 0.25 0.97" fovy="42"/>"""
    agents = [
        MouseAgentSpec(
            name="contender_left",
            strain=strain,
            start_pos=(lx, ly, 0.0242),
            start_yaw=lyaw,
            mesh_dir=cfg.mesh_dir,
        ),
        MouseAgentSpec(
            name="contender_right",
            strain=partner_strain,
            start_pos=(rx, ry, 0.0242),
            start_yaw=ryaw,
            mesh_dir=cfg.partner_mesh_dir,
        ),
    ]
    xml = build_mouse_mjcf(
        agents,
        world_body_xml=world_xml,
        extra_cameras_xml=extra_cams,
        floor_size=(0.36, 0.24),
    )
    ctx = {
        "corridor_half": corridor_half,
        "corridor_w": corridor_w,
        "left_start_x": lx,
        "right_start_x": rx,
        "dominant_side": dominant_side,
        "randomize_episode": bool(cfg.randomize_episode),
        "seed": int(cfg.seed),
    }
    return agents, xml, ctx


class FPCTCompetitionPolicy:
    """Closed-loop Food Pellet Competition Test (FPCT) policy with a 1-DOF sliding block."""

    def __init__(
        self,
        ctx: Mapping[str, Any],
        steer_fn: Callable[..., Tuple[MouseMotorCommand, float, float]],
    ) -> None:
        self._steer = steer_fn
        self.dominant_side = str(ctx.get("dominant_side", "left"))
        self.pellet_xy = np.asarray(ctx.get("pellet_xy", (0.0, 0.0)), dtype=np.float64)
        self.block_half_x = float(ctx.get("block_half_x", 0.014))
        self.sniff_elapsed = 0.0
        self._sniff_started = False
        self.pellet_harvested = False
        self.pellet_harvest_latency_sec: Optional[float] = None
        self.pellet_harvester: Optional[str] = None

    def step(
        self,
        poses: Sequence[Mapping[str, Any]],
        t_sec: float,
        dt: float,
        block_x: float,
        model: Any,
        data: Any,
    ) -> Tuple[List[MouseMotorCommand], List[str]]:
        mujoco = require_mujoco()
        p_l, p_r = poses[0], poses[1]
        l_xy = np.asarray(p_l["pos"][:2], dtype=np.float64)
        r_xy = np.asarray(p_r["pos"][:2], dtype=np.float64)
        l_nose = np.asarray(p_l["nose_pos"][:2], dtype=np.float64)
        r_nose = np.asarray(p_r["nose_pos"][:2], dtype=np.float64)

        d_l_block = abs((block_x - self.block_half_x) - float(l_nose[0]))
        d_r_block = abs(float(r_nose[0]) - (block_x + self.block_half_x))

        # Check pellet harvest once block uncovers the central food trough
        if not self.pellet_harvested and abs(block_x) >= 0.028:
            d_l_pel = float(np.linalg.norm(l_nose - self.pellet_xy))
            d_r_pel = float(np.linalg.norm(r_nose - self.pellet_xy))
            if block_x > 0.0 and d_l_pel < 0.055:
                self.pellet_harvested = True
                self.pellet_harvest_latency_sec = round(float(t_sec), 3)
                self.pellet_harvester = "contender_left"
            elif block_x < 0.0 and d_r_pel < 0.055:
                self.pellet_harvested = True
                self.pellet_harvest_latency_sec = round(float(t_sec), 3)
                self.pellet_harvester = "contender_right"
            if self.pellet_harvested and model is not None and data is not None:
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fpct_pellet")
                if bid >= 0:
                    model.body_pos[bid, 2] = -0.50
                    mujoco.mj_forward(model, data)

        # Brief initial barrier-hole sniffing upon arriving at transparent divider
        if not self.pellet_harvested and min(d_l_block, d_r_block) < 0.036:
            self._sniff_started = True
        if (
            not self.pellet_harvested
            and self._sniff_started
            and self.sniff_elapsed < 0.35
        ):
            self.sniff_elapsed += dt
            cmd_l = MouseMotorCommand(
                mode="sniff",
                turn_rate_rad_s=_clamp(-2.0 * _wrap_angle(p_l["yaw"]), -1.5, 1.5),
            )
            cmd_r = MouseMotorCommand(
                mode="sniff",
                turn_rate_rad_s=_clamp(
                    -2.0 * _wrap_angle(p_r["yaw"] - math.pi), -1.5, 1.5
                ),
            )
            return [cmd_l, cmd_r], ["barrier_sniff", "barrier_sniff"]

        if self.pellet_harvested:
            if self.pellet_harvester == "contender_left":
                return [
                    MouseMotorCommand(mode="sniff"),
                    MouseMotorCommand(mode="rest"),
                ], ["eat_pellet", "retreat"]
            return [
                MouseMotorCommand(mode="rest"),
                MouseMotorCommand(mode="sniff"),
            ], ["retreat", "eat_pellet"]

        left_dom = self.dominant_side == "left"
        pulse = 1.0 + 0.12 * math.sin(2.5 * t_sec)
        left_yielded = (not left_dom) and block_x <= -0.032
        right_yielded = left_dom and block_x >= 0.032

        if left_yielded:
            cmd_l = MouseMotorCommand(mode="rest")
            lbl_l = "retreat"
        else:
            spd_l = (0.21 * pulse) if left_dom else (0.10 if t_sec < 1.6 else 0.04)
            cmd_l, _, _ = self._steer(
                l_xy,
                p_l["yaw"],
                (block_x + 0.055, 0.0),
                max_speed=spd_l,
                slow_radius=0.025,
                mode="trot" if spd_l >= 0.14 else "walk",
            )
            lbl_l = "push" if d_l_block < 0.045 else "approach"

        if right_yielded:
            cmd_r = MouseMotorCommand(mode="rest")
            lbl_r = "retreat"
        else:
            spd_r = (
                (0.21 * pulse) if (not left_dom) else (0.10 if t_sec < 1.6 else 0.04)
            )
            cmd_r, _, _ = self._steer(
                r_xy,
                p_r["yaw"],
                (block_x - 0.055, 0.0),
                max_speed=spd_r,
                slow_radius=0.025,
                mode="trot" if spd_r >= 0.14 else "walk",
            )
            lbl_r = "push" if d_r_block < 0.045 else "approach"

        return [cmd_l, cmd_r], [lbl_l, lbl_r]


class TubeTestPolicy:
    """Closed-loop narrow-corridor Dominance Tube Test policy (approach, push, resist & retreat)."""

    def __init__(
        self,
        ctx: Mapping[str, Any],
        steer_fn: Callable[..., Tuple[MouseMotorCommand, float, float]],
    ) -> None:
        self._steer = steer_fn
        self.dominant_side = str(ctx.get("dominant_side", "left"))
        self.contact_elapsed = 0.0
        self.first_contact_time: Optional[float] = None

    def step(
        self,
        poses: Sequence[Mapping[str, Any]],
        t_sec: float,
        dt: float,
    ) -> Tuple[List[MouseMotorCommand], List[str]]:
        p_l, p_r = poses[0], poses[1]
        l_xy = np.asarray(p_l["pos"][:2], dtype=np.float64)
        r_xy = np.asarray(p_r["pos"][:2], dtype=np.float64)
        l_nose = np.asarray(p_l["nose_pos"][:2], dtype=np.float64)
        r_nose = np.asarray(p_r["nose_pos"][:2], dtype=np.float64)

        d_nn = float(np.linalg.norm(l_nose - r_nose))
        in_contact = d_nn < 0.075
        if in_contact:
            if self.first_contact_time is None:
                self.first_contact_time = round(float(t_sec), 3)
            self.contact_elapsed += dt

        left_dom = self.dominant_side == "left"
        if not in_contact:
            cmd_l, _, _ = self._steer(
                l_xy, p_l["yaw"], (0.04, 0.0), max_speed=0.17, slow_radius=0.03
            )
            cmd_r, _, _ = self._steer(
                r_xy, p_r["yaw"], (-0.04, 0.0), max_speed=0.17, slow_radius=0.03
            )
            return [cmd_l, cmd_r], ["approach", "approach"]

        sub_yielding = self.contact_elapsed >= 0.55
        if left_dom:
            cmd_l, _, _ = self._steer(
                l_xy,
                p_l["yaw"],
                (min(0.18, float(r_xy[0]) + 0.06), 0.0),
                max_speed=0.19,
                slow_radius=0.025,
                mode="trot",
            )
            lbl_l = "push"
            if sub_yielding:
                cmd_r = MouseMotorCommand(mode="rest")
                lbl_r = "retreat"
            else:
                cmd_r, _, _ = self._steer(
                    r_xy,
                    p_r["yaw"],
                    (max(-0.18, float(l_xy[0]) - 0.04), 0.0),
                    max_speed=0.09,
                    slow_radius=0.03,
                    mode="walk",
                )
                lbl_r = "resist"
        else:
            cmd_r, _, _ = self._steer(
                r_xy,
                p_r["yaw"],
                (max(-0.18, float(l_xy[0]) - 0.06), 0.0),
                max_speed=0.19,
                slow_radius=0.025,
                mode="trot",
            )
            lbl_r = "push"
            if sub_yielding:
                cmd_l = MouseMotorCommand(mode="rest")
                lbl_l = "retreat"
            else:
                cmd_l, _, _ = self._steer(
                    l_xy,
                    p_l["yaw"],
                    (min(0.18, float(r_xy[0]) + 0.04), 0.0),
                    max_speed=0.09,
                    slow_radius=0.03,
                    mode="walk",
                )
                lbl_l = "resist"

        return [cmd_l, cmd_r], [lbl_l, lbl_r]


def compute_dominance_whole_brain_cues(
    controller: Any,
    *,
    agent_idx: int,
    poses: Sequence[Mapping[str, Any]],
    t_sec: float,
    model: Any,
    data: Any,
) -> Tuple[float, float, float, float, float, bool]:
    """Compute ``(olf_l, olf_r, threat, novelty, goal_b, near_target)`` for dominance tasks."""
    mujoco = require_mujoco()
    p = poses[agent_idx]
    px, py = float(p["pos"][0]), float(p["pos"][1])
    nose_xy = np.asarray(p.get("nose_pos", p["pos"])[:2], dtype=np.float64)
    yaw = float(p["yaw"])
    other = poses[1 - agent_idx]
    olf_l = olf_r = threat = novelty = goal_b = 0.0
    near_target = False

    if controller.task == "fpct_competition":
        bid_blk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "movable_block")
        block_x = float(data.xpos[bid_blk, 0]) if bid_blk >= 0 else 0.0
        is_dom = (controller.dominant_side == "left" and agent_idx == 0) or (
            controller.dominant_side == "right" and agent_idx == 1
        )
        pel_xy = np.asarray(
            controller.ctx.get("pellet_xy", (0.0, 0.0)), dtype=np.float64
        )
        if not controller.pellet_harvested and abs(block_x) >= 0.028:
            d_pel = float(np.linalg.norm(nose_xy - pel_xy))
            if d_pel < 0.055 and (
                (block_x > 0.0 and agent_idx == 0) or (block_x < 0.0 and agent_idx == 1)
            ):
                controller.pellet_harvested = True
                controller.pellet_harvest_latency_sec = round(float(t_sec), 3)
                controller.pellet_harvester = (
                    "contender_left" if agent_idx == 0 else "contender_right"
                )
                pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fpct_pellet")
                if pid >= 0:
                    model.body_pos[pid, 2] = -0.50
                    mujoco.mj_forward(model, data)
        tgt_x = block_x + (0.06 if agent_idx == 0 else -0.06)
        goal_b = _wrap_angle(math.atan2(0.0 - py, tgt_x - px) - yaw)
        d_blk = abs(block_x - float(nose_xy[0]))
        novelty = float(np.clip(1.0 - d_blk / 0.24, 0.25, 0.95))
        if controller.pellet_harvested and is_dom:
            olf_l = olf_r = 2.15
            near_target = True
        elif not is_dom and (
            (controller.dominant_side == "left" and block_x > 0.025)
            or (controller.dominant_side == "right" and block_x < -0.025)
        ):
            threat = 0.72
            olf_l = olf_r = 0.15
        else:
            olf_l = olf_r = 0.45 if is_dom else 0.22
    else:
        other_nose = np.asarray(
            other.get("nose_pos", other["pos"])[:2], dtype=np.float64
        )
        d_nn = float(np.linalg.norm(nose_xy - other_nose))
        if d_nn < 0.075 and controller.first_contact_time is None:
            controller.first_contact_time = round(float(t_sec), 3)
        is_dom = (controller.dominant_side == "left" and agent_idx == 0) or (
            controller.dominant_side == "right" and agent_idx == 1
        )
        tgt_x = float(other["pos"][0]) + (0.05 if agent_idx == 0 else -0.05)
        goal_b = _wrap_angle(math.atan2(0.0 - py, tgt_x - px) - yaw)
        novelty = float(np.clip(1.0 - d_nn / 0.26, 0.25, 0.95))
        if d_nn < 0.075 and not is_dom:
            threat = 0.78
            olf_l = olf_r = 1.9
            near_target = True
        else:
            olf_l = olf_r = 0.25

    return olf_l, olf_r, threat, novelty, goal_b, near_target


def finalize_dominance_task_metrics_and_arena(
    task: str,
    *,
    ctx: Mapping[str, Any],
    dt: float,
    frames: Sequence[Mapping[str, Any]],
    ethogram_bouts: Sequence[Mapping[str, Any]],
    partner_fractions: Dict[str, float],
    fpct_src: Any = None,
    fpct_block_xs: Sequence[float] = (),
    fpct_left_push_frames: int = 0,
    fpct_right_push_frames: int = 0,
    tube_mid_xs: Sequence[float] = (),
    tube_first_contact: Optional[float] = None,
    tube_left_start_x: float = -0.125,
    tube_right_start_x: float = 0.125,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build dominance assay metrics dict and arena metadata dict."""
    if task == "fpct_competition":
        final_bx = float(fpct_block_xs[-1]) if fpct_block_xs else 0.0
        max_abs_bx = max((abs(v) for v in fpct_block_xs), default=0.0)
        harvester = getattr(fpct_src, "pellet_harvester", None)
        if harvester is not None:
            winner = str(harvester)
        elif final_bx >= 0.010:
            winner = "contender_left"
        elif final_bx <= -0.010:
            winner = "contender_right"
        else:
            winner = "draw"
        metrics = {
            "block_displacement_x_m": round(final_bx, 5),
            "max_abs_block_disp_m": round(max_abs_bx, 5),
            "contender_left_push_sec": round(fpct_left_push_frames * dt, 3),
            "contender_right_push_sec": round(fpct_right_push_frames * dt, 3),
            "pellet_harvested": bool(getattr(fpct_src, "pellet_harvested", False)),
            "pellet_harvest_latency_sec": getattr(
                fpct_src, "pellet_harvest_latency_sec", None
            ),
            "winner": winner,
            "partner_behavior_fractions": partner_fractions,
        }
        arena_meta = {
            "task": task,
            "corridor_half": float(ctx["corridor_half"]),
            "corridor_w": float(ctx["corridor_w"]),
            "block_range": float(ctx["block_range"]),
            "pellet_xy": [float(v) for v in ctx["pellet_xy"]],
            "pellet_harvest_latency_sec": getattr(
                fpct_src, "pellet_harvest_latency_sec", None
            ),
        }
        return metrics, arena_meta

    # tube_test
    last_l_x = float(frames[-1]["agents"]["contender_left"]["root_pos"][0])
    last_r_x = float(frames[-1]["agents"]["contender_right"]["root_pos"][0])
    left_adv = last_l_x - tube_left_start_x
    right_adv = tube_right_start_x - last_r_x
    mean_mid_x = float(np.mean(tube_mid_xs)) if tube_mid_xs else 0.0
    if left_adv > right_adv + 0.015:
        winner = "contender_left"
    elif right_adv > left_adv + 0.015:
        winner = "contender_right"
    else:
        winner = "draw"
    metrics = {
        "first_contact_latency_sec": tube_first_contact,
        "mean_centerline_x_m": round(mean_mid_x, 5),
        "contender_left_advance_m": round(left_adv, 5),
        "contender_right_advance_m": round(right_adv, 5),
        "push_bouts": sum(1 for b in ethogram_bouts if b["behavior"] == "push"),
        "retreat_bouts": sum(1 for b in ethogram_bouts if b["behavior"] == "retreat"),
        "winner": winner,
        "partner_behavior_fractions": partner_fractions,
    }
    arena_meta = {
        "task": task,
        "corridor_half": float(ctx["corridor_half"]),
        "corridor_w": float(ctx["corridor_w"]),
    }
    return metrics, arena_meta


def build_task_frame_record(
    *,
    step_idx: int,
    t_sec: float,
    task: str,
    agents: Sequence[Any],
    lbls: Sequence[str],
    post_poses: Sequence[Mapping[str, Any]],
    post_kps: Sequence[Mapping[str, Any]],
    body_poses: Sequence[Mapping[str, Any]],
    qpos: Any,
    brain_diag: Optional[Dict[str, Any]] = None,
    movable_block_x: Optional[float] = None,
) -> Dict[str, Any]:
    """Assemble one serialized simulation frame dictionary."""
    p0 = post_poses[0]
    frame_rec: Dict[str, Any] = {
        "frame_index": step_idx,
        "time_sec": round(t_sec, 4),
        "behavior": lbls[0],
        "root_pos": [round(float(v), 6) for v in p0["pos"]],
        "root_euler": [
            round(float(p0["roll"]), 5),
            round(float(p0["pitch"]), 5),
            round(float(p0["yaw"]), 5),
        ],
        "speed_mps": round(float(p0["horiz_speed"]), 5),
        "contacts": {k: round(float(v), 4) for k, v in p0["contacts"].items()},
        "whisker_ranges_m": {k: round(float(v), 4) for k, v in p0["ranges"].items()},
        "keypoints_3d": post_kps[0],
        "body_poses": body_poses[0],
        "qpos": [round(float(v), 5) for v in qpos[: min(40, len(qpos))]],
    }
    if len(agents) > 1:
        frame_rec["agents"] = {
            agents[i].name: {
                "strain": agents[i].strain,
                "behavior": lbls[i],
                "root_pos": [round(float(v), 6) for v in post_poses[i]["pos"]],
                "root_euler": [
                    round(float(post_poses[i]["roll"]), 5),
                    round(float(post_poses[i]["pitch"]), 5),
                    round(float(post_poses[i]["yaw"]), 5),
                ],
                "speed_mps": round(float(post_poses[i]["horiz_speed"]), 5),
                "contacts": {
                    k: round(float(v), 4) for k, v in post_poses[i]["contacts"].items()
                },
                "keypoints_3d": post_kps[i],
                "body_poses": body_poses[i],
            }
            for i in range(len(agents))
        }
    if brain_diag is not None:
        frame_rec["brain"] = brain_diag
    if task == "fpct_competition" and movable_block_x is not None:
        frame_rec["movable_block_x_m"] = round(float(movable_block_x), 5)
    return frame_rec


def build_standard_arena_meta(
    task: str,
    *,
    ctx: Mapping[str, Any],
    forage_src: Any = None,
    tmaze_src: Any = None,
) -> Dict[str, Any]:
    """Build arena metadata payload for the 6 core MuJoCo mouse behavior tasks."""
    arena_meta: Dict[str, Any] = {"task": task}
    if task == "open_field":
        arena_meta.update(
            {
                "half": float(ctx["half"]),
                "center_half": float(ctx["center_half"]),
            }
        )
    elif task == "novel_object":
        arena_meta.update(
            {
                "half": float(ctx["half"]),
                "familiar_xy": [float(v) for v in ctx["familiar_xy"]],
                "novel_xy": [float(v) for v in ctx["novel_xy"]],
                "investigate_radius": float(ctx["investigate_radius"]),
            }
        )
    elif task == "foraging":
        arena_meta.update(
            {
                "half": float(ctx["half"]),
                "pellets": [[float(x), float(y)] for x, y in ctx["pellets"]],
                "pellet_collected_times_sec": list(
                    getattr(
                        forage_src,
                        "pellet_collected_times",
                        [None] * len(ctx["pellets"]),
                    )
                ),
                "collection_times_sec": list(
                    getattr(forage_src, "collection_times", [])
                ),
            }
        )
    elif task == "elevated_plus_maze":
        arena_meta.update(
            {
                "elev": float(ctx["elev"]),
                "arm_len": float(ctx["arm_len"]),
                "arm_w": float(ctx["arm_w"]),
            }
        )
    elif task == "t_maze":
        arena_meta.update(
            {
                "baited_arm": str(ctx["baited_arm"]),
                "reward_xy": [float(v) for v in ctx["reward_xy"]],
                "arm_w": float(ctx["arm_w"]),
                "stem_len": 0.28,
                "goal_len": float(ctx["goal_len"]),
                "reward_collected_time_sec": getattr(
                    tmaze_src, "reward_collected_time", None
                ),
            }
        )
    else:
        arena_meta["half"] = float(ctx.get("half", 0.21))
    return arena_meta
