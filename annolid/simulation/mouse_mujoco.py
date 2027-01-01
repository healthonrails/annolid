"""Physically simulated *Mus musculus* MuJoCo digital twin, MJCF builder & CPG controller.

Bridges Annolid's Blender hyper-realistic mouse digital twin (``agouti``, ``c57bl6``,
``balbc``) into real MuJoCo rigid-body physics at real murine scale (~8.5 cm
nose-to-rump body, ~8.2 cm articulated tail, 30.54 g compiled mass, 14 canonical Annolid
keypoint sites, paw contact sensors, whisker rangefinders, and vestibular sensors).

This module intentionally avoids top-level imports of ``mujoco`` so lean Annolid
installs and frozen desktop bundles import it cleanly without optional extras.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import numpy as np

MOUSE_MUJOCO_METADATA: Dict[str, Any] = {
    "id": "annolid-mouse-mujoco-v1",
    "species": "Mus musculus",
    "body_length_m": 0.085,
    "tail_length_m": 0.082,
    "nominal_mass_kg": 0.03054,
    "actuated_dofs": 26,
    "physics_dt": 0.002,
    "control_dt": 0.02,
}

SUPPORTED_MOUSE_STRAINS: Tuple[str, ...] = ("agouti", "c57bl6", "balbc")

MOUSE_KEYPOINT_NAMES: Tuple[str, ...] = (
    "nose",
    "left_ear",
    "right_ear",
    "neck",
    "spine_mid",
    "left_hip",
    "right_hip",
    "tail_base",
    "tail_mid",
    "tail_tip",
    "left_forepaw",
    "right_forepaw",
    "left_hindpaw",
    "right_hindpaw",
)

MOUSE_KEYPOINT_TO_SITE: Dict[str, str] = {
    name: f"kp_{name}" for name in MOUSE_KEYPOINT_NAMES
}

MOUSE_SKELETON_EDGES: Tuple[Tuple[str, str], ...] = (
    ("nose", "neck"),
    ("neck", "left_ear"),
    ("neck", "right_ear"),
    ("neck", "spine_mid"),
    ("spine_mid", "left_hip"),
    ("spine_mid", "right_hip"),
    ("spine_mid", "tail_base"),
    ("tail_base", "tail_mid"),
    ("tail_mid", "tail_tip"),
    ("neck", "left_forepaw"),
    ("neck", "right_forepaw"),
    ("left_hip", "left_hindpaw"),
    ("right_hip", "right_hindpaw"),
)

# 26 actuated joints per mouse (in actuator order)
MOUSE_ACTUATOR_NAMES: Tuple[str, ...] = (
    # Spine & head (8)
    "lumbar_pitch",
    "lumbar_yaw",
    "thorax_pitch",
    "thorax_yaw",
    "neck_pitch",
    "neck_yaw",
    "head_pitch",
    "head_yaw",
    # Ears (2)
    "ear_L_pitch",
    "ear_R_pitch",
    # Forelimbs (6)
    "shoulder_L_pitch",
    "shoulder_L_abduct",
    "elbow_L_flex",
    "shoulder_R_pitch",
    "shoulder_R_abduct",
    "elbow_R_flex",
    # Hindlimbs (6)
    "hip_L_pitch",
    "hip_L_abduct",
    "knee_L_flex",
    "hip_R_pitch",
    "hip_R_abduct",
    "knee_R_flex",
    # Articulated tail (4)
    "tail_1_yaw",
    "tail_1_pitch",
    "tail_2_yaw",
    "tail_3_yaw",
)

# Calibrated MuJoCo RGBA palettes aligned with scripts/create_blender_mouse_digital_twin.py
MOUSE_STRAIN_PALETTES: Dict[str, Dict[str, Tuple[float, float, float, float]]] = {
    "agouti": {
        "coat_dorsal": (0.39, 0.28, 0.17, 1.0),
        "coat_flank": (0.47, 0.35, 0.22, 1.0),
        "coat_belly": (0.64, 0.58, 0.49, 1.0),
        "coat_head": (0.42, 0.30, 0.19, 1.0),
        "ear_outer": (0.28, 0.21, 0.18, 1.0),
        "ear_inner": (0.62, 0.43, 0.40, 1.0),
        "nose": (0.76, 0.48, 0.47, 1.0),
        "eye": (0.04, 0.03, 0.03, 1.0),
        "paw": (0.78, 0.58, 0.55, 1.0),
        "tail": (0.58, 0.41, 0.38, 1.0),
        "whisker": (0.72, 0.68, 0.63, 0.72),
    },
    "c57bl6": {
        "coat_dorsal": (0.11, 0.11, 0.12, 1.0),
        "coat_flank": (0.15, 0.15, 0.16, 1.0),
        "coat_belly": (0.18, 0.18, 0.20, 1.0),
        "coat_head": (0.12, 0.12, 0.13, 1.0),
        "ear_outer": (0.18, 0.16, 0.18, 1.0),
        "ear_inner": (0.42, 0.31, 0.33, 1.0),
        "nose": (0.48, 0.35, 0.36, 1.0),
        "eye": (0.03, 0.02, 0.02, 1.0),
        "paw": (0.72, 0.54, 0.52, 1.0),
        "tail": (0.30, 0.24, 0.25, 1.0),
        "whisker": (0.45, 0.44, 0.44, 0.68),
    },
    "balbc": {
        "coat_dorsal": (0.91, 0.89, 0.86, 1.0),
        "coat_flank": (0.89, 0.87, 0.83, 1.0),
        "coat_belly": (0.93, 0.91, 0.88, 1.0),
        "coat_head": (0.92, 0.90, 0.87, 1.0),
        "ear_outer": (0.88, 0.68, 0.67, 1.0),
        "ear_inner": (0.92, 0.66, 0.65, 1.0),
        "nose": (0.91, 0.65, 0.64, 1.0),
        "eye": (0.68, 0.08, 0.12, 1.0),
        "paw": (0.92, 0.72, 0.70, 1.0),
        "tail": (0.90, 0.69, 0.67, 1.0),
        "whisker": (0.94, 0.92, 0.90, 0.75),
    },
}


def normalize_mouse_strain(strain: str | None) -> str:
    """Normalize a mouse strain identifier to ``agouti``, ``c57bl6``, or ``balbc``."""
    raw = (
        str(strain or "agouti")
        .strip()
        .lower()
        .replace("/", "")
        .replace("-", "_")
        .replace(" ", "_")
    )
    aliases = {
        "agouti": "agouti",
        "wildtype": "agouti",
        "wild_type": "agouti",
        "c3h": "agouti",
        "brown": "agouti",
        "c57": "c57bl6",
        "c57bl6": "c57bl6",
        "c57bl6j": "c57bl6",
        "c57bl_6": "c57bl6",
        "c57bl_6j": "c57bl6",
        "black": "c57bl6",
        "balbc": "balbc",
        "balb_c": "balbc",
        "albino": "balbc",
        "white": "balbc",
    }
    return aliases.get(raw, "agouti")


def _rgba_str(rgba: Sequence[float]) -> str:
    return " ".join(f"{float(v):.4f}" for v in rgba)


def _quat_from_yaw(yaw_rad: float) -> Tuple[float, float, float, float]:
    half = 0.5 * float(yaw_rad)
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _wrap_angle(rad: float) -> float:
    return (float(rad) + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def require_mujoco() -> Any:
    """Lazily import ``mujoco`` with a clear installation message if missing."""
    try:
        import mujoco  # type: ignore

        return mujoco
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError(
            "MuJoCo is required for mouse physics simulation. "
            'Install it with: pip install "annolid[simulation]" (or pip install mujoco)'
        ) from exc


def default_bundled_mouse_mujoco_asset_dir() -> Path | None:
    """Return the package-bundled Blender MuJoCo mouse visual asset directory if present."""
    bundled = Path(__file__).resolve().parent / "assets" / "mouse_mujoco"
    if bundled.is_dir() and (
        (bundled / "mouse_body_skin.npz").is_file()
        or bool(discover_blender_mujoco_meshes(bundled))
    ):
        return bundled
    return None


@dataclass(frozen=True)
class MouseAgentSpec:
    """Configuration for one simulated mouse inside a MuJoCo world."""

    name: str = "mouse"
    strain: str = "agouti"
    start_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0242)
    start_yaw: float = 0.0
    mesh_dir: str | None = None
    collision_group: int = 3


def discover_blender_mujoco_meshes(mesh_dir: str | Path | None) -> Dict[str, Path]:
    """Discover optional Blender-exported per-segment OBJ meshes for a mouse."""
    if not mesh_dir:
        return {}
    root = Path(mesh_dir).expanduser().resolve()
    if not root.is_dir():
        return {}
    expected = (
        "pelvis",
        "lumbar",
        "thorax",
        "head",
        "ear_L",
        "ear_R",
        "eye_L",
        "eye_R",
        "rhinarium",
        "forepaw_L",
        "forepaw_R",
        "hindpaw_L",
        "hindpaw_R",
        "tail",
    )
    found: Dict[str, Path] = {}
    for key in expected:
        cand = root / f"mouse_{key}.obj"
        if cand.is_file():
            found[key] = cand
    return found


def _vis_geom_xml(
    part_key: str,
    fallback_xml: str,
    mat_suffix: str,
    *,
    meshes: Dict[str, Path],
    prefix: str,
    mat_pfx: str,
    pos: str = "0 0 0",
) -> str:
    if part_key in meshes:
        return (
            f'<geom name="{prefix}vis_{part_key}" type="mesh" '
            f'mesh="{mat_pfx}mesh_{part_key}" material="{mat_pfx}{mat_suffix}" '
            f'pos="{pos}" contype="0" conaffinity="0" mass="0" group="0"/>'
        )
    return fallback_xml


def _build_forelimb_xml(
    tag: str,
    sign: float,
    *,
    meshes: Dict[str, Path],
    prefix: str,
    mat_pfx: str,
    cg: int,
) -> str:
    paw_vis = _vis_geom_xml(
        f"forepaw_{tag}",
        f'<geom name="{prefix}vis_fpaw_{tag}" type="ellipsoid" pos="0.0032 0 -0.0096" '
        f'size="0.0048 0.0028 0.0018" material="{mat_pfx}paw" '
        f'contype="0" conaffinity="0" mass="0" group="0"/>',
        "paw",
        meshes=meshes,
        prefix=prefix,
        mat_pfx=mat_pfx,
        pos="0.0025 0 -0.0095",
    )
    kp_side = "left" if tag == "L" else "right"
    return f"""
              <body name="{prefix}upper_arm_{tag}" pos="0.0105 {sign * 0.0095:.4f} -0.0025">
                <inertial pos="-0.001 0 -0.0045" mass="0.00055" diaginertia="1.8e-8 1.8e-8 1.2e-8"/>
                <joint name="{prefix}shoulder_{tag}_pitch" type="hinge" axis="0 1 0" range="-1.15 1.15" damping="0.0055" armature="0.00018"/>
                <joint name="{prefix}shoulder_{tag}_abduct" type="hinge" axis="1 0 0" range="-0.45 0.45" damping="0.0055" armature="0.00018"/>
                <geom name="{prefix}vis_uarm_{tag}" type="capsule" fromto="0 0 0 -0.0020 0 -0.0090" size="0.0034" material="{mat_pfx}coat_flank" contype="0" conaffinity="0" mass="0" group="0"/>
                <body name="{prefix}forearm_{tag}" pos="-0.0020 0 -0.0090">
                  <inertial pos="0.0015 0 -0.0055" mass="0.00045" diaginertia="1.4e-8 1.4e-8 1.0e-8"/>
                  <joint name="{prefix}elbow_{tag}_flex" type="hinge" axis="0 1 0" range="-1.25 1.05" damping="0.0050" armature="0.00016"/>
                  <geom name="{prefix}vis_farm_{tag}" type="capsule" fromto="0 0 0 0.0025 0 -0.0088" size="0.0024" material="{mat_pfx}coat_flank" contype="0" conaffinity="0" mass="0" group="0"/>
                  {paw_vis}
                  <geom name="{prefix}col_fpaw_{tag}" type="sphere" pos="0.0028 0 -0.0090" size="0.0032" friction="0.38 0.008 0.003" solref="0.008 1.0" solimp="0.92 0.98 0.001" mass="0" group="{cg}"/>
                  <site name="{prefix}kp_{kp_side}_forepaw" pos="0.0032 0 -0.0102" size="0.0015" rgba="1 0.4 0.4 0.0"/>
                  <site name="{prefix}touch_fpaw_{tag}" pos="0.0028 0 -0.0090" size="0.0038" rgba="0 1 0 0.0"/>
                </body>
              </body>"""


def _build_hindlimb_xml(
    tag: str,
    sign: float,
    *,
    meshes: Dict[str, Path],
    prefix: str,
    mat_pfx: str,
    cg: int,
) -> str:
    paw_vis = _vis_geom_xml(
        f"hindpaw_{tag}",
        f'<geom name="{prefix}vis_hpaw_{tag}" type="ellipsoid" pos="0.0045 0 -0.0102" '
        f'size="0.0068 0.0031 0.0020" material="{mat_pfx}paw" '
        f'contype="0" conaffinity="0" mass="0" group="0"/>',
        "paw",
        meshes=meshes,
        prefix=prefix,
        mat_pfx=mat_pfx,
        pos="0.0035 0 -0.0100",
    )
    kp_side = "left" if tag == "L" else "right"
    return f"""
          <body name="{prefix}thigh_{tag}" pos="-0.0025 {sign * 0.0115:.4f} -0.0018">
            <inertial pos="0.0015 0 -0.0052" mass="0.00085" diaginertia="2.8e-8 2.8e-8 1.8e-8"/>
            <joint name="{prefix}hip_{tag}_pitch" type="hinge" axis="0 1 0" range="-1.25 1.25" damping="0.0060" armature="0.00020"/>
            <joint name="{prefix}hip_{tag}_abduct" type="hinge" axis="1 0 0" range="-0.45 0.45" damping="0.0060" armature="0.00020"/>
            <geom name="{prefix}vis_thigh_{tag}" type="capsule" fromto="0 0 0 0.0022 0 -0.0095" size="0.0046" material="{mat_pfx}coat_dorsal" contype="0" conaffinity="0" mass="0" group="0"/>
            <body name="{prefix}shank_{tag}" pos="0.0022 0 -0.0100">
              <inertial pos="0.001 0 -0.0058" mass="0.00055" diaginertia="1.8e-8 1.8e-8 1.2e-8"/>
              <joint name="{prefix}knee_{tag}_flex" type="hinge" axis="0 1 0" range="-1.30 1.05" damping="0.0052" armature="0.00018"/>
              <geom name="{prefix}vis_shank_{tag}" type="capsule" fromto="0 0 0 -0.0010 0 -0.0104" size="0.0028" material="{mat_pfx}coat_flank" contype="0" conaffinity="0" mass="0" group="0"/>
              {paw_vis}
              <geom name="{prefix}col_hpaw_{tag}" type="capsule" fromto="-0.0010 0 -0.0104 0.0068 0 -0.0104" size="0.0033" friction="0.42 0.008 0.003" solref="0.008 1.0" solimp="0.92 0.98 0.001" mass="0" group="{cg}"/>
              <site name="{prefix}kp_{kp_side}_hindpaw" pos="0.0040 0 -0.0114" size="0.0015" rgba="0.4 0.8 1 0.0"/>
              <site name="{prefix}touch_hpaw_{tag}" pos="0.0030 0 -0.0104" size="0.0052" rgba="0 1 0 0.0"/>
            </body>
          </body>"""


def _build_mouse_agent_assets_xml(
    idx: int,
    spec: MouseAgentSpec,
    strain: str,
    pal: Dict[str, Tuple[float, float, float, float]],
    meshes: Dict[str, Path],
) -> list[str]:
    """Build per-mouse material, optional fur texture, and mesh XML lines."""
    mat_pfx = f"m{idx}_"
    lines: list[str] = [
        f'    <material name="{mat_pfx}coat_dorsal" rgba="{_rgba_str(pal["coat_dorsal"])}" roughness="0.82" specular="0.14"/>',
        f'    <material name="{mat_pfx}coat_flank" rgba="{_rgba_str(pal["coat_flank"])}" roughness="0.84" specular="0.12"/>',
        f'    <material name="{mat_pfx}coat_belly" rgba="{_rgba_str(pal["coat_belly"])}" roughness="0.86" specular="0.08"/>',
        f'    <material name="{mat_pfx}coat_head" rgba="{_rgba_str(pal["coat_head"])}" roughness="0.80" specular="0.14"/>',
        f'    <material name="{mat_pfx}ear_outer" rgba="{_rgba_str(pal["ear_outer"])}" roughness="0.82" specular="0.10"/>',
        f'    <material name="{mat_pfx}ear_inner" rgba="{_rgba_str(pal["ear_inner"])}" roughness="0.72" specular="0.15"/>',
        f'    <material name="{mat_pfx}nose" rgba="{_rgba_str(pal["nose"])}" roughness="0.32" specular="0.45"/>',
        f'    <material name="{mat_pfx}eye" rgba="{_rgba_str(pal["eye"])}" roughness="0.06" specular="0.95" shininess="0.95"/>',
        f'    <material name="{mat_pfx}paw" rgba="{_rgba_str(pal["paw"])}" roughness="0.58" specular="0.22"/>',
        f'    <material name="{mat_pfx}tail" rgba="{_rgba_str(pal["tail"])}" roughness="0.55" specular="0.24"/>',
        f'    <material name="{mat_pfx}whisker" rgba="{_rgba_str(pal["whisker"])}" roughness="0.30" specular="0.50"/>',
    ]

    # Optional Blender-synthesized fur texture for real-time deformable MjSpec skin
    skin_mat_xml = f'    <material name="{mat_pfx}skin_fur" rgba="{_rgba_str(pal["coat_dorsal"])}" roughness="0.88" specular="0.10"/>'
    if spec.mesh_dir:
        fur_png = Path(spec.mesh_dir).expanduser().resolve() / f"mouse_fur_{strain}.png"
        if fur_png.is_file():
            tex_el = ET.Element(
                "texture",
                {"name": f"{mat_pfx}tex_fur", "type": "2d", "file": str(fur_png)},
            )
            lines.append("    " + ET.tostring(tex_el, encoding="unicode"))
            skin_mat_xml = (
                f'    <material name="{mat_pfx}skin_fur" texture="{mat_pfx}tex_fur" '
                f'roughness="0.88" specular="0.10"/>'
            )
    lines.append(skin_mat_xml)

    # Register any optional Blender-exported OBJ meshes in <asset>
    for part_key, obj_path in meshes.items():
        # Escape XML-sensitive characters cleanly via ElementTree attribute formatting
        el = ET.Element(
            "mesh",
            {
                "name": f"{mat_pfx}mesh_{part_key}",
                "file": str(obj_path),
            },
        )
        lines.append("    " + ET.tostring(el, encoding="unicode"))
    return lines


def _build_mouse_agent_controls_xml(
    prefix: str,
) -> Tuple[list[str], list[str], list[str]]:
    """Build per-mouse intra-body contact excludes, actuators, and sensors XML lines."""
    exclude_lines: list[str] = []
    # Exclude intra-mouse self-contacts (mouse still collides physically with floor, walls,
    # arena objects, and other mice in multi-agent social dyads!)
    mouse_body_names = (
        "pelvis",
        "lumbar",
        "thorax",
        "neck",
        "head",
        "ear_L",
        "ear_R",
        "upper_arm_L",
        "forearm_L",
        "upper_arm_R",
        "forearm_R",
        "thigh_L",
        "shank_L",
        "thigh_R",
        "shank_R",
        "tail_1",
        "tail_2",
        "tail_3",
    )
    for bi in range(len(mouse_body_names)):
        for bj in range(bi + 1, len(mouse_body_names)):
            exclude_lines.append(
                f'    <exclude body1="{prefix}{mouse_body_names[bi]}" '
                f'body2="{prefix}{mouse_body_names[bj]}"/>'
            )

    # Critically damped position actuators scaled to murine segment inertias (zeta ~= 0.95)
    act_specs: Tuple[Tuple[str, float, Tuple[float, float]], ...] = (
        ("lumbar_pitch", 0.065, (-0.65, 0.45)),
        ("lumbar_yaw", 0.055, (-0.55, 0.55)),
        ("thorax_pitch", 0.060, (-0.55, 0.45)),
        ("thorax_yaw", 0.050, (-0.50, 0.50)),
        ("neck_pitch", 0.032, (-0.55, 0.55)),
        ("neck_yaw", 0.028, (-0.65, 0.65)),
        ("head_pitch", 0.024, (-0.65, 0.65)),
        ("head_yaw", 0.024, (-0.75, 0.75)),
        ("ear_L_pitch", 0.006, (-0.45, 0.45)),
        ("ear_R_pitch", 0.006, (-0.45, 0.45)),
        ("shoulder_L_pitch", 0.048, (-1.15, 1.15)),
        ("shoulder_L_abduct", 0.044, (-0.45, 0.45)),
        ("elbow_L_flex", 0.040, (-1.25, 1.05)),
        ("shoulder_R_pitch", 0.048, (-1.15, 1.15)),
        ("shoulder_R_abduct", 0.044, (-0.45, 0.45)),
        ("elbow_R_flex", 0.040, (-1.25, 1.05)),
        ("hip_L_pitch", 0.056, (-1.25, 1.25)),
        ("hip_L_abduct", 0.048, (-0.45, 0.45)),
        ("knee_L_flex", 0.044, (-1.30, 1.05)),
        ("hip_R_pitch", 0.056, (-1.25, 1.25)),
        ("hip_R_abduct", 0.048, (-0.45, 0.45)),
        ("knee_R_flex", 0.044, (-1.30, 1.05)),
        ("tail_1_yaw", 0.014, (-0.95, 0.95)),
        ("tail_1_pitch", 0.014, (-0.65, 0.85)),
        ("tail_2_yaw", 0.010, (-0.90, 0.90)),
        ("tail_3_yaw", 0.008, (-0.95, 0.95)),
    )
    actuator_lines = [
        f'    <position name="{prefix}{jname}" joint="{prefix}{jname}" '
        f'kp="{kp:.4f}" ctrlrange="{lo:.3f} {hi:.3f}"/>'
        for jname, kp, (lo, hi) in act_specs
    ]

    # Real physical sensors: paw contact, whisker rangefinders, vestibular IMU
    sensor_lines = [
        f'    <touch name="{prefix}touch_fl" site="{prefix}touch_fpaw_L"/>',
        f'    <touch name="{prefix}touch_fr" site="{prefix}touch_fpaw_R"/>',
        f'    <touch name="{prefix}touch_hl" site="{prefix}touch_hpaw_L"/>',
        f'    <touch name="{prefix}touch_hr" site="{prefix}touch_hpaw_R"/>',
        f'    <rangefinder name="{prefix}range_center" site="{prefix}whisker_center" cutoff="0.16"/>',
        f'    <rangefinder name="{prefix}range_left" site="{prefix}whisker_left" cutoff="0.16"/>',
        f'    <rangefinder name="{prefix}range_right" site="{prefix}whisker_right" cutoff="0.16"/>',
        f'    <velocimeter name="{prefix}vel" site="{prefix}imu_site"/>',
        f'    <gyro name="{prefix}gyro" site="{prefix}imu_site"/>',
    ]
    return exclude_lines, actuator_lines, sensor_lines


def build_mouse_mjcf(
    agents: Sequence[MouseAgentSpec] = (MouseAgentSpec(),),
    *,
    world_body_xml: str = "",
    extra_assets_xml: str = "",
    extra_cameras_xml: str = "",
    floor_size: Tuple[float, float] = (0.45, 0.45),
    floor_z: float = 0.0,
    include_floor: bool = True,
    timestep: float = 0.002,
    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81),
) -> str:
    """Build a complete MuJoCo MJCF XML document for 1+ articulated mice and arena.

    Body convention inside MuJoCo (Z-up right-handed):
      - Mouse faces ``+X`` at ``start_yaw = 0.0`` (``+Y`` = mouse's left, ``+Z`` = up).
      - Ground plane at ``z = floor_z`` (default ``0.0``); nominal standing pelvis center
        at ``z = floor_z + 0.0205`` m so all 4 paws rest cleanly on the ground.
      - Visual geoms live in ``group="0"`` (``contype="0" conaffinity="0"``); fast,
        smooth capsule/sphere collision primitives live in ``group="3"`` so contact
        dynamics stay rock-solid at 500 Hz regardless of visual mesh complexity.
    """
    if not agents:
        raise ValueError("At least one MouseAgentSpec is required.")

    asset_lines: list[str] = [
        '    <texture name="tex_sky" type="skybox" builtin="gradient" '
        'rgb1="0.72 0.74 0.78" rgb2="0.46 0.49 0.54" width="256" height="256"/>',
        '    <texture name="tex_floor" type="2d" builtin="checker" '
        'rgb1="0.52 0.51 0.48" rgb2="0.47 0.46 0.43" '
        'mark="edge" markrgb="0.40 0.39 0.37" width="512" height="512"/>',
        '    <material name="mat_floor" texture="tex_floor" texuniform="true" '
        'texrepeat="8 8" reflectance="0.0" roughness="0.92"/>',
        '    <material name="mat_wall" rgba="0.68 0.67 0.64 0.94" roughness="0.80"/>',
        '    <material name="mat_wall_clear" rgba="0.70 0.78 0.85 0.22" roughness="0.25"/>',
        '    <material name="mat_pellet" rgba="0.88 0.64 0.22 1.0" roughness="0.50"/>',
        '    <material name="mat_obj_familiar" rgba="0.24 0.48 0.74 1.0" roughness="0.40"/>',
        '    <material name="mat_obj_novel" rgba="0.84 0.32 0.22 1.0" roughness="0.35"/>',
        '    <material name="mat_epm_closed" rgba="0.48 0.50 0.54 1.0" roughness="0.78"/>',
        '    <material name="mat_epm_open" rgba="0.66 0.64 0.60 1.0" roughness="0.80"/>',
    ]
    if extra_assets_xml.strip():
        asset_lines.append(extra_assets_xml.rstrip())

    body_blocks: list[str] = []
    actuator_lines: list[str] = []
    sensor_lines: list[str] = []
    exclude_lines: list[str] = []

    seen_names: set[str] = set()
    for spec in agents:
        raw_name = str(getattr(spec, "name", "") or "")
        if (
            not raw_name
            or not all(ch.isalnum() or ch in {"_", "-"} for ch in raw_name)
            or not (raw_name[0].isalpha() or raw_name[0] == "_")
            or len(raw_name) > 64
        ):
            raise ValueError(
                f"Invalid mouse agent name for MJCF generation: {raw_name!r}"
            )
        if raw_name in seen_names:
            raise ValueError(f"Duplicate mouse agent name in MJCF: {raw_name!r}")
        seen_names.add(raw_name)

    for idx, spec in enumerate(agents):
        prefix = f"{spec.name}_" if len(agents) > 1 else ""
        strain = normalize_mouse_strain(spec.strain)
        pal = MOUSE_STRAIN_PALETTES[strain]
        meshes = discover_blender_mujoco_meshes(spec.mesh_dir)
        mat_pfx = f"m{idx}_"
        asset_lines.extend(
            _build_mouse_agent_assets_xml(idx, spec, strain, pal, meshes)
        )

        qw, qx, qy, qz = _quat_from_yaw(spec.start_yaw)
        sx, sy, sz = spec.start_pos
        cg = int(spec.collision_group)

        # Build articulated hierarchical Mus musculus body tree (~8.5 cm body + ~8.2 cm tail)
        # Pelvis is at X=-0.015 relative to torso center; Thorax at +0.015; Head at +0.040; Nose at +0.058.
        pelvis_vis = _vis_geom_xml(
            "pelvis",
            f'<geom name="{prefix}vis_pelvis" type="ellipsoid" pos="-0.002 0 0.001" '
            f'size="0.0185 0.0155 0.0130" material="{mat_pfx}coat_dorsal" '
            f'contype="0" conaffinity="0" mass="0" group="0"/>'
            f'\n          <geom name="{prefix}vis_rump_belly" type="ellipsoid" pos="0.000 0 -0.0045" '
            f'size="0.0155 0.0132 0.0085" material="{mat_pfx}coat_belly" '
            f'contype="0" conaffinity="0" mass="0" group="0"/>',
            "coat_dorsal",
            meshes=meshes,
            prefix=prefix,
            mat_pfx=mat_pfx,
        )
        lumbar_vis = _vis_geom_xml(
            "lumbar",
            f'<geom name="{prefix}vis_lumbar" type="ellipsoid" pos="0.008 0 0.0025" '
            f'size="0.0165 0.0145 0.0128" material="{mat_pfx}coat_dorsal" '
            f'contype="0" conaffinity="0" mass="0" group="0"/>'
            f'\n            <geom name="{prefix}vis_lumbar_belly" type="ellipsoid" pos="0.008 0 -0.0042" '
            f'size="0.0145 0.0124 0.0082" material="{mat_pfx}coat_belly" '
            f'contype="0" conaffinity="0" mass="0" group="0"/>',
            "coat_dorsal",
            meshes=meshes,
            prefix=prefix,
            mat_pfx=mat_pfx,
        )
        thorax_vis = _vis_geom_xml(
            "thorax",
            f'<geom name="{prefix}vis_thorax" type="ellipsoid" pos="0.008 0 0.0008" '
            f'size="0.0152 0.0126 0.0112" material="{mat_pfx}coat_flank" '
            f'contype="0" conaffinity="0" mass="0" group="0"/>'
            f'\n              <geom name="{prefix}vis_chest_belly" type="ellipsoid" pos="0.008 0 -0.0042" '
            f'size="0.0128 0.0108 0.0072" material="{mat_pfx}coat_belly" '
            f'contype="0" conaffinity="0" mass="0" group="0"/>',
            "coat_flank",
            meshes=meshes,
            prefix=prefix,
            mat_pfx=mat_pfx,
        )
        head_vis = _vis_geom_xml(
            "head",
            f'<geom name="{prefix}vis_cranium" type="ellipsoid" pos="0.005 0 0.0012" '
            f'size="0.0112 0.0088 0.0076" material="{mat_pfx}coat_head" '
            f'contype="0" conaffinity="0" mass="0" group="0"/>'
            f'\n                  <geom name="{prefix}vis_snout" type="capsule" '
            f'fromto="0.008 0 -0.0002 0.0205 0 -0.0024" size="0.0052" '
            f'material="{mat_pfx}coat_head" contype="0" conaffinity="0" mass="0" group="0"/>'
            f'\n                  <geom name="{prefix}vis_cheek_L" type="ellipsoid" pos="0.009 0.0042 -0.0018" '
            f'size="0.0062 0.0046 0.0042" material="{mat_pfx}coat_flank" '
            f'contype="0" conaffinity="0" mass="0" group="0"/>'
            f'\n                  <geom name="{prefix}vis_cheek_R" type="ellipsoid" pos="0.009 -0.0042 -0.0018" '
            f'size="0.0062 0.0046 0.0042" material="{mat_pfx}coat_flank" '
            f'contype="0" conaffinity="0" mass="0" group="0"/>',
            "coat_head",
            meshes=meshes,
            prefix=prefix,
            mat_pfx=mat_pfx,
        )
        rhinarium_vis = _vis_geom_xml(
            "rhinarium",
            f'<geom name="{prefix}vis_nose" type="ellipsoid" pos="0.0242 0 -0.0026" '
            f'size="0.0024 0.0023 0.0019" material="{mat_pfx}nose" '
            f'contype="0" conaffinity="0" mass="0" group="0"/>',
            "nose",
            meshes=meshes,
            prefix=prefix,
            mat_pfx=mat_pfx,
        )
        eye_L_vis = _vis_geom_xml(
            "eye_L",
            f'<geom name="{prefix}vis_eye_L" type="sphere" pos="0.0126 0.0058 0.0020" '
            f'size="0.0023" material="{mat_pfx}eye" contype="0" conaffinity="0" mass="0" group="0"/>',
            "eye",
            meshes=meshes,
            prefix=prefix,
            mat_pfx=mat_pfx,
        )
        eye_R_vis = _vis_geom_xml(
            "eye_R",
            f'<geom name="{prefix}vis_eye_R" type="sphere" pos="0.0126 -0.0058 0.0020" '
            f'size="0.0023" material="{mat_pfx}eye" contype="0" conaffinity="0" mass="0" group="0"/>',
            "eye",
            meshes=meshes,
            prefix=prefix,
            mat_pfx=mat_pfx,
        )
        ear_L_vis = _vis_geom_xml(
            "ear_L",
            f'<geom name="{prefix}vis_ear_L_out" type="ellipsoid" pos="-0.0005 0.0025 0.0052" '
            f'euler="0.32 -0.18 0.34" size="0.0014 0.0062 0.0068" material="{mat_pfx}ear_outer" '
            f'contype="0" conaffinity="0" mass="0" group="0"/>'
            f'\n                    <geom name="{prefix}vis_ear_L_in" type="ellipsoid" pos="0.0006 0.0022 0.0052" '
            f'euler="0.32 -0.18 0.34" size="0.0011 0.0052 0.0058" material="{mat_pfx}ear_inner" '
            f'contype="0" conaffinity="0" mass="0" group="0"/>',
            "ear_inner",
            meshes=meshes,
            prefix=prefix,
            mat_pfx=mat_pfx,
        )
        ear_R_vis = _vis_geom_xml(
            "ear_R",
            f'<geom name="{prefix}vis_ear_R_out" type="ellipsoid" pos="-0.0005 -0.0025 0.0052" '
            f'euler="-0.32 -0.18 -0.34" size="0.0014 0.0062 0.0068" material="{mat_pfx}ear_outer" '
            f'contype="0" conaffinity="0" mass="0" group="0"/>'
            f'\n                    <geom name="{prefix}vis_ear_R_in" type="ellipsoid" pos="0.0006 -0.0022 0.0052" '
            f'euler="-0.32 -0.18 -0.34" size="0.0011 0.0052 0.0058" material="{mat_pfx}ear_inner" '
            f'contype="0" conaffinity="0" mass="0" group="0"/>',
            "ear_inner",
            meshes=meshes,
            prefix=prefix,
            mat_pfx=mat_pfx,
        )

        # Delicate gossamer mystacial whiskers (visual only)
        whisker_lines: list[str] = []
        for s_tag, s_sign in (("L", 1.0), ("R", -1.0)):
            for wi, (dz, dy_spread, dx_fwd) in enumerate(
                (
                    (-0.0014, 0.017, 0.0045),
                    (-0.0024, 0.020, 0.0020),
                    (-0.0034, 0.018, -0.0005),
                )
            ):
                whisker_lines.append(
                    f'<geom name="{prefix}vis_wh_{s_tag}_{wi}" type="capsule" '
                    f'fromto="0.0195 {s_sign * 0.0032:.4f} {dz:.4f} '
                    f'{0.0195 + dx_fwd:.4f} {s_sign * dy_spread:.4f} {dz - 0.0018:.4f}" '
                    f'size="0.00022" material="{mat_pfx}whisker" '
                    f'contype="0" conaffinity="0" mass="0" group="0"/>'
                )
        whiskers_xml = "\n                  ".join(whisker_lines)
        forelimb_L_xml = _build_forelimb_xml(
            "L", 1.0, meshes=meshes, prefix=prefix, mat_pfx=mat_pfx, cg=cg
        )
        forelimb_R_xml = _build_forelimb_xml(
            "R", -1.0, meshes=meshes, prefix=prefix, mat_pfx=mat_pfx, cg=cg
        )
        hindlimb_L_xml = _build_hindlimb_xml(
            "L", 1.0, meshes=meshes, prefix=prefix, mat_pfx=mat_pfx, cg=cg
        )
        hindlimb_R_xml = _build_hindlimb_xml(
            "R", -1.0, meshes=meshes, prefix=prefix, mat_pfx=mat_pfx, cg=cg
        )

        body_xml = f"""
        <body name="{prefix}pelvis" pos="{sx:.5f} {sy:.5f} {sz:.5f}" quat="{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}">
          <freejoint name="{prefix}root"/>
          <inertial pos="-0.001 0 -0.001" mass="0.0082" diaginertia="1.45e-6 1.85e-6 2.05e-6"/>
          {pelvis_vis}
          <geom name="{prefix}col_pelvis" type="capsule" fromto="-0.012 0 0.001 0.008 0 0.001" size="0.0110" friction="0.65 0.01 0.005" mass="0" group="{cg}"/>
          <site name="{prefix}kp_left_hip" pos="-0.002 0.0115 0.000" size="0.0015" rgba="0.8 0.8 0.2 0.0"/>
          <site name="{prefix}kp_right_hip" pos="-0.002 -0.0115 0.000" size="0.0015" rgba="0.8 0.8 0.2 0.0"/>
          <site name="{prefix}kp_tail_base" pos="-0.0185 0 -0.0015" size="0.0015" rgba="0.9 0.5 0.2 0.0"/>
          <site name="{prefix}imu_site" pos="0.004 0 0.001" size="0.0015" rgba="0 0 1 0.0"/>
          {hindlimb_L_xml}
          {hindlimb_R_xml}
          <body name="{prefix}tail_1" pos="-0.0185 0 -0.0042">
            <inertial pos="-0.010 0 -0.001" mass="0.00050" diaginertia="1.4e-8 3.6e-8 3.6e-8"/>
            <joint name="{prefix}tail_1_yaw" type="hinge" axis="0 0 1" range="-0.95 0.95" damping="0.0025" armature="0.00010"/>
            <joint name="{prefix}tail_1_pitch" type="hinge" axis="0 1 0" range="-0.65 0.85" damping="0.0025" armature="0.00010"/>
            <geom name="{prefix}vis_tail_1" type="capsule" fromto="0 0 0 -0.022 0 -0.0045" size="0.0023" material="{mat_pfx}tail" contype="0" conaffinity="0" mass="0" group="0"/>
            <geom name="{prefix}col_tail_1" type="capsule" fromto="-0.004 0 -0.001 -0.022 0 -0.0045" size="0.0022" friction="0.14 0.005 0.002" mass="0" group="{cg}"/>
            <body name="{prefix}tail_2" pos="-0.022 0 -0.0045">
              <inertial pos="-0.011 0 -0.001" mass="0.00035" diaginertia="1.0e-8 2.6e-8 2.6e-8"/>
              <joint name="{prefix}tail_2_yaw" type="hinge" axis="0 0 1" range="-0.90 0.90" damping="0.0020" armature="0.00009"/>
              <geom name="{prefix}vis_tail_2" type="capsule" fromto="0 0 0 -0.024 0 -0.0020" size="0.0018" material="{mat_pfx}tail" contype="0" conaffinity="0" mass="0" group="0"/>
              <geom name="{prefix}col_tail_2" type="capsule" fromto="0 0 0 -0.024 0 -0.0020" size="0.0018" friction="0.12 0.005 0.002" mass="0" group="{cg}"/>
              <site name="{prefix}kp_tail_mid" pos="-0.016 0 -0.0014" size="0.0014" rgba="0.9 0.5 0.2 0.0"/>
              <body name="{prefix}tail_3" pos="-0.024 0 -0.0020">
                <inertial pos="-0.016 0 0" mass="0.00025" diaginertia="0.8e-8 2.0e-8 2.0e-8"/>
                <joint name="{prefix}tail_3_yaw" type="hinge" axis="0 0 1" range="-0.95 0.95" damping="0.0018" armature="0.00008"/>
                <geom name="{prefix}vis_tail_3" type="capsule" fromto="0 0 0 -0.036 0 -0.0005" size="0.00125" material="{mat_pfx}tail" contype="0" conaffinity="0" mass="0" group="0"/>
                <geom name="{prefix}col_tail_3" type="capsule" fromto="0 0 0 -0.036 0 -0.0005" size="0.00125" friction="0.10 0.005 0.002" mass="0" group="{cg}"/>
                <site name="{prefix}kp_tail_tip" pos="-0.036 0 -0.0005" size="0.0014" rgba="0.9 0.5 0.2 0.0"/>
              </body>
            </body>
          </body>
          <body name="{prefix}lumbar" pos="0.009 0 0.0010">
            <inertial pos="0.008 0 0.001" mass="0.0062" diaginertia="1.10e-6 1.35e-6 1.45e-6"/>
            <joint name="{prefix}lumbar_pitch" type="hinge" axis="0 1 0" range="-0.65 0.45" damping="0.0090" armature="0.00026"/>
            <joint name="{prefix}lumbar_yaw" type="hinge" axis="0 0 1" range="-0.55 0.55" damping="0.0085" armature="0.00026"/>
            {lumbar_vis}
            <geom name="{prefix}col_lumbar" type="capsule" fromto="0.000 0 0.001 0.015 0 0.001" size="0.0102" friction="0.60 0.01 0.005" mass="0" group="{cg}"/>
            <site name="{prefix}kp_spine_mid" pos="0.008 0 0.0115" size="0.0015" rgba="0.2 0.9 0.3 0.0"/>
            <body name="{prefix}thorax" pos="0.016 0 0.0000">
              <inertial pos="0.008 0 0.000" mass="0.0060" diaginertia="9.5e-7 1.15e-6 1.25e-6"/>
              <joint name="{prefix}thorax_pitch" type="hinge" axis="0 1 0" range="-0.55 0.45" damping="0.0085" armature="0.00024"/>
              <joint name="{prefix}thorax_yaw" type="hinge" axis="0 0 1" range="-0.50 0.50" damping="0.0080" armature="0.00024"/>
              {thorax_vis}
              <geom name="{prefix}col_thorax" type="capsule" fromto="0.001 0 0.000 0.015 0 0.000" size="0.0092" friction="0.60 0.01 0.005" mass="0" group="{cg}"/>
              {forelimb_L_xml}
              {forelimb_R_xml}
              <body name="{prefix}neck" pos="0.017 0 0.0018">
                <inertial pos="0.004 0 0.0005" mass="0.0012" diaginertia="1.4e-7 1.6e-7 1.6e-7"/>
                <joint name="{prefix}neck_pitch" type="hinge" axis="0 1 0" range="-0.55 0.55" damping="0.0045" armature="0.00012"/>
                <joint name="{prefix}neck_yaw" type="hinge" axis="0 0 1" range="-0.65 0.65" damping="0.0040" armature="0.00012"/>
                <geom name="{prefix}vis_neck" type="ellipsoid" pos="0.0035 0 0.0005" size="0.0085 0.0074 0.0068" material="{mat_pfx}coat_head" contype="0" conaffinity="0" mass="0" group="0"/>
                <site name="{prefix}kp_neck" pos="0.004 0 0.0065" size="0.0015" rgba="0.2 0.9 0.9 0.0"/>
                <body name="{prefix}head" pos="0.0075 0 0.0010">
                  <inertial pos="0.009 0 0.000" mass="0.0028" diaginertia="3.6e-7 4.4e-7 4.2e-7"/>
                  <joint name="{prefix}head_pitch" type="hinge" axis="0 1 0" range="-0.65 0.65" damping="0.0035" armature="0.00010"/>
                  <joint name="{prefix}head_yaw" type="hinge" axis="0 0 1" range="-0.75 0.75" damping="0.0035" armature="0.00010"/>
                  {head_vis}
                  {rhinarium_vis}
                  {eye_L_vis}
                  {eye_R_vis}
                  {whiskers_xml}
                  <geom name="{prefix}col_head" type="capsule" fromto="0.002 0 0.000 0.019 0 -0.0020" size="0.0062" friction="0.50 0.01 0.005" mass="0" group="{cg}"/>
                  <site name="{prefix}kp_nose" pos="0.0250 0 -0.0026" size="0.0015" rgba="1 0.2 0.6 0.0"/>
                  <site name="{prefix}whisker_center" pos="0.0252 0 -0.0010" zaxis="0.96 0 0.28" size="0.0010" rgba="1 1 0 0.0"/>
                  <site name="{prefix}whisker_left" pos="0.0215 0.0048 -0.0008" zaxis="0.77 0.61 0.20" size="0.0010" rgba="1 1 0 0.0"/>
                  <site name="{prefix}whisker_right" pos="0.0215 -0.0048 -0.0008" zaxis="0.77 -0.61 0.20" size="0.0010" rgba="1 1 0 0.0"/>
                  <body name="{prefix}ear_L" pos="0.0015 0.0066 0.0052">
                    <inertial pos="0 0.002 0.004" mass="0.00012" diaginertia="4e-9 4e-9 4e-9"/>
                    <joint name="{prefix}ear_L_pitch" type="hinge" axis="0 1 0" range="-0.45 0.45" damping="0.0008" armature="0.00004"/>
                    {ear_L_vis}
                    <site name="{prefix}kp_left_ear" pos="0.000 0.0032 0.0065" size="0.0014" rgba="1 0.6 0.2 0.0"/>
                  </body>
                  <body name="{prefix}ear_R" pos="0.0015 -0.0066 0.0052">
                    <inertial pos="0 -0.002 0.004" mass="0.00012" diaginertia="4e-9 4e-9 4e-9"/>
                    <joint name="{prefix}ear_R_pitch" type="hinge" axis="0 1 0" range="-0.45 0.45" damping="0.0008" armature="0.00004"/>
                    {ear_R_vis}
                    <site name="{prefix}kp_right_ear" pos="0.000 -0.0032 0.0065" size="0.0014" rgba="1 0.6 0.2 0.0"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>"""
        body_blocks.append(body_xml)

        agent_excludes, agent_actuators, agent_sensors = (
            _build_mouse_agent_controls_xml(prefix)
        )
        exclude_lines.extend(agent_excludes)
        actuator_lines.extend(agent_actuators)
        sensor_lines.extend(agent_sensors)

    floor_xml = ""
    if include_floor:
        fx, fy = floor_size
        floor_xml = (
            f'    <geom name="arena_floor" type="plane" pos="0 0 {floor_z:.5f}" '
            f'size="{fx:.4f} {fy:.4f} 0.01" material="mat_floor" '
            f'friction="1.25 0.015 0.004" solref="0.008 1.0"/>'
        )

    lead_prefix = f"{agents[0].name}_" if len(agents) > 1 else ""
    default_cameras = f"""    <camera name="cam_overhead" pos="0.0 0.0 0.56" xyaxes="1 0 0 0 1 0" fovy="46"/>
    <camera name="cam_iso" pos="0.29 -0.32 0.25" xyaxes="0.74 0.67 0 -0.36 0.40 0.84" fovy="44"/>
    <camera name="cam_track" mode="trackcom" target="{lead_prefix}thorax" pos="-0.11 -0.15 0.090" xyaxes="0.80 -0.60 0 0.29 0.39 0.87" fovy="44"/>
    <camera name="cam_macro" mode="trackcom" target="{lead_prefix}thorax" pos="0.135 -0.145 0.072" xyaxes="0.73 0.68 0 -0.26 0.28 0.92" fovy="44"/>"""
    if extra_cameras_xml.strip():
        default_cameras = default_cameras + "\n" + extra_cameras_xml.rstrip()

    gx, gy, gz = gravity
    xml = f"""<mujoco model="annolid_mouse_digital_twin">
  <compiler angle="radian" inertiafromgeom="false" autolimits="true"/>
  <option timestep="{timestep:.5f}" gravity="{gx:.3f} {gy:.3f} {gz:.3f}" integrator="implicitfast" iterations="40" cone="pyramidal"/>

  <visual>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="2048"/>
    <map znear="0.005" zfar="4.0" shadowclip="1.2"/>
    <headlight ambient="0.22 0.22 0.24" diffuse="0.34 0.34 0.33" specular="0.10 0.10 0.10"/>
  </visual>

  <asset>
{chr(10).join(asset_lines)}
  </asset>

  <worldbody>
    <light name="key_light" pos="-0.35 -0.42 0.72" dir="0.38 0.42 -0.82" diffuse="0.72 0.70 0.66" specular="0.22 0.20 0.18" castshadow="true"/>
    <light name="fill_light" pos="0.48 0.32 0.58" dir="-0.55 -0.35 -0.75" diffuse="0.32 0.36 0.42" specular="0.08 0.08 0.10" castshadow="false"/>
    <light name="rim_light" pos="0.0 0.55 0.34" dir="0.0 -0.82 -0.57" diffuse="0.28 0.26 0.23" specular="0.14 0.12 0.10" castshadow="false"/>
{floor_xml}
{default_cameras}
{world_body_xml}
{chr(10).join(body_blocks)}
  </worldbody>

  <contact>
{chr(10).join(exclude_lines)}
  </contact>

  <actuator>
{chr(10).join(actuator_lines)}
  </actuator>

  <sensor>
{chr(10).join(sensor_lines)}
  </sensor>
</mujoco>
"""
    return xml


def compile_mouse_mj_model(xml: str, agents: Sequence[MouseAgentSpec]) -> Any:
    """Compile MJCF into ``MjModel``, attaching deformable Blender ``mouse_body_skin.npz`` when present."""
    mujoco = require_mujoco()
    skin_files: Dict[int, Path] = {}
    seen_names: set[str] = set()
    for spec in agents:
        raw_name = str(getattr(spec, "name", "") or "")
        if (
            not raw_name
            or not all(ch.isalnum() or ch in {"_", "-"} for ch in raw_name)
            or not (raw_name[0].isalpha() or raw_name[0] == "_")
            or len(raw_name) > 64
        ):
            raise ValueError(
                f"Invalid mouse agent name for MJCF generation: {raw_name!r}"
            )
        if raw_name in seen_names:
            raise ValueError(f"Duplicate mouse agent name in MJCF: {raw_name!r}")
        seen_names.add(raw_name)

    for idx, spec in enumerate(agents):
        if spec.mesh_dir:
            cand = Path(spec.mesh_dir).expanduser().resolve() / "mouse_body_skin.npz"
            if cand.is_file():
                skin_files[idx] = cand
    if not skin_files:
        return mujoco.MjModel.from_xml_string(xml)

    spec_mj = mujoco.MjSpec.from_string(xml)
    hidden_parts = {
        "vis_pelvis",
        "vis_rump_belly",
        "vis_lumbar",
        "vis_lumbar_belly",
        "vis_thorax",
        "vis_chest_belly",
        "vis_neck",
        "vis_cranium",
        "vis_snout",
        "vis_cheek_L",
        "vis_cheek_R",
        "vis_uarm_L",
        "vis_farm_L",
        "vis_uarm_R",
        "vis_farm_R",
        "vis_thigh_L",
        "vis_shank_L",
        "vis_thigh_R",
        "vis_shank_R",
    }
    multi = len(agents) > 1
    for idx, skin_npz in skin_files.items():
        agent = agents[idx]
        prefix = f"{agent.name}_" if multi else ""
        mat_pfx = f"m{idx}_"
        # Hide primitive torso/head/limb shells replaced by the seamless deforming Blender skin
        for geom in spec_mj.geoms:
            gname = str(geom.name or "")
            short = (
                gname[len(prefix) :] if prefix and gname.startswith(prefix) else gname
            )
            if (not prefix or gname.startswith(prefix)) and short in hidden_parts:
                geom.group = 4

        with np.load(str(skin_npz), allow_pickle=False) as npz:
            verts = np.asarray(npz["verts"], dtype=np.float32)
            texcoords = np.asarray(npz["texcoords"], dtype=np.float32)
            faces = np.asarray(npz["faces"], dtype=np.int32)
            body_names = [f"{prefix}{str(b)}" for b in npz["body_names"]]
            bind_pos = np.asarray(npz["bind_pos"], dtype=np.float32)
            weights = np.asarray(npz["weights"], dtype=np.float32)

        # Build per-bone sparse vertex index & weight lists required by MuJoCo MjSpec.add_skin
        vertid_list: list[list[int]] = []
        vertweight_list: list[list[float]] = []
        for bi in range(len(body_names)):
            col = weights[:, bi]
            mask = np.flatnonzero(col > 1e-4)
            vertid_list.append([int(i) for i in mask])
            vertweight_list.append([float(col[i]) for i in mask])

        skin = spec_mj.add_skin()
        skin.name = f"{prefix}blender_mouse_skin"
        skin.material = f"{mat_pfx}skin_fur"
        skin.group = 0
        skin.vert = verts.ravel().tolist()
        skin.texcoord = texcoords.ravel().tolist()
        skin.face = faces.ravel().tolist()
        skin.bodyname = body_names
        skin.bindpos = bind_pos.ravel().tolist()
        skin.bindquat = [1.0, 0.0, 0.0, 0.0] * len(body_names)
        skin.vertid = vertid_list
        skin.vertweight = vertweight_list

    return spec_mj.compile()


# ---------------------------------------------------------------------------
# Closed-Loop Spinal CPG + Ethological Behavior Motor Controller
# ---------------------------------------------------------------------------


@dataclass
class MouseMotorCommand:
    """High-level behavioral command issued to one mouse's spinal CPG & posture controller."""

    mode: str = "trot"  # walk | trot | sniff | rear | groom | pause | vte_scan
    target_speed_mps: float = 0.14  # m/s (real mouse walk ~0.08, trot ~0.18-0.28)
    turn_rate_rad_s: float = 0.0  # +CCW (left), -CW (right)
    head_yaw_bias: float = 0.0  # extra head gaze/orienting yaw (rad)
    head_pitch_bias: float = 0.0  # extra head pitch (+down / -up, rad)
    ear_perk: float = 0.0  # ear pitch offset
    rear_height: float = 0.0  # 0..1 rearing elevation strength


@dataclass
class MouseBodyHandles:
    """Pre-resolved MuJoCo IDs for one mouse instance for fast zero-lookup stepping."""

    name: str
    prefix: str
    strain: str
    pelvis_body_id: int
    thorax_body_id: int
    head_body_id: int
    root_qpos_adr: int
    root_qvel_adr: int
    actuator_ids: Dict[str, int]
    keypoint_site_ids: Dict[str, int]
    touch_sensor_adrs: Dict[str, int]
    range_sensor_adrs: Dict[str, int]
    vel_sensor_adr: int
    gyro_sensor_adr: int


def resolve_mouse_handles(
    model: Any,
    spec: MouseAgentSpec,
    *,
    multi_agent: bool = False,
) -> MouseBodyHandles:
    """Resolve MuJoCo body, joint, actuator, site, and sensor addresses for one mouse."""
    mujoco = require_mujoco()
    prefix = f"{spec.name}_" if multi_agent else ""

    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}pelvis")
    thorax_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}thorax")
    head_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}head")
    root_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}root")
    if pelvis_id < 0 or root_jnt < 0:
        raise ValueError(f"Mouse '{spec.name}' bodies/root joint not found in MjModel.")

    act_ids: Dict[str, int] = {}
    for aname in MOUSE_ACTUATOR_NAMES:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}{aname}")
        if aid < 0:
            raise ValueError(f"Missing MuJoCo actuator '{prefix}{aname}'")
        act_ids[aname] = int(aid)

    kp_ids: Dict[str, int] = {}
    for kp in MOUSE_KEYPOINT_NAMES:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}kp_{kp}")
        if sid >= 0:
            kp_ids[kp] = int(sid)

    def sensor_adr(sname: str) -> int:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"{prefix}{sname}")
        return int(model.sensor_adr[sid]) if sid >= 0 else -1

    return MouseBodyHandles(
        name=spec.name,
        prefix=prefix,
        strain=normalize_mouse_strain(spec.strain),
        pelvis_body_id=int(pelvis_id),
        thorax_body_id=int(thorax_id),
        head_body_id=int(head_id),
        root_qpos_adr=int(model.jnt_qposadr[root_jnt]),
        root_qvel_adr=int(model.jnt_dofadr[root_jnt]),
        actuator_ids=act_ids,
        keypoint_site_ids=kp_ids,
        touch_sensor_adrs={
            k: sensor_adr(f"touch_{k}") for k in ("fl", "fr", "hl", "hr")
        },
        range_sensor_adrs={
            k: sensor_adr(f"range_{k}") for k in ("center", "left", "right")
        },
        vel_sensor_adr=sensor_adr("vel"),
        gyro_sensor_adr=sensor_adr("gyro"),
    )


def quat_to_euler_xyz(quat_wxyz: Sequence[float]) -> Tuple[float, float, float]:
    """Convert MuJoCo (w, x, y, z) quaternion to (roll, pitch, yaw) radians."""
    w, x, y, z = (
        float(quat_wxyz[0]),
        float(quat_wxyz[1]),
        float(quat_wxyz[2]),
        float(quat_wxyz[3]),
    )
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi * 0.5, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


@dataclass
class MouseSpinalCPGController:
    """Closed-loop murine spinal CPG + ethological posture & vestibular controller.

    Generates phase-coupled quadruped joint trajectories (walk/trot/sniff/rear/groom/
    VTE-scan/pause) plus gentle vestibular-spinal posture stabilization so the ~28 g
    MuJoCo mouse stays upright, turns crisply, rears stably, and responds physically
    to floor friction, walls, elevated ledges, objects, and conspecific contacts.
    """

    seed: int = 7
    phase: float = 0.0
    sniff_phase: float = 0.0
    groom_phase: float = 0.0
    _rng: np.random.Generator = field(init=False, repr=False)
    _smooth_ctrl: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _smooth_pitch: Optional[float] = field(default=None, init=False, repr=False)
    _support_z: Optional[float] = field(default=None, init=False, repr=False)
    _prev_mode: str = field(default="", init=False, repr=False)
    _transition_timer: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(int(self.seed))
        self.phase = float(self._rng.uniform(0.0, 2.0 * math.pi))

    def read_pose(self, data: Any, handles: MouseBodyHandles) -> Dict[str, Any]:
        """Read current pelvis position, orientation, heading, velocity, contacts & whiskers."""
        q0 = handles.root_qpos_adr
        v0 = handles.root_qvel_adr
        pos = np.asarray(data.qpos[q0 : q0 + 3], dtype=np.float64).copy()
        quat = np.asarray(data.qpos[q0 + 3 : q0 + 7], dtype=np.float64).copy()
        linvel = np.asarray(data.qvel[v0 : v0 + 3], dtype=np.float64).copy()
        angvel = np.asarray(data.qvel[v0 + 3 : v0 + 6], dtype=np.float64).copy()
        roll, pitch, yaw = quat_to_euler_xyz(quat)

        fwd_xy = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
        fwd_speed = float(np.dot(linvel[:2], fwd_xy))
        horiz_speed = float(np.linalg.norm(linvel[:2]))

        contacts: Dict[str, float] = {}
        for k, adr in handles.touch_sensor_adrs.items():
            contacts[k] = float(data.sensordata[adr]) if adr >= 0 else 0.0

        ranges: Dict[str, float] = {}
        for k, adr in handles.range_sensor_adrs.items():
            val = float(data.sensordata[adr]) if adr >= 0 else -1.0
            ranges[k] = val if val >= 0.0 else 0.16

        nose_sid = handles.keypoint_site_ids.get("nose", -1)
        nose_pos = (
            np.asarray(data.site_xpos[nose_sid], dtype=np.float64).copy()
            if nose_sid >= 0
            else pos + np.array([math.cos(yaw) * 0.055, math.sin(yaw) * 0.055, 0.0])
        )
        return {
            "pos": pos,
            "quat": quat,
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "linvel": linvel,
            "angvel": angvel,
            "fwd_speed": fwd_speed,
            "horiz_speed": horiz_speed,
            "contacts": contacts,
            "ranges": ranges,
            "nose_pos": nose_pos,
        }

    def compute_joint_targets(
        self,
        cmd: MouseMotorCommand,
        dt: float,
    ) -> Dict[str, float]:
        """Advance CPG oscillators and return target joint angles (rad) for all 26 DOFs."""
        mode = str(cmd.mode or "trot").strip().lower()
        speed = max(0.0, float(cmd.target_speed_mps))
        turn = _clamp(float(cmd.turn_rate_rad_s), -3.5, 3.5)

        # Advance gait, sniff (7 Hz), and grooming (4.5 Hz) oscillators
        if mode in ("walk", "trot"):
            gait_hz = _clamp(2.2 + 12.0 * speed, 2.0, 6.2)
            self.phase = (self.phase + 2.0 * math.pi * gait_hz * dt) % (2.0 * math.pi)
        else:
            self.phase = (self.phase + 2.0 * math.pi * 1.4 * dt) % (2.0 * math.pi)
        self.sniff_phase = (self.sniff_phase + 2.0 * math.pi * 6.8 * dt) % (
            2.0 * math.pi
        )
        self.groom_phase = (self.groom_phase + 2.0 * math.pi * 4.4 * dt) % (
            2.0 * math.pi
        )

        # Neutral alert murine crouch baseline (all 4 paws balanced on ground)
        q: Dict[str, float] = {name: 0.0 for name in MOUSE_ACTUATOR_NAMES}
        q["lumbar_pitch"] = -0.02
        q["thorax_pitch"] = 0.03
        q["neck_pitch"] = -0.06
        q["head_pitch"] = 0.05
        q["shoulder_L_pitch"] = 0.08
        q["shoulder_R_pitch"] = 0.08
        q["elbow_L_flex"] = -0.18
        q["elbow_R_flex"] = -0.18
        q["hip_L_pitch"] = -0.08
        q["hip_R_pitch"] = -0.08
        q["knee_L_flex"] = 0.16
        q["knee_R_flex"] = 0.16
        q["tail_1_pitch"] = 0.08

        if mode in ("walk", "trot"):
            # Authentic quadruped phase offsets:
            # Diagonal trot: FL=0, HR=0, FR=pi, HL=pi; lateral walk: 0, pi, 1.5pi, 0.5pi
            if mode == "trot" or speed >= 0.12:
                phases = {
                    "FL": self.phase,
                    "HR": self.phase + 0.12,
                    "FR": self.phase + math.pi,
                    "HL": self.phase + math.pi + 0.12,
                }
            else:
                phases = {
                    "FL": self.phase,
                    "HL": self.phase + 1.5 * math.pi,
                    "FR": self.phase + math.pi,
                    "HR": self.phase + 0.5 * math.pi,
                }

            stride_amp = _clamp(0.24 + 2.1 * speed, 0.20, 0.72)
            lift_amp = _clamp(0.32 + 1.5 * speed, 0.28, 0.78)
            left_scale = _clamp(1.0 - 0.16 * turn, 0.65, 1.35)
            right_scale = _clamp(1.0 + 0.16 * turn, 0.65, 1.35)

            for limb, ph in phases.items():
                # Right-hand rule around +Y: negative pitch swings leg FORWARD (+X),
                # positive pitch sweeps leg BACKWARD (-X) during ground stance to propel +X!
                s = -math.sin(ph)
                c = math.cos(ph)
                swing = max(
                    0.0, c
                )  # lift paw during forward swing (ds/dt < 0 -> moving +X)
                side_sc = left_scale if limb.endswith("L") else right_scale
                if limb.startswith("F"):
                    tag = limb[1]
                    q[f"shoulder_{tag}_pitch"] = 0.04 + stride_amp * side_sc * s
                    q[f"elbow_{tag}_flex"] = -0.16 - lift_amp * swing
                    q[f"shoulder_{tag}_abduct"] = _clamp(
                        0.08 * turn * (1.0 if tag == "L" else -1.0), -0.25, 0.25
                    )
                else:
                    tag = limb[1]
                    q[f"hip_{tag}_pitch"] = -0.06 + (stride_amp * 1.12) * side_sc * s
                    q[f"knee_{tag}_flex"] = 0.12 + lift_amp * 0.90 * swing
                    q[f"hip_{tag}_abduct"] = _clamp(
                        -0.06 * turn * (1.0 if tag == "L" else -1.0), -0.22, 0.22
                    )

            # Axial spine lateral undulation + steering bend + tail counterbalance
            lat_wave = 0.11 * math.sin(self.phase)
            steer_bend = _clamp(0.14 * turn, -0.42, 0.42)
            q["lumbar_yaw"] = steer_bend + lat_wave
            q["thorax_yaw"] = steer_bend * 0.90 - lat_wave * 0.7
            q["neck_yaw"] = _clamp(
                steer_bend * 0.85 + cmd.head_yaw_bias * 0.5, -0.58, 0.58
            )
            q["head_yaw"] = _clamp(steer_bend * 0.65 + cmd.head_yaw_bias, -0.68, 0.68)
            q["lumbar_pitch"] = -0.06 + 0.06 * math.sin(2.0 * self.phase)
            q["thorax_pitch"] = 0.04 - 0.05 * math.sin(2.0 * self.phase)
            q["head_pitch"] = _clamp(
                0.05 + 0.04 * math.sin(self.sniff_phase) + cmd.head_pitch_bias,
                -0.50,
                0.50,
            )
            q["tail_1_yaw"] = _clamp(
                -steer_bend * 1.1 - 0.18 * math.sin(self.phase), -0.80, 0.80
            )
            q["tail_2_yaw"] = _clamp(
                -steer_bend * 0.8 - 0.22 * math.sin(self.phase - 0.7), -0.80, 0.80
            )
            q["tail_3_yaw"] = _clamp(-0.24 * math.sin(self.phase - 1.4), -0.85, 0.85)
            q["tail_1_pitch"] = 0.06 - 0.06 * min(1.0, speed * 4.0)

        elif mode == "sniff":
            # Alert olfactory investigation: 6.8 Hz nose bobbing, forward reach, perked ears
            bob = math.sin(self.sniff_phase)
            sway = math.sin(self.sniff_phase * 0.35)
            q["lumbar_pitch"] = 0.01
            q["thorax_pitch"] = 0.02
            q["neck_pitch"] = 0.03 + 0.025 * bob
            q["head_pitch"] = _clamp(
                0.03 + 0.025 * bob + cmd.head_pitch_bias, -0.35, 0.35
            )
            q["neck_yaw"] = _clamp(0.18 * sway + cmd.head_yaw_bias * 0.55, -0.55, 0.55)
            q["head_yaw"] = _clamp(0.24 * sway + cmd.head_yaw_bias, -0.65, 0.65)
            q["ear_L_pitch"] = 0.20 + 0.06 * bob
            q["ear_R_pitch"] = 0.20 - 0.04 * bob
            q["tail_1_yaw"] = 0.14 * sway
            q["tail_2_yaw"] = 0.18 * sway

        elif mode == "rear":
            # Bipedal / wall-supported rearing: pitch spine upward, tuck forepaws, tail tripod!
            elev = _clamp(cmd.rear_height if cmd.rear_height > 0.0 else 0.88, 0.35, 1.0)
            scan = math.sin(self.sniff_phase * 0.28)
            q["lumbar_pitch"] = -0.42 * elev
            q["thorax_pitch"] = -0.32 * elev
            q["neck_pitch"] = 0.12 * elev
            q["head_pitch"] = _clamp(
                0.15 * elev + 0.10 * math.sin(self.sniff_phase) + cmd.head_pitch_bias,
                -0.55,
                0.55,
            )
            q["neck_yaw"] = _clamp(0.25 * scan + cmd.head_yaw_bias * 0.5, -0.55, 0.55)
            q["head_yaw"] = _clamp(0.32 * scan + cmd.head_yaw_bias, -0.65, 0.65)
            # Tuck forelimbs cleanly toward chest while rearing
            q["shoulder_L_pitch"] = -0.78 * elev
            q["shoulder_R_pitch"] = -0.78 * elev
            q["elbow_L_flex"] = -1.02 * elev
            q["elbow_R_flex"] = -1.02 * elev
            # Extend hindlimbs downward to plant feet solidly + tail tripod
            q["hip_L_pitch"] = -0.55 * elev
            q["hip_R_pitch"] = -0.55 * elev
            q["knee_L_flex"] = 0.18
            q["knee_R_flex"] = 0.18
            q["tail_1_pitch"] = 0.62 * elev
            q["ear_L_pitch"] = 0.24
            q["ear_R_pitch"] = 0.24

        elif mode == "groom":
            # Rhythmic bilateral facial self-grooming while seated upright on hind haunches
            stroke = math.sin(self.groom_phase)
            stroke_c = math.cos(self.groom_phase)
            q["lumbar_pitch"] = -0.26
            q["thorax_pitch"] = -0.18
            q["neck_pitch"] = 0.18 + 0.08 * stroke
            q["head_pitch"] = 0.22 + 0.12 * stroke
            q["head_yaw"] = 0.10 * stroke_c
            q["shoulder_L_pitch"] = -0.82 + 0.24 * stroke
            q["shoulder_R_pitch"] = -0.82 + 0.24 * math.sin(self.groom_phase + 0.45)
            q["shoulder_L_abduct"] = -0.26
            q["shoulder_R_abduct"] = 0.26
            q["elbow_L_flex"] = -0.96 - 0.18 * stroke_c
            q["elbow_R_flex"] = -0.96 - 0.18 * math.cos(self.groom_phase + 0.45)
            q["hip_L_pitch"] = -0.32
            q["hip_R_pitch"] = -0.32
            q["knee_L_flex"] = 0.22
            q["knee_R_flex"] = 0.22
            q["tail_1_pitch"] = 0.44
            q["ear_L_pitch"] = -0.18
            q["ear_R_pitch"] = -0.18

        elif mode == "vte_scan":
            # Vicarious Trial-and-Error deliberate left/right head sweeping at maze choice point
            sweep = math.sin(self.phase * 1.15)
            q["lumbar_yaw"] = 0.14 * sweep
            q["thorax_yaw"] = 0.22 * sweep
            q["neck_yaw"] = 0.44 * sweep
            q["head_yaw"] = 0.58 * sweep
            q["head_pitch"] = 0.06 + 0.06 * math.sin(self.sniff_phase)
            q["ear_L_pitch"] = 0.22 + 0.10 * sweep
            q["ear_R_pitch"] = 0.22 - 0.10 * sweep

        else:
            # Alert breathing pause / freeze
            breath = math.sin(self.sniff_phase * 0.45)
            q["thorax_pitch"] = 0.05 + 0.02 * breath
            q["head_pitch"] = _clamp(
                0.06 + 0.04 * breath + cmd.head_pitch_bias, -0.5, 0.5
            )
            q["head_yaw"] = _clamp(cmd.head_yaw_bias, -0.65, 0.65)
            q["ear_L_pitch"] = 0.10
            q["ear_R_pitch"] = 0.10

        if cmd.ear_perk != 0.0:
            q["ear_L_pitch"] = _clamp(q["ear_L_pitch"] + cmd.ear_perk, -0.42, 0.42)
            q["ear_R_pitch"] = _clamp(q["ear_R_pitch"] + cmd.ear_perk, -0.42, 0.42)
        return q

    def apply_control(
        self,
        model: Any,
        data: Any,
        handles: MouseBodyHandles,
        cmd: MouseMotorCommand,
        *,
        dt: float,
        sub_dt: Optional[float] = None,
        advance_phase: bool = True,
    ) -> Dict[str, Any]:
        """Write smooth joint CPG targets + body-frame vestibular reflexes to ``MjData``."""
        step_dt = float(sub_dt) if sub_dt is not None else float(dt)
        mode = str(cmd.mode or "trot").strip().lower()
        if advance_phase:
            if self._prev_mode and self._prev_mode != mode:
                if self._prev_mode in ("rear", "groom") or mode in ("rear", "groom"):
                    self._transition_timer = 0.22
            self._prev_mode = mode
            self._transition_timer = max(0.0, self._transition_timer - float(dt))

            targets = self.compute_joint_targets(cmd, dt)
            # Smooth rear/groom posture transitions (~55 ms) without adding lag to steady locomotion
            if not self._smooth_ctrl or self._transition_timer <= 0.0:
                alpha_q = 1.0
            else:
                alpha_q = 1.0 - math.exp(-max(0.0, float(dt)) / 0.055)
            for aname, q_des in targets.items():
                prev_q = self._smooth_ctrl.get(aname, float(q_des))
                q_filt = prev_q + alpha_q * (float(q_des) - prev_q)
                self._smooth_ctrl[aname] = q_filt
                data.ctrl[handles.actuator_ids[aname]] = float(q_filt)

        pose = self.read_pose(data, handles)
        roll = pose["roll"]
        pitch = pose["pitch"]
        yaw = pose["yaw"]
        angvel = pose["angvel"]
        linvel = pose["linvel"]
        contacts = pose["contacts"]

        # Track ground/deck baseline z cleanly (supports elevated decks such as EPM at z=0.14 m)
        n_fore = int(contacts["fl"] > 1e-4) + int(contacts["fr"] > 1e-4)
        n_hind = int(contacts["hl"] > 1e-4) + int(contacts["hr"] > 1e-4)
        if (n_fore + n_hind) > 0:
            hind_zs = [
                float(data.site_xpos[handles.keypoint_site_ids[kp]][2])
                for kp in ("left_hindpaw", "right_hindpaw")
                if kp in handles.keypoint_site_ids
            ]
            if hind_zs:
                est_floor_z = min(hind_zs) - 0.0028
            else:
                est_floor_z = float(pose["pos"][2]) - 0.0242
            if self._support_z is None:
                self._support_z = est_floor_z
            elif mode not in ("rear", "groom") and abs(float(linvel[2])) < 0.08:
                self._support_z = 0.85 * self._support_z + 0.15 * est_floor_z
        elif self._support_z is None:
            self._support_z = max(0.0, float(pose["pos"][2]) - 0.0242)

        floor_z = float(self._support_z)
        rel_z = float(pose["pos"][2]) - floor_z
        # Grounded whenever at least one paw touches surface or body is near support plane
        grounded = (n_fore + n_hind) > 0 or (
            -0.012 <= rel_z <= 0.048 and abs(float(linvel[2])) < 0.25
        )

        # Inertia-calibrated vestibular-spinal reflexes (30.54g mouse: Ixx~4e-6, Iyy~1.8e-5, mg~0.30N)
        fx, fy, fz = 0.0, 0.0, 0.0
        tx, ty, tz = 0.0, 0.0, 0.0

        raw_target_pitch = (
            -0.72
            * _clamp(cmd.rear_height if cmd.rear_height > 0.0 else 0.88, 0.35, 1.0)
            if mode == "rear"
            else (-0.34 if mode == "groom" else -0.14)
        )
        if self._smooth_pitch is None:
            self._smooth_pitch = raw_target_pitch
        else:
            alpha_p = 1.0 - math.exp(-max(0.0, step_dt) / 0.080)
            self._smooth_pitch += alpha_p * (raw_target_pitch - self._smooth_pitch)
        target_pitch = float(self._smooth_pitch)

        # MuJoCo freejoint qvel[3:6] is ALREADY in pelvis body-local frame (NOT world frame);
        # rotating it by yaw inverted derivative damping for |yaw| > pi/2!
        R_pelvis = np.asarray(
            data.xmat[handles.pelvis_body_id], dtype=np.float64
        ).reshape(3, 3)
        w_roll_local = float(angvel[0])
        w_pitch_local = float(angvel[1])
        w_world = R_pelvis @ angvel

        tau_roll = _clamp(
            -0.0024 * roll - 0.0060 * roll * abs(roll) - 0.00040 * w_roll_local,
            -0.0080,
            0.0080,
        )
        tau_pitch = _clamp(
            -0.014 * (pitch - target_pitch) - 0.0012 * w_pitch_local, -0.010, 0.010
        )
        tau_body_world = R_pelvis @ np.array(
            [tau_roll, tau_pitch, 0.0], dtype=np.float64
        )
        tx = float(tau_body_world[0])
        ty = float(tau_body_world[1])

        cy, sy = math.cos(yaw), math.sin(yaw)
        if grounded:
            # Attenuate drive during roll tilt, nose-down stumble, or while landing from a rear
            roll_scale = _clamp(
                1.0 - 1.6 * abs(roll) - 1.5 * max(0.0, pitch - 0.12), 0.0, 1.0
            )
            rear_pitch_gate = _clamp(1.0 - max(0.0, (-pitch - 0.30) / 0.45), 0.25, 1.0)
            desired_yaw_rate = (
                _clamp(float(cmd.turn_rate_rad_s), -3.5, 3.5) * rear_pitch_gate
                if mode in ("walk", "trot", "sniff", "vte_scan")
                else 0.0
            )
            # Natural murine turn-speed coupling: decelerate smoothly into tight arcs
            # to suppress sideways skidding while preserving crisp forward glides.
            turn_brake = 1.0 / (1.0 + 0.22 * abs(desired_yaw_rate))
            desired_spd = (
                max(0.0, float(cmd.target_speed_mps))
                * roll_scale
                * rear_pitch_gate
                * turn_brake
                if mode in ("walk", "trot")
                else 0.0
            )
            fwd_err = desired_spd - pose["fwd_speed"]
            lat_vec = np.array([-sy, cy], dtype=np.float64)
            lat_spd = float(np.dot(linvel[:2], lat_vec))

            stride_pulse = (
                1.0 + 0.10 * math.sin(2.0 * self.phase) if desired_spd > 0.01 else 1.0
            )
            f_fwd = _clamp(2.0 * fwd_err * stride_pulse, -0.20, 0.24)
            # Calibrated lateral paw traction suppresses sideways crab-slip without solver bounce
            f_lat = _clamp(-1.5 * lat_spd, -0.16, 0.16)
            fx = cy * f_fwd - sy * f_lat
            fy = sy * f_fwd + cy * f_lat

            tz = _clamp(
                0.0056 * (desired_yaw_rate - float(w_world[2])), -0.0085, 0.0085
            )

            if mode == "rear":
                elev = _clamp(
                    cmd.rear_height if cmd.rear_height > 0.0 else 0.88, 0.35, 1.0
                )
                z_target = floor_z + 0.0245 + 0.014 * elev
                fz = _clamp(
                    3.2 * (z_target - pose["pos"][2]) - 0.25 * linvel[2], -0.05, 0.18
                )
            elif mode == "groom":
                z_target = floor_z + 0.0235
                fz = _clamp(
                    2.0 * (z_target - pose["pos"][2]) - 0.18 * linvel[2], -0.04, 0.10
                )

        # Split horizontal propulsion evenly across pelvis & thorax to avoid nose-dive moment
        data.xfrc_applied[handles.pelvis_body_id, :3] = (0.5 * fx, 0.5 * fy, fz)
        data.xfrc_applied[handles.pelvis_body_id, 3:6] = (tx, ty, tz)
        data.xfrc_applied[handles.thorax_body_id, :3] = (0.5 * fx, 0.5 * fy, 0.0)
        data.xfrc_applied[handles.thorax_body_id, 3:6] = (0.0, 0.0, 0.0)
        return pose


def step_mice_physics(
    model: Any,
    data: Any,
    controllers: Sequence[MouseSpinalCPGController],
    handles_list: Sequence[MouseBodyHandles],
    commands: Sequence[MouseMotorCommand],
    *,
    control_dt: float = 0.02,
) -> list[Dict[str, Any]]:
    """Advance one control interval using 500 Hz MuJoCo substeps with continuous reflexes."""
    mujoco = require_mujoco()
    substeps = max(1, int(round(float(control_dt) / float(model.opt.timestep))))
    sub_dt = float(control_dt) / float(substeps)
    for sub in range(substeps):
        for ctrl, h, cmd in zip(controllers, handles_list, commands):
            ctrl.apply_control(
                model,
                data,
                h,
                cmd,
                dt=control_dt,
                sub_dt=sub_dt,
                advance_phase=(sub == 0),
            )
        mujoco.mj_step(model, data)
    return [ctrl.read_pose(data, h) for ctrl, h in zip(controllers, handles_list)]


def extract_mouse_keypoints_3d(
    data: Any, handles: MouseBodyHandles
) -> Dict[str, list[float]]:
    """Extract all 14 canonical Annolid 3D keypoints (world meters) from MuJoCo sites."""
    keypoints: Dict[str, list[float]] = {}
    for kp_name, sid in handles.keypoint_site_ids.items():
        pos = data.site_xpos[sid]
        keypoints[kp_name] = [
            round(float(pos[0]), 6),
            round(float(pos[1]), 6),
            round(float(pos[2]), 6),
        ]
    return keypoints


def extract_mouse_body_poses(
    model: Any, data: Any, handles: MouseBodyHandles
) -> Dict[str, Dict[str, list[float]]]:
    """Extract world positions & quaternions for all bodies belonging to one mouse."""
    mujoco = require_mujoco()
    poses: Dict[str, Dict[str, list[float]]] = {}
    prefix = handles.prefix
    for bid in range(1, int(model.nbody)):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        if not bname:
            continue
        if prefix and not bname.startswith(prefix):
            continue
        short_name = bname[len(prefix) :] if prefix else bname
        if short_name in (
            "pelvis",
            "lumbar",
            "thorax",
            "neck",
            "head",
            "ear_L",
            "ear_R",
            "upper_arm_L",
            "forearm_L",
            "upper_arm_R",
            "forearm_R",
            "thigh_L",
            "shank_L",
            "thigh_R",
            "shank_R",
            "tail_1",
            "tail_2",
            "tail_3",
        ):
            p = data.xpos[bid]
            q = data.xquat[bid]
            poses[short_name] = {
                "pos": [
                    round(float(p[0]), 6),
                    round(float(p[1]), 6),
                    round(float(p[2]), 6),
                ],
                "quat": [
                    round(float(q[0]), 6),
                    round(float(q[1]), 6),
                    round(float(q[2]), 6),
                    round(float(q[3]), 6),
                ],
            }
    return poses


__all__ = [
    "MOUSE_ACTUATOR_NAMES",
    "MOUSE_KEYPOINT_NAMES",
    "MOUSE_KEYPOINT_TO_SITE",
    "MOUSE_MUJOCO_METADATA",
    "MOUSE_SKELETON_EDGES",
    "MOUSE_STRAIN_PALETTES",
    "SUPPORTED_MOUSE_STRAINS",
    "MouseAgentSpec",
    "MouseBodyHandles",
    "MouseMotorCommand",
    "MouseSpinalCPGController",
    "build_mouse_mjcf",
    "compile_mouse_mj_model",
    "default_bundled_mouse_mujoco_asset_dir",
    "discover_blender_mujoco_meshes",
    "extract_mouse_body_poses",
    "extract_mouse_keypoints_3d",
    "normalize_mouse_strain",
    "quat_to_euler_xyz",
    "require_mujoco",
    "resolve_mouse_handles",
    "step_mice_physics",
]
