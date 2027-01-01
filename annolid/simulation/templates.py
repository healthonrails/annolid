from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from annolid.annotation.pose_schema import PoseSchema
from annolid.simulation.mapping import simulation_mapping_from_dict
from annolid.simulation.types import SimulationMapping
from annolid.utils.atomic_io import atomic_write_text


def generate_flybody_mapping_template(
    *,
    keypoints: Sequence[str],
    pose_schema: PoseSchema | None = None,
) -> SimulationMapping:
    ordered_keypoints = _normalize_keypoints(keypoints, pose_schema=pose_schema)
    keypoint_to_site = {
        name: f"{_sanitize_name(name)}_site" for name in ordered_keypoints if name
    }
    metadata = {
        "template": "flybody",
        "notes": [
            "Replace generated site names with the actual FlyBody site names.",
            "Fill site_to_joint once the target MuJoCo model is finalized.",
            "Set camera_intrinsics when using depth-assisted 2D-to-3D lifting.",
        ],
    }
    return simulation_mapping_from_dict(
        {
            "backend": "flybody",
            "keypoint_to_site": keypoint_to_site,
            "site_to_joint": {},
            "coordinate_system": {
                "units": "meters",
                "camera_intrinsics": {
                    "fx": None,
                    "fy": None,
                    "cx": None,
                    "cy": None,
                },
            },
            "metadata": metadata,
        }
    )


def generate_rat_ncap_mapping_template(
    *,
    keypoints: Sequence[str],
    pose_schema: PoseSchema | None = None,
) -> SimulationMapping:
    """Generate a Rat v2 / Rat NCAP keypoint-to-site mapping template."""
    from annolid.simulation.rat_ncap import RAT_V2_KEYPOINT_TO_SITE

    ordered_keypoints = _normalize_keypoints(keypoints, pose_schema=pose_schema)
    keypoint_to_site = {
        name: RAT_V2_KEYPOINT_TO_SITE.get(
            _sanitize_name(name), f"{_sanitize_name(name)}_site"
        )
        for name in ordered_keypoints
        if name
    }
    site_to_joint = {
        "head": "atlas",
        "cervical_site": "cervical_extend",
        "lumbar_site": "lumbar_extend",
        "finger_sensor_L": "finger_L",
        "finger_sensor_R": "finger_R",
        "toe_sensor_L": "toe_L",
        "toe_sensor_R": "toe_R",
    }
    metadata = {
        "template": "rat_ncap",
        "species": "rattus_norvegicus",
        "body_model": "rat_v2",
        "notes": [
            "Sites follow Rat v2 / rat-ncap MuJoCo site conventions.",
            "Keep units in meters when combining with Annolid depth.ndjson lifting.",
            "Supported neuromechanical interfaces: flexor_extensor, position_stiffness, position, torque.",
        ],
    }
    return simulation_mapping_from_dict(
        {
            "backend": "rat_ncap",
            "keypoint_to_site": keypoint_to_site,
            "site_to_joint": site_to_joint,
            "coordinate_system": {
                "units": "meters",
                "camera_intrinsics": {
                    "fx": None,
                    "fy": None,
                    "cx": None,
                    "cy": None,
                },
            },
            "metadata": metadata,
        }
    )


def generate_mouse_mujoco_mapping_template(
    *,
    keypoints: Sequence[str],
    pose_schema: PoseSchema | None = None,
) -> SimulationMapping:
    """Generate a Mus musculus MuJoCo digital twin keypoint-to-site mapping template."""
    from annolid.simulation.mouse_mujoco import MOUSE_KEYPOINT_TO_SITE

    ordered_keypoints = _normalize_keypoints(keypoints, pose_schema=pose_schema)
    keypoint_to_site = {
        name: MOUSE_KEYPOINT_TO_SITE.get(
            _sanitize_name(name), f"kp_{_sanitize_name(name)}"
        )
        for name in ordered_keypoints
        if name
    }
    site_to_joint = {
        "kp_nose": "head_pitch",
        "kp_neck": "neck_pitch",
        "kp_spine_mid": "lumbar_pitch",
        "kp_left_forepaw": "elbow_L_flex",
        "kp_right_forepaw": "elbow_R_flex",
        "kp_left_hindpaw": "knee_L_flex",
        "kp_right_hindpaw": "knee_R_flex",
        "kp_tail_mid": "tail_2_yaw",
    }
    metadata = {
        "template": "mouse_mujoco",
        "species": "mus_musculus",
        "body_model": "annolid-mouse-mujoco-v1",
        "notes": [
            "Sites align 1:1 with Annolid's Blender Mus musculus digital twin keypoints.",
            "Keep units in meters when combining with Annolid depth.ndjson lifting.",
            "Supported tasks: open_field, novel_object, foraging, elevated_plus_maze, t_maze, social_dyad, fpct_competition, tube_test.",
        ],
    }
    return simulation_mapping_from_dict(
        {
            "backend": "mouse_mujoco",
            "keypoint_to_site": keypoint_to_site,
            "site_to_joint": site_to_joint,
            "coordinate_system": {
                "units": "meters",
                "camera_intrinsics": {
                    "fx": None,
                    "fy": None,
                    "cx": None,
                    "cy": None,
                },
            },
            "metadata": metadata,
        }
    )


def save_simulation_mapping_template(
    mapping: SimulationMapping,
    path: str | Path,
) -> Path:
    output_path = Path(path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "backend": mapping.backend,
        "keypoint_to_site": dict(mapping.keypoint_to_site),
        "site_to_joint": dict(mapping.site_to_joint),
        "coordinate_system": dict(mapping.coordinate_system),
        "metadata": dict(mapping.metadata),
    }
    if output_path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "PyYAML is required to save simulation mapping YAML files."
            ) from exc
        atomic_write_text(
            output_path,
            yaml.safe_dump(payload, sort_keys=False),
            encoding="utf-8",
        )
        return output_path
    atomic_write_text(output_path, json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def _normalize_keypoints(
    keypoints: Sequence[str],
    *,
    pose_schema: PoseSchema | None,
) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    if pose_schema is not None:
        for name in pose_schema.keypoints:
            label = str(name or "").strip()
            if label and label not in seen:
                seen.add(label)
                ordered.append(label)
    for name in keypoints:
        label = str(name or "").strip()
        if label and label not in seen:
            seen.add(label)
            ordered.append(label)
    return ordered


def _sanitize_name(value: str) -> str:
    out = []
    for char in str(value or "").strip().lower():
        if char.isalnum():
            out.append(char)
        else:
            out.append("_")
    return "".join(out).strip("_")
