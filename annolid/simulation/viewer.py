from __future__ import annotations

import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from annolid.utils.logger import logger


def _iter_records(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                yield payload


def _point_from_shape(shape: Dict[str, Any]) -> Tuple[float, float, float] | None:
    if str(shape.get("shape_type") or "").lower() != "point":
        return None
    points = shape.get("points")
    if not isinstance(points, list) or not points:
        return None
    first = points[0]
    if not isinstance(first, (list, tuple)) or len(first) < 2:
        return None
    try:
        return float(first[0]), float(first[1]), 0.0
    except (TypeError, ValueError):
        return None


def _extract_frame_points(
    record: Dict[str, Any],
) -> Dict[str, Tuple[float, float, float]]:
    simulation = (record.get("otherData") or {}).get("simulation") or {}
    state = simulation.get("state") or {}
    site_targets = state.get("site_targets") or {}
    points: Dict[str, Tuple[float, float, float]] = {}
    if isinstance(site_targets, dict):
        for label, coords in site_targets.items():
            if not isinstance(coords, (list, tuple)) or len(coords) < 3:
                continue
            try:
                px, py, pz = float(coords[0]), float(coords[1]), float(coords[2])
                if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
                    continue
                points[str(label)] = (px, py, pz)
            except (TypeError, ValueError):
                continue
    if points:
        return points

    for shape in record.get("shapes") or []:
        if not isinstance(shape, dict):
            continue
        label = str(shape.get("display_label") or shape.get("label") or "").strip()
        if not label:
            continue
        point = _point_from_shape(shape)
        if point is None:
            continue
        points[label] = point
    return points


def _extract_edges(metadata: Dict[str, Any]) -> List[List[str]]:
    candidate = metadata.get("viewer_edges") or metadata.get("skeleton_edges") or []
    if not isinstance(candidate, list):
        return []
    edges: List[List[str]] = []
    for item in candidate:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        left = str(item[0]).strip()
        right = str(item[1]).strip()
        if left and right:
            edges.append([left, right])
    return edges


def _infer_edges_from_labels(labels: List[str]) -> List[List[str]]:
    by_norm = {str(label).strip().lower(): str(label) for label in labels}
    edges: List[List[str]] = []

    def add(left_candidates: List[str], right_candidates: List[str]) -> None:
        left = next(
            (by_norm[name] for name in left_candidates if name in by_norm), None
        )
        right = next(
            (by_norm[name] for name in right_candidates if name in by_norm), None
        )
        if left and right and left != right:
            edge = [left, right]
            if edge not in edges and edge[::-1] not in edges:
                edges.append(edge)

    add(["nose", "head", "head_site"], ["thorax", "thorax_site"])
    add(["thorax", "thorax_site"], ["abdomen", "abdomen_tip", "abdomen_tip_site"])
    add(["head", "head_site"], ["left_antenna", "left_antenna_site", "antenna_left"])
    add(["head", "head_site"], ["right_antenna", "right_antenna_site", "antenna_right"])
    # Rat v2 / quadruped skeleton edges
    add(["nose", "nose_site"], ["head", "head_site"])
    add(["head", "head_site"], ["left_ear", "left_ear_site"])
    add(["head", "head_site"], ["right_ear", "right_ear_site"])
    add(["head", "head_site"], ["neck", "cervical_site"])
    add(["neck", "cervical_site"], ["thorax", "torso", "torso_center"])
    add(["thorax", "torso"], ["torso_center", "lumbar", "lumbar_site"])
    add(["torso_center"], ["lumbar", "lumbar_site"])
    add(["lumbar", "lumbar_site"], ["pelvis"])
    add(["pelvis"], ["tail_base", "tail_base_site"])
    add(["tail_base", "tail_base_site"], ["tail_mid", "tail_mid_site"])
    add(["tail_mid", "tail_mid_site"], ["tail_tip", "tail_tip_site"])
    add(["thorax", "torso"], ["left_forepaw", "finger_sensor_l", "hand_l"])
    add(["thorax", "torso"], ["right_forepaw", "finger_sensor_r", "hand_r"])
    add(["pelvis"], ["left_hindpaw", "toe_sensor_l", "foot_l"])
    add(["pelvis"], ["right_hindpaw", "toe_sensor_r", "foot_r"])
    # Mouse 14-keypoint quadruped skeleton edges
    add(["nose"], ["neck"])
    add(["neck"], ["left_ear"])
    add(["neck"], ["right_ear"])
    add(["neck"], ["spine_mid"])
    add(["spine_mid"], ["left_hip"])
    add(["spine_mid"], ["right_hip"])
    add(["spine_mid"], ["tail_base"])
    add(["neck"], ["left_forepaw"])
    add(["neck"], ["right_forepaw"])
    add(["left_hip"], ["left_hindpaw"])
    add(["right_hip"], ["right_hindpaw"])
    for seg, prefix in (
        ("t1_left", "left_front"),
        ("t1_right", "right_front"),
        ("t2_left", "left_middle"),
        ("t2_right", "right_middle"),
        ("t3_left", "left_hind"),
        ("t3_right", "right_hind"),
    ):
        add(
            ["thorax", "thorax_site"],
            [
                f"tarsus_{seg}",
                f"{prefix}_leg_tip",
                f"{prefix}_tarsus_site",
                f"claw_{seg}",
            ],
        )
        add([f"tarsus_{seg}", f"{prefix}_tarsus_site"], [f"claw_{seg}"])
    if not edges and len(labels) >= 2:
        from annolid.annotation.pose_schema import infer_pose_skeleton_edges

        edges = [[a, b] for a, b in infer_pose_skeleton_edges(labels, preset="auto")]
    return edges


def build_simulation_view_payload(path: str | Path) -> Dict[str, Any]:
    source = Path(path).expanduser()
    frames: List[Dict[str, Any]] = []
    labels: List[str] = []
    label_seen: set[str] = set()
    adapter_name = ""
    run_metadata: Dict[str, Any] = {}
    mapping_metadata: Dict[str, Any] = {}
    title = ""

    for record in _iter_records(source):
        simulation = (record.get("otherData") or {}).get("simulation") or {}
        adapter_name = str(simulation.get("adapter") or adapter_name or "").strip()
        run_metadata = dict(simulation.get("run_metadata") or run_metadata or {})
        mapping_metadata = dict(
            simulation.get("mapping_metadata") or mapping_metadata or {}
        )
        if not title:
            title = str(
                record.get("video_name") or record.get("videoName") or ""
            ).strip()

        point_map = _extract_frame_points(record)
        frame_points: List[Dict[str, Any]] = []
        for label, coords in point_map.items():
            frame_points.append(
                {
                    "label": label,
                    "x": coords[0],
                    "y": coords[1],
                    "z": coords[2],
                }
            )
            if label not in label_seen:
                label_seen.add(label)
                labels.append(label)

        state = dict(simulation.get("state") or {})
        diagnostics = dict(simulation.get("diagnostics") or {})
        raw_fidx = record.get("frame_index")
        if raw_fidx is None:
            raw_fidx = record.get("frame")
        frame_entry: Dict[str, Any] = {
            "frame_index": int(raw_fidx) if raw_fidx is not None else 0,
            "timestamp_sec": record.get("timestamp_sec"),
            "points": frame_points,
            "qpos": list(state.get("qpos") or []),
            "diagnostics": diagnostics,
            "dry_run": bool(state.get("dry_run", False)),
        }
        if isinstance(state.get("body_poses"), dict):
            frame_entry["body_poses"] = dict(state["body_poses"])
        if isinstance(state.get("model_pose"), dict):
            frame_entry["model_pose"] = dict(state["model_pose"])
        if isinstance(state.get("root_pos"), list):
            frame_entry["root_pos"] = list(state["root_pos"])
        if isinstance(state.get("root_euler"), list):
            frame_entry["root_euler"] = list(state["root_euler"])
        behavior = simulation.get("behavior") or diagnostics.get("behavior")
        if behavior:
            frame_entry["behavior"] = str(behavior)
        if isinstance(simulation.get("agents"), dict):
            frame_entry["agents"] = dict(simulation["agents"])
        elif isinstance(state.get("agents"), dict):
            frame_entry["agents"] = dict(state["agents"])
        block_x = simulation.get("movable_block_x_m")
        if block_x is None:
            block_x = diagnostics.get("movable_block_x_m")
        if block_x is not None:
            try:
                frame_entry["movable_block_x_m"] = float(block_x)
            except (TypeError, ValueError):
                pass
        frames.append(frame_entry)

    metadata = dict(mapping_metadata.get("metadata") or {})
    coordinate_system = dict(mapping_metadata.get("coordinate_system") or {})
    explicit_edges = _extract_edges(metadata) or _extract_edges(run_metadata)
    return {
        "kind": "annolid-simulation-v1",
        "title": title or source.stem,
        "adapter": adapter_name,
        "labels": labels,
        "edges": explicit_edges or _infer_edges_from_labels(labels),
        "metadata": {
            "run_metadata": run_metadata,
            "mapping_metadata": mapping_metadata,
            "coordinate_system": coordinate_system,
        },
        "frames": frames,
    }


def _attach_flybody_viewer_assets(
    payload: Dict[str, Any], target_dir: Path
) -> Dict[str, Any]:
    adapter = str(payload.get("adapter") or "").strip().lower()
    if not adapter.startswith("flybody"):
        return payload
    frames = payload.get("frames") or []
    has_body_poses = any(
        isinstance(frame, dict) and bool(frame.get("body_poses")) for frame in frames
    )
    has_model_pose = any(
        isinstance(frame, dict) and bool(frame.get("model_pose")) for frame in frames
    )
    if not has_body_poses and not has_model_pose:
        return payload
    try:
        from annolid.gui.threejs_examples import (
            attach_flybody_floor,
            attach_flybody_mesh,
            attach_flybody_mesh_parts,
        )
    except Exception:
        return payload

    enriched = dict(payload)
    if has_body_poses:
        enriched = attach_flybody_mesh_parts(enriched, target_dir)
    if not enriched.get("mesh"):
        enriched = attach_flybody_mesh(enriched, target_dir)
    enriched = attach_flybody_floor(enriched)
    floor = (enriched.get("environment") or {}).get("floor") or {}
    model_scale = float(
        ((frames or [{}])[0].get("model_pose") or {}).get("scale") or 7.5
    )
    if isinstance(floor.get("position"), list) and len(floor["position"]) >= 3:
        floor_pos = floor["position"]
        normalized_floor = dict(floor)
        normalized_floor["position"] = [
            0.0,
            float(floor_pos[2]) * model_scale,
            0.0,
        ]
        enriched["environment"] = dict(enriched.get("environment") or {})
        enriched["environment"]["floor"] = normalized_floor
    if enriched.get("mesh"):
        enriched.setdefault("display", {})
        enriched["display"].update(
            {
                "show_points": False,
                "show_labels": False,
                "show_edges": False,
                "show_trails": False,
            }
        )
    return enriched


def _normalize_mujoco_frames_to_yup(
    enriched: Dict[str, Any],
    frames: List[Dict[str, Any]],
    meta: Dict[str, Any],
    world_scale: float = 10.0,
) -> None:
    """Convert MuJoCo Z-up meter frame points to Three.js Y-up decimeters in place."""
    coord = dict(meta.get("coordinate_system") or {})
    if str(coord.get("up_axis") or "").upper() == "Y":
        return
    converted_frames: List[Dict[str, Any]] = []
    for frame in frames:
        if not isinstance(frame, dict):
            continue
        item = dict(frame)
        raw_pts = item.get("points")
        if isinstance(raw_pts, list):
            normalized_pts: list[dict[str, Any]] = []
            for pt in raw_pts:
                if not (isinstance(pt, dict) and all(k in pt for k in ("x", "y", "z"))):
                    continue
                try:
                    px, py, pz = float(pt["x"]), float(pt["y"]), float(pt["z"])
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
                    continue
                normalized_pts.append(
                    {
                        "label": str(pt.get("label") or ""),
                        "x": round(px * world_scale, 5),
                        "y": round(pz * world_scale, 5),
                        "z": round(-py * world_scale, 5),
                    }
                )
            item["points"] = normalized_pts
        converted_frames.append(item)
    enriched["frames"] = converted_frames
    coord["units"] = "decimeters"
    coord["up_axis"] = "Y"
    meta["coordinate_system"] = coord
    enriched["metadata"] = meta


def _attach_rat_ncap_viewer_assets(payload: Dict[str, Any]) -> Dict[str, Any]:
    adapter = str(payload.get("adapter") or "").strip().lower()
    if adapter != "rat_ncap":
        return payload
    frames = payload.get("frames") or []
    if not frames:
        return payload
    enriched = dict(payload)
    meta = dict(enriched.get("metadata") or {})
    run_meta = dict(meta.get("run_metadata") or {})
    rat_meta = dict(meta.get("rat_ncap") or {})
    coat = (
        str(rat_meta.get("coat") or run_meta.get("coat") or "black_hooded").strip()
        or "black_hooded"
    )
    world_scale = 10.0

    # Normalize MuJoCo Z-up meter points to Three.js Y-up decimeters if needed so
    # points/trails align cleanly with the 41-bone skinned Rat v2 mesh.
    _normalize_mujoco_frames_to_yup(enriched, frames, meta, world_scale=world_scale)

    enriched.setdefault(
        "mesh",
        {
            "type": "rat_v2_skinned",
            "coat": coat,
            "world_scale": world_scale,
        },
    )
    env = dict(enriched.get("environment") or {})
    env.setdefault(
        "floor",
        {
            "type": "plane",
            "size": [14.0, 14.0],
            "position": [0.0, 0.0, 0.0],
            "color": "#90a4bc",
            "gridColor": "#64748b",
        },
    )
    enriched["environment"] = env
    display = dict(enriched.get("display") or {})
    display.setdefault("show_points", False)
    display.setdefault("show_labels", False)
    display.setdefault("show_edges", False)
    display.setdefault("show_trails", True)
    enriched["display"] = display
    enriched.setdefault(
        "playback",
        {
            "autoplay": True,
            "loop": True,
            "interval_ms": 40,
        },
    )
    return enriched


def _attach_mouse_mujoco_viewer_assets(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Attach the live Three.js Mus musculus digital twin, 6-assay arena, and Y-up decimeter frames."""
    adapter = str(payload.get("adapter") or "").strip().lower()
    if adapter not in {"mouse_mujoco", "mouse", "mouse-mujoco"}:
        return payload
    frames = payload.get("frames") or []
    if not frames:
        return payload

    enriched = dict(payload)
    meta = dict(enriched.get("metadata") or {})
    run_meta = dict(meta.get("run_metadata") or {})
    world_scale = 10.0  # 1 m -> 10 Three.js decimeters (mouse ~0.94 units nose-to-rump)
    _normalize_mujoco_frames_to_yup(enriched, frames, meta, world_scale=world_scale)

    task = str(run_meta.get("task") or "open_field").strip().lower() or "open_field"
    strain = str(run_meta.get("strain") or "agouti").strip().lower() or "agouti"
    partner_strain = (
        str(run_meta.get("partner_strain") or "balbc").strip().lower() or "balbc"
    )
    sex = str(run_meta.get("sex") or "female").strip().lower() or "female"
    arena_meta = dict(run_meta.get("arena") or {"task": task})
    arena_meta.setdefault("task", task)
    is_dyad = task in {"social_dyad", "fpct_competition", "tube_test"} or any(
        isinstance(frame, dict)
        and isinstance(frame.get("agents"), dict)
        and len(frame["agents"]) > 1
        for frame in enriched.get("frames") or []
    )

    enriched.setdefault(
        "mesh",
        {
            "type": "mouse_mujoco_twin",
            "strain": strain,
            "partner_strain": partner_strain,
            "sex": sex,
            "task": task,
            "world_scale": world_scale,
            "is_dyad": is_dyad,
            "arena": arena_meta,
        },
    )

    env = dict(enriched.get("environment") or {})
    env.setdefault(
        "floor",
        {
            "type": "plane",
            "size": [6.0, 6.0],
            "position": [0.0, 0.0, 0.0],
            "color": "#94a3b8",
            "gridColor": "#475569",
        },
    )
    enriched["environment"] = env

    display = dict(enriched.get("display") or {})
    display.setdefault("show_points", False)
    display.setdefault("show_labels", False)
    display.setdefault("show_edges", False)
    display.setdefault("show_trails", True)
    enriched["display"] = display
    control_dt_val = run_meta.get("control_dt")
    interval_ms = 20
    if control_dt_val is not None:
        try:
            dt_f = float(control_dt_val)
            if dt_f > 0.0:
                interval_ms = max(8, int(round(dt_f * 1000.0)))
        except (TypeError, ValueError):
            pass
    enriched.setdefault(
        "playback",
        {
            "autoplay": True,
            "loop": True,
            "interval_ms": interval_ms,
        },
    )
    return enriched


def export_simulation_view_payload(
    source_path: str | Path, *, out_dir: str | Path | None = None
) -> Path:
    import hashlib

    from annolid.utils.atomic_io import atomic_write_text

    source = Path(source_path).expanduser()
    resolved_src = source.resolve()
    target_dir = (
        Path(out_dir).expanduser()
        if out_dir is not None
        else Path(tempfile.gettempdir()) / "annolid_simulation_viewer"
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    if out_dir is None and os.name != "nt":
        try:
            os.chmod(target_dir, 0o700)
        except OSError:
            logger.debug("Failed setting 0o700 on simulation viewer cache dir")
    if out_dir is None:
        path_tag = hashlib.sha256(str(resolved_src).encode("utf-8")).hexdigest()[:10]
        out_path = target_dir / f"{source.stem}.{path_tag}.simulation-view.json"
    else:
        out_path = target_dir / f"{source.stem}.simulation-view.json"
    if out_path.exists():
        try:
            if out_path.stat().st_mtime_ns >= source.stat().st_mtime_ns:
                logger.info("Reusing cached simulation viewer payload: %s", out_path)
                return out_path
        except OSError:
            pass
    started = time.perf_counter()
    payload = build_simulation_view_payload(source)
    payload = _attach_flybody_viewer_assets(payload, target_dir)
    payload = _attach_rat_ncap_viewer_assets(payload)
    payload = _attach_mouse_mujoco_viewer_assets(payload)
    atomic_write_text(out_path, json.dumps(payload, separators=(",", ":")))
    logger.info(
        "Exported simulation viewer payload to %s in %.1fms",
        out_path,
        (time.perf_counter() - started) * 1000.0,
    )
    return out_path
