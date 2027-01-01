from __future__ import annotations

import importlib.util
import json
import logging
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np

from annolid.data.body_part_dataset import (
    SIM_FINE_ID_TO_NAME,
    expand_snout_muzzle_mask,
    fine_id_map_to_semantic_parts,
)

from .exporters import (
    FLY_FLIP_IDX as FLY_FLIP_IDX,
    LogCallback as LogCallback,
    MOUSE_COARSE_ID_TO_NAME as MOUSE_COARSE_ID_TO_NAME,
    MOUSE_FLIP_IDX as MOUSE_FLIP_IDX,
    RAT_FLIP_IDX as RAT_FLIP_IDX,
    _bbox_from_polygons as _bbox_from_polygons,
    _build_labelme_json,
    _emit,
    _export_coco_keypoints_dataset as _export_coco_keypoints_dataset,
    _export_coco_seg_dataset as _export_coco_seg_dataset,
    _export_yolo_dataset as _export_yolo_dataset,
    _finalize_generated_dataset,
    _load_real_labelme_records as _load_real_labelme_records,
    _mask_to_polygons,
    _resolve_species_pose_spec as _resolve_species_pose_spec,
    _sanitize_stem_token,
    _write_pose_schema_files as _write_pose_schema_files,
    _write_preview_assets as _write_preview_assets,
    split_records_by_source_group as split_records_by_source_group,
)
from .flybody_render_worker import (
    FLY_PART_ID_TO_NAME,
    render_flybody_scenarios,
)
from .models import (
    MOUSE_CALMS7_KEYPOINT_NAMES,
    MOUSE_KEYPOINT_NAMES,
    RAT_KEYPOINT_NAMES,
    SimDatasetArtifact,
    SimDatasetConfig,
    VideoEnvironmentProfile,
    get_mouse_pose_schema_spec,
)
from .photometry import (
    apply_environment_photometry,
    apply_video_codec_artifacts,
    composite_foreground_onto_background,
    load_reference_background,
    match_foreground_and_composite,
    select_video_photometry_profile,
)
from .playwright_host import (
    CHROMIUM_WEBGL_ARGS as CHROMIUM_WEBGL_ARGS,
    CapturedThreeJSFrame,
    _QuietHTTPRequestHandler as _QuietHTTPRequestHandler,
    _ThreadingTCPServer as _ThreadingTCPServer,
    _start_static_server,
    capture_threejs_scenarios,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)
THREEJS_ROOT = REPO_ROOT / "annolid" / "gui" / "assets" / "threejs"
TWO_MICE_SCENE_NAME = "two_mice.html"
RAT_NCAP_SCENE_NAME = "rat_ncap.html"
TWO_MICE_SCENE_REL = f"annolid/gui/assets/threejs/{TWO_MICE_SCENE_NAME}"
RAT_NCAP_SCENE_REL = f"annolid/gui/assets/threejs/{RAT_NCAP_SCENE_NAME}"


def _resolve_codec_artifact_prob(config: SimDatasetConfig) -> float:
    raw = getattr(config, "codec_artifact_prob", 0.0)
    try:
        val = float(raw or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return float(np.clip(val, 0.0, 1.0)) if math.isfinite(val) else 0.0


def _resolve_mouse_subject_count(
    config: SimDatasetConfig, profile: Optional[VideoEnvironmentProfile]
) -> int:
    if config.mouse_subject_count is not None:
        return max(1, min(6, int(config.mouse_subject_count)))
    if profile is not None and int(profile.estimated_subject_count) >= 1:
        return max(1, min(6, int(profile.estimated_subject_count)))
    return 2


def _extract_mouse_parts_from_maps(
    inst_mask: np.ndarray,
    fine_map: np.ndarray,
    coarse_map: np.ndarray,
    *,
    export_level: str,
) -> dict[str, list[list[list[float]]]]:
    """Extract anatomical mouse body-part polygons matching the chosen export granularity."""
    level = str(export_level or "parts").strip().lower()
    parts: dict[str, list[list[list[float]]]] = {}

    if level == "fine_parts":
        head_m = inst_mask & (fine_map == 1)
        torso_m = inst_mask & (fine_map >= 5) & (fine_map <= 10)
        for fid, pname in SIM_FINE_ID_TO_NAME.items():
            pm = inst_mask & (fine_map == fid)
            if fid == 2:
                pm = expand_snout_muzzle_mask(pm, head_m, torso_m)
                pm = pm & inst_mask
            part_polys = _mask_to_polygons(pm, min_area=6.0)
            if part_polys:
                parts[pname] = part_polys
        return parts

    if level in {"semantic_parts", "hierarchical_parts"}:
        # Canonical 5-part pose-oriented layout: head, snout, ear (L+R), torso, tail.
        head_union = inst_mask & (
            (fine_map == 1) | (fine_map == 2) | (fine_map == 3) | (fine_map == 4)
        )
        head_polys = _mask_to_polygons(head_union, min_area=12.0, max_polygons=1)
        if head_polys:
            parts["head"] = head_polys

        torso_m = inst_mask & (fine_map >= 5) & (fine_map <= 10)
        snout_m = expand_snout_muzzle_mask(
            inst_mask & (fine_map == 2), inst_mask & (fine_map == 1), torso_m
        )
        snout_polys = _mask_to_polygons(
            snout_m & inst_mask, min_area=6.0, max_polygons=1
        )
        if snout_polys:
            parts["snout"] = snout_polys

        ear_polys: list[list[list[float]]] = []
        for ear_fid in (3, 4):
            ear_polys.extend(
                _mask_to_polygons(
                    inst_mask & (fine_map == ear_fid), min_area=5.0, max_polygons=1
                )
            )
        if ear_polys:
            parts["ear"] = ear_polys

        torso_polys = _mask_to_polygons(torso_m, min_area=14.0, max_polygons=1)
        if torso_polys:
            parts["torso"] = torso_polys

        tail_polys = _mask_to_polygons(
            inst_mask & (fine_map == 11), min_area=6.0, max_polygons=2
        )
        if tail_polys:
            parts["tail"] = tail_polys
        return parts

    # Default coarse 4 parts: head, torso, limbs, tail (backward compatible)
    for cid, pname in MOUSE_COARSE_ID_TO_NAME.items():
        pm = inst_mask & (coarse_map == cid)
        part_polys = _mask_to_polygons(pm, min_area=8.0)
        if part_polys:
            parts[pname] = part_polys
    return parts


def _select_mouse_keypoints_from_payload(
    ann: Mapping[str, Any],
    payload_kp_names: Sequence[str],
    *,
    pose_schema: str,
) -> list[dict[str, Any]]:
    """Extract ordered keypoints for `mouse13`, `calms7`, or `topdown6` from Three.js payload."""
    spec = get_mouse_pose_schema_spec(pose_schema)
    schema_name = str(spec["name"])
    target_names = tuple(spec["keypoints"])

    if schema_name == "calms7":
        calms_raw = ann.get("calms_keypoints") or []
        if len(calms_raw) >= len(MOUSE_CALMS7_KEYPOINT_NAMES) * 3:
            return [
                {
                    "name": str(k_name),
                    "x": round(float(calms_raw[k_idx * 3]), 2),
                    "y": round(float(calms_raw[k_idx * 3 + 1]), 2),
                    "v": int(calms_raw[k_idx * 3 + 2]),
                }
                for k_idx, k_name in enumerate(MOUSE_CALMS7_KEYPOINT_NAMES)
            ]

    raw_kps = ann.get("keypoints") or []
    by_name: dict[str, dict[str, Any]] = {}
    for k_idx, k_name in enumerate(payload_kp_names):
        base = k_idx * 3
        if base + 2 < len(raw_kps):
            by_name[str(k_name)] = {
                "name": str(k_name),
                "x": round(float(raw_kps[base]), 2),
                "y": round(float(raw_kps[base + 1]), 2),
                "v": int(raw_kps[base + 2]),
            }

    out: list[dict[str, Any]] = []
    for k_name in target_names:
        kp = by_name.get(str(k_name))
        if kp is not None:
            out.append(kp)
        else:
            out.append({"name": str(k_name), "x": 0.0, "y": 0.0, "v": 0})
    return out


def _decode_segmentation_rle(
    seg_payload: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode Three.js WebGL 3D ID-pass 4-tuple RLE ([count, track, fine, coarse]) maps."""
    width = int(seg_payload["width"])
    height = int(seg_payload["height"])
    raw_rle = seg_payload.get("rle") or []
    if not raw_rle:
        empty = np.zeros((height, width), dtype=np.uint8)
        return empty, empty.copy(), empty.copy()

    rle = np.asarray(raw_rle, dtype=np.int64).reshape(-1, 4)
    counts = rle[:, 0]
    expected_pixels = int(width) * int(height)
    if (
        expected_pixels <= 0
        or np.any(counts < 0)
        or int(np.sum(counts)) != expected_pixels
    ):
        raise ValueError(
            f"Invalid Three.js RLE pixel counts: sum={int(np.sum(counts)) if counts.size else 0}, "
            f"expected={expected_pixels}"
        )
    colors = rle[:, 1:4].astype(np.uint8)
    flat_rgb = np.repeat(colors, counts, axis=0)
    id_img = flat_rgb.reshape(height, width, 3)
    track_map = id_img[:, :, 0].copy()
    fine_map = id_img[:, :, 1].copy()
    coarse_map = id_img[:, :, 2].copy()

    # Seal 1-2px guard-hair micro-gaps inside each mouse silhouette without merging neighbors.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed_track = track_map.copy()
    for tid in [int(t) for t in np.unique(track_map) if int(t) > 0]:
        raw_m = track_map == tid
        other_m = (track_map > 0) & (track_map != tid)
        closed_m = (
            cv2.morphologyEx(
                raw_m.astype(np.uint8),
                cv2.MORPH_CLOSE,
                kernel,
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            > 0
        ) & (~other_m)
        added = closed_m & (~raw_m) & (closed_track == 0)
        if np.any(added) and np.any(raw_m):
            inv = (~raw_m).astype(np.uint8)
            _dist, nearest_idx = cv2.distanceTransformWithLabels(
                inv, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
            )
            src_ys, src_xs = np.nonzero(inv == 0)
            lbl_vals = np.clip(nearest_idx[added] - 1, 0, max(0, src_ys.size - 1))
            closed_track[added] = tid
            fine_map[added] = fine_map[src_ys[lbl_vals], src_xs[lbl_vals]]
            coarse_map[added] = coarse_map[src_ys[lbl_vals], src_xs[lbl_vals]]

    return closed_track, fine_map, coarse_map


def _render_procedural_mouse_frames(
    config: SimDatasetConfig,
    output_dir: Path,
    profile: Optional[VideoEnvironmentProfile],
    log_callback: LogCallback,
) -> list[dict[str, Any]]:
    """Explicit opt-in fallback mouse renderer when Playwright Chromium is unavailable."""
    _emit(
        log_callback,
        "[WARN] Using explicit procedural_mouse_fallback renderer (Playwright disabled/unavailable).",
    )
    img_dir = output_dir / "labelme"
    img_dir.mkdir(parents=True, exist_ok=True)
    sem_raw_dir = output_dir / "_semantic_masks_raw"
    save_sem = str(config.export_level or "").strip().lower() in {
        "parts",
        "fine_parts",
        "semantic_parts",
        "hierarchical_parts",
    }
    if save_sem:
        sem_raw_dir.mkdir(parents=True, exist_ok=True)

    w, h = int(config.width), int(config.height)
    rng = np.random.default_rng(int(config.seed))
    records: list[dict[str, Any]] = []

    n_subjects = _resolve_mouse_subject_count(config, profile)
    body_scale = float(np.clip(float(config.mouse_body_scale or 1.0), 0.75, 1.35))
    pose_spec = get_mouse_pose_schema_spec(config.pose_schema)
    target_kp_names = tuple(pose_spec["keypoints"])
    coat_colors = {
        "c57_pair": [(35, 35, 38), (44, 42, 46)],
        "balbc_pair": [(225, 222, 220), (212, 208, 206)],
        "cba_pair": [(70, 95, 130), (62, 86, 118)],
        "agouti_pair": [(78, 102, 128), (72, 96, 120)],
        "nude_pair": [(165, 175, 215), (155, 166, 208)],
    }.get(config.coat_pair, [(36, 36, 40), (222, 220, 218)])

    global_frame_idx = 0
    for s_idx, scenario in enumerate(config.scenarios):
        for f_idx in range(int(config.frames_per_scenario)):
            frame_profile, frame_bg = select_video_photometry_profile(
                profile, global_frame_idx
            )
            global_frame_idx += 1
            t = float(f_idx) / float(max(1, config.frames_per_scenario))
            bg_val = 48 if config.lighting == "ir_night" else 175
            canvas = np.full((h, w, 3), bg_val, dtype=np.uint8)
            if config.arena == "circular_open_field":
                cv2.circle(
                    canvas,
                    (w // 2, h // 2),
                    int(min(w, h) * 0.44),
                    (bg_val - 28, bg_val - 28, bg_val - 28),
                    4,
                )
            else:
                cv2.rectangle(
                    canvas,
                    (int(w * 0.07), int(h * 0.07)),
                    (int(w * 0.93), int(h * 0.93)),
                    (bg_val - 28, bg_val - 28, bg_val - 28),
                    3,
                )

            track_map = np.zeros((h, w), dtype=np.uint8)
            fine_map = np.zeros((h, w), dtype=np.uint8)
            coarse_map = np.zeros((h, w), dtype=np.uint8)
            kps_by_tid: dict[int, list[dict[str, Any]]] = {}

            for m_idx in range(n_subjects):
                tid = m_idx + 1
                phase = t * 2.0 * math.pi + m_idx * 2.2 + s_idx * 0.8
                if n_subjects == 1:
                    cx = w * (0.50 + 0.16 * math.sin(phase))
                    cy = h * (0.50 + 0.14 * math.cos(phase * 0.8))
                elif scenario == "social_huddle":
                    cx = w * (
                        0.48
                        + 0.07
                        * ((m_idx % 2) * 2 - 1)
                        * math.cos(phase * 0.4 + m_idx * 0.5)
                    )
                    cy = h * (0.50 + 0.06 * math.sin(phase * 0.5 + m_idx))
                else:
                    ring_r = 0.18 + 0.04 * (m_idx % 2)
                    ang_pos = phase * 0.5 + m_idx * (2.0 * math.pi / max(2, n_subjects))
                    cx = w * (0.50 + ring_r * math.cos(ang_pos))
                    cy = h * (0.50 + ring_r * math.sin(ang_pos))
                angle = float(phase + rng.uniform(-0.25, 0.25))
                body_len = min(w, h) * 0.11 * body_scale
                body_rad = body_len * 0.42
                ca, sa = math.cos(angle), math.sin(angle)

                color = coat_colors[m_idx % len(coat_colors)]
                tail_color = (165, 145, 175)

                # Helper to stamp pixels into track, fine, coarse maps simultaneously
                def _paint_ellipse(
                    center: tuple[int, int],
                    axes: tuple[int, int],
                    ang_deg: float,
                    bgr_col: tuple[int, int, int],
                    fine_id: int,
                    coarse_id: int,
                    *,
                    _canvas=canvas,
                    _track_map=track_map,
                    _fine_map=fine_map,
                    _coarse_map=coarse_map,
                    _tid=tid,
                ) -> None:
                    ax0 = max(2, int(axes[0]))
                    ax1 = max(2, int(axes[1]))
                    cv2.ellipse(
                        _canvas,
                        center,
                        (ax0, ax1),
                        ang_deg,
                        0,
                        360,
                        bgr_col,
                        -1,
                        cv2.LINE_AA,
                    )
                    tmp = np.zeros((h, w), dtype=np.uint8)
                    cv2.ellipse(tmp, center, (ax0, ax1), ang_deg, 0, 360, 255, -1)
                    m = tmp > 0
                    _track_map[m] = _tid
                    _fine_map[m] = fine_id
                    _coarse_map[m] = coarse_id

                # Tail curve (fine=11, coarse=4)
                tb_x = cx - ca * body_len * 0.75
                tb_y = cy - sa * body_len * 0.75
                tm_x = (
                    tb_x - ca * body_len * 0.65 - sa * body_len * 0.18 * math.sin(phase)
                )
                tm_y = (
                    tb_y - sa * body_len * 0.65 + ca * body_len * 0.18 * math.sin(phase)
                )
                tt_x = tm_x - ca * body_len * 0.65
                tt_y = tm_y - sa * body_len * 0.65
                tail_pts = np.asarray(
                    [[tb_x, tb_y], [tm_x, tm_y], [tt_x, tt_y]], dtype=np.int32
                )
                cv2.polylines(canvas, [tail_pts], False, tail_color, 4, cv2.LINE_AA)
                tmp_tail = np.zeros((h, w), dtype=np.uint8)
                cv2.polylines(tmp_tail, [tail_pts], False, 255, 5)
                mt = tmp_tail > 0
                track_map[mt] = tid
                fine_map[mt] = 11
                coarse_map[mt] = 4

                # Limbs (fine=7,8,9,10, coarse=3)
                paw_coords: dict[str, tuple[float, float]] = {}
                for limb_name, along, side, fid in (
                    ("left_forepaw", 0.35, -1.0, 7),
                    ("right_forepaw", 0.35, 1.0, 8),
                    ("left_hindpaw", -0.35, -1.0, 9),
                    ("right_hindpaw", -0.35, 1.0, 10),
                ):
                    lx = cx + ca * body_len * along - sa * body_rad * 1.05 * side
                    ly = cy + sa * body_len * along + ca * body_rad * 1.05 * side
                    paw_coords[limb_name] = (lx, ly)
                    rad_p = max(3, int(body_rad * 0.32))
                    cv2.circle(
                        canvas,
                        (int(round(lx)), int(round(ly))),
                        rad_p,
                        tail_color,
                        -1,
                        cv2.LINE_AA,
                    )
                    tmp_l = np.zeros((h, w), dtype=np.uint8)
                    cv2.circle(tmp_l, (int(round(lx)), int(round(ly))), rad_p, 255, -1)
                    ml = tmp_l > 0
                    track_map[ml] = tid
                    fine_map[ml] = fid
                    coarse_map[ml] = 3

                # Torso (fine=6, coarse=2)
                torso_c = (int(round(cx)), int(round(cy)))
                _paint_ellipse(
                    torso_c,
                    (int(body_len * 0.75), int(body_rad)),
                    math.degrees(angle),
                    color,
                    6,
                    2,
                )

                # Neck (fine=5, coarse=2)
                neck_x = cx + ca * body_len * 0.56
                neck_y = cy + sa * body_len * 0.56
                _paint_ellipse(
                    (int(round(neck_x)), int(round(neck_y))),
                    (int(body_len * 0.22), int(body_rad * 0.65)),
                    math.degrees(angle),
                    color,
                    5,
                    2,
                )

                # Head (fine=1, coarse=1)
                head_x = cx + ca * body_len * 0.85
                head_y = cy + sa * body_len * 0.85
                _paint_ellipse(
                    (int(round(head_x)), int(round(head_y))),
                    (int(body_len * 0.38), int(body_rad * 0.75)),
                    math.degrees(angle),
                    color,
                    1,
                    1,
                )

                # Snout tip (fine=2, coarse=1)
                nose_x = head_x + ca * body_len * 0.36
                nose_y = head_y + sa * body_len * 0.36
                _paint_ellipse(
                    (int(round(nose_x)), int(round(nose_y))),
                    (max(3, int(body_len * 0.14)), max(3, int(body_rad * 0.30))),
                    math.degrees(angle),
                    tail_color,
                    2,
                    1,
                )

                # Ears (fine=3 left_ear, 4 right_ear, coarse=1)
                # Image coords have +Y down, so animal's left (side=-1) is (+sa, -ca),
                # matching left_forepaw/left_hindpaw above.
                lear_x = head_x - ca * body_len * 0.12 + sa * body_rad * 0.62
                lear_y = head_y - sa * body_len * 0.12 - ca * body_rad * 0.62
                rear_x = head_x - ca * body_len * 0.12 - sa * body_rad * 0.62
                rear_y = head_y - sa * body_len * 0.12 + ca * body_rad * 0.62
                ear_r = max(3, int(body_rad * 0.34))
                for ex, ey, fid in ((lear_x, lear_y, 3), (rear_x, rear_y, 4)):
                    _paint_ellipse(
                        (int(round(ex)), int(round(ey))),
                        (ear_r, max(2, int(ear_r * 0.8))),
                        math.degrees(angle),
                        tail_color,
                        fid,
                        1,
                    )

                spine1_x = cx + ca * body_len * 0.22
                spine1_y = cy + sa * body_len * 0.22
                spine2_x = cx - ca * body_len * 0.28
                spine2_y = cy - sa * body_len * 0.28
                lhip_x = cx - ca * body_len * 0.35 + sa * body_rad * 0.70
                lhip_y = cy - sa * body_len * 0.35 - ca * body_rad * 0.70
                rhip_x = cx - ca * body_len * 0.35 - sa * body_rad * 0.70
                rhip_y = cy - sa * body_len * 0.35 + ca * body_rad * 0.70

                all_kps = {
                    "nose": (nose_x, nose_y),
                    "left_ear": (lear_x, lear_y),
                    "right_ear": (rear_x, rear_y),
                    "neck": (neck_x, neck_y),
                    "spine_1": (spine1_x, spine1_y),
                    "spine_2": (spine2_x, spine2_y),
                    "tail_base": (tb_x, tb_y),
                    "left_forepaw": paw_coords["left_forepaw"],
                    "right_forepaw": paw_coords["right_forepaw"],
                    "left_hindpaw": paw_coords["left_hindpaw"],
                    "right_hindpaw": paw_coords["right_hindpaw"],
                    "tail_mid": (tm_x, tm_y),
                    "tail_tip": (tt_x, tt_y),
                    "left_hip": (lhip_x, lhip_y),
                    "right_hip": (rhip_x, rhip_y),
                }
                kps_by_tid[tid] = [
                    {
                        "name": k_name,
                        "x": round(float(np.clip(all_kps[k_name][0], 1.0, w - 2.0)), 2),
                        "y": round(float(np.clip(all_kps[k_name][1], 1.0, h - 2.0)), 2),
                        "v": 2,
                    }
                    for k_name in target_kp_names
                    if k_name in all_kps
                ]

            codec_prob = _resolve_codec_artifact_prob(config)
            if frame_bg is not None and config.composite_on_real_background:
                canvas = match_foreground_and_composite(
                    canvas,
                    track_map > 0,
                    frame_bg,
                    frame_profile,
                    match_photometry=bool(config.match_example_photometry),
                    strength=config.photometry_strength,
                    domain_randomization=config.domain_randomization,
                    codec_artifact_prob=codec_prob,
                    rng=rng,
                )
            elif frame_profile is not None and config.match_example_photometry:
                canvas = apply_environment_photometry(
                    canvas,
                    frame_profile,
                    strength=config.photometry_strength,
                    domain_randomization=config.domain_randomization,
                    codec_artifact_prob=codec_prob,
                    rng=rng,
                )
            elif codec_prob > 0.0 and float(rng.random()) < codec_prob:
                canvas = apply_video_codec_artifacts(canvas, rng=rng)

            instances: list[dict[str, Any]] = []
            for tid in sorted(int(x) for x in np.unique(track_map) if int(x) > 0):
                inst_mask = track_map == tid
                polys = _mask_to_polygons(inst_mask)
                if not polys:
                    continue
                parts = _extract_mouse_parts_from_maps(
                    inst_mask,
                    fine_map,
                    coarse_map,
                    export_level=config.export_level,
                )
                instances.append(
                    {
                        "group_id": tid,
                        "label": f"mouse_{tid}",
                        "class_name": "mouse",
                        "polygons": polys,
                        "parts": parts,
                        "keypoints": kps_by_tid.get(tid, []),
                    }
                )

            safe_scenario = _sanitize_stem_token(scenario, f"scenario_{s_idx}")
            stem = f"mouse_{safe_scenario}_f{f_idx:04d}"
            img_path = img_dir / f"{stem}.jpg"
            cv2.imwrite(str(img_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            sem_mask_path = ""
            if save_sem:
                sem_u8 = fine_id_map_to_semantic_parts(track_map, fine_map)
                sem_file = sem_raw_dir / f"{stem}.png"
                cv2.imwrite(str(sem_file), sem_u8)
                sem_mask_path = str(sem_file)
            lm = _build_labelme_json(
                image_filename=img_path.name,
                width=w,
                height=h,
                instances=instances,
            )
            (img_dir / f"{stem}.json").write_text(
                json.dumps(lm, indent=2) + "\n", encoding="utf-8"
            )
            records.append(
                {
                    "stem": stem,
                    "scenario": scenario,
                    "image_path": str(img_path),
                    "semantic_mask_path": sem_mask_path,
                    "width": w,
                    "height": h,
                    "instances": instances,
                }
            )
    return records


def generate_mouse_3d_dataset(
    config: SimDatasetConfig,
    output_dir: str | Path,
    *,
    profile: Optional[VideoEnvironmentProfile] = None,
    log_callback: LogCallback = None,
) -> SimDatasetArtifact:
    """Generate environment-matched Mouse 3D synthetic dataset via bundled Three.js scene."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    labelme_dir = out_dir / "labelme"
    labelme_dir.mkdir(parents=True, exist_ok=True)

    w, h = int(config.width), int(config.height)
    scenarios = list(config.scenarios or ["arena_explore", "social_huddle"])
    notes: list[str] = []
    renderer = "threejs_two_mice_3d"
    records: list[dict[str, Any]] = []

    playwright_ok = importlib.util.find_spec("playwright") is not None
    scene_file = THREEJS_ROOT / TWO_MICE_SCENE_NAME
    pose_spec = get_mouse_pose_schema_spec(config.pose_schema)
    schema_name = str(pose_spec["name"])
    save_sem = str(config.export_level or "").strip().lower() in {
        "parts",
        "fine_parts",
        "semantic_parts",
        "hierarchical_parts",
    }
    sem_raw_dir = out_dir / "_semantic_masks_raw"

    if not playwright_ok or not scene_file.is_file():
        if not config.allow_fallback:
            raise RuntimeError(
                "Playwright or bundled Two-Mice 3D scene (`annolid/gui/assets/threejs/two_mice.html`) "
                "is unavailable. Install Playwright Chromium (`playwright install chromium`) or pass "
                "`allow_fallback=True` to opt into the procedural fallback renderer."
            )
        renderer = "procedural_mouse_fallback"
        notes.append(
            "Fallback renderer used because Playwright Chromium was unavailable (`allow_fallback=True`)."
        )
        records = _render_procedural_mouse_frames(
            config, out_dir, profile, log_callback
        )
    else:
        try:
            rng = np.random.default_rng(int(config.seed))
            n_subjects = _resolve_mouse_subject_count(config, profile)
            body_scale = round(
                float(np.clip(float(config.mouse_body_scale or 1.0), 0.75, 1.35)), 3
            )
            if save_sem:
                sem_raw_dir.mkdir(parents=True, exist_ok=True)
            _emit(
                log_callback,
                f"Launching Mouse 3D Three.js renderer ({len(scenarios)} scenario(s), "
                f"{config.frames_per_scenario} frames each, subjects={n_subjects}, "
                f"body_scale={body_scale}, arena={config.arena}, camera={config.camera_view}, "
                f"lighting={config.lighting}, coat={config.coat_pair}, pose_schema={schema_name})...",
            )

            def _build_mouse_query(s_idx: int, scenario: str) -> dict[str, Any]:
                query_dict: dict[str, Any] = {
                    "dataset": 1,
                    "frame": 0,
                    "fps": int(config.fps),
                    "seed": int(config.seed) + s_idx * 97,
                    "camera_view": config.camera_view,
                    "scenario": scenario,
                    "arena": config.arena,
                    "subjects": n_subjects,
                }
                if abs(body_scale - 1.0) >= 0.01:
                    query_dict["body_scale"] = body_scale
                if schema_name == "calms7":
                    query_dict["pose_schema"] = "calms7"
                if config.lighting and config.lighting != "default":
                    query_dict["lighting"] = config.lighting
                if config.coat_pair and config.coat_pair != "default":
                    query_dict["coat_pair"] = config.coat_pair
                coat_mode = (
                    str(getattr(config, "coat_mode", "gaussian") or "gaussian")
                    .strip()
                    .lower()
                )
                if coat_mode in {"cones", "hybrid"}:
                    query_dict["coat_mode"] = coat_mode
                if config.occluder and config.occluder != "none":
                    query_dict["occluder"] = config.occluder
                if config.headstage and config.headstage != "none":
                    query_dict["headstage"] = config.headstage
                    query_dict["headstage_style"] = config.headstage_style
                return query_dict

            def _on_mouse_frame(captured: CapturedThreeJSFrame) -> None:
                frame_profile, frame_bg = select_video_photometry_profile(
                    profile, captured.global_frame_index
                )
                bgr = captured.bgr
                track_map, fine_map, coarse_map = _decode_segmentation_rle(
                    captured.seg_payload
                )
                codec_prob = _resolve_codec_artifact_prob(config)
                if frame_bg is not None and config.composite_on_real_background:
                    bgr = match_foreground_and_composite(
                        bgr,
                        track_map > 0,
                        frame_bg,
                        frame_profile,
                        match_photometry=bool(config.match_example_photometry),
                        strength=config.photometry_strength,
                        domain_randomization=config.domain_randomization,
                        codec_artifact_prob=codec_prob,
                        rng=rng,
                    )
                elif frame_profile is not None and config.match_example_photometry:
                    bgr = apply_environment_photometry(
                        bgr,
                        frame_profile,
                        strength=config.photometry_strength,
                        domain_randomization=config.domain_randomization,
                        codec_artifact_prob=codec_prob,
                        rng=rng,
                    )
                elif codec_prob > 0.0 and float(rng.random()) < codec_prob:
                    bgr = apply_video_codec_artifacts(bgr, rng=rng)

                payload = captured.payload
                payload_kp_names = list(
                    (payload.get("category") or {}).get("keypoints")
                    or MOUSE_KEYPOINT_NAMES
                )
                ann_by_track: dict[int, dict[str, Any]] = {}
                for ann in payload.get("annotations") or []:
                    tid = int(ann.get("track_id") or ann.get("id") or 1)
                    ann_by_track[tid] = ann

                instances: list[dict[str, Any]] = []
                for tid in sorted(int(x) for x in np.unique(track_map) if int(x) > 0):
                    inst_mask = track_map == tid
                    polys = _mask_to_polygons(inst_mask)
                    if not polys:
                        continue
                    parts = _extract_mouse_parts_from_maps(
                        inst_mask,
                        fine_map,
                        coarse_map,
                        export_level=config.export_level,
                    )
                    ann = ann_by_track.get(tid) or {}
                    kps_list = _select_mouse_keypoints_from_payload(
                        ann,
                        payload_kp_names,
                        pose_schema=schema_name,
                    )
                    instances.append(
                        {
                            "group_id": tid,
                            "label": f"mouse_{tid}",
                            "class_name": "mouse",
                            "polygons": polys,
                            "parts": parts,
                            "keypoints": kps_list,
                        }
                    )

                safe_scenario = _sanitize_stem_token(
                    captured.scenario, f"scenario_{captured.scenario_index}"
                )
                stem = f"mouse_{safe_scenario}_f{captured.frame_index:04d}"
                img_path = labelme_dir / f"{stem}.jpg"
                cv2.imwrite(
                    str(img_path),
                    bgr,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 92],
                )
                sem_mask_path = ""
                if save_sem:
                    sem_u8 = fine_id_map_to_semantic_parts(track_map, fine_map)
                    sem_file = sem_raw_dir / f"{stem}.png"
                    cv2.imwrite(str(sem_file), sem_u8)
                    sem_mask_path = str(sem_file)
                lm = _build_labelme_json(
                    image_filename=img_path.name,
                    width=bgr.shape[1],
                    height=bgr.shape[0],
                    instances=instances,
                )
                (labelme_dir / f"{stem}.json").write_text(
                    json.dumps(lm, indent=2) + "\n",
                    encoding="utf-8",
                )
                records.append(
                    {
                        "stem": stem,
                        "scenario": captured.scenario,
                        "image_path": str(img_path),
                        "semantic_mask_path": sem_mask_path,
                        "width": int(bgr.shape[1]),
                        "height": int(bgr.shape[0]),
                        "instances": instances,
                    }
                )

            capture_threejs_scenarios(
                root_dir=THREEJS_ROOT,
                scene_name=TWO_MICE_SCENE_NAME,
                scenarios=scenarios,
                frames_per_scenario=int(config.frames_per_scenario),
                width=w,
                height=h,
                build_query=_build_mouse_query,
                on_frame=_on_mouse_frame,
                on_scenario_start=lambda _idx, sc: _emit(
                    log_callback, f"Rendering scenario '{sc}'..."
                ),
                server_factory=lambda: _start_static_server(THREEJS_ROOT),
            )
        except Exception as exc:
            if not config.allow_fallback:
                raise RuntimeError(
                    f"Mouse 3D Three.js Playwright capture failed: {exc}. "
                    "Ensure Chromium is installed (`playwright install chromium`) or pass "
                    "`allow_fallback=True` for procedural fallback."
                ) from exc
            renderer = "procedural_mouse_fallback"
            notes.append(
                f"Playwright failed ({exc}); fell back to procedural renderer."
            )
            records = _render_procedural_mouse_frames(
                config, out_dir, profile, log_callback
            )

    return _finalize_generated_dataset(
        records=records,
        config=config,
        out_dir=out_dir,
        labelme_dir=labelme_dir,
        renderer=renderer,
        notes=notes,
        log_callback=log_callback,
    )


def _find_flybody_python() -> Optional[str]:
    """Return a Python executable capable of actually instantiating FlyBody/MuJoCo envs."""
    try:
        import flybody.fly_envs  # noqa: F401
        import dm_control  # noqa: F401
        import mujoco  # noqa: F401

        return sys.executable
    except (ImportError, OSError, RuntimeError):
        logger.debug(
            "Current Python %s cannot import FlyBody/MuJoCo directly",
            sys.executable,
            exc_info=True,
        )
    try:
        from annolid.gui.flybody_support import flybody_runtime_python_candidates

        candidates = list(flybody_runtime_python_candidates())
    except Exception:
        candidates = []
    for extra in (
        REPO_ROOT / ".venv311" / "bin" / "python",
        REPO_ROOT / ".venv311" / "Scripts" / "python.exe",
    ):
        if extra not in candidates:
            candidates.append(extra)

    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            probe = subprocess.run(
                [
                    str(candidate),
                    "-c",
                    "import flybody.fly_envs, dm_control, mujoco; print('ok')",
                ],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if probe.returncode == 0 and "ok" in (probe.stdout or ""):
                return str(candidate)
        except Exception:
            continue
    return None


def _place_transformed_fly_on_canvas(
    canvas: np.ndarray,
    fly_bgr: np.ndarray,
    fly_coarse: np.ndarray,
    keypoints: Sequence[dict[str, Any]],
    *,
    scale: float,
    angle_deg: float,
    dx: float,
    dy: float,
    occupied_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Affine-transform a single rendered fly crop onto a multi-fly arena canvas."""
    h, w = canvas.shape[:2]
    fg = fly_coarse > 0
    if not np.any(fg):
        return canvas, None
    ys, xs = np.nonzero(fg)
    cx = float(xs.mean())
    cy = float(ys.mean())

    mat = cv2.getRotationMatrix2D((cx, cy), float(angle_deg), float(scale))
    mat[0, 2] += float(dx)
    mat[1, 2] += float(dy)

    warped_bgr = cv2.warpAffine(
        fly_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    warped_coarse = cv2.warpAffine(
        fly_coarse, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT
    )
    warped_fg = warped_coarse > 0
    if int(np.count_nonzero(warped_fg)) < 16:
        return canvas, None
    if int(np.count_nonzero(warped_fg & occupied_mask)) > int(
        0.35 * np.count_nonzero(warped_fg)
    ):
        return canvas, None

    out = composite_foreground_onto_background(
        warped_bgr, warped_fg, canvas, feather_radius=3, match_fg_lighting=False
    )
    occupied_mask |= warped_fg

    polys = _mask_to_polygons(warped_fg, min_area=10.0)
    parts: dict[str, list[list[list[float]]]] = {}
    for pid, pname in FLY_PART_ID_TO_NAME.items():
        pm = warped_coarse == pid
        pp = _mask_to_polygons(pm, min_area=4.0)
        if pp:
            parts[pname] = pp

    xformed_kps: list[dict[str, Any]] = []
    for kp in keypoints:
        v = int(kp.get("v", 0))
        if v <= 0:
            xformed_kps.append({"name": kp["name"], "x": 0.0, "y": 0.0, "v": 0})
            continue
        nx = mat[0, 0] * float(kp["x"]) + mat[0, 1] * float(kp["y"]) + mat[0, 2]
        ny = mat[1, 0] * float(kp["x"]) + mat[1, 1] * float(kp["y"]) + mat[1, 2]
        in_b = 0.0 <= nx < float(w) and 0.0 <= ny < float(h)
        xformed_kps.append(
            {
                "name": str(kp["name"]),
                "x": round(float(nx), 2),
                "y": round(float(ny), 2),
                "v": v if in_b else 0,
            }
        )

    return out, {
        "polygons": polys,
        "parts": parts,
        "keypoints": xformed_kps,
    }


def _render_procedural_fly_frames(
    config: SimDatasetConfig,
    output_dir: Path,
    profile: Optional[VideoEnvironmentProfile],
    log_callback: LogCallback,
) -> list[dict[str, Any]]:
    """Explicit opt-in fallback fly renderer when FlyBody/MuJoCo is unavailable."""
    _emit(
        log_callback,
        "[WARN] Using explicit procedural_fly_fallback renderer (FlyBody/MuJoCo unavailable).",
    )
    labelme_dir = output_dir / "labelme"
    labelme_dir.mkdir(parents=True, exist_ok=True)
    w, h = int(config.width), int(config.height)
    rng = np.random.default_rng(int(config.seed))
    ref_bg = load_reference_background(profile)
    n_flies = max(1, min(6, int(config.fly_subject_count)))
    records: list[dict[str, Any]] = []

    for b_idx, behavior in enumerate(config.scenarios):
        for f_idx in range(int(config.frames_per_scenario)):
            t = float(f_idx) / float(max(1, config.frames_per_scenario))
            if ref_bg is not None and config.composite_on_real_background:
                canvas = cv2.resize(ref_bg, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                bg_val = 215 if config.lighting != "ir_night" else 52
                canvas = np.full((h, w, 3), bg_val, dtype=np.uint8)
                if config.arena == "circular_open_field":
                    cv2.circle(
                        canvas,
                        (w // 2, h // 2),
                        int(min(w, h) * 0.44),
                        (bg_val - 35, bg_val - 35, bg_val - 35),
                        3,
                    )

            instances: list[dict[str, Any]] = []
            for fly_i in range(n_flies):
                angle = (t * 2.0 * math.pi + fly_i * 1.7 + b_idx * 0.9) % (
                    2.0 * math.pi
                )
                orbit_r = min(w, h) * (0.12 + 0.08 * (fly_i % 3))
                cx = w * 0.5 + orbit_r * math.cos(angle + fly_i)
                cy = h * 0.5 + orbit_r * math.sin(angle * 0.8 + fly_i)
                body_len = max(14.0, min(w, h) * 0.045)
                ca, sa = math.cos(angle), math.sin(angle)

                part_masks = {
                    name: np.zeros((h, w), dtype=np.uint8)
                    for name in FLY_PART_ID_TO_NAME.values()
                }

                # Thorax
                tc = (int(round(cx)), int(round(cy)))
                cv2.ellipse(
                    canvas,
                    tc,
                    (int(body_len * 0.42), int(body_len * 0.28)),
                    math.degrees(angle),
                    0,
                    360,
                    (40, 52, 72),
                    -1,
                    cv2.LINE_AA,
                )
                cv2.ellipse(
                    part_masks["thorax"],
                    tc,
                    (int(body_len * 0.42), int(body_len * 0.28)),
                    math.degrees(angle),
                    0,
                    360,
                    255,
                    -1,
                )

                # Head
                hx, hy = cx + ca * body_len * 0.55, cy + sa * body_len * 0.55
                hc = (int(round(hx)), int(round(hy)))
                cv2.circle(
                    canvas,
                    hc,
                    max(3, int(body_len * 0.24)),
                    (32, 34, 96),
                    -1,
                    cv2.LINE_AA,
                )
                cv2.circle(
                    part_masks["head"], hc, max(3, int(body_len * 0.24)), 255, -1
                )

                # Abdomen
                ax, ay = cx - ca * body_len * 0.65, cy - sa * body_len * 0.65
                ac = (int(round(ax)), int(round(ay)))
                cv2.ellipse(
                    canvas,
                    ac,
                    (int(body_len * 0.52), int(body_len * 0.30)),
                    math.degrees(angle),
                    0,
                    360,
                    (46, 62, 84),
                    -1,
                    cv2.LINE_AA,
                )
                cv2.ellipse(
                    part_masks["abdomen"],
                    ac,
                    (int(body_len * 0.52), int(body_len * 0.30)),
                    math.degrees(angle),
                    0,
                    360,
                    255,
                    -1,
                )

                # Translucent wings
                wing_spread = (
                    0.65 if "flight" in behavior or "takeoff" in behavior else 0.28
                )
                wing_centers: list[tuple[float, float]] = []
                for side in (-1.0, 1.0):
                    # Subtract side * wing_spread from angle+pi so side=-1 (wing_left)
                    # lands on the same anatomical left side (+sa, -ca) as leg_*_left.
                    w_ang = angle + math.pi - side * wing_spread
                    wx = cx + math.cos(w_ang) * body_len * 0.55
                    wy = cy + math.sin(w_ang) * body_len * 0.55
                    wing_centers.append((wx, wy))
                    cv2.ellipse(
                        canvas,
                        (int(round(wx)), int(round(wy))),
                        (int(body_len * 0.55), int(body_len * 0.18)),
                        math.degrees(w_ang),
                        0,
                        360,
                        (160, 165, 172),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.ellipse(
                        part_masks["wings"],
                        (int(round(wx)), int(round(wy))),
                        (int(body_len * 0.55), int(body_len * 0.18)),
                        math.degrees(w_ang),
                        0,
                        360,
                        255,
                        -1,
                    )

                # Six legs
                leg_tips: list[tuple[float, float]] = []
                for along in (0.28, 0.0, -0.28):
                    for side in (-1.0, 1.0):
                        lx = cx + ca * body_len * along - sa * body_len * 0.58 * side
                        ly = cy + sa * body_len * along + ca * body_len * 0.58 * side
                        leg_tips.append((lx, ly))
                        cv2.line(
                            canvas,
                            tc,
                            (int(round(lx)), int(round(ly))),
                            (35, 38, 44),
                            1,
                            cv2.LINE_AA,
                        )
                        cv2.line(
                            part_masks["legs"],
                            tc,
                            (int(round(lx)), int(round(ly))),
                            255,
                            2,
                        )

                inst_mask = np.zeros((h, w), dtype=np.uint8)
                for pm in part_masks.values():
                    inst_mask |= pm

                kps = [
                    {"name": "head", "x": hx, "y": hy, "v": 2},
                    {"name": "thorax", "x": cx, "y": cy, "v": 2},
                    {"name": "abdomen", "x": ax, "y": ay, "v": 2},
                    {
                        "name": "wing_left",
                        "x": wing_centers[0][0],
                        "y": wing_centers[0][1],
                        "v": 2,
                    },
                    {
                        "name": "wing_right",
                        "x": wing_centers[1][0],
                        "y": wing_centers[1][1],
                        "v": 2,
                    },
                    {
                        "name": "leg_front_left",
                        "x": leg_tips[0][0],
                        "y": leg_tips[0][1],
                        "v": 2,
                    },
                    {
                        "name": "leg_front_right",
                        "x": leg_tips[1][0],
                        "y": leg_tips[1][1],
                        "v": 2,
                    },
                    {
                        "name": "leg_mid_left",
                        "x": leg_tips[2][0],
                        "y": leg_tips[2][1],
                        "v": 2,
                    },
                    {
                        "name": "leg_mid_right",
                        "x": leg_tips[3][0],
                        "y": leg_tips[3][1],
                        "v": 2,
                    },
                    {
                        "name": "leg_hind_left",
                        "x": leg_tips[4][0],
                        "y": leg_tips[4][1],
                        "v": 2,
                    },
                    {
                        "name": "leg_hind_right",
                        "x": leg_tips[5][0],
                        "y": leg_tips[5][1],
                        "v": 2,
                    },
                ]
                for kp in kps:
                    kp["x"] = round(float(np.clip(kp["x"], 1.0, w - 2.0)), 2)
                    kp["y"] = round(float(np.clip(kp["y"], 1.0, h - 2.0)), 2)

                instances.append(
                    {
                        "group_id": fly_i + 1,
                        "label": f"fly_{fly_i + 1}",
                        "class_name": "fly",
                        "polygons": _mask_to_polygons(inst_mask, min_area=10.0),
                        "parts": {
                            pname: _mask_to_polygons(pm, min_area=4.0)
                            for pname, pm in part_masks.items()
                            if np.any(pm)
                        },
                        "keypoints": kps,
                    }
                )

            codec_prob = _resolve_codec_artifact_prob(config)
            if profile is not None and config.match_example_photometry:
                canvas = apply_environment_photometry(
                    canvas,
                    profile,
                    strength=config.photometry_strength,
                    domain_randomization=config.domain_randomization,
                    codec_artifact_prob=codec_prob,
                    rng=rng,
                )
            elif codec_prob > 0.0 and float(rng.random()) < codec_prob:
                canvas = apply_video_codec_artifacts(canvas, rng=rng)

            safe_behavior = _sanitize_stem_token(behavior, f"behavior_{b_idx}")
            stem = f"fly_{safe_behavior}_f{f_idx:04d}"
            img_path = labelme_dir / f"{stem}.jpg"
            cv2.imwrite(str(img_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            lm = _build_labelme_json(
                image_filename=img_path.name,
                width=w,
                height=h,
                instances=instances,
            )
            (labelme_dir / f"{stem}.json").write_text(
                json.dumps(lm, indent=2) + "\n", encoding="utf-8"
            )
            records.append(
                {
                    "stem": stem,
                    "scenario": behavior,
                    "image_path": str(img_path),
                    "width": w,
                    "height": h,
                    "instances": instances,
                }
            )
    return records


def generate_fly_sim_dataset(
    config: SimDatasetConfig,
    output_dir: str | Path,
    *,
    profile: Optional[VideoEnvironmentProfile] = None,
    log_callback: LogCallback = None,
) -> SimDatasetArtifact:
    """Generate environment-matched FlyBody 3D MuJoCo synthetic dataset."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    labelme_dir = out_dir / "labelme"
    labelme_dir.mkdir(parents=True, exist_ok=True)

    behaviors = list(config.scenarios or ["walk_imitation", "forage_walk"])
    notes: list[str] = []
    renderer = "flybody_mujoco"
    records: list[dict[str, Any]] = []

    flybody_py = _find_flybody_python()
    if flybody_py is None:
        if not config.allow_fallback:
            raise RuntimeError(
                "FlyBody MuJoCo runtime (`flybody`, `dm_control`, `mujoco`) was not found in the "
                "active Python environment or `.venv311`. Install FlyBody via Annolid's "
                "`Install FlyBody...` menu / docs (`docs/simulation_flybody.md`), or pass "
                "`allow_fallback=True` to opt into the procedural fly fallback."
            )
        renderer = "procedural_fly_fallback"
        notes.append(
            "Fallback renderer used because FlyBody/MuJoCo runtime was unavailable (`allow_fallback=True`)."
        )
        records = _render_procedural_fly_frames(config, out_dir, profile, log_callback)
    else:
        raw_work_dir = out_dir / "_flybody_raw"
        _emit(
            log_callback,
            f"Running FlyBody MuJoCo renderer via {flybody_py} "
            f"({len(behaviors)} behavior(s), {config.frames_per_scenario} frames each, camera={config.camera_view})...",
        )
        try:
            if Path(flybody_py).resolve() == Path(sys.executable).resolve():
                raw_manifest = render_flybody_scenarios(
                    raw_work_dir,
                    behaviors=behaviors,
                    frames_per_behavior=int(config.frames_per_scenario),
                    width=int(config.width),
                    height=int(config.height),
                    camera_view=str(config.camera_view),
                    seed=int(config.seed),
                    brain_dynamics=str(config.fly_brain_dynamics or "spiking"),
                )
            else:
                import os

                worker_script = (
                    Path(__file__).resolve().with_name("flybody_render_worker.py")
                )
                safe_behaviors = [
                    str(b).strip()
                    for b in behaviors
                    if str(b).strip() and not str(b).strip().startswith("-")
                ]
                if not safe_behaviors:
                    raise ValueError(
                        f"No valid FlyBody behaviors provided: {behaviors!r}"
                    )
                cmd = [
                    flybody_py,
                    str(worker_script),
                    "--output",
                    str(raw_work_dir),
                    "--behaviors",
                    *safe_behaviors,
                    "--frames-per-behavior",
                    str(int(config.frames_per_scenario)),
                    "--width",
                    str(int(config.width)),
                    "--height",
                    str(int(config.height)),
                    "--camera",
                    str(config.camera_view),
                    "--seed",
                    str(int(config.seed)),
                    "--brain-dynamics",
                    str(config.fly_brain_dynamics or "spiking"),
                ]
                worker_env = dict(os.environ)
                existing_pp = worker_env.get("PYTHONPATH", "")
                worker_env["PYTHONPATH"] = (
                    f"{REPO_ROOT}{os.pathsep}{existing_pp}"
                    if existing_pp
                    else str(REPO_ROOT)
                )
                proc = subprocess.run(
                    cmd,
                    cwd=str(REPO_ROOT),
                    env=worker_env,
                    capture_output=True,
                    text=True,
                    timeout=900,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"FlyBody render worker exited with code {proc.returncode}: "
                        f"{(proc.stderr or proc.stdout or '').strip()[-600:]}"
                    )
                raw_manifest = json.loads(
                    (raw_work_dir / "flybody_raw_manifest.json").read_text(
                        encoding="utf-8"
                    )
                )

            ref_bg = load_reference_background(profile)
            rng = np.random.default_rng(int(config.seed))
            w, h = int(config.width), int(config.height)
            n_flies = max(1, min(6, int(config.fly_subject_count)))
            raw_frames = list(raw_manifest.get("frames") or [])
            raw_frame_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

            def _load_raw_pair(
                frame_idx: int,
            ) -> tuple[np.ndarray | None, np.ndarray | None]:
                cached_pair = raw_frame_cache.get(frame_idx)
                if cached_pair is not None:
                    return cached_pair
                rec = raw_frames[frame_idx]
                img_bgr = cv2.imread(str(rec["image_path"]), cv2.IMREAD_COLOR)
                pack = cv2.imread(str(rec["mask_path"]), cv2.IMREAD_UNCHANGED)
                if img_bgr is None or pack is None:
                    return None, None
                if len(raw_frame_cache) < 32:
                    raw_frame_cache[frame_idx] = (img_bgr, pack)
                return img_bgr, pack

            for idx, rframe in enumerate(raw_frames):
                raw_bgr, packed = _load_raw_pair(idx)
                if raw_bgr is None or packed is None:
                    continue
                coarse_map = packed[:, :, 0]
                fg_mask = packed[:, :, 1] > 0

                instances: list[dict[str, Any]] = []
                if n_flies > 1 or (
                    ref_bg is not None and config.composite_on_real_background
                ):
                    if ref_bg is not None and config.composite_on_real_background:
                        canvas = cv2.resize(
                            ref_bg, (w, h), interpolation=cv2.INTER_LINEAR
                        )
                    else:
                        # Clean arena backdrop from background pixels of the rendered frame.
                        bg_vals = raw_bgr[~fg_mask]
                        fill_bgr = (
                            np.median(bg_vals, axis=0).astype(np.uint8)
                            if bg_vals.size > 0
                            else np.array([210, 210, 210], dtype=np.uint8)
                        )
                        canvas = np.broadcast_to(fill_bgr, (h, w, 3)).copy()

                    occupied = np.zeros((h, w), dtype=bool)
                    for copy_idx in range(n_flies):
                        src_idx = (idx + copy_idx * 7) % len(raw_frames)
                        src_rec = raw_frames[src_idx]
                        s_bgr, s_pack = _load_raw_pair(src_idx)
                        if s_bgr is None or s_pack is None:
                            continue
                        s_coarse = s_pack[:, :, 0]
                        if (
                            copy_idx == 0
                            and n_flies == 1
                            and config.domain_randomization < 0.05
                        ):
                            scale, angle_deg, dx, dy = 1.0, 0.0, 0.0, 0.0
                        else:
                            scale = float(rng.uniform(0.85, 1.15))
                            angle_deg = float(rng.uniform(-180.0, 180.0))
                            dx = float(rng.uniform(-w * 0.28, w * 0.28))
                            dy = float(rng.uniform(-h * 0.28, h * 0.28))
                        canvas, inst_data = _place_transformed_fly_on_canvas(
                            canvas,
                            s_bgr,
                            s_coarse,
                            src_rec.get("keypoints") or [],
                            scale=scale,
                            angle_deg=angle_deg,
                            dx=dx,
                            dy=dy,
                            occupied_mask=occupied,
                        )
                        if inst_data is not None:
                            instances.append(
                                {
                                    "group_id": len(instances) + 1,
                                    "label": f"fly_{len(instances) + 1}",
                                    "class_name": "fly",
                                    **inst_data,
                                }
                            )
                    out_bgr = canvas
                else:
                    out_bgr = raw_bgr
                    polys = _mask_to_polygons(fg_mask, min_area=10.0)
                    parts: dict[str, list[list[list[float]]]] = {}
                    for pid, pname in FLY_PART_ID_TO_NAME.items():
                        pm = coarse_map == pid
                        pp = _mask_to_polygons(pm, min_area=4.0)
                        if pp:
                            parts[pname] = pp
                    if polys:
                        instances.append(
                            {
                                "group_id": 1,
                                "label": "fly_1",
                                "class_name": "fly",
                                "polygons": polys,
                                "parts": parts,
                                "keypoints": list(rframe.get("keypoints") or []),
                            }
                        )

                codec_prob = _resolve_codec_artifact_prob(config)
                if profile is not None and config.match_example_photometry:
                    out_bgr = apply_environment_photometry(
                        out_bgr,
                        profile,
                        strength=config.photometry_strength,
                        domain_randomization=config.domain_randomization,
                        codec_artifact_prob=codec_prob,
                        rng=rng,
                    )
                elif codec_prob > 0.0 and float(rng.random()) < codec_prob:
                    out_bgr = apply_video_codec_artifacts(out_bgr, rng=rng)

                safe_raw_stem = _sanitize_stem_token(
                    rframe.get("stem"), f"frame_{idx:04d}"
                )
                stem = f"fly_{safe_raw_stem}"
                img_path = labelme_dir / f"{stem}.jpg"
                cv2.imwrite(str(img_path), out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                lm = _build_labelme_json(
                    image_filename=img_path.name,
                    width=out_bgr.shape[1],
                    height=out_bgr.shape[0],
                    instances=instances,
                )
                (labelme_dir / f"{stem}.json").write_text(
                    json.dumps(lm, indent=2) + "\n", encoding="utf-8"
                )
                records.append(
                    {
                        "stem": stem,
                        "scenario": str(rframe.get("behavior") or "fly"),
                        "image_path": str(img_path),
                        "width": int(out_bgr.shape[1]),
                        "height": int(out_bgr.shape[0]),
                        "instances": instances,
                    }
                )
        except Exception as exc:
            if not config.allow_fallback:
                raise RuntimeError(
                    f"FlyBody MuJoCo dataset generation failed: {exc}"
                ) from exc
            renderer = "procedural_fly_fallback"
            notes.append(
                f"FlyBody MuJoCo failed ({exc}); fell back to procedural renderer."
            )
            records = _render_procedural_fly_frames(
                config, out_dir, profile, log_callback
            )
        finally:
            if raw_work_dir.exists():
                shutil.rmtree(raw_work_dir, ignore_errors=True)

    return _finalize_generated_dataset(
        records=records,
        config=config,
        out_dir=out_dir,
        labelme_dir=labelme_dir,
        renderer=renderer,
        notes=notes,
        log_callback=log_callback,
    )


def _render_procedural_rat_frames(
    config: SimDatasetConfig,
    out_dir: Path,
    profile: Optional[VideoEnvironmentProfile],
    log_callback: LogCallback,
) -> list[dict[str, Any]]:
    """Deterministic OpenCV procedural fallback driven by RatNCAPController 3D kinematics."""
    from annolid.simulation.rat_ncap import (
        RAT_V2_KEYPOINT_NAMES,
        RatNCAPConfig,
        RatNCAPController,
    )

    w, h = int(config.width), int(config.height)
    rng = np.random.default_rng(int(config.seed))
    ref_bg = load_reference_background(profile)
    scenarios = list(config.scenarios or ["trot", "walk"])
    img_dir = out_dir / "labelme"
    img_dir.mkdir(parents=True, exist_ok=True)

    coat = str(config.rat_coat or "black_hooded").strip().lower()
    coat_palette = {
        "black_hooded": ((36, 36, 40), (232, 236, 240)),
        "cinnamon": ((46, 78, 124), (218, 228, 238)),
        "gray": ((118, 110, 104), (232, 234, 236)),
    }
    hood_bgr, body_bgr = coat_palette.get(coat, coat_palette["black_hooded"])
    skin_bgr = (168, 178, 224)

    records: list[dict[str, Any]] = []
    for s_idx, scenario in enumerate(scenarios):
        ctrl = RatNCAPController(
            RatNCAPConfig(
                interface=config.rat_interface,
                behavior=scenario,
                coat=coat,
                ablation=config.rat_ablation,
                ablation_scale=float(config.rat_ablation_scale),
                terrain_bump_cm=float(config.rat_terrain_bump_cm),
                seed=int(config.seed) + s_idx * 31,
            )
        )
        for f_idx in range(int(config.frames_per_scenario)):
            for _ in range(3):
                step_data = ctrl.step()

            if ref_bg is not None and config.composite_on_real_background:
                canvas = cv2.resize(ref_bg, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                bg_val = int(profile.mean_luminance) if profile is not None else 210
                canvas = np.full((h, w, 3), bg_val, dtype=np.uint8)

            root_x, root_y, root_z = step_data["root_pos"]
            kps_3d = step_data["keypoints_3d"]
            scale_px = min(w, h) * 1.45
            cx_img = w * 0.5 + float(rng.uniform(-0.10, 0.10)) * w
            cy_img = h * 0.55 + float(rng.uniform(-0.08, 0.08)) * h

            def _proj(
                pt3: Sequence[float],
                *,
                _root_x: float = root_x,
                _root_y: float = root_y,
                _root_z: float = root_z,
                _cx_img: float = cx_img,
                _cy_img: float = cy_img,
                _scale_px: float = scale_px,
            ) -> tuple[float, float]:
                dx = float(pt3[0]) - float(_root_x)
                dy = float(pt3[1]) - float(_root_y)
                dz = float(pt3[2]) - float(_root_z)
                if config.camera_view in {"track_top", "top"}:
                    px = _cx_img + dx * _scale_px
                    py = _cy_img - dy * _scale_px
                else:
                    px = _cx_img + dx * _scale_px + 0.25 * dy * _scale_px
                    py = _cy_img - dz * _scale_px + 0.30 * dy * _scale_px
                return float(np.clip(px, 2.0, w - 3.0)), float(
                    np.clip(py, 2.0, h - 3.0)
                )

            kp_2d: dict[str, tuple[float, float]] = {
                name: _proj(kps_3d[name])
                for name in RAT_V2_KEYPOINT_NAMES
                if name in kps_3d
            }

            full_mask = np.zeros((h, w), dtype=np.uint8)
            part_masks = {
                k: np.zeros((h, w), dtype=np.uint8)
                for k in ("head", "torso", "limbs", "tail")
            }

            # Draw tail -> limbs -> torso -> head
            tail_pts = np.asarray(
                [kp_2d["tail_base"], kp_2d["tail_mid"], kp_2d["tail_tip"]],
                dtype=np.int32,
            )
            cv2.polylines(
                canvas,
                [tail_pts],
                False,
                skin_bgr,
                max(4, int(min(w, h) * 0.016)),
                cv2.LINE_AA,
            )
            cv2.polylines(
                part_masks["tail"],
                [tail_pts],
                False,
                255,
                max(4, int(min(w, h) * 0.016)),
            )

            for anchor, paw in (
                ("thorax", "left_forepaw"),
                ("thorax", "right_forepaw"),
                ("pelvis", "left_hindpaw"),
                ("pelvis", "right_hindpaw"),
            ):
                p0 = (int(kp_2d[anchor][0]), int(kp_2d[anchor][1]))
                p1 = (int(kp_2d[paw][0]), int(kp_2d[paw][1]))
                rad = max(5, int(min(w, h) * 0.018))
                cv2.line(canvas, p0, p1, body_bgr, rad, cv2.LINE_AA)
                cv2.circle(canvas, p1, max(4, rad // 2), skin_bgr, -1, cv2.LINE_AA)
                cv2.line(part_masks["limbs"], p0, p1, 255, rad)

            pelvis_pt = (int(kp_2d["pelvis"][0]), int(kp_2d["pelvis"][1]))
            thorax_pt = (int(kp_2d["thorax"][0]), int(kp_2d["thorax"][1]))
            torso_r = max(14, int(min(w, h) * 0.068))
            cv2.line(canvas, pelvis_pt, thorax_pt, body_bgr, torso_r * 2, cv2.LINE_AA)
            cv2.circle(
                canvas, thorax_pt, int(torso_r * 0.95), hood_bgr, -1, cv2.LINE_AA
            )
            cv2.line(part_masks["torso"], pelvis_pt, thorax_pt, 255, torso_r * 2)

            head_pt = (int(kp_2d["head"][0]), int(kp_2d["head"][1]))
            nose_pt = (int(kp_2d["nose"][0]), int(kp_2d["nose"][1]))
            head_r = max(10, int(min(w, h) * 0.044))
            cv2.line(canvas, head_pt, nose_pt, hood_bgr, head_r, cv2.LINE_AA)
            cv2.circle(canvas, head_pt, head_r, hood_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, nose_pt, max(3, head_r // 3), skin_bgr, -1, cv2.LINE_AA)
            cv2.line(part_masks["head"], head_pt, nose_pt, 255, head_r)
            cv2.circle(part_masks["head"], head_pt, head_r, 255, -1)

            for pm in part_masks.values():
                full_mask |= pm

            codec_prob = _resolve_codec_artifact_prob(config)
            if profile is not None and config.match_example_photometry:
                canvas = apply_environment_photometry(
                    canvas,
                    profile,
                    strength=config.photometry_strength,
                    domain_randomization=config.domain_randomization,
                    codec_artifact_prob=codec_prob,
                    rng=rng,
                )
            elif codec_prob > 0.0 and float(rng.random()) < codec_prob:
                canvas = apply_video_codec_artifacts(canvas, rng=rng)

            polys = _mask_to_polygons(full_mask, min_area=14.0)
            parts: dict[str, list[list[list[float]]]] = {}
            for pname, pm in part_masks.items():
                pp = _mask_to_polygons(pm, min_area=8.0)
                if pp:
                    parts[pname] = pp
            kps_list = [
                {
                    "name": name,
                    "x": round(kp_2d[name][0], 2),
                    "y": round(kp_2d[name][1], 2),
                    "v": 2,
                }
                for name in RAT_V2_KEYPOINT_NAMES
                if name in kp_2d
            ]
            instances = (
                [
                    {
                        "group_id": 1,
                        "label": "rat_1",
                        "class_name": "rat",
                        "polygons": polys,
                        "parts": parts,
                        "keypoints": kps_list,
                    }
                ]
                if polys
                else []
            )

            safe_scenario = _sanitize_stem_token(scenario, f"scenario_{s_idx}")
            stem = f"rat_{safe_scenario}_f{f_idx:04d}"
            img_path = img_dir / f"{stem}.jpg"
            cv2.imwrite(str(img_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            lm = _build_labelme_json(
                image_filename=img_path.name,
                width=w,
                height=h,
                instances=instances,
            )
            (img_dir / f"{stem}.json").write_text(
                json.dumps(lm, indent=2) + "\n", encoding="utf-8"
            )
            records.append(
                {
                    "stem": stem,
                    "scenario": scenario,
                    "image_path": str(img_path),
                    "width": w,
                    "height": h,
                    "instances": instances,
                }
            )
    return records


def generate_rat_3d_dataset(
    config: SimDatasetConfig,
    output_dir: str | Path,
    *,
    profile: Optional[VideoEnvironmentProfile] = None,
    log_callback: LogCallback = None,
) -> SimDatasetArtifact:
    """Generate environment-matched Rat v2 / Rat NCAP 3D synthetic dataset via bundled Three.js scene."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    labelme_dir = out_dir / "labelme"
    labelme_dir.mkdir(parents=True, exist_ok=True)

    w, h = int(config.width), int(config.height)
    scenarios = list(config.scenarios or ["trot", "walk", "gait_transition"])
    notes: list[str] = []
    renderer = "threejs_rat_ncap_3d"
    records: list[dict[str, Any]] = []

    playwright_ok = importlib.util.find_spec("playwright") is not None
    scene_file = THREEJS_ROOT / RAT_NCAP_SCENE_NAME

    if not playwright_ok or not scene_file.is_file():
        if not config.allow_fallback:
            raise RuntimeError(
                "Playwright or bundled Rat NCAP 3D scene (`annolid/gui/assets/threejs/rat_ncap.html`) "
                "is unavailable. Install Playwright Chromium (`playwright install chromium`) or pass "
                "`allow_fallback=True` to opt into the procedural Rat NCAP fallback renderer."
            )
        renderer = "procedural_rat_fallback"
        notes.append(
            "Fallback Rat NCAP renderer used because Playwright Chromium was unavailable (`allow_fallback=True`)."
        )
        records = _render_procedural_rat_frames(config, out_dir, profile, log_callback)
    else:
        try:
            ref_bg = load_reference_background(profile)
            rng = np.random.default_rng(int(config.seed))
            coat = str(config.rat_coat or "black_hooded")
            _emit(
                log_callback,
                f"Launching Rat NCAP 3D Three.js renderer ({len(scenarios)} scenario(s), "
                f"{config.frames_per_scenario} frames each, arena={config.arena}, "
                f"camera={config.camera_view}, coat={coat}, interface={config.rat_interface})...",
            )

            def _build_rat_query(s_idx: int, scenario: str) -> dict[str, Any]:
                query_dict: dict[str, Any] = {
                    "dataset": 1,
                    "frame": 0,
                    "fps": int(config.fps),
                    "seed": int(config.seed) + s_idx * 97,
                    "camera_view": config.camera_view,
                    "scenario": scenario,
                    "arena": config.arena,
                    "coat": coat,
                    "interface": config.rat_interface,
                }
                if config.lighting and config.lighting != "default":
                    query_dict["lighting"] = config.lighting
                if config.rat_ablation and config.rat_ablation != "none":
                    query_dict["ablation"] = config.rat_ablation
                    query_dict["ablation_scale"] = config.rat_ablation_scale
                if config.rat_terrain_bump_cm > 0:
                    query_dict["bump_cm"] = config.rat_terrain_bump_cm
                return query_dict

            def _on_rat_frame(captured: CapturedThreeJSFrame) -> None:
                bgr = captured.bgr
                track_map, _fine_map, coarse_map = _decode_segmentation_rle(
                    captured.seg_payload
                )
                if ref_bg is not None and config.composite_on_real_background:
                    bgr = composite_foreground_onto_background(
                        bgr, track_map > 0, ref_bg
                    )
                codec_prob = _resolve_codec_artifact_prob(config)
                if profile is not None and config.match_example_photometry:
                    bgr = apply_environment_photometry(
                        bgr,
                        profile,
                        strength=config.photometry_strength,
                        domain_randomization=config.domain_randomization,
                        codec_artifact_prob=codec_prob,
                        rng=rng,
                    )
                elif codec_prob > 0.0 and float(rng.random()) < codec_prob:
                    bgr = apply_video_codec_artifacts(bgr, rng=rng)

                subj_by_track: dict[int, dict[str, Any]] = {}
                for subj in captured.payload.get("subjects") or []:
                    tid = int(subj.get("track_id") or 1)
                    subj_by_track[tid] = subj

                instances: list[dict[str, Any]] = []
                for tid in sorted(int(x) for x in np.unique(track_map) if int(x) > 0):
                    inst_mask = track_map == tid
                    polys = _mask_to_polygons(inst_mask)
                    if not polys:
                        continue
                    parts: dict[str, list[list[list[float]]]] = {}
                    for cid, pname in MOUSE_COARSE_ID_TO_NAME.items():
                        pm = inst_mask & (coarse_map == cid)
                        part_polys = _mask_to_polygons(pm, min_area=8.0)
                        if part_polys:
                            parts[pname] = part_polys

                    subj = subj_by_track.get(tid) or {}
                    kp_map = subj.get("keypoints") or {}
                    kps_list: list[dict[str, Any]] = []
                    for k_name in RAT_KEYPOINT_NAMES:
                        vals = kp_map.get(k_name)
                        if isinstance(vals, (list, tuple)) and len(vals) >= 3:
                            kps_list.append(
                                {
                                    "name": str(k_name),
                                    "x": round(float(vals[0]), 2),
                                    "y": round(float(vals[1]), 2),
                                    "v": int(vals[2]),
                                }
                            )
                    instances.append(
                        {
                            "group_id": tid,
                            "label": f"rat_{tid}",
                            "class_name": "rat",
                            "polygons": polys,
                            "parts": parts,
                            "keypoints": kps_list,
                        }
                    )

                safe_scenario = _sanitize_stem_token(
                    captured.scenario, f"scenario_{captured.scenario_index}"
                )
                stem = f"rat_{safe_scenario}_f{captured.frame_index:04d}"
                img_path = labelme_dir / f"{stem}.jpg"
                cv2.imwrite(
                    str(img_path),
                    bgr,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 92],
                )
                lm = _build_labelme_json(
                    image_filename=img_path.name,
                    width=bgr.shape[1],
                    height=bgr.shape[0],
                    instances=instances,
                )
                (labelme_dir / f"{stem}.json").write_text(
                    json.dumps(lm, indent=2) + "\n",
                    encoding="utf-8",
                )
                records.append(
                    {
                        "stem": stem,
                        "scenario": captured.scenario,
                        "image_path": str(img_path),
                        "width": int(bgr.shape[1]),
                        "height": int(bgr.shape[0]),
                        "instances": instances,
                    }
                )

            capture_threejs_scenarios(
                root_dir=THREEJS_ROOT,
                scene_name=RAT_NCAP_SCENE_NAME,
                scenarios=scenarios,
                frames_per_scenario=int(config.frames_per_scenario),
                width=w,
                height=h,
                build_query=_build_rat_query,
                on_frame=_on_rat_frame,
                on_scenario_start=lambda _idx, sc: _emit(
                    log_callback, f"Rendering Rat NCAP scenario '{sc}'..."
                ),
                server_factory=lambda: _start_static_server(THREEJS_ROOT),
            )
        except Exception as exc:
            if not config.allow_fallback:
                raise RuntimeError(
                    f"Rat NCAP 3D Three.js Playwright capture failed: {exc}. "
                    "Ensure Chromium is installed (`playwright install chromium`) or pass "
                    "`allow_fallback=True` for procedural fallback."
                ) from exc
            renderer = "procedural_rat_fallback"
            notes.append(
                f"Playwright failed ({exc}); fell back to procedural Rat NCAP renderer."
            )
            records = _render_procedural_rat_frames(
                config, out_dir, profile, log_callback
            )

    return _finalize_generated_dataset(
        records=records,
        config=config,
        out_dir=out_dir,
        labelme_dir=labelme_dir,
        renderer=renderer,
        notes=notes,
        log_callback=log_callback,
    )


def generate_sim_dataset(
    config: SimDatasetConfig,
    output_dir: str | Path,
    *,
    profile: Optional[VideoEnvironmentProfile] = None,
    log_callback: LogCallback = None,
) -> SimDatasetArtifact:
    """Unified entry point generating a Mouse 3D, Rat NCAP 3D, or FlyBody 3D synthetic dataset."""
    species = str(config.species or "mouse").strip().lower()
    if species == "fly":
        return generate_fly_sim_dataset(
            config, output_dir, profile=profile, log_callback=log_callback
        )
    if species == "rat":
        return generate_rat_3d_dataset(
            config, output_dir, profile=profile, log_callback=log_callback
        )
    if species == "mouse":
        return generate_mouse_3d_dataset(
            config, output_dir, profile=profile, log_callback=log_callback
        )
    raise ValueError(
        f"Unsupported simulation species '{species}'. Use 'mouse', 'rat', or 'fly'."
    )
