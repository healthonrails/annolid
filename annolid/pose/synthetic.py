"""Realistic procedural synthetic animal pose dataset generator for benchmarking & tests.

Generates deterministic Annolid LabelMe datasets (PNG + JSON + ``pose_schema.json``)
with challenging real-world lab arena characteristics:
- Textured bedding / arena floor, uneven vignette illumination, arena boundaries,
  distractor objects (pellets / shadows), and camera sensor noise/blur,
- Articulated deformable mice (head, left/right ears, neck, left/right hips,
  tail_base, tail_tip) across straight, turning, and sharply curled postures,
- Diverse coat appearances (C57BL/6 dark, BALB/c light, agouti brown),
- Single-animal AND multi-animal presets (close social interactions, touching
  bodies, partial tail/body overlap),
- Explicit negative background frames (``flags["negative_frame"] = True``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from annolid.annotation.negative_frames import NEGATIVE_FRAME_FLAG
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.annotation.pose_schema import PoseSchema
from annolid.utils.atomic_io import atomic_write_json

__all__ = [
    "SyntheticPoseDatasetSpec",
    "SyntheticPoseDatasetArtifact",
    "SYNTHETIC_MOUSE_KEYPOINTS",
    "SYNTHETIC_MOUSE_EDGES",
    "SYNTHETIC_MOUSE_SYMMETRY",
    "generate_synthetic_pose_dataset",
]

SYNTHETIC_MOUSE_KEYPOINTS: Tuple[str, ...] = (
    "nose",
    "left_ear",
    "right_ear",
    "neck",
    "left_hip",
    "right_hip",
    "tail_base",
    "tail_tip",
)

SYNTHETIC_MOUSE_EDGES: Tuple[Tuple[str, str], ...] = (
    ("nose", "left_ear"),
    ("nose", "right_ear"),
    ("nose", "neck"),
    ("left_ear", "neck"),
    ("right_ear", "neck"),
    ("neck", "left_hip"),
    ("neck", "right_hip"),
    ("neck", "tail_base"),
    ("left_hip", "tail_base"),
    ("right_hip", "tail_base"),
    ("tail_base", "tail_tip"),
)

SYNTHETIC_MOUSE_SYMMETRY: Tuple[Tuple[str, str], ...] = (
    ("left_ear", "right_ear"),
    ("left_hip", "right_hip"),
)


@dataclass(frozen=True)
class SyntheticPoseDatasetSpec:
    """Configuration for generating a synthetic pose benchmark dataset."""

    num_frames: int = 160
    image_size: Tuple[int, int] = (256, 256)  # (height, width)
    min_animals: int = 1
    max_animals: int = 1
    negative_fraction: float = 0.08
    allow_close_interaction: bool = True
    seed: int = 42
    dataset_name: str = "synth_mouse"


@dataclass(frozen=True)
class SyntheticPoseDatasetArtifact:
    """Output paths and ground-truth dataset from synthetic generation."""

    output_dir: Path
    pose_schema_path: Path
    schema: PoseSchema
    dataset: PoseDataset
    num_frames: int
    num_negative_frames: int
    negative_frame_indices: Tuple[int, ...]


def _make_arena_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a realistic textured top-down lab arena frame (RGB uint8)."""
    base_tone = rng.uniform(135.0, 210.0)
    tint = rng.uniform(-10.0, 10.0, size=(3,))
    bg = np.zeros((h, w, 3), dtype=np.float32)
    bg[:, :, :] = base_tone + tint

    # Subtle multi-scale bedding / sawdust grain texture.
    coarse = rng.normal(0.0, 12.0, size=(max(8, h // 8), max(8, w // 8), 1)).astype(
        np.float32
    )
    coarse_up = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    fine = rng.normal(0.0, 5.0, size=(h, w, 1)).astype(np.float32)
    bg += coarse_up[:, :, None] + fine

    # Vignette illumination gradient + off-center overhead lamp glow.
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    lx = float(rng.uniform(-0.35, 0.35))
    ly = float(rng.uniform(-0.35, 0.35))
    dist2 = (xs - lx) ** 2 + (ys - ly) ** 2
    vignette = 1.0 - float(rng.uniform(0.08, 0.24)) * dist2
    bg *= vignette[:, :, None]

    img = np.clip(bg, 20.0, 248.0).astype(np.uint8)

    # Subtle arena wall border and occasional small bedding pellets (distractors).
    border_col = tuple(int(max(15, base_tone - 45)) for _ in range(3))
    cv2.rectangle(img, (3, 3), (w - 4, h - 4), border_col, thickness=2)
    n_pellets = int(rng.integers(2, 7))
    for _ in range(n_pellets):
        px = int(rng.integers(12, max(13, w - 12)))
        py = int(rng.integers(12, max(13, h - 12)))
        pr = int(rng.integers(2, 5))
        p_col = int(np.clip(base_tone + rng.uniform(-35, -15), 25, 220))
        cv2.circle(img, (px, py), pr, (p_col, p_col - 3, p_col - 6), -1, cv2.LINE_AA)
    return img


def _sample_mouse_pose(
    cx: float,
    cy: float,
    heading: float,
    scale: float,
    bend: float,
    tail_curl: float,
) -> Dict[str, Tuple[float, float]]:
    """Generate articulated 2D keypoints for a top-down deformable mouse."""
    # Spine angles curve smoothly from neck -> torso -> tail_base -> tail_tip.
    # Heading points toward nose; posterior spine goes along heading + pi.
    fwd_x = math.cos(heading)
    fwd_y = math.sin(heading)

    neck = (cx + 12.0 * scale * fwd_x, cy + 12.0 * scale * fwd_y)
    # Head turns slightly in direction of body bend.
    head_ang = heading + 0.35 * bend
    h_fx, h_fy = math.cos(head_ang), math.sin(head_ang)
    h_rx, h_ry = -h_fy, h_fx

    nose = (neck[0] + 18.0 * scale * h_fx, neck[1] + 18.0 * scale * h_fy)
    ear_base_x = neck[0] + 6.5 * scale * h_fx
    ear_base_y = neck[1] + 6.5 * scale * h_fy
    left_ear = (
        ear_base_x - 8.5 * scale * h_rx,
        ear_base_y - 8.5 * scale * h_ry,
    )
    right_ear = (
        ear_base_x + 8.5 * scale * h_rx,
        ear_base_y + 8.5 * scale * h_ry,
    )

    # Torso curves posteriorly.
    back_ang = heading + math.pi - 0.55 * bend
    b_fx, b_fy = math.cos(back_ang), math.sin(back_ang)
    # Local right vector pointing posterior->anterior is (-(-b_fy), -b_fx) = (b_fy, -b_fx)
    b_rx, b_ry = b_fy, -b_fx

    mid_back = (neck[0] + 16.0 * scale * b_fx, neck[1] + 16.0 * scale * b_fy)
    hip_center = (mid_back[0] + 9.0 * scale * b_fx, mid_back[1] + 9.0 * scale * b_fy)
    left_hip = (
        hip_center[0] - 10.5 * scale * b_rx,
        hip_center[1] - 10.5 * scale * b_ry,
    )
    right_hip = (
        hip_center[0] + 10.5 * scale * b_rx,
        hip_center[1] + 10.5 * scale * b_ry,
    )
    tail_base = (
        hip_center[0] + 9.0 * scale * b_fx,
        hip_center[1] + 9.0 * scale * b_fy,
    )

    tail_ang = back_ang + tail_curl
    tail_tip = (
        tail_base[0] + 28.0 * scale * math.cos(tail_ang),
        tail_base[1] + 28.0 * scale * math.sin(tail_ang),
    )

    return {
        "nose": nose,
        "left_ear": left_ear,
        "right_ear": right_ear,
        "neck": neck,
        "left_hip": left_hip,
        "right_hip": right_hip,
        "tail_base": tail_base,
        "tail_tip": tail_tip,
    }


def _render_mouse(
    img: np.ndarray,
    kps: Dict[str, Tuple[float, float]],
    *,
    scale: float,
    coat_rgb: Tuple[int, int, int],
    ear_rgb: Tuple[int, int, int],
    tail_rgb: Tuple[int, int, int],
) -> None:
    """Render an anatomically textured mouse with drop shadow, ears, eyes, paws, and curved tail."""

    def _pt(name: str) -> Tuple[int, int]:
        x, y = kps[name]
        return (int(round(x)), int(round(y)))

    nose = kps["nose"]
    neck = kps["neck"]
    left_ear = kps["left_ear"]
    right_ear = kps["right_ear"]
    left_hip = kps["left_hip"]
    right_hip = kps["right_hip"]
    tail_base = kps["tail_base"]
    tail_tip = kps["tail_tip"]

    mid_hip = (0.5 * (left_hip[0] + right_hip[0]), 0.5 * (left_hip[1] + right_hip[1]))
    mid_torso = (0.5 * (neck[0] + mid_hip[0]), 0.5 * (neck[1] + mid_hip[1]))

    # Soft cast shadow offset slightly down-right.
    shadow_layer = img.copy()
    sh_off = (int(round(3.0 * scale)), int(round(3.0 * scale)))
    torso_angle = math.degrees(math.atan2(mid_hip[1] - neck[1], mid_hip[0] - neck[0]))
    cv2.ellipse(
        shadow_layer,
        (int(round(mid_torso[0])) + sh_off[0], int(round(mid_torso[1])) + sh_off[1]),
        (max(4, int(round(19.0 * scale))), max(3, int(round(12.5 * scale)))),
        torso_angle,
        0,
        360,
        (25, 25, 25),
        -1,
        cv2.LINE_AA,
    )
    cv2.addWeighted(shadow_layer, 0.25, img, 0.75, 0.0, dst=img)

    # Curved tapered tail (quadratic Bezier through slightly offset midpoint).
    t_mid = (
        0.5 * (tail_base[0] + tail_tip[0]) + 0.12 * (tail_tip[1] - tail_base[1]),
        0.5 * (tail_base[1] + tail_tip[1]) - 0.12 * (tail_tip[0] - tail_base[0]),
    )
    prev = tail_base
    for step in range(1, 9):
        t = step / 8.0
        bx = (
            (1 - t) ** 2 * tail_base[0]
            + 2 * (1 - t) * t * t_mid[0]
            + t**2 * tail_tip[0]
        )
        by = (
            (1 - t) ** 2 * tail_base[1]
            + 2 * (1 - t) * t * t_mid[1]
            + t**2 * tail_tip[1]
        )
        thick = max(1, int(round((3.4 - 2.2 * t) * scale)))
        cv2.line(
            img,
            (int(round(prev[0])), int(round(prev[1]))),
            (int(round(bx)), int(round(by))),
            tail_rgb,
            thick,
            cv2.LINE_AA,
        )
        prev = (bx, by)

    # Subtle hind/fore paws poking slightly from hips.
    paw_col = tuple(min(255, c + 25) for c in tail_rgb)
    for hip in (left_hip, right_hip):
        cv2.circle(
            img,
            (int(round(hip[0])), int(round(hip[1]))),
            max(2, int(round(3.6 * scale))),
            paw_col,
            -1,
            cv2.LINE_AA,
        )

    # Main torso + rump ellipses with subtle dorsal highlight for 3D curvature cues.
    coat_dark = tuple(max(10, int(c * 0.80)) for c in coat_rgb)
    coat_light = tuple(min(250, int(c * 1.15 + 10)) for c in coat_rgb)
    cv2.ellipse(
        img,
        (int(round(mid_torso[0])), int(round(mid_torso[1]))),
        (max(5, int(round(18.0 * scale))), max(4, int(round(12.0 * scale)))),
        torso_angle,
        0,
        360,
        coat_dark,
        -1,
        cv2.LINE_AA,
    )
    cv2.ellipse(
        img,
        (int(round(mid_hip[0])), int(round(mid_hip[1]))),
        (max(4, int(round(11.5 * scale))), max(4, int(round(10.5 * scale)))),
        torso_angle,
        0,
        360,
        coat_rgb,
        -1,
        cv2.LINE_AA,
    )
    cv2.ellipse(
        img,
        (int(round(mid_torso[0])), int(round(mid_torso[1]))),
        (max(3, int(round(12.0 * scale))), max(2, int(round(5.5 * scale)))),
        torso_angle,
        0,
        360,
        coat_light,
        -1,
        cv2.LINE_AA,
    )

    # Head wedge (neck -> ears -> nose).
    head_poly = np.array(
        [
            _pt("nose"),
            (
                int(round(0.4 * nose[0] + 0.6 * left_ear[0])),
                int(round(0.4 * nose[1] + 0.6 * left_ear[1])),
            ),
            _pt("left_ear"),
            _pt("neck"),
            _pt("right_ear"),
            (
                int(round(0.4 * nose[0] + 0.6 * right_ear[0])),
                int(round(0.4 * nose[1] + 0.6 * right_ear[1])),
            ),
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(img, head_poly, coat_rgb, cv2.LINE_AA)

    # Distinct ears (outer rim + pink inner ear) + nose tip + dark eye dots.
    ear_r = max(2, int(round(4.6 * scale)))
    for ear_pt in (left_ear, right_ear):
        c_ear = (int(round(ear_pt[0])), int(round(ear_pt[1])))
        cv2.circle(img, c_ear, ear_r, coat_dark, -1, cv2.LINE_AA)
        cv2.circle(img, c_ear, max(1, ear_r - 1), ear_rgb, -1, cv2.LINE_AA)

    # Eyes positioned midway between ears and nose (helps disambiguate head direction!).
    for ear_pt in (left_ear, right_ear):
        ex = int(round(0.55 * nose[0] + 0.45 * ear_pt[0]))
        ey = int(round(0.55 * nose[1] + 0.45 * ear_pt[1]))
        cv2.circle(
            img,
            (ex, ey),
            max(1, int(round(1.6 * scale))),
            (12, 12, 16),
            -1,
            cv2.LINE_AA,
        )

    # Pinkish snout tip.
    cv2.circle(
        img,
        _pt("nose"),
        max(2, int(round(2.3 * scale))),
        (215, 145, 155),
        -1,
        cv2.LINE_AA,
    )


def generate_synthetic_pose_dataset(
    output_dir: str | Path,
    spec: Optional[SyntheticPoseDatasetSpec] = None,
) -> SyntheticPoseDatasetArtifact:
    """Generate a deterministic synthetic pose dataset in LabelMe format + PoseDataset."""
    cfg = spec or SyntheticPoseDatasetSpec()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(int(cfg.seed))
    h, w = int(cfg.image_size[0]), int(cfg.image_size[1])
    max_animals = max(1, int(cfg.max_animals))
    min_animals = max(1, min(max_animals, int(cfg.min_animals)))
    instances_schema = (
        [f"mouse_{i + 1}" for i in range(max_animals)] if max_animals > 1 else []
    )

    schema = PoseSchema(
        version="1.0",
        keypoints=list(SYNTHETIC_MOUSE_KEYPOINTS),
        edges=list(SYNTHETIC_MOUSE_EDGES),
        symmetry_pairs=list(SYNTHETIC_MOUSE_SYMMETRY),
        instances=instances_schema,
        instance_separator="_",
    )
    schema_path = out_dir / "pose_schema.json"
    schema.save(schema_path)

    coat_palettes = [
        ((52, 54, 62), (185, 130, 140), (165, 125, 130)),  # C57BL/6 dark
        ((215, 212, 206), (225, 168, 175), (210, 160, 165)),  # BALB/c white
        ((125, 98, 76), (195, 145, 142), (175, 132, 128)),  # Agouti brown
    ]

    num_neg = int(round(int(cfg.num_frames) * float(cfg.negative_fraction)))
    neg_set = set(
        rng.choice(
            int(cfg.num_frames), size=min(num_neg, int(cfg.num_frames)), replace=False
        ).tolist()
    )

    pose_frames: List[PoseFrame] = []
    margin = max(44.0, 0.18 * float(min(h, w)))

    for f_idx in range(int(cfg.num_frames)):
        img_name = f"{cfg.dataset_name}_{f_idx:06d}.png"
        json_name = f"{cfg.dataset_name}_{f_idx:06d}.json"
        img_path = out_dir / img_name
        json_path = out_dir / json_name

        img = _make_arena_background(h, w, rng)
        shapes: List[Dict[str, object]] = []
        frame_instances: List[PoseInstance] = []
        flags: Dict[str, bool] = {}

        if f_idx in neg_set:
            flags[NEGATIVE_FRAME_FLAG] = True
        else:
            n_animals = int(rng.integers(min_animals, max_animals + 1))
            placed_centers: List[Tuple[float, float]] = []

            for a_i in range(n_animals):
                # Place animals with realistic spacing, allowing occasional close social contact.
                min_sep = 28.0 if cfg.allow_close_interaction else 56.0
                cx = float(rng.uniform(margin, float(w) - margin))
                cy = float(rng.uniform(margin, float(h) - margin))
                for _attempt in range(25):
                    cand_x = float(rng.uniform(margin, float(w) - margin))
                    cand_y = float(rng.uniform(margin, float(h) - margin))
                    if all(
                        math.hypot(cand_x - px, cand_y - py) >= min_sep
                        for px, py in placed_centers
                    ):
                        cx, cy = cand_x, cand_y
                        break
                placed_centers.append((cx, cy))

                heading = float(rng.uniform(-math.pi, math.pi))
                scale = float(rng.uniform(0.85, 1.18))
                bend = float(rng.uniform(-0.85, 0.85))
                tail_curl = float(rng.uniform(-0.7, 0.7))

                kps = _sample_mouse_pose(cx, cy, heading, scale, bend, tail_curl)
                # Ensure all keypoints stay safely inside image bounds.
                xs_all = [p[0] for p in kps.values()]
                ys_all = [p[1] for p in kps.values()]
                shift_x = 0.0
                shift_y = 0.0
                if min(xs_all) < 6.0:
                    shift_x = 6.0 - min(xs_all)
                elif max(xs_all) > float(w - 7):
                    shift_x = float(w - 7) - max(xs_all)
                if min(ys_all) < 6.0:
                    shift_y = 6.0 - min(ys_all)
                elif max(ys_all) > float(h - 7):
                    shift_y = float(h - 7) - max(ys_all)
                if shift_x != 0.0 or shift_y != 0.0:
                    kps = {k: (v[0] + shift_x, v[1] + shift_y) for k, v in kps.items()}

                coat_rgb, ear_rgb, tail_rgb = coat_palettes[
                    (a_i + int(rng.integers(0, len(coat_palettes))))
                    % len(coat_palettes)
                ]
                _render_mouse(
                    img,
                    kps,
                    scale=scale,
                    coat_rgb=coat_rgb,
                    ear_rgb=ear_rgb,
                    tail_rgb=tail_rgb,
                )

                inst_name = f"mouse_{a_i + 1}" if max_animals > 1 else "mouse_1"
                kp_points: Dict[str, PosePoint] = {}
                for kp_name in SYNTHETIC_MOUSE_KEYPOINTS:
                    kx, ky = kps[kp_name]
                    kp_points[kp_name] = PosePoint(
                        x=float(kx), y=float(ky), score=1.0, visibility=2
                    )
                    lbl = f"{inst_name}_{kp_name}" if max_animals > 1 else kp_name
                    shapes.append(
                        {
                            "label": lbl,
                            "points": [[round(float(kx), 3), round(float(ky), 3)]],
                            "group_id": a_i + 1 if max_animals > 1 else None,
                            "shape_type": "point",
                            "flags": {"kp_visible": True},
                            "description": "manual",
                        }
                    )
                frame_instances.append(
                    PoseInstance(
                        instance_name=inst_name,
                        keypoints=kp_points,
                        track_id=a_i + 1,
                        is_predicted=False,
                    )
                )

        # Mild realistic camera blur + sensor noise.
        if float(rng.random()) < 0.35:
            img = cv2.GaussianBlur(img, (3, 3), 0.55)
        cv2.imwrite(str(img_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        payload = {
            "version": "5.0.0",
            "flags": flags,
            "shapes": shapes,
            "imagePath": img_name,
            "imageData": None,
            "imageHeight": h,
            "imageWidth": w,
        }
        atomic_write_json(json_path, payload, indent=2, ensure_ascii=True)

        pose_frames.append(
            PoseFrame(
                frame_index=f_idx,
                instances=frame_instances,
                image_path=img_name,
                image_width=w,
                image_height=h,
                video_name=cfg.dataset_name,
                source_json_path=str(json_path),
                source_image_path=str(img_path),
            )
        )

    dataset = PoseDataset(
        frames=pose_frames,
        keypoints=list(SYNTHETIC_MOUSE_KEYPOINTS),
        edges=list(SYNTHETIC_MOUSE_EDGES),
        symmetry_pairs=list(SYNTHETIC_MOUSE_SYMMETRY),
        instances=[f"mouse_{i + 1}" for i in range(max_animals)],
        multi_animal=(max_animals > 1),
        source_format="labelme_dir",
    )

    return SyntheticPoseDatasetArtifact(
        output_dir=out_dir,
        pose_schema_path=schema_path,
        schema=schema,
        dataset=dataset,
        num_frames=int(cfg.num_frames),
        num_negative_frames=len(neg_set),
        negative_frame_indices=tuple(sorted(neg_set)),
    )
