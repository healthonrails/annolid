"""Parametric articulated 3D mouse anatomical atlas and fast 2D projection renderer.

Faithfully mirrors the murine anatomical proportions in Annolid's Three.js mouse
model (``annolid/gui/assets/threejs/two_mice_model.js``) using pure NumPy + OpenCV
analytical 3D ellipsoid covariance projection. This enables sub-2 ms multi-view
rendering of articulated 3D mouse silhouettes, signed distance fields, depth/shading
maps, anatomical body-part label maps, and 2D/3D keypoints with zero heavy 3D engine
or PyTorch runtime dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, ClassVar, Dict, List, Tuple

import cv2
import numpy as np

from annolid.data.body_part_dataset import SEMANTIC_PART_NAMES, SIM_FINE_ID_TO_NAME

# Canonical fine 3D mouse anatomical IDs (aligned with SIM_FINE_ID_TO_NAME).
MOUSE_FINE_PART_NAMES: Tuple[str, ...] = (
    "background",
    "head",
    "snout",
    "left_ear",
    "right_ear",
    "neck",
    "torso",
    "left_forelimb",
    "right_forelimb",
    "left_hindlimb",
    "right_hindlimb",
    "tail",
)

# Granularity presets mapping fine 3D IDs -> user-selectable label schemas.
ATLAS_GRANULARITY_SPECS: Dict[str, Tuple[str, ...]] = {
    "coarse": ("background", "head", "torso", "tail"),
    "coarse_limbs": ("background", "head", "torso", "limbs", "tail"),
    "semantic": SEMANTIC_PART_NAMES,  # bg, head, snout, ear, torso, tail
    "fine": MOUSE_FINE_PART_NAMES,
}

# Canonical keypoint names projected directly from the 3D articulated skeleton.
ATLAS_KEYPOINT_NAMES: Tuple[str, ...] = (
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
)

# Color palette (RGB uint8) for GUI diagnostic previews & overlays.
MOUSE_PART_COLORS_RGB: Dict[str, Tuple[int, int, int]] = {
    "head": (59, 130, 246),  # vibrant blue
    "snout": (236, 72, 153),  # magenta/pink
    "ear": (245, 158, 11),  # amber
    "left_ear": (245, 158, 11),  # amber
    "right_ear": (234, 88, 12),  # deep orange
    "neck": (99, 102, 241),  # indigo
    "torso": (16, 185, 129),  # emerald
    "limbs": (139, 92, 246),  # violet
    "left_forelimb": (168, 85, 247),
    "right_forelimb": (192, 132, 252),
    "left_hindlimb": (124, 58, 237),
    "right_hindlimb": (147, 51, 234),
    "tail": (239, 68, 68),  # coral red
}

CAMERA_VIEW_ELEVATION_DEG: Dict[str, float] = {
    "top": 90.0,
    "oblique": 45.0,
    "side": 0.0,
    "bottom": -90.0,
}

VALID_CAMERA_VIEWS: Tuple[str, ...] = ("auto", "top", "oblique", "side", "bottom")
VALID_ATLAS_GRANULARITIES: Tuple[str, ...] = tuple(ATLAS_GRANULARITY_SPECS.keys())


@dataclass(slots=True)
class Mouse3DPose:
    """Articulated 3D pose and camera projection parameters for the murine atlas.

    Coordinate convention in mouse local space (meters-like normalized body units,
    torso length ~1.0):
    - ``+Z``: anterior (toward snout/nose)
    - ``-Z``: posterior (toward rump/tail)
    - ``+Y``: dorsal (upward)
    - ``+X``: anatomical left
    """

    yaw_deg: float = 0.0  # In-plane 2D heading angle in image space (0 = facing +x)
    elevation_deg: float = (
        90.0  # Camera elevation: 90=top, 45=oblique, 0=side, -90=bottom
    )
    azimuth_deg: float = 0.0  # Optional oblique turntable azimuth around dorsal +Y
    roll_deg: float = 0.0  # Optional mouse body roll around anterior +Z
    body_pitch_deg: float = (
        0.0  # Upright rearing pitch in degrees (0=horizontal, +55=bipedal rearing)
    )
    spine_bend: float = (
        0.0  # Lateral spine curvature in radians (+ bends left, - bends right)
    )
    spine_arch: float = (
        0.0  # Dorsal kyphosis/rearing pitch in radians (+ hunched/rearing)
    )
    head_yaw: float = 0.0  # Relative head lateral turn in radians
    head_pitch: float = (
        0.0  # Relative head nod pitch in radians (+ nose up, - sniffing floor)
    )
    tail_yaw: float = 0.0  # Tail base lateral angle in radians
    tail_curl: float = 0.0  # Cumulative tail curvature along length in radians
    tail_length_ratio: float = (
        0.85  # 0.0 = tail occluded/absent, 1.0 = full murine tail
    )
    body_elongation: float = (
        1.0  # Longitudinal stretch (<1 crouched/curled, >1 stretched)
    )
    body_width_scale: float = 1.0  # Lateral girth multiplier (e.g. obese vs lean mouse)
    scale: float = 1.0  # Uniform projection scale relative to canonical target canvas
    tx: float = 0.0  # Normalized canvas center offset X in [-1, 1]
    ty: float = 0.0  # Normalized canvas center offset Y in [-1, 1]
    show_limbs: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class _EllipsoidPrimitive:
    """Single 3D anatomical ellipsoid primitive with fine semantic part identity."""

    center: np.ndarray  # (3,) float64
    axes: np.ndarray  # (3, 3) float64 orthonormal columns [e1, e2, e3]
    radii: np.ndarray  # (3,) float64 [r1, r2, r3]
    fine_id: int  # 1..11 (SIM_FINE_ID_TO_NAME)
    priority: float = 0.0  # Small depth tie-breaker for anatomical seams


@dataclass(slots=True)
class RenderedMouseAtlas:
    """2D rasterized projection of the articulated 3D mouse model."""

    pose: Mouse3DPose
    granularity: str
    part_names: Tuple[str, ...]  # Excludes "background"
    binary_mask: np.ndarray  # (H, W) bool
    fine_part_map: np.ndarray  # (H, W) uint8 in 0..11
    part_map: np.ndarray  # (H, W) uint8 in 0..K (0=background, 1..K=part_names)
    part_probs: np.ndarray  # (K, H, W) float32 soft probabilities inside binary_mask
    depth_map: np.ndarray  # (H, W) float32 normalized surface depth in [0, 1]
    shading_map: (
        np.ndarray
    )  # (H, W) float32 soft pseudo-Lambertian dome shading in [0, 1]
    sdf_map: np.ndarray  # (H, W) float32 normalized signed distance field
    keypoints_2d: Dict[str, Tuple[float, float]]


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def compute_normalized_sdf(binary_mask: np.ndarray) -> np.ndarray:
    """Compute a scale-normalized signed distance field in approximately ``[-1, 1]``.

    Positive inside ``binary_mask`` (peaking at ``+1`` along the thickest medial core),
    negative outside (normalized by the same characteristic body radius so registration
    gradients have a consistent capture basin across image scales).
    """
    mask_u8 = np.asarray(binary_mask, dtype=bool).astype(np.uint8)
    if not np.any(mask_u8):
        return np.full(mask_u8.shape, -1.0, dtype=np.float32)
    dist_in = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    dist_out = cv2.distanceTransform(1 - mask_u8, cv2.DIST_L2, 5)
    max_in = float(dist_in.max())
    area = float(np.count_nonzero(mask_u8))
    char_radius = max(3.0, max_in, 0.25 * math.sqrt(area))
    sdf = (dist_in - dist_out) / char_radius
    return np.clip(sdf, -2.5, 1.5).astype(np.float32)


def remap_fine_part_map(
    fine_part_map: np.ndarray,
    *,
    granularity: str = "semantic",
) -> Tuple[np.ndarray, Tuple[str, ...]]:
    """Convert raw 11-part fine 3D mouse IDs to the requested granularity schema."""
    gran = str(granularity or "semantic").strip().lower()
    if gran not in ATLAS_GRANULARITY_SPECS:
        raise ValueError(
            f"Unsupported atlas granularity '{gran}'. "
            f"Expected one of {VALID_ATLAS_GRANULARITIES}."
        )
    schema = ATLAS_GRANULARITY_SPECS[gran]
    part_names = tuple(schema[1:])
    fine = np.asarray(fine_part_map, dtype=np.uint8)
    out = np.zeros_like(fine, dtype=np.uint8)

    if gran == "fine":
        return fine.copy(), part_names

    if gran == "coarse":
        # 1: head (head + snout + ears), 2: torso (neck + torso + limbs), 3: tail
        out[(fine >= 5) & (fine <= 10)] = 2
        out[fine == 11] = 3
        out[(fine >= 1) & (fine <= 4)] = 1
        return out, part_names

    if gran == "coarse_limbs":
        # 1: head, 2: torso, 3: limbs, 4: tail
        out[(fine == 5) | (fine == 6)] = 2
        out[(fine >= 7) & (fine <= 10)] = 3
        out[fine == 11] = 4
        out[(fine >= 1) & (fine <= 4)] = 1
        return out, part_names

    # "semantic": 1=head, 2=snout, 3=ear, 4=torso, 5=tail (matches SEMANTIC_PART_NAMES)
    out[(fine >= 5) & (fine <= 10)] = 4
    out[fine == 11] = 5
    out[fine == 1] = 1
    out[fine == 2] = 2
    out[(fine == 3) | (fine == 4)] = 3
    return out, part_names


class Mouse3DAtlas:
    """Articulated procedural 3D mouse model for registration and synthetic data generation.

    Proportions directly follow Annolid's ``two_mice_model.js`` murine anatomy:
    - Broad U-rounded hindquarters & haunches tapering through a supple waist into
      narrower shoulders and continuous cervical nape.
    - Wedge-shaped cranium with tapered rostrum/snout and posterolateral cupped pinnae.
    - Tucked forelimbs/hindlimbs (naturally occluded from top-down, visible from side/bottom).
    - Smoothly tapering multi-segment tail with controllable curvature and visible fraction.
    """

    # Normalized body proportions derived from two_mice_model.js PROP ratios.
    BASE_TORSO_LENGTH: float = 1.00
    BASE_TORSO_HALF_W: float = 0.250
    BASE_TORSO_HALF_H: float = 0.238
    BASE_NECK_LENGTH: float = 0.14
    BASE_HEAD_LENGTH: float = 0.44
    BASE_TAIL_LENGTH: float = 0.96

    _SPECIES_PROPORTIONS: ClassVar[Dict[str, Dict[str, float]]] = {
        "mouse": {
            "BASE_TORSO_LENGTH": 1.00,
            "BASE_TORSO_HALF_W": 0.250,
            "BASE_TORSO_HALF_H": 0.238,
            "BASE_NECK_LENGTH": 0.14,
            "BASE_HEAD_LENGTH": 0.44,
            "BASE_TAIL_LENGTH": 0.96,
        },
        "rat": {
            # Adult Rattus norvegicus (Long-Evans) allometry: longer/broader trunk,
            # smaller cranium-to-trunk ratio, and longer thick-based tail vs Mus musculus.
            "BASE_TORSO_LENGTH": 1.18,
            "BASE_TORSO_HALF_W": 0.275,
            "BASE_TORSO_HALF_H": 0.260,
            "BASE_NECK_LENGTH": 0.12,
            "BASE_HEAD_LENGTH": 0.35,
            "BASE_TAIL_LENGTH": 1.05,
        },
    }

    def __init__(self, *, species: str = "mouse") -> None:
        sp = str(species or "mouse").strip().lower()
        if sp not in self._SPECIES_PROPORTIONS:
            sp = "mouse"
        self.species = sp
        for attr, val in self._SPECIES_PROPORTIONS[sp].items():
            setattr(self, attr, float(val))

    def build_primitives(
        self,
        pose: Mouse3DPose,
    ) -> Tuple[List[_EllipsoidPrimitive], Dict[str, np.ndarray]]:
        """Generate articulated 3D anatomical ellipsoid primitives and 3D landmarks."""
        elong = float(np.clip(pose.body_elongation, 0.45, 1.55))
        width_s = float(np.clip(pose.body_width_scale, 0.65, 1.55))
        body_pitch_rad = math.radians(float(np.clip(pose.body_pitch_deg, -20.0, 75.0)))
        spine_bend = float(np.clip(pose.spine_bend, -1.75, 1.75))
        spine_arch = float(np.clip(pose.spine_arch, -0.50, 1.15))
        head_yaw = float(np.clip(pose.head_yaw, -1.35, 1.35))
        head_pitch = float(np.clip(pose.head_pitch, -0.95, 1.05))
        tail_yaw = float(np.clip(pose.tail_yaw, -1.65, 1.65))
        tail_curl = float(np.clip(pose.tail_curl, -2.6, 2.6))
        tail_ratio = float(np.clip(pose.tail_length_ratio, 0.0, 1.35))

        torso_len = self.BASE_TORSO_LENGTH * elong
        primitives: List[_EllipsoidPrimitive] = []

        # ------------------------------------------------------------------
        # 1. Articulated 3D spine curve from sacrum (s=0) -> withers (s=1)
        # ------------------------------------------------------------------
        n_torso = 11
        s_vals = np.linspace(0.0, 1.0, n_torso)
        ds = torso_len / float(n_torso - 1)
        spine_pts = np.zeros((n_torso, 3), dtype=np.float64)
        spine_frames: List[np.ndarray] = []

        # Integrate curvature symmetrically around mid-torso so centroid stays near origin.
        cur_p = np.zeros(3, dtype=np.float64)
        for idx, s in enumerate(s_vals):
            yaw_s = spine_bend * (s - 0.5)
            # Dorsal kyphotic arch + upright bipedal rearing pitch around pelvic base.
            pitch_s = (
                body_pitch_rad * (0.25 + 0.75 * s)
                + spine_arch * (s - 0.35)
                + 0.12 * math.sin(math.pi * (s - 0.5))
            )
            frame = _rot_y(yaw_s) @ _rot_x(-pitch_s)
            spine_frames.append(frame)
            if idx == 0:
                spine_pts[0] = cur_p
            else:
                # Midpoint tangent integration along local +Z
                prev_dir = spine_frames[idx - 1][:, 2]
                cur_dir = frame[:, 2]
                step_dir = 0.5 * (prev_dir + cur_dir)
                nrm = float(np.linalg.norm(step_dir))
                if nrm > 1e-8:
                    step_dir /= nrm
                cur_p = cur_p + step_dir * ds
                spine_pts[idx] = cur_p

        # Recenter torso midpoint at origin (0, 0, 0).
        torso_origin = spine_pts[n_torso // 2].copy()
        spine_pts -= torso_origin[None, :]

        # Apply murine pear silhouette profile from two_mice_model.js deformBody().
        for idx, s in enumerate(s_vals):
            rump_round = math.exp(-(((s - 0.11) / 0.13) ** 2))
            rear_mass = math.exp(-(((s - 0.26) / 0.26) ** 2))
            shoulder_slope = _smoothstep(0.48, 0.96, s)
            waist_narrow = math.exp(-(((s - 0.57) / 0.18) ** 2))
            end_cap = math.sin(max(0.08, min(0.92, s)) * math.pi) ** 0.38

            lateral = (
                0.88
                + rump_round * 0.20
                + rear_mass * 0.24
                - shoulder_slope * 0.16
                - waist_narrow * 0.04
            )
            rx = self.BASE_TORSO_HALF_W * lateral * end_cap * width_s
            ry = (
                self.BASE_TORSO_HALF_H
                * (0.84 + rear_mass * 0.13 + rump_round * 0.05 - s * 0.09)
                * end_cap
                * (0.7 + 0.3 * width_s)
            )
            rz = max(0.11 * elong, 0.95 * ds)

            hump_y = (
                0.055 * math.exp(-(((s - 0.34) / 0.26) ** 2))
                + 0.032 * math.exp(-(((s - 0.76) / 0.18) ** 2))
                - 0.035 * ((1.0 - _smoothstep(0.0, 0.24, s)) ** 1.5)
            )
            center = spine_pts[idx] + spine_frames[idx][:, 1] * hump_y
            primitives.append(
                _EllipsoidPrimitive(
                    center=center,
                    axes=spine_frames[idx],
                    radii=np.array([rx, ry, rz], dtype=np.float64),
                    fine_id=6,  # torso
                    priority=0.0,
                )
            )

        # ------------------------------------------------------------------
        # 2. Cervical neck bridge (fine_id = 5)
        # ------------------------------------------------------------------
        neck_base = spine_pts[-1]
        neck_frame_0 = spine_frames[-1]
        neck_len = self.BASE_NECK_LENGTH * (0.85 + 0.15 * elong)
        neck_pts: List[np.ndarray] = []
        neck_frames: List[np.ndarray] = []
        cur_np = neck_base.copy()
        for j, t in enumerate((0.25, 0.65, 1.0)):
            nf = (
                neck_frame_0
                @ _rot_y(head_yaw * 0.55 * t)
                @ _rot_x(-head_pitch * 0.45 * t)
            )
            step_n = neck_len * (0.25 if j == 0 else (0.40 if j == 1 else 0.35))
            cur_np = cur_np + nf[:, 2] * step_n + nf[:, 1] * (0.015 * t)
            neck_pts.append(cur_np.copy())
            neck_frames.append(nf)
            rx_n = self.BASE_TORSO_HALF_W * (0.72 - 0.14 * t) * width_s
            ry_n = self.BASE_TORSO_HALF_H * (0.70 - 0.12 * t)
            rz_n = 0.095
            primitives.append(
                _EllipsoidPrimitive(
                    center=cur_np.copy(),
                    axes=nf,
                    radii=np.array([rx_n, ry_n, rz_n], dtype=np.float64),
                    fine_id=5,  # neck
                    priority=0.01,
                )
            )

        # ------------------------------------------------------------------
        # 3. Cranium (head, fine_id = 1) & anterior snout/muzzle (fine_id = 2)
        # ------------------------------------------------------------------
        head_root = neck_pts[-1]
        head_frame = neck_frame_0 @ _rot_y(head_yaw) @ _rot_x(-head_pitch)
        head_len = self.BASE_HEAD_LENGTH
        head_segs = (
            # (z_frac along head, y_off, rx, ry, rz, fine_id, prio)
            (0.12, 0.022, 0.182, 0.148, 0.132, 1, 0.03),  # occiput / posterior cranium
            (0.36, 0.026, 0.175, 0.142, 0.126, 1, 0.04),  # mid cranium / cheeks
            (0.60, 0.008, 0.142, 0.118, 0.110, 1, 0.05),  # orbital / anterior skull
            (0.78, -0.012, 0.104, 0.086, 0.082, 1, 0.06),  # nasal bridge (head)
            (0.93, -0.024, 0.060, 0.052, 0.052, 2, 0.08),  # anterior muzzle / snout
            (1.03, -0.028, 0.036, 0.032, 0.036, 2, 0.09),  # rhinarium tip
        )
        for zf, yo, rx_h, ry_h, rz_h, fid, prio in head_segs:
            c_h = head_root + head_frame[:, 2] * (zf * head_len) + head_frame[:, 1] * yo
            primitives.append(
                _EllipsoidPrimitive(
                    center=c_h,
                    axes=head_frame,
                    radii=np.array(
                        [rx_h * (0.8 + 0.2 * width_s), ry_h, rz_h], dtype=np.float64
                    ),
                    fine_id=fid,
                    priority=prio,
                )
            )

        # ------------------------------------------------------------------
        # 4. Left & right pinnae / ears (fine_id = 3 left_ear, 4 right_ear)
        # ------------------------------------------------------------------
        ear_centers: Dict[str, np.ndarray] = {}
        for side_sign, ear_fid, ear_key in (
            (1.0, 3, "left_ear"),
            (-1.0, 4, "right_ear"),
        ):
            ear_local_offset = np.array(
                [side_sign * 0.158 * (0.85 + 0.15 * width_s), 0.118, 0.18 * head_len],
                dtype=np.float64,
            )
            ear_center = head_root + head_frame @ ear_local_offset
            ear_rot = (
                head_frame
                @ _rot_y(side_sign * 0.50)
                @ _rot_z(side_sign * -0.42)
                @ _rot_x(-0.18)
            )
            primitives.append(
                _EllipsoidPrimitive(
                    center=ear_center,
                    axes=ear_rot,
                    radii=np.array([0.066, 0.082, 0.024], dtype=np.float64),
                    fine_id=ear_fid,
                    priority=0.14,
                )
            )
            ear_centers[ear_key] = ear_center

        # ------------------------------------------------------------------
        # 5. Forelimbs (7, 8) and Hindlimbs (9, 10)
        # ------------------------------------------------------------------
        if pose.show_limbs:
            shoulder_idx = int(round(0.76 * (n_torso - 1)))
            hip_idx = int(round(0.24 * (n_torso - 1)))
            sh_p, sh_f = spine_pts[shoulder_idx], spine_frames[shoulder_idx]
            hp_p, hp_f = spine_pts[hip_idx], spine_frames[hip_idx]

            for side_sign, fl_fid, hl_fid in ((1.0, 7, 9), (-1.0, 8, 10)):
                # Forelimb upper + paw tucked near anterior ventrolateral thorax
                fl_upper = sh_p + sh_f @ np.array(
                    [side_sign * 0.165 * width_s, -0.145, 0.05], dtype=np.float64
                )
                fl_paw = sh_p + sh_f @ np.array(
                    [side_sign * 0.170 * width_s, -0.225, 0.135], dtype=np.float64
                )
                primitives.append(
                    _EllipsoidPrimitive(
                        center=fl_upper,
                        axes=sh_f @ _rot_x(0.45),
                        radii=np.array([0.056, 0.095, 0.062], dtype=np.float64),
                        fine_id=fl_fid,
                        priority=-0.03,
                    )
                )
                primitives.append(
                    _EllipsoidPrimitive(
                        center=fl_paw,
                        axes=sh_f,
                        radii=np.array([0.048, 0.034, 0.072], dtype=np.float64),
                        fine_id=fl_fid,
                        priority=-0.02,
                    )
                )

                # Hindlimb haunch/knee + pes tucked at posterolateral flank
                hl_thigh = hp_p + hp_f @ np.array(
                    [side_sign * 0.195 * width_s, -0.135, -0.02], dtype=np.float64
                )
                hl_paw = hp_p + hp_f @ np.array(
                    [side_sign * 0.205 * width_s, -0.230, 0.085], dtype=np.float64
                )
                primitives.append(
                    _EllipsoidPrimitive(
                        center=hl_thigh,
                        axes=hp_f @ _rot_x(-0.30),
                        radii=np.array([0.072, 0.105, 0.088], dtype=np.float64),
                        fine_id=hl_fid,
                        priority=-0.03,
                    )
                )
                primitives.append(
                    _EllipsoidPrimitive(
                        center=hl_paw,
                        axes=hp_f,
                        radii=np.array([0.052, 0.036, 0.092], dtype=np.float64),
                        fine_id=hl_fid,
                        priority=-0.02,
                    )
                )

        # ------------------------------------------------------------------
        # 6. Articulated tapering tail (fine_id = 11)
        # ------------------------------------------------------------------
        tail_root = (
            spine_pts[0] - spine_frames[0][:, 2] * 0.04 - spine_frames[0][:, 1] * 0.035
        )
        tail_mid_pt = tail_root.copy()
        tail_tip_pt = tail_root.copy()
        if tail_ratio > 0.03:
            tail_len = self.BASE_TAIL_LENGTH * tail_ratio
            n_tail = max(4, int(round(14 * min(1.2, tail_ratio))))
            dt = tail_len / float(n_tail)
            cur_tp = tail_root.copy()
            base_tf = spine_frames[0] @ _rot_y(tail_yaw)
            for ti in range(1, n_tail + 1):
                frac = float(ti) / float(n_tail)
                tf = (
                    base_tf
                    @ _rot_y(tail_curl * (frac**1.25))
                    @ _rot_x(0.10 * (1.0 - frac))
                )
                step_vec = -tf[:, 2] * dt
                next_tp = cur_tp + step_vec
                seg_center = 0.5 * (cur_tp + next_tp)
                # Natural murine tail taper: slender muscular root (0.038) -> fine tip (0.011)
                rad_t = 0.038 * ((1.0 - frac) ** 0.72) + 0.011
                primitives.append(
                    _EllipsoidPrimitive(
                        center=seg_center,
                        axes=tf,
                        radii=np.array(
                            [rad_t, rad_t * 0.92, 0.72 * dt], dtype=np.float64
                        ),
                        fine_id=11,  # tail
                        priority=-0.05,
                    )
                )
                if ti == max(1, n_tail // 2):
                    tail_mid_pt = next_tp.copy()
                if ti == n_tail:
                    tail_tip_pt = next_tp.copy()
                cur_tp = next_tp

        # ------------------------------------------------------------------
        # 7. Canonical 3D anatomical keypoints (aligned with CalMS7 + tail)
        # ------------------------------------------------------------------
        hip_idx = int(round(0.28 * (n_torso - 1)))
        hip_c = spine_pts[hip_idx]
        hip_f = spine_frames[hip_idx]
        hip_hw = self.BASE_TORSO_HALF_W * 1.15 * width_s
        nose_pt = (
            head_root + head_frame[:, 2] * (1.06 * head_len) - head_frame[:, 1] * 0.03
        )
        keypoints_3d: Dict[str, np.ndarray] = {
            "nose": nose_pt,
            "left_ear": ear_centers["left_ear"],
            "right_ear": ear_centers["right_ear"],
            "neck": neck_pts[1],
            "spine_mid": spine_pts[n_torso // 2],
            "left_hip": hip_c + hip_f[:, 0] * hip_hw,
            "right_hip": hip_c - hip_f[:, 0] * hip_hw,
            "tail_base": tail_root,
            "tail_mid": tail_mid_pt,
            "tail_tip": tail_tip_pt,
        }

        # Apply optional body roll around anterior Z axis
        if abs(pose.roll_deg) > 1e-4:
            r_roll = _rot_z(math.radians(float(pose.roll_deg)))
            for prim in primitives:
                prim.center = r_roll @ prim.center
                prim.axes = r_roll @ prim.axes
            for k in list(keypoints_3d.keys()):
                keypoints_3d[k] = r_roll @ keypoints_3d[k]

        return primitives, keypoints_3d

    @staticmethod
    def _camera_basis(
        elevation_deg: float,
        azimuth_deg: float,
        yaw_deg: float,
    ) -> np.ndarray:
        """Build 3x3 camera projection matrix ``R_cam`` with rows ``[u_right, v_down, w_depth]``."""
        el = math.radians(float(np.clip(elevation_deg, -90.0, 90.0)))
        az = math.radians(float(azimuth_deg))
        yaw = math.radians(float(yaw_deg))

        # Base camera basis for elevation el in [-90, 90]:
        # el=90 (top):    u=(0,0,1), v=(-1,0,0), w=(0,1,0)
        # el=0  (side):   u=(0,0,1), v=(0,-1,0), w=(-1,0,0)
        # el=-90(bottom): u=(0,0,1), v=(1,0,0),  w=(0,-1,0)
        r_base = np.array(
            [
                [0.0, 0.0, 1.0],
                [-math.sin(el), -math.cos(el), 0.0],
                [-math.cos(el), math.sin(el), 0.0],
            ],
            dtype=np.float64,
        )
        # Optional turntable azimuth around mouse dorsal +Y axis
        if abs(az) > 1e-6:
            r_base = r_base @ _rot_y(az)

        # In oblique/side views (|el| < 70 deg), gravity keeps dorsal +Y pointing upward
        # in the image: turning a mouse from facing right (+x) to facing left (-x) is a
        # 180-deg turntable azimuth around vertical +Y, NOT an upside-down 2D camera roll.
        in_plane_yaw = yaw
        if abs(float(elevation_deg)) < 70.0 and math.cos(yaw) < 0.0:
            r_base = r_base @ _rot_y(math.pi)
            in_plane_yaw = ((yaw - math.pi + math.pi) % (2.0 * math.pi)) - math.pi

        # In-plane 2D image rotation so mouse heading aligns to yaw_deg
        cy, sy = math.cos(in_plane_yaw), math.sin(in_plane_yaw)
        r_2d = np.array(
            [
                [cy, -sy, 0.0],
                [sy, cy, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return r_2d @ r_base

    def render(
        self,
        pose: Mouse3DPose,
        *,
        image_size: Tuple[int, int] = (96, 96),
        granularity: str = "semantic",
        compute_sdf: bool = True,
        compute_probs: bool = True,
    ) -> RenderedMouseAtlas:
        """Render the articulated 3D mouse model to a 2D atlas with exact part labels."""
        H, W = int(image_size[0]), int(image_size[1])
        primitives, keypoints_3d = self.build_primitives(pose)
        r_cam = self._camera_basis(pose.elevation_deg, pose.azimuth_deg, pose.yaw_deg)

        # World-to-pixel isotropic scaling: 1.0 body unit ~ 0.36 * min(H, W) at scale=1.0
        px_per_unit = float(min(H, W)) * 0.36 * float(max(0.15, pose.scale))
        cx_img = 0.5 * (W - 1) + 0.5 * float(pose.tx) * float(W)
        cy_img = 0.5 * (H - 1) + 0.5 * float(pose.ty) * float(H)

        # Project all 3D primitives into camera space and sort back-to-front (Painter's Z-order).
        projected: List[
            Tuple[float, float, float, float, float, float, int, float]
        ] = []
        depths_raw: List[float] = []
        for prim in primitives:
            p_cam = r_cam @ prim.center
            # 3D covariance in camera space: Sigma_cam = R_cam * A * diag(r^2) * A^T * R_cam^T
            ra = (r_cam @ prim.axes) * prim.radii[None, :]
            sig_2d = ra[:2, :] @ ra[:2, :].T
            # Analytical 2x2 symmetric eigen-decomposition for exact projected ellipse axes.
            a11 = float(sig_2d[0, 0])
            a22 = float(sig_2d[1, 1])
            a12 = float(sig_2d[0, 1])
            tr = a11 + a22
            disc = math.sqrt(max(0.0, (a11 - a22) * (a11 - a22) + 4.0 * a12 * a12))
            lam1 = max(1e-8, 0.5 * (tr + disc))
            lam2 = max(1e-8, 0.5 * (tr - disc))
            angle_rad = 0.5 * math.atan2(2.0 * a12, a11 - a22)
            r_major_px = max(1.0, math.sqrt(lam1) * px_per_unit)
            r_minor_px = max(1.0, math.sqrt(lam2) * px_per_unit)
            u_px = cx_img + float(p_cam[0]) * px_per_unit
            v_px = cy_img + float(p_cam[1]) * px_per_unit
            z_depth = float(p_cam[2]) + float(prim.priority)
            depths_raw.append(z_depth)
            projected.append(
                (
                    z_depth,
                    u_px,
                    v_px,
                    r_major_px,
                    r_minor_px,
                    math.degrees(angle_rad),
                    int(prim.fine_id),
                    float(p_cam[2]),
                )
            )

        projected.sort(key=lambda item: item[0])  # Back-to-front painter's order
        z_min = min(depths_raw) if depths_raw else -1.0
        z_max = max(depths_raw) if depths_raw else 1.0
        z_span = max(1e-4, z_max - z_min)

        fine_map = np.zeros((H, W), dtype=np.uint8)
        depth_map = np.zeros((H, W), dtype=np.float32)

        for _z_sort, u_px, v_px, r_maj, r_min, ang_deg, fid, z_raw in projected:
            center_i = (int(round(u_px)), int(round(v_px)))
            axes_i = (max(1, int(round(r_maj))), max(1, int(round(r_min))))
            cv2.ellipse(
                fine_map,
                center_i,
                axes_i,
                float(ang_deg),
                0.0,
                360.0,
                int(fid),
                thickness=-1,
                lineType=cv2.LINE_8,
            )
            z_norm = float(np.clip((z_raw - z_min) / z_span, 0.05, 1.0))
            cv2.ellipse(
                depth_map,
                center_i,
                axes_i,
                float(ang_deg),
                0.0,
                360.0,
                z_norm,
                thickness=-1,
                lineType=cv2.LINE_8,
            )

        binary_mask = fine_map > 0
        part_map, part_names = remap_fine_part_map(fine_map, granularity=granularity)

        # Soft dome-shaped surface shading (useful for both GUI preview & synthetic training)
        if np.any(binary_mask):
            edt = cv2.distanceTransform(binary_mask.astype(np.uint8), cv2.DIST_L2, 5)
            edt_norm = edt / max(1.0, float(edt.max()))
            shading_map = np.where(
                binary_mask,
                np.clip(0.32 + 0.43 * depth_map + 0.25 * np.sqrt(edt_norm), 0.0, 1.0),
                0.0,
            ).astype(np.float32)
        else:
            shading_map = np.zeros((H, W), dtype=np.float32)

        sdf_map = (
            compute_normalized_sdf(binary_mask)
            if compute_sdf
            else np.zeros((H, W), dtype=np.float32)
        )

        k_parts = len(part_names)
        if compute_probs and k_parts > 0:
            probs = np.zeros((k_parts, H, W), dtype=np.float32)
            for idx in range(k_parts):
                raw_p = (part_map == (idx + 1)).astype(np.float32)
                probs[idx] = cv2.GaussianBlur(raw_p, (0, 0), sigmaX=0.85, sigmaY=0.85)
            probs[:, ~binary_mask] = 0.0
            denom = np.sum(probs, axis=0, keepdims=True)
            probs = np.where(denom > 1e-6, probs / np.maximum(denom, 1e-6), 0.0).astype(
                np.float32
            )
        else:
            probs = np.zeros((k_parts, H, W), dtype=np.float32)

        keypoints_2d: Dict[str, Tuple[float, float]] = {}
        for kname, pt3 in keypoints_3d.items():
            p_cam = r_cam @ pt3
            keypoints_2d[kname] = (
                float(cx_img + float(p_cam[0]) * px_per_unit),
                float(cy_img + float(p_cam[1]) * px_per_unit),
            )

        return RenderedMouseAtlas(
            pose=pose,
            granularity=str(granularity),
            part_names=part_names,
            binary_mask=binary_mask,
            fine_part_map=fine_map,
            part_map=part_map,
            part_probs=probs,
            depth_map=depth_map,
            shading_map=shading_map,
            sdf_map=sdf_map,
            keypoints_2d=keypoints_2d,
        )

    def sample_random_training_example(
        self,
        rng: np.random.Generator,
        *,
        image_size: Tuple[int, int] = (64, 64),
        granularity: str = "semantic",
        camera_view: str = "auto",
        include_tail_prob: float = 0.80,
    ) -> Tuple[RenderedMouseAtlas, np.ndarray]:
        """Sample a diverse articulated 3D mouse mask + synthetic RGB appearance crop.

        Covers straight locomotion, C/U-turns, coiled grooming, rearing/hunching,
        multi-strain coat albedos (C57BL/6 dark, BALB/c albino, agouti brown, hairless),
        and realistic Cutie mask edge perturbations (jitter, slight holes/blobs, tail drop).
        """
        view = str(camera_view or "auto").strip().lower()
        if view == "auto":
            # Weighted toward top-down / oblique lab assays while covering side & bottom.
            choice = float(rng.random())
            if choice < 0.54:
                elev = float(rng.uniform(72.0, 90.0))
            elif choice < 0.84:
                elev = float(rng.uniform(24.0, 68.0))
            elif choice < 0.92:
                elev = float(rng.uniform(-12.0, 18.0))
            else:
                elev = float(rng.uniform(-90.0, -70.0))
        else:
            base_el = CAMERA_VIEW_ELEVATION_DEG.get(view, 90.0)
            elev = float(np.clip(base_el + rng.uniform(-14.0, 14.0), -90.0, 90.0))

        is_rearing_or_huddled = bool(rng.random() < 0.26)
        if is_rearing_or_huddled:
            has_tail = bool(rng.random() < 0.18)
            body_elong = float(rng.uniform(0.48, 0.88))
            body_width = float(rng.uniform(0.96, 1.32))
            body_pitch = float(rng.uniform(20.0, 72.0))
            spine_arch = float(rng.uniform(0.18, 0.78))
            head_pitch = float(rng.uniform(-0.15, 0.62))
            tail_len = float(rng.uniform(0.15, 0.55)) if has_tail else 0.0
        else:
            has_tail = bool(rng.random() < float(include_tail_prob))
            body_elong = float(rng.uniform(0.72, 1.28))
            body_width = float(rng.uniform(0.80, 1.24))
            body_pitch = float(rng.uniform(-5.0, 14.0))
            spine_arch = float(rng.uniform(-0.20, 0.65))
            head_pitch = float(rng.uniform(-0.45, 0.55))
            tail_len = float(rng.uniform(0.25, 1.15)) if has_tail else 0.0

        pose = Mouse3DPose(
            yaw_deg=float(rng.uniform(-180.0, 180.0)),
            elevation_deg=elev,
            azimuth_deg=float(rng.uniform(-22.0, 22.0)) if abs(elev) < 75.0 else 0.0,
            roll_deg=float(rng.uniform(-12.0, 12.0)),
            body_pitch_deg=body_pitch,
            spine_bend=float(rng.uniform(-1.35, 1.35)),
            spine_arch=spine_arch,
            head_yaw=float(rng.uniform(-0.85, 0.85)),
            head_pitch=head_pitch,
            tail_yaw=float(rng.uniform(-0.95, 0.95)),
            tail_curl=float(rng.uniform(-1.95, 1.95)),
            tail_length_ratio=tail_len,
            body_elongation=body_elong,
            body_width_scale=body_width,
            scale=float(rng.uniform(0.82, 1.22)),
            tx=float(rng.uniform(-0.08, 0.08)),
            ty=float(rng.uniform(-0.08, 0.08)),
            show_limbs=True,
        )
        rendered = self.render(
            pose,
            image_size=image_size,
            granularity=granularity,
            compute_sdf=True,
            compute_probs=False,
        )

        # Synthesize realistic multi-strain murine coat RGB shading on the crop.
        H, W = image_size
        bg_val = float(rng.uniform(135.0, 232.0))
        rgb = np.full((H, W, 3), bg_val, dtype=np.float32)

        coat_presets = (
            np.array([34.0, 34.0, 38.0], dtype=np.float32),  # C57BL/6 black
            np.array([224.0, 220.0, 214.0], dtype=np.float32),  # BALB/c white
            np.array([124.0, 102.0, 84.0], dtype=np.float32),  # agouti / brown
            np.array([175.0, 172.0, 168.0], dtype=np.float32),  # gray / hooded
        )
        base_coat = coat_presets[int(rng.integers(0, len(coat_presets)))].copy()
        base_coat *= float(rng.uniform(0.85, 1.15))
        skin_pink = np.array([208.0, 152.0, 156.0], dtype=np.float32) * float(
            rng.uniform(0.82, 1.10)
        )

        shade = rendered.shading_map[..., None]
        fg = rendered.binary_mask
        fine = rendered.fine_part_map
        rgb[fg] = base_coat[None, :] * (0.45 + 0.78 * shade[fg])

        # Pinkish ears / snout / tail dermal contrast (stronger on albino, subtle on C57)
        ear_snout = (fine == 2) | (fine == 3) | (fine == 4)
        tail_m = fine == 11
        pink_blend = 0.55 if float(base_coat.mean()) > 130.0 else 0.25
        if np.any(ear_snout):
            rgb[ear_snout] = (1.0 - pink_blend) * rgb[ear_snout] + pink_blend * (
                skin_pink[None, :] * (0.5 + 0.65 * shade[ear_snout])
            )
        if np.any(tail_m):
            rgb[tail_m] = (1.0 - 0.65 * pink_blend) * rgb[tail_m] + (
                0.65 * pink_blend
            ) * (skin_pink[None, :] * (0.55 + 0.55 * shade[tail_m]))

        noise = rng.normal(0.0, float(rng.uniform(2.0, 8.0)), size=(H, W, 3)).astype(
            np.float32
        )
        rgb_u8 = np.clip(rgb + noise, 0.0, 255.0).astype(np.uint8)
        return rendered, rgb_u8


def render_atlas_preview_rgb(
    rendered: RenderedMouseAtlas,
    *,
    background_rgb: Tuple[int, int, int] = (24, 27, 34),
) -> np.ndarray:
    """Render a color-coded shaded RGB preview image of a :class:`RenderedMouseAtlas`."""
    H, W = rendered.binary_mask.shape
    out = np.zeros((H, W, 3), dtype=np.uint8)
    out[:, :] = np.array(background_rgb, dtype=np.uint8)
    for idx, pname in enumerate(rendered.part_names, start=1):
        pm = rendered.part_map == idx
        if not np.any(pm):
            continue
        col = np.array(
            MOUSE_PART_COLORS_RGB.get(pname, (148, 163, 184)), dtype=np.float32
        )
        shade = 0.55 + 0.55 * rendered.shading_map[pm][:, None]
        out[pm] = np.clip(col[None, :] * shade, 0.0, 255.0).astype(np.uint8)
    return out


__all__ = [
    "ATLAS_GRANULARITY_SPECS",
    "ATLAS_KEYPOINT_NAMES",
    "CAMERA_VIEW_ELEVATION_DEG",
    "MOUSE_FINE_PART_NAMES",
    "MOUSE_PART_COLORS_RGB",
    "Mouse3DAtlas",
    "Mouse3DPose",
    "RenderedMouseAtlas",
    "SIM_FINE_ID_TO_NAME",
    "VALID_ATLAS_GRANULARITIES",
    "VALID_CAMERA_VIEWS",
    "compute_normalized_sdf",
    "remap_fine_part_map",
    "render_atlas_preview_rgb",
]
