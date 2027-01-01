"""Pure-CPU physics-grounded 3D digital twin renderers for MorphAtlas & Sim-to-Real.

Renders photorealistic textured RGB crops together with pixel-exact 11-part fine
anatomical masks, 5-part semantic masks, binary silhouettes, and projected 2D/3D
anatomical keypoints using pure NumPy + OpenCV (zero OpenGL / CGL / EGL dependency):

1. :class:`MuJoCoSkinnedMouseRenderer`: drives Annolid's bundled 26-DOF MuJoCo
   *Mus musculus* digital twin (``annolid/simulation/mouse_mujoco.py``) with the
   Blender-sculpted 6,202-vertex deformable skin (``mouse_body_skin.npz``), 9 macro
   organ meshes (ears, eyes, rhinarium, forepaws, hindpaws), articulated 3-segment
   tail, and 3 calibrated laboratory-strain fur textures (``agouti``, ``c57bl6``,
   ``balbc``) across all 6 closed-loop neuroscience assays and arbitrary viewpoints
   (``top``, ``oblique``, ``side``, ``ventral``).
2. :class:`RatV2SkinnedRenderer`: parses and skins Annolid's bundled 41-bone
   Long-Evans *Rattus norvegicus* digital twin (``rat_v2_skin.glb``; 14,754 verts,
   19,608 faces, embedded ``_PART_ID`` anatomical labels) across 3 coats
   (``black_hooded``, ``cinnamon``, ``gray``) and multiple viewpoints for zero-shot
   cross-species validation.

All ``mujoco`` imports are deferred so lean ``annolid[gui]`` installs remain unaffected.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from annolid.segmentation.mouse_3d_atlas import remap_fine_part_map
from annolid.simulation.mouse_mujoco import (
    MOUSE_STRAIN_PALETTES,
    MouseAgentSpec,
    compile_mouse_mj_model,
    default_bundled_mouse_mujoco_asset_dir,
    normalize_mouse_strain,
    resolve_mouse_handles,
)

# Canonical 11-part fine anatomical IDs (matches SIM_FINE_ID_TO_NAME):
# 1:head, 2:snout, 3:left_ear, 4:right_ear, 5:neck, 6:torso,
# 7:left_forelimb, 8:right_forelimb, 9:left_hindlimb, 10:right_hindlimb, 11:tail
_BONE_TO_FINE_ID: Dict[str, int] = {
    "pelvis": 6,
    "lumbar": 6,
    "thorax": 6,
    "neck": 5,
    "head": 1,
    "upper_arm_L": 7,
    "forearm_L": 7,
    "upper_arm_R": 8,
    "forearm_R": 8,
    "thigh_L": 9,
    "shank_L": 9,
    "thigh_R": 10,
    "shank_R": 10,
}

# Organ OBJ meshes -> (parent MuJoCo body, local offset, fine_id, palette_key, stride)
_ORGAN_MESH_SPECS: Tuple[
    Tuple[str, str, Tuple[float, float, float], int, str, int], ...
] = (
    ("ear_L", "ear_L", (0.0, 0.0, 0.0), 3, "ear_inner", 4),
    ("ear_R", "ear_R", (0.0, 0.0, 0.0), 4, "ear_inner", 4),
    ("eye_L", "head", (0.0, 0.0, 0.0), 1, "eye", 4),
    ("eye_R", "head", (0.0, 0.0, 0.0), 1, "eye", 4),
    ("rhinarium", "head", (0.0, 0.0, 0.0), 2, "nose", 6),
    ("forepaw_L", "forearm_L", (0.0025, 0.0, -0.0095), 7, "paw", 4),
    ("forepaw_R", "forearm_R", (0.0025, 0.0, -0.0095), 8, "paw", 4),
    ("hindpaw_L", "shank_L", (0.0035, 0.0, -0.0100), 9, "paw", 4),
    ("hindpaw_R", "shank_R", (0.0035, 0.0, -0.0100), 10, "paw", 4),
)

# Tail capsule definitions matching annolid/simulation/mouse_mujoco.py
_TAIL_SEGMENTS: Tuple[
    Tuple[str, Tuple[float, float, float], Tuple[float, float, float], float, float],
    ...,
] = (
    ("tail_1", (0.0, 0.0, 0.0), (-0.022, 0.0, -0.0045), 0.0026, 0.0021),
    ("tail_2", (0.0, 0.0, 0.0), (-0.024, 0.0, -0.0020), 0.0021, 0.0016),
    ("tail_3", (0.0, 0.0, 0.0), (-0.036, 0.0, -0.0005), 0.0016, 0.0009),
)

_RAT_COAT_PALETTES: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "black_hooded": {
        "head": (0.14, 0.14, 0.16),
        "body": (0.86, 0.84, 0.81),
        "stripe": (0.16, 0.16, 0.18),
        "skin": (0.78, 0.56, 0.55),
    },
    "cinnamon": {
        "head": (0.48, 0.31, 0.21),
        "body": (0.56, 0.39, 0.27),
        "stripe": (0.42, 0.26, 0.17),
        "skin": (0.80, 0.59, 0.57),
    },
    "gray": {
        "head": (0.42, 0.43, 0.45),
        "body": (0.52, 0.53, 0.55),
        "stripe": (0.36, 0.37, 0.39),
        "skin": (0.74, 0.56, 0.56),
    },
}


@dataclass(slots=True)
class RenderedDigitalTwinCrop:
    """Pixel-exact RGB + anatomical mask + keypoint output from a 3D digital twin."""

    rgb: np.ndarray  # (H, W, 3) uint8
    binary_mask: np.ndarray  # (H, W) bool
    fine_part_map: np.ndarray  # (H, W) uint8 in 0..11
    semantic_part_map: np.ndarray  # (H, W) uint8 in 0..5
    keypoints_2d: Dict[str, Tuple[float, float]]
    keypoints_3d: Dict[str, Tuple[float, float, float]]
    camera_view: str
    strain: str
    species: str
    scenario: str
    behavior_state: str = ""
    metadata: Dict[str, Any] | None = None


def _load_obj_mesh(path: Path, face_stride: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Load triangulated vertex/face arrays from a Wavefront OBJ file."""
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                toks = line.split()[1:]
                if len(toks) >= 3:
                    n_verts = len(verts)
                    idx: List[int] = []
                    for t in toks:
                        raw_i = int(t.split("/")[0])
                        resolved_i = raw_i - 1 if raw_i > 0 else n_verts + raw_i
                        idx.append(resolved_i)
                    for j in range(1, len(idx) - 1):
                        faces.append((idx[0], idx[j], idx[j + 1]))
    v_arr = np.asarray(verts, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    if face_stride > 1 and f_arr.shape[0] > 400:
        f_arr = f_arr[:: int(face_stride)]
    return v_arr, f_arr


def _build_tapered_tube_mesh(
    p0: Sequence[float],
    p1: Sequence[float],
    r0: float,
    r1: float,
    n_seg: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a closed tapered 3D cylinder mesh between ``p0`` and ``p1``."""
    a = np.asarray(p0, dtype=np.float32)
    b = np.asarray(p1, dtype=np.float32)
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    u = axis / length
    ref = (
        np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if abs(float(u[2])) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    )
    e1 = np.cross(u, ref)
    e1 = e1 / max(1e-6, float(np.linalg.norm(e1)))
    e2 = np.cross(u, e1)

    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False, dtype=np.float32)
    ca = np.cos(angles)[:, None]
    sa = np.sin(angles)[:, None]
    ring0 = a[None, :] + float(r0) * (ca * e1[None, :] + sa * e2[None, :])
    ring1 = b[None, :] + float(r1) * (ca * e1[None, :] + sa * e2[None, :])
    verts = np.concatenate([ring0, ring1, a[None, :], b[None, :]], axis=0)
    c0_idx = 2 * n_seg
    c1_idx = 2 * n_seg + 1
    faces: List[Tuple[int, int, int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        faces.append((i, j, n_seg + j))
        faces.append((i, n_seg + j, n_seg + i))
        faces.append((c0_idx, j, i))
        faces.append((c1_idx, n_seg + i, n_seg + j))
    return verts.astype(np.float32), np.asarray(faces, dtype=np.int32)


def _camera_basis_world(
    elevation_deg: float,
    azimuth_deg: float,
    roll_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal ``(right, down, cam_dir)`` vectors in Z-up world space.

    ``cam_dir`` points from the target toward the camera:
    - ``elevation_deg = +90`` -> top-down dorsal camera looking toward ``-Z``
    - ``elevation_deg = -90`` -> bottom-up ventral glass-floor camera looking toward ``+Z``
    - ``elevation_deg = 35..50`` -> oblique elevated laboratory camera
    - ``elevation_deg = 0`` -> horizontal side camera
    """
    el = math.radians(float(elevation_deg))
    az = math.radians(float(azimuth_deg))
    cam_dir = np.array(
        [
            math.cos(el) * math.cos(az),
            math.cos(el) * math.sin(az),
            math.sin(el),
        ],
        dtype=np.float64,
    )
    cam_dir /= max(1e-9, float(np.linalg.norm(cam_dir)))

    if abs(abs(float(elevation_deg)) - 90.0) < 2.0:
        # Pure top-down or bottom-up: right-handed basis matching general branch
        right = np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float64)
        down = -np.cross(cam_dir, right)
    else:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(world_up, cam_dir)
        rn = float(np.linalg.norm(right))
        if rn < 1e-6:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            right /= rn
        up_cam = np.cross(cam_dir, right)
        down = -up_cam

    if abs(float(roll_deg)) > 1e-4:
        rr = math.radians(float(roll_deg))
        cr, sr = math.cos(rr), math.sin(rr)
        r2 = cr * right + sr * down
        d2 = -sr * right + cr * down
        right, down = r2, d2
    return right, down, cam_dir


def _make_bedding_background(
    image_size: Tuple[int, int],
    *,
    camera_view: str,
    strain: str,
    rng: np.random.Generator,
    ir_mode: bool = False,
) -> np.ndarray:
    """Synthesize realistic laboratory arena floor / wood-shaving / glass background."""
    H, W = int(image_size[0]), int(image_size[1])
    if camera_view == "bottom":
        base = float(rng.uniform(30.0, 72.0))
        bg = np.full((H, W, 3), base, dtype=np.float32)
        tint = np.array([0.92, 0.98, 1.06], dtype=np.float32)
        bg = bg * tint[None, None, :]
    elif strain == "balbc" and float(rng.random()) < 0.45:
        # Realistic bright bedding challenge (as in Caltech MARS / Golden Lab WhiteMice)
        base = float(rng.uniform(168.0, 226.0))
        bg = np.full((H, W, 3), base, dtype=np.float32)
        bg *= rng.uniform(0.95, 1.03, size=(1, 1, 3)).astype(np.float32)
    else:
        base = float(rng.uniform(105.0, 212.0))
        bg = np.full((H, W, 3), base, dtype=np.float32)
        bg *= rng.uniform(0.92, 1.06, size=(1, 1, 3)).astype(np.float32)

    # Subtle low-frequency illumination vignette + fine bedding speckle
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx / max(1.0, W - 1.0)) - 0.5) ** 2 + ((yy / max(1.0, H - 1.0)) - 0.5) ** 2
    vig = 1.0 - float(rng.uniform(0.05, 0.24)) * r2
    bg *= vig[:, :, None]

    # Multi-scale bedding texture
    coarse_h, coarse_w = max(8, H // 8), max(8, W // 8)
    speckle = rng.normal(0.0, float(rng.uniform(3.0, 12.0)), size=(coarse_h, coarse_w))
    speckle_up = cv2.resize(
        speckle.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR
    )
    fine_noise = rng.normal(0.0, float(rng.uniform(1.5, 5.5)), size=(H, W)).astype(
        np.float32
    )
    bg = bg + (speckle_up + fine_noise)[:, :, None]

    if ir_mode:
        gray = 0.299 * bg[:, :, 0] + 0.587 * bg[:, :, 1] + 0.114 * bg[:, :, 2]
        bg = np.repeat(gray[:, :, None], 3, axis=2)
    return np.clip(bg, 0.0, 255.0).astype(np.uint8)


def _rasterize_colored_triangles(
    verts_world: np.ndarray,
    faces: np.ndarray,
    face_rgb: np.ndarray,
    face_fine_id: np.ndarray,
    *,
    right: np.ndarray,
    down: np.ndarray,
    cam_dir: np.ndarray,
    center_world: np.ndarray,
    px_per_m: float,
    image_size: Tuple[int, int],
    bg_rgb: np.ndarray,
    light_dir: Optional[np.ndarray] = None,
    cull_backfaces: bool = False,
    contact_shadow: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast Painter's Z-sorted triangle rasterizer producing RGB + pixel-exact part IDs."""
    H, W = int(image_size[0]), int(image_size[1])
    rgb_out = bg_rgb.copy()
    fine_out = np.zeros((H, W), dtype=np.uint8)
    if faces.shape[0] == 0 or verts_world.shape[0] == 0:
        return rgb_out, np.zeros((H, W), dtype=bool), fine_out

    rel = verts_world.astype(np.float64) - center_world[None, :]
    x_cam = rel @ right
    y_cam = rel @ down
    z_cam = rel @ cam_dir  # larger z_cam = closer to camera

    u_px = 0.5 * (W - 1) + x_cam * float(px_per_m)
    v_px = 0.5 * (H - 1) + y_cam * float(px_per_m)

    f0 = faces[:, 0]
    f1 = faces[:, 1]
    f2 = faces[:, 2]

    # Triangle depth & surface normal shading in world space
    v0 = verts_world[f0]
    v1 = verts_world[f1]
    v2 = verts_world[f2]
    e1 = v1 - v0
    e2 = v2 - v0
    normals = np.cross(e1, e2)
    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(n_len, 1e-9)

    # Soft key + fill lighting oriented near the viewing direction
    if light_dir is None:
        ldir = cam_dir * 0.72 + np.array([0.28, -0.22, 0.55], dtype=np.float64)
        ldir = ldir / max(1e-9, float(np.linalg.norm(ldir)))
    else:
        ldir = np.asarray(light_dir, dtype=np.float64)
        ldir = ldir / max(1e-9, float(np.linalg.norm(ldir)))

    ndotl = np.abs(normals @ ldir)
    view_dot = np.abs(normals @ cam_dir)
    shade = np.clip(0.36 + 0.52 * ndotl + 0.16 * view_dot, 0.25, 1.15).astype(
        np.float32
    )

    tri_z = (z_cam[f0] + z_cam[f1] + z_cam[f2]) / 3.0
    # Optional tiny priority nudge so ears/rhinarium/tail don't z-fight with skull skin
    part_bias = np.where(
        (face_fine_id == 2) | (face_fine_id == 3) | (face_fine_id == 4),
        0.0008,
        0.0,
    )
    sort_key = tri_z + part_bias

    # Filter out-of-frame or degenerate triangles
    pts = np.stack(
        [
            np.stack([u_px[f0], v_px[f0]], axis=-1),
            np.stack([u_px[f1], v_px[f1]], axis=-1),
            np.stack([u_px[f2], v_px[f2]], axis=-1),
        ],
        axis=1,
    )  # (F, 3, 2)
    tri_min_x = pts[:, :, 0].min(axis=1)
    tri_max_x = pts[:, :, 0].max(axis=1)
    tri_min_y = pts[:, :, 1].min(axis=1)
    tri_max_y = pts[:, :, 1].max(axis=1)
    in_view = (
        (tri_max_x >= 0.0)
        & (tri_min_x < float(W))
        & (tri_max_y >= 0.0)
        & (tri_min_y < float(H))
    )
    if cull_backfaces:
        in_view = in_view & ((normals @ cam_dir) >= -0.05)

    valid_idx = np.flatnonzero(in_view)
    if valid_idx.size == 0:
        return rgb_out, np.zeros((H, W), dtype=bool), fine_out

    order = valid_idx[np.argsort(sort_key[valid_idx])]  # back-to-front Painter's order
    shaded_rgb = np.clip(face_rgb[order] * shade[order, None], 0.0, 255.0).astype(
        np.uint8
    )
    pts_i = np.rint(pts[order]).astype(np.int32)
    fids = face_fine_id[order].astype(np.uint8)

    # First pass for soft floor contact shadow (offset slightly away from key light)
    if contact_shadow:
        shadow_mask = np.zeros((H, W), dtype=np.uint8)
        sh_pts = pts_i.copy()
        sh_pts[:, :, 0] += 3
        sh_pts[:, :, 1] += 3
        for p_tri in sh_pts[::3]:
            cv2.fillConvexPoly(shadow_mask, p_tri, 255, lineType=cv2.LINE_8)
        sh_blur = cv2.GaussianBlur(
            shadow_mask.astype(np.float32) / 255.0, (0, 0), sigmaX=4.0, sigmaY=4.0
        )
        rgb_out = np.clip(
            rgb_out.astype(np.float32) * (1.0 - 0.24 * sh_blur[:, :, None]), 0.0, 255.0
        ).astype(np.uint8)

    # Painter's back-to-front fill (exact alignment between RGB and fine part IDs!)
    for p_tri, col, fid in zip(pts_i, shaded_rgb, fids):
        c_tup = (int(col[0]), int(col[1]), int(col[2]))
        cv2.fillConvexPoly(rgb_out, p_tri, c_tup, lineType=cv2.LINE_8)
        cv2.fillConvexPoly(fine_out, p_tri, int(fid), lineType=cv2.LINE_8)

    # Seal any rare 1-pixel integer-vertex seam inside solid foreground via nearest-part Voronoi
    fg_raw = fine_out > 0
    if np.any(fg_raw):
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_closed = cv2.morphologyEx(fg_raw.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
        pinholes = fg_closed & (~fg_raw)
        if np.any(pinholes):
            inv_f = (~fg_raw).astype(np.uint8)
            _d, near_f = cv2.distanceTransformWithLabels(
                inv_f, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
            )
            pys, pxs = np.nonzero(fg_raw)
            if pys.size > 0:
                idx_n = np.clip(near_f[pinholes] - 1, 0, pys.size - 1)
                fine_out[pinholes] = fine_out[pys[idx_n], pxs[idx_n]]
                rgb_out[pinholes] = rgb_out[pys[idx_n], pxs[idx_n]]

    return rgb_out, fine_out > 0, fine_out


class MuJoCoSkinnedMouseRenderer:
    """Pure-CPU renderer for Annolid's 26-DOF MuJoCo + Blender Mouse Digital Twin."""

    def __init__(self, asset_dir: Optional[str | Path] = None) -> None:
        resolved = (
            Path(asset_dir).expanduser().resolve()
            if asset_dir is not None
            else default_bundled_mouse_mujoco_asset_dir()
        )
        if resolved is None or not (resolved / "mouse_body_skin.npz").is_file():
            raise FileNotFoundError(
                "Bundled mouse_mujoco assets (mouse_body_skin.npz) not found."
            )
        self.asset_dir = resolved

        with np.load(str(resolved / "mouse_body_skin.npz"), allow_pickle=False) as npz:
            self.skin_verts = np.asarray(npz["verts"], dtype=np.float32)
            self.skin_uv = np.asarray(npz["texcoords"], dtype=np.float32)
            self.skin_faces = np.asarray(npz["faces"], dtype=np.int32)
            self.skin_body_names = [str(b) for b in npz["body_names"]]
            self.skin_bind_pos = np.asarray(npz["bind_pos"], dtype=np.float32)
            self.skin_weights = np.asarray(npz["weights"], dtype=np.float32)

        # Assign per-face canonical 11-part fine IDs from dominant bone + head/snout split
        top_bone = np.argmax(self.skin_weights, axis=1)
        vert_fid = np.empty(self.skin_verts.shape[0], dtype=np.uint8)
        for bi, bname in enumerate(self.skin_body_names):
            vert_fid[top_bone == bi] = int(_BONE_TO_FINE_ID.get(bname, 6))
        # Anterior muzzle split right at the eye-to-muzzle bridge (x >= 0.0620 in bind pose)
        head_idx = self.skin_body_names.index("head")
        muzzle_sel = (top_bone == head_idx) & (self.skin_verts[:, 0] >= 0.0620)
        vert_fid[muzzle_sel] = 2  # snout
        # Majority / anterior-priority per-face label
        f_vids = vert_fid[self.skin_faces]  # (F, 3)
        face_fid = f_vids[:, 0].copy()
        # Preserve snout/head/limb boundaries cleanly
        for priority_id in (2, 1, 7, 8, 9, 10, 5):
            has_p = np.sum(f_vids == priority_id, axis=1) >= 2
            face_fid[has_p] = priority_id
        self.skin_face_fid = face_fid

        # Precompute per-face UV centers for fast fur texture lookup
        self.skin_face_uv = self.skin_uv[self.skin_faces].mean(axis=1)  # (F, 2)

        # Load strain fur textures (512x512 RGB)
        self.fur_textures: Dict[str, np.ndarray] = {}
        for strain in ("agouti", "c57bl6", "balbc"):
            tpath = resolved / f"mouse_fur_{strain}.png"
            if tpath.is_file():
                bgr = cv2.imread(str(tpath), cv2.IMREAD_COLOR)
                if bgr is not None:
                    self.fur_textures[strain] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Load the 9 Blender-sculpted macro organ meshes
        self.organ_meshes: List[
            Tuple[str, str, np.ndarray, int, str, np.ndarray, np.ndarray]
        ] = []
        for key, body_name, offset, fid, pal_key, stride in _ORGAN_MESH_SPECS:
            opath = resolved / f"mouse_{key}.obj"
            if not opath.is_file():
                continue
            ov, of = _load_obj_mesh(opath, face_stride=stride)
            if ov.shape[0] > 0 and of.shape[0] > 0:
                self.organ_meshes.append(
                    (
                        key,
                        body_name,
                        np.asarray(offset, dtype=np.float32),
                        int(fid),
                        pal_key,
                        ov,
                        of,
                    )
                )

        # Precompute 3 articulated tail segment tube meshes in their local body frames
        self.tail_meshes: List[Tuple[str, np.ndarray, np.ndarray]] = []
        for bname, p0, p1, r0, r1 in _TAIL_SEGMENTS:
            tv, tf = _build_tapered_tube_mesh(p0, p1, r0, r1, n_seg=8)
            self.tail_meshes.append((bname, tv, tf))

        # Bounded per-MjModel identity cache (holds strong ref to <=8 models so CPython
        # cannot recycle id(model) while cached, preventing stale body/site ID aliasing).
        self._model_cache: OrderedDict[
            Tuple[int, int, int, int, int], Dict[str, Any]
        ] = OrderedDict()

    def _get_model_cache_entry(self, model: Any) -> Dict[str, Any]:
        key = (
            id(model),
            int(getattr(model, "nbody", 0)),
            int(getattr(model, "nsite", 0)),
            int(getattr(model, "ngeom", 0)),
            int(getattr(model, "nq", 0)),
        )
        entry = self._model_cache.get(key)
        if entry is not None and entry["model"] is model:
            self._model_cache.move_to_end(key)
            return entry
        entry = {"model": model, "body_ids": {}, "handles": {}}
        self._model_cache[key] = entry
        while len(self._model_cache) > 8:
            self._model_cache.popitem(last=False)
        return entry

    def _get_body_ids(self, model: Any, agent_prefix: str) -> Dict[str, int]:
        import mujoco

        entry = self._get_model_cache_entry(model)
        p_key = str(agent_prefix)
        cached = entry["body_ids"].get(p_key)
        if cached is not None:
            return cached
        names = set(self.skin_body_names)
        names.update(spec[1] for spec in self.organ_meshes)
        names.update(spec[0] for spec in self.tail_meshes)
        mapping = {
            bn: int(
                mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_BODY, f"{agent_prefix}{bn}"
                )
            )
            for bn in names
        }
        entry["body_ids"][p_key] = mapping
        return mapping

    def _sample_skin_face_rgb(self, strain: str) -> np.ndarray:
        """Sample RGB base color per skin face from the calibrated strain fur texture."""
        st = normalize_mouse_strain(strain)
        tex = self.fur_textures.get(st)
        if tex is not None:
            th, tw = tex.shape[:2]
            u = np.clip(self.skin_face_uv[:, 0] % 1.0, 0.0, 0.9999)
            v = np.clip(1.0 - (self.skin_face_uv[:, 1] % 1.0), 0.0, 0.9999)
            xi = np.clip((u * (tw - 1)).astype(np.int32), 0, tw - 1)
            yi = np.clip((v * (th - 1)).astype(np.int32), 0, th - 1)
            return tex[yi, xi].astype(np.float32)
        pal = MOUSE_STRAIN_PALETTES[st]
        col = np.array(pal["coat_dorsal"][:3], dtype=np.float32) * 255.0
        return np.repeat(col[None, :], self.skin_faces.shape[0], axis=0)

    def render_mujoco_agent(
        self,
        model: Any,
        data: Any,
        *,
        agent_prefix: str = "",
        strain: str = "agouti",
        camera_view: str = "top",
        image_size: Tuple[int, int] = (224, 224),
        azimuth_deg: Optional[float] = None,
        elevation_deg: Optional[float] = None,
        roll_deg: float = 0.0,
        include_tail: bool = True,
        ir_mode: bool = False,
        wire_bars: bool = False,
        scenario: str = "mujoco_assay",
        behavior_state: str = "",
        morph_scale_xyz: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        episode_id: Optional[str] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> RenderedDigitalTwinCrop:
        """Render a single MuJoCo mouse state via exact LBS + macro organs on pure CPU."""
        gen = rng if rng is not None else np.random.default_rng(42)
        st = normalize_mouse_strain(strain)
        pal = MOUSE_STRAIN_PALETTES[st]
        body_ids = self._get_body_ids(model, agent_prefix)

        # 1. Exact MuJoCo LBS for the 6,202-vertex Blender-sculpted deformable body skin
        v_world = np.zeros_like(self.skin_verts, dtype=np.float64)
        for bi, bname in enumerate(self.skin_body_names):
            bid = body_ids.get(bname, -1)
            if bid < 0:
                continue
            w_col = self.skin_weights[:, bi]
            sel = w_col > 1e-5
            if not np.any(sel):
                continue
            xpos = np.asarray(data.xpos[bid], dtype=np.float64)
            xmat = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
            local = (
                self.skin_verts[sel].astype(np.float64)
                - self.skin_bind_pos[bi].astype(np.float64)[None, :]
            )
            posed = xpos[None, :] + local @ xmat.T
            v_world[sel] += w_col[sel, None].astype(np.float64) * posed

        all_verts: List[np.ndarray] = [v_world.astype(np.float32)]
        all_faces: List[np.ndarray] = [self.skin_faces.copy()]
        all_rgb: List[np.ndarray] = [self._sample_skin_face_rgb(st)]
        all_fid: List[np.ndarray] = [self.skin_face_fid.copy()]
        v_offset = int(v_world.shape[0])

        # 2. Transform the 9 Blender-sculpted macro organ meshes in their parent bodies
        for _key, bname, local_off, fid, pal_key, ov, of in self.organ_meshes:
            bid = body_ids.get(bname, -1)
            if bid < 0:
                continue
            xpos = np.asarray(data.xpos[bid], dtype=np.float64)
            xmat = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
            ov_w = xpos[None, :] + (ov.astype(np.float64) + local_off[None, :]) @ xmat.T
            all_verts.append(ov_w.astype(np.float32))
            all_faces.append(of + v_offset)
            col = np.array(pal[pal_key][:3], dtype=np.float32) * 255.0
            all_rgb.append(np.repeat(col[None, :], of.shape[0], axis=0))
            all_fid.append(np.full(of.shape[0], int(fid), dtype=np.uint8))
            v_offset += int(ov.shape[0])

        # 3. Articulated 3-segment tail (optional toggle to test full-tail vs tailless)
        if include_tail:
            tail_col = np.array(pal["tail"][:3], dtype=np.float32) * 255.0
            for bname, tv, tf in self.tail_meshes:
                bid = body_ids.get(bname, -1)
                if bid < 0:
                    continue
                xpos = np.asarray(data.xpos[bid], dtype=np.float64)
                xmat = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
                tv_w = xpos[None, :] + tv.astype(np.float64) @ xmat.T
                all_verts.append(tv_w.astype(np.float32))
                all_faces.append(tf + v_offset)
                all_rgb.append(np.repeat(tail_col[None, :], tf.shape[0], axis=0))
                all_fid.append(np.full(tf.shape[0], 11, dtype=np.uint8))
                v_offset += int(tv.shape[0])

        verts_cat = np.concatenate(all_verts, axis=0)
        faces_cat = np.concatenate(all_faces, axis=0)
        rgb_cat = np.concatenate(all_rgb, axis=0)
        fid_cat = np.concatenate(all_fid, axis=0)

        scale_vec = np.asarray(morph_scale_xyz, dtype=np.float64)
        has_morph_scale = bool(np.any(np.abs(scale_vec - 1.0) > 1e-4))
        pivot_w = 0.5 * (verts_cat.min(axis=0) + verts_cat.max(axis=0)).astype(
            np.float64
        )
        if has_morph_scale:
            verts_cat = (
                pivot_w[None, :]
                + (verts_cat.astype(np.float64) - pivot_w[None, :]) * scale_vec[None, :]
            ).astype(np.float32)

        # 4. Camera projection framed cleanly around the articulated mouse
        view_l = str(camera_view or "top").strip().lower()
        if elevation_deg is None:
            if view_l == "top":
                el = 90.0
            elif view_l == "bottom":
                el = -90.0
            elif view_l == "side":
                el = 6.0
            else:
                el = 38.0
        else:
            el = float(elevation_deg)
        az = (
            float(azimuth_deg)
            if azimuth_deg is not None
            else float(gen.uniform(-180.0, 180.0))
        )
        right, down, cam_dir = _camera_basis_world(el, az, roll_deg=roll_deg)

        center_w = 0.5 * (verts_cat.min(axis=0) + verts_cat.max(axis=0)).astype(
            np.float64
        )
        rel = verts_cat.astype(np.float64) - center_w[None, :]
        span_x = float(np.ptp(rel @ right))
        span_y = float(np.ptp(rel @ down))
        span_max = max(0.035, span_x, span_y)
        H, W = int(image_size[0]), int(image_size[1])
        px_per_m = (0.72 * float(min(H, W))) / span_max

        bg = _make_bedding_background(
            image_size, camera_view=view_l, strain=st, rng=gen, ir_mode=ir_mode
        )
        rgb_img, mask_b, fine_map = _rasterize_colored_triangles(
            verts_cat,
            faces_cat,
            rgb_cat,
            fid_cat,
            right=right,
            down=down,
            cam_dir=cam_dir,
            center_world=center_w,
            px_per_m=px_per_m,
            image_size=image_size,
            bg_rgb=bg,
            contact_shadow=(view_l != "bottom"),
        )

        # Optional infrared monochrome conversion
        if ir_mode:
            gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
            rgb_img = np.repeat(gray[:, :, None], 3, axis=2)

        # Optional cage wire-bar occlusion (cuts both RGB and binary mask cleanly!)
        if wire_bars and np.any(mask_b):
            ys_m, xs_m = np.nonzero(mask_b)
            cx_m = int(round(float(xs_m.mean())))
            bar_w = max(3, int(round(0.032 * W)))
            for offset_bar in (-int(0.18 * W), int(0.14 * W)):
                bx0 = max(0, cx_m + offset_bar - bar_w // 2)
                bx1 = min(W, bx0 + bar_w)
                rgb_img[:, bx0:bx1] = np.array([155, 158, 164], dtype=np.uint8)
                mask_b[:, bx0:bx1] = False
                fine_map[:, bx0:bx1] = 0

        sem_map, _ = remap_fine_part_map(fine_map, granularity="semantic")

        # 5. Project all 14 canonical MuJoCo 3D keypoint sites to exact 2D crop coords
        kps_2d: Dict[str, Tuple[float, float]] = {}
        kps_3d: Dict[str, Tuple[float, float, float]] = {}
        cache_entry = self._get_model_cache_entry(model)
        hkey = (str(agent_prefix), st)
        handles = cache_entry["handles"].get(hkey)
        if handles is None:
            handles = resolve_mouse_handles(
                model,
                MouseAgentSpec(name=agent_prefix.rstrip("_") or "mouse0", strain=st),
                multi_agent=bool(agent_prefix),
            )
            cache_entry["handles"][hkey] = handles
        for kname, sid in handles.keypoint_site_ids.items():
            p3 = np.asarray(data.site_xpos[sid], dtype=np.float64)
            if has_morph_scale:
                p3 = pivot_w + (p3 - pivot_w) * scale_vec
            kps_3d[kname] = (float(p3[0]), float(p3[1]), float(p3[2]))
            d3 = p3 - center_w
            u = 0.5 * (W - 1) + float(d3 @ right) * px_per_m
            v = 0.5 * (H - 1) + float(d3 @ down) * px_per_m
            kps_2d[kname] = (float(u), float(v))

        return RenderedDigitalTwinCrop(
            rgb=rgb_img,
            binary_mask=mask_b,
            fine_part_map=fine_map,
            semantic_part_map=sem_map,
            keypoints_2d=kps_2d,
            keypoints_3d=kps_3d,
            camera_view=view_l,
            strain=st,
            species="mouse",
            scenario=str(scenario),
            behavior_state=str(behavior_state),
            metadata={
                "include_tail": bool(include_tail),
                "ir_mode": bool(ir_mode),
                "episode_id": str(episode_id) if episode_id else str(scenario),
                "morph_scale_xyz": tuple(round(float(v), 4) for v in scale_vec),
            },
        )

    def generate_mujoco_physics_dataset(
        self,
        *,
        tasks: Sequence[str] = (
            "open_field",
            "novel_object",
            "foraging",
            "elevated_plus_maze",
            "t_maze",
            "social_dyad",
        ),
        strains: Sequence[str] = ("agouti", "c57bl6", "balbc"),
        camera_views: Sequence[str] = ("top", "oblique", "bottom"),
        frames_per_combo: int = 4,
        episodes_per_assay: int = 1,
        randomize_episodes: bool = False,
        morph_jitter: float = 0.0,
        image_size: Tuple[int, int] = (224, 224),
        include_tail_prob: float = 0.78,
        ir_prob: float = 0.15,
        wire_bar_prob: float = 0.08,
        seed: int = 42,
    ) -> List[RenderedDigitalTwinCrop]:
        """Step live closed-loop MuJoCo mouse assays on CPU and render multi-view crops."""
        import mujoco
        from annolid.simulation.mouse_mujoco import (
            MouseSpinalCPGController,
            extract_mouse_keypoints_3d,
            step_mice_physics,
        )
        from annolid.simulation.mouse_mujoco_tasks import (
            MouseBehaviorTaskConfig,
            _ElevatedPlusMazePolicy,
            _ForagingPolicy,
            _NovelObjectPolicy,
            _OpenFieldPolicy,
            _SocialDyadPolicy,
            _TMazePolicy,
            build_task_scene_spec,
            normalize_mouse_task,
        )

        rng = np.random.default_rng(int(seed))
        crops: List[RenderedDigitalTwinCrop] = []
        n_eps = max(1, int(episodes_per_assay))
        rand_ep = bool(randomize_episodes or n_eps > 1)

        for t_idx, task_name in enumerate(tasks):
            task = normalize_mouse_task(task_name)
            total_pick = max(
                1, int(frames_per_combo) * len(strains) * len(camera_views)
            )
            base_per_ep = total_pick // n_eps
            rem_per_ep = total_pick % n_eps
            cap_global = 0

            for ep_i in range(n_eps):
                n_pick_ep = max(1, base_per_ep + (1 if ep_i < rem_per_ep else 0))
                n_control_steps = 360
                ep_seed = int(seed) + 1009 * t_idx + 131 * ep_i
                sample_steps = np.linspace(18, n_control_steps - 10, n_pick_ep).astype(
                    int
                )
                sample_set = set(int(s) for s in sample_steps)

                tcfg = MouseBehaviorTaskConfig(
                    task=task,
                    strain=strains[0],
                    partner_strain=strains[-1],
                    duration_sec=float(n_control_steps) * 0.02,
                    seed=ep_seed,
                    mesh_dir=self.asset_dir,
                    randomize_episode=rand_ep,
                )
                agents, xml_str, task_ctx = build_task_scene_spec(tcfg)
                model = compile_mouse_mj_model(xml_str, agents)
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)

                multi = len(agents) > 1
                handles = [
                    resolve_mouse_handles(model, ag, multi_agent=multi) for ag in agents
                ]
                controllers = [
                    MouseSpinalCPGController(seed=ep_seed + 100 * t_idx + ai * 31)
                    for ai in range(len(agents))
                ]
                of_policy = (
                    _OpenFieldPolicy(task_ctx, tcfg.seed)
                    if task == "open_field"
                    else None
                )
                nor_policy = (
                    _NovelObjectPolicy(task_ctx, tcfg.seed)
                    if task == "novel_object"
                    else None
                )
                forage_policy = (
                    _ForagingPolicy(task_ctx) if task == "foraging" else None
                )
                epm_policy = (
                    _ElevatedPlusMazePolicy(task_ctx)
                    if task == "elevated_plus_maze"
                    else None
                )
                tmaze_policy = _TMazePolicy(task_ctx) if task == "t_maze" else None
                social_policy = (
                    _SocialDyadPolicy(task_ctx) if task == "social_dyad" else None
                )

                control_dt = 0.02
                captured_states: List[Tuple[np.ndarray, str, int]] = []
                for step_i in range(n_control_steps):
                    t_sec = step_i * control_dt
                    cur_poses = [
                        ctrl.read_pose(data, h) for ctrl, h in zip(controllers, handles)
                    ]
                    cur_kps = [extract_mouse_keypoints_3d(data, h) for h in handles]
                    if task == "open_field" and of_policy is not None:
                        cmd0, lbl0 = of_policy.step(cur_poses[0], t_sec, control_dt)
                        cmds, states = [cmd0], [lbl0]
                    elif task == "novel_object" and nor_policy is not None:
                        cmd0, lbl0 = nor_policy.step(cur_poses[0], t_sec, control_dt)
                        cmds, states = [cmd0], [lbl0]
                    elif task == "foraging" and forage_policy is not None:
                        cmd0, lbl0 = forage_policy.step(
                            cur_poses[0], t_sec, control_dt, model, data
                        )
                        cmds, states = [cmd0], [lbl0]
                    elif task == "elevated_plus_maze" and epm_policy is not None:
                        cmd0, lbl0 = epm_policy.step(cur_poses[0], t_sec, control_dt)
                        cmds, states = [cmd0], [lbl0]
                    elif task == "t_maze" and tmaze_policy is not None:
                        cmd0, lbl0 = tmaze_policy.step(
                            cur_poses[0], t_sec, control_dt, model, data
                        )
                        cmds, states = [cmd0], [lbl0]
                    elif social_policy is not None:
                        cmds, states = social_policy.step(
                            cur_poses, cur_kps, t_sec, control_dt
                        )
                    else:
                        raise ValueError(
                            f"Task {task!r} is not supported by generate_mujoco_physics_dataset; "
                            "supported atlas tasks: open_field, novel_object, foraging, "
                            "elevated_plus_maze, t_maze, social_dyad."
                        )
                    step_mice_physics(
                        model, data, controllers, handles, cmds, control_dt=control_dt
                    )
                    if step_i in sample_set:
                        ai = step_i % len(agents)
                        captured_states.append((data.qpos.copy(), str(states[ai]), ai))

                ep_scale = (
                    (
                        float(rng.uniform(1.0 - morph_jitter, 1.0 + morph_jitter)),
                        float(rng.uniform(1.0 - morph_jitter, 1.0 + morph_jitter)),
                        float(rng.uniform(1.0 - morph_jitter, 1.0 + morph_jitter)),
                    )
                    if float(morph_jitter) > 1e-4
                    else (1.0, 1.0, 1.0)
                )
                ep_label = f"mujoco_{task_name}_ep{ep_i}"

                for qpos_snap, b_state, ai in captured_states:
                    data.qpos[:] = qpos_snap
                    mujoco.mj_forward(model, data)
                    strain = strains[cap_global % len(strains)]
                    view = camera_views[
                        (cap_global // len(strains)) % len(camera_views)
                    ]
                    cap_global += 1
                    prefix = f"{agents[ai].name}_" if multi else ""
                    inc_tail = bool(rng.random() < float(include_tail_prob))
                    is_ir = bool(rng.random() < float(ir_prob))
                    is_wb = bool(view == "top" and rng.random() < float(wire_bar_prob))
                    az = float(rng.uniform(-180.0, 180.0))
                    el = (
                        90.0
                        if view == "top"
                        else (
                            -90.0
                            if view == "bottom"
                            else float(rng.uniform(28.0, 52.0))
                        )
                    )
                    crop = self.render_mujoco_agent(
                        model,
                        data,
                        agent_prefix=prefix,
                        strain=strain,
                        camera_view=view,
                        image_size=image_size,
                        azimuth_deg=az,
                        elevation_deg=el,
                        include_tail=inc_tail,
                        ir_mode=is_ir,
                        wire_bars=is_wb,
                        scenario=f"mujoco_{task_name}",
                        behavior_state=b_state,
                        morph_scale_xyz=ep_scale,
                        episode_id=ep_label,
                        rng=rng,
                    )
                    if int(np.count_nonzero(crop.binary_mask)) >= 80:
                        crops.append(crop)

        return crops


def _rot_mat_euler_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    """Build a 3x3 intrinsic ZYX / extrinsic XYZ rotation matrix in glTF Y-up space."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _quat_xyzw_to_mat3(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class RatV2SkinnedRenderer:
    """Pure-CPU 41-bone hierarchical LBS renderer for the Long-Evans Rat v2 GLB twin.

    Skin mesh and Long-Evans coat textures derive from ``rat-ncap/rat-ncap``
    (MIT License; Bhattasali, Cui, Pinto, and Lindsay, 2026, arXiv:2611.23364v1).
    """

    def __init__(self, glb_path: Optional[str | Path] = None) -> None:
        if glb_path is None:
            resolved = (
                Path(__file__).resolve().parents[1]
                / "gui"
                / "assets"
                / "threejs"
                / "rat_v2_skin.glb"
            )
        else:
            resolved = Path(glb_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Bundled rat_v2_skin.glb not found at {resolved}")
        self.asset_dir = resolved.parent

        raw = resolved.read_bytes()
        chunk_len, _ctype = struct.unpack_from("<II", raw, 12)
        gltf = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))
        bin_data = raw[20 + chunk_len + 8 :]

        def _read_accessor(acc_idx: int) -> np.ndarray:
            acc = gltf["accessors"][acc_idx]
            bv = gltf["bufferViews"][acc["bufferView"]]
            off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
            ctype = {
                5120: np.int8,
                5121: np.uint8,
                5122: np.int16,
                5123: np.uint16,
                5125: np.uint32,
                5126: np.float32,
            }[int(acc["componentType"])]
            ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[
                str(acc["type"])
            ]
            arr = np.frombuffer(
                bin_data, dtype=ctype, count=int(acc["count"]) * ncomp, offset=off
            )
            return arr.reshape((int(acc["count"]), ncomp)) if ncomp > 1 else arr

        prim = gltf["meshes"][0]["primitives"][0]
        # Store bind positions in native glTF Y-up space (+X anterior, +Y up, +Z right)
        self.verts_bind_gltf = _read_accessor(prim["attributes"]["POSITION"]).astype(
            np.float64
        )
        self.verts_bind = np.stack(
            [
                self.verts_bind_gltf[:, 0],
                -self.verts_bind_gltf[:, 2],
                self.verts_bind_gltf[:, 1],
            ],
            axis=-1,
        ).astype(np.float32)
        self.faces = _read_accessor(prim["indices"]).astype(np.int32).reshape(-1, 3)
        self.uv = _read_accessor(prim["attributes"]["TEXCOORD_0"]).astype(np.float32)
        self.face_uv = self.uv[self.faces].mean(axis=1)
        self.skin_joints = _read_accessor(prim["attributes"]["JOINTS_0"]).astype(
            np.int32
        )
        self.skin_weights = _read_accessor(prim["attributes"]["WEIGHTS_0"]).astype(
            np.float64
        )
        part_ids = _read_accessor(prim["attributes"]["_PART_ID"]).astype(np.int32)
        self.vert_fine_id = np.clip(part_ids[:, 0], 1, 11).astype(np.uint8)

        # Load all 41 skeletal joints, parent topology, bind transforms, and inverse bind matrices
        skin = gltf["skins"][0]
        joint_nodes = [int(n) for n in skin["joints"]]
        node_to_jidx = {n: j for j, n in enumerate(joint_nodes)}
        self.num_joints = len(joint_nodes)
        self.joint_names: List[str] = []
        self.joint_parent: List[int] = [-1] * self.num_joints
        self.joint_bind_t: List[np.ndarray] = []
        self.joint_bind_r: List[np.ndarray] = []
        for jidx, nidx in enumerate(joint_nodes):
            node = gltf["nodes"][nidx]
            self.joint_names.append(str(node.get("name", f"joint_{jidx}")))
            self.joint_bind_t.append(
                np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
            )
            self.joint_bind_r.append(
                _quat_xyzw_to_mat3(node.get("rotation", [0.0, 0.0, 0.0, 1.0]))
            )
            for ch in node.get("children", []):
                if int(ch) in node_to_jidx:
                    self.joint_parent[node_to_jidx[int(ch)]] = jidx
        self.joint_index_by_name: Dict[str, int] = {
            nm: idx for idx, nm in enumerate(self.joint_names)
        }
        # Topological order (parents before children) with cycle guard
        visited: List[int] = []
        visited_set: set[int] = set()
        while len(visited) < self.num_joints:
            progressed = False
            for ji in range(self.num_joints):
                if ji in visited_set:
                    continue
                p = self.joint_parent[ji]
                if p < 0 or p in visited_set:
                    visited.append(ji)
                    visited_set.add(ji)
                    progressed = True
            if not progressed:
                raise ValueError(
                    "Cyclic joint hierarchy detected in skinned GLB skeleton."
                )
        self._joint_topo_order = visited
        # glTF MAT4 accessors are column-major -> transpose each 4x4 block to row-major
        ibm_col = _read_accessor(int(skin["inverseBindMatrices"])).reshape(-1, 4, 4)
        self.inverse_bind_mats = np.transpose(ibm_col.astype(np.float64), (0, 2, 1))
        bind_world = np.linalg.inv(self.inverse_bind_mats)
        self.joint_bind_local = np.zeros((self.num_joints, 4, 4), dtype=np.float64)
        for ji in range(self.num_joints):
            p = self.joint_parent[ji]
            self.joint_bind_local[ji] = (
                self.inverse_bind_mats[p] @ bind_world[ji] if p >= 0 else bind_world[ji]
            )

        # Face fine IDs with small-part priority
        f_vids = self.vert_fine_id[self.faces]
        face_fid = f_vids[:, 0].copy()
        for priority_id in (2, 3, 4, 1, 11, 7, 8, 9, 10, 5):
            face_fid[np.sum(f_vids == priority_id, axis=1) >= 2] = priority_id
        self.face_fine_id = face_fid

        # Load bundled Long-Evans UV coat textures (rat-ncap/rat-ncap, MIT License)
        self.coat_textures: Dict[str, np.ndarray] = {}
        tex_files = {
            "black_hooded": "rat_blackhooded.jpg",
            "cinnamon": "rat_cinnamon.jpg",
            "gray": "rat_gray.jpg",
        }
        for cname, fname in tex_files.items():
            tpath = self.asset_dir / fname
            if tpath.is_file():
                bgr = cv2.imread(str(tpath), cv2.IMREAD_COLOR)
                if bgr is not None:
                    self.coat_textures[cname] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def _articulate_rat_verts(
        self,
        *,
        spine_bend: float = 0.0,
        body_pitch_deg: float = 0.0,
        tail_yaw: float = 0.0,
        tail_curl: float = 0.0,
        head_yaw: float = 0.0,
        gait_phase: float = 0.0,
    ) -> np.ndarray:
        """Apply exact 41-bone hierarchical forward kinematics and Linear Blend Skinning."""
        local_eulers: Dict[str, Tuple[float, float, float]] = {}
        # Root torso pitch (glTF +Z pitch raises anterior +X into +Y upward rearing)
        pitch_rad = math.radians(float(body_pitch_deg))
        if abs(pitch_rad) > 1e-4:
            local_eulers["torso"] = (0.0, 0.0, 0.72 * pitch_rad)

        # Distribute smooth lateral spinal bend (glTF Y yaw) & rearing arch across vertebra_1..6
        for vi in range(1, 7):
            local_eulers[f"vertebra_{vi}"] = (
                0.0,
                -float(spine_bend) * 0.11,
                -0.05 * pitch_rad,
            )

        # Distribute smooth cervical neck + skull yaw and head leveling during rearing
        for ci in (5, 4, 3, 2, 1):
            local_eulers[f"vertebra_cervical_{ci}"] = (
                0.0,
                float(head_yaw) * 0.13,
                -0.06 * pitch_rad,
            )
        local_eulers["vertebra_axis"] = (0.0, float(head_yaw) * 0.14, 0.0)
        local_eulers["vertebra_atlant"] = (
            0.0,
            float(head_yaw) * 0.14,
            -0.05 * pitch_rad,
        )
        local_eulers["skull"] = (0.0, float(head_yaw) * 0.14, -0.15 * pitch_rad)

        # Distribute 6-segment tail yaw + progressive curl across vertebrae_C1C3..C26C30
        tail_joints = (
            "vertebrae_C1C3",
            "vertebrae_C4C9",
            "vertebrae_C10C15",
            "vertebrae_C16C20",
            "vertebrae_C21C25",
            "vertebrae_C26C30",
        )
        for ti, jn in enumerate(tail_joints):
            frac = float(ti + 1) / float(len(tail_joints))
            # Counter-pitch proximal tail during rearing so tail rests smoothly on floor
            t_pitch = (
                (-0.55 * pitch_rad)
                if ti == 0
                else (-0.12 * pitch_rad if ti == 1 else 0.0)
            )
            local_eulers[jn] = (
                0.0,
                (float(tail_yaw) + float(tail_curl) * frac) * 0.24,
                t_pitch,
            )

        # Articulated quadruped limb kinematics (trotting diagonal phase vs tucked rearing forelimbs)
        if abs(pitch_rad) > 0.25:
            # Rearing: flex forelimbs toward chest, extend hindlimbs to support body
            for side in ("L", "R"):
                local_eulers[f"upper_arm_{side}"] = (0.0, 0.0, -0.55)
                local_eulers[f"lower_arm_{side}"] = (0.0, 0.0, 0.65)
                local_eulers[f"upper_leg_{side}"] = (0.0, 0.0, -0.35 * pitch_rad)
                local_eulers[f"lower_leg_{side}"] = (0.0, 0.0, 0.20 * pitch_rad)
        elif abs(float(gait_phase)) > 1e-4:
            # Diagonal quadruped trot cycle: FL+HR in phase, FR+HL anti-phase
            s0 = math.sin(float(gait_phase))
            s1 = -s0
            local_eulers["upper_arm_L"] = (0.0, 0.0, 0.34 * s0)
            local_eulers["lower_arm_L"] = (0.0, 0.0, -0.25 * max(0.0, s0))
            local_eulers["upper_arm_R"] = (0.0, 0.0, 0.34 * s1)
            local_eulers["lower_arm_R"] = (0.0, 0.0, -0.25 * max(0.0, s1))
            local_eulers["upper_leg_L"] = (0.0, 0.0, 0.30 * s1)
            local_eulers["lower_leg_L"] = (0.0, 0.0, -0.22 * max(0.0, s1))
            local_eulers["upper_leg_R"] = (0.0, 0.0, 0.30 * s0)
            local_eulers["lower_leg_R"] = (0.0, 0.0, -0.22 * max(0.0, s0))

        # Hierarchical 4x4 world forward kinematics across all 41 joints in bind-local frames
        world_mats = np.zeros((self.num_joints, 4, 4), dtype=np.float64)
        for ji in self._joint_topo_order:
            m_loc = self.joint_bind_local[ji]
            eul = local_eulers.get(self.joint_names[ji])
            if eul is not None:
                m_rot = np.eye(4, dtype=np.float64)
                m_rot[:3, :3] = _rot_mat_euler_xyz(eul[0], eul[1], eul[2])
                m_loc = m_loc @ m_rot
            p = self.joint_parent[ji]
            world_mats[ji] = (world_mats[p] @ m_loc) if p >= 0 else m_loc

        # Exact 4-influence Linear Blend Skinning: M_skin[j] = M_world[j] @ IBM[j]
        skin_mats = world_mats @ self.inverse_bind_mats  # (41, 4, 4)
        v_bind = self.verts_bind_gltf  # (V, 3)
        v_posed_gltf = np.zeros_like(v_bind, dtype=np.float64)
        for slot in range(4):
            j_ids = self.skin_joints[:, slot]
            w_s = self.skin_weights[:, slot]
            sel = w_s > 1e-6
            if not np.any(sel):
                continue
            ms = skin_mats[j_ids[sel]]  # (N_s, 4, 4)
            p_s = np.einsum("nij,nj->ni", ms[:, :3, :3], v_bind[sel]) + ms[:, :3, 3]
            v_posed_gltf[sel] += w_s[sel, None] * p_s

        # Convert glTF Y-up (+X anterior, +Y up, +Z right) -> Z-up (+X anterior, +Y left, +Z up)
        return np.stack(
            [v_posed_gltf[:, 0], -v_posed_gltf[:, 2], v_posed_gltf[:, 1]], axis=-1
        ).astype(np.float32)

    def _face_colors_for_coat(self, coat: str) -> np.ndarray:
        tex = self.coat_textures.get(coat)
        if tex is not None:
            th, tw = tex.shape[:2]
            u = np.clip(self.face_uv[:, 0] % 1.0, 0.0, 0.9999)
            v = np.clip(self.face_uv[:, 1] % 1.0, 0.0, 0.9999)
            xi = np.clip((u * (tw - 1)).astype(np.int32), 0, tw - 1)
            yi = np.clip((v * (th - 1)).astype(np.int32), 0, th - 1)
            return tex[yi, xi].astype(np.float32)
        pal = _RAT_COAT_PALETTES.get(coat, _RAT_COAT_PALETTES["black_hooded"])
        f_centers = self.verts_bind[self.faces].mean(axis=1)
        fids = self.face_fine_id
        cols = np.empty((self.faces.shape[0], 3), dtype=np.float32)
        body_c = np.array(pal["body"], dtype=np.float32) * 255.0
        head_c = np.array(pal["head"], dtype=np.float32) * 255.0
        stripe_c = np.array(pal["stripe"], dtype=np.float32) * 255.0
        skin_c = np.array(pal["skin"], dtype=np.float32) * 255.0

        cols[:] = body_c[None, :]
        is_stripe = (
            (fids == 6) & (np.abs(f_centers[:, 1]) < 0.011) & (f_centers[:, 2] > 0.055)
        )
        cols[is_stripe] = stripe_c[None, :]
        cols[(fids == 1) | (fids == 5)] = head_c[None, :]
        cols[(fids == 2) | (fids == 3) | (fids == 4) | (fids == 11)] = skin_c[None, :]
        return cols

    def generate_rat_eval_dataset(
        self,
        *,
        num_samples: int = 72,
        coats: Sequence[str] = ("black_hooded", "cinnamon", "gray"),
        camera_views: Sequence[str] = ("top", "oblique", "bottom"),
        image_size: Tuple[int, int] = (224, 224),
        seed: int = 42,
    ) -> List[RenderedDigitalTwinCrop]:
        """Generate 41-bone LBS Long-Evans Rat v2 crops with pixel-exact 11- & 5-part GT."""
        rng = np.random.default_rng(int(seed))
        crops: List[RenderedDigitalTwinCrop] = []
        for idx in range(int(num_samples)):
            coat = coats[idx % len(coats)]
            view = camera_views[(idx // len(coats)) % len(camera_views)]
            is_rear = bool(view == "oblique" and (idx % 4 == 0))
            v_posed = self._articulate_rat_verts(
                spine_bend=float(rng.uniform(-0.85, 0.85)),
                body_pitch_deg=float(rng.uniform(35.0, 58.0)) if is_rear else 0.0,
                tail_yaw=float(rng.uniform(-0.70, 0.70)),
                tail_curl=float(rng.uniform(-1.10, 1.10)),
                head_yaw=float(rng.uniform(-0.45, 0.45)),
                gait_phase=0.0 if is_rear else float(rng.uniform(0.15, 2.0 * math.pi)),
            )
            inc_tail = bool(rng.random() < 0.80)
            if inc_tail:
                faces_use = self.faces
                fids_use = self.face_fine_id
                cols_use = self._face_colors_for_coat(coat)
            else:
                keep = self.face_fine_id != 11
                faces_use = self.faces[keep]
                fids_use = self.face_fine_id[keep]
                cols_use = self._face_colors_for_coat(coat)[keep]

            az = float(rng.uniform(-180.0, 180.0))
            el = (
                90.0
                if view == "top"
                else (-90.0 if view == "bottom" else float(rng.uniform(30.0, 50.0)))
            )
            right, down, cam_dir = _camera_basis_world(el, az)
            active_v = v_posed[np.unique(faces_use)]
            center_w = 0.5 * (active_v.min(axis=0) + active_v.max(axis=0)).astype(
                np.float64
            )
            rel = active_v.astype(np.float64) - center_w[None, :]
            span_max = max(0.08, float(np.ptp(rel @ right)), float(np.ptp(rel @ down)))
            H, W = int(image_size[0]), int(image_size[1])
            px_per_m = (0.72 * float(min(H, W))) / span_max

            bg = _make_bedding_background(
                image_size, camera_view=view, strain=coat, rng=rng, ir_mode=False
            )
            rgb_img, mask_b, fine_map = _rasterize_colored_triangles(
                v_posed,
                faces_use,
                cols_use,
                fids_use,
                right=right,
                down=down,
                cam_dir=cam_dir,
                center_world=center_w,
                px_per_m=px_per_m,
                image_size=image_size,
                bg_rgb=bg,
                contact_shadow=(view != "bottom"),
            )
            sem_map, _ = remap_fine_part_map(fine_map, granularity="semantic")

            # Compute anatomical part centroids as derived 2D keypoints for polarity evaluation
            kps_2d: Dict[str, Tuple[float, float]] = {}
            for kname, fid in (
                ("nose", 2),
                ("left_ear", 3),
                ("right_ear", 4),
                ("neck", 5),
                ("spine_mid", 6),
                ("tail_base", 11),
            ):
                sel = fine_map == fid
                if np.any(sel):
                    ys, xs = np.nonzero(sel)
                    kps_2d[kname] = (float(xs.mean()), float(ys.mean()))

            crops.append(
                RenderedDigitalTwinCrop(
                    rgb=rgb_img,
                    binary_mask=mask_b,
                    fine_part_map=fine_map,
                    semantic_part_map=sem_map,
                    keypoints_2d=kps_2d,
                    keypoints_3d={},
                    camera_view=view,
                    strain=coat,
                    species="rat_v2",
                    scenario="rat_v2_rearing" if is_rear else f"rat_v2_{view}",
                    behavior_state="rear" if is_rear else "locomotion",
                    metadata={"include_tail": inc_tail},
                )
            )
        return crops


__all__ = [
    "MuJoCoSkinnedMouseRenderer",
    "RatV2SkinnedRenderer",
    "RenderedDigitalTwinCrop",
]
