#!/usr/bin/env python3
"""Procedural hyper-realistic Mus musculus digital twin generator for Blender 4.4+.

Creates a photorealistic, physically scaled, fully rigged laboratory mouse digital
twin in Blender engineered for macro wildlife / neuroscience visual fidelity:
  - Unified voxel-fused crouched organic body, full cervical nape, sculpted cranium
    with orbital fossae, masseter cheeks & bilateral mystacial pads, tucked crouched
    forelimbs, folded muscular haunches, and fleshy sacral root
  - Deeply cupped, tulip-shaped dual-material pinnae with packed 1024x1024 fractal
    dichotomous branching auricular blood vessels, cartilage thickness translucency,
    dark auditory canal shadow, and sleek pigmented outer-ear pelage
  - Two-layer optical eyes (deep obsidian-mahogany or luminous jewel-ruby albino iris,
    crystal-clear Fresnel cornea, sculpted wet tear meniscus rim & delicate moist lids)
  - Micro-sculpted heart/Y-shaped split-philtrum rhinarium with crisp dark comma nares,
    cobblestone dermal papillae, and deeply tucked oral cleft + rodent incisors
  - Handed 4-digit (+ pollex) forepaws and 5-digit plantigrade hindpaws with digital
    knuckle skin-fold rings, translucent palmar/plantar pads, curved translucent claws,
    and feathered wrist/ankle fur cuffs
  - Annular epidermal scaled tail with packed 1024x1024 staggered imbricate scale
    albedo/bump/vein maps and 8,500 caudal scale-margin hair triplets
  - ~294,000 tangent-marched Cycles Hair Curves across 5 body populations (velvet
    undercoat, 2-tier KDTree Voronoi macro-lock + micro-tuft clumped guard coat,
    color-matched seamless facial down, plush forearm/ankle sleeves, and backlit
    flyaway tactile halo hairs), ear/paw micro-fuzz, and anatomically lowered 5-row
    mystacial, rostral, supraorbital & genal vibrissae
  - Full 30-bone hierarchical Blender Armature (Mouse_Rig) + 13 canonical Annolid
    tracking keypoints exported atomically to JSON + optional lightweight rigged GLB
  - Authentic strain presets: ``agouti`` (Wild-Type / C3H), ``c57bl6`` (Black),
    and ``balbc`` (Albino White)

Usage:
    blender --background --python scripts/create_blender_mouse_digital_twin.py -- \
        --strain agouti --pose alert --samples 112 \
        --output-blend output/blender_mouse_digital_twin/mouse_digital_twin_agouti.blend \
        --render-dir output/blender_mouse_digital_twin/renders
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import numpy as np

# ---------------------------------------------------------------------------
# Real-world murine scale & coordinate transform
# ---------------------------------------------------------------------------
# Normalized murine anatomy units -> real meters (~8.5 cm nose-to-rump adult mouse).
# Coordinate convention:
#   Normalized (Three.js anatomy space): +X Left, +Y Up, +Z Anterior (nose)
#   Blender world (Z-up right-handed):   +X Left, -Y Anterior (nose), +Z Up
# Determinant of (tx, ty, tz) -> (tx, -tz, ty) is +1 (orientation preserving).
SCALE = 0.0136

PROP: Dict[str, float] = {
    "bodyLength": 2.66,
    "bodyGirthX": 1.03,  # Broad low-slung crouching pear-shaped hindquarters
    "bodyGirthY": 1.02,
    "waistTaper": 0.85,
    "haunchWidth": 1.06,
    "shoulderWidth": 0.84,
    "neckLength": 1.38,
    "neckGirth": 0.70,
    "headSize": 0.96,
    "snoutLength": 1.06,
    "snoutWidth": 0.88,
    "cheekFullness": 0.44,
    "earSize": 0.76,
    "earSetBack": -0.35,
    "earYaw": 0.74,
    "eyeSize": 0.134,
    "eyeProtrusion": 0.92,
    "foreLimbLength": 0.88,
    "hindLimbLength": 0.80,
    "forePawSize": 1.12,
    "hindPawSize": 1.18,
    "tailLength": 1.00,
    "tailThickness": 1.05,
    "tailTaper": 0.86,
}

# ---------------------------------------------------------------------------
# Laboratory Mouse Strain Palettes (calibrated linear RGB for Cycles + AgX)
# ---------------------------------------------------------------------------
STRAINS: Dict[str, Dict[str, Any]] = {
    "agouti": {
        "label": "Agouti (Wild-Type / C3H)",
        "is_agouti": True,
        "is_albino": False,
        "coat_root": (0.012, 0.010, 0.009),
        "coat_mid": (0.205, 0.112, 0.042),
        "coat_tip": (0.011, 0.008, 0.006),
        "coat_face": (0.195, 0.112, 0.048),
        "coat_belly": (0.375, 0.320, 0.252),
        "coat_muzzle": (0.190, 0.110, 0.048),
        "undercoat_color": (0.038, 0.027, 0.018),
        "flyaway_color": (0.145, 0.095, 0.052),
        "skin_dorsal": (0.026, 0.018, 0.013),
        "skin_ventral": (0.295, 0.232, 0.188),
        # Authentic wild-type Agouti ears: dusky warm umber-grey outer, muted fleshy-taupe inner concha
        "ear_outer": (0.044, 0.032, 0.027),
        "ear_inner": (0.122, 0.076, 0.068),
        "ear_rim": (0.026, 0.020, 0.017),
        "ear_vein": (0.040, 0.004, 0.006),
        "ear_translucent": 0.14,
        "ear_translucent_tint": (0.58, 0.16, 0.12),
        "nose_color": (0.295, 0.128, 0.125),
        "paw_skin": (0.395, 0.220, 0.198),
        "paw_pad": (0.335, 0.162, 0.155),
        "claw_color": (0.660, 0.595, 0.505),
        "eye_iris": (0.016, 0.006, 0.003),
        "eye_lid": (0.020, 0.014, 0.012),
        "tail_dorsal": (0.068, 0.048, 0.040),
        "tail_ventral": (0.315, 0.205, 0.185),
        "whisker_root": (0.032, 0.024, 0.018),
        "whisker_color": (0.285, 0.262, 0.236),
        "guard_roughness": 0.33,
        "guard_coat": 0.14,
        "floor_color": (0.255, 0.246, 0.232),
    },
    "c57bl6": {
        "label": "C57BL/6J (Black)",
        "is_agouti": False,
        "is_albino": False,
        "coat_root": (0.003, 0.003, 0.004),
        "coat_mid": (0.010, 0.009, 0.011),
        "coat_tip": (0.020, 0.018, 0.020),
        "coat_face": (0.013, 0.012, 0.014),
        "coat_belly": (0.018, 0.017, 0.020),
        "coat_muzzle": (0.013, 0.012, 0.014),
        "undercoat_color": (0.005, 0.005, 0.006),
        "flyaway_color": (0.032, 0.030, 0.034),
        "skin_dorsal": (0.006, 0.006, 0.007),
        "skin_ventral": (0.020, 0.018, 0.021),
        # Real C57BL/6J ears: smoky slate-charcoal pigmented with faint dark crimson backlight
        "ear_outer": (0.022, 0.018, 0.021),
        "ear_inner": (0.064, 0.042, 0.046),
        "ear_rim": (0.014, 0.012, 0.014),
        "ear_vein": (0.022, 0.003, 0.005),
        "ear_translucent": 0.09,
        "ear_translucent_tint": (0.52, 0.14, 0.14),
        "nose_color": (0.135, 0.082, 0.088),
        "paw_skin": (0.315, 0.195, 0.188),
        "paw_pad": (0.255, 0.142, 0.142),
        "claw_color": (0.620, 0.568, 0.502),
        "eye_iris": (0.009, 0.004, 0.003),
        "eye_lid": (0.012, 0.010, 0.011),
        "tail_dorsal": (0.020, 0.017, 0.019),
        "tail_ventral": (0.092, 0.068, 0.070),
        "whisker_root": (0.018, 0.017, 0.020),
        "whisker_color": (0.195, 0.185, 0.182),
        "guard_roughness": 0.28,
        "guard_coat": 0.24,
        "floor_color": (0.370, 0.360, 0.344),
    },
    "balbc": {
        "label": "BALB/c (Albino White)",
        "is_agouti": False,
        "is_albino": True,
        "coat_root": (0.640, 0.575, 0.510),
        "coat_mid": (0.790, 0.758, 0.708),
        "coat_tip": (0.875, 0.858, 0.825),
        "coat_face": (0.810, 0.775, 0.730),
        "coat_belly": (0.835, 0.798, 0.750),
        "coat_muzzle": (0.815, 0.770, 0.725),
        "undercoat_color": (0.740, 0.688, 0.625),
        "flyaway_color": (0.910, 0.895, 0.865),
        "skin_dorsal": (0.675, 0.490, 0.442),
        "skin_ventral": (0.715, 0.510, 0.462),
        # Real BALB/c albino ears: delicate shell-pink translucent tissue with fine rosy capillaries
        "ear_outer": (0.560, 0.340, 0.325),
        "ear_inner": (0.670, 0.355, 0.340),
        "ear_rim": (0.585, 0.375, 0.360),
        "ear_vein": (0.285, 0.042, 0.052),
        "ear_translucent": 0.28,
        "ear_translucent_tint": (0.88, 0.32, 0.28),
        "nose_color": (0.700, 0.350, 0.345),
        "paw_skin": (0.725, 0.435, 0.408),
        "paw_pad": (0.665, 0.350, 0.342),
        "claw_color": (0.825, 0.772, 0.715),
        "eye_iris": (0.480, 0.028, 0.056),
        "eye_lid": (0.540, 0.265, 0.265),
        "tail_dorsal": (0.685, 0.410, 0.398),
        "tail_ventral": (0.755, 0.478, 0.460),
        "whisker_root": (0.720, 0.680, 0.642),
        "whisker_color": (0.865, 0.842, 0.815),
        "guard_roughness": 0.40,
        "guard_coat": 0.06,
        "floor_color": (0.210, 0.203, 0.193),
    },
}


# ---------------------------------------------------------------------------
# Math & coordinate utilities
# ---------------------------------------------------------------------------
def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 1.0 if x >= edge1 else 0.0
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def t2b_vec(tx: float, ty: float, tz: float) -> Vector:
    """Convert normalized Three.js murine point to Blender world meters."""
    return Vector((tx * SCALE, -tz * SCALE, ty * SCALE))


def b2t_arr(pts_b: np.ndarray) -> np.ndarray:
    """Convert Blender meter coordinates (N,3) back to Three.js normalized units."""
    out = np.empty_like(pts_b, dtype=np.float64)
    out[:, 0] = pts_b[:, 0] / SCALE
    out[:, 1] = pts_b[:, 2] / SCALE
    out[:, 2] = -pts_b[:, 1] / SCALE
    return out


# ---------------------------------------------------------------------------
# Packed 1024x1024 Pure-NumPy Biological Texture Synthesizers
# ---------------------------------------------------------------------------
def pack_numpy_rgba_image(
    name: str, rgba: np.ndarray, colorspace: str = "Non-Color"
) -> bpy.types.Image:
    """Create and pack a Blender Image directly from a float32 (H, W, 4) NumPy array."""
    h, w, _ = rgba.shape
    img = bpy.data.images.new(name, width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(np.clip(rgba, 0.0, 1.0).astype(np.float32).ravel())
    img.pack()
    return img


def synthesize_ear_biological_map(size: int = 2048, seed: int = 77) -> bpy.types.Image:
    """Synthesize packed 2048x2048 auricular tissue map with fractal branching vessels.

    Channels:
      R: Primary & secondary dichotomous branching auricular arteries/veins (Murray's law)
      G: Fine sub-marginal capillary plexus blush & micro-venules
      B: Anatomical cartilage thickness (1.0 thick basal root/tragus/antihelix -> 0.14 thin scapha)
      A: Dermal micro-pore pebble relief, cartilage creases & fine vessel elevation bump height
    """
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xs / float(size - 1)  # 0..1 across width (0.5 = midline)
    v = ys / float(size - 1)  # 0..1 base -> crown

    # 1. Grow true dichotomous branching vascular tree from basal pedicle (0.50, 0.06)
    segments: List[Tuple[float, float, float, float, float, int]] = []

    def grow_vessel(
        x0: float,
        y0: float,
        ang: float,
        length: float,
        width: float,
        depth: int,
        max_depth: int,
    ) -> None:
        if depth > max_depth or length < 0.015 or width < 0.00055:
            return
        # Subdivide each branch into curved organic spline steps
        n_sub = 6 if depth <= 2 else 4
        cx, cy, ca = x0, y0, ang
        for s in range(n_sub):
            # Gently curve inward near outer rim so vessels form real marginal arcades!
            dx_c = cx - 0.50
            dy_c = cy - 0.50
            rad_c = math.hypot(dx_c, dy_c)
            if rad_c > 0.36:
                # Deflect tangentially along the helical margin
                tang_ang = (
                    math.atan2(-dx_c, dy_c) if dx_c >= 0 else math.atan2(dx_c, -dy_c)
                )
                diff = math.atan2(math.sin(tang_ang - ca), math.cos(tang_ang - ca))
                ca += diff * 0.28
            ca += float(rng.normal(0.0, 0.12 + 0.04 * depth))
            step_l = length / n_sub
            nx = cx + math.cos(ca) * step_l
            ny = cy + math.sin(ca) * step_l
            w_here = width * (1.0 - 0.18 * (s / n_sub))
            segments.append((cx, cy, nx, ny, w_here, depth))
            cx, cy = nx, ny
            if math.hypot(cx - 0.5, cy - 0.5) > 0.485:
                return
            # Occasional lateral twig mid-segment
            if depth <= 3 and s == n_sub // 2 and rng.random() < 0.72:
                side = 1.0 if rng.random() < 0.5 else -1.0
                grow_vessel(
                    cx,
                    cy,
                    ca + side * float(rng.uniform(0.38, 0.72)),
                    length * float(rng.uniform(0.50, 0.68)),
                    w_here * 0.64,
                    depth + 1,
                    max_depth,
                )

        # Terminal bifurcation (Murray's law: r_child ~= 0.70 * r_parent)
        spread = float(rng.uniform(0.30, 0.56))
        asym = float(rng.uniform(-0.10, 0.10))
        grow_vessel(
            cx,
            cy,
            ca + spread + asym,
            length * float(rng.uniform(0.64, 0.80)),
            width * 0.71,
            depth + 1,
            max_depth,
        )
        grow_vessel(
            cx,
            cy,
            ca - spread + asym,
            length * float(rng.uniform(0.60, 0.76)),
            width * 0.67,
            depth + 1,
            max_depth,
        )

    # Central auricular artery + medial & lateral marginal trunks (real murine ear vasculature!)
    grow_vessel(0.50, 0.05, math.pi * 0.50 + 0.04, 0.24, 0.0068, 0, 6)
    grow_vessel(0.47, 0.08, math.pi * 0.66, 0.22, 0.0056, 0, 6)
    grow_vessel(0.53, 0.08, math.pi * 0.34, 0.22, 0.0056, 0, 6)
    grow_vessel(0.44, 0.14, math.pi * 0.80, 0.17, 0.0040, 1, 5)
    grow_vessel(0.56, 0.14, math.pi * 0.20, 0.17, 0.0040, 1, 5)
    grow_vessel(0.49, 0.16, math.pi * 0.56, 0.15, 0.0032, 2, 5)
    grow_vessel(0.51, 0.16, math.pi * 0.44, 0.15, 0.0032, 2, 5)

    # Fast bounding-box rasterization of all curved vessel segments onto 1024x1024 grid
    main_veins = np.zeros((size, size), dtype=np.float32)
    fine_caps = np.zeros((size, size), dtype=np.float32)
    inv_sz = 1.0 / float(size - 1)

    for x0, y0, x1, y1, w_seg, depth in segments:
        pad = w_seg * 3.2 + 2.5 * inv_sz
        ix0 = max(0, int((min(x0, x1) - pad) * (size - 1)))
        ix1 = min(size - 1, int((max(x0, x1) + pad) * (size - 1)))
        iy0 = max(0, int((min(y0, y1) - pad) * (size - 1)))
        iy1 = min(size - 1, int((max(y0, y1) + pad) * (size - 1)))
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        pu = u[iy0 : iy1 + 1, ix0 : ix1 + 1]
        pv = v[iy0 : iy1 + 1, ix0 : ix1 + 1]
        vx, vy = x1 - x0, y1 - y0
        l2 = max(vx * vx + vy * vy, 1e-10)
        t = np.clip(((pu - x0) * vx + (pv - y0) * vy) / l2, 0.0, 1.0)
        dist = np.hypot(pu - (x0 + t * vx), pv - (y0 + t * vy))
        # Smooth Gaussian-like cylindrical blood vessel cross-section
        intensity = np.exp(-((dist / max(w_seg, 0.00055)) ** 2.2))
        strength = 0.88 if depth <= 2 else (0.58 if depth == 3 else 0.36)
        if depth <= 3:
            main_veins[iy0 : iy1 + 1, ix0 : ix1 + 1] = np.maximum(
                main_veins[iy0 : iy1 + 1, ix0 : ix1 + 1], intensity * strength
            )
        else:
            fine_caps[iy0 : iy1 + 1, ix0 : ix1 + 1] = np.maximum(
                fine_caps[iy0 : iy1 + 1, ix0 : ix1 + 1], intensity * strength
            )

    # Fade vessels softly right at outer rolled helix edge & deep basal pedicle
    rad = np.hypot(u - 0.50, v - 0.50) * 2.0  # 0 at center, 1 at rim
    rim_fade = 1.0 - np.clip((rad - 0.82) / 0.16, 0.0, 1.0)
    main_veins *= rim_fade
    fine_caps *= rim_fade

    # 2. Cartilage thickness map (thick at basal concha, tragus/antitragus & antihelix; thin scapha)
    basal_thick = np.exp(-(((u - 0.50) / 0.28) ** 2 + ((v - 0.14) / 0.24) ** 2))
    tragus_thick = np.exp(-(((u - 0.36) / 0.11) ** 2 + ((v - 0.26) / 0.10) ** 2))
    antitragus_thick = np.exp(-(((u - 0.64) / 0.10) ** 2 + ((v - 0.25) / 0.09) ** 2))
    antihelix_d = np.hypot((u - 0.51) * 2.3, (v - 0.44) * 1.9) - 0.54
    antihelix_thick = np.exp(-(antihelix_d * antihelix_d) * 26.0) * np.clip(
        (0.74 - v) / 0.35, 0.0, 1.0
    )
    thickness = np.clip(
        0.16
        + 0.68 * basal_thick
        + 0.34 * tragus_thick
        + 0.26 * antitragus_thick
        + 0.28 * antihelix_thick
        + 0.10 * (1.0 - rad),
        0.10,
        1.0,
    )

    # 3. Multi-scale irregular dermal micro-grain + cartilage folds + subtle follicular pores
    n_coarse = rng.normal(0.0, 1.0, size=(size // 16, size // 16)).astype(np.float32)
    n_up = np.repeat(np.repeat(n_coarse, 16, axis=0), 16, axis=1)
    for _ in range(4):
        n_up = (
            np.roll(n_up, 3, axis=0)
            + np.roll(n_up, -3, axis=0)
            + np.roll(n_up, 3, axis=1)
            + np.roll(n_up, -3, axis=1)
            + n_up * 2.0
        ) / 6.0
    n_med = rng.normal(0.0, 1.0, size=(size // 4, size // 4)).astype(np.float32)
    n_med_up = np.repeat(np.repeat(n_med, 4, axis=0), 4, axis=1)
    n_fine = rng.normal(0.0, 0.15, size=(size, size)).astype(np.float32)
    # Fine follicular pore pits & dermal micro-stippling visible at extreme macro zoom
    pore_wave = np.sin(u * 145.0 + n_up * 2.2) * np.sin(v * 145.0 - n_up * 1.9)
    pore_pits = -0.055 * np.clip(pore_wave - 0.55, 0.0, 1.0)
    basal_fold = (
        0.09
        * np.sin((v - 0.18) * 19.0 + n_up * 1.6)
        * np.exp(-(((v - 0.28) / 0.22) ** 2))
    )
    bump = np.clip(
        0.50
        + 0.13 * n_up
        + 0.06 * n_med_up
        + n_fine
        + pore_pits
        + basal_fold
        + 0.24 * main_veins
        + 0.08 * fine_caps,
        0.0,
        1.0,
    )

    rgba = np.stack([main_veins, fine_caps, thickness, bump], axis=-1)
    return pack_numpy_rgba_image(
        "Tex_Mouse_Ear_Biological_2048", rgba, colorspace="Non-Color"
    )


def synthesize_tail_scale_map(size: int = 2048, seed: int = 91) -> bpy.types.Image:
    """Synthesize packed 2048x2048 staggered imbricate annular murine tail scale maps.

    Channels:
      R: Epidermal scale bump height (188 staggered imbricate annular scale rings x 22 tiles + striations)
      G: Scale sulcus ambient-occlusion / pigment shade multiplier
      B: Lateral caudal vein visibility (subdermal cool venous vessels at u=0.25 & u=0.75)
      A: Micro-roughness variation (glossier keratin scale crown, matte sulcus crease)
    """
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xs / float(size)  # [0, 1) periodic around circumference
    v = ys / float(size - 1)  # [0, 1] root -> tip

    n_rings = 188.0
    n_cols = 22.0

    # Slight organic ring waviness so rings feel biological, never machined threads
    ring_wobble = 0.20 * np.sin(u * 2.0 * math.pi * 3.0 + v * 16.0) + 0.10 * np.cos(
        u * 2.0 * math.pi * 7.0 - v * 28.0
    )
    v_ring = v * n_rings + ring_wobble
    ring_idx = np.floor(v_ring).astype(np.int32)
    ring_frac = (
        v_ring - ring_idx
    )  # 0 = proximal sulcus, 1 = overlapping distal scale lip

    # Stagger every alternating annular ring by half a scale tile!
    stagger = (ring_idx & 1).astype(np.float32) * 0.5
    u_tile = (u * n_cols + stagger) % n_cols
    col_idx = np.floor(u_tile).astype(np.int32)
    col_frac = u_tile - col_idx  # 0..1 across individual epidermal scale

    # Deterministic per-scale-tile height & tone micro-jitter
    tile_hash = ((ring_idx * 73856093) ^ (col_idx * 19349663)) & 0xFFFF
    tile_jit = (tile_hash.astype(np.float32) / 65535.0) - 0.5

    # Imbricate overlapping scale profile: crisp recess at ring_frac~0, smooth domed plate to 0.88
    ring_profile = np.clip(ring_frac / 0.13, 0.0, 1.0) * (
        1.0 - 0.22 * np.clip((ring_frac - 0.84) / 0.16, 0.0, 1.0)
    )
    # Domed circumferential tile profile with crisp lateral inter-scale seam & keratin striations
    tile_dome = np.maximum(np.sin(col_frac * math.pi), 0.0) ** 0.30
    keratin_striation = 0.024 * np.sin(col_frac * math.pi * 7.0 + tile_jit * 5.0)
    # Subtle 3-hair triplet follicle dimples nestled at distal lip (ring_frac~0.92, col_frac=0.30/0.50/0.70)
    pit_v = np.exp(-(((ring_frac - 0.91) / 0.055) ** 2))
    pit_u = (
        np.exp(-(((col_frac - 0.30) / 0.055) ** 2))
        + np.exp(-(((col_frac - 0.50) / 0.060) ** 2))
        + np.exp(-(((col_frac - 0.70) / 0.055) ** 2))
    )
    follicle_pits = -0.14 * pit_v * pit_u

    # Fade scales softly at fleshy furred sacral root (v < 0.06) and rounded tip (v > 0.96)
    env = np.clip((v - 0.03) / 0.08, 0.0, 1.0) * (
        1.0 - np.clip((v - 0.95) / 0.05, 0.0, 1.0)
    )

    micro_grain = rng.normal(0.0, 0.032, size=(size, size)).astype(np.float32)
    height = np.clip(
        0.5
        + env
        * (
            0.46 * (ring_profile * (0.70 + 0.30 * tile_dome) - 0.5)
            + keratin_striation
            + follicle_pits
            + 0.06 * tile_jit
        )
        + micro_grain,
        0.0,
        1.0,
    )

    # Inter-ring sulcus AO + triplet follicle shading + subtle per-tile pigment variation
    sulcus_shade = np.clip(
        0.70
        + 0.32 * ring_profile * (0.84 + 0.16 * tile_dome)
        + 0.07 * tile_jit
        + 0.55 * follicle_pits,
        0.46,
        1.0,
    )
    sulcus_shade = 1.0 - env * (1.0 - sulcus_shade)

    # Subdermal lateral caudal veins running along left/right sides (u=0.25 and u=0.75)
    d_v1 = np.minimum(np.abs(u - 0.25), 1.0 - np.abs(u - 0.25))
    d_v2 = np.minimum(np.abs(u - 0.75), 1.0 - np.abs(u - 0.75))
    lat_vein = (np.exp(-((d_v1 / 0.028) ** 2)) + np.exp(-((d_v2 / 0.028) ** 2))) * (
        1.0 - np.clip((v - 0.72) / 0.28, 0.0, 1.0)
    )

    # Roughness: slightly glossier keratin crowns (0.34), matte sulcus creases (0.68)
    rough = np.clip(
        0.64 - 0.28 * ring_profile * tile_dome * env + 0.05 * tile_jit, 0.26, 0.82
    )

    rgba = np.stack([height, sulcus_shade, np.clip(lat_vein, 0.0, 1.0), rough], axis=-1)
    return pack_numpy_rgba_image(
        "Tex_Mouse_Tail_Scales_2048", rgba, colorspace="Non-Color"
    )


# ---------------------------------------------------------------------------
# Analytical Murine Surface Deformations (Three.js anatomy space)
# ---------------------------------------------------------------------------
def deform_body_point(v: np.ndarray) -> np.ndarray:
    """Deform unit sphere into C2-continuous low-slung crouched Mus musculus torso."""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    z_norm = (z + 1.0) * 0.5

    # Authentic pear-shaped crouched murine silhouette: broad muscular pelvic haunches
    # tapering cleanly through a supple ribcage into narrow tucked shoulders & full nape
    rump_round = math.exp(-(((z_norm - 0.12) / 0.14) ** 2))
    rear_mass = math.exp(-(((z_norm - 0.27) / 0.27) ** 2))
    shoulder_slope = smoothstep(0.46, 0.96, z_norm)
    waist_narrow = math.exp(-(((z_norm - 0.58) / 0.19) ** 2))
    lateral = (
        0.90
        + rump_round * 0.21
        + rear_mass * 0.25 * (PROP["haunchWidth"] / 1.02)
        - shoulder_slope * (0.16 - (PROP["shoulderWidth"] - 0.88) * 0.22)
        - waist_narrow * (1.0 - PROP["waistTaper"]) * 0.20
    )
    x *= lateral * PROP["bodyGirthX"]
    y *= (0.83 + rear_mass * 0.13 + rump_round * 0.055 - z_norm * 0.090) * PROP[
        "bodyGirthY"
    ]
    z *= PROP["bodyLength"]

    side_blend = clamp((abs(y) - 0.05) / 0.72, 0.0, 1.0)
    x *= 0.96 + side_blend * 0.04

    # Single continuous smooth murine dorsal arch peaking softly over lumbar spine
    # and sloping monotonically into a full cervical nape (zero double-hump saddle!)
    hump = math.exp(-(((z_norm - 0.37) / 0.37) ** 2))
    rump = math.exp(-(((z_norm - 0.11) / 0.16) ** 2))
    withers = math.exp(-(((z_norm - 0.72) / 0.29) ** 2))
    nape_bridge = smoothstep(0.66, 0.98, z_norm) * max(0.0, y)
    y += (
        hump * 0.225
        + rump * 0.048
        + withers * 0.120
        + nape_bridge * 0.125
        - shoulder_slope * 0.010
    )

    # Low supple ventrum with natural crouched abdominal resting drape
    y_ref = y
    belly_w = math.exp(-(((z_norm - 0.36) / 0.30) ** 2))
    belly_mask = 1.0 - smoothstep(-0.66, 0.18, y_ref)
    x *= 1.0 + belly_w * belly_mask * 0.075
    drop_mask = 1.0 - smoothstep(-0.24, 0.20, y_ref)
    rear_drop = math.exp(-(((z_norm - 0.25) / 0.24) ** 2))
    y -= (belly_w * 0.075 + rear_drop * 0.082) * drop_mask

    lower_blend = smoothstep(0.0, 0.48, 0.08 - y_ref)
    groin_tuck = math.exp(-(((z_norm - 0.06) / 0.12) ** 2)) * 0.078
    cd = clamp((z_norm - 0.68) / 0.32, 0.0, 1.0)
    chest_drop = cd * cd * (3.0 - 2.0 * cd) * 0.058
    target_y = y * 0.87 + groin_tuck - chest_drop
    y = lerp(y, target_y, lower_blend)

    # Soft muscular flank contours (folded lower thigh haunch + subtle scapular roll)
    flank = smoothstep(0.06, 0.52, abs(x))
    scapula = math.exp(-(((z_norm - 0.72 + y * 0.045) / 0.12) ** 2))
    hip = math.exp(-(((z_norm - 0.24 + y * 0.068) / 0.16) ** 2))
    lower = 1.0 - smoothstep(-0.46, 0.16, y)
    tuck = math.exp(-(((z_norm - 0.50) / 0.16) ** 2))
    x *= 1.0 + flank * (scapula * 0.052 + hip * (0.055 + lower * 0.13) - tuck * 0.028)
    y += flank * (scapula * (0.032 - lower * 0.105) - hip * lower * 0.090)
    y += lower * tuck * 0.052

    sacral_drop = ((1.0 - smoothstep(0.0, 0.24, z_norm)) ** 1.55) * 0.078
    y -= sacral_drop
    pelvic_cap = 1.0 - smoothstep(0.0, 0.18, z_norm)
    y += pelvic_cap * (y + sacral_drop) * 0.34
    if z_norm < 0.09:
        tb = smoothstep(0.0, 0.09, z_norm)
        x *= 0.96 + tb * 0.04
        y *= 0.94 + tb * 0.06

    if z_norm > 0.60:
        neck_t = smoothstep(0.60, 0.99, z_norm)
        x *= 1.0 - neck_t * 0.26
        y *= 1.0 - neck_t * 0.12

    return np.array([x, y, z], dtype=np.float64)


def deform_head_point(v: np.ndarray) -> np.ndarray:
    """Deform unit sphere into living murine cranium, cheek masseters, brow & mystacial pads."""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    z_norm = (z + 1.0) * 0.5

    tip_zone = smoothstep(0.82, 1.0, z_norm)
    ring_r = math.sqrt(max(0.0, 1.0 - z * z))
    blunt = 1.0 + tip_zone * 0.36 * (1.0 - ring_r)
    x *= blunt
    y *= blunt
    z -= tip_zone * tip_zone * 0.044

    # Sleek tapered murine rostrum with gently domed cranium & fuller soft cheeks
    rostral = smoothstep(0.22, 1.0, z_norm)
    x *= (1.0 - 0.63 * rostral) * PROP["snoutWidth"] * 0.78
    dorsal_mask = smoothstep(-0.14, 0.24, y)
    vert_base = lerp(0.50, 0.83, dorsal_mask)
    y *= (1.0 - 0.50 * rostral) * vert_base
    z *= PROP["snoutLength"] * 1.10
    y -= z_norm * 0.122

    # Seamless occipital sweep + realistic murine masseter cheek fullness below the eye
    occ_blend = smoothstep(0.02, 0.56, z_norm)
    x *= 0.89 + occ_blend * 0.11
    y *= 0.91 + occ_blend * 0.09
    cheek = math.exp(-(((z_norm - 0.44) / 0.19) ** 2))
    lower_mask = 1.0 - smoothstep(-0.14, 0.18, y)
    x *= 1.0 + cheek * lower_mask * PROP["cheekFullness"] * 0.32

    # Retrognathic tucked rodent mandible & soft throat chin
    ventral = 1.0 - smoothstep(-0.20, 0.04, y)
    jaw_tuck = smoothstep(0.36, 0.96, z_norm)
    x *= 1.0 - ventral * jaw_tuck * 0.32
    y += ventral * smoothstep(0.46, 0.98, z_norm) * 0.082
    chin = math.exp(-(((z_norm - 0.82) / 0.08) ** 2))
    y -= ventral * chin * 0.012
    overhang = smoothstep(0.74, 1.0, z_norm)
    z -= ventral * overhang * 0.072

    # Sculpted orbital fossa & soft expressive supraorbital brow ridge
    orbit_z = math.exp(-(((z_norm - 0.63) / 0.11) ** 2))
    orbit_y = math.exp(-(((y - 0.12) / 0.14) ** 2))
    lat_mask = smoothstep(0.12, 0.32, abs(x))
    x *= 1.0 - orbit_z * orbit_y * lat_mask * 0.115
    brow_z = math.exp(-(((z_norm - 0.61) / 0.12) ** 2))
    brow_y = math.exp(-(((y - 0.27) / 0.095) ** 2))
    x *= 1.0 + brow_z * brow_y * lat_mask * 0.062
    y += brow_z * brow_y * lat_mask * 0.032

    # Plump bilateral mystacial whisker-pad cushions framing a split sub-nasal philtrum
    pad_z = math.exp(-(((z_norm - 0.84) / 0.090) ** 2))
    pad_y = math.exp(-(((y + 0.088) / 0.088) ** 2))
    pad_lat = smoothstep(0.018, 0.10, abs(x))
    x *= 1.0 + pad_z * pad_y * pad_lat * 0.34
    y -= pad_z * pad_y * pad_lat * 0.012

    philtrum_c = math.exp(-((x / 0.014) ** 2))
    philtrum_z = smoothstep(0.90, 0.99, z_norm) * math.exp(
        -(((y + 0.080) / 0.055) ** 2)
    )
    z += (0.026 - 0.022 * philtrum_c) * philtrum_z

    oral_x = math.exp(-((x / 0.052) ** 2))
    oral_y = math.exp(-(((y + 0.178) / 0.052) ** 2))
    oral_z = smoothstep(0.80, 0.95, z_norm)
    z -= oral_x * oral_y * oral_z * 0.042

    # Dorsal cranial vault -> delicate nasofrontal slope -> graceful slightly arched nasal bridge
    dorsal = smoothstep(-0.02, 0.22, y)
    cranium = math.exp(-(((z_norm - 0.34) / 0.26) ** 2))
    y += dorsal * cranium * 0.110
    nasal_stop = math.exp(-(((z_norm - 0.64) / 0.11) ** 2))
    y -= dorsal * nasal_stop * 0.030
    nasal = math.exp(-(((z_norm - 0.82) / 0.13) ** 2))
    y += dorsal * nasal * 0.054

    temporal = math.exp(-(((z_norm - 0.26) / 0.14) ** 2))
    temporal_h = smoothstep(-0.10, 0.44, y)
    x *= 1.0 + temporal * temporal_h * 0.048
    zygo_z = math.exp(-(((z_norm - 0.48) / 0.11) ** 2))
    zygo_y = math.exp(-(((y + 0.01) / 0.10) ** 2))
    x *= 1.0 + zygo_z * zygo_y * 0.036

    return np.array([x, y, z], dtype=np.float64)


def sample_deformed_head(src_dir: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return deformed position & outward unit normal on head surface."""
    s = src_dir / max(np.linalg.norm(src_dir), 1e-12)
    axis = np.array([0.0, 1.0, 0.0]) if abs(s[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
    t1 = np.cross(s, axis)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(s, t1)
    t2 /= np.linalg.norm(t2)
    eps = 2.5e-4
    p0 = deform_head_point(s)
    pa = deform_head_point((s + eps * t1) / np.linalg.norm(s + eps * t1))
    pb = deform_head_point((s + eps * t2) / np.linalg.norm(s + eps * t2))
    n = np.cross(pa - p0, pb - p0)
    n_len = np.linalg.norm(n)
    n = n / n_len if n_len > 1e-12 else s
    if np.dot(n, s) < 0:
        n = -n
    return p0, n


class HeadSurfaceAtlas:
    """Precomputed head surface lookup for sub-millimeter organ anchoring."""

    def __init__(self) -> None:
        thetas = np.linspace(0.02, math.pi - 0.02, 56)
        phis = np.linspace(0.0, 2.0 * math.pi, 112, endpoint=False)
        sources = []
        pts = []
        for th in thetas:
            st, ct = math.sin(th), math.cos(th)
            for ph in phis:
                src = np.array([st * math.cos(ph), st * math.sin(ph), ct])
                sources.append(src)
                pts.append(deform_head_point(src))
        self.sources = np.asarray(sources, dtype=np.float64)
        self.pts = np.asarray(pts, dtype=np.float64)

        nose_p, nose_n = sample_deformed_head(np.array([0.0, 0.035, 1.0]))
        tip_z = float(nose_p[2])
        self.anchors: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            "nose": (nose_p, nose_n),
            "mouth": self.find(x=0.0, y=float(nose_p[1]) - 0.140, z=tip_z - 0.12),
            "eyeL": self.find(x=0.58, y=0.185, z=0.39 * PROP["snoutLength"]),
            "eyeR": self.find(x=-0.58, y=0.185, z=0.39 * PROP["snoutLength"]),
            # Mystacial pads positioned lower & anterior so whiskers never sweep across cornea!
            "padL": self.find(x=0.25, y=float(nose_p[1]) - 0.068, z=tip_z - 0.15),
            "padR": self.find(x=-0.25, y=float(nose_p[1]) - 0.068, z=tip_z - 0.15),
            "earL": self.find(x=0.47, y=0.30, z=PROP["earSetBack"] + 0.01),
            "earR": self.find(x=-0.47, y=0.30, z=PROP["earSetBack"] + 0.01),
        }

    def find(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        z: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        cost = np.zeros(len(self.pts), dtype=np.float64)
        if x is not None:
            cost += (self.pts[:, 0] - x) ** 2
        if y is not None:
            cost += (self.pts[:, 1] - y) ** 2
        if z is not None:
            cost += (self.pts[:, 2] - z) ** 2
        idx = int(np.argmin(cost))
        return sample_deformed_head(self.sources[idx])


def shape_pinna_point(
    x: float, y: float, depth_mul: float = 1.0, z_lift: float = 0.0, side_sign: int = 1
) -> np.ndarray:
    """Deeply cupped tulip-shaped murine pinna with scrolled anterior helix & tragus folds."""
    radius = min(1.0, math.hypot(x, y))
    xm = (
        x * side_sign
    )  # xm < 0 medial/anterior helix, xm > 0 lateral/posterior outer margin
    lower_open = smoothstep(-0.98, 0.12, y)
    # Gently rounded organic petal-oval murine pinna flaring from tucked basal conchal funnel
    funnel_taper = 0.15 + 0.85 * (lower_open**0.72)
    crown_w = 0.94 + smoothstep(0.14, 0.86, y) * 0.03 - smoothstep(0.72, 1.0, y) * 0.07
    mid_full = math.exp(-(((y - 0.04) / 0.70) ** 2))
    rim = smoothstep(0.76, 1.0, radius)
    # Subtle natural biological rim undulation so helix is never a rigid compass circle
    rim_ang = math.atan2(y, xm)
    bio_wave = 1.0 + rim * (
        0.022 * math.sin(rim_ang * 3.0 + 0.7) + 0.012 * math.cos(rim_ang * 5.0 - 0.4)
    )

    lat_mask = 0.5 * (1.0 + math.tanh(xm * 2.5))
    lat_full = (
        lat_mask
        * abs(xm)
        * (mid_full * 0.055 - math.exp(-(((y + 0.44) / 0.26) ** 2)) * 0.042)
    )
    apex_sweep = side_sign * smoothstep(-0.20, 0.96, y) * 0.048
    px = (
        x * (0.88 + mid_full * 0.07) * funnel_taper * crown_w * bio_wave
        + side_sign * lat_full
        + apex_sweep
    )
    py = (y * 0.99 - 0.025 * smoothstep(0.45, 1.0, y)) * bio_wave

    # Graceful shallow-cupped conchal saucer + visible External Auditory Meatus + tragus/antitragus/antihelix
    concha_bowl = math.exp(-((xm + 0.03) ** 2 * 2.2 + (y + 0.20) ** 2 * 1.9))
    # Deeply recessed External Auditory Meatus positioned visibly inside the open ventral conchal bowl
    canal_pit = math.exp(-((xm - 0.03) ** 2 * 18.0 + (y + 0.22) ** 2 * 16.0))
    canal_throat = math.exp(-((xm - 0.03) ** 2 * 48.0 + (y + 0.23) ** 2 * 42.0))
    upper_scapha = max(0.0, 1.0 - radius * radius) * smoothstep(-0.35, 0.58, y)
    upper_cup_mask = smoothstep(-0.48, 0.30, y)
    side_curl = (x * x) * (0.155 * upper_cup_mask + 0.060)
    medial_curl = (
        smoothstep(0.20, 0.98, -xm)
        * smoothstep(-0.25, 0.50, y)
        * (1.0 - smoothstep(0.62, 0.98, y) * 0.52)
        * 0.082
    )
    ant_base_tuck = smoothstep(0.06, 0.88, -xm) * smoothstep(0.10, 0.90, -y) * 0.115
    crown_back = smoothstep(0.42, 1.0, y) * 0.042
    antihelix_d = math.hypot((xm - 0.04) * 1.15, (y + 0.04) * 0.95) - 0.52
    antihelix_arc = math.exp(-(antihelix_d * antihelix_d) * 38.0) * smoothstep(
        -0.46, 0.48, y
    )
    plica_ridge = math.exp(
        -((xm + 0.02) ** 2 * 5.2 + (y + 0.10 - xm * 0.16) ** 2 * 44.0)
    )
    # Sculpted anterior Tragus & posterior Antitragus cartilaginous baffles framing the meatus!
    tragus_lobe = math.exp(-((xm + 0.24) ** 2 * 22.0 + (y + 0.20) ** 2 * 24.0))
    antitragus_lobe = math.exp(-((xm - 0.27) ** 2 * 22.0 + (y + 0.23) ** 2 * 24.0))
    stem_recess = smoothstep(0.36, 0.98, -y) * 0.195

    pz = (
        -concha_bowl * 0.36
        - canal_pit * 0.26
        - canal_throat * 0.22
        - upper_scapha * 0.18
        + side_curl
        + medial_curl
        - ant_base_tuck
        - crown_back
        + rim * 0.068
        + antihelix_arc * 0.125
        + plica_ridge * 0.095
        + tragus_lobe * 0.145
        + antitragus_lobe * 0.110
        - stem_recess
    ) * depth_mul + z_lift
    return np.array([px, py, pz], dtype=np.float64)


def tail_radius_at(frac: float, thickness: float = 1.0) -> float:
    f = clamp(frac, 0.0, 1.0)
    taper = clamp(PROP["tailTaper"] * 0.84, 0.25, 0.82)
    shaft = max(0.20, 1.0 - (f**0.84) * taper)
    root_blend = 1.0 - smoothstep(0.0, 0.26, f)
    tip_round = 1.0 - smoothstep(0.92, 1.0, f) * 0.32
    return max(0.017, 0.106 * shaft * (1.0 + root_blend * 0.56) * tip_round * thickness)


# ---------------------------------------------------------------------------
# Mesh construction helpers (all vertices output in Blender meters)
# ---------------------------------------------------------------------------
def build_mesh_object(
    name: str,
    verts: List[Tuple[float, float, float]],
    faces: List[Tuple[int, ...]],
    uvs: Optional[List[Tuple[float, float]]] = None,
    collection: Optional[bpy.types.Collection] = None,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    if uvs is not None:
        uv_layer = mesh.uv_layers.new(name="UVMap")
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                vi = mesh.loops[li].vertex_index
                uv_layer.data[li].uv = uvs[vi]
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.collection).objects.link(obj)
    return obj


def create_deformed_uv_sphere_mesh(
    name: str,
    deform_fn: Callable[[np.ndarray], np.ndarray],
    u_segs: int = 64,
    v_segs: int = 48,
    offset_t: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale_t: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    rot_euler_t: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    collection: Optional[bpy.types.Collection] = None,
) -> bpy.types.Object:
    verts: List[Tuple[float, float, float]] = []
    uvs: List[Tuple[float, float]] = []
    faces: List[Tuple[int, ...]] = []
    rot_m = Euler(rot_euler_t, "XYZ").to_matrix()

    for iv in range(v_segs + 1):
        v = iv / v_segs
        theta = v * math.pi
        st, ct = math.sin(theta), math.cos(theta)
        if iv == 0 or iv == v_segs:
            p = deform_fn(np.array([0.0, 0.0, 1.0 if iv == 0 else -1.0]))
            p_v = Vector((p[0] * scale_t[0], p[1] * scale_t[1], p[2] * scale_t[2]))
            p_v = rot_m @ p_v + Vector(offset_t)
            bv = t2b_vec(p_v.x, p_v.y, p_v.z)
            verts.append((bv.x, bv.y, bv.z))
            uvs.append((0.5, v))
        else:
            for iu in range(u_segs):
                u = iu / u_segs
                phi = u * 2.0 * math.pi
                src = np.array([st * math.cos(phi), st * math.sin(phi), ct])
                p = deform_fn(src)
                p_v = Vector((p[0] * scale_t[0], p[1] * scale_t[1], p[2] * scale_t[2]))
                p_v = rot_m @ p_v + Vector(offset_t)
                bv = t2b_vec(p_v.x, p_v.y, p_v.z)
                verts.append((bv.x, bv.y, bv.z))
                uvs.append((u, v))

    for iu in range(u_segs):
        iu_next = (iu + 1) % u_segs
        faces.append((0, 1 + iu, 1 + iu_next))
    for iv in range(1, v_segs - 1):
        row0 = 1 + (iv - 1) * u_segs
        row1 = 1 + iv * u_segs
        for iu in range(u_segs):
            iu_next = (iu + 1) % u_segs
            faces.append((row0 + iu, row1 + iu, row1 + iu_next, row0 + iu_next))
    bottom_pole = len(verts) - 1
    last_row = 1 + (v_segs - 2) * u_segs
    for iu in range(u_segs):
        iu_next = (iu + 1) % u_segs
        faces.append((last_row + iu, bottom_pole, last_row + iu_next))

    obj = build_mesh_object(name, verts, faces, uvs, collection=collection)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return obj


def create_tube_along_points(
    name: str,
    centers_t: List[Vector],
    radii_t: List[Tuple[float, float]],
    radial_segs: int = 20,
    cap_ends: bool = True,
    collection: Optional[bpy.types.Collection] = None,
) -> bpy.types.Object:
    n = len(centers_t)
    verts: List[Tuple[float, float, float]] = []
    uvs: List[Tuple[float, float]] = []
    faces: List[Tuple[int, ...]] = []

    tangents: List[Vector] = []
    for i in range(n):
        if i == 0:
            t = (centers_t[1] - centers_t[0]).normalized()
        elif i == n - 1:
            t = (centers_t[-1] - centers_t[-2]).normalized()
        else:
            t = (centers_t[i + 1] - centers_t[i - 1]).normalized()
        tangents.append(t)

    ref = (
        Vector((1.0, 0.0, 0.0))
        if abs(tangents[0].x) < 0.85
        else Vector((0.0, 1.0, 0.0))
    )
    u_vec = tangents[0].cross(ref).normalized()
    v_vec = tangents[0].cross(u_vec).normalized()

    frames: List[Tuple[Vector, Vector]] = [(u_vec, v_vec)]
    for i in range(1, n):
        rot_q = tangents[i - 1].rotation_difference(tangents[i])
        u_vec = (rot_q @ u_vec).normalized()
        v_vec = tangents[i].cross(u_vec).normalized()
        frames.append((u_vec, v_vec))

    for i in range(n):
        c = centers_t[i]
        rx, ry = radii_t[i]
        u_ax, v_ax = frames[i]
        v_uv = i / max(1, n - 1)
        for s in range(radial_segs):
            ang = (s / radial_segs) * 2.0 * math.pi
            pt = c + u_ax * (math.cos(ang) * rx) + v_ax * (math.sin(ang) * ry)
            bv = t2b_vec(pt.x, pt.y, pt.z)
            verts.append((bv.x, bv.y, bv.z))
            uvs.append((s / radial_segs, v_uv))

    for i in range(n - 1):
        r0 = i * radial_segs
        r1 = (i + 1) * radial_segs
        for s in range(radial_segs):
            sn = (s + 1) % radial_segs
            faces.append((r0 + s, r0 + sn, r1 + sn, r1 + s))

    if cap_ends:
        c0 = centers_t[0] - tangents[0] * (0.5 * min(radii_t[0]))
        b0 = t2b_vec(c0.x, c0.y, c0.z)
        idx0 = len(verts)
        verts.append((b0.x, b0.y, b0.z))
        uvs.append((0.5, 0.0))
        for s in range(radial_segs):
            sn = (s + 1) % radial_segs
            faces.append((idx0, sn, s))

        c1 = centers_t[-1] + tangents[-1] * (0.5 * min(radii_t[-1]))
        b1 = t2b_vec(c1.x, c1.y, c1.z)
        idx1 = len(verts)
        verts.append((b1.x, b1.y, b1.z))
        uvs.append((0.5, 1.0))
        last = (n - 1) * radial_segs
        for s in range(radial_segs):
            sn = (s + 1) % radial_segs
            faces.append((idx1, last + s, last + sn))

    obj = build_mesh_object(name, verts, faces, uvs, collection=collection)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return obj


# ---------------------------------------------------------------------------
# Anatomical Organ Builders
# ---------------------------------------------------------------------------
def get_head_transform() -> Tuple[Vector, Vector]:
    """Return (head_center_t, head_scale_t) in Three.js body space."""
    chonk = 0.94
    head_center = Vector((0.0, 0.26 * chonk, PROP["bodyLength"] * 0.92))
    hs = PROP["headSize"]
    head_scale = Vector((hs * 0.92, hs * 0.94, hs * 1.04))
    return head_center, head_scale


def head_local_to_body_t(pt_h: np.ndarray | Vector) -> Vector:
    hc, hs = get_head_transform()
    return Vector((pt_h[0] * hs.x + hc.x, pt_h[1] * hs.y + hc.y, pt_h[2] * hs.z + hc.z))


def build_unified_body_mesh(
    collection: bpy.types.Collection,
    tail_centers_t: List[Vector],
) -> bpy.types.Object:
    """Fuse torso, full nape, cranium, crouched tucked forelimbs, folded haunches & tail root."""
    temp_objs: List[bpy.types.Object] = []

    # 1. Crouched low-slung torso
    torso = create_deformed_uv_sphere_mesh(
        "Tmp_Torso",
        deform_body_point,
        u_segs=64,
        v_segs=48,
        scale_t=(0.95, 0.94, 1.0),
        collection=collection,
    )
    temp_objs.append(torso)

    # 2. Sleek anatomical cervical nape bridging thorax (z=1.05) -> occiput (z=2.02)
    #    Strictly nested inside the cranial vault (zero brow ledge!) while blending cheeks smoothly
    neck_pts = []
    neck_rads = []
    for i in range(14):
        t = i / 13.0
        eased = t * t * (3.0 - 2.0 * t)
        arch = math.sin(t * math.pi)
        z = lerp(1.05, 2.02, t)
        y = lerp(0.06, 0.20, eased) + arch * 0.055
        rx = lerp(0.64, 0.50, eased)
        ry = lerp(0.64, 0.47, eased)
        neck_pts.append(Vector((0.0, y, z)))
        neck_rads.append((rx, ry))
    temp_objs.append(
        create_tube_along_points("Tmp_Neck", neck_pts, neck_rads, 24, True, collection)
    )

    # 3. Sculpted Cranium & Tapered Muzzle
    hc, hs = get_head_transform()
    head = create_deformed_uv_sphere_mesh(
        "Tmp_Head",
        deform_head_point,
        u_segs=72,
        v_segs=56,
        offset_t=(hc.x, hc.y, hc.z),
        scale_t=(hs.x, hs.y, hs.z),
        collection=collection,
    )
    temp_objs.append(head)

    # 4. Naturally Crouched Forelimbs (deep pectoral/scapular mantle + tucked elbow under chest
    #    + delicate forearm angling gently forward & slightly inward to dainty hands!)
    for side_sign, tag in ((1, "L"), (-1, "R")):
        # Natural living slight forepaw stride asymmetry (+L slightly forward ~3.5mm)
        z_stride = 0.12 if side_sign > 0 else -0.06
        fl_pts = [
            Vector((side_sign * 0.28, 0.04, PROP["bodyLength"] * 0.60)),
            Vector((side_sign * 0.34, -0.18, PROP["bodyLength"] * 0.62)),
            Vector(
                (side_sign * 0.38, -0.50, PROP["bodyLength"] * 0.51)
            ),  # Tucked elbow!
            Vector(
                (side_sign * 0.37, -0.74, PROP["bodyLength"] * 0.62 + z_stride * 0.6)
            ),
            Vector(
                (side_sign * 0.36, -0.90, PROP["bodyLength"] * 0.69 + z_stride)
            ),  # Delicate furred wrist
        ]
        fl_rads = [
            (0.28, 0.32),
            (0.24, 0.28),
            (0.175, 0.195),
            (0.112, 0.118),
            (0.062, 0.058),
        ]
        temp_objs.append(
            create_tube_along_points(
                f"Tmp_Forelimb_{tag}", fl_pts, fl_rads, 18, True, collection
            )
        )

    # 5. Folded Muscular Hindlimbs (broad low-slung thigh haunch tucked into rear flank,
    #    flexed stifle forward, gastrocnemius calf tapering to low grounded calcaneal hock!)
    for side_sign, tag in ((1, "L"), (-1, "R")):
        hl_pts = [
            Vector((side_sign * 0.48, 0.02, -PROP["bodyLength"] * 0.34)),
            Vector(
                (side_sign * 0.60, -0.20, -PROP["bodyLength"] * 0.30)
            ),  # Broad thigh
            Vector(
                (side_sign * 0.61, -0.46, -PROP["bodyLength"] * 0.19)
            ),  # Flexed knee
            Vector((side_sign * 0.57, -0.72, -PROP["bodyLength"] * 0.32)),  # Calf
            Vector((side_sign * 0.55, -0.90, -PROP["bodyLength"] * 0.40)),  # Low hock
        ]
        hl_rads = [
            (0.35, 0.39),
            (0.33, 0.37),
            (0.205, 0.235),
            (0.140, 0.165),
            (0.072, 0.075),
        ]
        temp_objs.append(
            create_tube_along_points(
                f"Tmp_Hindlimb_{tag}", hl_pts, hl_rads, 20, True, collection
            )
        )

    # 6. Fleshy Sacral Tail Root seamlessly bridging low rump into tail base
    root_pts = [Vector((0.0, -0.18, -PROP["bodyLength"] * 0.85))] + tail_centers_t[:8]
    root_rads = [(0.36, 0.32)] + [
        (
            tail_radius_at(i / 64.0, PROP["tailThickness"]) * (1.30 - i * 0.038),
            tail_radius_at(i / 64.0, PROP["tailThickness"]) * (1.24 - i * 0.034),
        )
        for i in range(8)
    ]
    temp_objs.append(
        create_tube_along_points(
            "Tmp_SacralRoot", root_pts, root_rads, 20, True, collection
        )
    )

    bpy.ops.object.select_all(action="DESELECT")
    for o in temp_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = temp_objs[0]
    bpy.ops.object.join()
    body = bpy.context.active_object
    body.name = "Mouse_Body_Mesh"

    # High-resolution Voxel Remesh for watertight organic muscle fusion (0.43 mm)
    remesh = body.modifiers.new("VoxelFuse", "REMESH")
    remesh.mode = "VOXEL"
    remesh.voxel_size = 0.00043
    remesh.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=remesh.name)

    smooth = body.modifiers.new("OrganicSmooth", "CORRECTIVE_SMOOTH")
    smooth.factor = 0.80
    smooth.iterations = 20
    smooth.smooth_type = "LENGTH_WEIGHTED"
    bpy.ops.object.modifier_apply(modifier=smooth.name)

    if len(body.data.polygons) > 54000:
        dec = body.modifiers.new("CleanPolyCount", "DECIMATE")
        dec.ratio = 48000.0 / float(len(body.data.polygons))
        bpy.ops.object.modifier_apply(modifier=dec.name)

    body.data.polygons.foreach_set("use_smooth", [True] * len(body.data.polygons))

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.008)
    bpy.ops.object.mode_set(mode="OBJECT")

    return body


def build_rhinarium(
    head_atlas: HeadSurfaceAtlas, collection: bpy.types.Collection
) -> bpy.types.Object:
    """Build macro-detailed split-philtrum murine rhinarium with comma nares & upper-lip cleft."""
    u_segs, v_segs = 128, 80
    verts: List[Tuple[float, float, float]] = []
    uvs: List[Tuple[float, float]] = []
    faces: List[Tuple[int, ...]] = []

    nose_p, nose_n = head_atlas.anchors["nose"]
    nose_scale = Vector((0.82, 0.78, 0.80))
    nose_pos_h = nose_p - nose_n * 0.012
    z_ax = Vector((0.0, 0.0, 1.0))
    fwd = Vector((nose_n[0], nose_n[1], nose_n[2])).lerp(z_ax, 0.72).normalized()
    q_orient = z_ax.rotation_difference(fwd)

    cavity_vals: List[float] = []

    for iv in range(v_segs + 1):
        v = iv / v_segs
        lat = (v - 0.5) * math.pi - 0.32 * math.sin((v - 0.5) * 2.0 * math.pi)
        h = math.sin(lat)
        clat = math.cos(lat)
        for iu in range(u_segs):
            u = iu / u_segs
            lon = (u - 0.5) * 2.0 * math.pi - 0.62 * math.sin((u - 0.5) * 2.0 * math.pi)
            # Crisp heart/Y-shaped murine rhinarium (broad upper nasal bridge, deep split philtrum)
            x = math.sin(lon) * clat * (0.118 + 0.020 * h)
            y = h * 0.086
            z = math.cos(lon) * clat * 0.102
            front = smoothstep(0.0, 0.026, z)
            midline = math.exp(-((x / 0.010) ** 2))
            cleft = midline * (1.0 - smoothstep(-0.36, 0.52, h))
            # Paired ventral Labium superius (split upper-lip) cushions flanking the philtrum
            lip_cushion = math.exp(-(((abs(x) - 0.044) / 0.032) ** 2)) * math.exp(
                -(((h + 0.58) / 0.34) ** 2)
            )
            # Crisp comma-shaped lateral External Nares opening anterolaterally with raised alar rim
            dx = (abs(x) - 0.056) / 0.031
            dy = (y - 0.005 - 0.020 * dx + 0.004 * dx * dx) / 0.0135
            r = math.hypot(dx, dy / max(0.26, 1.0 - 0.18 * dx))
            hollow = 1.0 - smoothstep(0.32, 1.02, r)
            rim = math.exp(-(((r - 1.22) / 0.34) ** 2))
            upper = smoothstep(-0.60, 0.65, dy)
            wing = math.exp(-(((abs(x) - 0.075) / 0.038) ** 2) - ((y / 0.046) ** 2))
            depth = z + front * (
                0.014 * wing
                + 0.012 * lip_cushion
                + (0.007 + 0.008 * upper) * rim
                - 0.054 * hollow
                - 0.022 * cleft
            )
            py = (
                y
                - front * 0.005 * upper * rim
                + 0.012 * midline * max(0.0, -h)
                - front * 0.006 * lip_cushion
            )

            p_loc = Vector((x * nose_scale.x, py * nose_scale.y, depth * nose_scale.z))
            p_h = q_orient @ p_loc + Vector(nose_pos_h)
            p_b = head_local_to_body_t(p_h)
            bv = t2b_vec(p_b.x, p_b.y, p_b.z)
            verts.append((bv.x, bv.y, bv.z))
            uvs.append((u, v))
            # Deep dark realistic nostril vestibules & crisp philtrum cleft AO
            shade = (1.0 - front * (0.72 * cleft)) * (
                1.0 - 0.96 * front * (1.0 - smoothstep(0.36, 1.08, r))
            )
            cavity_vals.append(clamp(shade, 0.02, 1.0))

    for iv in range(v_segs):
        r0 = iv * u_segs
        r1 = (iv + 1) * u_segs
        for iu in range(u_segs):
            iun = (iu + 1) % u_segs
            faces.append((r0 + iu, r0 + iun, r1 + iun, r1 + iu))

    obj = build_mesh_object("Mouse_Rhinarium", verts, faces, uvs, collection=collection)
    col_attr = obj.data.color_attributes.new("cavity", "FLOAT_COLOR", "POINT")
    c_flat = np.empty(len(cavity_vals) * 4, dtype=np.float32)
    c_flat[0::4] = cavity_vals
    c_flat[1::4] = cavity_vals
    c_flat[2::4] = cavity_vals
    c_flat[3::4] = 1.0
    col_attr.data.foreach_set("color", c_flat)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return obj


def build_pinna_ear(
    side_sign: int,
    head_atlas: HeadSurfaceAtlas,
    collection: bpy.types.Collection,
    asymmetry_tilt: float = 0.0,
) -> bpy.types.Object:
    """Build deeply cupped dual-material pinna (slot 0: inner concha, slot 1: outer back/rim)."""
    tag = "L" if side_sign > 0 else "R"
    rings, segs = 32, 96
    surf_verts = 1 + rings * segs
    raw_pts: List[np.ndarray] = []
    uvs: List[Tuple[float, float]] = []

    def thickness_at(x: float, y: float, nr: float) -> float:
        root_mass = math.exp(-(x * x * 4.5 + (y + 0.78) ** 2 * 10.0))
        return 0.0085 + (1.0 - nr) * 0.010 + root_mass * 0.022

    for side in (0, 1):
        for ring in range(rings + 1):
            nr = ring / rings
            count = 1 if ring == 0 else segs
            for seg in range(count):
                ang = (seg / segs) * 2.0 * math.pi
                x = math.cos(ang) * nr
                y = math.sin(ang) * nr
                pt = shape_pinna_point(x, y, 1.0, 0.0, side_sign)
                if side == 1:
                    pt[2] -= thickness_at(x, y, nr)
                raw_pts.append(pt)
                uvs.append((0.5 + x * 0.5, 0.5 + y * 0.5))

    mid_start = len(raw_pts)
    for seg in range(segs):
        ang = (seg / segs) * 2.0 * math.pi
        x, y = math.cos(ang), math.sin(ang)
        base_pt = shape_pinna_point(x, y, 1.0, 0.0, side_sign)
        in_pt = shape_pinna_point(x * 0.97, y * 0.97, 1.0, 0.0, side_sign)
        dx, dy = base_pt[0] - in_pt[0], base_pt[1] - in_pt[1]
        dlen = math.hypot(dx, dy) or 1.0
        th = thickness_at(x, y, 1.0)
        raw_pts.append(
            np.array(
                [
                    base_pt[0] + (dx / dlen) * th * 0.42,
                    base_pt[1] + (dy / dlen) * th * 0.42,
                    base_pt[2] - th * 0.50,
                ]
            )
        )
        uvs.append((0.5 + x * 0.5, 0.5 + y * 0.5))

    faces: List[Tuple[int, ...]] = []
    face_mat_idx: List[int] = []

    # Material slot 0: concave inner conchal bowl (translucent veined skin + dark ear canal)
    for seg in range(segs):
        sn = (seg + 1) % segs
        faces.append((0, 1 + seg, 1 + sn))
        face_mat_idx.append(0)
        for ring in range(1, rings):
            st = 1 + (ring - 1) * segs
            faces.append((st + seg, st + segs + seg, st + segs + sn, st + sn))
            face_mat_idx.append(0)

    # Material slot 1: convex posterior outer back + rolled helix rim (darker pigmented skin)
    for seg in range(segs):
        sn = (seg + 1) % segs
        faces.append((surf_verts, surf_verts + 1 + sn, surf_verts + 1 + seg))
        face_mat_idx.append(1)
        for ring in range(1, rings):
            st = surf_verts + 1 + (ring - 1) * segs
            faces.append((st + seg, st + sn, st + segs + sn, st + segs + seg))
            face_mat_idx.append(1)
    outer_f = surf_verts - segs
    outer_b = surf_verts + outer_f
    for seg in range(segs):
        sn = (seg + 1) % segs
        faces.append((outer_f + seg, mid_start + seg, mid_start + sn, outer_f + sn))
        face_mat_idx.append(1)
        faces.append((mid_start + seg, outer_b + seg, outer_b + sn, mid_start + sn))
        face_mat_idx.append(1)

    # Natural organic murine ear posture: delicate pear-cupped petals seated seamlessly in temple fur!
    s = PROP["earSize"] * 0.72
    opening_yaw = 0.24 + PROP["earYaw"] * 0.24
    ear_p, ear_n = head_atlas.anchors["earL" if side_sign > 0 else "earR"]
    ear_origin_h = Vector(ear_p) - Vector(ear_n) * 0.145
    ear_rot = Euler(
        (-0.18 + asymmetry_tilt, side_sign * opening_yaw, side_sign * -0.44), "XYZ"
    ).to_matrix()
    ear_scale = Vector((s * 0.92, s * 0.98, s * 0.60))

    verts: List[Tuple[float, float, float]] = []
    for pt in raw_pts:
        p_loc = Vector((pt[0], pt[1] + 0.86, pt[2]))
        p_scaled = Vector(
            (p_loc.x * ear_scale.x, p_loc.y * ear_scale.y, p_loc.z * ear_scale.z)
        )
        p_h = ear_rot @ p_scaled + ear_origin_h
        p_b = head_local_to_body_t(p_h)
        bv = t2b_vec(p_b.x, p_b.y, p_b.z)
        verts.append((bv.x, bv.y, bv.z))

    obj = build_mesh_object(
        f"Mouse_Ear_{tag}", verts, faces, uvs, collection=collection
    )
    obj.data.polygons.foreach_set("material_index", face_mat_idx)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return obj


def build_eye_assembly(
    side_sign: int,
    head_atlas: HeadSurfaceAtlas,
    collection: bpy.types.Collection,
) -> Tuple[
    bpy.types.Object, bpy.types.Object, bpy.types.Object, bpy.types.Object, Vector
]:
    """Build two-layer optical eye + wet tear meniscus bead + delicate almond eyelids."""
    tag = "L" if side_sign > 0 else "R"
    r = PROP["eyeSize"] * 1.05
    eye_p, eye_n = head_atlas.anchors["eyeL" if side_sign > 0 else "eyeR"]
    fwd_pref = Vector((side_sign * 0.78, 0.12, 0.63)).normalized()
    out_dir = Vector(eye_n).lerp(fwd_pref, 0.44).normalized()
    eye_center_h = Vector(eye_p) - out_dir * (r * 0.34)
    z_ax = Vector((0.0, 0.0, 1.0))
    q_eye = z_ax.rotation_difference(out_dir) @ Quaternion(
        (0.0, 0.0, 1.0), side_sign * 0.055
    )
    eye_scale = Vector((1.04, 0.94, PROP["eyeProtrusion"] * 0.96))

    def to_world_b(p_local: Vector) -> Tuple[float, float, float]:
        p_h = q_eye @ p_local + eye_center_h
        p_b = head_local_to_body_t(p_h)
        bv = t2b_vec(p_b.x, p_b.y, p_b.z)
        return (bv.x, bv.y, bv.z)

    def make_globe(
        name: str, scale_mul: float, u_segs: int = 56, v_segs: int = 36
    ) -> bpy.types.Object:
        verts: List[Tuple[float, float, float]] = []
        uvs: List[Tuple[float, float]] = []
        faces: List[Tuple[int, ...]] = []
        for iv in range(v_segs + 1):
            theta = (iv / v_segs) * math.pi
            st, ct = math.sin(theta), math.cos(theta)
            if iv == 0 or iv == v_segs:
                pz = 1.0 if iv == 0 else -1.0
                p_loc = Vector((0.0, 0.0, pz * r * eye_scale.z * scale_mul))
                verts.append(to_world_b(p_loc))
                uvs.append((0.5, 0.5))
            else:
                for iu in range(u_segs):
                    phi = (iu / u_segs) * 2.0 * math.pi
                    lx, ly, lz = st * math.cos(phi), st * math.sin(phi), ct
                    p_loc = Vector(
                        (
                            lx * r * eye_scale.x * scale_mul,
                            ly * r * eye_scale.y * scale_mul,
                            lz * r * eye_scale.z * scale_mul,
                        )
                    )
                    verts.append(to_world_b(p_loc))
                    uvs.append((0.5 + 0.50 * lx, 0.5 + 0.50 * ly))
        for iu in range(u_segs):
            iun = (iu + 1) % u_segs
            faces.append((0, 1 + iu, 1 + iun))
        for iv in range(1, v_segs - 1):
            r0 = 1 + (iv - 1) * u_segs
            r1 = 1 + iv * u_segs
            for iu in range(u_segs):
                iun = (iu + 1) % u_segs
                faces.append((r0 + iu, r1 + iu, r1 + iun, r0 + iun))
        bp = len(verts) - 1
        lr = 1 + (v_segs - 2) * u_segs
        for iu in range(u_segs):
            iun = (iu + 1) % u_segs
            faces.append((lr + iu, bp, lr + iun))
        o = build_mesh_object(name, verts, faces, uvs, collection=collection)
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(o.data)
        bm.free()
        o.data.update()
        return o

    iris_obj = make_globe(f"Mouse_Eye_Iris_{tag}", 1.00)
    cornea_obj = make_globe(f"Mouse_Eye_Cornea_{tag}", 1.015)

    # Delicate sculpted almond eyelids + glistening tear meniscus bead along inner margin!
    lid_rows = [0.0, 0.02, 0.05, 0.10, 0.17, 0.26, 0.38, 0.52, 0.68, 0.84, 1.0]
    cols = 48
    l_verts: List[Tuple[float, float, float]] = []
    l_uvs: List[Tuple[float, float]] = []
    l_faces: List[Tuple[int, ...]] = []
    cornea_s = eye_scale * 1.017

    meniscus_ring_pts: List[Vector] = []

    for lid_idx, sign in enumerate((1, -1)):
        base_v = len(l_verts)
        for j, t in enumerate(lid_rows):
            for i in range(cols + 1):
                angle = math.pi * (i / cols - 0.5)
                u = math.sin(angle)
                span = math.cos(angle)
                corner = 0.045 * side_sign * u
                open_e = corner + (0.88 if sign > 0 else -0.84) * (span**1.18) * (
                    1.0 + 0.05 * side_sign * u
                )
                corner_w = 0.96 + 0.015 * side_sign * u
                lx = lerp(corner_w, 1.10, t) * u
                ly = lerp(open_e, sign * 1.08 * span, t)
                rad = math.hypot(lx, ly)
                lz = (
                    math.sqrt(max(0.0, 1.0 - rad * rad))
                    if rad < 0.94
                    else math.sqrt(max(0.0, 1.0 - 0.94 * 0.94)) - (rad - 0.94) * 1.35
                )
                fold = math.exp(-(((t - 0.16) / 0.11) ** 2))
                depth = lz + 0.012 + 0.014 * fold - 0.22 * (t**1.30)
                p_loc = Vector(
                    (r * cornea_s.x * lx, r * cornea_s.y * ly, r * cornea_s.z * depth)
                )
                l_verts.append(to_world_b(p_loc))
                l_uvs.append((i / cols, t))
                # Collect closed almond rim curve nestled cleanly along outer eyelid margin!
                if j == 0 and i < cols:
                    idx_ord = i if sign > 0 else (cols - 1 - i)
                    ang_m = math.pi * (idx_ord / cols - 0.5)
                    um, spm = math.sin(ang_m), math.cos(ang_m)
                    cm = 0.045 * side_sign * um
                    em = cm + (0.88 if sign > 0 else -0.84) * (spm**1.18) * (
                        1.0 + 0.05 * side_sign * um
                    )
                    lxm = (0.96 + 0.015 * side_sign * um) * um
                    lym = em
                    rm = math.hypot(lxm, lym)
                    lzm = (
                        math.sqrt(max(0.0, 1.0 - rm * rm))
                        if rm < 0.94
                        else math.sqrt(max(0.0, 1.0 - 0.94 * 0.94)) - (rm - 0.94) * 1.35
                    )
                    meniscus_ring_pts.append(
                        Vector(
                            (
                                r * cornea_s.x * lxm * 0.992,
                                r * cornea_s.y * lym * 0.992,
                                r * cornea_s.z * (lzm + 0.004),
                            )
                        )
                    )
        stride = cols + 1
        for j in range(len(lid_rows) - 1):
            for i in range(cols):
                a = base_v + j * stride + i
                b = a + 1
                c = a + stride + 1
                d = a + stride
                l_faces.append((a, b, c, d) if sign < 0 else (a, d, c, b))

    eyelid_obj = build_mesh_object(
        f"Mouse_Eyelid_{tag}", l_verts, l_faces, l_uvs, collection=collection
    )
    bm = bmesh.new()
    bm.from_mesh(eyelid_obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(eyelid_obj.data)
    bm.free()
    eyelid_obj.data.update()

    # Build hairline wet liquid tear-meniscus loop nestled delicately along the eyelid/cornea junction!
    m_verts: List[Tuple[float, float, float]] = []
    m_faces: List[Tuple[int, ...]] = []
    m_segs = 8
    m_rad = r * 0.015
    n_m = len(meniscus_ring_pts)
    for idx in range(n_m):
        p_prev = meniscus_ring_pts[(idx - 1) % n_m]
        p_cur = meniscus_ring_pts[idx]
        p_next = meniscus_ring_pts[(idx + 1) % n_m]
        tang = (p_next - p_prev).normalized()
        nrm_out = p_cur.normalized()
        binrm = tang.cross(nrm_out).normalized()
        nrm_o = binrm.cross(tang).normalized()
        for s in range(m_segs):
            a = (s / m_segs) * 2.0 * math.pi
            pt = p_cur + nrm_o * (math.cos(a) * m_rad) + binrm * (math.sin(a) * m_rad)
            m_verts.append(to_world_b(pt))
    for idx in range(n_m):
        r0 = idx * m_segs
        r1 = ((idx + 1) % n_m) * m_segs
        for s in range(m_segs):
            sn = (s + 1) % m_segs
            m_faces.append((r0 + s, r0 + sn, r1 + sn, r1 + s))
    meniscus_obj = build_mesh_object(
        f"Mouse_Tear_Meniscus_{tag}", m_verts, m_faces, None, collection=collection
    )
    bm = bmesh.new()
    bm.from_mesh(meniscus_obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(meniscus_obj.data)
    bm.free()
    meniscus_obj.data.update()

    eye_world_center = t2b_vec(*head_local_to_body_t(eye_center_h))
    return iris_obj, cornea_obj, eyelid_obj, meniscus_obj, eye_world_center


def build_mouth_and_incisors(
    head_atlas: HeadSurfaceAtlas, collection: bpy.types.Collection
) -> Tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    """Build split Labium superius/inferius cushions, recessed oral cleft & hypselodont incisors."""
    mouth_p, mouth_n = head_atlas.anchors["mouth"]
    mouth_pos_h = Vector(mouth_p) - Vector(mouth_n) * 0.022
    z_ax = Vector((0.0, 0.0, 1.0))
    m_fwd = (
        Vector(mouth_n).lerp(Vector((0.0, -0.26, 0.96)).normalized(), 0.45).normalized()
    )
    q_m = z_ax.rotation_difference(m_fwd)

    def place_tooth(
        name: str,
        x_off: float,
        y_off: float,
        z_off: float,
        width: float,
        height: float,
        depth: float,
        direction: float,
    ) -> bpy.types.Object:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=6, use_grid_fill=True)
        uv_layer = bm.loops.layers.uv.new("UVMap")
        for v in bm.verts:
            vx, vy, vz = v.co.x * width, v.co.y * height, v.co.z * depth
            s = clamp(0.5 - direction * vy / height, 0.0, 1.0)
            xn = vx * 2.0 / width
            front = vz / depth + 0.5
            # Curved hypselodont rodent chisel profile (convex labial enamel, beveled lingual dentin)
            vz += (
                0.30 * (1.0 - xn * xn) + 0.24 * math.sin(s * math.pi) - 0.16 * s * s
            ) * depth
            vy += (
                direction * height * (s**3.5) * (0.30 * (1.0 - front) + 0.06 * xn * xn)
            )
            vx *= 0.90 + 0.10 * math.sin(math.pi * s)
            p_loc = Vector(((vx + x_off) * 0.78, vy + y_off, vz + z_off - 0.008))
            p_h = q_m @ p_loc + mouth_pos_h
            p_b = head_local_to_body_t(p_h)
            v.co = t2b_vec(p_b.x, p_b.y, p_b.z)
        for face in bm.faces:
            for loop in face.loops:
                # Store labial-front vs bevel UV so shader renders amber labial enamel + ivory chisel edge
                loop[uv_layer].uv = (
                    0.5 + clamp(loop.vert.normal.y * -0.5, -0.5, 0.5),
                    clamp(0.5 + loop.vert.normal.z * 0.5, 0.0, 1.0),
                )
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        o = bpy.data.objects.new(name, mesh)
        collection.objects.link(o)
        return o

    # Upper pair (broader curved amber-enamel incisors) & lower pair (slender steeper chisel incisors)
    teeth = [
        place_tooth("Tmp_UI_L", 0.0115, 0.008, 0.010, 0.023, 0.036, 0.016, 1.0),
        place_tooth("Tmp_UI_R", -0.0115, 0.008, 0.010, 0.023, 0.036, 0.016, 1.0),
        place_tooth("Tmp_LI_L", 0.0090, -0.022, 0.002, 0.018, 0.034, 0.013, -1.0),
        place_tooth("Tmp_LI_R", -0.0090, -0.022, 0.002, 0.018, 0.034, 0.013, -1.0),
    ]
    bpy.ops.object.select_all(action="DESELECT")
    for t in teeth:
        t.select_set(True)
    bpy.context.view_layer.objects.active = teeth[0]
    bpy.ops.object.join()
    incisors = bpy.context.active_object
    incisors.name = "Mouse_Incisors"

    def recess_deform(v: np.ndarray) -> np.ndarray:
        x, y, z = float(v[0]) * 0.044, float(v[1]) * 0.010, float(v[2]) * 0.014
        side = x / 0.044
        y *= 1.0 - 0.70 * side * side
        z -= 0.016 * side * side
        p_loc = Vector((x * 0.68, y - 0.022, z - 0.042))
        p_h = q_m @ p_loc + mouth_pos_h
        p_b = head_local_to_body_t(p_h)
        return np.array([p_b.x, p_b.y, p_b.z], dtype=np.float64)

    cleft = create_deformed_uv_sphere_mesh(
        "Mouse_Oral_Cleft", recess_deform, u_segs=28, v_segs=16, collection=collection
    )

    # Sculpted pink Labium inferius (lower lip cushion) + split Labium superius inner margins
    def lower_lip_deform(v: np.ndarray) -> np.ndarray:
        x, y, z = float(v[0]) * 0.042, float(v[1]) * 0.018, float(v[2]) * 0.022
        arch = -0.008 * ((x / 0.042) ** 2)
        p_loc = Vector((x * 0.85, y - 0.042 + arch, z - 0.012))
        p_h = q_m @ p_loc + mouth_pos_h
        p_b = head_local_to_body_t(p_h)
        return np.array([p_b.x, p_b.y, p_b.z], dtype=np.float64)

    lower_lip = create_deformed_uv_sphere_mesh(
        "Mouse_Lower_Lip",
        lower_lip_deform,
        u_segs=32,
        v_segs=18,
        collection=collection,
    )
    return incisors, cleft, lower_lip


def build_paw(
    is_fore: bool,
    side_sign: int,
    anchor_t: Vector,
    yaw_t: float,
    collection: bpy.types.Collection,
) -> Tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    """Build dainty handed murine manus (4 digits+pollex) or pes (5 digits+heel) with knuckle folds."""
    tag = f"{'Fore' if is_fore else 'Hind'}_{'L' if side_sign > 0 else 'R'}"
    paw_scale = PROP["forePawSize"] if is_fore else PROP["hindPawSize"]
    rot_y = Euler((0.0, yaw_t, 0.0), "XYZ").to_matrix()

    skin_parts: List[bpy.types.Object] = []
    pad_parts: List[bpy.types.Object] = []
    claw_parts: List[bpy.types.Object] = []

    def local_to_body(v_loc: Vector) -> Vector:
        return rot_y @ v_loc + anchor_t

    def add_ellipsoid(
        target_list: List[bpy.types.Object],
        name: str,
        center: Tuple[float, float, float],
        radii: Tuple[float, float, float],
        deform_extra: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        segs: Tuple[int, int] = (20, 14),
    ) -> None:
        def fn(v: np.ndarray) -> np.ndarray:
            p = np.array(
                [v[0] * radii[0], v[1] * radii[1], v[2] * radii[2]], dtype=np.float64
            )
            if deform_extra is not None:
                p = deform_extra(p)
            pb = local_to_body(
                Vector((p[0] + center[0], p[1] + center[1], p[2] + center[2]))
            )
            return np.array([pb.x, pb.y, pb.z], dtype=np.float64)

        target_list.append(
            create_deformed_uv_sphere_mesh(
                name, fn, u_segs=segs[0], v_segs=segs[1], collection=collection
            )
        )

    if is_fore:

        def shape_hand(p: np.ndarray) -> np.ndarray:
            zn = clamp((p[2] / 0.098 + 1.0) * 0.5, 0.0, 1.0)
            xn = clamp(p[0] / 0.098, -1.0, 1.0)
            is_d = p[1] > 0.0
            ray = (
                (max(0.0, math.cos(xn * math.pi * 3.5)) ** 2) * 0.006 * zn
                if is_d
                else 0.0
            )
            x = p[0] * (0.54 + zn * 0.42) * paw_scale
            y = (
                p[1] * (0.34 if is_d else 0.42) * (1.0 - zn * 0.14)
                + ray
                - zn * zn * 0.022
            )
            z = p[2] * 1.24 * paw_scale
            return np.array([x, y, z], dtype=np.float64)

        add_ellipsoid(
            skin_parts,
            f"Tmp_DHand_{tag}",
            (0.0, -0.020, 0.045),
            (0.098, 0.098, 0.098),
            shape_hand,
            (28, 22),
        )
        add_ellipsoid(
            skin_parts,
            f"Tmp_CBridge_{tag}",
            (0.0, 0.002, -0.036),
            (0.058, 0.045, 0.092),
            None,
            (18, 14),
        )
        add_ellipsoid(
            skin_parts,
            f"Tmp_Pollex_{tag}",
            (-side_sign * 0.068 * paw_scale, -0.044, 0.032 * paw_scale),
            (0.017 * paw_scale, 0.013, 0.022 * paw_scale),
            None,
            (14, 12),
        )
        # Vestigial Pollex (Digit I) flat keratin nail plate (distinct from curved claws on II-V!)
        add_ellipsoid(
            claw_parts,
            f"Tmp_PollexNail_{tag}",
            (-side_sign * 0.076 * paw_scale, -0.038, 0.040 * paw_scale),
            (0.011 * paw_scale, 0.0045, 0.013 * paw_scale),
            None,
            (12, 10),
        )
        # Subtle recessed palmar base beneath the 5 discrete raised Palmar Pads
        add_ellipsoid(
            skin_parts,
            f"Tmp_PalmBase_{tag}",
            (0.0, -0.046, 0.048 * paw_scale),
            (0.056 * paw_scale, 0.016, 0.068 * paw_scale),
        )
        # 2 Proximal Carpal Palmar Pads: Hypothenar (lateral) & Thenar (medial)
        add_ellipsoid(
            pad_parts,
            f"Tmp_CPad_Hypo_{tag}",
            (side_sign * 0.030 * paw_scale, -0.062, -0.004 * paw_scale),
            (0.024 * paw_scale, 0.015, 0.028 * paw_scale),
            None,
            (16, 12),
        )
        add_ellipsoid(
            pad_parts,
            f"Tmp_TPad_Thenar_{tag}",
            (-side_sign * 0.032 * paw_scale, -0.062, 0.002 * paw_scale),
            (0.022 * paw_scale, 0.015, 0.026 * paw_scale),
            None,
            (16, 12),
        )
        # 3 Distal Interdigital Palmar Pads (between digits II-III, III-IV, IV-V -> 5 pads total!)
        for pi in range(3):
            u_ip = pi - 1.0
            add_ellipsoid(
                pad_parts,
                f"Tmp_IPad_{tag}_{pi}",
                (
                    side_sign * u_ip * 0.034 * paw_scale,
                    -0.068,
                    (0.096 - abs(u_ip) * 0.010) * paw_scale,
                ),
                (0.020 * paw_scale, 0.014, 0.022 * paw_scale),
                None,
                (16, 12),
            )
    else:

        def shape_foot(p: np.ndarray) -> np.ndarray:
            zn = clamp((p[2] / 0.118 + 1.0) * 0.5, 0.0, 1.0)
            xn = clamp(p[0] / 0.118, -1.0, 1.0)
            is_d = p[1] > 0.0
            wp = 0.50 + (zn**0.85) * 0.36
            # Visible dorsal extensor metatarsal tendon ridges under thin translucent hindpaw skin
            ray = (
                (max(0.0, math.cos(xn * math.pi * 4.6)) ** 2)
                * 0.011
                * smoothstep(0.18, 0.90, zn)
                if is_d
                else 0.0
            )
            x = p[0] * wp * paw_scale
            y = (
                p[1] * ((0.30 if is_d else 0.38) + (1.0 - zn) * 0.07)
                + ray
                + math.sin(zn * math.pi) * 0.008
                - zn * 0.018
            )
            z = p[2] * 1.78 * paw_scale
            return np.array([x, y, z], dtype=np.float64)

        add_ellipsoid(
            skin_parts,
            f"Tmp_DFoot_{tag}",
            (0.0, -0.018, 0.080),
            (0.118, 0.118, 0.118),
            shape_foot,
            (36, 26),
        )
        # Elongated Tarsus & prominent Calcaneus heel prominence
        add_ellipsoid(
            skin_parts,
            f"Tmp_TBridge_{tag}",
            (0.0, -0.004, -0.150),
            (0.064, 0.052, 0.156),
            None,
            (22, 16),
        )
        add_ellipsoid(
            skin_parts,
            f"Tmp_Calcaneus_{tag}",
            (0.0, -0.036, -0.228 * paw_scale),
            (0.042 * paw_scale, 0.034, 0.058 * paw_scale),
            None,
            (18, 14),
        )
        # Subtle recessed plantar sole skin framing the 6 discrete raised Plantar Pads
        add_ellipsoid(
            skin_parts,
            f"Tmp_SoleBase_{tag}",
            (0.0, -0.048, 0.055),
            (0.062 * paw_scale, 0.016, 0.184 * paw_scale),
        )
        # 2 Staggered Proximal Plantar (Tarsal/Metatarsal) Pads
        add_ellipsoid(
            pad_parts,
            f"Tmp_ProxPlantar_Med_{tag}",
            (-side_sign * 0.026 * paw_scale, -0.066, 0.038 * paw_scale),
            (0.022 * paw_scale, 0.015, 0.028 * paw_scale),
            None,
            (16, 12),
        )
        add_ellipsoid(
            pad_parts,
            f"Tmp_ProxPlantar_Lat_{tag}",
            (side_sign * 0.024 * paw_scale, -0.066, -0.018 * paw_scale),
            (0.022 * paw_scale, 0.015, 0.028 * paw_scale),
            None,
            (16, 12),
        )
        # 4 Distal Interdigital Plantar Pads (between digits I-II, II-III, III-IV, IV-V -> 6 pads total!)
        for pi in range(4):
            u = pi - 1.5
            add_ellipsoid(
                pad_parts,
                f"Tmp_HPad_{tag}_{pi}",
                (
                    side_sign * u * 0.030 * paw_scale,
                    -0.069,
                    (0.172 - abs(u) * 0.016) * paw_scale,
                ),
                (0.020 * paw_scale, 0.014, 0.023 * paw_scale),
                None,
                (16, 12),
            )

    spread = (0.035 if is_fore else 0.032) * paw_scale
    digit_specs = (
        [
            (-1.44, 0.018, 0.90, -0.24, 0.92),
            (-0.46, 0.000, 1.10, -0.05, 0.98),
            (0.52, 0.004, 1.04, 0.09, 0.96),
            (1.46, 0.028, 0.78, 0.28, 0.86),
        ]
        if is_fore
        else [
            (-1.88, 0.068, 0.64, -0.34, 0.88),
            (-0.94, 0.014, 0.98, -0.11, 0.95),
            (0.00, 0.000, 1.12, 0.00, 0.98),
            (0.94, 0.012, 1.00, 0.11, 0.95),
            (1.84, 0.038, 0.76, 0.28, 0.86),
        ]
    )

    for di, (x_mul, z_back, len_mul, d_yaw, rad_mul) in enumerate(digit_specs):
        toe_len = (0.158 if is_fore else 0.214) * len_mul * paw_scale
        toe_r = (0.0142 if is_fore else 0.0162) * rad_mul
        tx0 = side_sign * x_mul * spread
        tz0 = ((0.105 if is_fore else 0.185) - z_back) * paw_scale
        ty0 = (-0.038 if is_fore else -0.042) - z_back * 0.05
        d_rot = Euler((0.08, side_sign * d_yaw, 0.0), "XYZ").to_matrix()

        # High-detail articulated murine digits with crisp phalangeal knuckle rings & skin folds!
        t_pts: List[Vector] = []
        t_rads: List[Tuple[float, float]] = []
        for s in range(21):
            frac = s / 20.0
            arch = 0.015 * math.sin(frac * math.pi) - 0.033 * frac * frac
            knuckle_bump = (
                0.22 * math.exp(-(((frac - 0.34) / 0.075) ** 2))
                + 0.18 * math.exp(-(((frac - 0.67) / 0.075) ** 2))
                + 0.24 * math.exp(-(((frac - 0.94) / 0.10) ** 2))
            )
            # Crisp murine digital transverse epidermal skin-fold rings visible under macro zoom!
            skin_folds = 0.065 * math.sin(frac * math.pi * 13.0) * (1.0 - 0.45 * frac)
            taper = 1.14 - 0.44 * frac + knuckle_bump + skin_folds
            p_d = d_rot @ Vector((0.0, arch, frac * toe_len)) + Vector((tx0, ty0, tz0))
            t_pts.append(local_to_body(p_d))
            t_rads.append((toe_r * taper, toe_r * taper * 0.90))
        skin_parts.append(
            create_tube_along_points(
                f"Tmp_Toe_{tag}_{di}", t_pts, t_rads, 16, True, collection
            )
        )

        tip_pad_loc = d_rot @ Vector((0.0, -0.040, toe_len * 0.90)) + Vector(
            (tx0, ty0, tz0)
        )
        add_ellipsoid(
            pad_parts,
            f"Tmp_DPad_{tag}_{di}",
            (tip_pad_loc.x, tip_pad_loc.y, tip_pad_loc.z),
            (toe_r * 1.10, toe_r * 0.68, toe_r * 1.50),
            None,
            (12, 10),
        )

        # Curved translucent keratin claws (ungues) with UV gradient for pink vascular quick core
        c_len = (0.048 if is_fore else 0.058) * (0.9 + len_mul * 0.12)
        c_r = toe_r * 0.56
        c_pts: List[Vector] = []
        c_rads: List[Tuple[float, float]] = []
        for s in range(11):
            f = s / 10.0
            cy = -0.019 - (f**1.85) * 0.027 + 0.006 * math.sin(f * math.pi)
            cz = toe_len * 0.90 + f * c_len
            p_c = d_rot @ Vector((0.0, cy, cz)) + Vector((tx0, ty0, tz0))
            c_pts.append(local_to_body(p_c))
            rx = max(0.0009, c_r * (0.94 - f * 0.90))
            ry = max(0.0011, c_r * (1.18 - f * 0.93))
            c_rads.append((rx, ry))
        claw_parts.append(
            create_tube_along_points(
                f"Tmp_Claw_{tag}_{di}", c_pts, c_rads, 12, True, collection
            )
        )

    def join_parts(parts: List[bpy.types.Object], final_name: str) -> bpy.types.Object:
        bpy.ops.object.select_all(action="DESELECT")
        for p in parts:
            p.select_set(True)
        bpy.context.view_layer.objects.active = parts[0]
        bpy.ops.object.join()
        o = bpy.context.active_object
        o.name = final_name
        o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
        return o

    return (
        join_parts(skin_parts, f"Mouse_Paw_Skin_{tag}"),
        join_parts(pad_parts, f"Mouse_Paw_Pads_{tag}"),
        join_parts(claw_parts, f"Mouse_Paw_Claws_{tag}"),
    )


def compute_tail_curve_t(pose: str = "alert") -> List[Vector]:
    """Generate natural S-curved grounded murine tail centerline in Three.js units."""
    n_pts = 72
    total_len = 6.18 * PROP["tailLength"]
    floor_y = -0.995
    base = Vector((0.0, -0.24, -PROP["bodyLength"] * 0.92))
    pts: List[Vector] = []

    sweep_amp = 1.52 if pose != "rearing" else 0.95
    for i in range(n_pts):
        f = i / (n_pts - 1)
        r_here = tail_radius_at(f, PROP["tailThickness"])
        z = base.z - f * total_len * (0.92 - 0.06 * math.sin(f * math.pi))
        x = sweep_amp * (smoothstep(0.04, 0.72, f) ** 1.22) - 0.38 * math.sin(
            f * math.pi * 1.48
        ) * smoothstep(0.16, 1.0, f)
        descend = smoothstep(0.0, 0.32, f)
        y_target = lerp(base.y, floor_y + r_here * 0.94, descend)
        y_target += smoothstep(0.84, 1.0, f) * 0.040
        y = max(floor_y + r_here * 0.92, y_target)
        pts.append(Vector((x, y, z)))
    return pts


def build_scaled_tail(
    tail_centers_t: List[Vector], collection: bpy.types.Collection
) -> bpy.types.Object:
    """Build high-resolution murine tail with 188 geometric annular epidermal scale rings."""
    n_rings = 240
    rad_segs = 40
    src = np.array([[p.x, p.y, p.z] for p in tail_centers_t], dtype=np.float64)
    t_src = np.linspace(0.0, 1.0, len(src))
    t_dst = np.linspace(0.0, 1.0, n_rings)
    centers = [
        Vector(
            (
                float(np.interp(t, t_src, src[:, 0])),
                float(np.interp(t, t_src, src[:, 1])),
                float(np.interp(t, t_src, src[:, 2])),
            )
        )
        for t in t_dst
    ]

    tangents = []
    for i in range(n_rings):
        if i == 0:
            t = (centers[1] - centers[0]).normalized()
        elif i == n_rings - 1:
            t = (centers[-1] - centers[-2]).normalized()
        else:
            t = (centers[i + 1] - centers[i - 1]).normalized()
        tangents.append(t)

    verts: List[Tuple[float, float, float]] = []
    uvs: List[Tuple[float, float]] = []
    faces: List[Tuple[int, ...]] = []

    for i in range(n_rings):
        f = i / (n_rings - 1)
        c = centers[i]
        t_ax = tangents[i]
        up_ref = Vector((0.0, 1.0, 0.0))
        right_ax = t_ax.cross(up_ref).normalized()
        up_ax = right_ax.cross(t_ax).normalized()
        base_r = tail_radius_at(f, PROP["tailThickness"])

        scale_env = smoothstep(0.03, 0.11, f) * (1.0 - smoothstep(0.95, 1.0, f))
        ring_phase = (f * 188.0) % 1.0
        ring_bump = (ring_phase**0.62 - 0.5) * 0.044 * scale_env

        # Duplicate circumferential seam vertex (rad_segs + 1) so u wraps cleanly 0.0 -> 1.0
        # with ZERO backward UV interpolation stripe along the dorsal ridge!
        for s in range(rad_segs + 1):
            u = s / rad_segs
            ang = ((s % rad_segs) / rad_segs) * 2.0 * math.pi
            stagger = 0.5 if (int(f * 188.0) % 2) else 0.0
            tile_bump = (
                math.sin((u * 22.0 + stagger) * 2.0 * math.pi) * 0.014 * scale_env
            )
            r_local = base_r * (1.0 + ring_bump + tile_bump)
            pt = (
                c
                + up_ax * (math.cos(ang) * r_local)
                + right_ax * (math.sin(ang) * r_local)
            )
            bv = t2b_vec(pt.x, pt.y, pt.z)
            verts.append((bv.x, bv.y, bv.z))
            uvs.append((u, f))

    stride = rad_segs + 1
    for i in range(n_rings - 1):
        r0 = i * stride
        r1 = (i + 1) * stride
        for s in range(rad_segs):
            faces.append((r0 + s, r0 + s + 1, r1 + s + 1, r1 + s))

    tip_c = centers[-1] + tangents[-1] * (
        tail_radius_at(1.0, PROP["tailThickness"]) * 0.75
    )
    bt = t2b_vec(tip_c.x, tip_c.y, tip_c.z)
    tip_idx = len(verts)
    verts.append((bt.x, bt.y, bt.z))
    uvs.append((0.5, 1.0))
    last = (n_rings - 1) * stride
    for s in range(rad_segs):
        faces.append((tip_idx, last + s, last + s + 1))

    obj = build_mesh_object("Mouse_Tail", verts, faces, uvs, collection=collection)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return obj


# ---------------------------------------------------------------------------
# Photorealistic Cycles Shaders (AgX + Packed Biological Maps + Principled Hair)
# ---------------------------------------------------------------------------
def enable_nodes(datablock: Any) -> bpy.types.NodeTree:
    """Enable shader nodes cleanly across Blender 4.x and 5.x without deprecation noise."""
    if getattr(datablock, "node_tree", None) is None and hasattr(
        datablock, "use_nodes"
    ):
        datablock.use_nodes = True
    return datablock.node_tree


def build_hair_material(
    name: str,
    strain: Dict[str, Any],
    *,
    mode: str = "guard",
) -> bpy.types.Material:
    """Create Cycles Principled Hair BSDF for undercoat, guard, facial, flyaway, whisker, or tail."""
    mat = bpy.data.materials.new(name)
    nt = enable_nodes(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (700, 0)

    hair = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    hair.location = (360, 0)
    hair.model = "CHIANG"
    hair.parametrization = "COLOR"

    if mode == "whisker":
        hi_w = nt.nodes.new("ShaderNodeHairInfo")
        ramp_w = nt.nodes.new("ShaderNodeValToRGB")
        ramp_w.color_ramp.elements[0].position = 0.0
        ramp_w.color_ramp.elements[0].color = (*strain["whisker_root"], 1.0)
        ramp_w.color_ramp.elements[1].position = 0.68
        ramp_w.color_ramp.elements[1].color = (*strain["whisker_color"], 1.0)
        nt.links.new(hi_w.outputs["Intercept"], ramp_w.inputs["Fac"])
        nt.links.new(ramp_w.outputs["Color"], hair.inputs["Color"])
        hair.inputs["Roughness"].default_value = 0.16
        hair.inputs["Radial Roughness"].default_value = 0.22
        hair.inputs["Coat"].default_value = 0.68
        hair.inputs["IOR"].default_value = 1.56
        if "Random Roughness" in hair.inputs:
            hair.inputs["Random Roughness"].default_value = 0.08
        nt.links.new(hair.outputs["BSDF"], out.inputs["Surface"])
        return mat

    if mode == "flyaway":
        # Subtle fine backlit contour halo hairs (soft roughness, zero blown-out specular blobs!)
        hi_f = nt.nodes.new("ShaderNodeHairInfo")
        ramp_f = nt.nodes.new("ShaderNodeValToRGB")
        ramp_f.color_ramp.elements[0].position = 0.0
        ramp_f.color_ramp.elements[0].color = (*strain["coat_root"], 1.0)
        ramp_f.color_ramp.elements[1].position = 0.72
        ramp_f.color_ramp.elements[1].color = (*strain["flyaway_color"], 1.0)
        nt.links.new(hi_f.outputs["Intercept"], ramp_f.inputs["Fac"])
        nt.links.new(ramp_f.outputs["Color"], hair.inputs["Color"])
        hair.inputs["Roughness"].default_value = 0.34
        hair.inputs["Radial Roughness"].default_value = 0.38
        hair.inputs["Coat"].default_value = 0.16
        hair.inputs["IOR"].default_value = 1.55
        nt.links.new(hair.outputs["BSDF"], out.inputs["Surface"])
        return mat

    hair_info = nt.nodes.new("ShaderNodeHairInfo")
    hair_info.location = (-650, 120)

    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "fur_tint"
    attr.location = (-650, -140)

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-360, 160)
    cr = ramp.color_ramp
    cr.interpolation = "B_SPLINE"

    if mode == "tail":
        cr.elements[0].position = 0.0
        cr.elements[0].color = (*strain["coat_mid"], 1.0)
        cr.elements[1].position = 1.0
        cr.elements[1].color = (*strain["coat_tip"], 1.0)
        nt.links.new(hair_info.outputs["Intercept"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], hair.inputs["Color"])
        hair.inputs["Roughness"].default_value = 0.34
        hair.inputs["Radial Roughness"].default_value = 0.38
        hair.inputs["Coat"].default_value = 0.22
        nt.links.new(hair.outputs["BSDF"], out.inputs["Surface"])
        return mat

    if mode == "ear_fuzz":
        # Ultra-fine matte dusky velvet down carpeting outer pinna & helix margin (zero shiny flecks!)
        hi_e = nt.nodes.new("ShaderNodeHairInfo")
        ramp_e = nt.nodes.new("ShaderNodeValToRGB")
        if strain["is_albino"]:
            c0 = (0.78, 0.72, 0.66, 1.0)
            c1 = (0.88, 0.84, 0.79, 1.0)
        else:
            eo = strain["ear_outer"]
            c0 = (eo[0] * 0.45, eo[1] * 0.42, eo[2] * 0.40, 1.0)
            c1 = (eo[0] * 1.05, eo[1] * 0.96, eo[2] * 0.88, 1.0)
        ramp_e.color_ramp.elements[0].position = 0.0
        ramp_e.color_ramp.elements[0].color = c0
        ramp_e.color_ramp.elements[1].position = 0.80
        ramp_e.color_ramp.elements[1].color = c1
        nt.links.new(hi_e.outputs["Intercept"], ramp_e.inputs["Fac"])
        nt.links.new(ramp_e.outputs["Color"], hair.inputs["Color"])
        hair.inputs["Roughness"].default_value = 0.56
        hair.inputs["Radial Roughness"].default_value = 0.58
        hair.inputs["Coat"].default_value = 0.04
        hair.inputs["IOR"].default_value = 1.54
        nt.links.new(hair.outputs["BSDF"], out.inputs["Surface"])
        return mat

    if mode == "facial":
        # Identical warm agouti tonal balance to crown/cheek guard coat (zero face-to-crown seam!)
        fc = strain["coat_face"]
        if strain["is_agouti"]:
            cr.elements[0].position = 0.0
            cr.elements[0].color = (*strain["coat_root"], 1.0)
            e1 = cr.elements.new(0.24)
            e1.color = (*strain["coat_root"], 1.0)
            e2 = cr.elements.new(0.50)
            e2.color = (*strain["coat_mid"], 1.0)
            e3 = cr.elements.new(0.74)
            e3.color = (
                strain["coat_mid"][0] * 1.12,
                strain["coat_mid"][1] * 0.98,
                strain["coat_mid"][2] * 0.80,
                1.0,
            )
            cr.elements[-1].position = 0.94
            cr.elements[-1].color = (*strain["coat_tip"], 1.0)
        else:
            cr.elements[0].position = 0.0
            cr.elements[0].color = (*strain["coat_root"], 1.0)
            e1 = cr.elements.new(0.45)
            e1.color = (*fc, 1.0)
            cr.elements[-1].position = 0.96
            cr.elements[-1].color = (*strain["coat_tip"], 1.0)
    elif strain["is_agouti"] and mode == "guard":
        # Authentic 3-band wild-type murine agouti shaft: dark slate -> warm ochre -> dark umber tip
        cr.elements[0].position = 0.0
        cr.elements[0].color = (*strain["coat_root"], 1.0)
        e1 = cr.elements.new(0.38)
        e1.color = (*strain["coat_root"], 1.0)
        e2 = cr.elements.new(0.60)
        e2.color = (*strain["coat_mid"], 1.0)
        e3 = cr.elements.new(0.78)
        e3.color = (
            strain["coat_mid"][0] * 1.15,
            strain["coat_mid"][1] * 1.00,
            strain["coat_mid"][2] * 0.80,
            1.0,
        )
        cr.elements[-1].position = 0.94
        cr.elements[-1].color = (*strain["coat_tip"], 1.0)
    elif strain["is_agouti"]:
        cr.elements[0].position = 0.0
        cr.elements[0].color = (*strain["coat_root"], 1.0)
        e1 = cr.elements.new(0.55)
        e1.color = (*strain["undercoat_color"], 1.0)
        cr.elements[-1].position = 1.0
        cr.elements[-1].color = (
            strain["coat_mid"][0] * 0.62,
            strain["coat_mid"][1] * 0.54,
            strain["coat_mid"][2] * 0.46,
            1.0,
        )
    else:
        cr.elements[0].position = 0.0
        cr.elements[0].color = (*strain["coat_root"], 1.0)
        e1 = cr.elements.new(0.55)
        e1.color = (*strain["coat_mid"], 1.0)
        cr.elements[-1].position = 1.0
        cr.elements[-1].color = (*strain["coat_tip"], 1.0)

    nt.links.new(hair_info.outputs["Intercept"], ramp.inputs["Fac"])

    shaft_col_out = ramp.outputs["Color"]
    if strain["is_agouti"] and mode in ("guard", "facial"):
        # Authentic wild-type murine monotrich ticking (34% torso guard, 28% facial for unified hue)
        thresh = 0.66 if mode == "guard" else 0.72
        tick_cmp = nt.nodes.new("ShaderNodeMath")
        tick_cmp.operation = "GREATER_THAN"
        tick_cmp.inputs[1].default_value = thresh
        nt.links.new(hair_info.outputs["Random"], tick_cmp.inputs[0])
        tick_mix = nt.nodes.new("ShaderNodeMix")
        tick_mix.data_type = "RGBA"
        tick_mix.inputs["B"].default_value = (0.011, 0.008, 0.006, 1.0)
        nt.links.new(tick_cmp.outputs["Value"], tick_mix.inputs["Factor"])
        nt.links.new(ramp.outputs["Color"], tick_mix.inputs["A"])
        shaft_col_out = tick_mix.outputs["Result"]

    # Blend shaft banding with regional countershading attribute (fur_tint)
    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.blend_type = "MIX"
    mix_col.location = (-20, 40)
    nt.links.new(attr.outputs["Alpha"], mix_col.inputs["Factor"])
    nt.links.new(attr.outputs["Color"], mix_col.inputs["A"])
    nt.links.new(shaft_col_out, mix_col.inputs["B"])

    # Per-strand melanin & subtle saturation jitter
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.location = (160, 40)
    val_map = nt.nodes.new("ShaderNodeMapRange")
    val_map.location = (-20, -160)
    val_map.inputs["From Min"].default_value = 0.0
    val_map.inputs["From Max"].default_value = 1.0
    val_map.inputs["To Min"].default_value = 0.78 if not strain["is_albino"] else 0.93
    val_map.inputs["To Max"].default_value = 1.24 if not strain["is_albino"] else 1.05
    nt.links.new(hair_info.outputs["Random"], val_map.inputs["Value"])
    nt.links.new(val_map.outputs["Result"], hsv.inputs["Value"])
    nt.links.new(mix_col.outputs["Result"], hsv.inputs["Color"])

    nt.links.new(hsv.outputs["Color"], hair.inputs["Color"])
    is_glossy = mode in ("guard", "facial")
    hair.inputs["Roughness"].default_value = (
        strain["guard_roughness"]
        if is_glossy
        else min(0.46, strain["guard_roughness"] + 0.16)
    )
    hair.inputs["Radial Roughness"].default_value = 0.30 if is_glossy else 0.48
    hair.inputs["Coat"].default_value = strain["guard_coat"] if is_glossy else 0.12
    hair.inputs["IOR"].default_value = 1.55
    hair.inputs["Offset"].default_value = math.radians(2.2)
    if "Random Roughness" in hair.inputs:
        hair.inputs["Random Roughness"].default_value = 0.20

    nt.links.new(hair.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_body_skin_material(strain: Dict[str, Any]) -> bpy.types.Material:
    """Melanin-matched under-pelage body skin with dorsal/ventral gradient."""
    mat = bpy.data.materials.new("Mat_Mouse_BodySkin")
    nt = enable_nodes(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    map_z = nt.nodes.new("ShaderNodeMapRange")
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"

    nt.links.new(tex_coord.outputs["Object"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], map_z.inputs["Value"])
    map_z.inputs["From Min"].default_value = -0.0125
    map_z.inputs["From Max"].default_value = -0.0055
    nt.links.new(map_z.outputs["Result"], mix.inputs["Factor"])
    mix.inputs["A"].default_value = (*strain["skin_ventral"], 1.0)
    mix.inputs["B"].default_value = (*strain["skin_dorsal"], 1.0)

    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Subsurface Weight"].default_value = (
        0.28 if strain["is_albino"] else 0.08
    )
    bsdf.inputs["Subsurface Scale"].default_value = 0.0010
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.25)
    bsdf.inputs["Sheen Weight"].default_value = 0.35
    bsdf.inputs["Sheen Roughness"].default_value = 0.65

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_ear_materials(
    strain: Dict[str, Any], ear_bio_img: bpy.types.Image
) -> Tuple[bpy.types.Material, bpy.types.Material]:
    """Build dual pinna materials (inner concha + darker pigmented outer back) using 1024px vessel map."""

    def make_ear_mat(name: str, is_outer: bool) -> bpy.types.Material:
        mat = bpy.data.materials.new(name)
        nt = enable_nodes(mat)
        nt.nodes.clear()

        out = nt.nodes.new("ShaderNodeOutputMaterial")
        tc = nt.nodes.new("ShaderNodeTexCoord")

        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = ear_bio_img
        tex.extension = "EXTEND"
        nt.links.new(tc.outputs["UV"], tex.inputs["Vector"])

        sep_rgba = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(tex.outputs["Color"], sep_rgba.inputs["Color"])
        # R=main veins, G=fine capillaries, B=thickness, Alpha=bump

        # Radial distance from ear base (u=0.5, v=0.14) for pigmented helix rim & dark canal shadow
        sub_c = nt.nodes.new("ShaderNodeVectorMath")
        sub_c.operation = "SUBTRACT"
        sub_c.inputs[1].default_value = (0.50, 0.16, 0.0)
        nt.links.new(tc.outputs["UV"], sub_c.inputs[0])
        rad_len = nt.nodes.new("ShaderNodeVectorMath")
        rad_len.operation = "LENGTH"
        nt.links.new(sub_c.outputs["Vector"], rad_len.inputs[0])

        rim_fac = nt.nodes.new("ShaderNodeMapRange")
        rim_fac.inputs["From Min"].default_value = 0.22
        rim_fac.inputs["From Max"].default_value = 0.80
        nt.links.new(rad_len.outputs["Value"], rim_fac.inputs["Value"])

        # Base skin gradient: inner concha -> outer helix rim pigment
        base_col = nt.nodes.new("ShaderNodeMix")
        base_col.data_type = "RGBA"
        c_a = strain["ear_outer"] if is_outer else strain["ear_inner"]
        c_b = strain["ear_rim"] if is_outer else strain["ear_outer"]
        base_col.inputs["A"].default_value = (*c_a, 1.0)
        base_col.inputs["B"].default_value = (*c_b, 1.0)
        nt.links.new(rim_fac.outputs["Result"], base_col.inputs["Factor"])

        # Deep dark External Auditory Meatus tunnel shadow visible inside open ventral conchal bowl!
        col_after_canal = base_col.outputs["Result"]
        if not is_outer:
            canal_sub = nt.nodes.new("ShaderNodeVectorMath")
            canal_sub.operation = "SUBTRACT"
            canal_sub.inputs[1].default_value = (0.50, 0.39, 0.0)
            nt.links.new(tc.outputs["UV"], canal_sub.inputs[0])
            canal_dist = nt.nodes.new("ShaderNodeVectorMath")
            canal_dist.operation = "LENGTH"
            nt.links.new(canal_sub.outputs["Vector"], canal_dist.inputs[0])

            canal_fac = nt.nodes.new("ShaderNodeMapRange")
            canal_fac.inputs["From Min"].default_value = 0.045
            canal_fac.inputs["From Max"].default_value = 0.155
            canal_fac.inputs["To Min"].default_value = 0.94
            canal_fac.inputs["To Max"].default_value = 0.0
            nt.links.new(canal_dist.outputs["Value"], canal_fac.inputs["Value"])
            canal_mix = nt.nodes.new("ShaderNodeMix")
            canal_mix.data_type = "RGBA"
            canal_mix.inputs["B"].default_value = (
                c_a[0] * 0.06,
                c_a[1] * 0.04,
                c_a[2] * 0.04,
                1.0,
            )
            nt.links.new(canal_fac.outputs["Result"], canal_mix.inputs["Factor"])
            nt.links.new(base_col.outputs["Result"], canal_mix.inputs["A"])
            col_after_canal = canal_mix.outputs["Result"]

        # Blend true dichotomous branching vessels subtly inside translucent dermis
        vein_sum = nt.nodes.new("ShaderNodeMath")
        vein_sum.operation = "MULTIPLY_ADD"
        vein_sum.inputs[1].default_value = 0.22 if is_outer else 0.78
        nt.links.new(sep_rgba.outputs["Red"], vein_sum.inputs[0])

        cap_mul = nt.nodes.new("ShaderNodeMath")
        cap_mul.operation = "MULTIPLY"
        cap_mul.inputs[1].default_value = 0.10 if is_outer else 0.56
        nt.links.new(sep_rgba.outputs["Green"], cap_mul.inputs[0])
        nt.links.new(cap_mul.outputs["Value"], vein_sum.inputs[2])

        vein_mix = nt.nodes.new("ShaderNodeMix")
        vein_mix.data_type = "RGBA"
        vein_mix.inputs["B"].default_value = (*strain["ear_vein"], 1.0)
        nt.links.new(vein_sum.outputs["Value"], vein_mix.inputs["Factor"])
        nt.links.new(col_after_canal, vein_mix.inputs["A"])

        # Subtle organic dusky helix rim darkening right at outer 12% of pinna margin
        helix_mask = nt.nodes.new("ShaderNodeMapRange")
        helix_mask.inputs["From Min"].default_value = 0.72
        helix_mask.inputs["From Max"].default_value = 0.96
        helix_mask.inputs["To Min"].default_value = 0.0
        helix_mask.inputs["To Max"].default_value = 0.72
        nt.links.new(rad_len.outputs["Value"], helix_mask.inputs["Value"])

        ear_final_col = nt.nodes.new("ShaderNodeMix")
        ear_final_col.data_type = "RGBA"
        ear_final_col.inputs["B"].default_value = (*strain["ear_rim"], 1.0)
        nt.links.new(helix_mask.outputs["Result"], ear_final_col.inputs["Factor"])
        nt.links.new(vein_mix.outputs["Result"], ear_final_col.inputs["A"])

        # Radial crease + micro-dermal bump from packed alpha channel
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.30 if not is_outer else 0.34
        bump.inputs["Distance"].default_value = 0.00024
        nt.links.new(tex.outputs["Alpha"], bump.inputs["Height"])

        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(ear_final_col.outputs["Result"], bsdf.inputs["Base Color"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        bsdf.inputs["Roughness"].default_value = 0.86 if is_outer else 0.78
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.22 if is_outer else 0.26
        bsdf.inputs["Subsurface Weight"].default_value = 0.16 if is_outer else 0.28
        bsdf.inputs["Subsurface Scale"].default_value = 0.00010
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.22, 0.18)
        bsdf.inputs["Sheen Weight"].default_value = 0.26 if is_outer else 0.18
        bsdf.inputs["Sheen Roughness"].default_value = 0.78
        bsdf.inputs["Sheen Tint"].default_value = (*c_a, 1.0)

        # Thickness-driven backlit translucency preserving sharp dark crimson vessel silhouettes!
        transl = nt.nodes.new("ShaderNodeBsdfTranslucent")
        transl_tint = nt.nodes.new("ShaderNodeMix")
        transl_tint.data_type = "RGBA"
        transl_tint.blend_type = "MULTIPLY"
        transl_tint.inputs["Factor"].default_value = 0.88
        transl_tint.inputs["B"].default_value = (*strain["ear_translucent_tint"], 1.0)
        nt.links.new(ear_final_col.outputs["Result"], transl_tint.inputs["A"])
        nt.links.new(transl_tint.outputs["Result"], transl.inputs["Color"])
        nt.links.new(bump.outputs["Normal"], transl.inputs["Normal"])

        inv_thick = nt.nodes.new("ShaderNodeMapRange")
        inv_thick.inputs["From Min"].default_value = 0.15
        inv_thick.inputs["From Max"].default_value = 0.90
        inv_thick.inputs["To Min"].default_value = strain["ear_translucent"] * (
            0.35 if is_outer else 1.15
        )
        inv_thick.inputs["To Max"].default_value = 0.01
        nt.links.new(sep_rgba.outputs["Blue"], inv_thick.inputs["Value"])

        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(inv_thick.outputs["Result"], mix_sh.inputs["Fac"])
        nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
        nt.links.new(transl.outputs["BSDF"], mix_sh.inputs[2])
        nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
        return mat

    return (
        make_ear_mat("Mat_Mouse_Ear_Inner", is_outer=False),
        make_ear_mat("Mat_Mouse_Ear_Outer", is_outer=True),
    )


def build_rhinarium_material(strain: Dict[str, Any]) -> bpy.types.Material:
    """Wet micro-cobblestone rhinarium with crisp dark comma nares & SSS."""
    mat = bpy.data.materials.new("Mat_Mouse_Rhinarium")
    nt = enable_nodes(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    cav = nt.nodes.new("ShaderNodeAttribute")
    cav.attribute_name = "cavity"

    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    mul.inputs["A"].default_value = (*strain["nose_color"], 1.0)
    nt.links.new(cav.outputs["Color"], mul.inputs["B"])

    # Two-scale Voronoi dermal cobblestone papillae catching pinpoint moist specular glints
    vor_primary = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_primary.inputs["Scale"].default_value = 2400.0
    nt.links.new(tc.outputs["Object"], vor_primary.inputs["Vector"])

    vor_micro = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_micro.inputs["Scale"].default_value = 6400.0
    nt.links.new(tc.outputs["Object"], vor_micro.inputs["Vector"])

    bump_mix = nt.nodes.new("ShaderNodeMath")
    bump_mix.operation = "MULTIPLY_ADD"
    bump_mix.inputs[1].default_value = 0.72
    nt.links.new(vor_primary.outputs["Distance"], bump_mix.inputs[0])
    micro_w = nt.nodes.new("ShaderNodeMath")
    micro_w.operation = "MULTIPLY"
    micro_w.inputs[1].default_value = 0.28
    nt.links.new(vor_micro.outputs["Distance"], micro_w.inputs[0])
    nt.links.new(micro_w.outputs["Value"], bump_mix.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.64
    bump.inputs["Distance"].default_value = 0.00024
    nt.links.new(bump_mix.outputs["Value"], bump.inputs["Height"])

    # Subtle moist roughness modulation: glossier raised dermal tiles, matte sulci
    rough_rng = nt.nodes.new("ShaderNodeMapRange")
    rough_rng.inputs["From Min"].default_value = 0.05
    rough_rng.inputs["From Max"].default_value = 0.75
    rough_rng.inputs["To Min"].default_value = 0.22
    rough_rng.inputs["To Max"].default_value = 0.48
    nt.links.new(vor_primary.outputs["Distance"], rough_rng.inputs["Value"])

    nt.links.new(mul.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(rough_rng.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Coat Weight"].default_value = 0.62
    bsdf.inputs["Coat Roughness"].default_value = 0.11
    bsdf.inputs["Subsurface Weight"].default_value = 0.62
    bsdf.inputs["Subsurface Scale"].default_value = 0.0011
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.28, 0.22)

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_eye_materials(
    strain: Dict[str, Any],
) -> Tuple[
    bpy.types.Material, bpy.types.Material, bpy.types.Material, bpy.types.Material
]:
    """Return (iris_mat, cornea_mat, eyelid_mat, meniscus_mat) for photographic optical eyes."""
    # 1. Inner Eye (deep obsidian-mahogany or luminous radial-stroma albino ruby)
    iris_mat = bpy.data.materials.new("Mat_Mouse_Iris")
    nt = enable_nodes(iris_mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    sub = nt.nodes.new("ShaderNodeVectorMath")
    sub.operation = "SUBTRACT"
    sub.inputs[1].default_value = (0.5, 0.5, 0.0)
    nt.links.new(tc.outputs["UV"], sub.inputs[0])

    dist = nt.nodes.new("ShaderNodeVectorMath")
    dist.operation = "LENGTH"
    nt.links.new(sub.outputs["Vector"], dist.inputs[0])

    # Subtle radial fibrous stroma noise for macro realism inside the iris!
    sep_u = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(sub.outputs["Vector"], sep_u.inputs["Vector"])
    ang = nt.nodes.new("ShaderNodeMath")
    ang.operation = "ARCTAN2"
    nt.links.new(sep_u.outputs["Y"], ang.inputs[0])
    nt.links.new(sep_u.outputs["X"], ang.inputs[1])
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(ang.outputs["Value"], comb.inputs["X"])
    nt.links.new(dist.outputs["Value"], comb.inputs["Y"])
    fib_noise = nt.nodes.new("ShaderNodeTexNoise")
    fib_noise.inputs["Scale"].default_value = 18.0
    fib_noise.inputs["Detail"].default_value = 4.0
    nt.links.new(comb.outputs["Vector"], fib_noise.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    if strain["is_albino"]:
        # Deep jewel-like translucent albino ruby eye with dark burgundy central pupil & claret limbus
        cr.elements[0].position = 0.20
        cr.elements[0].color = (0.08, 0.002, 0.006, 1.0)
        e1 = cr.elements.new(0.32)
        e1.color = (0.42, 0.014, 0.032, 1.0)
        e2 = cr.elements.new(0.43)
        e2.color = (0.56, 0.042, 0.064, 1.0)
        cr.elements[-1].position = 0.50
        cr.elements[-1].color = (0.18, 0.010, 0.018, 1.0)
        bsdf.inputs["Subsurface Weight"].default_value = 0.45
        bsdf.inputs["Subsurface Scale"].default_value = 0.0012
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.10, 0.12)
    else:
        ic = strain["eye_iris"]
        cr.elements[0].position = 0.30
        cr.elements[0].color = (0.001, 0.001, 0.001, 1.0)
        e1 = cr.elements.new(0.40)
        e1.color = (ic[0] * 1.15, ic[1] * 1.05, ic[2] * 0.90, 1.0)
        cr.elements[-1].position = 0.50
        cr.elements[-1].color = (0.002, 0.001, 0.001, 1.0)
        bsdf.inputs["Subsurface Weight"].default_value = 0.03
        bsdf.inputs["Subsurface Scale"].default_value = 0.0004

    nt.links.new(dist.outputs["Value"], ramp.inputs["Fac"])
    fib_mix = nt.nodes.new("ShaderNodeMix")
    fib_mix.data_type = "RGBA"
    fib_mix.blend_type = "MULTIPLY"
    fib_mix.inputs["Factor"].default_value = 0.25 if strain["is_albino"] else 0.12
    nt.links.new(ramp.outputs["Color"], fib_mix.inputs["A"])
    nt.links.new(fib_noise.outputs["Fac"], fib_mix.inputs["B"])

    nt.links.new(fib_mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.05 if strain["is_albino"] else 0.03
    bsdf.inputs["Specular IOR Level"].default_value = (
        0.40 if strain["is_albino"] else 0.55
    )
    bsdf.inputs["Coat Weight"].default_value = 0.35 if strain["is_albino"] else 0.92
    bsdf.inputs["Coat Roughness"].default_value = (
        0.012 if strain["is_albino"] else 0.008
    )
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 2. Wet Optical Cornea (crystal-clear Fresnel tear reflection, shadow-transparent)
    cornea_mat = bpy.data.materials.new("Mat_Mouse_Cornea")
    nt = enable_nodes(cornea_mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lp = nt.nodes.new("ShaderNodeLightPath")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    gloss.inputs["Roughness"].default_value = 0.008
    fres = nt.nodes.new("ShaderNodeFresnel")
    fres.inputs["IOR"].default_value = 1.376
    cornea_mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(fres.outputs["Fac"], cornea_mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], cornea_mix.inputs[1])
    nt.links.new(gloss.outputs["BSDF"], cornea_mix.inputs[2])
    shadow_mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], shadow_mix.inputs["Fac"])
    nt.links.new(cornea_mix.outputs["Shader"], shadow_mix.inputs[1])
    nt.links.new(transp.outputs["BSDF"], shadow_mix.inputs[2])
    nt.links.new(shadow_mix.outputs["Shader"], out.inputs["Surface"])

    # 3. Delicate Eyelids (moist conjunctival inner rim -> matte fur-matched skin)
    lid_mat = bpy.data.materials.new("Mat_Mouse_Eyelid")
    nt = enable_nodes(lid_mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["UV"], sep.inputs["Vector"])

    col_ramp = nt.nodes.new("ShaderNodeValToRGB")
    col_ramp.color_ramp.elements[0].position = 0.0
    col_ramp.color_ramp.elements[0].color = (*strain["eye_lid"], 1.0)
    col_ramp.color_ramp.elements[1].position = 0.35
    col_ramp.color_ramp.elements[1].color = (*strain["skin_dorsal"], 1.0)
    nt.links.new(sep.outputs["Y"], col_ramp.inputs["Fac"])

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.inputs["From Min"].default_value = 0.0
    rough_map.inputs["From Max"].default_value = 0.16
    rough_map.inputs["To Min"].default_value = 0.12
    rough_map.inputs["To Max"].default_value = 0.78
    nt.links.new(sep.outputs["Y"], rough_map.inputs["Value"])

    nt.links.new(col_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])
    bsdf.inputs["Coat Weight"].default_value = 0.35
    bsdf.inputs["Coat Roughness"].default_value = 0.15
    bsdf.inputs["Subsurface Weight"].default_value = 0.35
    bsdf.inputs["Subsurface Scale"].default_value = 0.0009
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 4. Liquid Tear Meniscus (hairline damp water IOR=1.333 catching subtle micro-glint!)
    meniscus_mat = bpy.data.materials.new("Mat_Mouse_TearMeniscus")
    nt = enable_nodes(meniscus_mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lp = nt.nodes.new("ShaderNodeLightPath")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    gloss.inputs["Roughness"].default_value = 0.025
    fres = nt.nodes.new("ShaderNodeFresnel")
    fres.inputs["IOR"].default_value = 1.333
    fres_scale = nt.nodes.new("ShaderNodeMath")
    fres_scale.operation = "MULTIPLY"
    fres_scale.inputs[1].default_value = 0.36
    nt.links.new(fres.outputs["Fac"], fres_scale.inputs[0])
    m_mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(fres_scale.outputs["Value"], m_mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], m_mix.inputs[1])
    nt.links.new(gloss.outputs["BSDF"], m_mix.inputs[2])
    s_mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], s_mix.inputs["Fac"])
    nt.links.new(m_mix.outputs["Shader"], s_mix.inputs[1])
    nt.links.new(transp.outputs["BSDF"], s_mix.inputs[2])
    nt.links.new(s_mix.outputs["Shader"], out.inputs["Surface"])

    return iris_mat, cornea_mat, lid_mat, meniscus_mat


def build_tail_material(
    strain: Dict[str, Any], tail_scale_img: bpy.types.Image
) -> bpy.types.Material:
    """Annular epidermal scaled tail driven by packed 1024px staggered scale & vein maps."""
    mat = bpy.data.materials.new("Mat_Mouse_Tail")
    nt = enable_nodes(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["UV"], sep.inputs["Vector"])

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = tail_scale_img
    tex.extension = "REPEAT"
    nt.links.new(tc.outputs["UV"], tex.inputs["Vector"])

    sep_c = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex.outputs["Color"], sep_c.inputs["Color"])
    # R=height, G=sulcus shade, B=lateral caudal vein, Alpha=roughness

    # Dorsal (+Y, u=0/1) vs ventral (-Y, u=0.5) pigment countershading
    mul_tau = nt.nodes.new("ShaderNodeMath")
    mul_tau.operation = "MULTIPLY"
    mul_tau.inputs[1].default_value = 2.0 * math.pi
    nt.links.new(sep.outputs["X"], mul_tau.inputs[0])
    cos_u = nt.nodes.new("ShaderNodeMath")
    cos_u.operation = "COSINE"
    nt.links.new(mul_tau.outputs["Value"], cos_u.inputs[0])
    dorsal_fac = nt.nodes.new("ShaderNodeMapRange")
    dorsal_fac.inputs["From Min"].default_value = -0.72
    dorsal_fac.inputs["From Max"].default_value = 0.72
    nt.links.new(cos_u.outputs["Value"], dorsal_fac.inputs["Value"])

    base_mix = nt.nodes.new("ShaderNodeMix")
    base_mix.data_type = "RGBA"
    base_mix.inputs["A"].default_value = (*strain["tail_ventral"], 1.0)
    base_mix.inputs["B"].default_value = (*strain["tail_dorsal"], 1.0)
    nt.links.new(dorsal_fac.outputs["Result"], base_mix.inputs["Factor"])

    # Subdermal lateral caudal veins (cool bluish-rose) + Ventral caudal artery (warm crimson at u=0.50)
    vein_scale = nt.nodes.new("ShaderNodeMath")
    vein_scale.operation = "MULTIPLY"
    vein_scale.inputs[1].default_value = 0.42 if strain["is_albino"] else 0.24
    nt.links.new(sep_c.outputs["Blue"], vein_scale.inputs[0])

    vein_mix = nt.nodes.new("ShaderNodeMix")
    vein_mix.data_type = "RGBA"
    vein_mix.inputs["B"].default_value = (
        (0.32, 0.24, 0.42, 1.0) if strain["is_albino"] else (0.24, 0.16, 0.26, 1.0)
    )
    nt.links.new(vein_scale.outputs["Value"], vein_mix.inputs["Factor"])
    nt.links.new(base_mix.outputs["Result"], vein_mix.inputs["A"])

    # Ventral caudal artery along ventral midline (u = 0.50, fading gently toward distal tip)
    art_sub = nt.nodes.new("ShaderNodeMath")
    art_sub.operation = "SUBTRACT"
    art_sub.inputs[1].default_value = 0.50
    nt.links.new(sep.outputs["X"], art_sub.inputs[0])
    art_abs = nt.nodes.new("ShaderNodeMath")
    art_abs.operation = "ABSOLUTE"
    nt.links.new(art_sub.outputs["Value"], art_abs.inputs[0])
    art_band = nt.nodes.new("ShaderNodeMapRange")
    art_band.inputs["From Min"].default_value = 0.008
    art_band.inputs["From Max"].default_value = 0.042
    art_band.inputs["To Min"].default_value = 0.36 if strain["is_albino"] else 0.20
    art_band.inputs["To Max"].default_value = 0.0
    nt.links.new(art_abs.outputs["Value"], art_band.inputs["Value"])

    art_mix = nt.nodes.new("ShaderNodeMix")
    art_mix.data_type = "RGBA"
    art_mix.inputs["B"].default_value = (0.58, 0.12, 0.14, 1.0)
    nt.links.new(art_band.outputs["Result"], art_mix.inputs["Factor"])
    nt.links.new(vein_mix.outputs["Result"], art_mix.inputs["A"])

    # Multiply by crisp annular epidermal sulcus shade
    col_mul = nt.nodes.new("ShaderNodeMix")
    col_mul.data_type = "RGBA"
    col_mul.blend_type = "MULTIPLY"
    col_mul.inputs["Factor"].default_value = 0.94
    nt.links.new(art_mix.outputs["Result"], col_mul.inputs["A"])
    nt.links.new(sep_c.outputs["Green"], col_mul.inputs["B"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.54
    bump.inputs["Distance"].default_value = 0.00026
    nt.links.new(sep_c.outputs["Red"], bump.inputs["Height"])

    nt.links.new(col_mul.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Roughness"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Coat Weight"].default_value = 0.18
    bsdf.inputs["Coat Roughness"].default_value = 0.34
    bsdf.inputs["Subsurface Weight"].default_value = (
        0.62 if strain["is_albino"] else 0.36
    )
    bsdf.inputs["Subsurface Scale"].default_value = 0.0014
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.28, 0.22)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_paw_and_detail_materials(
    strain: Dict[str, Any],
) -> Dict[str, bpy.types.Material]:
    """Create macro-detailed paw skin, palmar/plantar pad, vascular claw, incisor & mucosal shaders."""
    mats: Dict[str, bpy.types.Material] = {}

    def make_skin(
        name: str,
        color: Tuple[float, float, float],
        rough: float,
        sss: float,
        coat: float,
        *,
        is_pad: bool = False,
    ) -> bpy.types.Material:
        m = bpy.data.materials.new(name)
        nt = enable_nodes(m)
        bsdf = nt.nodes.get("Principled BSDF")
        tc = nt.nodes.new("ShaderNodeTexCoord")

        # Subtle organic vascular micro-mottling (living translucent dermal perfusion)
        mottle = nt.nodes.new("ShaderNodeTexNoise")
        mottle.inputs["Scale"].default_value = 420.0 if is_pad else 280.0
        mottle.inputs["Detail"].default_value = 5.0
        nt.links.new(tc.outputs["Object"], mottle.inputs["Vector"])

        col_mix = nt.nodes.new("ShaderNodeMix")
        col_mix.data_type = "RGBA"
        col_mix.inputs["A"].default_value = (
            color[0] * 0.86,
            color[1] * 0.78,
            color[2] * 0.78,
            1.0,
        )
        col_mix.inputs["B"].default_value = (
            min(1.0, color[0] * 1.08),
            min(1.0, color[1] * 1.05),
            min(1.0, color[2] * 1.05),
            1.0,
        )
        nt.links.new(mottle.outputs["Fac"], col_mix.inputs["Factor"])

        # Dermal micro-wrinkles on skin vs dermatoglyphic sweat-gland Voronoi papillae on pads
        detail_tex = (
            nt.nodes.new("ShaderNodeTexVoronoi")
            if is_pad
            else nt.nodes.new("ShaderNodeTexNoise")
        )
        detail_tex.inputs["Scale"].default_value = 3400.0 if is_pad else 2200.0
        if not is_pad:
            detail_tex.inputs["Detail"].default_value = 6.0
        nt.links.new(tc.outputs["Object"], detail_tex.inputs["Vector"])

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.28 if is_pad else 0.24
        bump.inputs["Distance"].default_value = 0.00014
        nt.links.new(
            detail_tex.outputs["Distance"] if is_pad else detail_tex.outputs["Fac"],
            bump.inputs["Height"],
        )
        nt.links.new(col_mix.outputs["Result"], bsdf.inputs["Base Color"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Subsurface Weight"].default_value = sss
        bsdf.inputs["Subsurface Scale"].default_value = 0.0014
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.30, 0.24)
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.14 if is_pad else 0.24
        bsdf.inputs["Sheen Weight"].default_value = 0.20
        return m

    mats["paw_skin"] = make_skin(
        "Mat_Mouse_PawSkin", strain["paw_skin"], 0.46, 0.70, 0.18, is_pad=False
    )
    mats["paw_pad"] = make_skin(
        "Mat_Mouse_PawPad", strain["paw_pad"], 0.30, 0.80, 0.52, is_pad=True
    )
    mats["mucosal"] = make_skin(
        "Mat_Mouse_Mucosal",
        (
            min(1.0, strain["nose_color"][0] * 1.02),
            strain["nose_color"][1] * 0.90,
            strain["nose_color"][2] * 0.92,
        ),
        0.34,
        0.82,
        0.44,
        is_pad=True,
    )
    mats["mammary"] = make_skin(
        "Mat_Mouse_Mammary",
        (
            min(1.0, strain["paw_pad"][0] * 1.05),
            strain["paw_pad"][1] * 0.86,
            strain["paw_pad"][2] * 0.86,
        ),
        0.42,
        0.78,
        0.24,
        is_pad=False,
    )

    # Translucent keratin claws with UV-driven pink vascular quick (nail matrix) at proximal base!
    claw = bpy.data.materials.new("Mat_Mouse_Claw")
    cnt = enable_nodes(claw)
    bsdf = cnt.nodes.get("Principled BSDF")
    tc_c = cnt.nodes.new("ShaderNodeTexCoord")
    sep_c = cnt.nodes.new("ShaderNodeSeparateXYZ")
    cnt.links.new(tc_c.outputs["UV"], sep_c.inputs["Vector"])
    claw_ramp = cnt.nodes.new("ShaderNodeValToRGB")
    cr = claw_ramp.color_ramp
    cr.elements[0].position = 0.08
    cr.elements[0].color = (
        min(1.0, strain["paw_pad"][0] * 0.95),
        strain["paw_pad"][1] * 0.62,
        strain["paw_pad"][2] * 0.60,
        1.0,
    )
    mid_e = cr.elements.new(0.50)
    mid_e.color = (*strain["claw_color"], 1.0)
    cr.elements[-1].position = 0.90
    cr.elements[-1].color = (0.85, 0.79, 0.69, 1.0)
    cnt.links.new(sep_c.outputs["Y"], claw_ramp.inputs["Fac"])
    cnt.links.new(claw_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.12
    bsdf.inputs["Transmission Weight"].default_value = 0.62
    bsdf.inputs["IOR"].default_value = 1.54
    bsdf.inputs["Subsurface Weight"].default_value = 0.30
    bsdf.inputs["Subsurface Scale"].default_value = 0.0008
    bsdf.inputs["Coat Weight"].default_value = 0.78
    bsdf.inputs["Coat Roughness"].default_value = 0.07
    mats["claw"] = claw

    # Hypselodont rodent incisors: characteristic iron-pigmented amber labial enamel -> ivory bevel!
    enamel = bpy.data.materials.new("Mat_Mouse_Incisor")
    ent = enable_nodes(enamel)
    bsdf = ent.nodes.get("Principled BSDF")
    tc_e = ent.nodes.new("ShaderNodeTexCoord")
    sep_e = ent.nodes.new("ShaderNodeSeparateXYZ")
    ent.links.new(tc_e.outputs["UV"], sep_e.inputs["Vector"])
    en_ramp = ent.nodes.new("ShaderNodeValToRGB")
    er = en_ramp.color_ramp
    er.elements[0].position = 0.25
    er.elements[0].color = (0.92, 0.86, 0.72, 1.0)  # pale ivory dentin chisel edge
    er.elements[1].position = 0.72
    er.elements[1].color = (0.82, 0.48, 0.14, 1.0)  # golden-amber rodent labial enamel
    ent.links.new(sep_e.outputs["X"], en_ramp.inputs["Fac"])
    ent.links.new(en_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.14
    bsdf.inputs["Coat Weight"].default_value = 0.78
    bsdf.inputs["Coat Roughness"].default_value = 0.08
    bsdf.inputs["Subsurface Weight"].default_value = 0.28
    bsdf.inputs["Subsurface Scale"].default_value = 0.0008
    mats["incisor"] = enamel

    oral = bpy.data.materials.new("Mat_Mouse_Oral")
    bsdf = enable_nodes(oral).nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.08, 0.024, 0.030, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.45
    bsdf.inputs["Coat Weight"].default_value = 0.40
    mats["oral"] = oral

    return mats


# ---------------------------------------------------------------------------
# Multi-Scale KDTree Voronoi Clumped Pelage & Vibrissae Grooming Engine
# ---------------------------------------------------------------------------
def ensure_rest_position_attribute(obj: bpy.types.Object) -> None:
    """Store undeformed vertex coordinates in `rest_position` for DeformCurvesOnSurface."""
    mesh = obj.data
    if "rest_position" in mesh.attributes:
        rp = mesh.attributes["rest_position"]
    else:
        rp = mesh.attributes.new("rest_position", "FLOAT_VECTOR", "POINT")
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    rp.data.foreach_set("vector", co)
    mesh.update()


def add_surface_deform_modifier(
    hair_obj: bpy.types.Object, surface_obj: bpy.types.Object
) -> None:
    """Attach GeometryNodeDeformCurvesOnSurface so hair follows Armature deformations."""
    ensure_rest_position_attribute(surface_obj)
    hair_obj.data.surface = surface_obj
    if surface_obj.data.uv_layers:
        hair_obj.data.surface_uv_map = surface_obj.data.uv_layers[0].name
    hair_obj.parent = surface_obj

    gn_name = "GN_Mouse_DeformHairOnSurface"
    gn = bpy.data.node_groups.get(gn_name)
    if gn is None:
        gn = bpy.data.node_groups.new(gn_name, "GeometryNodeTree")
        gn.interface.new_socket(
            "Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
        )
        gn.interface.new_socket(
            "Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
        )
        ni = gn.nodes.new("NodeGroupInput")
        no = gn.nodes.new("NodeGroupOutput")
        deform_node = gn.nodes.new("GeometryNodeDeformCurvesOnSurface")
        gn.links.new(ni.outputs["Geometry"], deform_node.inputs["Curves"])
        gn.links.new(deform_node.outputs["Curves"], no.inputs["Geometry"])
    mod = hair_obj.modifiers.new("DeformOnSurface", "NODES")
    mod.node_group = gn


def sample_mesh_triangles(
    obj: bpy.types.Object, count: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniformly area-sample points, outward normals, and exact UVs on a mesh."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    tris = mesh.loop_triangles
    n_tris = len(tris)

    verts_co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", verts_co)
    verts_co = verts_co.reshape(-1, 3)

    tri_vi = np.empty(n_tris * 3, dtype=np.int32)
    tris.foreach_get("vertices", tri_vi)
    tri_vi = tri_vi.reshape(-1, 3)

    tri_li = np.empty(n_tris * 3, dtype=np.int32)
    tris.foreach_get("loops", tri_li)
    tri_li = tri_li.reshape(-1, 3)

    uv_data = None
    if mesh.uv_layers:
        uv_flat = np.empty(len(mesh.loops) * 2, dtype=np.float64)
        mesh.uv_layers[0].data.foreach_get("uv", uv_flat)
        uv_data = uv_flat.reshape(-1, 2)

    p0 = verts_co[tri_vi[:, 0]]
    p1 = verts_co[tri_vi[:, 1]]
    p2 = verts_co[tri_vi[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    tri_normals = cross / np.maximum(2.0 * areas[:, None], 1e-12)

    cdf = np.cumsum(areas)
    cdf /= cdf[-1]
    chosen = np.clip(np.searchsorted(cdf, rng.random(count)), 0, n_tris - 1)

    r1 = np.sqrt(rng.random(count))
    r2 = rng.random(count)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2

    pts = w0[:, None] * p0[chosen] + w1[:, None] * p1[chosen] + w2[:, None] * p2[chosen]
    nrms = tri_normals[chosen]
    if uv_data is not None:
        uvs = (
            w0[:, None] * uv_data[tri_li[chosen, 0]]
            + w1[:, None] * uv_data[tri_li[chosen, 1]]
            + w2[:, None] * uv_data[tri_li[chosen, 2]]
        )
    else:
        uvs = np.zeros((count, 2), dtype=np.float64)
    return pts, nrms, uvs


def create_hair_curves_object(
    name: str,
    positions: np.ndarray,
    radii: np.ndarray,
    n_pts_per_curve: int,
    material: bpy.types.Material,
    collection: bpy.types.Collection,
    surface_uvs: Optional[np.ndarray] = None,
    fur_tints: Optional[np.ndarray] = None,
    surface_obj: Optional[bpy.types.Object] = None,
) -> bpy.types.Object:
    n_curves = len(positions) // n_pts_per_curve
    hc = bpy.data.hair_curves.new(name)
    hc.add_curves([n_pts_per_curve] * n_curves)
    hc.attributes["position"].data.foreach_set(
        "vector", positions.astype(np.float32).ravel()
    )

    rad_attr = hc.attributes.new("radius", "FLOAT", "POINT")
    rad_attr.data.foreach_set("value", radii.astype(np.float32).ravel())

    if surface_uvs is not None:
        uv_attr = hc.attributes.new("surface_uv_coordinate", "FLOAT2", "CURVE")
        uv_attr.data.foreach_set("vector", surface_uvs.astype(np.float32).ravel())

    if fur_tints is not None:
        col_attr = hc.attributes.new("fur_tint", "FLOAT_COLOR", "CURVE")
        col_attr.data.foreach_set("color", fur_tints.astype(np.float32).ravel())

    hc.materials.append(material)
    obj = bpy.data.objects.new(name, hc)
    collection.objects.link(obj)
    if surface_obj is not None and surface_uvs is not None:
        add_surface_deform_modifier(obj, surface_obj)
    return obj


def build_mesh_bvh(obj: bpy.types.Object) -> BVHTree:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


def build_voronoi_clump_guides(
    body_obj: bpy.types.Object, n_macro: int = 760, n_micro: int = 4200, seed: int = 707
) -> Tuple[KDTree, np.ndarray, KDTree, np.ndarray]:
    """Sample organic surface-distributed Voronoi guide centers for 2-tier fur clumping."""
    rng = np.random.default_rng(seed)
    macro_pts, _, _ = sample_mesh_triangles(body_obj, n_macro, rng)
    micro_pts, _, _ = sample_mesh_triangles(body_obj, n_micro, rng)

    kd_macro = KDTree(n_macro)
    for i, p in enumerate(macro_pts):
        kd_macro.insert(Vector((float(p[0]), float(p[1]), float(p[2]))), i)
    kd_macro.balance()

    kd_micro = KDTree(n_micro)
    for i, p in enumerate(micro_pts):
        kd_micro.insert(Vector((float(p[0]), float(p[1]), float(p[2]))), i)
    kd_micro.balance()
    return kd_macro, macro_pts, kd_micro, micro_pts


def generate_body_pelage_layer(
    name: str,
    body_obj: bpy.types.Object,
    body_bvh: BVHTree,
    clump_guides: Tuple[KDTree, np.ndarray, KDTree, np.ndarray],
    head_atlas: HeadSurfaceAtlas,
    strain: Dict[str, Any],
    material: bpy.types.Material,
    collection: bpy.types.Collection,
    *,
    count: int,
    layer_kind: str,
    seed: int = 42,
    ventral_clear_zones: Sequence[Tuple[Vector, float]] = (),
) -> bpy.types.Object:
    """Generate tangent-marched, 2-tier Voronoi clumped murine fur curves.

    ``layer_kind``: ``"undercoat"`` | ``"guard"`` | ``"facial"`` | ``"flyaway"`` | ``"limb_sleeve"``
    """
    rng = np.random.default_rng(seed)
    is_facial = layer_kind == "facial"
    is_guard = layer_kind == "guard"
    is_flyaway = layer_kind == "flyaway"
    is_limb = layer_kind == "limb_sleeve"

    oversample = int(count * (16 if is_limb else (10 if is_facial else 1.22)))
    pts_b, nrms_b, uvs = sample_mesh_triangles(body_obj, oversample, rng)

    pts_t = b2t_arr(pts_b)
    tx, ty, tz = pts_t[:, 0], pts_t[:, 1], pts_t[:, 2]

    eyeL_b = t2b_vec(*head_local_to_body_t(head_atlas.anchors["eyeL"][0]))
    eyeR_b = t2b_vec(*head_local_to_body_t(head_atlas.anchors["eyeR"][0]))
    nose_b = t2b_vec(*head_local_to_body_t(head_atlas.anchors["nose"][0]))
    mouth_b = t2b_vec(*head_local_to_body_t(head_atlas.anchors["mouth"][0]))

    d_eyeL = np.linalg.norm(pts_b - np.array(eyeL_b), axis=1)
    d_eyeR = np.linalg.norm(pts_b - np.array(eyeR_b), axis=1)
    d_eye = np.minimum(d_eyeL, d_eyeR)
    d_nose = np.linalg.norm(pts_b - np.array(nose_b), axis=1)
    d_mouth = np.linalg.norm(pts_b - np.array(mouth_b), axis=1)

    eye_r_world = PROP["eyeSize"] * SCALE * 0.88
    nose_r_world = 0.00042
    mouth_r_world = 0.00042

    keep = (d_eye > eye_r_world) & (d_nose > nose_r_world) & (d_mouth > mouth_r_world)
    # Softly part ventral fur around mammary papillae areolae and anogenital openings
    for z_center, z_rad in ventral_clear_zones:
        d_zone = np.linalg.norm(
            pts_b - np.array([z_center.x, z_center.y, z_center.z], dtype=np.float64),
            axis=1,
        )
        # Hairless core (0.75 * r) with feathered sparse rim out to 1.35 * r
        z_keep = (d_zone > z_rad * 0.78) & (
            (d_zone > z_rad * 1.45)
            | (
                rng.random(len(pts_b))
                < np.clip((d_zone - z_rad * 0.78) / max(z_rad * 0.67, 1e-6), 0.0, 1.0)
            )
        )
        keep &= z_keep
    if is_facial:
        # Smooth probabilistic density feathering across snout -> brow -> cheeks -> crown (ZERO hard circle!)
        face_prob = np.clip((0.036 - d_nose) / 0.022, 0.0, 1.0)
        face_prob = face_prob * face_prob * (3.0 - 2.0 * face_prob)
        keep &= (tz > 1.05) & (rng.random(len(pts_b)) < face_prob)
    elif is_limb:
        # Plush dense velvety fur sleeve carpeting distal forearms, elbows, calves & wrists!
        limb_prob = np.clip((-ty - 0.36) / 0.24, 0.0, 1.0) * np.clip(
            (np.abs(tx) - 0.16) / 0.14, 0.0, 1.0
        )
        keep &= (tz < 2.45) & (tz > -1.85) & (rng.random(len(pts_b)) < limb_prob)
    elif is_flyaway:
        # Backlit tactile halo hairs primarily over back, haunches, shoulders, flanks & crown
        keep &= (tz < 2.45) & (ty > -0.68)
    else:
        keep &= (d_nose > nose_r_world * 1.06) & (d_eye > eye_r_world * 1.00)

    idx = np.flatnonzero(keep)
    if len(idx) > count:
        idx = idx[:count]
    pts_b, nrms_b, uvs = pts_b[idx], nrms_b[idx], uvs[idx]
    pts_t = pts_t[idx]
    tx, ty, tz = pts_t[:, 0], pts_t[:, 1], pts_t[:, 2]
    d_eye, d_nose = d_eye[idx], d_nose[idx]
    n_c = len(pts_b)

    # 1. Bio-combed rostro-caudal streamline field (+Y posterior in Blender)
    flow = np.zeros((n_c, 3), dtype=np.float64)
    flow[:, 1] = 1.0

    near_eyeL = d_eyeL[idx] < 0.0068
    near_eyeR = d_eyeR[idx] < 0.0068
    if np.any(near_eyeL):
        rad_v = pts_b[near_eyeL] - np.array(eyeL_b)
        rad_v /= np.maximum(np.linalg.norm(rad_v, axis=1, keepdims=True), 1e-9)
        w = np.clip(1.0 - d_eyeL[idx][near_eyeL] / 0.0068, 0.0, 1.0)[:, None]
        flow[near_eyeL] = flow[near_eyeL] * (1.0 - 0.60 * w) + rad_v * (0.60 * w)
    if np.any(near_eyeR):
        rad_v = pts_b[near_eyeR] - np.array(eyeR_b)
        rad_v /= np.maximum(np.linalg.norm(rad_v, axis=1, keepdims=True), 1e-9)
        w = np.clip(1.0 - d_eyeR[idx][near_eyeR] / 0.0068, 0.0, 1.0)[:, None]
        flow[near_eyeR] = flow[near_eyeR] * (1.0 - 0.60 * w) + rad_v * (0.60 * w)

    flank_w = np.clip((np.abs(nrms_b[:, 0]) - 0.28) / 0.62, 0.0, 1.0)
    flow[:, 2] -= 0.24 * flank_w

    limb_w = np.clip((-ty - 0.34) / 0.38, 0.0, 1.0) * np.clip(
        (np.abs(tx) - 0.22) / 0.24, 0.0, 1.0
    )
    flow[:, 1] = flow[:, 1] * (1.0 - 0.72 * limb_w) + 0.14 * limb_w
    flow[:, 2] = flow[:, 2] * (1.0 - 0.86 * limb_w) - 0.94 * limb_w

    dot_fn = np.sum(flow * nrms_b, axis=1, keepdims=True)
    tang = flow - dot_fn * nrms_b
    t_len = np.linalg.norm(tang, axis=1, keepdims=True)
    bad = t_len[:, 0] < 1e-4
    if np.any(bad):
        tang[bad] = np.array([0.0, 0.0, -1.0]) - nrms_b[bad, 2:3] * nrms_b[bad]
        t_len = np.linalg.norm(tang, axis=1, keepdims=True)
    tang /= np.maximum(t_len, 1e-9)

    # 2. Smooth monotonic murine regional hair length map (ZERO brow cliff!)
    # Transitions continuously over 30mm from occiput (tz=1.4) -> brow (tz=2.6) -> nose tip (tz=3.55)
    rostral_t = np.clip((tz - 1.35) / 2.25, 0.0, 1.0)
    rostral_fade = rostral_t * rostral_t * (3.0 - 2.0 * rostral_t)
    # Gentle local taper ONLY right at the immediate 4mm rhinarium border & 1.8mm eyelid rim!
    nose_fade = np.clip((d_nose - nose_r_world) / 0.0045, 0.42, 1.0)
    eye_fade = np.clip((d_eye - eye_r_world) / 0.0020, 0.56, 1.0)
    lumbar_boost = np.exp(-(((tz + 0.65) / 1.80) ** 2)) * 0.20
    belly_trim = np.clip((-ty - 0.44) / 0.44, 0.0, 1.0) * 0.34
    distal_limb_trim = np.clip((-ty - 0.36) / 0.48, 0.0, 1.0) * 0.58

    if is_facial:
        # Smooth velvety facial coat: 2.3mm on brow/cheeks -> 1.3mm mid-snout -> 0.72mm nose edge
        base_len = (
            (0.0024 - 0.00125 * rostral_fade)
            * nose_fade
            * eye_fade
            * (0.76 + 0.48 * rng.random(n_c))
        )
        base_len = np.clip(base_len, 0.00056, 0.0030)
    elif is_limb:
        # Silky short forearm & ankle fur tapering smoothly down into dorsal paw down
        wrist_t = np.clip((-ty - 0.45) / 0.45, 0.0, 1.0)
        base_len = (0.0021 - 0.0011 * wrist_t) * (0.74 + 0.52 * rng.random(n_c))
        base_len = np.clip(base_len, 0.00072, 0.0028)
    elif is_flyaway:
        base_len = (
            0.0068
            * (1.0 + lumbar_boost - 0.45 * rostral_fade)
            * (0.75 + 0.55 * rng.random(n_c))
        )
        base_len = np.clip(base_len, 0.0022, 0.0088)
    else:
        base_m = 0.0049 if is_guard else 0.0035
        base_len = (
            base_m
            * (1.0 + lumbar_boost - 0.64 * rostral_fade - belly_trim)
            * (1.0 - distal_limb_trim)
            * nose_fade
            * eye_fade
            * (0.76 + 0.48 * rng.random(n_c))
        )
        base_len = np.clip(base_len, 0.00062, 0.0064)

    # 3. Natural elevation & 2-tier KDTree Voronoi Macro-Lock + Micro-Tuft clumping!
    if is_flyaway:
        lift = np.clip(
            0.32 - 0.10 * rostral_fade + (rng.random(n_c) - 0.5) * 0.14, 0.16, 0.48
        )
    else:
        lift = (
            (0.21 if not is_guard else 0.17)
            - 0.07 * rostral_fade
            - 0.07 * distal_limb_trim
        )
        lift = np.clip(lift + (rng.random(n_c) - 0.5) * 0.08, 0.08, 0.30)

    kd_macro, macro_pts, kd_micro, micro_pts = clump_guides
    find_macro = kd_macro.find
    find_micro = kd_micro.find

    n_pts = 5
    root_pos = pts_b + nrms_b * 0.00003
    bitang = np.cross(nrms_b, tang)
    side_jit = (rng.random(n_c) - 0.5) * (
        0.28 if is_flyaway else (0.18 if not is_guard else 0.14)
    )
    dir_base = tang + bitang * side_jit[:, None]
    dir_base /= np.maximum(np.linalg.norm(dir_base, axis=1, keepdims=True), 1e-9)

    curl_phase = rng.random(n_c) * 2.0 * math.pi
    curl_amp = (0.00018 if is_flyaway else (0.00014 if not is_guard else 0.00008)) * (
        1.0 - 0.65 * rostral_fade
    )
    droop_total = 0.00014 if (is_guard or is_flyaway) else 0.00008

    # Cohesion strength: tight organic micro-tufts + soft macro locks (zero brushed-toy look!)
    macro_w_arr = (
        (0.04 if is_flyaway else (0.26 if is_guard else 0.18))
        * (1.0 - 0.65 * rostral_fade)
        * (1.0 - 0.7 * distal_limb_trim)
    )
    micro_w_arr = (
        (0.06 if is_flyaway else (0.44 if is_guard else 0.30))
        * (1.0 - 0.45 * rostral_fade)
        * (1.0 - 0.5 * distal_limb_trim)
    )

    pts_out = np.empty((n_c, n_pts, 3), dtype=np.float64)
    pts_out[:, 0, :] = root_pos

    find_nearest = body_bvh.find_nearest
    step_fracs = (0.0, 0.25, 0.50, 0.75, 1.0)
    for ci in range(n_c):
        slen = float(base_len[ci])
        ds = slen / 4.0
        lf = float(lift[ci])
        rx, ry, rz = (
            float(root_pos[ci, 0]),
            float(root_pos[ci, 1]),
            float(root_pos[ci, 2]),
        )
        nx, ny, nz = float(nrms_b[ci, 0]), float(nrms_b[ci, 1]), float(nrms_b[ci, 2])

        # 2-tier Voronoi clump pull vectors projected strictly into tangent plane
        _, m_idx, _ = find_macro((rx, ry, rz))
        _, u_idx, _ = find_micro((rx, ry, rz))
        mp = macro_pts[m_idx]
        up = micro_pts[u_idx]
        cx = (mp[0] - rx) * float(macro_w_arr[ci]) + (up[0] - rx) * float(
            micro_w_arr[ci]
        )
        cy = (mp[1] - ry) * float(macro_w_arr[ci]) + (up[1] - ry) * float(
            micro_w_arr[ci]
        )
        cz = (mp[2] - rz) * float(macro_w_arr[ci]) + (up[2] - rz) * float(
            micro_w_arr[ci]
        )
        cdot = cx * nx + cy * ny + cz * nz
        cx -= cdot * nx
        cy -= cdot * ny
        cz -= cdot * nz

        bt_x, bt_y, bt_z = (
            float(bitang[ci, 0]),
            float(bitang[ci, 1]),
            float(bitang[ci, 2]),
        )
        ca = float(curl_amp[ci])
        cp = float(curl_phase[ci])
        fx, fy, fz = (
            float(dir_base[ci, 0]),
            float(dir_base[ci, 1]),
            float(dir_base[ci, 2]),
        )
        px, py, pz = rx, ry, rz

        for k in range(1, n_pts):
            t_f = step_fracs[k]
            dot = fx * nx + fy * ny + fz * nz
            tx_l = fx - dot * nx
            ty_l = fy - dot * ny
            tz_l = fz - dot * nz
            tl = math.sqrt(tx_l * tx_l + ty_l * ty_l + tz_l * tz_l)
            if tl > 1e-6:
                inv = 1.0 / tl
                tx_l *= inv
                ty_l *= inv
                tz_l *= inv
            else:
                tx_l, ty_l, tz_l = fx, fy, fz

            elev = lf * (1.0 - (0.35 if is_flyaway else 0.56) * t_f)
            dx = tx_l + nx * elev
            dy = ty_l + ny * elev
            dz = tz_l + nz * elev
            dl = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
            step_s = ds / dl

            w_curl = math.sin(t_f * math.pi * 1.8 + cp) * ca * 0.45
            # Tip-pinched organic fur tuft pull (stronger near distal half of strand!)
            c_step = 0.34 * (t_f**1.2)
            px += dx * step_s + cx * c_step + bt_x * w_curl
            py += dy * step_s + cy * c_step + bt_y * w_curl
            pz += dz * step_s + cz * c_step + bt_z * w_curl - droop_total * 0.25 * t_f

            loc, nrm, _, _ = find_nearest((px, py, pz))
            if loc is not None:
                nx, ny, nz = nrm[0], nrm[1], nrm[2]
                sd = (px - loc[0]) * nx + (py - loc[1]) * ny + (pz - loc[2]) * nz
                req = min(0.00010 + 0.00028 * t_f, slen * 0.30 * t_f)
                if sd < req:
                    push = req - sd
                    px += nx * push
                    py += ny * push
                    pz += nz * push

            pts_out[ci, k, 0] = px
            pts_out[ci, k, 1] = py
            pts_out[ci, k, 2] = pz

    # 4. Ultra-fine natural micron hair diameters for real strand-by-strand macro crispness
    if is_facial or is_limb:
        r_root = 0.000023
    elif is_flyaway:
        r_root = 0.000022
    elif is_guard:
        r_root = 0.000038
    else:
        r_root = 0.000032
    taper_prof = np.array([1.0, 0.90, 0.66, 0.36, 0.08], dtype=np.float32)
    r_scale = (0.80 + 0.38 * rng.random(n_c)) * (1.0 - 0.32 * rostral_fade)
    radii = (r_root * r_scale[:, None]) * taper_prof[None, :]

    # 5. Per-strand countershading + natural wild-type subtle darker dorsal midline saddle
    is_medial_belly = np.clip(1.0 - (np.abs(tx) - 0.24) / 0.28, 0.0, 1.0)
    ventral_drop = 1.0 - np.clip((ty + 0.72) / 0.28, 0.0, 1.0)
    belly_fac = (
        ventral_drop * is_medial_belly * (1.0 - np.clip((tz - 1.90) / 0.55, 0.0, 1.0))
    )
    chin_fac = (
        (1.0 - np.clip((ty + 0.14) / 0.22, 0.0, 1.0))
        * np.clip((tz - 2.05) / 0.50, 0.0, 1.0)
        * is_medial_belly
    )
    flank_wave = 0.04 * np.sin(tz * 3.8 + tx * 5.2)
    dorsal_w = np.clip(
        1.0 - np.maximum(belly_fac, chin_fac * 0.85) + flank_wave, 0.0, 1.0
    )
    muzzle_w = np.clip((tz - 2.65) / 0.90, 0.0, 1.0) * dorsal_w

    belly_rgb = np.array(strain["coat_belly"], dtype=np.float32)
    muzzle_rgb = np.array(strain["coat_muzzle"], dtype=np.float32)
    tint_rgb = (
        belly_rgb[None, :] * (1.0 - muzzle_w[:, None])
        + muzzle_rgb[None, :] * muzzle_w[:, None]
    )
    eff_alpha = dorsal_w * (1.0 - 0.14 * muzzle_w)

    fur_tints = np.empty((n_c, 4), dtype=np.float32)
    fur_tints[:, :3] = tint_rgb
    fur_tints[:, 3] = eff_alpha.astype(np.float32)

    return create_hair_curves_object(
        name,
        pts_out.reshape(-1, 3),
        radii.reshape(-1),
        n_pts,
        material,
        collection,
        surface_uvs=uvs,
        fur_tints=fur_tints,
        surface_obj=body_obj,
    )


def generate_tail_hairs(
    tail_obj: bpy.types.Object,
    tail_centers_t: List[Vector],
    strain: Dict[str, Any],
    material: bpy.types.Material,
    collection: bpy.types.Collection,
    count: int = 12000,
    seed: int = 108,
) -> bpy.types.Object:
    """Generate sacral tail-root fur collar + biologically ordered 3-hair inter-scale triplets!"""
    rng = np.random.default_rng(seed)

    # 1. Plush sacral tail-base transition collar (v < 0.14) sampled smoothly off tail mesh
    n_collar = max(300, int(count * 0.24))
    c_pts, c_nrms, c_uvs = sample_mesh_triangles(tail_obj, n_collar * 9, rng)
    c_vf = c_uvs[:, 1]
    c_prob = np.clip((0.15 - c_vf) / 0.13, 0.0, 1.0) ** 1.25
    c_idx = np.flatnonzero(rng.random(len(c_vf)) < c_prob)[:n_collar]
    c_pts, c_nrms, c_uvs = c_pts[c_idx], c_nrms[c_idx], c_uvs[c_idx]

    src_t = np.array([[p.x, p.y, p.z] for p in tail_centers_t], dtype=np.float64)
    t_src = np.linspace(0.0, 1.0, len(src_t))

    def sample_tail_frame(
        v_arr: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cx = np.interp(v_arr, t_src, src_t[:, 0])
        cy = np.interp(v_arr, t_src, src_t[:, 1])
        cz = np.interp(v_arr, t_src, src_t[:, 2])
        dv = 0.004
        v1 = np.clip(v_arr + dv, 0.0, 1.0)
        v0 = np.clip(v_arr - dv, 0.0, 1.0)
        tx = np.interp(v1, t_src, src_t[:, 0]) - np.interp(v0, t_src, src_t[:, 0])
        ty = np.interp(v1, t_src, src_t[:, 1]) - np.interp(v0, t_src, src_t[:, 1])
        tz = np.interp(v1, t_src, src_t[:, 2]) - np.interp(v0, t_src, src_t[:, 2])
        tang = np.stack([tx, ty, tz], axis=-1)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
        up_ref = np.tile(np.array([0.0, 1.0, 0.0]), (len(v_arr), 1))
        right = np.cross(tang, up_ref)
        right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-9)
        up = np.cross(right, tang)
        up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)
        centers = np.stack([cx, cy, cz], axis=-1)
        return centers, tang, right, up

    # 2. Anatomically ordered 3-HAIR TRIPLETS behind every epidermal scale tile (188 annuli x 22 tiles)!
    n_rings_ann = 188
    n_cols = 22
    target_triplets = max(300, int((count - len(c_pts)) // 3))
    # Select evenly distributed rings covering the entire scaled tail shaft (0.06 .. 0.96)
    ring_step = max(1, int(round((170 * n_cols) / max(target_triplets, 1))))
    u_list: List[float] = []
    v_list: List[float] = []
    role_list: List[
        int
    ] = []  # 0 = central longer bristle, -1/+1 = flanking shorter bristles

    slot_counter = 0
    for r_i in range(11, 181):
        stagger = 0.5 if (r_i & 1) else 0.0
        for col_i in range(n_cols):
            slot_counter += 1
            if slot_counter % ring_step != 0:
                continue
            v_edge = (r_i + 0.92) / float(n_rings_ann)
            u_center = ((col_i + 0.5 - stagger) / float(n_cols)) % 1.0
            # Triplet: central bristle + left/right flanking bristles at +/- 0.22 of tile width
            for role, du_tile in ((-1, -0.21), (0, 0.0), (1, 0.21)):
                u_val = (u_center + du_tile / float(n_cols)) % 1.0
                v_wob = (
                    0.20 * math.sin(u_val * 2.0 * math.pi * 3.0 + v_edge * 16.0)
                    + 0.10 * math.cos(u_val * 2.0 * math.pi * 7.0 - v_edge * 28.0)
                ) / float(n_rings_ann)
                u_list.append(u_val)
                v_list.append(clamp(v_edge - v_wob, 0.05, 0.97))
                role_list.append(role)

    u_arr = np.asarray(u_list, dtype=np.float64)
    v_arr = np.asarray(v_list, dtype=np.float64)
    role_arr = np.asarray(role_list, dtype=np.int32)

    centers_t, tang_t, right_t, up_t = sample_tail_frame(v_arr)
    radii_t = np.array(
        [tail_radius_at(float(vf), PROP["tailThickness"]) for vf in v_arr],
        dtype=np.float64,
    )
    ang = u_arr * 2.0 * math.pi
    radial_t = up_t * np.cos(ang)[:, None] + right_t * np.sin(ang)[:, None]
    trip_pts_t = centers_t + radial_t * (radii_t * 1.006)[:, None]

    # Convert Three.js anatomy coordinates -> Blender meters
    trip_pts_b = np.stack(
        [trip_pts_t[:, 0] * SCALE, -trip_pts_t[:, 2] * SCALE, trip_pts_t[:, 1] * SCALE],
        axis=-1,
    )
    trip_nrms_b = np.stack([radial_t[:, 0], -radial_t[:, 2], radial_t[:, 1]], axis=-1)
    trip_nrms_b /= np.maximum(np.linalg.norm(trip_nrms_b, axis=1, keepdims=True), 1e-9)
    trip_tang_b = np.stack([tang_t[:, 0], -tang_t[:, 2], tang_t[:, 1]], axis=-1)
    trip_tang_b /= np.maximum(np.linalg.norm(trip_tang_b, axis=1, keepdims=True), 1e-9)
    trip_uvs = np.stack([u_arr, v_arr], axis=-1)

    # Combine collar + triplets cleanly
    src_b = np.array(
        [tuple(t2b_vec(p.x, p.y, p.z)) for p in tail_centers_t], dtype=np.float64
    )
    c_tidx = np.clip(
        (c_uvs[:, 1] * (len(src_b) - 2)).astype(np.int32), 0, len(src_b) - 2
    )
    c_tang = src_b[c_tidx + 1] - src_b[c_tidx]
    c_tang /= np.maximum(np.linalg.norm(c_tang, axis=1, keepdims=True), 1e-9)
    c_tang -= np.sum(c_tang * c_nrms, axis=1, keepdims=True) * c_nrms
    c_tang /= np.maximum(np.linalg.norm(c_tang, axis=1, keepdims=True), 1e-9)

    pts_b = np.vstack([c_pts, trip_pts_b])
    nrms_b = np.vstack([c_nrms, trip_nrms_b])
    tang_b = np.vstack([c_tang, trip_tang_b])
    uvs = np.vstack([c_uvs, trip_uvs])
    is_collar = np.zeros(len(pts_b), dtype=bool)
    is_collar[: len(c_pts)] = True
    is_center_bristle = np.zeros(len(pts_b), dtype=bool)
    is_center_bristle[len(c_pts) :] = role_arr == 0
    splay_sign = np.zeros(len(pts_b), dtype=np.float64)
    splay_sign[len(c_pts) :] = role_arr.astype(np.float64)

    v_frac = uvs[:, 1]
    n_c = len(pts_b)
    root_blend = np.clip(1.0 - v_frac / 0.16, 0.0, 1.0)
    # Central triplet bristle (~0.62 mm, ~1.4 scale lengths) + flanking pair (~0.42 mm)
    # Short, fine, closely appressed so the overlapping annular epidermal scales & veins shine clearly!
    triplet_len = np.where(is_center_bristle, 0.00062, 0.00042) * (
        1.0 - 0.28 * np.clip((v_frac - 0.55) / 0.45, 0.0, 1.0)
    )
    collar_len = 0.00095 + 0.0032 * (root_blend**1.35)
    lengths = np.where(is_collar, collar_len, triplet_len) * (
        0.88 + 0.24 * rng.random(n_c)
    )

    # Slight natural lateral splay for the left/right hairs of each 3-hair triplet
    lat_vec = np.cross(nrms_b, tang_b)
    lat_vec /= np.maximum(np.linalg.norm(lat_vec, axis=1, keepdims=True), 1e-9)
    lift = np.where(is_collar, 0.22 + 0.14 * root_blend, 0.17)
    dir_v = tang_b + nrms_b * lift[:, None] + lat_vec * (splay_sign * 0.18)[:, None]
    dir_v /= np.maximum(np.linalg.norm(dir_v, axis=1, keepdims=True), 1e-9)

    n_pts = 3
    t_steps = np.linspace(0.0, 1.0, n_pts)[None, :, None]
    pts_out = (pts_b - nrms_b * 0.00002)[:, None, :] + dir_v[:, None, :] * (
        lengths[:, None, None] * t_steps
    )

    r_root = np.where(
        is_collar,
        0.000020 + 0.000016 * root_blend,
        np.where(is_center_bristle, 0.000013, 0.000010),
    )
    radii = r_root[:, None] * np.array([1.0, 0.65, 0.14], dtype=np.float32)[None, :]

    return create_hair_curves_object(
        "Mouse_Tail_Hairs",
        pts_out.reshape(-1, 3),
        radii.reshape(-1),
        n_pts,
        material,
        collection,
        surface_uvs=uvs,
        surface_obj=tail_obj,
    )


def generate_ear_and_paw_fuzz(
    ear_objs: Dict[str, bpy.types.Object],
    paw_skin_objs: Dict[str, bpy.types.Object],
    strain: Dict[str, Any],
    ear_material: bpy.types.Material,
    paw_material: bpy.types.Material,
    collection: bpy.types.Collection,
    seed: int = 209,
) -> Tuple[Dict[str, bpy.types.Object], Dict[str, bpy.types.Object]]:
    """Generate plush outer-pinna velvet pelage, ear-base collar & silky dorsal paw micro-fur."""
    rng = np.random.default_rng(seed)
    ear_fuzz: Dict[str, bpy.types.Object] = {}
    paw_fuzz: Dict[str, bpy.types.Object] = {}

    for side_tag, ear in ear_objs.items():
        # Sample strictly using mesh material slot so outer velvety fuzz never glitches onto inner concha!
        mesh = ear.data
        mesh.calc_loop_triangles()
        tris = mesh.loop_triangles
        verts_co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", verts_co)
        verts_co = verts_co.reshape(-1, 3)
        tri_vi = np.empty(len(tris) * 3, dtype=np.int32)
        tris.foreach_get("vertices", tri_vi)
        tri_vi = tri_vi.reshape(-1, 3)
        tri_li = np.empty(len(tris) * 3, dtype=np.int32)
        tris.foreach_get("loops", tri_li)
        tri_li = tri_li.reshape(-1, 3)
        tri_mat = np.array([t.material_index for t in tris], dtype=np.int32)
        uv_flat = np.empty(len(mesh.loops) * 2, dtype=np.float64)
        mesh.uv_layers[0].data.foreach_get("uv", uv_flat)
        uv_data = uv_flat.reshape(-1, 2)

        p0 = verts_co[tri_vi[:, 0]]
        p1 = verts_co[tri_vi[:, 1]]
        p2 = verts_co[tri_vi[:, 2]]
        cross = np.cross(p1 - p0, p2 - p0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        tri_nrms = cross / np.maximum(2.0 * areas[:, None], 1e-12)
        # Weight outer pinna back/rim (slot 1) heavily; only sparse basal tuft inside concha (slot 0)
        weights = areas * np.where(tri_mat == 1, 1.0, 0.04)
        cdf = np.cumsum(weights)
        cdf /= cdf[-1]
        n_samp = 7500
        chosen = np.clip(np.searchsorted(cdf, rng.random(n_samp)), 0, len(tris) - 1)
        r1 = np.sqrt(rng.random(n_samp))
        r2 = rng.random(n_samp)
        w0, w1, w2 = 1.0 - r1, r1 * (1.0 - r2), r1 * r2
        pts_b = (
            w0[:, None] * p0[chosen]
            + w1[:, None] * p1[chosen]
            + w2[:, None] * p2[chosen]
        )
        nrms_b = tri_nrms[chosen]
        uvs = (
            w0[:, None] * uv_data[tri_li[chosen, 0]]
            + w1[:, None] * uv_data[tri_li[chosen, 1]]
            + w2[:, None] * uv_data[tri_li[chosen, 2]]
        )
        v_uv = uvs[:, 1]
        rad_uv = np.hypot(uvs[:, 0] - 0.5, uvs[:, 1] - 0.5) * 2.0
        is_outer_tri = tri_mat[chosen] == 1
        is_rim = rad_uv > 0.84
        # Plush outer velvet + soft downy basal collar + delicate translucent helix rim micro-fringe!
        prob = np.where(
            is_outer_tri,
            np.where(v_uv < 0.38, 0.98, np.where(is_rim, 0.92, 0.70)),
            np.where(v_uv < 0.34, 0.82, np.where(is_rim, 0.35, 0.0)),
        )
        idx = np.flatnonzero(rng.random(n_samp) < prob)[:4800]
        if len(idx) == 0:
            continue
        pts_b, nrms_b = pts_b[idx], nrms_b[idx]
        v_uv = v_uv[idx]
        rad_i = rad_uv[idx]
        n_c = len(pts_b)

        flow = np.tile(np.array([0.0, 0.34, 0.94]), (n_c, 1))
        flow -= np.sum(flow * nrms_b, axis=1, keepdims=True) * nrms_b
        flow /= np.maximum(np.linalg.norm(flow, axis=1, keepdims=True), 1e-9)
        root_w = np.clip(1.0 - v_uv / 0.36, 0.0, 1.0)
        rim_boost = np.clip((rad_i - 0.82) / 0.16, 0.0, 1.0) * 0.00038
        lengths = (0.00044 + 0.00185 * root_w + rim_boost) * (
            0.72 + 0.56 * rng.random(n_c)
        )

        n_pts = 3
        t_steps = np.linspace(0.0, 1.0, n_pts)[None, :, None]
        pts_out = (pts_b + 0.00004 * nrms_b)[:, None, :] + (flow + 0.16 * nrms_b)[
            :, None, :
        ] * (lengths[:, None, None] * t_steps)
        radii = (0.000014 + 0.000012 * root_w)[:, None] * np.array(
            [1.0, 0.6, 0.12], dtype=np.float32
        )[None, :]
        ear_fuzz[side_tag] = create_hair_curves_object(
            f"Mouse_Ear_Fuzz_{side_tag}",
            pts_out.reshape(-1, 3),
            radii.reshape(-1),
            n_pts,
            ear_material,
            collection,
        )

    # Silky pale dorsal paw micro-hairs feathering from wrist/ankle down to knuckles!
    for bone_key, paw in paw_skin_objs.items():
        pts_b, nrms_b, _ = sample_mesh_triangles(paw, 2400, rng)
        idx = np.flatnonzero(nrms_b[:, 2] > 0.32)[:950]
        if len(idx) == 0:
            continue
        pts_b, nrms_b = pts_b[idx], nrms_b[idx]
        n_c = len(pts_b)
        flow = np.tile(np.array([0.0, -0.96, 0.16]), (n_c, 1))
        flow -= np.sum(flow * nrms_b, axis=1, keepdims=True) * nrms_b
        flow /= np.maximum(np.linalg.norm(flow, axis=1, keepdims=True), 1e-9)
        lengths = 0.00085 * (0.70 + 0.60 * rng.random(n_c))
        n_pts = 3
        t_steps = np.linspace(0.0, 1.0, n_pts)[None, :, None]
        pts_out = pts_b[:, None, :] + (flow + 0.18 * nrms_b)[:, None, :] * (
            lengths[:, None, None] * t_steps
        )
        radii = np.full((n_c, n_pts), 0.000017, dtype=np.float32) * np.array(
            [1.0, 0.6, 0.14], dtype=np.float32
        )
        pale = (
            (0.74, 0.70, 0.66, 0.0)
            if not strain["is_albino"]
            else (0.94, 0.91, 0.88, 0.0)
        )
        tints = np.tile(np.array(pale, dtype=np.float32), (n_c, 1))
        paw_fuzz[bone_key] = create_hair_curves_object(
            f"Mouse_Paw_Fuzz_{bone_key}",
            pts_out.reshape(-1, 3),
            radii.reshape(-1),
            n_pts,
            paw_material,
            collection,
            fur_tints=tints,
        )
    return ear_fuzz, paw_fuzz


def generate_vibrissae(
    head_atlas: HeadSurfaceAtlas,
    material: bpy.types.Material,
    collection: bpy.types.Collection,
    seed: int = 314,
) -> bpy.types.Object:
    """Generate anatomically lowered 5-row mystacial vibrissae (never crossing eye!) + brow/genal hairs."""
    rng = np.random.default_rng(seed)
    n_pts = 10
    all_pts: List[np.ndarray] = []
    all_rads: List[np.ndarray] = []

    def eval_cubic(p0: Vector, p1: Vector, p2: Vector, p3: Vector) -> np.ndarray:
        ts = np.linspace(0.0, 1.0, n_pts)
        curve = np.empty((n_pts, 3), dtype=np.float64)
        for k, t in enumerate(ts):
            mt = 1.0 - t
            p_h = (
                p0 * (mt**3)
                + p1 * (3.0 * mt * mt * t)
                + p2 * (3.0 * mt * t * t)
                + p3 * (t**3)
            )
            p_b = head_local_to_body_t(p_h)
            bv = t2b_vec(p_b.x, p_b.y, p_b.z)
            curve[k] = (bv.x, bv.y, bv.z)
        return curve

    # Anatomically positioned mystacial rows A-E below eye level so ZERO strands bisect cornea!
    rows = [
        # (y, z, count, min_len, max_len, forward, lift, droop)
        (0.036, -0.022, 5, 0.82, 1.42, 0.16, 0.04, -0.09),
        (0.008, -0.010, 6, 1.02, 1.78, 0.24, -0.01, -0.10),
        (-0.022, 0.002, 6, 1.12, 1.98, 0.30, -0.06, -0.12),
        (-0.052, 0.014, 6, 0.94, 1.66, 0.28, -0.12, -0.14),
        (-0.082, 0.024, 5, 0.70, 1.22, 0.22, -0.18, -0.15),
    ]

    for side_sign in (1, -1):
        pad_p, pad_n = head_atlas.anchors["padL" if side_sign > 0 else "padR"]
        pad_v = Vector(pad_p) - Vector(pad_n) * 0.014

        for row_y, row_z, cnt, min_l, max_l, fwd_b, lift_b, droop_b in rows:
            for i in range(cnt):
                c_frac = i / max(1, cnt - 1)
                r_frac = 1.0 - c_frac
                length = lerp(min_l, max_l, c_frac) * (
                    0.90 + 0.20 * float(rng.random())
                )
                j_r = float(rng.random() - 0.5)
                ry = row_y + (r_frac - 0.5) * 0.016 + j_r * 0.014
                rz = row_z + (r_frac - 0.5) * 0.12 + float(rng.random() - 0.5) * 0.014
                fwd = fwd_b + 0.36 * r_frac + float(rng.random() - 0.5) * 0.09
                droop = (
                    droop_b * (0.78 + c_frac * 0.45) + float(rng.random() - 0.5) * 0.020
                )
                back_sweep = length * (0.06 + c_frac * 0.68 + j_r * 0.12)
                rise = lift_b * 1.45 + float(rng.random() - 0.5) * 0.14
                spread = length * (1.02 - 0.28 * r_frac * r_frac)

                p0 = pad_v + Vector((-side_sign * 0.022, ry, rz))
                p1 = pad_v + Vector(
                    (
                        side_sign * spread * 0.34,
                        ry + rise * 0.22 - droop * 0.18,
                        rz + fwd * 0.48 - back_sweep * 0.12,
                    )
                )
                p2 = pad_v + Vector(
                    (
                        side_sign * spread * 0.84,
                        ry + rise * 0.70 + droop * 0.26,
                        rz + fwd * 0.86 - back_sweep * 0.50,
                    )
                )
                p3 = pad_v + Vector(
                    (side_sign * spread, ry + rise + droop, rz + fwd - back_sweep)
                )
                all_pts.append(eval_cubic(p0, p1, p2, p3))

                # Gossamer-fine authentic murine vibrissa gauge (48-70 microns diameter at root)
                r0 = 0.000024 + c_frac * 0.000011
                r_prof = np.linspace(1.0, 0.10, n_pts) ** 1.30
                all_rads.append(r0 * r_prof)

        # Short delicate rostral microvibrissae framing upper lip
        for m in range(6):
            mf = m / 5.0
            ml = 0.15 + mf * 0.13 + float(rng.random()) * 0.04
            p0 = pad_v + Vector(
                (-side_sign * 0.028, -0.028 - mf * 0.022, 0.088 - mf * 0.065)
            )
            p1 = p0 + Vector((side_sign * ml * 0.46, -ml * 0.20, ml * 0.44))
            p2 = p0 + Vector((side_sign * ml * 0.86, -ml * 0.42, ml * 0.56))
            p3 = p0 + Vector((side_sign * ml * 1.06, -ml * 0.60, ml * 0.50))
            all_pts.append(eval_cubic(p0, p1, p2, p3))
            all_rads.append(0.000020 * (np.linspace(1.0, 0.16, n_pts) ** 1.15))

        # Supraorbital brow (4), Genal cheek (3), and Submental chin tactile vibrissae
        eye_p, _ = head_atlas.anchors["eyeL" if side_sign > 0 else "eyeR"]
        ex = float(eye_p[0])
        brow_and_genal_specs = [
            # Supraorbital vibrissae arching gracefully ABOVE the orbit
            (
                Vector((ex * 0.86, 0.35, 0.48)),
                Vector((ex + side_sign * 0.38, 0.70, 0.30)),
                0.000026,
            ),
            (
                Vector((ex * 0.89, 0.34, 0.42)),
                Vector((ex + side_sign * 0.44, 0.64, 0.16)),
                0.000025,
            ),
            (
                Vector((ex * 0.91, 0.31, 0.35)),
                Vector((ex + side_sign * 0.40, 0.52, 0.04)),
                0.000022,
            ),
            # Genal (cheek) vibrissae caudoventral to the eye
            (
                Vector((ex * 1.03, -0.02, 0.22)),
                Vector((ex + side_sign * 0.52, -0.06, -0.06)),
                0.000026,
            ),
            (
                Vector((ex * 1.04, -0.07, 0.18)),
                Vector((ex + side_sign * 0.48, -0.14, -0.12)),
                0.000024,
            ),
            (
                Vector((ex * 1.01, -0.11, 0.26)),
                Vector((ex + side_sign * 0.38, -0.16, 0.02)),
                0.000021,
            ),
        ]
        for p0, p3, r0 in brow_and_genal_specs:
            p1 = p0.lerp(p3, 0.35) + Vector((side_sign * 0.06, 0.05, 0.02))
            p2 = p0.lerp(p3, 0.72) + Vector((side_sign * 0.04, 0.02, -0.01))
            all_pts.append(eval_cubic(p0, p1, p2, p3))
            all_rads.append(r0 * (np.linspace(1.0, 0.12, n_pts) ** 1.18))

        # Submental tactile hairs under the mandible/chin (Landmark #10)
        mouth_p, _ = head_atlas.anchors["mouth"]
        for sm in range(5):
            sf = sm / 4.0
            sm_len = 0.20 + sf * 0.12 + float(rng.random()) * 0.04
            p0 = Vector(mouth_p) + Vector(
                (side_sign * (0.04 + sf * 0.08), -0.06 - sf * 0.03, -0.05 - sf * 0.14)
            )
            p1 = p0 + Vector((side_sign * sm_len * 0.32, -sm_len * 0.38, sm_len * 0.26))
            p2 = p0 + Vector((side_sign * sm_len * 0.68, -sm_len * 0.58, sm_len * 0.36))
            p3 = p0 + Vector((side_sign * sm_len * 0.96, -sm_len * 0.66, sm_len * 0.30))
            all_pts.append(eval_cubic(p0, p1, p2, p3))
            all_rads.append(0.000018 * (np.linspace(1.0, 0.14, n_pts) ** 1.15))

        # Ultra-delicate palpebral micro-eyelash cilia fringing upper eyelid margin
        r_eye = PROP["eyeSize"] * 1.05
        eye_p_l, eye_n_l = head_atlas.anchors["eyeL" if side_sign > 0 else "eyeR"]
        fwd_pref = Vector((side_sign * 0.78, 0.12, 0.63)).normalized()
        out_dir = Vector(eye_n_l).lerp(fwd_pref, 0.44).normalized()
        eye_center_h = Vector(eye_p_l) - out_dir * (r_eye * 0.34)
        q_eye = Vector((0.0, 0.0, 1.0)).rotation_difference(out_dir) @ Quaternion(
            (0.0, 0.0, 1.0), side_sign * 0.055
        )
        c_s = Vector((1.04, 0.94, PROP["eyeProtrusion"] * 0.96)) * 1.022
        for ci in range(14):
            ang_c = math.pi * ((ci + 0.5) / 14.0 - 0.5) * 0.84
            uc, spc = math.sin(ang_c), math.cos(ang_c)
            lx = (0.97 + 0.015 * side_sign * uc) * uc
            ly = 0.045 * side_sign * uc + 0.89 * (spc**1.18)
            rad_c = min(0.93, math.hypot(lx, ly))
            lz = math.sqrt(max(0.0, 1.0 - rad_c * rad_c)) + 0.018
            base_loc = Vector(
                (r_eye * c_s.x * lx, r_eye * c_s.y * ly, r_eye * c_s.z * lz)
            )
            out_loc = Vector((lx * 0.18, 0.55, 0.82)).normalized() * (
                0.048 + 0.018 * spc
            )
            p0 = q_eye @ base_loc + eye_center_h
            p3 = q_eye @ (base_loc + out_loc) + eye_center_h
            p1 = p0.lerp(p3, 0.36) + (q_eye @ Vector((0.0, 0.008, 0.006)))
            p2 = p0.lerp(p3, 0.72) + (q_eye @ Vector((0.0, 0.012, 0.002)))
            all_pts.append(eval_cubic(p0, p1, p2, p3))
            all_rads.append(0.000011 * (np.linspace(1.0, 0.12, n_pts) ** 1.10))

    return create_hair_curves_object(
        "Mouse_Vibrissae",
        np.vstack(all_pts),
        np.concatenate(all_rads),
        n_pts,
        material,
        collection,
    )


def generate_carpal_vibrissae(
    forepaw_anchors: Dict[str, Tuple[int, Vector, float]],
    material: bpy.types.Material,
    collection: bpy.types.Collection,
) -> Dict[str, bpy.types.Object]:
    """Generate tactile Carpal Vibrissae emerging behind the 5 palmar pads at each forewrist."""
    out: Dict[str, bpy.types.Object] = {}
    n_pts = 8
    ts = np.linspace(0.0, 1.0, n_pts)
    paw_scale = PROP["forePawSize"]

    for bone_key, (side_sign, anchor_t, yaw_t) in forepaw_anchors.items():
        rot_y = Euler((0.0, yaw_t, 0.0), "XYZ").to_matrix()
        curves_pts: List[np.ndarray] = []
        curves_rads: List[np.ndarray] = []
        # 3 characteristic ventromedial wrist tactile bristles sweeping caudomedially
        specs = (
            (-0.048, -0.056, -0.046, 0.16, -0.16, -0.10),
            (-0.044, -0.058, -0.060, 0.19, -0.18, -0.14),
            (-0.036, -0.054, -0.072, 0.14, -0.13, -0.16),
        )
        for lx, ly, lz, spread_x, drop_y, sweep_z in specs:
            p0_l = Vector((side_sign * lx * paw_scale, ly, lz * paw_scale))
            p3_l = p0_l + Vector(
                (-side_sign * spread_x * paw_scale, drop_y * 0.20, sweep_z * paw_scale)
            )
            p1_l = p0_l.lerp(p3_l, 0.35) + Vector((0.0, -0.010, 0.010))
            p2_l = p0_l.lerp(p3_l, 0.72) + Vector((0.0, -0.014, 0.004))
            c = np.empty((n_pts, 3), dtype=np.float64)
            for k, t in enumerate(ts):
                mt = 1.0 - t
                pl = (
                    p0_l * (mt**3)
                    + p1_l * (3.0 * mt * mt * t)
                    + p2_l * (3.0 * mt * t * t)
                    + p3_l * (t**3)
                )
                pb = rot_y @ pl + anchor_t
                bv = t2b_vec(pb.x, pb.y, pb.z)
                c[k] = (bv.x, bv.y, bv.z)
            curves_pts.append(c)
            curves_rads.append(0.000024 * (np.linspace(1.0, 0.12, n_pts) ** 1.15))

        out[bone_key] = create_hair_curves_object(
            f"Mouse_Carpal_Vibrissae_{bone_key.split('.')[-1]}",
            np.vstack(curves_pts),
            np.concatenate(curves_rads),
            n_pts,
            material,
            collection,
        )
    return out


def build_ventral_and_anogenital_anatomy(
    sex: str,
    body_bvh: BVHTree,
    detail_mats: Dict[str, bpy.types.Material],
    collection: bpy.types.Collection,
) -> Tuple[
    List[Tuple[bpy.types.Object, str]], List[Tuple[Vector, float]], Dict[str, Any]
]:
    """Build sex-specific ventral mammary papillae (5 pairs in female) & anogenital (AGD) landmarks.

    Returns:
      - List of ``(mesh_object, bone_name)`` to bind cleanly to the armature
      - List of ``(world_center_blender, clear_radius_m)`` zones for soft ventral fur parting
      - Structured anatomical landmark dictionary (including exact AGD in millimeters)
    """
    sex_norm = "male" if str(sex or "female").strip().lower() == "male" else "female"
    bound_objs: List[Tuple[bpy.types.Object, str]] = []
    clear_zones: List[Tuple[Vector, float]] = []
    landmarks: Dict[str, Any] = {"sex": sex_norm, "mammary_papillae_count": 0}

    def project_ventral(tx: float, tz: float) -> Tuple[Vector, Vector]:
        """Cast a vertical ray upward at exact (tx, tz) to hit the true ventral belly surface."""
        ray_origin = t2b_vec(tx, -2.4, tz)
        loc, nrm, _fi, _dist = body_bvh.ray_cast(ray_origin, Vector((0.0, 0.0, 1.0)))
        if loc is not None:
            n_v = Vector(nrm).normalized()
            if n_v.z > 0.0:
                n_v = -n_v
            return Vector(loc), n_v
        probe_b = t2b_vec(tx, -0.75, tz)
        loc_n, nrm_n, _fi2, _dist2 = body_bvh.find_nearest(probe_b)
        if loc_n is None:
            return t2b_vec(tx, -0.78, tz), Vector((0.0, 0.0, -1.0))
        return Vector(loc_n), Vector(nrm_n).normalized()

    def build_bump_part(
        name: str,
        center_b: Vector,
        normal_b: Vector,
        rx: float,
        ry: float,
        rz: float,
        mat: bpy.types.Material,
        *,
        dimple_depth: float = 0.0,
        cleft_aspect: float = 1.0,
        segs: Tuple[int, int] = (20, 14),
    ) -> bpy.types.Object:
        z_ax = Vector((0.0, 0.0, 1.0))
        q = z_ax.rotation_difference(normal_b)
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(
            bm, u_segments=segs[0], v_segments=segs[1], radius=1.0
        )
        for v in bm.verts:
            ux, uy, uz = v.co.x, v.co.y, v.co.z
            lx, ly, lz = ux * rx, uy * ry, uz * rz
            if dimple_depth > 0.0 and uz > 0.0:
                r_c = math.hypot(ux / max(cleft_aspect, 0.2), uy)
                pit = math.exp(-((r_c / 0.42) ** 2))
                lz -= dimple_depth * pit * uz
            v.co = center_b + (q @ Vector((lx, ly, lz)))
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        obj = bpy.data.objects.new(name, mesh)
        obj.data.materials.append(mat)
        obj["annolid_body_part"] = "torso"
        collection.objects.link(obj)
        return obj

    # 1. Female Mammary Line: 5 symmetric pairs = 10 Mammary Papillae (3 Thoracic + 2 Inguinal)
    if sex_norm == "female":
        nipple_specs = (
            ("Thoracic_1", 1.04, 0.30, "thorax"),
            ("Thoracic_2", 0.54, 0.35, "thorax"),
            ("Thoracic_3", 0.04, 0.35, "lumbar"),
            ("Inguinal_1", -0.58, 0.33, "pelvis"),
            ("Inguinal_2", -1.04, 0.26, "pelvis"),
        )
        mam_coords: Dict[str, List[float]] = {}
        for label, tz, tx_abs, bone_name in nipple_specs:
            for side_sign, stag in ((1, "L"), (-1, "R")):
                pos_b, nrm_b = project_ventral(side_sign * tx_abs, tz)
                # Subtle delicate rose areola halo + tiny elevated central mammary papilla dome
                areola = build_bump_part(
                    f"Mouse_Mammary_Areola_{label}_{stag}",
                    pos_b - nrm_b * 0.00016,
                    nrm_b,
                    0.00120,
                    0.00120,
                    0.00036,
                    detail_mats["mammary"],
                    segs=(18, 12),
                )
                papilla = build_bump_part(
                    f"Mouse_Mammary_Papilla_{label}_{stag}",
                    pos_b + nrm_b * 0.00018,
                    nrm_b,
                    0.00048,
                    0.00048,
                    0.00072,
                    detail_mats["mucosal"],
                    segs=(16, 12),
                )
                bound_objs.append((areola, bone_name))
                bound_objs.append((papilla, bone_name))
                clear_zones.append((pos_b, 0.0017))
                mam_coords[f"{label}_{stag}"] = [
                    round(float(pos_b.x), 6),
                    round(float(pos_b.y), 6),
                    round(float(pos_b.z), 6),
                ]
        landmarks["mammary_papillae_count"] = 10
        landmarks["mammary_papillae"] = mam_coords

    # 2. Anogenital Region & Sexing Landmarks (AGD: ~1.8x longer in males than females!)
    anus_pos, anus_nrm = project_ventral(0.0, -1.66)
    anus_rim = build_bump_part(
        "Mouse_Anus",
        anus_pos - anus_nrm * 0.00010,
        anus_nrm,
        0.00112,
        0.00098,
        0.00050,
        detail_mats["mucosal"],
        dimple_depth=0.00062,
        segs=(22, 14),
    )
    anus_core = build_bump_part(
        "Mouse_Anus_Aperture",
        anus_pos + anus_nrm * 0.00010,
        anus_nrm,
        0.00046,
        0.00040,
        0.00026,
        detail_mats["oral"],
        segs=(16, 10),
    )
    bound_objs.extend([(anus_rim, "pelvis"), (anus_core, "pelvis")])
    clear_zones.append((anus_pos, 0.0020))

    if sex_norm == "female":
        # Female: short AGD (~5.0 mm) + delicate Vaginal Opening cleft directly between papilla & anus
        vag_pos, vag_nrm = project_ventral(0.0, -1.48)
        vag_rim = build_bump_part(
            "Mouse_Vaginal_Opening",
            vag_pos - vag_nrm * 0.00008,
            vag_nrm,
            0.00105,
            0.00122,
            0.00046,
            detail_mats["mucosal"],
            dimple_depth=0.00058,
            cleft_aspect=0.52,
            segs=(20, 14),
        )
        vag_cleft = build_bump_part(
            "Mouse_Vaginal_Cleft",
            vag_pos + vag_nrm * 0.00012,
            vag_nrm,
            0.00030,
            0.00068,
            0.00024,
            detail_mats["oral"],
            segs=(14, 10),
        )
        gp_pos, gp_nrm = project_ventral(0.0, -1.30)
        genital_pap = build_bump_part(
            "Mouse_Genital_Papilla",
            gp_pos + gp_nrm * 0.00022,
            gp_nrm,
            0.00095,
            0.00100,
            0.00110,
            detail_mats["mucosal"],
            dimple_depth=0.00034,
            segs=(20, 14),
        )
        bound_objs.extend(
            [
                (vag_rim, "pelvis"),
                (vag_cleft, "pelvis"),
                (genital_pap, "pelvis"),
            ]
        )
        clear_zones.extend([(vag_pos, 0.0018), (gp_pos, 0.0020)])
        landmarks["vaginal_opening"] = [
            round(float(vag_pos.x), 6),
            round(float(vag_pos.y), 6),
            round(float(vag_pos.z), 6),
        ]
    else:
        # Male: ~1.8x longer AGD (~8.6 mm), larger prominent Genital Papilla/Prepuce & bilateral Scrotal bulges!
        gp_pos, gp_nrm = project_ventral(0.0, -1.04)
        genital_pap = build_bump_part(
            "Mouse_Genital_Papilla_Prepuce",
            gp_pos + gp_nrm * 0.00048,
            gp_nrm,
            0.00155,
            0.00175,
            0.00185,
            detail_mats["mucosal"],
            dimple_depth=0.00050,
            segs=(24, 16),
        )
        bound_objs.append((genital_pap, "pelvis"))
        clear_zones.append((gp_pos, 0.0022))
        for side_sign, stag in ((1, "L"), (-1, "R")):
            sc_pos, sc_nrm = project_ventral(side_sign * 0.16, -1.42)
            scrotum = build_bump_part(
                f"Mouse_Scrotal_Bulge_{stag}",
                sc_pos - sc_nrm * 0.00055,
                sc_nrm,
                0.0026,
                0.0034,
                0.0017,
                detail_mats["paw_skin"],
                segs=(20, 14),
            )
            bound_objs.append((scrotum, "pelvis"))

    agd_mm = (gp_pos - anus_pos).length * 1000.0
    landmarks["anus"] = [
        round(float(anus_pos.x), 6),
        round(float(anus_pos.y), 6),
        round(float(anus_pos.z), 6),
    ]
    landmarks["genital_papilla"] = [
        round(float(gp_pos.x), 6),
        round(float(gp_pos.y), 6),
        round(float(gp_pos.z), 6),
    ]
    landmarks["anogenital_distance_mm"] = round(float(agd_mm), 2)
    return bound_objs, clear_zones, landmarks


# ---------------------------------------------------------------------------
# Hierarchical Blender Armature & 13 Canonical Annolid Keypoints
# ---------------------------------------------------------------------------
def build_armature_and_keypoints(
    head_atlas: HeadSurfaceAtlas,
    tail_centers_t: List[Vector],
    body_obj: bpy.types.Object,
    head_children: List[bpy.types.Object],
    ear_groups: Dict[str, List[bpy.types.Object]],
    paw_groups: Dict[str, List[bpy.types.Object]],
    tail_obj: bpy.types.Object,
    mouse_collection: bpy.types.Collection,
    kp_collection: bpy.types.Collection,
    pose: str = "alert",
    extra_bone_bindings: Sequence[Tuple[bpy.types.Object, str]] = (),
) -> Tuple[bpy.types.Object, Dict[str, bpy.types.Object]]:
    arm_data = bpy.data.armatures.new("Mouse_Rig_Data")
    arm_data.display_type = "STICK"
    arm_obj = bpy.data.objects.new("Mouse_Rig", arm_data)
    mouse_collection.objects.link(arm_obj)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def add_bone(
        name: str,
        head_t: Vector,
        tail_t: Vector,
        parent_name: Optional[str] = None,
        connected: bool = False,
    ) -> bpy.types.EditBone:
        b = eb.new(name)
        b.head = t2b_vec(head_t.x, head_t.y, head_t.z)
        b.tail = t2b_vec(tail_t.x, tail_t.y, tail_t.z)
        if (b.tail - b.head).length < 1e-4:
            b.tail = b.head + Vector((0.0, -0.003, 0.0))
        if parent_name:
            b.parent = eb[parent_name]
            b.use_connect = connected
        return b

    nose_b_t = head_local_to_body_t(head_atlas.anchors["nose"][0])
    earL_t = head_local_to_body_t(head_atlas.anchors["earL"][0])
    earR_t = head_local_to_body_t(head_atlas.anchors["earR"][0])

    # Spine chain
    add_bone("root", Vector((0.0, -0.98, 0.0)), Vector((0.0, -0.66, 0.0)))
    add_bone("pelvis", Vector((0.0, -0.08, -1.55)), Vector((0.0, 0.12, -0.60)), "root")
    add_bone(
        "lumbar", Vector((0.0, 0.12, -0.60)), Vector((0.0, 0.22, 0.55)), "pelvis", True
    )
    add_bone(
        "thorax", Vector((0.0, 0.22, 0.55)), Vector((0.0, 0.18, 1.70)), "lumbar", True
    )
    add_bone(
        "neck", Vector((0.0, 0.18, 1.70)), Vector((0.0, 0.25, 2.26)), "thorax", True
    )
    add_bone("head", Vector((0.0, 0.25, 2.26)), nose_b_t, "neck", True)
    add_bone("ear.L", earL_t, earL_t + Vector((0.28, 0.42, -0.12)), "head")
    add_bone("ear.R", earR_t, earR_t + Vector((-0.28, 0.42, -0.12)), "head")

    for s, tag in ((1, "L"), (-1, "R")):
        z_stride = 0.12 if s > 0 else -0.06
        add_bone(
            f"upper_arm.{tag}",
            Vector((s * 0.34, -0.12, 1.74)),
            Vector((s * 0.38, -0.50, 1.38)),
            "thorax",
        )
        add_bone(
            f"forearm.{tag}",
            Vector((s * 0.38, -0.50, 1.38)),
            Vector((s * 0.36, -0.90, 1.84 + z_stride)),
            f"upper_arm.{tag}",
            True,
        )
        add_bone(
            f"forepaw.{tag}",
            Vector((s * 0.36, -0.90, 1.84 + z_stride)),
            Vector((s * 0.40, -0.98, 2.16 + z_stride)),
            f"forearm.{tag}",
            True,
        )

    for s, tag in ((1, "L"), (-1, "R")):
        add_bone(
            f"thigh.{tag}",
            Vector((s * 0.52, -0.06, -0.90)),
            Vector((s * 0.61, -0.46, -0.52)),
            "pelvis",
        )
        add_bone(
            f"shank.{tag}",
            Vector((s * 0.61, -0.46, -0.52)),
            Vector((s * 0.55, -0.90, -1.06)),
            f"thigh.{tag}",
            True,
        )
        add_bone(
            f"hindpaw.{tag}",
            Vector((s * 0.55, -0.90, -1.06)),
            Vector((s * 0.62, -0.98, -0.54)),
            f"shank.{tag}",
            True,
        )

    tail_indices = np.linspace(0, len(tail_centers_t) - 1, 11).astype(int)
    prev_b = "pelvis"
    for ti in range(10):
        bname = f"tail_{ti + 1:02d}"
        add_bone(
            bname,
            tail_centers_t[tail_indices[ti]],
            tail_centers_t[tail_indices[ti + 1]],
            prev_b,
            ti > 0,
        )
        prev_b = bname

    bpy.ops.object.mode_set(mode="OBJECT")

    # Smooth distance-based harmonic skinning on unified body mesh
    bone_segs = []
    for b in arm_data.bones:
        if b.name in ("root", "ear.L", "ear.R") or b.name.startswith("tail_0"):
            if b.name != "tail_01":
                continue
        bone_segs.append(
            (
                b.name,
                np.array(b.head_local, dtype=np.float64),
                np.array(b.tail_local, dtype=np.float64),
            )
        )

    v_co = np.empty(len(body_obj.data.vertices) * 3, dtype=np.float64)
    body_obj.data.vertices.foreach_get("co", v_co)
    v_co = v_co.reshape(-1, 3)

    weights = np.zeros((len(v_co), len(bone_segs)), dtype=np.float64)
    sigma = 0.0155
    for bi, (bname, h_pt, t_pt) in enumerate(bone_segs):
        ab = t_pt - h_pt
        ab2 = max(float(np.dot(ab, ab)), 1e-10)
        t_proj = np.clip(np.sum((v_co - h_pt) * ab, axis=1) / ab2, 0.0, 1.0)
        d2 = np.sum((v_co - (h_pt + t_proj[:, None] * ab)) ** 2, axis=1)
        loc_sig = (
            0.0072
            if (".L" in bname or ".R" in bname)
            else (0.0150 if bname in ("head", "neck") else sigma)
        )
        weights[:, bi] = np.exp(-d2 / (2.0 * loc_sig * loc_sig))

    # 1. Rigidly lock bony cranium & muzzle (tz >= 2.38) 100% to `head` bone so facial organs
    #    (rhinarium, eyelids, eyes, incisors, vibrissae) NEVER shear relative to furred snout!
    head_idx = next((bi for bi, (bn, _, _) in enumerate(bone_segs) if bn == "head"), -1)
    if head_idx >= 0:
        v_tz = -v_co[:, 1] / SCALE
        v_ty = v_co[:, 2] / SCALE
        # Apply cranial rigid-lock strictly to the head/muzzle region (above forelegs: v_ty > -0.62)
        hl_t = np.clip((v_tz - 1.98) / 0.42, 0.0, 1.0)
        head_lock = (
            hl_t * hl_t * (3.0 - 2.0 * hl_t) * np.clip((v_ty + 0.62) / 0.24, 0.0, 1.0)
        )
        weights /= np.maximum(np.sum(weights, axis=1, keepdims=True), 1e-12)
        weights *= (1.0 - head_lock)[:, None]
        weights[:, head_idx] += head_lock

    weights /= np.maximum(np.sum(weights, axis=1, keepdims=True), 1e-12)
    for bi, (bname, _, _) in enumerate(bone_segs):
        vg = body_obj.vertex_groups.new(name=bname)
        w_col = weights[:, bi]
        for vi in np.flatnonzero(w_col > 0.015):
            vg.add([int(vi)], float(w_col[vi]), "REPLACE")

    body_obj.parent = arm_obj
    arm_mod = body_obj.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = arm_obj

    t_co = np.empty(len(tail_obj.data.vertices) * 3, dtype=np.float64)
    tail_obj.data.vertices.foreach_get("co", t_co)
    t_co = t_co.reshape(-1, 3)
    tail_bones = [
        (
            b.name,
            np.array(b.head_local, dtype=np.float64),
            np.array(b.tail_local, dtype=np.float64),
        )
        for b in arm_data.bones
        if b.name.startswith("tail_") or b.name == "pelvis"
    ]
    tw = np.zeros((len(t_co), len(tail_bones)), dtype=np.float64)
    for bi, (bname, h_pt, t_pt) in enumerate(tail_bones):
        ab = t_pt - h_pt
        ab2 = max(float(np.dot(ab, ab)), 1e-10)
        t_proj = np.clip(np.sum((t_co - h_pt) * ab, axis=1) / ab2, 0.0, 1.0)
        d2 = np.sum((t_co - (h_pt + t_proj[:, None] * ab)) ** 2, axis=1)
        tw[:, bi] = np.exp(-d2 / (2.0 * 0.0065 * 0.0065))
    tw /= np.maximum(np.sum(tw, axis=1, keepdims=True), 1e-12)
    for bi, (bname, _, _) in enumerate(tail_bones):
        vg = tail_obj.vertex_groups.new(name=bname)
        for vi in np.flatnonzero(tw[:, bi] > 0.01):
            vg.add([int(vi)], float(tw[vi, bi]), "REPLACE")
    tail_obj.parent = arm_obj
    t_mod = tail_obj.modifiers.new("Armature", "ARMATURE")
    t_mod.object = arm_obj

    def bind_to_bone(obj: bpy.types.Object, bone_name: str) -> None:
        if obj.type == "MESH":
            vg = obj.vertex_groups.new(name=bone_name)
            vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
            obj.parent = arm_obj
            m = obj.modifiers.new("Armature", "ARMATURE")
            m.object = arm_obj
        else:
            obj.parent = arm_obj
            obj.parent_type = "BONE"
            obj.parent_bone = bone_name
            bone = arm_data.bones[bone_name]
            bone_tail_mat = bone.matrix_local @ Matrix.Translation(
                (0.0, bone.length, 0.0)
            )
            obj.matrix_parent_inverse = (
                arm_obj.matrix_world @ bone_tail_mat
            ).inverted()

    for hc_obj in head_children:
        bind_to_bone(hc_obj, "head")
    for side_tag, e_objs in ear_groups.items():
        for e_obj in e_objs:
            bind_to_bone(e_obj, f"ear.{side_tag}")
    for key, objs in paw_groups.items():
        for po in objs:
            bind_to_bone(po, key)
    for extra_obj, extra_bone in extra_bone_bindings:
        if extra_bone in arm_data.bones:
            bind_to_bone(extra_obj, extra_bone)

    pb = arm_obj.pose.bones
    for b in pb:
        b.rotation_mode = "XYZ"
    if pose == "alert":
        # Natural living asymmetric inquisitive pause while keeping ALL 4 paws solidly grounded!
        pb["lumbar"].rotation_euler = Euler((0.0, 0.0, math.radians(1.5)), "XYZ")
        pb["thorax"].rotation_euler = Euler((0.0, 0.0, math.radians(2.5)), "XYZ")
        pb["neck"].rotation_euler = Euler(
            (math.radians(-2.5), 0.0, math.radians(4.5)), "XYZ"
        )
        pb["head"].rotation_euler = Euler(
            (math.radians(-3.0), math.radians(2.5), math.radians(7.5)), "XYZ"
        )
        pb["ear.L"].rotation_euler = Euler(
            (math.radians(2.0), 0.0, math.radians(-2.5)), "XYZ"
        )
        pb["ear.R"].rotation_euler = Euler(
            (math.radians(-1.5), 0.0, math.radians(3.0)), "XYZ"
        )
    elif pose == "sniff":
        pb["neck"].rotation_euler = Euler(
            (math.radians(10.0), 0.0, math.radians(5.0)), "XYZ"
        )
        pb["head"].rotation_euler = Euler(
            (math.radians(14.0), 0.0, math.radians(8.0)), "XYZ"
        )
    elif pose == "rearing":
        pb["pelvis"].rotation_euler = Euler((math.radians(-24.0), 0.0, 0.0), "XYZ")
        pb["lumbar"].rotation_euler = Euler((math.radians(-16.0), 0.0, 0.0), "XYZ")
        pb["thorax"].rotation_euler = Euler((math.radians(-10.0), 0.0, 0.0), "XYZ")
        pb["head"].rotation_euler = Euler(
            (math.radians(24.0), 0.0, math.radians(8.0)), "XYZ"
        )
        pb["upper_arm.L"].rotation_euler = Euler((math.radians(35.0), 0.0, 0.0), "XYZ")
        pb["upper_arm.R"].rotation_euler = Euler((math.radians(35.0), 0.0, 0.0), "XYZ")

    kp_specs: Dict[str, Tuple[Vector, str]] = {
        "nose": (nose_b_t, "head"),
        "left_ear": (earL_t + Vector((0.20, 0.28, -0.06)), "ear.L"),
        "right_ear": (earR_t + Vector((-0.20, 0.28, -0.06)), "ear.R"),
        "neck": (Vector((0.0, 0.38, 1.96)), "neck"),
        "spine_mid": (Vector((0.0, 0.62, -0.10)), "lumbar"),
        "left_hip": (Vector((0.60, 0.02, -0.92)), "pelvis"),
        "right_hip": (Vector((-0.60, 0.02, -0.92)), "pelvis"),
        "tail_base": (tail_centers_t[0], "tail_01"),
        "tail_mid": (tail_centers_t[len(tail_centers_t) // 2], "tail_05"),
        "tail_tip": (tail_centers_t[-1], "tail_10"),
        "left_forepaw": (Vector((0.39, -0.97, 2.08)), "forepaw.L"),
        "right_forepaw": (Vector((-0.39, -0.97, 1.90)), "forepaw.R"),
        "left_hindpaw": (Vector((0.60, -0.97, -0.76)), "hindpaw.L"),
        "right_hindpaw": (Vector((-0.60, -0.97, -0.76)), "hindpaw.R"),
    }
    kp_objs: Dict[str, bpy.types.Object] = {}
    for kp_name, (pt_t, bone_name) in kp_specs.items():
        emp = bpy.data.objects.new(f"kp_{kp_name}", None)
        emp.empty_display_type = "SPHERE"
        emp.empty_display_size = 0.0018
        kp_collection.objects.link(emp)
        emp.location = t2b_vec(pt_t.x, pt_t.y, pt_t.z)
        emp.parent = arm_obj
        emp.parent_type = "BONE"
        emp.parent_bone = bone_name
        bone = arm_data.bones[bone_name]
        bone_tail_mat = bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))
        emp.matrix_parent_inverse = (arm_obj.matrix_world @ bone_tail_mat).inverted()
        emp.hide_render = True
        kp_objs[kp_name] = emp

    return arm_obj, kp_objs


# ---------------------------------------------------------------------------
# Tactile Natural-Stone / Lab Studio Environment, Wildlife Lighting & Cameras
# ---------------------------------------------------------------------------
def build_environment_and_lights(
    strain: Dict[str, Any],
    scene_mode: str,
    env_collection: bpy.types.Collection,
) -> None:
    """Create 360-degree seamless tactile mineral-stone studio dish & wildlife macro lighting."""
    bm = bmesh.new()
    n_rings, n_segs = 32, 64
    center_v = bm.verts.new((0.0, 0.0, 0.0))
    rings_v = []
    for ir in range(1, n_rings + 1):
        t = ir / n_rings
        r = 0.015 + (t**1.35) * 0.92
        z = 0.0 if r <= 0.28 else 0.58 * (((r - 0.28) / 0.655) ** 2.15)
        ring = []
        for s in range(n_segs):
            ang = (s / n_segs) * 2.0 * math.pi
            ring.append(bm.verts.new((math.cos(ang) * r, math.sin(ang) * r, z)))
        rings_v.append(ring)
    for s in range(n_segs):
        sn = (s + 1) % n_segs
        bm.faces.new((center_v, rings_v[0][s], rings_v[0][sn]))
    for ir in range(len(rings_v) - 1):
        for s in range(n_segs):
            sn = (s + 1) % n_segs
            bm.faces.new(
                (
                    rings_v[ir][s],
                    rings_v[ir + 1][s],
                    rings_v[ir + 1][sn],
                    rings_v[ir][sn],
                )
            )
    mesh = bpy.data.meshes.new("Studio_Cyclorama_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    floor = bpy.data.objects.new("Studio_Floor_Cyclorama", mesh)
    env_collection.objects.link(floor)

    # Tactile matte limestone / scientific bench surface (multi-octave mineral speckle & micro-pits)
    fmat = bpy.data.materials.new("Mat_Studio_Floor")
    nt = enable_nodes(fmat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    macro_noise = nt.nodes.new("ShaderNodeTexNoise")
    macro_noise.inputs["Scale"].default_value = 14.0
    macro_noise.inputs["Detail"].default_value = 6.0
    macro_noise.inputs["Roughness"].default_value = 0.62
    nt.links.new(tc.outputs["Object"], macro_noise.inputs["Vector"])

    speckle = nt.nodes.new("ShaderNodeTexVoronoi")
    speckle.inputs["Scale"].default_value = 420.0
    nt.links.new(tc.outputs["Object"], speckle.inputs["Vector"])

    micro_noise = nt.nodes.new("ShaderNodeTexNoise")
    micro_noise.inputs["Scale"].default_value = 1100.0
    micro_noise.inputs["Detail"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], micro_noise.inputs["Vector"])

    fc = strain["floor_color"]
    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.inputs["A"].default_value = (fc[0] * 0.84, fc[1] * 0.84, fc[2] * 0.83, 1.0)
    col_mix.inputs["B"].default_value = (fc[0] * 1.12, fc[1] * 1.10, fc[2] * 1.08, 1.0)
    nt.links.new(macro_noise.outputs["Fac"], col_mix.inputs["Factor"])

    # Monochrome mineral stone speckle (Voronoi Distance -> subtle neutral dark/light mineral flecks!)
    speck_ramp = nt.nodes.new("ShaderNodeValToRGB")
    speck_ramp.color_ramp.elements[0].position = 0.08
    speck_ramp.color_ramp.elements[0].color = (0.78, 0.77, 0.75, 1.0)
    speck_ramp.color_ramp.elements[1].position = 0.72
    speck_ramp.color_ramp.elements[1].color = (1.05, 1.04, 1.02, 1.0)
    nt.links.new(speckle.outputs["Distance"], speck_ramp.inputs["Fac"])

    speck_mix = nt.nodes.new("ShaderNodeMix")
    speck_mix.data_type = "RGBA"
    speck_mix.blend_type = "MULTIPLY"
    speck_mix.inputs["Factor"].default_value = 0.35
    nt.links.new(col_mix.outputs["Result"], speck_mix.inputs["A"])
    nt.links.new(speck_ramp.outputs["Color"], speck_mix.inputs["B"])

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.inputs["From Min"].default_value = 0.20
    rough_map.inputs["From Max"].default_value = 0.80
    rough_map.inputs["To Min"].default_value = 0.68
    rough_map.inputs["To Max"].default_value = 0.90
    nt.links.new(macro_noise.outputs["Fac"], rough_map.inputs["Value"])

    bump_sum = nt.nodes.new("ShaderNodeMath")
    bump_sum.operation = "MULTIPLY_ADD"
    bump_sum.inputs[1].default_value = 0.65
    nt.links.new(micro_noise.outputs["Fac"], bump_sum.inputs[0])
    nt.links.new(speckle.outputs["Distance"], bump_sum.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.00022
    nt.links.new(bump_sum.outputs["Value"], bump.inputs["Height"])

    nt.links.new(speck_mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Specular IOR Level"].default_value = 0.26
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    floor.data.materials.append(fmat)

    if scene_mode == "arena":
        wall_h, wall_t, half = 0.14, 0.005, 0.16
        wmat = bpy.data.materials.new("Mat_Arena_Wall")
        wbsdf = enable_nodes(wmat).nodes.get("Principled BSDF")
        wbsdf.inputs["Base Color"].default_value = (0.58, 0.57, 0.55, 1.0)
        wbsdf.inputs["Roughness"].default_value = 0.48
        for wname, loc, dim in (
            ("Arena_Wall_Back", (0.0, half, wall_h * 0.5), (half * 2, wall_t, wall_h)),
            ("Arena_Wall_Left", (half, 0.0, wall_h * 0.5), (wall_t, half * 2, wall_h)),
            (
                "Arena_Wall_Right",
                (-half, 0.0, wall_h * 0.5),
                (wall_t, half * 2, wall_h),
            ),
        ):
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
            w = bpy.context.active_object
            w.name = wname
            w.scale = dim
            w.data.materials.append(wmat)
            if w.name not in env_collection.objects:
                env_collection.objects.link(w)
                bpy.context.scene.collection.objects.unlink(w)

    # Subtle natural sky-gradient studio wrap (deep enough that fur micro-shadows stay lush!)
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("Mouse_Studio_World")
        bpy.context.scene.world = world
    wnt = enable_nodes(world)
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    bg = wnt.nodes.new("ShaderNodeBackground")
    tc_w = wnt.nodes.new("ShaderNodeTexCoord")
    sep_w = wnt.nodes.new("ShaderNodeSeparateXYZ")
    ramp_w = wnt.nodes.new("ShaderNodeValToRGB")
    ramp_w.color_ramp.elements[0].position = 0.0
    ramp_w.color_ramp.elements[0].color = (0.055, 0.052, 0.050, 1.0)
    ramp_w.color_ramp.elements[1].position = 0.65
    ramp_w.color_ramp.elements[1].color = (0.145, 0.160, 0.185, 1.0)
    wnt.links.new(tc_w.outputs["Generated"], sep_w.inputs["Vector"])
    wnt.links.new(sep_w.outputs["Z"], ramp_w.inputs["Fac"])
    wnt.links.new(ramp_w.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.15
    wnt.links.new(bg.outputs["Background"], wout.inputs["Surface"])

    # Photographic Macro Softbox Rig (Octabox Key + Cool Fill + Golden Backlight Halo Rim!)
    def add_area_light(
        name: str,
        loc: Tuple[float, float, float],
        target: Tuple[float, float, float],
        energy: float,
        color: Tuple[float, float, float],
        size_x: float,
        size_y: float,
        shape: str = "RECTANGLE",
        spread_deg: float = 82.0,
    ) -> bpy.types.Object:
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.color = color
        ldata.shape = shape
        ldata.size = size_x
        if shape in ("RECTANGLE", "ELLIPSE"):
            ldata.size_y = size_y
        ldata.spread = math.radians(spread_deg)
        lobj = bpy.data.objects.new(name, ldata)
        env_collection.objects.link(lobj)
        lobj.location = Vector(loc)
        direction = Vector(target) - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lobj

    target_mid = (0.0, 0.005, 0.014)
    # 1. Warm Photographic Octabox Key (DISK shape -> authentic curved natural eye catchlight!)
    add_area_light(
        "Light_Key_Octabox",
        loc=(-0.56, -0.68, 0.54),
        target=(0.0, -0.022, 0.015),
        energy=4.8,
        color=(1.0, 0.96, 0.90),
        size_x=0.34,
        size_y=0.34,
        shape="DISK",
        spread_deg=66.0,
    )
    # 2. Broad Cool Daylight Window Fill
    add_area_light(
        "Light_Fill_Cool",
        loc=(0.72, -0.42, 0.48),
        target=target_mid,
        energy=1.5,
        color=(0.83, 0.91, 1.0),
        size_x=0.58,
        size_y=0.46,
        shape="RECTANGLE",
        spread_deg=96.0,
    )
    # 3. Soft Grazing Warm Rim Backlight -> delicate ear & flyaway halo with ZERO white rump hotspot!
    add_area_light(
        "Light_Rim_Backlight",
        loc=(0.24, 0.90, 0.26),
        target=(0.0, -0.028, 0.018),
        energy=2.0,
        color=(1.0, 0.92, 0.80),
        size_x=0.72,
        size_y=0.32,
        shape="RECTANGLE",
        spread_deg=62.0,
    )
    # 4. Subtle Overhead Lab Diffuser
    add_area_light(
        "Light_Overhead_Soft",
        loc=(0.0, 0.02, 0.98),
        target=(0.0, 0.02, 0.01),
        energy=1.3,
        color=(0.98, 0.98, 1.0),
        size_x=0.52,
        size_y=0.52,
        shape="RECTANGLE",
        spread_deg=80.0,
    )
    # Dedicated soft upward laboratory glass-rig fill light (active ONLY for ventral/paw_ventral views!)
    ventral_fill = add_area_light(
        "Light_Ventral_GlassRig",
        loc=(-0.03, -0.02, -0.18),
        target=(0.0, 0.0, 0.008),
        energy=1.35 if not strain["is_albino"] else 0.92,
        size_x=0.34,
        size_y=0.38,
        color=(1.00, 0.99, 0.97),
        shape="RECTANGLE",
        spread_deg=110.0,
    )
    ventral_fill.hide_render = True
    ventral_fill.hide_viewport = True


def _set_ventral_rig_mode(enabled: bool) -> None:
    """Toggle opaque floor & upward bounce light for crystal-clear ventral glass-rig macro views."""
    floor = bpy.data.objects.get("Studio_Floor_Cyclorama")
    if floor is not None:
        floor.hide_render = bool(enabled)
    vlight = bpy.data.objects.get("Light_Ventral_GlassRig")
    if vlight is not None:
        vlight.hide_render = not bool(enabled)


def build_cameras(
    focus_eye_world: Vector,
    env_collection: bpy.types.Collection,
    kp_objs: Optional[Dict[str, bpy.types.Object]] = None,
) -> Dict[str, bpy.types.Object]:
    """Create 11 macro photography, ventral glass-rig & neuroscience tracking cameras."""
    cams: Dict[str, bpy.types.Object] = {}
    bpy.context.view_layer.update()

    def kp_w(name: str, fallback: Tuple[float, float, float]) -> Vector:
        if kp_objs and name in kp_objs:
            return kp_objs[name].matrix_world.translation.copy()
        return Vector(fallback)

    def add_cam(
        key: str,
        name: str,
        loc: Tuple[float, float, float] | Vector,
        target: Tuple[float, float, float] | Vector,
        lens_mm: float,
        fstop: float,
        focus_pt: Optional[Vector] = None,
        explicit_euler: Optional[Tuple[float, float, float]] = None,
    ) -> None:
        cdata = bpy.data.cameras.new(name)
        cdata.lens = lens_mm
        cdata.sensor_width = 36.0
        cdata.clip_start = 0.001
        cdata.clip_end = 50.0
        cdata.dof.use_dof = fstop > 0.0
        loc_v = Vector(loc)
        tgt_v = Vector(target)
        if fstop > 0.0:
            fp = focus_pt if focus_pt is not None else tgt_v
            cdata.dof.focus_distance = (fp - loc_v).length
            cdata.dof.aperture_fstop = fstop
        cobj = bpy.data.objects.new(name, cdata)
        env_collection.objects.link(cobj)
        cobj.location = loc_v
        if explicit_euler is not None:
            cobj.rotation_euler = Euler(explicit_euler, "XYZ")
        else:
            direction = tgt_v - loc_v
            cobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        cams[key] = cobj

    # 1. Hero 3/4 Wildlife Macro Portrait (low eye-level natural DSLR perspective + subtle DoF)
    add_cam(
        "hero",
        "Cam_Hero_3Quarter",
        loc=(-0.195, -0.162, 0.064),
        target=(0.002, 0.010, 0.014),
        lens_mm=76.0,
        fstop=18.0,
        focus_pt=focus_eye_world,
    )
    # 2. Extreme Macro Face Portrait (sharp focus spanning BOTH wet eye meniscus & pink nose!)
    face_focus = focus_eye_world.lerp(
        Vector(
            (focus_eye_world.x * 0.35, focus_eye_world.y - 0.006, focus_eye_world.z)
        ),
        0.38,
    )
    add_cam(
        "face",
        "Cam_Macro_Face",
        loc=(-0.082, -0.106, 0.036),
        target=(-0.002, -0.032, 0.020),
        lens_mm=88.0,
        fstop=26.0,
        focus_pt=face_focus,
    )
    # 3. Clean Lateral Anatomical Profile
    add_cam(
        "side",
        "Cam_Side_Profile",
        loc=(-0.375, 0.032, 0.028),
        target=(0.0, 0.032, 0.014),
        lens_mm=82.0,
        fstop=22.0,
    )
    # 4. Top-Down Neuroscience Tracking Camera
    add_cam(
        "top",
        "Cam_Top_Dorsal",
        loc=(0.008, 0.032, 0.440),
        target=(0.008, 0.032, 0.012),
        lens_mm=68.0,
        fstop=0.0,
    )
    # 5. Low Macro Ground-Level Paw & Forelimb Inspection Camera
    add_cam(
        "detail",
        "Cam_Macro_Paws",
        loc=(-0.105, -0.075, 0.022),
        target=(-0.004, -0.016, 0.006),
        lens_mm=95.0,
        fstop=16.0,
    )

    # 6-11. Dedicated Extreme Macro & Ventral Glass-Rig Examination Cameras
    nose_w = kp_w("nose", (0.0, -0.056, 0.014))
    earR_w = kp_w("right_ear", (-0.011, -0.024, 0.029))
    fpR_w = kp_w("right_forepaw", (-0.007, -0.033, 0.002))
    hpR_w = kp_w("right_hindpaw", (-0.011, 0.014, 0.002))
    tail_mid_w = kp_w("tail_mid", (0.004, 0.088, 0.004))

    # 6. Snout Macro: Rhinarium cobblestone, comma nares, split philtrum, amber incisors & submental hairs
    snout_tgt = nose_w + Vector((0.001, 0.002, -0.0018))
    add_cam(
        "snout_macro",
        "Cam_Macro_Snout",
        loc=nose_w + Vector((-0.026, -0.044, -0.004)),
        target=snout_tgt,
        lens_mm=108.0,
        fstop=0.0,
        focus_pt=nose_w,
    )
    # 7. Ear Macro: Full Pinna vascular tree, Tragus, Antitragus, Antihelix & External Auditory Meatus
    ear_tgt = earR_w + Vector((0.001, 0.001, 0.0020))
    add_cam(
        "ear_macro",
        "Cam_Macro_Ear",
        loc=earR_w + Vector((-0.046, -0.032, 0.009)),
        target=ear_tgt,
        lens_mm=86.0,
        fstop=0.0,
        focus_pt=ear_tgt,
    )
    # 8. Paws Dorsal/Lateral Macro: Manus 4 digits + vascular claws + Pes metatarsal tendons
    paw_tgt = fpR_w.lerp(hpR_w, 0.16) + Vector((0.001, -0.002, 0.0015))
    add_cam(
        "paws_macro",
        "Cam_Macro_Paws_Closeup",
        loc=fpR_w + Vector((-0.044, -0.032, 0.014)),
        target=paw_tgt,
        lens_mm=110.0,
        fstop=0.0,
        focus_pt=fpR_w,
    )
    # 9. Ventral Glass-Rig Paw Comparison: horizontal wide macro of 4-digit Manus (left: flat Pollex + 5 Palmar Pads + Carpal Vibrissae) vs 5-digit Pes (right: 6 Plantar Pads + Calcaneus)
    fpL_w = kp_w("left_forepaw", (0.004, -0.029, 0.001))
    hpL_w = kp_w("left_hindpaw", (0.008, 0.010, 0.001))
    pv_x = 0.25 * (fpL_w.x + fpR_w.x + hpL_w.x + hpR_w.x)
    pv_y = 0.5 * (min(fpL_w.y, fpR_w.y) + max(hpL_w.y, hpR_w.y))
    pv_tgt = Vector((pv_x, pv_y, 0.001))
    add_cam(
        "paw_ventral",
        "Cam_Ventral_Paws",
        loc=Vector((pv_x, pv_y, -0.128)),
        target=pv_tgt,
        lens_mm=78.0,
        fstop=0.0,
        explicit_euler=(math.pi, 0.0, math.pi * 0.5),
    )
    # 10. Tail Macro: 2048px overlapping epidermal Annuli, 3-hair triplets & lateral caudal vein
    add_cam(
        "tail_macro",
        "Cam_Macro_Tail",
        loc=tail_mid_w + Vector((-0.026, -0.011, 0.010)),
        target=tail_mid_w,
        lens_mm=132.0,
        fstop=0.0,
        focus_pt=tail_mid_w,
    )
    # 11. Ventral Glass-Rig Full Belly & Anogenital (AGD) / Mammary Line Examination Camera
    add_cam(
        "ventral",
        "Cam_Ventral_Anatomy",
        loc=Vector((0.0, 0.004, -0.240)),
        target=Vector((0.0, 0.004, 0.004)),
        lens_mm=62.0,
        fstop=0.0,
        explicit_euler=(math.pi, 0.0, 0.0),
    )
    return cams


def configure_cycles_render(samples: int, res_x: int, res_y: int) -> None:
    """Configure Cycles with GPU acceleration (Metal/OptiX/CUDA/HIP/oneAPI) + OIDN + AgX."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
            except (AttributeError, RuntimeError, TypeError, ValueError):
                continue
            gpu_devices = [d for d in prefs.devices if d.type == backend]
            if gpu_devices:
                for d in prefs.devices:
                    d.use = d.type == backend
                scene.cycles.device = "GPU"
                break
    except (AttributeError, KeyError, RuntimeError):
        scene.cycles.device = "CPU"

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.012
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 6

    scene.cycles_curves.shape = "RIBBONS"
    scene.cycles_curves.subdivisions = 2

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except (RuntimeError, TypeError, ValueError):
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0


def ground_mouse_to_floor(
    arm_obj: bpy.types.Object, paw_objs: List[bpy.types.Object]
) -> float:
    """Measure exact minimum paw Z after deformation and shift Mouse_Rig flush to Z = 0.000."""
    dg = bpy.context.evaluated_depsgraph_get()
    min_z = float("inf")
    for obj in paw_objs:
        ev = obj.evaluated_get(dg)
        mesh = ev.to_mesh()
        mat_w = ev.matrix_world
        for v in mesh.vertices:
            wz = (mat_w @ v.co).z
            if wz < min_z:
                min_z = wz
        ev.to_mesh_clear()
    if math.isfinite(min_z):
        shift_z = -min_z
        arm_obj.location.z += shift_z
        bpy.context.view_layer.update()
        return shift_z
    return 0.0


def export_keypoints_json(
    out_path: Path,
    kp_objs: Dict[str, bpy.types.Object],
    cams: Dict[str, bpy.types.Object],
    strain_key: str,
    pose: str,
    anatomy_landmarks: Optional[Dict[str, Any]] = None,
) -> None:
    scene = bpy.context.scene
    res_x = scene.render.resolution_x
    res_y = scene.render.resolution_y
    bpy.context.view_layer.update()

    kp_3d: Dict[str, List[float]] = {}
    for name, obj in kp_objs.items():
        pos = obj.matrix_world.translation
        kp_3d[name] = [
            round(float(pos.x), 6),
            round(float(pos.y), 6),
            round(float(pos.z), 6),
        ]

    kp_2d_by_cam: Dict[str, Dict[str, List[float]]] = {}
    for ckey, cobj in cams.items():
        proj: Dict[str, List[float]] = {}
        for name, obj in kp_objs.items():
            co_ndc = world_to_camera_view(scene, cobj, obj.matrix_world.translation)
            px = float(co_ndc.x * res_x)
            py = float((1.0 - co_ndc.y) * res_y)
            proj[name] = [round(px, 2), round(py, 2), round(float(co_ndc.z), 5)]
        kp_2d_by_cam[ckey] = proj

    payload = {
        "species": "Mus musculus",
        "strain": strain_key,
        "strain_label": STRAINS[strain_key]["label"],
        "pose": pose,
        "units": "meters",
        "resolution": [res_x, res_y],
        "keypoints_3d_m": kp_3d,
        "keypoints_2d_px": kp_2d_by_cam,
        "external_anatomy": anatomy_landmarks or {},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2) + "\n"
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(out_path.parent),
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(serialized)
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Master Assembly Pipeline
# ---------------------------------------------------------------------------
def build_mouse_digital_twin(
    strain_key: str = "agouti",
    pose: str = "alert",
    scene_mode: str = "studio",
    fur_density: float = 1.0,
    samples: int = 112,
    res_x: int = 1440,
    res_y: int = 1080,
    sex: str = "female",
) -> Dict[str, Any]:
    if strain_key not in STRAINS:
        raise ValueError(f"Unknown strain '{strain_key}'. Choose from {list(STRAINS)}")
    strain = STRAINS[strain_key]
    sex_norm = "male" if str(sex or "female").strip().lower() == "male" else "female"

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    col_mouse = bpy.data.collections.new("Mouse_Digital_Twin")
    col_fur = bpy.data.collections.new("Mouse_Pelage_And_Vibrissae")
    col_kp = bpy.data.collections.new("Annolid_Keypoints")
    col_env = bpy.data.collections.new("Studio_Environment")
    for c in (col_mouse, col_fur, col_kp, col_env):
        scene.collection.children.link(c)

    print(
        f"[MouseTwin] Building hyper-real {strain['label']} ({sex_norm}, pose={pose}, fur_density={fur_density:.2f})..."
    )
    # Synthesize & pack 2048x2048 biological ear vascular tree & tail epidermal scale maps
    ear_bio_img = synthesize_ear_biological_map(size=2048, seed=77)
    tail_scale_img = synthesize_tail_scale_map(size=2048, seed=91)

    head_atlas = HeadSurfaceAtlas()
    tail_centers_t = compute_tail_curve_t(pose)

    # 1. Unified crouched watertight organic body mesh
    body_obj = build_unified_body_mesh(col_mouse, tail_centers_t)
    body_obj.data.materials.append(build_body_skin_material(strain))
    body_obj["annolid_body_part"] = "torso"

    # 2. Split-Philtrum Rhinarium, Sculpted Pinnae (Tragus + Meatus), Optical Eyes + Meniscus
    rhinarium = build_rhinarium(head_atlas, col_mouse)
    rhinarium.data.materials.append(build_rhinarium_material(strain))
    rhinarium["annolid_body_part"] = "snout"

    ear_inner_mat, ear_outer_mat = build_ear_materials(strain, ear_bio_img)
    ear_L = build_pinna_ear(1, head_atlas, col_mouse, asymmetry_tilt=0.028)
    ear_R = build_pinna_ear(-1, head_atlas, col_mouse, asymmetry_tilt=-0.024)
    ear_L["annolid_body_part"] = "left_ear"
    ear_R["annolid_body_part"] = "right_ear"
    for e_o in (ear_L, ear_R):
        e_o.data.materials.append(ear_inner_mat)
        e_o.data.materials.append(ear_outer_mat)

    iris_mat, cornea_mat, lid_mat, meniscus_mat = build_eye_materials(strain)
    iris_L, cornea_L, lid_L, men_L, _ = build_eye_assembly(1, head_atlas, col_mouse)
    iris_R, cornea_R, lid_R, men_R, eyeR_w = build_eye_assembly(
        -1, head_atlas, col_mouse
    )
    for o in (iris_L, iris_R, cornea_L, cornea_R, lid_L, lid_R, men_L, men_R):
        o["annolid_body_part"] = "head"
    for o in (iris_L, iris_R):
        o.data.materials.append(iris_mat)
    for o in (cornea_L, cornea_R):
        o.data.materials.append(cornea_mat)
    for o in (lid_L, lid_R):
        o.data.materials.append(lid_mat)
    for o in (men_L, men_R):
        o.data.materials.append(meniscus_mat)

    incisors, oral_cleft, lower_lip = build_mouth_and_incisors(head_atlas, col_mouse)
    detail_mats = build_paw_and_detail_materials(strain)
    incisors.data.materials.append(detail_mats["incisor"])
    oral_cleft.data.materials.append(detail_mats["oral"])
    lower_lip.data.materials.append(detail_mats["mucosal"])
    for o in (incisors, oral_cleft, lower_lip):
        o["annolid_body_part"] = "snout"

    # 3. Handed Manus Forepaws (4 digits + flat-nailed Pollex + 5 Palmar Pads) & Pes Hindpaws (5 digits + 6 Plantar Pads + Calcaneus)
    paw_groups: Dict[str, List[bpy.types.Object]] = {}
    paw_skin_by_bone: Dict[str, bpy.types.Object] = {}
    forepaw_anchors: Dict[str, Tuple[int, Vector, float]] = {}
    all_paw_objs: List[bpy.types.Object] = []
    for s, tag in ((1, "L"), (-1, "R")):
        side_part = "left" if s > 0 else "right"
        z_stride = 0.12 if s > 0 else -0.06
        f_anchor = Vector((s * 0.37, -0.925, 1.88 + z_stride))
        f_yaw = s * 0.14
        forepaw_anchors[f"forepaw.{tag}"] = (s, f_anchor, f_yaw)
        f_skin, f_pad, f_claw = build_paw(True, s, f_anchor, f_yaw, col_mouse)
        f_skin.data.materials.append(detail_mats["paw_skin"])
        f_pad.data.materials.append(detail_mats["paw_pad"])
        f_claw.data.materials.append(detail_mats["claw"])
        for o in (f_skin, f_pad, f_claw):
            o["annolid_body_part"] = f"{side_part}_forelimb"
        paw_groups[f"forepaw.{tag}"] = [f_skin, f_pad, f_claw]
        paw_skin_by_bone[f"forepaw.{tag}"] = f_skin
        all_paw_objs.extend([f_skin, f_pad, f_claw])

        h_skin, h_pad, h_claw = build_paw(
            False, s, Vector((s * 0.56, -0.925, -0.90)), s * 0.18, col_mouse
        )
        h_skin.data.materials.append(detail_mats["paw_skin"])
        h_pad.data.materials.append(detail_mats["paw_pad"])
        h_claw.data.materials.append(detail_mats["claw"])
        for o in (h_skin, h_pad, h_claw):
            o["annolid_body_part"] = f"{side_part}_hindlimb"
        paw_groups[f"hindpaw.{tag}"] = [h_skin, h_pad, h_claw]
        paw_skin_by_bone[f"hindpaw.{tag}"] = h_skin
        all_paw_objs.extend([h_skin, h_pad, h_claw])

    # 4. High-res Annular Epidermal Scaled Tail (Cauda)
    tail_obj = build_scaled_tail(tail_centers_t, col_mouse)
    tail_obj.data.materials.append(build_tail_material(strain, tail_scale_img))
    tail_obj["annolid_body_part"] = "tail"

    # 4b. Ventral Mammary Papillae (5 pairs in female) & Anogenital Region (AGD sexing landmarks)
    body_bvh = build_mesh_bvh(body_obj)
    ventral_bindings, ventral_clear_zones, anatomy_landmarks = (
        build_ventral_and_anogenital_anatomy(sex_norm, body_bvh, detail_mats, col_mouse)
    )
    anatomy_landmarks["annolid_fine_body_parts"] = [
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
    ]

    # 5. Multi-Scale Clumped Volumetric Pelage + Complete Vibrissae + Tail 3-Hair Triplets
    undercoat_mat = build_hair_material("Mat_Mouse_Undercoat", strain, mode="undercoat")
    guard_mat = build_hair_material("Mat_Mouse_GuardHair", strain, mode="guard")
    facial_mat = build_hair_material("Mat_Mouse_FacialFur", strain, mode="facial")
    ear_fuzz_mat = build_hair_material("Mat_Mouse_EarFuzz", strain, mode="ear_fuzz")
    flyaway_mat = build_hair_material("Mat_Mouse_FlyawayHalo", strain, mode="flyaway")
    whisker_mat = build_hair_material("Mat_Mouse_Whiskers", strain, mode="whisker")
    tail_hair_mat = build_hair_material("Mat_Mouse_TailHairs", strain, mode="tail")

    for other_key, other_strain in STRAINS.items():
        if other_key != strain_key:
            m_lib = build_hair_material(
                f"Lib_GuardHair_{other_key}", other_strain, mode="guard"
            )
            m_lib.use_fake_user = True

    n_under = max(1000, int(138000 * fur_density))
    n_guard = max(500, int(74000 * fur_density))
    n_face = max(500, int(34000 * fur_density))
    n_limb = max(400, int(14000 * fur_density))
    n_fly = max(300, int(12500 * fur_density))
    n_tail_h = max(600, int(12000 * fur_density))

    print(
        f"[MouseTwin] Grooming {n_under + n_guard + n_face + n_limb + n_fly + n_tail_h:,} multi-scale clumped volumetric hair strands..."
    )
    clump_guides = build_voronoi_clump_guides(
        body_obj, n_macro=760, n_micro=4200, seed=707
    )

    under_obj = generate_body_pelage_layer(
        "Mouse_Fur_Undercoat",
        body_obj,
        body_bvh,
        clump_guides,
        head_atlas,
        strain,
        undercoat_mat,
        col_fur,
        count=n_under,
        layer_kind="undercoat",
        seed=101,
        ventral_clear_zones=ventral_clear_zones,
    )
    guard_obj = generate_body_pelage_layer(
        "Mouse_Fur_GuardCoat",
        body_obj,
        body_bvh,
        clump_guides,
        head_atlas,
        strain,
        guard_mat,
        col_fur,
        count=n_guard,
        layer_kind="guard",
        seed=202,
        ventral_clear_zones=ventral_clear_zones,
    )
    face_down_obj = generate_body_pelage_layer(
        "Mouse_Fur_FacialDown",
        body_obj,
        body_bvh,
        clump_guides,
        head_atlas,
        strain,
        facial_mat,
        col_fur,
        count=n_face,
        layer_kind="facial",
        seed=303,
    )
    limb_sleeve_obj = generate_body_pelage_layer(
        "Mouse_Fur_LimbSleeves",
        body_obj,
        body_bvh,
        clump_guides,
        head_atlas,
        strain,
        facial_mat,
        col_fur,
        count=n_limb,
        layer_kind="limb_sleeve",
        seed=333,
    )
    flyaway_obj = generate_body_pelage_layer(
        "Mouse_Fur_BacklitFlyaways",
        body_obj,
        body_bvh,
        clump_guides,
        head_atlas,
        strain,
        flyaway_mat,
        col_fur,
        count=n_fly,
        layer_kind="flyaway",
        seed=355,
    )
    tail_hairs_obj = generate_tail_hairs(
        tail_obj,
        tail_centers_t,
        strain,
        tail_hair_mat,
        col_fur,
        count=n_tail_h,
        seed=404,
    )
    ear_fuzz_map, paw_fuzz_map = generate_ear_and_paw_fuzz(
        {"L": ear_L, "R": ear_R},
        paw_skin_by_bone,
        strain,
        ear_fuzz_mat,
        undercoat_mat,
        col_fur,
        seed=505,
    )
    vibrissae_obj = generate_vibrissae(head_atlas, whisker_mat, col_fur, seed=606)
    carpal_vib_map = generate_carpal_vibrissae(forepaw_anchors, whisker_mat, col_fur)

    # 6. Hierarchical Armature Rigging + 14 Canonical Annolid Keypoints
    head_children = [
        rhinarium,
        iris_L,
        cornea_L,
        lid_L,
        men_L,
        iris_R,
        cornea_R,
        lid_R,
        men_R,
        incisors,
        oral_cleft,
        lower_lip,
        vibrissae_obj,
    ]
    ear_groups: Dict[str, List[bpy.types.Object]] = {
        "L": [ear_L] + ([ear_fuzz_map["L"]] if "L" in ear_fuzz_map else []),
        "R": [ear_R] + ([ear_fuzz_map["R"]] if "R" in ear_fuzz_map else []),
    }
    for bkey, pf_obj in paw_fuzz_map.items():
        paw_groups[bkey].append(pf_obj)
    for bkey, cv_obj in carpal_vib_map.items():
        paw_groups[bkey].append(cv_obj)

    arm_obj, kp_objs = build_armature_and_keypoints(
        head_atlas=head_atlas,
        tail_centers_t=tail_centers_t,
        body_obj=body_obj,
        head_children=head_children,
        ear_groups=ear_groups,
        paw_groups=paw_groups,
        tail_obj=tail_obj,
        mouse_collection=col_mouse,
        kp_collection=col_kp,
        pose=pose,
        extra_bone_bindings=ventral_bindings,
    )

    shift_z = ground_mouse_to_floor(arm_obj, all_paw_objs)
    eyeR_world_final = eyeR_w + Vector((0.0, 0.0, shift_z))

    # 7. Tactile Environment, Wildlife Softbox Lighting & 11 Macro/Ventral Cameras
    build_environment_and_lights(strain, scene_mode, col_env)
    cams = build_cameras(eyeR_world_final, col_env, kp_objs=kp_objs)
    scene.camera = cams["hero"]

    configure_cycles_render(samples, res_x, res_y)

    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                for sp in area.spaces:
                    if sp.type == "VIEW_3D":
                        sp.clip_start = 0.001
                        sp.clip_end = 50.0

    total_curves = sum(
        len(o.data.curves) for o in col_fur.objects if o.type == "CURVES"
    )
    print(
        f"[MouseTwin] Ready ({sex_norm}, AGD={anatomy_landmarks['anogenital_distance_mm']:.2f}mm, "
        f"nipples={anatomy_landmarks['mammary_papillae_count']}): body_polys={len(body_obj.data.polygons):,}, "
        f"total_hair_curves={total_curves:,}, bones={len(arm_obj.data.bones)}, "
        f"ground_shift_mm={shift_z * 1000:.2f}"
    )
    return {
        "armature": arm_obj,
        "body": body_obj,
        "tail": tail_obj,
        "hair_objs": [
            under_obj,
            guard_obj,
            face_down_obj,
            limb_sleeve_obj,
            flyaway_obj,
            tail_hairs_obj,
            vibrissae_obj,
        ],
        "cameras": cams,
        "keypoints": kp_objs,
        "anatomy_landmarks": anatomy_landmarks,
    }


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(
        description="Build and render a hyper-realistic Mus musculus digital twin in Blender."
    )
    parser.add_argument(
        "--strain",
        choices=list(STRAINS.keys()),
        default="agouti",
        help="Laboratory mouse coat strain preset.",
    )
    parser.add_argument(
        "--sex",
        choices=("female", "male"),
        default="female",
        help="External anatomical sex (female: 5 pairs mammary papillae + short AGD; male: long AGD + scrotal bulge).",
    )
    parser.add_argument(
        "--pose",
        choices=("alert", "sniff", "rearing", "neutral"),
        default="alert",
        help="Initial articulated rig pose.",
    )
    parser.add_argument(
        "--scene",
        choices=("studio", "arena"),
        default="studio",
        help="Backdrop environment (seamless tactile stone studio or open-field arena).",
    )
    parser.add_argument(
        "--fur-density",
        type=float,
        default=1.0,
        help="Hair curve count multiplier (1.0 ~= 294k volumetric strands).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=112,
        help="Cycles path-tracing samples per pixel.",
    )
    parser.add_argument(
        "--res",
        default="1440x1080",
        help="Render resolution as WxH.",
    )
    parser.add_argument(
        "--output-blend",
        default="output/blender_mouse_digital_twin/mouse_digital_twin.blend",
        help="Output path for the generated .blend file (empty string skips saving).",
    )
    parser.add_argument(
        "--render-dir",
        default="",
        help="Directory to render PNG previews (omit to skip rendering).",
    )
    parser.add_argument(
        "--cameras",
        default="hero,face,side,top,detail",
        help=(
            "Comma-separated camera keys to render "
            "(hero,face,side,top,detail,snout_macro,ear_macro,paws_macro,paw_ventral,tail_macro,ventral)."
        ),
    )
    parser.add_argument(
        "--export-glb",
        default="",
        help="Optional output path for a lightweight rigged GLB.",
    )
    parser.add_argument(
        "--export-keypoints",
        default="",
        help="Optional JSON path for 3D world and per-camera 2D pixel keypoints.",
    )
    parser.add_argument(
        "--export-mujoco-assets",
        default="",
        help="Optional output directory for MuJoCo-aligned anatomical .obj visual meshes.",
    )
    return parser.parse_args(argv)


def _write_obj_atomic(
    out_path: Path,
    verts_mj: Sequence[Tuple[float, float, float]],
    tris: Sequence[Tuple[int, int, int]],
) -> None:
    """Atomically write a triangulated Wavefront OBJ mesh in MuJoCo meters."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Annolid Blender -> MuJoCo Mus musculus visual mesh (meters, +X forward, +Z up)"
    ]
    for vx, vy, vz in verts_mj:
        lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
    for a, b, c in tris:
        lines.append(f"f {a + 1} {b + 1} {c + 1}")
    payload = "\n".join(lines) + "\n"
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(out_path.parent),
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _write_png_simple(out_path: Path, rgb_u8: np.ndarray) -> None:
    """Write a pure-Python/zlib RGB PNG (no PIL required inside Blender's Python)."""
    import struct
    import zlib

    h, w, _ = rgb_u8.shape
    raw = b"".join(b"\x00" + rgb_u8[y].tobytes() for y in range(h))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(out_path.parent),
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(png_bytes)
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _generate_mujoco_fur_textures(out_dir: Path, size: int = 512) -> List[Path]:
    """Synthesize directional fine fur-stroke & countershading textures for MuJoCo skin."""
    rng = np.random.default_rng(1234)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xs / float(
        size - 1
    )  # 0..1 around body circumference (0.5 = dorsal, 0/1 = belly)
    v = ys / float(size - 1)  # 0..1 caudal (tail) -> rostral (nose)

    # Fine rostro-caudal hair-strand grain streaks (stretched along V axis!)
    noise_base = rng.normal(0.0, 1.0, size=(size // 4, size)).astype(np.float32)
    streaks = np.repeat(noise_base, 4, axis=0)
    for _ in range(3):
        streaks = (
            np.roll(streaks, 1, axis=0) + np.roll(streaks, -1, axis=0) + streaks * 2.0
        ) / 4.0
    fine = rng.normal(0.0, 0.35, size=(size, size)).astype(np.float32)
    grain = np.clip(0.5 + 0.24 * streaks + 0.08 * fine, 0.0, 1.0)
    # Dorsal midline (u=0.5) vs pale countershaded belly (u near 0 or 1)
    dorsal = np.clip(np.maximum(np.sin(u * math.pi), 0.0) ** 1.35, 0.0, 1.0)
    dorsal_saddle = np.exp(-(((u - 0.5) / 0.16) ** 2)) * (1.0 - 0.45 * v)

    strain_specs = {
        "agouti": {
            "dorsal": np.array([0.46, 0.34, 0.21], dtype=np.float32),
            "tick_dark": np.array([0.16, 0.11, 0.07], dtype=np.float32),
            "belly": np.array([0.74, 0.68, 0.59], dtype=np.float32),
        },
        "c57bl6": {
            "dorsal": np.array([0.14, 0.14, 0.16], dtype=np.float32),
            "tick_dark": np.array([0.05, 0.05, 0.06], dtype=np.float32),
            "belly": np.array([0.21, 0.21, 0.23], dtype=np.float32),
        },
        "balbc": {
            "dorsal": np.array([0.93, 0.91, 0.87], dtype=np.float32),
            "tick_dark": np.array([0.82, 0.79, 0.74], dtype=np.float32),
            "belly": np.array([0.96, 0.94, 0.91], dtype=np.float32),
        },
    }
    saved: List[Path] = []
    for skey, sp in strain_specs.items():
        base = (
            sp["belly"][None, None, :] * (1.0 - dorsal[:, :, None])
            + sp["dorsal"][None, None, :] * dorsal[:, :, None]
        )
        # Subtle agouti/coat ticking along directional hair strands + darker dorsal saddle
        tick_w = (1.0 - grain) * (0.45 if skey == "agouti" else 0.28)
        col = (
            base * (1.0 - tick_w[:, :, None])
            + sp["tick_dark"][None, None, :] * tick_w[:, :, None]
        )
        col *= 1.0 - (0.16 if skey == "agouti" else 0.06) * dorsal_saddle[:, :, None]
        rgb_u8 = np.clip(col * 255.0, 0.0, 255.0).astype(np.uint8)
        out_png = out_dir / f"mouse_fur_{skey}.png"
        _write_png_simple(out_png, rgb_u8)
        saved.append(out_png)
    return saved


def export_mujoco_visual_assets(
    out_dir: Path, arm_obj: bpy.types.Object, body_obj: bpy.types.Object
) -> List[Path]:
    """Export MuJoCo-aligned deformable Blender body skin (.npz), fur maps & organ .obj meshes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bones = arm_obj.data.bones

    def b2mj(v: Vector) -> Vector:
        # Pure +90 deg Z rotation: Blender (-Y fwd, +X left, +Z up) -> MuJoCo (+X fwd, +Y left, +Z up)
        return Vector((-float(v.y), float(v.x), float(v.z)))

    def bone_origin_mj(bname: str) -> Vector:
        return b2mj(bones[bname].head_local)

    # Align Blender body coordinate origin to MuJoCo pelvis rest frame (0, 0, 0)
    # MuJoCo rest frame: pelvis=(0,0,0), thorax=(+0.025,0,0.001), head=(+0.0495,0,0.0038),
    # nose=(+0.0745,0,0.0012), tail_base=(-0.0185,0,-0.0018), paw bottom z=-0.0235.
    bl_tail_mj = b2mj(bones["tail_01"].head_local)
    bl_nose_mj = b2mj(bones["head"].tail_local)
    bl_len_x = max(float(bl_nose_mj.x - bl_tail_mj.x), 1e-4)
    mj_len_x = 0.0745 - (-0.0185)  # 0.093 m nose-to-tail-base
    scale_x = mj_len_x / bl_len_x
    # Find lowest vertex Z in Blender body (wrist/ankle bottom) to align with MuJoCo Z=-0.0175
    min_bl_z = min(float(v.co.z) for v in body_obj.data.vertices)
    bl_pelvis_ref = Vector(
        (bl_tail_mj.x + 0.0185 / scale_x, 0.0, min_bl_z + 0.0178 / scale_x)
    )

    def to_mj_skin_space(v_bl: Vector) -> Vector:
        vm = b2mj(v_bl)
        return (vm - bl_pelvis_ref) * scale_x

    # 1. Export decimated smooth deformable body skin (.npz) for MuJoCo MjSpec.add_skin()
    tmp_mesh = body_obj.data.copy()
    tmp_obj = bpy.data.objects.new("Tmp_MuJoCo_SkinExport", tmp_mesh)
    bpy.context.scene.collection.objects.link(tmp_obj)
    try:
        dec = tmp_obj.modifiers.new("MuJoCoSkinDecimate", "DECIMATE")
        dec.ratio = min(1.0, 6200.0 / max(1.0, float(len(tmp_mesh.polygons))))
        bpy.context.view_layer.objects.active = tmp_obj
        bpy.ops.object.modifier_apply(modifier=dec.name)
        tmp_mesh = tmp_obj.data
        tmp_mesh.calc_loop_triangles()

        n_v = len(tmp_mesh.vertices)
        verts = np.empty((n_v, 3), dtype=np.float32)
        for i, v in enumerate(tmp_mesh.vertices):
            p = to_mj_skin_space(v.co)
            verts[i] = (p.x, p.y, p.z)

        tris = np.array(
            [
                (int(t.vertices[0]), int(t.vertices[1]), int(t.vertices[2]))
                for t in tmp_mesh.loop_triangles
            ],
            dtype=np.int32,
        )

        # Clean anatomical cylindrical UVs (u=0.5 dorsal midline, u=0/1 belly, v=0 tail -> 1 nose)
        vx, vy, vz = verts[:, 0], verts[:, 1], verts[:, 2]
        ang = np.arctan2(vy, vz - 0.001)  # 0 at dorsal top (+Z), +-pi at belly (-Z)
        u_uv = np.clip(0.5 + ang / (2.0 * math.pi), 0.001, 0.999)
        v_uv = np.clip(
            (vx - vx.min()) / max(float(vx.max() - vx.min()), 1e-4), 0.001, 0.999
        )
        texcoords = np.stack([u_uv, v_uv], axis=-1).astype(np.float32)

        # Exact MuJoCo body rest positions & bone segments for smooth LBS weights
        mj_bones: Tuple[
            Tuple[str, Tuple[float, float, float], Tuple[float, float, float], float],
            ...,
        ] = (
            ("pelvis", (0.0000, 0.0000, 0.0000), (-0.015, 0.0, 0.000), 0.015),
            ("lumbar", (0.0090, 0.0000, 0.0010), (0.019, 0.0, 0.001), 0.014),
            ("thorax", (0.0250, 0.0000, 0.0010), (0.038, 0.0, 0.001), 0.013),
            ("neck", (0.0420, 0.0000, 0.0028), (0.048, 0.0, 0.003), 0.011),
            ("head", (0.0495, 0.0000, 0.0038), (0.072, 0.0, 0.001), 0.013),
            (
                "upper_arm_L",
                (0.0355, 0.0095, -0.0015),
                (0.0335, 0.0095, -0.0105),
                0.0085,
            ),
            ("forearm_L", (0.0335, 0.0095, -0.0105), (0.0360, 0.0095, -0.0195), 0.0075),
            (
                "upper_arm_R",
                (0.0355, -0.0095, -0.0015),
                (0.0335, -0.0095, -0.0105),
                0.0085,
            ),
            (
                "forearm_R",
                (0.0335, -0.0095, -0.0105),
                (0.0360, -0.0095, -0.0195),
                0.0075,
            ),
            ("thigh_L", (-0.0025, 0.0115, -0.0018), (-0.0003, 0.0115, -0.0118), 0.0095),
            ("shank_L", (-0.0003, 0.0115, -0.0118), (0.0010, 0.0115, -0.0218), 0.0080),
            (
                "thigh_R",
                (-0.0025, -0.0115, -0.0018),
                (-0.0003, -0.0115, -0.0118),
                0.0095,
            ),
            (
                "shank_R",
                (-0.0003, -0.0115, -0.0118),
                (0.0010, -0.0115, -0.0218),
                0.0080,
            ),
        )
        n_b = len(mj_bones)
        w_mat = np.zeros((n_v, n_b), dtype=np.float64)
        for bi, (bname, h_pt, t_pt, sig) in enumerate(mj_bones):
            hp = np.array(h_pt, dtype=np.float64)
            tp = np.array(t_pt, dtype=np.float64)
            ab = tp - hp
            ab2 = max(float(np.dot(ab, ab)), 1e-10)
            t_proj = np.clip(np.sum((verts - hp) * ab, axis=1) / ab2, 0.0, 1.0)
            d2 = np.sum((verts - (hp + t_proj[:, None] * ab)) ** 2, axis=1)
            w_mat[:, bi] = np.exp(-d2 / (2.0 * sig * sig))
        # Keep top 4 influences per vertex and normalize
        top4 = np.argsort(-w_mat, axis=1)[:, :4]
        w_clean = np.zeros_like(w_mat)
        rows = np.arange(n_v)[:, None]
        w_clean[rows, top4] = w_mat[rows, top4]
        w_clean /= np.maximum(w_clean.sum(axis=1, keepdims=True), 1e-12)

        body_names = np.array([b[0] for b in mj_bones])
        bind_pos = np.array([b[1] for b in mj_bones], dtype=np.float32)
        skin_path = out_dir / "mouse_body_skin.npz"
        np.savez_compressed(
            str(skin_path),
            verts=verts,
            texcoords=texcoords,
            faces=tris,
            body_names=body_names,
            bind_pos=bind_pos,
            weights=w_clean.astype(np.float32),
        )
    finally:
        bpy.data.objects.remove(tmp_obj, do_unlink=True)
        bpy.data.meshes.remove(tmp_mesh, do_unlink=True)

    exported: List[Path] = [skin_path]
    exported.extend(_generate_mujoco_fur_textures(out_dir, size=512))

    # 2. Export rigid organ OBJ meshes anchored directly in their MuJoCo parent body frames
    mj_head_orig = Vector((0.0495, 0.0, 0.0038))
    mj_ear_L_orig = Vector((0.0510, 0.0066, 0.0090))
    mj_ear_R_orig = Vector((0.0510, -0.0066, 0.0090))
    specs: Tuple[Tuple[str, str, Vector], ...] = (
        ("ear_L", "Mouse_Ear_L", mj_ear_L_orig),
        ("ear_R", "Mouse_Ear_R", mj_ear_R_orig),
        ("eye_L", "Mouse_Eye_Cornea_L", mj_head_orig),
        ("eye_R", "Mouse_Eye_Cornea_R", mj_head_orig),
        ("rhinarium", "Mouse_Rhinarium", mj_head_orig),
        ("forepaw_L", "Mouse_Paw_Skin_Fore_L", Vector((0.0360, 0.0095, -0.0195))),
        ("forepaw_R", "Mouse_Paw_Skin_Fore_R", Vector((0.0360, -0.0095, -0.0195))),
        ("hindpaw_L", "Mouse_Paw_Skin_Hind_L", Vector((0.0010, 0.0115, -0.0218))),
        ("hindpaw_R", "Mouse_Paw_Skin_Hind_R", Vector((0.0010, -0.0115, -0.0218))),
    )

    for key, obj_name, target_body_orig in specs:
        obj = bpy.data.objects.get(obj_name)
        if obj is None or obj.type != "MESH":
            continue
        mesh = obj.data
        mesh.calc_loop_triangles()
        verts_mj: List[Tuple[float, float, float]] = []
        for v in mesh.vertices:
            vm = to_mj_skin_space(v.co) - target_body_orig
            verts_mj.append((float(vm.x), float(vm.y), float(vm.z)))
        tris_list = [
            (int(t.vertices[0]), int(t.vertices[1]), int(t.vertices[2]))
            for t in mesh.loop_triangles
        ]
        target = out_dir / f"mouse_{key}.obj"
        _write_obj_atomic(target, verts_mj, tris_list)
        exported.append(target)
    return exported


def main() -> None:
    args = parse_args()
    res_parts = args.res.lower().split("x")
    if len(res_parts) != 2:
        raise ValueError(f"Expected --res in WxH format, got {args.res!r}")
    res_x, res_y = int(res_parts[0]), int(res_parts[1])
    if res_x <= 0 or res_y <= 0:
        raise ValueError(f"Render resolution must be positive, got {res_x}x{res_y}")

    built = build_mouse_digital_twin(
        strain_key=args.strain,
        pose=args.pose,
        scene_mode=args.scene,
        fur_density=args.fur_density,
        samples=args.samples,
        res_x=res_x,
        res_y=res_y,
        sex=args.sex,
    )

    if args.output_blend:
        blend_path = Path(args.output_blend).resolve()
        blend_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), compress=True)
        print(f"[MouseTwin] Saved Blender file: {blend_path}")

    if args.export_keypoints:
        kp_path = Path(args.export_keypoints).resolve()
        export_keypoints_json(
            kp_path,
            built["keypoints"],
            built["cameras"],
            args.strain,
            args.pose,
            anatomy_landmarks=built.get("anatomy_landmarks"),
        )
        print(
            f"[MouseTwin] Exported 14 Annolid keypoints & external anatomy: {kp_path}"
        )

    if args.export_glb:
        glb_path = Path(args.export_glb).resolve()
        glb_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        col_mouse = bpy.data.collections.get("Mouse_Digital_Twin")
        if col_mouse:
            for obj in col_mouse.objects:
                obj.select_set(True)
        bpy.ops.export_scene.gltf(
            filepath=str(glb_path),
            export_format="GLB",
            use_selection=True,
            export_apply=False,
        )
        print(f"[MouseTwin] Exported lightweight rigged GLB: {glb_path}")

    if args.export_mujoco_assets:
        mj_dir = Path(args.export_mujoco_assets).resolve()
        exported_objs = export_mujoco_visual_assets(
            mj_dir, built["armature"], built["body"]
        )
        print(
            f"[MouseTwin] Exported {len(exported_objs)} MuJoCo visual assets -> {mj_dir}"
        )

    if args.render_dir:
        rdir = Path(args.render_dir).resolve()
        rdir.mkdir(parents=True, exist_ok=True)
        cam_keys = [c.strip() for c in args.cameras.split(",") if c.strip()]
        scene = bpy.context.scene
        for ckey in cam_keys:
            if ckey not in built["cameras"]:
                print(f"[MouseTwin] Skipping unknown camera '{ckey}'")
                continue
            is_ventral_cam = ckey in {"ventral", "paw_ventral"}
            _set_ventral_rig_mode(is_ventral_cam)
            scene.camera = built["cameras"][ckey]
            sex_suffix = f"_{args.sex}" if is_ventral_cam else ""
            out_img = rdir / f"{args.strain}{sex_suffix}_{ckey}.png"
            scene.render.filepath = str(out_img)
            print(
                f"[MouseTwin] Rendering {ckey} -> {out_img} ({res_x}x{res_y} @ {args.samples} spp)..."
            )
            try:
                bpy.ops.render.render(write_still=True)
            finally:
                if is_ventral_cam:
                    _set_ventral_rig_mode(False)
            print(f"[MouseTwin] Finished {out_img}")


if __name__ == "__main__":
    main()
