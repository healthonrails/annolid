"""Optional Tier-2 GPU/WebGL PBR 3D renderer backed by Annolid's bundled Three.js.

Complements the zero-dependency native NumPy + ``QPainter`` engine in
:mod:`annolid.services.explainer_motion_3d` when a scene benefits from:
  - Hardware/ANGLE GPU PBR materials (metalness, roughness, clearcoat, studio
    IBL via ``RoomEnvironment``, soft shadows, ACES Filmic tone mapping)
  - True per-pixel hardware Z-buffer for intersecting 3D surfaces and meshes
  - Smooth 3D tubes, torus knots, or external ``.glb``/``.stl``/``.obj``/``.ply``
    models loaded offline via Annolid's bundled ``annolid_3d_loaders.js``

Architecture & Security Guarantees:
  - **100% offline, zero CDN, zero TCP sockets**: serves only Annolid's bundled
    Three.js ES modules in-memory via Playwright ``page.route`` over a virtual
    local origin (no port binding, no background HTTP server threads).
  - **Zero ``annolid.gui`` imports & zero eager heavy dependencies**: ``numpy``
    and ``playwright`` are imported lazily inside functions, keeping lean
    ``annolid[gui]`` and CLI/agent imports fast and isolated.
  - **Zero browser ``eval`` / ``new Function``**: parametric surfaces and space
    curves are tessellated safely in Python/NumPy and uploaded as pure numeric
    JSON buffers (supporting optional per-frame vertex deformation).
  - **Deterministic content-hash caching**: repeated explainer renders reuse
    cached Three.js MP4 clips automatically whenever scene specs match.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import hashlib
import json
import logging
import math
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from typing import Any, Callable, Mapping, Sequence
import uuid

from annolid.services.explainer_motion_3d import _sample_colormap_rgb
from annolid.utils.atomic_io import atomic_write_json

logger = logging.getLogger(__name__)

_VIRTUAL_ORIGIN = "http://annolid.local"

_BUNDLED_THREEJS_ASSETS: frozenset[str] = frozenset(
    {
        "three.module.min.js",
        "three.core.min.js",
        "three_room_environment.min.js",
        "annolid_3d_loaders.js",
    }
)

_ALLOWED_MODEL_SUFFIXES: frozenset[str] = frozenset({".glb", ".stl", ".obj", ".ply"})


def srgb_to_linear_rgb(srgb_01: Any) -> Any:
    """Convert sRGB ``[0, 1]`` floats to Linear-sRGB for Three.js r152+ vertex colors."""
    import numpy as np

    c = np.clip(np.asarray(srgb_01, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def get_bundled_threejs_assets_dir() -> Path:
    """Return the path to Annolid's bundled offline Three.js static assets."""
    return (
        Path(__file__).resolve().parents[1] / "gui" / "assets" / "threejs"
    ).resolve()


def check_threejs_capture_available() -> dict[str, Any]:
    """Probe offline Three.js assets, Playwright, and FFmpeg without launching a browser."""
    assets_dir = get_bundled_threejs_assets_dir()
    missing_assets = [
        name
        for name in sorted(_BUNDLED_THREEJS_ASSETS)
        if not (assets_dir / name).is_file()
    ]
    playwright_ok = False
    try:
        import importlib.util

        playwright_ok = importlib.util.find_spec("playwright") is not None
    except Exception:
        playwright_ok = False
    ffmpeg_path = shutil.which("ffmpeg")
    ready = (not missing_assets) and playwright_ok and (ffmpeg_path is not None)
    return {
        "ready": ready,
        "assets_dir": str(assets_dir),
        "missing_assets": missing_assets,
        "playwright_installed": playwright_ok,
        "ffmpeg_path": ffmpeg_path,
    }


# ---------------------------------------------------------------------------
# 1. Pure-Data Three.js Scene & Object Builders (Python/NumPy -> JSON)
# ---------------------------------------------------------------------------


@dataclass
class ThreeJSSceneConfig:
    """Declarative Three.js PBR studio scene specification."""

    objects: list[dict[str, Any]] = field(default_factory=list)
    background: str = "#070B12"
    transparent: bool = False
    exposure: float = 1.08
    environment_intensity: float = 0.85
    show_grid: bool = True
    grid_size: float = 6.0
    grid_divisions: int = 12
    show_axes: bool = True
    axes_length: float = 2.6
    fov_deg: float = 38.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "objects": list(self.objects),
            "background": str(self.background),
            "transparent": bool(self.transparent),
            "exposure": float(self.exposure),
            "environment_intensity": float(self.environment_intensity),
            "show_grid": bool(self.show_grid),
            "grid_size": float(self.grid_size),
            "grid_divisions": int(self.grid_divisions),
            "show_axes": bool(self.show_axes),
            "axes_length": float(self.axes_length),
            "fov_deg": float(self.fov_deg),
        }


def build_threejs_surface_object(
    object_id: str,
    *,
    height_fn: Callable[[Any, Any], Any] | None = None,
    parametric_fn: Callable[[Any, Any], tuple[Any, Any, Any]] | None = None,
    u_range: tuple[float, float] = (-2.5, 2.5),
    v_range: tuple[float, float] = (-2.5, 2.5),
    u_steps: int = 44,
    v_steps: int = 44,
    colormap: str = "3b1b_cyan_gold",
    opacity: float = 0.95,
    roughness: float = 0.32,
    metalness: float = 0.14,
    wireframe_overlay: bool = True,
    wireframe_opacity: float = 0.22,
) -> dict[str, Any]:
    """Pre-tessellate a 3D math surface into a Three.js BufferGeometry spec."""
    import numpy as np

    if height_fn is None and parametric_fn is None:
        raise ValueError("Provide either height_fn or parametric_fn.")

    nu = max(4, int(u_steps))
    nv = max(4, int(v_steps))
    us = np.linspace(float(u_range[0]), float(u_range[1]), nu + 1)
    vs = np.linspace(float(v_range[0]), float(v_range[1]), nv + 1)
    uu, vv = np.meshgrid(us, vs)

    if height_fn is not None:
        try:
            zz = np.asarray(height_fn(uu, vv), dtype=np.float64)
            if zz.shape != uu.shape:
                raise ValueError("scalar fallback")
        except Exception:
            zz = np.empty_like(uu, dtype=np.float64)
            for r in range(uu.shape[0]):
                for c in range(uu.shape[1]):
                    zz[r, c] = float(height_fn(float(uu[r, c]), float(vv[r, c])))
        xx, yy = uu, vv
    else:
        assert parametric_fn is not None
        try:
            rx, ry, rz = parametric_fn(uu, vv)
            xx = np.asarray(rx, dtype=np.float64)
            yy = np.asarray(ry, dtype=np.float64)
            zz = np.asarray(rz, dtype=np.float64)
            if xx.shape != uu.shape or yy.shape != uu.shape or zz.shape != uu.shape:
                raise ValueError("scalar fallback")
        except Exception:
            xx = np.empty_like(uu, dtype=np.float64)
            yy = np.empty_like(uu, dtype=np.float64)
            zz = np.empty_like(uu, dtype=np.float64)
            for r in range(uu.shape[0]):
                for c in range(uu.shape[1]):
                    vx, vy, vz = parametric_fn(float(uu[r, c]), float(vv[r, c]))
                    xx[r, c], yy[r, c], zz[r, c] = float(vx), float(vy), float(vz)

    # Note: convert Z-up math (x, y, z) -> Three.js Y-up (x, z, -y) cleanly
    finite = np.isfinite(xx) & np.isfinite(yy) & np.isfinite(zz)
    z_fill = float(np.nanmedian(zz[finite])) if np.any(finite) else 0.0
    xc = np.where(finite, xx, 0.0)
    yc = np.where(finite, yy, 0.0)
    zc = np.where(finite, zz, z_fill)

    positions = np.stack([xc, zc, -yc], axis=-1).reshape(-1, 3)
    z_flat = zc.ravel()
    zlo, zhi = float(np.min(z_flat)), float(np.max(z_flat))
    znorm = (
        (z_flat - zlo) / max(zhi - zlo, 1e-6)
        if zhi - zlo > 1e-6
        else np.full_like(z_flat, 0.5)
    )
    colors = srgb_to_linear_rgb(
        (_sample_colormap_rgb(znorm, colormap) / 255.0).reshape(-1, 3)
    )

    rows, cols = xx.shape
    rr, cc = np.meshgrid(
        np.arange(rows - 1, dtype=np.int64),
        np.arange(cols - 1, dtype=np.int64),
        indexing="ij",
    )
    i00 = (rr * cols + cc).ravel()
    i01 = i00 + 1
    i11 = i00 + cols + 1
    i10 = i00 + cols
    flat_fin = finite.ravel()
    good = flat_fin[i00] & flat_fin[i01] & flat_fin[i11] & flat_fin[i10]
    i00, i01, i11, i10 = i00[good], i01[good], i11[good], i10[good]
    tri1 = np.stack([i00, i01, i11], axis=-1)
    tri2 = np.stack([i00, i11, i10], axis=-1)
    indices = np.vstack([tri1, tri2]).ravel()

    return {
        "id": str(object_id),
        "kind": "mesh_buffer",
        "positions": [round(float(v), 5) for v in positions.ravel()],
        "colors": [round(float(v), 4) for v in colors.ravel()],
        "indices": [int(i) for i in indices],
        "opacity": float(opacity),
        "roughness": float(roughness),
        "metalness": float(metalness),
        "wireframe_overlay": bool(wireframe_overlay),
        "wireframe_opacity": float(wireframe_opacity),
    }


def build_threejs_tube_object(
    object_id: str,
    curve_fn: Callable[[float], tuple[float, float, float]],
    *,
    t_range: tuple[float, float] = (0.0, 4.0 * math.pi),
    steps: int = 160,
    radius: float = 0.055,
    color: str = "#58C4DD",
    emissive: str = "#164E63",
    emissive_intensity: float = 0.35,
    roughness: float = 0.25,
    metalness: float = 0.35,
) -> dict[str, Any]:
    """Sample a 3D space curve into a smooth PBR ``TubeGeometry`` spec."""
    t0, t1 = float(t_range[0]), float(t_range[1])
    n = max(8, int(steps))
    pts: list[list[float]] = []
    for i in range(n + 1):
        tv = t0 + (t1 - t0) * (float(i) / float(n))
        vx, vy, vz = curve_fn(tv)
        if math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz):
            # Convert Z-up math -> Three.js Y-up (x, z, -y)
            pts.append([round(float(vx), 5), round(float(vz), 5), round(-float(vy), 5)])
    return {
        "id": str(object_id),
        "kind": "tube",
        "points": pts,
        "radius": float(radius),
        "tubular_segments": min(320, max(32, len(pts) * 2)),
        "radial_segments": 14,
        "color": str(color),
        "emissive": str(emissive),
        "emissive_intensity": float(emissive_intensity),
        "roughness": float(roughness),
        "metalness": float(metalness),
    }


def build_threejs_solid_object(
    object_id: str,
    primitive: str = "torus_knot",
    *,
    color: str = "#58C4DD",
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
    roughness: float = 0.28,
    metalness: float = 0.35,
    opacity: float = 1.0,
    wireframe: bool = False,
) -> dict[str, Any]:
    """Create a PBR Three.js solid primitive spec (Z-up math position converted to Y-up)."""
    px, py, pz = (float(position[0]), float(position[1]), float(position[2]))
    return {
        "id": str(object_id),
        "kind": "primitive",
        "primitive": str(primitive).strip().lower(),
        "color": str(color),
        "position": [px, pz, -py],
        "scale": float(scale),
        "roughness": float(roughness),
        "metalness": float(metalness),
        "opacity": float(opacity),
        "wireframe": bool(wireframe),
    }


def build_threejs_lattice_object(
    object_id: str,
    centers: Sequence[Sequence[float]],
    *,
    bonds: Sequence[tuple[int, int]] = (),
    atom_radius: float = 0.14,
    bond_radius: float = 0.032,
    atom_color: str = "#F7D060",
    bond_color: str = "#58C4DD",
    roughness: float = 0.24,
    metalness: float = 0.65,
) -> dict[str, Any]:
    """Create a PBR 3D sphere-and-bond lattice spec (Z-up math coords -> Three.js Y-up)."""
    pts_y_up = [
        [round(float(c[0]), 5), round(float(c[2]), 5), round(-float(c[1]), 5)]
        for c in centers
    ]
    return {
        "id": str(object_id),
        "kind": "lattice",
        "centers": pts_y_up,
        "bonds": [[int(a), int(b)] for a, b in bonds],
        "atom_radius": float(atom_radius),
        "bond_radius": float(bond_radius),
        "atom_color": str(atom_color),
        "bond_color": str(bond_color),
        "roughness": float(roughness),
        "metalness": float(metalness),
    }


def build_threejs_model_object(
    object_id: str,
    model_path: str | Path,
    *,
    scale: float = 1.0,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    color: str = "#CBD5E1",
) -> dict[str, Any]:
    """Reference an external local ``.glb``/``.stl``/``.obj``/``.ply`` file for offline loading."""
    p = Path(model_path).expanduser().resolve()
    if p.suffix.lower() not in _ALLOWED_MODEL_SUFFIXES:
        raise ValueError(
            f"Unsupported 3D model suffix {p.suffix!r}; allowed: {sorted(_ALLOWED_MODEL_SUFFIXES)}"
        )
    px, py, pz = (float(position[0]), float(position[1]), float(position[2]))
    return {
        "id": str(object_id),
        "kind": "external_model",
        "model_path": str(p),
        "suffix": p.suffix.lower(),
        "scale": float(scale),
        "position": [px, pz, -py],
        "color": str(color),
    }


def build_threejs_orbit_frames(
    num_frames: int,
    *,
    radius: float = 6.2,
    phi_start_deg: float = 62.0,
    phi_end_deg: float = 56.0,
    theta_start_deg: float = -45.0,
    theta_end_deg: float = 135.0,
    target: tuple[float, float, float] = (0.0, 0.0, 0.0),
    fov_deg: float = 38.0,
    object_transforms_fn: Callable[[float], Mapping[str, Mapping[str, Any]]]
    | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic per-frame camera + optional object transform specs."""
    n = max(1, int(num_frames))
    tx, ty, tz = (float(target[0]), float(target[1]), float(target[2]))
    # Convert Z-up target -> Three.js Y-up (x, z, -y)
    t_three = [tx, tz, -ty]
    frames: list[dict[str, Any]] = []
    for i in range(n):
        u = float(i) / float(max(1, n - 1))
        phi = math.radians(phi_start_deg + (phi_end_deg - phi_start_deg) * u)
        theta = math.radians(theta_start_deg + (theta_end_deg - theta_start_deg) * u)
        # Math Z-up spherical -> Three.js Y-up
        mx = tx + radius * math.sin(phi) * math.cos(theta)
        my = ty + radius * math.sin(phi) * math.sin(theta)
        mz = tz + radius * math.cos(phi)
        rec: dict[str, Any] = {
            "camera_pos": [round(mx, 5), round(mz, 5), round(-my, 5)],
            "camera_target": t_three,
            "fov_deg": float(fov_deg),
        }
        if object_transforms_fn is not None:
            rec["transforms"] = dict(object_transforms_fn(u))
        frames.append(rec)
    return frames


# ---------------------------------------------------------------------------
# 2. Offline Three.js ES-Module Capture Harness HTML (Zero CDN, Zero eval)
# ---------------------------------------------------------------------------


def build_explainer_threejs_harness_html() -> str:
    """Return a self-contained offline HTML harness mounting Annolid's bundled Three.js."""
    return r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Annolid Explainer 3D Studio (Three.js PBR)</title>
<style>
  html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: transparent; }
  canvas { display: block; width: 100%; height: 100%; }
</style>
</head>
<body>
<canvas id="explainer3dCanvas"></canvas>
<script type="module">
import * as THREE from "/threejs/three.module.min.js";
import { RoomEnvironment } from "/threejs/three_room_environment.min.js";
import * as AnnolidLoaders from "/threejs/annolid_3d_loaders.js";

const canvas = document.getElementById("explainer3dCanvas");
let renderer = null;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(38, 16 / 9, 0.02, 200);
const objectMap = new Map();
const rootGroup = new THREE.Group();
scene.add(rootGroup);

function initRenderer(transparent) {
  if (renderer) renderer.dispose();
  renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: Boolean(transparent),
    preserveDrawingBuffer: true,
    powerPreference: "high-performance",
  });
  renderer.setPixelRatio(1);
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const pmrem = new THREE.PMREMGenerator(renderer);
  const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environment = envTex;
  pmrem.dispose();
}

initRenderer(false);

const hemi = new THREE.HemisphereLight(0xdbeafe, 0x0f172a, 0.55);
scene.add(hemi);
const keyLight = new THREE.DirectionalLight(0xffffff, 1.55);
keyLight.position.set(5.5, 7.5, 5.0);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(1024, 1024);
scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0x58c4dd, 0.65);
rimLight.position.set(-6.0, 3.5, -5.0);
scene.add(rimLight);

function disposeGroup(grp) {
  grp.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) {
      if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
      else obj.material.dispose();
    }
  });
  while (grp.children.length > 0) grp.remove(grp.children[0]);
}

function buildPrimitiveGeometry(kind) {
  switch (kind) {
    case "sphere": return new THREE.SphereGeometry(1.0, 48, 32);
    case "torus": return new THREE.TorusGeometry(1.05, 0.36, 32, 64);
    case "torus_knot": return new THREE.TorusKnotGeometry(0.85, 0.25, 160, 28);
    case "box":
    case "cube": return new THREE.BoxGeometry(1.4, 1.4, 1.4, 4, 4, 4);
    case "cylinder": return new THREE.CylinderGeometry(0.7, 0.7, 1.8, 40);
    case "cone": return new THREE.ConeGeometry(0.85, 1.8, 40);
    case "icosahedron": return new THREE.IcosahedronGeometry(1.05, 1);
    default: return new THREE.SphereGeometry(1.0, 36, 24);
  }
}

window.__explainer3dResize = (w, h) => {
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(1, h);
  camera.updateProjectionMatrix();
};

window.__explainer3dLoad = async (spec) => {
  initRenderer(Boolean(spec.transparent));
  renderer.toneMappingExposure = Number(spec.exposure ?? 1.08);
  if ("environmentIntensity" in scene) {
    scene.environmentIntensity = Number(spec.environment_intensity ?? 0.85);
  }
  scene.background = spec.transparent ? null : new THREE.Color(spec.background || "#070B12");
  camera.fov = Number(spec.fov_deg ?? 38);
  camera.updateProjectionMatrix();

  disposeGroup(rootGroup);
  objectMap.clear();

  if (spec.show_grid !== false) {
    const grid = new THREE.GridHelper(
      Number(spec.grid_size ?? 6.0),
      Number(spec.grid_divisions ?? 12),
      0x293a57,
      0x18233a
    );
    grid.position.y = -1.2;
    rootGroup.add(grid);
  }
  if (spec.show_axes !== false) {
    const axes = new THREE.AxesHelper(Number(spec.axes_length ?? 2.6));
    rootGroup.add(axes);
  }

  for (const objSpec of (spec.objects || [])) {
    const holder = new THREE.Group();
    if (objSpec.kind === "mesh_buffer") {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.Float32BufferAttribute(objSpec.positions || [], 3));
      if (objSpec.colors && objSpec.colors.length) {
        geo.setAttribute("color", new THREE.Float32BufferAttribute(objSpec.colors, 3));
      }
      if (objSpec.indices && objSpec.indices.length) {
        geo.setIndex(objSpec.indices);
      }
      geo.computeVertexNormals();
      const mat = new THREE.MeshStandardMaterial({
        vertexColors: Boolean(objSpec.colors && objSpec.colors.length),
        color: objSpec.colors && objSpec.colors.length ? 0xffffff : new THREE.Color(objSpec.color || "#58C4DD"),
        roughness: Number(objSpec.roughness ?? 0.32),
        metalness: Number(objSpec.metalness ?? 0.14),
        side: THREE.DoubleSide,
        transparent: Number(objSpec.opacity ?? 1.0) < 0.999,
        opacity: Number(objSpec.opacity ?? 1.0),
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      holder.add(mesh);
      if (objSpec.wireframe_overlay) {
        const wMat = new THREE.MeshBasicMaterial({
          color: 0x070b12,
          wireframe: true,
          transparent: true,
          opacity: Number(objSpec.wireframe_opacity ?? 0.22),
        });
        holder.add(new THREE.Mesh(geo, wMat));
      }
    } else if (objSpec.kind === "tube") {
      const pts = (objSpec.points || []).map((p) => new THREE.Vector3(p[0], p[1], p[2]));
      if (pts.length >= 2) {
        const curve = new THREE.CatmullRomCurve3(pts);
        const geo = new THREE.TubeGeometry(
          curve,
          Number(objSpec.tubular_segments ?? 160),
          Number(objSpec.radius ?? 0.055),
          Number(objSpec.radial_segments ?? 14),
          false
        );
        const mat = new THREE.MeshStandardMaterial({
          color: new THREE.Color(objSpec.color || "#58C4DD"),
          emissive: new THREE.Color(objSpec.emissive || "#164E63"),
          emissiveIntensity: Number(objSpec.emissive_intensity ?? 0.35),
          roughness: Number(objSpec.roughness ?? 0.25),
          metalness: Number(objSpec.metalness ?? 0.35),
        });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.castShadow = true;
        holder.add(mesh);
      }
    } else if (objSpec.kind === "primitive") {
      const geo = buildPrimitiveGeometry(objSpec.primitive);
      const mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(objSpec.color || "#58C4DD"),
        roughness: Number(objSpec.roughness ?? 0.28),
        metalness: Number(objSpec.metalness ?? 0.35),
        transparent: Number(objSpec.opacity ?? 1.0) < 0.999,
        opacity: Number(objSpec.opacity ?? 1.0),
        wireframe: Boolean(objSpec.wireframe),
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      holder.add(mesh);
      if (objSpec.position) holder.position.set(...objSpec.position);
      if (objSpec.scale) holder.scale.setScalar(Number(objSpec.scale));
    } else if (objSpec.kind === "lattice") {
      const sGeo = new THREE.SphereGeometry(Number(objSpec.atom_radius ?? 0.14), 28, 20);
      const sMat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(objSpec.atom_color || "#F7D060"),
        roughness: Number(objSpec.roughness ?? 0.24),
        metalness: Number(objSpec.metalness ?? 0.65),
      });
      const pts = (objSpec.centers || []).map((c) => new THREE.Vector3(c[0], c[1], c[2]));
      for (const pt of pts) {
        const sp = new THREE.Mesh(sGeo, sMat);
        sp.position.copy(pt);
        sp.castShadow = true;
        sp.receiveShadow = true;
        holder.add(sp);
      }
      const bRad = Number(objSpec.bond_radius ?? 0.032);
      const bMat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(objSpec.bond_color || "#58C4DD"),
        roughness: 0.35,
        metalness: 0.45,
        transparent: true,
        opacity: 0.72,
      });
      const yAxis = new THREE.Vector3(0, 1, 0);
      for (const pair of (objSpec.bonds || [])) {
        const a = pts[pair[0]];
        const b = pts[pair[1]];
        if (!a || !b) continue;
        const delta = new THREE.Vector3().subVectors(b, a);
        const len = delta.length();
        if (len < 1e-5) continue;
        const cyl = new THREE.Mesh(new THREE.CylinderGeometry(bRad, bRad, len, 10), bMat);
        cyl.position.copy(a).addScaledVector(delta, 0.5);
        cyl.quaternion.setFromUnitVectors(yAxis, delta.normalize());
        holder.add(cyl);
      }
    } else if (objSpec.kind === "external_model" && objSpec.model_url) {
      const resp = await fetch(objSpec.model_url);
      if (!resp.ok) throw new Error(`Failed loading model ${objSpec.model_url}: ${resp.status}`);
      const buf = await resp.arrayBuffer();
      const sfx = String(objSpec.suffix || "").toLowerCase();
      let loaded = null;
      if (sfx === ".stl" && AnnolidLoaders.createSTLLoaderClass) {
        const STLLoader = AnnolidLoaders.createSTLLoaderClass(THREE);
        const g = new STLLoader().parse(buf);
        loaded = new THREE.Mesh(
          g,
          new THREE.MeshStandardMaterial({
            color: objSpec.color || "#CBD5E1",
            vertexColors: Boolean(g.getAttribute("color")),
            roughness: 0.4,
            metalness: 0.2,
          })
        );
      } else if (sfx === ".glb" && AnnolidLoaders.parseGLBBuffer) {
        loaded = AnnolidLoaders.parseGLBBuffer(buf, THREE);
      } else if (sfx === ".obj" && AnnolidLoaders.createOBJLoaderClass) {
        const OBJLoader = AnnolidLoaders.createOBJLoaderClass(THREE);
        const text = new TextDecoder().decode(buf);
        loaded = new OBJLoader().parse(text);
      } else if (sfx === ".ply" && AnnolidLoaders.createPLYLoaderClass) {
        const PLYLoader = AnnolidLoaders.createPLYLoaderClass(THREE);
        const g = new PLYLoader().parse(buf);
        loaded = new THREE.Mesh(
          g,
          new THREE.MeshStandardMaterial({
            color: objSpec.color || "#CBD5E1",
            vertexColors: Boolean(g.getAttribute("color")),
            roughness: 0.4,
            metalness: 0.15,
          })
        );
      }
      if (loaded) holder.add(loaded);
      if (objSpec.position) holder.position.set(...objSpec.position);
      if (objSpec.scale) holder.scale.setScalar(Number(objSpec.scale));
    }
    rootGroup.add(holder);
    if (objSpec.id) objectMap.set(String(objSpec.id), holder);
  }
  return { objectCount: objectMap.size };
};

window.__explainer3dRenderFrame = (frameSpec) => {
  const pos = frameSpec.camera_pos || [4.0, 3.0, 4.0];
  const tgt = frameSpec.camera_target || [0.0, 0.0, 0.0];
  if (frameSpec.fov_deg !== undefined) {
    camera.fov = Number(frameSpec.fov_deg);
    camera.updateProjectionMatrix();
  }
  camera.position.set(pos[0], pos[1], pos[2]);
  camera.lookAt(tgt[0], tgt[1], tgt[2]);

  const xforms = frameSpec.transforms || {};
  for (const [oid, tr] of Object.entries(xforms)) {
    const obj = objectMap.get(oid);
    if (!obj || !tr) continue;
    if (tr.rotation) obj.rotation.set(tr.rotation[0], tr.rotation[1], tr.rotation[2]);
    if (tr.position) obj.position.set(tr.position[0], tr.position[1], tr.position[2]);
    if (tr.scale !== undefined) {
      if (Array.isArray(tr.scale)) obj.scale.set(tr.scale[0], tr.scale[1], tr.scale[2]);
      else obj.scale.setScalar(Number(tr.scale));
    }
    if (tr.visible !== undefined) obj.visible = Boolean(tr.visible);
  }
  const meshUpdates = frameSpec.mesh_updates || {};
  for (const [oid, upd] of Object.entries(meshUpdates)) {
    const grp = objectMap.get(oid);
    if (!grp || !upd) continue;
    const primary = grp.children.find((ch) => ch.isMesh && ch.geometry);
    if (!primary) continue;
    const geo = primary.geometry;
    if (upd.positions && geo.getAttribute("position")) {
      geo.setAttribute("position", new THREE.Float32BufferAttribute(upd.positions, 3));
      geo.computeVertexNormals();
    }
    if (upd.colors && geo.getAttribute("color")) {
      geo.setAttribute("color", new THREE.Float32BufferAttribute(upd.colors, 3));
    }
  }
  renderer.render(scene, camera);
  return canvas.toDataURL(frameSpec.image_mime || "image/png");
};

document.body.setAttribute("data-explainer3d-ready", "1");
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# 3. Deterministic Playwright WebGL -> FFmpeg Clip Renderer (Zero-Socket, Cached)
# ---------------------------------------------------------------------------


def _gl_backend_arg_sets(gl_backend: str) -> list[list[str]]:
    backend = str(gl_backend or "auto").strip().lower()
    swift = [
        "--ignore-gpu-blocklist",
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--enable-unsafe-swiftshader",
    ]
    metal = ["--ignore-gpu-blocklist", "--use-gl=angle", "--use-angle=metal"]
    if backend == "swiftshader":
        return [swift]
    if backend == "metal":
        return [metal]
    if sys.platform == "darwin":
        return [metal, swift]
    return [swift]


def compute_threejs_clip_hash(
    scene_config: ThreeJSSceneConfig | Mapping[str, Any],
    frame_specs: Sequence[Mapping[str, Any]],
    *,
    width: int,
    height: int,
    fps: int,
) -> str:
    """Deterministic SHA-256 hash of a Three.js clip spec for incremental cache reuse."""
    cfg_dict = (
        scene_config.to_dict()
        if isinstance(scene_config, ThreeJSSceneConfig)
        else dict(scene_config)
    )
    payload = {
        "scene": cfg_dict,
        "frames": list(frame_specs),
        "width": int(width),
        "height": int(height),
        "fps": int(fps),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def render_threejs_explainer_clip(
    scene_config: ThreeJSSceneConfig | Mapping[str, Any],
    frame_specs: Sequence[Mapping[str, Any]],
    out_mp4: str | Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    reuse_cache: bool = True,
    headless: bool = True,
    gl_backend: str = "auto",
    allowed_model_roots: Sequence[str | Path] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> Path:
    """Render a deterministic offline Three.js PBR WebGL clip to H.264 MP4.

    Serves Annolid's bundled ``three.module.min.js`` + ``RoomEnvironment`` +
    ``annolid_3d_loaders.js`` purely in-memory via Playwright ``page.route``
    (zero TCP ports, zero CDN) and caches outputs by SHA-256 spec hash.
    """
    status = check_threejs_capture_available()
    if status["missing_assets"]:
        raise FileNotFoundError(
            f"Missing bundled Three.js assets in {status['assets_dir']}: {status['missing_assets']}"
        )
    if not status["playwright_installed"]:
        raise RuntimeError(
            "Playwright is required for Tier-2 Three.js headless WebGL rendering. "
            "Install Playwright or use the zero-dependency Tier-1 native 3D engine in "
            "annolid.services.explainer_motion_3d."
        )
    ffmpeg_bin = status["ffmpeg_path"]
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary was not found on PATH.")
    if not frame_specs:
        raise ValueError("frame_specs must contain at least one frame.")

    out_path = Path(out_mp4).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_path.with_suffix(".threejs_meta.json")
    spec_hash = compute_threejs_clip_hash(
        scene_config, frame_specs, width=width, height=height, fps=fps
    )
    if reuse_cache and out_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict) and meta.get("spec_hash") == spec_hash:
                return out_path
        except (OSError, ValueError, TypeError) as exc:
            logger.debug(
                "Ignoring unreadable Three.js clip cache metadata %s: %s",
                meta_path,
                exc,
            )

    cfg = (
        scene_config.to_dict()
        if isinstance(scene_config, ThreeJSSceneConfig)
        else json.loads(json.dumps(scene_config))
    )

    # Register external models safely (enforcing allowed_model_roots when provided)
    roots = (
        [Path(r).expanduser().resolve() for r in allowed_model_roots]
        if allowed_model_roots
        else None
    )
    registered_models: dict[str, Path] = {}
    for obj in cfg.get("objects") or ():
        if isinstance(obj, dict) and obj.get("kind") == "external_model":
            mp = Path(str(obj.get("model_path") or "")).expanduser().resolve()
            if mp.suffix.lower() not in _ALLOWED_MODEL_SUFFIXES or not mp.is_file():
                raise FileNotFoundError(f"Invalid or missing 3D model file: {mp}")
            if roots is not None and not any(mp == r or r in mp.parents for r in roots):
                raise PermissionError(
                    f"External 3D model path outside allowed roots: {mp}"
                )
            token = f"{uuid.uuid4().hex}{mp.suffix.lower()}"
            registered_models[token] = mp
            obj["model_url"] = f"/models/{token}"

    from playwright.sync_api import sync_playwright

    assets_dir = get_bundled_threejs_assets_dir()
    asset_bytes = {
        name: (assets_dir / name).read_bytes() for name in _BUNDLED_THREEJS_ASSETS
    }
    html_body = build_explainer_threejs_harness_html()
    harness_url = f"{_VIRTUAL_ORIGIN}/explainer_3d_harness.html"
    tmp_mp4 = out_path.with_name(f".{out_path.stem}.{uuid.uuid4().hex[:8]}.tmp.mp4")

    def _route_handler(route: Any) -> None:
        url = str(route.request.url)
        if url == harness_url:
            route.fulfill(
                status=200, content_type="text/html; charset=utf-8", body=html_body
            )
            return
        prefix_js = f"{_VIRTUAL_ORIGIN}/threejs/"
        if url.startswith(prefix_js):
            name = url[len(prefix_js) :].split("?", 1)[0].lstrip("/")
            data = asset_bytes.get(name)
            if data is not None:
                route.fulfill(
                    status=200,
                    content_type="application/javascript; charset=utf-8",
                    body=data,
                )
                return
            route.fulfill(status=404, body="not found")
            return
        prefix_m = f"{_VIRTUAL_ORIGIN}/models/"
        if url.startswith(prefix_m):
            token = url[len(prefix_m) :].split("?", 1)[0].lstrip("/")
            mp = registered_models.get(token)
            if mp is not None and mp.is_file():
                route.fulfill(
                    status=200,
                    content_type="application/octet-stream",
                    body=mp.read_bytes(),
                )
                return
            route.fulfill(status=404, body="not found")
            return
        route.abort()

    last_err: Exception | None = None
    with sync_playwright() as pw:
        for launch_args in _gl_backend_arg_sets(gl_backend):
            browser = pw.chromium.launch(headless=headless, args=launch_args)
            page_errors: list[str] = []
            try:
                ctx = browser.new_context(
                    viewport={"width": int(width), "height": int(height)}
                )
                page = ctx.new_page()
                page.on(
                    "pageerror",
                    lambda err, _errs=page_errors: _errs.append(str(err)),
                )
                page.on(
                    "console",
                    lambda msg, _errs=page_errors: (
                        _errs.append(f"console.{msg.type}: {msg.text}")
                        if msg.type == "error"
                        else None
                    ),
                )
                page.route(f"{_VIRTUAL_ORIGIN}/**", _route_handler)
                page.goto(harness_url, wait_until="domcontentloaded")

                # Poll briefly for readiness OR fast-fail on WebGL context errors
                ready = False
                for _ in range(80):
                    if page.evaluate(
                        '() => document.body.getAttribute("data-explainer3d-ready") === "1"'
                    ):
                        ready = True
                        break
                    if page_errors:
                        break
                    page.wait_for_timeout(120)

                if not ready:
                    err_detail = (
                        "; ".join(page_errors[:4])
                        or "Timed out initializing Three.js WebGL context."
                    )
                    last_err = RuntimeError(
                        f"Three.js WebGL initialization failed ({' '.join(launch_args)}): {err_detail}"
                    )
                    continue

                page.evaluate(
                    "([w, h]) => window.__explainer3dResize(w, h)",
                    [int(width), int(height)],
                )
                page.evaluate("(spec) => window.__explainer3dLoad(spec)", cfg)

                cmd = [
                    str(ffmpeg_bin),
                    "-y",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "-framerate",
                    str(int(fps)),
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "18",
                    "-preset",
                    "medium",
                    "-movflags",
                    "+faststart",
                    str(tmp_mp4),
                ]
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                stderr_chunks: list[bytes] = []

                def _drain_stderr(
                    _stream: Any = proc.stderr, _out: list[bytes] = stderr_chunks
                ) -> None:
                    assert _stream is not None
                    while True:
                        chunk = _stream.read(4096)
                        if not chunk:
                            break
                        _out.append(chunk)

                t_err = threading.Thread(target=_drain_stderr, daemon=True)
                t_err.start()
                succeeded = False
                try:
                    assert proc.stdin is not None
                    total = len(frame_specs)
                    for idx, fspec in enumerate(frame_specs):
                        data_url = page.evaluate(
                            "(f) => window.__explainer3dRenderFrame(f)", dict(fspec)
                        )
                        _, b64 = str(data_url).split(",", 1)
                        proc.stdin.write(base64.b64decode(b64))
                        if progress_callback is not None:
                            progress_callback(idx + 1, total)
                    proc.stdin.close()
                    rc = proc.wait(timeout=120)
                    t_err.join(timeout=5.0)
                    if rc != 0:
                        tail = b"".join(stderr_chunks).decode("utf-8", errors="replace")
                        raise RuntimeError(
                            f"ffmpeg failed encoding Three.js clip (exit {rc}): {tail[-600:]}"
                        )
                    tmp_mp4.replace(out_path)
                    succeeded = True
                    last_err = None
                    break
                finally:
                    if proc.stdin is not None and not proc.stdin.closed:
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=10)
                    t_err.join(timeout=2.0)
                    if not succeeded:
                        tmp_mp4.unlink(missing_ok=True)
            finally:
                browser.close()

    if last_err is not None:
        raise last_err

    atomic_write_json(
        meta_path,
        {
            "spec_hash": spec_hash,
            "width": int(width),
            "height": int(height),
            "fps": int(fps),
            "frame_count": len(frame_specs),
        },
        indent=2,
    )
    return out_path


__all__ = [
    "ThreeJSSceneConfig",
    "build_explainer_threejs_harness_html",
    "build_threejs_lattice_object",
    "build_threejs_model_object",
    "build_threejs_orbit_frames",
    "build_threejs_solid_object",
    "build_threejs_surface_object",
    "build_threejs_tube_object",
    "check_threejs_capture_available",
    "compute_threejs_clip_hash",
    "get_bundled_threejs_assets_dir",
    "render_threejs_explainer_clip",
    "srgb_to_linear_rgb",
]
