"""Deterministic 30 FPS Three.js WebGL cinema capture for MuJoCo Mouse Digital Twins.

Provides:
- :data:`MOUSE_CINEMA_HARNESS_HTML`: standalone ES-module HTML harness mounting
  Annolid's bundled ``createMouseMujocoDigitalTwin`` and
  ``AnnolidGaussianSplatManager`` (ACES Filmic, PCFSoftShadowMap, offline
  3-softbox PMREM HDRI, smooth non-stochastic 3DGS pelage).
- Pure deterministic camera choreography builders (:func:`build_hero_orbit_specs`,
  :func:`build_macro_sweep_specs`, :func:`build_ventral_sexing_specs`,
  :func:`build_follow_orbit_specs`, :func:`build_arena_orbit_specs`,
  :func:`build_dyad_follow_specs`).
- :func:`capture_mouse_cinema_clips`: end-to-end Playwright WebGL + FFmpeg
  recorder producing 1080p/720p H.264 clips, QA stills, and per-frame
  ``telemetry.json`` synchronized with real MuJoCo rollouts.

Heavy optional dependencies (``playwright``, ``mujoco``) and the Three.js local
asset server are imported lazily inside :func:`capture_mouse_cinema_clips` so
importing this module has zero optional-extra overhead.
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from annolid.utils.atomic_io import atomic_write_json

DEFAULT_CINEMA_FPS = 30

DEFAULT_MOUSE_CINEMA_TASKS: tuple[tuple[str, str, str, float, int], ...] = (
    ("novel_object", "agouti", "balbc", 7.5, 7),
    ("foraging", "agouti", "balbc", 8.0, 7),
    ("elevated_plus_maze", "agouti", "balbc", 7.5, 7),
    ("t_maze", "c57bl6", "balbc", 7.5, 7),
    ("social_dyad", "agouti", "balbc", 7.5, 7),
    ("open_field", "balbc", "agouti", 6.5, 11),
)

MOUSE_CINEMA_HARNESS_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Annolid Mouse Digital Twin Cinema Capture</title>
<style>
  html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #c0bbb3; }
  canvas { display: block; width: 100%; height: 100%; }
</style>
</head>
<body>
<canvas id="cinemaCanvas"></canvas>
<script type="module">
import * as THREE from "/threejs/three.module.min.js";
import { createMouseMujocoDigitalTwin } from "/threejs/mouse_mujoco_viewer_bridge.js";
import { AnnolidGaussianSplatManager } from "/threejs/annolid_gaussian_splats.js";

const canvas = document.getElementById("cinemaCanvas");
const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: true,
  alpha: false,
  preserveDrawingBuffer: true,
  powerPreference: "high-performance",
});
renderer.setPixelRatio(1);
renderer.setSize(window.innerWidth, window.innerHeight, false);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.04;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xc0bbb3);

const camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.005, 180);

const splatManager = new AnnolidGaussianSplatManager(THREE, {
  splatBudget: 380000,
  autoLod: true,
  stochastic: false,
});

let currentTwin = null;
let currentPayload = null;

function easeInOut(u) {
  const x = Math.max(0, Math.min(1, u));
  return x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;
}

function lerp(a, b, u) {
  return a + (b - a) * u;
}

function lerpVec(a, b, u) {
  return new THREE.Vector3(
    lerp(a.x, b.x, u),
    lerp(a.y, b.y, u),
    lerp(a.z, b.z, u)
  );
}

window.__cinemaResize = (w, h) => {
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
};

window.__cinemaLoad = async (payloadUrl, opts = {}) => {
  if (currentTwin) {
    scene.remove(currentTwin.sceneGroup);
    currentTwin.dispose();
    currentTwin = null;
  }
  const resp = await fetch(payloadUrl);
  if (!resp.ok) {
    throw new Error(`Failed to fetch simulation payload (${resp.status}): ${payloadUrl}`);
  }
  currentPayload = await resp.json();
  const meshCfg = (currentPayload.mesh && typeof currentPayload.mesh === "object") ? currentPayload.mesh : {};
  const runMeta = (currentPayload.metadata && currentPayload.metadata.run_metadata) || {};
  const taskName = String(opts.task || meshCfg.task || runMeta.task || "open_field");
  const isDyad = Boolean(opts.isDyad ?? meshCfg.is_dyad ?? (taskName === "social_dyad"));
  const strain = String(opts.strain || meshCfg.strain || runMeta.strain || "agouti");
  const partnerStrain = String(opts.partnerStrain || meshCfg.partner_strain || runMeta.partner_strain || "balbc");
  const sex = String(opts.sex || meshCfg.sex || runMeta.sex || "female");
  const arenaSpec = opts.arena || meshCfg.arena || runMeta.arena || { task: taskName };
  const worldScale = Number(meshCfg.world_scale || 10.0);

  currentTwin = createMouseMujocoDigitalTwin(THREE, {
    strain,
    partnerStrain,
    sex,
    task: taskName,
    arena: arenaSpec,
    worldScale,
    isDyad,
    renderer,
    splatManager,
  });
  scene.add(currentTwin.sceneGroup);
  if (currentTwin.studioEnvMap) {
    scene.environment = currentTwin.studioEnvMap;
    if ("environmentIntensity" in scene) scene.environmentIntensity = 0.92;
  }
  scene.background = new THREE.Color(opts.bgHex ?? 0xc0bbb3);

  const frames = currentPayload.frames || [];
  if (frames.length > 0) {
    currentTwin.applyRolloutFrame(frames[0]);
  }
  return { frameCount: frames.length, task: taskName };
};

window.__cinemaSetPropsVisible = (visible) => {
  if (currentTwin && currentTwin.arena && currentTwin.arena.propsGroup) {
    currentTwin.arena.propsGroup.visible = Boolean(visible);
  }
};

window.__cinemaSetStrain = (strain) => {
  if (currentTwin) currentTwin.setStrain(strain);
};

window.__cinemaSetSex = (sex) => {
  if (currentTwin) currentTwin.setSex(sex);
};

window.__cinemaSetVentral = (enabled, bgHex) => {
  if (currentTwin) currentTwin.setVentralGlassMode(Boolean(enabled));
  if (bgHex !== undefined && bgHex !== null) {
    scene.background = new THREE.Color(bgHex);
  }
};

window.__cinemaWarmupTo = (targetFrame) => {
  if (!currentTwin || !currentPayload) return;
  const frames = currentPayload.frames || [];
  const clamped = Math.max(0, Math.min(frames.length - 1, targetFrame));
  const start = Math.max(0, clamped - 28);
  for (let i = start; i <= clamped; i++) {
    currentTwin.applyRolloutFrame(frames[i]);
  }
};

window.__cinemaRenderFrame = (spec) => {
  if (!currentTwin || !currentPayload) return "";
  const frames = currentPayload.frames || [];
  const fIdx = Math.max(0, Math.min(frames.length - 1, Number(spec.frameIdx || 0)));
  const rawFrame = frames[fIdx];
  const frameObj = spec.overrideTimeSec !== undefined
    ? Object.assign({}, rawFrame, { timestamp_sec: spec.overrideTimeSec })
    : rawFrame;

  currentTwin.applyRolloutFrame(frameObj);
  currentTwin.primaryActor.root.updateWorldMatrix(true, true);

  const actor = currentTwin.primaryActor;
  const yaw = actor.root.rotation.y;
  const fx = Math.sin(yaw);
  const fz = Math.cos(yaw);
  const lx = fz;
  const lz = -fx;
  const s = currentTwin.worldScale / 10.0;
  const deckY = currentTwin.arena.deckY || 0;

  const target = new THREE.Vector3();
  const camPos = new THREE.Vector3();
  let fov = Number(spec.fov || 40);

  if (spec.mode === "hero_orbit") {
    actor.bodyMesh.getWorldPosition(target);
    target.x += fx * 0.06 * s;
    target.y += 0.02 * s;
    target.z += fz * 0.06 * s;
    const az = yaw + Number(spec.azimuthRad || 0);
    const radius = Number(spec.radius || 1.48) * s;
    const elev = Number(spec.elev || 0.36) * s;
    camPos.set(
      target.x + Math.sin(az) * radius,
      target.y + elev,
      target.z + Math.cos(az) * radius
    );
    fov = Number(spec.fov || 36);
  } else if (spec.mode === "macro_blend") {
    const tA = new THREE.Vector3();
    const oA = new THREE.Vector3();
    const tB = new THREE.Vector3();
    const oB = new THREE.Vector3();
    actor.getMacroTarget(spec.partA, tA, oA);
    actor.getMacroTarget(spec.partB, tB, oB);
    const u = easeInOut(Number(spec.u || 0));
    target.copy(lerpVec(tA, tB, u));
    const offset = lerpVec(oA, oB, u);
    const wobble = Number(spec.orbitAngle || 0);
    const c = Math.cos(wobble);
    const sn = Math.sin(wobble);
    const rx = offset.x * c - offset.z * sn;
    const rz = offset.x * sn + offset.z * c;
    const zoomMul = Number(spec.zoomMul || 1.0);
    camPos.set(
      target.x + rx * zoomMul,
      target.y + offset.y * zoomMul + Number(spec.yBump || 0) * s,
      target.z + rz * zoomMul
    );
    fov = Number(spec.fov || 38);
  } else if (spec.mode === "ventral_orbit") {
    actor.bodyMesh.getWorldPosition(target);
    target.x += fx * 0.04 * s;
    target.z += fz * 0.04 * s;
    const ang = Number(spec.angleRad || 0);
    const dist = Number(spec.dist || 1.46) * s;
    const sway = Number(spec.sway || 0.22) * s;
    camPos.set(
      target.x + Math.sin(ang) * sway,
      target.y - dist,
      target.z + Math.cos(ang) * sway
    );
    fov = Number(spec.fov || 42);
  } else if (spec.mode === "follow_orbit") {
    const pos = actor.root.position;
    target.set(pos.x + fx * 0.14 * s, pos.y + 0.20 * s, pos.z + fz * 0.14 * s);
    const az = Number(spec.azimuthRad ?? -0.82);
    const dist = Number(spec.dist || 1.85) * s;
    const h = Number(spec.height || 0.96) * s;
    camPos.set(
      target.x + Math.sin(az) * dist,
      target.y + h,
      target.z + Math.cos(az) * dist
    );
    // Prevent camera from crossing behind opaque +X East or -Z North arena walls
    const arenaHalf = Number(currentTwin.arena?.half || 0);
    if (arenaHalf > 0) {
      const wallLimit = arenaHalf * s - 0.12 * s;
      const wallTop = deckY + 1.15 * s;
      if ((camPos.x > wallLimit || camPos.z < -wallLimit) && camPos.y < wallTop) {
        camPos.y = wallTop + 0.22 * s;
      }
    }
    fov = Number(spec.fov || 44);
  } else if (spec.mode === "arena_orbit") {
    const cx = Number(spec.cx || 0) * s;
    const cy = deckY + Number(spec.cy || 0.22) * s;
    const cz = Number(spec.cz || 0) * s;
    target.set(cx, cy, cz);
    const az = Number(spec.azimuthRad ?? -0.88);
    const dist = Number(spec.dist || 4.35) * s;
    const h = Number(spec.height || 2.85) * s;
    camPos.set(
      target.x + Math.sin(az) * dist,
      deckY + h,
      target.z + Math.cos(az) * dist
    );
    fov = Number(spec.fov || 45);
  } else if (spec.mode === "dyad_follow") {
    const actors = currentTwin.actorList;
    const mid = new THREE.Vector3();
    let count = 0;
    for (const a of actors) {
      if (a && a.root) {
        mid.add(a.root.position);
        count += 1;
      }
    }
    if (count > 0) mid.multiplyScalar(1 / count);
    target.set(mid.x, deckY + 0.22 * s, mid.z);
    const az = Number(spec.azimuthRad ?? -0.82);
    const dist = Number(spec.dist || 2.35) * s;
    const h = Number(spec.height || 1.25) * s;
    camPos.set(
      target.x + Math.sin(az) * dist,
      deckY + h,
      target.z + Math.cos(az) * dist
    );
    const arenaHalf = Number(currentTwin.arena?.half || 0);
    if (arenaHalf > 0) {
      const wallLimit = arenaHalf * s - 0.12 * s;
      const wallTop = deckY + 1.15 * s;
      if ((camPos.x > wallLimit || camPos.z < -wallLimit) && camPos.y < wallTop) {
        camPos.y = wallTop + 0.22 * s;
      }
    }
    fov = Number(spec.fov || 42);
  }

  camera.fov = fov;
  camera.near = 0.005;
  camera.far = 180;
  camera.position.copy(camPos);
  camera.up.set(0, 1, 0);
  if (spec.mode === "ventral_orbit") {
    camera.up.set(-lx, 0, -lz);
  }
  camera.lookAt(target);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld(true);

  const tSim = Number(frameObj.timestamp_sec || 0);
  if (splatManager && splatManager.meshes.size > 0) {
    splatManager.update(renderer, camera, tSim, { lastRenderMs: 16.0 });
  }
  renderer.render(scene, camera);

  return canvas.toDataURL("image/jpeg", 0.94);
};

document.body.setAttribute("data-cinema-ready", "1");
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Pure Deterministic Camera Choreography Builders
# ---------------------------------------------------------------------------
def build_hero_orbit_specs(
    frame_idx: int,
    *,
    num_frames: int = 240,
    fps: int = DEFAULT_CINEMA_FPS,
    start_time_sec: float = 2.0,
    fov: float = 35.0,
) -> list[dict[str, Any]]:
    """Build a front-facing 175° wildlife studio sweep that keeps face & eyes visible."""
    specs: list[dict[str, Any]] = []
    denom = max(1, num_frames - 1)
    for i in range(max(1, num_frames)):
        u = i / denom
        if u < 0.62:
            su = u / 0.62
            az = -1.06 + 2.04 * (0.5 - 0.5 * math.cos(su * math.pi))
        else:
            su = (u - 0.62) / 0.38
            az = 0.98 - 1.84 * (0.5 - 0.5 * math.cos(su * math.pi))
        specs.append(
            {
                "mode": "hero_orbit",
                "frameIdx": int(frame_idx),
                "overrideTimeSec": start_time_sec + i / float(fps),
                "azimuthRad": az,
                "elev": 0.32 + 0.08 * math.sin(u * math.tau),
                "radius": 1.44 - 0.10 * math.sin(u * math.pi),
                "fov": float(fov),
            }
        )
    return specs


def build_macro_sweep_specs(
    frame_idx: int,
    part_a: str,
    part_b: str,
    *,
    num_frames: int = 180,
    fps: int = DEFAULT_CINEMA_FPS,
    start_time_sec: float = 5.0,
    hold_a_frac: float = 0.42,
    glide_frac: float = 0.20,
    fov: float = 39.0,
) -> list[dict[str, Any]]:
    """Build a hold -> eased glide -> hold macro camera trajectory between two anatomy targets."""
    specs: list[dict[str, Any]] = []
    denom = max(1, num_frames - 1)
    glide_end = min(0.95, hold_a_frac + glide_frac)
    hold_b_span = max(1e-3, 1.0 - glide_end)
    for i in range(max(1, num_frames)):
        u = i / denom
        t_sec = start_time_sec + i / float(fps)
        if u < hold_a_frac:
            lu = u / max(1e-3, hold_a_frac)
            specs.append(
                {
                    "mode": "macro_blend",
                    "frameIdx": int(frame_idx),
                    "overrideTimeSec": t_sec,
                    "partA": part_a,
                    "partB": part_a,
                    "u": 0.0,
                    "orbitAngle": -0.22 + 0.44 * lu,
                    "zoomMul": 1.05 - 0.07 * math.sin(lu * math.pi),
                    "fov": float(fov),
                }
            )
        elif u < glide_end:
            lu = (u - hold_a_frac) / max(1e-3, glide_end - hold_a_frac)
            specs.append(
                {
                    "mode": "macro_blend",
                    "frameIdx": int(frame_idx),
                    "overrideTimeSec": t_sec,
                    "partA": part_a,
                    "partB": part_b,
                    "u": lu,
                    "orbitAngle": 0.22 * (1.0 - lu) - 0.15 * lu,
                    "zoomMul": 1.08,
                    "fov": float(fov),
                }
            )
        else:
            lu = (u - glide_end) / hold_b_span
            specs.append(
                {
                    "mode": "macro_blend",
                    "frameIdx": int(frame_idx),
                    "overrideTimeSec": t_sec,
                    "partA": part_b,
                    "partB": part_b,
                    "u": 0.0,
                    "orbitAngle": -0.15 + 0.46 * lu,
                    "zoomMul": 1.04 - 0.07 * math.sin(lu * math.pi),
                    "fov": float(fov) - 1.0,
                }
            )
    return specs


def build_ventral_sexing_specs(
    frame_idx: int,
    *,
    num_frames: int = 165,
    fps: int = DEFAULT_CINEMA_FPS,
    start_time_sec: float = 10.0,
    fov: float = 42.0,
) -> list[dict[str, Any]]:
    """Build a gentle upward under-glass sweep for ventral anatomy inspection."""
    specs: list[dict[str, Any]] = []
    denom = max(1, num_frames - 1)
    for i in range(max(1, num_frames)):
        u = i / denom
        specs.append(
            {
                "mode": "ventral_orbit",
                "frameIdx": int(frame_idx),
                "overrideTimeSec": start_time_sec + i / float(fps),
                "angleRad": -0.55 + 1.10 * u,
                "dist": 1.44 - 0.08 * math.sin(u * math.pi),
                "sway": 0.20,
                "fov": float(fov),
            }
        )
    return specs


def build_follow_orbit_specs(
    start_frame: int,
    *,
    num_frames: int = 180,
    start_az: float = -1.08,
    sweep_az: float = 0.72,
    dist: float = 1.80,
    height: float = 1.05,
    fov: float = 44.0,
) -> list[dict[str, Any]]:
    """Build an unobstructed tracking orbit on the clear-acrylic (-X, +Z) side."""
    denom = max(1, num_frames - 1)
    return [
        {
            "mode": "follow_orbit",
            "frameIdx": int(start_frame + i),
            "azimuthRad": start_az + sweep_az * (i / denom),
            "dist": float(dist),
            "height": float(height),
            "fov": float(fov),
        }
        for i in range(max(1, num_frames))
    ]


def build_arena_orbit_specs(
    start_frame: int,
    *,
    num_frames: int = 180,
    cx: float = 0.0,
    cy: float = 0.16,
    cz: float = 0.0,
    start_az: float = -1.12,
    sweep_az: float = 0.70,
    dist: float = 3.85,
    height: float = 2.45,
    fov: float = 44.0,
) -> list[dict[str, Any]]:
    """Build an elevated unobstructed arena orbit on the clear-acrylic (-X, +Z) side."""
    denom = max(1, num_frames - 1)
    return [
        {
            "mode": "arena_orbit",
            "frameIdx": int(start_frame + i),
            "cx": float(cx),
            "cy": float(cy),
            "cz": float(cz),
            "azimuthRad": start_az + sweep_az * (i / denom),
            "dist": float(dist),
            "height": float(height),
            "fov": float(fov),
        }
        for i in range(max(1, num_frames))
    ]


def build_dyad_follow_specs(
    start_frame: int,
    *,
    num_frames: int = 195,
    start_az: float = -1.10,
    sweep_az: float = 0.78,
    dist: float = 2.38,
    height: float = 1.35,
    fov: float = 41.0,
) -> list[dict[str, Any]]:
    """Build a midpoint-tracking orbit on the clear-acrylic (-X, +Z) side."""
    denom = max(1, num_frames - 1)
    return [
        {
            "mode": "dyad_follow",
            "frameIdx": int(start_frame + i),
            "azimuthRad": start_az + sweep_az * (i / denom),
            "dist": float(dist) - 0.18 * math.sin((i / denom) * math.pi),
            "height": float(height),
            "fov": float(fov),
        }
        for i in range(max(1, num_frames))
    ]


# ---------------------------------------------------------------------------
# Headless Playwright WebGL + FFmpeg Clip Recorder
# ---------------------------------------------------------------------------
def _open_mjpeg_ffmpeg_writer(
    out_mp4: Path,
    width: int,
    height: int,
    fps: int = DEFAULT_CINEMA_FPS,
    crf: int = 15,
) -> subprocess.Popen[bytes]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found on PATH; cannot record WebGL clip.")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-r",
        str(int(fps)),
        "-i",
        "-",
        "-vf",
        f"scale={int(width)}:{int(height)}:flags=lanczos",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        str(int(crf)),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def _decode_data_url(data_url: str) -> bytes:
    if not data_url or "," not in data_url:
        raise RuntimeError(
            "WebGL cinema harness returned an empty or malformed image data URL."
        )
    _, b64 = data_url.split(",", 1)
    return base64.b64decode(b64)


def record_webgl_cinema_clip(
    page: Any,
    *,
    out_mp4: Path,
    width: int,
    height: int,
    frame_specs: Sequence[Mapping[str, Any]],
    fps: int = DEFAULT_CINEMA_FPS,
    pre_frame_hooks: Mapping[int, Callable[[], Any]] | None = None,
    qa_dir: Path | None = None,
    qa_frame_indices: Sequence[int] = (),
) -> Path:
    """Drive ``window.__cinemaRenderFrame`` over ``frame_specs`` and encode atomically to H.264."""
    if not frame_specs:
        raise ValueError("frame_specs must contain at least one frame specification.")
    if int(width) <= 0 or int(height) <= 0 or int(fps) <= 0:
        raise ValueError(
            f"width ({width}), height ({height}), and fps ({fps}) must be positive."
        )

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_name(f".{out_mp4.stem}.{time.time_ns()}.tmp{out_mp4.suffix}")

    page.set_viewport_size({"width": int(width), "height": int(height)})
    page.evaluate("([w, h]) => window.__cinemaResize(w, h)", [int(width), int(height)])

    proc = _open_mjpeg_ffmpeg_writer(tmp_mp4, width, height, fps=fps)
    if proc.stdin is None:
        proc.kill()
        proc.wait(timeout=10)
        raise RuntimeError("Failed to open ffmpeg stdin pipe.")

    qa_set = set(int(i) for i in qa_frame_indices) or (
        {len(frame_specs) // 2} if qa_dir else set()
    )
    if qa_dir is not None and qa_set:
        qa_dir.mkdir(parents=True, exist_ok=True)

    import threading

    stderr_chunks: list[bytes] = []

    def _drain_stderr(stream: Any) -> None:
        try:
            while True:
                chunk = stream.read(8192)
                if not chunk:
                    break
                if sum(len(c) for c in stderr_chunks) < 256 * 1024:
                    stderr_chunks.append(chunk)
        except (OSError, ValueError):
            pass

    stderr_thread: threading.Thread | None = None
    if proc.stderr is not None:
        stderr_thread = threading.Thread(
            target=_drain_stderr, args=(proc.stderr,), daemon=True
        )
        stderr_thread.start()

    succeeded = False
    try:
        for i, spec in enumerate(frame_specs):
            if pre_frame_hooks and i in pre_frame_hooks:
                pre_frame_hooks[i]()
            data_url = page.evaluate(
                "(spec) => window.__cinemaRenderFrame(spec)", dict(spec)
            )
            jpg_bytes = _decode_data_url(data_url)
            proc.stdin.write(jpg_bytes)
            if qa_dir is not None and i in qa_set:
                qa_path = qa_dir / f"{out_mp4.stem}_f{i:03d}.jpg"
                qa_tmp = qa_dir / f".{qa_path.name}.tmp"
                qa_tmp.write_bytes(jpg_bytes)
                qa_tmp.replace(qa_path)
        proc.stdin.close()
        rc = proc.wait(timeout=120)
        if stderr_thread is not None:
            stderr_thread.join(timeout=5.0)
        stderr_tail = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
        if rc != 0:
            raise RuntimeError(
                f"ffmpeg exited with status {rc} while recording {out_mp4.name}: {stderr_tail}"
            )
        tmp_mp4.replace(out_mp4)
        succeeded = True
    except BrokenPipeError as exc:
        if stderr_thread is not None:
            stderr_thread.join(timeout=5.0)
        stderr_tail = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg aborted while recording {out_mp4.name}: {stderr_tail or exc}"
        ) from exc
    finally:
        if proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        if stderr_thread is not None:
            stderr_thread.join(timeout=2.0)
        if proc.stderr is not None and not proc.stderr.closed:
            try:
                proc.stderr.close()
            except OSError:
                pass
        if not succeeded:
            tmp_mp4.unlink(missing_ok=True)
    return out_mp4


def capture_mouse_cinema_clips(
    clips_dir: str | Path,
    *,
    fps: int = DEFAULT_CINEMA_FPS,
    tasks: Sequence[tuple[str, str, str, float, int]] = DEFAULT_MOUSE_CINEMA_TASKS,
    headless: bool = True,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run real 30 FPS MuJoCo Mouse rollouts and record all 10 studio & assay WebGL clips."""
    import sys

    from playwright.sync_api import sync_playwright

    from annolid.gui.widgets.threejs_viewer_server import (
        _ensure_threejs_http_server,
        _register_threejs_http_model,
        _unregister_threejs_http_model,
    )
    from annolid.simulation.mouse_mujoco_tasks import (
        MouseBehaviorTaskConfig,
        export_task_annolid_ndjson,
        run_mouse_behavior_task,
    )
    from annolid.simulation.viewer import export_simulation_view_payload

    out_root = Path(clips_dir).expanduser().resolve()
    qa_dir = out_root / "clip_qa"
    out_root.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    def _log(msg: str) -> None:
        if progress_callback is not None:
            progress_callback(msg)

    work_dir = Path(tempfile.mkdtemp(prefix="annolid_mouse_cinema_"))
    payload_urls: dict[str, str] = {}
    payload_data: dict[str, dict[str, Any]] = {}
    telemetry: dict[str, Any] = {"fps": int(fps), "tasks": {}}
    recorded: dict[str, str] = {}

    try:
        base_url = _ensure_threejs_http_server()
        for task, strain, partner_strain, dur, seed in tasks:
            t0 = time.perf_counter()
            res = run_mouse_behavior_task(
                MouseBehaviorTaskConfig(
                    task=task,
                    strain=strain,
                    partner_strain=partner_strain,
                    duration_sec=float(dur),
                    control_dt=1.0 / float(fps),
                    seed=int(seed),
                )
            )
            ndjson_p = export_task_annolid_ndjson(
                res, work_dir / f"{task}_{strain}_annolid.ndjson"
            )
            view_p = export_simulation_view_payload(ndjson_p, out_dir=work_dir)
            old_url = payload_urls.get(task)
            if old_url:
                _unregister_threejs_http_model(old_url)
            payload_urls[task] = _register_threejs_http_model(view_p)
            data = json.loads(view_p.read_text(encoding="utf-8"))
            payload_data[task] = data
            frames_meta = []
            for f in data.get("frames", []):
                diag = f.get("diagnostics") or {}
                frames_meta.append(
                    {
                        "t": round(float(f.get("timestamp_sec", 0.0)), 3),
                        "behavior": str(
                            f.get("behavior") or diag.get("behavior") or "explore"
                        ),
                        "speed_cms": round(
                            float(diag.get("speed_mps", f.get("speed_mps", 0.0)))
                            * 100.0,
                            1,
                        ),
                    }
                )
            telemetry["tasks"][task] = {
                "strain": strain,
                "partner_strain": partner_strain,
                "frame_count": len(frames_meta),
                "metrics": res.metrics,
                "frames": frames_meta,
            }
            _log(
                f"[mujoco] {task:20s} -> {len(frames_meta)}f in {time.perf_counter() - t0:.2f}s"
            )

        harness_url = f"{base_url}/cinema_harness.html"
        launch_args = ["--ignore-gpu-blocklist"]
        if sys.platform == "darwin":
            launch_args.extend(["--use-gl=angle", "--use-angle=metal"])
        elif sys.platform.startswith("linux"):
            launch_args.extend(["--use-gl=angle", "--use-angle=swiftshader"])

        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=headless,
                args=launch_args,
            )
            try:
                context = browser.new_context(viewport={"width": 1920, "height": 1080})
                page = context.new_page()
                page.route(
                    harness_url,
                    lambda route: route.fulfill(
                        status=200,
                        content_type="text/html",
                        body=MOUSE_CINEMA_HARNESS_HTML,
                    ),
                )
                page.goto(harness_url, wait_until="domcontentloaded")
                page.wait_for_selector('body[data-cinema-ready="1"]', timeout=25000)

                if "novel_object" in payload_urls:
                    nor_frames = payload_data["novel_object"]["frames"]
                    poised_idx = next(
                        (
                            i
                            for i, f in enumerate(nor_frames)
                            if f.get("behavior") in {"sniff", "approach"} and i > 35
                        ),
                        min(80, max(0, len(nor_frames) - 1)),
                    )

                    # Pure studio portraits (Clips 01–04) on clean studio floor
                    page.evaluate(
                        "([url, opts]) => window.__cinemaLoad(url, opts)",
                        [
                            payload_urls["novel_object"],
                            {
                                "strain": "agouti",
                                "sex": "female",
                                "task": "open_field",
                                "arena": {"task": "open_field", "half": 0.35},
                            },
                        ],
                    )
                    page.evaluate("(f) => window.__cinemaWarmupTo(f)", poised_idx)
                    page.evaluate("() => window.__cinemaSetPropsVisible(false)")

                    recorded["clip_01_hero_orbit"] = str(
                        record_webgl_cinema_clip(
                            page,
                            out_mp4=out_root / "clip_01_hero_orbit.mp4",
                            width=1920,
                            height=1080,
                            fps=fps,
                            frame_specs=build_hero_orbit_specs(
                                poised_idx, num_frames=240, fps=fps
                            ),
                            pre_frame_hooks={
                                0: lambda: page.evaluate(
                                    "() => window.__cinemaSetStrain('agouti')"
                                ),
                                108: lambda: page.evaluate(
                                    "() => window.__cinemaSetStrain('c57bl6')"
                                ),
                                174: lambda: page.evaluate(
                                    "() => window.__cinemaSetStrain('balbc')"
                                ),
                            },
                            qa_dir=qa_dir,
                            qa_frame_indices=(10, 125, 195),
                        )
                    )

                    page.evaluate("() => window.__cinemaSetStrain('agouti')")
                    recorded["clip_02_macro_head_ear"] = str(
                        record_webgl_cinema_clip(
                            page,
                            out_mp4=out_root / "clip_02_macro_head_ear.mp4",
                            width=1920,
                            height=1080,
                            fps=fps,
                            frame_specs=build_macro_sweep_specs(
                                poised_idx,
                                "snout",
                                "ear",
                                num_frames=180,
                                fps=fps,
                                start_time_sec=5.0,
                            ),
                            qa_dir=qa_dir,
                            qa_frame_indices=(30, 145),
                        )
                    )
                    recorded["clip_03_macro_paws_tail"] = str(
                        record_webgl_cinema_clip(
                            page,
                            out_mp4=out_root / "clip_03_macro_paws_tail.mp4",
                            width=1920,
                            height=1080,
                            fps=fps,
                            frame_specs=build_macro_sweep_specs(
                                poised_idx,
                                "paws",
                                "tail",
                                num_frames=180,
                                fps=fps,
                                start_time_sec=8.0,
                                hold_a_frac=0.44,
                            ),
                            qa_dir=qa_dir,
                            qa_frame_indices=(30, 145),
                        )
                    )
                    recorded["clip_04_ventral_sexing"] = str(
                        record_webgl_cinema_clip(
                            page,
                            out_mp4=out_root / "clip_04_ventral_sexing.mp4",
                            width=1920,
                            height=1080,
                            fps=fps,
                            frame_specs=build_ventral_sexing_specs(
                                poised_idx, num_frames=165, fps=fps
                            ),
                            pre_frame_hooks={
                                0: lambda: page.evaluate(
                                    "() => { window.__cinemaSetVentral(true, 0x161d29); window.__cinemaSetSex('female'); }"
                                ),
                                84: lambda: page.evaluate(
                                    "() => window.__cinemaSetSex('male')"
                                ),
                            },
                            qa_dir=qa_dir,
                            qa_frame_indices=(35, 125),
                        )
                    )

                    # Behavioral assay live clips (Clips 05–10)
                    page.evaluate(
                        "([url, opts]) => window.__cinemaLoad(url, opts)",
                        [
                            payload_urls["novel_object"],
                            {"strain": "agouti", "sex": "female"},
                        ],
                    )
                    nor_start = min(10, max(0, len(nor_frames) - 1))
                    page.evaluate("(f) => window.__cinemaWarmupTo(f)", nor_start)
                    recorded["clip_05_mujoco_novel_object"] = str(
                        record_webgl_cinema_clip(
                            page,
                            out_mp4=out_root / "clip_05_mujoco_novel_object.mp4",
                            width=1280,
                            height=720,
                            fps=fps,
                            frame_specs=build_follow_orbit_specs(
                                nor_start,
                                num_frames=max(
                                    1, min(180, len(nor_frames) - nor_start)
                                ),
                            ),
                            pre_frame_hooks={
                                0: lambda: page.evaluate(
                                    "() => window.__cinemaSetStrain('agouti')"
                                ),
                                105: lambda: page.evaluate(
                                    "() => window.__cinemaSetStrain('c57bl6')"
                                ),
                            },
                            qa_dir=qa_dir,
                            qa_frame_indices=(45, 140),
                        )
                    )

                if "foraging" in payload_urls:
                    for_frames = payload_data["foraging"]["frames"]
                    page.evaluate(
                        "([url, opts]) => window.__cinemaLoad(url, opts)",
                        [
                            payload_urls["foraging"],
                            {"strain": "agouti", "sex": "female"},
                        ],
                    )
                    recorded["clip_06_mujoco_foraging"] = str(
                        record_webgl_cinema_clip(
                            page,
                            out_mp4=out_root / "clip_06_mujoco_foraging.mp4",
                            width=1280,
                            height=720,
                            fps=fps,
                            frame_specs=build_arena_orbit_specs(
                                0, num_frames=max(1, min(180, len(for_frames)))
                            ),
                            qa_dir=qa_dir,
                            qa_frame_indices=(50, 140),
                        )
                    )

                if "elevated_plus_maze" in payload_urls:
                    epm_frames = payload_data["elevated_plus_maze"]["frames"]
                    epm_start = min(15, max(0, len(epm_frames) - 1))
                    page.evaluate(
                        "([url, opts]) => window.__cinemaLoad(url, opts)",
                        [
                            payload_urls["elevated_plus_maze"],
                            {"strain": "agouti", "sex": "female"},
                        ],
                    )
                    page.evaluate("(f) => window.__cinemaWarmupTo(f)", epm_start)
                    recorded["clip_07_mujoco_epm"] = str(
                        record_webgl_cinema_clip(
                            page,
                            out_mp4=out_root / "clip_07_mujoco_epm.mp4",
                            width=1280,
                            height=720,
                            fps=fps,
                            frame_specs=build_arena_orbit_specs(
                                epm_start,
                                num_frames=max(
                                    1, min(180, len(epm_frames) - epm_start)
                                ),
                                cy=0.18,
                                cz=0.15,
                                start_az=-0.82,
                                sweep_az=0.68,
                                dist=4.25,
                                height=2.95,
                            ),
                            qa_dir=qa_dir,
                            qa_frame_indices=(90,),
                        )
                    )

                if "t_maze" in payload_urls:
                    tm_frames = payload_data["t_maze"]["frames"]
                    tm_start = min(15, max(0, len(tm_frames) - 1))
                    page.evaluate(
                        "([url, opts]) => window.__cinemaLoad(url, opts)",
                        [
                            payload_urls["t_maze"],
                            {"strain": "c57bl6", "sex": "female"},
                        ],
                    )
                    page.evaluate("(f) => window.__cinemaWarmupTo(f)", tm_start)
                    recorded["clip_08_mujoco_tmaze"] = str(
                        record_webgl_cinema_clip(
                            page,
                            out_mp4=out_root / "clip_08_mujoco_tmaze.mp4",
                            width=1280,
                            height=720,
                            fps=fps,
                            frame_specs=build_arena_orbit_specs(
                                tm_start,
                                num_frames=max(1, min(180, len(tm_frames) - tm_start)),
                                cx=-0.10,
                                cy=0.18,
                                cz=0.55,
                                start_az=-0.78,
                                sweep_az=0.68,
                                dist=4.05,
                                height=2.95,
                            ),
                            qa_dir=qa_dir,
                            qa_frame_indices=(90,),
                        )
                    )

                if "social_dyad" in payload_urls:
                    sd_frames = payload_data["social_dyad"]["frames"]
                    sd_start = min(10, max(0, len(sd_frames) - 1))
                    page.evaluate(
                        "([url, opts]) => window.__cinemaLoad(url, opts)",
                        [
                            payload_urls["social_dyad"],
                            {
                                "strain": "agouti",
                                "partnerStrain": "balbc",
                                "sex": "female",
                                "isDyad": True,
                            },
                        ],
                    )
                    page.evaluate("(f) => window.__cinemaWarmupTo(f)", sd_start)
                    recorded["clip_09_mujoco_social_dyad"] = str(
                        record_webgl_cinema_clip(
                            page,
                            out_mp4=out_root / "clip_09_mujoco_social_dyad.mp4",
                            width=1920,
                            height=1080,
                            fps=fps,
                            frame_specs=build_dyad_follow_specs(
                                sd_start,
                                num_frames=max(1, min(195, len(sd_frames) - sd_start)),
                            ),
                            qa_dir=qa_dir,
                            qa_frame_indices=(50, 140),
                        )
                    )

                if "open_field" in payload_urls:
                    of_frames = payload_data["open_field"]["frames"]
                    of_start = min(10, max(0, len(of_frames) - 1))
                    page.evaluate(
                        "([url, opts]) => window.__cinemaLoad(url, opts)",
                        [
                            payload_urls["open_field"],
                            {"strain": "balbc", "sex": "female"},
                        ],
                    )
                    page.evaluate("(f) => window.__cinemaWarmupTo(f)", of_start)
                    recorded["clip_10_mujoco_open_field"] = str(
                        record_webgl_cinema_clip(
                            page,
                            out_mp4=out_root / "clip_10_mujoco_open_field.mp4",
                            width=1280,
                            height=720,
                            fps=fps,
                            frame_specs=build_arena_orbit_specs(
                                of_start,
                                num_frames=max(1, min(150, len(of_frames) - of_start)),
                                cy=0.14,
                                start_az=-1.05,
                                sweep_az=0.68,
                                dist=3.55,
                                height=2.75,
                            ),
                            qa_dir=qa_dir,
                            qa_frame_indices=(75,),
                        )
                    )
            finally:
                browser.close()

        telemetry_path = out_root / "telemetry.json"
        atomic_write_json(telemetry_path, telemetry)
        return {
            "clips_dir": str(out_root),
            "telemetry_path": str(telemetry_path),
            "clips": recorded,
        }
    finally:
        for url in payload_urls.values():
            _unregister_threejs_http_model(url)
        shutil.rmtree(work_dir, ignore_errors=True)


__all__ = [
    "DEFAULT_CINEMA_FPS",
    "DEFAULT_MOUSE_CINEMA_TASKS",
    "MOUSE_CINEMA_HARNESS_HTML",
    "build_arena_orbit_specs",
    "build_dyad_follow_specs",
    "build_follow_orbit_specs",
    "build_hero_orbit_specs",
    "build_macro_sweep_specs",
    "build_ventral_sexing_specs",
    "capture_mouse_cinema_clips",
    "record_webgl_cinema_clip",
]
