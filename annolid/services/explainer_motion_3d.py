"""Manim-inspired native 3D math & physics animation engine for Annolid Explainers.

Renders smooth 3D surfaces, parametric space curves, 3D vector fields,
3D linear-transformation meshes, coordinate axes, and pinned STIX LaTeX labels
directly onto Annolid's offscreen Qt ``QPainter`` canvas using vectorized
NumPy projection, back-to-front Painter's Algorithm sorting, and Blinn-Phong
directional + rim lighting.

Design goals:
- **Zero extra dependencies**: uses only ``numpy`` and ``qtpy`` (both already
  core to ``annolid[gui]`` and frozen bundles), imported lazily inside
  functions/methods so lean CLI/agent imports have zero overhead.
- **Deterministic & sandbox-safe**: runs at 20–60 FPS inside
  ``QT_QPA_PLATFORM=offscreen`` with zero GPU/browser/LaTeX dependencies.
- **Seamless Manim-style composition**: shares ``ValueTracker``, rate
  functions, palettes, and STIX LaTeX rendering with ``explainer_motion`` and
  the desktop **Explainer Video Studio** live scrubber.

For GPU PBR materials, true per-pixel intersecting meshes, soft shadows, or
external ``.glb``/``.stl``/``.obj`` models, see the companion Tier-2 renderer
in :mod:`annolid.services.explainer_threejs_3d`.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Any, Callable, Mapping, Sequence

from annolid.services.explainer_motion_core import (
    RateFn,
    _clamp01,
    _resolve_palette,
    get_rate_function,
    lerp,
    smooth,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. Color Maps & Lighting Helpers (pure Python / lazy NumPy)
# ---------------------------------------------------------------------------

COLORMAPS_3D: dict[str, tuple[tuple[int, int, int], ...]] = {
    "3b1b_cyan_gold": (
        (24, 54, 118),
        (46, 134, 193),
        (88, 196, 221),
        (131, 193, 103),
        (247, 208, 96),
    ),
    "viridis_dark": (
        (45, 22, 92),
        (49, 86, 140),
        (33, 145, 140),
        (94, 201, 98),
        (253, 231, 37),
    ),
    "magma_glow": (
        (28, 18, 66),
        (114, 31, 129),
        (210, 67, 109),
        (252, 146, 74),
        (252, 240, 168),
    ),
    "coolwarm": (
        (59, 130, 246),
        (96, 195, 230),
        (226, 232, 240),
        (247, 180, 92),
        (252, 98, 85),
    ),
    "emerald_cyan": (
        (15, 58, 72),
        (28, 116, 128),
        (45, 186, 174),
        (114, 224, 168),
        (218, 250, 192),
    ),
    "violet_cyan": (
        (56, 32, 104),
        (118, 74, 176),
        (154, 114, 172),
        (88, 196, 221),
        (184, 242, 255),
    ),
}


def _hex_to_rgb_tuple(color: str) -> tuple[int, int, int]:
    h = str(color or "#58C4DD").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    if len(h) != 6:
        return (88, 196, 221)
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return (88, 196, 221)


def _sample_colormap_rgb(values_01: Any, colormap: str = "3b1b_cyan_gold") -> Any:
    """Vectorized lookup mapping ``values_01`` in ``[0, 1]`` to ``(N, 3)`` float RGB."""
    import numpy as np

    u = np.clip(np.asarray(values_01, dtype=np.float64), 0.0, 1.0)
    if str(colormap).startswith("#"):
        rgb = np.array(_hex_to_rgb_tuple(colormap), dtype=np.float64)
        return np.broadcast_to(rgb, u.shape + (3,)).copy()
    stops = COLORMAPS_3D.get(
        str(colormap or "3b1b_cyan_gold").strip().lower(),
        COLORMAPS_3D["3b1b_cyan_gold"],
    )
    arr = np.asarray(stops, dtype=np.float64)
    n_seg = len(stops) - 1
    scaled = u * n_seg
    idx0 = np.minimum(np.floor(scaled).astype(np.int64), n_seg - 1)
    idx1 = np.minimum(idx0 + 1, n_seg)
    frac = (scaled - idx0)[..., None]
    return arr[idx0] * (1.0 - frac) + arr[idx1] * frac


# ---------------------------------------------------------------------------
# 2. Manim-Style Spherical 3D Camera & Keyframed Orbit Track
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Camera3D:
    """Manim ``ThreeDCamera`` spherical orbit camera with perspective or ortho projection.

    Coordinates follow the standard right-handed mathematical Z-up convention:
      - ``phi_deg``: polar angle measured downward from the ``+z`` axis
        (``0°`` = top-down, ``90°`` = horizon, ``65°`` = classic 3B1B angle).
      - ``theta_deg``: azimuth angle around ``+z`` in the ``xy`` plane
        (``-45°`` places ``+x`` front-right and ``+y`` back-right/left cleanly).
      - ``gamma_deg``: camera roll around the viewing axis.
      - ``target``: 3D look-at point ``(tx, ty, tz)`` in world space.
      - ``distance``: distance from ``target`` to camera eye.
      - ``fov_deg``: vertical field of view in degrees (ignored when ``orthographic=True``).
      - ``zoom``: framing magnification multiplier.
    """

    phi_deg: float = 64.0
    theta_deg: float = -48.0
    gamma_deg: float = 0.0
    target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    distance: float = 6.2
    fov_deg: float = 36.0
    zoom: float = 1.0
    orthographic: bool = False

    def blend(self, other: Camera3D, progress: float) -> Camera3D:
        """Smoothly interpolate between two camera viewpoints."""
        u = smooth(progress)
        return Camera3D(
            phi_deg=lerp(self.phi_deg, other.phi_deg, u),
            theta_deg=lerp(self.theta_deg, other.theta_deg, u),
            gamma_deg=lerp(self.gamma_deg, other.gamma_deg, u),
            target=(
                lerp(self.target[0], other.target[0], u),
                lerp(self.target[1], other.target[1], u),
                lerp(self.target[2], other.target[2], u),
            ),
            distance=lerp(self.distance, other.distance, u),
            fov_deg=lerp(self.fov_deg, other.fov_deg, u),
            zoom=lerp(self.zoom, other.zoom, u),
            orthographic=other.orthographic if u >= 0.5 else self.orthographic,
        )

    def with_orbit(
        self,
        *,
        d_theta_deg: float = 0.0,
        d_phi_deg: float = 0.0,
        d_gamma_deg: float = 0.0,
        zoom_mul: float = 1.0,
    ) -> Camera3D:
        """Return a new camera offset by incremental spherical orbit angles."""
        return Camera3D(
            phi_deg=max(4.0, min(176.0, self.phi_deg + float(d_phi_deg))),
            theta_deg=self.theta_deg + float(d_theta_deg),
            gamma_deg=self.gamma_deg + float(d_gamma_deg),
            target=self.target,
            distance=self.distance,
            fov_deg=self.fov_deg,
            zoom=max(0.15, self.zoom * float(zoom_mul)),
            orthographic=self.orthographic,
        )

    def basis(self) -> tuple[Any, Any, Any, Any]:
        """Return ``(eye, right, up, forward)`` unit basis vectors in world Z-up space."""
        import numpy as np

        phi = math.radians(max(1.0, min(179.0, float(self.phi_deg))))
        theta = math.radians(float(self.theta_deg))
        gamma = math.radians(float(self.gamma_deg))

        sin_phi = math.sin(phi)
        cos_phi = math.cos(phi)
        cos_th = math.cos(theta)
        sin_th = math.sin(theta)

        tgt = np.array(self.target, dtype=np.float64)
        # Unit vector pointing from target toward camera eye
        radial = np.array(
            [sin_phi * cos_th, sin_phi * sin_th, cos_phi], dtype=np.float64
        )
        dist = max(0.5, float(self.distance))
        eye = tgt + radial * dist
        forward = -radial  # from eye toward target

        # World +Z up, with deterministic fallback near poles
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        rn = float(np.linalg.norm(right))
        if rn < 1e-6:
            right = np.array([-sin_th, cos_th, 0.0], dtype=np.float64)
            rn = float(np.linalg.norm(right))
        right /= max(rn, 1e-8)
        up = np.cross(right, forward)
        up /= max(float(np.linalg.norm(up)), 1e-8)

        if abs(gamma) > 1e-6:
            cg = math.cos(gamma)
            sg = math.sin(gamma)
            right, up = (right * cg + up * sg), (-right * sg + up * cg)

        return eye, right, up, forward

    def project_points(
        self,
        points_xyz: Any,
        rect: Any,
    ) -> tuple[Any, Any, Any]:
        """Project ``(N, 3)`` world coordinates into ``rect`` screen space.

        Returns ``(screen_xy, depth_cam, visible_mask)`` where:
          - ``screen_xy`` has shape ``(N, 2)`` in canvas pixels
          - ``depth_cam`` has shape ``(N,)`` (distance forward from camera eye;
            larger means farther away)
          - ``visible_mask`` has shape ``(N,)`` boolean (in front of near plane)
        """
        import numpy as np

        pts = np.asarray(points_xyz, dtype=np.float64)
        single = pts.ndim == 1
        if single:
            pts = pts.reshape(1, 3)

        eye, right, up, forward = self.basis()
        rel = pts - eye[None, :]
        cx = rel @ right
        cy = rel @ up
        cz = rel @ forward  # positive in front of camera

        rx = float(rect.x())
        ry = float(rect.y())
        rw = max(float(rect.width()), 16.0)
        rh = max(float(rect.height()), 16.0)
        mid_x = rx + rw * 0.5
        mid_y = ry + rh * 0.5

        scale_base = min(rw, rh) * 0.5 * max(0.15, float(self.zoom))
        if self.orthographic:
            fov_rad = math.radians(max(8.0, min(110.0, float(self.fov_deg))))
            half_h = max(0.25, float(self.distance) * math.tan(fov_rad * 0.5))
            f = scale_base / half_h
            sx = mid_x + cx * f
            sy = mid_y - cy * f
            vis = np.isfinite(sx) & np.isfinite(sy) & np.isfinite(cz)
        else:
            fov_rad = math.radians(max(8.0, min(110.0, float(self.fov_deg))))
            f = scale_base / max(math.tan(fov_rad * 0.5), 1e-4)
            near = 0.15
            vis = (cz > near) & np.all(np.isfinite(pts), axis=1)
            safe_cz = np.where(vis, cz, near)
            sx = mid_x + (cx / safe_cz) * f
            sy = mid_y - (cy / safe_cz) * f

        screen_xy = np.column_stack([sx, sy])
        if single:
            return screen_xy[0], float(cz[0]), bool(vis[0])
        return screen_xy, cz, vis

    def project_point(
        self, point_xyz: Sequence[float], rect: Any
    ) -> tuple[float, float, float, bool]:
        """Project one ``(x, y, z)`` point to ``(screen_x, screen_y, depth, visible)``."""
        xy, depth, vis = self.project_points(point_xyz, rect)
        return float(xy[0]), float(xy[1]), float(depth), bool(vis)


@dataclass(frozen=True)
class Camera3DKeyframe:
    """Beat-anchored 3D camera viewpoint transition."""

    beat_id: str
    camera: Camera3D
    frac_start: float = 0.05
    frac_end: float = 0.88
    rate_func: RateFn = smooth


class Camera3DTrack:
    """Beat-keyframed Manim ``ThreeDCamera`` choreographer with optional ambient orbit.

    Example::

        cam_track = (
            Camera3DTrack(Camera3D(phi_deg=68, theta_deg=-50), ambient_deg_per_s=8.0)
            .animate_to("b2", Camera3D(phi_deg=42, theta_deg=25, zoom=1.18))
            .animate_to("b3", Camera3D(phi_deg=74, theta_deg=110))
        )
        cam = cam_track.camera_at(t_local, beats)
    """

    def __init__(
        self,
        initial: Camera3D | None = None,
        *,
        ambient_deg_per_s: float = 0.0,
        keyframes: Sequence[Camera3DKeyframe] = (),
    ) -> None:
        self.initial = initial or Camera3D()
        self.ambient_deg_per_s = float(ambient_deg_per_s)
        self._keyframes: list[Camera3DKeyframe] = list(keyframes)

    def animate_to(
        self,
        beat_id: str,
        camera: Camera3D,
        *,
        frac_start: float = 0.05,
        frac_end: float = 0.88,
        rate_func: str | RateFn = smooth,
    ) -> Camera3DTrack:
        self._keyframes.append(
            Camera3DKeyframe(
                beat_id=str(beat_id),
                camera=camera,
                frac_start=float(frac_start),
                frac_end=float(frac_end),
                rate_func=get_rate_function(rate_func),
            )
        )
        return self

    def camera_at(
        self, t_local: float, beats: Mapping[str, Mapping[str, Any]]
    ) -> Camera3D:
        cam = self.initial
        t_now = float(t_local)
        for kf in self._keyframes:
            b = beats.get(kf.beat_id)
            if b is None:
                continue
            b_start = float(b["local_start_s"])
            b_dur = max(float(b["duration_s"]), 0.05)
            t0 = b_start + b_dur * kf.frac_start
            t1 = b_start + b_dur * kf.frac_end
            if t_now <= t0:
                break
            if t_now >= t1:
                cam = kf.camera
                continue
            u = _clamp01((t_now - t0) / max(t1 - t0, 1e-4))
            cam = cam.blend(kf.camera, float(kf.rate_func(u)))
            break
        if abs(self.ambient_deg_per_s) > 1e-5:
            cam = cam.with_orbit(d_theta_deg=self.ambient_deg_per_s * t_now)
        return cam


# ---------------------------------------------------------------------------
# 3. ThreeDAxes (Coordinate Box, Grids, Ticks & Labels)
# ---------------------------------------------------------------------------


@dataclass
class ThreeDAxes:
    """Manim ``ThreeDAxes`` normalizing mathematical coordinates into world space.

    Maps ``x_range``, ``y_range``, ``z_range`` onto ``[-x_len/2, +x_len/2]``
    etc. so any mathematical domain frames cleanly inside a :class:`Camera3D`.
    """

    x_range: tuple[float, float, float] = (-3.0, 3.0, 1.0)
    y_range: tuple[float, float, float] = (-3.0, 3.0, 1.0)
    z_range: tuple[float, float, float] = (-1.5, 1.5, 0.5)
    x_length: float = 3.4
    y_length: float = 3.4
    z_length: float = 2.2
    x_label: str = "x"
    y_label: str = "y"
    z_label: str = "z"

    @property
    def x_min(self) -> float:
        return float(self.x_range[0])

    @property
    def x_max(self) -> float:
        return float(self.x_range[1])

    @property
    def y_min(self) -> float:
        return float(self.y_range[0])

    @property
    def y_max(self) -> float:
        return float(self.y_range[1])

    @property
    def z_min(self) -> float:
        return float(self.z_range[0])

    @property
    def z_max(self) -> float:
        return float(self.z_range[1])

    def c2w(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        """Map one mathematical ``(x, y, z)`` triple to normalized 3D world space."""
        wx = (
            ((float(x) - self.x_min) / max(self.x_max - self.x_min, 1e-6)) - 0.5
        ) * float(self.x_length)
        wy = (
            ((float(y) - self.y_min) / max(self.y_max - self.y_min, 1e-6)) - 0.5
        ) * float(self.y_length)
        wz = (
            ((float(z) - self.z_min) / max(self.z_max - self.z_min, 1e-6)) - 0.5
        ) * float(self.z_length)
        return wx, wy, wz

    def coords_to_world_array(self, x: Any, y: Any, z: Any) -> Any:
        """Vectorized mapping of math arrays ``(x, y, z)`` -> ``(..., 3)`` world coords."""
        import numpy as np

        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        za = np.asarray(z, dtype=np.float64)
        wx = ((xa - self.x_min) / max(self.x_max - self.x_min, 1e-6) - 0.5) * float(
            self.x_length
        )
        wy = ((ya - self.y_min) / max(self.y_max - self.y_min, 1e-6) - 0.5) * float(
            self.y_length
        )
        wz = ((za - self.z_min) / max(self.z_max - self.z_min, 1e-6) - 0.5) * float(
            self.z_length
        )
        return np.stack([wx, wy, wz], axis=-1)

    def draw(
        self,
        p: Any,
        rect: Any,
        camera: Camera3D,
        *,
        progress: float = 1.0,
        show_floor_grid: bool = True,
        show_ticks: bool = True,
        show_labels: bool = True,
        floor_z: float | None = None,
        axis_colors: tuple[str, str, str] | None = None,
        palette: Any = None,
    ) -> None:
        """Draw 3D axes, optional floor grid, arrowheads, and axis labels."""
        import numpy as np
        from qtpy import QtCore, QtGui

        from annolid.services.explainer_video_board import make_font, qcol

        u = smooth(progress)
        if u <= 0.01:
            return
        pal = _resolve_palette(palette)
        c_x, c_y, c_z = axis_colors or (pal.cyan, pal.green, pal.amber)

        p.save()
        p.setClipRect(rect, QtCore.Qt.IntersectClip)

        # 1) Optional faint floor grid on z = floor_z (defaults to z_min or 0)
        if show_floor_grid:
            z0 = (
                float(floor_z)
                if floor_z is not None
                else (0.0 if self.z_min <= 0.0 <= self.z_max else self.z_min)
            )
            xs = _tick_values(self.x_range)
            ys = _tick_values(self.y_range)
            grid_pen = QtGui.QPen(qcol(pal.border, 0.45 * u), 1.05)
            p.setPen(grid_pen)
            for xv in xs:
                p0 = self.c2w(xv, self.y_min, z0)
                p1 = self.c2w(xv, lerp(self.y_min, self.y_max, u), z0)
                xy, _, vis = camera.project_points(np.array([p0, p1]), rect)
                if bool(vis[0] and vis[1]):
                    p.drawLine(
                        QtCore.QPointF(float(xy[0, 0]), float(xy[0, 1])),
                        QtCore.QPointF(float(xy[1, 0]), float(xy[1, 1])),
                    )
            for yv in ys:
                p0 = self.c2w(self.x_min, yv, z0)
                p1 = self.c2w(lerp(self.x_min, self.x_max, u), yv, z0)
                xy, _, vis = camera.project_points(np.array([p0, p1]), rect)
                if bool(vis[0] and vis[1]):
                    p.drawLine(
                        QtCore.QPointF(float(xy[0, 0]), float(xy[0, 1])),
                        QtCore.QPointF(float(xy[1, 0]), float(xy[1, 1])),
                    )

        # 2) Three principal axes through origin (clamped inside range)
        ox = min(max(0.0, self.x_min), self.x_max)
        oy = min(max(0.0, self.y_min), self.y_max)
        oz = min(max(0.0, self.z_min), self.z_max)

        axes_defs = [
            (
                self.c2w(self.x_min, oy, oz),
                self.c2w(lerp(self.x_min, self.x_max, u), oy, oz),
                c_x,
                self.x_label,
                "x",
            ),
            (
                self.c2w(ox, self.y_min, oz),
                self.c2w(ox, lerp(self.y_min, self.y_max, u), oz),
                c_y,
                self.y_label,
                "y",
            ),
            (
                self.c2w(ox, oy, self.z_min),
                self.c2w(ox, oy, lerp(self.z_min, self.z_max, u)),
                c_z,
                self.z_label,
                "z",
            ),
        ]

        # Depth-sort axes back to front by midpoint camera depth
        axis_items: list[tuple[float, tuple[Any, Any, str, str, str]]] = []
        for item in axes_defs:
            mid = tuple(0.5 * (a + b) for a, b in zip(item[0], item[1]))
            _, _, depth, _ = camera.project_point(mid, rect)
            axis_items.append((depth, item))
        axis_items.sort(key=lambda pair: pair[0], reverse=True)

        for _depth, (w0, w1, col, lbl, axis_name) in axis_items:
            x0, y0, _d0, v0 = camera.project_point(w0, rect)
            x1, y1, _d1, v1 = camera.project_point(w1, rect)
            if not (v0 and v1):
                continue
            p.setPen(
                QtGui.QPen(
                    qcol(col, 0.88 * u),
                    2.4,
                    QtCore.Qt.SolidLine,
                    QtCore.Qt.RoundCap,
                )
            )
            p.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(x1, y1))

            # Arrowhead
            ang = math.atan2(y1 - y0, x1 - x0)
            head = 11.0 * u
            tip = QtCore.QPointF(x1, y1)
            lp = QtCore.QPointF(
                x1 - head * math.cos(ang - 0.45), y1 - head * math.sin(ang - 0.45)
            )
            rp = QtCore.QPointF(
                x1 - head * math.cos(ang + 0.45), y1 - head * math.sin(ang + 0.45)
            )
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(qcol(col, 0.94 * u))
            p.drawPolygon(QtGui.QPolygonF([tip, lp, rp]))

            if show_ticks and u > 0.45:
                tick_alpha = _clamp01((u - 0.45) / 0.55) * 0.65
                p.setPen(QtGui.QPen(qcol(col, tick_alpha), 1.4))
                if axis_name == "x":
                    for tv in _tick_values(self.x_range):
                        if abs(tv - ox) < 1e-6:
                            continue
                        a = self.c2w(tv, oy - 0.05 * (self.y_max - self.y_min), oz)
                        b = self.c2w(tv, oy + 0.05 * (self.y_max - self.y_min), oz)
                        xa, ya, _, va = camera.project_point(a, rect)
                        xb, yb, _, vb = camera.project_point(b, rect)
                        if va and vb:
                            p.drawLine(QtCore.QPointF(xa, ya), QtCore.QPointF(xb, yb))
                elif axis_name == "y":
                    for tv in _tick_values(self.y_range):
                        if abs(tv - oy) < 1e-6:
                            continue
                        a = self.c2w(ox - 0.05 * (self.x_max - self.x_min), tv, oz)
                        b = self.c2w(ox + 0.05 * (self.x_max - self.x_min), tv, oz)
                        xa, ya, _, va = camera.project_point(a, rect)
                        xb, yb, _, vb = camera.project_point(b, rect)
                        if va and vb:
                            p.drawLine(QtCore.QPointF(xa, ya), QtCore.QPointF(xb, yb))
                else:
                    for tv in _tick_values(self.z_range):
                        if abs(tv - oz) < 1e-6:
                            continue
                        a = self.c2w(ox - 0.04 * (self.x_max - self.x_min), oy, tv)
                        b = self.c2w(ox + 0.04 * (self.x_max - self.x_min), oy, tv)
                        xa, ya, _, va = camera.project_point(a, rect)
                        xb, yb, _, vb = camera.project_point(b, rect)
                        if va and vb:
                            p.drawLine(QtCore.QPointF(xa, ya), QtCore.QPointF(xb, yb))

            if show_labels and lbl and u > 0.35:
                lbl_a = _clamp01((u - 0.35) / 0.65)
                lx = x1 + math.cos(ang) * 18.0
                ly = y1 + math.sin(ang) * 18.0
                if "\\" in lbl or "^" in lbl or "_" in lbl:
                    from annolid.services.explainer_latex import draw_latex

                    draw_latex(
                        p,
                        lx,
                        ly,
                        lbl,
                        font_size=20,
                        color=col,
                        alpha=lbl_a,
                        align="center",
                    )
                else:
                    lbl_font = make_font(pal.font_ui, 19, bold=True)
                    p.setFont(lbl_font)
                    p.setPen(qcol(col, lbl_a))
                    fm = QtGui.QFontMetricsF(lbl_font)
                    bw = max(56.0, float(fm.horizontalAdvance(lbl)) + 20.0)
                    bh = max(30.0, float(fm.height()) + 8.0)
                    bx = min(
                        max(float(rect.left()) + 4.0, lx - bw * 0.5),
                        float(rect.right()) - bw - 4.0,
                    )
                    by = min(
                        max(float(rect.top()) + 4.0, ly - bh * 0.5),
                        float(rect.bottom()) - bh - 4.0,
                    )
                    p.drawText(
                        QtCore.QRectF(bx, by, bw, bh),
                        int(QtCore.Qt.AlignCenter),
                        lbl,
                    )

        p.restore()


def _tick_values(rng: tuple[float, float, float]) -> list[float]:
    lo, hi, step = float(rng[0]), float(rng[1]), max(abs(float(rng[2])), 1e-4)
    if hi <= lo:
        return [lo]
    n = min(32, int(round((hi - lo) / step)) + 1)
    vals = [lo + i * step for i in range(n) if lo + i * step <= hi + 1e-6]
    return vals


# ---------------------------------------------------------------------------
# 4. Mesh Representation & Built-In 3D Solids + 3D Linear Transformations
# ---------------------------------------------------------------------------


@dataclass
class Mesh3D:
    """Indexed 3D polygon mesh (quads or triangles) in world coordinates."""

    vertices: Any  # (V, 3) float64 numpy array
    faces: Any  # (F, K) int64 numpy array (K=3 triangles or K=4 quads)
    scalars: Any = None  # optional (F,) or (V,) float64 array for colormap


def make_sphere_mesh(
    radius: float = 1.0,
    *,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    u_steps: int = 28,
    v_steps: int = 18,
) -> Mesh3D:
    """Create a UV sphere quad mesh."""
    import numpy as np

    nu = max(8, int(u_steps))
    nv = max(6, int(v_steps))
    u = np.linspace(0.0, 2.0 * math.pi, nu + 1)
    v = np.linspace(0.02, math.pi - 0.02, nv + 1)
    uu, vv = np.meshgrid(u, v)
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    r = float(radius)
    x = cx + r * np.sin(vv) * np.cos(uu)
    y = cy + r * np.sin(vv) * np.sin(uu)
    z = cz + r * np.cos(vv)
    return _grid_to_quad_mesh(x, y, z)


def make_torus_mesh(
    major_radius: float = 1.05,
    minor_radius: float = 0.38,
    *,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    u_steps: int = 32,
    v_steps: int = 18,
) -> Mesh3D:
    """Create a smooth 3D torus quad mesh."""
    import numpy as np

    nu = max(10, int(u_steps))
    nv = max(8, int(v_steps))
    u = np.linspace(0.0, 2.0 * math.pi, nu + 1)
    v = np.linspace(0.0, 2.0 * math.pi, nv + 1)
    uu, vv = np.meshgrid(u, v)
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    R = float(major_radius)
    r = float(minor_radius)
    x = cx + (R + r * np.cos(vv)) * np.cos(uu)
    y = cy + (R + r * np.cos(vv)) * np.sin(uu)
    z = cz + r * np.sin(vv)
    return _grid_to_quad_mesh(x, y, z)


def make_cylinder_mesh(
    radius: float = 0.75,
    height: float = 1.8,
    *,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    u_steps: int = 28,
    v_steps: int = 10,
) -> Mesh3D:
    """Create an open cylinder quad mesh aligned along ``+z``."""
    import numpy as np

    nu = max(8, int(u_steps))
    nv = max(2, int(v_steps))
    u = np.linspace(0.0, 2.0 * math.pi, nu + 1)
    v = np.linspace(-0.5 * float(height), 0.5 * float(height), nv + 1)
    uu, vv = np.meshgrid(u, v)
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    r = float(radius)
    x = cx + r * np.cos(uu)
    y = cy + r * np.sin(uu)
    z = cz + vv
    return _grid_to_quad_mesh(x, y, z)


def make_cone_mesh(
    radius: float = 0.85,
    height: float = 1.8,
    *,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    u_steps: int = 28,
    v_steps: int = 10,
) -> Mesh3D:
    """Create a cone quad mesh pointing along ``+z``."""
    import numpy as np

    nu = max(8, int(u_steps))
    nv = max(2, int(v_steps))
    u = np.linspace(0.0, 2.0 * math.pi, nu + 1)
    s = np.linspace(0.0, 1.0, nv + 1)
    uu, ss = np.meshgrid(u, s)
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    r_local = float(radius) * (1.0 - ss * 0.98)
    x = cx + r_local * np.cos(uu)
    y = cy + r_local * np.sin(uu)
    z = cz + (ss - 0.5) * float(height)
    return _grid_to_quad_mesh(x, y, z)


def make_cube_mesh(
    size: float = 1.4,
    *,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    subdivisions: int = 4,
) -> Mesh3D:
    """Create a subdivided 3D cube quad mesh (subdivisions give clean lighting & warping)."""
    import numpy as np

    n = max(1, int(subdivisions))
    half = float(size) * 0.5
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    grid = np.linspace(-half, half, n + 1)
    g1, g2 = np.meshgrid(grid, grid)
    ones = np.full_like(g1, half)

    face_grids = [
        (g1, g2, ones),  # +z
        (g2, g1, -ones),  # -z
        (ones, g1, g2),  # +x
        (-ones, g2, g1),  # -x
        (g2, ones, g1),  # +y
        (g1, -ones, g2),  # -y
    ]
    all_verts: list[Any] = []
    all_faces: list[Any] = []
    offset = 0
    for fx, fy, fz in face_grids:
        m = _grid_to_quad_mesh(fx + cx, fy + cy, fz + cz)
        all_verts.append(m.vertices)
        all_faces.append(m.faces + offset)
        offset += m.vertices.shape[0]
    verts = np.vstack(all_verts)
    faces = np.vstack(all_faces)
    return Mesh3D(vertices=verts, faces=faces, scalars=verts[:, 2].copy())


def transform_mesh_3d(
    mesh: Mesh3D,
    matrix_3x3: Sequence[Sequence[float]],
    *,
    t: float = 1.0,
) -> Mesh3D:
    """Apply an interpolated 3x3 linear transformation ``I -> M`` to ``mesh``."""
    import numpy as np

    M = np.asarray(matrix_3x3, dtype=np.float64)
    if M.shape != (3, 3):
        raise ValueError(f"Expected 3x3 matrix, got shape {M.shape}.")
    u = float(t)
    Mt = np.eye(3, dtype=np.float64) * (1.0 - u) + M * u
    new_verts = np.asarray(mesh.vertices, dtype=np.float64) @ Mt.T
    return Mesh3D(vertices=new_verts, faces=mesh.faces, scalars=mesh.scalars)


def _grid_to_quad_mesh(x: Any, y: Any, z: Any) -> Mesh3D:
    import numpy as np

    rows, cols = x.shape
    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    rr, cc = np.meshgrid(
        np.arange(rows - 1, dtype=np.int64),
        np.arange(cols - 1, dtype=np.int64),
        indexing="ij",
    )
    i00 = (rr * cols + cc).ravel()
    i01 = i00 + 1
    i11 = i00 + cols + 1
    i10 = i00 + cols
    faces = np.stack([i00, i01, i11, i10], axis=-1)
    return Mesh3D(vertices=verts, faces=faces, scalars=verts[:, 2].copy())


# ---------------------------------------------------------------------------
# 5. Core Shaded 3D Mesh & Parametric Surface Renderer
# ---------------------------------------------------------------------------


def draw_mesh_3d(
    p: Any,
    rect: Any,
    camera: Camera3D,
    mesh: Mesh3D,
    *,
    colormap: str = "3b1b_cyan_gold",
    alpha: float = 0.90,
    wireframe: bool = True,
    wireframe_color: str = "#070B12",
    wireframe_alpha: float = 0.28,
    wireframe_width: float = 0.85,
    backface_cull: bool = False,
    light_dir: tuple[float, float, float] = (0.48, -0.42, 0.77),
    ambient: float = 0.30,
    diffuse: float = 0.62,
    specular: float = 0.28,
    shininess: float = 24.0,
    progress: float = 1.0,
    reveal_axis: str = "radial",
) -> int:
    """Render a shaded 3D mesh via back-to-front Painter's Algorithm + Blinn-Phong lighting.

    Returns the number of polygons drawn (handy for tests and telemetry).
    """
    import numpy as np
    from qtpy import QtCore, QtGui

    u_prog = smooth(progress)
    if u_prog <= 0.005 or alpha <= 0.01:
        return 0

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if verts.size == 0 or faces.size == 0:
        return 0

    screen_xy, depth_cam, vis_v = camera.project_points(verts, rect)
    face_vis = np.all(vis_v[faces], axis=1)
    if not np.any(face_vis):
        return 0

    valid_idx = np.nonzero(face_vis)[0]
    f_valid = faces[valid_idx]
    fv_world = verts[f_valid]  # (F, K, 3)

    # Progressive reveal mask (sweep along x, z, or radially from centroid)
    if u_prog < 0.999:
        centers = fv_world.mean(axis=1)
        if reveal_axis == "x":
            metric = centers[:, 0]
        elif reveal_axis == "z":
            metric = centers[:, 2]
        else:
            c0 = verts.mean(axis=0)
            metric = np.linalg.norm(centers - c0[None, :], axis=1)
        m_lo = float(np.nanmin(metric))
        m_hi = float(np.nanmax(metric))
        if m_hi - m_lo > 1e-6:
            norm_m = (metric - m_lo) / (m_hi - m_lo)
            keep = norm_m <= u_prog + 1e-6
            if not np.any(keep):
                return 0
            valid_idx = valid_idx[keep]
            f_valid = f_valid[keep]
            fv_world = fv_world[keep]

    # Face normals via cross product of two edges
    e1 = fv_world[:, 1, :] - fv_world[:, 0, :]
    e2 = fv_world[:, -1, :] - fv_world[:, 0, :]
    normals = np.cross(e1, e2)
    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(n_len, 1e-8)

    eye, _r, _u, _fwd = camera.basis()
    centers = fv_world.mean(axis=1)
    view_vec = eye[None, :] - centers
    view_vec /= np.maximum(np.linalg.norm(view_vec, axis=1, keepdims=True), 1e-8)
    ndotv = np.sum(normals * view_vec, axis=1)

    if backface_cull:
        front = ndotv > -0.02
        if not np.any(front):
            return 0
        valid_idx = valid_idx[front]
        f_valid = f_valid[front]
        fv_world = fv_world[front]
        normals = normals[front]
        view_vec = view_vec[front]
        ndotv = ndotv[front]
    else:
        # Two-sided shading: flip back-facing normals toward viewer
        flip = np.where(ndotv < 0.0, -1.0, 1.0)[:, None]
        normals = normals * flip
        ndotv = np.abs(ndotv)

    # Blinn-Phong + rim highlight lighting
    ldir = np.asarray(light_dir, dtype=np.float64)
    ldir /= max(float(np.linalg.norm(ldir)), 1e-8)
    ndotl = np.clip(normals @ ldir, 0.0, 1.0)

    # Cool secondary fill light opposite key light
    fill_dir = np.array([-ldir[0] * 0.7, -ldir[1] * 0.7, 0.45], dtype=np.float64)
    fill_dir /= max(float(np.linalg.norm(fill_dir)), 1e-8)
    ndot_fill = np.clip(normals @ fill_dir, 0.0, 1.0)

    half_v = ldir[None, :] + view_vec
    half_v /= np.maximum(np.linalg.norm(half_v, axis=1, keepdims=True), 1e-8)
    spec = np.power(np.clip(np.sum(normals * half_v, axis=1), 0.0, 1.0), shininess)
    rim = np.power(np.clip(1.0 - ndotv, 0.0, 1.0), 2.4) * 0.16

    # Scalar color mapping
    if mesh.scalars is not None:
        sc_arr = np.asarray(mesh.scalars, dtype=np.float64)
        if sc_arr.shape[0] == verts.shape[0]:
            f_sc = sc_arr[f_valid].mean(axis=1)
        elif sc_arr.shape[0] == faces.shape[0]:
            f_sc = sc_arr[valid_idx]
        else:
            f_sc = fv_world[:, :, 2].mean(axis=1)
    else:
        f_sc = fv_world[:, :, 2].mean(axis=1)

    s_lo = float(np.nanmin(f_sc))
    s_hi = float(np.nanmax(f_sc))
    if s_hi - s_lo > 1e-6:
        s_norm = (f_sc - s_lo) / (s_hi - s_lo)
    else:
        s_norm = np.full_like(f_sc, 0.55)

    base_rgb = _sample_colormap_rgb(s_norm, colormap)  # (F, 3)
    shade = (float(ambient) + float(diffuse) * ndotl + 0.14 * ndot_fill)[:, None]
    lit_rgb = base_rgb * shade + (float(specular) * spec + rim)[:, None] * 255.0
    lit_rgb = np.clip(lit_rgb, 0.0, 255.0).astype(np.int32)

    # Back-to-front depth sort (largest camera depth drawn first)
    face_depths = depth_cam[f_valid].mean(axis=1)
    order = np.argsort(-face_depths)
    f_sorted = f_valid[order]
    rgb_sorted = lit_rgb[order]
    alpha_i = max(0, min(255, int(round(_clamp01(alpha) * 255.0))))

    p.save()
    p.setClipRect(rect, QtCore.Qt.IntersectClip)

    if wireframe and wireframe_alpha > 0.01:
        wr, wg, wb = _hex_to_rgb_tuple(wireframe_color)
        w_pen = QtGui.QPen(
            QtGui.QColor(
                wr,
                wg,
                wb,
                max(0, min(255, int(round(_clamp01(wireframe_alpha) * 255)))),
            ),
            float(wireframe_width),
            QtCore.Qt.SolidLine,
            QtCore.Qt.RoundCap,
            QtCore.Qt.RoundJoin,
        )
    else:
        w_pen = QtGui.QPen(QtCore.Qt.NoPen)

    p.setPen(w_pen)
    poly_xy = screen_xy[f_sorted]  # (F, K, 2)
    QPointF = QtCore.QPointF
    QPolygonF = QtGui.QPolygonF
    QColor = QtGui.QColor

    drawn = 0
    for idx in range(poly_xy.shape[0]):
        pts_2d = poly_xy[idx]
        if not np.all(np.isfinite(pts_2d)):
            continue
        r_c, g_c, b_c = (
            int(rgb_sorted[idx, 0]),
            int(rgb_sorted[idx, 1]),
            int(rgb_sorted[idx, 2]),
        )
        p.setBrush(QColor(r_c, g_c, b_c, alpha_i))
        poly = QPolygonF([QPointF(float(pt[0]), float(pt[1])) for pt in pts_2d])
        p.drawPolygon(poly)
        drawn += 1

    p.restore()
    return drawn


def _eval_surface_height(fn: Callable[[Any, Any], Any], xx: Any, yy: Any) -> Any:
    """Evaluate ``z = fn(x, y)`` cleanly whether ``fn`` is vectorized or scalar."""
    import numpy as np

    try:
        z = fn(xx, yy)
        za = np.asarray(z, dtype=np.float64)
        if za.shape == xx.shape:
            return za
    except Exception as exc:
        logger.debug(
            "Vectorized surface height evaluation failed; falling back to scalar loop: %s",
            exc,
        )
    out = np.empty_like(xx, dtype=np.float64)
    rows, cols = xx.shape
    for r in range(rows):
        for c in range(cols):
            try:
                val = float(fn(float(xx[r, c]), float(yy[r, c])))
            except Exception:
                val = float("nan")
            out[r, c] = val
    return out


def _eval_parametric_surface(
    fn: Callable[[Any, Any], tuple[Any, Any, Any]], uu: Any, vv: Any
) -> tuple[Any, Any, Any]:
    """Evaluate ``(x, y, z) = fn(u, v)`` whether vectorized or scalar."""
    import numpy as np

    try:
        res = fn(uu, vv)
        if isinstance(res, (tuple, list)) and len(res) == 3:
            xa = np.asarray(res[0], dtype=np.float64)
            ya = np.asarray(res[1], dtype=np.float64)
            za = np.asarray(res[2], dtype=np.float64)
            if xa.shape == uu.shape and ya.shape == uu.shape and za.shape == uu.shape:
                return xa, ya, za
    except Exception as exc:
        logger.debug(
            "Vectorized parametric surface evaluation failed; falling back to scalar loop: %s",
            exc,
        )
    rows, cols = uu.shape
    xa = np.empty_like(uu, dtype=np.float64)
    ya = np.empty_like(uu, dtype=np.float64)
    za = np.empty_like(uu, dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            try:
                vx, vy, vz = fn(float(uu[r, c]), float(vv[r, c]))
                xa[r, c], ya[r, c], za[r, c] = float(vx), float(vy), float(vz)
            except Exception:
                xa[r, c] = ya[r, c] = za[r, c] = float("nan")
    return xa, ya, za


def draw_surface_3d(
    p: Any,
    rect: Any,
    camera: Camera3D,
    axes: ThreeDAxes | None = None,
    *,
    height_fn: Callable[[Any, Any], Any] | None = None,
    parametric_fn: Callable[[Any, Any], tuple[Any, Any, Any]] | None = None,
    morph_height_fn: Callable[[Any, Any], Any] | None = None,
    morph_t: float = 0.0,
    u_range: tuple[float, float] = (-2.5, 2.5),
    v_range: tuple[float, float] = (-2.5, 2.5),
    u_steps: int = 28,
    v_steps: int = 28,
    colormap: str = "3b1b_cyan_gold",
    alpha: float = 0.88,
    wireframe: bool = True,
    wireframe_alpha: float = 0.26,
    progress: float = 1.0,
    reveal_axis: str = "radial",
    highlight_u: float | None = None,
    highlight_v: float | None = None,
    highlight_color: str = "#F7D060",
) -> int:
    """Manim ``Surface`` analogue for heightfields ``z = f(x, y)`` or parametric ``r(u, v)``.

    Supports optional smooth morphing from ``height_fn`` to ``morph_height_fn``
    driven by ``morph_t`` (e.g., from a :class:`ValueTracker`), plus optional
    glowing constant-u or constant-v slice curves for partial derivatives.
    """
    import numpy as np

    if height_fn is None and parametric_fn is None:
        raise ValueError(
            "Provide either height_fn or parametric_fn to draw_surface_3d."
        )

    nu = max(4, int(u_steps))
    nv = max(4, int(v_steps))
    u0, u1 = (
        (axes.x_min, axes.x_max)
        if (axes is not None and height_fn is not None and u_range == (-2.5, 2.5))
        else (float(u_range[0]), float(u_range[1]))
    )
    v0, v1 = (
        (axes.y_min, axes.y_max)
        if (axes is not None and height_fn is not None and v_range == (-2.5, 2.5))
        else (float(v_range[0]), float(v_range[1]))
    )

    us = np.linspace(u0, u1, nu + 1)
    vs = np.linspace(v0, v1, nv + 1)
    uu, vv = np.meshgrid(us, vs)

    if height_fn is not None:
        zz = _eval_surface_height(height_fn, uu, vv)
        if morph_height_fn is not None and abs(float(morph_t)) > 1e-5:
            zz2 = _eval_surface_height(morph_height_fn, uu, vv)
            mt = _clamp01(morph_t)
            zz = zz * (1.0 - mt) + zz2 * mt
        xx, yy = uu, vv
    else:
        assert parametric_fn is not None
        xx, yy, zz = _eval_parametric_surface(parametric_fn, uu, vv)

    # Clamp NaNs/infs smoothly out of mesh faces
    finite_mask = np.isfinite(xx) & np.isfinite(yy) & np.isfinite(zz)
    if not np.any(finite_mask):
        return 0
    z_clean = np.where(finite_mask, zz, float(np.nanmedian(zz[finite_mask])))
    x_clean = np.where(finite_mask, xx, 0.0)
    y_clean = np.where(finite_mask, yy, 0.0)

    if axes is not None:
        world = axes.coords_to_world_array(x_clean, y_clean, z_clean)
        wx, wy, wz = world[:, :, 0], world[:, :, 1], world[:, :, 2]
    else:
        wx, wy, wz = x_clean, y_clean, z_clean

    mesh = _grid_to_quad_mesh(wx, wy, wz)
    # Filter faces where any corner was non-finite
    flat_fin = finite_mask.ravel()
    good_faces = np.all(flat_fin[mesh.faces], axis=1)
    mesh.faces = mesh.faces[good_faces]
    mesh.scalars = z_clean.ravel()

    drawn = draw_mesh_3d(
        p,
        rect,
        camera,
        mesh,
        colormap=colormap,
        alpha=alpha,
        wireframe=wireframe,
        wireframe_alpha=wireframe_alpha,
        progress=progress,
        reveal_axis=reveal_axis,
    )

    # Optional glowing partial-derivative slice curve along fixed u or v
    if progress > 0.25 and (highlight_u is not None or highlight_v is not None):
        if highlight_v is not None and height_fn is not None:
            y_const = float(highlight_v)
            draw_parametric_curve_3d(
                p,
                rect,
                camera,
                lambda s: (s, y_const, float(height_fn(s, y_const))),
                t_range=(u0, u1),
                axes=axes,
                steps=max(48, nu * 2),
                color=highlight_color,
                width=4.0,
                glow=True,
                progress=progress,
            )
        if highlight_u is not None and height_fn is not None:
            x_const = float(highlight_u)
            draw_parametric_curve_3d(
                p,
                rect,
                camera,
                lambda s: (x_const, s, float(height_fn(x_const, s))),
                t_range=(v0, v1),
                axes=axes,
                steps=max(48, nv * 2),
                color=highlight_color,
                width=4.0,
                glow=True,
                progress=progress,
            )

    return drawn


# ---------------------------------------------------------------------------
# 6. 3D Parametric Space Curves, Vectors, Vector Fields & Billboard LaTeX
# ---------------------------------------------------------------------------


def draw_parametric_curve_3d(
    p: Any,
    rect: Any,
    camera: Camera3D,
    curve_fn: Callable[[float], tuple[float, float, float]],
    *,
    t_range: tuple[float, float] = (0.0, 2.0 * math.pi),
    axes: ThreeDAxes | None = None,
    steps: int = 120,
    color: str = "#58C4DD",
    color_end: str | None = None,
    width: float = 3.6,
    glow: bool = True,
    progress: float = 1.0,
    show_tracer: bool = False,
    tracer_color: str = "#F7D060",
    show_tangent: bool = False,
    tangent_scale: float = 0.55,
    project_xy: bool = False,
    project_xz: bool = False,
    project_yz: bool = False,
    shadow_alpha: float = 0.34,
    alpha: float = 1.0,
) -> int:
    """Manim ``ParametricFunction`` in 3D with depth-sorted glow, tracer, tangent, and plane shadows."""
    import numpy as np
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import qcol

    u = smooth(progress)
    if u <= 0.005 or alpha <= 0.01:
        return 0

    n = max(8, int(steps))
    t0, t1 = float(t_range[0]), float(t_range[1])
    t_hi = lerp(t0, t1, u)
    ts = np.linspace(t0, t_hi, max(2, int(round(n * u)) + 1))

    raw_pts = np.empty((len(ts), 3), dtype=np.float64)
    for i, tv in enumerate(ts):
        try:
            vx, vy, vz = curve_fn(float(tv))
            raw_pts[i] = (float(vx), float(vy), float(vz))
        except Exception:
            raw_pts[i] = (float("nan"), float("nan"), float("nan"))

    if axes is not None:
        world = axes.coords_to_world_array(raw_pts[:, 0], raw_pts[:, 1], raw_pts[:, 2])
    else:
        world = raw_pts

    # Optional crisp orthogonal projection shadows onto coordinate walls/floor
    if (project_xy or project_xz or project_yz) and shadow_alpha > 0.01:
        p.save()
        p.setClipRect(rect, QtCore.Qt.IntersectClip)
        s_pen = QtGui.QPen(
            qcol(color, _clamp01(alpha * shadow_alpha)),
            max(1.2, float(width) * 0.52),
            QtCore.Qt.SolidLine,
            QtCore.Qt.RoundCap,
        )
        p.setPen(s_pen)
        z_floor = (
            -0.5 * axes.z_length if axes is not None else float(np.nanmin(world[:, 2]))
        )
        y_wall = (
            0.5 * axes.y_length if axes is not None else float(np.nanmax(world[:, 1]))
        )
        x_wall = (
            -0.5 * axes.x_length if axes is not None else float(np.nanmin(world[:, 0]))
        )
        shadow_planes: list[Any] = []
        if project_xy:
            sh = world.copy()
            sh[:, 2] = z_floor
            shadow_planes.append(sh)
        if project_xz:
            sh = world.copy()
            sh[:, 1] = y_wall
            shadow_planes.append(sh)
        if project_yz:
            sh = world.copy()
            sh[:, 0] = x_wall
            shadow_planes.append(sh)
        for sh_pts in shadow_planes:
            sh_xy, _, sh_vis = camera.project_points(sh_pts, rect)
            path = QtGui.QPainterPath()
            started = False
            for idx_s in range(len(sh_pts)):
                if not bool(sh_vis[idx_s]):
                    started = False
                    continue
                pt_s = QtCore.QPointF(float(sh_xy[idx_s, 0]), float(sh_xy[idx_s, 1]))
                if not started:
                    path.moveTo(pt_s)
                    started = True
                else:
                    path.lineTo(pt_s)
            p.drawPath(path)
        p.restore()

    screen_xy, depth_cam, vis = camera.project_points(world, rect)
    seg_valid = vis[:-1] & vis[1:]
    if not np.any(seg_valid):
        return 0

    seg_idx = np.nonzero(seg_valid)[0]
    seg_depth = 0.5 * (depth_cam[seg_idx] + depth_cam[seg_idx + 1])
    d_min = float(np.min(seg_depth))
    d_max = float(np.max(seg_depth))
    d_span = max(d_max - d_min, 1e-4)

    order = np.argsort(-seg_depth)  # farthest first
    r0, g0, b0 = _hex_to_rgb_tuple(color)
    r1, g1, b1 = _hex_to_rgb_tuple(color_end or color)

    p.save()
    p.setClipRect(rect, QtCore.Qt.IntersectClip)

    drawn = 0
    total_segs = max(1, len(ts) - 1)
    for k in order:
        i = int(seg_idx[k])
        p0 = QtCore.QPointF(float(screen_xy[i, 0]), float(screen_xy[i, 1]))
        p1 = QtCore.QPointF(float(screen_xy[i + 1, 0]), float(screen_xy[i + 1, 1]))
        frac = float(i) / float(total_segs)
        # Nearer segments slightly brighter & thicker for depth cue
        nearness = 1.0 - _clamp01((float(seg_depth[k]) - d_min) / d_span)
        depth_a = _clamp01(alpha * (0.58 + 0.42 * nearness))
        rc = int(round(lerp(r0, r1, frac)))
        gc = int(round(lerp(g0, g1, frac)))
        bc = int(round(lerp(b0, b1, frac)))
        w_eff = float(width) * (0.82 + 0.32 * nearness)

        if glow:
            p.setPen(
                QtGui.QPen(
                    QtGui.QColor(rc, gc, bc, int(round(depth_a * 64))),
                    w_eff * 2.5,
                    QtCore.Qt.SolidLine,
                    QtCore.Qt.RoundCap,
                )
            )
            p.drawLine(p0, p1)

        p.setPen(
            QtGui.QPen(
                QtGui.QColor(rc, gc, bc, int(round(depth_a * 245))),
                w_eff,
                QtCore.Qt.SolidLine,
                QtCore.Qt.RoundCap,
            )
        )
        p.drawLine(p0, p1)
        drawn += 1

    # Optional tracer glowing sphere & tangent vector at tip
    if (show_tracer or show_tangent) and len(world) >= 2 and bool(vis[-1]):
        tip_xy = screen_xy[-1]
        if show_tangent:
            dvec = world[-1] - world[-2]
            dn = float(np.linalg.norm(dvec))
            if dn > 1e-6:
                dvec = (dvec / dn) * float(tangent_scale)
                draw_vector_3d(
                    p,
                    rect,
                    camera,
                    tuple(world[-1]),
                    tuple(world[-1] + dvec),
                    color=tracer_color,
                    width=3.2,
                    alpha=alpha,
                )
        if show_tracer:
            tx, ty = float(tip_xy[0]), float(tip_xy[1])
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(qcol(tracer_color, 0.30 * alpha))
            p.drawEllipse(QtCore.QPointF(tx, ty), 13.0, 13.0)
            p.setPen(QtGui.QPen(QtGui.QColor("#070B12"), 1.6))
            p.setBrush(qcol(tracer_color, 0.96 * alpha))
            p.drawEllipse(QtCore.QPointF(tx, ty), 6.2, 6.2)

    p.restore()
    return drawn


def draw_vector_3d(
    p: Any,
    rect: Any,
    camera: Camera3D,
    start_xyz: Sequence[float],
    end_xyz: Sequence[float],
    *,
    axes: ThreeDAxes | None = None,
    color: str = "#F7D060",
    width: float = 3.2,
    head_px: float = 12.0,
    progress: float = 1.0,
    alpha: float = 1.0,
    label_tex: str = "",
) -> bool:
    """Draw a crisp 3D arrow from ``start_xyz`` to ``end_xyz`` with optional LaTeX label."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import qcol

    u = smooth(progress)
    if u <= 0.01 or alpha <= 0.01:
        return False

    s_pt = (
        axes.c2w(start_xyz[0], start_xyz[1], start_xyz[2])
        if axes is not None
        else (float(start_xyz[0]), float(start_xyz[1]), float(start_xyz[2]))
    )
    e_full = (
        axes.c2w(end_xyz[0], end_xyz[1], end_xyz[2])
        if axes is not None
        else (float(end_xyz[0]), float(end_xyz[1]), float(end_xyz[2]))
    )
    e_pt = (
        lerp(s_pt[0], e_full[0], u),
        lerp(s_pt[1], e_full[1], u),
        lerp(s_pt[2], e_full[2], u),
    )

    x0, y0, _d0, v0 = camera.project_point(s_pt, rect)
    x1, y1, _d1, v1 = camera.project_point(e_pt, rect)
    if not (v0 and v1):
        return False
    seg_len = math.hypot(x1 - x0, y1 - y0)
    if seg_len < 1.5:
        return False

    p.save()
    p.setClipRect(rect, QtCore.Qt.IntersectClip)
    # Subtle glow
    p.setPen(
        QtGui.QPen(
            qcol(color, 0.25 * alpha),
            float(width) * 2.4,
            QtCore.Qt.SolidLine,
            QtCore.Qt.RoundCap,
        )
    )
    p.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(x1, y1))

    p.setPen(
        QtGui.QPen(
            qcol(color, 0.95 * alpha),
            float(width),
            QtCore.Qt.SolidLine,
            QtCore.Qt.RoundCap,
        )
    )
    p.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(x1, y1))

    ang = math.atan2(y1 - y0, x1 - x0)
    h = min(float(head_px), max(5.0, seg_len * 0.34))
    tip = QtCore.QPointF(x1, y1)
    lp = QtCore.QPointF(x1 - h * math.cos(ang - 0.44), y1 - h * math.sin(ang - 0.44))
    rp = QtCore.QPointF(x1 - h * math.cos(ang + 0.44), y1 - h * math.sin(ang + 0.44))
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(qcol(color, 0.96 * alpha))
    p.drawPolygon(QtGui.QPolygonF([tip, lp, rp]))
    p.restore()

    if label_tex and u > 0.35:
        lbl_a = _clamp01((u - 0.35) / 0.65) * alpha
        lx = x1 + math.cos(ang) * 20.0
        ly = y1 + math.sin(ang) * 20.0
        from annolid.services.explainer_latex import draw_latex

        draw_latex(
            p,
            lx,
            ly,
            label_tex,
            font_size=20,
            color=color,
            alpha=lbl_a,
            align="center",
        )
    return True


def draw_vector_field_3d(
    p: Any,
    rect: Any,
    camera: Camera3D,
    axes: ThreeDAxes,
    field_fn: Callable[[float, float, float], tuple[float, float, float]],
    *,
    grid_n: tuple[int, int, int] = (5, 5, 4),
    arrow_world_scale: float = 0.36,
    mag_scale: float = 2.0,
    colormap: str = "3b1b_cyan_gold",
    progress: float = 1.0,
    alpha: float = 0.92,
) -> int:
    """Render a depth-sorted 3D vector field (divergence, curl, gravity, EM flux)."""
    import numpy as np
    from qtpy import QtCore, QtGui

    u_all = smooth(progress)
    if u_all <= 0.01 or alpha <= 0.01:
        return 0

    nx, ny, nz = (
        max(2, int(grid_n[0])),
        max(2, int(grid_n[1])),
        max(2, int(grid_n[2])),
    )
    xs = np.linspace(axes.x_min, axes.x_max, nx)
    ys = np.linspace(axes.y_min, axes.y_max, ny)
    zs = np.linspace(axes.z_min, axes.z_max, nz)

    starts: list[tuple[float, float, float]] = []
    ends: list[tuple[float, float, float]] = []
    mags: list[float] = []

    for xv in xs:
        for yv in ys:
            for zv in zs:
                try:
                    fx, fy, fz = field_fn(float(xv), float(yv), float(zv))
                except Exception:
                    continue
                if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz)):
                    continue
                mag = math.sqrt(fx * fx + fy * fy + fz * fz)
                if mag < 1e-5:
                    continue
                norm_m = math.tanh(mag / max(float(mag_scale), 1e-4))
                scale = float(arrow_world_scale) * (0.35 + 0.65 * norm_m) * u_all
                ux, uy, uz = fx / mag, fy / mag, fz / mag
                w0 = axes.c2w(float(xv), float(yv), float(zv))
                w1 = (w0[0] + ux * scale, w0[1] + uy * scale, w0[2] + uz * scale)
                starts.append(w0)
                ends.append(w1)
                mags.append(norm_m)

    if not starts:
        return 0

    s_arr = np.asarray(starts, dtype=np.float64)
    e_arr = np.asarray(ends, dtype=np.float64)
    m_arr = np.asarray(mags, dtype=np.float64)

    xy0, d0, v0 = camera.project_points(s_arr, rect)
    xy1, d1, v1 = camera.project_points(e_arr, rect)
    vis = v0 & v1
    if not np.any(vis):
        return 0

    idx = np.nonzero(vis)[0]
    depths = 0.5 * (d0[idx] + d1[idx])
    d_lo, d_hi = float(np.min(depths)), float(np.max(depths))
    d_span = max(d_hi - d_lo, 1e-4)
    order = np.argsort(-depths)
    rgb = _sample_colormap_rgb(m_arr[idx], colormap).astype(np.int32)

    p.save()
    p.setClipRect(rect, QtCore.Qt.IntersectClip)
    drawn = 0
    for k in order:
        i = int(idx[k])
        x0, y0 = float(xy0[i, 0]), float(xy0[i, 1])
        x1, y1 = float(xy1[i, 0]), float(xy1[i, 1])
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 2.0:
            continue
        near = 1.0 - _clamp01((float(depths[k]) - d_lo) / d_span)
        a_i = max(
            18,
            min(255, int(round(_clamp01(alpha * (0.42 + 0.58 * near)) * 255.0))),
        )
        col = QtGui.QColor(int(rgb[k, 0]), int(rgb[k, 1]), int(rgb[k, 2]), a_i)
        p.setPen(
            QtGui.QPen(
                col,
                1.8 + 1.1 * float(m_arr[i]),
                QtCore.Qt.SolidLine,
                QtCore.Qt.RoundCap,
            )
        )
        p.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(x1, y1))

        ang = math.atan2(y1 - y0, x1 - x0)
        head = min(9.0, max(4.5, seg_len * 0.32))
        tip = QtCore.QPointF(x1, y1)
        lp = QtCore.QPointF(
            x1 - head * math.cos(ang - 0.48), y1 - head * math.sin(ang - 0.48)
        )
        rp = QtCore.QPointF(
            x1 - head * math.cos(ang + 0.48), y1 - head * math.sin(ang + 0.48)
        )
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(col)
        p.drawPolygon(QtGui.QPolygonF([tip, lp, rp]))
        drawn += 1

    p.restore()
    return drawn


def draw_point_3d(
    p: Any,
    rect: Any,
    camera: Camera3D,
    point_xyz: Sequence[float],
    *,
    axes: ThreeDAxes | None = None,
    radius_px: float = 6.5,
    color: str = "#F7D060",
    glow: bool = True,
    alpha: float = 1.0,
) -> tuple[float, float] | None:
    """Draw a glowing 3D point marker and return its projected ``(x, y)`` if visible."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import qcol

    if alpha <= 0.01:
        return None
    w = (
        axes.c2w(point_xyz[0], point_xyz[1], point_xyz[2])
        if axes is not None
        else (float(point_xyz[0]), float(point_xyz[1]), float(point_xyz[2]))
    )
    sx, sy, _depth, vis = camera.project_point(w, rect)
    if not vis:
        return None

    p.save()
    p.setClipRect(rect, QtCore.Qt.IntersectClip)
    r = max(2.0, float(radius_px))
    if glow:
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(color, 0.30 * alpha))
        p.drawEllipse(QtCore.QPointF(sx, sy), r * 2.1, r * 2.1)
    p.setPen(QtGui.QPen(QtGui.QColor("#070B12"), 1.5))
    p.setBrush(qcol(color, 0.96 * alpha))
    p.drawEllipse(QtCore.QPointF(sx, sy), r, r)
    p.restore()
    return (sx, sy)


def draw_billboard_latex_3d(
    p: Any,
    rect: Any,
    camera: Camera3D,
    point_xyz: Sequence[float],
    tex: str,
    *,
    axes: ThreeDAxes | None = None,
    offset_px: tuple[float, float] = (0.0, -24.0),
    font_size: int = 20,
    color: str = "#F8FAFC",
    pill_bg: str | None = "#0D1526",
    pill_border: str | None = None,
    alpha: float = 1.0,
) -> bool:
    """Anchor a crisp STIX LaTeX callout directly onto a 3D world coordinate."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_latex import draw_latex, render_latex_qimage
    from annolid.services.explainer_video_board import qcol

    if alpha <= 0.01 or not str(tex or "").strip():
        return False
    w = (
        axes.c2w(point_xyz[0], point_xyz[1], point_xyz[2])
        if axes is not None
        else (float(point_xyz[0]), float(point_xyz[1]), float(point_xyz[2]))
    )
    sx, sy, _depth, vis = camera.project_point(w, rect)
    if not vis:
        return False

    cx = sx + float(offset_px[0])
    cy = sy + float(offset_px[1])
    img = render_latex_qimage(tex, font_size=font_size, color=color)
    scale = 0.60
    iw, ih = float(img.width()) * scale, float(img.height()) * scale
    pad_x, pad_y = 12.0, 6.0

    # Keep pill comfortably inside viewport
    rx = float(rect.x())
    ry = float(rect.y())
    rw = float(rect.width())
    rh = float(rect.height())
    half_w = iw * 0.5 + pad_x
    half_h = ih * 0.5 + pad_y
    cx = max(rx + half_w + 6.0, min(rx + rw - half_w - 6.0, cx))
    cy = max(ry + half_h + 6.0, min(ry + rh - half_h - 6.0, cy))

    p.save()
    p.setClipRect(rect, QtCore.Qt.IntersectClip)
    if pill_bg:
        box = QtCore.QRectF(cx - half_w, cy - half_h, half_w * 2.0, half_h * 2.0)
        p.setBrush(qcol(pill_bg, 0.86 * alpha))
        p.setPen(QtGui.QPen(qcol(pill_border or color, 0.65 * alpha), 1.4))
        p.drawRoundedRect(box, 10.0, 10.0)
    draw_latex(
        p,
        cx,
        cy,
        tex,
        font_size=font_size,
        color=color,
        alpha=alpha,
        align="center",
        scale=scale,
    )
    p.restore()
    return True


def draw_plane_3d(
    p: Any,
    rect: Any,
    camera: Camera3D,
    *,
    axes: ThreeDAxes | None = None,
    z_const: float | None = None,
    corners: Sequence[Sequence[float]] | None = None,
    color: str = "#F7D060",
    fill_alpha: float = 0.16,
    border_alpha: float = 0.72,
    border_width: float = 2.0,
    grid_lines: int = 0,
    alpha: float = 1.0,
) -> bool:
    """Draw a translucent 3D cutting plane (e.g., Fermi energy slice, tangent/zone wall)."""
    import numpy as np
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import qcol

    if alpha <= 0.01:
        return False

    if corners is not None and len(corners) >= 3:
        raw = np.asarray(corners, dtype=np.float64)
        world = (
            axes.coords_to_world_array(raw[:, 0], raw[:, 1], raw[:, 2])
            if axes is not None
            else raw
        )
    else:
        z_val = 0.0 if z_const is None else float(z_const)
        if axes is not None:
            raw = np.array(
                [
                    [axes.x_min, axes.y_min, z_val],
                    [axes.x_max, axes.y_min, z_val],
                    [axes.x_max, axes.y_max, z_val],
                    [axes.x_min, axes.y_max, z_val],
                ],
                dtype=np.float64,
            )
            world = axes.coords_to_world_array(raw[:, 0], raw[:, 1], raw[:, 2])
        else:
            world = np.array(
                [
                    [-1.5, -1.5, z_val],
                    [1.5, -1.5, z_val],
                    [1.5, 1.5, z_val],
                    [-1.5, 1.5, z_val],
                ],
                dtype=np.float64,
            )

    xy, _, vis = camera.project_points(world, rect)
    if not np.all(vis):
        return False

    p.save()
    p.setClipRect(rect, QtCore.Qt.IntersectClip)
    poly = QtGui.QPolygonF([QtCore.QPointF(float(pt[0]), float(pt[1])) for pt in xy])
    p.setBrush(qcol(color, _clamp01(fill_alpha * alpha)))
    p.setPen(
        QtGui.QPen(
            qcol(color, _clamp01(border_alpha * alpha)),
            float(border_width),
            QtCore.Qt.SolidLine,
            QtCore.Qt.RoundCap,
            QtCore.Qt.RoundJoin,
        )
    )
    p.drawPolygon(poly)

    if grid_lines > 0 and len(world) == 4:
        p.setPen(QtGui.QPen(qcol(color, _clamp01(border_alpha * 0.35 * alpha)), 1.0))
        n = int(grid_lines)
        for i in range(1, n):
            u = float(i) / float(n)
            a0 = world[0] * (1.0 - u) + world[1] * u
            a1 = world[3] * (1.0 - u) + world[2] * u
            b0 = world[0] * (1.0 - u) + world[3] * u
            b1 = world[1] * (1.0 - u) + world[2] * u
            gxy, _, gvis = camera.project_points(np.array([a0, a1, b0, b1]), rect)
            if bool(gvis[0] and gvis[1]):
                p.drawLine(
                    QtCore.QPointF(float(gxy[0, 0]), float(gxy[0, 1])),
                    QtCore.QPointF(float(gxy[1, 0]), float(gxy[1, 1])),
                )
            if bool(gvis[2] and gvis[3]):
                p.drawLine(
                    QtCore.QPointF(float(gxy[2, 0]), float(gxy[2, 1])),
                    QtCore.QPointF(float(gxy[3, 0]), float(gxy[3, 1])),
                )
    p.restore()
    return True


def draw_spheres_3d(
    p: Any,
    rect: Any,
    camera: Camera3D,
    centers: Sequence[Sequence[float]],
    *,
    axes: ThreeDAxes | None = None,
    radii: float | Sequence[float] = 11.0,
    colors: str | Sequence[str] = "#F7D060",
    bonds: Sequence[tuple[int, int]] = (),
    bond_color: str = "#58C4DD",
    bond_alpha: float = 0.42,
    bond_width: float = 2.0,
    progress: float = 1.0,
    alpha: float = 1.0,
) -> int:
    """Render depth-sorted specular 3D spheres & optional bonds (lattices, molecules, 3D graphs)."""
    import numpy as np
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_board import qcol

    u = smooth(progress)
    if u <= 0.01 or alpha <= 0.01 or not centers:
        return 0

    raw = np.asarray(centers, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError("centers must have shape (N, 3).")
    world = (
        axes.coords_to_world_array(raw[:, 0], raw[:, 1], raw[:, 2])
        if axes is not None
        else raw
    )
    n_pts = world.shape[0]
    xy, depths, vis = camera.project_points(world, rect)
    if not np.any(vis):
        return 0

    if isinstance(radii, (int, float)):
        r_arr = np.full(n_pts, float(radii), dtype=np.float64)
    else:
        r_arr = np.asarray(radii, dtype=np.float64)
    if isinstance(colors, str):
        c_list = [colors] * n_pts
    else:
        c_list = [str(c) for c in colors]

    # Collect render primitives (bonds + spheres) and sort back-to-front by depth
    items: list[tuple[float, int, Any]] = []
    for pair in bonds:
        i, j = int(pair[0]), int(pair[1])
        if 0 <= i < n_pts and 0 <= j < n_pts and bool(vis[i] and vis[j]):
            d_mid = 0.5 * (float(depths[i]) + float(depths[j]))
            items.append((d_mid + 0.02, 0, (i, j)))
    for i in range(n_pts):
        if bool(vis[i]):
            items.append((float(depths[i]), 1, i))

    items.sort(key=lambda rec: rec[0], reverse=True)
    d_valid = depths[vis]
    d_lo, d_hi = float(np.min(d_valid)), float(np.max(d_valid))
    d_span = max(d_hi - d_lo, 1e-4)
    ref_dist = max(1.0, float(camera.distance))

    p.save()
    p.setClipRect(rect, QtCore.Qt.IntersectClip)
    drawn_spheres = 0

    for d_val, kind, payload in items:
        near = 1.0 - _clamp01((d_val - d_lo) / d_span)
        if kind == 0:
            i, j = payload
            a_b = _clamp01(alpha * bond_alpha * u * (0.45 + 0.55 * near))
            p.setPen(
                QtGui.QPen(
                    qcol(bond_color, a_b),
                    float(bond_width) * (0.75 + 0.35 * near),
                    QtCore.Qt.SolidLine,
                    QtCore.Qt.RoundCap,
                )
            )
            p.drawLine(
                QtCore.QPointF(float(xy[i, 0]), float(xy[i, 1])),
                QtCore.QPointF(float(xy[j, 0]), float(xy[j, 1])),
            )
        else:
            idx = int(payload)
            sx, sy = float(xy[idx, 0]), float(xy[idx, 1])
            persp = (
                1.0
                if camera.orthographic
                else max(0.55, min(1.65, ref_dist / max(d_val, 0.5)))
            )
            rad = max(2.2, float(r_arr[idx]) * persp * u)
            col_hex = c_list[idx]
            rc, gc, bc = _hex_to_rgb_tuple(col_hex)
            a_eff = _clamp01(alpha * (0.62 + 0.38 * near))

            # Subtle outer halo
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(rc, gc, bc, int(round(48 * a_eff))))
            p.drawEllipse(QtCore.QPointF(sx, sy), rad * 1.55, rad * 1.55)

            # 3D radial specular sphere gradient
            grad = QtGui.QRadialGradient(sx - rad * 0.32, sy - rad * 0.34, rad * 1.28)
            hi_r = min(255, int(rc + (255 - rc) * 0.72))
            hi_g = min(255, int(gc + (255 - gc) * 0.72))
            hi_b = min(255, int(bc + (255 - bc) * 0.72))
            lo_r, lo_g, lo_b = int(rc * 0.32), int(gc * 0.32), int(bc * 0.38)
            a_i = int(round(250 * a_eff))
            grad.setColorAt(0.0, QtGui.QColor(hi_r, hi_g, hi_b, a_i))
            grad.setColorAt(0.42, QtGui.QColor(rc, gc, bc, a_i))
            grad.setColorAt(1.0, QtGui.QColor(lo_r, lo_g, lo_b, a_i))
            p.setBrush(grad)
            p.setPen(QtGui.QPen(QtGui.QColor(7, 11, 18, int(round(160 * a_eff))), 1.0))
            p.drawEllipse(QtCore.QPointF(sx, sy), rad, rad)
            drawn_spheres += 1

    p.restore()
    return drawn_spheres


__all__ = [
    "COLORMAPS_3D",
    "Camera3D",
    "Camera3DKeyframe",
    "Camera3DTrack",
    "Mesh3D",
    "ThreeDAxes",
    "draw_billboard_latex_3d",
    "draw_mesh_3d",
    "draw_parametric_curve_3d",
    "draw_plane_3d",
    "draw_point_3d",
    "draw_spheres_3d",
    "draw_surface_3d",
    "draw_vector_3d",
    "draw_vector_field_3d",
    "make_cone_mesh",
    "make_cube_mesh",
    "make_cylinder_mesh",
    "make_sphere_mesh",
    "make_torus_mesh",
    "transform_mesh_3d",
]
