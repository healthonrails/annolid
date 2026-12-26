"""Tests for Annolid's dual-tier 3D explainer animation stack.

Covers:
1. Lean-install / zero eager heavy imports & 4-layer boundary isolation
2. Tier-1 native NumPy+Qt 3D engine (Camera3D, Camera3DTrack, ThreeDAxes,
   draw_surface_3d, draw_parametric_curve_3d, draw_vector_3d,
   draw_vector_field_3d, Mesh3D primitives, transform_mesh_3d,
   draw_billboard_latex_3d)
3. Safe multi-variable AST math evaluator (compile_safe_math_expr_nd)
4. Declarative ``scene_3d`` storyboard validation, sandboxing & frame render
5. Tier-2 offline bundled Three.js PBR bridge (builders, harness HTML,
   asset discovery, hash caching, and model path boundary checks)
6. Headless Desktop Explainer Video Studio live preview of ``scene_3d``
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from annolid.domain.explainer_video import (
    ExplainerStoryboardSpec,
    SUPPORTED_EXPLAINER_TEMPLATES,
    StoryboardBeatSpec,
    StoryboardSceneSpec,
    collect_explainer_referenced_paths,
    compile_safe_math_expr_nd,
    validate_explainer_storyboard,
)
from annolid.services import explainer_motion_3d as m3d
from annolid.services import explainer_threejs_3d as t3d
from annolid.services import explainer_video_kit as kit
from annolid.services.explainer_storyboard import render_storyboard_frame_qimage


# ---------------------------------------------------------------------------
# 1. Import Hygiene & Layer Boundary Isolation
# ---------------------------------------------------------------------------


def test_explainer_3d_modules_have_zero_eager_heavy_or_gui_imports() -> None:
    """All explainer & 3D service modules must import cleanly without optional
    extras and without importing ``annolid.gui``."""
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
            "numpy", "qtpy", "PySide6", "matplotlib", "scipy",
            "playwright", "cv2", "torch", "pandas", "yaml",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".", 1)[0]
                if root in BLOCKED or fullname == "annolid.gui" or fullname.startswith("annolid.gui."):
                    raise ModuleNotFoundError(f"Blocked import: {fullname}", name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())

        for mod in (
            "annolid.domain.explainer_video",
            "annolid.services.explainer_motion_3d",
            "annolid.services.explainer_threejs_3d",
            "annolid.services.explainer_motion",
            "annolid.services.explainer_video_kit",
            "annolid.services.explainer_storyboard",
            "annolid.services.explainer_video_cli",
        ):
            importlib.import_module(mod)
        print("EXPLAINER_3D_IMPORT_OK")
        """
    )
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["ANNOLID_DISABLE_BOT_AUTOSTART"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "EXPLAINER_3D_IMPORT_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Camera3D, Camera3DTrack & ThreeDAxes Geometry
# ---------------------------------------------------------------------------


def test_camera_3d_projection_depth_ordering_and_orbit_track() -> None:
    kit.ensure_offscreen_qt_app()
    from qtpy import QtCore

    rect = QtCore.QRectF(100.0, 100.0, 1000.0, 600.0)
    cam = m3d.Camera3D(phi_deg=60.0, theta_deg=0.0, distance=6.0, fov_deg=40.0)

    # Eye lies on +x/+z side; +x point should be nearer (smaller depth) than -x point
    _, _, d_near, v_near = cam.project_point((1.0, 0.0, 0.0), rect)
    _, _, d_far, v_far = cam.project_point((-1.0, 0.0, 0.0), rect)
    assert v_near and v_far
    assert d_near < d_far

    # Origin projects to viewport center
    ox, oy, _, ov = cam.project_point((0.0, 0.0, 0.0), rect)
    assert ov
    assert ox == pytest.approx(600.0, abs=1e-3)
    assert oy == pytest.approx(400.0, abs=1e-3)

    # Orthographic mode preserves visibility and center
    ortho = m3d.Camera3D(phi_deg=60.0, theta_deg=-45.0, orthographic=True)
    ox2, oy2, _, ov2 = ortho.project_point((0.0, 0.0, 0.0), rect)
    assert ov2
    assert ox2 == pytest.approx(600.0, abs=1e-3)
    assert oy2 == pytest.approx(400.0, abs=1e-3)

    # Camera3DTrack smoothly blends across beats + ambient orbit
    beats = {
        "b1": {"local_start_s": 0.0, "local_end_s": 2.0, "duration_s": 2.0},
        "b2": {"local_start_s": 2.0, "local_end_s": 6.0, "duration_s": 4.0},
    }
    track = m3d.Camera3DTrack(
        m3d.Camera3D(phi_deg=70.0, theta_deg=0.0), ambient_deg_per_s=10.0
    ).animate_to(
        "b2",
        m3d.Camera3D(phi_deg=40.0, theta_deg=90.0),
        frac_start=0.0,
        frac_end=1.0,
    )
    c_mid = track.camera_at(4.0, beats)
    assert 40.0 < c_mid.phi_deg < 70.0
    c_end = track.camera_at(6.0, beats)
    assert c_end.phi_deg == pytest.approx(40.0, abs=1e-3)
    assert c_end.theta_deg == pytest.approx(90.0 + 60.0, abs=1e-3)


def test_native_3d_primitives_render_headless() -> None:
    kit.ensure_offscreen_qt_app()
    from qtpy import QtCore, QtGui

    img = QtGui.QImage(1280, 720, QtGui.QImage.Format_RGB888)
    img.fill(QtGui.QColor("#070B12"))
    p = QtGui.QPainter(img)
    rect = QtCore.QRectF(40.0, 40.0, 1200.0, 640.0)
    cam = m3d.Camera3D(phi_deg=62.0, theta_deg=-45.0, distance=6.0)
    axes = m3d.ThreeDAxes(
        x_range=(-2.5, 2.5, 1.0),
        y_range=(-2.5, 2.5, 1.0),
        z_range=(-1.2, 1.2, 0.6),
    )

    try:
        axes.draw(p, rect, cam, progress=1.0, palette=kit.THREE_BLUE_ONE_BROWN_PALETTE)
        n_surf = m3d.draw_surface_3d(
            p,
            rect,
            cam,
            axes,
            height_fn=lambda x, y: np.exp(-0.35 * (x * x + y * y)),
            morph_height_fn=lambda x, y: 0.35 * np.cos(x) * np.sin(y),
            morph_t=0.3,
            u_steps=16,
            v_steps=16,
            highlight_u=0.0,
            highlight_v=0.0,
            progress=1.0,
        )
        assert n_surf > 100

        n_curve = m3d.draw_parametric_curve_3d(
            p,
            rect,
            cam,
            lambda t: (1.2 * math.cos(t), 1.2 * math.sin(t), 0.25 * t - 0.8),
            t_range=(0.0, 2.0 * math.pi),
            axes=axes,
            steps=60,
            show_tracer=True,
            show_tangent=True,
            project_xy=True,
            project_xz=True,
        )
        assert n_curve >= 50

        assert m3d.draw_plane_3d(p, rect, cam, axes=axes, z_const=0.2, grid_lines=4)
        n_spheres = m3d.draw_spheres_3d(
            p,
            rect,
            cam,
            [(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0)],
            axes=axes,
            bonds=[(0, 1), (1, 2), (2, 3), (3, 0)],
        )
        assert n_spheres == 4

        n_vf = m3d.draw_vector_field_3d(
            p,
            rect,
            cam,
            axes,
            lambda x, y, z: (-y, x, 0.3 * z),
            grid_n=(3, 3, 3),
        )
        assert n_vf >= 20

        # Built-in solids + 3x3 matrix warp
        for mesh in (
            m3d.make_sphere_mesh(0.6, u_steps=12, v_steps=8),
            m3d.make_torus_mesh(0.8, 0.25, u_steps=12, v_steps=8),
            m3d.make_cylinder_mesh(0.5, 1.0, u_steps=12, v_steps=4),
            m3d.make_cone_mesh(0.5, 1.0, u_steps=12, v_steps=4),
            m3d.transform_mesh_3d(
                m3d.make_cube_mesh(0.8, subdivisions=2),
                [[1.2, 0.2, 0.0], [0.0, 0.9, 0.1], [0.1, 0.0, 1.1]],
                t=0.6,
            ),
        ):
            assert m3d.draw_mesh_3d(p, rect, cam, mesh, alpha=0.5) > 0

        assert m3d.draw_point_3d(p, rect, cam, (0.0, 0.0, 1.0), axes=axes) is not None
        assert m3d.draw_billboard_latex_3d(
            p, rect, cam, (0.0, 0.0, 1.0), r"z = e^{-r^2}", axes=axes
        )
    finally:
        p.end()

    # Verify non-blank pixel energy was rendered onto canvas
    bpl = img.bytesPerLine()
    raw = np.frombuffer(img.constBits(), dtype=np.uint8, count=720 * bpl).reshape(
        (720, bpl)
    )[:, : 1280 * 3]
    assert float(raw.std()) > 10.0


# ---------------------------------------------------------------------------
# 3. Safe Multi-Variable 3D Math Evaluator
# ---------------------------------------------------------------------------


def test_compile_safe_math_expr_nd_eval_and_security() -> None:
    fn_surf = compile_safe_math_expr_nd("cos(p * r) * exp(-0.2 * r**2)")
    assert fn_surf(x=0.0, y=0.0, p=2.0) == pytest.approx(1.0, abs=1e-6)
    val_1 = fn_surf(x=1.0, y=0.0, p=1.0)
    assert val_1 == pytest.approx(math.cos(1.0) * math.exp(-0.2), abs=1e-6)

    fn_param = compile_safe_math_expr_nd("sin(u) * cos(v) + 0.1 * z")
    assert fn_param(u=math.pi / 2, v=0.0, z=2.0) == pytest.approx(1.2, abs=1e-6)

    for malicious in (
        "__import__('os').system('echo hi')",
        "(1).__class__.__bases__",
        "[x for x in range(10)]",
        "open('/etc/passwd')",
    ):
        with pytest.raises(ValueError):
            compile_safe_math_expr_nd(malicious)


# ---------------------------------------------------------------------------
# 4. Declarative ``scene_3d`` Storyboard Validation, Sandboxing & Rendering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {
            "mode": "surface",
            "expr": "cos(p * r) * exp(-0.18 * r**2)",
            "formula_tex": r"z = \cos(pr)e^{-0.18r^2}",
            "labels_3d": [{"point": [0.0, 0.0, 1.0], "tex": r"\text{Peak}"}],
        },
        {
            "mode": "parametric_surface",
            "x_expr": "(1.2 + 0.4 * cos(v)) * cos(u)",
            "y_expr": "(1.2 + 0.4 * cos(v)) * sin(u)",
            "z_expr": "0.4 * sin(v) * p",
            "u_range": [0.0, 6.283],
            "v_range": [0.0, 6.283],
            "u_steps": 14,
            "v_steps": 10,
        },
        {
            "mode": "parametric_curve",
            "x_expr": "1.2 * cos(t)",
            "y_expr": "1.2 * sin(t)",
            "z_expr": "0.18 * p * t - 1.0",
            "steps": 60,
        },
        {
            "mode": "vector_field_3d",
            "fx_expr": "-y * p",
            "fy_expr": "x * p",
            "fz_expr": "0.3 * z",
            "grid_n": [3, 3, 3],
        },
        {
            "mode": "linear_transform_3d",
            "matrix": [[1.3, 0.3, 0.0], [0.0, 1.1, 0.2], [0.1, 0.0, 0.9]],
            "solid": "cube",
        },
        {
            "mode": "solid",
            "solid": "torus",
        },
    ],
)
def test_scene_3d_storyboard_validation_and_frame_rendering(
    payload: dict[str, object],
) -> None:
    assert "scene_3d" in SUPPORTED_EXPLAINER_TEMPLATES
    spec = ExplainerStoryboardSpec(
        title="3D Geometry Test",
        scenes=[
            StoryboardSceneSpec(
                id="s1",
                chapter_title="3D Visualization",
                short_tab="3D",
                template="scene_3d",
                concept_goal="Visualize 3D structure dynamically.",
                beats=[
                    StoryboardBeatSpec(
                        id="b1",
                        caption="Watch the 3D scene orbit smoothly.",
                        param_target=1.5,
                    )
                ],
                payload=dict(payload),
            )
        ],
    )
    audit = validate_explainer_storyboard(spec)
    assert audit.ok, audit.errors
    assert audit.stats["has_dynamics"] is True

    img = render_storyboard_frame_qimage(spec, 0, 1.2, scaled_size=(640, 360))
    assert img.width() == 640
    assert img.height() == 360


def test_scene_3d_validation_rejects_bad_payloads_and_tracks_clip_path(
    tmp_path: Path,
) -> None:
    bad_spec = ExplainerStoryboardSpec(
        title="Bad 3D",
        scenes=[
            StoryboardSceneSpec(
                id="s_bad_mode",
                chapter_title="Bad Mode",
                short_tab="Bad",
                template="scene_3d",
                beats=[StoryboardBeatSpec(id="b1", caption="Bad mode check.")],
                payload={"mode": "nonexistent_3d_mode"},
            ),
            StoryboardSceneSpec(
                id="s_bad_mat",
                chapter_title="Bad Mat",
                short_tab="Mat",
                template="scene_3d",
                beats=[StoryboardBeatSpec(id="b1", caption="Bad matrix check.")],
                payload={"mode": "linear_transform_3d", "matrix": [[1, 0], [0, 1]]},
            ),
        ],
    )
    audit = validate_explainer_storyboard(bad_spec)
    assert not audit.ok
    assert any("unsupported mode" in e for e in audit.errors)
    assert any("3x3 payload.matrix" in e for e in audit.errors)

    clip_spec = ExplainerStoryboardSpec(
        title="ThreeJS Clip Ref",
        scenes=[
            StoryboardSceneSpec(
                id="s_clip",
                chapter_title="PBR Clip",
                short_tab="Clip",
                template="scene_3d",
                beats=[StoryboardBeatSpec(id="b1", caption="Play cached WebGL clip.")],
                payload={
                    "mode": "threejs_clip",
                    "threejs_clip_path": "clips/surface.mp4",
                },
            )
        ],
    )
    refs = collect_explainer_referenced_paths(clip_spec, base_dir=tmp_path)
    assert refs == [
        (
            "scenes[0].payload.threejs_clip_path",
            (tmp_path / "clips/surface.mp4").resolve(),
        )
    ]


# ---------------------------------------------------------------------------
# 5. Tier-2 Offline Bundled Three.js PBR Bridge
# ---------------------------------------------------------------------------


def test_threejs_bridge_offline_assets_builders_harness_and_security(
    tmp_path: Path,
) -> None:
    status = t3d.check_threejs_capture_available()
    assert status["missing_assets"] == []
    assert Path(status["assets_dir"]).is_dir()

    html = t3d.build_explainer_threejs_harness_html()
    assert "/threejs/three.module.min.js" in html
    assert "/threejs/three_room_environment.min.js" in html
    assert "/threejs/annolid_3d_loaders.js" in html
    assert "parseGLBBuffer" in html
    assert "createSTLLoaderClass" in html
    assert "https://" not in html
    assert "http://" not in html

    surf_obj = t3d.build_threejs_surface_object(
        "gauss",
        height_fn=lambda x, y: np.exp(-0.4 * (x * x + y * y)),
        u_steps=10,
        v_steps=10,
    )
    assert surf_obj["kind"] == "mesh_buffer"
    assert len(surf_obj["positions"]) == 11 * 11 * 3
    assert len(surf_obj["indices"]) == 10 * 10 * 6
    # Verify sRGB -> Linear conversion darkens mid-tones properly for Three.js r152+
    lin_mid = float(t3d.srgb_to_linear_rgb(0.5))
    assert 0.20 < lin_mid < 0.23

    tube_obj = t3d.build_threejs_tube_object(
        "helix",
        lambda t: (math.cos(t), math.sin(t), 0.2 * t),
        steps=24,
    )
    assert tube_obj["kind"] == "tube"
    assert len(tube_obj["points"]) == 25

    solid_obj = t3d.build_threejs_solid_object("knot", "torus_knot", color="#58C4DD")
    assert solid_obj["kind"] == "primitive"

    lat_obj = t3d.build_threejs_lattice_object(
        "crystal", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], bonds=[(0, 1), (0, 2)]
    )
    assert lat_obj["kind"] == "lattice"
    assert len(lat_obj["centers"]) == 3

    cfg = t3d.ThreeJSSceneConfig(objects=[surf_obj, tube_obj, solid_obj, lat_obj])
    frames = t3d.build_threejs_orbit_frames(12, radius=5.5)
    assert len(frames) == 12
    assert len(frames[0]["camera_pos"]) == 3

    h1 = t3d.compute_threejs_clip_hash(cfg, frames, width=640, height=360, fps=30)
    h2 = t3d.compute_threejs_clip_hash(cfg, frames, width=640, height=360, fps=30)
    assert h1 == h2 and len(h1) == 16

    # Reject unsupported model suffix
    with pytest.raises(ValueError):
        t3d.build_threejs_model_object("bad", tmp_path / "secret.txt")

    # Cache hit skips Playwright completely
    cached_mp4 = tmp_path / "cached_scene.mp4"
    cached_mp4.write_bytes(b"fake-mp4")
    cached_mp4.with_suffix(".threejs_meta.json").write_text(
        json.dumps({"spec_hash": h1}), encoding="utf-8"
    )
    if status["ready"]:
        out = t3d.render_threejs_explainer_clip(
            cfg, frames, cached_mp4, width=640, height=360, fps=30, reuse_cache=True
        )
        assert out == cached_mp4.resolve()


# ---------------------------------------------------------------------------
# 6. Headless Desktop Explainer Video Studio ``scene_3d`` Preview
# ---------------------------------------------------------------------------


def test_desktop_studio_default_payload_and_preview_for_scene_3d() -> None:
    kit.ensure_offscreen_qt_app()
    from annolid.gui.widgets.explainer_video_studio_dialog import (
        ExplainerVideoStudioWidget,
        _default_payload_for_template,
    )

    pl = _default_payload_for_template("scene_3d")
    assert pl["mode"] == "surface"
    assert "expr" in pl

    widget = ExplainerVideoStudioWidget()
    try:
        spec = ExplainerStoryboardSpec(
            title="GUI 3D Studio Test",
            scenes=[
                StoryboardSceneSpec(
                    id="s_3d",
                    chapter_title="3D Wave Surface",
                    short_tab="3D",
                    template="scene_3d",
                    concept_goal="Orbit a live 3D surface.",
                    beats=[
                        StoryboardBeatSpec(
                            id="b1",
                            caption="Slide p to reshape the 3D ripple.",
                            param_target=2.6,
                        )
                    ],
                    payload=pl,
                )
            ],
        )
        widget._load_spec_into_ui(spec)
        widget.render_live_preview_frame()
        pm = widget.preview_canvas.pixmap()
        assert pm is not None and not pm.isNull()
    finally:
        widget.close()
        widget.deleteLater()


def test_3d_modules_sorted_all_and_facade_parity() -> None:
    from annolid.services import explainer_motion as motion

    for mod in (m3d, t3d, motion, kit):
        assert list(mod.__all__) == sorted(mod.__all__), mod.__name__
        for sym in mod.__all__:
            assert hasattr(mod, sym), f"{mod.__name__} missing {sym}"

    for sym in m3d.__all__:
        assert getattr(motion, sym) is getattr(m3d, sym)
        assert getattr(kit, sym) is getattr(m3d, sym)


def test_story_initials_ignores_parenthetical_years() -> None:
    from annolid.services.explainer_motion_story import _initials_for_name

    assert _initials_for_name("Paul Drude (1900)") == "PD"
    assert _initials_for_name("Felix Bloch (1905–1983)") == "FB"
    assert _initials_for_name("E. Noether") == "EN"
    assert _initials_for_name("Euler") == "EU"


def test_scene_3d_threejs_clip_playback_renders_video_frame(tmp_path: Path) -> None:
    import cv2

    clip = tmp_path / "mini_pbr.mp4"
    writer = cv2.VideoWriter(
        str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 90)
    )
    frame = np.full((90, 160, 3), (221, 196, 88), dtype=np.uint8)
    for _ in range(6):
        writer.write(frame)
    writer.release()

    spec = ExplainerStoryboardSpec(
        title="ThreeJS Clip Render Test",
        scenes=[
            StoryboardSceneSpec(
                id="s_clip",
                chapter_title="PBR Playback",
                short_tab="PBR",
                template="scene_3d",
                concept_goal="Composite cached WebGL clip.",
                beats=[StoryboardBeatSpec(id="b1", caption="Play the PBR clip.")],
                payload={"mode": "threejs_clip", "threejs_clip_path": clip.name},
            )
        ],
    )
    img = render_storyboard_frame_qimage(
        spec, 0, 0.1, asset_root=tmp_path, scaled_size=(640, 360)
    )
    assert img.width() == 640 and img.height() == 360
