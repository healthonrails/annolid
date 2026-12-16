"""Regression tests for ``annolid.simulation.mouse_cinema_capture``."""

from __future__ import annotations

import subprocess
import sys

import pytest

from annolid.simulation import mouse_cinema_capture as mcc


def test_mouse_cinema_capture_lean_import_has_no_heavy_deps() -> None:
    import ast
    from pathlib import Path

    # Verify mouse_cinema_capture.py itself has zero heavy top-level imports.
    src_path = Path(mcc.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
            if node.module.startswith("annolid.gui"):
                top_imports.add("annolid.gui")
    assert not (
        top_imports
        & {"playwright", "cv2", "qtpy", "torch", "scipy", "mujoco", "annolid.gui"}
    )

    code = (
        "import sys; import annolid.simulation.mouse_cinema_capture as m; "
        "heavy = [k for k in ('playwright','cv2','qtpy','torch','mujoco','annolid.gui') if k in sys.modules]; "
        "assert not heavy, f'unexpected heavy imports: {heavy}'"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr


def test_mouse_cinema_harness_html_contract() -> None:
    html = mcc.MOUSE_CINEMA_HARNESS_HTML
    assert 'from "/threejs/three.module.min.js"' in html
    assert 'from "/threejs/mouse_mujoco_viewer_bridge.js"' in html
    assert 'from "/threejs/annolid_gaussian_splats.js"' in html
    assert "ACESFilmicToneMapping" in html
    assert "stochastic: false" in html
    for hook in (
        "window.__cinemaResize",
        "window.__cinemaLoad",
        "window.__cinemaSetStrain",
        "window.__cinemaSetSex",
        "window.__cinemaSetVentral",
        "window.__cinemaSetPropsVisible",
        "window.__cinemaWarmupTo",
        "window.__cinemaRenderFrame",
    ):
        assert hook in html


def test_hero_orbit_specs_stay_front_facing_and_continuous() -> None:
    specs = mcc.build_hero_orbit_specs(frame_idx=42, num_frames=240, fps=30)
    assert len(specs) == 240
    assert all(s["mode"] == "hero_orbit" and s["frameIdx"] == 42 for s in specs)
    azimuths = [s["azimuthRad"] for s in specs]
    # Keep front-facing portrait arc (never rotating behind the tail > 1.35 rad)
    assert min(azimuths) >= -1.20
    assert max(azimuths) <= 1.20
    # Smooth step-to-step continuity
    max_delta = max(abs(b - a) for a, b in zip(azimuths, azimuths[1:]))
    assert max_delta < 0.06


def test_macro_sweep_ventral_and_arena_specs() -> None:
    macro = mcc.build_macro_sweep_specs(50, "snout", "ear", num_frames=180)
    assert len(macro) == 180
    assert macro[0]["partA"] == "snout" and macro[0]["partB"] == "snout"
    assert any(s["partA"] == "snout" and s["partB"] == "ear" for s in macro)
    assert macro[-1]["partA"] == "ear" and macro[-1]["partB"] == "ear"

    ventral = mcc.build_ventral_sexing_specs(50, num_frames=165)
    assert len(ventral) == 165
    assert ventral[0]["mode"] == "ventral_orbit"
    assert ventral[-1]["angleRad"] > ventral[0]["angleRad"]

    follow = mcc.build_follow_orbit_specs(10, num_frames=60)
    assert len(follow) == 60
    assert follow[0]["frameIdx"] == 10 and follow[-1]["frameIdx"] == 69

    arena = mcc.build_arena_orbit_specs(15, num_frames=90, height=2.75)
    assert len(arena) == 90
    assert arena[0]["mode"] == "arena_orbit"
    assert arena[0]["height"] == pytest.approx(2.75)

    dyad = mcc.build_dyad_follow_specs(5, num_frames=120)
    assert len(dyad) == 120
    assert dyad[0]["mode"] == "dyad_follow"
    assert dyad[-1]["frameIdx"] == 124


def test_camera_specs_stay_on_clear_acrylic_side_and_bridge_reads_pos() -> None:
    """Square-arena camera orbits must stay on the clear (-X, +Z) side, never behind opaque (+X/-Z) walls."""
    import math
    from pathlib import Path

    for builder in (
        lambda: mcc.build_follow_orbit_specs(10, num_frames=120),
        lambda: mcc.build_arena_orbit_specs(0, num_frames=120),
        lambda: mcc.build_dyad_follow_specs(10, num_frames=120),
    ):
        specs = builder()
        for s in specs:
            az = float(s["azimuthRad"])
            # Clear acrylic walls are West (-X: sin(az) <= 0) and South (+Z: cos(az) >= 0)
            assert math.sin(az) <= 0.05, (
                f"Camera orbits toward opaque +X East wall: az={az:.3f} in {s['mode']}"
            )
            assert math.cos(az) >= 0.05, (
                f"Camera orbits toward opaque -Z North wall: az={az:.3f} in {s['mode']}"
            )

    # Bridge JS must support MuJoCo extract_mouse_body_poses's `bp.pos` key (not only `bp.position`)
    bridge_js = Path(
        "annolid/gui/assets/threejs/mouse_mujoco_viewer_bridge.js"
    ).read_text(encoding="utf-8")
    assert "bp.pos" in bridge_js
    assert "this.tailBristles.dispose()" in bridge_js


def test_record_webgl_cinema_clip_rejects_empty_specs(tmp_path) -> None:
    with pytest.raises(ValueError, match="frame_specs"):
        mcc.record_webgl_cinema_clip(
            page=object(),
            out_mp4=tmp_path / "empty.mp4",
            width=320,
            height=240,
            frame_specs=[],
        )
