"""Comprehensive tests for Annolid's 3Blue1Brown / Andrew Ng Explainer Video Studio.

Covers:
1. Manim-inspired motion primitives, rate functions, ValueTracker, Camera2D, NumberPlane
2. Upgraded explainer_video_kit (incremental per-beat TTS hash cache, per-beat QA contact sheets,
   LaTeX mathtext normalization & lean Qt fallback, expanded TTS acronyms)
3. Declarative storyboard domain, safe AST math evaluator, pedagogical audit linter, presets & script gen
4. Headless CLI (`annolid-run explainer-video ...`)
5. Sandboxed Annolid Bot tool (`annolid_explainer_video`) & policy/nanobot registration
6. Headless Desktop GUI (`ExplainerVideoStudioDialog`) live preview & interactive ValueTracker scrubber
"""

from __future__ import annotations

import ast
import asyncio
import builtins
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from annolid.domain.explainer_video import (
    ExplainerStoryboardSpec,
    HistoricalFigure,
    StoryAside,
    StoryboardBeatSpec,
    StoryboardSceneSpec,
    build_explainer_preset,
    compile_safe_math_expr,
    generate_explainer_script,
    list_explainer_presets,
    load_explainer_storyboard,
    save_explainer_storyboard,
    validate_explainer_storyboard,
)
from annolid.services import explainer_motion as motion
from annolid.services import explainer_video_kit as kit
from annolid.services.explainer_storyboard import (
    render_explainer_storyboard,
    render_storyboard_frame_qimage,
)
from annolid.services.voice_service import SpeechSynthesisResult
from annolid.utils import tts_settings


@pytest.fixture
def isolated_tts_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cfg_dir = tmp_path / ".annolid"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tts_settings, "_SETTINGS_DIR", cfg_dir)
    monkeypatch.setattr(tts_settings, "_SETTINGS_FILE", cfg_dir / "tts_settings.json")
    return cfg_dir


# ---------------------------------------------------------------------------
# 1. Motion engine, ValueTracker, Camera2D & QPainter primitives
# ---------------------------------------------------------------------------


def test_manim_rate_functions_and_value_tracker() -> None:
    for fn in (
        motion.linear,
        motion.smooth,
        motion.smootherstep,
        motion.rush_into,
        motion.rush_from,
        motion.double_smooth,
        motion.overshoot,
        motion.spring,
    ):
        assert fn(0.0) == pytest.approx(0.0, abs=1e-5)
        assert fn(1.0) == pytest.approx(1.0, abs=1e-5)

    assert motion.there_and_back(0.0) == pytest.approx(0.0, abs=1e-5)
    assert motion.there_and_back(0.5) == pytest.approx(1.0, abs=1e-5)
    assert motion.there_and_back(1.0) == pytest.approx(0.0, abs=1e-5)
    assert motion.wiggle(0.0) == pytest.approx(0.0, abs=1e-5)
    assert motion.wiggle(1.0) == pytest.approx(0.0, abs=1e-5)

    # LaggedStart progresses item 0 ahead of item 2
    p0 = motion.lagged_progress(0.45, 0, 3)
    p2 = motion.lagged_progress(0.45, 2, 3)
    assert p0 > p2

    # ValueTracker smoothly interpolates across beats and supports interactive override
    beats = {
        "b1": {"local_start_s": 0.0, "local_end_s": 2.0, "duration_s": 2.0},
        "b2": {"local_start_s": 2.0, "local_end_s": 6.0, "duration_s": 4.0},
        "b3": {"local_start_s": 6.0, "local_end_s": 10.0, "duration_s": 4.0},
    }
    vt = (
        motion.ValueTracker(1.0)
        .animate_to("b2", 0.25, frac_start=0.0, frac_end=1.0)
        .animate_to("b3", 5.0, frac_start=0.0, frac_end=1.0)
    )
    assert vt.value_at(0.5, beats) == pytest.approx(1.0)
    mid_b2 = vt.value_at(4.0, beats)
    assert 0.25 < mid_b2 < 1.0
    assert vt.value_at(6.0, beats) == pytest.approx(0.25)
    assert vt.value_at(10.0, beats) == pytest.approx(5.0)

    vt.override = 3.14
    assert vt.value_at(0.5, beats) == pytest.approx(3.14)


def test_motion_qpainter_primitives_render_headless() -> None:
    kit.ensure_offscreen_qt_app()
    from qtpy import QtCore, QtGui

    img = QtGui.QImage(1920, 1080, QtGui.QImage.Format_RGB888)
    p = QtGui.QPainter(img)
    pal = kit.THREE_BLUE_ONE_BROWN_PALETTE
    try:
        kit.draw_board_background(p, palette=pal)
        cam = motion.CameraState().blend(
            motion.CameraState(cx=960, cy=540, zoom=1.05), 0.5
        )
        with motion.Camera2D(p, cam):
            terms = [
                motion.EquationTerm("a", r"A", "Matrix", "Linear warp", pal.cyan),
                motion.EquationTerm("v", r"\vec{v}", "Vector", "Axis", pal.green),
                motion.EquationTerm(
                    "lam",
                    r"\lambda",
                    "Scalar",
                    "Stretch",
                    pal.amber,
                    operator_before="=",
                ),
            ]
            rects = motion.draw_equation_anatomy(
                p,
                960,
                300,
                terms,
                active_term_id="lam",
                callout_rect=QtCore.QRectF(100, 420, 1720, 180),
                palette=pal,
            )
            assert set(rects.keys()) == {"a", "v", "lam"}

            plane = motion.NumberPlane(QtCore.QRectF(100, 620, 520, 360))
            px, py = plane.c2p(1.5, -0.5)
            rx, ry = plane.p2c(px, py)
            assert rx == pytest.approx(1.5, abs=1e-4)
            assert ry == pytest.approx(-0.5, abs=1e-4)

            iso_plane = motion.NumberPlane(
                QtCore.QRectF(100, 620, 520, 300),
                x_range=(-2.0, 2.0, 1.0),
                y_range=(-2.0, 2.0, 1.0),
                equal_aspect=True,
            )
            ox, oy = iso_plane.c2p(0.0, 0.0)
            ux, _ = iso_plane.c2p(1.0, 0.0)
            _, uy = iso_plane.c2p(0.0, 1.0)
            assert abs(ux - ox) == pytest.approx(abs(oy - uy), abs=1e-4)
            ix, iy = iso_plane.p2c(*iso_plane.c2p(1.25, -0.75))
            assert ix == pytest.approx(1.25, abs=1e-4)
            assert iy == pytest.approx(-0.75, abs=1e-4)
            det = plane.draw_transformed_grid(
                p, ((2.0, 1.0), (0.0, 1.5)), progress=1.0, palette=pal
            )
            assert det == pytest.approx(3.0)

            plane2 = motion.NumberPlane(QtCore.QRectF(660, 620, 520, 360))
            plane2.draw(p, progress=1.0, palette=pal)
            tip = motion.draw_function_graph(
                p,
                plane2,
                lambda x: 0.3 * x * x,
                fill_under=True,
                riemann_n=8,
                tangent_x=1.5,
                palette=pal,
            )
            assert tip is not None

            motion.draw_number_line(
                p,
                1220,
                1820,
                720,
                -2.0,
                2.0,
                markers=[(0.5, "x", pal.amber)],
                palette=pal,
            )
            motion.draw_vector_field_2d(
                p, plane2, lambda x, y: (x, y), cols=6, rows=5, progress=1.0
            )
            motion.draw_curl_loop(
                p, 350, 780, 64, strength=-0.8, label="Curl(E) = -dB/dt", palette=pal
            )
            motion.draw_gaussian_surface(
                p, 350, 780, 90, flux_label="Φ = +q / ε₀", palette=pal
            )
            motion.draw_em_wave_3d(
                p, QtCore.QRectF(1220, 420, 600, 260), phase=0.8, palette=pal
            )
            motion.draw_parameter_slider(
                p, QtCore.QRectF(1220, 780, 600, 110), "T", 1.5, 0.2, 5.0, palette=pal
            )
            motion.draw_flow_node(
                p, QtCore.QRectF(1220, 910, 200, 80), "Tile 1", active=1.0, palette=pal
            )
            motion.draw_signal_flow(
                p, [(1425, 950), (1600, 950)], pulse_t=0.4, palette=pal
            )
            motion.draw_focus_dimmer(p, QtCore.QRectF(100, 200, 400, 200), alpha=0.25)
    finally:
        p.end()
    assert not img.isNull()


def test_audit_scene_beats_and_run_explainer_cli_script(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scenes = [
        kit.ExplainerSceneSpec(
            id="01_s",
            chapter_title="Demo",
            short_tab="Demo",
            beats=[kit.BeatSpec("b1", "Short crisp beat about EM waves at 300 MHz.")],
        )
    ]
    audit = kit.audit_scene_beats(scenes)
    assert audit["scenes"] == 1 and audit["beats"] == 1 and audit["warnings"] == []
    spoken = kit.normalize_tts_acronyms(
        "EM waves travel at 300 m/s in 3D Wi-Fi and MRI."
    )
    assert "E M" in spoken and "meters per second" in spoken and "M R I" in spoken

    rc = kit.run_explainer_cli_script(
        scenes,
        {"01_s": lambda _p, _t, _b: None},
        tmp_path,
        title="CLI Runner Test",
        output_filename="cli_test.mp4",
        argv=["--audit-only"],
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["beats"] == 1

    # Pre-flight --check-tts inspects caption vs normalized spoken text without synthesizing audio
    chem_scenes = [
        kit.ExplainerSceneSpec(
            id="01_chem",
            chapter_title="Optics",
            short_tab="Optics",
            beats=[
                kit.BeatSpec(
                    "b1",
                    "UV-Vis through a 1 cm cuvette at 620 nm leaves 12.5% light; SpO2 uses HbO2 and log10 at 2 mol/L.",
                )
            ],
        )
    ]
    rc_tts = kit.run_explainer_cli_script(
        chem_scenes,
        {"01_chem": lambda _p, _t, _b: None},
        tmp_path,
        title="TTS Check Test",
        output_filename="tts_check.mp4",
        argv=["--check-tts"],
    )
    assert rc_tts == 0
    tts_payload = json.loads(capsys.readouterr().out)
    spoken_chem = tts_payload["beats"][0]["spoken"]
    assert "U V Vis" in spoken_chem
    assert "1 centimeter" in spoken_chem
    assert "620 nanometers" in spoken_chem
    assert "12 point five percent" in spoken_chem
    assert "S P O two" in spoken_chem
    assert "H B O two" in spoken_chem
    assert "log base ten" in spoken_chem
    assert "moles per liter" in spoken_chem


def test_optics_spectroscopy_primitives_and_history_formula_render() -> None:
    kit.ensure_offscreen_qt_app()
    from qtpy import QtCore, QtGui

    # Visible spectrum + UV/NIR hex mapping
    assert motion.wavelength_to_hex(320.0) == "#8B5CF6"
    assert motion.wavelength_to_hex(460.0).startswith("#")
    assert motion.wavelength_to_hex(620.0).startswith("#")
    assert motion.wavelength_to_hex(940.0) == "#DC2626"

    # Mathtext normalization preserves word spaces inside \text{...} & normalizes extensible arrows
    norm_tex = kit._normalize_mathtext_for_mpl(r"A \le \text{beer lambert law}")
    assert r"\leq" in norm_tex
    assert r"\mathrm{beer\ lambert\ law}" in norm_tex
    arrow_tex = kit._normalize_mathtext_for_mpl(
        r"f \xrightarrow{\mathcal{F}_{2\mathrm{D}}} F \xleftrightarrow{\times |\omega|} \delta"
    )
    assert r"\xrightarrow" not in arrow_tex
    assert r"\xleftrightarrow" not in arrow_tex
    assert r"\longrightarrow" in arrow_tex
    assert r"\longleftrightarrow" in arrow_tex

    pal = kit.THREE_BLUE_ONE_BROWN_PALETTE
    img = QtGui.QImage(1920, 1080, QtGui.QImage.Format_RGB888)
    p = QtGui.QPainter(img)
    try:
        kit.draw_board_background(p, palette=pal)
        motion.draw_beat_stepper(p, 180.0, 180.0, 1, 4, accent=pal.cyan, palette=pal)
        bench = motion.draw_light_beam_cuvette(
            p,
            QtCore.QRectF(80, 220, 1100, 320),
            absorbance=0.72,
            concentration_frac=0.65,
            path_frac=0.70,
            wavelength_nm=620.0,
            phase=0.5,
            palette=pal,
        )
        assert bench["absorbance"] == pytest.approx(0.72)
        assert bench["transmittance"] == pytest.approx(10.0 ** (-0.72))

        motion.draw_spectrum_bar(
            p,
            QtCore.QRectF(80, 560, 1100, 220),
            wavelength_nm=620.0,
            absorption_fn=lambda wl: math.exp(-0.5 * ((wl - 620.0) / 40.0) ** 2),
            marker_label="λ = 620 nm",
            palette=pal,
        )

        plane = motion.NumberPlane(
            QtCore.QRectF(1220, 220, 620, 340),
            x_range=(0.0, 5.0, 1.0),
            y_range=(0.0, 3.0, 0.5),
            x_label="Conc c (mM)",
            y_label="Absorbance A",
        )
        plane.draw(p, progress=1.0, palette=pal)
        motion.draw_scatter_with_fit(
            p,
            plane,
            [(0.5, 0.32), (1.5, 0.94), (3.5, 1.65)],
            ideal_fn=lambda c: 0.65 * c,
            fit_fn=lambda c: -math.log10((10.0 ** (-0.65 * c)) + 0.016),
            ideal_label="Ideal A = εℓc",
            fit_label="Real Roll-Off (Stray Light)",
            palette=pal,
        )

        motion.draw_history_timeline(
            p,
            QtCore.QRectF(80, 800, 1760, 250),
            [
                motion.HistoryMilestone(
                    "1852",
                    "August Beer",
                    "Concentration Law",
                    "Doubling concentration matches doubling path length.",
                    color=pal.violet,
                    formula_tex=r"A = \varepsilon c \ell",
                    key_insight="Linear in both c and l",
                )
            ],
            active_idx=0,
            progress=1.0,
            palette=pal,
        )
    finally:
        p.end()
    assert not img.isNull()


def test_woven_storytelling_primitives_discovery_template_and_linter(
    tmp_path: Path,
) -> None:
    kit.ensure_offscreen_qt_app()
    from qtpy import QtCore, QtGui

    # Create a tiny deterministic synthetic PNG portrait/plate on disk
    art_path = tmp_path / "bouguer_plate.png"
    art = QtGui.QImage(320, 240, QtGui.QImage.Format_RGB888)
    art.fill(QtGui.QColor("#1A2742"))
    assert art.save(str(art_path))

    # Sentence-ending decimals must speak cleanly while version numbers stay intact
    spoken = kit.normalize_tts_acronyms(
        "Stay between 0.1 and 1.0. Version 1.2.3 stays."
    )
    assert "zero point one and one point zero." in spoken
    assert "1.2.3" in spoken

    # Direct rendering of portrait medallion (image + fallback crest), archival plate, cameo & quote
    pal = kit.THREE_BLUE_ONE_BROWN_PALETTE
    canvas = QtGui.QImage(1920, 1080, QtGui.QImage.Format_RGB888)
    p = QtGui.QPainter(canvas)
    try:
        kit.draw_board_background(p, palette=pal)
        motion.draw_portrait_medallion(
            p,
            200,
            200,
            56,
            "Pierre Bouguer",
            years="1698–1758",
            location="Brittany",
            image_path=art_path,
            x_bias=0.65,
            y_bias=0.30,
            portrait_zoom=1.8,
            palette=pal,
        )
        motion.draw_portrait_medallion(
            p, 380, 200, 56, "Johann Lambert", years="1760", palette=pal
        )
        motion.draw_archival_plate(
            p,
            QtCore.QRectF(80, 320, 820, 520),
            image_path=art_path,
            title="1729 Glass Plates",
            caption="Stacked panes dimmed candlelight geometrically.",
            year="1729",
            location="Le Croisic",
            credit="Test plate",
            ken_burns_t=4.5,
            palette=pal,
        )
        motion.draw_archival_plate(
            p,
            QtCore.QRectF(940, 320, 420, 260),
            title="Fallback Copperplate",
            year="1760",
            palette=pal,
        )
        motion.draw_story_cameo(
            p,
            QtCore.QRectF(940, 600, 880, 140),
            "August Beer",
            "Proved concentration and path length scale absorbance identically.",
            years="1852",
            image_path=art_path,
            palette=pal,
        )
        motion.draw_quote_ribbon(
            p,
            QtCore.QRectF(940, 760, 880, 140),
            "Equal layers always absorb equal fractions of remaining light.",
            attribution="Pierre Bouguer (1729, principle)",
            palette=pal,
        )
    finally:
        p.end()
    assert not canvas.isNull()

    # Storyboard roundtrip + discovery_story template + woven story_aside cameo rendering
    spec = ExplainerStoryboardSpec(
        title="Story-Woven Optics Demo",
        characters=[
            HistoricalFigure(
                id="bouguer",
                name="Pierre Bouguer",
                years="1698–1758",
                location="Brittany, France",
                portrait_path=str(art_path),
                life_hook="Royal professor of hydrography at age 15.",
            )
        ],
        scenes=[
            StoryboardSceneSpec(
                id="01_story",
                template="discovery_story",
                chapter_title="Bouguer's 1729 Glass Plates",
                short_tab="1729",
                concept_goal="Connect stacked glass plates to geometric decay.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Why did a 15-year-old French professor stack window glass in front of candles?",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "He discovered equal panes always absorb the exact same fraction of light.",
                    ),
                ],
                payload={
                    "person": "Pierre Bouguer",
                    "years": "1698–1758",
                    "year": "1729",
                    "location": "Le Croisic",
                    "picture_path": str(art_path),
                    "anecdote": "Stacked identical window panes in a dark coastal study.",
                    "quote": "Equal layers absorb equal proportions of arriving light.",
                    "formula_tex": r"I_n / I_0 = f^n",
                },
            ),
            StoryboardSceneSpec(
                id="02_math",
                template="function_dynamics",
                chapter_title="Watch Exponential Decay Live",
                short_tab="Decay",
                concept_goal="Watch 0.5**x decay smoothly.",
                story_aside=StoryAside(
                    figure_id="bouguer",
                    anecdote="Each pane only sees light surviving the pane before it!",
                ),
                beats=[
                    StoryboardBeatSpec("b1", "Watch light halve across each slice.")
                ],
                payload={"expr": "0.5**x", "x_range": [0.0, 4.0, 1.0]},
            ),
        ],
    )
    audit = validate_explainer_storyboard(spec)
    assert audit.ok, audit.errors
    assert audit.stats["story_scenes_count"] == 2
    assert audit.stats["has_woven_story"] is True

    saved = save_explainer_storyboard(spec, tmp_path / "woven.json")
    reloaded = load_explainer_storyboard(saved)
    assert len(reloaded.characters) == 1
    assert reloaded.scenes[1].story_aside is not None
    assert reloaded.scenes[1].story_aside.figure_id == "bouguer"

    f1 = render_storyboard_frame_qimage(reloaded, 0, 1.5)
    f2 = render_storyboard_frame_qimage(reloaded, 1, 1.0)
    assert not f1.isNull() and not f2.isNull()

    # Story audit flags dry lecture openers in both storyboard linter & bespoke script audit
    dry_audit = kit.audit_scene_beats(
        [
            kit.ExplainerSceneSpec(
                id="01_dry",
                chapter_title="Intro",
                short_tab="Intro",
                beats=[
                    kit.BeatSpec(
                        "b1", "Hello everyone, in this video we will learn optics."
                    )
                ],
            )
        ]
    )
    assert any("generic lecture opener" in n for n in dry_audit["story_notes"])


def test_radon_tomography_fbp_heatmap_and_ct_tts_rules() -> None:
    kit.ensure_offscreen_qt_app()
    from qtpy import QtCore, QtGui

    # CT / imaging & degree TTS normalizations
    spoken = kit.normalize_tts_acronyms(
        "CT uses 1D X-ray projections from 1° to 180° via FBP at EMI."
    )
    assert "C T" in spoken
    assert "one D" in spoken
    assert "X ray" in spoken
    assert "1 degree" in spoken
    assert "180 degrees" in spoken
    assert "F B P" in spoken
    assert "E M I" in spoken

    # Real pure-NumPy Shepp-Logan phantom, Radon sinogram, Naive BP vs 4 FBP filter kernels
    phantom = motion.make_shepp_logan_phantom(64)
    dots = motion.make_point_phantom(64)
    assert phantom.shape == (64, 64) and dots.shape == (64, 64)
    angles = np.linspace(0.0, 180.0, 36, endpoint=False).tolist()
    sino = motion.compute_radon_sinogram(phantom, angles)
    assert sino.shape == (64, 36) and float(np.max(sino)) > 0.1

    # Filtered 1D projection carves real negative side-lobes (< 0) to cancel 1/r blur
    filt_1d = motion.filter_sinogram_1d(sino[:, 18], filter_name="ram-lak")
    assert filt_1d.shape == (64,) and float(np.min(filt_1d)) < -0.01
    for fname in ("ram-lak", "shepp-logan", "cosine", "hann"):
        curve = motion.get_fbp_filter_curve(65, filter_name=fname)
        assert len(curve) == 65 and curve[32] == pytest.approx(0.0, abs=1e-6)

    naive = motion.compute_backprojection(sino, angles, filtered=False)
    fbp = motion.compute_backprojection(
        sino, angles, filtered=True, filter_name="shepp-logan"
    )
    fbp_hann = motion.compute_backprojection(
        sino, angles, filtered=True, filter_name="hann"
    )
    assert (
        naive.shape == (64, 64) and fbp.shape == (64, 64) and fbp_hann.shape == (64, 64)
    )
    # Filtered backprojection must correlate much more strongly with ground-truth phantom than naive 1/r blur
    corr_naive = float(np.corrcoef(phantom.ravel(), naive.ravel())[0, 1])
    corr_fbp = float(np.corrcoef(phantom.ravel(), fbp.ravel())[0, 1])
    assert corr_fbp > corr_naive + 0.15

    # Render live CT gantry + sinogram, heatmap, 1D card, dual signal compare, polar Jacobian & cameo header
    pal = kit.THREE_BLUE_ONE_BROWN_PALETTE
    canvas = QtGui.QImage(1920, 1080, QtGui.QImage.Format_RGB888)
    p = QtGui.QPainter(canvas)
    try:
        kit.draw_board_background(p, palette=pal)
        motion.draw_scene_header_with_cameo(
            p,
            "TEST · TOMOGRAPHY",
            "Radon Transform & Filtered Backprojection",
            pal.cyan,
            1,
            4,
            cameo_name="Johann Radon",
            cameo_years="1917",
            cameo_anecdote="Proved exact line-integral inversion in wartime Vienna.",
            palette=pal,
        )
        ang = motion.draw_ct_gantry_and_sinogram(
            p,
            QtCore.QRectF(76, 224, 580, 420),
            QtCore.QRectF(680, 224, 1160, 420),
            phantom,
            sino,
            angles,
            18,
            palette=pal,
        )
        assert ang == pytest.approx(angles[18])
        motion.draw_heatmap_panel(
            p,
            QtCore.QRectF(76, 668, 420, 280),
            fbp,
            badge="FBP",
            caption="Filtered Backprojection",
            palette=pal,
        )
        motion.draw_polar_jacobian_diagram(
            p,
            QtCore.QRectF(520, 668, 420, 280),
            outer_r_frac=0.78,
            palette=pal,
        )
        motion.draw_1d_signal_card(
            p,
            QtCore.QRectF(964, 668, 420, 280),
            sino[:, 18].tolist(),
            badge="1D PROJECTION",
            caption="Profile along detector axis s",
            x_ticks=("-s", "0", "+s"),
            palette=pal,
        )
        motion.draw_dual_signal_compare_card(
            p,
            QtCore.QRectF(1408, 668, 436, 280),
            [
                (sino[:, 18].tolist(), "Raw p(s)", pal.cyan),
                (filt_1d.tolist(), "Ram-Lak q(s)", pal.amber),
            ],
            badge="NEGATIVE SIDE-LOBES",
            highlight_negative_idx=1,
            x_ticks=("-s", "0", "+s"),
            palette=pal,
        )
        motion.draw_kaczmarz_projection_diagram(
            p,
            QtCore.QRectF(76, 224, 520, 420),
            step_progress=0.85,
            n_steps=6,
            palette=pal,
        )
        motion.draw_hounsfield_scale_bar(
            p,
            QtCore.QRectF(620, 224, 620, 240),
            active_idx=3,
            palette=pal,
        )
    finally:
        p.end()
    assert not canvas.isNull()

    # Pure-NumPy iterative SIRT/MBIR-TV reconstruction converges & reduces sinogram residual
    iter_res = motion.compute_iterative_ct_reconstruction(
        sino,
        angles,
        n_iters=6,
        step_size=1.25,
        tv_weight=0.012,
        snapshot_iters=(1, 6),
    )
    assert iter_res["image"].shape == phantom.shape
    assert iter_res["residuals"][-1] < iter_res["residuals"][0]
    assert set(iter_res["snapshots"].keys()) == {1, 6}

    # Mathtext normalization converts \tfrac and \dfrac cleanly for Matplotlib
    assert r"\frac{1}{2}" in kit._normalize_mathtext_for_mpl(
        r"\tfrac{1}{2} + \dfrac{3}{4}"
    )
    assert r"\tfrac" not in kit._normalize_mathtext_for_mpl(r"\tfrac{1}{2}")

    # Expanded CT reconstruction TTS rules
    ct_spoken = kit.normalize_tts_acronyms(
        "MBIR and FDK and PCCT with SART, SIRT at 120 kVp, 200 mAs, and 2 mSv."
    )
    for expected in (
        "M B I R",
        "F D K",
        "P C C T",
        "S A R T",
        "S I R T",
        "kilovolts peak",
        "milliampere seconds",
        "millisieverts",
    ):
        assert expected in ct_spoken


def test_reuse_existing_timeline_works_even_when_tts_settings_differ_in_sandbox(
    isolated_tts_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tts_settings.save_tts_settings({"engine": "pocket", "pocket_voice": "marius"})

    def fake_synth(text: str, *, settings=None, **_kwargs):
        sr = 24000
        t = np.linspace(0.0, 0.30, int(sr * 0.30), dtype=np.float32)
        return SpeechSynthesisResult(
            samples=0.2 * np.sin(2.0 * np.pi * 220.0 * t),
            sample_rate=sr,
            duration_s=0.30,
            settings_used=dict(settings or {}),
        )

    monkeypatch.setattr("annolid.services.voice_service.synthesize_text", fake_synth)
    scenes = [
        kit.ExplainerSceneSpec(
            id="01_intro",
            chapter_title="Intro",
            short_tab="Intro",
            beats=[kit.BeatSpec("b1", "Maxwell unified electricity and magnetism.")],
        )
    ]
    out_dir = tmp_path / "sandbox_reuse"
    res1 = kit.synthesize_beat_narration(scenes, out_dir)
    assert res1.timeline["engine"] == "pocket"

    # Simulate sandboxed render where ~/.annolid defaults fall back to kokoro and TTS must NOT run
    tts_settings.save_tts_settings({"engine": "kokoro", "voice": "af_heart"})

    def fail_synth(*_args, **_kwargs):
        raise AssertionError(
            "TTS should not be called when reusing unchanged timeline!"
        )

    monkeypatch.setattr("annolid.services.voice_service.synthesize_text", fail_synth)
    res2 = kit.synthesize_beat_narration(scenes, out_dir, reuse_existing=True)
    assert res2.total_duration_s == pytest.approx(res1.total_duration_s)
    assert res2.timeline["engine"] == "pocket"


# ---------------------------------------------------------------------------
# 2. Incremental beat-hash TTS caching, expanded acronyms & Qt LaTeX fallback
# ---------------------------------------------------------------------------


def test_incremental_beat_hash_caching_only_resynthesizes_edited_beat(
    isolated_tts_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tts_settings.save_tts_settings(
        {"engine": "kokoro", "voice": "af_heart", "speed": 1.0, "lang": "en-us"}
    )
    calls: list[str] = []

    def fake_synth(text: str, *, settings=None, **_kwargs):
        calls.append(text)
        sr = 24000
        t = np.linspace(0.0, 0.35, int(sr * 0.35), dtype=np.float32)
        wav = 0.20 * np.sin(2.0 * np.pi * 240.0 * t)
        return SpeechSynthesisResult(
            samples=wav,
            sample_rate=sr,
            duration_s=0.35,
            settings_used=dict(settings or {}),
        )

    monkeypatch.setattr("annolid.services.voice_service.synthesize_text", fake_synth)

    scenes_v1 = [
        kit.ExplainerSceneSpec(
            id="01_intro",
            chapter_title="Intro",
            short_tab="Intro",
            beats=[
                kit.BeatSpec("b1", "First stable beat about PCA and LoRA."),
                kit.BeatSpec("b2", "Original second beat text."),
            ],
        )
    ]
    out_dir = tmp_path / "inc_cache"
    res1 = kit.synthesize_beat_narration(scenes_v1, out_dir)
    assert len(calls) == 2
    assert "P C A" in calls[0] and "low-rah" in calls[0]
    assert res1.timeline["scenes"][0]["beats"][0]["beat_hash"]

    # Edit ONLY beat b2 -> reuse_existing=True reuses b1 from disk and synthesizes ONLY b2!
    calls.clear()
    scenes_v2 = [
        kit.ExplainerSceneSpec(
            id="01_intro",
            chapter_title="Intro",
            short_tab="Intro",
            beats=[
                kit.BeatSpec("b1", "First stable beat about PCA and LoRA."),
                kit.BeatSpec("b2", "Updated second beat about FP16 and LogSumExp."),
            ],
        )
    ]
    res2 = kit.synthesize_beat_narration(scenes_v2, out_dir, reuse_existing=True)
    assert len(calls) == 1
    assert "F P sixteen" in calls[0] and "log sum exp" in calls[0]
    assert res2.master_audio_path.is_file()


def test_render_latex_qimage_normalizes_shorthands_and_falls_back_without_matplotlib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kit.ensure_offscreen_qt_app()
    # Normalization handles \le, \Big/, \text{} cleanly in matplotlib
    img_mpl = kit.render_latex_qimage(r"p_i \le \Big/ \text{sum}", font_size=20)
    assert not img_mpl.isNull() and img_mpl.width() > 15

    # Simulate lean install without matplotlib -> pure-Qt Unicode fallback still returns valid QImage
    kit._LATEX_CACHE.clear()
    real_import = builtins.__import__

    def blocked_mpl(name, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("matplotlib unavailable in lean test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_mpl)
    img_fb = kit.render_latex_qimage(
        r"\alpha + \beta \leq \sum_j e^{z_j}", font_size=22
    )
    assert not img_fb.isNull() and img_fb.width() > 20


# ---------------------------------------------------------------------------
# 3. Declarative storyboard domain, safe math AST & pedagogical linter
# ---------------------------------------------------------------------------


def test_safe_math_expr_evaluates_math_and_blocks_injection() -> None:
    fn = compile_safe_math_expr("sigmoid(p * x) + 0.1 * sin(x)")
    assert fn(0.0, 2.0) == pytest.approx(0.5, abs=1e-5)
    assert fn(3.0, 2.0) > 0.9

    for bad in (
        "__import__('os').system('echo hi')",
        "(1).__class__.__mro__",
        "open('/etc/passwd')",
        "lambda x: x + 1",
        "x + unknown_var",
    ):
        with pytest.raises(ValueError):
            compile_safe_math_expr(bad)


def test_all_presets_validate_roundtrip_and_script_is_valid_python(
    tmp_path: Path,
) -> None:
    for row in list_explainer_presets():
        spec = build_explainer_preset(row["id"])
        audit = validate_explainer_storyboard(spec)
        assert audit.ok, f"Preset {row['id']} failed audit: {audit.errors}"

        json_path = save_explainer_storyboard(spec, tmp_path / f"{row['id']}.json")
        reloaded = load_explainer_storyboard(json_path)
        assert reloaded.title == spec.title
        assert len(reloaded.scenes) == len(spec.scenes)

        script_src = generate_explainer_script(json_path.name, title=spec.title)
        ast.parse(script_src)


def test_pedagogical_linter_flags_dense_beats_and_uncovered_terms() -> None:
    dense_text = " ".join(["word"] * 65)
    spec = ExplainerStoryboardSpec(
        title="Dense Test",
        scenes=[
            StoryboardSceneSpec(
                id="01_eq",
                template="equation_anatomy",
                chapter_title="Eq",
                short_tab="Eq",
                beats=[StoryboardBeatSpec("b1", dense_text, focus="t1")],
                payload={
                    "terms": [
                        {"id": "t1", "tex": "x", "label": "X", "intuition": "x"},
                        {"id": "t2", "tex": "y", "label": "Y", "intuition": "y"},
                    ]
                },
            ),
            StoryboardSceneSpec(
                id="02_s",
                template="summary_takeaways",
                chapter_title="Sum",
                short_tab="Sum",
                beats=[StoryboardBeatSpec("b1", "Short summary.")],
                payload={},
            ),
            StoryboardSceneSpec(
                id="03_s",
                template="summary_takeaways",
                chapter_title="Sum 2",
                short_tab="Sum 2",
                beats=[StoryboardBeatSpec("b1", "Short summary two.")],
                payload={},
            ),
        ],
    )
    audit = validate_explainer_storyboard(spec)
    assert audit.ok
    joined = "\n".join(audit.warnings)
    assert "words (>55)" in joined
    assert "term 't2' is never spotlighted" in joined
    assert "history_timeline" in joined


def test_storyboard_preview_per_beat_contact_sheets_and_mp4(
    isolated_tts_env: Path, tmp_path: Path
) -> None:
    spec = build_explainer_preset("softmax_3b1b")
    spec.scenes = spec.scenes[:2]
    out_dir = tmp_path / "sb_preview"
    res = render_explainer_storyboard(
        spec,
        out_dir,
        qa_only=True,
        qa_per_beat=True,
        silent=True,
    )
    assert len(res.qa_stills) == 2
    assert len(res.beat_qa_stills) == sum(len(s.beats) for s in spec.scenes)
    assert len(res.contact_sheets) == 2
    assert all(p.is_file() for p in res.contact_sheets)
    assert res.thumbnail_path is not None and res.thumbnail_path.is_file()


# ---------------------------------------------------------------------------
# 4. Headless CLI (`annolid-run explainer-video`) & Agent Tool Sandboxing
# ---------------------------------------------------------------------------


def test_explainer_video_cli_end_to_end(
    isolated_tts_env: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from annolid.engine.cli import main as annolid_run_main

    assert annolid_run_main(["explainer-video", "templates", "--json"]) == 0
    tmpl_data = json.loads(capsys.readouterr().out)
    assert "equation_anatomy" in {t["name"] for t in tmpl_data["templates"]}
    assert "3b1b_classic" in tmpl_data["palettes"]

    spec_path = tmp_path / "proj" / "storyboard.json"
    assert (
        annolid_run_main(
            [
                "explainer-video",
                "scaffold",
                "--preset",
                "linear_transform",
                "--write-script",
                "--out",
                str(spec_path),
                "--json",
            ]
        )
        == 0
    )
    scaf = json.loads(capsys.readouterr().out)
    assert scaf["ok"] is True
    assert Path(scaf["script_path"]).is_file()

    assert (
        annolid_run_main(
            ["explainer-video", "validate", "--spec", str(spec_path), "--json"]
        )
        == 0
    )
    val = json.loads(capsys.readouterr().out)
    assert val["ok"] is True

    assert (
        annolid_run_main(
            [
                "explainer-video",
                "preview",
                "--spec",
                str(spec_path),
                "--out-dir",
                str(tmp_path / "proj"),
                "--per-beat",
                "--json",
            ]
        )
        == 0
    )
    prev = json.loads(capsys.readouterr().out)
    assert len(prev["contact_sheets"]) == 5


def test_annolid_explainer_video_tool_and_sandboxing(tmp_path: Path) -> None:
    from annolid.core.agent.tools import AnnolidExplainerVideoTool
    from annolid.core.agent.tools.policy import TOOL_GROUPS, TOOL_PROFILE_BASE

    assert "annolid_explainer_video" in TOOL_GROUPS["group:video"]
    assert "annolid_explainer_video" in (TOOL_PROFILE_BASE["coding"] or set())

    workspace = tmp_path / "ws"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()

    tool = AnnolidExplainerVideoTool(allowed_dir=workspace)
    listed = json.loads(asyncio.run(tool.execute(action="list_templates")))
    assert listed["ok"] is True

    spec_path = workspace / "demo" / "storyboard.json"
    scaf = json.loads(
        asyncio.run(
            tool.execute(
                action="scaffold",
                preset="gradient_descent",
                out_path=str(spec_path),
                write_script=True,
            )
        )
    )
    assert scaf["ok"] is True
    assert spec_path.is_file()

    # Outside workspace write must be rejected
    blocked = json.loads(
        asyncio.run(
            tool.execute(
                action="scaffold",
                out_path=str(outside / "escape.json"),
            )
        )
    )
    assert blocked["ok"] is False

    prev = json.loads(
        asyncio.run(
            tool.execute(
                action="preview",
                spec_path=str(spec_path),
                out_dir=str(workspace / "demo"),
                per_beat=True,
            )
        )
    )
    assert prev["ok"] is True
    assert len(prev["qa_stills"]) == 5

    # Indirect outside image path inside storyboard must be blocked by BOTH tool & annolid_run
    secret_img = outside / "secret.png"
    secret_img.write_bytes(b"\x89PNG\r\n\x1a\n")
    evil_spec = build_explainer_preset("concept_starter")
    evil_spec.scenes[0].story_aside = StoryAside(
        name="Blocked",
        anecdote="Should not escape sandbox.",
        portrait_path=str(secret_img),
    )
    evil_path = workspace / "evil_storyboard.json"
    save_explainer_storyboard(evil_spec, evil_path)

    blocked_val = json.loads(
        asyncio.run(tool.execute(action="validate", spec_path=str(evil_path)))
    )
    assert blocked_val["ok"] is False
    assert "blocked path" in blocked_val["error"].lower()

    blocked_prev = json.loads(
        asyncio.run(
            tool.execute(
                action="preview",
                spec_path=str(evil_path),
                out_dir=str(workspace / "evil_out"),
            )
        )
    )
    assert blocked_prev["ok"] is False
    assert "blocked path" in blocked_prev["error"].lower()

    from annolid.core.agent.tools.annolid_run import AnnolidRunTool

    run_tool = AnnolidRunTool(allowed_dir=workspace)
    with pytest.raises(PermissionError, match="blocked path"):
        run_tool._validate_argv_paths(
            [
                "explainer-video",
                "preview",
                "--spec",
                str(evil_path),
                "--out-dir",
                str(workspace / "evil_out"),
            ],
            working_dir=workspace,
            allow_mutation=True,
        )


def test_explainer_safety_complex_pow_traversal_ids_and_script_escaping() -> None:
    # Complex fractional power of negative x returns NaN cleanly (never raises TypeError)
    sqrt_fn = compile_safe_math_expr("x ** 0.5")
    assert math.isnan(sqrt_fn(-2.0, 1.0))
    assert sqrt_fn(4.0, 1.0) == pytest.approx(2.0)

    # Path traversal scene/beat IDs are rejected by schema validation and sanitized in kit
    bad_spec = build_explainer_preset("concept_starter")
    bad_spec.scenes[0].id = "../../escape"
    bad_spec.scenes[0].beats[0].id = "../bad_beat"
    audit = validate_explainer_storyboard(bad_spec)
    assert not audit.ok
    assert any("path-safe" in e for e in audit.errors)
    assert kit._safe_filename_component("../../escape", "fallback") == "escape"
    assert kit._safe_filename_component("..", "fallback") == "fallback"

    # Triple quotes & backslashes in title never break generated build_video.py syntax
    script = generate_explainer_script(
        "storyboard.json",
        title='Why """Quotes""" & C:\\Path Stay Safe',
    )
    ast.parse(script)


# ---------------------------------------------------------------------------
# 5. Desktop GUI Studio Headless Smoke & Lean Import Check
# ---------------------------------------------------------------------------


def test_explainer_video_studio_dialog_headless_live_preview(
    isolated_tts_env: Path, tmp_path: Path
) -> None:
    kit.ensure_offscreen_qt_app()
    from annolid.gui.widgets.explainer_video_studio_dialog import (
        ExplainerVideoStudioDialog,
    )

    dlg = ExplainerVideoStudioDialog(initial_preset="softmax_3b1b")
    try:
        studio = dlg.studio
        assert studio.scene_list.count() == 6

        # Switch to Live Animated Preview tab and scrub + test interactive ValueTracker override
        studio.select_tab("preview")
        studio.preview_scene_combo.setCurrentIndex(3)  # live temperature scene
        img1 = studio.render_live_preview_frame()
        assert img1 is not None and not img1.isNull()

        studio.param_override_check.setChecked(True)
        studio.param_slider.setValue(850)
        img2 = studio.render_live_preview_frame()
        assert img2 is not None and not img2.isNull()

        # Edit woven Story Cameo fields in Tab 1 and verify persistence + live preview
        studio.select_tab("builder")
        studio.story_name_edit.setText("Ludwig Boltzmann (1868)")
        studio.story_anecdote_edit.setText(
            "Boltzmann linked gas energy states directly to Temperature T."
        )
        studio._apply_scene_edits()
        assert studio.current_spec().scenes[0].story_aside is not None
        assert (
            studio.current_spec().scenes[0].story_aside.name
            == "Ludwig Boltzmann (1868)"
        )

        # Repeated scene duplication produces unique IDs
        studio.scene_list.setCurrentRow(0)
        studio._on_duplicate_scene()
        studio.scene_list.setCurrentRow(0)
        studio._on_duplicate_scene()
        scene_ids = [s.id for s in studio.current_spec().scenes]
        assert len(scene_ids) == len(set(scene_ids))

        # Closing dialog must stop active Live Preview playback timer
        studio.select_tab("preview")
        studio._toggle_play_preview()
        assert studio._play_timer.isActive()

        # Export storyboard + clean build_video.py driver
        studio.out_dir_edit.setText(str(tmp_path / "gui_export"))
        studio._on_export_script()
        assert (tmp_path / "gui_export" / "storyboard.json").is_file()
        assert (tmp_path / "gui_export" / "build_video.py").is_file()
    finally:
        dlg.close()
    assert not dlg.studio._play_timer.isActive()


def test_explainer_split_modules_sorted_all_loc_and_facade_parity() -> None:
    import importlib

    from annolid.services import (
        explainer_latex,
        explainer_motion_core,
        explainer_motion_physics,
        explainer_motion_story,
        explainer_motion_tomography,
        explainer_motion_worlds,
        explainer_video_board,
        explainer_video_bookends,
        explainer_video_narration,
    )

    motion_submodules = (
        explainer_motion_core,
        explainer_motion_worlds,
        explainer_motion_physics,
        explainer_motion_story,
        explainer_motion_tomography,
    )
    kit_submodules = (
        explainer_latex,
        explainer_video_board,
        explainer_video_bookends,
        explainer_video_narration,
    )
    all_modules = (
        *motion_submodules,
        *kit_submodules,
        motion,
        kit,
    )

    for mod in all_modules:
        mod_path = Path(mod.__file__)
        source = mod_path.read_text(encoding="utf-8")
        assert len(source.splitlines()) <= 2500, f"{mod.__name__} exceeds 2,500 LOC"
        tree = ast.parse(source, filename=str(mod_path))
        all_names = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        all_names = [elt.value for elt in node.value.elts]
        assert all_names is not None and all_names == sorted(all_names), mod.__name__
        assert list(mod.__all__) == all_names
        for sym in all_names:
            assert hasattr(mod, sym), f"{mod.__name__} missing {sym}"

    # Every motion submodule export is re-exported identically by both facades.
    for submod in motion_submodules:
        for sym in submod.__all__:
            assert getattr(motion, sym) is getattr(submod, sym), (
                f"motion.{sym} identity mismatch"
            )
            assert getattr(kit, sym) is getattr(submod, sym), (
                f"kit.{sym} identity mismatch"
            )

    # Every board/narration submodule export is re-exported identically by kit.
    for submod in kit_submodules:
        for sym in submod.__all__:
            assert getattr(kit, sym) is getattr(submod, sym), (
                f"kit.{sym} identity mismatch"
            )

    # Shared mutable caches stay identical across facades and owning submodules.
    assert kit._LATEX_CACHE is explainer_video_board._LATEX_CACHE
    assert explainer_video_board._LATEX_CACHE is explainer_latex._LATEX_CACHE
    assert kit._BG_CACHE is explainer_video_board._BG_CACHE
    assert motion._STORY_IMAGE_CACHE is explainer_motion_story._STORY_IMAGE_CACHE
    assert (
        motion._HEATMAP_QIMAGE_CACHE
        is explainer_motion_tomography._HEATMAP_QIMAGE_CACHE
    )

    # Verify fresh module lookup succeeds for every split submodule by dotted name.
    for name in (
        "annolid.services.explainer_latex",
        "annolid.services.explainer_video_board",
        "annolid.services.explainer_video_bookends",
        "annolid.services.explainer_video_narration",
        "annolid.services.explainer_motion_core",
        "annolid.services.explainer_motion_worlds",
        "annolid.services.explainer_motion_physics",
        "annolid.services.explainer_motion_story",
        "annolid.services.explainer_motion_tomography",
    ):
        assert importlib.import_module(name) is not None


def test_explainer_modules_import_lean() -> None:
    code = (
        "import sys; "
        "import annolid.domain.explainer_video; "
        "import annolid.services.explainer_latex; "
        "import annolid.services.explainer_video_board; "
        "import annolid.services.explainer_video_bookends; "
        "import annolid.services.explainer_video_narration; "
        "import annolid.services.explainer_motion_core; "
        "import annolid.services.explainer_motion_worlds; "
        "import annolid.services.explainer_motion_physics; "
        "import annolid.services.explainer_motion_story; "
        "import annolid.services.explainer_motion_tomography; "
        "import annolid.services.explainer_motion; "
        "import annolid.services.explainer_video_kit; "
        "import annolid.services.explainer_storyboard; "
        "import annolid.services.explainer_video_cli; "
        "bad = [m for m in ('qtpy', 'PySide6', 'cv2', 'torch', 'matplotlib', 'pandas', 'kokoro_onnx') if m in sys.modules]; "
        "assert not bad, f'Eagerly imported optional modules: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_explainer_presets_omit_external_creator_labels() -> None:
    import re

    forbidden = re.compile(r"\b(3b1b|3blue1brown|andrew\s*ng)\b", re.IGNORECASE)
    for preset_id in (
        "softmax_3b1b",
        "linear_transform",
        "gradient_descent",
        "concept_starter",
    ):
        spec = build_explainer_preset(preset_id)
        viewer_fields = [
            spec.title,
            spec.subtitle,
            spec.brand_label,
            spec.description_summary,
            *spec.key_takeaways,
            *spec.x_hashtags,
        ]
        for sc in spec.scenes:
            viewer_fields.extend(
                [
                    sc.chapter_title,
                    sc.short_tab,
                    sc.eyebrow,
                    *(b.caption for b in sc.beats),
                    *(b.tts for b in sc.beats if b.tts),
                ]
            )
        for text in viewer_fields:
            assert not forbidden.search(text or ""), (
                f"Preset {preset_id!r} leaked external creator label in: {text!r}"
            )


def test_render_latex_matrices_cases_underbrace_and_inline_math() -> None:
    kit.ensure_offscreen_qt_app()
    from qtpy import QtCore, QtGui

    from annolid.services import explainer_video_board as board

    # Verify macro normalization eliminates Matplotlib-hostile commands cleanly
    norm = board._normalize_mathtext_for_mpl(
        r"\textstyle \bm{\Sigma} \coloneqq \mathbf{A} \iff \mathbf{B} \implies \text{eigen-line}"
    )
    assert r"\textstyle" not in norm
    assert r"\bm{" not in norm
    assert r"\boldsymbol{\Sigma}" in norm
    assert r"\Longleftrightarrow" in norm
    assert r"\Longrightarrow" in norm
    assert ":=" in norm
    assert "\u2010" in norm  # text hyphen stays tight rather than math minus

    # Single-line height baseline vs multi-row matrices & piecewise cases
    scalar_img = board.render_latex_qimage(r"\mathbf{A}", font_size=24)
    assert (
        not scalar_img.isNull() and scalar_img.width() > 8 and scalar_img.height() > 8
    )
    hyphen_img = board.render_latex_qimage(r"\text{eigen-line}", font_size=20)
    assert not hyphen_img.isNull() and hyphen_img.width() > 20

    composite_samples = [
        r"\begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix} = \begin{bmatrix} a & b & t_x \\ c & d & t_y \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}",
        r"\det(\mathbf{A}) = \begin{vmatrix} a & b \\ c & d \end{vmatrix} = ad - bc",
        r"\begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}^\top \cdot \begin{Vmatrix} x \\ y \end{Vmatrix}_2",
        r"\left[\begin{array}{cc|c} 2 & 1 & 5 \\ 1 & 3 & 4 \end{array}\right]",
        r"\mathrm{ReLU}(x) = \begin{cases} x & x > 0 \\ 0 & x \leq 0 \end{cases}",
        r"\begin{aligned} y_1 &= 2x_1 + 3x_2 \\ y_2 &= x_1 - x_2 \end{aligned}",
        r"\mathbf{y} = \underbrace{\begin{bmatrix} a & b \\ c & d \end{bmatrix}}_{\text{linear}} \mathbf{x} + \mathbf{t}",
    ]
    for sample in composite_samples:
        im = board.render_latex_qimage(sample, font_size=22)
        assert not im.isNull(), f"Failed to render composite LaTeX: {sample}"
        assert im.height() > scalar_img.height() * 1.4, (
            f"Expected multi-row layout taller than scalar for: {sample}"
        )

    # Verify draw_latex, draw_write_latex, draw_latex_matrix clamping + inline parse_math
    canvas = QtGui.QImage(960, 540, QtGui.QImage.Format_RGB888)
    canvas.fill(QtGui.QColor("#0A101E"))
    painter = QtGui.QPainter(canvas)
    try:
        r_eq = board.draw_latex(
            painter,
            240.0,
            120.0,
            composite_samples[0],
            font_size=26,
            max_width=400.0,
            max_height=90.0,
        )
        assert r_eq.width() <= 400.5 and r_eq.height() <= 90.5

        r_w = motion.draw_write_latex(
            painter,
            720.0,
            120.0,
            composite_samples[4],
            progress=0.85,
            font_size=24,
            max_width=360.0,
            max_height=88.0,
        )
        assert r_w.width() <= 360.5 and r_w.height() <= 88.5

        for idx, bkind in enumerate(
            ("square", "round", "det", "norm", "curly", "cases")
        ):
            rm = board.draw_latex_matrix(
                painter,
                120.0 + idx * 140.0,
                260.0,
                [
                    [("1", "#58C4DD"), ("2", "#F7D060")],
                    [("3", "#83C167"), ("4", "#FFFFFF")],
                ],
                brackets=bkind,
                vdividers=(1,),
                max_width=110.0,
                max_height=76.0,
            )
            assert rm.width() <= 110.5 and rm.height() <= 76.5

        # Mixed prose + inline $...$ matrices + escaped literal \$ currency
        motion.draw_callout_banner(
            painter,
            QtCore.QRectF(40.0, 340.0, 880.0, 170.0),
            badge="INLINE MATH",
            headline="Prose + Matrices",
            body=(
                r"Matrix $\mathbf{A} = \begin{bmatrix} 3 & 2 \\ 2 & 3 \end{bmatrix}$ "
                r"satisfies $\|\mathbf{A}-\mathbf{A}_k\|_F^2 = \sum_{i>k}\sigma_i^2$, "
                r"with cost \$0!"
            ),
            parse_math=True,
            palette=board.THREE_BLUE_ONE_BROWN_PALETTE,
        )
    finally:
        painter.end()

    # Verify non-blank pixels painted across the callout region
    assert canvas.pixelColor(240, 120) != QtGui.QColor("#000000")
    assert canvas.pixelColor(480, 420) != QtGui.QColor("#0A101E")


def test_latex_labeled_arrows_overbrace_stacked_boxed_and_stix_checker() -> None:
    kit.ensure_offscreen_qt_app()

    samples = [
        r"\frac{\bar{X}_n - \mu}{\sigma/\sqrt{n}} \xrightarrow{d} \mathcal{N}(0, 1)",
        r"\mathfrak{g} \xrightarrow[\text{log}]{\exp} G \xleftarrow{\text{inv}} H",
        r"f \xleftrightarrow{\mathcal{F}} \hat{f}",
        r"\overbrace{a + b}^{\text{signal}} + \underbrace{c + d}_{\text{noise}}",
        r"\underset{x \in \mathbb{R}}{\operatorname{argmin}} \; \boxed{\|Ax - b\|_2^2}",
        r"\text{Physics \& AI} \triangleq \overset{d}{\longrightarrow} \mathcal{N}(\mu, \sigma^2)",
        r"\mathbf{T} = \left[\begin{array}{c|c} \mathbf{R} & \mathbf{t} \\ \hline \mathbf{0}^\top & 1 \end{array}\right]",
    ]
    for sample in samples:
        chk = kit.check_latex_expression(sample)
        assert chk["ok"] is True, f"STIX check failed for {sample}: {chk}"
        assert chk["used_fallback"] is False, f"Unexpected fallback for {sample}"
        im = kit.render_latex_qimage(sample, font_size=24)
        assert not im.isNull() and im.width() > 30 and im.height() > 16

    bad_chk = kit.check_latex_expression(r"\frac{1")
    assert bad_chk["ok"] is False
    assert bad_chk["used_fallback"] is True

    # All built-in presets must pass STIX LaTeX checking with zero fallbacks
    from annolid.domain.explainer_video import collect_explainer_latex_expressions

    for preset_id in (
        "softmax_3b1b",
        "linear_transform",
        "gradient_descent",
        "concept_starter",
    ):
        spec = build_explainer_preset(preset_id)
        for loc, tex in collect_explainer_latex_expressions(spec):
            chk = kit.check_latex_expression(tex)
            assert chk["ok"] and not chk["used_fallback"], (
                f"Preset {preset_id} LaTeX failure at {loc}: {tex!r} -> {chk}"
            )


def test_notation_legend_showcase_ribbon_scaling_and_equation_notation_template(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    kit.ensure_offscreen_qt_app()
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_motion_core import _safe_uppercase_badge

    # Lowercase Greek symbols and inline math stay intact in callout badges!
    badge_out = _safe_uppercase_badge("Inflection at μ ± σ ($z_i$)")
    assert "INFLECTION AT μ ± σ ($z_i$)" == badge_out

    pal = kit.THREE_BLUE_ONE_BROWN_PALETTE
    items = [
        motion.NotationItem(
            r"\mu",
            "Mean Center",
            r"Balances the center peak of $\mathcal{N}(\mu, \sigma^2)$.",
            pal.amber,
            domain="μ ∈ ℝ",
        ),
        motion.NotationItem(
            r"\sigma",
            "Standard Deviation",
            r"Controls width and exact inflection points $\mu \pm \sigma$.",
            pal.cyan,
            domain="σ > 0",
        ),
        motion.NotationItem(
            r"z",
            "Standard Score",
            r"Dimensionless distance $z = (x - \mu)/\sigma$.",
            pal.green,
            domain="z ∈ ℝ",
        ),
    ]

    canvas = QtGui.QImage(1920, 1080, QtGui.QImage.Format_RGB888)
    p = QtGui.QPainter(canvas)
    try:
        kit.draw_board_background(p, palette=pal)
        # 14-slide top ribbon renders cleanly with counter pill + sliding window
        many_scenes = [
            {"id": f"s{i:02d}", "short_tab": f"Slide {i + 1}"} for i in range(14)
        ]
        kit.draw_top_ribbon(
            p, many_scenes, active_idx=8, global_progress=0.6, palette=pal
        )

        # draw_pill clamps cleanly within max_width
        pr = kit.draw_pill(
            p,
            100.0,
            120.0,
            "An Extraordinarily Long Transformation Reason Pill That Must Clamp",
            max_width=200.0,
            align_left=True,
            palette=pal,
        )
        assert pr.width() <= 200.5

        eq_rect, not_rects = motion.draw_equation_showcase(
            p,
            QtCore.QRectF(80.0, 210.0, 1760.0, 620.0),
            r"f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)",
            badge="GAUSSIAN DENSITY · μ & σ",
            subtitle=r"Every symbol in $\mathcal{N}(\mu, \sigma^2)$ explained below.",
            notation=items,
            active_notation_idx=1,
            palette=pal,
        )
        assert eq_rect.height() > 180.0
        assert len(not_rects) == 3

        # Compact single-row notation strip
        strip_rects = motion.draw_notation_legend(
            p,
            QtCore.QRectF(80.0, 860.0, 1760.0, 140.0),
            items,
            title="SYMBOL KEY",
            palette=pal,
        )
        assert len(strip_rects) == 3
    finally:
        p.end()
    assert not canvas.isNull()

    # End-to-end equation_notation declarative template + CLI --check-latex + Bot tool
    spec = ExplainerStoryboardSpec(
        title="Notation Template Smoke",
        scenes=[
            StoryboardSceneSpec(
                id="01_notation",
                template="equation_notation",
                chapter_title="Understanding Every Symbol",
                short_tab="Notation",
                concept_goal="Define every symbol cleanly before proving the theorem.",
                beats=[
                    StoryboardBeatSpec(
                        "b1", "Meet the full equation first.", focus=None
                    ),
                    StoryboardBeatSpec("b2", "First, mu sets the center.", focus="0"),
                    StoryboardBeatSpec(
                        "b3", "Second, sigma sets the spread.", focus="1"
                    ),
                ],
                payload={
                    "equation_name": "CORE DENSITY & NOTATION",
                    "formula_tex": r"f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-(x-\mu)^2/(2\sigma^2)}",
                    "notation": [
                        {
                            "symbol_tex": r"\mu",
                            "name": "Mean",
                            "meaning": "Center peak of the curve.",
                            "domain": "μ ∈ ℝ",
                            "color": "amber",
                        },
                        {
                            "symbol_tex": r"\sigma",
                            "name": "Spread",
                            "meaning": "Distance from center to inflection point.",
                            "domain": "σ > 0",
                            "color": "cyan",
                        },
                    ],
                },
            )
        ],
    )
    audit = validate_explainer_storyboard(spec)
    assert audit.ok
    assert audit.stats["has_notation_guide"] is True
    assert audit.stats["raw_math_warnings"] == 0

    frame = render_storyboard_frame_qimage(spec, 0, 1.8)
    assert not frame.isNull() and frame.width() == 1920 and frame.height() == 1080

    spec_path = tmp_path / "notation_sb.json"
    save_explainer_storyboard(spec, spec_path)
    from annolid.engine.cli import main as annolid_run_main

    assert (
        annolid_run_main(
            [
                "explainer-video",
                "validate",
                "--spec",
                str(spec_path),
                "--check-latex",
                "--json",
            ]
        )
        == 0
    )
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ok"] is True and cli_out["latex_issues"] == []

    from annolid.core.agent.tools import AnnolidExplainerVideoTool

    tool = AnnolidExplainerVideoTool(allowed_dir=tmp_path)
    tool_res = json.loads(
        asyncio.run(
            tool.execute(action="validate", spec_path=str(spec_path), check_latex=True)
        )
    )
    assert tool_res["ok"] is True and tool_res["latex_issues"] == []


def test_frame_density_raw_math_and_notation_linters() -> None:
    # Overcrowded derivation (>4 steps + >175 words) + raw unrendered math + missing notation guide
    long_beat = " ".join(["word"] * 48)
    crowded_spec = ExplainerStoryboardSpec(
        title="Overcrowded Test",
        scenes=[
            StoryboardSceneSpec(
                id="01_dense",
                template="equation_derivation",
                chapter_title="Too Much On One Slide",
                short_tab="Dense",
                concept_goal="Trigger density, raw-math, and notation warnings.",
                beats=[
                    StoryboardBeatSpec("b1", long_beat),
                    StoryboardBeatSpec("b2", long_beat),
                    StoryboardBeatSpec("b3", long_beat),
                    StoryboardBeatSpec("b4", long_beat),
                ],
                payload={
                    "steps": [
                        {
                            "title": f"Step {i + 1}",
                            "tex": rf"x_{i + 1} = x_{i} + 1",
                            "highlight_note": "Raw matrix [[1, 2], [3, 4]] and power A^n here.",
                        }
                        for i in range(5)
                    ]
                },
            )
        ],
    )
    audit = validate_explainer_storyboard(crowded_spec)
    assert audit.ok
    joined = "\n".join(audit.warnings)
    assert ">175" in joined
    assert "steps (>4)" in joined
    assert "unrendered math" in joined
    assert "without explaining their notations" in joined
    assert audit.stats["crowded_scenes_count"] >= 2
    assert audit.stats["raw_math_warnings"] >= 1

    # Built-in presets must have zero raw-math warnings
    for preset_id in ("softmax_3b1b", "linear_transform", "gradient_descent"):
        p_audit = validate_explainer_storyboard(build_explainer_preset(preset_id))
        assert p_audit.ok
        assert p_audit.stats["raw_math_warnings"] == 0, (
            f"Preset {preset_id} raw-math warnings: {p_audit.warnings}"
        )

    # Bespoke audit_scene_beats flags high per-scene spoken density
    bespoke_audit = kit.audit_scene_beats(
        [
            kit.ExplainerSceneSpec(
                id="01_packed",
                chapter_title="Packed",
                short_tab="Packed",
                beats=[kit.BeatSpec(f"b{i}", long_beat) for i in range(4)],
            )
        ]
    )
    assert bespoke_audit["crowded_scenes"] == 1
    assert any(">175" in w for w in bespoke_audit["warnings"])


def test_woven_storytelling_case_study_anti_history_dump_and_presets(
    tmp_path: Path,
) -> None:
    kit.ensure_offscreen_qt_app()
    from qtpy import QtCore, QtGui

    from annolid.domain.explainer_video import (
        SUPPORTED_STORY_KINDS,
        StoryAside,
    )
    from annolid.gui.widgets.explainer_video_studio_dialog import (
        _default_payload_for_template,
    )

    # 1. All 4 built-in presets weave stories naturally with ZERO isolated history dumps
    #    and ZERO validation warnings!
    for preset_id in (
        "softmax_3b1b",
        "linear_transform",
        "gradient_descent",
        "concept_starter",
    ):
        spec = build_explainer_preset(preset_id)
        audit = validate_explainer_storyboard(spec)
        assert audit.ok, f"Preset {preset_id} errors: {audit.errors}"
        assert audit.warnings == [], (
            f"Preset {preset_id} unexpected warnings: {audit.warnings}"
        )
        assert audit.stats["isolated_history_dump"] is False
        assert audit.stats["has_woven_story"] is True
        assert audit.stats["has_case_study_or_stakes"] is True
        assert not any(sc.template == "history_timeline" for sc in spec.scenes), (
            f"Preset {preset_id} should weave history instead of dumping history_timeline"
        )
        # Render every scene cleanly (including case_study and overlap-safe story_aside headers)
        for s_idx in range(len(spec.scenes)):
            fr = render_storyboard_frame_qimage(spec, s_idx, 1.8)
            assert not fr.isNull() and fr.width() == 1920 and fr.height() == 1080

    # 2. Isolated history_timeline dump triggers clear anti-history-dump warning
    dump_spec = ExplainerStoryboardSpec(
        title="History Dump Anti-Pattern",
        scenes=[
            StoryboardSceneSpec(
                id="01_hook",
                template="title_hook",
                chapter_title="Hook",
                short_tab="Hook",
                concept_goal="Pose puzzle.",
                beats=[StoryboardBeatSpec("b1", "Why does this matrix trick matter?")],
                payload={"question": "Why does this work?"},
            ),
            StoryboardSceneSpec(
                id="02_history",
                template="history_timeline",
                chapter_title="All History In One Slide",
                short_tab="History",
                concept_goal="Dump timeline.",
                beats=[StoryboardBeatSpec("b1", "Everyone invented things long ago.")],
                payload={
                    "milestones": [
                        {
                            "year": "1850",
                            "person": "Pioneer",
                            "title": "Start",
                            "detail": "First work.",
                        }
                    ]
                },
            ),
            StoryboardSceneSpec(
                id="03_dyn",
                template="linear_transform",
                chapter_title="Warp",
                short_tab="Warp",
                concept_goal="Show warp.",
                beats=[StoryboardBeatSpec("b1", "Watch the grid move.")],
                payload={"matrix": [[1.0, 0.5], [0.0, 1.0]]},
            ),
            StoryboardSceneSpec(
                id="04_sum",
                template="summary_takeaways",
                chapter_title="Summary",
                short_tab="Summary",
                concept_goal="Wrap up.",
                beats=[StoryboardBeatSpec("b1", "Keep this in mind.")],
                payload={"golden_rules": [{"title": "Rule", "detail": "Remember."}]},
            ),
        ],
    )
    dump_audit = validate_explainer_storyboard(dump_spec)
    assert dump_audit.ok
    assert dump_audit.stats["isolated_history_dump"] is True
    assert dump_audit.stats["has_case_study_or_stakes"] is False
    dump_warns = "\n".join(dump_audit.warnings)
    assert "isolated 'history_timeline' slide" in dump_warns
    assert (
        "real-world failure, near-miss, rivalry, or engineering triumph" in dump_warns
    )

    # Bespoke audit_scene_beats also flags front-loaded Slide-2 history dumps
    bespoke_dump = kit.audit_scene_beats(
        [
            kit.ExplainerSceneSpec(
                "01_hook", "Hook", "Hook", [kit.BeatSpec("b1", "Why?")]
            ),
            kit.ExplainerSceneSpec(
                "02_history",
                "History",
                "History",
                [kit.BeatSpec("b1", "Timeline dump.")],
                step_kind="history_timeline",
            ),
            kit.ExplainerSceneSpec(
                "03_lab", "Lab", "Lab", [kit.BeatSpec("b1", "Move.")]
            ),
            kit.ExplainerSceneSpec(
                "04_end", "End", "End", [kit.BeatSpec("b1", "Done.")]
            ),
        ]
    )
    assert any("standalone history slide" in n for n in bespoke_dump["story_notes"])

    # 3. StoryAside(story_kind=..., badge=...) round-trip + draw_case_study_card +
    #    case_study with archival image plate
    aside = StoryAside(
        name="Apollo 11",
        years="July 1969",
        story_kind="near_miss",
        badge="NEAR MISS · APOLLO 11",
        anecdote=r"$\det(\mathbf{J}) \to 0$ nearly locked Columbia's inertial platform!",
    )
    rt_aside = StoryAside.from_dict(aside.to_dict())
    assert rt_aside.story_kind == "near_miss"
    assert rt_aside.badge == "NEAR MISS · APOLLO 11"
    assert set(SUPPORTED_STORY_KINDS) == set(kit.STORY_KIND_STYLES.keys())

    # Render case_study with a real local archival image plate
    img_path = tmp_path / "case_plate.png"
    sample_img = QtGui.QImage(320, 240, QtGui.QImage.Format_RGB888)
    sample_img.fill(QtGui.QColor("#1A2B45"))
    assert sample_img.save(str(img_path))

    cs_payload = _default_payload_for_template("case_study")
    cs_payload["picture_path"] = str(img_path)
    cs_payload["quote"] = "How about sending me a fourth gimbal for Christmas?"
    cs_payload["quote_attribution"] = "Michael Collins (1969)"
    cs_spec = ExplainerStoryboardSpec(
        title="Case Study Plate Test",
        scenes=[
            StoryboardSceneSpec(
                id="01_cs",
                template="case_study",
                chapter_title="When a Singular Matrix Threatened Lunar Orbit",
                short_tab="Case Study",
                concept_goal="Show stakes, math cause, and fix.",
                story_aside=aside,
                beats=[
                    StoryboardBeatSpec("b1", "Stakes beat.", focus="0"),
                    StoryboardBeatSpec("b2", "Math cause beat.", focus="1"),
                    StoryboardBeatSpec("b3", "Fix beat.", focus="2"),
                ],
                payload=cs_payload,
            )
        ],
    )
    cs_audit = validate_explainer_storyboard(cs_spec)
    assert cs_audit.ok
    assert cs_audit.stats["has_case_study_or_stakes"] is True
    cs_frame = render_storyboard_frame_qimage(cs_spec, 0, 2.2)
    assert (
        not cs_frame.isNull() and cs_frame.width() == 1920 and cs_frame.height() == 1080
    )

    # Direct draw_case_study_card + draw_story_cameo(story_kind=...) smoke test
    canvas = QtGui.QImage(1920, 1080, QtGui.QImage.Format_RGB888)
    p = QtGui.QPainter(canvas)
    try:
        pal = kit.THREE_BLUE_ONE_BROWN_PALETTE
        kit.draw_board_background(p, palette=pal)
        kit.draw_scene_header_with_cameo(
            p,
            "CASE STUDY TEST",
            "Testing Outcome Cameo Header",
            pal.red,
            1,
            3,
            cameo_name="FP16 Crash",
            cameo_anecdote=r"$\exp(12)$ overflows FP16 to $\mathrm{NaN}$!",
            cameo_story_kind="failure",
            palette=pal,
        )
        rects = kit.draw_case_study_card(
            p,
            QtCore.QRectF(96.0, 224.0, 1728.0, 720.0),
            "Mixed-Precision Softmax Overflow",
            "Early FP16 training runs hit sudden NaN spikes when raw logits grew past 12.",
            story_kind="failure",
            year="Mixed Precision",
            location="GPU Kernels",
            formula_tex=r"p_i = \frac{e^{z_i - m}}{\sum_j e^{z_j - m}}",
            math_cause=r"In FP16, $e^{12} > 65{,}504$ overflows to $\infty / \infty = \mathrm{NaN}$.",
            resolution=r"Subtracting $m = \max(z)$ keeps every exponent $\le 0$ with zero overflow.",
            active_stage=1,
            palette=pal,
        )
        assert len(rects) == 3

        # Derivation steps that already begin with 'Step N' must not get duplicated prefixes
        kit.draw_equation_derivation(
            p,
            QtCore.QRectF(96.0, 224.0, 1728.0, 500.0),
            [
                kit.DerivationStep(
                    r"\langle f - \hat{f}, \phi_k \rangle = 0",
                    "Step 1 · Orthogonal Shadow",
                    "Error is 90° to every ϕₖ",
                )
            ],
            active_idx=0,
            palette=pal,
        )
    finally:
        p.end()
    assert not canvas.isNull()
