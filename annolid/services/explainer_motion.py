"""Manim / 3Blue1Brown-inspired motion, equation anatomy, and math visualization engine.

Provides composable, zero-boilerplate primitives for beat-synchronized
1920x1080 concept explainer videos rendered through Annolid's offscreen
Qt/``QPainter`` studio pipeline (no external Manim/Cairo/LaTeX install needed):

1. **Manim-style rate functions & lagged choreography**:
   ``smooth``, ``smootherstep``, ``rush_into``, ``rush_from``,
   ``there_and_back``, ``there_and_back_with_pause``, ``overshoot``,
   ``spring``, ``wiggle``, ``double_smooth``, ``lagged_progress``,
   ``beat_window``, ``beat_pulse``.
2. **Continuous keyframed variables & 2D camera**:
   :class:`ValueTracker` (animate parameters smoothly across beats while
   graphs, bars, tangent lines, and readouts update continuously at 30 FPS)
   and :class:`Camera2D` (smooth pan/zoom camera transforms on ``QPainter``).
3. **Andrew Ng + 3Blue1Brown pedagogical primitives**:
   - :class:`EquationTerm` / :func:`draw_equation_anatomy` — split any hard
     equation into color-coded LaTeX components, spotlight ONE component at a
     time (dimming inactive terms, tracing a glowing ``SurroundingRectangle``
     + cubic-Bézier ``Brace`` + intuition & worked-number callout).
   - :class:`DerivationStep` / :func:`draw_equation_derivation` — progressive
     step-by-step algebraic transformations with reason pills & write reveal.
   - :class:`HistoryMilestone` / :func:`draw_history_timeline` — animated
     historical timeline grounding *who* invented an idea and *why*.
4. **3Blue1Brown mathematical worlds & dynamics**:
   - :class:`NumberPlane` with animated grid creation and real-time 2x2
     linear-transformation grid warping (``draw_transformed_grid``).
   - :func:`draw_function_graph` (progressive ``Create`` trace, shaded area,
     Riemann rectangles, live tangent line & slope readout).
   - :func:`draw_number_line`, :func:`draw_vector_2d`, :func:`draw_curly_brace`,
     :func:`draw_surrounding_rect`, :func:`draw_focus_dimmer`,
     :func:`draw_write_latex`, :func:`draw_parameter_slider`,
     :func:`draw_morphing_bars`, :func:`draw_flow_node`, :func:`draw_signal_flow`.

All ``qtpy`` / ``matplotlib`` / ``numpy`` imports remain lazy so lean
``annolid[gui]`` installs import this module with zero overhead.
"""

from __future__ import annotations

from annolid.services.explainer_motion_core import (
    Camera2D,
    CameraState,
    DerivationStep,
    EquationTerm,
    HistoryMilestone,
    NotationItem,
    RATE_FUNCTIONS,
    RateFn,
    ValueKeyframe,
    ValueTracker,
    _clamp01 as _clamp01,
    _resolve_palette as _resolve_palette,
    beat_pulse,
    beat_window,
    camera_focus_rect,
    double_smooth,
    draw_beat_stepper,
    draw_callout_banner,
    draw_curly_brace,
    draw_equation_anatomy,
    draw_equation_derivation,
    draw_equation_showcase,
    draw_focus_dimmer,
    draw_notation_legend,
    draw_surrounding_rect,
    draw_text_box,
    draw_write_latex,
    get_rate_function,
    lagged_progress,
    lerp,
    linear,
    overshoot,
    rush_from,
    rush_into,
    smooth,
    smootherstep,
    spring,
    there_and_back,
    there_and_back_with_pause,
    wiggle,
)
from annolid.services.explainer_motion_physics import (
    _field_magnitude_color as _field_magnitude_color,
    _lerp_hex_color as _lerp_hex_color,
    draw_curl_loop,
    draw_em_wave_3d,
    draw_gaussian_surface,
    draw_light_beam_cuvette,
    draw_scatter_with_fit,
    draw_spectrum_bar,
    draw_vector_field_2d,
    wavelength_to_hex,
)
from annolid.services.explainer_motion_story import (
    STORY_KIND_STYLES,
    _STORY_IMAGE_CACHE as _STORY_IMAGE_CACHE,
    _draw_cover_image_in_rect as _draw_cover_image_in_rect,
    _initials_for_name as _initials_for_name,
    _load_story_qimage as _load_story_qimage,
    draw_archival_plate,
    draw_case_study_card,
    draw_history_timeline,
    draw_portrait_medallion,
    draw_quote_ribbon,
    draw_scene_header_with_cameo,
    draw_story_cameo,
)
from annolid.services.explainer_motion_tomography import (
    _HEATMAP_QIMAGE_CACHE as _HEATMAP_QIMAGE_CACHE,
    _bilinear_sample_2d as _bilinear_sample_2d,
    _fbp_ramp_weights as _fbp_ramp_weights,
    _tv_denoise_2d as _tv_denoise_2d,
    array_to_colormap_qimage,
    compute_backprojection,
    compute_iterative_ct_reconstruction,
    compute_radon_sinogram,
    draw_1d_signal_card,
    draw_ct_gantry_and_sinogram,
    draw_dual_signal_compare_card,
    draw_heatmap_panel,
    draw_hounsfield_scale_bar,
    draw_kaczmarz_projection_diagram,
    draw_polar_jacobian_diagram,
    filter_sinogram_1d,
    get_fbp_filter_curve,
    make_point_phantom,
    make_shepp_logan_phantom,
)
from annolid.services.explainer_motion_worlds import (
    NumberPlane,
    draw_flow_node,
    draw_function_graph,
    draw_morphing_bars,
    draw_number_line,
    draw_parameter_slider,
    draw_signal_flow,
    draw_vector_2d,
)

__all__ = [
    "Camera2D",
    "CameraState",
    "DerivationStep",
    "EquationTerm",
    "HistoryMilestone",
    "NotationItem",
    "NumberPlane",
    "RATE_FUNCTIONS",
    "RateFn",
    "STORY_KIND_STYLES",
    "ValueKeyframe",
    "ValueTracker",
    "array_to_colormap_qimage",
    "beat_pulse",
    "beat_window",
    "camera_focus_rect",
    "compute_backprojection",
    "compute_iterative_ct_reconstruction",
    "compute_radon_sinogram",
    "double_smooth",
    "draw_1d_signal_card",
    "draw_archival_plate",
    "draw_beat_stepper",
    "draw_callout_banner",
    "draw_case_study_card",
    "draw_ct_gantry_and_sinogram",
    "draw_curl_loop",
    "draw_curly_brace",
    "draw_dual_signal_compare_card",
    "draw_em_wave_3d",
    "draw_equation_anatomy",
    "draw_equation_derivation",
    "draw_equation_showcase",
    "draw_flow_node",
    "draw_focus_dimmer",
    "draw_function_graph",
    "draw_gaussian_surface",
    "draw_heatmap_panel",
    "draw_history_timeline",
    "draw_hounsfield_scale_bar",
    "draw_kaczmarz_projection_diagram",
    "draw_light_beam_cuvette",
    "draw_morphing_bars",
    "draw_notation_legend",
    "draw_number_line",
    "draw_parameter_slider",
    "draw_polar_jacobian_diagram",
    "draw_portrait_medallion",
    "draw_quote_ribbon",
    "draw_scatter_with_fit",
    "draw_scene_header_with_cameo",
    "draw_signal_flow",
    "draw_spectrum_bar",
    "draw_story_cameo",
    "draw_surrounding_rect",
    "draw_text_box",
    "draw_vector_2d",
    "draw_vector_field_2d",
    "draw_write_latex",
    "filter_sinogram_1d",
    "get_fbp_filter_curve",
    "get_rate_function",
    "lagged_progress",
    "lerp",
    "linear",
    "make_point_phantom",
    "make_shepp_logan_phantom",
    "overshoot",
    "rush_from",
    "rush_into",
    "smooth",
    "smootherstep",
    "spring",
    "there_and_back",
    "there_and_back_with_pause",
    "wavelength_to_hex",
    "wiggle",
]
