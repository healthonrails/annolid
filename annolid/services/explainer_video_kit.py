"""Reusable beat-synchronized explainer video production kit for Annolid.

Centralizes the common building blocks for 1920x1080 animated pedagogical /
whiteboard lecture videos so every new explainer video automatically reuses:

1. **Active Annolid PDF Speech / Voice Studio settings** (``~/.annolid/tts_settings.json``
   and named profiles in ``~/.annolid/voice_profiles.json`` via
   ``annolid.services.voice_service``) — supporting Kokoro, Pocket TTS (built-in
   voices or custom voice prompt WAVs), and Chatterbox with zero hardcoded paths.
2. **Pronunciation normalization for ML/scientific acronyms** (``mAP``, ``IoU``,
   ``AP``, ``TP/FP/FN``, ``PASCAL VOC``, ``mAP@0.5:0.95``, etc.) while keeping
   clean technical notation in ``captions.srt``.
3. **Beat-level narration timing** (``timeline.json`` with exact per-beat
   ``start_s`` / ``end_s`` / ``local_start_s`` / ``local_end_s``) + deterministic
   ``silent=True`` and ``reuse_voiceover=True`` modes.
4. **Offscreen Qt/QPainter studio board primitives** (cached dark lecture board,
   chapter stepper ribbon, scene header, soft-shadow cards, auto-sized pills,
   stacked math fractions, progressive tablet-stylus underlines/ovals/arrows,
   bounding boxes with exact IoU, and Precision–Recall axes).
5. **Deadlock-free two-pass FFmpeg encoding** (Pass 1 raw RGB24 + master WAV;
   Pass 2 lossless video copy + EBU R128 ``loudnorm`` + embedded soft English
   ``mov_text`` captions + ``+faststart``) plus QA stills, YouTube chapters,
   X/Twitter post drafts (``x_post.txt``), README generation, and
   ``ffprobe``/``volumedetect`` verification.

Heavy optional dependencies (``qtpy``, ``numpy``, TTS engines) are imported
lazily inside functions so lean ``annolid[gui]`` installs import this module
cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from annolid.domain.tutorial_video import sanitize_output_filename
from annolid.services.explainer_motion import (
    COLORMAPS_3D,
    Camera2D,
    Camera3D,
    Camera3DKeyframe,
    Camera3DTrack,
    CameraState,
    DerivationStep,
    EquationTerm,
    HistoryMilestone,
    Mesh3D,
    NotationItem,
    NumberPlane,
    RATE_FUNCTIONS,
    RateFn,
    STORY_KIND_STYLES,
    ThreeDAxes,
    ValueKeyframe,
    ValueTracker,
    array_to_colormap_qimage,
    beat_pulse,
    beat_window,
    camera_focus_rect,
    compute_backprojection,
    compute_iterative_ct_reconstruction,
    compute_radon_sinogram,
    double_smooth,
    draw_1d_signal_card,
    draw_archival_plate,
    draw_beat_stepper,
    draw_billboard_latex_3d,
    draw_callout_banner,
    draw_case_study_card,
    draw_ct_gantry_and_sinogram,
    draw_curl_loop,
    draw_curly_brace,
    draw_dual_signal_compare_card,
    draw_em_wave_3d,
    draw_equation_anatomy,
    draw_equation_derivation,
    draw_equation_showcase,
    draw_flow_node,
    draw_focus_dimmer,
    draw_function_graph,
    draw_gaussian_surface,
    draw_heatmap_panel,
    draw_history_timeline,
    draw_hounsfield_scale_bar,
    draw_kaczmarz_projection_diagram,
    draw_light_beam_cuvette,
    draw_mesh_3d,
    draw_morphing_bars,
    draw_notation_legend,
    draw_number_line,
    draw_parameter_slider,
    draw_parametric_curve_3d,
    draw_plane_3d,
    draw_point_3d,
    draw_polar_jacobian_diagram,
    draw_portrait_medallion,
    draw_quote_ribbon,
    draw_scatter_with_fit,
    draw_scene_header_with_cameo,
    draw_signal_flow,
    draw_spectrum_bar,
    draw_spheres_3d,
    draw_story_cameo,
    draw_surface_3d,
    draw_surrounding_rect,
    draw_text_box,
    draw_vector_2d,
    draw_vector_3d,
    draw_vector_field_2d,
    draw_vector_field_3d,
    draw_write_latex,
    filter_sinogram_1d,
    get_fbp_filter_curve,
    get_rate_function,
    lagged_progress,
    lerp,
    linear,
    make_cone_mesh,
    make_cube_mesh,
    make_cylinder_mesh,
    make_point_phantom,
    make_shepp_logan_phantom,
    make_sphere_mesh,
    make_torus_mesh,
    overshoot,
    rush_from,
    rush_into,
    smooth,
    smootherstep,
    spring,
    there_and_back,
    there_and_back_with_pause,
    transform_mesh_3d,
    wavelength_to_hex,
    wiggle,
)
from annolid.services.explainer_threejs_3d import (
    ThreeJSSceneConfig,
    build_threejs_lattice_object,
    build_threejs_model_object,
    build_threejs_orbit_frames,
    build_threejs_solid_object,
    build_threejs_surface_object,
    build_threejs_tube_object,
    check_threejs_capture_available,
    render_threejs_explainer_clip,
    srgb_to_linear_rgb,
)
from annolid.services.explainer_video_board import (
    ANNOLID_TEAL_BOARD_PALETTE,
    CANVAS_H,
    CANVAS_W,
    CHALKBOARD_WARM_PALETTE,
    DARK_LECTURE_PALETTE,
    DEFAULT_FPS,
    DEFAULT_XFADE_S,
    ExplainerPalette,
    PALETTES,
    THREE_BLUE_ONE_BROWN_PALETTE,
    _BG_CACHE as _BG_CACHE,
    _LATEX_CACHE as _LATEX_CACHE,
    _TEX_UNICODE_FALLBACK as _TEX_UNICODE_FALLBACK,
    _normalize_mathtext_for_mpl as _normalize_mathtext_for_mpl,
    _render_latex_qt_fallback as _render_latex_qt_fallback,
    _replace_arrow_cmd as _replace_arrow_cmd,
    _tex_to_unicode_fallback as _tex_to_unicode_fallback,
    beat_prog,
    beat_span,
    check_latex_expression,
    clamp01,
    compute_box_iou_xywh,
    compute_iou,
    draw_arrow,
    draw_bbox,
    draw_board_background,
    draw_card,
    draw_fraction,
    draw_hand_oval,
    draw_hand_underline,
    draw_latex,
    draw_latex_matrix,
    draw_pill,
    draw_pr_axes,
    draw_scene_header,
    draw_top_ribbon,
    ease_in_out,
    ease_out,
    ensure_offscreen_qt_app,
    get_explainer_palette,
    make_font,
    qcol,
    render_latex_qimage,
)
from annolid.services.explainer_video_narration import (
    BeatNarrationResult,
    BeatSpec,
    ExplainerSceneSpec,
    _DECIMAL_RE as _DECIMAL_RE,
    _DEFAULT_CHIME_FREQS as _DEFAULT_CHIME_FREQS,
    _DEFAULT_TTS_PATTERNS as _DEFAULT_TTS_PATTERNS,
    _DIGIT_WORDS as _DIGIT_WORDS,
    _beat_audio_hash as _beat_audio_hash,
    _coerce_scene_specs as _coerce_scene_specs,
    _format_srt_ts as _format_srt_ts,
    _load_cached_beat_map as _load_cached_beat_map,
    _load_existing_timeline as _load_existing_timeline,
    _make_chime_array as _make_chime_array,
    _read_mono_wav_float32 as _read_mono_wav_float32,
    _safe_filename_component as _safe_filename_component,
    _speak_decimal as _speak_decimal,
    _trim_and_fade_clip as _trim_and_fade_clip,
    describe_explainer_voice,
    normalize_tts_acronyms,
    resolve_explainer_voice_settings,
    synthesize_beat_narration,
)
from annolid.services.tutorial_video_service import (
    VideoVerificationReport,
    format_chapter_timestamp,
    verify_tutorial_video,
)
from annolid.utils.atomic_io import atomic_write_text


class ExplainerPublishBundle(tuple):
    """Generated publishing drafts from ``write_explainer_publish_bundle``.

    Subclasses ``tuple`` as ``(youtube_description_path, readme_path)`` so legacy
    2-tuple unpacking stays backwards-compatible while exposing explicit
    ``.youtube_description_path``, ``.x_post_path``, and ``.readme_path``
    attributes.
    """

    youtube_description_path: Path
    x_post_path: Path
    readme_path: Path

    def __new__(
        cls,
        youtube_description_path: Path,
        x_post_path: Path,
        readme_path: Path,
    ) -> ExplainerPublishBundle:
        obj = super().__new__(cls, (youtube_description_path, readme_path))
        obj.youtube_description_path = youtube_description_path
        obj.x_post_path = x_post_path
        obj.readme_path = readme_path
        return obj

    def to_dict(self) -> dict[str, str]:
        return {
            "youtube_description_path": str(self.youtube_description_path),
            "x_post_path": str(self.x_post_path),
            "readme_path": str(self.readme_path),
        }


@dataclass
class ExplainerVideoResult:
    """Complete verified output bundle from ``render_explainer_video``."""

    output_dir: Path
    video_path: Path | None
    thumbnail_path: Path | None
    captions_path: Path
    timeline_path: Path
    master_audio_path: Path
    qa_stills: list[Path]
    voice_description: str
    duration_s: float
    youtube_description_path: Path
    readme_path: Path
    x_post_path: Path | None = None
    verification: VideoVerificationReport | None = None
    beat_qa_stills: list[Path] = field(default_factory=list)
    contact_sheets: list[Path] = field(default_factory=list)
    receipt_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": True if self.verification is None else bool(self.verification.ok),
            "output_dir": str(self.output_dir),
            "video_path": str(self.video_path) if self.video_path else None,
            "thumbnail_path": str(self.thumbnail_path) if self.thumbnail_path else None,
            "captions_path": str(self.captions_path),
            "timeline_path": str(self.timeline_path),
            "master_audio_path": str(self.master_audio_path),
            "qa_stills": [str(p) for p in self.qa_stills],
            "beat_qa_stills": [str(p) for p in self.beat_qa_stills],
            "contact_sheets": [str(p) for p in self.contact_sheets],
            "voice_description": self.voice_description,
            "duration_s": round(float(self.duration_s), 2),
            "youtube_description_path": str(self.youtube_description_path),
            "x_post_path": str(self.x_post_path) if self.x_post_path else None,
            "readme_path": str(self.readme_path),
            "receipt_path": str(self.receipt_path) if self.receipt_path else None,
            "verification": self.verification.to_dict() if self.verification else None,
        }


# ---------------------------------------------------------------------------
# End-to-end two-pass FFmpeg composer, publish bundle, and verification
# ---------------------------------------------------------------------------
SceneRenderFn = Callable[[Any, float, Mapping[str, Mapping[str, Any]]], None]
ThumbnailRenderFn = Callable[[Any, Sequence[Mapping[str, Any]]], None]


def _qimage_to_rgb_bytes(img, width: int, height: int) -> bytes:
    import numpy as np

    bpl = img.bytesPerLine()
    ptr = img.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=height * bpl).reshape((height, bpl))
    return arr[:, : width * 3].tobytes()


def format_explainer_x_post(
    *,
    title: str,
    duration_s: float = 0.0,
    chapter_lines: Sequence[str] = (),
    description_summary: str = "",
    key_takeaways: Sequence[str] = (),
    x_hashtags: Sequence[str] = (),
) -> str:
    """Format ready-to-share X / Twitter post options for an explainer or cinema video."""
    dur_val = max(0.0, float(duration_s))
    if dur_val >= 90.0:
        dur_label = f"{dur_val / 60.0:.1f}-min"
    elif dur_val > 0.0:
        dur_label = f"{int(round(dur_val))}-sec"
    else:
        dur_label = "step-by-step"

    normalized_tags: list[str] = []
    for raw in x_hashtags:
        cleaned = str(raw or "").strip()
        if not cleaned:
            continue
        if not cleaned.startswith("#"):
            cleaned = f"#{cleaned.lstrip('#')}"
        if cleaned not in normalized_tags:
            normalized_tags.append(cleaned)
    if not normalized_tags:
        normalized_tags = ["#Annolid", "#MachineLearning", "#OpenSource"]

    bullets = [str(item).strip() for item in key_takeaways if str(item or "").strip()][
        :4
    ]
    if not bullets:
        bullets = [
            re.sub(r"^\d{1,2}:\d{2}(?::\d{2})?\s+", "", str(ln)).strip()
            for ln in chapter_lines[:4]
            if str(ln or "").strip()
        ]

    summary_clean = description_summary.strip() or (
        f"Visual step-by-step walkthrough of {title}."
    )

    lines = [
        "X / Twitter Post Options",
        "========================",
        "",
        "Option 1 (Launch Post):",
        f"{title} — {dur_label} visual walkthrough:",
        "",
    ]
    if bullets:
        lines.extend(f"{idx}. {item}" for idx, item in enumerate(bullets, start=1))
        lines.append("")
    lines.append(" ".join(normalized_tags))
    lines.extend(
        [
            "",
            "Option 2 (Short Thread Opener):",
            summary_clean,
        ]
    )
    if chapter_lines:
        lines.extend(["", "Chapters:"])
        lines.extend(f"• {ln}" for ln in chapter_lines[:6])
    lines.extend(["", " ".join(normalized_tags)])
    return "\n".join(lines) + "\n"


def write_explainer_publish_bundle(
    *,
    out_dir: Path,
    title: str,
    timeline: Mapping[str, Any],
    output_filename: str,
    description_summary: str = "",
    key_takeaways: Sequence[str] = (),
    reproduce_commands: Sequence[str] = (),
    x_hashtags: Sequence[str] = (),
    x_post_text: str = "",
) -> ExplainerPublishBundle:
    """Write ``youtube_description.txt`` (with ``MM:SS`` chapters), ``x_post.txt``, and ``README.txt``."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    scenes = list(timeline.get("scenes") or [])
    chapter_lines = [
        f"{format_chapter_timestamp(float(sc.get('start_s', 0.0)))} {sc.get('chapter_title', sc.get('id', ''))}"
        for sc in scenes
    ]

    yt_parts = [title, ""]
    if description_summary:
        yt_parts.extend([description_summary.strip(), ""])
    yt_parts.append("Chapters:")
    yt_parts.extend(chapter_lines)
    if key_takeaways:
        yt_parts.extend(["", "Key Takeaways:"])
        yt_parts.extend(f"- {item}" for item in key_takeaways)
    yt_path = out_root / "youtube_description.txt"
    atomic_write_text(yt_path, "\n".join(yt_parts) + "\n")

    dur_s = float(timeline.get("total_duration_s") or 0.0)
    x_body = (
        x_post_text.rstrip() + "\n"
        if str(x_post_text or "").strip()
        else format_explainer_x_post(
            title=title,
            duration_s=dur_s,
            chapter_lines=chapter_lines,
            description_summary=description_summary,
            key_takeaways=key_takeaways,
            x_hashtags=x_hashtags,
        )
    )
    x_post_path = out_root / "x_post.txt"
    atomic_write_text(x_post_path, x_body)

    voice_desc = str(timeline.get("voice_description") or "Annolid default voice")
    readme_lines = [
        f"{title} ({CANVAS_W}x{CANVAS_H} @ {DEFAULT_FPS} FPS)",
        "",
        f"Voiceover : {voice_desc}",
        f"Duration  : {dur_s:.1f}s",
    ]
    if reproduce_commands:
        readme_lines.extend(["", "Reproduce:"])
        readme_lines.extend(f"  {cmd}" for cmd in reproduce_commands)
    readme_lines.extend(
        [
            "",
            "Outputs:",
            f"  - {output_filename} (H.264 1080p30 + AAC stereo loudnorm + soft mov_text captions)",
            "  - thumbnail.jpg (1280x720)",
            "  - captions.srt",
            "  - qa_stills/scene_*.jpg",
            "  - voiceover/timeline.json + voiceover/master_audio.wav",
            "  - youtube_description.txt & x_post.txt",
        ]
    )
    readme_path = out_root / "README.txt"
    atomic_write_text(readme_path, "\n".join(readme_lines) + "\n")
    return ExplainerPublishBundle(yt_path, x_post_path, readme_path)


def _write_explainer_qa_and_thumbnail(
    out_root: Path,
    t_scenes: Sequence[Mapping[str, Any]],
    total_s: float,
    render_scene_frame: Callable[[int, float, float], Any],
    *,
    palette: ExplainerPalette,
    qa_frac: float,
    qa_per_beat: bool,
    qa_beat_frac: float,
    thumbnail_renderer: ThumbnailRenderFn | None,
) -> tuple[list[Path], list[Path], list[Path], Path | None]:
    """Render per-scene QA stills, optional per-beat contact sheets, and 1280x720 thumbnail."""
    from qtpy import QtCore, QtGui

    qa_dir = out_root / "qa_stills"
    qa_dir.mkdir(parents=True, exist_ok=True)
    qa_paths: list[Path] = []
    beat_qa_paths: list[Path] = []
    contact_sheets: list[Path] = []
    beats_qa_dir = qa_dir / "beats"
    if qa_per_beat:
        beats_qa_dir.mkdir(parents=True, exist_ok=True)

    for idx, sc in enumerate(t_scenes):
        safe_sc_id = _safe_filename_component(str(sc["id"]), f"scene_{idx + 1:02d}")
        t_qa = float(sc["duration_s"]) * clamp01(qa_frac)
        gprog = (float(sc["start_s"]) + t_qa) / max(total_s, 1e-3)
        img = render_scene_frame(idx, t_qa, gprog)
        qa_path = qa_dir / f"scene_{idx + 1:02d}_{safe_sc_id}.jpg"
        img.save(str(qa_path), "JPG", 92)
        qa_paths.append(qa_path)

        if qa_per_beat and sc.get("beats"):
            beat_imgs: list[tuple[str, Any]] = []
            for b_idx, beat in enumerate(sc["beats"]):
                safe_beat_id = _safe_filename_component(
                    str(beat["id"]), f"b{b_idx + 1}"
                )
                t_beat = float(beat["local_start_s"]) + float(
                    beat["duration_s"]
                ) * clamp01(qa_beat_frac)
                bgprog = (float(sc["start_s"]) + t_beat) / max(total_s, 1e-3)
                b_img = render_scene_frame(idx, t_beat, bgprog)
                b_path = (
                    beats_qa_dir
                    / f"scene_{idx + 1:02d}_{safe_sc_id}_{safe_beat_id}.jpg"
                )
                b_img.save(str(b_path), "JPG", 90)
                beat_qa_paths.append(b_path)
                beat_imgs.append((str(beat["id"]), b_img))

            cols = 2 if len(beat_imgs) > 1 else 1
            rows = int(math.ceil(len(beat_imgs) / float(cols)))
            tile_w, tile_h = 920, 518
            pad = 24
            sheet_w = cols * tile_w + (cols + 1) * pad
            sheet_h = rows * tile_h + (rows + 1) * pad + 44
            sheet = QtGui.QImage(sheet_w, sheet_h, QtGui.QImage.Format_RGB888)
            sheet.fill(QtGui.QColor(palette.bg_top))
            sp = QtGui.QPainter(sheet)
            try:
                sp.setRenderHints(
                    QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform
                )
                sp.setFont(make_font(palette.font_ui, 20, bold=True))
                sp.setPen(QtGui.QColor(palette.text))
                sp.drawText(
                    QtCore.QRectF(pad, 10, sheet_w - 2 * pad, 30),
                    QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                    f"Scene {idx + 1:02d} · {sc.get('chapter_title', sc['id'])} ({len(beat_imgs)} beats)",
                )
                for b_pos, (bid, b_img) in enumerate(beat_imgs):
                    r_i, c_i = divmod(b_pos, cols)
                    tx = pad + c_i * (tile_w + pad)
                    ty = 48 + pad + r_i * (tile_h + pad)
                    sp.drawImage(
                        QtCore.QRectF(tx, ty, tile_w, tile_h),
                        b_img,
                    )
                    sp.setPen(QtGui.QPen(qcol(palette.cyan, 0.85), 2.0))
                    sp.setBrush(QtCore.Qt.NoBrush)
                    sp.drawRect(QtCore.QRectF(tx, ty, tile_w, tile_h))
                    draw_pill(
                        sp,
                        tx + tile_w - 14.0,
                        ty + 22.0,
                        f"BEAT {bid}",
                        bg=palette.cyan,
                        bg_alpha=0.92,
                        border=palette.cyan,
                        fg="#07101D",
                        font_size=13,
                        pad_x=10.0,
                        pad_y=3.0,
                        align_right=True,
                        palette=palette,
                    )
            finally:
                sp.end()
            sheet_path = qa_dir / f"contact_sheet_{idx + 1:02d}_{safe_sc_id}.jpg"
            sheet.save(str(sheet_path), "JPG", 90)
            contact_sheets.append(sheet_path)

    thumb_path: Path | None = None
    if thumbnail_renderer is not None:
        t_img = QtGui.QImage(CANVAS_W, CANVAS_H, QtGui.QImage.Format_RGB888)
        tp = QtGui.QPainter(t_img)
        try:
            tp.setRenderHints(
                QtGui.QPainter.Antialiasing
                | QtGui.QPainter.TextAntialiasing
                | QtGui.QPainter.SmoothPixmapTransform
            )
            draw_board_background(tp, palette=palette)
            thumbnail_renderer(tp, t_scenes)
        finally:
            tp.end()
        thumb_path = out_root / "thumbnail.jpg"
        t_img.scaled(
            1280,
            720,
            QtCore.Qt.IgnoreAspectRatio,
            QtCore.Qt.SmoothTransformation,
        ).save(str(thumb_path), "JPG", 93)
    elif qa_paths:
        thumb_path = out_root / "thumbnail.jpg"
        QtGui.QImage(str(qa_paths[0])).scaled(
            1280,
            720,
            QtCore.Qt.IgnoreAspectRatio,
            QtCore.Qt.SmoothTransformation,
        ).save(str(thumb_path), "JPG", 93)

    return qa_paths, beat_qa_paths, contact_sheets, thumb_path


def render_explainer_video(
    scenes: Sequence[ExplainerSceneSpec | Mapping[str, Any]],
    scene_renderers: Mapping[str, SceneRenderFn],
    out_dir: str | Path,
    *,
    title: str,
    output_filename: str,
    brand_label: str = "EXPLAINER · STEP BY STEP",
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
    thumbnail_renderer: ThumbnailRenderFn | None = None,
    description_summary: str = "",
    key_takeaways: Sequence[str] = (),
    reproduce_commands: Sequence[str] = (),
    x_hashtags: Sequence[str] = (),
    x_post_text: str = "",
    qa_only: bool = False,
    qa_frac: float = 0.94,
    qa_per_beat: bool = False,
    qa_beat_frac: float = 0.85,
    reuse_voiceover: bool = False,
    incremental_cache: bool = False,
    silent: bool = False,
    voice_settings: Mapping[str, Any] | None = None,
    profile: str | None = None,
    engine: str | None = None,
    voice: str | None = None,
    prompt_path: str | None = None,
    speed: float | None = None,
    lang: str | None = None,
    normalize_acronyms: bool = True,
    extra_pronunciations: Mapping[str, str] | None = None,
    add_chimes: bool = True,
    fps: int = DEFAULT_FPS,
    crf: int = 18,
    preset: str = "medium",
    xfade_s: float = DEFAULT_XFADE_S,
    target_lufs: float | None = -16.0,
    verify: bool = True,
    deep_verify: bool = False,
    overwrite: bool = True,
    write_receipt: bool = True,
    progress_callback: Callable[[str], None] | None = None,
) -> ExplainerVideoResult:
    """End-to-end beat-synced explainer video render inheriting Annolid voice defaults."""
    out_root = Path(out_dir).expanduser().resolve()
    safe_name = sanitize_output_filename(output_filename)
    out_mp4 = out_root / safe_name
    if not qa_only and not overwrite and out_mp4.exists():
        raise FileExistsError(
            f"Output video already exists: {out_mp4}. "
            "Pass overwrite=True / --overwrite to replace."
        )
    out_root.mkdir(parents=True, exist_ok=True)

    scene_specs = _coerce_scene_specs(scenes)
    missing_renderers = [sc.id for sc in scene_specs if sc.id not in scene_renderers]
    if missing_renderers:
        raise ValueError(
            f"Missing scene renderer(s) for scene id(s): {', '.join(missing_renderers)}"
        )

    narration = synthesize_beat_narration(
        scene_specs,
        out_root,
        reuse_existing=reuse_voiceover,
        incremental_cache=incremental_cache,
        silent=silent,
        settings=voice_settings,
        profile=profile,
        engine=engine,
        voice=voice,
        prompt_path=prompt_path,
        speed=speed,
        lang=lang,
        normalize_acronyms=normalize_acronyms,
        extra_pronunciations=extra_pronunciations,
        add_chimes=add_chimes,
    )

    ensure_offscreen_qt_app()
    from qtpy import QtGui

    timeline = narration.timeline
    t_scenes: list[dict[str, Any]] = list(timeline["scenes"])
    total_s = float(timeline["total_duration_s"])

    def _render_scene_frame(scene_idx: int, t_local: float, global_progress: float):
        img = QtGui.QImage(CANVAS_W, CANVAS_H, QtGui.QImage.Format_RGB888)
        painter = QtGui.QPainter(img)
        try:
            painter.setRenderHints(
                QtGui.QPainter.Antialiasing
                | QtGui.QPainter.TextAntialiasing
                | QtGui.QPainter.SmoothPixmapTransform
            )
            draw_board_background(painter, palette=palette)
            draw_top_ribbon(
                painter,
                t_scenes,
                scene_idx,
                global_progress,
                brand_label=brand_label,
                palette=palette,
            )
            sc = t_scenes[scene_idx]
            beats_map = {b["id"]: b for b in sc["beats"]}
            scene_renderers[sc["id"]](painter, t_local, beats_map)
        finally:
            painter.end()
        return img

    # 1 & 2. Per-scene QA stills, optional per-beat contact sheets, and 1280x720 thumbnail
    qa_paths, beat_qa_paths, contact_sheets, thumb_path = (
        _write_explainer_qa_and_thumbnail(
            out_root,
            t_scenes,
            total_s,
            _render_scene_frame,
            palette=palette,
            qa_frac=qa_frac,
            qa_per_beat=qa_per_beat,
            qa_beat_frac=qa_beat_frac,
            thumbnail_renderer=thumbnail_renderer,
        )
    )

    # 3. Publish metadata bundle (youtube_description.txt, x_post.txt, README.txt)
    pub = write_explainer_publish_bundle(
        out_dir=out_root,
        title=title,
        timeline=timeline,
        output_filename=safe_name,
        description_summary=description_summary,
        key_takeaways=key_takeaways,
        reproduce_commands=reproduce_commands,
        x_hashtags=x_hashtags,
        x_post_text=x_post_text,
    )

    if qa_only:
        return ExplainerVideoResult(
            output_dir=out_root,
            video_path=None,
            thumbnail_path=thumb_path,
            captions_path=narration.captions_path,
            timeline_path=narration.timeline_path,
            master_audio_path=narration.master_audio_path,
            qa_stills=qa_paths,
            voice_description=narration.voice_description,
            duration_s=total_s,
            youtube_description_path=pub.youtube_description_path,
            x_post_path=pub.x_post_path,
            readme_path=pub.readme_path,
            verification=None,
            beat_qa_stills=beat_qa_paths,
            contact_sheets=contact_sheets,
        )

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found on PATH; cannot encode MP4.")

    # Pass 1: Raw RGB24 frames + master WAV only (avoids FFmpeg rawvideo+mov_text -shortest EOF hangs)
    total_frames = max(1, int(math.ceil(total_s * fps)))
    tmp_mp4 = out_root / f".{out_mp4.stem}.pass1.part.mp4"
    pass1_cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{CANVAS_W}x{CANVAS_H}",
        "-r",
        str(int(fps)),
        "-i",
        "-",
        "-i",
        str(narration.master_audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        str(preset),
        "-crf",
        str(int(crf)),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-shortest",
        str(tmp_mp4),
    ]

    t0 = time.time()
    bg_rgb = QtGui.QColor(palette.bg_top)
    with tempfile.TemporaryFile(mode="w+b") as stderr_file:
        proc = subprocess.Popen(
            pass1_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=stderr_file,
        )
        assert proc.stdin is not None
        sc_idx = 0
        cached_prev_idx = -1
        cached_prev_img = None
        write_exc: Exception | None = None
        try:
            for f_idx in range(total_frames):
                t_glob = f_idx / float(fps)
                while sc_idx + 1 < len(t_scenes) and t_glob >= float(
                    t_scenes[sc_idx]["end_s"]
                ):
                    sc_idx += 1

                sc = t_scenes[sc_idx]
                t_loc = t_glob - float(sc["start_s"])
                gprog = t_glob / max(total_s, 1e-3)
                img = _render_scene_frame(sc_idx, t_loc, gprog)

                if sc_idx > 0 and xfade_s > 0.0 and t_loc < xfade_s:
                    if cached_prev_idx != sc_idx - 1 or cached_prev_img is None:
                        prev_sc = t_scenes[sc_idx - 1]
                        prev_gprog = float(prev_sc["end_s"]) / max(total_s, 1e-3)
                        cached_prev_img = _render_scene_frame(
                            sc_idx - 1, float(prev_sc["duration_s"]), prev_gprog
                        )
                        cached_prev_idx = sc_idx - 1
                    alpha = ease_in_out(t_loc / xfade_s)
                    blended = QtGui.QImage(cached_prev_img)
                    bp = QtGui.QPainter(blended)
                    try:
                        bp.setOpacity(alpha)
                        bp.drawImage(0, 0, img)
                    finally:
                        bp.end()
                    img = blended

                if t_glob < 0.45:
                    a = 1.0 - ease_out(t_glob / 0.45)
                    fp = QtGui.QPainter(img)
                    try:
                        fp.fillRect(
                            0,
                            0,
                            CANVAS_W,
                            CANVAS_H,
                            QtGui.QColor(
                                bg_rgb.red(),
                                bg_rgb.green(),
                                bg_rgb.blue(),
                                int(round(255 * a)),
                            ),
                        )
                    finally:
                        fp.end()
                elif total_s - t_glob < 0.70:
                    a = ease_in_out(1.0 - max(0.0, total_s - t_glob) / 0.70)
                    fp = QtGui.QPainter(img)
                    try:
                        fp.fillRect(
                            0,
                            0,
                            CANVAS_W,
                            CANVAS_H,
                            QtGui.QColor(
                                bg_rgb.red(),
                                bg_rgb.green(),
                                bg_rgb.blue(),
                                int(round(255 * a)),
                            ),
                        )
                    finally:
                        fp.end()

                proc.stdin.write(_qimage_to_rgb_bytes(img, CANVAS_W, CANVAS_H))
                if progress_callback and (
                    (f_idx + 1) % (fps * 30) == 0 or f_idx + 1 == total_frames
                ):
                    progress_callback(
                        f"Encoded {f_idx + 1}/{total_frames} frames "
                        f"({100.0 * (f_idx + 1) / total_frames:.1f}%) in {time.time() - t0:.1f}s"
                    )
        except Exception as exc:
            write_exc = exc
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
            rc = proc.wait()
        if rc != 0 or write_exc is not None:
            stderr_file.seek(0)
            err = stderr_file.read().decode("utf-8", errors="replace")
            tmp_mp4.unlink(missing_ok=True)
            if rc != 0:
                raise RuntimeError(
                    f"FFmpeg Pass 1 encode failed (rc={rc}):\n{err[-1500:]}"
                ) from write_exc
            raise write_exc

    # Pass 2: Lossless video copy + optional EBU R128 loudness norm + embedded soft mov_text captions
    pass2_cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "warning",
        "-i",
        str(tmp_mp4),
        "-i",
        str(narration.captions_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0",
        "-map",
        "1:s:0",
        "-c:v",
        "copy",
    ]
    if target_lufs is not None and not silent:
        pass2_cmd.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-af",
                f"loudnorm=I={float(target_lufs):.1f}:TP=-1.5:LRA=11",
            ]
        )
    else:
        pass2_cmd.extend(["-c:a", "copy"])
    pass2_cmd.extend(
        [
            "-c:s",
            "mov_text",
            "-metadata:s:s:0",
            "language=eng",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
    )
    try:
        res = subprocess.run(
            pass2_cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"FFmpeg Pass 2 mux failed (rc={res.returncode}):\n{res.stderr[-1500:]}"
            )
    finally:
        tmp_mp4.unlink(missing_ok=True)

    verification = (
        verify_tutorial_video(
            out_mp4,
            quality_profile=("silent_preview" if silent else "dark_lecture")
            if deep_verify
            else None,
            deep_checks=deep_verify,
        )
        if verify
        else None
    )

    receipt_path: Path | None = None
    if write_receipt:
        from annolid.services.video_quality import (
            build_video_receipt,
            write_video_receipt,
        )

        rec_outputs: list[tuple[str, str | Path]] = [("rendered_video", out_mp4)]
        if thumb_path is not None and thumb_path.is_file():
            rec_outputs.append(("thumbnail", thumb_path))
        if narration.captions_path.is_file():
            rec_outputs.append(("captions_srt", narration.captions_path))
        receipt = build_video_receipt(
            workflow="explainer_video",
            intent=f"Render explainer video '{title}' ({len(t_scenes)} scenes)",
            base_dir=out_root,
            inputs=[
                ("timeline", narration.timeline_path),
                ("master_audio", narration.master_audio_path),
            ],
            outputs=rec_outputs,
            operations=[
                {
                    "op": "synthesize_beat_narration",
                    "silent": bool(silent),
                    "reuse_voiceover": bool(reuse_voiceover),
                    "voice_description": narration.voice_description,
                },
                {
                    "op": "encode_explainer_two_pass",
                    "width": CANVAS_W,
                    "height": CANVAS_H,
                    "fps": int(fps),
                    "crf": int(crf),
                    "preset": str(preset),
                    "target_lufs": target_lufs if not silent else None,
                    "scenes_count": len(t_scenes),
                },
            ],
            guardrails={
                "overwrite": bool(overwrite),
                "deep_verify": bool(deep_verify),
                "quality_profile": "silent_preview" if silent else "dark_lecture",
            },
            quality=verification.to_dict() if verification is not None else None,
            review_artifacts={
                "thumbnail": str(thumb_path) if thumb_path else None,
                "qa_stills": [str(p) for p in qa_paths],
                "contact_sheets": [str(p) for p in contact_sheets],
                "captions_srt": str(narration.captions_path),
            },
        )
        receipt_path = write_video_receipt(receipt, out_root / "video_receipt.json")

    return ExplainerVideoResult(
        output_dir=out_root,
        video_path=out_mp4,
        thumbnail_path=thumb_path,
        captions_path=narration.captions_path,
        timeline_path=narration.timeline_path,
        master_audio_path=narration.master_audio_path,
        qa_stills=qa_paths,
        voice_description=narration.voice_description,
        duration_s=total_s,
        youtube_description_path=pub.youtube_description_path,
        x_post_path=pub.x_post_path,
        readme_path=pub.readme_path,
        verification=verification,
        beat_qa_stills=beat_qa_paths,
        contact_sheets=contact_sheets,
        receipt_path=receipt_path,
    )


_DRY_OPENER_RE = re.compile(
    r"^\s*(?:hello\s+everyone|hi\s+everyone|welcome\s+back|in\s+this\s+video\s+we\s+(?:will|are\s+going\s+to)|today\s+we\s+(?:will|are\s+going\s+to))",
    re.IGNORECASE,
)


def audit_scene_beats(
    scenes: Sequence[ExplainerSceneSpec | Mapping[str, Any]],
    *,
    max_words_per_beat: int = 55,
    max_beats_per_scene: int = 6,
    max_words_per_scene: int = 175,
) -> dict[str, Any]:
    """Run a 1-concept-per-step pacing, frame-density & storytelling craft audit on bespoke scenes."""
    specs = _coerce_scene_specs(scenes)
    warnings: list[str] = []
    story_notes: list[str] = []
    total_beats = 0
    total_words = 0
    question_beats = 0
    crowded_scenes = 0
    isolated_history_scenes: list[str] = []
    for s_idx, sc in enumerate(specs):
        sc_kind = str(sc.step_kind or "").strip().lower()
        sc_id_low = str(sc.id or "").strip().lower()
        if sc_kind == "history_timeline" or (
            s_idx == 1 and ("history" in sc_id_low or "timeline" in sc_id_low)
        ):
            isolated_history_scenes.append(sc.id)
        if len(sc.beats) > max_beats_per_scene:
            crowded_scenes += 1
            warnings.append(
                f"Scene '{sc.id}' has {len(sc.beats)} beats (>{max_beats_per_scene}); split into two spacious slides instead of crowding one frame."
            )
        scene_words = 0
        for b_idx, b in enumerate(sc.beats):
            total_beats += 1
            cap = str(b.caption or "").strip()
            words = len(cap.split())
            total_words += words
            scene_words += words
            if "?" in cap:
                question_beats += 1
            if s_idx == 0 and b_idx == 0 and _DRY_OPENER_RE.search(cap):
                story_notes.append(
                    "Opening beat starts with a generic lecture opener — hook viewers immediately with a concrete human puzzle, paradox, or historical scene."
                )
            if words > max_words_per_beat:
                warnings.append(
                    f"Scene '{sc.id}' beat '{b.id}' has {words} words (>{max_words_per_beat}); consider splitting for calmer pacing."
                )
        if scene_words > max_words_per_scene:
            crowded_scenes += 1
            warnings.append(
                f"Scene '{sc.id}' packs {scene_words} spoken words (>{max_words_per_scene}) into one frame — consider adding another slide for visual breathing room."
            )
    if isolated_history_scenes and len(specs) >= 4:
        story_notes.append(
            f"Scene '{isolated_history_scenes[0]}' looks like a front-loaded standalone history slide — prefer weaving historical moments naturally into the concept slides they unlocked plus real-world failure/triumph stories."
        )
    if len(specs) >= 3 and question_beats == 0:
        story_notes.append(
            "No curiosity questions detected in narration — posing 1–3 crisp questions pulls viewers actively through the discovery arc."
        )
    return {
        "scenes": len(specs),
        "beats": total_beats,
        "words": total_words,
        "estimated_duration_s": round(total_words / 2.6 + len(specs) * 1.4, 1),
        "question_beats": question_beats,
        "crowded_scenes": crowded_scenes,
        "warnings": warnings,
        "story_notes": story_notes,
    }


def run_explainer_cli_script(
    scenes: Sequence[ExplainerSceneSpec | Mapping[str, Any]],
    scene_renderers: Mapping[str, SceneRenderFn],
    out_dir: str | Path,
    *,
    title: str,
    output_filename: str,
    brand_label: str = "EXPLAINER · STEP BY STEP",
    palette: ExplainerPalette = THREE_BLUE_ONE_BROWN_PALETTE,
    thumbnail_renderer: ThumbnailRenderFn | None = None,
    description_summary: str = "",
    key_takeaways: Sequence[str] = (),
    reproduce_commands: Sequence[str] = (),
    x_hashtags: Sequence[str] = (),
    x_post_text: str = "",
    extra_pronunciations: Mapping[str, str] | None = None,
    argv: Sequence[str] | None = None,
) -> int:
    """Drop-in standard CLI runner for bespoke explainer ``build_video.py`` scripts.

    Eliminates repetitive ``argparse`` boilerplate while supporting:
    ``--audit-only``, ``--qa-only``, ``--qa-per-beat``, ``--synthesize-only``,
    ``--reuse-voiceover``, ``--no-cache``, ``--silent``, ``--profile``,
    ``--engine``, ``--voice``, ``--speed``, ``--fps``, ``--preset``.
    """
    import argparse

    parser = argparse.ArgumentParser(description=f"Build explainer video: {title}")
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Print scene/beat pacing audit and exit.",
    )
    parser.add_argument(
        "--check-tts",
        action="store_true",
        help="Print caption vs normalized TTS spoken string for every beat and exit.",
    )
    parser.add_argument(
        "--qa-only",
        action="store_true",
        help="Render QA stills and thumbnail only (skip MP4 encoding).",
    )
    parser.add_argument(
        "--qa-per-beat",
        action="store_true",
        help="Also save per-beat QA stills and scene contact sheets.",
    )
    parser.add_argument(
        "--synthesize-only",
        action="store_true",
        help="Synthesize beat narration & timeline.json only.",
    )
    parser.add_argument(
        "--reuse-voiceover",
        action="store_true",
        help="Reuse cached timeline / unchanged beat WAVs via content hash.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable incremental per-beat cache and force fresh TTS.",
    )
    parser.add_argument(
        "--silent",
        action="store_true",
        help="Use deterministic silent audio timing.",
    )
    parser.add_argument(
        "--profile", default=None, help="Optional Annolid voice profile."
    )
    parser.add_argument("--engine", default=None, help="Optional TTS engine override.")
    parser.add_argument("--voice", default=None, help="Optional voice ID override.")
    parser.add_argument(
        "--speed", type=float, default=None, help="Optional speech speed."
    )
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Video FPS.")
    parser.add_argument("--crf", type=int, default=18, help="H.264 CRF quality.")
    parser.add_argument("--preset", default="medium", help="FFmpeg x264 preset.")
    parser.add_argument(
        "--deep-verify",
        action="store_true",
        help="Run deep FFmpeg quality gates (EBU R128, black/freeze/silence, A/V drift).",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Fail closed instead of overwriting an existing rendered MP4.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    audit = audit_scene_beats(scenes)
    if args.audit_only:
        print(json.dumps(audit, indent=2, ensure_ascii=False))
        return 0
    if args.check_tts:
        specs = _coerce_scene_specs(scenes)
        rows = []
        for sc in specs:
            for b in sc.beats:
                spoken = (
                    b.tts
                    if b.tts is not None
                    else normalize_tts_acronyms(
                        b.caption, extra_pronunciations=extra_pronunciations
                    )
                )
                rows.append(
                    {
                        "scene": sc.id,
                        "beat": b.id,
                        "words": len(b.caption.split()),
                        "caption": b.caption,
                        "spoken": spoken,
                    }
                )
        print(json.dumps({"beats": rows, "audit": audit}, indent=2, ensure_ascii=False))
        return 0
    for warn in audit["warnings"]:
        print(f"[pacing tip] {warn}", flush=True)

    if args.synthesize_only:
        nar = synthesize_beat_narration(
            scenes,
            out_dir,
            reuse_existing=bool(args.reuse_voiceover) and not bool(args.no_cache),
            incremental_cache=not bool(args.no_cache),
            silent=bool(args.silent),
            profile=args.profile,
            engine=args.engine,
            voice=args.voice,
            speed=args.speed,
            extra_pronunciations=extra_pronunciations,
            progress_callback=lambda i, n, msg: print(f"[{i}/{n}] {msg}", flush=True),
        )
        print(
            json.dumps(
                {
                    "ok": True,
                    "voice_description": nar.voice_description,
                    "total_duration_s": round(nar.total_duration_s, 2),
                    "timeline_path": str(nar.timeline_path),
                    "master_audio_path": str(nar.master_audio_path),
                    "captions_path": str(nar.captions_path),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    result = render_explainer_video(
        scenes,
        scene_renderers,
        out_dir,
        title=title,
        output_filename=output_filename,
        brand_label=brand_label,
        palette=palette,
        thumbnail_renderer=thumbnail_renderer,
        description_summary=description_summary,
        key_takeaways=key_takeaways,
        reproduce_commands=reproduce_commands,
        x_hashtags=x_hashtags,
        x_post_text=x_post_text,
        qa_only=bool(args.qa_only),
        qa_per_beat=bool(args.qa_per_beat),
        reuse_voiceover=bool(args.reuse_voiceover) and not bool(args.no_cache),
        incremental_cache=not bool(args.no_cache),
        silent=bool(args.silent),
        profile=args.profile,
        engine=args.engine,
        voice=args.voice,
        speed=args.speed,
        extra_pronunciations=extra_pronunciations,
        fps=int(args.fps),
        crf=int(args.crf),
        preset=str(args.preset),
        deep_verify=bool(args.deep_verify),
        overwrite=not bool(args.no_overwrite),
        progress_callback=lambda msg: print(msg, flush=True),
    )
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    if result.verification is not None and not result.verification.ok:
        return 1
    return 0


__all__ = [
    "ANNOLID_TEAL_BOARD_PALETTE",
    "BeatNarrationResult",
    "BeatSpec",
    "CANVAS_H",
    "CANVAS_W",
    "CHALKBOARD_WARM_PALETTE",
    "COLORMAPS_3D",
    "Camera2D",
    "Camera3D",
    "Camera3DKeyframe",
    "Camera3DTrack",
    "CameraState",
    "DARK_LECTURE_PALETTE",
    "DEFAULT_FPS",
    "DEFAULT_XFADE_S",
    "DerivationStep",
    "EquationTerm",
    "ExplainerPalette",
    "ExplainerPublishBundle",
    "ExplainerSceneSpec",
    "ExplainerVideoResult",
    "HistoryMilestone",
    "Mesh3D",
    "NotationItem",
    "NumberPlane",
    "PALETTES",
    "RATE_FUNCTIONS",
    "RateFn",
    "STORY_KIND_STYLES",
    "THREE_BLUE_ONE_BROWN_PALETTE",
    "ThreeDAxes",
    "ThreeJSSceneConfig",
    "ValueKeyframe",
    "ValueTracker",
    "array_to_colormap_qimage",
    "audit_scene_beats",
    "beat_prog",
    "beat_pulse",
    "beat_span",
    "beat_window",
    "build_threejs_lattice_object",
    "build_threejs_model_object",
    "build_threejs_orbit_frames",
    "build_threejs_solid_object",
    "build_threejs_surface_object",
    "build_threejs_tube_object",
    "camera_focus_rect",
    "check_latex_expression",
    "check_threejs_capture_available",
    "clamp01",
    "compute_backprojection",
    "compute_box_iou_xywh",
    "compute_iou",
    "compute_iterative_ct_reconstruction",
    "compute_radon_sinogram",
    "describe_explainer_voice",
    "double_smooth",
    "draw_1d_signal_card",
    "draw_archival_plate",
    "draw_arrow",
    "draw_bbox",
    "draw_beat_stepper",
    "draw_billboard_latex_3d",
    "draw_board_background",
    "draw_callout_banner",
    "draw_card",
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
    "draw_fraction",
    "draw_function_graph",
    "draw_gaussian_surface",
    "draw_hand_oval",
    "draw_hand_underline",
    "draw_heatmap_panel",
    "draw_history_timeline",
    "draw_hounsfield_scale_bar",
    "draw_kaczmarz_projection_diagram",
    "draw_latex",
    "draw_latex_matrix",
    "draw_light_beam_cuvette",
    "draw_mesh_3d",
    "draw_morphing_bars",
    "draw_notation_legend",
    "draw_number_line",
    "draw_parameter_slider",
    "draw_parametric_curve_3d",
    "draw_pill",
    "draw_plane_3d",
    "draw_point_3d",
    "draw_polar_jacobian_diagram",
    "draw_portrait_medallion",
    "draw_pr_axes",
    "draw_quote_ribbon",
    "draw_scatter_with_fit",
    "draw_scene_header",
    "draw_scene_header_with_cameo",
    "draw_signal_flow",
    "draw_spectrum_bar",
    "draw_spheres_3d",
    "draw_story_cameo",
    "draw_surface_3d",
    "draw_surrounding_rect",
    "draw_text_box",
    "draw_top_ribbon",
    "draw_vector_2d",
    "draw_vector_3d",
    "draw_vector_field_2d",
    "draw_vector_field_3d",
    "draw_write_latex",
    "ease_in_out",
    "ease_out",
    "ensure_offscreen_qt_app",
    "filter_sinogram_1d",
    "format_explainer_x_post",
    "get_explainer_palette",
    "get_fbp_filter_curve",
    "get_rate_function",
    "lagged_progress",
    "lerp",
    "linear",
    "make_cone_mesh",
    "make_cube_mesh",
    "make_cylinder_mesh",
    "make_font",
    "make_point_phantom",
    "make_shepp_logan_phantom",
    "make_sphere_mesh",
    "make_torus_mesh",
    "normalize_tts_acronyms",
    "overshoot",
    "qcol",
    "render_explainer_video",
    "render_latex_qimage",
    "render_threejs_explainer_clip",
    "resolve_explainer_voice_settings",
    "run_explainer_cli_script",
    "rush_from",
    "rush_into",
    "smooth",
    "smootherstep",
    "spring",
    "srgb_to_linear_rgb",
    "synthesize_beat_narration",
    "there_and_back",
    "there_and_back_with_pause",
    "transform_mesh_3d",
    "wavelength_to_hex",
    "wiggle",
    "write_explainer_publish_bundle",
]
