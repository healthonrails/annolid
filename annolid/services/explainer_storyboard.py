"""3Blue1Brown + Andrew Ng declarative storyboard renderer & live preview engine.

Turns :class:`annolid.domain.explainer_video.ExplainerStoryboardSpec` into:
1. Real-time single-frame ``QImage`` previews for the desktop **Explainer Video
   Studio** live timeline scrubber (with optional interactive ``ValueTracker``
   parameter override).
2. Beat-synchronized 1080p animated MP4 lectures, per-beat QA contact sheets,
   thumbnails, SRT captions, and YouTube/X publishing drafts via
   :mod:`annolid.services.explainer_video_kit`.

All ``qtpy`` / ``matplotlib`` / ``numpy`` imports stay lazy so lean CLI and
agent-tool imports remain fast and dependency-free.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from annolid.domain.explainer_video import (
    ExplainerStoryboardSpec,
    HistoricalFigure,
    StoryAside,
    StoryboardBeatSpec,
    StoryboardSceneSpec,
    compile_safe_math_expr,
    compile_safe_math_expr_nd,
    load_explainer_storyboard,
    validate_explainer_storyboard,
)
from annolid.domain.tutorial_video import estimate_narration_duration_s
from annolid.services.explainer_motion import (
    Camera2D,
    CameraState,
    DerivationStep,
    EquationTerm,
    HistoryMilestone,
    NotationItem,
    NumberPlane,
    STORY_KIND_STYLES,
    ValueTracker,
    draw_act_interlude,
    draw_archival_plate,
    draw_beat_stepper,
    draw_callout_banner,
    draw_case_study_card,
    draw_equation_anatomy,
    draw_equation_derivation,
    draw_equation_showcase,
    draw_flow_node,
    draw_function_graph,
    draw_history_timeline,
    draw_morphing_bars,
    draw_notation_legend,
    draw_number_line,
    draw_parameter_slider,
    draw_prediction_challenge,
    draw_quote_ribbon,
    draw_signal_flow,
    draw_story_cameo,
    draw_text_box,
    draw_vector_2d,
    draw_write_latex,
    lagged_progress,
    lerp,
    smooth,
)
from annolid.services.explainer_video_kit import (
    BeatNarrationResult,
    BeatSpec,
    CANVAS_H,
    CANVAS_W,
    ExplainerPalette,
    ExplainerSceneSpec,
    ExplainerVideoResult,
    beat_prog,
    clamp01,
    draw_ambient_stage_life,
    draw_board_background,
    draw_card,
    draw_pill,
    draw_scene_header,
    draw_top_ribbon,
    ensure_offscreen_qt_app,
    get_explainer_palette,
    render_explainer_video,
    synthesize_beat_narration,
)

# ---------------------------------------------------------------------------
# Color & timeline helpers
# ---------------------------------------------------------------------------


def _resolve_accent(accent: str | None, palette: ExplainerPalette) -> str:
    raw = str(accent or "").strip()
    if raw.startswith("#"):
        return raw
    mapping = {
        "cyan": palette.cyan,
        "blue": palette.cyan,
        "amber": palette.amber,
        "yellow": palette.amber,
        "gold": palette.amber,
        "green": palette.green,
        "red": palette.red,
        "coral": palette.red,
        "violet": palette.violet,
        "purple": palette.violet,
        "teal": palette.teal,
        "text": palette.text,
    }
    return mapping.get(raw.lower(), palette.cyan)


def storyboard_to_scene_specs(
    spec: ExplainerStoryboardSpec,
) -> list[ExplainerSceneSpec]:
    """Convert a declarative storyboard into ``ExplainerSceneSpec`` objects for TTS/render."""
    out: list[ExplainerSceneSpec] = []
    for sc in spec.scenes:
        beats = tuple(
            BeatSpec(
                id=b.id,
                caption=b.caption,
                tts=b.tts,
                pause_after_s=float(b.pause_after_s),
                focus=b.focus,
            )
            for b in sc.beats
        )
        out.append(
            ExplainerSceneSpec(
                id=sc.id,
                chapter_title=sc.chapter_title,
                short_tab=sc.short_tab,
                beats=beats,
                lead_in_s=float(sc.lead_in_s),
                tail_pad_s=float(sc.tail_pad_s),
                step_kind=sc.template,
                concept_goal=sc.concept_goal,
                act=sc.act,
                transition=sc.transition,
            )
        )
    return out


def estimate_storyboard_timeline(
    spec: ExplainerStoryboardSpec,
) -> dict[str, Any]:
    """Build a fast deterministic timeline (zero TTS) for live GUI scrubbing & preview."""
    cursor = 0.0
    scenes_out: list[dict[str, Any]] = []
    for sc in spec.scenes:
        sc_start = cursor
        cursor += max(0.0, float(sc.lead_in_s))
        beat_recs: list[dict[str, Any]] = []
        for idx, b in enumerate(sc.beats):
            dur = max(1.4, float(estimate_narration_duration_s(b.caption)))
            b_start = cursor
            b_end = cursor + dur
            beat_recs.append(
                {
                    "id": b.id,
                    "start_s": round(b_start, 4),
                    "end_s": round(b_end, 4),
                    "local_start_s": round(b_start - sc_start, 4),
                    "local_end_s": round(b_end - sc_start, 4),
                    "duration_s": round(dur, 4),
                    "caption": b.caption,
                    "focus": b.focus,
                }
            )
            cursor = b_end
            if idx < len(sc.beats) - 1 and b.pause_after_s > 0.0:
                cursor += float(b.pause_after_s)
        cursor += max(0.0, float(sc.tail_pad_s))
        sc_entry: dict[str, Any] = {
            "id": sc.id,
            "chapter_title": sc.chapter_title,
            "short_tab": sc.short_tab,
            "start_s": round(sc_start, 4),
            "end_s": round(cursor, 4),
            "duration_s": round(cursor - sc_start, 4),
            "beats": beat_recs,
        }
        if str(sc.act or "").strip():
            sc_entry["act"] = str(sc.act).strip()
        if str(sc.transition or "crossfade").strip().lower() != "crossfade":
            sc_entry["transition"] = str(sc.transition).strip().lower()
        scenes_out.append(sc_entry)
    return {
        "schema_version": "2.0",
        "total_duration_s": round(max(cursor, 0.1), 4),
        "scenes": scenes_out,
    }


def _active_beat_info(
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
) -> tuple[int, StoryboardBeatSpec | None, float]:
    """Return ``(active_beat_idx, beat_spec, beat_enter_progress)`` at ``t_local``."""
    if not sc.beats:
        return -1, None, 0.0
    active_i = 0
    for idx, b in enumerate(sc.beats):
        meta = beats.get(b.id)
        if meta is None:
            continue
        if float(t_local) >= float(meta["local_start_s"]) - 1e-4:
            active_i = idx
    active_b = sc.beats[active_i]
    enter = (
        beat_prog(t_local, beats, active_b.id, ramp_s=0.60)
        if active_b.id in beats
        else 1.0
    )
    return active_i, active_b, smooth(enter)


def _build_scene_tracker(
    sc: StoryboardSceneSpec,
    *,
    default_initial: float = 0.0,
    param_override: float | None = None,
) -> ValueTracker:
    pl = sc.payload or {}
    init_val = float(pl.get("param_initial", default_initial))
    tracker = ValueTracker(init_val, override=param_override)
    for b in sc.beats:
        if b.param_target is not None:
            tracker.animate_to(
                b.id,
                float(b.param_target),
                frac_start=float(b.param_frac_start),
                frac_end=float(b.param_frac_end),
            )
    return tracker


# ---------------------------------------------------------------------------
# 13 Animated 3Blue1Brown + Andrew Ng + Documentary Scene Template Renderers
# ---------------------------------------------------------------------------


def _draw_storyboard_header(
    p: Any,
    sc: StoryboardSceneSpec,
    default_eyebrow: str,
    accent: str,
    palette: ExplainerPalette,
) -> None:
    """Draw a scene header that automatically leaves room for a top-right woven cameo."""
    has_aside = sc.story_aside is not None and bool(
        sc.story_aside.anecdote
        or sc.story_aside.quote
        or sc.story_aside.figure_id
        or sc.story_aside.name
    )
    draw_scene_header(
        p,
        sc.eyebrow or default_eyebrow,
        sc.chapter_title,
        accent,
        max_width=1196.0 if has_aside else 1768.0,
        title_size=34 if has_aside else 38,
        palette=palette,
    )


def _parse_notation_items(
    raw_items: Any,
    default_accent: str,
    palette: ExplainerPalette,
) -> list[NotationItem]:
    items: list[NotationItem] = []
    for raw in raw_items or ():
        if not isinstance(raw, Mapping):
            continue
        sym = str(raw.get("symbol_tex") or raw.get("symbol") or "").strip()
        if not sym:
            continue
        items.append(
            NotationItem(
                symbol_tex=sym,
                name=str(raw.get("name") or raw.get("label") or sym),
                meaning=str(raw.get("meaning") or raw.get("intuition") or ""),
                color=_resolve_accent(raw.get("color") or default_accent, palette),
                domain=str(raw.get("domain") or raw.get("units") or ""),
                example=str(raw.get("example") or ""),
            )
        )
    return items


def _render_equation_notation(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    *,
    param_override: float | None = None,
) -> None:
    """Dedicated uncrowded slide pairing a hero LaTeX equation with a symbol glossary."""
    from qtpy import QtCore

    _ = param_override
    pl = sc.payload or {}
    acc = _resolve_accent(sc.accent, palette)
    _draw_storyboard_header(p, sc, "EQUATION & NOTATION GUIDE", acc, palette)
    b_idx, active_b, b_enter = _active_beat_info(sc, t_local, beats)
    draw_beat_stepper(
        p,
        182.0,
        184.0,
        max(0, b_idx),
        max(1, len(sc.beats)),
        accent=acc,
        palette=palette,
    )

    eq_tex = str(pl.get("formula_tex") or pl.get("tex") or "").strip()
    notation = _parse_notation_items(pl.get("notation"), acc, palette)
    b0_id = sc.beats[0].id if sc.beats else None
    enter = (
        smooth(beat_prog(t_local, beats, b0_id, ramp_s=0.70)) if b0_id in beats else 1.0
    )

    active_not_idx: int | None = None
    if notation and active_b is not None and active_b.focus is not None:
        raw_focus = str(active_b.focus).strip()
        try:
            active_not_idx = max(0, min(len(notation) - 1, int(raw_focus)))
        except ValueError:
            for idx, item in enumerate(notation):
                if raw_focus in (item.symbol_tex, item.name):
                    active_not_idx = idx
                    break
    elif notation and len(sc.beats) > 1 and b_idx > 0:
        active_not_idx = min(len(notation) - 1, b_idx - 1)

    draw_equation_showcase(
        p,
        QtCore.QRectF(76.0, 224.0, 1768.0, 736.0),
        eq_tex or r"f(x)",
        badge=str(pl.get("equation_name") or "EQUATION & NOTATION"),
        subtitle=str(pl.get("subtitle") or sc.concept_goal),
        notation=notation,
        active_notation_idx=active_not_idx,
        progress=max(enter, b_enter),
        accent=acc,
        font_size=34,
        palette=palette,
    )


def _render_title_hook(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    *,
    param_override: float | None = None,
) -> None:
    from qtpy import QtCore

    _ = param_override
    pl = sc.payload or {}
    acc = _resolve_accent(sc.accent, palette)
    _draw_storyboard_header(p, sc, "STEP 1 · CURIOSITY HOOK", acc, palette)

    b0_id = sc.beats[0].id if sc.beats else None
    b1_id = sc.beats[1].id if len(sc.beats) > 1 else b0_id
    p0 = (
        smooth(beat_prog(t_local, beats, b0_id, ramp_s=0.65)) if b0_id in beats else 1.0
    )
    p1 = (
        smooth(beat_prog(t_local, beats, b1_id, ramp_s=0.80)) if b1_id in beats else 1.0
    )

    # Generous central curiosity card (no visual clutter!)
    hero_rect = QtCore.QRectF(110.0, 232.0, 1700.0, 520.0)
    draw_card(
        p,
        hero_rect,
        fill=palette.panel,
        fill_alpha=0.90,
        border=acc,
        border_alpha=0.82 * p0,
        border_w=2.2,
        radius=22.0,
        glow=acc,
        palette=palette,
    )

    question = str(pl.get("question") or sc.concept_goal or sc.chapter_title)
    draw_text_box(
        p,
        QtCore.QRectF(170.0, 276.0, 1580.0, 108.0),
        question,
        size=34,
        bold=True,
        color=palette.text,
        align="center",
        valign="center",
        alpha=p0,
        dy=(1.0 - p0) * 18.0,
        parse_math=True,
        palette=palette,
    )

    hero_tex = str(pl.get("hero_tex") or "").strip()
    if hero_tex:
        eq_box = QtCore.QRectF(280.0, 412.0, 1360.0, 186.0)
        draw_card(
            p,
            eq_box,
            fill=palette.bg_top,
            fill_alpha=0.88 * p1,
            border=palette.amber,
            border_alpha=0.72 * p1,
            border_w=1.8,
            radius=18.0,
            palette=palette,
        )
        draw_write_latex(
            p,
            960.0,
            505.0,
            hero_tex,
            progress=p1,
            font_size=34,
            color=palette.amber,
            max_width=1260.0,
            spark_color=acc,
        )

    subtitle = str(pl.get("subtitle") or "")
    if subtitle:
        draw_text_box(
            p,
            QtCore.QRectF(190.0, 628.0, 1540.0, 74.0),
            subtitle,
            size=22,
            bold=False,
            color=palette.subtext,
            align="center",
            valign="center",
            alpha=p1,
            parse_math=True,
            palette=palette,
        )

    era_note = str(pl.get("era_note") or "")
    if era_note:
        draw_callout_banner(
            p,
            QtCore.QRectF(110.0, 792.0, 1700.0, 148.0),
            badge="HISTORICAL SPARK & BIG PICTURE",
            body=era_note,
            accent=palette.amber,
            progress=p1,
            palette=palette,
            body_size=21,
            parse_math=True,
        )


def _render_history_timeline(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    *,
    param_override: float | None = None,
    asset_root: Path | None = None,
) -> None:
    from qtpy import QtCore

    _ = param_override
    pl = sc.payload or {}
    acc = _resolve_accent(sc.accent, palette)
    _draw_storyboard_header(
        p, sc, "HISTORICAL LINEAGE · WHY IT WAS INVENTED", acc, palette
    )
    raw_ms = list(pl.get("milestones") or ())
    milestones = [
        HistoryMilestone(
            year=str(m.get("year") or ""),
            person=str(m.get("person") or ""),
            title=str(m.get("title") or ""),
            detail=str(m.get("detail") or ""),
            color=_resolve_accent(m.get("color") or acc, palette),
            era_tag=str(m.get("era_tag") or ""),
            formula_tex=str(m.get("formula_tex") or ""),
            key_insight=str(m.get("key_insight") or ""),
            portrait_path=_resolve_asset_path(
                str(m.get("portrait_path") or ""), asset_root
            ),
            years=str(m.get("years") or ""),
            location=str(m.get("location") or ""),
            life_note=str(m.get("life_note") or ""),
        )
        for m in raw_ms
    ]
    if not milestones:
        return

    b_idx, active_b, b_enter = _active_beat_info(sc, t_local, beats)
    active_ms_idx = min(len(milestones) - 1, max(0, b_idx))
    if active_b is not None and active_b.focus is not None:
        try:
            active_ms_idx = max(0, min(len(milestones) - 1, int(active_b.focus)))
        except ValueError:
            for i, m in enumerate(milestones):
                if active_b.focus in (m.year, m.person, m.title):
                    active_ms_idx = i
                    break

    draw_history_timeline(
        p,
        QtCore.QRectF(72.0, 232.0, 1776.0, 710.0),
        milestones,
        active_idx=active_ms_idx,
        progress=b_enter,
        palette=palette,
    )


def _render_equation_anatomy(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    *,
    param_override: float | None = None,
) -> None:
    from qtpy import QtCore

    _ = param_override
    pl = sc.payload or {}
    acc = _resolve_accent(sc.accent, palette)
    _draw_storyboard_header(
        p, sc, "EQUATION ANATOMY · ONE COMPONENT AT A TIME", acc, palette
    )
    raw_terms = list(pl.get("terms") or ())
    terms = [
        EquationTerm(
            id=str(tm.get("id") or f"t{i}"),
            tex=str(tm.get("tex") or ""),
            label=str(tm.get("label") or ""),
            intuition=str(tm.get("intuition") or ""),
            color=_resolve_accent(tm.get("color") or acc, palette),
            example=str(tm.get("example") or ""),
            brace_side=str(tm.get("brace_side") or "bottom"),
            operator_before=str(tm.get("operator_before") or ""),
        )
        for i, tm in enumerate(raw_terms)
    ]
    if not terms:
        return

    b0_id = sc.beats[0].id if sc.beats else None
    reveal = (
        smooth(beat_prog(t_local, beats, b0_id, ramp_s=0.75)) if b0_id in beats else 1.0
    )
    _b_idx, active_b, b_enter = _active_beat_info(sc, t_local, beats)
    active_term_id = active_b.focus if active_b is not None else None
    valid_ids = {tm.id for tm in terms}
    if active_term_id not in valid_ids:
        active_term_id = None

    # Hero Equation Stage Card
    stage_rect = QtCore.QRectF(76.0, 224.0, 1768.0, 396.0)
    draw_card(
        p,
        stage_rect,
        fill=palette.panel,
        fill_alpha=0.92,
        border=acc,
        border_alpha=0.75,
        border_w=2.0,
        radius=20.0,
        palette=palette,
    )
    eq_name = str(pl.get("equation_name") or "CORE EQUATION ANATOMY")
    draw_pill(
        p,
        106.0,
        258.0,
        eq_name,
        bg=acc,
        bg_alpha=0.20,
        border=acc,
        fg=acc,
        font_size=14,
        align_left=True,
        palette=palette,
    )

    callout_rect = QtCore.QRectF(76.0, 656.0, 1768.0, 290.0)
    notation = _parse_notation_items(pl.get("notation"), acc, palette)
    if notation:
        callout_rect = QtCore.QRectF(76.0, 640.0, 1768.0, 166.0)
    draw_equation_anatomy(
        p,
        960.0,
        406.0,
        terms,
        active_term_id=active_term_id,
        reveal_progress=reveal,
        highlight_progress=b_enter,
        font_size=34,
        scale=0.62,
        max_width=1620.0,
        show_all_braces=(active_term_id is None),
        callout_rect=callout_rect,
        parse_math=True,
        palette=palette,
    )

    # When viewing the full equation overview (focus=None), show clean component legend
    if active_term_id is None:
        overview_body = str(
            pl.get("synthesis_note")
            or sc.concept_goal
            or "Each color marks a distinct physical or mathematical job — we will spotlight them one by one."
        )
        draw_callout_banner(
            p,
            callout_rect,
            badge="BIG PICTURE · HOW THE PIECES FIT",
            headline=f"{len(terms)} Color-Coded Components",
            body=overview_body,
            accent=acc,
            progress=reveal,
            palette=palette,
            body_size=20 if notation else 21,
            parse_math=True,
        )
    if notation:
        draw_notation_legend(
            p,
            QtCore.QRectF(76.0, 822.0, 1768.0, 142.0),
            notation[:4],
            title="SYMBOL KEY",
            progress=reveal,
            accent=acc,
            palette=palette,
        )


def _render_equation_derivation(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    *,
    param_override: float | None = None,
) -> None:
    from qtpy import QtCore

    _ = param_override
    pl = sc.payload or {}
    acc = _resolve_accent(sc.accent, palette)
    _draw_storyboard_header(p, sc, "STEP-BY-STEP DERIVATION", acc, palette)
    raw_steps = list(pl.get("steps") or ())
    steps = [
        DerivationStep(
            tex=str(st.get("tex") or ""),
            title=str(st.get("title") or ""),
            reason=str(st.get("reason") or ""),
            color=_resolve_accent(st.get("color") or "text", palette),
            accent=_resolve_accent(st.get("accent") or acc, palette),
            highlight_note=str(st.get("highlight_note") or ""),
        )
        for st in raw_steps
    ]
    if not steps:
        return

    b_idx, active_b, b_enter = _active_beat_info(sc, t_local, beats)
    active_step_idx = min(len(steps) - 1, max(0, b_idx))
    if active_b is not None and active_b.focus is not None:
        try:
            active_step_idx = max(0, min(len(steps) - 1, int(active_b.focus)))
        except ValueError:
            pass

    notation = _parse_notation_items(pl.get("notation"), acc, palette)
    deriv_h = 564.0 if notation else 728.0
    draw_equation_derivation(
        p,
        QtCore.QRectF(110.0, 224.0, 1700.0, deriv_h),
        steps,
        active_idx=active_step_idx,
        step_progress=b_enter,
        max_visible=3,
        palette=palette,
    )
    if notation:
        draw_notation_legend(
            p,
            QtCore.QRectF(110.0, 806.0, 1700.0, 148.0),
            notation[:4],
            title="NOTATION KEY",
            progress=b_enter if b_idx == 0 else 1.0,
            accent=acc,
            palette=palette,
        )


def _render_intuition_visual(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    *,
    param_override: float | None = None,
) -> None:
    from qtpy import QtCore

    pl = sc.payload or {}
    acc = _resolve_accent(sc.accent, palette)
    _draw_storyboard_header(
        p, sc, "LIVE INTUITION · VALUETRACKER DYNAMICS", acc, palette
    )

    b0_id = sc.beats[0].id if sc.beats else None
    enter = (
        smooth(beat_prog(t_local, beats, b0_id, ramp_s=0.65)) if b0_id in beats else 1.0
    )
    tracker = _build_scene_tracker(
        sc, default_initial=1.0, param_override=param_override
    )
    val = tracker.value_at(t_local, beats)

    mode = str(pl.get("mode") or "softmax_bars").strip().lower()
    param_label = str(pl.get("param_label") or "Parameter")
    p_min = float(pl.get("param_min", 0.0))
    p_max = float(pl.get("param_max", 5.0))
    p_fmt = str(pl.get("param_fmt") or "{:.2f}")

    # Top live ValueTracker dial + prompt
    draw_parameter_slider(
        p,
        QtCore.QRectF(80.0, 224.0, 920.0, 126.0),
        param_label,
        val,
        p_min,
        p_max,
        color=acc,
        fmt=p_fmt,
        subtitle=str(pl.get("prompt") or ""),
        alpha=enter,
        palette=palette,
    )

    # Right metric readout box
    metric_rect = QtCore.QRectF(1036.0, 224.0, 804.0, 126.0)
    if mode == "softmax_bars":
        raw_logits = list(
            pl.get("logits")
            or [
                {"label": "Cat (z=2.0)", "value": 2.0, "color": palette.green},
                {"label": "Dog (z=1.0)", "value": 1.0, "color": palette.cyan},
                {"label": "Fox (z=0.0)", "value": 0.0, "color": palette.amber},
            ]
        )
        T = max(0.08, float(val))
        scaled = [float(item["value"]) / T for item in raw_logits]
        m = max(scaled)
        exps = [math.exp(s - m) for s in scaled]
        total = max(sum(exps), 1e-9)
        probs = [e / total for e in exps]
        entropy = -sum(pr * math.log2(max(pr, 1e-12)) for pr in probs)
        max_ent = math.log2(max(len(probs), 2))
        regime = (
            "COLD · Near Hard Argmax"
            if T < 0.55
            else (
                "HOT · Flat Exploratory" if T > 2.2 else "BALANCED · Standard Softmax"
            )
        )
        draw_callout_banner(
            p,
            metric_rect,
            badge=regime,
            headline=f"Entropy H(p) = {entropy:.2f} / {max_ent:.2f} bits",
            body=f"Scaled logits z/T = [{', '.join(f'{s:.2f}' for s in scaled)}]",
            accent=palette.cyan
            if T < 0.55
            else (palette.amber if T > 2.2 else palette.green),
            progress=enter,
            palette=palette,
            body_size=17,
        )

        # Main live morphing probability bars card
        bars_card = QtCore.QRectF(80.0, 382.0, 1760.0, 412.0)
        draw_card(
            p,
            bars_card,
            fill=palette.panel,
            fill_alpha=0.92,
            border=acc,
            border_alpha=0.78,
            border_w=2.0,
            radius=20.0,
            palette=palette,
        )
        bar_items = [
            (
                str(item.get("label") or f"Class {i + 1}"),
                probs[i],
                _resolve_accent(item.get("color") or acc, palette),
            )
            for i, item in enumerate(raw_logits)
        ]
        draw_morphing_bars(
            p,
            bars_card.adjusted(44.0, 20.0, -44.0, -18.0),
            bar_items,
            max_val=1.0,
            progress=enter,
            value_fmt="{:.1%}",
            title="Live Probability Distribution  p(T) = softmax(z / T)",
            palette=palette,
        )
    elif mode == "number_line":
        draw_callout_banner(
            p,
            metric_rect,
            badge="LIVE READOUT",
            headline=p_fmt.format(val),
            body=str(pl.get("prompt") or sc.concept_goal),
            accent=acc,
            progress=enter,
            palette=palette,
            body_size=17,
        )
        nl_card = QtCore.QRectF(80.0, 382.0, 1760.0, 412.0)
        draw_card(
            p, nl_card, fill=palette.panel, border=acc, radius=20.0, palette=palette
        )
        draw_number_line(
            p,
            160.0,
            1760.0,
            588.0,
            p_min,
            p_max,
            step=max(0.5, (p_max - p_min) / 8.0),
            markers=[(val, p_fmt.format(val), acc)],
            highlight_interval=(p_min, val, acc),
            progress=enter,
            palette=palette,
        )
    else:
        raw_bars = list(pl.get("bar_items") or ())
        draw_callout_banner(
            p,
            metric_rect,
            badge="LIVE PARAMETER",
            headline=p_fmt.format(val),
            body=str(pl.get("prompt") or sc.concept_goal),
            accent=acc,
            progress=enter,
            palette=palette,
            body_size=17,
        )
        bars_card = QtCore.QRectF(80.0, 382.0, 1760.0, 412.0)
        draw_card(
            p, bars_card, fill=palette.panel, border=acc, radius=20.0, palette=palette
        )
        bar_items = [
            (
                str(it.get("label") or f"Item {i + 1}"),
                float(it.get("value", 0.5)) * max(0.05, val),
                _resolve_accent(it.get("color") or acc, palette),
            )
            for i, it in enumerate(raw_bars)
        ]
        max_v = max([v for _, v, _ in bar_items] + [1.0])
        draw_morphing_bars(
            p,
            bars_card.adjusted(44.0, 20.0, -44.0, -18.0),
            bar_items,
            max_val=max_v,
            progress=enter,
            value_fmt="{:.2f}",
            palette=palette,
        )

    insight = str(pl.get("insight_note") or sc.concept_goal)
    if insight:
        draw_callout_banner(
            p,
            QtCore.QRectF(80.0, 822.0, 1760.0, 134.0),
            badge="INTUITION & EXAMPLE",
            body=insight,
            accent=palette.green,
            progress=enter,
            palette=palette,
            body_size=20,
            parse_math=True,
        )


def _render_function_dynamics(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    *,
    param_override: float | None = None,
) -> None:
    from qtpy import QtCore

    pl = sc.payload or {}
    acc = _resolve_accent(sc.accent, palette)
    _draw_storyboard_header(p, sc, "LIVE FUNCTION DYNAMICS", acc, palette)
    b0_id = sc.beats[0].id if sc.beats else None
    enter = (
        smooth(beat_prog(t_local, beats, b0_id, ramp_s=0.75)) if b0_id in beats else 1.0
    )
    tracker = _build_scene_tracker(
        sc, default_initial=1.0, param_override=param_override
    )
    p_val = tracker.value_at(t_local, beats)

    expr = str(pl.get("expr") or "sin(p * x)")
    fn_2d = compile_safe_math_expr(expr)
    sec_expr = str(pl.get("secondary_expr") or "").strip()
    sec_fn = compile_safe_math_expr(sec_expr) if sec_expr else None

    xr = tuple(float(v) for v in (pl.get("x_range") or (-4.0, 4.0, 1.0)))
    yr = tuple(float(v) for v in (pl.get("y_range") or (-2.5, 2.5, 1.0)))
    plane_rect = QtCore.QRectF(96.0, 232.0, 1120.0, 696.0)
    plane = NumberPlane(
        plane_rect,
        x_range=(xr[0], xr[1], xr[2] if len(xr) > 2 else 1.0),
        y_range=(yr[0], yr[1], yr[2] if len(yr) > 2 else 1.0),
        x_label=str(pl.get("x_label") or "x"),
        y_label=str(pl.get("y_label") or "y"),
        grid_color=palette.cyan,
        axis_color=palette.text,
    )
    plane.draw(p, progress=enter, palette=palette)

    param_mode = str(pl.get("param_mode") or "curve_param").strip().lower()
    riemann_n = (
        int(round(max(2.0, p_val)))
        if param_mode == "riemann"
        else int(pl.get("riemann_n", 0))
    )
    tangent_x = (
        p_val
        if (param_mode == "tangent_x" or bool(pl.get("show_tangent", False)))
        else None
    )
    curve_param = 1.0 if param_mode in ("tangent_x", "riemann") else p_val

    if sec_fn is not None:
        draw_function_graph(
            p,
            plane,
            lambda x: sec_fn(x, curve_param),
            progress=enter,
            color=palette.violet,
            width=2.6,
            glow=False,
            show_tracer=False,
            palette=palette,
        )

    draw_function_graph(
        p,
        plane,
        lambda x: fn_2d(x, curve_param),
        progress=enter,
        color=acc,
        width=4.0,
        glow=True,
        fill_under=bool(pl.get("fill_under", False)),
        riemann_n=riemann_n,
        tangent_x=tangent_x,
        tangent_color=palette.green,
        palette=palette,
    )

    # Right side panel: formula + live ValueTracker slider + intuition note
    rx = 1252.0
    rw = 596.0
    formula_tex = str(pl.get("formula_tex") or "")
    cur_y = 232.0
    if formula_tex:
        f_rect = QtCore.QRectF(rx, cur_y, rw, 160.0)
        draw_card(
            p, f_rect, fill=palette.panel, border=acc, radius=18.0, palette=palette
        )
        draw_write_latex(
            p,
            rx + rw * 0.5,
            cur_y + 82.0,
            formula_tex,
            progress=enter,
            font_size=24,
            color=palette.text,
            max_width=rw - 40.0,
            spark_color=acc,
        )
        cur_y += 186.0

    draw_parameter_slider(
        p,
        QtCore.QRectF(rx, cur_y, rw, 134.0),
        str(pl.get("param_label") or pl.get("param_name") or "Parameter"),
        p_val,
        float(pl.get("param_min", -3.0)),
        float(pl.get("param_max", 3.0)),
        color=acc,
        fmt=str(pl.get("param_fmt") or "{:.2f}"),
        alpha=enter,
        palette=palette,
    )
    cur_y += 160.0

    insight = str(pl.get("insight_note") or sc.concept_goal)
    if insight:
        draw_callout_banner(
            p,
            QtCore.QRectF(rx, cur_y, rw, max(180.0, 928.0 - cur_y)),
            badge="GEOMETRIC INSIGHT",
            body=insight,
            accent=palette.green,
            progress=enter,
            palette=palette,
            body_size=19,
            parse_math=True,
        )


def _render_linear_transform(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    *,
    param_override: float | None = None,
) -> None:
    from qtpy import QtCore

    pl = sc.payload or {}
    acc = _resolve_accent(sc.accent, palette)
    _draw_storyboard_header(p, sc, "LINEAR TRANSFORMATION", acc, palette)
    b0_id = sc.beats[0].id if sc.beats else None
    enter = (
        smooth(beat_prog(t_local, beats, b0_id, ramp_s=0.65)) if b0_id in beats else 1.0
    )
    tracker = _build_scene_tracker(
        sc, default_initial=0.0, param_override=param_override
    )
    warp_u = clamp01(tracker.value_at(t_local, beats))

    raw_mat = pl.get("matrix") or [[2.0, 1.0], [0.0, 1.5]]
    mat = (
        (float(raw_mat[0][0]), float(raw_mat[0][1])),
        (float(raw_mat[1][0]), float(raw_mat[1][1])),
    )
    xr = tuple(float(v) for v in (pl.get("x_range") or (-4.0, 5.0, 1.0)))
    yr = tuple(float(v) for v in (pl.get("y_range") or (-3.0, 4.0, 1.0)))
    plane = NumberPlane(
        QtCore.QRectF(96.0, 232.0, 1120.0, 696.0),
        x_range=(xr[0], xr[1], xr[2] if len(xr) > 2 else 1.0),
        y_range=(yr[0], yr[1], yr[2] if len(yr) > 2 else 1.0),
        grid_color=palette.cyan,
        axis_color=palette.text,
        equal_aspect=True,
    )
    det = plane.draw_transformed_grid(
        p,
        mat,
        progress=warp_u,
        grid_color=palette.cyan,
        i_hat_color=palette.green,
        j_hat_color=palette.red,
        area_color=palette.amber,
        palette=palette,
    )

    test_vec = pl.get("test_vector")
    if isinstance(test_vec, Sequence) and len(test_vec) == 2:
        vx0, vy0 = float(test_vec[0]), float(test_vec[1])
        u = smooth(warp_u)
        a = lerp(1.0, mat[0][0], u)
        b = lerp(0.0, mat[0][1], u)
        c = lerp(0.0, mat[1][0], u)
        d = lerp(1.0, mat[1][1], u)
        draw_vector_2d(
            p,
            plane,
            a * vx0 + b * vy0,
            c * vx0 + d * vy0,
            color=palette.amber,
            label="A·v",
            width=3.6,
            palette=palette,
        )

    # Right sidebar: matrix card + warp slider + determinant readout + insight
    rx, rw = 1252.0, 596.0
    m_card = QtCore.QRectF(rx, 232.0, rw, 176.0)
    draw_card(p, m_card, fill=palette.panel, border=acc, radius=18.0, palette=palette)
    from annolid.services.explainer_video_kit import draw_latex_matrix

    draw_latex_matrix(
        p,
        rx + rw * 0.5,
        322.0,
        [
            [(f"{mat[0][0]:g}", palette.green), (f"{mat[0][1]:g}", palette.red)],
            [(f"{mat[1][0]:g}", palette.green), (f"{mat[1][1]:g}", palette.red)],
        ],
        font_size=26,
        alpha=enter,
    )
    draw_parameter_slider(
        p,
        QtCore.QRectF(rx, 430.0, rw, 130.0),
        "Transformation Morph  I → A",
        warp_u,
        0.0,
        1.0,
        color=palette.amber,
        fmt="{:.0%}",
        subtitle=f"Instantaneous Area Scale  det = {det:+.2f}",
        alpha=enter,
        palette=palette,
    )
    insight = str(pl.get("insight_note") or sc.concept_goal)
    draw_callout_banner(
        p,
        QtCore.QRectF(rx, 586.0, rw, 342.0),
        badge="DETERMINANT & BASIS VECTORS",
        headline=f"det(A) = {det:+.2f}",
        body=insight,
        accent=palette.green,
        progress=enter,
        palette=palette,
        body_size=19,
        parse_math=True,
    )


def _render_scene_3d_sidebar(
    p: Any,
    sc: StoryboardSceneSpec,
    pl: Mapping[str, Any],
    *,
    mode: str,
    pval: float,
    det_3d: float | None,
    acc: str,
    enter: float,
    palette: ExplainerPalette,
) -> None:
    """Draw the right-hand equation/matrix, ValueTracker slider, and insight cards for ``scene_3d``."""
    from qtpy import QtCore

    rx, rw = 1252.0, 596.0
    f_card = QtCore.QRectF(rx, 232.0, rw, 176.0)
    draw_card(p, f_card, fill=palette.panel, border=acc, radius=18.0, palette=palette)

    formula_tex = str(pl.get("formula_tex") or "").strip()
    if mode == "linear_transform_3d" and not formula_tex:
        from annolid.services.explainer_video_kit import draw_latex_matrix

        raw_mat = pl.get("matrix") or [
            [1.4, 0.4, 0.0],
            [0.0, 1.1, 0.3],
            [0.2, 0.0, 0.9],
        ]
        cols = (palette.green, palette.red, palette.amber)
        rows_fmt = [
            [(f"{float(raw_mat[r_i][c_i]):g}", cols[c_i]) for c_i in range(3)]
            for r_i in range(3)
        ]
        draw_latex_matrix(
            p,
            rx + rw * 0.5,
            320.0,
            rows_fmt,
            font_size=22,
            alpha=enter,
            max_width=rw - 48.0,
            max_height=140.0,
        )
    elif formula_tex:
        draw_write_latex(
            p,
            rx + rw * 0.5,
            320.0,
            formula_tex,
            progress=enter,
            font_size=24,
            color=palette.text,
            max_width=rw - 48.0,
            max_height=140.0,
        )
    else:
        draw_text_box(
            p,
            f_card,
            mode.replace("_", " ").upper(),
            size=24,
            bold=True,
            color=acc,
            align="center",
            valign="center",
            palette=palette,
        )

    p_label = str(
        pl.get("param_label")
        or (
            "Transformation Morph  I → M"
            if mode == "linear_transform_3d"
            else "Parameter p"
        )
    )
    p_min = float(pl.get("param_min", 0.0 if mode == "linear_transform_3d" else 0.2))
    p_max = float(pl.get("param_max", 1.0 if mode == "linear_transform_3d" else 4.0))
    p_fmt = str(
        pl.get("param_fmt") or ("{:.0%}" if mode == "linear_transform_3d" else "{:.2f}")
    )
    sub_txt = (
        f"Instantaneous 3D Volume Scale  det(M) = {det_3d:+.2f}"
        if det_3d is not None
        else str(pl.get("param_subtitle") or "Driven live by ValueTracker")
    )
    draw_parameter_slider(
        p,
        QtCore.QRectF(rx, 430.0, rw, 130.0),
        p_label,
        pval,
        p_min,
        p_max,
        color=palette.amber,
        fmt=p_fmt,
        subtitle=sub_txt,
        alpha=enter,
        palette=palette,
    )

    insight = str(pl.get("insight_note") or sc.concept_goal)
    badge_txt = (
        "3D VOLUME & BASIS VECTORS"
        if mode == "linear_transform_3d"
        else "3D GEOMETRIC INTUITION"
    )
    headline_txt = (
        f"det(M) = {det_3d:+.2f}"
        if det_3d is not None
        else str(pl.get("headline") or "")
    )
    draw_callout_banner(
        p,
        QtCore.QRectF(rx, 586.0, rw, 342.0),
        badge=badge_txt,
        headline=headline_txt,
        body=insight,
        accent=acc,
        progress=enter,
        palette=palette,
        body_size=19,
        parse_math=True,
    )


def _render_scene_3d(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    *,
    param_override: float | None = None,
    asset_root: Path | None = None,
) -> None:
    """Render interactive Manim-style 3D surfaces, curves, fields, warps, solids, or Three.js clips."""
    import numpy as np
    from qtpy import QtCore

    from annolid.services.explainer_motion_3d import (
        Camera3D,
        ThreeDAxes,
        draw_billboard_latex_3d,
        draw_mesh_3d,
        draw_parametric_curve_3d,
        draw_point_3d,
        draw_surface_3d,
        draw_vector_3d,
        draw_vector_field_3d,
        make_cone_mesh,
        make_cube_mesh,
        make_cylinder_mesh,
        make_sphere_mesh,
        make_torus_mesh,
        transform_mesh_3d,
    )

    pl = sc.payload or {}
    acc = _resolve_accent(sc.accent, palette)
    _draw_storyboard_header(p, sc, "LIVE 3D GEOMETRY & DYNAMICS", acc, palette)

    b0_id = sc.beats[0].id if sc.beats else None
    enter = (
        smooth(beat_prog(t_local, beats, b0_id, ramp_s=0.70)) if b0_id in beats else 1.0
    )
    mode = str(pl.get("mode") or "surface").strip().lower()
    default_init = 0.0 if mode == "linear_transform_3d" else 1.0
    tracker = _build_scene_tracker(
        sc, default_initial=default_init, param_override=param_override
    )
    pval = tracker.value_at(t_local, beats)

    # 3D stage panel on left + live formula/slider/insight sidebar on right
    stage_rect = QtCore.QRectF(88.0, 232.0, 1132.0, 696.0)
    draw_card(
        p,
        stage_rect,
        fill=palette.bg_top,
        border=palette.border,
        border_w=1.8,
        radius=20.0,
        palette=palette,
    )
    vp = QtCore.QRectF(
        stage_rect.left() + 14.0,
        stage_rect.top() + 14.0,
        stage_rect.width() - 28.0,
        stage_rect.height() - 28.0,
    )

    phi_deg = float(pl.get("phi_deg", 64.0))
    theta_start = float(pl.get("theta_deg", -48.0))
    orbit_dps = float(pl.get("orbit_deg_per_s", 14.0))
    cam_dist = float(pl.get("camera_distance", 6.2))
    cam_zoom = float(pl.get("camera_zoom", 1.0))
    ortho = bool(pl.get("orthographic", False))
    cam = Camera3D(
        phi_deg=phi_deg,
        theta_deg=theta_start + orbit_dps * float(t_local),
        distance=cam_dist,
        zoom=cam_zoom,
        orthographic=ortho,
    )

    xr = tuple(float(v) for v in (pl.get("x_range") or (-2.5, 2.5, 1.0)))
    yr = tuple(float(v) for v in (pl.get("y_range") or (-2.5, 2.5, 1.0)))
    zr = tuple(float(v) for v in (pl.get("z_range") or (-1.5, 1.5, 0.5)))
    axes = ThreeDAxes(
        x_range=(xr[0], xr[1], xr[2] if len(xr) > 2 else 1.0),
        y_range=(yr[0], yr[1], yr[2] if len(yr) > 2 else 1.0),
        z_range=(zr[0], zr[1], zr[2] if len(zr) > 2 else 0.5),
        x_label=str(pl.get("x_label") or "x"),
        y_label=str(pl.get("y_label") or "y"),
        z_label=str(pl.get("z_label") or "z"),
    )
    colormap = str(pl.get("colormap") or "3b1b_cyan_gold")
    show_axes = bool(pl.get("show_axes", mode != "threejs_clip"))
    det_3d: float | None = None

    if mode == "threejs_clip":
        raw_clip = str(pl.get("threejs_clip_path") or "").strip()
        clip_path = Path(raw_clip).expanduser()
        if not clip_path.is_absolute() and asset_root is not None:
            clip_path = (asset_root / clip_path).resolve()
        if clip_path.exists():
            from annolid.services.cinema_video_kit import (
                VideoClipReader,
                draw_cover_image,
            )

            reader = VideoClipReader(clip_path)
            try:
                qimg = reader.get_at_time(
                    float(t_local),
                    fps=float(pl.get("clip_fps", 30.0)),
                    loop=bool(pl.get("loop", True)),
                )
            finally:
                reader.close()
            if qimg is not None:
                draw_cover_image(p, qimg, vp, radius=14.0, opacity=enter)
            else:
                draw_text_box(
                    p,
                    vp,
                    f"Unable to decode 3D clip frame: {clip_path.name}",
                    size=22,
                    color=palette.subtext,
                    align="center",
                    valign="center",
                    palette=palette,
                )
        else:
            draw_text_box(
                p,
                vp,
                f"3D WebGL clip not rendered yet: {clip_path.name}",
                size=22,
                color=palette.subtext,
                align="center",
                valign="center",
                palette=palette,
            )
    else:
        if show_axes:
            axes.draw(
                p,
                vp,
                cam,
                progress=enter,
                show_floor_grid=bool(pl.get("show_floor_grid", True)),
                palette=palette,
            )

        if mode == "surface":
            fn = compile_safe_math_expr_nd(
                str(pl.get("expr") or "cos(p * r) * exp(-0.18 * r**2)")
            )
            m_expr = str(pl.get("morph_expr") or "").strip()
            m_fn = compile_safe_math_expr_nd(m_expr) if m_expr else None
            draw_surface_3d(
                p,
                vp,
                cam,
                axes,
                height_fn=lambda xv, yv: fn(x=xv, y=yv, p=pval),
                morph_height_fn=(
                    (lambda xv, yv: m_fn(x=xv, y=yv, p=pval))
                    if m_fn is not None
                    else None
                ),
                morph_t=clamp01(pval) if m_fn is not None else 0.0,
                u_steps=int(pl.get("u_steps", 24)),
                v_steps=int(pl.get("v_steps", 24)),
                colormap=colormap,
                alpha=float(pl.get("alpha", 0.88)),
                wireframe=bool(pl.get("wireframe", True)),
                progress=enter,
                highlight_u=(
                    float(pl["highlight_u"])
                    if pl.get("highlight_u") is not None
                    else None
                ),
                highlight_v=(
                    float(pl["highlight_v"])
                    if pl.get("highlight_v") is not None
                    else None
                ),
                highlight_color=palette.amber,
            )
        elif mode == "parametric_surface":
            fx = compile_safe_math_expr_nd(str(pl.get("x_expr") or "cos(u) * sin(v)"))
            fy = compile_safe_math_expr_nd(str(pl.get("y_expr") or "sin(u) * sin(v)"))
            fz = compile_safe_math_expr_nd(str(pl.get("z_expr") or "cos(v)"))
            ur = tuple(float(v) for v in (pl.get("u_range") or (0.0, 2.0 * math.pi)))
            vr = tuple(float(v) for v in (pl.get("v_range") or (0.0, math.pi)))
            draw_surface_3d(
                p,
                vp,
                cam,
                axes,
                parametric_fn=lambda uv, vv: (
                    fx(u=uv, v=vv, p=pval),
                    fy(u=uv, v=vv, p=pval),
                    fz(u=uv, v=vv, p=pval),
                ),
                u_range=(ur[0], ur[1]),
                v_range=(vr[0], vr[1]),
                u_steps=int(pl.get("u_steps", 26)),
                v_steps=int(pl.get("v_steps", 20)),
                colormap=colormap,
                alpha=float(pl.get("alpha", 0.88)),
                wireframe=bool(pl.get("wireframe", True)),
                progress=enter,
            )
        elif mode == "parametric_curve":
            fx = compile_safe_math_expr_nd(str(pl.get("x_expr") or "1.5 * cos(t)"))
            fy = compile_safe_math_expr_nd(str(pl.get("y_expr") or "1.5 * sin(t)"))
            fz = compile_safe_math_expr_nd(
                str(pl.get("z_expr") or "0.22 * p * t - 1.0")
            )
            tr = tuple(float(v) for v in (pl.get("t_range") or (0.0, 4.0 * math.pi)))
            draw_parametric_curve_3d(
                p,
                vp,
                cam,
                lambda tv: (
                    fx(t=tv, p=pval),
                    fy(t=tv, p=pval),
                    fz(t=tv, p=pval),
                ),
                t_range=(tr[0], tr[1]),
                axes=axes,
                steps=int(pl.get("steps", 140)),
                color=acc,
                color_end=palette.amber,
                width=float(pl.get("line_width", 3.8)),
                progress=enter,
                show_tracer=bool(pl.get("show_tracer", True)),
                show_tangent=bool(pl.get("show_tangent", True)),
            )
        elif mode == "vector_field_3d":
            fx = compile_safe_math_expr_nd(str(pl.get("fx_expr") or "-y * p"))
            fy = compile_safe_math_expr_nd(str(pl.get("fy_expr") or "x * p"))
            fz = compile_safe_math_expr_nd(str(pl.get("fz_expr") or "0.4 * z"))
            gn = tuple(int(v) for v in (pl.get("grid_n") or (5, 5, 4)))
            draw_vector_field_3d(
                p,
                vp,
                cam,
                axes,
                lambda xv, yv, zv: (
                    fx(x=xv, y=yv, z=zv, p=pval),
                    fy(x=xv, y=yv, z=zv, p=pval),
                    fz(x=xv, y=yv, z=zv, p=pval),
                ),
                grid_n=(gn[0], gn[1], gn[2]),
                colormap=colormap,
                progress=enter,
            )
        elif mode == "linear_transform_3d":
            raw_mat = pl.get("matrix") or [
                [1.4, 0.4, 0.0],
                [0.0, 1.1, 0.3],
                [0.2, 0.0, 0.9],
            ]
            M = np.asarray(raw_mat, dtype=np.float64)
            warp_u = clamp01(pval)
            Mt = np.eye(3, dtype=np.float64) * (1.0 - warp_u) + M * warp_u
            det_3d = float(np.linalg.det(Mt))
            solid_kind = str(pl.get("solid") or "cube").strip().lower()
            base_mesh = (
                make_sphere_mesh(0.95)
                if solid_kind == "sphere"
                else make_cube_mesh(1.3)
            )
            warped = transform_mesh_3d(base_mesh, M, t=warp_u)
            draw_mesh_3d(
                p,
                vp,
                cam,
                warped,
                colormap=colormap,
                alpha=0.72,
                wireframe=True,
                progress=enter,
            )
            basis_cols = (palette.green, palette.red, palette.amber)
            basis_lbls = (r"\hat{\imath}", r"\hat{\jmath}", r"\hat{k}")
            for bi in range(3):
                col_vec = Mt[:, bi] * 1.15
                draw_vector_3d(
                    p,
                    vp,
                    cam,
                    (0.0, 0.0, 0.0),
                    (float(col_vec[0]), float(col_vec[1]), float(col_vec[2])),
                    color=basis_cols[bi],
                    width=3.6,
                    progress=enter,
                    label_tex=basis_lbls[bi],
                )
        elif mode == "solid":
            solid_kind = str(pl.get("solid") or "torus").strip().lower()
            scale = max(0.3, min(2.2, float(pval)))
            if solid_kind == "sphere":
                mesh = make_sphere_mesh(radius=0.95 * scale)
            elif solid_kind == "cylinder":
                mesh = make_cylinder_mesh(radius=0.65 * scale, height=1.7)
            elif solid_kind == "cone":
                mesh = make_cone_mesh(radius=0.80 * scale, height=1.8)
            elif solid_kind == "cube":
                mesh = make_cube_mesh(size=1.25 * scale)
            else:
                mesh = make_torus_mesh(
                    major_radius=1.05, minor_radius=0.35 * max(0.35, min(1.5, scale))
                )
            draw_mesh_3d(
                p,
                vp,
                cam,
                mesh,
                colormap=colormap,
                alpha=float(pl.get("alpha", 0.90)),
                wireframe=bool(pl.get("wireframe", True)),
                progress=enter,
            )

        # Optional 3D pinned STIX LaTeX callouts
        for lbl in pl.get("labels_3d") or ():
            if not isinstance(lbl, Mapping):
                continue
            pt = lbl.get("point")
            tex = str(lbl.get("tex") or "").strip()
            if isinstance(pt, Sequence) and len(pt) == 3 and tex:
                lcol = _resolve_accent(lbl.get("color") or acc, palette)
                draw_point_3d(
                    p,
                    vp,
                    cam,
                    (float(pt[0]), float(pt[1]), float(pt[2])),
                    axes=axes if show_axes and mode != "linear_transform_3d" else None,
                    color=lcol,
                    alpha=enter,
                )
                draw_billboard_latex_3d(
                    p,
                    vp,
                    cam,
                    (float(pt[0]), float(pt[1]), float(pt[2])),
                    tex,
                    axes=axes if show_axes and mode != "linear_transform_3d" else None,
                    color=lcol,
                    alpha=enter,
                )

        # Subtle camera angle badge in top-left of 3D viewport
        draw_pill(
            p,
            stage_rect.left() + 20.0,
            stage_rect.top() + 28.0,
            f"3D VIEW  ·  φ={cam.phi_deg:.0f}°  θ={cam.theta_deg % 360.0:.0f}°",
            bg=palette.panel,
            bg_alpha=0.85,
            border=palette.border,
            fg=palette.muted,
            font_size=12,
            pad_x=12.0,
            pad_y=5.0,
            align_left=True,
            palette=palette,
        )

    _render_scene_3d_sidebar(
        p,
        sc,
        pl,
        mode=mode,
        pval=pval,
        det_3d=det_3d,
        acc=acc,
        enter=enter,
        palette=palette,
    )


def _render_pipeline_flow(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    *,
    param_override: float | None = None,
) -> None:
    from qtpy import QtCore

    _ = param_override
    pl = sc.payload or {}
    acc = _resolve_accent(sc.accent, palette)
    _draw_storyboard_header(p, sc, "ANIMATED SYSTEM FLOW", acc, palette)
    nodes = list(pl.get("nodes") or ())
    if not nodes:
        return
    b_idx, active_b, b_enter = _active_beat_info(sc, t_local, beats)
    active_focus = active_b.focus if active_b is not None else None
    n = len(nodes)
    stage_x, stage_w = 96.0, 1728.0
    gap = 64.0
    node_w = min(310.0, (stage_w - gap * max(0, n - 1)) / max(1, n))
    total_w = n * node_w + gap * max(0, n - 1)
    x0 = stage_x + (stage_w - total_w) * 0.5
    node_y = 350.0
    node_h = 188.0

    node_rects: dict[str, Any] = {}
    b0_id = sc.beats[0].id if sc.beats else None
    enter = (
        smooth(beat_prog(t_local, beats, b0_id, ramp_s=0.70)) if b0_id in beats else 1.0
    )

    for idx, node in enumerate(nodes):
        nid = str(node.get("id") or f"n{idx}")
        rect = QtCore.QRectF(x0 + idx * (node_w + gap), node_y, node_w, node_h)
        node_rects[nid] = rect
        item_u = lagged_progress(enter, idx, n, lag_ratio=0.22)
        is_act = (
            1.0
            if (
                active_focus == nid
                or (active_focus is None and idx == min(b_idx, n - 1))
            )
            else 0.15
        )
        draw_flow_node(
            p,
            rect,
            str(node.get("title") or nid),
            subtitle=str(node.get("subtitle") or ""),
            badge=str(node.get("badge") or ""),
            color=_resolve_accent(node.get("color") or acc, palette),
            active=is_act * b_enter,
            alpha=item_u,
            palette=palette,
        )

    edges = list(pl.get("edges") or ())
    if not edges and n > 1:
        edges = [
            {
                "from": str(nodes[i].get("id") or f"n{i}"),
                "to": str(nodes[i + 1].get("id") or f"n{i + 1}"),
            }
            for i in range(n - 1)
        ]
    for e_idx, ed in enumerate(edges):
        r_a = node_rects.get(str(ed.get("from")))
        r_b = node_rects.get(str(ed.get("to")))
        if r_a is None or r_b is None:
            continue
        draw_signal_flow(
            p,
            [
                (r_a.right() + 4.0, r_a.center().y()),
                (r_b.left() - 4.0, r_b.center().y()),
            ],
            color=_resolve_accent(ed.get("color") or acc, palette),
            progress=lagged_progress(enter, e_idx, max(1, len(edges)), lag_ratio=0.2),
            pulse_t=float(t_local),
            n_pulses=2,
            label=str(ed.get("label") or ""),
            palette=palette,
        )

    formula_tex = str(pl.get("formula_tex") or "")
    if formula_tex:
        draw_write_latex(
            p,
            960.0,
            640.0,
            formula_tex,
            progress=enter,
            font_size=26,
            color=palette.amber,
            max_width=1560.0,
            spark_color=acc,
        )

    insight = str(pl.get("insight_note") or sc.concept_goal)
    if insight:
        draw_callout_banner(
            p,
            QtCore.QRectF(96.0, 740.0, 1728.0, 200.0),
            badge="HOW DATA FLOWS",
            body=insight,
            accent=acc,
            progress=enter,
            palette=palette,
            body_size=21,
            parse_math=True,
        )


def _render_comparison_split(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    *,
    param_override: float | None = None,
) -> None:
    from qtpy import QtCore

    _ = param_override
    pl = sc.payload or {}
    acc = _resolve_accent(sc.accent, palette)
    _draw_storyboard_header(p, sc, "SIDE-BY-SIDE CONTRAST", acc, palette)
    b0 = sc.beats[0].id if sc.beats else None
    b1 = sc.beats[1].id if len(sc.beats) > 1 else b0
    b2 = sc.beats[2].id if len(sc.beats) > 2 else b1
    p_left = smooth(beat_prog(t_local, beats, b0, ramp_s=0.65)) if b0 in beats else 1.0
    p_right = smooth(beat_prog(t_local, beats, b1, ramp_s=0.65)) if b1 in beats else 1.0
    p_take = smooth(beat_prog(t_local, beats, b2, ramp_s=0.65)) if b2 in beats else 1.0

    sides = [
        (
            QtCore.QRectF(84.0, 232.0, 852.0, 520.0),
            str(pl.get("left_badge") or "APPROACH A"),
            str(pl.get("left_title") or "Naive"),
            _resolve_accent(pl.get("left_color") or "red", palette),
            str(pl.get("left_tex") or ""),
            list(pl.get("left_points") or ()),
            p_left,
        ),
        (
            QtCore.QRectF(984.0, 232.0, 852.0, 520.0),
            str(pl.get("right_badge") or "APPROACH B"),
            str(pl.get("right_title") or "Improved"),
            _resolve_accent(pl.get("right_color") or "green", palette),
            str(pl.get("right_tex") or ""),
            list(pl.get("right_points") or ()),
            p_right,
        ),
    ]
    for rect, badge, heading, col, tex, pts, u in sides:
        if u <= 0.01:
            continue
        p.save()
        p.setOpacity(u)
        draw_card(
            p,
            rect,
            fill=palette.panel,
            border=col,
            border_alpha=0.88,
            border_w=2.2,
            radius=20.0,
            glow=col,
            palette=palette,
        )
        draw_pill(
            p,
            rect.left() + 26.0,
            rect.top() + 34.0,
            badge,
            bg=col,
            bg_alpha=0.22,
            border=col,
            fg=col,
            font_size=14,
            align_left=True,
            palette=palette,
        )
        draw_text_box(
            p,
            QtCore.QRectF(
                rect.left() + 26.0, rect.top() + 68.0, rect.width() - 52.0, 44.0
            ),
            heading,
            size=26,
            bold=True,
            color=palette.text,
            palette=palette,
        )
        cur_y = rect.top() + 128.0
        if tex:
            draw_write_latex(
                p,
                rect.center().x(),
                cur_y + 44.0,
                tex,
                progress=u,
                font_size=24,
                color=col,
                max_width=rect.width() - 64.0,
            )
            cur_y += 108.0
        for pt in pts[:4]:
            draw_text_box(
                p,
                QtCore.QRectF(rect.left() + 32.0, cur_y, rect.width() - 64.0, 68.0),
                f"•  {pt}",
                size=19,
                color=palette.subtext,
                parse_math=True,
                palette=palette,
            )
            cur_y += 74.0
        p.restore()

    takeaway = str(pl.get("takeaway") or sc.concept_goal)
    if takeaway:
        draw_callout_banner(
            p,
            QtCore.QRectF(84.0, 786.0, 1752.0, 152.0),
            badge="DESIGN RULE",
            body=takeaway,
            accent=palette.amber,
            progress=p_take,
            palette=palette,
            body_size=21,
            parse_math=True,
        )


def _render_summary_takeaways(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    *,
    param_override: float | None = None,
) -> None:
    from qtpy import QtCore

    _ = param_override
    pl = sc.payload or {}
    acc = _resolve_accent(sc.accent, palette)
    _draw_storyboard_header(p, sc, "MASTER SUMMARY · GOLDEN RULES", acc, palette)
    b0 = sc.beats[0].id if sc.beats else None
    enter = smooth(beat_prog(t_local, beats, b0, ramp_s=0.75)) if b0 in beats else 1.0

    master_tex = str(pl.get("master_tex") or "").strip()
    top_y = 232.0
    if master_tex:
        m_rect = QtCore.QRectF(84.0, top_y, 1752.0, 206.0)
        draw_card(
            p,
            m_rect,
            fill=palette.panel,
            border=acc,
            border_w=2.4,
            radius=20.0,
            glow=acc,
            palette=palette,
        )
        draw_pill(
            p,
            114.0,
            top_y + 32.0,
            "MASTER EQUATION",
            bg=acc,
            bg_alpha=0.22,
            border=acc,
            fg=acc,
            font_size=14,
            align_left=True,
            palette=palette,
        )
        draw_write_latex(
            p,
            960.0,
            top_y + 118.0,
            master_tex,
            progress=enter,
            font_size=30,
            color=palette.text,
            max_width=1640.0,
            spark_color=acc,
        )
        top_y += 238.0

    rules = list(pl.get("golden_rules") or ())
    if rules:
        n = len(rules)
        gap = 28.0
        card_w = (1752.0 - gap * max(0, n - 1)) / max(1, n)
        card_h = max(240.0, 948.0 - top_y)
        for idx, rule in enumerate(rules):
            ru = lagged_progress(enter, idx, n, lag_ratio=0.22)
            col = _resolve_accent(rule.get("color") or acc, palette)
            rect = QtCore.QRectF(
                84.0 + idx * (card_w + gap),
                top_y + (1.0 - ru) * 20.0,
                card_w,
                card_h,
            )
            p.save()
            p.setOpacity(ru)
            draw_card(
                p,
                rect,
                fill=palette.panel,
                border=col,
                border_w=2.0,
                radius=18.0,
                palette=palette,
            )
            draw_pill(
                p,
                rect.left() + 24.0,
                rect.top() + 34.0,
                f"RULE {idx + 1}",
                bg=col,
                bg_alpha=0.24,
                border=col,
                fg=col,
                font_size=14,
                align_left=True,
                palette=palette,
            )
            draw_text_box(
                p,
                QtCore.QRectF(
                    rect.left() + 24.0, rect.top() + 72.0, card_w - 48.0, 74.0
                ),
                str(rule.get("title") or ""),
                size=24,
                bold=True,
                color=palette.text,
                palette=palette,
            )
            draw_text_box(
                p,
                QtCore.QRectF(
                    rect.left() + 24.0,
                    rect.top() + 154.0,
                    card_w - 48.0,
                    card_h - 178.0,
                ),
                str(rule.get("detail") or ""),
                size=19,
                color=palette.subtext,
                parse_math=True,
                palette=palette,
            )
            p.restore()


def _resolve_asset_path(raw: str, asset_root: Path | None) -> str:
    txt = str(raw or "").strip()
    if not txt:
        return ""
    p = Path(txt).expanduser()
    if p.is_absolute() or asset_root is None:
        return str(p.resolve())
    return str((asset_root / p).resolve())


def _render_discovery_story(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    *,
    param_override: float | None = None,
    asset_root: Path | None = None,
) -> None:
    """Render an archival discovery vignette (Ken Burns picture + life story + math link)."""
    from qtpy import QtCore

    _ = param_override
    pl = sc.payload or {}
    acc = _resolve_accent(sc.accent, palette)
    _draw_storyboard_header(
        p, sc, "DISCOVERY STORY · THE HUMAN BEHIND THE EQUATION", acc, palette
    )

    b_idx, _active_b, _b_enter = _active_beat_info(sc, t_local, beats)
    draw_beat_stepper(
        p,
        182.0,
        184.0,
        max(0, b_idx),
        max(1, len(sc.beats)),
        accent=acc,
        palette=palette,
    )

    b0_id = sc.beats[0].id if sc.beats else None
    b1_id = sc.beats[1].id if len(sc.beats) > 1 else b0_id
    b2_id = sc.beats[2].id if len(sc.beats) > 2 else b1_id
    p0 = (
        smooth(beat_prog(t_local, beats, b0_id, ramp_s=0.70)) if b0_id in beats else 1.0
    )
    p1 = (
        smooth(beat_prog(t_local, beats, b1_id, ramp_s=0.70)) if b1_id in beats else 1.0
    )
    p2 = (
        smooth(beat_prog(t_local, beats, b2_id, ramp_s=0.75)) if b2_id in beats else 1.0
    )

    # Left: Ken Burns archival picture plate
    pic_path = _resolve_asset_path(str(pl.get("picture_path") or ""), asset_root)
    draw_archival_plate(
        p,
        QtCore.QRectF(76.0, 224.0, 960.0, 728.0),
        image_path=pic_path or None,
        title=str(pl.get("picture_title") or pl.get("person") or sc.chapter_title),
        caption=str(pl.get("picture_caption") or ""),
        year=str(pl.get("year") or ""),
        location=str(pl.get("location") or ""),
        credit=str(pl.get("picture_credit") or ""),
        accent=acc,
        ken_burns_t=t_local,
        progress=p0,
        palette=palette,
    )

    # Right column: Scientist Portrait Bio Card + Quote/Story Card + Math Link!
    rx, rw = 1068.0, 776.0
    person = str(pl.get("person") or "Scientist")
    years = str(pl.get("years") or pl.get("year") or "")
    location = str(pl.get("location") or "")
    role = str(pl.get("role") or "")
    portrait_path = _resolve_asset_path(
        str(pl.get("portrait_path") or pl.get("picture_path") or ""), asset_root
    )
    anecdote = str(pl.get("anecdote") or "")
    story_points = [str(x) for x in (pl.get("story_points") or ()) if str(x).strip()]
    if story_points and not anecdote:
        anecdote = "\n".join(f"• {pt}" for pt in story_points)

    bio_h = 224.0
    story_kind = str(pl.get("story_kind") or "eureka")
    draw_story_cameo(
        p,
        QtCore.QRectF(rx, 224.0, rw, bio_h),
        person,
        anecdote or role or sc.concept_goal,
        years=years,
        location=location,
        image_path=portrait_path or None,
        accent=acc,
        badge=" · ".join(x for x in (person, years, role) if x),
        story_kind=story_kind,
        progress=p0,
        palette=palette,
    )

    quote = str(pl.get("quote") or "").strip()
    quote_attr = str(pl.get("quote_attribution") or person).strip()
    formula_tex = str(pl.get("formula_tex") or "").strip()
    math_note = str(pl.get("math_note") or pl.get("insight_note") or "").strip()

    cur_y = 224.0 + bio_h + 24.0
    if quote:
        q_h = 196.0 if formula_tex else 320.0
        draw_quote_ribbon(
            p,
            QtCore.QRectF(rx, cur_y, rw, q_h),
            quote,
            attribution=quote_attr,
            accent=palette.amber,
            progress=p1,
            palette=palette,
        )
        cur_y += q_h + 24.0
    elif story_points and anecdote:
        draw_callout_banner(
            p,
            QtCore.QRectF(rx, cur_y, rw, 196.0),
            badge="TURNING POINT IN THE LAB",
            body="\n".join(f"• {pt}" for pt in story_points[:3]),
            accent=palette.amber,
            progress=p1,
            palette=palette,
            body_size=18,
            parse_math=True,
        )
        cur_y += 220.0

    rem_h = max(140.0, 952.0 - cur_y)
    if formula_tex:
        eq_rect = QtCore.QRectF(rx, cur_y, rw, rem_h)
        p.save()
        p.setOpacity(p2)
        draw_card(
            p,
            eq_rect,
            fill=palette.panel,
            border=palette.green,
            border_w=2.0,
            radius=18.0,
            glow=palette.green,
            palette=palette,
        )
        draw_pill(
            p,
            eq_rect.left() + 24.0,
            eq_rect.top() + 30.0,
            str(pl.get("formula_badge") or "THE EQUATION THIS STORY UNLOCKED"),
            bg=palette.green,
            bg_alpha=0.22,
            border=palette.green,
            fg=palette.green,
            font_size=13,
            align_left=True,
            palette=palette,
        )
        draw_write_latex(
            p,
            eq_rect.center().x(),
            eq_rect.top() + rem_h * (0.48 if math_note else 0.56),
            formula_tex,
            progress=p2,
            font_size=30,
            color=palette.text,
            max_width=rw - 64.0,
            spark_color=palette.amber,
        )
        if math_note:
            draw_text_box(
                p,
                QtCore.QRectF(
                    eq_rect.left() + 24.0,
                    eq_rect.bottom() - 64.0,
                    rw - 48.0,
                    50.0,
                ),
                math_note,
                size=16,
                color=palette.subtext,
                align="center",
                valign="center",
                parse_math=True,
                palette=palette,
            )
        p.restore()
    elif math_note:
        draw_callout_banner(
            p,
            QtCore.QRectF(rx, cur_y, rw, rem_h),
            badge="WHY THIS DISCOVERY STILL MATTERS",
            body=math_note,
            accent=palette.green,
            progress=p2,
            palette=palette,
            body_size=19,
            parse_math=True,
        )


def _render_case_study(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    *,
    param_override: float | None = None,
    asset_root: Path | None = None,
) -> None:
    """Render a real-world failure, near-miss, rivalry, or triumph case study."""
    from qtpy import QtCore

    _ = param_override
    pl = sc.payload or {}
    story_kind = str(pl.get("story_kind") or "failure").strip().lower()
    _prefix, default_pal_attr = STORY_KIND_STYLES.get(story_kind, ("CASE STUDY", "red"))
    acc = (
        _resolve_accent(sc.accent, palette)
        if sc.accent
        else str(getattr(palette, default_pal_attr, palette.red))
    )
    _draw_storyboard_header(
        p, sc, "REAL-WORLD CASE STUDY · WHEN THE MATH MATTERS", acc, palette
    )

    b_idx, active_b, _b_enter = _active_beat_info(sc, t_local, beats)
    draw_beat_stepper(
        p,
        182.0,
        184.0,
        max(0, b_idx),
        max(1, len(sc.beats)),
        accent=acc,
        palette=palette,
    )

    b0_id = sc.beats[0].id if sc.beats else None
    b1_id = sc.beats[1].id if len(sc.beats) > 1 else b0_id
    b2_id = sc.beats[2].id if len(sc.beats) > 2 else b1_id
    p0 = (
        smooth(beat_prog(t_local, beats, b0_id, ramp_s=0.68)) if b0_id in beats else 1.0
    )
    p1 = (
        smooth(beat_prog(t_local, beats, b1_id, ramp_s=0.68)) if b1_id in beats else 1.0
    )
    p2 = (
        smooth(beat_prog(t_local, beats, b2_id, ramp_s=0.68)) if b2_id in beats else 1.0
    )

    active_stage = max(0, min(2, b_idx))
    if active_b is not None and active_b.focus is not None:
        try:
            active_stage = max(0, min(2, int(str(active_b.focus).strip())))
        except ValueError:
            pass

    incident = str(pl.get("incident") or pl.get("title") or sc.chapter_title)
    what_happened = str(
        pl.get("what_happened") or pl.get("stakes") or pl.get("anecdote") or ""
    )
    formula_tex = str(pl.get("formula_tex") or pl.get("cause_tex") or "").strip()
    math_cause = str(pl.get("math_cause") or pl.get("math_note") or "").strip()
    resolution = str(pl.get("resolution") or pl.get("takeaway") or "").strip()
    year = str(pl.get("year") or "")
    location = str(pl.get("location") or "")
    quote = str(pl.get("quote") or "").strip()
    quote_attr = str(pl.get("quote_attribution") or "").strip()
    pic_path = _resolve_asset_path(str(pl.get("picture_path") or ""), asset_root)
    has_pic = bool(pic_path and Path(pic_path).is_file())

    if has_pic:
        plate_h = 548.0 if quote else 736.0
        draw_archival_plate(
            p,
            QtCore.QRectF(76.0, 224.0, 720.0, plate_h),
            image_path=pic_path,
            title=str(pl.get("picture_title") or incident),
            caption=str(pl.get("picture_caption") or ""),
            year=year,
            location=location,
            credit=str(pl.get("picture_credit") or ""),
            accent=acc,
            ken_burns_t=t_local,
            progress=p0,
            palette=palette,
        )
        if quote:
            draw_quote_ribbon(
                p,
                QtCore.QRectF(76.0, 790.0, 720.0, 170.0),
                quote,
                attribution=quote_attr,
                accent=palette.amber,
                progress=p2,
                palette=palette,
            )
        card_rect = QtCore.QRectF(824.0, 224.0, 1020.0, 736.0)
    else:
        card_h = 582.0 if quote else 736.0
        card_rect = QtCore.QRectF(96.0, 224.0, 1728.0, card_h)
        if quote:
            draw_quote_ribbon(
                p,
                QtCore.QRectF(96.0, 224.0 + card_h + 18.0, 1728.0, 136.0),
                quote,
                attribution=quote_attr,
                accent=palette.amber,
                progress=p2,
                palette=palette,
            )

    draw_case_study_card(
        p,
        card_rect,
        incident,
        what_happened,
        story_kind=story_kind,
        year=year,
        location=location,
        formula_tex=formula_tex,
        math_cause=math_cause,
        resolution=resolution,
        active_stage=active_stage,
        p_stakes=p0,
        p_math=p1,
        p_resolution=p2,
        accent=acc,
        palette=palette,
    )


def _render_woven_story_aside(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    characters_by_id: Mapping[str, HistoricalFigure],
    asset_root: Path | None,
) -> None:
    """Render an optional woven human-story cameo cleanly in the top-right header slot."""
    from qtpy import QtCore

    aside: StoryAside | None = sc.story_aside
    if aside is None:
        return
    fig = characters_by_id.get(aside.figure_id) if aside.figure_id else None
    name = aside.name or (fig.name if fig else "")
    anecdote = aside.anecdote or aside.quote or (fig.life_hook if fig else "")
    if not name and not anecdote:
        return
    years = aside.years or (fig.years if fig else "")
    location = aside.location or (fig.location if fig else "")
    portrait = _resolve_asset_path(
        aside.portrait_path or (fig.portrait_path if fig else ""), asset_root
    )
    akind = str(aside.story_kind or "").strip().lower()
    if aside.accent:
        accent: str | None = _resolve_accent(aside.accent, palette)
    elif akind in STORY_KIND_STYLES:
        accent = None
    elif fig and fig.color:
        accent = _resolve_accent(fig.color, palette)
    else:
        accent = palette.amber
    if aside.beat_id and aside.beat_id in beats:
        prog = smooth(beat_prog(t_local, beats, aside.beat_id, ramp_s=0.60))
    else:
        b0 = sc.beats[0].id if sc.beats else None
        prog = (
            smooth(beat_prog(t_local, beats, b0, ramp_s=0.65)) if b0 in beats else 1.0
        )

    draw_story_cameo(
        p,
        QtCore.QRectF(1296.0, 84.0, 548.0, 112.0),
        name or "Story Note",
        anecdote,
        years=years,
        location=location,
        image_path=portrait or None,
        accent=accent,
        badge=aside.badge,
        story_kind=akind,
        progress=prog,
        palette=palette,
    )


def _render_act_interlude(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    *,
    param_override: float | None = None,
) -> None:
    """Full-stage cinematic documentary Act break card."""
    from qtpy import QtCore

    _ = param_override
    pl = sc.payload or {}
    acc = _resolve_accent(sc.accent, palette)
    _bi, _active_b, b_enter = _active_beat_info(sc, t_local, beats)
    b0 = sc.beats[0].id if sc.beats else None
    intro_p = (
        smooth(beat_prog(t_local, beats, b0, ramp_s=0.65))
        if b0 and b0 in beats
        else b_enter
    )
    draw_act_interlude(
        p,
        QtCore.QRectF(72.0, 96.0, 1776.0, 932.0),
        str(pl.get("act_label") or sc.act or sc.eyebrow or "NEXT SECTION"),
        str(pl.get("title") or sc.chapter_title),
        subtitle=str(pl.get("subtitle") or ""),
        hook_question=str(pl.get("hook_question") or pl.get("question") or ""),
        hero_tex=str(pl.get("hero_tex") or pl.get("formula_tex") or ""),
        upcoming_chapters=list(pl.get("upcoming_chapters") or ()),
        accent=acc,
        progress=intro_p,
        t_local=t_local,
        palette=palette,
    )


def _render_prediction_challenge(
    p: Any,
    sc: StoryboardSceneSpec,
    t_local: float,
    beats: Mapping[str, Mapping[str, Any]],
    palette: ExplainerPalette,
    *,
    param_override: float | None = None,
) -> None:
    """Interactive viewer intuition challenge with trap cross-out and payoff reveal."""
    from qtpy import QtCore

    _ = param_override
    pl = sc.payload or {}
    acc = _resolve_accent(sc.accent, palette)
    _draw_storyboard_header(p, sc, "PAUSE & PREDICT · CHALLENGE", acc, palette)
    b_idx, active_b, b_enter = _active_beat_info(sc, t_local, beats)
    draw_beat_stepper(
        p,
        182.0,
        184.0,
        max(0, b_idx),
        max(1, len(sc.beats)),
        accent=acc,
        palette=palette,
    )
    b0 = sc.beats[0].id if sc.beats else None
    intro_p = (
        smooth(beat_prog(t_local, beats, b0, ramp_s=0.55))
        if b0 and b0 in beats
        else 1.0
    )

    # Determine challenge stage (0=pose, 1=trap cross-out, 2=reveal) from beat focus or index
    focus_raw = str(active_b.focus if active_b is not None else "").strip().lower()
    if focus_raw in ("0", "pose", "question"):
        stage = 0
    elif focus_raw in ("1", "trap", "misconception"):
        stage = 1
    elif focus_raw in ("2", "reveal", "answer", "payoff"):
        stage = 2
    else:
        n_b = len(sc.beats)
        if n_b <= 1:
            stage = 2
        elif n_b == 2:
            stage = 0 if b_idx == 0 else 2
        else:
            stage = min(2, max(0, b_idx))

    trap_raw = pl.get("trap_index")
    trap_idx = int(trap_raw) if trap_raw is not None else None
    draw_prediction_challenge(
        p,
        QtCore.QRectF(84.0, 214.0, 1752.0, 816.0),
        str(pl.get("question") or sc.chapter_title),
        [str(o) for o in (pl.get("options") or ())],
        stage=stage,
        correct_index=int(pl.get("correct_index", 0)),
        trap_index=trap_idx,
        formula_tex=str(pl.get("formula_tex") or pl.get("hero_tex") or ""),
        explanation=str(pl.get("explanation") or pl.get("takeaway") or ""),
        badge=str(pl.get("badge") or "PAUSE & PREDICT"),
        accent=acc,
        progress=intro_p,
        stage_progress=b_enter,
        palette=palette,
    )


_TEMPLATE_RENDERERS: dict[str, Callable[..., None]] = {
    "title_hook": _render_title_hook,
    "act_interlude": _render_act_interlude,
    "prediction_challenge": _render_prediction_challenge,
    "history_timeline": _render_history_timeline,
    "discovery_story": _render_discovery_story,
    "case_study": _render_case_study,
    "intuition_visual": _render_intuition_visual,
    "equation_notation": _render_equation_notation,
    "equation_anatomy": _render_equation_anatomy,
    "equation_derivation": _render_equation_derivation,
    "function_dynamics": _render_function_dynamics,
    "linear_transform": _render_linear_transform,
    "scene_3d": _render_scene_3d,
    "pipeline_flow": _render_pipeline_flow,
    "comparison_split": _render_comparison_split,
    "summary_takeaways": _render_summary_takeaways,
}


def build_storyboard_scene_renderers(
    spec: ExplainerStoryboardSpec,
    *,
    param_override: float | None = None,
    asset_root: Path | None = None,
) -> dict[str, Callable[[Any, float, Mapping[str, Mapping[str, Any]]], None]]:
    """Build ``scene_id -> render_fn(painter, t_local, beats)`` for a storyboard."""
    palette = get_explainer_palette(spec.palette)
    chars_by_id = {c.id: c for c in spec.characters if c.id}
    renderers: dict[
        str, Callable[[Any, float, Mapping[str, Mapping[str, Any]]], None]
    ] = {}

    for sc in spec.scenes:
        tmpl_fn = _TEMPLATE_RENDERERS.get(sc.template, _render_intuition_visual)

        def _make_renderer(
            scene_obj: StoryboardSceneSpec,
            fn: Callable[..., None],
        ):
            def _render(
                p: Any, t_local: float, beats: Mapping[str, Mapping[str, Any]]
            ) -> None:
                _bi, active_b, b_enter = _active_beat_info(scene_obj, t_local, beats)
                zoom = float(active_b.camera_zoom) if active_b is not None else 1.0
                extra_kw: dict[str, Any] = {"param_override": param_override}
                if scene_obj.template in (
                    "discovery_story",
                    "case_study",
                    "history_timeline",
                    "scene_3d",
                ):
                    extra_kw["asset_root"] = asset_root
                if abs(zoom - 1.0) > 1e-3:
                    cam = CameraState().blend(
                        CameraState(cx=960.0, cy=520.0, zoom=zoom), b_enter
                    )
                    with Camera2D(p, cam):
                        fn(p, scene_obj, t_local, beats, palette, **extra_kw)
                else:
                    fn(p, scene_obj, t_local, beats, palette, **extra_kw)
                if scene_obj.story_aside is not None:
                    _render_woven_story_aside(
                        p,
                        scene_obj,
                        t_local,
                        beats,
                        palette,
                        chars_by_id,
                        asset_root,
                    )

            return _render

        renderers[sc.id] = _make_renderer(sc, tmpl_fn)

    return renderers


def _make_thumbnail_renderer(spec: ExplainerStoryboardSpec):
    palette = get_explainer_palette(spec.palette)

    def _thumb(p: Any, _scenes_meta: Sequence[Mapping[str, Any]]) -> None:
        from qtpy import QtCore

        draw_pill(
            p,
            960.0,
            160.0,
            spec.brand_label,
            bg=palette.cyan,
            bg_alpha=0.22,
            border=palette.cyan,
            fg=palette.cyan,
            font_size=24,
            pad_x=28.0,
            pad_y=10.0,
            palette=palette,
        )
        draw_text_box(
            p,
            QtCore.QRectF(120.0, 236.0, 1680.0, 240.0),
            spec.title,
            size=64,
            bold=True,
            color=palette.text,
            align="center",
            valign="center",
            palette=palette,
        )
        # Find first hero equation from any scene for visual thumbnail focal point
        hero_tex = ""
        for sc in spec.scenes:
            pl = sc.payload or {}
            hero_tex = str(
                pl.get("hero_tex")
                or pl.get("master_tex")
                or pl.get("formula_tex")
                or ""
            ).strip()
            if hero_tex:
                break
        if hero_tex:
            box = QtCore.QRectF(260.0, 520.0, 1400.0, 250.0)
            draw_card(
                p,
                box,
                fill=palette.panel,
                border=palette.amber,
                border_w=3.0,
                radius=24.0,
                glow=palette.amber,
                palette=palette,
            )
            draw_write_latex(
                p,
                960.0,
                645.0,
                hero_tex,
                progress=1.0,
                font_size=40,
                color=palette.amber,
                max_width=1300.0,
            )
        if spec.subtitle:
            draw_text_box(
                p,
                QtCore.QRectF(160.0, 825.0, 1600.0, 120.0),
                spec.subtitle,
                size=30,
                color=palette.subtext,
                align="center",
                valign="center",
                palette=palette,
            )

    return _thumb


def render_storyboard_frame_qimage(
    spec: ExplainerStoryboardSpec,
    scene_idx: int,
    t_local: float,
    *,
    timeline: Mapping[str, Any] | None = None,
    param_override: float | None = None,
    asset_root: Path | None = None,
    scaled_size: tuple[int, int] | None = None,
):
    """Render a single live preview ``QImage`` for scene ``scene_idx`` at ``t_local``."""
    ensure_offscreen_qt_app()
    from qtpy import QtCore, QtGui

    tl = dict(timeline) if timeline is not None else estimate_storyboard_timeline(spec)
    t_scenes = list(tl.get("scenes") or ())
    if not t_scenes:
        raise ValueError("Storyboard has no scenes to render.")
    idx = max(0, min(len(t_scenes) - 1, int(scene_idx)))
    sc_meta = t_scenes[idx]
    total_s = max(float(tl.get("total_duration_s") or 1.0), 1e-3)
    gprog = (float(sc_meta["start_s"]) + float(t_local)) / total_s

    palette = get_explainer_palette(spec.palette)
    renderers = build_storyboard_scene_renderers(
        spec, param_override=param_override, asset_root=asset_root
    )

    img = QtGui.QImage(CANVAS_W, CANVAS_H, QtGui.QImage.Format_RGB888)
    painter = QtGui.QPainter(img)
    try:
        painter.setRenderHints(
            QtGui.QPainter.Antialiasing
            | QtGui.QPainter.TextAntialiasing
            | QtGui.QPainter.SmoothPixmapTransform
        )
        draw_board_background(painter, palette=palette)
        if spec.ambient_motion:
            draw_ambient_stage_life(
                painter,
                float(sc_meta["start_s"]) + float(t_local),
                palette=palette,
            )
        draw_top_ribbon(
            painter,
            t_scenes,
            idx,
            gprog,
            brand_label=spec.brand_label,
            ribbon_style=spec.ribbon_style,
            elapsed_s=float(sc_meta["start_s"]) + float(t_local),
            total_s=total_s,
            height=CANVAS_H,
            palette=palette,
        )
        beats_map = {b["id"]: b for b in sc_meta["beats"]}
        renderers[sc_meta["id"]](painter, float(t_local), beats_map)
    finally:
        painter.end()

    if scaled_size is not None:
        w, h = int(scaled_size[0]), int(scaled_size[1])
        return img.scaled(
            max(16, w),
            max(16, h),
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation,
        )
    return img


def synthesize_storyboard_narration(
    spec_or_path: ExplainerStoryboardSpec | str | Path,
    out_dir: str | Path,
    *,
    reuse_existing: bool = False,
    incremental_cache: bool = True,
    silent: bool = False,
    profile: str | None = None,
    engine: str | None = None,
    voice: str | None = None,
    prompt_path: str | None = None,
    speed: float | None = None,
    lang: str | None = None,
    add_chimes: bool = True,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> BeatNarrationResult:
    """Synthesize beat-synchronized narration for a declarative explainer storyboard."""
    spec = (
        spec_or_path
        if isinstance(spec_or_path, ExplainerStoryboardSpec)
        else load_explainer_storyboard(spec_or_path)
    )
    audit = validate_explainer_storyboard(spec)
    if not audit.ok:
        raise ValueError("Invalid explainer storyboard:\n" + "\n".join(audit.errors))
    return synthesize_beat_narration(
        storyboard_to_scene_specs(spec),
        out_dir,
        reuse_existing=reuse_existing,
        incremental_cache=incremental_cache,
        silent=silent,
        profile=profile,
        engine=engine,
        voice=voice,
        prompt_path=prompt_path,
        speed=speed,
        lang=lang,
        extra_pronunciations=spec.extra_pronunciations or None,
        add_chimes=add_chimes,
        progress_callback=progress_callback,
    )


def render_explainer_storyboard(
    spec_or_path: ExplainerStoryboardSpec | str | Path,
    out_dir: str | Path,
    *,
    qa_only: bool = False,
    qa_per_beat: bool = False,
    qa_scenes: Sequence[str] | None = None,
    reuse_voiceover: bool = False,
    incremental_cache: bool = True,
    silent: bool = False,
    profile: str | None = None,
    engine: str | None = None,
    voice: str | None = None,
    prompt_path: str | None = None,
    speed: float | None = None,
    lang: str | None = None,
    add_chimes: bool = True,
    ribbon_style: str | None = None,
    ambient_motion: bool | None = None,
    show_beat_rail: bool = False,
    include_intro: bool | None = None,
    include_outro: bool | None = None,
    bookend_music: bool | None = None,
    background_music: str | None = None,
    video_encoder: str = "libx264",
    fps: int | None = None,
    crf: int | None = None,
    preset: str = "medium",
    verify: bool = True,
    deep_verify: bool = False,
    overwrite: bool = True,
    write_receipt: bool = True,
    asset_root: Path | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> ExplainerVideoResult:
    """Validate and render a declarative explainer storyboard end-to-end."""
    spec = (
        spec_or_path
        if isinstance(spec_or_path, ExplainerStoryboardSpec)
        else load_explainer_storyboard(spec_or_path)
    )
    audit = validate_explainer_storyboard(spec)
    if not audit.ok:
        raise ValueError("Invalid explainer storyboard:\n" + "\n".join(audit.errors))

    resolved_asset_root = (
        Path(asset_root).expanduser().resolve()
        if asset_root is not None
        else (
            Path(spec_or_path).expanduser().resolve().parent
            if not isinstance(spec_or_path, ExplainerStoryboardSpec)
            else Path(out_dir).expanduser().resolve()
        )
    )

    eff_bgm = (
        background_music
        if background_music is not None
        else (spec.background_music or None)
    )
    if eff_bgm and str(eff_bgm).strip().lower() not in {
        "documentary",
        "sizzle",
        "none",
        "off",
    }:
        bgm_p = Path(str(eff_bgm)).expanduser()
        if not bgm_p.is_absolute():
            eff_bgm = str((resolved_asset_root / bgm_p).resolve())

    hero_tex_intro = ""
    for sc in spec.scenes:
        pl = sc.payload or {}
        hero_tex_intro = str(
            pl.get("hero_tex") or pl.get("master_tex") or pl.get("formula_tex") or ""
        ).strip()
        if hero_tex_intro:
            break

    return render_explainer_video(
        storyboard_to_scene_specs(spec),
        build_storyboard_scene_renderers(spec, asset_root=resolved_asset_root),
        out_dir,
        title=spec.title,
        output_filename=spec.output_filename,
        brand_label=spec.brand_label,
        ribbon_style=str(ribbon_style or spec.ribbon_style or "auto"),
        ambient_motion=(
            bool(spec.ambient_motion)
            if ambient_motion is None
            else bool(ambient_motion)
        ),
        show_beat_rail=bool(show_beat_rail),
        include_intro=(
            bool(spec.include_intro) if include_intro is None else bool(include_intro)
        ),
        include_outro=(
            bool(spec.include_outro) if include_outro is None else bool(include_outro)
        ),
        bookend_music=(
            bool(spec.bookend_music) if bookend_music is None else bool(bookend_music)
        ),
        intro_subtitle=spec.subtitle,
        intro_hero_tex=hero_tex_intro,
        background_music=eff_bgm,
        video_encoder=video_encoder,
        palette=get_explainer_palette(spec.palette),
        thumbnail_renderer=_make_thumbnail_renderer(spec),
        description_summary=spec.description_summary,
        key_takeaways=spec.key_takeaways,
        x_hashtags=spec.x_hashtags,
        extra_pronunciations=spec.extra_pronunciations or None,
        qa_only=qa_only,
        qa_per_beat=qa_per_beat,
        qa_scenes=qa_scenes,
        reuse_voiceover=reuse_voiceover,
        incremental_cache=incremental_cache,
        silent=silent,
        profile=profile,
        engine=engine,
        voice=voice,
        prompt_path=prompt_path,
        speed=speed,
        lang=lang,
        add_chimes=add_chimes,
        fps=int(fps or spec.fps),
        crf=int(spec.crf if crf is None else crf),
        preset=preset,
        xfade_s=float(spec.xfade_s),
        verify=verify,
        deep_verify=deep_verify,
        overwrite=overwrite,
        write_receipt=write_receipt,
        progress_callback=progress_callback,
    )


__all__ = [
    "build_storyboard_scene_renderers",
    "estimate_storyboard_timeline",
    "render_explainer_storyboard",
    "render_storyboard_frame_qimage",
    "storyboard_to_scene_specs",
    "synthesize_storyboard_narration",
]
