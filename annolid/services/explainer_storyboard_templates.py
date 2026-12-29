"""Shared helpers, 3D scene renderer, and documentary templates for explainer storyboards."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from annolid.domain.explainer_video import (
    HistoricalFigure,
    StoryAside,
    StoryboardBeatSpec,
    StoryboardSceneSpec,
    compile_safe_math_expr_nd,
)
from annolid.services.explainer_motion import (
    STORY_KIND_STYLES,
    ValueTracker,
    draw_act_interlude,
    draw_archival_plate,
    draw_beat_stepper,
    draw_callout_banner,
    draw_case_study_card,
    draw_parameter_slider,
    draw_prediction_challenge,
    draw_quote_ribbon,
    draw_story_cameo,
    draw_text_box,
    draw_write_latex,
    smooth,
)
from annolid.services.explainer_video_kit import (
    ExplainerPalette,
    beat_prog,
    clamp01,
    draw_card,
    draw_pill,
    draw_scene_header,
)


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


__all__ = [
    "_active_beat_info",
    "_build_scene_tracker",
    "_draw_storyboard_header",
    "_render_act_interlude",
    "_render_case_study",
    "_render_discovery_story",
    "_render_prediction_challenge",
    "_render_scene_3d",
    "_render_scene_3d_sidebar",
    "_render_woven_story_aside",
    "_resolve_accent",
    "_resolve_asset_path",
]
