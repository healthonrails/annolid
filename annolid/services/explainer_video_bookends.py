"""Shared branded start (intro) and end (outro) segments with bumper-only music.

Provides reusable, topic-agnostic studio bookends that wrap any Annolid
explainer video:

1. **Animated Studio Intro (`draw_explainer_intro_frame`, default 3.2 s)**:
   Full-bleed dark-obsidian title bumper with subtle geometric orbit/wave rings,
   brand pill, video title, optional subtitle / hero STIX LaTeX teaser, and
   chapter/act roadmap badge.
2. **Broadcast YouTube End-Screen Outro (`draw_explainer_outro_frame`, default 5.0 s)**:
   Full-bleed closing card pairing a crisp *Key Takeaways* summary on the left
   with YouTube-safe end-screen card frames on the right so clickable end-screen
   elements never obscure slide content.
3. **Intro/Outro-Only Studio Bumper Music (`compose_bookended_audio_track`)**:
   Synthesizes a warm, modern science-documentary opening bumper and resolving
   closing chord bed in pure NumPy (zero external audio dependencies), keeping
   the entire **main spoken content track 100% clean and dry by default** unless
   explicit main-content ``background_music`` is requested.

All ``qtpy`` / ``numpy`` imports remain lazy so lean ``annolid[gui]`` installs
import this module cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import wave

from annolid.services.explainer_video_board import (
    CANVAS_H,
    CANVAS_W,
    DARK_LECTURE_PALETTE,
    ExplainerPalette,
    clamp01,
    draw_board_background,
    draw_card,
    draw_pill,
    ease_in_out,
    ease_out,
    make_font,
    qcol,
)


@dataclass(frozen=True)
class BookendConfig:
    """Configuration for shared start (intro) and end (outro) video segments."""

    include_intro: bool = True
    include_outro: bool = True
    intro_duration_s: float = 3.2
    outro_duration_s: float = 5.0
    bookend_music: bool = True
    intro_subtitle: str = ""
    intro_hero_tex: str = ""
    outro_cta: str = "Explore · Question · Keep Learning"

    @property
    def effective_intro_s(self) -> float:
        return max(0.0, float(self.intro_duration_s)) if self.include_intro else 0.0

    @property
    def effective_outro_s(self) -> float:
        return max(0.0, float(self.outro_duration_s)) if self.include_outro else 0.0


# ---------------------------------------------------------------------------
# Pure-NumPy Studio Intro & Outro Bumper Music Synthesis (Zero Extra Deps)
# ---------------------------------------------------------------------------
def _midi_hz(note: float) -> float:
    return 440.0 * (2.0 ** ((float(note) - 69.0) / 12.0))


def _soft_warm_chord(
    midi_notes: Sequence[float],
    dur_s: float,
    sr: int,
    *,
    attack_s: float = 0.22,
    release_s: float = 0.85,
) -> Any:
    import numpy as np

    n = max(1, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig_l = np.zeros(n, dtype=np.float64)
    sig_r = np.zeros(n, dtype=np.float64)
    for idx, note in enumerate(midi_notes):
        f0 = _midi_hz(note)
        # Subtle stereo detuning + gentle 2nd/3rd harmonic warmth (no harsh buzzing)
        det = 0.0022 if idx % 2 == 0 else -0.0022
        w_l = (
            0.62 * np.sin(2.0 * math.pi * f0 * (1.0 + det) * t)
            + 0.24 * np.sin(2.0 * math.pi * (f0 * 2.0) * t + 0.4)
            + 0.09 * np.sin(2.0 * math.pi * (f0 * 3.0) * t + 1.1)
        )
        w_r = (
            0.62 * np.sin(2.0 * math.pi * f0 * (1.0 - det) * t + 0.15)
            + 0.24 * np.sin(2.0 * math.pi * (f0 * 2.0) * t + 0.7)
            + 0.09 * np.sin(2.0 * math.pi * (f0 * 3.0) * t + 1.4)
        )
        pan = 0.38 + 0.24 * (idx / float(max(1, len(midi_notes) - 1)))
        sig_l += w_l * (1.0 - pan * 0.35)
        sig_r += w_r * (0.65 + pan * 0.35)

    scale = 1.0 / max(1.0, float(len(midi_notes)) ** 0.75)
    stereo = np.column_stack([sig_l, sig_r]) * scale

    att_n = min(n, max(1, int(round(attack_s * sr))))
    rel_n = min(n, max(1, int(round(release_s * sr))))
    env = np.ones(n, dtype=np.float64)
    env[:att_n] *= 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, att_n))
    env[-rel_n:] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, rel_n))
    return stereo * env[:, None]


def _bell_pluck(midi_note: float, dur_s: float, sr: int) -> Any:
    import numpy as np

    n = max(1, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = _midi_hz(midi_note)
    att = np.minimum(1.0, t / 0.008)
    body = (
        0.68 * np.sin(2.0 * math.pi * f0 * t) * np.exp(-t * 3.4)
        + 0.24 * np.sin(2.0 * math.pi * (f0 * 2.0) * t) * np.exp(-t * 6.5)
        + 0.08 * np.sin(2.0 * math.pi * (f0 * 3.0) * t) * np.exp(-t * 11.0)
    )
    return body * att


def synthesize_bookend_music_bumper(
    kind: str,
    duration_s: float,
    *,
    sr: int = 48000,
) -> Any:
    """Synthesize a clean stereo studio music bumper for ``'intro'`` or ``'outro'``.

    Returns a float64 stereo array ``(N, 2)`` normalized cleanly for speech-matched
    level without requiring SciPy or external audio assets.
    """
    import numpy as np

    dur = max(0.5, float(duration_s))
    n = max(1, int(round(dur * sr)))
    stereo = np.zeros((n, 2), dtype=np.float64)

    def _add(sig: Any, start_s: float, gl: float, gr: float) -> None:
        s0 = int(round(start_s * sr))
        if s0 >= n or s0 < 0:
            return
        m = min(n - s0, sig.shape[0])
        if m <= 0:
            return
        if sig.ndim == 1:
            stereo[s0 : s0 + m, 0] += sig[:m] * gl
            stereo[s0 : s0 + m, 1] += sig[:m] * gr
        else:
            stereo[s0 : s0 + m, 0] += sig[:m, 0] * gl
            stereo[s0 : s0 + m, 1] += sig[:m, 1] * gr

    if str(kind).strip().lower() == "intro":
        # Bright uplifting D-major-9 documentary opener (D3-A3-E4-F#4-A4) + gentle rising arpeggio
        pad = _soft_warm_chord(
            (50, 57, 64, 66, 69),
            dur,
            sr,
            attack_s=min(0.32, dur * 0.20),
            release_s=min(0.95, dur * 0.35),
        )
        _add(pad, 0.0, 0.42, 0.42)
        notes = (62, 66, 69, 74, 76)
        step_s = min(0.26, max(0.14, (dur - 0.9) / max(1, len(notes))))
        for idx, mn in enumerate(notes):
            t_on = 0.14 + idx * step_s
            if t_on >= dur - 0.35:
                break
            pl = _bell_pluck(mn, min(1.35, dur - t_on), sr)
            pan = 0.32 + 0.36 * (idx / float(max(1, len(notes) - 1)))
            _add(pl, t_on, 0.30 * (1.0 - pan * 0.35), 0.30 * (0.65 + pan * 0.35))
    else:
        # Warm resolving two-chord outro progression: Bm7 -> Dmaj9 with smooth fade-out
        half = dur * 0.46
        c1 = _soft_warm_chord(
            (47, 54, 57, 62, 66),
            min(dur, half + 0.55),
            sr,
            attack_s=min(0.55, dur * 0.18),
            release_s=0.65,
        )
        c2 = _soft_warm_chord(
            (50, 57, 62, 66, 69),
            max(0.5, dur - half + 0.20),
            sr,
            attack_s=0.45,
            release_s=min(1.45, max(0.4, dur * 0.34)),
        )
        _add(c1, 0.0, 0.38, 0.38)
        _add(c2, max(0.0, half - 0.20), 0.44, 0.44)
        outro_notes = (74, 69, 66, 62, 69, 74)
        step_s = min(0.42, max(0.20, (dur - 1.4) / max(1, len(outro_notes))))
        for idx, mn in enumerate(outro_notes):
            t_on = 0.25 + idx * step_s
            if t_on >= dur - 0.65:
                break
            pl = _bell_pluck(mn, min(1.5, dur - t_on), sr)
            pan = 0.30 + 0.40 * (idx % 2)
            _add(pl, t_on, 0.24 * (1.0 - pan * 0.3), 0.24 * (0.7 + pan * 0.3))

    # Gentle soft-clipping and clean boundary fade so there are zero clicks
    stereo = np.tanh(stereo * 1.10) * 0.85
    edge = min(n // 4, max(1, int(round(0.025 * sr))))
    stereo[:edge] *= np.linspace(0.0, 1.0, edge)[:, None]
    stereo[-edge:] *= np.linspace(1.0, 0.0, edge)[:, None]
    return stereo


def _read_wav_stereo_f64(path: Path) -> tuple[Any, int]:
    import numpy as np

    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV at {path}, got sampwidth={sw}")
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if ch == 1:
        return np.column_stack([arr, arr]), sr
    return arr.reshape(-1, ch)[:, :2], sr


def _write_wav_stereo_atomic(path: Path, stereo: Any, sr: int) -> Path:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(stereo, -0.98, 0.98)
    pcm = (clipped * 32767.0).astype(np.int16)
    tmp = path.parent / f".{path.stem}.part.wav"
    try:
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm.tobytes())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def compose_bookended_audio_track(
    main_audio_path: str | Path,
    out_wav_path: str | Path,
    *,
    intro_duration_s: float = 0.0,
    outro_duration_s: float = 0.0,
    bookend_music: bool = True,
    silent: bool = False,
    music_rel_db: float = -3.5,
) -> tuple[Path, float]:
    """Prepend intro and append outro audio around ``main_audio_path`` untouched.

    Main content audio stays 100% clean (zero added background music) while the
    shared intro and outro segments carry smooth studio bumper music when
    ``bookend_music=True`` and ``silent=False``.

    Returns ``(output_wav_path, exact_total_duration_s)``.
    """
    import numpy as np

    src_path = Path(main_audio_path)
    dst_path = Path(out_wav_path)
    intro_s = max(0.0, float(intro_duration_s))
    outro_s = max(0.0, float(outro_duration_s))
    if intro_s <= 0.0 and outro_s <= 0.0:
        main_st, sr = _read_wav_stereo_f64(src_path)
        return src_path, float(main_st.shape[0]) / float(sr)

    main_st, sr = _read_wav_stereo_f64(src_path)
    n_intro = int(round(intro_s * sr))
    n_main = int(main_st.shape[0])
    n_outro = int(round(outro_s * sr))
    total_n = n_intro + n_main + n_outro

    out = np.zeros((total_n, 2), dtype=np.float64)
    out[n_intro : n_intro + n_main] = main_st

    if bookend_music and not silent:
        # Match bumper music level smoothly to active main-content RMS
        mono_abs = np.abs(0.5 * (main_st[:, 0] + main_st[:, 1]))
        active = mono_abs[mono_abs > 0.012]
        ref_rms = float(np.sqrt(np.mean(active**2))) if active.size > 0 else 0.12
        target_music_rms = ref_rms * (10.0 ** (float(music_rel_db) / 20.0))

        def _scale_bumper(bumper: Any) -> Any:
            s_rms = float(np.sqrt(np.mean(bumper**2)))
            if s_rms < 1e-6:
                return bumper
            peak = max(float(np.max(np.abs(bumper))), 1e-6)
            gain = min(target_music_rms / s_rms, 0.78 / peak)
            return bumper * gain

        if n_intro > 0:
            # Tiny 0.35s fade tail overlapping scene 1's silent lead-in for a seamless handoff
            tail_n = min(n_main, int(round(0.35 * sr)))
            intro_bumper = _scale_bumper(
                synthesize_bookend_music_bumper(
                    "intro", (n_intro + tail_n) / float(sr), sr=sr
                )
            )
            m = min(total_n, intro_bumper.shape[0])
            out[:m] += intro_bumper[:m]

        if n_outro > 0:
            # Gentle 0.45s music swell starting during the last scene's silent tail pad
            lead_n = min(n_main, int(round(0.45 * sr)))
            outro_start = n_intro + n_main - lead_n
            outro_bumper = _scale_bumper(
                synthesize_bookend_music_bumper(
                    "outro", (n_outro + lead_n) / float(sr), sr=sr
                )
            )
            m = min(total_n - outro_start, outro_bumper.shape[0])
            if m > 0:
                out[outro_start : outro_start + m] += outro_bumper[:m]

    _write_wav_stereo_atomic(dst_path, out, sr)
    return dst_path, float(total_n) / float(sr)


# ---------------------------------------------------------------------------
# Shared Animated Studio Intro & Broadcast YouTube Outro Frame Renderers
# ---------------------------------------------------------------------------
def draw_explainer_intro_frame(
    p: Any,
    t_intro: float,
    duration_s: float,
    *,
    title: str,
    brand_label: str = "EXPLAINER · STEP BY STEP",
    subtitle: str = "",
    hero_tex: str = "",
    scenes_meta: Sequence[Mapping[str, Any]] = (),
    main_duration_s: float = 0.0,
    width: int = CANVAS_W,
    height: int = CANVAS_H,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    """Render one frame of the shared animated studio intro bumper (no top ribbon)."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_motion_core import draw_text_box, draw_write_latex

    dur = max(0.5, float(duration_s))
    u = clamp01(float(t_intro) / dur)
    enter = ease_out(min(1.0, float(t_intro) / 0.65))
    cx = float(width) * 0.5
    cy = float(height) * 0.5

    draw_board_background(p, width=width, height=height, palette=palette)

    p.save()
    # Animated orbital geometry rings & luminous studio aura signature
    rad = QtGui.QRadialGradient(
        cx + 45.0 * math.sin(u * math.pi),
        cy * 0.88,
        float(width) * 0.44,
    )
    rad.setColorAt(0.0, qcol(palette.cyan, 0.16 * enter))
    rad.setColorAt(0.52, qcol(palette.violet, 0.07 * enter))
    rad.setColorAt(1.0, QtGui.QColor(0, 0, 0, 0))
    p.fillRect(0, 0, width, height, rad)

    # Rotating precision geometric rings in the background
    for r_idx, (rx, ry, col, speed_dir, dash) in enumerate(
        (
            (540.0, 220.0, palette.cyan, 1.0, False),
            (680.0, 290.0, palette.amber, -0.7, True),
            (410.0, 165.0, palette.teal, 1.35, False),
        )
    ):
        p.save()
        p.translate(cx, cy)
        p.rotate((-14.0 + r_idx * 13.0) + speed_dir * u * 22.0)
        pen = QtGui.QPen(
            qcol(col, (0.22 if not dash else 0.16) * enter),
            1.6,
            QtCore.Qt.DashLine if dash else QtCore.Qt.SolidLine,
        )
        p.setPen(pen)
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawEllipse(QtCore.QPointF(0.0, 0.0), rx * enter, ry * enter)
        # Orbiting light dot along the ellipse
        ang = u * math.pi * 1.4 * speed_dir + r_idx * 2.1
        ox = rx * enter * math.cos(ang)
        oy = ry * enter * math.sin(ang)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcol(col, 0.85 * enter))
        p.drawEllipse(QtCore.QPointF(ox, oy), 4.2, 4.2)
        p.restore()

    # Sweeping top and bottom studio light rules
    rule_w = min(float(width) * 0.56, 980.0) * ease_out(min(1.0, float(t_intro) / 0.80))
    if rule_w > 8.0:
        for ry_pos in (210.0, float(height) - 210.0):
            lg = QtGui.QLinearGradient(cx - rule_w * 0.5, 0, cx + rule_w * 0.5, 0)
            lg.setColorAt(0.0, QtGui.QColor(0, 0, 0, 0))
            lg.setColorAt(0.25, qcol(palette.cyan, 0.65 * enter))
            lg.setColorAt(0.50, qcol(palette.amber, 0.85 * enter))
            lg.setColorAt(0.75, qcol(palette.cyan, 0.65 * enter))
            lg.setColorAt(1.0, QtGui.QColor(0, 0, 0, 0))
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(lg)
            p.drawRoundedRect(
                QtCore.QRectF(cx - rule_w * 0.5, ry_pos, rule_w, 2.4), 1.2, 1.2
            )

    # Brand badge pill
    p.setOpacity(enter)
    draw_pill(
        p,
        cx,
        286.0,
        brand_label,
        bg=palette.cyan,
        bg_alpha=0.20,
        border=palette.cyan,
        fg=palette.cyan,
        font_size=20,
        pad_x=28.0,
        pad_y=8.0,
        palette=palette,
    )

    # Bold hero video title
    title_enter = ease_out(clamp01((float(t_intro) - 0.14) / 0.60))
    p.save()
    p.setOpacity(title_enter)
    title_y = 340.0 + (1.0 - title_enter) * 18.0
    draw_text_box(
        p,
        QtCore.QRectF(140.0, title_y, float(width) - 280.0, 210.0),
        title,
        size=60,
        bold=True,
        color=palette.text,
        align="center",
        valign="center",
        parse_math=True,
        palette=palette,
    )
    p.restore()

    # Optional hero STIX LaTeX equation OR subtitle
    mid_enter = ease_out(clamp01((float(t_intro) - 0.38) / 0.65))
    if hero_tex and mid_enter > 0.02:
        eq_box = QtCore.QRectF(cx - 460.0, 578.0, 920.0, 146.0)
        p.save()
        p.setOpacity(mid_enter)
        draw_card(
            p,
            eq_box,
            fill=palette.panel,
            fill_alpha=0.88,
            border=palette.amber,
            border_alpha=0.82,
            border_w=2.0,
            radius=20.0,
            glow=palette.amber,
            palette=palette,
        )
        draw_write_latex(
            p,
            eq_box.center().x(),
            eq_box.center().y(),
            hero_tex,
            progress=mid_enter,
            font_size=34,
            color=palette.amber,
            max_width=850.0,
            max_height=114.0,
        )
        p.restore()
    elif subtitle and mid_enter > 0.02:
        p.save()
        p.setOpacity(mid_enter)
        draw_text_box(
            p,
            QtCore.QRectF(200.0, 576.0, float(width) - 400.0, 110.0),
            subtitle,
            size=26,
            italic=True,
            family=palette.font_note,
            color=palette.amber,
            align="center",
            valign="center",
            parse_math=True,
            palette=palette,
        )
        p.restore()

    # Clean metadata pill along the bottom (Acts · Chapters · Runtime)
    meta_enter = ease_out(clamp01((float(t_intro) - 0.55) / 0.55))
    if meta_enter > 0.02 and scenes_meta:
        acts = []
        for sm in scenes_meta:
            a = str(sm.get("act") or "").strip()
            if a and a not in acts:
                acts.append(a)
        parts = []
        if acts:
            parts.append(f"{len(acts)} ACTS")
        parts.append(f"{len(scenes_meta)} CHAPTERS")
        if main_duration_s >= 60.0:
            parts.append(f"{int(round(main_duration_s / 60.0))} MIN DEEP DIVE")
        p.save()
        p.setOpacity(meta_enter)
        draw_pill(
            p,
            cx,
            786.0,
            "  ·  ".join(parts),
            bg=palette.panel_alt,
            bg_alpha=0.90,
            border=palette.border,
            fg=palette.subtext,
            font_size=16,
            pad_x=24.0,
            pad_y=7.0,
            palette=palette,
        )
        p.restore()

    # Smooth opening fade from obsidian
    if t_intro < 0.35:
        a = 1.0 - ease_out(t_intro / 0.35)
        bg = QtGui.QColor(palette.bg_top)
        p.fillRect(
            0,
            0,
            width,
            height,
            QtGui.QColor(bg.red(), bg.green(), bg.blue(), int(round(255 * a))),
        )
    p.restore()


def draw_explainer_outro_frame(
    p: Any,
    t_outro: float,
    duration_s: float,
    *,
    title: str,
    brand_label: str = "EXPLAINER · STEP BY STEP",
    key_takeaways: Sequence[str] = (),
    scenes_meta: Sequence[Mapping[str, Any]] = (),
    cta_text: str = "Explore · Question · Keep Learning",
    width: int = CANVAS_W,
    height: int = CANVAS_H,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    """Render one frame of the shared broadcast YouTube outro end-screen card."""
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_motion_core import draw_text_box

    dur = max(0.5, float(duration_s))
    u = clamp01(float(t_outro) / dur)
    enter = ease_out(min(1.0, float(t_outro) / 0.65))

    draw_board_background(p, width=width, height=height, palette=palette)

    p.save()
    # Gentle warm closing aura
    rad = QtGui.QRadialGradient(
        float(width) * (0.48 + 0.08 * math.sin(u * math.pi)),
        float(height) * 0.42,
        float(width) * 0.50,
    )
    rad.setColorAt(0.0, qcol(palette.teal, 0.13 * enter))
    rad.setColorAt(0.55, qcol(palette.amber, 0.06 * enter))
    rad.setColorAt(1.0, QtGui.QColor(0, 0, 0, 0))
    p.fillRect(0, 0, width, height, rad)

    p.setOpacity(enter)

    # Top closing header
    draw_pill(
        p,
        96.0,
        104.0,
        f"{brand_label}  ·  THANKS FOR WATCHING",
        bg=palette.amber,
        bg_alpha=0.20,
        border=palette.amber,
        fg=palette.amber,
        font_size=16,
        pad_x=22.0,
        pad_y=7.0,
        align_left=True,
        palette=palette,
    )
    draw_text_box(
        p,
        QtCore.QRectF(96.0, 146.0, float(width) - 192.0, 92.0),
        title,
        size=40,
        bold=True,
        color=palette.text,
        valign="center",
        parse_math=True,
        palette=palette,
    )

    # Left column: Key Takeaways recap card (or top chapter highlights)
    bullets = [str(item).strip() for item in key_takeaways if str(item or "").strip()][
        :4
    ]
    if not bullets and scenes_meta:
        bullets = [
            str(sm.get("chapter_title") or sm.get("short_tab") or "").strip()
            for sm in scenes_meta[:4]
            if str(sm.get("chapter_title") or sm.get("short_tab") or "").strip()
        ]

    left_card = QtCore.QRectF(96.0, 268.0, 880.0, 620.0)
    draw_card(
        p,
        left_card,
        fill=palette.panel,
        fill_alpha=0.92,
        border=palette.cyan,
        border_alpha=0.72,
        border_w=1.8,
        radius=20.0,
        palette=palette,
    )
    draw_pill(
        p,
        left_card.left() + 26.0,
        left_card.top() + 34.0,
        "KEY TAKEAWAYS",
        bg=palette.cyan,
        bg_alpha=0.20,
        border=palette.cyan,
        fg=palette.cyan,
        font_size=14,
        pad_x=16.0,
        pad_y=5.0,
        align_left=True,
        palette=palette,
    )
    row_colors = (palette.cyan, palette.amber, palette.green, palette.teal)
    n_b = max(1, len(bullets))
    row_h = min(168.0, (left_card.height() - 104.0) / float(n_b))
    for idx, text in enumerate(bullets):
        item_p = ease_out(clamp01((float(t_outro) - 0.18 - idx * 0.14) / 0.50))
        if item_p <= 0.02:
            continue
        ry = left_card.top() + 82.0 + idx * row_h
        rcy = ry + row_h * 0.5
        col = row_colors[idx % len(row_colors)]
        p.save()
        p.setOpacity(p.opacity() * item_p)
        if idx > 0:
            p.setPen(QtGui.QPen(qcol(palette.border, 0.45), 1.0))
            p.drawLine(
                QtCore.QPointF(left_card.left() + 28.0, ry),
                QtCore.QPointF(left_card.right() - 28.0, ry),
            )
        p.setBrush(qcol(col, 0.22))
        p.setPen(QtGui.QPen(qcol(col, 0.90), 1.6))
        p.drawEllipse(QtCore.QPointF(left_card.left() + 46.0, rcy), 16.0, 16.0)
        p.setFont(make_font(palette.font_ui, 15, bold=True))
        p.setPen(QtGui.QColor(col))
        p.drawText(
            QtCore.QRectF(left_card.left() + 30.0, rcy - 16.0, 32.0, 32.0),
            QtCore.Qt.AlignCenter,
            str(idx + 1),
        )
        draw_text_box(
            p,
            QtCore.QRectF(
                left_card.left() + 78.0,
                ry + 8.0,
                left_card.width() - 106.0,
                row_h - 16.0,
            ),
            text,
            size=20,
            color=palette.text,
            valign="center",
            parse_math=True,
            palette=palette,
        )
        p.restore()

    # Right column: YouTube End-Screen Safe Frame ("Up Next" 16:9 box + Subscribe circle)
    next_box = QtCore.QRectF(1042.0, 268.0, 782.0, 440.0)
    draw_card(
        p,
        next_box,
        fill=palette.panel_alt,
        fill_alpha=0.62,
        border=palette.amber,
        border_alpha=0.58,
        border_w=1.8,
        radius=20.0,
        palette=palette,
    )
    p.save()
    p.setPen(QtGui.QPen(qcol(palette.amber, 0.45), 1.6, QtCore.Qt.DashLine))
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawRoundedRect(next_box.adjusted(18.0, 56.0, -18.0, -22.0), 14.0, 14.0)
    p.restore()
    draw_pill(
        p,
        next_box.left() + 24.0,
        next_box.top() + 30.0,
        "WATCH NEXT",
        bg=palette.amber,
        bg_alpha=0.22,
        border=palette.amber,
        fg=palette.amber,
        font_size=13,
        pad_x=14.0,
        pad_y=4.0,
        align_left=True,
        palette=palette,
    )
    draw_text_box(
        p,
        next_box.adjusted(44.0, 96.0, -44.0, -54.0),
        "Continue the visual journey with another deep-dive explainer",
        size=24,
        bold=True,
        color=palette.subtext,
        align="center",
        valign="center",
        palette=palette,
    )

    # Bottom-right CTA & channel subscribe badge
    cta_box = QtCore.QRectF(1042.0, 736.0, 782.0, 152.0)
    draw_card(
        p,
        cta_box,
        fill=palette.panel,
        fill_alpha=0.90,
        border=palette.teal,
        border_alpha=0.72,
        border_w=1.8,
        radius=20.0,
        palette=palette,
    )
    draw_text_box(
        p,
        cta_box.adjusted(28.0, 18.0, -28.0, -54.0),
        cta_text,
        size=26,
        bold=True,
        color=palette.text,
        align="center",
        valign="center",
        palette=palette,
    )
    draw_text_box(
        p,
        cta_box.adjusted(28.0, 82.0, -28.0, -16.0),
        "Like, share, and drop the next math or physics topic you want visualized!",
        size=18,
        color=palette.subtext,
        align="center",
        valign="center",
        palette=palette,
    )

    # Smooth closing fade to obsidian over the final 0.85s
    fade_tail = min(0.85, dur * 0.35)
    rem = dur - float(t_outro)
    if rem < fade_tail:
        a = ease_in_out(1.0 - max(0.0, rem) / max(fade_tail, 1e-3))
        bg = QtGui.QColor(palette.bg_top)
        p.fillRect(
            0,
            0,
            width,
            height,
            QtGui.QColor(bg.red(), bg.green(), bg.blue(), int(round(255 * a))),
        )
    p.restore()


__all__ = [
    "BookendConfig",
    "compose_bookended_audio_track",
    "draw_explainer_intro_frame",
    "draw_explainer_outro_frame",
    "synthesize_bookend_music_bumper",
]
