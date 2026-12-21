"""Guardrailed post-production & multi-platform repurposing engine for Annolid videos.

Brings KinoCut-style local-first post-production workflows to Annolid's tutorial,
explainer, cinema, and lab videos:

- **Multi-format Repurposing** (:func:`repurpose_video`, :func:`repurpose_chapters`):
  Convert 16:9 renders or specific chapters into ``youtube_shorts``, ``tiktok``,
  ``instagram_reels`` (9:16), ``x_square`` (1:1), or ``youtube_1080p`` (16:9) using
  ``letterbox_blur`` (slide/equation-safe), ``center_crop``, or ``motion_track``
  (damped OpenCV subject tracking with shot-cut resets), plus platform UI
  safe-area preview stills (``safe_area_preview.jpg``).
- **Safe-Area Captions & Burn-In** (:func:`export_ass_subtitles`, :func:`burn_captions`):
  Export platform-safe ``.ass`` subtitles (``pill``, ``minimal``, or word-timed
  ``karaoke``) and burn captions with zero ``libass`` requirement via offscreen
  Qt ``QPainter`` fallback when FFmpeg lacks ``ass``/``subtitles`` filters.
- **Dead-Air Detection & Trimming** (:func:`detect_silence_intervals`, :func:`trim_silence`):
  Detect long silence spans via FFmpeg ``silencedetect`` and tighten dead air
  with natural speech padding (supports ``dry_run=True``).
- **Preflight-Validated Multi-Clip Merge** (:func:`merge_videos`):
  Normalizes resolution, FPS, pixel format, and missing audio streams before
  concatenating or crossfading clips.

Every mutating operation runs fail-closed preflight checks (``overwrite=False``
by default), writes outputs atomically via temp file + ``os.replace``, runs
post-render quality gates, and writes a verifiable ``video_receipt.json``.

Heavy optional dependencies (``cv2``, ``numpy``, ``qtpy``) are imported lazily
inside functions so lean ``annolid[gui]`` installs import cleanly.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Sequence

from annolid.domain.video_production import (
    MediaInterval,
    PlatformPreset,
    SUPPORTED_CAPTION_STYLES,
    SUPPORTED_FRAMING_MODES,
    SafeAreaRect,
    SrtCue,
    format_ass_timestamp,
    get_platform_preset,
    parse_srt_text,
    render_srt_text,
    slice_srt_cues,
)
from annolid.services.video_quality import (
    build_video_receipt,
    ffmpeg_has_filter,
    parse_silence_segments,
    preflight_check_video_operation,
    probe_media_streams,
    run_video_quality_gates,
    write_video_receipt,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text


def _ensure_offscreen_qt() -> Any:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(["annolid-video-studio"])
    return app


def _escape_ass_text(text: str) -> str:
    return (
        str(text or "")
        .replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\n", r"\N")
    )


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path for FFmpeg lavfi filter values (e.g. ``ass=filename=...``).

    Handles backslashes, colons (Windows drive letters), quotes, commas,
    semicolons, and bracket characters safely across POSIX and Windows.
    """
    raw = str(path.resolve()).replace("\\", "/")
    for ch in ("\\", ":", "'", ",", ";", "[", "]"):
        raw = raw.replace(ch, f"\\{ch}")
    return raw


def _receipt_path_for_output(
    out_path: Path, explicit_receipt: str | Path | None
) -> Path:
    if explicit_receipt is not None:
        return Path(explicit_receipt).expanduser().resolve()
    return out_path.parent / f"{out_path.stem}_receipt.json"


# ---------------------------------------------------------------------------
# SRT / Timeline -> ASS Subtitle Export
# ---------------------------------------------------------------------------


def export_ass_subtitles(
    cues: Sequence[SrtCue],
    out_ass_path: str | Path,
    *,
    platform: str | PlatformPreset = "youtube_1080p",
    style: str = "pill",
    font_name: str = "Arial",
    font_size: int | None = None,
) -> Path:
    """Compile timed :class:`SrtCue` captions into a platform-safe ``.ass`` file."""
    preset = (
        platform
        if isinstance(platform, PlatformPreset)
        else get_platform_preset(platform)
    )
    norm_style = str(style or "pill").strip().lower()
    if norm_style not in SUPPORTED_CAPTION_STYLES:
        raise ValueError(
            f"Unsupported caption style {style!r}. Supported: {', '.join(SUPPORTED_CAPTION_STYLES)}"
        )

    w, h = preset.width, preset.height
    sx, _sy, sw, _sh = preset.safe_area.to_pixel_box(w, h)
    margin_l = max(24, sx)
    margin_r = max(24, w - (sx + sw))
    margin_v = max(28, int(round(preset.safe_area.bottom_frac * h)) + 16)
    size = int(font_size) if font_size is not None else (54 if h > w else 44)

    # ASS colors are &HAABBGGRR
    if norm_style == "minimal":
        primary = "&H00FFFFFF"
        secondary = "&H0024BFFB"
        outline_col = "&H00120A07"
        back_col = "&H80000000"
        border_style = 1
        outline_w = 3
        shadow_w = 1
    elif norm_style == "karaoke":
        primary = "&H0024BFFB"  # highlighted gold/amber
        secondary = "&H00F8FAFC"  # upcoming crisp white
        outline_col = "&H001A1008"
        back_col = "&HA01E1109"
        border_style = 3
        outline_w = 10
        shadow_w = 0
    else:  # pill
        primary = "&H00F8FAFC"
        secondary = "&H0024BFFB"
        outline_col = "&H001E1109"
        back_col = "&HAA1E1109"
        border_style = 3
        outline_w = 10
        shadow_w = 0

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {w}\n"
        f"PlayResY: {h}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font_name},{size},{primary},{secondary},{outline_col},{back_col},"
        f"-1,0,0,0,100,100,0,0,{border_style},{outline_w},{shadow_w},2,{margin_l},{margin_r},{margin_v},1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events: list[str] = []
    for cue in cues:
        start_ts = format_ass_timestamp(cue.start_s)
        end_ts = format_ass_timestamp(cue.end_s)
        if norm_style == "karaoke":
            words = cue.text.split()
            total_cs = max(1, int(round((cue.end_s - cue.start_s) * 100.0)))
            if words:
                weights = [max(2, len(w_tok)) for w_tok in words]
                w_sum = sum(weights)
                allocated = 0
                parts: list[str] = []
                for idx, (tok, wt) in enumerate(zip(words, weights)):
                    if idx == len(words) - 1:
                        cs = max(1, total_cs - allocated)
                    else:
                        cs = max(1, int(round(total_cs * wt / w_sum)))
                        allocated += cs
                    parts.append(f"{{\\kf{cs}}}{_escape_ass_text(tok)}")
                body = " ".join(parts)
            else:
                body = _escape_ass_text(cue.text)
        else:
            body = _escape_ass_text(cue.text)
        events.append(f"Dialogue: 0,{start_ts},{end_ts},Default,,0,0,0,,{body}")

    out_path = Path(out_ass_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_path, header + "\n".join(events) + "\n")
    return out_path


# ---------------------------------------------------------------------------
# Qt/QPainter Safe-Area Captions & QA Overlay Preview (Zero-libass)
# ---------------------------------------------------------------------------


def _find_active_cue(cues: Sequence[SrtCue], t_sec: float) -> SrtCue | None:
    for cue in cues:
        if cue.start_s <= t_sec <= cue.end_s:
            return cue
    return None


def _wrap_words(
    metrics: Any, words: Sequence[str], max_width: float
) -> list[list[int]]:
    """Group word indices into lines fitting ``max_width`` pixels."""
    lines: list[list[int]] = []
    current: list[int] = []
    current_text = ""
    for idx, word in enumerate(words):
        cand = f"{current_text} {word}".strip() if current_text else word
        if current and metrics.horizontalAdvance(cand) > max_width:
            lines.append(current)
            current = [idx]
            current_text = word
        else:
            current.append(idx)
            current_text = cand
    if current:
        lines.append(current)
    return lines[:3]


def _draw_title_banner_qt(
    painter: Any,
    title: str,
    width: int,
    height: int,
    safe_area: SafeAreaRect,
) -> None:
    from qtpy import QtCore, QtGui

    text = str(title or "").strip()
    if not text:
        return
    sx, sy, sw, _sh = safe_area.to_pixel_box(width, height)
    font_px = 30 if height > width else 24
    font = QtGui.QFont()
    font.setStyleHint(QtGui.QFont.SansSerif)
    font.setPixelSize(font_px)
    font.setBold(True)
    painter.save()
    painter.setFont(font)
    fm = painter.fontMetrics()
    text_w = min(sw - 44, fm.horizontalAdvance(text))
    pill_w = min(sw, text_w + 44)
    pill_h = fm.height() + 22
    px = sx + (sw - pill_w) * 0.5
    py = sy + 12.0
    rect = QtCore.QRectF(px, py, pill_w, pill_h)
    painter.setBrush(QtGui.QColor(11, 17, 30, 220))
    painter.setPen(QtGui.QPen(QtGui.QColor("#38BDF8"), 2.0))
    painter.drawRoundedRect(rect, 14.0, 14.0)
    painter.setPen(QtGui.QColor("#F8FAFC"))
    painter.drawText(
        rect.adjusted(16, 0, -16, 0),
        QtCore.Qt.AlignCenter | QtCore.Qt.TextSingleLine,
        fm.elidedText(text, QtCore.Qt.ElideRight, int(pill_w - 32)),
    )
    painter.restore()


def _draw_caption_overlay_qt(
    painter: Any,
    cues: Sequence[SrtCue],
    t_sec: float,
    width: int,
    height: int,
    safe_area: SafeAreaRect,
    *,
    style: str = "pill",
) -> None:
    from qtpy import QtCore, QtGui

    cue = _find_active_cue(cues, t_sec)
    if cue is None:
        return
    words = cue.text.split()
    if not words:
        return

    sx, sy, sw, sh = safe_area.to_pixel_box(width, height)
    font_px = 42 if height > width else 34
    font = QtGui.QFont()
    font.setStyleHint(QtGui.QFont.SansSerif)
    font.setPixelSize(font_px)
    font.setBold(True)

    painter.save()
    painter.setFont(font)
    fm = painter.fontMetrics()
    max_text_w = max(120.0, sw - 48.0)
    line_groups = _wrap_words(fm, words, max_text_w)
    if not line_groups:
        painter.restore()
        return

    line_h = fm.height() + 8
    block_h = len(line_groups) * line_h
    line_texts = [" ".join(words[i] for i in grp) for grp in line_groups]
    block_w = min(sw, max(fm.horizontalAdvance(lt) for lt in line_texts) + 44)
    box_h = block_h + 24
    box_x = sx + (sw - block_w) * 0.5
    box_y = sy + sh - box_h - 14.0
    box_rect = QtCore.QRectF(box_x, box_y, block_w, box_h)

    norm_style = str(style or "pill").strip().lower()
    if norm_style in {"pill", "karaoke"}:
        painter.setBrush(QtGui.QColor(9, 15, 28, 218))
        painter.setPen(QtGui.QPen(QtGui.QColor(56, 189, 248, 175), 2.0))
        painter.drawRoundedRect(box_rect, 16.0, 16.0)

    # Active word index for karaoke highlight
    active_word_idx = -1
    if norm_style == "karaoke":
        frac = max(
            0.0, min(0.9999, (t_sec - cue.start_s) / max(0.05, cue.end_s - cue.start_s))
        )
        weights = [max(2, len(w_tok)) for w_tok in words]
        total_w = float(sum(weights))
        cum = 0.0
        for idx, wt in enumerate(weights):
            cum += wt / total_w
            if frac <= cum:
                active_word_idx = idx
                break
        if active_word_idx < 0:
            active_word_idx = len(words) - 1

    space_w = fm.horizontalAdvance(" ")
    y_cursor = box_y + 12.0 + fm.ascent()
    painter.setClipRect(box_rect.adjusted(4.0, 2.0, -4.0, -2.0))
    for grp, line_txt in zip(line_groups, line_texts):
        lw = fm.horizontalAdvance(line_txt)
        x_cursor = max(box_x + 12.0, sx + (sw - lw) * 0.5)
        if norm_style == "minimal":
            # High-contrast dark outline shadow + white text
            painter.setPen(QtGui.QColor(5, 8, 15, 235))
            for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2), (2, 2)):
                painter.drawText(QtCore.QPointF(x_cursor + ox, y_cursor + oy), line_txt)
            painter.setPen(QtGui.QColor("#FFFFFF"))
            painter.drawText(QtCore.QPointF(x_cursor, y_cursor), line_txt)
        elif norm_style == "karaoke":
            for w_idx in grp:
                token = words[w_idx]
                tw = fm.horizontalAdvance(token)
                if w_idx == active_word_idx:
                    painter.setPen(QtGui.QColor("#FBBF24"))
                elif w_idx < active_word_idx:
                    painter.setPen(QtGui.QColor("#F8FAFC"))
                else:
                    painter.setPen(QtGui.QColor("#CBD5E1"))
                painter.drawText(QtCore.QPointF(x_cursor, y_cursor), token)
                x_cursor += tw + space_w
        else:
            painter.setPen(QtGui.QColor("#F8FAFC"))
            painter.drawText(QtCore.QPointF(x_cursor, y_cursor), line_txt)
        y_cursor += line_h
    painter.restore()


def render_safe_area_preview_jpg(
    frame_rgb: Any,
    out_jpg: str | Path,
    *,
    preset: PlatformPreset,
    cues: Sequence[SrtCue] = (),
    sample_t_s: float = 0.0,
    caption_style: str = "pill",
    title_banner: str = "",
) -> Path:
    """Save a QA still showing platform UI exclusion overlays over a rendered frame."""
    _ensure_offscreen_qt()
    import numpy as np
    from qtpy import QtCore, QtGui

    arr = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    img = QtGui.QImage(arr.data, w, h, w * 3, QtGui.QImage.Format_RGB888).copy()

    painter = QtGui.QPainter(img)
    try:
        painter.setRenderHints(
            QtGui.QPainter.Antialiasing | QtGui.QPainter.TextAntialiasing
        )
        if title_banner:
            _draw_title_banner_qt(painter, title_banner, w, h, preset.safe_area)
        if cues:
            _draw_caption_overlay_qt(
                painter,
                cues,
                sample_t_s,
                w,
                h,
                preset.safe_area,
                style=caption_style,
            )

        sx, sy, sw, sh = preset.safe_area.to_pixel_box(w, h)
        excl = QtGui.QColor(239, 68, 68, 72)
        painter.fillRect(QtCore.QRectF(0, 0, w, sy), excl)
        painter.fillRect(QtCore.QRectF(0, sy + sh, w, max(0, h - (sy + sh))), excl)
        painter.fillRect(QtCore.QRectF(0, sy, sx, sh), excl)
        painter.fillRect(QtCore.QRectF(sx + sw, sy, max(0, w - (sx + sw)), sh), excl)

        pen = QtGui.QPen(QtGui.QColor("#2DD4BF"), 3.0, QtCore.Qt.DashLine)
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawRect(QtCore.QRectF(sx, sy, sw, sh))

        font = QtGui.QFont()
        font.setStyleHint(QtGui.QFont.SansSerif)
        font.setPixelSize(22)
        font.setBold(True)
        painter.setFont(font)
        label = f"SAFE AREA · {preset.display_name} ({sw}x{sh} px)"
        painter.fillRect(
            QtCore.QRectF(sx + 8, sy + 8, min(sw - 16, 600), 34),
            QtGui.QColor(9, 15, 28, 210),
        )
        painter.setPen(QtGui.QColor("#2DD4BF"))
        painter.drawText(
            QtCore.QRectF(sx + 16, sy + 8, min(sw - 32, 584), 34),
            QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
            label,
        )
    finally:
        painter.end()

    target = Path(out_jpg).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(target), "JPG", 90)
    return target


# ---------------------------------------------------------------------------
# Frame Reframing Helpers (letterbox_blur, center_crop, motion_track)
# ---------------------------------------------------------------------------


def _frame_letterbox_blur(
    frame_rgb: Any,
    target_w: int,
    target_h: int,
    safe_area: SafeAreaRect,
) -> Any:
    import cv2
    import numpy as np

    src_h, src_w = frame_rgb.shape[:2]
    # Cover background + Gaussian blur + darken
    scale_bg = max(target_w / max(1, src_w), target_h / max(1, src_h))
    bg_w = max(target_w, int(round(src_w * scale_bg)))
    bg_h = max(target_h, int(round(src_h * scale_bg)))
    bg = cv2.resize(frame_rgb, (bg_w, bg_h), interpolation=cv2.INTER_AREA)
    bx0 = (bg_w - target_w) // 2
    by0 = (bg_h - target_h) // 2
    bg = bg[by0 : by0 + target_h, bx0 : bx0 + target_w]
    bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=24.0, sigmaY=24.0)
    canvas = (bg.astype(np.float32) * 0.38).astype(np.uint8)

    # Fit crisp foreground inside safe horizontal span (and vertically centered in safe area)
    sx, sy, sw, sh = safe_area.to_pixel_box(target_w, target_h)
    # Give letterboxed slides full width minus slim side margin when vertical
    fg_max_w = target_w - 32 if target_h > target_w else sw
    fg_max_h = int(sh * 0.72) if target_h > target_w else sh
    scale_fg = min(fg_max_w / max(1, src_w), fg_max_h / max(1, src_h))
    fw = max(2, int(round(src_w * scale_fg)))
    fh = max(2, int(round(src_h * scale_fg)))
    fg = cv2.resize(frame_rgb, (fw, fh), interpolation=cv2.INTER_AREA)
    fx0 = (target_w - fw) // 2
    fy0 = sy + max(0, (sh - fh) // 2 - int(0.05 * sh))
    fy0 = max(0, min(target_h - fh, fy0))
    canvas[fy0 : fy0 + fh, fx0 : fx0 + fw] = fg
    return canvas


def _frame_crop_at_center(
    frame_rgb: Any,
    target_w: int,
    target_h: int,
    center_x_frac: float = 0.5,
) -> Any:
    import cv2

    src_h, src_w = frame_rgb.shape[:2]
    target_ar = target_w / max(1.0, float(target_h))
    src_ar = src_w / max(1.0, float(src_h))
    if src_ar > target_ar:
        crop_h = src_h
        crop_w = max(2, int(round(src_h * target_ar)))
        max_x0 = max(0, src_w - crop_w)
        cx = max(0.0, min(1.0, float(center_x_frac))) * src_w
        x0 = int(round(cx - crop_w * 0.5))
        x0 = max(0, min(max_x0, x0))
        y0 = 0
    else:
        crop_w = src_w
        crop_h = max(2, int(round(src_w / target_ar)))
        x0 = 0
        y0 = max(0, (src_h - crop_h) // 2)
    cropped = frame_rgb[y0 : y0 + crop_h, x0 : x0 + crop_w]
    return cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_AREA)


def _estimate_motion_center_x(
    gray_curr: Any,
    gray_prev: Any | None,
    smoothed_cx: float,
) -> tuple[float, bool]:
    """Compute damped horizontal subject centroid [0, 1] with automatic shot-cut reset."""
    import cv2
    import numpy as np

    h, w = gray_curr.shape[:2]
    if w <= 2 or h <= 2:
        return smoothed_cx, False

    shot_cut = False
    if gray_prev is not None and gray_prev.shape == gray_curr.shape:
        diff = cv2.absdiff(gray_curr, gray_prev)
        mean_diff = float(np.mean(diff))
        if mean_diff > 42.0:
            shot_cut = True
        motion_col = np.mean(diff.astype(np.float32), axis=0)
    else:
        motion_col = np.zeros(w, dtype=np.float32)

    edges = cv2.Sobel(gray_curr, cv2.CV_32F, 1, 0, ksize=3)
    edge_col = np.mean(np.abs(edges), axis=0)
    salience = motion_col * 2.2 + edge_col * 0.35
    total = float(np.sum(salience))
    if total > 1e-3:
        xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
        target_cx = float(np.sum(xs * salience) / total)
    else:
        target_cx = 0.5

    # Clamp extreme jitter toward safe horizontal corridor
    target_cx = max(0.15, min(0.85, target_cx))
    if shot_cut:
        return target_cx, True
    alpha = 0.14
    return (1.0 - alpha) * smoothed_cx + alpha * target_cx, False


def _render_piped_video(
    *,
    source_path: Path,
    out_path: Path,
    start_s: float,
    end_s: float,
    width: int,
    height: int,
    fps: float,
    framing: str,
    preset: PlatformPreset,
    cues: Sequence[SrtCue],
    caption_style: str,
    title_banner: str,
    crf: int,
    encode_preset: str,
    target_lufs: float | None,
    has_audio: bool,
    soft_srt_path: Path | None,
    safe_area_preview_path: Path | None,
) -> dict[str, Any]:
    """Frame-accurate OpenCV + optional Qt QPainter render piped cleanly into two-pass FFmpeg."""
    import cv2
    import numpy as np

    needs_qt_overlay = bool(cues or title_banner)
    QtGui = None
    if needs_qt_overlay:
        _ensure_offscreen_qt()
        from qtpy import QtGui as _QtGui

        QtGui = _QtGui

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found on PATH.")

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open source video: {source_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    out_fps = float(fps) if fps > 0 else src_fps
    duration_s = max(0.1, float(end_s) - float(start_s))
    total_frames = max(1, int(round(duration_s * out_fps)))
    preview_idx = total_frames // 2

    tmp_pass1 = out_path.parent / f".{out_path.stem}.pass1.part.mp4"
    tmp_final = out_path.parent / f".{out_path.stem}.final.part.mp4"

    cmd1 = [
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
        f"{width}x{height}",
        "-r",
        f"{out_fps:.6g}",
        "-i",
        "-",
    ]
    if has_audio:
        cmd1.extend(
            [
                "-ss",
                f"{start_s:.4f}",
                "-t",
                f"{duration_s:.4f}",
                "-i",
                str(source_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-preset",
                str(encode_preset),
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
                str(tmp_pass1),
            ]
        )
    else:
        cmd1.extend(
            [
                "-map",
                "0:v:0",
                "-c:v",
                "libx264",
                "-preset",
                str(encode_preset),
                "-crf",
                str(int(crf)),
                "-pix_fmt",
                "yuv420p",
                str(tmp_pass1),
            ]
        )

    smoothed_cx = 0.5
    prev_gray = None
    shot_cuts = 0
    last_rgb = None
    preview_frame_rgb = None
    last_read_src_idx = -1

    try:
        with tempfile.TemporaryFile(mode="w+b") as stderr_file:
            proc = subprocess.Popen(
                cmd1,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=stderr_file,
            )
            assert proc.stdin is not None
            write_exc: Exception | None = None
            try:
                for fi in range(total_frames):
                    t_rel = fi / out_fps
                    t_src = start_s + t_rel
                    src_idx = max(0, int(round(t_src * src_fps)))
                    if src_idx != last_read_src_idx:
                        if src_idx != last_read_src_idx + 1:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, float(src_idx))
                        ok, bgr = cap.read()
                        if ok and bgr is not None:
                            last_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            last_read_src_idx = src_idx
                    if last_rgb is None:
                        last_rgb = np.zeros((height, width, 3), dtype=np.uint8)

                    if framing == "letterbox_blur":
                        out_rgb = _frame_letterbox_blur(
                            last_rgb, width, height, preset.safe_area
                        )
                    elif framing == "motion_track":
                        small = cv2.resize(last_rgb, (160, 90))
                        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
                        smoothed_cx, is_cut = _estimate_motion_center_x(
                            gray, prev_gray, smoothed_cx
                        )
                        if is_cut:
                            shot_cuts += 1
                        prev_gray = gray
                        out_rgb = _frame_crop_at_center(
                            last_rgb, width, height, center_x_frac=smoothed_cx
                        )
                    else:
                        out_rgb = _frame_crop_at_center(
                            last_rgb, width, height, center_x_frac=0.5
                        )

                    if fi == preview_idx:
                        preview_frame_rgb = out_rgb.copy()

                    if cues or title_banner:
                        arr_c = np.ascontiguousarray(out_rgb, dtype=np.uint8)
                        qimg = QtGui.QImage(
                            arr_c.data,
                            width,
                            height,
                            width * 3,
                            QtGui.QImage.Format_RGB888,
                        ).copy()
                        painter = QtGui.QPainter(qimg)
                        try:
                            painter.setRenderHints(
                                QtGui.QPainter.Antialiasing
                                | QtGui.QPainter.TextAntialiasing
                            )
                            if title_banner:
                                _draw_title_banner_qt(
                                    painter,
                                    title_banner,
                                    width,
                                    height,
                                    preset.safe_area,
                                )
                            if cues:
                                _draw_caption_overlay_qt(
                                    painter,
                                    cues,
                                    t_rel,
                                    width,
                                    height,
                                    preset.safe_area,
                                    style=caption_style,
                                )
                        finally:
                            painter.end()
                        bpl = qimg.bytesPerLine()
                        raw_arr = np.frombuffer(
                            qimg.constBits(), dtype=np.uint8, count=height * bpl
                        ).reshape((height, bpl))
                        proc.stdin.write(raw_arr[:, : width * 3].tobytes())
                    else:
                        proc.stdin.write(
                            np.ascontiguousarray(out_rgb, dtype=np.uint8).tobytes()
                        )
            except Exception as exc:
                write_exc = exc
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                rc = proc.wait(timeout=600)
            if rc != 0 or write_exc is not None:
                stderr_file.seek(0)
                err = stderr_file.read().decode("utf-8", errors="replace")
                tmp_pass1.unlink(missing_ok=True)
                if rc != 0:
                    raise RuntimeError(
                        f"FFmpeg Pass 1 failed (rc={rc}):\n{err[-1500:]}"
                    ) from write_exc
                raise RuntimeError(
                    f"Failed piping frames to FFmpeg: {write_exc}\n{err[-1500:]}"
                ) from write_exc
    finally:
        cap.release()

    # Pass 2: lossless video copy + optional EBU R128 loudnorm + optional soft mov_text captions
    cmd2 = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "warning",
        "-i",
        str(tmp_pass1),
    ]
    use_soft_srt = soft_srt_path is not None and soft_srt_path.is_file()
    if use_soft_srt:
        cmd2.extend(["-i", str(soft_srt_path)])
    cmd2.extend(["-map", "0:v:0"])
    if has_audio:
        cmd2.extend(["-map", "0:a:0"])
    if use_soft_srt:
        cmd2.extend(["-map", "1:s:0"])
    cmd2.extend(["-c:v", "copy"])
    if has_audio:
        if target_lufs is not None:
            cmd2.extend(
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
            cmd2.extend(["-c:a", "copy"])
    if use_soft_srt:
        cmd2.extend(["-c:s", "mov_text", "-metadata:s:s:0", "language=eng"])
    cmd2.extend(["-movflags", "+faststart", str(tmp_final)])

    try:
        res2 = subprocess.run(
            cmd2, capture_output=True, text=True, check=False, timeout=600
        )
        if res2.returncode != 0:
            raise RuntimeError(
                f"FFmpeg Pass 2 failed (rc={res2.returncode}):\n{(res2.stderr or '')[-1500:]}"
            )
        os.replace(tmp_final, out_path)
    finally:
        tmp_pass1.unlink(missing_ok=True)
        tmp_final.unlink(missing_ok=True)

    saved_preview: Path | None = None
    if safe_area_preview_path is not None and preview_frame_rgb is not None:
        saved_preview = render_safe_area_preview_jpg(
            preview_frame_rgb,
            safe_area_preview_path,
            preset=preset,
            cues=cues,
            sample_t_s=preview_idx / out_fps,
            caption_style=caption_style,
            title_banner=title_banner,
        )

    return {
        "frames_rendered": total_frames,
        "shot_cuts_detected": shot_cuts,
        "safe_area_preview_path": str(saved_preview) if saved_preview else None,
    }


# ---------------------------------------------------------------------------
# 1. Multi-Format Repurposing (9:16 Shorts/TikTok/Reels, 1:1 Square, 16:9)
# ---------------------------------------------------------------------------


def repurpose_video(
    video_path: str | Path,
    output_path: str | Path,
    *,
    platform: str = "youtube_shorts",
    framing: str | None = None,
    start_s: float = 0.0,
    end_s: float | None = None,
    enforce_max_duration: bool = True,
    captions_srt_path: str | Path | None = None,
    burn_captions: bool = False,
    caption_style: str = "pill",
    title_banner: str = "",
    fps: int | None = None,
    crf: int = 19,
    encode_preset: str = "medium",
    target_lufs: float | None = None,
    save_safe_area_preview: bool = True,
    overwrite: bool = False,
    verify: bool = True,
    receipt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Repurpose a video or chapter slice into a platform-ready deliverable with receipt."""
    preset = get_platform_preset(platform)
    eff_framing = str(framing or preset.default_framing).strip().lower()
    if eff_framing not in SUPPORTED_FRAMING_MODES:
        raise ValueError(
            f"Unsupported framing mode {eff_framing!r}. Supported: {', '.join(SUPPORTED_FRAMING_MODES)}"
        )
    norm_style = str(caption_style or "pill").strip().lower()
    if norm_style not in SUPPORTED_CAPTION_STYLES:
        raise ValueError(
            f"Unsupported caption style {caption_style!r}. Supported: {', '.join(SUPPORTED_CAPTION_STYLES)}"
        )

    src = Path(video_path).expanduser().resolve()
    dst = Path(output_path).expanduser().resolve()
    eff_fps = float(fps if fps is not None else preset.fps)
    eff_lufs = float(preset.target_lufs if target_lufs is None else target_lufs)

    preflight = preflight_check_video_operation(
        "repurpose_video",
        inputs=[src],
        output_path=dst,
        overwrite=overwrite,
        width=preset.width,
        height=preset.height,
        fps=eff_fps,
        crf=crf,
        target_lufs=eff_lufs,
        start_s=start_s,
        end_s=end_s,
        require_ffmpeg=True,
        require_ffprobe=True,
        probe_inputs=True,
    )
    if not preflight.ok:
        raise ValueError(f"Preflight failed: {preflight.format_errors()}")

    probed = probe_media_streams(src)
    src_dur = float(probed["duration_s"])
    has_audio = bool(probed["audio_codec"])
    eff_start = max(0.0, float(start_s))
    eff_end = min(src_dur, float(end_s)) if end_s is not None else src_dur

    guardrail_notes: list[str] = [w.message for w in preflight.warnings]
    if (
        enforce_max_duration
        and preset.max_duration_s is not None
        and (eff_end - eff_start) > preset.max_duration_s
    ):
        eff_end = eff_start + float(preset.max_duration_s)
        guardrail_notes.append(
            f"Clamped clip duration to {preset.max_duration_s:.0f}s for {preset.display_name}."
        )
    if eff_end <= eff_start + 0.05:
        raise ValueError(
            f"Effective clip window [{eff_start:.2f}s, {eff_end:.2f}s] is too short."
        )

    dst.parent.mkdir(parents=True, exist_ok=True)

    sliced_cues: list[SrtCue] = []
    sliced_srt_path: Path | None = None
    ass_path: Path | None = None
    input_digests: list[tuple[str, str | Path]] = [("source_video", src)]

    if captions_srt_path is not None and str(captions_srt_path).strip():
        srt_src = Path(captions_srt_path).expanduser().resolve()
        if not srt_src.is_file():
            raise FileNotFoundError(f"Captions SRT file not found: {srt_src}")
        input_digests.append(("captions_srt", srt_src))
        raw_cues = parse_srt_text(srt_src.read_text(encoding="utf-8"))
        sliced_cues = slice_srt_cues(raw_cues, start_s=eff_start, end_s=eff_end)
        if sliced_cues:
            sliced_srt_path = dst.parent / f"{dst.stem}.srt"
            atomic_write_text(sliced_srt_path, render_srt_text(sliced_cues))
            ass_path = export_ass_subtitles(
                sliced_cues,
                dst.parent / f"{dst.stem}.ass",
                platform=preset,
                style=norm_style,
            )

    preview_path = (
        dst.parent / f"{dst.stem}_safe_area_preview.jpg"
        if save_safe_area_preview
        else None
    )

    render_meta = _render_piped_video(
        source_path=src,
        out_path=dst,
        start_s=eff_start,
        end_s=eff_end,
        width=preset.width,
        height=preset.height,
        fps=eff_fps,
        framing=eff_framing,
        preset=preset,
        cues=sliced_cues if burn_captions else (),
        caption_style=norm_style,
        title_banner=title_banner,
        crf=crf,
        encode_preset=encode_preset,
        target_lufs=eff_lufs if has_audio else None,
        has_audio=has_audio,
        soft_srt_path=sliced_srt_path,
        safe_area_preview_path=preview_path,
    )

    qc_profile = (
        "silent_preview"
        if not has_audio
        else (
            "shorts_social"
            if preset.name
            in {"youtube_shorts", "tiktok", "instagram_reels", "x_square"}
            else "youtube_standard"
        )
    )
    quality_report = (
        run_video_quality_gates(dst, profile=qc_profile) if verify else None
    )

    out_digests: list[tuple[str, str | Path]] = [("repurposed_video", dst)]
    if sliced_srt_path is not None and sliced_srt_path.is_file():
        out_digests.append(("captions_srt", sliced_srt_path))
    if ass_path is not None and ass_path.is_file():
        out_digests.append(("captions_ass", ass_path))
    if render_meta.get("safe_area_preview_path"):
        out_digests.append(("safe_area_preview", render_meta["safe_area_preview_path"]))

    r_path = _receipt_path_for_output(dst, receipt_path)
    receipt = build_video_receipt(
        workflow="repurpose_video",
        intent=(
            f"Repurpose {src.name} [{eff_start:.1f}s..{eff_end:.1f}s] for "
            f"{preset.display_name} ({eff_framing})"
        ),
        base_dir=dst.parent,
        inputs=input_digests,
        outputs=out_digests,
        operations=[
            {
                "op": "repurpose",
                "platform": preset.name,
                "width": preset.width,
                "height": preset.height,
                "fps": eff_fps,
                "framing": eff_framing,
                "start_s": round(eff_start, 3),
                "end_s": round(eff_end, 3),
                "burn_captions": bool(burn_captions and sliced_cues),
                "caption_style": norm_style,
                "target_lufs": eff_lufs if has_audio else None,
                "shot_cuts_detected": render_meta.get("shot_cuts_detected", 0),
            }
        ],
        guardrails={
            "preflight": preflight.to_dict(),
            "overwrite": bool(overwrite),
            "notes": guardrail_notes,
        },
        quality=quality_report.to_dict() if quality_report is not None else None,
        review_artifacts={
            "safe_area_preview": render_meta.get("safe_area_preview_path"),
            "captions_srt": str(sliced_srt_path) if sliced_srt_path else None,
            "captions_ass": str(ass_path) if ass_path else None,
        },
    )
    write_video_receipt(receipt, r_path)

    return {
        "ok": True if quality_report is None else bool(quality_report.ok),
        "output_path": str(dst),
        "platform": preset.name,
        "framing": eff_framing,
        "width": preset.width,
        "height": preset.height,
        "start_s": round(eff_start, 3),
        "end_s": round(eff_end, 3),
        "duration_s": round(eff_end - eff_start, 3),
        "captions_srt_path": str(sliced_srt_path) if sliced_srt_path else None,
        "captions_ass_path": str(ass_path) if ass_path else None,
        "safe_area_preview_path": render_meta.get("safe_area_preview_path"),
        "receipt_path": str(r_path),
        "guardrail_notes": guardrail_notes,
        "quality": quality_report.to_dict() if quality_report is not None else None,
    }


def _discover_bundle_chapters(
    bundle_dir: Path,
) -> tuple[Path | None, Path | None, list[dict[str, Any]]]:
    """Discover rendered MP4, captions.srt, and chapter windows from a tutorial or explainer bundle."""
    bundle = bundle_dir.expanduser().resolve()
    timeline_path = bundle / "voiceover" / "timeline.json"
    manifest_path = bundle / "voiceover" / "voiceover_manifest.json"
    chapters: list[dict[str, Any]] = []

    if timeline_path.is_file():
        tl = json.loads(timeline_path.read_text(encoding="utf-8"))
        for sc in tl.get("scenes") or []:
            chapters.append(
                {
                    "id": str(sc.get("id") or ""),
                    "title": str(sc.get("chapter_title") or sc.get("id") or ""),
                    "start_s": float(sc.get("start_s", 0.0)),
                    "end_s": float(sc.get("end_s", 0.0)),
                }
            )
    elif manifest_path.is_file():
        mf = json.loads(manifest_path.read_text(encoding="utf-8"))
        for clip in mf.get("clips") or []:
            chapters.append(
                {
                    "id": str(clip.get("id") or ""),
                    "title": str(clip.get("title") or clip.get("id") or ""),
                    "start_s": float(clip.get("start_s", 0.0)),
                    "end_s": float(clip.get("end_s", 0.0)),
                }
            )

    mp4s = sorted(
        p for p in bundle.glob("*.mp4") if p.is_file() and not p.name.startswith(".")
    )
    video_path = mp4s[0] if mp4s else None
    srt_path = bundle / "captions.srt"
    if not srt_path.is_file():
        alt_srt = bundle / "voiceover" / "captions.srt"
        srt_path = alt_srt if alt_srt.is_file() else None
    return video_path, srt_path, chapters


def repurpose_chapters(
    bundle_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    video_path: str | Path | None = None,
    platform: str = "youtube_shorts",
    framing: str | None = None,
    scene_ids: Sequence[str] = (),
    max_clips: int = 3,
    burn_captions: bool = True,
    caption_style: str = "pill",
    include_title_banner: bool = True,
    overwrite: bool = False,
    verify: bool = True,
) -> dict[str, Any]:
    """Slice and repurpose selected chapters from an Annolid video output directory."""
    bundle = Path(bundle_dir).expanduser().resolve()
    detected_video, srt_path, chapters = _discover_bundle_chapters(bundle)
    src_video = (
        Path(video_path).expanduser().resolve()
        if video_path is not None
        else detected_video
    )
    if src_video is None or not src_video.is_file():
        raise FileNotFoundError(f"No rendered MP4 found in bundle directory: {bundle}")
    if not chapters:
        raise ValueError(
            f"No chapter timeline found under {bundle / 'voiceover'} "
            "(expected timeline.json or voiceover_manifest.json)."
        )

    wanted = {str(s).strip() for s in scene_ids if str(s).strip()}
    selected = [
        ch
        for ch in chapters
        if (not wanted or ch["id"] in wanted) and ch["end_s"] > ch["start_s"] + 0.1
    ]
    if not selected:
        raise ValueError(f"No matching scenes found for scene_ids={sorted(wanted)}.")
    if not wanted and max_clips > 0:
        selected = selected[: int(max_clips)]

    preset = get_platform_preset(platform)
    out_root = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else (bundle / "repurposed" / preset.name)
    )
    out_root.mkdir(parents=True, exist_ok=True)

    clips_out: list[dict[str, Any]] = []
    for idx, ch in enumerate(selected, start=1):
        safe_id = (
            "".join(
                c if c.isalnum() or c in ("-", "_") else "_" for c in ch["id"]
            ).strip("_")
            or f"chapter_{idx:02d}"
        )
        clip_path = out_root / f"{idx:02d}_{safe_id}_{preset.name}.mp4"
        res = repurpose_video(
            src_video,
            clip_path,
            platform=preset.name,
            framing=framing,
            start_s=float(ch["start_s"]),
            end_s=float(ch["end_s"]),
            captions_srt_path=srt_path,
            burn_captions=burn_captions,
            caption_style=caption_style,
            title_banner=ch["title"] if include_title_banner else "",
            overwrite=overwrite,
            verify=verify,
        )
        res["scene_id"] = ch["id"]
        res["chapter_title"] = ch["title"]
        clips_out.append(res)

    manifest_path = out_root / "repurpose_manifest.json"
    summary = {
        "ok": all(bool(c.get("ok")) for c in clips_out),
        "bundle_dir": str(bundle),
        "source_video": str(src_video),
        "platform": preset.name,
        "output_dir": str(out_root),
        "clips_count": len(clips_out),
        "clips": clips_out,
        "manifest_path": str(manifest_path),
    }
    atomic_write_json(manifest_path, summary)
    return summary


# ---------------------------------------------------------------------------
# 2. Safe-Area Caption Burn-In (FFmpeg libass or Zero-libass Qt Fallback)
# ---------------------------------------------------------------------------


def burn_captions(
    video_path: str | Path,
    captions_srt_path: str | Path,
    output_path: str | Path,
    *,
    platform: str = "youtube_1080p",
    style: str = "pill",
    renderer: str = "auto",
    crf: int = 18,
    encode_preset: str = "medium",
    overwrite: bool = False,
    verify: bool = True,
    receipt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Burn SRT captions onto a video strictly inside platform safe-area bounds."""
    src = Path(video_path).expanduser().resolve()
    srt = Path(captions_srt_path).expanduser().resolve()
    dst = Path(output_path).expanduser().resolve()
    preset = get_platform_preset(platform)
    norm_style = str(style or "pill").strip().lower()
    if norm_style not in SUPPORTED_CAPTION_STYLES:
        raise ValueError(
            f"Unsupported caption style {style!r}. Supported: {', '.join(SUPPORTED_CAPTION_STYLES)}"
        )

    if not srt.is_file():
        raise FileNotFoundError(f"Captions SRT file not found: {srt}")

    preflight = preflight_check_video_operation(
        "burn_captions",
        inputs=[src],
        output_path=dst,
        overwrite=overwrite,
        crf=crf,
        require_ffmpeg=True,
        require_ffprobe=True,
        probe_inputs=True,
    )
    if not preflight.ok:
        raise ValueError(f"Preflight failed: {preflight.format_errors()}")

    cues = parse_srt_text(srt.read_text(encoding="utf-8"))
    if not cues:
        raise ValueError(f"No valid SRT cues found in {srt}")

    probed = probe_media_streams(src)
    w = int(probed["width"])
    h = int(probed["height"])
    fps = float(probed["fps"]) or 30.0
    dur = float(probed["duration_s"])
    has_audio = bool(probed["audio_codec"])

    # Match target resolution to source video while applying platform safe area margins
    matched_preset = PlatformPreset(
        name=preset.name,
        display_name=preset.display_name,
        width=w,
        height=h,
        fps=int(round(fps)),
        max_duration_s=preset.max_duration_s,
        target_lufs=preset.target_lufs,
        safe_area=preset.safe_area,
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    ass_path = export_ass_subtitles(
        cues,
        dst.parent / f"{dst.stem}.ass",
        platform=matched_preset,
        style=norm_style,
    )

    req_renderer = str(renderer or "auto").strip().lower()
    if req_renderer not in {"auto", "qt", "ffmpeg"}:
        raise ValueError(
            f"Unsupported caption renderer {renderer!r}. Supported: 'auto', 'qt', 'ffmpeg'."
        )
    has_ass_filter = ffmpeg_has_filter("ass")
    use_ffmpeg_ass = req_renderer == "ffmpeg" or (
        req_renderer == "auto" and has_ass_filter
    )
    if req_renderer == "ffmpeg" and not has_ass_filter:
        raise RuntimeError(
            "Requested renderer='ffmpeg' requires FFmpeg compiled with libass ('ass' filter), "
            "which is unavailable. Use renderer='auto' or renderer='qt'."
        )

    used_renderer = "ffmpeg_ass" if use_ffmpeg_ass else "qt_painter"
    if use_ffmpeg_ass:
        ffmpeg_bin = shutil.which("ffmpeg")
        assert ffmpeg_bin is not None
        tmp_out = dst.parent / f".{dst.stem}.burn.part.mp4"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "warning",
            "-i",
            str(src),
            "-vf",
            f"ass=filename={_escape_ffmpeg_filter_path(ass_path)}",
            "-c:v",
            "libx264",
            "-preset",
            str(encode_preset),
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
        ]
        if has_audio:
            cmd.extend(["-c:a", "copy"])
        cmd.extend(["-movflags", "+faststart", str(tmp_out)])
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, check=False, timeout=600
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg ASS burn-in failed (rc={proc.returncode}):\n{(proc.stderr or '')[-1500:]}"
                )
            os.replace(tmp_out, dst)
        finally:
            tmp_out.unlink(missing_ok=True)
    else:
        _render_piped_video(
            source_path=src,
            out_path=dst,
            start_s=0.0,
            end_s=dur,
            width=w,
            height=h,
            fps=fps,
            framing="center_crop",
            preset=matched_preset,
            cues=cues,
            caption_style=norm_style,
            title_banner="",
            crf=crf,
            encode_preset=encode_preset,
            target_lufs=None,
            has_audio=has_audio,
            soft_srt_path=None,
            safe_area_preview_path=None,
        )

    qc_prof = "silent_preview" if not has_audio else "youtube_standard"
    quality_report = run_video_quality_gates(dst, profile=qc_prof) if verify else None
    r_path = _receipt_path_for_output(dst, receipt_path)
    receipt = build_video_receipt(
        workflow="burn_captions",
        intent=f"Burn {len(cues)} {norm_style} caption cue(s) onto {src.name} ({preset.name} safe area)",
        base_dir=dst.parent,
        inputs=[("source_video", src), ("captions_srt", srt)],
        outputs=[("captioned_video", dst), ("captions_ass", ass_path)],
        operations=[
            {
                "op": "burn_captions",
                "platform": preset.name,
                "style": norm_style,
                "renderer": used_renderer,
                "cues_count": len(cues),
            }
        ],
        guardrails={"preflight": preflight.to_dict(), "overwrite": bool(overwrite)},
        quality=quality_report.to_dict() if quality_report is not None else None,
        review_artifacts={"captions_ass": str(ass_path)},
    )
    write_video_receipt(receipt, r_path)

    return {
        "ok": True if quality_report is None else bool(quality_report.ok),
        "output_path": str(dst),
        "captions_ass_path": str(ass_path),
        "renderer": used_renderer,
        "cues_count": len(cues),
        "receipt_path": str(r_path),
        "quality": quality_report.to_dict() if quality_report is not None else None,
    }


# ---------------------------------------------------------------------------
# 3. Dead-Air Detection & Silence Trimming
# ---------------------------------------------------------------------------


def detect_silence_intervals(
    video_path: str | Path,
    *,
    noise_db: float = -40.0,
    min_silence_s: float = 1.2,
    timeout_s: int = 90,
) -> dict[str, Any]:
    """Scan a video's audio track with FFmpeg ``silencedetect`` and report silent spans."""
    src = Path(video_path).expanduser().resolve()
    probed = probe_media_streams(src)
    if not probed["ok"]:
        raise ValueError(f"Unable to probe {src}: {'; '.join(probed['errors'])}")
    if not probed["audio_codec"]:
        raise ValueError(f"Video has no audio stream for silence detection: {src}")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found on PATH.")

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-i",
        str(src),
        "-vn",
        "-af",
        f"silencedetect=noise={float(noise_db):g}dB:d={float(min_silence_s):g}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, check=False, timeout=timeout_s
    )
    log = f"{proc.stdout}\n{proc.stderr}"
    duration_s = float(probed["duration_s"])
    silences = parse_silence_segments(log, duration_s=duration_s)
    total_silence = sum(s.duration_s for s in silences)
    return {
        "ok": True,
        "video_path": str(src),
        "duration_s": round(duration_s, 3),
        "noise_db": float(noise_db),
        "min_silence_s": float(min_silence_s),
        "silence_count": len(silences),
        "total_silence_s": round(total_silence, 3),
        "silences": [s.to_dict() for s in silences],
    }


def _compute_keep_intervals(
    duration_s: float,
    silences: Sequence[MediaInterval],
    *,
    pad_s: float = 0.18,
) -> list[tuple[float, float]]:
    if duration_s <= 0.0:
        return []
    if not silences:
        return [(0.0, duration_s)]
    pad = max(0.0, float(pad_s))
    cut_spans: list[tuple[float, float]] = []
    for seg in sorted(silences, key=lambda x: x.start_s):
        c0 = seg.start_s + pad
        c1 = seg.end_s - pad
        if c1 - c0 >= 0.08:
            cut_spans.append((max(0.0, c0), min(duration_s, c1)))
    if not cut_spans:
        return [(0.0, duration_s)]

    keeps: list[tuple[float, float]] = []
    cursor = 0.0
    for c0, c1 in cut_spans:
        if c0 > cursor + 0.04:
            keeps.append((round(cursor, 3), round(c0, 3)))
        cursor = max(cursor, c1)
    if duration_s > cursor + 0.04:
        keeps.append((round(cursor, 3), round(duration_s, 3)))
    return keeps


def trim_silence(
    video_path: str | Path,
    output_path: str | Path | None = None,
    *,
    noise_db: float = -40.0,
    min_silence_s: float = 1.2,
    pad_s: float = 0.18,
    dry_run: bool = False,
    crf: int = 18,
    encode_preset: str = "medium",
    overwrite: bool = False,
    verify: bool = True,
    receipt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Detect and optionally trim long dead-air spans while preserving speech padding."""
    src = Path(video_path).expanduser().resolve()
    dst: Path | None = None
    preflight = None
    if not dry_run:
        if output_path is None:
            raise ValueError("output_path is required when dry_run=False.")
        dst = Path(output_path).expanduser().resolve()
        preflight = preflight_check_video_operation(
            "trim_silence",
            inputs=[src],
            output_path=dst,
            overwrite=overwrite,
            crf=crf,
            require_ffmpeg=True,
            require_ffprobe=True,
        )
        if not preflight.ok:
            raise ValueError(f"Preflight failed: {preflight.format_errors()}")

    scan = detect_silence_intervals(src, noise_db=noise_db, min_silence_s=min_silence_s)
    duration_s = float(scan["duration_s"])
    silences = [
        MediaInterval(s["start_s"], s["end_s"], s["duration_s"])
        for s in scan["silences"]
    ]
    keeps = _compute_keep_intervals(duration_s, silences, pad_s=pad_s)
    kept_dur = sum(e - s for s, e in keeps)
    removed_s = max(0.0, duration_s - kept_dur)

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "video_path": str(src),
            "duration_s": round(duration_s, 3),
            "estimated_output_duration_s": round(kept_dur, 3),
            "estimated_removed_s": round(removed_s, 3),
            "silences": scan["silences"],
            "keep_segments": [
                {"start_s": s, "end_s": e, "duration_s": round(e - s, 3)}
                for s, e in keeps
            ],
        }

    assert dst is not None and preflight is not None
    if not keeps:
        raise ValueError(
            "Entire audio track was classified as silence; adjust noise_db or min_silence_s."
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None

    tmp_out = dst.parent / f".{dst.stem}.trim.part.mp4"
    if (
        len(keeps) == 1
        and keeps[0][0] <= 0.01
        and abs(keeps[0][1] - duration_s) <= 0.05
    ):
        # Nothing removable — stream copy cleanly to new output file
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "warning",
            "-i",
            str(src),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(tmp_out),
        ]
    else:
        filter_parts: list[str] = []
        concat_inputs: list[str] = []
        for idx, (s0, s1) in enumerate(keeps):
            filter_parts.append(
                f"[0:v]trim=start={s0:.3f}:end={s1:.3f},setpts=PTS-STARTPTS[v{idx}]"
            )
            filter_parts.append(
                f"[0:a]atrim=start={s0:.3f}:end={s1:.3f},asetpts=PTS-STARTPTS[a{idx}]"
            )
            concat_inputs.append(f"[v{idx}][a{idx}]")
        filter_parts.append(
            f"{''.join(concat_inputs)}concat=n={len(keeps)}:v=1:a=1[outv][outa]"
        )
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "warning",
            "-i",
            str(src),
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[outv]",
            "-map",
            "[outa]",
            "-c:v",
            "libx264",
            "-preset",
            str(encode_preset),
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(tmp_out),
        ]

    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=600
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"FFmpeg silence trim failed (rc={proc.returncode}):\n{(proc.stderr or '')[-1500:]}"
            )
        os.replace(tmp_out, dst)
    finally:
        tmp_out.unlink(missing_ok=True)

    quality_report = (
        run_video_quality_gates(dst, profile="youtube_standard") if verify else None
    )
    r_path = _receipt_path_for_output(dst, receipt_path)
    receipt = build_video_receipt(
        workflow="trim_silence",
        intent=f"Trim silence (>= {min_silence_s:.1f}s @ {noise_db:.0f} dB) from {src.name}",
        base_dir=dst.parent,
        inputs=[("source_video", src)],
        outputs=[("trimmed_video", dst)],
        operations=[
            {
                "op": "trim_silence",
                "noise_db": float(noise_db),
                "min_silence_s": float(min_silence_s),
                "pad_s": float(pad_s),
                "silences_found": len(silences),
                "keep_segments": len(keeps),
                "removed_s": round(removed_s, 3),
            }
        ],
        guardrails={"preflight": preflight.to_dict(), "overwrite": bool(overwrite)},
        quality=quality_report.to_dict() if quality_report is not None else None,
    )
    write_video_receipt(receipt, r_path)

    return {
        "ok": True if quality_report is None else bool(quality_report.ok),
        "dry_run": False,
        "output_path": str(dst),
        "source_duration_s": round(duration_s, 3),
        "output_duration_s": (
            round(quality_report.duration_s, 3)
            if quality_report is not None
            else round(kept_dur, 3)
        ),
        "removed_s": round(removed_s, 3),
        "keep_segments": [
            {"start_s": s, "end_s": e, "duration_s": round(e - s, 3)} for s, e in keeps
        ],
        "receipt_path": str(r_path),
        "quality": quality_report.to_dict() if quality_report is not None else None,
    }


# ---------------------------------------------------------------------------
# 4. Preflight-Validated Multi-Clip Merge
# ---------------------------------------------------------------------------


def merge_videos(
    video_paths: Sequence[str | Path],
    output_path: str | Path,
    *,
    width: int | None = None,
    height: int | None = None,
    fps: float | None = None,
    transition: str = "none",
    transition_s: float = 0.4,
    crf: int = 18,
    encode_preset: str = "medium",
    overwrite: bool = False,
    verify: bool = True,
    receipt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Preflight-check, normalize, and merge multiple video clips into one MP4."""
    if len(video_paths) < 2:
        raise ValueError("merge_videos requires at least 2 input video files.")
    norm_transition = str(transition or "none").strip().lower()
    if norm_transition not in {"none", "fade"}:
        raise ValueError(
            f"Unsupported merge transition {transition!r}. Supported: 'none', 'fade'."
        )

    inputs = [Path(p).expanduser().resolve() for p in video_paths]
    dst = Path(output_path).expanduser().resolve()
    preflight = preflight_check_video_operation(
        "merge_videos",
        inputs=inputs,
        output_path=dst,
        overwrite=overwrite,
        width=width,
        height=height,
        fps=fps,
        crf=crf,
        require_ffmpeg=True,
        require_ffprobe=True,
        probe_inputs=True,
    )
    if not preflight.ok:
        raise ValueError(f"Preflight failed: {preflight.format_errors()}")

    probed = [probe_media_streams(p) for p in inputs]
    target_w = int(width if width is not None else probed[0]["width"])
    target_h = int(height if height is not None else probed[0]["height"])
    target_w = max(16, (target_w // 2) * 2)
    target_h = max(16, (target_h // 2) * 2)
    target_fps = float(fps if fps is not None else (probed[0]["fps"] or 30.0))
    any_audio = any(bool(p["audio_codec"]) for p in probed)

    min_dur = min(float(p["duration_s"]) for p in probed)
    eff_transition = norm_transition
    eff_trans_s = float(transition_s)
    guardrail_notes: list[str] = [w.message for w in preflight.warnings]
    if eff_transition == "fade" and (
        eff_trans_s <= 0.05 or min_dur <= eff_trans_s * 2.1
    ):
        guardrail_notes.append(
            f"Clip duration ({min_dur:.2f}s) too short for {eff_trans_s:.2f}s crossfade; fell back to clean cut concat."
        )
        eff_transition = "none"

    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dst.parent / f".{dst.stem}.merge.part.mp4"

    cmd: list[str] = [ffmpeg_bin, "-y", "-loglevel", "warning"]
    for p in inputs:
        cmd.extend(["-i", str(p)])

    filter_parts: list[str] = []
    for idx, p_info in enumerate(probed):
        filter_parts.append(
            f"[{idx}:v]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"setsar=1,fps={target_fps:.6g},settb=AVTB,format=yuv420p,setpts=PTS-STARTPTS[v{idx}]"
        )
        if any_audio:
            if p_info["audio_codec"]:
                filter_parts.append(
                    f"[{idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                    f"asetpts=PTS-STARTPTS[a{idx}]"
                )
            else:
                clip_dur = max(0.1, float(p_info["duration_s"]))
                filter_parts.append(
                    f"anullsrc=channel_layout=stereo:sample_rate=48000,"
                    f"atrim=duration={clip_dur:.4f},asetpts=PTS-STARTPTS[a{idx}]"
                )

    n_clips = len(inputs)
    if eff_transition == "fade":
        prev_v = "[v0]"
        cum_dur = float(probed[0]["duration_s"])
        for idx in range(1, n_clips):
            offset = max(0.0, cum_dur - eff_trans_s)
            out_v = "[outv]" if idx == n_clips - 1 else f"[vx{idx}]"
            filter_parts.append(
                f"{prev_v}[v{idx}]xfade=transition=fade:duration={eff_trans_s:.3f}:offset={offset:.3f}{out_v}"
            )
            prev_v = out_v
            cum_dur = offset + float(probed[idx]["duration_s"])
        if any_audio:
            prev_a = "[a0]"
            for idx in range(1, n_clips):
                out_a = "[outa]" if idx == n_clips - 1 else f"[ax{idx}]"
                filter_parts.append(
                    f"{prev_a}[a{idx}]acrossfade=d={eff_trans_s:.3f}:c1=tri:c2=tri{out_a}"
                )
                prev_a = out_a
    else:
        if any_audio:
            streams = "".join(f"[v{i}][a{i}]" for i in range(n_clips))
            filter_parts.append(f"{streams}concat=n={n_clips}:v=1:a=1[outv][outa]")
        else:
            streams = "".join(f"[v{i}]" for i in range(n_clips))
            filter_parts.append(f"{streams}concat=n={n_clips}:v=1:a=0[outv]")

    cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[outv]"])
    if any_audio:
        cmd.extend(["-map", "[outa]"])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            str(encode_preset),
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if any_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"])
    cmd.extend(["-movflags", "+faststart", str(tmp_out)])

    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=600
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"FFmpeg merge failed (rc={proc.returncode}):\n{(proc.stderr or '')[-1500:]}"
            )
        os.replace(tmp_out, dst)
    finally:
        tmp_out.unlink(missing_ok=True)

    qc_prof = "youtube_standard" if any_audio else "silent_preview"
    quality_report = run_video_quality_gates(dst, profile=qc_prof) if verify else None
    r_path = _receipt_path_for_output(dst, receipt_path)
    receipt = build_video_receipt(
        workflow="merge_videos",
        intent=f"Merge {n_clips} clips into {dst.name} ({target_w}x{target_h} @ {target_fps:g} fps, transition={eff_transition})",
        base_dir=dst.parent,
        inputs=[(f"clip_{i + 1:02d}", p) for i, p in enumerate(inputs)],
        outputs=[("merged_video", dst)],
        operations=[
            {
                "op": "merge_videos",
                "clips_count": n_clips,
                "width": target_w,
                "height": target_h,
                "fps": round(target_fps, 3),
                "transition": eff_transition,
                "transition_s": eff_trans_s if eff_transition == "fade" else 0.0,
                "has_audio": any_audio,
            }
        ],
        guardrails={
            "preflight": preflight.to_dict(),
            "overwrite": bool(overwrite),
            "notes": guardrail_notes,
        },
        quality=quality_report.to_dict() if quality_report is not None else None,
    )
    write_video_receipt(receipt, r_path)

    return {
        "ok": True if quality_report is None else bool(quality_report.ok),
        "output_path": str(dst),
        "clips_merged": n_clips,
        "width": target_w,
        "height": target_h,
        "fps": round(target_fps, 3),
        "transition": eff_transition,
        "has_audio": any_audio,
        "guardrail_notes": guardrail_notes,
        "receipt_path": str(r_path),
        "quality": quality_report.to_dict() if quality_report is not None else None,
    }


__all__ = (
    "burn_captions",
    "detect_silence_intervals",
    "export_ass_subtitles",
    "merge_videos",
    "render_safe_area_preview_jpg",
    "repurpose_chapters",
    "repurpose_video",
    "trim_silence",
)
