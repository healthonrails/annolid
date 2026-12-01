"""Theme tokens, QSS stylesheets, document CSS, and vector icons for CaptionWidget."""

from __future__ import annotations

from typing import Dict, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.qt_compat import painter_render_hint, palette_color_role
from annolid.gui.widgets.ai_chat_theme import chat_theme_tokens


def is_dark_palette(widget: Optional[QtWidgets.QWidget]) -> bool:
    """Detect whether the widget/application is currently using a dark palette."""
    palette = None
    if widget is not None:
        try:
            palette = widget.palette()
        except Exception:
            palette = None
    if palette is None:
        app = QtWidgets.QApplication.instance()
        if app is not None:
            palette = app.palette()
    if palette is None:
        return False
    try:
        window_color = palette.color(palette_color_role("Window"))
        return int(window_color.lightness()) < 128
    except Exception:
        return False


def caption_theme_tokens(is_dark: bool) -> Dict[str, str]:
    """Return theme-aware palette tokens extending Annolid chat tokens."""
    base = dict(chat_theme_tokens(is_dark))
    if is_dark:
        base.update(
            {
                "editor_bg": "#161920",
                "surface_bg": "#1b1f27",
                "surface_hover": "#252b36",
                "accent_bg": "#244f48",
                "accent_fg": "#f4f7f6",
                "accent_border": "#3a756b",
                "accent_hover": "#2e655c",
                "status_info_bg": "#1c2836",
                "status_info_fg": "#cfe4ff",
                "status_info_border": "#335275",
                "status_error_bg": "#3c1a1d",
                "status_error_fg": "#ffd7d5",
                "status_error_border": "#8b363c",
                "status_busy_bg": "#24223b",
                "status_busy_fg": "#dcd6ff",
                "status_busy_border": "#574ea6",
                "code_bg": "#262a33",
                "pre_bg": "#1a1d23",
                "quote_bg": "#1a1d23",
                "quote_border": "#444c56",
                "table_header_bg": "#222630",
                "record_bg": "#a62c2b",
                "record_hover": "#c43836",
                "record_active": "#d92d20",
                "pill_active_bg": "#2a3548",
                "pill_active_fg": "#dbeafe",
                "pill_active_border": "#4b6a9b",
            }
        )
    else:
        base.update(
            {
                "editor_bg": "#fbfbfc",
                "surface_bg": "#f4f6f8",
                "surface_hover": "#e9edf2",
                "accent_bg": "#e8f0fe",
                "accent_fg": "#174ea6",
                "accent_border": "#c6dafc",
                "accent_hover": "#d2e3fc",
                "status_info_bg": "#eef5ff",
                "status_info_fg": "#174ea6",
                "status_info_border": "#bfd7ff",
                "status_error_bg": "#fce8e6",
                "status_error_fg": "#a50e0e",
                "status_error_border": "#f2b8b5",
                "status_busy_bg": "#f3efff",
                "status_busy_fg": "#4c2880",
                "status_busy_border": "#d2c2f5",
                "code_bg": "#f0f0f0",
                "pre_bg": "#f5f5f5",
                "quote_bg": "#f6f8fa",
                "quote_border": "#d0d7de",
                "table_header_bg": "#f6f8fa",
                "record_bg": "#e5484d",
                "record_hover": "#cf222e",
                "record_active": "#b42318",
                "pill_active_bg": "#e8f0fe",
                "pill_active_fg": "#174ea6",
                "pill_active_border": "#8ab4f8",
            }
        )
    return base


def build_caption_widget_stylesheet(is_dark: bool) -> str:
    """Build theme-aware Qt stylesheet for CaptionWidget and its child controls."""
    t = caption_theme_tokens(is_dark)
    return f"""
        QWidget#CaptionWidget {{
            background: {t["bg_main"]};
            color: {t["fg_main"]};
        }}
        QFrame#captionHeaderBar, QFrame#captionToolbarBar, QFrame#captionFooterBar {{
            background: transparent;
            border: none;
        }}
        QLabel {{
            color: {t["fg_main"]};
            background: transparent;
        }}
        QLabel#captionSubtleLabel {{
            color: {t["subtitle_fg"]};
            font-size: 11px;
        }}
        QLabel#captionActionLabel {{
            color: {t["subtitle_fg"]};
            font-size: 11px;
        }}
        QComboBox {{
            border: 1px solid {t["border_main"]};
            border-radius: 6px;
            background: {t["bg_input"]};
            color: {t["fg_main"]};
            min-height: 24px;
            padding: 2px 8px;
        }}
        QLineEdit {{
            border: 1px solid {t["border_main"]};
            border-radius: 7px;
            background: {t["bg_input"]};
            color: {t["fg_main"]};
            min-height: 26px;
            padding: 3px 9px;
        }}
        QLineEdit:focus {{
            border: 1px solid {t["title_fg"]};
        }}
        QTextEdit#captionTextEdit, QTextBrowser#captionPreviewBrowser, QTextBrowser#captionChatView {{
            background-color: {t["editor_bg"]};
            border: 1px solid {t["border_main"]};
            border-radius: 8px;
            padding: 10px;
            color: {t["fg_main"]};
            font-family: 'Helvetica Neue', 'Arial', sans-serif;
            font-size: 13px;
        }}
        QTextEdit#captionTextEdit:focus {{
            border: 1px solid {t["title_fg"]};
        }}
        QPushButton#captionSecondaryButton {{
            border: 1px solid {t["border_main"]};
            border-radius: 6px;
            padding: 4px 10px;
            background: {t["surface_bg"]};
            color: {t["fg_main"]};
            font-size: 12px;
        }}
        QPushButton#captionSecondaryButton:hover {{
            background: {t["surface_hover"]};
        }}
        QPushButton#captionSecondaryButton:disabled {{
            color: {t["subtitle_fg"]};
        }}
        QPushButton#captionPrimaryButton {{
            border: 1px solid {t["accent_border"]};
            border-radius: 6px;
            padding: 4px 12px;
            background: {t["accent_bg"]};
            color: {t["accent_fg"]};
            font-weight: 600;
            font-size: 12px;
        }}
        QPushButton#captionPrimaryButton:hover {{
            background: {t["accent_hover"]};
        }}
        QPushButton#captionPrimaryButton:disabled {{
            color: {t["subtitle_fg"]};
            background: {t["surface_bg"]};
            border-color: {t["border_main"]};
        }}
        QPushButton#captionModeButton {{
            border: 1px solid {t["border_main"]};
            border-radius: 6px;
            padding: 3px 10px;
            background: {t["surface_bg"]};
            color: {t["subtitle_fg"]};
            font-size: 11px;
            font-weight: 600;
        }}
        QPushButton#captionModeButton:hover {{
            background: {t["surface_hover"]};
            color: {t["fg_main"]};
        }}
        QPushButton#captionModeButton[active="true"] {{
            background: {t["pill_active_bg"]};
            color: {t["pill_active_fg"]};
            border-color: {t["pill_active_border"]};
        }}
        QPushButton#captionStopButton {{
            border: 1px solid {t["stop_border"]};
            border-radius: 6px;
            padding: 2px 9px;
            background: {t["stop_bg"]};
            color: {t["stop_fg"]};
            font-size: 11px;
            font-weight: 600;
        }}
        QPushButton#captionStopButton:hover {{
            background: {t["stop_hover_bg"]};
        }}
        QFrame#captionStatusBanner {{
            border-radius: 7px;
            padding: 2px 6px;
            border: 1px solid {t["status_info_border"]};
            background: {t["status_info_bg"]};
        }}
        QFrame#captionStatusBanner[level="error"] {{
            border: 1px solid {t["status_error_border"]};
            background: {t["status_error_bg"]};
        }}
        QFrame#captionStatusBanner[level="busy"] {{
            border: 1px solid {t["status_busy_border"]};
            background: {t["status_busy_bg"]};
        }}
        QLabel#captionStatusLabel {{
            color: {t["status_info_fg"]};
            font-size: 12px;
        }}
        QFrame#captionStatusBanner[level="error"] QLabel#captionStatusLabel {{
            color: {t["status_error_fg"]};
        }}
        QFrame#captionStatusBanner[level="busy"] QLabel#captionStatusLabel {{
            color: {t["status_busy_fg"]};
        }}
        QCheckBox {{
            color: {t["fg_main"]};
            spacing: 5px;
            font-size: 12px;
        }}
    """


def build_caption_document_css(is_dark: bool) -> str:
    """Build QTextDocument stylesheet for preview and chat rendering."""
    t = caption_theme_tokens(is_dark)
    return (
        f"body{{font-family:'Helvetica Neue','Arial',sans-serif;"
        f"font-size:13px;line-height:1.55;color:{t['fg_main']};}}"
        ".chat-log{margin:0;padding:0;}"
        f".chat-bubble{{padding:10px 14px;margin-bottom:10px;border-radius:10px;"
        f"border:1px solid {t['bubble_assistant_border']};background:{t['bubble_assistant_bg']};}}"
        f".chat-bubble.user{{border:1px solid {t['bubble_user_border']};"
        f"background:{t['bubble_user_bg']};color:{t['bubble_user_fg']};}}"
        f".chat-bubble.model{{background:{t['bubble_assistant_bg']};}}"
        f".chat-label{{font-weight:600;font-size:11px;letter-spacing:0.03em;"
        f"text-transform:uppercase;color:{t['subtitle_fg']};margin-bottom:4px;}}"
        f".chat-body{{font-size:13px;line-height:1.6;color:{t['fg_main']};}}"
        "h1{font-size:1.5em;margin:0.5em 0 0.35em;}"
        "h2{font-size:1.3em;margin:0.5em 0 0.35em;}"
        "h3{font-size:1.15em;margin:0.45em 0 0.3em;}"
        "h4,h5,h6{margin:0.4em 0 0.25em;}"
        "p{margin:0.35em 0;}"
        f"code{{background:{t['code_bg']};border-radius:4px;padding:1px 4px;}}"
        f"pre{{background:{t['pre_bg']};border-radius:6px;padding:10px;}}"
        "pre code{background:transparent;padding:0;}"
        "ul,ol{margin:6px 0 6px 18px;}"
        f"blockquote{{margin:6px 0;padding:6px 10px;border-left:3px solid {t['quote_border']};"
        f"color:{t['subtitle_fg']};background:{t['quote_bg']};}}"
        "table{border-collapse:collapse;width:100%;margin:6px 0;}"
        f"th,td{{border:1px solid {t['border_main']};padding:5px 8px;vertical-align:top;}}"
        f"th{{background:{t['table_header_bg']};font-weight:600;}}"
        f"hr{{border:0;height:1px;background:{t['border_main']};margin:10px 0;}}"
        "img{max-width:100%;height:auto;}"
        ".math-inline{margin:0 2px;}"
        ".math-block{text-align:center;margin:10px 0;}"
        ".math-img{max-width:100%;height:auto;}"
        f".math-error{{color:{t['danger_fg']};font-style:italic;}}"
    )


def build_caption_icon(
    icon_name: str,
    *,
    color: str = "#ffffff",
    size: int = 16,
) -> QtGui.QIcon:
    """Render a crisp cross-platform vector icon for caption action buttons.

    Avoids blank icons on macOS/Windows where ``QIcon.fromTheme`` lacks XDG themes.
    """
    key = str(icon_name or "").strip().lower()
    known = {
        "microphone",
        "draw-arrow-forward",
        "view-preview",
        "media-playback-start",
        "media-playback-stop",
        "edit-clear",
        "dialog-information",
        "edit-copy",
    }
    if key not in known:
        themed = QtGui.QIcon.fromTheme(icon_name)
        if not themed.isNull():
            return themed

    px_size = max(14, int(size))
    pixmap = QtGui.QPixmap(px_size, px_size)
    pixmap.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(pixmap)
    try:
        painter.setRenderHint(painter_render_hint("Antialiasing"), True)
        pen_color = QtGui.QColor(color)
        pen = QtGui.QPen(pen_color)
        pen.setWidthF(max(1.4, px_size / 10.5))
        pen.setCapStyle(QtCore.Qt.RoundCap)
        pen.setJoinStyle(QtCore.Qt.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.NoBrush)

        s = float(px_size)
        if key == "microphone":
            # Capsule + stand
            painter.setBrush(pen_color)
            painter.drawRoundedRect(
                QtCore.QRectF(s * 0.36, s * 0.14, s * 0.28, s * 0.44),
                s * 0.14,
                s * 0.14,
            )
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawArc(
                QtCore.QRectF(s * 0.22, s * 0.24, s * 0.56, s * 0.46),
                200 * 16,
                140 * 16,
            )
            painter.drawLine(
                QtCore.QPointF(s * 0.50, s * 0.70),
                QtCore.QPointF(s * 0.50, s * 0.86),
            )
            painter.drawLine(
                QtCore.QPointF(s * 0.34, s * 0.86),
                QtCore.QPointF(s * 0.66, s * 0.86),
            )
        elif key == "draw-arrow-forward":
            # Four-point sparkle / refine star
            path = QtGui.QPainterPath()
            path.moveTo(s * 0.50, s * 0.12)
            path.quadTo(s * 0.54, s * 0.46, s * 0.88, s * 0.50)
            path.quadTo(s * 0.54, s * 0.54, s * 0.50, s * 0.88)
            path.quadTo(s * 0.46, s * 0.54, s * 0.12, s * 0.50)
            path.quadTo(s * 0.46, s * 0.46, s * 0.50, s * 0.12)
            painter.setBrush(pen_color)
            painter.drawPath(path)
        elif key == "view-preview":
            # Eye outline + pupil
            path = QtGui.QPainterPath()
            path.moveTo(s * 0.10, s * 0.50)
            path.quadTo(s * 0.50, s * 0.14, s * 0.90, s * 0.50)
            path.quadTo(s * 0.50, s * 0.86, s * 0.10, s * 0.50)
            painter.drawPath(path)
            painter.setBrush(pen_color)
            painter.drawEllipse(QtCore.QPointF(s * 0.50, s * 0.50), s * 0.14, s * 0.14)
        elif key == "media-playback-start":
            # Play / read aloud triangle
            poly = QtGui.QPolygonF(
                [
                    QtCore.QPointF(s * 0.28, s * 0.20),
                    QtCore.QPointF(s * 0.80, s * 0.50),
                    QtCore.QPointF(s * 0.28, s * 0.80),
                ]
            )
            painter.setBrush(pen_color)
            painter.drawPolygon(poly)
        elif key == "media-playback-stop":
            painter.setBrush(pen_color)
            painter.drawRoundedRect(
                QtCore.QRectF(s * 0.25, s * 0.25, s * 0.50, s * 0.50),
                s * 0.08,
                s * 0.08,
            )
        elif key == "edit-clear":
            # Clean X mark
            painter.drawLine(
                QtCore.QPointF(s * 0.25, s * 0.25),
                QtCore.QPointF(s * 0.75, s * 0.75),
            )
            painter.drawLine(
                QtCore.QPointF(s * 0.75, s * 0.25),
                QtCore.QPointF(s * 0.25, s * 0.75),
            )
        elif key == "dialog-information":
            # Film/timeline pulse bars for behavior description
            painter.drawRoundedRect(
                QtCore.QRectF(s * 0.14, s * 0.22, s * 0.72, s * 0.56),
                s * 0.10,
                s * 0.10,
            )
            painter.drawLine(
                QtCore.QPointF(s * 0.28, s * 0.56),
                QtCore.QPointF(s * 0.42, s * 0.40),
            )
            painter.drawLine(
                QtCore.QPointF(s * 0.42, s * 0.40),
                QtCore.QPointF(s * 0.56, s * 0.62),
            )
            painter.drawLine(
                QtCore.QPointF(s * 0.56, s * 0.62),
                QtCore.QPointF(s * 0.72, s * 0.38),
            )
        elif key == "edit-copy":
            painter.drawRoundedRect(
                QtCore.QRectF(s * 0.34, s * 0.16, s * 0.48, s * 0.54),
                s * 0.08,
                s * 0.08,
            )
            painter.drawRoundedRect(
                QtCore.QRectF(s * 0.18, s * 0.32, s * 0.48, s * 0.54),
                s * 0.08,
                s * 0.08,
            )
        else:
            painter.drawEllipse(QtCore.QPointF(s * 0.50, s * 0.50), s * 0.26, s * 0.26)
    finally:
        painter.end()
    return QtGui.QIcon(pixmap)


__all__ = [
    "build_caption_document_css",
    "build_caption_icon",
    "build_caption_widget_stylesheet",
    "caption_theme_tokens",
    "is_dark_palette",
]
