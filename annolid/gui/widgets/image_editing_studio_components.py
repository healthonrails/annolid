"""Theme-aware studio UI components for the DreamLite2 Image Editing dock."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

from qtpy import QtCore, QtGui, QtWidgets

# Curated one-click prompt chips tailored to each editing mode.
QUICK_PROMPT_PRESETS: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "inpaint": (
        (
            "Remove object",
            "remove the masked object seamlessly and restore clean natural background",
        ),
        (
            "Clean bedding",
            "remove artifacts and restore clean, smooth arena bedding matching surroundings",
        ),
        (
            "Restore floor",
            "remove cables, tape, or glare and restore uniform arena floor surface",
        ),
        (
            "Remove glare",
            "remove harsh reflection and specular glare while keeping natural texture",
        ),
    ),
    "image_to_image": (
        (
            "Brighten lighting",
            "brighten dim arena illumination evenly with natural neutral studio lighting",
        ),
        (
            "Denoise & sharpen",
            "reduce camera sensor noise and gently sharpen fine subject details",
        ),
        (
            "Clean background",
            "make the background clean and uniform while keeping subjects unchanged",
        ),
        (
            "Fix contrast",
            "improve contrast and clarity for clear subject visibility",
        ),
    ),
    "ref_image_edit": (
        (
            "Blend naturally",
            "combine the reference subject into the frame with matching lighting and shadows",
        ),
        (
            "Match style",
            "transfer the clean lighting and surface appearance from the reference image",
        ),
        (
            "Place in center",
            "place the object from the reference image naturally in the center of the arena",
        ),
    ),
    "text_to_image": (
        (
            "Lab mouse arena",
            "top-down view of a small brown laboratory mouse on clean white bedding in a behavioral arena, even studio lighting",
        ),
        (
            "Empty arena",
            "top-down overhead view of a clean empty open-field behavioral arena with uniform matte floor",
        ),
        (
            "Studio photo",
            "crisp high-detail overhead photograph with balanced neutral studio lighting",
        ),
    ),
}

MODE_BUTTON_SPECS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "inpaint",
        "Inpaint",
        "Paint a mask or select shapes to edit only a region",
        "Inpaint Masked Area",
    ),
    (
        "image_to_image",
        "Edit",
        "Apply a text-guided edit across the active frame",
        "Edit Current Frame",
    ),
    (
        "ref_image_edit",
        "Compose",
        "Combine up to 3 reference images into the active frame",
        "Compose with References",
    ),
    (
        "text_to_image",
        "Create",
        "Generate a new image from a text prompt",
        "Generate Image",
    ),
)


class PromptEditor(QtWidgets.QPlainTextEdit):
    """Multi-line prompt editor supporting Ctrl+Enter / Cmd+Enter quick submission."""

    submitRequested = QtCore.Signal()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802
        mods = event.modifiers()
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter) and bool(
            mods & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier)
        ):
            event.accept()
            self.submitRequested.emit()
            return
        super().keyPressEvent(event)


class CollapsibleSection(QtWidgets.QWidget):
    """Lightroom / Pixelmator Pro style disclosure section with live summary badge."""

    toggled = QtCore.Signal(bool)

    def __init__(
        self,
        title: str,
        *,
        expanded: bool = False,
        summary: str = "",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._title = str(title)
        self._expanded = bool(expanded)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._header_btn = QtWidgets.QPushButton()
        self._header_btn.setObjectName("CollapsibleHeader")
        self._header_btn.setProperty("collapsibleHeader", True)
        self._header_btn.setCheckable(True)
        self._header_btn.setChecked(self._expanded)
        self._header_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self._header_btn.clicked.connect(self._on_header_clicked)

        header_layout = QtWidgets.QHBoxLayout(self._header_btn)
        header_layout.setContentsMargins(10, 6, 10, 6)
        header_layout.setSpacing(6)

        self._chevron_label = QtWidgets.QLabel()
        self._chevron_label.setProperty("sectionChevron", True)
        self._chevron_label.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self._title_label = QtWidgets.QLabel(self._title)
        self._title_label.setProperty("sectionTitle", True)
        self._title_label.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self._summary_label = QtWidgets.QLabel(summary)
        self._summary_label.setProperty("sectionSummary", True)
        self._summary_label.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self._summary_label.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

        header_layout.addWidget(self._chevron_label)
        header_layout.addWidget(self._title_label)
        header_layout.addStretch(1)
        header_layout.addWidget(self._summary_label)

        self._body = QtWidgets.QFrame()
        self._body.setProperty("collapsibleBody", True)
        self._body_layout = QtWidgets.QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(10, 8, 10, 10)
        self._body_layout.setSpacing(8)

        outer.addWidget(self._header_btn)
        outer.addWidget(self._body)
        self._sync_visual_state()

    @property
    def content_layout(self) -> QtWidgets.QVBoxLayout:
        return self._body_layout

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        target = bool(expanded)
        if self._expanded == target:
            self._sync_visual_state()
            return
        self._expanded = target
        self._header_btn.blockSignals(True)
        self._header_btn.setChecked(target)
        self._header_btn.blockSignals(False)
        self._sync_visual_state()
        self.toggled.emit(target)

    def set_summary(self, text: str) -> None:
        self._summary_label.setText(str(text or ""))

    def set_title(self, title: str) -> None:
        self._title = str(title)
        self._title_label.setText(self._title)

    def _on_header_clicked(self) -> None:
        self.set_expanded(self._header_btn.isChecked())

    def _sync_visual_state(self) -> None:
        self._chevron_label.setText("▾" if self._expanded else "▸")
        self._body.setVisible(self._expanded)
        self._header_btn.setProperty("expanded", self._expanded)
        self._header_btn.style().unpolish(self._header_btn)
        self._header_btn.style().polish(self._header_btn)


def make_studio_card(
    *,
    parent: Optional[QtWidgets.QWidget] = None,
    margins: Tuple[int, int, int, int] = (10, 8, 10, 10),
    spacing: int = 7,
) -> Tuple[QtWidgets.QFrame, QtWidgets.QVBoxLayout]:
    """Create a subtle rounded studio card container."""
    card = QtWidgets.QFrame(parent)
    card.setProperty("studioCard", True)
    layout = QtWidgets.QVBoxLayout(card)
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)
    return card, layout


def build_studio_stylesheet(*, dark: bool) -> str:
    """Return a clean, high-contrast studio stylesheet for light or dark mode."""
    if dark:
        bg = "#11161F"
        card_bg = "#18202C"
        card_border = "#2A3648"
        sub_bg = "#1E2836"
        hover_bg = "#253244"
        text = "#E8EEF7"
        muted = "#94A3B8"
        accent = "#3B82F6"
        accent_hover = "#2563EB"
        accent_pressed = "#1D4ED8"
        accent_soft = "rgba(59, 130, 246, 0.20)"
        accent_border = "#60A5FA"
        success_bg = "rgba(34, 197, 94, 0.16)"
        success_fg = "#4ADE80"
        success_border = "rgba(74, 222, 128, 0.45)"
        footer_bg = "#141B26"
        divider = "#273345"
        input_bg = "#0F1520"
    else:
        bg = "#F1F5F9"
        card_bg = "#FFFFFF"
        card_border = "#CBD5E1"
        sub_bg = "#F8FAFC"
        hover_bg = "#E2E8F0"
        text = "#0F172A"
        muted = "#475569"
        accent = "#2563EB"
        accent_hover = "#1D4ED8"
        accent_pressed = "#1E40AF"
        accent_soft = "rgba(37, 99, 235, 0.12)"
        accent_border = "#2563EB"
        success_bg = "rgba(21, 128, 61, 0.10)"
        success_fg = "#15803D"
        success_border = "rgba(21, 128, 61, 0.35)"
        footer_bg = "#FFFFFF"
        divider = "#CBD5E1"
        input_bg = "#FFFFFF"

    return f"""
    QWidget#ImageEditingStudio {{
        background: {bg};
        color: {text};
        font-size: 12px;
    }}
    QWidget#ImageEditingStudio QScrollArea#StudioScrollArea,
    QWidget#ImageEditingStudio QWidget#StudioScrollContent {{
        background: {bg};
        border: none;
    }}
    QWidget#ImageEditingStudio QWidget[transparentBox="true"],
    QWidget#ImageEditingStudio QLabel,
    QWidget#ImageEditingStudio QCheckBox {{
        background: transparent;
    }}
    QWidget#ImageEditingStudio QCheckBox {{
        color: {text};
        spacing: 6px;
        font-size: 12px;
    }}
    QWidget#ImageEditingStudio QCheckBox:disabled {{
        color: {muted};
    }}
    QWidget#ImageEditingStudio QCheckBox::indicator:unchecked {{
        width: 13px;
        height: 13px;
        background: {input_bg};
        border: 1.5px solid {card_border};
        border-radius: 3px;
    }}
    QWidget#ImageEditingStudio QCheckBox::indicator:unchecked:hover {{
        border-color: {accent_border};
    }}
    QWidget#ImageEditingStudio QCheckBox::indicator:unchecked:disabled {{
        background: {sub_bg};
        border-color: {divider};
    }}
    QWidget#ImageEditingStudio QFrame[studioHeader="true"] {{
        background: {footer_bg};
        border: none;
        border-bottom: 1px solid {divider};
        border-radius: 0px;
    }}
    QWidget#ImageEditingStudio QFrame[studioFooter="true"] {{
        background: {footer_bg};
        border: none;
        border-top: 1px solid {divider};
        border-radius: 0px;
    }}
    QWidget#ImageEditingStudio QFrame[studioCard="true"] {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-radius: 9px;
    }}
    QWidget#ImageEditingStudio QFrame[modeTrack="true"] {{
        background: {sub_bg};
        border: 1px solid {card_border};
        border-radius: 8px;
    }}
    QWidget#ImageEditingStudio QPushButton[modeSegment="true"] {{
        background: transparent;
        color: {muted};
        border: none;
        border-radius: 6px;
        padding: 5px 6px;
        min-height: 18px;
        font-size: 12px;
        font-weight: 600;
    }}
    QWidget#ImageEditingStudio QPushButton[modeSegment="true"]:hover {{
        background: {hover_bg};
        color: {text};
    }}
    QWidget#ImageEditingStudio QPushButton[modeSegment="true"]:checked {{
        background: {accent};
        color: #FFFFFF;
    }}
    QWidget#ImageEditingStudio QLabel[cardHeading="true"] {{
        color: {text};
        font-size: 12px;
        font-weight: 700;
    }}
    QWidget#ImageEditingStudio QLabel[mutedNote="true"] {{
        color: {muted};
        font-size: 11px;
    }}
    QWidget#ImageEditingStudio QLabel[frameBadge="true"] {{
        color: {text};
        font-size: 12px;
        font-weight: 700;
    }}
    QWidget#ImageEditingStudio QPushButton[enginePill="true"] {{
        background: {sub_bg};
        color: {muted};
        border: 1px solid {card_border};
        border-radius: 10px;
        padding: 2px 9px;
        min-height: 16px;
        font-size: 11px;
        font-weight: 600;
    }}
    QWidget#ImageEditingStudio QPushButton[enginePill="true"][engineTone="onnx"] {{
        background: {success_bg};
        color: {success_fg};
        border: 1px solid {success_border};
    }}
    QWidget#ImageEditingStudio QPushButton[enginePill="true"]:hover {{
        border-color: {accent_border};
    }}
    QWidget#ImageEditingStudio QPushButton[toolToggle="true"] {{
        background: {sub_bg};
        color: {text};
        border: 1px solid {card_border};
        border-radius: 6px;
        padding: 5px 10px;
        min-height: 18px;
        font-size: 12px;
        font-weight: 600;
    }}
    QWidget#ImageEditingStudio QPushButton[toolToggle="true"]:hover {{
        background: {hover_bg};
    }}
    QWidget#ImageEditingStudio QPushButton[toolToggle="true"]:checked {{
        background: {accent_soft};
        color: {accent_border};
        border: 1px solid {accent_border};
    }}
    QWidget#ImageEditingStudio QPushButton[subtleBtn="true"] {{
        background: {sub_bg};
        color: {text};
        border: 1px solid {card_border};
        border-radius: 6px;
        padding: 4px 8px;
        min-height: 16px;
        font-size: 11px;
        font-weight: 500;
    }}
    QWidget#ImageEditingStudio QPushButton[subtleBtn="true"]:hover {{
        background: {hover_bg};
    }}
    QWidget#ImageEditingStudio QPushButton[subtleBtn="true"]:disabled {{
        color: {muted};
        border-color: {divider};
    }}
    QWidget#ImageEditingStudio QPushButton[promptChip="true"] {{
        background: {sub_bg};
        color: {muted};
        border: 1px solid {card_border};
        border-radius: 11px;
        padding: 3px 9px;
        min-height: 16px;
        font-size: 11px;
        font-weight: 500;
    }}
    QWidget#ImageEditingStudio QPushButton[promptChip="true"]:hover {{
        background: {accent_soft};
        color: {accent_border};
        border-color: {accent_border};
    }}
    QWidget#ImageEditingStudio QPushButton[primaryCta="true"] {{
        background: {accent};
        color: #FFFFFF;
        border: none;
        border-radius: 7px;
        padding: 8px 14px;
        min-height: 20px;
        font-size: 13px;
        font-weight: 700;
    }}
    QWidget#ImageEditingStudio QPushButton[primaryCta="true"]:hover {{
        background: {accent_hover};
    }}
    QWidget#ImageEditingStudio QPushButton[primaryCta="true"]:pressed {{
        background: {accent_pressed};
    }}
    QWidget#ImageEditingStudio QPushButton[primaryCta="true"]:disabled {{
        background: {card_border};
        color: {muted};
    }}
    QWidget#ImageEditingStudio QPushButton[secondaryCta="true"] {{
        background: {accent_soft};
        color: {accent_border};
        border: 1px solid {accent_border};
        border-radius: 6px;
        padding: 5px 10px;
        min-height: 18px;
        font-size: 12px;
        font-weight: 600;
    }}
    QWidget#ImageEditingStudio QPushButton[secondaryCta="true"]:hover {{
        background: {accent};
        color: #FFFFFF;
    }}
    QWidget#ImageEditingStudio QPushButton[collapsibleHeader="true"] {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-radius: 9px;
        padding: 0px;
        min-height: 32px;
        max-height: 34px;
        text-align: left;
    }}
    QWidget#ImageEditingStudio QPushButton[collapsibleHeader="true"][expanded="true"] {{
        border-bottom-left-radius: 0px;
        border-bottom-right-radius: 0px;
        border-bottom: none;
    }}
    QWidget#ImageEditingStudio QPushButton[collapsibleHeader="true"]:hover {{
        background: {hover_bg};
    }}
    QWidget#ImageEditingStudio QFrame[collapsibleBody="true"] {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-top: 1px solid {divider};
        border-radius: 0px;
        border-bottom-left-radius: 9px;
        border-bottom-right-radius: 9px;
    }}
    QWidget#ImageEditingStudio QLabel[sectionChevron="true"] {{
        color: {muted};
        font-size: 11px;
        background: transparent;
    }}
    QWidget#ImageEditingStudio QLabel[sectionTitle="true"] {{
        color: {text};
        font-size: 12px;
        font-weight: 700;
        background: transparent;
    }}
    QWidget#ImageEditingStudio QLabel[sectionSummary="true"] {{
        color: {muted};
        font-size: 11px;
        background: transparent;
    }}
    QWidget#ImageEditingStudio QSlider {{
        background: transparent;
    }}
    QWidget#ImageEditingStudio QSlider::groove:horizontal {{
        height: 4px;
        background: {card_border};
        border-radius: 2px;
    }}
    QWidget#ImageEditingStudio QSlider::sub-page:horizontal {{
        background: {accent};
        border-radius: 2px;
    }}
    QWidget#ImageEditingStudio QSlider::handle:horizontal {{
        background: {card_bg};
        border: 2px solid {accent};
        width: 12px;
        height: 12px;
        margin: -5px 0;
        border-radius: 7px;
    }}
    QWidget#ImageEditingStudio QSlider::handle:horizontal:hover {{
        background: {accent};
    }}
    QWidget#ImageEditingStudio QPlainTextEdit,
    QWidget#ImageEditingStudio QLineEdit,
    QWidget#ImageEditingStudio QComboBox,
    QWidget#ImageEditingStudio QSpinBox,
    QWidget#ImageEditingStudio QDoubleSpinBox,
    QWidget#ImageEditingStudio QListWidget {{
        background: {input_bg};
        color: {text};
        border: 1px solid {card_border};
        border-radius: 6px;
        padding: 3px 6px;
        font-size: 12px;
    }}
    QWidget#ImageEditingStudio QPlainTextEdit:focus,
    QWidget#ImageEditingStudio QLineEdit:focus {{
        border: 1px solid {accent_border};
    }}
    QWidget#ImageEditingStudio QProgressBar {{
        background: {sub_bg};
        border: none;
        border-radius: 3px;
        max-height: 5px;
    }}
    QWidget#ImageEditingStudio QProgressBar::chunk {{
        background: {accent};
        border-radius: 3px;
    }}
    QWidget#ImageEditingStudio QLabel[previewCanvas="true"] {{
        background: {input_bg};
        border: 1px solid {card_border};
        border-radius: 7px;
        padding: 4px;
    }}
    """


def format_engine_pill(
    *, model_id: str, runtime: str, onnx_provider: str = "auto"
) -> Tuple[str, str]:
    """Return ``(label_text, tone)`` for the header engine pill."""
    rt = (runtime or "auto").strip().lower()
    mid = (model_id or "").strip()
    if rt == "onnx" or ("onnx" in Path(mid).name.lower() and rt != "pytorch"):
        ep = (onnx_provider or "auto").strip().upper()
        suffix = f" · {ep}" if ep != "AUTO" else ""
        return (f"ONNX{suffix}", "onnx")
    if rt == "pytorch":
        return ("PyTorch", "default")
    return ("Auto", "default")


__all__ = [
    "CollapsibleSection",
    "MODE_BUTTON_SPECS",
    "PromptEditor",
    "QUICK_PROMPT_PRESETS",
    "build_studio_stylesheet",
    "format_engine_pill",
    "make_studio_card",
]
