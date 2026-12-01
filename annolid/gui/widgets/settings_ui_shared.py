"""Shared layout, sizing, and theme-adaptive helpers for Annolid settings dialogs."""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.theme import semantic_color


def fit_dialog_geometry(
    dialog: QtWidgets.QDialog,
    *,
    default_size: Tuple[int, int] = (680, 620),
    min_size: Tuple[int, int] = (540, 480),
    max_size: Tuple[int, int] = (880, 760),
    width_ratio: float = 0.50,
    height_ratio: float = 0.78,
) -> None:
    """Resize a settings dialog comfortably within the primary screen bounds."""
    screen = QtGui.QGuiApplication.primaryScreen()
    if screen is None:
        dialog.resize(int(default_size[0]), int(default_size[1]))
        return

    available = screen.availableGeometry()
    max_w = max(1, available.width() - 80)
    max_h = max(1, available.height() - 80)
    width = min(
        int(max_size[0]),
        max(int(min_size[0]), int(available.width() * width_ratio)),
        max_w,
    )
    height = min(
        int(max_size[1]),
        max(int(min_size[1]), int(available.height() * height_ratio)),
        max_h,
    )
    dialog.resize(width, height)


def apply_status_label_tone(
    label: QtWidgets.QLabel,
    tone: str = "muted",
    *,
    bold: bool = False,
    font_size_px: Optional[int] = None,
) -> None:
    """Style a status/helper QLabel using contrast-safe theme-aware colors."""
    color = semantic_color(tone, widget=label)
    parts = [f"color: {color};"]
    if font_size_px is not None:
        parts.append(f"font-size: {int(font_size_px)}px;")
    if bold:
        parts.append("font-weight: 600;")
    label.setStyleSheet(" ".join(parts))


def make_hint_label(
    text: str,
    parent: Optional[QtWidgets.QWidget] = None,
    *,
    tone: str = "muted",
    font_size_px: Optional[int] = 11,
) -> QtWidgets.QLabel:
    """Create a word-wrapped helper/description label with theme-adaptive color."""
    label = QtWidgets.QLabel(text, parent)
    label.setWordWrap(True)
    apply_status_label_tone(label, tone, font_size_px=font_size_px)
    return label


def make_form_layout(
    parent: Optional[QtWidgets.QWidget] = None,
    *,
    label_align_right: bool = False,
    horizontal_spacing: int = 12,
    vertical_spacing: int = 8,
) -> QtWidgets.QFormLayout:
    """Create a consistent QFormLayout for settings forms."""
    form = QtWidgets.QFormLayout(parent)
    form.setHorizontalSpacing(horizontal_spacing)
    form.setVerticalSpacing(vertical_spacing)
    if label_align_right:
        form.setLabelAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
    form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
    return form


def make_section_group(
    title: str,
    parent: Optional[QtWidgets.QWidget] = None,
    *,
    label_align_right: bool = False,
) -> Tuple[QtWidgets.QGroupBox, QtWidgets.QFormLayout]:
    """Create a titled QGroupBox backed by a consistently styled QFormLayout."""
    group = QtWidgets.QGroupBox(title, parent)
    form = make_form_layout(group, label_align_right=label_align_right)
    form.setContentsMargins(10, 10, 10, 10)
    return group, form


def make_scrollable_widget(
    widget: QtWidgets.QWidget,
    parent: Optional[QtWidgets.QWidget] = None,
    *,
    frameless: bool = False,
) -> QtWidgets.QScrollArea:
    """Wrap any settings page widget in a resizable QScrollArea."""
    scroll = QtWidgets.QScrollArea(parent)
    scroll.setWidgetResizable(True)
    if frameless:
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
    scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
    scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
    scroll.setSizePolicy(
        QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
    )
    scroll.setWidget(widget)
    return scroll


def create_scrollable_form_tab(
    parent: Optional[QtWidgets.QWidget] = None,
) -> Tuple[QtWidgets.QScrollArea, QtWidgets.QWidget, QtWidgets.QFormLayout]:
    """Create a frameless scrollable tab containing a QFormLayout."""
    content = QtWidgets.QWidget()
    content.setSizePolicy(
        QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum
    )
    layout = make_form_layout(content, horizontal_spacing=10, vertical_spacing=8)
    layout.setContentsMargins(10, 10, 10, 10)
    scroll = make_scrollable_widget(content, parent=parent, frameless=True)
    return scroll, content, layout


def create_scrollable_vbox_tab(
    parent: Optional[QtWidgets.QWidget] = None,
    *,
    margins: Tuple[int, int, int, int] = (10, 10, 10, 10),
    spacing: int = 10,
) -> Tuple[QtWidgets.QScrollArea, QtWidgets.QWidget, QtWidgets.QVBoxLayout]:
    """Create a frameless scrollable tab containing a QVBoxLayout for QGroupBox cards."""
    content = QtWidgets.QWidget()
    content.setSizePolicy(
        QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum
    )
    layout = QtWidgets.QVBoxLayout(content)
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)
    scroll = make_scrollable_widget(content, parent=parent, frameless=True)
    return scroll, content, layout


def wrap_with_hint(
    control: QtWidgets.QWidget,
    hint: str,
    parent: Optional[QtWidgets.QWidget] = None,
) -> QtWidgets.QWidget:
    """Stack a control above small theme-aware helper text."""
    wrapper = QtWidgets.QWidget(parent)
    column = QtWidgets.QVBoxLayout(wrapper)
    column.setContentsMargins(0, 0, 0, 0)
    column.setSpacing(4 if hint else 0)
    column.addWidget(control)
    if hint:
        column.addWidget(make_hint_label(hint, wrapper))
    return wrapper


def make_path_picker_row(
    line_edit: QtWidgets.QLineEdit,
    on_browse: Callable[[], None],
    *,
    browse_label: str = "Browse…",
    extra_buttons: Sequence[Tuple[str, Callable[[], None]]] = (),
    parent: Optional[QtWidgets.QWidget] = None,
) -> QtWidgets.QWidget:
    """Build a compact horizontal row pairing a QLineEdit with Browse/extra buttons."""
    row = QtWidgets.QWidget(parent)
    layout = QtWidgets.QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    layout.addWidget(line_edit, 1)
    browse_btn = QtWidgets.QPushButton(browse_label, row)
    browse_btn.clicked.connect(lambda _checked=False: on_browse())
    layout.addWidget(browse_btn, 0)
    for label, callback in extra_buttons:
        btn = QtWidgets.QPushButton(label, row)
        btn.clicked.connect(lambda _checked=False, cb=callback: cb())
        layout.addWidget(btn, 0)
    return row
