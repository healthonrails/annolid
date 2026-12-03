"""
Customized video slider.
Modified from here
https://github.com/murthylab/sleap/blob/1eb06f81eb8f0bc1beedd1c3dd10902f8ff9e724/sleap/gui/widgets/slider.py

"""

import bisect
from dataclasses import dataclass
import itertools
import logging
import numpy as np
from qtpy import QtCore, QtWidgets, QtGui
from qtpy.QtGui import QPen, QBrush, QColor, QKeyEvent, QPolygonF, QPainterPath


from typing import Callable, Dict, Iterable, List, Optional, Union

logger = logging.getLogger(__name__)

_NON_DATA_MARK_TYPES = frozenset(("tick", "tick_column", "event_start", "event_end"))


class _TrackedMarkSet(set):
    """Set subclass that notifies its owner whenever mutated directly."""

    __slots__ = ("_on_change",)

    def __init__(self, iterable=(), *, on_change: Callable[[], None]):
        super().__init__(iterable)
        self._on_change = on_change

    def _add_silent(self, elem) -> None:
        super().add(elem)

    def _remove_silent(self, elem) -> None:
        super().remove(elem)

    def add(self, elem) -> None:
        super().add(elem)
        self._on_change()

    def remove(self, elem) -> None:
        super().remove(elem)
        self._on_change()

    def discard(self, elem) -> None:
        if elem in self:
            super().discard(elem)
            self._on_change()

    def pop(self):
        elem = super().pop()
        self._on_change()
        return elem

    def clear(self) -> None:
        if self:
            super().clear()
            self._on_change()

    def update(self, *others) -> None:
        super().update(*others)
        self._on_change()

    def intersection_update(self, *others) -> None:
        super().intersection_update(*others)
        self._on_change()

    def difference_update(self, *others) -> None:
        super().difference_update(*others)
        self._on_change()

    def symmetric_difference_update(self, other) -> None:
        super().symmetric_difference_update(other)
        self._on_change()

    def __ior__(self, other):
        res = super().__ior__(other)
        self._on_change()
        return res

    def __iand__(self, other):
        res = super().__iand__(other)
        self._on_change()
        return res

    def __isub__(self, other):
        res = super().__isub__(other)
        self._on_change()
        return res

    def __ixor__(self, other):
        res = super().__ixor__(other)
        self._on_change()
        return res


@dataclass(frozen=True)
class VideoSliderMark:
    """
    Class to hold data for an individual mark on the slider.

    Attributes:
        mark_type: Type of the mark, options are:
            * "simple"     (single value)
            * "simple_thin" (    ditto   )
            * "filled"
            * "open"
            * "predicted"
            * "predicted_existing"
            * "tick"
            * "tick_column"
            * "event_start"
            * "event_end"
            * "manual_seed"
            * "negative_frame"
        val: Beginning of mark range
        color: Color of mark, can be string or (r, g, b) tuple.
        filled: Whether the mark is shown filled (solid color).
    """

    mark_type: str
    val: float
    end_val: float = None
    row: int = None
    _color: Union[tuple, str] = "black"

    @property
    def color(self):
        """Returns color of mark."""
        colors = dict(
            simple="black",
            simple_thin="black",
            filled="blue",
            open="blue",
            predicted=(1, 170, 247),  # light blue
            predicted_existing=(60, 160, 60),  # muted green
            prediction_progress=(255, 136, 0),
            missing_instance=(220, 38, 38),  # red
            tick="lightGray",
            tick_column="gray",
            event_start="green",
            event_end="red",
            manual_seed=(255, 179, 0),  # amber
            label_queue=(0, 188, 212),  # vibrant cyan/teal
            negative_frame=(37, 99, 235),  # royal blue
        )

        if self.mark_type in colors:
            return colors[self.mark_type]
        if self.mark_type == "event_point" and self._color == "black":
            return (245, 158, 11)
        else:
            return self._color

    @color.setter
    def color(self, val):
        """Sets color of mark."""
        self._color = val

    @property
    def QColor(self):
        """Returns color of mark as `QColor`."""
        c = self.color
        if isinstance(c, str):
            return QColor(c)
        else:
            return QColor(*c)

    @property
    def filled(self):
        """Returns whether mark is filled or open."""
        if self.mark_type == "open":
            return False
        else:
            return True

    @property
    def has_interval(self) -> bool:
        return self.end_val is not None and self.end_val >= self.val

    @property
    def top_pad(self):
        if self.mark_type in ["tick_column"]:
            return 40
        if self.mark_type == "tick":
            return 0
        return 2

    @property
    def bottom_pad(self):
        if self.mark_type in ["tick_column"]:
            return 200
        if self.mark_type == "tick":
            return 0
        return 2

    @property
    def visual_width(self):
        if self.mark_type == "event_point":
            return 3
        if self.mark_type in (
            "open",
            "filled",
            "tick",
            "event_start",
            "event_end",
            "label_queue",
            "negative_frame",
        ):
            return 2
        if self.mark_type in (
            "tick_column",
            "simple",
            "predicted",
            "predicted_existing",
            "prediction_progress",
            "missing_instance",
            "manual_seed",
        ):
            return 1
        return 2

    def get_height(self, container_height):
        height = container_height
        # if self.padded:
        height -= self.top_pad + self.bottom_pad

        return height


class VideoSlider(QtWidgets.QGraphicsView):
    """Drop-in replacement for QSlider with additional features.

    Args:
        orientation: ignored (here for compatibility with QSlider)
        min: initial minimum value
        max: initial maximum value
        val: initial value
        marks: initial set of values to mark on slider
            this can be either
            * list of values to mark

    Signals:
        mousePressed: triggered on Qt event
        mouseMoved: triggered on Qt event
        mouseReleased: triggered on Qt event
        keyPress: triggered on Qt event
        keyReleased: triggered on Qt event
        valueChanged: triggered when value of slider changes
        selectionChanged: triggered when slider range selection changes
    """

    mousePressed = QtCore.Signal(float, float)
    mouseMoved = QtCore.Signal(float, float)
    mouseReleased = QtCore.Signal(float, float)
    sliderPressed = QtCore.Signal()
    sliderReleased = QtCore.Signal()
    keyPress = QtCore.Signal(QKeyEvent)
    keyRelease = QtCore.Signal(QKeyEvent)
    valueChanged = QtCore.Signal(int)
    selectionChanged = QtCore.Signal(int, int)
    heightUpdated = QtCore.Signal()

    _MAX_EVENT_MARK_LABELS = 64
    _DRAG_THRESHOLD_PX = 3

    def __init__(
        self,
        orientation=-1,  # for compatibility with QSlider
        min=0,
        max=1,
        val=0,
        marks=None,
        *args,
        **kwargs,
    ):
        super(VideoSlider, self).__init__(*args, **kwargs)

        self.scene = QtWidgets.QGraphicsScene()
        # Slider tracks all marks in Python dicts/bisect structures and never relies
        # on QGraphicsScene spatial BSP queries; NoIndex avoids O(N^2) BSP churn
        # when loading hundreds or thousands of tracking/behavior marks.
        self.scene.setItemIndexMethod(QtWidgets.QGraphicsScene.NoIndex)
        self.setScene(self.scene)
        self.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)

        self.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)

        self.setMouseTracking(True)

        self._get_val_tooltip = None

        self.tick_index_offset = 1
        self.zoom_factor = 1

        self._header_label_height = 20
        self._header_graph_height = 40
        self._header_height = self._header_label_height  # room for frame labels
        self._min_height = 19 + self._header_height

        self._base_font = QtGui.QFont()
        self._base_font.setPixelSize(10)

        self._tick_marks = []
        self._marks_storage: _TrackedMarkSet = _TrackedMarkSet(
            on_change=self._invalidate_mark_index
        )
        self._mark_val_set: set = set()
        self._data_mark_val_set: set = set()
        self._snap_mark_val_set: set = set()
        self._sorted_mark_vals: Optional[List[float]] = None
        self._mark_index_dirty: bool = False
        self._active_drag_cleanup: Optional[Callable[[], None]] = None
        self._is_dragging_handle: bool = False
        self._drag_moved: bool = False
        self._press_pos: Optional[QtCore.QPoint] = None
        self._event_mark_label_count: int = 0

        # Add border rect
        outline_rect = QtCore.QRectF(0, 0, 200, self._min_height - 3)
        self.box_rect = outline_rect
        # self.outlineBox = self.scene.addRect(outline_rect)
        # self.outlineBox.setPen(QPen(QColor("black", alpha=0)))

        # Add drag handle rect
        self._handle_width = 6
        self.setMinimumHeight(self._min_height)
        self.setMaximumHeight(self._min_height)
        self.handle = self.scene.addRect(
            QtCore.QRectF(0, self._handle_top, self._handle_width, self._handle_height)
        )
        self.handle.setPen(QPen(QColor(80, 80, 80)))
        self.handle.setBrush(QColor(128, 128, 128, 128))

        # Add (hidden) rect to highlight selection
        self.select_box = self.scene.addRect(
            QtCore.QRectF(0, 1, 0, outline_rect.height() - 2)
        )
        self.select_box.setPen(QPen(QColor(80, 80, 255)))
        self.select_box.setBrush(QColor(80, 80, 255, 128))
        self.select_box.hide()

        self.zoom_box = self.scene.addRect(
            QtCore.QRectF(0, 1, 0, outline_rect.height() - 2)
        )
        self.zoom_box.setPen(QPen(QColor(80, 80, 80, 64)))
        self.zoom_box.setBrush(QColor(80, 80, 80, 64))
        self.zoom_box.hide()

        self.scene.setBackgroundBrush(QBrush(QColor(200, 200, 200)))

        self.clearSelection()
        self.setEnabled(True)
        self.setMinimum(min)
        self.setMaximum(max)
        self.setValue(val)
        self.setMarks(marks)

        pen = QPen(QColor(80, 80, 255), 0.5)
        pen.setCosmetic(True)
        self.poly = self.scene.addPath(QPainterPath(), pen, self.select_box.brush())
        self.headerSeries = dict()
        self._draw_header()

        # Adding QLineEdit for input value
        self.input_value = QtWidgets.QLineEdit(str(self.value()), self)
        self.input_value.setFixedWidth(60)
        self.input_value.setAlignment(QtCore.Qt.AlignCenter)
        self._input_validator = QtGui.QIntValidator(self)
        # `setNotation` is not available on all Qt bindings/builds.
        # Keep integer-only validation portable by relying on range + parser.
        if hasattr(self._input_validator, "setNotation"):
            self._input_validator.setNotation(
                QtGui.QIntValidator.Notation.StandardNotation
            )
        self.input_value.setValidator(self._input_validator)
        self.input_value.setInputMethodHints(QtCore.Qt.ImhDigitsOnly)
        self.input_value.editingFinished.connect(self.updateValueFromInput)
        self.input_value.move(2, 2)
        self._sync_input_validator_range()
        self._frame_input_visible = True

    # Methods to match API for QSlider

    def _sync_input_validator_range(self) -> None:
        validator = getattr(self, "_input_validator", None)
        if validator is None:
            return
        try:
            validator.setRange(int(self._val_min), int(self._val_max))
        except (RuntimeError, TypeError, ValueError, OverflowError, AttributeError):
            logger.debug("Failed syncing slider input validator range", exc_info=True)

    @staticmethod
    def _parse_frame_input(input_text: str) -> int | None:
        text = str(input_text or "").strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            return None

    def updateValueFromInput(self):
        # Get the input text
        input_text = self.input_value.text().strip()
        input_val = self._parse_frame_input(input_text)
        if input_val is None or not (self._val_min <= input_val <= self._val_max):
            self.input_value.setText(str(self._val_main))
            return
        old = self.value()
        self.setValue(input_val)
        if old != self._val_main:
            self.valueChanged.emit(self._val_main)

    def value(self) -> float:
        """Returns value of slider."""
        return self._val_main

    def setValue(self, val: float) -> float:
        """Sets value of slider."""
        normalized_val = int(round(float(val)))
        self._val_main = normalized_val
        x = self._toPos(normalized_val)
        self.handle.setPos(x, 0)
        if float(getattr(self, "zoom_factor", 1) or 1) > 1.0:
            self.ensureVisible(x, 0, self._handle_width, 0, 3, 0)
        if bool(getattr(self, "_frame_input_visible", True)) and hasattr(
            self, "input_value"
        ):
            # Update input text value only when visible and changed to avoid relayout churn.
            text = str(normalized_val)
            if self.input_value.text() != text:
                self.input_value.setText(text)
                self.input_value.setCursorPosition(len(text))

    def setMinimum(self, min: float) -> float:
        """Sets minimum value for slider."""
        self._val_min = int(round(float(min)))
        self._sync_input_validator_range()

    def setMaximum(self, max: float) -> float:
        """Sets maximum value for slider."""
        self._val_max = int(round(float(max)))
        self._sync_input_validator_range()

    def setEnabled(self, val: float) -> float:
        """Set whether the slider is enabled."""
        self._enabled = val
        if not val:
            self.cancelDrag()

    def enabled(self):
        """Returns whether slider is enabled."""
        return self._enabled

    def cancelDrag(self) -> None:
        """Cancel any in-progress mouse drag and notify listeners cleanly."""
        cleanup = getattr(self, "_active_drag_cleanup", None)
        if cleanup is not None:
            cleanup()
        elif bool(getattr(self, "_is_dragging_handle", False)):
            self._is_dragging_handle = False
            self._drag_moved = False
            self._press_pos = None
            self.unsetCursor()
            self.sliderReleased.emit()

    # Methods for working with visual positions (mapping to and from, redrawing)

    def _update_visual_positions(self):
        """Updates the visual x position of handle and slider annotations."""
        handle_x = self._toPos(self.value())
        self.handle.setPos(handle_x, 0)

        slider_width = max(0.0, self._slider_width)
        value_span = max(1, self._val_max - self._val_min)
        px_per_value = slider_width / value_span if slider_width > 0 else 1.0
        container_height = self.box_rect.height() - self._header_height

        for mark, item in self._mark_items.items():
            mark_height = mark.get_height(container_height=container_height)
            rect = item.rect()
            rect.setHeight(mark_height)

            if mark.has_interval and mark.end_val is not None:
                start_val = mark.val
                end_val = mark.end_val
                if end_val < start_val:
                    start_val, end_val = end_val, start_val

                start_x = self._toPos(start_val)
                start_x = max(0.0, min(slider_width, start_x))

                span_values = abs(end_val - start_val) + 1
                width = span_values * px_per_value
                width = max(px_per_value, width)

                available = slider_width - start_x
                if available > 0:
                    width = min(width, available)
                else:
                    width = px_per_value

                rect.setX(0)
                rect.setWidth(width)
                rect.setHeight(mark_height)
                item.setRect(rect)
                item.setPos(start_x, 0)
                continue

            width = mark.visual_width
            rect.setWidth(width)
            rect.setHeight(mark_height)
            item.setRect(rect)

            mark_x = self._toPos(mark.val, center=True)
            item.setPos(mark_x, 0)

            if mark in self._mark_labels:
                label_x = max(
                    0, mark_x - self._mark_labels[mark].boundingRect().width() // 2
                )
                self._mark_labels[mark].setPos(label_x, 4)

    def _get_min_max_slider_heights(self):
        # Start with padding height
        extra_height = 8 + self._header_height
        min_height = extra_height
        max_height = extra_height
        # Make sure min/max height is at least 19, even if few tracks
        min_height = max(self._min_height, min_height)
        max_height = max(self._min_height, max_height)

        return min_height, max_height

    def _update_slider_height(self):
        """Update the height of the slider."""

        min_height, max_height = self._get_min_max_slider_heights()

        # TODO: find the current height of the scrollbar
        # self.horizontalScrollBar().height() gives the wrong value
        scrollbar_height = 18

        self.setMaximumHeight(max_height + scrollbar_height)
        self.setMinimumHeight(min_height + scrollbar_height)

        # Redraw all marks with new height and y position
        marks = self.getMarks()
        self.setMarks(marks)

        self.resizeEvent()
        self.heightUpdated.emit()

    def _toPos(self, val: float, center=False) -> float:
        """
        Converts slider value to x position on slider.

        Args:
            val: The slider value.
            center: Whether to offset by half the width of drag handle,
                so that plotted location will light up with center of handle.

        Returns:
            x position.
        """
        x = val
        x -= self._val_min
        x /= max(1, self._val_max - self._val_min)
        x *= self._slider_width
        if center:
            x += self.handle.rect().width() / 2.0
        return x

    def _toVal(self, x: float, center=False) -> float:
        """Converts x position to slider value."""
        slider_width = float(self._slider_width)
        if slider_width <= 0.0:
            return int(self._val_min)
        val = float(x) / slider_width
        val *= max(1, self._val_max - self._val_min)
        val += self._val_min
        val = round(val)
        return val

    @property
    def _slider_width(self) -> float:
        """Returns visual width of slider."""
        return self.box_rect.width() - self.handle.rect().width()

    @property
    def slider_visible_value_range(self) -> float:
        """Value range that's visible given current size and zoom."""
        return self._toVal(self.width() - 1)

    @property
    def _mark_area_height(self) -> float:
        _, max_height = self._get_min_max_slider_heights()
        return max_height - 3 - self._header_height

    @property
    def value_range(self) -> float:
        return self._val_max - self._val_min

    @property
    def box_rect(self) -> QtCore.QRectF:
        return self._box_rect

    @box_rect.setter
    def box_rect(self, rect: QtCore.QRectF):
        self._box_rect = rect

        # Update the scene rect so that it matches how much space we
        # currently want for drawing everything.
        rect.setWidth(rect.width() - 1)
        self.setSceneRect(rect)

    # Methods for range selection and zoom

    def clearSelection(self):
        """Clears selection endpoints."""
        self._selection = []
        self.select_box.hide()

    def startSelection(self, val):
        """Adds initial selection endpoint.

        Called when user starts dragging to select range in slider.

        Args:
            val: value of endpoint
        """
        self._selection.append(val)

    def endSelection(self, val, update: bool = False):
        """Add final selection endpoint.

        Called during or after the user is dragging to select range.

        Args:
            val: value of endpoint
            update:
        """
        # If we want to update endpoint and there's already one, remove it
        if update and len(self._selection) % 2 == 0:
            self._selection.pop()
        # Add the selection endpoint
        self._selection.append(val)
        a, b = self._selection[-2:]
        if a == b:
            self.clearSelection()
        else:
            self._draw_selection(a, b)
        # Emit signal (even if user selected same region as before)
        self.selectionChanged.emit(*self.getSelection())

    def setSelection(self, start_val, end_val):
        """Selects clip from start_val to end_val."""
        self.startSelection(start_val)
        self.endSelection(end_val, update=True)

    def hasSelection(self) -> bool:
        """Returns True if a clip is selected, False otherwise."""
        a, b = self.getSelection()
        return a < b

    def getSelection(self):
        """Returns start and end value of current selection endpoints."""
        a, b = 0, 0
        if len(self._selection) % 2 == 0 and len(self._selection) > 0:
            a, b = self._selection[-2:]
        start = min(a, b)
        end = max(a, b)
        return start, end

    def _draw_selection(self, a: float, b: float):
        self._update_selection_box_positions(self.select_box, a, b)

    def _draw_zoom_box(self, a: float, b: float):
        self._update_selection_box_positions(self.zoom_box, a, b)

    def _update_selection_box_positions(self, box_object, a: float, b: float):
        """Update box item on slider.

        Args:
            box_object: The box to update
            a: one endpoint value
            b: other endpoint value

        Returns:
            None.
        """
        start = min(a, b)
        end = max(a, b)
        start_pos = self._toPos(start, center=True)
        end_pos = self._toPos(end, center=True)
        box_rect = QtCore.QRectF(
            start_pos,
            self._header_height,
            end_pos - start_pos,
            self.box_rect.height(),
        )

        box_object.setRect(box_rect)
        box_object.show()

    def _update_selection_boxes_on_resize(self):
        for box_object in (self.select_box, self.zoom_box):
            rect = box_object.rect()
            rect.setHeight(self._handle_height)
            box_object.setRect(rect)

        if self.select_box.isVisible():
            self._draw_selection(*self.getSelection())

    def moveSelectionAnchor(self, x: float, y: float):
        """
        Moves selection anchor in response to mouse position.

        Args:
            x: x position of mouse
            y: y position of mouse

        Returns:
            None.
        """
        x = max(x, 0)
        x = min(x, self.box_rect.width())
        anchor_val = self._toVal(x, center=True)

        if len(self._selection) % 2 == 0:
            self.startSelection(anchor_val)

        self._draw_selection(anchor_val, self._selection[-1])

    def releaseSelectionAnchor(self, x, y):
        """
        Finishes selection in response to mouse release.

        Args:
            x: x position of mouse
            y: y position of mouse

        Returns:
            None.
        """
        x = max(x, 0)
        x = min(x, self.box_rect.width())
        anchor_val = self._toVal(x)
        self.endSelection(anchor_val)

    def moveZoomDrag(self, x: float, y: float):
        if getattr(self, "_zoom_start_val", None) is None:
            self._zoom_start_val = self._toVal(x, center=True)

        current_val = self._toVal(x, center=True)

        self._draw_zoom_box(current_val, self._zoom_start_val)

    def releaseZoomDrag(self, x, y):
        self.zoom_box.hide()

        val_a = getattr(self, "_zoom_start_val", None)
        if val_a is None:
            return
        val_b = self._toVal(x, center=True)

        val_start = min(val_a, val_b)
        val_end = max(val_a, val_b)

        # pad the zoom
        val_range = val_end - val_start
        val_start -= val_range * 0.05
        val_end += val_range * 0.05

        self.setZoomRange(val_start, val_end)

        self._zoom_start_val = None

    def setZoomRange(self, start_val: float, end_val: float):
        zoom_val_range = end_val - start_val
        if zoom_val_range > 0:
            self.zoom_factor = self.value_range / zoom_val_range
        else:
            self.zoom_factor = 1

        self.resizeEvent()

        center_val = start_val + zoom_val_range / 2
        center_pos = self._toPos(center_val)

        self.centerOn(center_pos, 0)

    # Methods for modifying marks on slider

    @property
    def _marks(self) -> _TrackedMarkSet:
        storage = getattr(self, "_marks_storage", None)
        if storage is None:
            storage = _TrackedMarkSet(on_change=self._invalidate_mark_index)
            self._marks_storage = storage
        return storage

    @_marks.setter
    def _marks(self, value: Iterable[VideoSliderMark]) -> None:
        if (
            isinstance(value, _TrackedMarkSet)
            and value._on_change == self._invalidate_mark_index
        ):
            self._marks_storage = value
        else:
            self._marks_storage = _TrackedMarkSet(
                value or (), on_change=self._invalidate_mark_index
            )
        self._invalidate_mark_index()

    def _invalidate_mark_index(self) -> None:
        self._mark_index_dirty = True
        self._sorted_mark_vals = None

    def _ensure_mark_index(self) -> None:
        if not getattr(self, "_mark_index_dirty", False):
            return
        marks = self._marks
        self._mark_val_set = {m.val for m in marks}
        self._data_mark_val_set = {
            m.val for m in marks if m.mark_type not in _NON_DATA_MARK_TYPES
        }
        self._snap_mark_val_set = {
            m.val for m in marks if m.mark_type not in ("tick", "tick_column")
        }
        self._sorted_mark_vals = None
        self._mark_index_dirty = False

    def clearMarks(self):
        """Clears all marked values for slider."""
        if hasattr(self, "_mark_items"):
            for item in self._mark_items.values():
                self.scene.removeItem(item)

        if hasattr(self, "_mark_labels"):
            for item in self._mark_labels.values():
                self.scene.removeItem(item)

        self._marks_storage = _TrackedMarkSet(on_change=self._invalidate_mark_index)
        self._mark_items = dict()  # holds visual Qt object for plotting mark
        self._mark_labels = dict()
        self._event_mark_label_count = 0
        self._mark_val_set = set()
        self._data_mark_val_set = set()
        self._snap_mark_val_set = set()
        self._sorted_mark_vals = None
        self._mark_index_dirty = False

    def setMarks(self, marks: Iterable[Union[VideoSliderMark, int]]):
        """Sets all marked values for the slider.

        Args:
            marks: iterable with all values to mark

        Returns:
            None.
        """
        self.clearMarks()

        # Add tick marks first so they're behind other marks
        self._add_tick_marks()

        if marks is not None:
            for mark in marks:
                if not isinstance(mark, VideoSliderMark):
                    mark = VideoSliderMark("simple", mark)
                self.addMark(mark, update=False)

        self._update_visual_positions()

    def setTickMarks(self):
        """Resets which tick marks to show."""
        self._clear_tick_marks()
        self._add_tick_marks()

    def _clear_tick_marks(self):
        if not hasattr(self, "_tick_marks"):
            return

        for mark in self._tick_marks:
            self.removeMark(mark)

    def _add_tick_marks(self):
        val_range = self.slider_visible_value_range

        if val_range < 20:
            val_order = 1
        else:
            val_order = 10
            while val_range // val_order > 24:
                val_order *= 10

        self._tick_marks = []

        for tick_pos in range(
            self._val_min + val_order - 1, self._val_max + 1, val_order
        ):
            self._tick_marks.append(VideoSliderMark("tick", tick_pos))

        for tick_mark in self._tick_marks:
            self.addMark(tick_mark, update=False)

    def removeMark(self, mark: VideoSliderMark):
        """Removes an individual mark."""
        if mark in self._mark_labels:
            self.scene.removeItem(self._mark_labels[mark])
            del self._mark_labels[mark]
            if mark.mark_type in ("event_start", "event_end"):
                self._event_mark_label_count = max(
                    0, getattr(self, "_event_mark_label_count", 0) - 1
                )
        if mark in self._mark_items:
            self.scene.removeItem(self._mark_items[mark])
            del self._mark_items[mark]
        if mark in self._marks:
            self._marks._remove_silent(mark)
            self._invalidate_mark_index()

    def getMarks(self, mark_type: str = ""):
        """Returns list of marks."""
        if mark_type:
            return [mark for mark in self._marks if mark.mark_type == mark_type]

        return self._marks

    def addMark(self, new_mark: VideoSliderMark, update: bool = True):
        """Adds a marked value to the slider.

        Args:
            new_mark: value to mark
            update: Whether to redraw slider with new mark.

        Returns:
            None.
        """
        # check if mark is within slider range
        if new_mark.val > self._val_max:
            return
        if new_mark.val < self._val_min:
            return

        self._marks._add_silent(new_mark)
        if not self._mark_index_dirty:
            self._mark_val_set.add(new_mark.val)
            if new_mark.mark_type not in _NON_DATA_MARK_TYPES:
                self._data_mark_val_set.add(new_mark.val)
            if new_mark.mark_type not in ("tick", "tick_column"):
                self._snap_mark_val_set.add(new_mark.val)
        self._sorted_mark_vals = None

        v_top_pad = self._header_height + 1
        v_bottom_pad = 1
        v_top_pad += new_mark.top_pad
        v_bottom_pad += new_mark.bottom_pad

        v_offset = v_top_pad

        height = new_mark.get_height(
            container_height=self.box_rect.height() - self._header_height
        )

        color = new_mark.QColor
        is_interval = bool(new_mark.has_interval)

        if is_interval:
            pen = QPen(QtCore.Qt.NoPen)
        else:
            pen = QPen(color, 0.5)
            pen.setCosmetic(True)

        brush = QBrush(color) if (new_mark.filled or is_interval) else QBrush()

        if is_interval:
            item = self.scene.addRect(0, v_offset, 1, height, pen, brush)
            item.setZValue(0.3)
        else:
            width = new_mark.visual_width
            item = self.scene.addRect(-width // 2, v_offset, width, height, pen, brush)

            if new_mark.mark_type in ["tick", "event_start", "event_end"]:
                # Show tick mark behind other slider marks
                item.setZValue(0)

                should_add_label = new_mark.mark_type == "tick" or (
                    getattr(self, "_event_mark_label_count", 0)
                    < int(self._MAX_EVENT_MARK_LABELS)
                )
                if should_add_label:
                    # Add a text label to show in header area
                    mark_label_text = (
                        # sci notation if large
                        f"{new_mark.val + self.tick_index_offset:g}"
                    )
                    self._mark_labels[new_mark] = self.scene.addSimpleText(
                        mark_label_text, self._base_font
                    )
                    if new_mark.mark_type in ("event_start", "event_end"):
                        self._event_mark_label_count = (
                            getattr(self, "_event_mark_label_count", 0) + 1
                        )
            else:
                # Show in front of tick marks and behind track lines
                item.setZValue(1)

        self._mark_items[new_mark] = item

        if update:
            self._update_visual_positions()

    # Methods for header graph

    def setHeaderSeries(self, series: Optional[Dict[int, float]] = None):
        """Show header graph with specified series.

        Args:
            series: {frame number: series value} dict.
        Returns:
            None.
        """
        self.headerSeries = [] if series is None else series
        self._header_height = self._header_label_height + self._header_graph_height
        self._draw_header()
        self._update_slider_height()

    def clearHeader(self):
        """Remove header graph from slider."""
        self.headerSeries = []
        self._header_height = self._header_label_height
        self._update_slider_height()

    def _get_header_series_len(self):
        if hasattr(self.headerSeries, "keys"):
            series_frame_max = max(self.headerSeries.keys())
        else:
            series_frame_max = len(self.headerSeries)
        return series_frame_max

    @property
    def _header_series_items(self):
        """Yields (frame idx, val) for header series items."""
        if hasattr(self.headerSeries, "items"):
            for key, val in self.headerSeries.items():
                yield key, val
        else:
            for key in range(len(self.headerSeries)):
                val = self.headerSeries[key]
                yield key, val

    def _draw_header(self):
        """Draws the header graph."""
        slider_width_i = int(self._slider_width)
        if (
            len(self.headerSeries) == 0
            or self._header_height == 0
            or slider_width_i <= 0
        ):
            self.poly.setPath(QPainterPath())
            return

        series_frame_max = self._get_header_series_len()
        if series_frame_max <= 0:
            self.poly.setPath(QPainterPath())
            return

        step = max(series_frame_max // slider_width_i, 1)
        count = series_frame_max // step * step
        if count <= 0:
            self.poly.setPath(QPainterPath())
            return

        sampled = np.full((count), 0.0, dtype=float)

        for key, val in self._header_series_items:
            if key < count:
                sampled[key] = val

        sampled = np.max(sampled.reshape(count // step, step), axis=1)
        series = {i * step: sampled[i] for i in range(count // step)}

        series_min = np.min(sampled) - 1
        series_max = np.max(sampled)
        series_scale = (self._header_graph_height) / (series_max - series_min)

        def toYPos(val):
            return self._header_height - ((val - series_min) * series_scale)

        step_chart = False  # use steps rather than smooth line

        points = []
        points.append((self._toPos(0, center=True), toYPos(series_min)))
        for idx, val in series.items():
            points.append((self._toPos(idx, center=True), toYPos(val)))
            if step_chart:
                points.append((self._toPos(idx + step, center=True), toYPos(val)))
        points.append(
            (self._toPos(max(series.keys()) + 1, center=True), toYPos(series_min))
        )

        # Convert to list of QtCore.QPointF objects
        points = list(itertools.starmap(QtCore.QPointF, points))
        self.poly.setPath(self._pointsToPath(points))

    def _pointsToPath(self, points: List[QtCore.QPointF]) -> QPainterPath:
        """Converts list of `QtCore.QPointF` objects to a `QPainterPath`."""
        path = QPainterPath()
        path.addPolygon(QPolygonF(points))
        return path

    # Methods for working with slider handle

    def mapMouseXToHandleX(self, x) -> float:
        x -= self.handle.rect().width() / 2.0
        x = max(x, 0)
        x = min(x, self.box_rect.width() - self.handle.rect().width())
        return x

    def _get_sorted_mark_vals(self) -> List[float]:
        self._ensure_mark_index()
        if self._sorted_mark_vals is None:
            self._sorted_mark_vals = sorted(self._snap_mark_val_set)
        return self._sorted_mark_vals

    def isDragging(self) -> bool:
        """Return True while the user is holding/dragging the slider handle."""
        return bool(getattr(self, "_is_dragging_handle", False))

    def hasDragged(self) -> bool:
        """Return True once the current press moved past the click-jitter threshold."""
        return bool(
            getattr(self, "_is_dragging_handle", False)
            and getattr(self, "_drag_moved", False)
        )

    def moveHandle(self, x, y):
        """Move handle in response to mouse position.

        Emits valueChanged signal if value of slider changed.

        Args:
            x: x position of mouse
            y: y position of mouse
        """
        x = self.mapMouseXToHandleX(x)

        val = self._toVal(x)

        # Snap to nearby non-tick mark within handle using strict O(log N) binary search,
        # while keeping exact left/right boundary clicks pinned to min/max.
        sorted_vals = (
            self._get_sorted_mark_vals() if 0.0 < x < float(self._slider_width) else []
        )
        if sorted_vals:
            half_w = self.handle.rect().width() / 2.0
            handle_left = self._toVal(x - half_w)
            handle_right = self._toVal(x + half_w)
            pos = bisect.bisect_left(sorted_vals, val)
            candidates = []
            if pos < len(sorted_vals):
                cand = sorted_vals[pos]
                if handle_left < cand < handle_right:
                    candidates.append(cand)
            if pos > 0:
                cand = sorted_vals[pos - 1]
                if handle_left < cand < handle_right:
                    candidates.append(cand)
            if candidates:
                val = min(candidates, key=lambda m: (abs(m - val), m > val))

        val = int(max(self._val_min, min(self._val_max, int(round(float(val))))))

        old = self.value()
        self.setValue(val)

        if old != self._val_main:
            self.valueChanged.emit(self._val_main)

    @property
    def _handle_top(self) -> float:
        """Returns y position of top of handle (i.e., header height)."""
        return 1 + self._header_height

    @property
    def _handle_height(self, outline_rect=None) -> float:
        """
        Returns visual height of handle.

        Args:
            outline_rect: The rect of the outline box for the slider. This
                is only required when calling during initialization (when the
                outline box doesn't yet exist).

        Returns:
            Height of handle in pixels.
        """
        return self._mark_area_height

    # Methods for selection of contiguously marked ranges of frames

    def contiguousSelectionMarksAroundVal(self, val):
        """Selects contiguously marked frames around value."""
        if not self.isMarkedVal(val):
            return

        dec_val = self.getStartContiguousMark(val)
        inc_val = self.getEndContiguousMark(val)

        self.setSelection(dec_val, inc_val)

    def getStartContiguousMark(self, val: int) -> int:
        """
        Returns first marked value in contiguously marked region around val.
        """
        last_val = val
        dec_val = self._dec_contiguous_marked_val(last_val)
        while last_val > dec_val > self._val_min:
            last_val = dec_val
            dec_val = self._dec_contiguous_marked_val(last_val)

        return dec_val

    def getEndContiguousMark(self, val: int) -> int:
        """
        Returns last marked value in contiguously marked region around val.
        """
        last_val = val
        inc_val = self._inc_contiguous_marked_val(last_val)
        while last_val < inc_val < self._val_max:
            last_val = inc_val
            inc_val = self._inc_contiguous_marked_val(last_val)

        return inc_val

    def getMarksAtVal(self, val: int) -> List[VideoSliderMark]:
        if val is None:
            return []

        return [
            mark
            for mark in self._marks
            if (
                mark.val == val
                and mark.mark_type
                not in ("tick", "tick_column", "event_start", "event_end")
            )
        ]

    def isMarkedVal(self, val: int) -> bool:
        """Returns whether value has mark."""
        if val is None:
            return False
        self._ensure_mark_index()
        return val in self._data_mark_val_set

    def _dec_contiguous_marked_val(self, val):
        """Decrements value within contiguously marked range if possible."""
        self._ensure_mark_index()
        dec_val = min(
            (
                mark.val
                for mark in self._marks
                if mark.end_val is not None and mark.val < val <= mark.end_val
            ),
            default=val,
        )
        if dec_val < val:
            return dec_val

        if val - 1 in self._data_mark_val_set:
            return val - 1

        # Return original value if we can't decrement it w/in contiguous range
        return val

    def _inc_contiguous_marked_val(self, val):
        """Increments value within contiguously marked range if possible."""
        self._ensure_mark_index()
        inc_val = max(
            (
                int(mark.end_val) - 1
                for mark in self._marks
                if mark.end_val is not None and mark.val <= val < mark.end_val
            ),
            default=val,
        )
        if inc_val > val:
            return inc_val

        if val + 1 in self._data_mark_val_set:
            return val + 1

        # Return original value if we can't decrement it w/in contiguous range
        return val

    # Method for cursor

    def setTooltipCallable(self, tooltip_callable: Callable):
        """
        Sets function to get tooltip text for given value in slider.

        Args:
            tooltip_callable: a function which takes the value which the user
                is hovering over and returns the tooltip text to show (if any)
        """
        self._get_val_tooltip = tooltip_callable

    def setFrameInputVisible(self, visible: bool) -> None:
        self._frame_input_visible = bool(visible)
        try:
            if self._frame_input_visible and hasattr(self, "input_value"):
                text = str(self._val_main)
                if self.input_value.text() != text:
                    self.input_value.setText(text)
            self.input_value.setVisible(self._frame_input_visible)
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed updating slider frame input visibility",
                exc_info=True,
            )

    @staticmethod
    def _action_modifiers(event) -> QtCore.Qt.KeyboardModifiers:
        """Mask out Linux X11/Wayland NumLock/XKB bits (Keypad/GroupSwitch)."""
        mask = (
            QtCore.Qt.ShiftModifier
            | QtCore.Qt.ControlModifier
            | QtCore.Qt.AltModifier
            | QtCore.Qt.MetaModifier
        )
        return event.modifiers() & mask

    @staticmethod
    def _event_pos(event) -> QtCore.QPoint:
        position_fn = getattr(event, "position", None)
        if callable(position_fn):
            try:
                return position_fn().toPoint()
            except (RuntimeError, TypeError, AttributeError):
                pass
        return event.pos()

    @staticmethod
    def _event_global_pos(event) -> QtCore.QPoint:
        global_pos_fn = getattr(event, "globalPosition", None)
        if callable(global_pos_fn):
            try:
                return global_pos_fn().toPoint()
            except (RuntimeError, TypeError, AttributeError):
                pass
        return event.globalPos()

    def _update_cursor_for_event(self, event):
        mods = self._action_modifiers(event)
        if mods == QtCore.Qt.ShiftModifier:
            self.setCursor(QtCore.Qt.CrossCursor)
        elif mods == QtCore.Qt.AltModifier:
            self.setCursor(QtCore.Qt.SizeHorCursor)
        else:
            self.unsetCursor()

    # Methods which override QGraphicsView

    def resizeEvent(self, event=None):
        """Override method to update visual size when necessary.

        Args:
            event
        """

        outline_rect = self.box_rect
        handle_rect = self.handle.rect()

        outline_rect.setHeight(self._mark_area_height + self._header_height)

        if event is not None:
            visual_width = event.size().width() - 1
        else:
            visual_width = self.width() - 1

        drawn_width = visual_width * self.zoom_factor

        outline_rect.setWidth(drawn_width)
        self.box_rect = outline_rect

        handle_rect.setTop(self._handle_top)
        handle_rect.setHeight(self._handle_height)
        self.handle.setRect(handle_rect)

        self._update_selection_boxes_on_resize()

        self.setTickMarks()
        self._update_visual_positions()
        self._draw_header()

        super(VideoSlider, self).resizeEvent(event)

    def mousePressEvent(self, event):
        """Override method to move handle for mouse press/drag.

        Args:
            event
        """
        if event.button() != QtCore.Qt.LeftButton:
            return
        event_pos = self._event_pos(event)
        scenePos = self.mapToScene(event_pos)

        # Do nothing if not enabled
        if not self.enabled():
            return
        # Accept clicks anywhere inside the slider viewport/widget (including edge/bottom
        # margins under Linux Fusion/Breeze/GTK frame borders) as long as the slider has
        # positive width; mapMouseXToHandleX clamps cleanly to [min, max].
        viewport = self.viewport()
        viewport_rect = viewport.rect() if viewport is not None else self.rect()
        if self.box_rect.width() <= 0 or (
            not self.box_rect.contains(scenePos)
            and not viewport_rect.contains(event_pos)
            and not self.rect().contains(event_pos)
        ):
            return

        # Dismiss any hover tooltip before starting a drag so Wayland/X11 popup
        # dismissal cannot trigger spurious focus/deactivation events mid-scrub.
        QtWidgets.QToolTip.hideText()

        move_function = None
        release_function = None
        started_handle_drag = False

        self._update_cursor_for_event(event)
        mods = self._action_modifiers(event)

        # Shift : selection
        if mods == QtCore.Qt.ShiftModifier:
            move_function = self.moveSelectionAnchor
            release_function = self.releaseSelectionAnchor

            self.clearSelection()

        # No modifier : go to frame
        elif mods == QtCore.Qt.NoModifier:
            move_function = self.moveHandle
            release_function = None
            started_handle_drag = True

        # Alt (option) : zoom
        elif mods == QtCore.Qt.AltModifier:
            move_function = self.moveZoomDrag
            release_function = self.releaseZoomDrag

        else:
            event.accept()  # mouse events shouldn't be passed to video widgets

        # Disconnect any orphaned drag handler (e.g., if a modal dialog interrupted
        # a previous drag before mouseReleaseEvent could fire).
        if self._active_drag_cleanup is not None:
            self._active_drag_cleanup()

        if started_handle_drag:
            self._is_dragging_handle = True
            self._drag_moved = False
            self._press_pos = QtCore.QPoint(event_pos)
            self.sliderPressed.emit()

        # Connect to signals
        if move_function is not None:
            self.mouseMoved.connect(move_function)

        def _cleanup_drag():
            was_dragging_handle = bool(getattr(self, "_is_dragging_handle", False))
            self._active_drag_cleanup = None
            self._is_dragging_handle = False
            self._drag_moved = False
            self._press_pos = None
            self.unsetCursor()
            if move_function is not None:
                try:
                    self.mouseMoved.disconnect(move_function)
                except (RuntimeError, TypeError):
                    pass
            try:
                self.mouseReleased.disconnect(done)
            except (RuntimeError, TypeError):
                pass
            if was_dragging_handle:
                self.sliderReleased.emit()

        def done(x, y):
            _cleanup_drag()
            if release_function is not None:
                release_function(x, y)

        self._active_drag_cleanup = _cleanup_drag
        self.mouseReleased.connect(done)

        # Emit signal
        self.mouseMoved.emit(scenePos.x(), scenePos.y())
        self.mousePressed.emit(scenePos.x(), scenePos.y())

        if bool(getattr(self, "_frame_input_visible", True)):
            self.input_value.setText(str(self._val_main))
        event.accept()

    def mouseMoveEvent(self, event):
        """Override method to emit mouseMoved signal on drag."""
        if self._active_drag_cleanup is not None and not (
            event.buttons() & QtCore.Qt.LeftButton
        ):
            self.cancelDrag()
            return

        event_pos = self._event_pos(event)
        if self._is_dragging_handle and not self._drag_moved:
            press_pos = getattr(self, "_press_pos", None)
            if press_pos is not None:
                if abs(event_pos.x() - press_pos.x()) < int(self._DRAG_THRESHOLD_PX):
                    # Ignore 1-2px click jitter so a quick click never triggers a second
                    # seek right before mouseReleaseEvent.
                    event.accept()
                    return
            self._drag_moved = True

        scenePos = self.mapToScene(event_pos)

        # Update cursor type based on current modifier key
        self._update_cursor_for_event(event)

        # Show hover tooltip only when not actively dragging the handle; repeated
        # native QToolTip popups during drag cause focus/paint jitter on macOS/Windows/Linux.
        if self._get_val_tooltip and not self._is_dragging_handle:
            hover_frame_idx = self._toVal(self.mapMouseXToHandleX(scenePos.x()))
            tooltip = self._get_val_tooltip(hover_frame_idx)
            QtWidgets.QToolTip.showText(self._event_global_pos(event), tooltip, self)

        self.mouseMoved.emit(scenePos.x(), scenePos.y())
        if self._is_dragging_handle:
            event.accept()

    def mouseReleaseEvent(self, event):
        """Override method to emit mouseReleased signal on release."""
        event_pos = self._event_pos(event)
        scenePos = self.mapToScene(event_pos)
        if self._is_dragging_handle and event.button() == QtCore.Qt.LeftButton:
            press_pos = getattr(self, "_press_pos", None)
            moved_far = bool(self._drag_moved) or (
                press_pos is not None
                and abs(event_pos.x() - press_pos.x()) >= int(self._DRAG_THRESHOLD_PX)
            )
            if moved_far:
                # Ensure the exact release coordinate is reflected even when OS mouse
                # move events were coalesced prior to release.
                self.moveHandle(scenePos.x(), scenePos.y())

        self.mouseReleased.emit(scenePos.x(), scenePos.y())
        event.accept()

    def focusOutEvent(self, event):
        """Cancel any active drag if focus leaves the slider (e.g., modal dialog).

        On Linux focus-follows-mouse/sloppy-focus WMs (i3, Sway, Hyprland, KDE),
        moving vertically outside the slim slider bar while still holding the left
        mouse button can fire a non-popup FocusOut without releasing the mouse;
        preserve the drag in that case while still canceling on modal/window loss.
        """
        reason = event.reason() if event is not None else None
        left_held = bool(QtWidgets.QApplication.mouseButtons() & QtCore.Qt.LeftButton)
        if not (
            left_held
            and reason
            not in (
                QtCore.Qt.PopupFocusReason,
                QtCore.Qt.ActiveWindowFocusReason,
            )
        ):
            self.cancelDrag()
        super(VideoSlider, self).focusOutEvent(event)

    def hideEvent(self, event):
        """Cancel any active drag if the slider is hidden mid-scrub."""
        self.cancelDrag()
        super(VideoSlider, self).hideEvent(event)

    def changeEvent(self, event):
        """Cancel any active drag if the widget is disabled or window deactivated."""
        etype = event.type() if event is not None else None
        if etype == QtCore.QEvent.EnabledChange and not self.isEnabled():
            self.cancelDrag()
        elif etype == QtCore.QEvent.ActivationChange and not self.isActiveWindow():
            self.cancelDrag()
        super(VideoSlider, self).changeEvent(event)

    def event(self, event):
        """Cancel any active drag if the OS ungrabs the mouse or deactivates the window."""
        if event is not None:
            etype = event.type()
            ungrab_type = getattr(QtCore.QEvent, "UngrabMouse", None)
            deactivate_type = getattr(QtCore.QEvent, "WindowDeactivate", None)
            if etype in (ungrab_type, deactivate_type):
                self.cancelDrag()
        return super(VideoSlider, self).event(event)

    def mouseDoubleClickEvent(self, event):
        """Override method to move handle for mouse double-click.

        Args:
            event
        """
        scenePos = self.mapToScene(self._event_pos(event))

        # Do nothing if not enabled
        if not self.enabled():
            return
        # Do nothing if click outside slider area
        if not self.box_rect.contains(scenePos):
            return

        if self._action_modifiers(event) == QtCore.Qt.ShiftModifier:
            self.contiguousSelectionMarksAroundVal(self._toVal(scenePos.x()))

    def leaveEvent(self, event):
        self.unsetCursor()

    def keyPressEvent(self, event):
        """Catch event and emit signal so something else can handle event."""
        self._update_cursor_for_event(event)
        self.keyPress.emit(event)
        event.accept()

    def keyReleaseEvent(self, event):
        """Catch event and emit signal so something else can handle event."""
        self.unsetCursor()
        self.keyRelease.emit(event)
        event.accept()

    def boundingRect(self) -> QtCore.QRectF:
        """Method required by Qt."""
        return self.box_rect

    def paint(self, *args, **kwargs):
        """Method required by Qt."""
        super(VideoSlider, self).paint(*args, **kwargs)

    def removeMarksByType(self, mark_type_to_remove: str):
        """Removes all marks of a specific type from the slider."""
        marks_to_delete = []
        if (
            hasattr(self, "_marks") and self._marks
        ):  # Check if _marks exists and is not empty
            for mark_instance in list(self._marks):  # Iterate over a copy
                if mark_instance.mark_type == mark_type_to_remove:
                    marks_to_delete.append(mark_instance)

        for mark_instance in marks_to_delete:
            self.removeMark(mark_instance)

        if marks_to_delete:  # Only update if something was removed
            self._update_visual_positions()  # Ensure visuals are updated after removal
