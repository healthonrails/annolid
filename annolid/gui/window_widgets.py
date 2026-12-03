from __future__ import annotations

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.qt_compat import (
    palette_color_group,
    palette_color_role,
)
from annolid.utils.logger import logger


def format_tool_button_text(text: str) -> str:
    """Format toolbar labels into a compact stacked form.

    Example: "&Open Video" -> "Open\\nVideo"
    """
    base = (text or "").replace("&", "").replace("/", " ").replace("…", "").strip()
    if not base or "\n" in base:
        return base
    parts = base.split()
    if len(parts) >= 2:
        first = parts[0]
        rest = " ".join(parts[1:])
        return f"{first}\n{rest}"
    return base


class AnnolidLabelListItem(QtWidgets.QListWidgetItem):
    """List item that keeps a direct reference to its Shape object."""

    def __init__(self, text: str, shape=None):
        super().__init__(text)
        self._shape = shape

    def shape(self):
        return self._shape

    def setShape(self, shape) -> None:
        self._shape = shape


class ReorderableListWidget(QtWidgets.QListWidget):
    """Move existing items within one list; notify once per completed drop."""

    orderChanged = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)
        self.setDefaultDropAction(QtCore.Qt.MoveAction)
        self.setDragDropOverwriteMode(False)
        self.setDropIndicatorShown(True)
        self._dropping = False
        self.model().rowsMoved.connect(self._rows_moved)

    def _rows_moved(self, *args):
        if not self._dropping:
            self.orderChanged.emit()

    def dropEvent(self, event):
        if event.source() is not self:
            event.ignore()
            return
        before = [self.item(i) for i in range(self.count())]
        self._dropping = True
        try:
            super().dropEvent(event)
        finally:
            self._dropping = False
        after = [self.item(i) for i in range(self.count())]
        if [id(item) for item in before] != [id(item) for item in after]:
            self.orderChanged.emit()


class AnnolidLabelListWidget(ReorderableListWidget):
    """QListWidget with LabelMe-like iteration helpers."""

    VISIBILITY_STATE_ROLE = int(QtCore.Qt.UserRole) + 10

    shapeVisibilityChanged = QtCore.Signal(object, bool)
    shapeDeleteRequested = QtCore.Signal(object)
    shapesDeleteRequested = QtCore.Signal(object)
    shapesSwitchRequested = QtCore.Signal(object)
    shapeEditLabelRequested = QtCore.Signal(object)
    shapesLockToggleRequested = QtCore.Signal(object)
    shapesFitRequested = QtCore.Signal(object)
    shapesCopyRequested = QtCore.Signal(object)
    shapesDuplicateRequested = QtCore.Signal(object)
    shapesMergeRequested = QtCore.Signal(object)
    shapesViewOnlyRequested = QtCore.Signal(object)
    labelColorChangeRequested = QtCore.Signal(str)
    labelColorResetRequested = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self._syncing_bulk_visibility = False

        self.itemChanged.connect(self._on_item_changed)

    def __iter__(self):
        for idx in range(self.count()):
            yield self.item(idx)

    def _on_item_changed(self, item: QtWidgets.QListWidgetItem) -> None:
        if not isinstance(item, AnnolidLabelListItem):
            return
        if not (item.flags() & QtCore.Qt.ItemIsUserCheckable):
            return
        shape = item.shape()
        if shape is None:
            return

        is_visible = item.checkState() == QtCore.Qt.Checked
        prev = item.data(self.VISIBILITY_STATE_ROLE)
        if prev is not None and bool(prev) == bool(is_visible):
            return

        # Store the last-known state so non-checkbox item changes (text/color)
        # don't repeatedly trigger visibility wiring downstream.
        item.setData(self.VISIBILITY_STATE_ROLE, bool(is_visible))
        self.shapeVisibilityChanged.emit(shape, bool(is_visible))

        # LabelMe v6.2+ bulk visibility: if this item is part of a multi-selection,
        # apply the same visibility state to every selected item while preserving selection.
        if not self._syncing_bulk_visibility and item.isSelected():
            selected_items = [
                it
                for it in self.selectedItems()
                if isinstance(it, AnnolidLabelListItem) and it is not item
            ]
            if selected_items:
                self._syncing_bulk_visibility = True
                try:
                    target_state = (
                        QtCore.Qt.Checked if is_visible else QtCore.Qt.Unchecked
                    )
                    for other in selected_items:
                        other_shape = other.shape()
                        if other_shape is None:
                            continue
                        with QtCore.QSignalBlocker(self):
                            other.setCheckState(target_state)
                            other.setData(self.VISIBILITY_STATE_ROLE, bool(is_visible))
                        self.shapeVisibilityChanged.emit(other_shape, bool(is_visible))
                finally:
                    self._syncing_bulk_visibility = False

    def _is_checkbox_click(
        self, item: QtWidgets.QListWidgetItem, pos: QtCore.QPoint
    ) -> bool:
        if not (item.flags() & QtCore.Qt.ItemIsUserCheckable):
            return False
        rect = self.visualItemRect(item)
        opt = QtWidgets.QStyleOptionViewItem()
        try:
            opt.initFrom(self)
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed initializing style option from list widget: %s", exc)
        opt.rect = rect
        try:
            opt.features |= QtWidgets.QStyleOptionViewItem.HasCheckIndicator
        except (AttributeError, TypeError):
            # Older Qt bindings may not expose this flag; best-effort.
            logger.debug("HasCheckIndicator flag unavailable on QStyleOptionViewItem")
        try:
            opt.checkState = item.checkState()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed reading item checkState for hit test: %s", exc)
        check_rect = self.style().subElementRect(
            QtWidgets.QStyle.SE_ItemViewItemCheckIndicator, opt, self
        )
        return check_rect.contains(pos)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # pragma: no cover
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:  # pragma: no cover
        # User-friendly behavior: left-click should only select/list-focus.
        # Deletion is available via explicit shortcuts and right-click menu.
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(
        self, event: QtGui.QMouseEvent
    ) -> None:  # pragma: no cover
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(
        self, event: QtGui.QContextMenuEvent
    ) -> None:  # pragma: no cover
        item = self.itemAt(event.pos())
        if item is not None and not item.isSelected():
            self.clearSelection()
            item.setSelected(True)
        self._show_delete_menu(self.viewport().mapToGlobal(event.pos()))
        event.accept()

    def _show_delete_menu(
        self, global_pos: QtCore.QPoint, clicked_item: QtWidgets.QListWidgetItem = None
    ) -> None:
        selected_shapes = []
        for item in self.selectedItems():
            if not isinstance(item, AnnolidLabelListItem):
                continue
            shape = item.shape()
            if shape is not None:
                selected_shapes.append(shape)

        # Fallback for single-click flow where selection may lag behind.
        if not selected_shapes and isinstance(clicked_item, AnnolidLabelListItem):
            shape = clicked_item.shape()
            if shape is not None:
                selected_shapes = [shape]

        if not selected_shapes:
            return

        menu = QtWidgets.QMenu(self)
        edit_action = None
        if len(selected_shapes) == 1:
            edit_action = menu.addAction(self.tr("Edit label..."))
            if selected_shapes[0].is_locked():
                edit_action.setEnabled(False)
        all_locked = all(s.is_locked() for s in selected_shapes)
        lock_action = menu.addAction(
            self.tr("Unlock selected shapes")
            if (all_locked and len(selected_shapes) > 1)
            else self.tr("Unlock shape")
            if all_locked
            else self.tr("Lock selected shapes")
            if len(selected_shapes) > 1
            else self.tr("Lock shape")
        )
        fit_action = menu.addAction(self.tr("Fit to selection"))
        view_only_action = menu.addAction(
            self.tr("View only selected shapes")
            if len(selected_shapes) > 1
            else self.tr("View only this shape")
        )
        copy_action = menu.addAction(self.tr("Copy"))
        duplicate_action = menu.addAction(self.tr("Duplicate"))
        merge_action = None
        if len(selected_shapes) >= 2:
            merge_action = menu.addAction(self.tr("Merge selected shapes"))
        switch_action = None
        if len(selected_shapes) == 2:
            switch_action = menu.addAction(self.tr("Switch selected shape labels"))

        # Include host-registered extra labelList menu actions (e.g., keypoint visibility).
        host_window = self.window()
        extra_menu = getattr(getattr(host_window, "menus", None), "labelList", None)
        if extra_menu is not None and extra_menu.actions():
            menu.addSeparator()
            for extra_act in extra_menu.actions():
                if extra_act.isSeparator():
                    continue
                menu.addAction(extra_act)

        menu.addSeparator()
        if len(selected_shapes) > 1:
            delete_action = menu.addAction(self.tr("Delete selected shapes"))
        else:
            delete_action = menu.addAction(self.tr("Delete shape"))
        if all_locked:
            delete_action.setEnabled(False)

        labels = sorted(
            {
                str(getattr(shape, "label", "") or "").strip()
                for shape in selected_shapes
                if str(getattr(shape, "label", "") or "").strip()
            },
            key=lambda value: value.lower(),
        )
        color_actions = {}
        reset_color_actions = {}
        if labels:
            menu.addSeparator()
            for label in labels:
                action = menu.addAction(self.tr("Change color for '%s'") % label)
                color_actions[action] = label
                reset_color_actions[
                    menu.addAction(self.tr("Reset color for '%s'") % label)
                ] = label
        chosen = menu.exec_(global_pos)
        if edit_action is not None and chosen is edit_action:
            self.shapeEditLabelRequested.emit(selected_shapes[0])
        elif chosen is lock_action:
            self.shapesLockToggleRequested.emit(selected_shapes)
        elif chosen is fit_action:
            self.shapesFitRequested.emit(selected_shapes)
        elif chosen is view_only_action:
            self.shapesViewOnlyRequested.emit(selected_shapes)
        elif chosen is copy_action:
            self.shapesCopyRequested.emit(selected_shapes)
        elif chosen is duplicate_action:
            self.shapesDuplicateRequested.emit(selected_shapes)
        elif merge_action is not None and chosen is merge_action:
            self.shapesMergeRequested.emit(selected_shapes)
        elif switch_action is not None and chosen is switch_action:
            self.shapesSwitchRequested.emit(selected_shapes)
        elif chosen is delete_action:
            if len(selected_shapes) > 1:
                self.shapesDeleteRequested.emit(selected_shapes)
            else:
                self.shapeDeleteRequested.emit(selected_shapes[0])
        elif chosen in color_actions:
            self.labelColorChangeRequested.emit(color_actions[chosen])
        elif chosen in reset_color_actions:
            self.labelColorResetRequested.emit(reset_color_actions[chosen])


class AnnolidUniqLabelListWidget(ReorderableListWidget):
    """Label summary list with helper methods used by AnnolidWindow (LabelMe-style)."""

    labelColorChangeRequested = QtCore.Signal(str)
    labelColorResetRequested = QtCore.Signal(str)

    def findItemByLabel(self, label: str):
        target = str(label or "")
        if not target:
            return None
        for idx in range(self.count()):
            item = self.item(idx)
            try:
                if item.data(QtCore.Qt.UserRole) == target:
                    return item
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed reading label item UserRole data: %s", exc)
                continue
        return None

    def createItemFromLabel(self, label: str) -> QtWidgets.QListWidgetItem:
        item = QtWidgets.QListWidgetItem()
        item.setData(QtCore.Qt.UserRole, str(label or ""))
        item.setText(str(label or ""))
        return item

    def setItemLabel(self, item: QtWidgets.QListWidgetItem, text: str, rgb) -> None:
        """Update the visible text and color while preserving the stored label (UserRole)."""
        try:
            r, g, b = rgb
            item.setForeground(QtGui.QBrush(QtGui.QColor(int(r), int(g), int(b))))
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Failed updating label list item foreground color: %s", exc)
        item.setText(str(text or ""))

    def contextMenuEvent(
        self, event: QtGui.QContextMenuEvent
    ) -> None:  # pragma: no cover
        item = self.itemAt(event.pos())
        if item is None:
            return
        label = str(item.data(QtCore.Qt.UserRole) or "").strip()
        if not label:
            return
        if not item.isSelected():
            self.clearSelection()
            item.setSelected(True)

        menu = QtWidgets.QMenu(self)
        change_action = menu.addAction(self.tr("Change color for '%s'") % label)
        reset_action = menu.addAction(self.tr("Reset color for '%s'") % label)
        chosen = menu.exec_(self.viewport().mapToGlobal(event.pos()))
        if chosen is change_action:
            self.labelColorChangeRequested.emit(label)
        elif chosen is reset_action:
            self.labelColorResetRequested.emit(label)
        event.accept()


class AnnolidToolButton(QtWidgets.QToolButton):
    """Toolbar button that renders its text as multi-line under the icon.

    Qt's native toolbar toolbutton label painting is typically single-line on
    macOS styles, which ignores '\\n' and prevents compact 2-row labels such as
    "Open\\nVideo" or "Edit\\nPolygons". We draw the label ourselves to ensure
    consistent stacked text rendering across platforms.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAutoRaise(True)
        self.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)

    def sizeHint(self) -> QtCore.QSize:  # pragma: no cover - UI sizing
        hint = super().sizeHint()
        fm = QtGui.QFontMetrics(self.font())
        text = ""
        act = self.defaultAction()
        if act is not None:
            text = act.iconText() or act.text() or ""
        else:
            text = self.text() or ""
        lines = max(1, text.count("\n") + 1)
        icon_h = self.iconSize().height()
        # Heuristic: give enough height for icon + two lines + small padding.
        h = max(hint.height(), icon_h + (fm.lineSpacing() * lines) + 10)
        w = max(hint.width(), self.minimumWidth())
        return QtCore.QSize(w, h)

    def paintEvent(
        self, event: QtGui.QPaintEvent
    ) -> None:  # pragma: no cover - UI painting
        painter = QtGui.QPainter(self)
        opt = QtWidgets.QStyleOptionToolButton()
        self.initStyleOption(opt)

        style = self.style()

        # Draw the toolbutton chrome (hover/pressed/checked) but suppress native
        # icon/text painting. macOS styles often paint labels as single-line.
        opt_chrome = QtWidgets.QStyleOptionToolButton(opt)
        opt_chrome.text = ""
        opt_chrome.icon = QtGui.QIcon()
        style.drawComplexControl(
            QtWidgets.QStyle.CC_ToolButton, opt_chrome, painter, self
        )

        rect = opt.rect
        margin = 2
        spacing = 1
        content = rect.adjusted(margin, margin, -margin, -margin)

        # Icon rect at the top, centered.
        icon_sz = opt.iconSize if not opt.iconSize.isEmpty() else self.iconSize()
        icon_w, icon_h = icon_sz.width(), icon_sz.height()
        icon_x = content.x() + max(0, (content.width() - icon_w) // 2)
        icon_y = content.y()
        icon_rect = QtCore.QRect(icon_x, icon_y, icon_w, icon_h)

        # Text rect below the icon.
        text_rect = QtCore.QRect(
            content.x(),
            icon_rect.bottom() + spacing,
            content.width(),
            max(0, content.bottom() - icon_rect.bottom() - spacing),
        )

        enabled = bool(opt.state & QtWidgets.QStyle.State_Enabled)
        checked = bool(opt.state & QtWidgets.QStyle.State_On)
        mode = QtGui.QIcon.Normal if enabled else QtGui.QIcon.Disabled
        state = QtGui.QIcon.On if checked else QtGui.QIcon.Off
        opt.icon.paint(painter, icon_rect, QtCore.Qt.AlignCenter, mode, state)

        # Multiline, centered label.
        # Use QAction.iconText() when available: QToolButton may reset its own
        # text to QAction.text() when the action changes (enabled/checked/etc).
        act = self.defaultAction()
        text = (act.iconText() if act is not None else "") or self.text()
        if text:
            pal = opt.palette
            group = (
                palette_color_group("Active")
                if enabled
                else palette_color_group("Disabled")
            )
            painter.setPen(pal.color(group, palette_color_role("ButtonText")))
            painter.drawText(
                text_rect,
                QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop | QtCore.Qt.TextWordWrap,
                text,
            )


class AnnolidToolBar(QtWidgets.QToolBar):
    def add_stacked_action(
        self,
        action: QtWidgets.QAction,
        stacked_text: str,
        *,
        width: int = 76,
        min_height: int = 72,
        icon_size: QtCore.QSize | None = None,
    ) -> QtWidgets.QAction:
        """Add an action as an AnnolidToolButton with 2-row text under the icon."""
        if icon_size is None:
            icon_size = QtCore.QSize(32, 32)
        button = AnnolidToolButton(self)
        button.setIconSize(icon_size)
        button.setDefaultAction(action)
        # Keep the QAction's text intact for menus; use iconText for toolbar label.
        try:
            action.setIconText(stacked_text)
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed setting stacked action iconText: %s", exc)
        button.setMinimumWidth(width)
        button.setMaximumWidth(width)
        button.setMinimumHeight(min_height)
        button.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        return self.addWidget(button)


__all__ = [
    "AnnolidLabelListItem",
    "AnnolidLabelListWidget",
    "AnnolidToolBar",
    "AnnolidToolButton",
    "AnnolidUniqLabelListWidget",
    "ReorderableListWidget",
    "format_tool_button_text",
]
