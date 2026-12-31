from __future__ import annotations

from types import SimpleNamespace

from qtpy import QtCore, QtWidgets

from annolid.gui.app import AnnolidWindow


class _FakeDock:
    def __init__(self, on_show=None) -> None:
        self._on_show = on_show
        self.raised = False

    def show(self) -> None:
        if callable(self._on_show):
            self._on_show()

    def raise_(self) -> None:
        self.raised = True


def test_set_unrelated_docks_visible_restore_handles_reentrant_mutation() -> None:
    holder = SimpleNamespace(_other_docks_states={})

    def _reentrant_mutation() -> None:
        holder._other_docks_states[_FakeDock()] = True

    dock = _FakeDock(on_show=_reentrant_mutation)
    holder._other_docks_states[dock] = True

    AnnolidWindow.set_unrelated_docks_visible(holder, True)

    # Re-entrant mutation should not crash and should be preserved for the
    # next visibility cycle.
    assert len(holder._other_docks_states) == 1
    assert dock.raised is True


def test_annolid_window_schedules_label_instances_dock_raise(monkeypatch) -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    _ = app

    callbacks = []

    def fake_single_shot(_msec, callback):
        callbacks.append(callback)

    monkeypatch.setattr(QtCore.QTimer, "singleShot", fake_single_shot)

    window = AnnolidWindow(config={})
    try:
        assert any(
            getattr(callback, "__defaults__", None)
            and callback.__defaults__[0] is window.shape_dock
            for callback in callbacks
        )
    finally:
        window.close()


def test_set_unrelated_docks_visible_focus_dock_switch_blocks_reentrant_restore() -> (
    None
):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    _ = app

    win = QtWidgets.QMainWindow()
    win._other_docks_states = {}
    win._hiding_unrelated_docks = False

    label_dock = QtWidgets.QDockWidget("Labels", win)
    file_dock = QtWidgets.QDockWidget("Files", win)
    ai_chat_dock = QtWidgets.QDockWidget("Annolid Bot", win)
    image_editing_dock = QtWidgets.QDockWidget("Image Editing", win)

    win.addDockWidget(QtCore.Qt.LeftDockWidgetArea, label_dock)
    win.addDockWidget(QtCore.Qt.LeftDockWidgetArea, file_dock)
    win.addDockWidget(QtCore.Qt.RightDockWidgetArea, ai_chat_dock)
    win.addDockWidget(QtCore.Qt.RightDockWidgetArea, image_editing_dock)

    # Mirror AIChatManager: hiding ai_chat_dock triggers a restore request.
    ai_chat_dock.visibilityChanged.connect(
        lambda visible: (
            AnnolidWindow.set_unrelated_docks_visible(win, True)
            if not visible
            else None
        )
    )

    try:
        win.show()
        label_dock.show()
        file_dock.show()
        ai_chat_dock.show()
        image_editing_dock.hide()
        app.processEvents()

        # First focus dock hides baseline workspace docks.
        AnnolidWindow.set_unrelated_docks_visible(win, False, exclude=[ai_chat_dock])
        assert label_dock.isVisible() is False
        assert file_dock.isVisible() is False
        assert ai_chat_dock.isVisible() is True

        # Switching to Image Editing hides ai_chat_dock without letting its
        # synchronous visibilityChanged(False) restore baseline docks.
        image_editing_dock.show()
        AnnolidWindow.set_unrelated_docks_visible(
            win, False, exclude=[image_editing_dock]
        )
        app.processEvents()
        assert ai_chat_dock.isVisible() is False
        assert label_dock.isVisible() is False
        assert file_dock.isVisible() is False
        assert image_editing_dock.isVisible() is True

        # Closing Image Editing restores the user's original baseline docks.
        image_editing_dock.hide()
        AnnolidWindow.set_unrelated_docks_visible(win, True)
        app.processEvents()
        assert label_dock.isVisible() is True
        assert file_dock.isVisible() is True
    finally:
        win.close()


def test_set_unrelated_docks_visible_restore_blocks_reentrant_rehide() -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    _ = app

    win = QtWidgets.QMainWindow()
    win._other_docks_states = {}
    win._hiding_unrelated_docks = False
    win._restoring_unrelated_docks = False

    label_dock = QtWidgets.QDockWidget("Labels", win)
    focus_dock = QtWidgets.QDockWidget("Image Editing", win)
    win.addDockWidget(QtCore.Qt.LeftDockWidgetArea, label_dock)
    win.addDockWidget(QtCore.Qt.RightDockWidgetArea, focus_dock)

    # Simulate a focus dock whose visibilityChanged(True) tries to re-hide siblings.
    focus_dock.visibilityChanged.connect(
        lambda visible: (
            AnnolidWindow.set_unrelated_docks_visible(win, False, exclude=[focus_dock])
            if visible
            else None
        )
    )

    try:
        win.show()
        label_dock.hide()
        focus_dock.hide()
        app.processEvents()

        win._other_docks_states = {label_dock: True, focus_dock: True}
        AnnolidWindow.set_unrelated_docks_visible(win, True)
        app.processEvents()

        # Restoring focus_dock must NOT re-hide label_dock during the restore pass.
        assert label_dock.isVisible() is True
        assert focus_dock.isVisible() is True
        assert win._restoring_unrelated_docks is False
    finally:
        win.close()
