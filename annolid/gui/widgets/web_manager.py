from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

from qtpy import QtCore, QtWidgets

import annolid.gui.widgets.web_viewer as _web_viewer_mod
from annolid.gui.widgets.web_viewer import WebViewerWidget, _ensure_webengine_loaded

if TYPE_CHECKING:
    from annolid.gui.app import AnnolidWindow

logger = logging.getLogger(__name__)


class WebManager(QtCore.QObject):
    """Manage an embedded web viewer in the shared stacked viewer area."""

    def __init__(
        self, window: "AnnolidWindow", viewer_stack: QtWidgets.QStackedWidget
    ) -> None:
        super().__init__(window)
        self.window = window
        self.viewer_stack = viewer_stack
        self.web_viewer: Optional[WebViewerWidget] = None

    def ensure_web_viewer(self) -> WebViewerWidget:
        if self.web_viewer is not None and (
            getattr(self.web_viewer, "_closing", False)
            or (not self.web_viewer.webengine_available and _ensure_webengine_loaded())
        ):
            stale = self.web_viewer
            self.web_viewer = None
            try:
                self.viewer_stack.removeWidget(stale)
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed removing stale web viewer from stack",
                    exc_info=True,
                )
            try:
                stale.deleteLater()
            except (RuntimeError, AttributeError):
                logger.debug(
                    "Failed scheduling stale web viewer deletion",
                    exc_info=True,
                )
        if self.web_viewer is None:
            viewer = WebViewerWidget(self.window)
            viewer.status_changed.connect(
                lambda msg: self.window.statusBar().showMessage(msg, 3000)
            )
            viewer.close_requested.connect(self.close_web)
            self.viewer_stack.addWidget(viewer)
            self.web_viewer = viewer
        return self.web_viewer

    def show_url_in_viewer(self, url: str) -> bool:
        viewer = self.ensure_web_viewer()
        if not viewer.webengine_available:
            QtWidgets.QMessageBox.warning(
                self.window,
                self.window.tr("Embedded Browser"),
                self.window.tr(
                    "Qt WebEngine is unavailable, cannot open URL in Annolid canvas."
                ),
            )
            return False
        if not viewer.load_url(url):
            return False
        self.window.set_unrelated_docks_visible(False)
        self.window._set_active_view("web")
        try:
            close_action = getattr(getattr(self.window, "actions", None), "close", None)
            if close_action is not None:
                close_action.setEnabled(True)
        except (RuntimeError, AttributeError, TypeError):
            logger.debug(
                "Failed enabling close action for embedded web viewer",
                exc_info=True,
            )
        return True

    def viewer_widget(self) -> Optional[WebViewerWidget]:
        return self.web_viewer

    def _active_viewer_or_error(
        self,
    ) -> tuple[Optional[WebViewerWidget], Optional[dict]]:
        viewer = self.web_viewer
        if viewer is None:
            return None, {"ok": False, "error": "No active embedded web page."}
        return viewer, None

    def get_page_text(self, max_chars: int = 8000) -> dict:
        viewer, err = self._active_viewer_or_error()
        if err is not None:
            return err
        return viewer.get_page_text(max_chars=max_chars)

    def click_selector(self, selector: str) -> dict:
        viewer, err = self._active_viewer_or_error()
        if err is not None:
            return err
        return viewer.click_selector(selector)

    def type_selector(self, selector: str, text: str, submit: bool = False) -> dict:
        viewer, err = self._active_viewer_or_error()
        if err is not None:
            return err
        return viewer.type_selector(selector, text, submit=submit)

    def scroll_by(self, delta_y: int = 800) -> dict:
        viewer, err = self._active_viewer_or_error()
        if err is not None:
            return err
        return viewer.scroll_by(delta_y=delta_y)

    def find_forms(self) -> dict:
        viewer, err = self._active_viewer_or_error()
        if err is not None:
            return err
        return viewer.find_forms()

    def capture_screenshot(self, max_width: int = 1600) -> dict:
        viewer, err = self._active_viewer_or_error()
        if err is not None:
            return err
        return viewer.capture_screenshot(max_width=max_width)

    def describe_current_view(self, max_width: int = 1600) -> dict:
        viewer, err = self._active_viewer_or_error()
        if err is not None:
            return err
        return viewer.describe_current_view(max_width=max_width)

    def get_web_state(self) -> dict:
        viewer = self.web_viewer
        if viewer is None:
            return {
                "ok": True,
                "webengine_available": bool(_web_viewer_mod._WEBENGINE_AVAILABLE),
                "has_page": False,
                "url": "",
                "title": "",
                "loading": False,
                "load_progress": 0,
                "save_in_progress": False,
                "last_saved_path": "",
                "last_saved_kind": "",
                "can_save": False,
            }
        return viewer.get_state()

    def save_current_page(self) -> dict:
        viewer = self.web_viewer
        if viewer is None:
            return {
                "ok": False,
                "error": "No active embedded web page to save.",
            }
        try:
            payload = viewer.save_current_page()
        except Exception as exc:
            return {"ok": False, "error": f"Failed to trigger save: {exc}"}
        return dict(payload or {"ok": False, "error": "Save did not return payload."})

    def close_web(self) -> None:
        """Close embedded web view and return to canvas."""
        viewer = self.web_viewer
        if viewer is not None:
            try:
                viewer.clear()
            except (RuntimeError, AttributeError):
                logger.debug(
                    "Failed clearing embedded web viewer on close",
                    exc_info=True,
                )
        try:
            self.window._set_active_view("canvas")
        except (RuntimeError, AttributeError, TypeError):
            logger.debug(
                "Failed restoring canvas view after closing web viewer",
                exc_info=True,
            )

    def shutdown(self) -> None:
        """Deterministically close and release the embedded web viewer."""
        viewer = self.web_viewer
        self.web_viewer = None
        if viewer is None:
            return
        try:
            self.viewer_stack.removeWidget(viewer)
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed removing embedded web viewer from stack on shutdown",
                exc_info=True,
            )
        try:
            viewer.close()
        except (RuntimeError, AttributeError):
            logger.debug(
                "Failed closing embedded web viewer on shutdown",
                exc_info=True,
            )


__all__ = ["WebManager"]
