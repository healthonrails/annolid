from __future__ import annotations

from pathlib import Path
from typing import Any

from qtpy import QtWidgets


class CanvasScreenshotWidget(QtWidgets.QWidget):
    """Widget responsible for saving a canvas screenshot as a PNG image."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        canvas: Any = None,
        here: str | Path | None = None,
    ) -> None:
        super().__init__(parent)
        self.canvas = canvas
        self.here = Path(here) if here is not None else None
        self.canvas_pixmap: Any = None
        self.current_filename: str | Path | None = None

    def save_canvas_screenshot(self, filename: str | Path | None = None) -> bool:
        """Capture the canvas and save it as a PNG file. Returns True on success."""
        self.current_filename = filename
        if self.canvas is None:
            self._show_message_box(
                "No Canvas Content", "The canvas is empty. There is nothing to save."
            )
            return False

        self.canvas_pixmap = self.canvas.grab()
        if self.canvas_pixmap is None or self.canvas_pixmap.isNull():
            self._show_message_box(
                "No Canvas Content", "The canvas is empty. There is nothing to save."
            )
            return False

        default_file_name = self._get_default_screenshot_filename()
        file_path = self._get_save_file_path(default_file_name)

        if not file_path:
            return False

        if self._save_pixmap_to_png(file_path):
            self._show_message_box(
                "Canvas Saved", f"Canvas image has been saved to: {file_path}"
            )
            return True

        self._show_warning_box(
            "Save Failed", f"Could not save canvas image to: {file_path}"
        )
        return False

    def _get_default_screenshot_filename(self) -> str:
        """Generate a default filename for the screenshot."""
        if self.current_filename:
            file_path = Path(self.current_filename)
            return str(file_path.with_stem(f"{file_path.stem}_screenshot"))
        if self.here is not None:
            return str((self.here.parent / "annotation") / "annolid_canvas.png")
        return str(Path.cwd() / "annolid_canvas.png")

    def _get_save_file_path(self, default_file_name: str) -> str:
        """Open a file dialog for selecting the save location."""
        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Canvas Image", default_file_name, "PNG files (*.png)"
        )
        return file_path

    def _save_pixmap_to_png(self, file_path: str) -> bool:
        """Save the current canvas pixmap to a PNG file."""
        if self.canvas_pixmap is None or self.canvas_pixmap.isNull():
            return False
        return bool(self.canvas_pixmap.save(file_path, "png"))

    def _show_message_box(self, title: str, message: str) -> None:
        """Display an informational message box."""
        QtWidgets.QMessageBox.information(self, title, message)

    def _show_warning_box(self, title: str, message: str) -> None:
        """Display a warning message box."""
        QtWidgets.QMessageBox.warning(self, title, message)
