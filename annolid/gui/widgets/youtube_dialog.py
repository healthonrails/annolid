from __future__ import annotations

import contextlib
import importlib
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.cursor_utils import set_widget_busy_cursor
from annolid.gui.qt_threads import configure_worker_thread_stack
from annolid.data.videos import download_youtube_video

_RETIRING_YOUTUBE_WORKERS: List[QtCore.QThread] = []


class _YouTubeDownloadWorker(QtCore.QThread):
    """Background worker for optional yt-dlp installation and YouTube download."""

    status_changed = QtCore.Signal(str)
    succeeded = QtCore.Signal(object)  # Path
    failed = QtCore.Signal(str)

    def __init__(
        self,
        url: str,
        *,
        install_yt_dlp: bool = False,
        parent: Optional[QtCore.QObject] = None,
    ) -> None:
        super().__init__(parent)
        configure_worker_thread_stack(self)
        self._url = str(url)
        self._install_yt_dlp = bool(install_yt_dlp)

    def run(self) -> None:
        try:
            if self._install_yt_dlp:
                if getattr(sys, "frozen", False):
                    raise RuntimeError(
                        "Cannot auto-install 'yt-dlp' inside a frozen desktop bundle. "
                        "Install yt-dlp in a Python environment or download the video externally."
                    )
                python_executable = sys.executable or "python"
                self.status_changed.emit("Installing yt-dlp...")
                try:
                    subprocess.check_call(
                        [python_executable, "-m", "pip", "install", "yt-dlp"],
                        timeout=300,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError("Timed out while installing yt-dlp.") from exc
                except subprocess.CalledProcessError as exc:
                    raise RuntimeError(
                        f"Failed to install yt-dlp (pip exit code {exc.returncode})."
                    ) from exc

                importlib.invalidate_caches()
                try:
                    importlib.import_module("yt_dlp")
                except ImportError as exc:  # pragma: no cover - defensive path
                    raise RuntimeError(
                        "yt-dlp installation completed but the module is unavailable."
                    ) from exc

            self.status_changed.emit("Downloading YouTube video...")
            downloaded_path = download_youtube_video(self._url)
            self.succeeded.emit(downloaded_path)
        except Exception as exc:
            self.failed.emit(str(exc))


class YouTubeVideoDialog(QtWidgets.QDialog):
    """Dialog to download a YouTube video and hand its local path back to the caller."""

    downloaded_path: Optional[Path]

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Open YouTube Video"))
        self.setModal(True)
        self.resize(500, 160)

        self.downloaded_path = None
        self._worker: Optional[_YouTubeDownloadWorker] = None

        self._description_label = QtWidgets.QLabel(
            self.tr(
                "Enter a YouTube video URL to download it locally and open it in Annolid."
            ),
            self,
        )
        self._description_label.setWordWrap(True)

        self.url_edit = QtWidgets.QLineEdit(self)
        self.url_edit.setPlaceholderText(
            self.tr("https://www.youtube.com/watch?v=your_video_id")
        )

        self.status_label = QtWidgets.QLabel("", self)
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #555555;")

        self.button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
            QtCore.Qt.Horizontal,
            self,
        )
        self.button_box.accepted.connect(self._handle_download)
        self.button_box.rejected.connect(self.reject)

        self.ok_button = self.button_box.button(QtWidgets.QDialogButtonBox.Ok)
        if self.ok_button is not None:
            self.ok_button.setText(self.tr("Download"))
        cancel_button = self.button_box.button(QtWidgets.QDialogButtonBox.Cancel)
        if cancel_button is not None:
            cancel_button.setText(self.tr("Cancel"))

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._description_label)
        layout.addWidget(self.url_edit)
        layout.addWidget(self.status_label)
        layout.addWidget(self.button_box)

        self.url_edit.setFocus()
        self.url_edit.returnPressed.connect(self._handle_download)

    def _set_status(self, message: str, *, error: bool = False) -> None:
        color = "#b71c1c" if error else "#555555"
        self.status_label.setStyleSheet(f"color: {color};")
        self.status_label.setText(message)

    def _check_yt_dlp_install_needed(self) -> bool:
        """Return True if yt-dlp needs installation after user consent; raise if declined."""
        try:
            importlib.import_module("yt_dlp")
            return False
        except ImportError:
            pass

        if getattr(sys, "frozen", False):
            raise RuntimeError(
                self.tr(
                    "The 'yt-dlp' package is required for YouTube downloads and cannot be "
                    "installed automatically inside a packaged desktop bundle."
                )
            )

        answer = QtWidgets.QMessageBox.question(
            self,
            self.tr("Install yt-dlp"),
            self.tr(
                "The 'yt-dlp' package is required to download YouTube videos.\n"
                "Install it now?"
            ),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.Yes,
        )
        if answer != QtWidgets.QMessageBox.Yes:
            raise RuntimeError(
                self.tr("YouTube download cancelled because 'yt-dlp' is not installed.")
            )
        return True

    @QtCore.Slot()
    def _handle_download(self) -> None:
        """Trigger asynchronous download of the specified YouTube URL."""
        if self._worker is not None and self._worker.isRunning():
            return

        url = self.url_edit.text().strip()
        if not url:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("YouTube Download"),
                self.tr("Please enter a valid YouTube video URL."),
            )
            self.url_edit.setFocus()
            return

        try:
            install_yt_dlp = self._check_yt_dlp_install_needed()
        except RuntimeError as exc:
            self._set_status(str(exc), error=True)
            QtWidgets.QMessageBox.critical(
                self,
                self.tr("YouTube Download"),
                str(exc),
            )
            return

        if self.ok_button is not None:
            self.ok_button.setEnabled(False)
        self.url_edit.setEnabled(False)
        self._set_status(
            self.tr("Installing yt-dlp...")
            if install_yt_dlp
            else self.tr("Downloading YouTube video...")
        )
        set_widget_busy_cursor(self, True)

        worker = _YouTubeDownloadWorker(url, install_yt_dlp=install_yt_dlp, parent=self)
        self._worker = worker
        worker.status_changed.connect(lambda msg: self._set_status(msg))
        worker.succeeded.connect(self._on_download_succeeded)
        worker.failed.connect(self._on_download_failed)
        worker.finished.connect(self._on_worker_finished)
        worker.start()

    def _on_download_succeeded(self, downloaded_path: object) -> None:
        path = Path(downloaded_path) if downloaded_path else None
        if path is None or not path.exists():
            self._set_status(
                self.tr("Download completed but the video file is missing."), error=True
            )
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("YouTube Download"),
                self.tr("Download completed but the video file is missing."),
            )
            return
        self.downloaded_path = path
        self._set_status(self.tr("Download complete."))
        self.accept()

    def _on_download_failed(self, error_text: str) -> None:
        self._set_status(error_text, error=True)
        QtWidgets.QMessageBox.critical(
            self,
            self.tr("YouTube Download"),
            self.tr("Failed to download the video:\n%s") % error_text,
        )

    def _on_worker_finished(self) -> None:
        set_widget_busy_cursor(self, False)
        if self.ok_button is not None:
            self.ok_button.setEnabled(True)
        self.url_edit.setEnabled(True)
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        worker = self._worker
        self._worker = None
        if worker is not None:
            for sig_name in ("status_changed", "succeeded", "failed", "finished"):
                sig = getattr(worker, sig_name, None)
                if sig is not None:
                    with contextlib.suppress(Exception):
                        sig.disconnect()
            if worker.isRunning():
                if not worker.wait(1000):
                    worker.setParent(None)
                    _RETIRING_YOUTUBE_WORKERS.append(worker)

                    def _drop(w: QtCore.QThread = worker) -> None:
                        with contextlib.suppress(ValueError):
                            _RETIRING_YOUTUBE_WORKERS.remove(w)
                        with contextlib.suppress(Exception):
                            w.deleteLater()

                    with contextlib.suppress(Exception):
                        worker.finished.connect(_drop)
        set_widget_busy_cursor(self, False)
        super().closeEvent(event)
