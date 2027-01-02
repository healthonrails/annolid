"""Shared Qt base class for background GUI training managers."""

from __future__ import annotations

import atexit
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional
import weakref

import yaml
from qtpy import QtCore, QtWidgets

from annolid.gui.qt_threads import GuiThreadBridge, retire_thread
from annolid.utils.logger import logger


def _cleanup_weak_manager(ref: "weakref.ReferenceType[BaseTrainingManager]") -> None:
    manager = ref()
    if manager is not None:
        try:
            manager.cleanup()
        except Exception:
            logger.debug(
                "Training manager cleanup failed during atexit",
                exc_info=True,
            )


class BaseTrainingManager(QtCore.QObject):
    """Shared lifecycle, temp-config, and start-notification plumbing for GUI training managers."""

    training_started = QtCore.Signal(object)
    training_finished = QtCore.Signal(object)

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(parent=window)
        self._window = window
        self._temp_configs: List[Path] = []
        self._job_bridges: Dict[int, GuiThreadBridge] = {}
        self._training_running = False
        self._active_run_dir: Optional[Path] = None
        self._start_dialog: Optional[QtWidgets.QMessageBox] = None
        self._atexit_ref = weakref.ref(self)
        atexit.register(_cleanup_weak_manager, self._atexit_ref)

    def is_running(self) -> bool:
        return self._training_running

    def active_run_dir(self) -> Optional[Path]:
        return self._active_run_dir

    def cleanup(self) -> None:
        self._close_start_notification()
        self._cleanup_temp_configs()

    def _stop_thread(self, thread: Optional[QtCore.QThread], label: str) -> None:
        """Attempt cooperative thread shutdown without self-waiting or terminating."""
        if thread is None:
            return
        if not retire_thread(thread, wait_ms=2000):
            logger.warning(
                "%s still draining in background; anchored until finished.", label
            )

    def _show_start_notification(
        self,
        *,
        backend_label: str,
        run_dir: Optional[Path] = None,
    ) -> None:
        self._close_start_notification()
        dialog = QtWidgets.QMessageBox(self._window)
        dialog.setIcon(QtWidgets.QMessageBox.Information)
        dialog.setWindowTitle("Training Started")
        body = (
            f"{backend_label} training has started in the background.\n"
            "You can continue working; a notification will appear when training finishes."
        )
        if run_dir is not None:
            body += f"\n\nRun directory:\n{run_dir}"
        dialog.setText(body)
        dialog.setStandardButtons(QtWidgets.QMessageBox.Ok)
        dialog.setModal(False)
        dialog.finished.connect(lambda _=None: self._clear_start_dialog())
        dialog.open()
        self._start_dialog = dialog

    def _close_start_notification(self) -> None:
        dialog = self._start_dialog
        if dialog is None:
            return
        # Clear immediately to avoid races with the dialog's finished() handler.
        self._start_dialog = None
        try:
            if dialog.isVisible():
                dialog.close()
            dialog.deleteLater()
        except (RuntimeError, AttributeError) as exc:
            logger.debug("Could not close start notification dialog: %s", exc)

    def _clear_start_dialog(self) -> None:
        self._start_dialog = None

    def _write_temp_config(self, data_cfg: Dict[str, Any], config_path: Path) -> str:
        prefix = f"{config_path.stem}_resolved_"
        try:
            fd, temp_path = tempfile.mkstemp(
                prefix=prefix,
                suffix=".yaml",
                dir=str(config_path.parent),
            )
        except OSError:
            # Fall back to system temp dir if the dataset lives on a read-only mount.
            fd, temp_path = tempfile.mkstemp(
                prefix=prefix,
                suffix=".yaml",
            )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                yaml.safe_dump(data_cfg, handle, sort_keys=False)
        except Exception:
            try:
                os.close(fd)
            except OSError as exc:
                logger.debug("Could not close temp config fd after error: %s", exc)
            Path(temp_path).unlink(missing_ok=True)
            raise
        resolved_path = Path(temp_path).expanduser().resolve()
        self._temp_configs.append(resolved_path)
        return str(resolved_path)

    def _release_temp_config(self, path_str: str) -> None:
        if not path_str:
            return
        raw_obj = Path(path_str)
        try:
            resolved_obj = raw_obj.expanduser().resolve()
        except OSError:
            resolved_obj = raw_obj
        matched_obj: Optional[Path] = None
        for tracked in list(self._temp_configs):
            try:
                tracked_res = tracked.expanduser().resolve()
            except OSError:
                tracked_res = tracked
            if tracked == raw_obj or tracked_res == resolved_obj:
                self._temp_configs.remove(tracked)
                matched_obj = tracked_res
                break
        if matched_obj is None:
            # Never delete user-provided configs here. Only manager-created
            # temp configs tracked in _temp_configs should be removed.
            return
        try:
            matched_obj.unlink()
        except FileNotFoundError:
            return
        except OSError as exc:
            logger.debug("Could not remove temporary config %s: %s", matched_obj, exc)

    def _cleanup_temp_configs(self) -> None:
        while self._temp_configs:
            temp_path = self._temp_configs.pop()
            try:
                temp_path.unlink()
            except FileNotFoundError:
                continue
            except OSError as exc:
                logger.debug("Could not remove temporary config %s: %s", temp_path, exc)


__all__ = ["BaseTrainingManager"]
