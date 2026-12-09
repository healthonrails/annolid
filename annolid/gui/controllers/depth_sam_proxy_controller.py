"""Controller for SAM3, SAM3D, and Video Depth Anything window proxy actions."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from qtpy import QtCore, QtWidgets

logger = logging.getLogger(__name__)


class DepthSamProxyController:
    """Coordinate SAM3 session controls, SAM3D settings, and depth overlay proxies."""

    def __init__(self, window: Any) -> None:
        self._window = window

    def _tr(self, text: str) -> str:
        tr_fn = getattr(self._window, "tr", None)
        return str(tr_fn(text)) if callable(tr_fn) else text

    def _parent_widget(self) -> QtWidgets.QWidget | None:
        return self._window if isinstance(self._window, QtWidgets.QWidget) else None

    def _ensure_manager(self, attr_name: str, ensure_method: str) -> Any:
        manager = getattr(self._window, attr_name, None)
        if manager is None and hasattr(self._window, ensure_method):
            try:
                manager = getattr(self._window, ensure_method)()
            except Exception:
                logger.debug(
                    "Failed lazily initializing %s via %s",
                    attr_name,
                    ensure_method,
                    exc_info=True,
                )
                manager = None
        return manager

    def default_sam3_obj_id_from_selection(self) -> int:
        default_obj_id = 1
        canvas = getattr(self._window, "canvas", None)
        selected = (
            getattr(canvas, "selectedShapes", None) if canvas is not None else None
        )
        if selected:
            shape = selected[0]
            gid = getattr(shape, "group_id", None)
            try:
                gid_int = int(gid)
                if gid_int > 0:
                    return gid_int
            except (TypeError, ValueError):
                logger.debug(
                    "Ignoring non-integer SAM3 group_id %r when inferring object ID",
                    gid,
                )
            try:
                label = str(getattr(shape, "label", "") or "").strip()
                if label:
                    session = getattr(
                        getattr(self._window, "sam3_manager", None),
                        "sam3_session",
                        None,
                    )
                    id_to_labels = (
                        getattr(session, "id_to_labels", {})
                        if session is not None
                        else {}
                    )
                    for obj_id, mapped_label in dict(id_to_labels or {}).items():
                        if str(mapped_label) == label:
                            mapped_id = int(obj_id)
                            if mapped_id > 0:
                                return mapped_id
            except (TypeError, ValueError, AttributeError, RuntimeError):
                logger.debug(
                    "Failed to resolve SAM3 object ID from selected shape label",
                    exc_info=True,
                )
        return default_obj_id

    def close_sam3_session(self) -> None:
        manager = getattr(self._window, "sam3_manager", None)
        if manager is None:
            return
        if bool(
            getattr(self._window, "_prediction_session_is_active", lambda: False)()
        ):
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("SAM3 Session Busy"),
                self._tr("Stop active prediction before closing SAM3 session."),
            )
            return
        had_session = bool(getattr(manager, "sam3_session", None))
        manager.close_session()
        if had_session:
            QtWidgets.QMessageBox.information(
                self._parent_widget(),
                self._tr("SAM3 Session"),
                self._tr("SAM3 session has been closed."),
            )
        else:
            QtWidgets.QMessageBox.information(
                self._parent_widget(),
                self._tr("SAM3 Session"),
                self._tr("No active SAM3 session to close."),
            )

    def reset_sam3_session(self) -> None:
        manager = getattr(self._window, "sam3_manager", None)
        if manager is None:
            return
        if bool(
            getattr(self._window, "_prediction_session_is_active", lambda: False)()
        ):
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("SAM3 Session Busy"),
                self._tr("Stop active prediction before resetting SAM3 session."),
            )
            return
        ok = manager.reset_active_session()
        if ok:
            QtWidgets.QMessageBox.information(
                self._parent_widget(),
                self._tr("SAM3 Session"),
                self._tr("SAM3 session state has been reset."),
            )
        else:
            QtWidgets.QMessageBox.information(
                self._parent_widget(),
                self._tr("SAM3 Session"),
                self._tr("No active SAM3 session to reset."),
            )

    def remove_sam3_object(self) -> None:
        manager = getattr(self._window, "sam3_manager", None)
        if manager is None:
            return
        if bool(
            getattr(self._window, "_prediction_session_is_active", lambda: False)()
        ):
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("SAM3 Session Busy"),
                self._tr("Stop active prediction before removing a SAM3 object."),
            )
            return
        obj_id, accepted = QtWidgets.QInputDialog.getInt(
            self._parent_widget(),
            self._tr("Remove SAM3 Object"),
            self._tr("Object ID to remove:"),
            int(self.default_sam3_obj_id_from_selection()),
            1,
            10_000,
            1,
        )
        if not accepted:
            return
        frame_idx = max(int(getattr(self._window, "frame_number", 0) or 0), 0)
        ok = manager.remove_object_from_active_session(
            obj_id=obj_id, frame_idx=frame_idx
        )
        if not ok:
            QtWidgets.QMessageBox.information(
                self._parent_widget(),
                self._tr("SAM3 Session"),
                self._tr("No active SAM3 session/object available to remove."),
            )
            return
        try:
            self._window.loadPredictShapes(
                frame_idx, getattr(self._window, "filename", None)
            )
            self._window.canvas.update()
        except (RuntimeError, AttributeError, TypeError, ValueError, OSError):
            logger.debug(
                "Failed to refresh predicted shapes after removing SAM3 object %s",
                obj_id,
                exc_info=True,
            )
        QtWidgets.QMessageBox.information(
            self._parent_widget(),
            self._tr("SAM3 Session"),
            self._tr("Removed SAM3 object ID %s at frame %s.")
            % (int(obj_id), int(frame_idx)),
        )

    def handle_sam3d_finished(
        self, result: Any, *, worker_thread: QtCore.QThread
    ) -> None:
        manager = getattr(self._window, "sam3d_manager", None)
        if manager is not None:
            manager._handle_sam3d_finished(result, worker_thread=worker_thread)

    def configure_sam3d_settings(self) -> None:
        manager = self._ensure_manager("sam3d_manager", "ensure_sam3d_manager")
        if manager is not None:
            manager.configure_sam3d_settings()

    def run_video_depth_anything(self) -> None:
        manager = self._ensure_manager("depth_manager", "ensure_depth_manager")
        if manager is not None:
            manager.run_video_depth_anything()

    def configure_video_depth_settings(self) -> None:
        manager = self._ensure_manager("depth_manager", "ensure_depth_manager")
        if manager is not None:
            manager.configure_video_depth_settings()

    def toggle_depth_overlay_visible(self, checked: Optional[bool] = None) -> None:
        manager = self._ensure_manager("depth_manager", "ensure_depth_manager")
        if manager is None:
            return
        target = (
            (not manager.is_overlay_visible()) if checked is None else bool(checked)
        )
        manager.set_overlay_visible(target)

    def handle_depth_preview(self, payload: object) -> None:
        manager = getattr(self._window, "depth_manager", None)
        if manager is not None:
            manager._handle_depth_preview(payload)

    def set_depth_preview_frame(self, frame_index: int) -> None:
        manager = getattr(self._window, "depth_manager", None)
        if manager is not None:
            manager._set_depth_preview_frame(frame_index)

    def depth_ndjson_path(self) -> Optional[Path]:
        manager = getattr(self._window, "depth_manager", None)
        if manager is not None:
            return manager._depth_ndjson_path()
        return None

    def load_depth_ndjson_records(self) -> None:
        manager = getattr(self._window, "depth_manager", None)
        if manager is not None:
            manager.load_depth_ndjson_records()

    def build_depth_overlay(
        self, frame_rgb: np.ndarray, depth_map: np.ndarray
    ) -> np.ndarray:
        manager = getattr(self._window, "depth_manager", None)
        if manager is not None:
            return manager._build_depth_overlay(frame_rgb, depth_map)
        return depth_map

    def restore_canvas_frame(self) -> None:
        manager = getattr(self._window, "depth_manager", None)
        if manager is not None:
            manager._restore_canvas_frame()

    def load_depth_overlay_from_record(
        self, record: Dict[str, object], frame_rgb: Optional[np.ndarray]
    ) -> Optional[np.ndarray]:
        manager = getattr(self._window, "depth_manager", None)
        if manager is not None:
            return manager._load_depth_overlay_from_record(record, frame_rgb)
        return None

    def current_frame_rgb(self) -> Optional[np.ndarray]:
        manager = getattr(self._window, "depth_manager", None)
        if manager is not None:
            return manager._current_frame_rgb()
        return None

    def update_depth_overlay_for_frame(
        self, frame_number: int, frame_rgb: Optional[np.ndarray] = None
    ) -> None:
        manager = getattr(self._window, "depth_manager", None)
        if manager is not None:
            manager.update_overlay_for_frame(frame_number, frame_rgb)

    def handle_video_depth_finished(
        self,
        result: Any,
        *,
        output_dir: str,
        worker_thread: QtCore.QThread,
    ) -> None:
        manager = getattr(self._window, "depth_manager", None)
        if manager is not None:
            manager._handle_video_depth_finished(
                result, output_dir=output_dir, worker_thread=worker_thread
            )


__all__ = ["DepthSamProxyController"]
