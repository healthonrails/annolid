"""Thin window mixin delegating SAM3/SAM3D/depth proxy actions to DepthSamProxyController."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
from qtpy import QtCore

from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.depth_sam_proxy_controller import DepthSamProxyController


def _controller_for(host: object) -> DepthSamProxyController:
    return resolve_window_controller(
        host,
        mixin_cls=DepthSamProxyMixin,
        prop_name="depth_sam_proxy_controller",
        cache_attr="_depth_sam_proxy_controller",
        factory=DepthSamProxyController,
    )


class DepthSamProxyMixin:
    """Thin proxy methods delegating SAM3D/depth actions to managers."""

    @property
    def depth_sam_proxy_controller(self) -> DepthSamProxyController:
        return _controller_for(self)

    def _default_sam3_obj_id_from_selection(self) -> int:
        return _controller_for(self).default_sam3_obj_id_from_selection()

    def close_sam3_session(self) -> None:
        _controller_for(self).close_sam3_session()

    def reset_sam3_session(self) -> None:
        _controller_for(self).reset_sam3_session()

    def remove_sam3_object(self) -> None:
        _controller_for(self).remove_sam3_object()

    def _handle_sam3d_finished(self, result, *, worker_thread: QtCore.QThread):
        _controller_for(self).handle_sam3d_finished(result, worker_thread=worker_thread)

    def configure_sam3d_settings(self):
        _controller_for(self).configure_sam3d_settings()

    def run_video_depth_anything(self):
        _controller_for(self).run_video_depth_anything()

    def configure_video_depth_settings(self):
        _controller_for(self).configure_video_depth_settings()

    def toggleDepthOverlayVisible(self, checked=None):
        _controller_for(self).toggle_depth_overlay_visible(checked)

    def _handle_depth_preview(self, payload: object) -> None:
        _controller_for(self).handle_depth_preview(payload)

    def _set_depth_preview_frame(self, frame_index: int) -> None:
        _controller_for(self).set_depth_preview_frame(frame_index)

    def _depth_ndjson_path(self) -> Optional[Path]:
        return _controller_for(self).depth_ndjson_path()

    def _load_depth_ndjson_records(self) -> None:
        _controller_for(self).load_depth_ndjson_records()

    def _build_depth_overlay(
        self, frame_rgb: np.ndarray, depth_map: np.ndarray
    ) -> np.ndarray:
        return _controller_for(self).build_depth_overlay(frame_rgb, depth_map)

    def _restore_canvas_frame(self) -> None:
        _controller_for(self).restore_canvas_frame()

    def _load_depth_overlay_from_json(
        self, json_path: Path, frame_rgb: Optional[np.ndarray]
    ) -> Optional[np.ndarray]:
        return None

    def _load_depth_overlay_from_record(
        self, record: Dict[str, object], frame_rgb: Optional[np.ndarray]
    ) -> Optional[np.ndarray]:
        return _controller_for(self).load_depth_overlay_from_record(record, frame_rgb)

    def _current_frame_rgb(self) -> Optional[np.ndarray]:
        return _controller_for(self).current_frame_rgb()

    def _update_depth_overlay_for_frame(
        self, frame_number: int, frame_rgb: Optional[np.ndarray] = None
    ) -> None:
        _controller_for(self).update_depth_overlay_for_frame(frame_number, frame_rgb)

    def _handle_video_depth_finished(
        self,
        result,
        *,
        output_dir: str,
        worker_thread: QtCore.QThread,
    ) -> None:
        _controller_for(self).handle_video_depth_finished(
            result, output_dir=output_dir, worker_thread=worker_thread
        )
