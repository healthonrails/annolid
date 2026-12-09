"""Controller for active-video tracking segments, device resolution, and UI state."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional

from annolid.jobs.tracking_jobs import TrackingSegment
from annolid.utils.logger import logger


class TrackingSegmentController:
    """Manage tracking segment sidecar persistence, device selection, and UI gating."""

    def __init__(self, window: Any) -> None:
        self._window = window

    @staticmethod
    def sidecar_path_for(video_file: str | Path) -> Path:
        video_path = Path(video_file)
        return video_path.with_suffix(video_path.suffix + ".segments.json")

    def save_segments_for_active_video(self) -> Optional[Path]:
        video_file = getattr(self._window, "video_file", None)
        if not video_file or not hasattr(
            self._window, "_current_video_defined_segments"
        ):
            return None
        segments = getattr(self._window, "_current_video_defined_segments", []) or []
        segments_as_dicts = [segment.to_dict() for segment in segments]
        sidecar_path = self.sidecar_path_for(video_file)
        try:
            from annolid.utils.atomic_io import atomic_write_json

            atomic_write_json(sidecar_path, segments_as_dicts, indent=2)
            logger.info("Saved %s segments to %s", len(segments_as_dicts), sidecar_path)
            return sidecar_path
        except Exception as exc:
            logger.error("Failed to save segments to %s: %s", sidecar_path, exc)
            return None

    def load_segments_for_active_video(self) -> List[TrackingSegment]:
        self._window._current_video_defined_segments = []
        video_file = getattr(self._window, "video_file", None)
        fps = getattr(self._window, "fps", None)
        if not video_file or not fps:
            return []

        sidecar_path = self.sidecar_path_for(video_file)
        if sidecar_path.exists():
            try:
                with open(sidecar_path, "r", encoding="utf-8") as handle:
                    segment_dicts = json.load(handle)
                if not isinstance(segment_dicts, list):
                    logger.warning(
                        "Ignoring malformed segments sidecar %s: expected list, got %s",
                        sidecar_path,
                        type(segment_dicts).__name__,
                    )
                    segment_dicts = []
                loaded_segments: List[TrackingSegment] = []
                for segment_dict in segment_dicts:
                    if not isinstance(segment_dict, dict):
                        logger.warning(
                            "Skipping non-dict tracking segment entry in %s: %r",
                            sidecar_path,
                            segment_dict,
                        )
                        continue
                    try:
                        entry = dict(segment_dict)
                        entry["video_path"] = str(video_file)
                        entry["fps"] = fps
                        loaded_segments.append(TrackingSegment.from_dict(entry))
                    except Exception as exc:
                        logger.error(
                            "Error creating TrackingSegment from dict %s: %s",
                            segment_dict,
                            exc,
                        )
                self._window._current_video_defined_segments = loaded_segments
                logger.info(
                    "Loaded %s segments from %s",
                    len(loaded_segments),
                    sidecar_path,
                )
            except Exception as exc:
                logger.error("Failed to load segments from %s: %s", sidecar_path, exc)

        caption_widget = getattr(self._window, "caption_widget", None)
        if caption_widget is not None:
            caption_widget.set_video_segments(
                self._window._current_video_defined_segments
            )
        return list(self._window._current_video_defined_segments)

    def get_tracking_device(self) -> Any:
        try:
            import torch
        except ImportError:
            torch = None
        config = getattr(self._window, "config", None) or {}
        if config.get("use_cpu_only", False) or torch is None:
            return "cpu" if torch is None else torch.device("cpu")
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def set_tracking_ui_state(self, is_tracking: bool) -> None:
        video_file = getattr(self._window, "video_file", None)
        segment_editor_action = getattr(
            self._window, "open_segment_editor_action", None
        )
        if segment_editor_action is not None:
            segment_editor_action.setEnabled(not is_tracking and bool(video_file))
        actions = getattr(self._window, "actions", None)
        if actions is not None:
            if hasattr(actions, "open"):
                actions.open.setEnabled(not is_tracking)
            if hasattr(actions, "openDir"):
                actions.openDir.setEnabled(not is_tracking)
            if hasattr(actions, "openVideo"):
                actions.openVideo.setEnabled(not is_tracking)
        video_manager = getattr(self._window, "video_manager_widget", None)
        if video_manager is not None and hasattr(video_manager, "track_all_button"):
            video_manager.track_all_button.setEnabled(not is_tracking)
        logger.info(
            "AnnolidWindow UI state for tracking: %s",
            "ACTIVE" if is_tracking else "IDLE",
        )


__all__ = ["TrackingSegmentController"]
