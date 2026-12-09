"""Thin window mixin delegating schema and behavior/DLC loading to SchemaBehaviorLoaderController."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.schema_behavior_loader_controller import (
    SchemaBehaviorLoaderController,
)

if TYPE_CHECKING:
    from annolid.annotation.pose_schema import PoseSchema


def _controller_for(host: Any) -> SchemaBehaviorLoaderController:
    return resolve_window_controller(
        host,
        mixin_cls=SchemaBehaviorLoaderMixin,
        prop_name="schema_behavior_loader_controller",
        cache_attr="_schema_behavior_loader_controller",
        factory=SchemaBehaviorLoaderController,
    )


class SchemaBehaviorLoaderMixin:
    """Project-schema and behavior/deeplabcut CSV loading helpers."""

    @property
    def schema_behavior_loader_controller(self) -> SchemaBehaviorLoaderController:
        return _controller_for(self)

    def _configure_project_schema_for_video(self, video_path: str) -> None:
        """Load optional project schema metadata located near the video."""
        _controller_for(self).configure_project_schema_for_video(video_path)

    def _apply_loaded_pose_schema(
        self,
        schema: PoseSchema | None,
        schema_path: str | None = None,
        *,
        replace_order: bool = False,
    ) -> None:
        """Apply a resolved ``PoseSchema`` to window state, canvas, and sequencer."""
        _controller_for(self).apply_loaded_pose_schema(
            schema,
            schema_path,
            replace_order=replace_order,
        )

    def _auto_load_pose_schema_from_dir(
        self,
        directory: str | Path | None,
        *,
        overwrite: bool = False,
        search_parent: bool = False,
    ) -> bool:
        """Auto-discover and load ``pose_schema.{json,yaml,yml}`` from ``directory``."""
        return _controller_for(self).auto_load_pose_schema_from_dir(
            directory,
            overwrite=overwrite,
            search_parent=search_parent,
        )

    def _configure_pose_schema_from_project(self) -> None:
        _controller_for(self).configure_pose_schema_from_project()

    def _load_behavior(self, behavior_csv_file: str, *, persist: bool = True) -> None:
        """Load behavior events from Annolid CSV, BORIS CSV/TSV, or .boris project."""
        _controller_for(self).load_behavior(
            behavior_csv_file,
            persist=persist,
        )

    def _clear_deeplabcut_table(self) -> None:
        _controller_for(self).clear_deeplabcut_table()

    def _load_deeplabcut_table(self, behavior_csv_file: str) -> bool:
        """Load DeepLabCut / Lightning Pose tracking results (3- or 4-level CSV or H5)."""
        return _controller_for(self).load_deeplabcut_table(behavior_csv_file)
