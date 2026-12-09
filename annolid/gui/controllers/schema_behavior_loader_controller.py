"""Controller for project/pose schema configuration and behavior/DLC CSV loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

from annolid.annotation.pose_schema import (
    PoseSchema,
    find_pose_schema_in_dir,
)
from annolid.domain import (
    DEFAULT_SCHEMA_FILENAME,
    default_behavior_spec,
    load_behavior_spec,
    validate_behavior_spec,
)
from annolid.utils.logger import logger

__all__ = ["SchemaBehaviorLoaderController"]


class SchemaBehaviorLoaderController:
    """Coordinate project schema, pose schema, behavior log, and DLC table loading."""

    def __init__(self, window: Any) -> None:
        self._window = window

    def configure_project_schema_for_video(self, video_path: str) -> None:
        """Load optional project schema metadata located near the video."""
        win = self._window
        schema, schema_path = load_behavior_spec(video_path=Path(video_path))
        if schema_path is not None:
            for warning in validate_behavior_spec(schema):
                logger.warning("Schema warning (%s): %s", schema_path.name, warning)
            win.project_schema_path = schema_path
        else:
            win.project_schema_path = (
                Path(video_path).with_suffix("") / DEFAULT_SCHEMA_FILENAME
            )
            logger.debug(
                "No project schema found near %s; using default configuration.",
                video_path,
            )
            schema = default_behavior_spec()
        win.project_schema = schema
        behavior_controller = getattr(win, "behavior_controller", None)
        if behavior_controller is not None:
            behavior_controller.configure_from_schema(schema)
        populate_controls = getattr(
            win, "_populate_behavior_controls_from_schema", None
        )
        if callable(populate_controls):
            populate_controls(schema)
        sync_flags = getattr(win, "_sync_behavior_flags_from_schema", None)
        if callable(sync_flags):
            sync_flags(schema)
        update_modifiers = getattr(win, "_update_modifier_controls_for_behavior", None)
        if callable(update_modifiers):
            update_modifiers(getattr(win, "event_type", None))
        configure_pose = getattr(win, "_configure_pose_schema_from_project", None)
        if callable(configure_pose):
            configure_pose()
        else:
            self.configure_pose_schema_from_project()

    def apply_loaded_pose_schema(
        self,
        schema: PoseSchema | None,
        schema_path: str | None = None,
        *,
        replace_order: bool = False,
    ) -> None:
        """Apply a resolved ``PoseSchema`` to window state, canvas, and sequencer."""
        win = self._window
        win._pose_schema = schema
        win._pose_schema_path = str(schema_path) if schema_path else None
        try:
            canvas = getattr(win, "canvas", None)
            if canvas is not None and hasattr(canvas, "setPoseSchema"):
                canvas.setPoseSchema(win._pose_schema)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            logger.debug("Failed to apply pose schema to canvas", exc_info=True)
        try:
            widget = getattr(win, "keypoint_sequence_widget", None)
            if widget is not None:
                widget.set_pose_schema(
                    win._pose_schema,
                    win._pose_schema_path,
                    replace_order=bool(
                        replace_order
                        and schema is not None
                        and bool(getattr(schema, "keypoints", None))
                    ),
                )
        except (AttributeError, RuntimeError, TypeError, ValueError):
            logger.debug(
                "Failed to apply pose schema to keypoint sequence widget",
                exc_info=True,
            )

    def auto_load_pose_schema_from_dir(
        self,
        directory: str | Path | None,
        *,
        overwrite: bool = False,
        search_parent: bool = False,
    ) -> bool:
        """Auto-discover and load ``pose_schema.{json,yaml,yml}`` from ``directory``."""
        win = self._window
        if not directory:
            return False
        if not overwrite and getattr(win, "_pose_schema", None) is not None:
            return False
        candidate = find_pose_schema_in_dir(directory, search_parent=search_parent)
        if candidate is None:
            return False
        try:
            loaded = PoseSchema.load(candidate)
        except Exception as exc:
            logger.debug("Skipping invalid pose schema %s: %s", candidate, exc)
            return False
        apply_fn = getattr(win, "_apply_loaded_pose_schema", None)
        if callable(apply_fn):
            apply_fn(loaded, str(candidate), replace_order=bool(overwrite))
        else:
            self.apply_loaded_pose_schema(
                loaded, str(candidate), replace_order=bool(overwrite)
            )
        return True

    def configure_pose_schema_from_project(self) -> None:
        """Resolve a ``PoseSchema`` from project metadata or nearby directories."""
        win = self._window
        schema = getattr(win, "project_schema", None)
        resolved_schema: PoseSchema | None = None
        resolved_path: str | None = None

        if schema is not None:
            embedded = getattr(schema, "pose_schema", None)
            schema_path_value = getattr(schema, "pose_schema_path", None)
            if embedded and isinstance(embedded, dict):
                try:
                    resolved_schema = PoseSchema.from_dict(embedded)
                except Exception:
                    resolved_schema = None

            if schema_path_value:
                try:
                    p = Path(schema_path_value).expanduser()
                    project_schema_path = getattr(win, "project_schema_path", None)
                    if not p.is_absolute() and project_schema_path:
                        p = Path(project_schema_path).parent / p
                    resolved_path = str(p)
                    if resolved_schema is None and p.is_file():
                        try:
                            resolved_schema = PoseSchema.load(p)
                        except Exception as exc:
                            logger.warning(
                                "Failed to load pose schema from %s: %s", p, exc
                            )
                except Exception:
                    resolved_path = str(schema_path_value)

        # Fallback: auto-discover pose_schema.{json,yaml,yml} near the active video/results folder.
        if resolved_schema is None:
            search_dirs: list[Path] = []
            for attr in ("video_results_folder", "annotation_dir"):
                folder = getattr(win, attr, None)
                if folder:
                    search_dirs.append(Path(folder))
            if getattr(win, "project_schema_path", None):
                search_dirs.append(Path(win.project_schema_path).parent)
            if getattr(win, "video_file", None):
                search_dirs.append(Path(win.video_file).parent)
            for folder in search_dirs:
                found = find_pose_schema_in_dir(folder)
                if found is not None:
                    try:
                        resolved_schema = PoseSchema.load(found)
                        resolved_path = str(found)
                        break
                    except Exception as exc:
                        logger.debug("Skipping invalid pose schema %s: %s", found, exc)

        apply_fn = getattr(win, "_apply_loaded_pose_schema", None)
        if callable(apply_fn):
            apply_fn(resolved_schema, resolved_path)
        else:
            self.apply_loaded_pose_schema(resolved_schema, resolved_path)

    def load_behavior(self, behavior_csv_file: str, *, persist: bool = True) -> None:
        """Load behavior events from Annolid CSV, BORIS CSV/TSV, or .boris project."""
        from annolid.behavior.boris_io import import_boris_project
        from annolid.behavior.event_utils import ParsedEventRow, read_parsed_event_rows

        win = self._window
        source_path = Path(behavior_csv_file)
        win_fps = getattr(win, "fps", None)
        fps = win_fps if win_fps and win_fps > 0 else 29.97
        load_dlc = getattr(win, "_load_deeplabcut_table", self.load_deeplabcut_table)

        if source_path.suffix.lower() in (".h5", ".hdf", ".hdf5"):
            if not load_dlc(behavior_csv_file):
                logger.debug(
                    "Skipped loading '%s' because it is not a supported DeepLabCut HDF5 export.",
                    source_path.name,
                )
            return

        if source_path.suffix.lower() == ".boris":
            try:
                imported = import_boris_project(source_path)
            except Exception as exc:
                logger.warning(
                    "Failed to import BORIS project '%s': %s",
                    source_path.name,
                    exc,
                )
                return
            win.project_schema = imported.schema
            behavior_controller = getattr(win, "behavior_controller", None)
            if behavior_controller is not None:
                behavior_controller.configure_from_schema(imported.schema)
            populate_controls = getattr(
                win, "_populate_behavior_controls_from_schema", None
            )
            if callable(populate_controls):
                populate_controls(imported.schema)
            sync_flags = getattr(win, "_sync_behavior_flags_from_schema", None)
            if callable(sync_flags):
                sync_flags(imported.schema)
            valid_rows: List[ParsedEventRow] = []
            if imported.observations:
                obs = imported.observations[0]
                if obs.fps and obs.fps > 0 and not (win_fps and win_fps > 0):
                    fps = float(obs.fps)
                valid_rows = [
                    r for r in obs.events if r.recording_time is not None and r.behavior
                ]
                apply_sync = getattr(win, "_apply_boris_observation_sync_assets", None)
                if callable(apply_sync):
                    apply_sync(obs, source_path.parent)
        else:
            try:
                parsed_rows = read_parsed_event_rows(source_path)
            except ValueError:
                if not load_dlc(behavior_csv_file):
                    logger.debug(
                        "Skipped loading '%s' because it is neither a behavior log nor a DeepLabCut export.",
                        source_path.name,
                    )
                return

            valid_rows = []
            for row in parsed_rows:
                if row.recording_time is None:
                    logger.warning(
                        "Failed to convert timestamp '%s' for behavior '%s'.",
                        row.raw_recording_time,
                        row.behavior,
                    )
                    continue
                if not row.behavior:
                    continue
                valid_rows.append(row)

        def time_to_frame(time_value: float) -> int:
            return int(round(time_value * fps))

        behavior_controller = getattr(win, "behavior_controller", None)
        if behavior_controller is not None:
            try:
                behavior_controller.load_events_from_rows(
                    valid_rows,
                    time_to_frame=time_to_frame,
                    persist=bool(persist),
                )
            except TypeError:
                behavior_controller.load_events_from_rows(
                    valid_rows,
                    time_to_frame=time_to_frame,
                )
            if getattr(win, "seekbar", None) is not None:
                behavior_controller.attach_slider(win.seekbar)
            fps_for_log = win_fps if win_fps and win_fps > 0 else fps
            if getattr(win, "behavior_log_widget", None) is not None:
                win.behavior_log_widget.set_events(
                    list(behavior_controller.iter_events()),
                    fps=fps_for_log,
                )
            current = dict(getattr(win, "pinned_flags", None) or {})
            for behavior in behavior_controller.behavior_names:
                current[str(behavior)] = False
            load_flags = getattr(win, "loadFlags", None)
            if callable(load_flags):
                load_flags(current)
        refresh_badges = getattr(win, "_refresh_ethogram_active_badges", None)
        if callable(refresh_badges):
            refresh_badges()
        refresh_overlay = getattr(win, "_refresh_behavior_overlay", None)
        if callable(refresh_overlay):
            refresh_overlay()

    def clear_deeplabcut_table(self) -> None:
        win = self._window
        win._df_deeplabcut = None
        win._df_deeplabcut_columns = None
        win._df_deeplabcut_scorer = None
        win._df_deeplabcut_bodyparts = None
        win._df_deeplabcut_animal_ids = None
        win._df_deeplabcut_multi_animal = False

    def load_deeplabcut_table(self, behavior_csv_file: str) -> bool:
        """Load DeepLabCut / Lightning Pose tracking results (3- or 4-level CSV or H5)."""
        win = self._window
        clear_dlc = getattr(win, "_clear_deeplabcut_table", self.clear_deeplabcut_table)
        try:
            import pandas as pd
        except ImportError:
            logger.warning(
                "Skipping %s: 'pandas' is required for DeepLabCut multi-index "
                "DataFrame loading.",
                Path(behavior_csv_file).name,
            )
            clear_dlc()
            return False

        try:
            from annolid.annotation.pose_interop.deeplabcut import parse_dlc_table

            table = parse_dlc_table(behavior_csv_file, for_training=False)
        except Exception as exc:
            logger.debug(
                "Skipping %s: not a DeepLabCut multi-index table (%s).",
                Path(behavior_csv_file).name,
                exc,
            )
            clear_dlc()
            return False

        df_dlc = table.df
        index_numeric = pd.to_numeric(df_dlc.index, errors="coerce")
        if index_numeric.isna().any():
            logger.debug(
                "DeepLabCut table %s has non-numeric frame index; using positional indices.",
                Path(behavior_csv_file).name,
            )
            df_dlc = df_dlc.reset_index(drop=True)
        else:
            df_dlc.index = index_numeric.astype(int)

        win._df_deeplabcut = df_dlc
        win._df_deeplabcut_columns = df_dlc.columns
        win._df_deeplabcut_scorer = table.scorer
        win._df_deeplabcut_bodyparts = list(table.bodyparts)
        win._df_deeplabcut_animal_ids = (
            list(table.individuals) if table.multi_animal else [None]
        )
        win._df_deeplabcut_multi_animal = bool(table.multi_animal)
        if getattr(win, "_pose_schema", None) is None:
            source_dir = Path(behavior_csv_file).expanduser().parent
            auto_load_pose = getattr(
                win,
                "_auto_load_pose_schema_from_dir",
                self.auto_load_pose_schema_from_dir,
            )
            if not auto_load_pose(source_dir, overwrite=False, search_parent=True):
                try:
                    from annolid.annotation.pose_interop.deeplabcut import (
                        discover_dlc_config_near,
                    )

                    cfg = discover_dlc_config_near(behavior_csv_file)
                    keypoints = list(
                        (cfg.bodyparts if cfg and cfg.bodyparts else None)
                        or table.bodyparts
                        or ()
                    )
                    if keypoints:
                        edges = (
                            list(cfg.skeleton)
                            if (cfg and cfg.skeleton)
                            else PoseSchema.infer_edges(keypoints, preset="auto")
                        )
                        instances = (
                            list(table.individuals)
                            if table.multi_animal
                            else (
                                list(cfg.individuals) if cfg and cfg.individuals else []
                            )
                        )
                        dlc_schema = PoseSchema(
                            keypoints=keypoints,
                            edges=edges,
                            symmetry_pairs=PoseSchema.infer_symmetry_pairs(keypoints),
                            instances=instances,
                        )
                        apply_pose = getattr(
                            win,
                            "_apply_loaded_pose_schema",
                            self.apply_loaded_pose_schema,
                        )
                        apply_pose(dlc_schema, None)
                except Exception as exc:
                    logger.debug(
                        "Unable to infer PoseSchema from DeepLabCut overlay %s: %s",
                        behavior_csv_file,
                        exc,
                    )
        return True
