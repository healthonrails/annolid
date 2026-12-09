"""Controller for BORIS import/export, timestamp saving, and synchronized multi-camera/audio dock."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from qtpy import QtWidgets
from qtpy.QtCore import Qt

from annolid.utils.logger import logger

__all__ = ["BorisSyncController"]


class BorisSyncController:
    """Coordinate BORIS project I/O, timestamp exports, and synchronized media/audio streams."""

    def __init__(self, window: Any) -> None:
        self._window = window

    def _tr(self, text: str) -> str:
        tr_fn = getattr(self._window, "tr", None)
        return str(tr_fn(text)) if callable(tr_fn) else text

    def _parent_widget(self) -> QtWidgets.QWidget | None:
        return self._window if isinstance(self._window, QtWidgets.QWidget) else None

    def _win_method(self, name: str, fallback: Any) -> Any:
        fn = getattr(self._window, name, None)
        return fn if callable(fn) else fallback

    def _show_status_message(self, message: str, timeout_ms: int = 4000) -> None:
        status_bar_fn = getattr(self._window, "statusBar", None)
        if not callable(status_bar_fn):
            return
        try:
            bar = status_bar_fn()
            if bar is not None:
                bar.showMessage(message, timeout_ms)
        except (AttributeError, RuntimeError, TypeError):
            logger.debug("Failed showing BORIS status bar message", exc_info=True)

    def _estimate_time(self, frame_number: int) -> Optional[float]:
        win = self._window
        fn = getattr(win, "_estimate_recording_time", None)
        if callable(fn):
            return fn(frame_number)
        fps = getattr(win, "fps", None)
        if fps and fps > 0:
            return frame_number / float(fps)
        return frame_number / 29.97 if frame_number is not None else None

    def save_timestamp_list(self) -> None:
        win = self._window
        behavior_controller = getattr(win, "behavior_controller", None)
        if behavior_controller is None:
            QtWidgets.QMessageBox.information(
                self._parent_widget(),
                self._tr("Save / Export Behavior Events"),
                self._tr("No behavior events are available to export."),
            )
            return
        default_timestamp_csv_file = (
            str(os.path.dirname(win.filename)) + "_timestamps.csv"
            if getattr(win, "filename", None)
            else "behavior_timestamps.csv"
        )
        filters = (
            "Annolid Behavior CSV (*.csv);;"
            "BORIS Project (*.boris);;"
            "BORIS Tabular Events CSV (*.tabular.csv);;"
            "BORIS Aggregated Events CSV (*.aggregated.csv);;"
            "BORIS Binary Table CSV (*.binary.csv);;"
            "Behavioral Sequences — Behatrix (*.sequences.txt);;"
            "Praat TextGrid (*.TextGrid);;"
            "SubRip Subtitles (*.srt);;"
            "SDIS Sequential Data — GSEQ (*.sds)"
        )
        file_path, selected_filter = QtWidgets.QFileDialog.getSaveFileName(
            self._parent_widget(),
            "Save / Export Behavior Events",
            default_timestamp_csv_file,
            filters,
        )
        if not file_path:
            return

        detailed = behavior_controller.export_detailed_rows(
            timestamp_fallback=lambda evt: self._estimate_time(evt.frame)
        )
        out_path = Path(file_path)
        from annolid.behavior.boris_io import (
            BorisObservation,
            write_annolid_events_csv,
            write_behavioral_sequences,
            write_boris_aggregated_csv,
            write_boris_binary_table_csv,
            write_boris_project,
            write_boris_tabular_csv,
            write_events_srt,
            write_praat_textgrid,
            write_sdis,
        )
        from annolid.behavior.event_utils import parse_event_mapping_rows
        from annolid.domain import default_behavior_spec

        parsed_rows = parse_event_mapping_rows(detailed)
        schema = getattr(win, "project_schema", None) or default_behavior_spec()
        media_str = str(getattr(win, "video_file", "") or "")
        obs_id = Path(media_str).stem if media_str else out_path.stem

        bin_s = 1.0
        if (
            str(out_path).lower().endswith(".binary.csv")
            or "Binary Table" in selected_filter
        ):
            bin_s, ok = QtWidgets.QInputDialog.getDouble(
                self._parent_widget(),
                self._tr("BORIS Binary Table"),
                self._tr("Time bin width (seconds):"),
                1.0,
                0.01,
                3600.0,
                2,
            )
            if not ok:
                return

        by_player: dict[str, tuple[str, ...]] = {}
        media_offsets: dict[str, float] = {}
        ext_specs: tuple[Any, ...] = ()
        is_boris_project = (
            out_path.suffix.lower() == ".boris" or "BORIS Project" in selected_filter
        )
        if is_boris_project:
            if out_path.suffix.lower() != ".boris":
                out_path = out_path.with_suffix(".boris")
            sync_w = getattr(win, "boris_sync_widget", None)
            if sync_w is not None and hasattr(sync_w, "export_boris_media_and_plots"):
                by_player, media_offsets, ext_specs = (
                    sync_w.export_boris_media_and_plots(media_str or None)
                )
            else:
                by_player = {"1": (media_str,)} if media_str else {}
        elif (
            out_path.suffix.lower() == ".textgrid"
            or "Praat TextGrid" in selected_filter
        ):
            if out_path.suffix.lower() != ".textgrid":
                out_path = out_path.with_suffix(".TextGrid")
        elif out_path.suffix.lower() == ".srt" or "SubRip Subtitles" in selected_filter:
            if out_path.suffix.lower() != ".srt":
                out_path = out_path.with_suffix(".srt")
        elif out_path.suffix.lower() == ".sds" or "SDIS" in selected_filter:
            if out_path.suffix.lower() != ".sds":
                out_path = out_path.with_suffix(".sds")

        fps_val = float(win.fps) if getattr(win, "fps", None) else None

        def _write_export() -> Path:
            if is_boris_project:
                all_media = tuple(
                    p for paths in by_player.values() for p in paths if p
                ) or ((media_str,) if media_str else ())
                obs = BorisObservation(
                    observation_id=obs_id,
                    events=tuple(parsed_rows),
                    media_files=all_media,
                    fps=fps_val,
                    media_by_player=by_player,
                    media_offsets=media_offsets,
                    external_data=ext_specs,
                )
                write_boris_project(
                    out_path, schema, observations=[obs], project_name=obs_id
                )
            elif (
                str(out_path).lower().endswith(".tabular.csv")
                or "Tabular" in selected_filter
            ):
                write_boris_tabular_csv(
                    parsed_rows,
                    out_path,
                    observation_id=obs_id,
                    media_file=media_str,
                    schema=schema,
                )
            elif (
                str(out_path).lower().endswith(".aggregated.csv")
                or "Aggregated" in selected_filter
            ):
                write_boris_aggregated_csv(
                    parsed_rows,
                    out_path,
                    observation_id=obs_id,
                    media_file=media_str,
                    schema=schema,
                )
            elif (
                str(out_path).lower().endswith(".binary.csv")
                or "Binary Table" in selected_filter
            ):
                write_boris_binary_table_csv(parsed_rows, out_path, time_bin_s=bin_s)
            elif (
                str(out_path).lower().endswith(".sequences.txt")
                or "Behavioral Sequences" in selected_filter
            ):
                write_behavioral_sequences(parsed_rows, out_path, observation_id=obs_id)
            elif (
                out_path.suffix.lower() == ".textgrid"
                or "Praat TextGrid" in selected_filter
            ):
                write_praat_textgrid(parsed_rows, out_path)
            elif (
                out_path.suffix.lower() == ".srt"
                or "SubRip Subtitles" in selected_filter
            ):
                write_events_srt(parsed_rows, out_path)
            elif out_path.suffix.lower() == ".sds" or "SDIS" in selected_filter:
                write_sdis(parsed_rows, out_path, observation_id=obs_id)
            else:
                write_annolid_events_csv(parsed_rows, out_path)
            return out_path

        ensure_mgr = getattr(win, "ensure_background_task_manager", None)
        if callable(ensure_mgr):
            manager = ensure_mgr()
            show_dock = getattr(win, "show_background_tasks_dock", None)
            if callable(show_dock):
                show_dock()

            def _worker(cancel_event, report_progress) -> dict[str, Any]:
                if cancel_event.is_set():
                    return {"cancelled": True}
                report_progress(25, f"Exporting {out_path.name}...")
                written = _write_export()
                report_progress(100, f"Saved {written.name}")
                return {"output_path": str(written)}

            manager.submit(
                f"Behavior Export ({out_path.name})",
                _worker,
                category="export",
                output_path=out_path,
                on_result=lambda _res: self._show_status_message(
                    f"Behavior events saved to {out_path}", 6000
                ),
                on_error=lambda err: self._show_status_message(
                    f"Behavior export failed: {err}", 8000
                ),
            )
            return

        _write_export()
        QtWidgets.QMessageBox.information(
            self._parent_widget(),
            "Events Saved",
            f"Behavior events saved to:\n{out_path}",
        )

    def import_boris_dialog(self) -> None:
        """Import a .boris project or BORIS CSV/TSV event table into Annolid."""
        win = self._window
        path_str, _ = QtWidgets.QFileDialog.getOpenFileName(
            self._parent_widget(),
            self._tr("Import BORIS Project or Events"),
            str(Path(win.video_file).parent)
            if getattr(win, "video_file", None)
            else "",
            self._tr(
                "BORIS & Event Files (*.boris *.csv *.tsv *.TextGrid *.json);;BORIS Project (*.boris);;CSV / TSV (*.csv *.tsv);;Praat TextGrid (*.TextGrid)"
            ),
        )
        if not path_str:
            return
        resolved = Path(path_str)
        if resolved.suffix.lower() in {".csv", ".tsv", ".textgrid"}:
            load_behavior = getattr(win, "_load_behavior", None)
            if callable(load_behavior):
                load_behavior(str(resolved))
            self._show_status_message(
                self._tr("Loaded behavior events from %s") % resolved.name, 4000
            )
            return

        from annolid.behavior.boris_io import import_boris_project

        try:
            imported = import_boris_project(resolved)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self._parent_widget(),
                self._tr("BORIS Import Error"),
                self._tr("Failed to import BORIS project:\n%s") % exc,
            )
            return

        win.project_schema = imported.schema
        if hasattr(win, "_refresh_behavior_catalog_views"):
            win._refresh_behavior_catalog_views()
        if hasattr(win, "save_behavior_catalog"):
            win.save_behavior_catalog()

        if imported.observations:
            chosen_obs = imported.observations[0]
            if len(imported.observations) > 1:
                obs_ids = [o.observation_id for o in imported.observations]
                choice, ok = QtWidgets.QInputDialog.getItem(
                    self._parent_widget(),
                    self._tr("Select BORIS Observation"),
                    self._tr("Load events from observation:"),
                    obs_ids,
                    0,
                    False,
                )
                if not ok:
                    return
                chosen_obs = next(
                    (o for o in imported.observations if o.observation_id == choice),
                    imported.observations[0],
                )
            fps = (
                win.fps
                if getattr(win, "fps", None) and win.fps > 0
                else (chosen_obs.fps or 29.97)
            )
            behavior_controller = getattr(win, "behavior_controller", None)
            if behavior_controller is not None:
                behavior_controller.load_events_from_rows(
                    chosen_obs.events,
                    time_to_frame=lambda t: int(round(float(t) * float(fps))),
                )
                if getattr(win, "seekbar", None) is not None:
                    behavior_controller.attach_slider(win.seekbar)
            if hasattr(win, "_refresh_behavior_log"):
                win._refresh_behavior_log()
            refresh_badges = getattr(win, "_refresh_ethogram_active_badges", None)
            if callable(refresh_badges):
                refresh_badges()
            refresh_overlay = getattr(win, "_refresh_behavior_overlay", None)
            if callable(refresh_overlay):
                refresh_overlay()
            self._win_method(
                "_apply_boris_observation_sync_assets",
                self.apply_boris_observation_sync_assets,
            )(chosen_obs, resolved.parent)

        self._show_status_message(
            self._tr("Imported BORIS project '%s' (%d behaviors, %d observations)")
            % (
                imported.project_name,
                len(imported.schema.behaviors),
                len(imported.observations),
            ),
            5000,
        )

    def export_boris_dialog(self) -> None:
        """Export current schema and active session events to .boris or BORIS CSV."""
        self._win_method("saveTimestampList", self.save_timestamp_list)()

    def open_boris_sync_dock(self) -> Any:
        """Open (lazily creating) the synchronized secondary cameras & external data streams dock."""
        from annolid.behavior.time_budget import extract_behavior_intervals
        from annolid.gui.widgets.boris_sync_dock import BorisSyncWidget

        win = self._window
        dock = getattr(win, "boris_sync_dock", None)
        if dock is None:
            dock = QtWidgets.QDockWidget(
                self._tr("Synchronized Cameras & Data Streams"),
                self._parent_widget(),
            )
            dock.setObjectName("BorisSyncDock")
            dock.setAllowedAreas(
                Qt.BottomDockWidgetArea
                | Qt.RightDockWidgetArea
                | Qt.LeftDockWidgetArea
                | Qt.TopDockWidgetArea
            )
            sync_widget = BorisSyncWidget(dock)

            def _intervals_provider():
                ctrl = getattr(win, "behavior_controller", None)
                if ctrl is None or getattr(ctrl, "events_count", 0) == 0:
                    return ()
                rows = ctrl.export_detailed_rows(
                    timestamp_fallback=lambda evt: self._estimate_time(evt.frame)
                )
                ivs, _ = extract_behavior_intervals(rows)
                return ivs

            sync_widget.set_intervals_provider(_intervals_provider)
            sync_widget.timeJumpRequested.connect(
                self._win_method(
                    "_jump_to_time_from_sync_widget",
                    self.jump_to_time_from_sync_widget,
                )
            )
            sync_widget.audioMixChanged.connect(
                self._win_method(
                    "_on_boris_audio_mix_changed",
                    self.on_boris_audio_mix_changed,
                )
            )
            dock.setWidget(sync_widget)
            if hasattr(win, "addDockWidget"):
                win.addDockWidget(Qt.BottomDockWidgetArea, dock)
            win.boris_sync_dock = dock
            win.boris_sync_widget = sync_widget

            canvas = getattr(win, "canvas", None)
            if canvas is not None:
                epipolar_cb = self._win_method(
                    "_update_epipolar_guides_from_canvas",
                    self.update_epipolar_guides_from_canvas,
                )
                if hasattr(canvas, "selectionChanged"):
                    canvas.selectionChanged.connect(epipolar_cb)
                if hasattr(canvas, "newShape"):
                    canvas.newShape.connect(epipolar_cb)

        dock.show()
        dock.raise_()
        self._win_method(
            "_sync_boris_media_and_streams", self.sync_boris_media_and_streams
        )()
        return dock

    def update_epipolar_guides_from_canvas(self, *_args: object) -> None:
        """Project active canvas keypoint/shape centroid onto synced multi-camera epipolar lines."""
        win = self._window
        sync_widget = getattr(win, "boris_sync_widget", None)
        if sync_widget is None or getattr(sync_widget, "_multicam_calib", None) is None:
            return
        canvas = getattr(win, "canvas", None)
        if canvas is None:
            return
        selected = list(getattr(canvas, "selectedShapes", None) or ())
        if not selected:
            shapes = list(getattr(canvas, "shapes", None) or ())
            if shapes:
                selected = [shapes[-1]]
        if not selected:
            sync_widget.clear_epipolar_overlays()
            return
        shape = selected[-1]
        pts = list(getattr(shape, "points", None) or ())
        if not pts:
            sync_widget.clear_epipolar_overlays()
            return
        xs = [float(p.x()) for p in pts]
        ys = [float(p.y()) for p in pts]
        cx = sum(xs) / float(len(xs))
        cy = sum(ys) / float(len(ys))
        lbl = str(getattr(shape, "label", "") or "")
        sync_widget.project_epipolar_from_primary((cx, cy), label=lbl)

    def on_boris_audio_mix_changed(self) -> None:
        win = self._window
        if bool(getattr(win, "isPlaying", False)):
            self._win_method(
                "_play_synchronized_video_audio",
                self.play_synchronized_video_audio,
            )(getattr(win, "frame_number", 0))
            if hasattr(win, "_anchor_playback_clock"):
                win._anchor_playback_clock(getattr(win, "frame_number", 0))

    def play_synchronized_video_audio(
        self, start_frame: Optional[int] = None, *, ensure_ready: bool = False
    ) -> None:
        from annolid.utils.audio_playback import play_audio_buffer, stop_audio_playback

        win = self._window
        frame_idx = (
            int(start_frame)
            if start_frame is not None
            else int(getattr(win, "frame_number", 0) or 0)
        )
        sync_w = getattr(win, "boris_sync_widget", None)
        base_speed = max(0.05, float(getattr(win, "_playback_speed", 1.0) or 1.0))
        step = max(1, int(getattr(win, "step_size", 1) or 1))
        effective_speed = base_speed * float(step)
        if step > 1 and effective_speed > 4.0:
            # Fast-forward frame stepping (>4x) outpaces intelligible audio; mute
            # cleanly instead of playing wildly out-of-sync 1x sound.
            stop_audio_playback()
            return

        active_loader_fn = getattr(win, "_active_audio_loader", None)
        primary_loader = (
            active_loader_fn(ensure_ready=ensure_ready)
            if callable(active_loader_fn)
            else None
        )

        use_mix = (sync_w is not None and sync_w.custom_audio_mix_active()) or abs(
            effective_speed - 1.0
        ) > 1e-6
        if not use_mix:
            if primary_loader is not None:
                primary_loader.play(start_frame=frame_idx)
            return

        primary_buf = getattr(primary_loader, "_buffer", None)
        t_start = self._estimate_time(frame_idx) or 0.0
        if sync_w is not None:
            mixed, sr = sync_w.build_mixed_audio(
                primary_buf,
                float(t_start),
                playback_speed=effective_speed,
            )
        elif primary_buf is not None:
            from annolid.core.media.audio import (
                AudioTrackMixSpec,
                mix_synchronized_audio_buffers,
            )

            mixed, sr = mix_synchronized_audio_buffers(
                [AudioTrackMixSpec(buffer=primary_buf)],
                primary_start_sec=float(t_start),
                playback_speed=effective_speed,
            )
        else:
            return

        if mixed.size == 0:
            stop_audio_playback()
            return
        play_audio_buffer(mixed, sr, blocking=False)

    def stop_synchronized_video_audio(self) -> None:
        from annolid.utils.audio_playback import stop_audio_playback

        active_loader_fn = getattr(self._window, "_active_audio_loader", None)
        loader = active_loader_fn() if callable(active_loader_fn) else None
        if loader is not None:
            loader.stop()
        else:
            stop_audio_playback()

    def jump_to_time_from_sync_widget(self, time_s: float) -> None:
        win = self._window
        if (
            getattr(win, "seekbar", None) is None
            or getattr(win, "num_frames", None) is None
        ):
            sync_w = getattr(win, "boris_sync_widget", None)
            if sync_w is not None:
                sync_w.sync_to_time(float(time_s), immediate=True)
            return
        fps = float(getattr(win, "fps", 0.0) or 29.97)
        target_frame = max(
            0, min(int(round(float(time_s) * fps)), int(win.num_frames) - 1)
        )
        jump_fn = getattr(win, "_jump_to_frame_from_log", None)
        if callable(jump_fn):
            jump_fn(target_frame)

    def sync_boris_media_and_streams(self, frame_number: Optional[int] = None) -> None:
        win = self._window
        sync_w = getattr(win, "boris_sync_widget", None)
        if sync_w is None:
            return
        dock = getattr(win, "boris_sync_dock", None)
        if dock is not None and not dock.isVisible():
            return
        frame = (
            int(frame_number)
            if frame_number is not None
            else int(getattr(win, "frame_number", 0) or 0)
        )
        t_sec = self._estimate_time(frame)
        if t_sec is not None:
            sync_w.sync_to_time(float(t_sec))

    def apply_boris_observation_sync_assets(
        self, obs: Any, base_dir: Optional[Path] = None
    ) -> None:
        win = self._window
        secondary_players = {
            pk: paths
            for pk, paths in (getattr(obs, "media_by_player", None) or {}).items()
            if str(pk) != "1" and paths
        }
        ext_specs = tuple(getattr(obs, "external_data", None) or ())
        if not secondary_players and not ext_specs:
            return

        self._win_method("open_boris_sync_dock", self.open_boris_sync_dock)()
        sync_w = getattr(win, "boris_sync_widget", None)
        if sync_w is None:
            return

        sync_w.clear_secondary_videos()
        sync_w.clear_external_streams()

        media_offsets = getattr(obs, "media_offsets", None) or {}
        for pk, paths in sorted(secondary_players.items(), key=lambda kv: str(kv[0])):
            raw_p = Path(paths[0]).expanduser()
            candidates = [raw_p]
            if not raw_p.is_absolute() and base_dir is not None:
                candidates.insert(0, Path(base_dir).resolve() / raw_p)
                candidates.append(Path(base_dir).resolve() / raw_p.name)
            resolved_vid = next((c for c in candidates if c.is_file()), None)
            if resolved_vid is None:
                logger.warning(
                    "Secondary BORIS media for player #%s not found on disk: %s",
                    pk,
                    paths[0],
                )
                continue
            off = float(media_offsets.get(pk, media_offsets.get(paths[0], 0.0)) or 0.0)
            try:
                sync_w.add_secondary_video(
                    resolved_vid, player_id=str(pk), offset_s=off
                )
            except Exception as exc:
                logger.warning(
                    "Failed opening secondary BORIS media '%s': %s",
                    resolved_vid.name,
                    exc,
                )

        for spec in ext_specs:
            try:
                sync_w.add_external_stream(spec, base_dir=base_dir)
            except Exception as exc:
                logger.warning(
                    "Failed loading BORIS external data stream '%s': %s",
                    spec.file_path,
                    exc,
                )
        self._win_method(
            "_sync_boris_media_and_streams", self.sync_boris_media_and_streams
        )()
