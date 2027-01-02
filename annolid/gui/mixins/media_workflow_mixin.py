from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Optional

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt

from annolid.data.audios import AudioLoader
from annolid.gui.qt_threads import (
    attach_worker_to_thread,
    retire_thread,
)
from annolid.utils.logger import logger


class MediaWorkflowMixin:
    """Audio, caption, and media dock workflows."""

    def _mount_audio_widget(self, audio_widget) -> None:
        """Attach an AudioWidget into the reusable Audio dock and wire host sync."""
        if self.audio_dock is not None:
            with contextlib.suppress(Exception):
                self.audio_dock.visibilityChanged.disconnect(
                    self._on_audio_dock_visibility_changed
                )
            with contextlib.suppress(Exception):
                self.audio_dock.close()
            with contextlib.suppress(Exception):
                self.audio_dock.deleteLater()
            self.audio_dock = None

        if self.audio_widget is not None and self.audio_widget is not audio_widget:
            with contextlib.suppress(Exception):
                self.audio_widget.close()
        self.audio_widget = audio_widget

        if hasattr(audio_widget, "timeSeekRequested"):
            audio_widget.timeSeekRequested.connect(self._seek_video_from_audio_time)
        if hasattr(audio_widget, "segmentsExportToBehaviorRequested"):
            audio_widget.segmentsExportToBehaviorRequested.connect(
                self._import_audio_segments_to_behavior_timeline
            )
        if hasattr(audio_widget, "externalAudioLoaded"):
            audio_widget.externalAudioLoaded.connect(self._on_external_audio_loaded)

        self.audio_dock = QtWidgets.QDockWidget(self.tr("Audio"), self)
        self.audio_dock.setObjectName("Audio")
        self.audio_dock.setAllowedAreas(
            Qt.BottomDockWidgetArea
            | Qt.TopDockWidgetArea
            | Qt.LeftDockWidgetArea
            | Qt.RightDockWidgetArea
        )
        self.audio_dock.setWidget(self.audio_widget)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.audio_dock)
        self.audio_dock.visibilityChanged.connect(
            self._on_audio_dock_visibility_changed
        )
        self.audio_dock.show()
        self.audio_dock.raise_()
        if hasattr(self, "_apply_fixed_dock_sizes"):
            self._apply_fixed_dock_sizes()

    def openAudio(self):
        from annolid.gui.widgets.audio import AudioWidget

        if not getattr(self, "video_file", None):
            start_dir = getattr(self, "lastOpenDir", None) or str(Path.home())
            audio_widget, audio_filename = AudioWidget.create_from_dialog(
                parent=self,
                start_dir=start_dir,
                caption=self.tr("Annolid - Choose Audio"),
                error_title=self.tr("Audio"),
                error_message=self.tr("Unable to load the selected audio file."),
            )
            if not audio_widget or not audio_filename:
                return

            self.lastOpenDir = str(Path(audio_filename).parent)
            self._release_audio_loader()
            self._mount_audio_widget(audio_widget)
            return

        # Reuse existing dock/widget for the open video so hiding/reopening preserves
        # user segments, zoom level, colormap, and spectrogram settings.
        if self.audio_dock is not None and self.audio_widget is not None:
            self.audio_dock.show()
            self.audio_dock.raise_()
            return

        fps_val = float(getattr(self, "fps", 0.0) or 0.0) or None
        audio_widget = AudioWidget(
            self.video_file,
            audio_loader=self._audio_loader,
            fps=fps_val,
            autoload=False,
        )
        self._mount_audio_widget(audio_widget)

        if self._audio_loader is None:
            pending_path = str(
                getattr(self, "_pending_audio_video_path", "") or ""
            ).strip()
            if pending_path:
                audio_widget.set_loading(True, self.tr("Decoding video audio…"))
                self._ensure_audio_loader_async()
            else:
                audio_widget.status_label.setText(
                    self.tr(
                        "No audio track in video — click 'Open…' for external audio."
                    )
                )
        else:
            cur_frame = int(getattr(self, "frame_number", 0) or 0)
            self._update_audio_playhead(cur_frame)

    def _on_external_audio_loaded(self, audio_path: str, _loader) -> None:
        if audio_path:
            self.lastOpenDir = str(Path(audio_path).parent)
        bar = self.statusBar() if hasattr(self, "statusBar") else None
        if bar is not None:
            bar.showMessage(
                self.tr("Loaded external audio: %s") % Path(audio_path).name, 4000
            )

    def _on_audio_dock_visibility_changed(self, visible: bool) -> None:
        """Pause local AudioWidget preview on hide without destroying video audio state."""
        if visible:
            return
        widget = getattr(self, "audio_widget", None)
        if widget is not None and bool(
            getattr(widget, "_local_playback_active", False)
        ):
            with contextlib.suppress(Exception):
                widget.stop_playback()

    def _cleanup_audio_ui(self) -> None:
        """Close the audio dock/widget and release any associated audio loader."""
        if getattr(self, "_cleaning_audio_ui", False):
            return
        self._cleaning_audio_ui = True
        try:
            if self.audio_widget and getattr(self.audio_widget, "audio_loader", None):
                with contextlib.suppress(Exception):
                    self.audio_widget.audio_loader.stop()
            if self.audio_widget:
                with contextlib.suppress(Exception):
                    self.audio_widget.close()
            self.audio_widget = None
            if self.audio_dock:
                with contextlib.suppress(Exception):
                    self.audio_dock.visibilityChanged.disconnect(
                        self._on_audio_dock_visibility_changed
                    )
                with contextlib.suppress(Exception):
                    self.audio_dock.close()
                with contextlib.suppress(Exception):
                    self.audio_dock.deleteLater()
            self.audio_dock = None
            self._release_audio_loader()
        finally:
            self._cleaning_audio_ui = False

    def _configure_audio_for_video(
        self, video_path: Optional[str], fps: Optional[float], *, eager: bool = True
    ) -> None:
        """Prepare audio playback context for the active video.

        When eager=False, defer expensive decode until playback/audio dock is used.
        """
        self._release_audio_loader(clear_pending=False)

        if not video_path:
            setattr(self, "_pending_audio_video_path", None)
            setattr(self, "_pending_audio_fps", None)
            return

        effective_fps = fps if fps and fps > 0 else 29.97
        setattr(self, "_pending_audio_video_path", str(video_path))
        setattr(self, "_pending_audio_fps", float(effective_fps))
        if not eager:
            return
        try:
            self._audio_loader = AudioLoader(video_path, fps=effective_fps)
            setattr(self, "_pending_audio_video_path", None)
            setattr(self, "_pending_audio_fps", None)
        except Exception as exc:
            logger.debug(
                "Skipping audio playback for %s: %s",
                video_path,
                exc,
            )
            self._audio_loader = None

    def _cancel_audio_loader_job(self) -> None:
        worker = getattr(self, "_audio_loader_worker", None)
        thread = getattr(self, "_audio_loader_thread", None)
        bridge = getattr(self, "_audio_loader_bridge", None)
        setattr(self, "_audio_loader_worker", None)
        setattr(self, "_audio_loader_thread", None)
        setattr(self, "_audio_loader_bridge", None)
        if thread is not None or bridge is not None:
            retire_thread(thread, worker, bridge=bridge, wait_ms=200, delete_later=True)

    def _ensure_audio_loader_async(self) -> None:
        """Start lazy audio decoding without blocking the UI thread."""
        if self._audio_loader is not None:
            return
        pending_video = str(
            getattr(self, "_pending_audio_video_path", "") or ""
        ).strip()
        if not pending_video:
            return
        existing_thread = getattr(self, "_audio_loader_thread", None)
        if existing_thread is not None:
            is_running = False
            try:
                is_running_fn = getattr(existing_thread, "isRunning", None)
                is_running = bool(is_running_fn()) if callable(is_running_fn) else True
            except RuntimeError:
                is_running = False
            if is_running:
                return
            self._cancel_audio_loader_job()
        pending_fps = float(getattr(self, "_pending_audio_fps", 29.97) or 29.97)
        request_token = f"{pending_video}|{pending_fps:.6f}"
        setattr(self, "_pending_audio_request_token", request_token)

        class _AudioLoaderWorker(QtCore.QObject):
            loaded = QtCore.Signal(object, str)
            failed = QtCore.Signal(str, str)

            def __init__(self, path: str, fps_value: float, token: str) -> None:
                super().__init__()
                self._path = path
                self._fps = fps_value
                self._token = token

            @QtCore.Slot()
            def run(self) -> None:
                try:
                    loader = AudioLoader(self._path, fps=self._fps)
                except Exception as exc:
                    self.failed.emit(str(exc), self._token)
                    return
                self.loaded.emit(loader, self._token)

        worker = _AudioLoaderWorker(pending_video, pending_fps, request_token)
        thread, bridge = attach_worker_to_thread(worker, owner=self)
        thread.started.connect(worker.run, QtCore.Qt.QueuedConnection)
        bridge.connect(
            worker.loaded,
            self._on_audio_loader_async_ready,
            arity=2,
        )
        bridge.connect(
            worker.failed,
            self._on_audio_loader_async_failed,
            arity=2,
        )
        worker.loaded.connect(thread.quit, QtCore.Qt.DirectConnection)
        worker.failed.connect(thread.quit, QtCore.Qt.DirectConnection)
        setattr(self, "_audio_loader_worker", worker)
        setattr(self, "_audio_loader_thread", thread)
        setattr(self, "_audio_loader_bridge", bridge)
        thread.start()

    @QtCore.Slot(object, str)
    def _on_audio_loader_async_ready(self, loader, request_token: str) -> None:
        pending_token = str(getattr(self, "_pending_audio_request_token", "") or "")
        self._cancel_audio_loader_job()
        if pending_token != str(request_token):
            with contextlib.suppress(Exception):
                loader.stop()
            return
        self._audio_loader = loader
        setattr(self, "_pending_audio_video_path", None)
        setattr(self, "_pending_audio_fps", None)
        setattr(self, "_pending_audio_request_token", None)
        widget = getattr(self, "audio_widget", None)
        if widget is not None and getattr(widget, "audio_loader", None) is None:
            with contextlib.suppress(Exception):
                widget.set_audio_loader(
                    loader,
                    audio_path=getattr(self, "video_file", None),
                    fps=getattr(self, "fps", None),
                )
            with contextlib.suppress(Exception):
                self._update_audio_playhead(int(getattr(self, "frame_number", 0) or 0))
        if bool(getattr(self, "isPlaying", False)):
            current_frame = int(getattr(self, "frame_number", 0) or 0)
            play_sync = getattr(self, "_play_synchronized_video_audio", None)
            if callable(play_sync):
                try:
                    play_sync(current_frame)
                except Exception:
                    logger.debug(
                        "Failed starting synchronized video audio at frame %s.",
                        current_frame,
                        exc_info=True,
                    )
            else:
                try:
                    self._audio_loader.play(start_frame=current_frame)
                except Exception:
                    logger.debug(
                        "Failed starting video audio playback at frame %s.",
                        current_frame,
                        exc_info=True,
                    )
            if hasattr(self, "_anchor_playback_clock"):
                self._anchor_playback_clock(current_frame)

    @QtCore.Slot(str, str)
    def _on_audio_loader_async_failed(self, message: str, request_token: str) -> None:
        pending_token = str(getattr(self, "_pending_audio_request_token", "") or "")
        self._cancel_audio_loader_job()
        if pending_token != str(request_token):
            return
        logger.debug(
            "Deferred audio loader failed for %s: %s",
            str(getattr(self, "_pending_audio_video_path", "") or ""),
            message,
        )
        setattr(self, "_pending_audio_video_path", None)
        setattr(self, "_pending_audio_fps", None)
        setattr(self, "_pending_audio_request_token", None)
        widget = getattr(self, "audio_widget", None)
        if widget is not None and getattr(widget, "audio_loader", None) is None:
            with contextlib.suppress(Exception):
                widget.set_loading(False)
                widget.status_label.setText(
                    self.tr(
                        "No audio track in video — click 'Open…' for external audio."
                    )
                )

    def _release_audio_loader(self, *, clear_pending: bool = True) -> None:
        """Stop and discard any cached audio loader."""
        self._cancel_audio_loader_job()
        if self._audio_loader is None:
            if clear_pending:
                setattr(self, "_pending_audio_video_path", None)
                setattr(self, "_pending_audio_fps", None)
                setattr(self, "_pending_audio_request_token", None)
            return

        with contextlib.suppress(Exception):
            self._audio_loader.stop()
        self._audio_loader = None
        if clear_pending:
            setattr(self, "_pending_audio_video_path", None)
            setattr(self, "_pending_audio_fps", None)
            setattr(self, "_pending_audio_request_token", None)

    def _active_audio_loader(
        self, *, ensure_ready: bool = False
    ) -> Optional[AudioLoader]:
        """Return the audio loader currently associated with playback."""
        if self.audio_widget and self.audio_widget.audio_loader:
            return self.audio_widget.audio_loader
        if (
            ensure_ready
            and self._audio_loader is None
            and getattr(self, "_pending_audio_video_path", None)
        ):
            self._ensure_audio_loader_async()
        return self._audio_loader

    def _update_audio_playhead(self, frame_number: int) -> None:
        """Align cached audio playback position and AudioWidget playhead with ``frame_number``."""
        audio_loader = self._active_audio_loader()
        if audio_loader:
            set_playhead = getattr(audio_loader, "set_playhead_frame", None)
            if callable(set_playhead):
                try:
                    set_playhead(frame_number)
                except Exception as exc:
                    logger.debug(
                        "Failed to align audio playhead for frame %s: %s",
                        frame_number,
                        exc,
                    )
            else:
                frame_to_sample = getattr(audio_loader, "_frame_to_sample_index", None)
                if callable(frame_to_sample) and hasattr(
                    audio_loader, "_playhead_sample"
                ):
                    try:
                        audio_loader._playhead_sample = frame_to_sample(frame_number)
                    except Exception as exc:
                        logger.debug(
                            "Failed fallback audio playhead update for frame %s: %s",
                            frame_number,
                            exc,
                        )

        widget = getattr(self, "audio_widget", None)
        set_widget_time = getattr(widget, "set_playhead_time", None)
        if callable(set_widget_time):
            fps_val = float(
                getattr(self, "fps", 0.0)
                or (getattr(audio_loader, "fps", 0.0) if audio_loader else 0.0)
                or 0.0
            )
            if fps_val > 0.0:
                with contextlib.suppress(Exception):
                    set_widget_time(max(0.0, float(frame_number) / fps_val))

    def _seek_video_from_audio_time(self, time_s: float) -> None:
        """Jump the main video frame when the user clicks to seek inside AudioWidget."""
        num_frames = getattr(self, "num_frames", None)
        if num_frames is None or int(num_frames) <= 0:
            return
        fps_val = float(getattr(self, "fps", 0.0) or 29.97)
        if fps_val <= 0.0:
            fps_val = 29.97
        target_frame = max(
            0, min(int(round(max(0.0, float(time_s)) * fps_val)), int(num_frames) - 1)
        )
        jump_fn = getattr(self, "_jump_to_frame_from_log", None)
        if callable(jump_fn) and getattr(self, "seekbar", None) is not None:
            jump_fn(target_frame)
            return
        set_frame = getattr(self, "set_frame_number", None)
        if callable(set_frame):
            set_frame(target_frame)

    def _import_audio_segments_to_behavior_timeline(self, segments: list) -> None:
        """Convert AudioWidget labeled/detected segments into BehaviorController intervals."""
        if not segments:
            return
        ctrl = getattr(self, "behavior_controller", None)
        if ctrl is None or not hasattr(ctrl, "create_interval"):
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Audio Timeline Sync"),
                self.tr(
                    "Open a video project to send audio segments to the Behavior Timeline."
                ),
            )
            return

        fps_val = float(getattr(self, "fps", 0.0) or 0.0)
        if fps_val <= 0.0:
            loader = self._active_audio_loader()
            fps_val = float(getattr(loader, "fps", 0.0) or 29.97) if loader else 29.97
        num_frames = getattr(self, "num_frames", None)
        max_frame = int(num_frames) - 1 if num_frames and int(num_frames) > 0 else None

        subject_fn = getattr(self, "_current_subject_name", None)
        subject = subject_fn() if callable(subject_fn) else None

        def _ts_provider(frame_idx: int) -> Optional[float]:
            return float(frame_idx) / fps_val if fps_val > 0.0 else None

        added = 0
        for seg in segments:
            start_s = float(getattr(seg, "start_s", 0.0))
            end_s = float(getattr(seg, "end_s", start_s))
            label = (
                str(getattr(seg, "label", "") or "vocalization").strip()
                or "vocalization"
            )
            start_f = max(0, int(round(start_s * fps_val)))
            end_f = max(start_f, int(round(end_s * fps_val)))
            if max_frame is not None:
                start_f = min(start_f, max_frame)
                end_f = min(end_f, max_frame)

            comment_parts = []
            notes = str(getattr(seg, "notes", "") or "").strip()
            if notes:
                comment_parts.append(notes)
            metrics = getattr(seg, "metrics", None)
            if metrics is not None:
                comment_parts.append(
                    f"audio: {metrics.dominant_freq_hz:.0f}Hz, {metrics.rms_dbfs:.1f}dBFS"
                )
            comment = "; ".join(comment_parts) if comment_parts else None

            ctrl.create_interval(
                behavior=label,
                start_frame=start_f,
                end_frame=end_f,
                subject=subject,
                category="Audio",
                comment=comment,
                timestamp_provider=_ts_provider,
            )
            added += 1

        refresh_log = getattr(self, "_refresh_behavior_log", None)
        if callable(refresh_log):
            with contextlib.suppress(Exception):
                refresh_log()
        if getattr(self, "seekbar", None) is not None:
            with contextlib.suppress(Exception):
                self.seekbar.setTickMarks()
        bar = self.statusBar() if hasattr(self, "statusBar") else None
        if bar is not None:
            bar.showMessage(
                self.tr("Added %d audio segment(s) to the Behavior Timeline.") % added,
                4000,
            )

    def openCaption(self):
        from annolid.gui.widgets.caption import CaptionWidget

        dock = getattr(self, "caption_dock", None)
        widget = getattr(self, "caption_widget", None)
        if dock is None or widget is None:
            self.caption_dock = QtWidgets.QDockWidget(self.tr("Caption"), self)
            self.caption_dock.setObjectName("Caption")
            self.caption_widget = CaptionWidget()
            self.caption_dock.setWidget(self.caption_widget)
            self.addDockWidget(Qt.BottomDockWidgetArea, self.caption_dock)
            self._apply_fixed_dock_sizes()

            self.caption_widget.charInserted.connect(self.setDirty)
            self.caption_widget.charDeleted.connect(self.setDirty)
            self.caption_widget.captionChanged.connect(self.canvas.setCaption)
            self.caption_widget.imageGenerated.connect(self.display_generated_image)

            dock = self.caption_dock
            widget = self.caption_widget

        if dock is not None:
            dock.show()
            dock.raise_()

        if widget is None:
            return

        widget.set_canvas(self.canvas)
        widget.set_host_window(self)
        widget.set_default_visual_share_mode(attach_canvas=True, attach_window=False)

        if self.filename:
            widget.set_image_path(self.filename)

        # Hydrate video context once (avoid redundant sidecar/frame extraction work).
        has_video_meta = bool(
            getattr(self, "video_file", None)
            and getattr(self, "fps", None)
            and getattr(self, "num_frames", None)
        )
        if has_video_meta or getattr(self, "video_loader", None) is not None:
            widget.set_video_context(
                getattr(self, "video_file", None),
                getattr(self, "fps", None),
                getattr(self, "num_frames", None),
            )
            try:
                widget.set_video_segments(
                    getattr(self, "_current_video_defined_segments", [])
                )
            except (AttributeError, RuntimeError, TypeError, ValueError):
                logger.debug(
                    "Failed to sync video segments into caption widget",
                    exc_info=True,
                )
            if getattr(widget, "behavior_widget", None) is not None:
                try:
                    widget.behavior_widget.set_current_frame(
                        getattr(self, "frame_number", None)
                    )
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    logger.debug(
                        "Failed to sync current frame into caption behavior widget",
                        exc_info=True,
                    )

        # Sync any already-loaded caption for the active image/frame into the widget.
        existing_caption = ""
        label_file = getattr(self, "labelFile", None)
        if label_file is not None and hasattr(label_file, "get_caption"):
            try:
                existing_caption = str(label_file.get_caption() or "")
            except Exception:
                existing_caption = ""
        if not existing_caption and hasattr(self.canvas, "getCaption"):
            try:
                existing_caption = str(self.canvas.getCaption() or "")
            except Exception:
                existing_caption = ""
        if existing_caption and not widget.get_caption():
            widget.set_caption(existing_caption)

    def _load_data_in_caption_widget(self, video_file: Optional[str]) -> None:
        """Synchronize video context and timeline captions into an open CaptionWidget."""
        widget = getattr(self, "caption_widget", None)
        if widget is None or not video_file:
            return
        try:
            widget.set_video_context(
                video_file,
                getattr(self, "fps", None),
                getattr(self, "num_frames", None),
            )
            widget.set_video_segments(
                getattr(self, "_current_video_defined_segments", [])
            )
            behavior_widget = getattr(widget, "behavior_widget", None)
            if behavior_widget is not None:
                behavior_widget.set_current_frame(getattr(self, "frame_number", None))
            self._apply_timeline_caption_if_available(
                getattr(self, "frame_number", None), only_if_empty=True
            )
        except Exception:
            logger.debug(
                "Failed synchronizing video context in caption widget for %s.",
                video_file,
                exc_info=True,
            )

    def open_mini_cpm_chat_dock(self) -> None:
        """Open the dedicated AI chat dock preconfigured for MiniCPM-o."""
        manager = getattr(self, "ai_chat_manager", None)
        if manager is None and hasattr(self, "ensure_ai_chat_manager"):
            try:
                manager = self.ensure_ai_chat_manager()
            except Exception:
                manager = None
        if manager is None:
            self.openCaption()
            widget = getattr(self, "caption_widget", None)
            if widget is None:
                return
            widget.set_provider_and_model("ollama", "MiniCPM-o-4_5-gguf")
            widget.set_default_visual_share_mode(
                attach_canvas=True, attach_window=False
            )
            widget.prompt_text_edit.setPlaceholderText(
                "Ask MiniCPM-o about this canvas/window snapshot..."
            )
            return

        manager.show_chat_dock(provider="ollama", model="MiniCPM-o-4_5-gguf")
        widget = getattr(manager, "ai_chat_widget", None)
        if widget is not None:
            widget.prompt_text_edit.setPlaceholderText(
                "Ask MiniCPM-o about this canvas/window snapshot..."
            )

    def open_ai_chat_dock(self) -> None:
        """Backward-compatible alias for opening the Annolid Bot dock."""
        self.open_annolid_bot_dock()

    def open_annolid_bot_dock(self) -> None:
        """Open the dedicated right-side Annolid Bot dock."""
        manager = getattr(self, "ai_chat_manager", None)
        if manager is None and hasattr(self, "ensure_ai_chat_manager"):
            try:
                manager = self.ensure_ai_chat_manager()
            except Exception:
                manager = None
        if manager is not None:
            manager.show_chat_dock()
            widget = getattr(manager, "ai_chat_widget", None)
            if widget is not None:
                widget.prompt_text_edit.setPlaceholderText("Message Annolid Bot…")
            return
        self.openCaption()

    def open_research_paper_dock(self) -> None:
        """Open or raise the PDF/Research Paper dock when available."""
        manager = getattr(self, "pdf_manager", None)
        if manager is None and hasattr(self, "ensure_pdf_manager"):
            try:
                manager = self.ensure_pdf_manager()
            except Exception as exc:
                logger.debug(
                    "Failed initializing PDF manager for research paper dock: %s",
                    exc,
                )
                manager = None
        if manager is not None:
            opened = False
            ensure_reader = getattr(manager, "ensure_pdf_reader_dock", None)
            if callable(ensure_reader):
                ensure_reader()
                opened = True
            pdf_widget_fn = getattr(manager, "pdf_widget", None)
            pdf_widget = pdf_widget_fn() if callable(pdf_widget_fn) else None
            if pdf_widget is not None:
                ensure_controls = getattr(manager, "ensure_pdf_controls_dock", None)
                if callable(ensure_controls):
                    ensure_controls()
                    opened = True
                set_active_view = getattr(self, "_set_active_view", None)
                if callable(set_active_view):
                    set_active_view("pdf")
            if not opened:
                for dock_attr in ("pdf_reader_dock", "pdf_controls_dock"):
                    dock = getattr(manager, dock_attr, None)
                    if dock is not None:
                        dock.show()
                        dock.raise_()
                        opened = True
                        break
            if opened:
                return
        self.open_ai_chat_dock()

    def open_research_paper_swarm(self) -> None:
        """Seed Annolid Bot with a paper-drafting swarm prompt."""
        from annolid.services.paper_writer import build_paper_swarm_prompt

        topic_default = ""
        pdf_state: dict[str, object] = {}
        pdf_manager = getattr(self, "pdf_manager", None)
        if pdf_manager is not None and hasattr(pdf_manager, "get_pdf_state"):
            try:
                pdf_state = dict(pdf_manager.get_pdf_state() or {})
                pdf_path = str(pdf_state.get("path") or "").strip()
                extracted_title = ""
                if pdf_path:
                    try:
                        from annolid.services.pdf_parsing import extract_pdf_title

                        extracted_title = str(extract_pdf_title(pdf_path) or "").strip()
                    except Exception:
                        extracted_title = ""
                topic_default = (
                    extracted_title or str(pdf_state.get("title") or "").strip()
                )
                if topic_default.lower().endswith(".pdf"):
                    topic_default = Path(topic_default).stem
                if extracted_title and not str(pdf_state.get("extracted_title") or ""):
                    pdf_state["extracted_title"] = extracted_title
            except Exception:
                pdf_state = {}
                topic_default = ""

        topic, ok = QtWidgets.QInputDialog.getText(
            self,
            self.tr("Draft Paper with Swarm"),
            self.tr("Research topic:"),
            text=topic_default,
        )
        if not ok:
            return
        topic_text = str(topic or "").strip()
        if not topic_text:
            return

        self.open_annolid_bot_dock()
        manager = getattr(self, "ai_chat_manager", None)
        if manager is None and hasattr(self, "ensure_ai_chat_manager"):
            try:
                manager = self.ensure_ai_chat_manager()
            except Exception:
                manager = None
        widget = getattr(manager, "ai_chat_widget", None) if manager else None
        if widget is None:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Draft Paper with Swarm"),
                self.tr("Annolid Bot is unavailable."),
            )
            return

        prompt = build_paper_swarm_prompt(topic_text, pdf_state=pdf_state)
        widget.bot_set_chat_prompt(prompt)
        widget.bot_send_chat_prompt()

    def _apply_timeline_caption_if_available(
        self,
        frame_number: Optional[int],
        *,
        only_if_empty: bool,
    ) -> bool:
        widget = getattr(self, "caption_widget", None)
        if widget is None:
            return False
        behavior_widget = getattr(widget, "behavior_widget", None)
        if behavior_widget is None:
            return False
        try:
            return bool(
                behavior_widget.apply_timeline_description(
                    frame_number, only_if_empty=only_if_empty
                )
            )
        except Exception:
            return False

    def openFlorence2(self):
        """Open or show the Florence-2 dock widget."""
        from annolid.gui.widgets.florence2_widget import Florence2DockWidget

        dock = getattr(self, "florence_dock", None)
        if dock is None:
            dock = Florence2DockWidget(self)
            dock.destroyed.connect(lambda *_: setattr(self, "florence_dock", None))
            self.addDockWidget(Qt.RightDockWidgetArea, dock)
            self.florence_dock = dock

        if isinstance(dock, Florence2DockWidget):
            dock.show_or_raise()
        else:
            if dock.isHidden():
                dock.show()
            dock.raise_()

    def openImageEditing(
        self,
        _checked: object = False,
        *,
        initial_mode: Optional[str] = None,
        enable_mask_brush: bool = False,
        hide_other_docks: bool = True,
    ):
        """Open or show the DreamLite2 Image Editing dock widget."""
        from annolid.gui.widgets.image_editing_widget import ImageEditingDockWidget

        dock = getattr(self, "image_editing_dock", None)
        if dock is None:
            dock = ImageEditingDockWidget(self)
            dock.destroyed.connect(lambda *_: setattr(self, "image_editing_dock", None))
            self.addDockWidget(Qt.RightDockWidgetArea, dock)
            self.image_editing_dock = dock

        if isinstance(dock, ImageEditingDockWidget):
            dock.show_or_raise(hide_other_docks=hide_other_docks)
            if initial_mode:
                dock.set_mode(initial_mode)
            elif not dock._has_active_canvas_image():
                # Empty canvas: land directly in Create mode so users can generate
                # an image immediately without opening a file first.
                dock.set_mode("text_to_image")
            if enable_mask_brush and dock._has_active_canvas_image():
                dock.set_mask_brush_active(True)
            dock.refresh_canvas_frame_state()
        else:
            if dock.isHidden():
                dock.show()
            dock.raise_()

    # ------------------------------------------------------------------
    # Non-destructive canvas video-frame editing & history
    # ------------------------------------------------------------------
    def get_video_frame_edit_store(self, *, create: bool = False):
        """Return the per-video ``VideoFrameEditStore`` bound to the active video."""
        video_file = getattr(self, "video_file", None)
        if not video_file:
            return None
        results_folder = getattr(self, "video_results_folder", None)
        from annolid.services.video_frame_edits import (
            VideoFrameEditStore,
            default_edit_storage_dir,
        )

        storage_dir = default_edit_storage_dir(
            video_path=video_file,
            video_results_folder=results_folder,
        )
        key = (str(Path(video_file).expanduser()), str(storage_dir))
        cached_key = getattr(self, "_video_frame_edit_store_key", None)
        cached_store = getattr(self, "_video_frame_edit_store", None)
        if cached_store is not None and cached_key == key:
            return cached_store
        if not create and not (storage_dir / "manifest.json").is_file():
            return None
        store = VideoFrameEditStore(storage_dir, video_path=video_file)
        self._video_frame_edit_store_key = key
        self._video_frame_edit_store = store
        return store

    def is_showing_edited_video_frames(self) -> bool:
        return bool(getattr(self, "_show_edited_video_frames", True))

    def set_show_edited_video_frames(self, enabled: bool) -> None:
        self._show_edited_video_frames = bool(enabled)
        self._refresh_current_canvas_frame_display()

    def _active_video_frame_index(self) -> Optional[int]:
        if not getattr(self, "video_file", None):
            return None
        frame_num = getattr(self, "frame_number", None)
        if frame_num is None:
            return None
        try:
            idx = int(frame_num)
        except (TypeError, ValueError):
            return None
        return idx if idx >= 0 else None

    def _current_canvas_frame_source_key(self) -> tuple[str, Optional[int], str]:
        video_file = str(getattr(self, "video_file", None) or "")
        idx = self._active_video_frame_index()
        if video_file and idx is not None:
            return (video_file, idx, "")
        img_path = str(
            getattr(self, "imagePath", None) or getattr(self, "filename", None) or ""
        )
        return (video_file, idx, img_path)

    def _reset_single_image_edit_state(self, *, clear_original: bool = True) -> None:
        self._single_image_edit_undo_stack = []
        self._single_image_edit_redo_stack = []
        self._single_image_active_qimage = None
        self._single_image_is_edited = False
        if clear_original:
            self._original_frame_qimage = None
            self._original_frame_number = None
            self._original_frame_source_key = None
        canvas = getattr(self, "canvas", None)
        if canvas is not None and callable(getattr(canvas, "clearFrameCompare", None)):
            canvas.clearFrameCompare()

    def _sync_canvas_frame_edit_source(self) -> tuple[str, Optional[int], str]:
        key = self._current_canvas_frame_source_key()
        prev_key = getattr(self, "_original_frame_source_key", None)
        if prev_key is not None and prev_key != key:
            self._reset_single_image_edit_state(clear_original=True)
        self._original_frame_source_key = key
        return key

    def has_edited_video_frame(self, frame_index: Optional[int] = None) -> bool:
        if frame_index is None:
            self._sync_canvas_frame_edit_source()
        idx = (
            self._active_video_frame_index()
            if frame_index is None
            else int(frame_index)
        )
        if idx is not None:
            store = self.get_video_frame_edit_store(create=False)
            return bool(store is not None and store.has_edit(idx))
        return bool(getattr(self, "_single_image_is_edited", False))

    def _ensure_original_frame_qimage(self) -> Optional[QtGui.QImage]:
        self._sync_canvas_frame_edit_source()
        idx = self._active_video_frame_index()
        orig = getattr(self, "_original_frame_qimage", None)
        orig_idx = getattr(self, "_original_frame_number", None)
        if (
            isinstance(orig, QtGui.QImage)
            and not orig.isNull()
            and (idx is None or orig_idx == idx)
        ):
            return orig
        current_img = getattr(self, "image", None)
        if isinstance(current_img, QtGui.QImage) and not current_img.isNull():
            copied = current_img.copy()
            self._original_frame_qimage = copied
            self._original_frame_number = idx
            return copied
        canvas = getattr(self, "canvas", None)
        pm = getattr(canvas, "pixmap", None) if canvas is not None else None
        if isinstance(pm, QtGui.QPixmap) and not pm.isNull():
            copied = pm.toImage()
            self._original_frame_qimage = copied
            self._original_frame_number = idx
            return copied
        return None

    def _apply_qimage_to_canvas_preserving_shapes(
        self,
        display_qimage: QtGui.QImage,
        *,
        original_qimage: Optional[QtGui.QImage] = None,
    ) -> None:
        if display_qimage is None or display_qimage.isNull():
            return
        self.image = display_qimage
        self.imageData = display_qimage
        canvas = getattr(self, "canvas", None)
        if canvas is not None and callable(getattr(canvas, "loadPixmap", None)):
            pm = QtGui.QPixmap.fromImage(display_qimage)
            try:
                canvas.loadPixmap(pm, clear_shapes=False, defer_ai_sync=True)
            except TypeError:
                canvas.loadPixmap(pm, clear_shapes=False)
            set_cmp = getattr(canvas, "setFrameComparePixmap", None)
            if callable(set_cmp):
                if (
                    original_qimage is not None
                    and not original_qimage.isNull()
                    and original_qimage is not display_qimage
                ):
                    set_cmp(QtGui.QPixmap.fromImage(original_qimage))
                else:
                    clear_cmp = getattr(canvas, "clearFrameCompare", None)
                    if callable(clear_cmp):
                        clear_cmp()
        paint_fn = getattr(self, "paintCanvas", None)
        if callable(paint_fn):
            paint_fn()

    def _refresh_current_canvas_frame_display(self) -> None:
        idx = self._active_video_frame_index()
        orig = self._ensure_original_frame_qimage()
        if idx is not None:
            store = self.get_video_frame_edit_store(create=False)
            entry = (
                store.get_edit(idx)
                if store is not None and self.is_showing_edited_video_frames()
                else None
            )
            if entry is not None:
                edited_qimg = QtGui.QImage(str(entry.image_path))
                if not edited_qimg.isNull():
                    self._apply_qimage_to_canvas_preserving_shapes(
                        edited_qimg, original_qimage=orig
                    )
                    self._sync_image_editing_dock_state()
                    return
            if orig is not None:
                self._apply_qimage_to_canvas_preserving_shapes(
                    orig, original_qimage=None
                )
            self._sync_image_editing_dock_state()
            return

        if self.is_showing_edited_video_frames() and bool(
            getattr(self, "_single_image_is_edited", False)
        ):
            active_single = getattr(self, "_single_image_active_qimage", None)
            if isinstance(active_single, QtGui.QImage) and not active_single.isNull():
                self._apply_qimage_to_canvas_preserving_shapes(
                    active_single, original_qimage=orig
                )
        elif orig is not None:
            self._apply_qimage_to_canvas_preserving_shapes(orig, original_qimage=None)
        self._sync_image_editing_dock_state()

    def _sync_image_editing_dock_state(self) -> None:
        dock = getattr(self, "image_editing_dock", None)
        if dock is not None and callable(
            getattr(dock, "refresh_canvas_frame_state", None)
        ):
            dock.refresh_canvas_frame_state()

    def apply_edited_frame_to_canvas(
        self,
        image_path: str,
        *,
        preserve_annotations: bool = True,
        prompt: str = "",
        mode: str = "",
        variant: str = "mobile",
        seed: Optional[int] = None,
    ) -> bool:
        """Apply an edited image onto the active canvas frame non-destructively."""
        if not preserve_annotations:
            self.display_generated_image(image_path)
            return True

        from PIL import Image

        src_path = Path(image_path)
        if not src_path.is_file():
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Apply edited frame failed"),
                self.tr("Could not find edited image:\n%s") % image_path,
            )
            return False

        orig_qimg = self._ensure_original_frame_qimage()
        with Image.open(src_path) as im:
            edited_pil = im.convert("RGB").copy()
        if orig_qimg is not None and not orig_qimg.isNull():
            target_sz = (int(orig_qimg.width()), int(orig_qimg.height()))
            if edited_pil.size != target_sz:
                edited_pil = edited_pil.resize(target_sz, Image.Resampling.LANCZOS)

        idx = self._active_video_frame_index()
        if idx is not None:
            store = self.get_video_frame_edit_store(create=True)
            assert store is not None
            entry = store.apply_edit(
                idx,
                edited_pil,
                prompt=prompt,
                mode=mode,
                variant=variant,
                seed=seed,
            )
            edited_qimg = QtGui.QImage(str(entry.image_path))
            if edited_qimg.isNull():
                return False
            self._show_edited_video_frames = True
            self._apply_qimage_to_canvas_preserving_shapes(
                edited_qimg, original_qimage=orig_qimg
            )
            bar = self.statusBar() if hasattr(self, "statusBar") else None
            if bar is not None:
                bar.showMessage(
                    self.tr(
                        "Applied DreamLite2 edit to video frame %d (annotations preserved)"
                    )
                    % idx
                )
            self._sync_image_editing_dock_state()
            return True

        # Standalone single-image mode (no video open): if the canvas is currently
        # empty, load the generated image directly onto the canvas first.
        if orig_qimg is None or orig_qimg.isNull():
            self.display_generated_image(str(src_path))
            return True

        edited_qimg = QtGui.QImage(str(src_path))
        if edited_qimg.isNull():
            return False
        if orig_qimg is not None and not orig_qimg.isNull():
            if (edited_qimg.width(), edited_qimg.height()) != (
                orig_qimg.width(),
                orig_qimg.height(),
            ):
                edited_qimg = edited_qimg.scaled(
                    orig_qimg.width(),
                    orig_qimg.height(),
                    Qt.IgnoreAspectRatio,
                    Qt.SmoothTransformation,
                )
        undo_stack = getattr(self, "_single_image_edit_undo_stack", None)
        if undo_stack is None:
            undo_stack = []
            self._single_image_edit_undo_stack = undo_stack
        prev_img = getattr(self, "image", None)
        prev_is_edited = bool(getattr(self, "_single_image_is_edited", False))
        if isinstance(prev_img, QtGui.QImage) and not prev_img.isNull():
            undo_stack.append((prev_img.copy(), prev_is_edited))
            if len(undo_stack) > 16:
                del undo_stack[:-16]
        self._single_image_edit_redo_stack = []
        self._single_image_active_qimage = edited_qimg
        self._single_image_is_edited = True
        self._show_edited_video_frames = True
        self._apply_qimage_to_canvas_preserving_shapes(
            edited_qimg, original_qimage=orig_qimg
        )
        self._sync_image_editing_dock_state()
        return True

    def can_undo_canvas_frame_edit(self) -> bool:
        self._sync_canvas_frame_edit_source()
        idx = self._active_video_frame_index()
        if idx is not None:
            store = self.get_video_frame_edit_store(create=False)
            return bool(store is not None and store.can_undo(idx))
        return bool(getattr(self, "_single_image_edit_undo_stack", None))

    def can_redo_canvas_frame_edit(self) -> bool:
        self._sync_canvas_frame_edit_source()
        idx = self._active_video_frame_index()
        if idx is not None:
            store = self.get_video_frame_edit_store(create=False)
            return bool(store is not None and store.can_redo(idx))
        return bool(getattr(self, "_single_image_edit_redo_stack", None))

    def undo_canvas_frame_edit(self) -> bool:
        self._sync_canvas_frame_edit_source()
        idx = self._active_video_frame_index()
        if idx is not None:
            store = self.get_video_frame_edit_store(create=False)
            if store is None or not store.can_undo(idx):
                return False
            store.undo(idx)
            self._refresh_current_canvas_frame_display()
            return True

        undo_stack = getattr(self, "_single_image_edit_undo_stack", None)
        if not undo_stack:
            return False
        redo_stack = getattr(self, "_single_image_edit_redo_stack", None)
        if redo_stack is None:
            redo_stack = []
            self._single_image_edit_redo_stack = redo_stack
        cur = getattr(self, "image", None)
        cur_is_edited = bool(getattr(self, "_single_image_is_edited", False))
        if isinstance(cur, QtGui.QImage) and not cur.isNull():
            redo_stack.append((cur.copy(), cur_is_edited))
        popped = undo_stack.pop()
        if isinstance(popped, tuple) and len(popped) == 2:
            restored, restored_is_edited = popped
        else:
            restored, restored_is_edited = popped, bool(undo_stack)
        self._single_image_active_qimage = restored
        self._single_image_is_edited = bool(restored_is_edited)
        orig = self._ensure_original_frame_qimage()
        self._apply_qimage_to_canvas_preserving_shapes(
            restored,
            original_qimage=(orig if self._single_image_is_edited else None),
        )
        self._sync_image_editing_dock_state()
        return True

    def redo_canvas_frame_edit(self) -> bool:
        self._sync_canvas_frame_edit_source()
        idx = self._active_video_frame_index()
        if idx is not None:
            store = self.get_video_frame_edit_store(create=False)
            if store is None or not store.can_redo(idx):
                return False
            store.redo(idx)
            self._refresh_current_canvas_frame_display()
            return True

        redo_stack = getattr(self, "_single_image_edit_redo_stack", None)
        if not redo_stack:
            return False
        undo_stack = getattr(self, "_single_image_edit_undo_stack", None)
        if undo_stack is None:
            undo_stack = []
            self._single_image_edit_undo_stack = undo_stack
        cur = getattr(self, "image", None)
        cur_is_edited = bool(getattr(self, "_single_image_is_edited", False))
        if isinstance(cur, QtGui.QImage) and not cur.isNull():
            undo_stack.append((cur.copy(), cur_is_edited))
        popped = redo_stack.pop()
        if isinstance(popped, tuple) and len(popped) == 2:
            restored, restored_is_edited = popped
        else:
            restored, restored_is_edited = popped, True
        self._single_image_active_qimage = restored
        self._single_image_is_edited = bool(restored_is_edited)
        orig = self._ensure_original_frame_qimage()
        self._apply_qimage_to_canvas_preserving_shapes(
            restored,
            original_qimage=(orig if self._single_image_is_edited else None),
        )
        self._sync_image_editing_dock_state()
        return True

    def revert_canvas_frame_edit(self) -> bool:
        self._sync_canvas_frame_edit_source()
        idx = self._active_video_frame_index()
        if idx is not None:
            store = self.get_video_frame_edit_store(create=False)
            if store is None or not store.revert_frame(idx):
                return False
            self._refresh_current_canvas_frame_display()
            bar = self.statusBar() if hasattr(self, "statusBar") else None
            if bar is not None:
                bar.showMessage(self.tr("Reverted video frame %d to original") % idx)
            return True

        if not bool(getattr(self, "_single_image_is_edited", False)):
            return False
        orig = getattr(self, "_original_frame_qimage", None)
        if not isinstance(orig, QtGui.QImage) or orig.isNull():
            return False
        undo_stack = getattr(self, "_single_image_edit_undo_stack", None)
        if undo_stack is None:
            undo_stack = []
            self._single_image_edit_undo_stack = undo_stack
        cur = getattr(self, "image", None)
        if isinstance(cur, QtGui.QImage) and not cur.isNull():
            undo_stack.append((cur.copy(), True))
        self._single_image_edit_redo_stack = []
        self._single_image_active_qimage = orig
        self._single_image_is_edited = False
        self._apply_qimage_to_canvas_preserving_shapes(orig, original_qimage=None)
        self._sync_image_editing_dock_state()
        return True

    @QtCore.Slot(str)
    def display_generated_image(self, image_path: str) -> None:
        if getattr(self, "dirty", False) and hasattr(self, "mayContinue"):
            if not self.mayContinue():
                return
        pixmap = QtGui.QPixmap(image_path)
        if pixmap.isNull():
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Image generation failed"),
                self.tr("Could not load generated image:\n%s") % image_path,
            )
            return

        previous_backend = getattr(self, "large_image_backend", None)
        had_large_image = (
            previous_backend is not None
            or getattr(self, "_active_image_view", "canvas") != "canvas"
        )
        if hasattr(self, "large_image_backend"):
            self.large_image_backend = None
        if hasattr(self, "_active_image_view"):
            self._active_image_view = "canvas"
        if hasattr(self, "_large_image_surface_reason"):
            self._large_image_surface_reason = ""
        if hasattr(self, "_selected_viewer_layer_id"):
            self._selected_viewer_layer_id = None
        cancel_large_opt = getattr(self, "_cancelLargeImageOptimization", None)
        if callable(cancel_large_opt):
            try:
                cancel_large_opt(wait_ms=100)
            except Exception:
                logger.debug(
                    "Failed cancelling large-image optimization for generated image",
                    exc_info=True,
                )
        clear_stack_nav = getattr(self, "_clear_large_image_stack_navigation", None)
        if callable(clear_stack_nav):
            try:
                clear_stack_nav()
            except Exception:
                logger.debug(
                    "Failed clearing large-image stack navigation for generated image",
                    exc_info=True,
                )
        set_docks_active = getattr(self, "setLargeImageDocksActive", None)
        if had_large_image and callable(set_docks_active):
            try:
                set_docks_active(False)
            except Exception:
                logger.debug(
                    "Failed deactivating large-image docks for generated image",
                    exc_info=True,
                )
        if hasattr(self, "large_image_view") and hasattr(
            self.large_image_view, "clear"
        ):
            try:
                self.large_image_view.clear()
            except (RuntimeError, AttributeError):
                pass
        if previous_backend is not None:
            close_fn = getattr(previous_backend, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    logger.debug(
                        "Failed closing large-image backend for generated image",
                        exc_info=True,
                    )
        if isinstance(getattr(self, "otherData", None), dict):
            self.otherData = {}
        refresh_vector_dock = getattr(self, "_refreshVectorOverlayDock", None)
        if callable(refresh_vector_dock):
            try:
                refresh_vector_dock()
            except Exception:
                logger.debug(
                    "Failed refreshing vector overlay dock for generated image",
                    exc_info=True,
                )
        sync_large_doc = getattr(self, "_syncLargeImageDocument", None)
        if had_large_image and callable(sync_large_doc):
            try:
                sync_large_doc()
            except Exception:
                logger.debug(
                    "Failed syncing large-image document for generated image",
                    exc_info=True,
                )
        viewer_stack = getattr(self, "_viewer_stack", None)
        if viewer_stack is not None and hasattr(viewer_stack, "setCurrentWidget"):
            try:
                viewer_stack.setCurrentWidget(self.canvas)
            except (RuntimeError, TypeError, AttributeError):
                pass
        if hasattr(self.canvas, "setEnabled"):
            self.canvas.setEnabled(True)
        for attr, args in (
            ("setEditMaskTool", (None,)),
            ("clearEditMask", ()),
            ("setFrameComparePixmap", (None,)),
        ):
            fn = getattr(self.canvas, attr, None)
            if callable(fn):
                try:
                    fn(*args)
                except (RuntimeError, TypeError, AttributeError):
                    pass

        self.canvas.loadPixmap(pixmap, clear_shapes=True)
        label_list = getattr(self, "labelList", None)
        if label_list is not None and callable(getattr(label_list, "clear", None)):
            try:
                label_list.clear()
            except (RuntimeError, AttributeError):
                pass
        self.image = pixmap.toImage()
        # Store QImage (matching loadFile and _apply_qimage_to_canvas_preserving_shapes)
        # so _get_pil_image_from_state(), subsequent edits/inpainting, and save work cleanly.
        self.imageData = self.image

        self.imagePath = str(image_path)
        self.filename = str(image_path)
        if hasattr(self, "labelFile"):
            self.labelFile = None
        self._reset_single_image_edit_state(clear_original=True)
        self._sync_canvas_frame_edit_source()

        if hasattr(self, "toggleActions") and callable(self.toggleActions):
            try:
                self.toggleActions(True)
            except (RuntimeError, TypeError, AttributeError):
                pass
        actions = getattr(self, "actions", None)
        save_as_action = (
            getattr(actions, "saveAs", None) if actions is not None else None
        )
        if save_as_action is not None and hasattr(save_as_action, "setEnabled"):
            try:
                save_as_action.setEnabled(True)
            except (RuntimeError, TypeError, AttributeError):
                pass
        if hasattr(self, "setClean") and callable(self.setClean):
            try:
                self.setClean()
            except (RuntimeError, TypeError, AttributeError):
                pass
        if hasattr(self, "adjustScale") and callable(self.adjustScale):
            try:
                self.adjustScale(initial=True)
            except (RuntimeError, TypeError, AttributeError):
                pass
        if hasattr(self, "paintCanvas") and callable(self.paintCanvas):
            try:
                self.paintCanvas()
            except (RuntimeError, TypeError, AttributeError):
                pass
        if hasattr(self, "setWindowTitle") and callable(self.setWindowTitle):
            try:
                self.setWindowTitle(f"Annolid - {os.path.basename(image_path)}")
            except (RuntimeError, TypeError, AttributeError):
                pass

        self._sync_image_editing_dock_state()
        if getattr(self, "caption_widget", None) is not None:
            self.caption_widget.set_image_path(image_path)
        bar = self.statusBar() if hasattr(self, "statusBar") else None
        if bar is not None:
            bar.showMessage(self.tr("Generated image loaded: %s") % image_path)
