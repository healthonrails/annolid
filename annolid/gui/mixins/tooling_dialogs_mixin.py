from __future__ import annotations

import functools
import webbrowser
from pathlib import Path

from qtpy import QtCore, QtGui, QtWidgets

from annolid.annotation.pose_schema import PoseSchema, find_pose_schema_in_dir
from annolid.domain import (
    DEFAULT_SCHEMA_FILENAME,
    default_behavior_spec,
    save_behavior_spec,
)
from annolid.gui.keypoint_catalog import (
    extract_labels_from_uniq_label_list,
    merge_keypoint_lists,
)
from annolid.gui.cursor_utils import set_widget_busy_cursor
from annolid.gui.window_base import newAction
from annolid.utils.logger import logger


class ToolingDialogsMixin:
    """UI actions and utility dialogs for tools, conversion, and schemas."""

    def _setup_canvas_screenshot_action(self):
        action = functools.partial(newAction, self)
        self.save_canvas_screenshot_action = action(
            self.tr("Save Canvas Image"),
            self._save_canvas_screenshot,
            "Ctrl+Shift+I",
            "Save Canvas Image",
            self.tr("Save the current canvas as a PNG image."),
            enabled=True,
        )
        self.menus.file.addAction(self.save_canvas_screenshot_action)

    def _setup_open_pdf_action(self):
        action = functools.partial(newAction, self)
        self.open_pdf_action = action(
            self.tr("Open &PDF..."),
            self.pdf_import_widget.open_pdf,
            None,
            "open",
            self.tr("Convert PDF pages to images and load them"),
            enabled=True,
        )
        file_menu = getattr(self.menus, "file", None)
        if file_menu is not None:
            actions = file_menu.actions()
            target_action = None
            for act in actions:
                text = act.text() if act is not None else ""
                if text and "Open Dir" in text:
                    target_action = act
                    break
            if target_action:
                file_menu.insertAction(target_action, self.open_pdf_action)
            else:
                file_menu.addAction(self.open_pdf_action)

    def _setup_label_collection_action(self) -> None:
        action = functools.partial(newAction, self)
        self.collect_labels_action = action(
            self.tr("Collect &Labels..."),
            self._open_label_collection_dialog,
            None,
            "open",
            self.tr("Index labeled PNG/JSON pairs into a central dataset JSONL file."),
            enabled=True,
        )
        file_menu = getattr(self.menus, "file", None)
        if file_menu is not None:
            file_menu.addAction(self.collect_labels_action)

    def _setup_log_manager_action(self) -> None:
        action = functools.partial(newAction, self)
        self.manage_logs_action = action(
            self.tr("Manage &Logs..."),
            self._open_log_manager_dialog,
            None,
            "open",
            self.tr("Open Annolid logs manager."),
            enabled=True,
        )
        file_menu = getattr(self.menus, "file", None)
        if file_menu is not None:
            file_menu.addAction(self.manage_logs_action)

    def _open_label_collection_dialog(self) -> None:
        from annolid.gui.widgets.label_collection_dialog import LabelCollectionDialog

        dlg = LabelCollectionDialog(settings=self.settings, parent=self)
        if hasattr(dlg, "file_open_requested"):
            open_handler = getattr(self, "_open_audited_file", None) or getattr(
                self, "loadFile", None
            )
            if callable(open_handler):
                dlg.file_open_requested.connect(open_handler)
        dlg.exec_()

    def _open_log_manager_dialog(self) -> None:
        from annolid.gui.widgets.log_manager_dialog import LogManagerDialog

        dlg = LogManagerDialog(parent=self)
        dlg.exec_()

    def open_runtime_manager_dialog(self) -> None:
        from annolid.gui.widgets.runtime_manager_dialog import RuntimeManagerDialog

        dlg = RuntimeManagerDialog(parent=self)
        dlg.exec_()

    def _set_active_view(self, mode: str = "canvas") -> None:
        logger.debug("Switching active view to: %s", mode)
        # Toggle main toolbar visibility.
        if hasattr(self, "tools"):
            self.tools.setVisible(mode == "canvas")

        if mode == "canvas":
            self.set_unrelated_docks_visible(True)
            self._viewer_stack.setCurrentIndex(0)
            return

        frame_loader = getattr(self, "frame_loader", None)
        trim_cache = getattr(frame_loader, "trim_cache", None)
        if callable(trim_cache):
            try:
                trim_cache(keep_entries=1)
            except (RuntimeError, TypeError, ValueError, AttributeError):
                logger.debug(
                    "Failed to trim frame loader cache while switching view to %s",
                    mode,
                    exc_info=True,
                )

        stack = getattr(self, "_viewer_stack", None)
        if stack is None:
            logger.warning("Cannot switch view to %s: _viewer_stack is missing.", mode)
            return

        if mode == "pdf":
            pdf_manager = getattr(self, "pdf_manager", None)
            if pdf_manager is None and hasattr(self, "ensure_pdf_manager"):
                try:
                    pdf_manager = self.ensure_pdf_manager()
                except Exception:
                    pdf_manager = None
            if pdf_manager is not None:
                self.set_unrelated_docks_visible(False)
                viewer = pdf_manager.pdf_widget()
                if viewer is not None:
                    idx = stack.indexOf(viewer)
                    if idx != -1:
                        stack.setCurrentIndex(idx)
                        return
                    logger.warning("PDF viewer widget not found in stack.")
            else:
                logger.warning("pdf_manager is missing, cannot switch to PDF view.")

        if mode == "web":
            web_manager = getattr(self, "web_manager", None)
            if web_manager is None and hasattr(self, "ensure_web_manager"):
                try:
                    web_manager = self.ensure_web_manager()
                except Exception:
                    web_manager = None
            if web_manager is not None:
                self.set_unrelated_docks_visible(False)
                viewer = web_manager.viewer_widget()
                if viewer is not None:
                    idx = stack.indexOf(viewer)
                    if idx != -1:
                        stack.setCurrentIndex(idx)
                        return
                    logger.warning("Web viewer widget not found in stack.")

        if mode == "threejs":
            threejs_manager = getattr(self, "threejs_manager", None)
            if threejs_manager is None and hasattr(self, "ensure_threejs_manager"):
                try:
                    threejs_manager = self.ensure_threejs_manager()
                except Exception:
                    threejs_manager = None
            if threejs_manager is not None:
                self.set_unrelated_docks_visible(False)
                viewer = threejs_manager.viewer_widget()
                if viewer is not None:
                    idx = stack.indexOf(viewer)
                    if idx != -1:
                        stack.setCurrentIndex(idx)
                        return
                    logger.warning("ThreeJS viewer widget not found in stack.")

        logger.warning(
            "Fallback: Switching to default canvas view (mode was: %s)", mode
        )
        stack.setCurrentIndex(0)

    def show_pdf_in_viewer(self, pdf_path: str) -> None:
        manager = getattr(self, "pdf_manager", None)
        if manager is None and hasattr(self, "ensure_pdf_manager"):
            try:
                manager = self.ensure_pdf_manager()
            except Exception:
                manager = None
        if manager is not None:
            manager.show_pdf_in_viewer(pdf_path)

    def show_web_in_viewer(self, url: str) -> bool:
        manager = getattr(self, "web_manager", None)
        viewer = manager.viewer_widget() if manager is not None else None
        if (
            manager is None
            or viewer is None
            or not getattr(viewer, "webengine_available", False)
        ) and hasattr(self, "ensure_web_manager"):
            try:
                manager = self.ensure_web_manager()
            except (
                ImportError,
                RuntimeError,
                OSError,
                AttributeError,
                TypeError,
                ValueError,
            ):
                logger.debug(
                    "Failed to initialize web manager for URL viewer",
                    exc_info=True,
                )
        if manager is not None:
            return bool(manager.show_url_in_viewer(url))
        return False

    @QtCore.Slot(str)
    def _apply_pdf_selection_to_caption(self, text: str) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        if self.caption_widget is None:
            self.openCaption()
        if self.caption_widget is not None:
            try:
                self.caption_widget.set_caption(cleaned, mark_dirty=True)
            except TypeError:
                self.caption_widget.set_caption(cleaned)
                if hasattr(self, "canvas") and hasattr(self.canvas, "setCaption"):
                    self.canvas.setCaption(cleaned)
                if hasattr(self, "setDirty"):
                    self.setDirty()

    def _save_canvas_screenshot(self):
        self.canvas_screenshot_widget.save_canvas_screenshot(filename=self.filename)

    def downsample_videos(self):
        from annolid.gui.widgets.downsample_videos_dialog import VideoRescaleWidget

        video_downsample_widget = VideoRescaleWidget(
            initial_video_path=getattr(self, "video_file", None),
            parent=self,
        )
        video_downsample_widget.exec_()

    def open_zone_manager(self):
        dock = getattr(self, "zone_dock", None)
        if dock is None:
            return
        refresh = getattr(dock, "refresh_from_current_canvas", None)
        if callable(refresh):
            refresh()
        dock.show()
        dock.raise_()
        dock.activateWindow()

    def run_optical_flow_tool(self):
        if getattr(self, "optical_flow_manager", None) is not None:
            return self.optical_flow_manager.run_tool()

    def configure_optical_flow_settings(self):
        if getattr(self, "optical_flow_manager", None) is not None:
            self.optical_flow_manager.configure_tool()

    def toggleOpticalFlowOverlayVisible(self, checked=None):
        manager = getattr(self, "optical_flow_manager", None)
        if manager is None:
            return
        target = (
            (not manager.is_overlay_visible()) if checked is None else bool(checked)
        )
        manager.set_overlay_visible(target)

    def trigger_gap_analysis(self):
        default_dir = str(getattr(self, "video_file", "") or "").strip() or str(
            getattr(self, "lastOpenDir", "") or ""
        )
        video_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Select Video or Tracking CSV to Analyze"),
            default_dir,
            self.tr(
                "Videos & Tracking CSVs (*.mp4 *.avi *.mov *.mkv *.csv);;All Files (*)"
            ),
        )

        if not video_path:
            return

        video_file = Path(video_path)
        if not video_file.is_file():
            QtWidgets.QMessageBox.warning(
                self,
                "File Not Found",
                f"The selected file does not exist:\n{video_path}",
            )
            return

        has_csv = video_file.suffix.lower() == ".csv" or any(
            video_file.with_name(f"{video_file.stem}{suf}").is_file()
            for suf in ("_tracking.csv", "_tracked.csv")
        )
        json_dir = video_file.with_suffix("")
        if not has_csv and not json_dir.is_dir():
            QtWidgets.QMessageBox.warning(
                self,
                "Results Not Found",
                f"Could not find tracking CSV or results directory:\n{json_dir}\n\n"
                "Please ensure tracking has been run for this video.",
            )
            return

        try:
            self.statusBar().showMessage(
                self.tr(f"Analyzing {video_file.name}, please wait...")
            )
            set_widget_busy_cursor(self, True)

            from annolid.postprocessing.tracking_reports import (
                find_tracking_gaps,
                generate_reports,
            )

            gaps = find_tracking_gaps(str(video_file))
            md_filepath = generate_reports(gaps, str(video_file))
            report_path = str(md_filepath)
            self.statusBar().showMessage(self.tr("Gap analysis complete."), 5000)

            reply = QtWidgets.QMessageBox.information(
                self,
                "Analysis Complete",
                f"A tracking gap report has been saved to:\n{report_path}\n\nWould you like to open it now?",
                QtWidgets.QMessageBox.Open | QtWidgets.QMessageBox.Close,
                QtWidgets.QMessageBox.Open,
            )
            if reply == QtWidgets.QMessageBox.Open:
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(report_path))

        except Exception as e:
            logger.error(f"An error occurred during gap analysis: {e}", exc_info=True)
            QtWidgets.QMessageBox.critical(
                self, "Analysis Error", f"An unexpected error occurred:\n\n{e}"
            )
            self.statusBar().showMessage(self.tr("Gap analysis failed."), 5000)
        finally:
            set_widget_busy_cursor(self, False)

    def _handle_dashboard_video_frame_jump(
        self, stats_or_video_ref: str, frame_index: int
    ) -> None:
        jump_fn = getattr(self, "_jump_to_frame_from_log", None)
        if callable(jump_fn):
            jump_fn(max(0, int(frame_index)))

    def open_tracking_stats_dashboard(self) -> None:
        """Open cross-video tracking stats analysis/visualization dashboard."""
        try:
            from annolid.gui.widgets.tracking_stats_dashboard_dialog import (
                TrackingStatsDashboardDialog,
            )

            dialog = getattr(self, "_tracking_stats_dashboard_dialog", None)
            if dialog is None:
                initial_root = None
                if getattr(self, "video_results_folder", None):
                    initial_root = Path(self.video_results_folder).resolve()
                elif getattr(self, "annotation_dir", None):
                    initial_root = Path(self.annotation_dir).resolve()
                elif getattr(self, "lastOpenDir", None):
                    initial_root = Path(str(self.lastOpenDir)).resolve()
                else:
                    initial_root = Path.cwd()
                dialog = TrackingStatsDashboardDialog(
                    initial_root_dir=initial_root,
                    parent=self,
                )
                dialog.jumpToVideoFrameRequested.connect(
                    self._handle_dashboard_video_frame_jump
                )
                dialog.finished.connect(
                    lambda *_: setattr(self, "_tracking_stats_dashboard_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(self, "_tracking_stats_dashboard_dialog", None)
                )
                self._tracking_stats_dashboard_dialog = dialog

            dialog.show()
            dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
            dialog.raise_()
            dialog.activateWindow()
        except Exception as exc:
            logger.debug("Could not open tracking stats dashboard: %s", exc)

    def open_analysis_studio(self, *, initial_tab: str = "report") -> None:
        """Open the unified non-modal Analysis, Statistics & Reporting Studio."""
        try:
            from annolid.gui.widgets.analysis_studio_dialog import AnalysisStudioDialog

            dialog = getattr(self, "_analysis_studio_dialog", None)
            if dialog is None:
                dialog = AnalysisStudioDialog(
                    owner_window=self,
                    initial_tab=initial_tab,
                    parent=self,
                )
                jump_fn = getattr(self, "_jump_to_frame_from_log", None)
                if callable(jump_fn):
                    dialog.jumpToFrameRequested.connect(jump_fn)
                queue_fn = getattr(self, "_queue_frames_for_labeling", None)
                if callable(queue_fn) and hasattr(dialog, "queueFramesRequested"):
                    dialog.queueFramesRequested.connect(
                        lambda indices, vpath, reasons: queue_fn(
                            indices,
                            video_path=vpath,
                            task="tracking",
                            algo="track_qc",
                            feature_backend="track_qc",
                            reasons_by_frame=reasons,
                            role="track_qc_review",
                        )
                    )
                if hasattr(dialog, "openIdentityGovernorRequested"):
                    dialog.openIdentityGovernorRequested.connect(
                        lambda folder: self.open_identity_governor_dialog(
                            annotation_dir=folder or None
                        )
                    )
                dialog.finished.connect(
                    lambda *_: setattr(self, "_analysis_studio_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(self, "_analysis_studio_dialog", None)
                )
                self._analysis_studio_dialog = dialog
            else:
                dialog.studio.apply_owner_context()
                dialog.studio.select_tab(initial_tab)

            dialog.show()
            dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
            dialog.raise_()
            dialog.activateWindow()
        except Exception as exc:
            logger.debug("Could not open Analysis & Reporting Studio: %s", exc)

    def open_spatial_calibration_dialog(self) -> None:
        """Open interactive 2-point ruler & 4-corner planar homography calibration dialog."""
        try:
            from annolid.gui.widgets.spatial_calibration_dialog import (
                SpatialCalibrationDialog,
            )

            cur_img = getattr(self, "image", None)
            qimg = (
                cur_img
                if isinstance(cur_img, QtGui.QImage) and not cur_img.isNull()
                else None
            )
            src_hint = getattr(self, "video_file", None) or getattr(
                self, "filename", None
            )
            dlg = SpatialCalibrationDialog(
                image=qimg,
                source_path=src_hint,
                parent=self,
            )
            if dlg.exec() == QtWidgets.QDialog.Accepted and dlg.calibration is not None:
                self._last_spatial_calibration = dlg.calibration
                if dlg.saved_path is not None:
                    self._last_spatial_calibration_path = str(dlg.saved_path)
                studio_dlg = getattr(self, "_analysis_studio_dialog", None)
                if studio_dlg is not None and hasattr(studio_dlg, "studio"):
                    studio_dlg.studio.px_per_cm_spin.setValue(
                        float(dlg.calibration.px_per_cm_nominal)
                    )
                    if dlg.saved_path is not None:
                        studio_dlg.studio.calibration_edit.setText(str(dlg.saved_path))
                if hasattr(self, "status"):
                    self.status(
                        f"Spatial calibration ready: {dlg.calibration.summary_label()}"
                    )
        except Exception as exc:
            logger.debug("Could not open Spatial Calibration dialog: %s", exc)

    def open_blinding_dialog(self) -> None:
        """Open the Zero-Copy Blinded Scoring Manager dialog."""
        try:
            from annolid.gui.widgets.blinding_dialog import BlindingManagerDialog

            dlg = BlindingManagerDialog(parent=self)

            def _open_blinded(media_path: str, alias: str) -> None:
                self._active_blind_alias = alias
                loader = getattr(self, "loadVideo", None) or getattr(
                    self, "openVideoFile", None
                )
                if callable(loader):
                    loader(media_path)
                self.setWindowTitle(f"Annolid — [BLINDED] {alias}")
                self._mask_file_dock_for_blinding(alias)
                if hasattr(self, "status"):
                    self.status(f"Blinded scoring active: {alias} (filename masked)")

            dlg.openBlindedVideoRequested.connect(_open_blinded)
            dlg.exec()
        except Exception as exc:
            logger.debug("Could not open Blinded Scoring Manager dialog: %s", exc)

    def _mask_file_dock_for_blinding(self, alias: str) -> int:
        """Mask visible filenames and tooltips in ``fileListWidget`` while blinded scoring is active."""
        flw = getattr(self, "fileListWidget", None)
        if flw is None or not hasattr(flw, "count"):
            return 0
        masked = 0
        for i in range(int(flw.count())):
            item = flw.item(i)
            if item is None:
                continue
            orig_text = item.data(QtCore.Qt.UserRole + 31)
            if orig_text is None:
                item.setData(QtCore.Qt.UserRole + 31, item.text())
            masked_text = f"[BLINDED] {alias} — item {i + 1:04d}"
            item.setText(masked_text)
            item.setToolTip(f"Blinded session: {alias}")
            masked += 1
        return masked

    def open_bidirectional_verify_dialog(self) -> None:
        """Open the Bidirectional VOS Disagreement Verification & Swap Triage dialog."""
        try:
            from annolid.gui.widgets.bidirectional_verify_dialog import (
                BidirectionalVerifyDialog,
            )

            dlg = BidirectionalVerifyDialog(parent=self)
            jump_fn = getattr(self, "_jump_to_frame_from_log", None)
            if callable(jump_fn):
                dlg.jumpToFrameRequested.connect(jump_fn)
            dlg.exec()
        except Exception as exc:
            logger.debug("Could not open Bidirectional Verification dialog: %s", exc)

    def open_active_motif_dialog(self) -> None:
        """Open the Active Behavior Classifier & Unsupervised Motif Explorer dialog."""
        try:
            from annolid.gui.widgets.active_motif_dialog import (
                ActiveBehaviorMotifDialog,
            )

            vpath = getattr(self, "video_file", None)
            trk_csv = None
            if vpath:
                vp = Path(str(vpath))
                for suf in ("_tracking.csv", "_tracked.csv"):
                    cand = vp.parent / f"{vp.stem}{suf}"
                    if cand.is_file():
                        trk_csv = str(cand)
                        break
            dlg = ActiveBehaviorMotifDialog(
                tracking_csv=trk_csv,
                video_path=vpath,
                fps=float(getattr(self, "fps", 30.0) or 30.0),
                parent=self,
            )
            jump_fn = getattr(self, "_jump_to_frame_from_log", None)
            if callable(jump_fn):
                dlg.jumpToFrameRequested.connect(jump_fn)
                dlg.replayBoutRequested.connect(self._replay_frame_range)
            dlg.exec()
        except Exception as exc:
            logger.debug("Could not open Active Motif Explorer dialog: %s", exc)

    def _replay_frame_range(self, start_frame: int, end_frame: int) -> None:
        """Step through ``[start_frame, end_frame]`` on the canvas via a widget-owned QTimer."""
        jump_fn = getattr(self, "_jump_to_frame_from_log", None)
        if not callable(jump_fn):
            return
        start_f = int(min(start_frame, end_frame))
        end_f = int(max(start_frame, end_frame))
        old_timer = getattr(self, "_bout_replay_timer", None)
        if old_timer is not None:
            try:
                old_timer.stop()
                old_timer.deleteLater()
            except RuntimeError:
                pass
            self._bout_replay_timer = None
        jump_fn(start_f)
        if end_f <= start_f:
            return
        fps_val = float(getattr(self, "fps", 30.0) or 30.0)
        interval_ms = max(15, int(round(1000.0 / max(1.0, fps_val))))
        state = {"cur": start_f}
        timer = QtCore.QTimer(self if isinstance(self, QtCore.QObject) else None)
        timer.setInterval(interval_ms)

        def _tick() -> None:
            state["cur"] += 1
            if state["cur"] > end_f or bool(getattr(self, "_cleanup_done", False)):
                timer.stop()
                timer.deleteLater()
                if getattr(self, "_bout_replay_timer", None) is timer:
                    self._bout_replay_timer = None
                return
            jump_fn(state["cur"])

        timer.timeout.connect(_tick)
        self._bout_replay_timer = timer
        timer.start()

    def open_video_timing_dialog(self) -> None:
        """Open the non-blocking Video Timing Integrity Guard & CFR conversion dialog."""
        try:
            from annolid.gui.widgets.video_timing_dialog import (
                VideoTimingGuardDialog,
            )

            dlg = VideoTimingGuardDialog(
                video_path=getattr(self, "video_file", None),
                parent=self,
            )
            dlg.timestampsCsvSelected.connect(
                lambda path: setattr(self, "_active_timestamps_csv", path)
            )
            dlg.exec()
        except Exception as exc:
            logger.debug("Could not open Video Timing Guard dialog: %s", exc)

    def show_vfr_timing_banner(self, report) -> QtWidgets.QFrame:
        """Show a non-blocking dismissible VFR/dropped-frame warning banner with 1-click CFR action."""
        status_bar_fn = getattr(self, "statusBar", None)
        status_bar = status_bar_fn() if callable(status_bar_fn) else None

        existing = getattr(self, "_vfr_timing_banner", None)
        if existing is not None:
            try:
                if status_bar is not None:
                    status_bar.removeWidget(existing)
                existing.deleteLater()
            except RuntimeError:
                pass
        banner = QtWidgets.QFrame(self if isinstance(self, QtWidgets.QWidget) else None)
        banner.setFrameShape(QtWidgets.QFrame.StyledPanel)
        banner.setStyleSheet(
            "QFrame { background-color: #fef3c7; border: 1px solid #f59e0b; border-radius: 4px; }"
        )
        lay = QtWidgets.QHBoxLayout(banner)
        lay.setContentsMargins(8, 4, 8, 4)
        gaps = len(getattr(report, "dropped_frame_gaps", ()) or ())
        eff = getattr(report, "effective_fps", None)
        msg = QtWidgets.QLabel(
            f"Video Timing Warning: VFR={bool(getattr(report, 'is_vfr', False))}, "
            f"dropped gaps={gaps}, effective FPS={eff or 'n/a'}. "
            "Kinematics & sync may drift without CFR conversion or hardware timestamps.",
            banner,
        )
        msg.setStyleSheet("color: #92400e; font-weight: 600;")
        msg.setWordWrap(True)
        lay.addWidget(msg, 1)

        fix_btn = QtWidgets.QPushButton("Convert to CFR / Attach Timestamps…", banner)
        fix_btn.clicked.connect(self.open_video_timing_dialog)
        lay.addWidget(fix_btn)

        def _dismiss() -> None:
            if status_bar is not None:
                try:
                    status_bar.removeWidget(banner)
                except RuntimeError:
                    pass
            banner.hide()

        dismiss_btn = QtWidgets.QPushButton("Dismiss", banner)
        dismiss_btn.clicked.connect(_dismiss)
        lay.addWidget(dismiss_btn)

        self._vfr_timing_banner = banner
        if status_bar is not None:
            try:
                status_bar.addWidget(banner, 1)
                banner.show()
                status_bar.showMessage(msg.text(), 10000)
            except RuntimeError:
                pass
        return banner

    def audit_opened_video_timing_async(self, video_path: str | Path) -> None:
        """Probe video timing off the UI thread and surface a non-blocking VFR banner if needed."""
        import os
        import threading
        import weakref

        if os.environ.get("ANNOLID_DISABLE_AUTO_TIMING_CHECK", "") == "1":
            return
        vpath = Path(str(video_path)).expanduser()
        if not vpath.is_file() or vpath.suffix.lower() not in {
            ".mp4",
            ".avi",
            ".mov",
            ".mkv",
            ".webm",
            ".m4v",
        }:
            return

        seq = int(getattr(self, "_vfr_timing_probe_seq", 0)) + 1
        self._vfr_timing_probe_seq = seq
        weak_self = weakref.ref(self)

        def _probe() -> None:
            try:
                from annolid.core.media.timing import inspect_video_timing

                rep = inspect_video_timing(vpath, max_packets=300)
            except Exception:
                return
            if not (rep.is_vfr or len(rep.dropped_frame_gaps) > 0):
                return

            win_now = weak_self()
            if win_now is None or bool(getattr(win_now, "_cleanup_done", False)):
                return
            if int(getattr(win_now, "_vfr_timing_probe_seq", 0)) != seq:
                return

            def _notify() -> None:
                win = weak_self()
                if win is None or bool(getattr(win, "_cleanup_done", False)):
                    return
                if int(getattr(win, "_vfr_timing_probe_seq", 0)) != seq:
                    return
                try:
                    win.show_vfr_timing_banner(rep)
                except RuntimeError:
                    pass

            try:
                if isinstance(win_now, QtCore.QObject):
                    QtCore.QTimer.singleShot(0, win_now, _notify)
                else:
                    QtCore.QTimer.singleShot(0, _notify)
            except RuntimeError:
                pass

        t = threading.Thread(
            target=_probe, name="annolid-vfr-timing-probe", daemon=True
        )
        t.start()

    def open_pose_workbench(self, *, initial_tab: str = "eval") -> None:
        """Open the non-modal Pose Estimation Workbench (Eval, Filter, Outliers, Kinematics, Video/Swap)."""
        try:
            from annolid.gui.widgets.pose_workbench_dialog import PoseWorkbenchDialog

            dialog = getattr(self, "_pose_workbench_dialog", None)
            if dialog is None:
                dialog = PoseWorkbenchDialog(
                    owner_window=self,
                    initial_tab=initial_tab,
                    parent=self,
                )
                jump_fn = getattr(self, "_jump_to_frame_from_log", None)
                if callable(jump_fn):
                    dialog.jumpToFrameRequested.connect(jump_fn)
                open_dir_fn = getattr(self, "importDirImages", None)
                if callable(open_dir_fn):
                    dialog.openDirectoryRequested.connect(open_dir_fn)
                queue_fn = getattr(self, "_queue_frames_for_labeling", None)
                if callable(queue_fn) and hasattr(dialog, "queueFramesRequested"):
                    dialog.queueFramesRequested.connect(
                        lambda indices, vpath, reasons: queue_fn(
                            indices,
                            video_path=vpath,
                            task="pose",
                            algo="pose_outliers",
                            feature_backend="pose_metrics",
                            reasons_by_frame=reasons,
                            role="pose_outlier",
                        )
                    )
                if hasattr(dialog, "correctionApplied"):
                    dialog.correctionApplied.connect(
                        self._on_identity_governor_repair_applied
                    )
                dialog.finished.connect(
                    lambda *_: setattr(self, "_pose_workbench_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(self, "_pose_workbench_dialog", None)
                )
                self._pose_workbench_dialog = dialog
            else:
                dialog.workbench.apply_owner_context()
                dialog.workbench.select_tab(initial_tab)

            dialog.show()
            dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
            dialog.raise_()
            dialog.activateWindow()
        except Exception as exc:
            logger.debug("Could not open Pose Estimation Workbench: %s", exc)

    def open_fastpose_studio(
        self,
        *,
        initial_tab: str = "train",
        initial_data_source: str | None = None,
        initial_weights: str | None = None,
    ) -> None:
        """Open the non-modal FastPose Studio (Train, Infer, Export/Process, Benchmark & Reports)."""
        try:
            from annolid.gui.widgets.fastpose_studio_dialog import FastPoseStudioDialog

            dialog = getattr(self, "_fastpose_studio_dialog", None)
            if dialog is None:
                dialog = FastPoseStudioDialog(
                    owner_window=self,
                    initial_tab=initial_tab,
                    parent=self,
                )
                open_dir_fn = getattr(self, "importDirImages", None)
                if callable(open_dir_fn):
                    dialog.openDirectoryRequested.connect(open_dir_fn)
                open_wb_fn = getattr(self, "open_pose_workbench", None)
                if callable(open_wb_fn):
                    dialog.openPoseWorkbenchRequested.connect(
                        lambda tab: open_wb_fn(initial_tab=str(tab or "eval"))
                    )
                dialog.finished.connect(
                    lambda *_: setattr(self, "_fastpose_studio_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(self, "_fastpose_studio_dialog", None)
                )
                self._fastpose_studio_dialog = dialog
            else:
                dialog.studio.apply_owner_context()
                dialog.studio.refresh_discovered_models()
                dialog.studio.select_tab(initial_tab)

            if initial_data_source and hasattr(dialog.studio, "set_train_source"):
                dialog.studio.set_train_source(str(initial_data_source))
            if initial_weights and hasattr(dialog.studio, "set_infer_weights"):
                dialog.studio.set_infer_weights(str(initial_weights))

            dialog.show()
            dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
            dialog.raise_()
            dialog.activateWindow()
        except Exception as exc:
            logger.debug("Could not open FastPose Studio: %s", exc)

    def open_keypoint_moseq_studio(self, *, initial_tab: str = "setup") -> None:
        """Open the non-modal Keypoint-MoSeq Studio (PCA, Kappa Scan, Student-t SLDS, Syllables & Stats)."""
        try:
            from annolid.gui.widgets.keypoint_moseq_dialog import (
                KeypointMoSeqStudioDialog,
            )

            dialog = getattr(self, "_keypoint_moseq_dialog", None)
            if dialog is None:
                dialog = KeypointMoSeqStudioDialog(
                    owner_window=self,
                    initial_tab=initial_tab,
                    parent=self,
                )
                jump_fn = getattr(self, "_jump_to_frame_from_log", None)
                if callable(jump_fn):
                    dialog.jumpToFrameRequested.connect(jump_fn)
                replay_fn = getattr(self, "_replay_frame_range", None)
                if callable(replay_fn):
                    dialog.replayBoutRequested.connect(replay_fn)
                open_dir_fn = getattr(self, "importDirImages", None)
                if callable(open_dir_fn):
                    dialog.openDirectoryRequested.connect(open_dir_fn)
                dialog.finished.connect(
                    lambda *_: setattr(self, "_keypoint_moseq_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(self, "_keypoint_moseq_dialog", None)
                )
                self._keypoint_moseq_dialog = dialog
            else:
                dialog.studio.apply_owner_context()
                dialog.studio.select_tab(initial_tab)

            dialog.show()
            dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
            dialog.raise_()
            dialog.activateWindow()
        except Exception as exc:
            logger.debug("Could not open Keypoint-MoSeq Studio: %s", exc)

    def open_model_zoo(self) -> None:
        """Open the non-modal Pretrained Model Zoo browser (~/.annolid/models)."""
        try:
            from annolid.gui.widgets.model_zoo_dialog import ModelZooDialog

            dialog = getattr(self, "_model_zoo_dialog", None)
            if dialog is None:
                dialog = ModelZooDialog(parent=self)
                ai_mgr = getattr(self, "ai_model_manager", None)
                if ai_mgr is not None and hasattr(ai_mgr, "select_or_add_custom_model"):
                    dialog.useModelRequested.connect(
                        lambda weight_path,
                        display_name: ai_mgr.select_or_add_custom_model(
                            weight_path, display_name=display_name
                        )
                    )
                open_infer = getattr(self, "open_inference_wizard", None)
                if callable(open_infer):
                    dialog.runInferenceRequested.connect(
                        lambda weight_path: open_infer(model_path=weight_path)
                    )
                open_train = getattr(self, "open_training_wizard", None)
                if callable(open_train):
                    dialog.fineTuneRequested.connect(
                        lambda weight_path, backend: open_train(
                            initial_weights=weight_path,
                            initial_backend=backend,
                        )
                    )
                dialog.finished.connect(
                    lambda *_: setattr(self, "_model_zoo_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(self, "_model_zoo_dialog", None)
                )
                self._model_zoo_dialog = dialog
            else:
                dialog.refresh_catalog()

            dialog.show()
            dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
            dialog.raise_()
            dialog.activateWindow()
        except Exception as exc:
            logger.debug("Could not open Pretrained Model Zoo: %s", exc)

    def open_voice_studio(self, *, initial_tab: str = "voice") -> None:
        """Open the non-modal Voice & Narration Studio (TTS, Profiles, Audio Export, Batch SRT)."""
        try:
            from annolid.gui.widgets.voice_studio_dialog import VoiceStudioDialog

            dialog = getattr(self, "_voice_studio_dialog", None)
            if dialog is None:
                dialog = VoiceStudioDialog(
                    initial_tab=initial_tab,
                    parent=self,
                )

                def _sync_pdf_tts(_settings=None) -> None:
                    pdf_mgr = getattr(self, "pdf_manager", None)
                    controls = getattr(pdf_mgr, "pdf_tts_controls", None)
                    if controls is not None and callable(
                        getattr(controls, "reload_from_disk", None)
                    ):
                        controls.reload_from_disk()

                dialog.studio.tts_controls.settingsChanged.connect(_sync_pdf_tts)
                dialog.studio.tts_controls.profilesChanged.connect(_sync_pdf_tts)
                dialog.finished.connect(
                    lambda *_: setattr(self, "_voice_studio_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(self, "_voice_studio_dialog", None)
                )
                self._voice_studio_dialog = dialog
            else:
                dialog.studio.refresh()
                dialog.studio.select_tab(initial_tab)

            dialog.show()
            dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
            dialog.raise_()
            dialog.activateWindow()
        except Exception as exc:
            logger.debug("Could not open Voice & Narration Studio: %s", exc)

    def open_ocr_studio(self, *, initial_tab: str = "frame") -> None:
        """Open the non-modal OCR Studio powered by ``llamaindex/OCRia-nano-1``."""
        try:
            from annolid.gui.shape import Shape
            from annolid.gui.widgets.ocr_studio_dialog import OcrStudioDialog

            def _get_current_image():
                getter = getattr(self, "_get_pil_image_from_state", None)
                return getter() if callable(getter) else None

            def _get_selected_roi() -> tuple[int, int, int, int] | None:
                canvas = getattr(self, "canvas", None)
                selected = list(getattr(canvas, "selectedShapes", None) or [])
                if not selected:
                    return None
                pts = list(getattr(selected[0], "points", None) or [])
                if len(pts) < 2:
                    return None
                xs = [float(p.x()) for p in pts]
                ys = [float(p.y()) for p in pts]
                x1, y1 = max(0, int(round(min(xs)))), max(0, int(round(min(ys))))
                x2, y2 = int(round(max(xs))), int(round(max(ys)))
                if x2 <= x1 or y2 <= y1:
                    return None
                return (x1, y1, x2, y2)

            def _get_current_pdf() -> str | None:
                pdf_mgr = getattr(self, "pdf_manager", None)
                viewer = (
                    pdf_mgr.pdf_widget()
                    if pdf_mgr is not None
                    and callable(getattr(pdf_mgr, "pdf_widget", None))
                    else None
                )
                if viewer is not None and callable(
                    getattr(viewer, "current_pdf_path", None)
                ):
                    raw = str(viewer.current_pdf_path() or "").strip()
                    return raw or None
                return None

            def _apply_ocr_shapes(shape_dicts, replace_existing: bool) -> int:
                canvas = getattr(self, "canvas", None)
                if canvas is None:
                    return 0
                new_shapes: list[Shape] = []
                for sd in shape_dicts:
                    shape_type = str(sd.get("shape_type") or "polygon")
                    shp = Shape(
                        label=str(sd.get("label") or "ocr_text"),
                        shape_type=shape_type,
                        flags=dict(sd.get("flags") or {"ocr": True}),
                        group_id=sd.get("group_id"),
                        description=str(sd.get("description") or ""),
                    )
                    shp.points = [
                        QtCore.QPointF(float(pt[0]), float(pt[1]))
                        for pt in (sd.get("points") or [])
                    ]
                    other_meta = {
                        k: v
                        for k, v in sd.items()
                        if k
                        not in {
                            "label",
                            "points",
                            "shape_type",
                            "flags",
                            "group_id",
                            "description",
                            "visible",
                        }
                    }
                    if other_meta:
                        shp.other_data = other_meta
                    if hasattr(shp, "close"):
                        shp.close()
                    new_shapes.append(shp)

                if replace_existing:
                    preserved = [
                        s.copy()
                        for s in canvas.shapes
                        if not (
                            bool((getattr(s, "flags", None) or {}).get("ocr"))
                            or bool(
                                (getattr(s, "other_data", None) or {}).get("ocr_model")
                            )
                        )
                    ]
                    self.loadShapes(preserved + new_shapes, replace=True)
                elif new_shapes:
                    self.loadShapes(new_shapes, replace=False)

                if new_shapes or replace_existing:
                    self.setDirty()
                    bar = self.statusBar() if hasattr(self, "statusBar") else None
                    if bar is not None:
                        bar.showMessage(
                            self.tr("OCRia-nano-1 added %d shape(s).")
                            % len(new_shapes),
                            5000,
                        )
                return len(new_shapes)

            def _jump_to_frame(frame_idx: int) -> None:
                setter = getattr(self, "set_frame_number", None)
                if callable(setter):
                    num_frames = int(getattr(self, "num_frames", 0) or 0)
                    if num_frames <= 0 or 0 <= int(frame_idx) < num_frames:
                        setter(int(frame_idx))

            def _get_current_frame_token() -> tuple[object, object, object]:
                return (
                    getattr(self, "filename", None),
                    getattr(self, "video_file", None),
                    getattr(
                        self,
                        "current_frame_index",
                        getattr(self, "frame_index", None),
                    ),
                )

            dialog = getattr(self, "_ocr_studio_dialog", None)
            if dialog is None:
                dialog = OcrStudioDialog(
                    initial_tab=initial_tab,
                    current_image_getter=_get_current_image,
                    current_roi_getter=_get_selected_roi,
                    current_video_getter=lambda: getattr(self, "video_file", None),
                    current_pdf_getter=_get_current_pdf,
                    frame_token_getter=_get_current_frame_token,
                    apply_shapes_callback=_apply_ocr_shapes,
                    parent=self,
                )
                dialog.studio.jumpToFrameRequested.connect(_jump_to_frame)
                dialog.finished.connect(
                    lambda *_: setattr(self, "_ocr_studio_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(self, "_ocr_studio_dialog", None)
                )
                self._ocr_studio_dialog = dialog
            else:
                dialog.studio.refresh()
                dialog.studio.select_tab(initial_tab)

            dialog.show()
            dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
            dialog.raise_()
            dialog.activateWindow()
        except Exception as exc:
            logger.debug("Could not open OCR Studio: %s", exc)

    def _add_real_time_stamps(self):
        existing_thread = getattr(self, "_timestamp_annotator_thread", None)
        if existing_thread is not None and existing_thread.isRunning():
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Busy"),
                self.tr("Timestamp annotation is already running."),
            )
            return

        start_dir = (
            str(Path(self.video_file).parent)
            if getattr(self, "video_file", None)
            else getattr(self, "lastOpenDir", None) or str(Path.home())
        )
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, self.tr("Select folder to annotate"), start_dir
        )
        if not folder:
            return

        class _TimestampAnnotatorWorker(QtCore.QObject):
            finished = QtCore.Signal(dict)
            failed = QtCore.Signal(str)

            def __init__(self, target_folder: str) -> None:
                super().__init__()
                self._target_folder = target_folder

            @QtCore.Slot()
            def run(self) -> None:
                try:
                    from annolid.postprocessing.video_timestamp_annotator import (
                        process_directory,
                    )

                    stats = process_directory(Path(self._target_folder))
                    self.finished.emit(dict(stats or {}))
                except Exception as exc:
                    self.failed.emit(str(exc))

        from annolid.gui.qt_threads import attach_worker_to_thread

        worker = _TimestampAnnotatorWorker(folder)

        def _cleanup() -> None:
            if getattr(self, "_timestamp_annotator_thread", None) is thread:
                self._timestamp_annotator_thread = None
                self._timestamp_annotator_worker = None
                self._timestamp_annotator_bridge = None

        thread, bridge = attach_worker_to_thread(
            worker,
            owner=self,
            on_thread_finished=_cleanup,
        )

        def _on_finished(stats: dict) -> None:
            updated = int(stats.get("updated", 0))
            csvs_found = int(stats.get("csvs_found", 0))
            skipped = int(stats.get("skipped", 0))
            unmatched = int(stats.get("unmatched", 0))
            if hasattr(self, "status"):
                self.status(
                    f"Real-time timestamps updated for {updated}/{csvs_found} CSV(s)."
                )
            if csvs_found == 0:
                QtWidgets.QMessageBox.warning(
                    self,
                    self.tr("No CSV Files Found"),
                    f"{self.tr('No CSV files were found in:')}\n{folder}",
                )
            elif updated == 0:
                QtWidgets.QMessageBox.warning(
                    self,
                    self.tr("No CSVs Updated"),
                    (
                        f"{self.tr('No CSVs were updated in:')}\n{folder}\n\n"
                        f"CSVs found: {csvs_found}, skipped: {skipped}, unmatched: {unmatched}"
                    ),
                )
            else:
                QtWidgets.QMessageBox.information(
                    self,
                    self.tr("Done"),
                    (
                        f"{self.tr('Timestamp annotation complete in:')}\n{folder}\n\n"
                        f"Updated: {updated}/{csvs_found} CSV(s) "
                        f"(skipped: {skipped}, unmatched: {unmatched})"
                    ),
                )

        def _on_failed(err_text: str) -> None:
            QtWidgets.QMessageBox.critical(
                self,
                self.tr("Error"),
                f"{self.tr('Failed to add real-time stamps:')}\n{err_text}",
            )

        thread.started.connect(worker.run)
        bridge.connect(worker.finished, _on_finished, arity=1)
        bridge.connect(worker.failed, _on_failed, arity=1)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        worker.failed.connect(thread.quit, QtCore.Qt.DirectConnection)

        self._timestamp_annotator_thread = thread
        self._timestamp_annotator_worker = worker
        self._timestamp_annotator_bridge = bridge
        if hasattr(self, "status"):
            self.status(f"Annotating real-time timestamps in {folder}...")
        thread.start()

    def convert_sleap_h5_to_labelme(self):
        from annolid.gui.widgets.convert_sleap_dialog import ConvertSleapDialog

        convert_sleap_h5_widget = ConvertSleapDialog(parent=self)
        convert_sleap_h5_widget.exec_()

    def convert_deeplabcut_csv_to_labelme(self):
        from annolid.gui.widgets.convert_deeplabcut_dialog import ConvertDLCDialog

        convert_deeplabcut_widget = ConvertDLCDialog(parent=self)
        convert_deeplabcut_widget.exec_()

    def convert_labelme2yolo_format(self):
        from annolid.gui.widgets import convert_labelme2yolo

        convert_labelme2yolo_widget = convert_labelme2yolo.YOLOConverterWidget()
        convert_labelme2yolo_widget.exec_()

    def batch_rename_shape_labels(self) -> None:
        from annolid.gui.widgets.batch_relabel_dialog import BatchRelabelDialog

        start_dir = (
            getattr(self, "annotation_dir", None)
            or getattr(self, "lastOpenDir", None)
            or str(Path.cwd())
        )
        dlg = BatchRelabelDialog(initial_root=start_dir, parent=self)
        dlg.exec_()

        # If dashboard is open, refresh to reflect bulk relabel updates.
        try:
            dialog = getattr(self, "_labeling_progress_dashboard_dialog", None)
            dashboard = getattr(dialog, "dashboard", None)
            if dashboard is not None:
                dashboard.refresh_stats()
        except Exception:
            logger.debug(
                "Failed to refresh dashboard after batch relabel.", exc_info=True
            )

    def open_identity_governor_dialog(
        self, *, annotation_dir: str | Path | None = None
    ) -> None:
        from annolid.gui.widgets.identity_governor_dialog import (
            IdentityGovernorDialog,
        )

        try:
            dialog = getattr(self, "_identity_governor_dialog", None)
            if dialog is None:
                initial_root = None
                if annotation_dir and str(annotation_dir).strip():
                    initial_root = Path(str(annotation_dir)).expanduser().resolve()
                elif getattr(self, "video_results_folder", None):
                    initial_root = Path(self.video_results_folder).resolve()
                elif getattr(self, "annotation_dir", None):
                    initial_root = Path(self.annotation_dir).resolve()
                elif getattr(self, "lastOpenDir", None):
                    initial_root = Path(str(self.lastOpenDir)).resolve()
                else:
                    initial_root = Path.cwd()

                dialog = IdentityGovernorDialog(
                    initial_annotation_dir=initial_root,
                    parent=self,
                )
                dialog.jump_to_frame_requested.connect(
                    self._on_identity_governor_jump_to_frame
                )
                dialog.repair_applied.connect(self._on_identity_governor_repair_applied)
                dialog.finished.connect(
                    lambda *_: setattr(self, "_identity_governor_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(self, "_identity_governor_dialog", None)
                )
                self._identity_governor_dialog = dialog
            elif annotation_dir and str(annotation_dir).strip():
                resolved_target = str(Path(str(annotation_dir)).expanduser().resolve())
                if hasattr(dialog, "annotation_dir_edit"):
                    dialog.annotation_dir_edit.setText(resolved_target)
                    inspect_fn = getattr(dialog, "_inspect_current_folder", None)
                    if callable(inspect_fn):
                        inspect_fn(quiet=True)

            dialog.show()
            dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
            dialog.raise_()
            dialog.activateWindow()
            QtWidgets.QApplication.processEvents()
        except Exception as exc:
            logger.debug("Could not open identity governor dialog: %s", exc)

    def _on_identity_governor_jump_to_frame(self, frame_number: int) -> None:
        try:
            if hasattr(self, "set_frame_number"):
                self.set_frame_number(int(frame_number))
        except Exception:
            logger.debug(
                "Failed to jump to frame %s from Identity Governor.",
                frame_number,
                exc_info=True,
            )

    def _on_identity_governor_repair_applied(self, result: object) -> None:
        from annolid.infrastructure import AnnotationStore

        try:
            AnnotationStore.invalidate_cache()
        except Exception:
            logger.debug(
                "Failed to invalidate AnnotationStore cache after identity repair.",
                exc_info=True,
            )

        try:
            repaired_dir = (
                getattr(result, "annotation_dir", None)
                or getattr(result, "output_path", None)
                or getattr(result, "pose_source", None)
            )
            active_dir = getattr(self, "video_results_folder", None) or getattr(
                self, "annotation_dir", None
            )
            same_folder = False
            if repaired_dir and active_dir:
                same_folder = (
                    Path(repaired_dir).expanduser().resolve()
                    == Path(active_dir).expanduser().resolve()
                )
            if (
                same_folder
                and not bool(getattr(self, "dirty", False))
                and hasattr(self, "set_frame_number")
                and getattr(self, "frame_number", None) is not None
            ):
                self.set_frame_number(int(self.frame_number))
        except Exception:
            logger.debug(
                "Failed to reload active frame after identity repair.", exc_info=True
            )

        try:
            dashboard_dialog = getattr(
                self, "_labeling_progress_dashboard_dialog", None
            )
            dashboard = getattr(dashboard_dialog, "dashboard", None)
            if dashboard is not None:
                dashboard.refresh_stats()
        except Exception:
            logger.debug(
                "Failed to refresh dashboard after identity repair.", exc_info=True
            )

    def open_pose_schema_dialog(self):
        point_labels = [
            getattr(shape, "label", None)
            for shape in getattr(self.canvas, "shapes", []) or []
            if str(getattr(shape, "shape_type", "")).lower() == "point"
            and getattr(shape, "label", None)
        ]
        uniq_labels = extract_labels_from_uniq_label_list(
            getattr(self, "uniqLabelList", None)
        )
        seq_labels = []
        try:
            widget = getattr(self, "keypoint_sequence_widget", None)
            if widget is not None:
                seq_labels = list(getattr(widget, "keypoint_order", lambda: [])() or [])
        except Exception:
            seq_labels = []
        keypoints = merge_keypoint_lists(seq_labels, point_labels, uniq_labels)

        start_dir = (
            str(self.video_results_folder)
            if getattr(self, "video_results_folder", None)
            else getattr(self, "outputDir", None)
            or getattr(self, "lastOpenDir", None)
            or str(Path.home())
        )

        found_schema = find_pose_schema_in_dir(start_dir)
        default_path = (
            str(found_schema)
            if found_schema is not None
            else str(Path(start_dir) / "pose_schema.json")
        )
        widget = getattr(self, "keypoint_sequence_widget", None)
        dock = getattr(self, "keypoint_sequence_dock", None)
        if widget is None:
            QtWidgets.QMessageBox.warning(
                self,
                "Pose Manager Unavailable",
                "Keypoint sequencer dock is not available in this window.",
            )
            return

        schema = self._pose_schema
        if (
            schema is None
            and self.project_schema
            and getattr(self.project_schema, "pose_schema", None)
        ):
            try:
                schema = PoseSchema.from_dict(self.project_schema.pose_schema)  # type: ignore[arg-type]
            except Exception:
                schema = None

        schema_path = getattr(self, "_pose_schema_path", None) or default_path
        loaded_from_disk = False
        if schema is None and schema_path and Path(schema_path).expanduser().is_file():
            try:
                loaded_from_disk = bool(
                    widget.load_schema_from_path(str(schema_path), quiet=True)
                )
            except Exception:
                loaded_from_disk = False

        if not loaded_from_disk:
            widget.set_pose_schema(schema, schema_path)
            if schema is None:
                widget.load_keypoints_from_labels(keypoints)
            elif point_labels:
                # Only merge observed point keypoint labels into an existing schema
                # so non-keypoint polygon/zone labels do not pollute the skeleton.
                widget.load_keypoints_from_labels(point_labels)

        if dock is not None:
            try:
                dock.show()
                dock.raise_()
            except (RuntimeError, AttributeError, TypeError):
                logger.debug(
                    "Failed to show or raise pose schema dock",
                    exc_info=True,
                )

    def _persist_pose_schema_to_project_schema(
        self, schema: PoseSchema, schema_path: str
    ) -> None:
        project_schema = self.project_schema or default_behavior_spec()
        project_path = self.project_schema_path
        if project_path is None:
            if self.video_file:
                project_path = (
                    Path(self.video_file).with_suffix("") / DEFAULT_SCHEMA_FILENAME
                )
            else:
                project_path = Path.cwd() / DEFAULT_SCHEMA_FILENAME

        try:
            project_path.parent.mkdir(parents=True, exist_ok=True)
            stored_path = schema_path
            try:
                stored_path = str(
                    Path(schema_path)
                    .resolve()
                    .relative_to(project_path.parent.resolve())
                )
            except Exception:
                stored_path = schema_path

            project_schema.pose_schema_path = stored_path
            project_schema.pose_schema = schema.to_dict()
            save_behavior_spec(project_schema, project_path)
            self.project_schema = project_schema
            self.project_schema_path = project_path
        except Exception:
            logger.debug(
                "Failed to persist pose schema into project schema.", exc_info=True
            )

    def extract_and_save_shape_keypoints(self):
        from annolid.gui.widgets.extract_keypoints_dialog import (
            ExtractShapeKeyPointsDialog,
        )

        start_dir = (
            getattr(self, "video_results_folder", None)
            or getattr(self, "annotation_dir", None)
            or getattr(self, "lastOpenDir", None)
        )
        extract_shape_keypoints_dialog = ExtractShapeKeyPointsDialog(
            parent=self, start_dir=start_dir
        )
        extract_shape_keypoints_dialog.exec_()

    def place_preference_analyze(self):
        from annolid.gui.widgets.place_preference_dialog import TrackingAnalyzerDialog

        existing_dialog = getattr(self, "_zone_analysis_dialog", None)
        if isinstance(existing_dialog, TrackingAnalyzerDialog):
            existing_dialog.apply_session_context()
            existing_dialog.show()
            existing_dialog.raise_()
            existing_dialog.activateWindow()
            return

        place_preference_analyze_widget = TrackingAnalyzerDialog(
            parent=self,
            video_path=str(getattr(self, "video_file", "") or "").strip() or None,
            zone_path=str(getattr(self, "zone_path", "") or "").strip() or None,
            zone_policy_path=str(getattr(self, "zone_policy_path", "") or "").strip()
            or None,
            fps=getattr(self, "fps", None),
        )
        place_preference_analyze_widget.setModal(False)
        place_preference_analyze_widget.setWindowModality(QtCore.Qt.NonModal)
        place_preference_analyze_widget.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
        self._zone_analysis_dialog = place_preference_analyze_widget
        place_preference_analyze_widget.destroyed.connect(
            lambda *_: setattr(self, "_zone_analysis_dialog", None)
        )
        place_preference_analyze_widget.show()
        place_preference_analyze_widget.raise_()
        place_preference_analyze_widget.activateWindow()

    def place_preference_analyze_auto(self):
        from annolid.gui.widgets.place_preference_dialog import TrackingAnalyzerDialog

        if self.video_file is not None:
            analyzer_dialog = TrackingAnalyzerDialog()
            analyzer_dialog.run_analysis_without_gui(
                self.video_file, self.zone_path, self.fps
            )

    def convert_labelme_json_to_csv(self):
        from annolid.gui.widgets.convert_labelme2csv_dialog import (
            LabelmeJsonToCsvDialog,
        )

        convert_labelme_json_to_csv_widget = LabelmeJsonToCsvDialog()
        convert_labelme_json_to_csv_widget.exec_()

    def about_annolid_and_system_info(self):
        from annolid.gui.widgets.about_dialog import SystemInfoDialog

        about_annolid_dialog = SystemInfoDialog()
        about_annolid_dialog.exec_()

    def tutorial(self):
        url = "https://github.com/healthonrails/annolid/tree/main/docs/tutorials"
        webbrowser.open(url)
