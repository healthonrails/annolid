from __future__ import annotations

from pathlib import Path
from typing import Optional, TYPE_CHECKING

from qtpy import QtCore, QtWidgets
from qtpy.QtCore import Qt

from annolid.gui.widgets.pdf_viewer import PdfViewerWidget
from annolid.gui.widgets.pdf_controls import PdfControlsWidget
from annolid.gui.widgets.pdf_reader_controls import PdfReaderControlsWidget
from annolid.gui.widgets.pdf_reading_log import PdfReadingLogWidget
from annolid.gui.widgets.pdf_settings_popover import (
    PdfRecentFilesPanel,
    PdfSettingsPopover,
)
from annolid.gui.widgets.tts_controls import TtsControlsWidget
from annolid.services.pdf_parsing import (
    detect_document_language,
    extract_pdf_sections,
    extract_pdf_text,
    extract_pdf_text_sample,
)
from annolid.gui.qt_threads import safe_single_shot
from annolid.utils.logger import logger

if TYPE_CHECKING:
    from annolid.gui.app import AnnolidWindow


class PdfManager(QtCore.QObject):
    """Encapsulates PDF viewer, controls, and docks wiring for the main window."""

    _RECENT_PDFS_KEY = "pdf/recent_files"
    _RECENT_PDFS_LIMIT = 40

    def __init__(
        self, window: "AnnolidWindow", viewer_stack: QtWidgets.QStackedWidget
    ) -> None:
        super().__init__(window)
        self.window = window
        self.viewer_stack = viewer_stack
        self.pdf_viewer: Optional[PdfViewerWidget] = None
        self.pdf_tts_dock: Optional[QtWidgets.QDockWidget] = None
        self.pdf_tts_controls: Optional[TtsControlsWidget] = None
        self.pdf_controls_dock: Optional[QtWidgets.QDockWidget] = None
        self.pdf_controls_widget: Optional[PdfControlsWidget] = None
        self.pdf_reader_dock: Optional[QtWidgets.QDockWidget] = None
        self.pdf_reader_controls: Optional[PdfReaderControlsWidget] = None
        self.pdf_log_dock: Optional[QtWidgets.QDockWidget] = None
        self.pdf_log_widget: Optional[PdfReadingLogWidget] = None
        self.pdf_settings_popover: Optional[PdfSettingsPopover] = None
        self.pdf_recent_files_panel: Optional[PdfRecentFilesPanel] = None
        self._pdf_files: list[str] = []
        self._pdf_file_signals_connected = False
        self._hidden_docks: list[QtWidgets.QDockWidget] = []
        self._labelme_file_selection_disabled = False
        self._load_recent_pdfs()

    def _settings(self) -> Optional[QtCore.QSettings]:
        return getattr(self.window, "settings", None)

    def _load_recent_pdfs(self) -> None:
        settings = self._settings()
        if settings is None:
            return
        try:
            raw = settings.value(self._RECENT_PDFS_KEY, [])
        except Exception:
            raw = []
        paths: list[str] = []
        if isinstance(raw, (list, tuple)):
            paths = [str(p) for p in raw if p]
        elif isinstance(raw, str) and raw.strip():
            # Backwards/portable: allow comma-separated or JSON list payloads.
            text = raw.strip()
            if text.startswith("[") and text.endswith("]"):
                try:
                    import json

                    loaded = json.loads(text)
                    if isinstance(loaded, list):
                        paths = [str(p) for p in loaded if p]
                except Exception:
                    paths = []
            if not paths:
                paths = [p.strip() for p in text.split(",") if p.strip()]

        cleaned: list[str] = []
        seen: set[str] = set()
        for p in paths:
            try:
                resolved = str(Path(p).expanduser().resolve())
            except Exception:
                resolved = str(p)
            if not resolved or resolved in seen:
                continue
            try:
                if not Path(resolved).exists():
                    continue
            except Exception:
                continue
            seen.add(resolved)
            cleaned.append(resolved)
        self._pdf_files = cleaned[-self._RECENT_PDFS_LIMIT :]

    def _save_recent_pdfs(self) -> None:
        settings = self._settings()
        if settings is None:
            return
        try:
            settings.setValue(self._RECENT_PDFS_KEY, list(self._pdf_files))
        except Exception as exc:
            logger.debug("Failed saving recent PDFs setting: %s", exc)

    def _prune_missing_recent_pdfs(self) -> None:
        before = list(self._pdf_files)
        kept: list[str] = []
        for raw in before:
            text = str(raw or "").strip()
            if not text:
                continue
            try:
                candidate = Path(text)
                if not candidate.exists() or not candidate.is_file():
                    continue
            except Exception:
                continue
            kept.append(text)
        if kept != before:
            self._pdf_files = kept[-self._RECENT_PDFS_LIMIT :]
            self._save_recent_pdfs()

    def _remove_recent_pdf(self, pdf_path: str) -> None:
        value = str(pdf_path or "").strip()
        if not value:
            return
        try:
            resolved = str(Path(value).expanduser().resolve())
        except Exception:
            resolved = value
        updated = [p for p in self._pdf_files if str(p).strip() != resolved]
        if updated == self._pdf_files:
            return
        self._pdf_files = updated[-self._RECENT_PDFS_LIMIT :]
        self._save_recent_pdfs()
        self._populate_pdf_file_list()

    # ------------------------------------------------------------------ setup
    def ensure_pdf_viewer(self) -> PdfViewerWidget:
        if self.pdf_viewer is None:
            viewer = PdfViewerWidget(self.window)
            viewer.page_changed.connect(self._on_page_changed)
            viewer.page_changed.connect(self._update_pdf_controls_page)
            viewer.zoom_changed.connect(self._update_pdf_controls_zoom)
            viewer.controls_enabled_changed.connect(
                self._on_pdf_controls_enabled_changed
            )
            viewer.reader_state_changed.connect(self._on_reader_state_changed)
            viewer.reader_sentence_changed.connect(self._on_reader_sentence_changed)
            viewer.reader_availability_changed.connect(
                self._on_reader_availability_changed
            )
            viewer.reading_log_event.connect(self._on_reading_log_event)
            viewer.keyword_config_changed.connect(self._on_keyword_config_changed)
            viewer.ocr_status_changed.connect(self._on_ocr_status_changed)
            viewer.panel_toggle_requested.connect(self.toggle_pdf_panel)
            self.viewer_stack.addWidget(viewer)
            self.pdf_viewer = viewer
        return self.pdf_viewer

    def _build_reader_controls_widget(
        self, parent: Optional[QtWidgets.QWidget]
    ) -> PdfReaderControlsWidget:
        controls = PdfReaderControlsWidget(parent)
        controls.reader_enabled_changed.connect(self._set_reader_enabled)
        controls.skip_fillers_changed.connect(self._set_skip_fillers_enabled)
        controls.pdfjs_mode_requested.connect(self._set_reader_pdfjs_mode)
        controls.read_page_requested.connect(self._read_current_pdf_page)
        controls.pause_resume_requested.connect(self._toggle_reader_pause_resume)
        controls.stop_requested.connect(self._stop_reader)
        controls.previous_requested.connect(self._reader_prev_sentence)
        controls.next_requested.connect(self._reader_next_sentence)
        controls.keywords_changed.connect(self._set_highlight_keywords)
        controls.keyword_highlighting_changed.connect(
            self._set_keyword_highlighting_enabled
        )
        controls.auto_keywords_changed.connect(
            self._set_auto_keyword_highlighting_enabled
        )
        controls.ocr_assist_changed.connect(self._set_ocr_assist_enabled)
        controls.ocr_current_page_requested.connect(
            self._ocr_current_pdf_page_in_viewer
        )
        return controls

    def _build_tts_controls_widget(
        self, parent: Optional[QtWidgets.QWidget]
    ) -> tuple[QtWidgets.QWidget, TtsControlsWidget]:
        controls = TtsControlsWidget(parent)
        open_voice_fn = getattr(self.window, "open_voice_studio", None)
        if callable(open_voice_fn):
            controls.openVoiceStudioRequested.connect(
                lambda: open_voice_fn(initial_tab="voice")
            )
        container = QtWidgets.QWidget(parent)
        lay = QtWidgets.QVBoxLayout(container)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)
        lay.addWidget(controls, alignment=Qt.AlignTop)
        lay.addStretch(1)
        container.setLayout(lay)
        return container, controls

    def _build_page_controls_widget(
        self, parent: Optional[QtWidgets.QWidget]
    ) -> PdfControlsWidget:
        controls = PdfControlsWidget(parent)
        controls.previous_requested.connect(self._pdf_prev_page)
        controls.next_requested.connect(self._pdf_next_page)
        controls.page_requested.connect(self._pdf_go_to_page)
        controls.rotation_requested.connect(self._pdf_rotate_clockwise)
        controls.reset_zoom_requested.connect(self._pdf_reset_zoom)
        controls.fit_width_requested.connect(self._pdf_fit_width)
        controls.zoom_changed.connect(self._pdf_set_zoom)
        controls.find_requested.connect(self._pdf_toggle_find)
        controls.outline_requested.connect(self._pdf_toggle_outline)
        controls.ocr_pages_requested.connect(self._ocr_current_pdf_in_canvas)
        return controls

    def _build_log_widget(
        self, parent: Optional[QtWidgets.QWidget]
    ) -> PdfReadingLogWidget:
        widget = PdfReadingLogWidget(parent)
        widget.entry_activated.connect(self._on_log_entry_activated)
        widget.clear_requested.connect(self._clear_pdf_reading_log)
        return widget

    def ensure_pdf_settings_popover(self) -> PdfSettingsPopover:
        """Create the on-demand floating PDF settings popover (kept hidden by default)."""
        if self.pdf_settings_popover is None:
            anchor = self.pdf_viewer or self.viewer_stack
            popover = PdfSettingsPopover(self.window, anchor_widget=anchor)
            popover.visibility_changed.connect(
                self._on_settings_popover_visibility_changed
            )

            reader_controls = self._build_reader_controls_widget(popover)
            tts_container, tts_controls = self._build_tts_controls_widget(popover)
            page_controls = self._build_page_controls_widget(popover)
            log_widget = self._build_log_widget(popover)
            files_panel = PdfRecentFilesPanel(popover)
            files_panel.pdf_selected.connect(self._open_recent_pdf_from_popover)
            files_panel.open_pdf_requested.connect(self._trigger_open_pdf_dialog)

            popover.set_tab_widget("reader", reader_controls, scrollable=True)
            popover.set_tab_widget("voice", tts_container, scrollable=True)
            popover.set_tab_widget("view", page_controls, scrollable=True)
            popover.set_tab_widget("log", log_widget, scrollable=False)
            popover.set_tab_widget("files", files_panel, scrollable=False)

            self.pdf_settings_popover = popover
            self.pdf_reader_controls = reader_controls
            self.pdf_tts_controls = tts_controls
            self.pdf_controls_widget = page_controls
            self.pdf_log_widget = log_widget
            self.pdf_recent_files_panel = files_panel
        else:
            self.pdf_settings_popover.set_anchor_widget(
                self.pdf_viewer or self.viewer_stack
            )

        self._sync_pdf_reader_state()
        self._sync_pdf_controls_state()
        self._sync_pdf_log_entries()
        self._sync_recent_files_panel()
        return self.pdf_settings_popover

    def toggle_pdf_panel(self, panel_key: str = "reader") -> bool:
        """Toggle the floating PDF settings popover for ``panel_key``."""
        popover = self.ensure_pdf_settings_popover()
        return popover.toggle_tab(panel_key)

    def open_pdf_panel(self, panel_key: str = "reader") -> None:
        """Open the floating PDF settings popover on ``panel_key``."""
        popover = self.ensure_pdf_settings_popover()
        popover.open_tab(panel_key)

    def close_pdf_settings_popover(self) -> None:
        """Hide the floating PDF settings popover if open."""
        popover = self.pdf_settings_popover
        if popover is not None:
            popover.close_popover()

    def shutdown(self) -> None:
        """Stop TTS/OCR workers, dispose the floating popover, and close the PDF viewer."""
        controls = self.pdf_tts_controls
        if controls is not None:
            shutdown_fn = getattr(controls, "shutdown_workers", None)
            if callable(shutdown_fn):
                try:
                    shutdown_fn(timeout_ms=500)
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed shutting down PDF TTS controls during shutdown: %s",
                        exc,
                    )
        popover = self.pdf_settings_popover
        if popover is not None:
            self.pdf_settings_popover = None
            try:
                popover.dispose()
                popover.deleteLater()
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed disposing PDF settings popover during shutdown: %s", exc
                )
        viewer = self.pdf_viewer
        if viewer is not None:
            try:
                viewer.close()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed closing PDF viewer during shutdown: %s", exc)

    def _on_settings_popover_visibility_changed(
        self, visible: bool, active_tab: str
    ) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.set_active_panel_indicator(active_tab if visible else "")

    def _open_recent_pdf_from_popover(self, pdf_path: str) -> None:
        self.close_pdf_settings_popover()
        if not pdf_path or not Path(pdf_path).exists():
            self._remove_recent_pdf(pdf_path)
            return
        self.show_pdf_in_viewer(pdf_path)

    def _trigger_open_pdf_dialog(self) -> None:
        self.close_pdf_settings_popover()
        for attr in ("openPdf", "open_pdf", "openFile"):
            fn = getattr(self.window, attr, None)
            if callable(fn):
                try:
                    fn()
                    return
                except Exception as exc:
                    logger.debug("Failed triggering %s from PDF popover: %s", attr, exc)

    def _sync_recent_files_panel(self) -> None:
        panel = self.pdf_recent_files_panel
        if panel is None:
            return
        self._prune_missing_recent_pdfs()
        current = ""
        if self.pdf_viewer is not None:
            try:
                current = str(self.pdf_viewer.current_pdf_path() or "").strip()
            except Exception:
                current = ""
        panel.set_files(self._pdf_files, current_path=current)

    @staticmethod
    def _wrap_dock_scroll(
        dock: QtWidgets.QDockWidget, inner: QtWidgets.QWidget
    ) -> QtWidgets.QScrollArea:
        scroll = QtWidgets.QScrollArea(dock)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setWidget(inner)
        return scroll

    def ensure_pdf_tts_dock(self) -> None:
        if self.pdf_tts_dock is None:
            dock = QtWidgets.QDockWidget(self.window.tr("Voice & TTS"), self.window)
            dock.setObjectName("PdfTtsDock")
            dock.setFeatures(
                QtWidgets.QDockWidget.DockWidgetMovable
                | QtWidgets.QDockWidget.DockWidgetFloatable
                | QtWidgets.QDockWidget.DockWidgetClosable
            )
            container, controls = self._build_tts_controls_widget(dock)
            dock.setWidget(self._wrap_dock_scroll(dock, container))
            self.window.addDockWidget(Qt.RightDockWidgetArea, dock)
            self.pdf_tts_dock = dock
            self.pdf_tts_controls = controls
        if self.pdf_tts_dock is not None:
            self.pdf_tts_dock.show()
        self._connect_file_list_signals()

    def ensure_pdf_controls_dock(self) -> None:
        if self.pdf_controls_dock is None:
            dock = QtWidgets.QDockWidget(self.window.tr("Page & View"), self.window)
            dock.setObjectName("PdfControlsDock")
            dock.setFeatures(
                QtWidgets.QDockWidget.DockWidgetMovable
                | QtWidgets.QDockWidget.DockWidgetFloatable
                | QtWidgets.QDockWidget.DockWidgetClosable
            )
            controls = self._build_page_controls_widget(dock)
            dock.setWidget(self._wrap_dock_scroll(dock, controls))
            self.window.addDockWidget(Qt.RightDockWidgetArea, dock)
            self.pdf_controls_dock = dock
            self.pdf_controls_widget = controls

        if self.pdf_controls_dock is not None:
            self.pdf_controls_dock.show()
        self._sync_pdf_controls_state()

    def ensure_pdf_reader_dock(self) -> None:
        if self.pdf_reader_dock is None:
            dock = QtWidgets.QDockWidget(self.window.tr("PDF Reader"), self.window)
            dock.setObjectName("PdfReaderDock")
            dock.setFeatures(
                QtWidgets.QDockWidget.DockWidgetMovable
                | QtWidgets.QDockWidget.DockWidgetFloatable
                | QtWidgets.QDockWidget.DockWidgetClosable
            )
            controls = self._build_reader_controls_widget(dock)
            dock.setWidget(self._wrap_dock_scroll(dock, controls))
            self.window.addDockWidget(Qt.RightDockWidgetArea, dock)
            self.pdf_reader_dock = dock
            self.pdf_reader_controls = controls

        if self.pdf_reader_dock is not None:
            self.pdf_reader_dock.show()
        self._sync_pdf_reader_state()

    def ensure_pdf_log_dock(self) -> None:
        if self.pdf_log_dock is None:
            dock = QtWidgets.QDockWidget(self.window.tr("Reading Log"), self.window)
            dock.setObjectName("PdfReadingLogDock")
            dock.setFeatures(
                QtWidgets.QDockWidget.DockWidgetMovable
                | QtWidgets.QDockWidget.DockWidgetFloatable
                | QtWidgets.QDockWidget.DockWidgetClosable
            )
            widget = self._build_log_widget(dock)
            dock.setWidget(widget)
            self.window.addDockWidget(Qt.RightDockWidgetArea, dock)
            self.pdf_log_dock = dock
            self.pdf_log_widget = widget

        if self.pdf_log_dock is not None:
            self.pdf_log_dock.show()
        self._sync_pdf_log_entries()

    def _organize_pdf_docks(self) -> None:
        """Tabify PDF tool docks into a clean, uncluttered right sidebar."""
        ordered = [
            dock
            for dock in (
                self.pdf_reader_dock,
                self.pdf_tts_dock,
                self.pdf_controls_dock,
                self.pdf_log_dock,
            )
            if isinstance(dock, QtWidgets.QDockWidget)
        ]
        if not ordered:
            return
        try:
            set_tab_pos = getattr(self.window, "setTabPosition", None)
            if callable(set_tab_pos):
                set_tab_pos(Qt.RightDockWidgetArea, QtWidgets.QTabWidget.North)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed setting right dock tab position: %s", exc)
        anchor = ordered[0]
        tabify = getattr(self.window, "tabifyDockWidget", None)
        if callable(tabify):
            for other in ordered[1:]:
                try:
                    tabify(anchor, other)
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug("Failed tabifying PDF dock %s: %s", other, exc)
        try:
            anchor.show()
            anchor.raise_()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed raising primary PDF reader dock: %s", exc)

    def _connect_file_list_signals(self) -> None:
        if self._pdf_file_signals_connected:
            return
        widget = getattr(self.window, "fileListWidget", None)
        if widget is None:
            return
        try:
            widget.itemActivated.connect(self._handle_file_list_activation)
            self._pdf_file_signals_connected = True
        except Exception:
            self._pdf_file_signals_connected = False

    # ------------------------------------------------------------------ actions
    def show_pdf_in_viewer(self, pdf_path: str) -> None:
        """Load a PDF into the viewer and display it in place of the canvas."""
        requested_path = str(pdf_path or "").strip()
        if not requested_path:
            return
        candidate = Path(requested_path).expanduser()
        if not candidate.exists() or not candidate.is_file():
            self._remove_recent_pdf(str(candidate))
            logger.warning("Skipping missing PDF path: %s", candidate)
            QtWidgets.QMessageBox.warning(
                self.window,
                self.window.tr("PDF Missing"),
                self.window.tr("PDF file not found:\n%1").replace("%1", str(candidate)),
            )
            self.window._set_active_view("canvas")
            return

        viewer = self.ensure_pdf_viewer()
        try:
            viewer.load_pdf(str(candidate))
        except Exception as exc:  # pragma: no cover - user-facing dialog
            if isinstance(exc, FileNotFoundError):
                self._remove_recent_pdf(str(candidate))
                logger.warning("PDF no longer exists: %s", candidate)
                QtWidgets.QMessageBox.warning(
                    self.window,
                    self.window.tr("PDF Missing"),
                    self.window.tr("PDF file not found:\n%1").replace(
                        "%1", str(candidate)
                    ),
                )
                self.window._set_active_view("canvas")
                return
            logger.error("Failed to open PDF %s: %s", candidate, exc, exc_info=True)
            QtWidgets.QMessageBox.critical(
                self.window,
                self.window.tr("Failed to Open PDF"),
                self.window.tr("Could not open the selected PDF:\n%1").replace(
                    "%1", str(exc)
                ),
            )
            self.window._set_active_view("canvas")
            return

        self.window.video_loader = None
        self.window.filename = None

        def finalize_pdf_view():
            try:
                self.window._set_active_view("pdf")
            except Exception as e:
                logger.error("Failed to switch to PDF view: %s", e)
                return

            self._disable_labelme_file_selection()
            self._close_unrelated_docks_for_pdf()
            # Hide any legacy right-side PDF docks so the document uses full width by default.
            for dock in (
                self.pdf_tts_dock,
                self.pdf_controls_dock,
                self.pdf_reader_dock,
                self.pdf_log_dock,
            ):
                try:
                    if dock is not None:
                        dock.hide()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug("Failed hiding PDF dock on open: %s", exc)
            # Prepare floating on-demand settings popover (kept hidden until user clicks toolbar icons).
            self.ensure_pdf_settings_popover()
            self.close_pdf_settings_popover()
            # Pick a reasonable default TTS language/voice early so Voice settings reflect it immediately.
            self._auto_select_tts_from_pdf_language(str(candidate))
            try:
                if self.pdf_viewer is not None:
                    self.pdf_viewer.fit_to_width()
            except Exception as exc:
                logger.debug("Failed fitting PDF viewer to width: %s", exc)

        # Use a singleShot timer to ensure this happens after any pending state resets
        # (e.g. from closeFile or resetState triggered by side effects).
        safe_single_shot(self.window, 0, finalize_pdf_view)

        self._record_pdf_entry(str(candidate))
        self.window.lastOpenDir = str(candidate.parent)
        self.window.statusBar().showMessage(
            self.window.tr("Loaded PDF %1").replace("%1", candidate.name), 3000
        )
        try:
            close_action = getattr(getattr(self.window, "actions", None), "close", None)
            if close_action is not None:
                close_action.setEnabled(True)
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed enabling close action for PDF view: %s", exc)

    def close_pdf(self) -> None:
        """Close PDF view, close floating popover, restore docks, and return to canvas."""
        self.close_pdf_settings_popover()
        try:
            if self.pdf_viewer is not None:
                self.pdf_viewer.stop_reader()
                self.pdf_viewer.record_stop_event()
        except Exception as exc:
            logger.debug("Failed stopping PDF reader during close_pdf: %s", exc)
        # Restore docks hidden for PDF.
        self._restore_hidden_docks()
        self._restore_labelme_file_selection()
        # Hide PDF docks.
        for dock in (
            self.pdf_tts_dock,
            self.pdf_controls_dock,
            self.pdf_reader_dock,
            self.pdf_log_dock,
        ):
            try:
                if dock is not None:
                    dock.hide()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed hiding PDF dock during close_pdf: %s", exc)
        # Switch back to canvas.
        try:
            self.window._set_active_view("canvas")
        except Exception as exc:
            logger.debug(
                "Failed switching back to canvas view after close_pdf: %s", exc
            )

    # ------------------------------------------------------------------ slots/helpers
    def _on_page_changed(self, current: int, total: int) -> None:
        try:
            self.window.statusBar().showMessage(
                self.window.tr("PDF page %1 of %2")
                .replace("%1", str(current + 1))
                .replace("%2", str(total)),
                3000,
            )
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed showing PDF page status message: %s", exc)

    def _close_unrelated_docks_for_pdf(self) -> None:
        """Hide sidebar docks when viewing PDFs so the document fills the screen."""
        self._hidden_docks.clear()
        docks = [
            getattr(self.window, "file_dock", None),
            getattr(self.window, "behavior_log_dock", None),
            getattr(self.window, "behavior_controls_dock", None),
            getattr(self.window, "flag_dock", None),
            getattr(self.window, "audio_dock", None),
            getattr(self.window, "florence_dock", None),
            getattr(self.window, "video_dock", None),
            getattr(self.window, "label_dock", None),
            getattr(self.window, "shape_dock", None),
        ]
        for dock in docks:
            try:
                if dock is not None:
                    dock.hide()
                    self._hidden_docks.append(dock)
            except Exception:
                continue

    def _tighten_right_docks(self) -> None:
        """Shrink the right dock area to fit PDF tools by default."""
        docks: list[QtWidgets.QDockWidget] = []
        for attr in ("file_dock",):
            dock = getattr(self.window, attr, None)
            if isinstance(dock, QtWidgets.QDockWidget) and dock.isVisible():
                docks.append(dock)
        for dock in (
            self.pdf_tts_dock,
            self.pdf_controls_dock,
            self.pdf_reader_dock,
            self.pdf_log_dock,
        ):
            if isinstance(dock, QtWidgets.QDockWidget) and dock.isVisible():
                docks.append(dock)
        if not docks:
            return
        try:
            for dock in docks:
                w = dock.widget()
                if w is not None:
                    w.setSizePolicy(
                        QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Preferred
                    )
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed updating PDF right-dock size policy: %s", exc)
        widths: list[int] = []
        for dock in docks:
            try:
                hint = dock.sizeHint().width()
            except Exception:
                hint = 0
            try:
                if dock.widget() is not None:
                    hint = max(hint, dock.widget().sizeHint().width())
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("Failed computing PDF dock inner widget sizeHint: %s", exc)
            widths.append(int(hint) if hint else 0)
        target = max(widths) if widths else 0
        # Clamp to a comfortable narrow default; users can still resize manually.
        target = max(280, min(360, target + 16))
        try:
            self.window.resizeDocks(docks, [target] * len(docks), Qt.Horizontal)
        except Exception:
            # Fallback: set a minimum width on the PDF docks only.
            for dock in (
                self.pdf_tts_dock,
                self.pdf_controls_dock,
                self.pdf_reader_dock,
                self.pdf_log_dock,
            ):
                try:
                    if dock is not None:
                        dock.setMinimumWidth(target)
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed setting fallback minimum width on PDF dock: %s", exc
                    )

    def _restore_hidden_docks(self) -> None:
        """Show docks that were hidden for PDF viewing."""
        for dock in self._hidden_docks:
            try:
                dock.show()
            except Exception:
                continue
        self._hidden_docks.clear()

    def _disable_labelme_file_selection(self) -> None:
        """Prevent LabelMe's file list selection handler from firing on PDF items."""
        if self._labelme_file_selection_disabled:
            return
        widget = getattr(self.window, "fileListWidget", None)
        handler = getattr(self.window, "fileSelectionChanged", None)
        if widget is None or handler is None:
            return
        try:
            widget.itemSelectionChanged.disconnect(handler)
            self._labelme_file_selection_disabled = True
        except Exception:
            self._labelme_file_selection_disabled = False

    def _restore_labelme_file_selection(self) -> None:
        """Restore LabelMe's file list selection handler after closing PDFs."""
        if not self._labelme_file_selection_disabled:
            return
        widget = getattr(self.window, "fileListWidget", None)
        handler = getattr(self.window, "fileSelectionChanged", None)
        if widget is None or handler is None:
            self._labelme_file_selection_disabled = False
            return
        try:
            widget.itemSelectionChanged.connect(handler)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug(
                "Failed reconnecting fileListWidget selection handler: %s", exc
            )
        self._labelme_file_selection_disabled = False

    def _record_pdf_entry(self, pdf_path: str) -> None:
        try:
            resolved = str(Path(pdf_path).resolve())
        except Exception:
            resolved = pdf_path
        try:
            if not Path(resolved).exists():
                return
        except OSError as exc:
            logger.debug("Failed checking PDF file existence for %s: %s", resolved, exc)
        if resolved in self._pdf_files:
            try:
                self._pdf_files.remove(resolved)
            except ValueError:
                pass
        self._pdf_files.append(resolved)
        self._pdf_files = self._pdf_files[-self._RECENT_PDFS_LIMIT :]
        self._save_recent_pdfs()
        self._populate_pdf_file_list()

    def _auto_select_tts_from_pdf_language(self, pdf_path: str) -> None:
        controls = self.pdf_tts_controls
        if controls is None:
            return
        sample = self._extract_pdf_text_sample(pdf_path)
        lang = self._detect_kokoro_language(sample)
        if not lang:
            return
        # Preserve the user's chosen voice when already in the same language family.
        try:
            current = controls.current_settings()
            cur_lang = str(current.get("lang") or "").strip().lower()
            if cur_lang and cur_lang.split("-")[0] == lang.split("-")[0]:
                return
        except Exception as exc:
            logger.debug("Failed inspecting current TTS language settings: %s", exc)
        voice = self._suggest_default_voice(lang)
        try:
            controls.set_language_and_voice(lang=lang, voice=voice, persist=True)
        except Exception:
            return

    @staticmethod
    def _extract_pdf_text_sample(pdf_path: str) -> str:
        """Extract a small text sample to infer document language."""
        return extract_pdf_text_sample(pdf_path, max_pages=3, max_chars=12000)

    @staticmethod
    def _detect_kokoro_language(text: str) -> str:
        """Return a Kokoro language code best-effort (e.g. zh, ja, en-us)."""
        return detect_document_language(text)

    @staticmethod
    def _suggest_default_voice(lang: str) -> str:
        """Pick a reasonable default voice for the given Kokoro language code."""
        lang = (lang or "").strip().lower()
        try:
            from annolid.agents.kokoro_tts import (
                DEFAULT_VOICE,
                get_available_voices,
            )
        except Exception:
            return "af_sarah"

        voices = get_available_voices(lang=lang) or []
        if not voices:
            return DEFAULT_VOICE

        def first_with_prefix(prefixes: tuple[str, ...]) -> str:
            for v in voices:
                lv = str(v).strip().lower()
                if any(lv.startswith(p) for p in prefixes):
                    return str(v)
            return ""

        if lang.startswith("ja"):
            v = first_with_prefix(("j",))
            return v or DEFAULT_VOICE
        if lang.startswith("zh") or lang in {"cmn"}:
            v = first_with_prefix(("z",))
            return v or DEFAULT_VOICE
        if lang.startswith("en-gb") or lang == "en-gb":
            # Prefer "bf_*" (British female) if available.
            v = first_with_prefix(("bf_", "bm_", "b"))
            return v or DEFAULT_VOICE
        if lang.startswith("en"):
            # Prefer an American female voice when possible.
            v = first_with_prefix(("af_", "am_", "a"))
            return v or DEFAULT_VOICE
        # For languages without dedicated voices, keep a stable default.
        return DEFAULT_VOICE

    def _populate_pdf_file_list(self) -> None:
        self._prune_missing_recent_pdfs()
        self._sync_recent_files_panel()
        widget = getattr(self.window, "fileListWidget", None)
        if widget is None:
            return
        widget.clear()
        for path in self._pdf_files:
            name = Path(path).name
            item = QtWidgets.QListWidgetItem(name)
            item.setData(Qt.UserRole, path)
            item.setData(Qt.UserRole + 1, "pdf")
            item.setToolTip(path)
            widget.addItem(item)
        try:
            if hasattr(self.window, "_apply_file_dock_sort"):
                self.window._apply_file_dock_sort()
        except Exception as exc:
            logger.debug("Failed applying file dock sort for PDF list: %s", exc)
        if widget.count() > 0:
            widget.setCurrentRow(widget.count() - 1)

    @QtCore.Slot(QtWidgets.QListWidgetItem)
    def _handle_file_list_activation(self, item: QtWidgets.QListWidgetItem) -> None:
        if item is None:
            return
        kind = item.data(Qt.UserRole + 1)
        if kind != "pdf":
            return
        path = item.data(Qt.UserRole)
        if not path:
            return
        path_text = str(path).strip()
        if not path_text:
            return
        if not Path(path_text).exists():
            self._remove_recent_pdf(path_text)
            self.window.statusBar().showMessage(
                self.window.tr("PDF missing on disk: %1").replace(
                    "%1", Path(path_text).name
                ),
                4000,
            )
            return
        self.show_pdf_in_viewer(path_text)

    def _pdf_prev_page(self) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.previous_page()

    def _pdf_next_page(self) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.next_page()

    def _pdf_go_to_page(self, page_num: int) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.go_to_page(page_num)

    def _pdf_fit_width(self) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.fit_to_width()

    def _pdf_toggle_find(self) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.toggle_find_bar()

    def _pdf_toggle_outline(self) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.toggle_outline_panel()

    def _pdf_reset_zoom(self) -> None:
        if self.pdf_viewer is None:
            return
        self.pdf_viewer.reset_zoom()
        self._sync_pdf_controls_state()

    def _pdf_rotate_clockwise(self) -> None:
        if self.pdf_viewer is None:
            return
        self.pdf_viewer.rotate_clockwise()
        self._sync_pdf_controls_state()

    def _pdf_set_zoom(self, percent: float) -> None:
        if self.pdf_viewer is None:
            return
        self.pdf_viewer.set_zoom_percent(percent)
        self._sync_pdf_controls_state()

    def _ocr_current_pdf_in_canvas(self) -> None:
        """Open the active PDF on the canvas and run OCRia-nano-1 across all pages."""
        state = self.get_pdf_state()
        if not bool(state.get("has_pdf")):
            return
        pdf_path = str(state.get("path") or "").strip()
        if not pdf_path or not Path(pdf_path).is_file():
            return
        target_page_idx = max(0, int(state.get("current_page") or 1) - 1)

        self.close_pdf()

        open_video = getattr(self.window, "openVideo", None)
        if not callable(open_video):
            return
        open_video(
            from_video_list=True,
            video_path=pdf_path,
            programmatic_call=True,
        )
        opened_video = str(getattr(self.window, "video_file", "") or "").strip()
        if not opened_video:
            return

        try:
            if Path(opened_video).resolve() != Path(pdf_path).resolve():
                return
        except OSError:
            if opened_video != pdf_path:
                return

        ai_mgr = getattr(self.window, "ai_model_manager", None)
        if ai_mgr is not None and callable(getattr(ai_mgr, "refresh", None)):
            try:
                ai_mgr.refresh("OCRia-nano-1 (ONNX OCR)", force_discovery=False)
            except Exception as exc:
                logger.debug("Failed refreshing AI model manager for OCRia: %s", exc)

        if target_page_idx > 0:
            show_frame = getattr(self.window, "_show_frame_on_canvas", None)
            if callable(show_frame):
                try:
                    show_frame(target_page_idx)
                except Exception:
                    self.window.frame_number = target_page_idx
            else:
                self.window.frame_number = target_page_idx

        # Run OCR from page 0 across the full document while keeping the canvas on
        # the page the user was viewing when OCR completes.
        setattr(self.window, "_prediction_forced_start_frame", 0)
        predict_fn = getattr(self.window, "predict_from_next_frame", None)
        if callable(predict_fn):
            predict_fn()

    def _update_pdf_controls_page(self, current: int, total: int) -> None:
        if self.pdf_controls_widget is not None:
            self.pdf_controls_widget.set_page_info(current, total)

    def _update_pdf_controls_zoom(self, zoom_percent: int) -> None:
        if self.pdf_controls_widget is not None:
            self.pdf_controls_widget.set_zoom_percent(zoom_percent)

    def _on_pdf_controls_enabled_changed(self, enabled: bool) -> None:
        if self.pdf_controls_widget is not None:
            reason = (
                self.window.tr("Open a PDF in PDF.js mode to use page controls.")
                if not enabled
                else ""
            )
            self.pdf_controls_widget.set_controls_enabled(enabled, reason=reason)

    def _sync_pdf_controls_state(self) -> None:
        viewer = self.pdf_viewer
        controls = self.pdf_controls_widget
        if viewer is None or controls is None:
            return
        controls.set_controls_enabled(viewer.controls_enabled())
        controls.set_zoom_percent(viewer.current_zoom_percent())
        total = viewer.page_count()
        controls.set_page_info(viewer.current_page_index(), total)

    def _sync_pdf_reader_state(self) -> None:
        viewer = self.pdf_viewer
        controls = self.pdf_reader_controls
        if viewer is None or controls is None:
            return
        available, reason = viewer.reader_availability()
        controls.set_reader_available(available, reason=reason)
        controls.set_reader_enabled(viewer.reader_enabled())
        controls.set_skip_fillers_enabled(viewer.skip_fillers_enabled())
        controls.set_pdfjs_checked(viewer.force_pdfjs_enabled())
        state, current, total = viewer.reader_state()
        controls.set_reader_state(state, current, total)
        controls.set_current_sentence(viewer.current_reader_sentence())
        controls.set_keywords(viewer.highlight_keywords())
        controls.set_keyword_highlighting_enabled(viewer.keyword_highlighting_enabled())
        controls.set_auto_keywords_enabled(viewer.auto_keyword_highlighting_enabled())
        controls.set_ocr_assist_enabled(viewer.ocr_assist_enabled())
        controls.set_ocr_status(viewer.ocr_status_text())

    def _sync_pdf_log_entries(self) -> None:
        widget = self.pdf_log_widget
        if widget is None:
            return
        if self.pdf_viewer is None:
            widget.clear()
            return
        try:
            widget.set_entries(self.pdf_viewer.reading_log())
        except Exception:
            widget.clear()

    def _clear_pdf_reading_log(self) -> None:
        if self.pdf_viewer is not None:
            try:
                self.pdf_viewer.clear_reading_log()
            except Exception as exc:
                logger.debug("Failed clearing PDF viewer reading log: %s", exc)
        if self.pdf_log_widget is not None:
            self.pdf_log_widget.clear()

    def _on_log_entry_activated(self, entry: dict) -> None:
        if self.pdf_viewer is None:
            return
        try:
            self.pdf_viewer.activate_log_entry(entry)
        except Exception as exc:
            logger.debug("Failed activating PDF reading log entry: %s", exc)

    def _on_reading_log_event(self, entry: dict) -> None:
        if self.pdf_log_widget is None:
            return
        try:
            self.pdf_log_widget.add_entry(entry)
        except Exception as exc:
            logger.debug("Failed appending entry to PDF reading log widget: %s", exc)

    def _on_reader_state_changed(self, state: str, current: int, total: int) -> None:
        if self.pdf_reader_controls is not None:
            self.pdf_reader_controls.set_reader_state(state, current, total)

    def _on_reader_sentence_changed(self, sentence: str) -> None:
        if self.pdf_reader_controls is not None:
            self.pdf_reader_controls.set_current_sentence(sentence)

    def _on_reader_availability_changed(self, available: bool, reason: str) -> None:
        if self.pdf_reader_controls is not None:
            self.pdf_reader_controls.set_reader_available(available, reason=reason)
        self._sync_pdf_reader_state()

    def _set_reader_enabled(self, enabled: bool) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.set_reader_enabled(enabled)

    def _set_skip_fillers_enabled(self, enabled: bool) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.set_skip_fillers_enabled(enabled)

    def _read_current_pdf_page(self) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.read_current_page()

    def _set_reader_pdfjs_mode(self, enabled: bool) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.set_force_pdfjs(enabled)
        self._sync_pdf_reader_state()

    def _toggle_reader_pause_resume(self) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.toggle_reader_pause_resume()

    def _stop_reader(self) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.stop_reader()

    def _reader_prev_sentence(self) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.reader_prev_sentence()

    def _reader_next_sentence(self) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.reader_next_sentence()

    def _set_highlight_keywords(self, keywords: list[str]) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.set_highlight_keywords(keywords)

    def _set_keyword_highlighting_enabled(self, enabled: bool) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.set_keyword_highlighting_enabled(enabled)

    def _set_auto_keyword_highlighting_enabled(self, enabled: bool) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.set_auto_keyword_highlighting_enabled(enabled)

    def _set_ocr_assist_enabled(self, enabled: bool) -> None:
        if self.pdf_viewer is not None:
            self.pdf_viewer.set_ocr_assist_enabled(enabled)

    def _on_ocr_status_changed(self, message: str) -> None:
        if self.pdf_reader_controls is not None:
            self.pdf_reader_controls.set_ocr_status(message)

    def _ocr_current_pdf_page_in_viewer(self) -> None:
        viewer = self.pdf_viewer
        if viewer is None:
            return
        try:
            import importlib.util

            if importlib.util.find_spec("onnxruntime") is None:
                from annolid.gui.runtime_installer import ensure_gui_capability

                parent = (
                    self.window if isinstance(self.window, QtWidgets.QWidget) else None
                )
                if not ensure_gui_capability(
                    parent,
                    "ocr",
                    feature_title="PDF OCR Reading & Highlighting",
                ):
                    return
        except Exception as exc:
            logger.debug("PDF viewer OCR capability precheck failed: %s", exc)
        viewer.ocr_current_page(force=True)

    def _on_keyword_config_changed(
        self, keywords: list[str], enabled: bool, auto_enabled: bool
    ) -> None:
        controls = self.pdf_reader_controls
        if controls is None:
            return
        controls.set_keywords(keywords)
        controls.set_keyword_highlighting_enabled(enabled)
        controls.set_auto_keywords_enabled(auto_enabled)

    # ------------------------------------------------------------------ helpers
    def pdf_widget(self) -> Optional[PdfViewerWidget]:
        return self.pdf_viewer

    def get_pdf_state(self) -> dict:
        viewer = self.pdf_viewer
        if viewer is None:
            return {
                "ok": True,
                "has_pdf": False,
                "path": "",
                "title": "",
                "current_page": 0,
                "total_pages": 0,
            }
        path = ""
        try:
            path = str(viewer.current_pdf_path() or "").strip()
        except Exception:
            path = ""
        total_pages = 0
        current_page = 0
        try:
            total_pages = max(0, int(viewer.page_count() or 0))
        except Exception:
            total_pages = 0
        try:
            current_page = max(0, int(viewer.current_page_index() or 0))
        except Exception:
            current_page = 0
        has_pdf = bool(path)
        return {
            "ok": True,
            "has_pdf": has_pdf,
            "path": path,
            "title": Path(path).name if has_pdf else "",
            "current_page": (current_page + 1) if has_pdf else 0,
            "total_pages": total_pages if has_pdf else 0,
            "pdfjs_active": bool(getattr(viewer, "pdfjs_active", lambda: False)()),
        }

    def get_pdf_text(
        self, max_chars: int = 8000, pages: int = 2, start_page: int = 0
    ) -> dict:
        state = self.get_pdf_state()
        if not bool(state.get("has_pdf")):
            return {"ok": False, "error": "No PDF is currently open in Annolid."}
        path_text = str(state.get("path") or "").strip()
        if not path_text:
            return {"ok": False, "error": "Active PDF path is unavailable."}
        path = Path(path_text)
        if not path.exists():
            return {"ok": False, "error": f"Active PDF is missing on disk: {path_text}"}

        limit = max(200, min(int(max_chars or 8000), 200000))
        pages_limit = max(1, min(int(pages or 2), 5))
        total_pages = int(state.get("total_pages") or 0)
        requested_page = max(0, int(start_page or 0))
        if requested_page > 0:
            start_index = requested_page - 1
        else:
            start_index = max(0, int(state.get("current_page") or 1) - 1)
        if total_pages > 0:
            start_index = min(start_index, total_pages - 1)

        try:
            raw_text, pages_read, total_pages, _backend = extract_pdf_text(
                path,
                start_index=start_index,
                pages_limit=pages_limit,
                dehyphenate=True,
                fallback_blocks_words=True,
            )
        except RuntimeError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            return {"ok": False, "error": f"Failed to read active PDF text: {exc}"}

        if total_pages <= 0:
            return {"ok": False, "error": "PDF has no pages."}

        start_index = min(start_index, total_pages - 1)
        text = raw_text.strip()
        truncated = len(text) > limit
        if truncated:
            text = text[:limit]
        return {
            "ok": True,
            "path": path_text,
            "title": path.name,
            "current_page": start_index + 1,
            "total_pages": total_pages,
            "pages_read": pages_read,
            "text": text,
            "length": len(text),
            "truncated": truncated,
        }

    def get_pdf_sections(self, max_sections: int = 20, max_pages: int = 12) -> dict:
        state = self.get_pdf_state()
        if not bool(state.get("has_pdf")):
            return {"ok": False, "error": "No PDF is currently open in Annolid."}
        path_text = str(state.get("path") or "").strip()
        if not path_text:
            return {"ok": False, "error": "Active PDF path is unavailable."}
        path = Path(path_text)
        if not path.exists():
            return {"ok": False, "error": f"Active PDF is missing on disk: {path_text}"}
        try:
            result = extract_pdf_sections(
                path, max_sections=max_sections, max_pages=max_pages
            )
            if result.get("ok"):
                result["path"] = path_text
            return result
        except Exception as exc:
            return {"ok": False, "error": f"Failed to detect PDF sections: {exc}"}
