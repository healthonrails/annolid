from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Optional, TYPE_CHECKING

from qtpy import QtCore

from annolid.utils.logger import logger

if TYPE_CHECKING:  # pragma: no cover
    from annolid.gui.widgets.pdf_viewer_impl import PdfViewerWidget

# Serialize background ONNX OCR calls so rapid page/PDF switches never pile up
# duplicate inference sessions while still keeping QThreadPool interruptible.
_OCR_DAEMON_LOCK = threading.Lock()


class _SpeakToken:
    def __init__(self, session_id: int = 0) -> None:
        self.session_id = int(session_id)
        self._cancel_event = threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @cancelled.setter
    def cancelled(self, value: bool) -> None:
        if value:
            self._cancel_event.set()
        else:
            self._cancel_event.clear()

    def cancel(self) -> None:
        self._cancel_event.set()

    def wait_cancelled(self, timeout: Optional[float] = None) -> bool:
        return self._cancel_event.wait(timeout=timeout)


class _OcrPdfPageTask(QtCore.QRunnable):
    """Background worker that runs OCRia-nano-1 on a rendered PDF.js page image."""

    def __init__(
        self,
        viewer: "PdfViewerWidget",
        *,
        generation: int,
        page_num: int,
        image_data_url: str,
        pdf_path: Optional[Path],
        pdf_key: str,
        cache_dir: Optional[Path],
        replace_existing: bool = True,
        enable_layout: bool = True,
        max_long_side: int = 1800,
    ) -> None:
        super().__init__()
        self._viewer = viewer
        self._generation = int(generation)
        self._page_num = int(page_num)
        self._image_data_url = str(image_data_url or "")
        self._pdf_path = pdf_path
        self._pdf_key = str(pdf_key or "")
        self._cache_dir = cache_dir
        self._replace_existing = bool(replace_existing)
        self._enable_layout = bool(enable_layout)
        self._max_long_side = max(0, int(max_long_side or 0))

    def _is_stale(self) -> bool:
        try:
            return int(getattr(self._viewer, "_ocr_generation", -1)) != self._generation
        except RuntimeError:
            return True

    def run(self) -> None:
        if self._is_stale():
            return
        try:
            from annolid.services.pdf_viewer_ocr import (
                ocr_pdf_viewer_page,
                save_pdf_ocr_page_cache,
            )

            # Run the blocking ONNX/layout inference on a daemon helper thread
            # so QThreadPool::~QThreadPool() never blocks app shutdown if the
            # user closes the window while background OCR is in flight.
            done_event = threading.Event()
            outcome: dict[str, object] = {}

            def _run_ocr_daemon() -> None:
                try:
                    with _OCR_DAEMON_LOCK:
                        if self._is_stale():
                            return
                        outcome["payload"] = ocr_pdf_viewer_page(
                            self._image_data_url,
                            page_num=self._page_num,
                            replace_existing=self._replace_existing,
                            enable_layout=self._enable_layout,
                            max_long_side=self._max_long_side,
                        )
                except Exception as inner_exc:
                    outcome["error"] = inner_exc
                finally:
                    done_event.set()

            worker = threading.Thread(
                target=_run_ocr_daemon,
                name=f"annolid-pdf-ocr-p{self._page_num}",
                daemon=True,
            )
            worker.start()
            while not done_event.wait(timeout=0.05):
                if self._is_stale():
                    return

            if self._is_stale():
                return
            if "error" in outcome:
                err = outcome["error"]
                if isinstance(err, Exception):
                    raise err
                raise RuntimeError(str(err))
            payload = outcome.get("payload")
            if not isinstance(payload, dict):
                return
            if self._pdf_path is not None and payload.get("lines"):
                try:
                    save_pdf_ocr_page_cache(
                        self._pdf_path,
                        self._page_num,
                        payload,
                        cache_dir=self._cache_dir,
                        pdf_key=self._pdf_key,
                    )
                except Exception as cache_exc:
                    logger.debug(
                        "Failed saving PDF OCR cache for page %s: %s",
                        self._page_num,
                        cache_exc,
                    )
            serialized = json.dumps(payload, ensure_ascii=False)
            try:
                QtCore.QMetaObject.invokeMethod(
                    self._viewer,
                    "_on_ocr_page_ready",
                    QtCore.Qt.QueuedConnection,
                    QtCore.Q_ARG(int, self._generation),
                    QtCore.Q_ARG(int, self._page_num),
                    QtCore.Q_ARG(str, serialized),
                )
            except RuntimeError:
                pass
        except Exception as exc:
            if self._is_stale():
                return
            logger.warning("PDF viewer OCR failed for page %s: %s", self._page_num, exc)
            try:
                QtCore.QMetaObject.invokeMethod(
                    self._viewer,
                    "_on_ocr_page_error",
                    QtCore.Qt.QueuedConnection,
                    QtCore.Q_ARG(int, self._generation),
                    QtCore.Q_ARG(int, self._page_num),
                    QtCore.Q_ARG(str, str(exc)),
                )
            except RuntimeError:
                pass


class _PdfReaderBridge(QtCore.QObject):
    def __init__(self, viewer: "PdfViewerWidget") -> None:
        super().__init__(viewer)
        self._viewer = viewer

    @QtCore.Slot(object)
    @QtCore.Slot("QVariant")
    def onParagraphClicked(self, payload: object) -> None:
        self._viewer._handle_reader_click(payload)

    @QtCore.Slot(int, int)
    def onPageChanged(self, currentPage: int, totalPages: int) -> None:  # noqa: N802
        handler = getattr(self._viewer, "_handle_web_page_changed", None)
        if callable(handler):
            handler(int(currentPage), int(totalPages))

    @QtCore.Slot(int)
    def onZoomChanged(self, zoomPercent: int) -> None:  # noqa: N802
        handler = getattr(self._viewer, "_handle_web_zoom_changed", None)
        if callable(handler):
            handler(int(zoomPercent))

    @QtCore.Slot(str, result="QVariant")
    def getUserState(self, pdfKey: str) -> object:  # noqa: N802 - Qt slot name
        return self._viewer._get_pdf_user_state(pdfKey)

    @QtCore.Slot(object)
    @QtCore.Slot("QVariant")
    def saveUserState(self, payload: object) -> None:  # noqa: N802 - Qt slot name
        self._viewer._handle_pdf_user_state_save(payload)

    @QtCore.Slot(str)
    def clearUserState(self, pdfKey: str) -> None:  # noqa: N802 - Qt slot name
        self._viewer._clear_pdf_user_state(pdfKey)

    @QtCore.Slot(object)
    @QtCore.Slot("QVariant")
    def logEvent(self, payload: object) -> None:  # noqa: N802 - Qt slot name
        self._viewer._handle_pdf_log_event(payload)

    @QtCore.Slot(object)
    @QtCore.Slot("QVariant")
    def openScholarCitations(self, payload: object) -> None:  # noqa: N802
        self._viewer._open_scholar_citations(payload)

    @QtCore.Slot(object)
    @QtCore.Slot("QVariant")
    def requestPageOcr(self, payload: object) -> None:  # noqa: N802
        handler = getattr(self._viewer, "_handle_ocr_page_request", None)
        if callable(handler):
            handler(payload)

    @QtCore.Slot()
    def stopReader(self) -> None:  # noqa: N802
        handler = getattr(self._viewer, "stop_reader", None)
        if callable(handler):
            handler()

    @QtCore.Slot()
    def togglePauseResume(self) -> None:  # noqa: N802
        handler = getattr(self._viewer, "toggle_reader_pause_resume", None)
        if callable(handler):
            handler()

    @QtCore.Slot(str)
    def togglePanel(self, panelKey: str) -> None:  # noqa: N802
        handler = getattr(self._viewer, "_handle_panel_toggle_request", None)
        if callable(handler):
            handler(str(panelKey or "reader"))


__all__ = ["_OcrPdfPageTask", "_PdfReaderBridge", "_SpeakToken"]
