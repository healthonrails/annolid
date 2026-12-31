"""Asynchronous text-prompt worker lifecycle and cancellation mixin for Canvas."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Callable

import numpy as np
from qtpy import QtCore

from annolid.gui.cursor_utils import set_widget_busy_cursor
from annolid.gui.qt_threads import (
    DEFAULT_WORKER_THREAD_STACK_SIZE,
    configure_worker_thread_stack,
)
from annolid.gui.shape import Shape
from annolid.gui.workers import FlexibleWorker
from annolid.utils.cancellation import (
    InferenceCancelledError,
    ObservableStopEvent,
)
from annolid.utils.logger import logger
from annolid.utils.qt2cv import convert_qt_image_to_rgb_cv_image

__all__ = [
    "CanvasAiAsyncJobMixin",
    "TextPromptComputationResult",
    "_ANCHORED_QT_WORKERS",
    "_ANCHORED_QT_WORKERS_LOCK",
    "_PROMPT_WORKER_STACK_SIZE",
    "_anchor_qt_worker",
    "_release_anchored_qt_worker",
]


_PROMPT_WORKER_STACK_SIZE = DEFAULT_WORKER_THREAD_STACK_SIZE
_ANCHORED_QT_WORKERS_LOCK = threading.Lock()
_ANCHORED_QT_WORKERS_SEQ = 0
_ANCHORED_QT_WORKERS: dict[int, tuple[QtCore.QThread, FlexibleWorker]] = {}


def _anchor_qt_worker(thread: QtCore.QThread, worker: FlexibleWorker) -> int:
    global _ANCHORED_QT_WORKERS_SEQ
    with _ANCHORED_QT_WORKERS_LOCK:
        _ANCHORED_QT_WORKERS_SEQ += 1
        anchor_id = _ANCHORED_QT_WORKERS_SEQ
        _ANCHORED_QT_WORKERS[anchor_id] = (thread, worker)
    return anchor_id


def _release_anchored_qt_worker(anchor_id: int) -> None:
    with _ANCHORED_QT_WORKERS_LOCK:
        entry = _ANCHORED_QT_WORKERS.pop(anchor_id, None)
    if entry is not None:
        thread, worker = entry
        try:
            worker.deleteLater()
        except RuntimeError:
            pass
        try:
            thread.deleteLater()
        except RuntimeError:
            pass


@dataclass(frozen=True)
class TextPromptComputationResult:
    """Thread-safe output produced by background or synchronous text-prompt inference."""

    shapes: list[Shape]
    priorities: list[float]
    conflicts_resolved: bool = False
    warning_title: str | None = None
    warning_message: str | None = None
    cancelled: bool = False


class CanvasAiAsyncJobMixin:
    """Manage background text-prompt worker threads, cancellation, and anchored cleanup."""

    def _capture_prompt_frame_token(self) -> tuple | None:
        if self.pixmap is None or self.pixmap.isNull():
            return None
        return (self._ai_model_image_signature_value(), self._ai_model_source_hint())

    def is_text_prompt_running(self) -> bool:
        return self._active_prompt_request_id is not None

    def cancel_async_text_prompt(
        self,
        *,
        wait_ms: int = 0,
        reason: str = "cancelled",
        notify_callback: bool = True,
    ) -> bool:
        """Cooperatively cancel any running background text-prompt job."""
        had_active = self._active_prompt_request_id is not None or bool(
            self._inflight_prompt_workers
        )
        active_id = self._active_prompt_request_id
        self._active_prompt_request_id = None
        set_widget_busy_cursor(self, False)

        for _rid, (_thread, worker, cancel_event, _anchor_id) in list(
            self._inflight_prompt_workers.items()
        ):
            cancel_event.set()
            try:
                worker.request_stop()
            except (RuntimeError, AttributeError, TypeError):
                logger.debug(
                    "Failed to request stop on in-flight prompt worker during cancellation",
                    exc_info=True,
                )

        pending_cb = (
            self._prompt_callbacks.pop(active_id, None)
            if active_id is not None
            else None
        )
        self._prompt_callbacks.clear()
        if notify_callback and pending_cb is not None:
            _frame_token, _replace_existing, started_ts, cb = pending_cb
            if callable(cb):
                elapsed = max(0.0, time.perf_counter() - started_ts)
                try:
                    cb("cancelled", 0, elapsed, reason)
                except Exception:
                    logger.debug(
                        "Prompt cancellation callback raised an error.", exc_info=True
                    )

        if wait_ms > 0 and self._inflight_prompt_workers:
            deadline = time.perf_counter() + (float(wait_ms) / 1000.0)
            for rid, (thread, _worker, _ev, anchor_id) in list(
                self._inflight_prompt_workers.items()
            ):
                remaining_ms = max(
                    1, int(round((deadline - time.perf_counter()) * 1000.0))
                )
                try:
                    if thread.isRunning():
                        thread.quit()
                        thread.wait(remaining_ms)
                    if not thread.isRunning():
                        self._inflight_prompt_workers.pop(rid, None)
                        self._mark_prompt_task_inactive(rid)
                        _release_anchored_qt_worker(anchor_id)
                except RuntimeError:
                    self._inflight_prompt_workers.pop(rid, None)
                    self._mark_prompt_task_inactive(rid)
                    _release_anchored_qt_worker(anchor_id)
        return had_active

    def _has_other_running_prompt_workers(self, exclude_req_id: int) -> bool:
        with self._prompt_lifecycle_lock:
            if any(rid != exclude_req_id for rid in self._active_prompt_task_ids):
                return True
        for rid, (thread, _worker, _ev, _anchor_id) in list(
            self._inflight_prompt_workers.items()
        ):
            if rid == exclude_req_id:
                continue
            try:
                if thread.isRunning():
                    return True
            except RuntimeError:
                continue
        return False

    def _cleanup_finished_prompt_threads(self) -> None:
        removed_any = False
        for rid, (thread, _worker, _ev, anchor_id) in list(
            self._inflight_prompt_workers.items()
        ):
            try:
                running = thread.isRunning()
            except RuntimeError:
                self._inflight_prompt_workers.pop(rid, None)
                self._mark_prompt_task_inactive(rid)
                _release_anchored_qt_worker(anchor_id)
                removed_any = True
                continue
            if not running:
                self._inflight_prompt_workers.pop(rid, None)
                self._mark_prompt_task_inactive(rid)
                _release_anchored_qt_worker(anchor_id)
                removed_any = True
        if removed_any:
            self._maybe_finalize_deferred_close_release()

    def _on_prompt_worker_finished(self, payload: object) -> None:
        if not (isinstance(payload, tuple) and len(payload) == 2):
            return
        req_id, outcome = payload

        worker_entry = self._inflight_prompt_workers.get(req_id)
        cancel_event = worker_entry[2] if worker_entry is not None else None
        if worker_entry is not None:
            thread = worker_entry[0]
            try:
                thread.quit()
            except RuntimeError:
                pass

        cb_entry = self._prompt_callbacks.pop(req_id, None)
        if self._active_prompt_request_id == req_id:
            self._active_prompt_request_id = None
            set_widget_busy_cursor(self, False)

        if cb_entry is None:
            return

        request_frame_token, replace_existing, started_ts, on_finished = cb_entry
        elapsed = max(0.0, time.perf_counter() - started_ts)

        if isinstance(outcome, BaseException):
            logger.error(
                "Background text-prompt segmentation failed: %s",
                outcome,
                exc_info=True,
            )
            if callable(on_finished):
                on_finished("error", 0, elapsed, str(outcome))
            return

        if not isinstance(outcome, TextPromptComputationResult):
            if callable(on_finished):
                on_finished("error", 0, elapsed, "Unexpected worker result payload.")
            return

        if outcome.cancelled or self._is_stop_requested(cancel_event):
            if callable(on_finished):
                on_finished("cancelled", 0, elapsed, "cancelled")
            return

        current_token = self._capture_prompt_frame_token()
        if current_token is None or current_token != request_frame_token:
            logger.info(
                "Discarding stale text-prompt segmentation result because the active frame changed."
            )
            if callable(on_finished):
                on_finished("stale", 0, elapsed, "frame_changed")
            return

        created = self._apply_text_prompt_result(
            outcome,
            replace_existing=replace_existing,
        )
        if callable(on_finished):
            on_finished("completed", created, elapsed, outcome.warning_message)

    def start_async_text_prompt(
        self,
        prompt: str,
        rectangle_shapes=None,
        is_polygon_output: bool = True,
        use_countgd: bool = False,
        *,
        box_threshold: float | None = None,
        iou_threshold: float = 0.50,
        output_mode: str | None = None,
        replace_existing: bool = False,
        use_group_id: bool = False,
        on_finished: Callable[[str, int, float, str | None], None] | None = None,
    ) -> bool:
        """Launch text-prompt segmentation on a background QThread with stale-frame protection."""
        if self.pixmap is None or self.pixmap.isNull():
            logger.warning("Pixmap is not set yet")
            return False

        if self._canvas_closing:
            return False

        if self.is_text_prompt_running():
            self.cancel_async_text_prompt(
                wait_ms=0,
                reason="superseded",
                notify_callback=False,
            )

        qt_image = self.pixmap.toImage()
        image_data = np.array(
            convert_qt_image_to_rgb_cv_image(qt_image),
            dtype=np.uint8,
            copy=True,
            order="C",
        )
        del qt_image
        exemplar_boxes = (
            self._extract_exemplar_boxes(rectangle_shapes)
            if rectangle_shapes is not None
            else None
        )
        polygon_epsilon = self._prompt_polygon_epsilon()
        frame_token = self._capture_prompt_frame_token()

        self._prompt_request_seq += 1
        req_id = self._prompt_request_seq
        cancel_event = ObservableStopEvent()
        started_ts = time.perf_counter()

        def _task_runner() -> tuple[int, object]:
            try:
                res = self.compute_text_prompt_shapes(
                    image_data,
                    prompt,
                    exemplar_boxes=exemplar_boxes,
                    is_polygon_output=is_polygon_output,
                    use_countgd=use_countgd,
                    box_threshold=box_threshold,
                    iou_threshold=iou_threshold,
                    output_mode=output_mode,
                    use_group_id=use_group_id,
                    polygon_epsilon=polygon_epsilon,
                    resolve_conflicts=True,
                    stop_event=cancel_event,
                )
                return (req_id, res)
            except InferenceCancelledError:
                return (
                    req_id,
                    TextPromptComputationResult(
                        shapes=[], priorities=[], cancelled=True
                    ),
                )
            except Exception as exc:
                return (req_id, exc)
            finally:
                need_release = False
                with self._prompt_lifecycle_lock:
                    self._active_prompt_task_ids.discard(req_id)
                    if (
                        self._canvas_closing or self._pending_close_model_release
                    ) and not self._active_prompt_task_ids:
                        need_release = True
                if need_release:
                    self._try_release_prompt_models_if_idle(blocking=True)

        _task_runner.allow_force_thread_terminate = False

        thread = configure_worker_thread_stack(
            QtCore.QThread(), _PROMPT_WORKER_STACK_SIZE
        )
        worker = FlexibleWorker(_task_runner)
        worker.moveToThread(thread)
        anchor_id = _anchor_qt_worker(thread, worker)

        with self._prompt_lifecycle_lock:
            if self._canvas_closing:
                _release_anchored_qt_worker(anchor_id)
                return False
            self._active_prompt_task_ids.add(req_id)

        self._active_prompt_request_id = req_id
        self._inflight_prompt_workers[req_id] = (
            thread,
            worker,
            cancel_event,
            anchor_id,
        )
        self._prompt_callbacks[req_id] = (
            frame_token,
            bool(replace_existing),
            started_ts,
            on_finished,
        )

        thread.started.connect(worker.run)
        worker.finished_signal.connect(thread.quit)
        worker.finished_signal.connect(
            self._on_prompt_worker_finished, QtCore.Qt.QueuedConnection
        )
        thread.finished.connect(
            lambda aid=anchor_id: _release_anchored_qt_worker(aid),
            QtCore.Qt.QueuedConnection,
        )
        thread.finished.connect(
            self._cleanup_finished_prompt_threads, QtCore.Qt.QueuedConnection
        )

        set_widget_busy_cursor(self, True)
        try:
            thread.start()
        except Exception:
            self._inflight_prompt_workers.pop(req_id, None)
            self._prompt_callbacks.pop(req_id, None)
            if self._active_prompt_request_id == req_id:
                self._active_prompt_request_id = None
                set_widget_busy_cursor(self, False)
            self._mark_prompt_task_inactive(req_id)
            _release_anchored_qt_worker(anchor_id)
            raise
        return True
