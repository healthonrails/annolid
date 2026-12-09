"""Unified qt_threads-backed background task manager for Annolid GUI workflows."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Any, Literal, Optional
import uuid

from qtpy import QtCore

from annolid.gui.qt_threads import (
    GuiThreadBridge,
    attach_worker_to_thread,
    retire_thread,
)
from annolid.utils.logger import logger

__all__ = [
    "BackgroundTaskManager",
    "BackgroundTaskRecord",
    "TaskStatus",
]

TaskStatus = Literal["queued", "running", "completed", "cancelled", "failed"]


@dataclass
class BackgroundTaskRecord:
    """Immutable-friendly snapshot of a tracked GUI background task."""

    task_id: str
    title: str
    category: str = "general"
    status: TaskStatus = "queued"
    progress: int = 0
    message: str = ""
    error: Optional[str] = None
    result: Any = None
    created_at: float = field(default_factory=time.monotonic)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    cancellable: bool = True
    output_path: Optional[str] = None

    @property
    def is_terminal(self) -> bool:
        return self.status in {"completed", "cancelled", "failed"}

    @property
    def elapsed_seconds(self) -> float:
        start = self.started_at if self.started_at is not None else self.created_at
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return max(0.0, float(end - start))


class _CallableTaskWorker(QtCore.QObject):
    """Worker running a cooperative callable inside an unparented QThread."""

    started_task = QtCore.Signal()
    progress = QtCore.Signal(int, str)
    succeeded = QtCore.Signal(object)
    cancelled = QtCore.Signal(str)
    failed = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(
        self,
        fn: Callable[[threading.Event, Callable[[int, str], None]], Any],
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self._fn = fn
        self._cancel_event = cancel_event

    @QtCore.Slot()
    def run(self) -> None:
        self.started_task.emit()
        if self._cancel_event.is_set():
            self.cancelled.emit("Cancelled before start.")
            self.finished.emit()
            return

        def _report(percent: int, message: str = "") -> None:
            clamped = max(0, min(100, int(percent)))
            self.progress.emit(clamped, str(message or ""))

        try:
            value = self._fn(self._cancel_event, _report)
            if self._cancel_event.is_set():
                self.cancelled.emit("Cancelled by user.")
            else:
                self.succeeded.emit(value)
        except Exception as exc:
            logger.exception("Background task failed")
            self.failed.emit(str(exc) or exc.__class__.__name__)
        finally:
            self.finished.emit()


@dataclass
class _ActiveHandle:
    record: BackgroundTaskRecord
    cancel_event: threading.Event
    thread: Optional[QtCore.QThread]
    worker: Optional[_CallableTaskWorker]
    bridge: Optional[GuiThreadBridge]
    on_result: Optional[Callable[[Any], None]] = None
    on_error: Optional[Callable[[str], None]] = None
    on_finished: Optional[Callable[[BackgroundTaskRecord], None]] = None


class BackgroundTaskManager(QtCore.QObject):
    """Manage cancellable GUI background tasks with clean qt_threads lifecycle teardown."""

    task_added = QtCore.Signal(object)
    task_updated = QtCore.Signal(object)
    task_finished = QtCore.Signal(object)
    tasks_cleared = QtCore.Signal()

    def __init__(
        self,
        parent: Optional[QtCore.QObject] = None,
        *,
        max_history: int = 100,
    ) -> None:
        super().__init__(parent)
        self._max_history = max(1, int(max_history))
        self._handles: dict[str, _ActiveHandle] = {}
        self._order: list[str] = []
        self._shutting_down = False

    def submit(
        self,
        title: str,
        fn: Callable[[threading.Event, Callable[[int, str], None]], Any],
        *,
        category: str = "general",
        cancellable: bool = True,
        output_path: Optional[str | Path] = None,
        on_result: Optional[Callable[[Any], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        on_finished: Optional[Callable[[BackgroundTaskRecord], None]] = None,
    ) -> str:
        """Submit ``fn(cancel_event, report_progress)`` on an unparented worker QThread."""
        if self._shutting_down:
            raise RuntimeError("BackgroundTaskManager is shutting down.")

        task_id = uuid.uuid4().hex[:12]
        cancel_event = threading.Event()
        record = BackgroundTaskRecord(
            task_id=task_id,
            title=str(title or "Background Task"),
            category=str(category or "general"),
            status="queued",
            progress=0,
            message="Queued...",
            cancellable=bool(cancellable),
            output_path=str(output_path) if output_path is not None else None,
        )
        worker = _CallableTaskWorker(fn, cancel_event)
        thread, bridge = attach_worker_to_thread(
            worker,
            owner=self,
            on_thread_finished=lambda tid=task_id: self._release_thread_refs(tid),
        )
        handle = _ActiveHandle(
            record=record,
            cancel_event=cancel_event,
            thread=thread,
            worker=worker,
            bridge=bridge,
            on_result=on_result,
            on_error=on_error,
            on_finished=on_finished,
        )
        self._handles[task_id] = handle
        self._order.append(task_id)
        self._prune_history()

        thread.started.connect(worker.run)
        bridge.connect(
            worker.started_task,
            lambda tid=task_id: self._on_started(tid),
            arity=0,
        )
        bridge.connect(
            worker.progress,
            lambda pct, msg, tid=task_id: self._on_progress(tid, pct, msg),
            arity=2,
        )
        bridge.connect(
            worker.succeeded,
            lambda val, tid=task_id: self._on_succeeded(tid, val),
            arity=1,
        )
        bridge.connect(
            worker.cancelled,
            lambda msg, tid=task_id: self._on_cancelled(tid, msg),
            arity=1,
        )
        bridge.connect(
            worker.failed,
            lambda err, tid=task_id: self._on_failed(tid, err),
            arity=1,
        )
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)

        self.task_added.emit(record)
        thread.start()
        return task_id

    def submit_generator(
        self,
        title: str,
        generator: Iterable[tuple[int, str]],
        *,
        category: str = "general",
        cancellable: bool = True,
        output_path: Optional[str | Path] = None,
        on_result: Optional[Callable[[Any], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        on_finished: Optional[Callable[[BackgroundTaskRecord], None]] = None,
    ) -> str:
        """Submit a ``(percent, message)`` generator job as a managed background task."""

        def _drive_generator(
            cancel_event: threading.Event,
            report: Callable[[int, str], None],
        ) -> int:
            steps = 0
            for pct, msg in generator:
                if cancel_event.is_set():
                    break
                steps += 1
                report(int(pct), str(msg))
            return steps

        return self.submit(
            title,
            _drive_generator,
            category=category,
            cancellable=cancellable,
            output_path=output_path,
            on_result=on_result,
            on_error=on_error,
            on_finished=on_finished,
        )

    def _on_started(self, task_id: str) -> None:
        handle = self._handles.get(task_id)
        if handle is None or handle.record.is_terminal:
            return
        handle.record.status = "running"
        handle.record.started_at = time.monotonic()
        handle.record.message = "Running..."
        self.task_updated.emit(handle.record)

    def _on_progress(self, task_id: str, percent: int, message: str) -> None:
        handle = self._handles.get(task_id)
        if handle is None or handle.record.is_terminal:
            return
        handle.record.status = "running"
        if handle.record.started_at is None:
            handle.record.started_at = time.monotonic()
        handle.record.progress = max(0, min(100, int(percent)))
        if message:
            handle.record.message = str(message)
        self.task_updated.emit(handle.record)

    def _finalize_handle(
        self,
        handle: _ActiveHandle,
        *,
        status: TaskStatus,
        message: str,
        result: Any = None,
        error: Optional[str] = None,
    ) -> None:
        if handle.record.is_terminal:
            return
        handle.record.status = status
        handle.record.finished_at = time.monotonic()
        if status == "completed":
            handle.record.progress = 100
        handle.record.message = message
        handle.record.result = result
        handle.record.error = error
        self.task_updated.emit(handle.record)
        self.task_finished.emit(handle.record)

        if status == "completed" and callable(handle.on_result):
            try:
                handle.on_result(result)
            except Exception:
                logger.debug(
                    "BackgroundTaskManager on_result callback failed for %s",
                    handle.record.task_id,
                    exc_info=True,
                )
        elif status == "failed" and callable(handle.on_error):
            try:
                handle.on_error(str(error or ""))
            except Exception:
                logger.debug(
                    "BackgroundTaskManager on_error callback failed for %s",
                    handle.record.task_id,
                    exc_info=True,
                )
        if callable(handle.on_finished):
            try:
                handle.on_finished(handle.record)
            except Exception:
                logger.debug(
                    "BackgroundTaskManager on_finished callback failed for %s",
                    handle.record.task_id,
                    exc_info=True,
                )
        handle.on_result = None
        handle.on_error = None
        handle.on_finished = None

    def _on_succeeded(self, task_id: str, value: Any) -> None:
        handle = self._handles.get(task_id)
        if handle is None:
            return
        if not handle.record.output_path and isinstance(value, dict):
            inferred = (
                value.get("output_path")
                or value.get("export_dir")
                or value.get("output_dir")
            )
            if inferred:
                handle.record.output_path = str(inferred)
        msg = handle.record.message
        if not msg or msg in {"Queued...", "Running..."}:
            msg = "Completed"
        self._finalize_handle(handle, status="completed", message=msg, result=value)

    def _on_cancelled(self, task_id: str, message: str) -> None:
        handle = self._handles.get(task_id)
        if handle is None:
            return
        self._finalize_handle(
            handle,
            status="cancelled",
            message=str(message or "Cancelled"),
        )

    def _on_failed(self, task_id: str, error: str) -> None:
        handle = self._handles.get(task_id)
        if handle is None:
            return
        self._finalize_handle(
            handle,
            status="failed",
            message=f"Error: {error}",
            error=str(error),
        )

    def _release_thread_refs(self, task_id: str) -> None:
        handle = self._handles.get(task_id)
        if handle is None:
            return
        handle.thread = None
        handle.worker = None
        handle.bridge = None

    def cancel(self, task_id: str) -> bool:
        """Cooperatively request cancellation of one active task."""
        handle = self._handles.get(task_id)
        if handle is None or handle.record.is_terminal or not handle.record.cancellable:
            return False
        handle.cancel_event.set()
        if handle.thread is not None:
            req_int = getattr(handle.thread, "requestInterruption", None)
            if callable(req_int):
                try:
                    req_int()
                except RuntimeError:
                    logger.debug(
                        "Failed requesting interruption on task %s",
                        task_id,
                        exc_info=True,
                    )
        handle.record.message = "Cancelling..."
        self.task_updated.emit(handle.record)
        return True

    def cancel_all(self) -> int:
        """Request cancellation on all active cancellable tasks."""
        count = 0
        for tid in list(self._order):
            if self.cancel(tid):
                count += 1
        return count

    def clear_finished(self) -> int:
        """Remove completed, cancelled, and failed tasks from history."""
        removed = 0
        kept: list[str] = []
        for tid in self._order:
            handle = self._handles.get(tid)
            if (
                handle is not None
                and handle.record.is_terminal
                and handle.thread is None
            ):
                self._handles.pop(tid, None)
                removed += 1
            else:
                kept.append(tid)
        self._order = kept
        if removed > 0:
            self.tasks_cleared.emit()
        return removed

    def _prune_history(self) -> None:
        if len(self._order) <= self._max_history:
            return
        overflow = len(self._order) - self._max_history
        removed = 0
        kept: list[str] = []
        for tid in self._order:
            handle = self._handles.get(tid)
            if (
                overflow > 0
                and handle is not None
                and handle.record.is_terminal
                and handle.thread is None
            ):
                self._handles.pop(tid, None)
                overflow -= 1
                removed += 1
            else:
                kept.append(tid)
        self._order = kept
        if removed > 0:
            self.tasks_cleared.emit()

    def get(self, task_id: str) -> Optional[BackgroundTaskRecord]:
        handle = self._handles.get(task_id)
        return handle.record if handle is not None else None

    def records(self) -> list[BackgroundTaskRecord]:
        return [
            self._handles[tid].record for tid in self._order if tid in self._handles
        ]

    def active_count(self) -> int:
        return sum(
            1
            for handle in self._handles.values()
            if not handle.record.is_terminal or handle.thread is not None
        )

    def shutdown(self, wait_ms: int = 1500) -> None:
        """Cancel and retire all background threads cleanly for application exit."""
        self._shutting_down = True
        for handle in list(self._handles.values()):
            handle.cancel_event.set()
            thread = handle.thread
            worker = handle.worker
            bridge = handle.bridge
            handle.thread = None
            handle.worker = None
            handle.bridge = None
            handle.on_result = None
            handle.on_error = None
            handle.on_finished = None
            retire_thread(
                thread,
                worker,
                bridge=bridge,
                wait_ms=wait_ms,
                delete_later=True,
                error_context=f"Failed stopping background task {handle.record.task_id}",
            )
            if not handle.record.is_terminal:
                handle.record.status = "cancelled"
                handle.record.finished_at = time.monotonic()
                handle.record.message = "Cancelled during shutdown."
