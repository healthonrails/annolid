from __future__ import annotations

from collections.abc import Callable, Sequence
import contextlib
import inspect
import logging
import threading
from typing import Any, TypeVar
import weakref

from qtpy import QtCore

logger = logging.getLogger(__name__)

_ThreadT = TypeVar("_ThreadT")

# macOS secondary pthreads default to a 512 KB stack unless overridden before
# start(), which is too small for deep native C++/OpenMP/ONNX/PyTorch/OpenCV
# call chains executed inside background QThread workers.
DEFAULT_WORKER_THREAD_STACK_SIZE = 8 * 1024 * 1024


def configure_worker_thread_stack(
    thread: _ThreadT,
    stack_size: int = DEFAULT_WORKER_THREAD_STACK_SIZE,
) -> _ThreadT:
    """Set a QThread's stack size before start() when supported by the thread object."""
    set_stack_size = getattr(thread, "setStackSize", None)
    if callable(set_stack_size):
        set_stack_size(int(stack_size))
    return thread


def _gui_thread() -> QtCore.QThread | None:
    app = QtCore.QCoreApplication.instance()
    if app is None:
        return None
    return app.thread()


def _infer_callback_arity(callback: Callable[..., Any]) -> int:
    """Infer positional argument count (0..4) for a slot callback."""
    try:
        sig = inspect.signature(callback)
    except (TypeError, ValueError):
        return 0
    positional = 0
    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            return min(positional, 4)
    return min(positional, 4)


def _safe_delete_later(obj: Any) -> None:
    delete_later = getattr(obj, "deleteLater", None)
    if not callable(delete_later):
        return
    try:
        delete_later()
    except RuntimeError:
        pass


class _CallbackRelay(QtCore.QObject):
    """GUI-thread QObject slot adapter for a single Python callback."""

    def __init__(
        self,
        callback: Callable[..., Any],
        parent: GuiThreadBridge,
    ) -> None:
        super().__init__(parent)
        self._callback: Callable[..., Any] | None = callback

    def deactivate(self) -> None:
        self._callback = None

    def _invoke(self, *args: Any) -> None:
        bridge = self.parent()
        if isinstance(bridge, GuiThreadBridge) and not bridge.is_active:
            return
        cb = self._callback
        if cb is None:
            return
        cb(*args)

    @QtCore.Slot()
    def call0(self) -> None:
        self._invoke()

    @QtCore.Slot(object)
    def call1(self, arg0: Any) -> None:
        self._invoke(arg0)

    @QtCore.Slot(object, object)
    def call2(self, arg0: Any, arg1: Any) -> None:
        self._invoke(arg0, arg1)

    @QtCore.Slot(object, object, object)
    def call3(self, arg0: Any, arg1: Any, arg2: Any) -> None:
        self._invoke(arg0, arg1, arg2)

    @QtCore.Slot(object, object, object, object)
    def call4(self, arg0: Any, arg1: Any, arg2: Any, arg3: Any) -> None:
        self._invoke(arg0, arg1, arg2, arg3)


class GuiThreadBridge(QtCore.QObject):
    """Routes worker-thread Qt signals onto Python callbacks on the GUI thread.

    In PySide6, connecting a signal emitted from a ``moveToThread()`` worker
    directly to a Python closure, lambda, or non-QObject method executes that
    callable on the *worker* thread even when ``Qt.QueuedConnection`` is passed.
    Routing through ``@QtCore.Slot`` methods on a GUI-thread ``QObject``
    guarantees execution on the GUI thread.
    """

    def __init__(self, owner: Any = None) -> None:
        super().__init__()
        gui_thread = _gui_thread()
        if gui_thread is not None and self.thread() != gui_thread:
            self.moveToThread(gui_thread)
        self._active = True
        self._relays: list[_CallbackRelay] = []
        self._finished_callback: Callable[[], None] | None = None
        self._owner_destroyed_connected = False
        if isinstance(owner, QtCore.QObject):
            try:
                owner.destroyed.connect(self.deactivate)
                self._owner_destroyed_connected = True
            except RuntimeError:
                self._active = False

    @property
    def is_active(self) -> bool:
        return self._active

    def set_finished_callback(self, callback: Callable[[], None] | None) -> None:
        """Register an optional GUI-thread callback executed on ``thread.finished``."""
        self._finished_callback = callback if self._active else None

    def run_finished_callback(self) -> None:
        """Invoke and clear the registered finished callback if still active."""
        cb = self._finished_callback
        self._finished_callback = None
        if not self._active or not callable(cb):
            return
        cb()

    @QtCore.Slot()
    def deactivate(self) -> None:
        """Ignore all future queued deliveries and release callback references."""
        self._active = False
        self._finished_callback = None
        relays = self._relays
        self._relays = []
        for relay in relays:
            relay.deactivate()

    def connect(
        self,
        signal: Any,
        callback: Callable[..., Any],
        *,
        arity: int | None = None,
        connection_type: QtCore.Qt.ConnectionType = QtCore.Qt.QueuedConnection,
    ) -> _CallbackRelay:
        """Connect ``signal`` to ``callback`` so ``callback`` runs on the GUI thread."""
        count = _infer_callback_arity(callback) if arity is None else int(arity)
        if count < 0 or count > 4:
            raise ValueError(f"Unsupported GUI slot arity {count}; expected 0..4.")
        relay = _CallbackRelay(callback, parent=self)
        slot = getattr(relay, f"call{count}")
        signal.connect(slot, connection_type)
        self._relays.append(relay)
        return relay


class _ThreadAnchorCleanup(QtCore.QObject):
    """GUI-thread cleanup receiver that releases anchored threads on ``finished``."""

    def __init__(
        self,
        thread: QtCore.QThread,
        objects: tuple[Any, ...],
        *,
        delete_later: bool = True,
        on_finished: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        gui_thread = _gui_thread()
        if gui_thread is not None and self.thread() != gui_thread:
            self.moveToThread(gui_thread)
        self._thread: QtCore.QThread | None = thread
        self._objects: tuple[Any, ...] = objects
        self._delete_later = bool(delete_later)
        self._on_finished_callbacks: list[Callable[[], None]] = (
            [on_finished] if callable(on_finished) else []
        )
        self._cleaned = False

    def add_objects(self, extra: tuple[Any, ...]) -> None:
        if not extra or self._cleaned:
            return
        seen = {id(obj) for obj in self._objects}
        merged = list(self._objects)
        for obj in extra:
            if obj is not None and id(obj) not in seen:
                merged.append(obj)
                seen.add(id(obj))
        self._objects = tuple(merged)

    def add_on_finished(self, callback: Callable[[], None] | None) -> None:
        if callable(callback) and not self._cleaned:
            self._on_finished_callbacks.append(callback)

    @QtCore.Slot()
    def cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        thread = self._thread
        objects = self._objects
        on_finished_callbacks = list(self._on_finished_callbacks)
        self._thread = None
        self._objects = ()
        self._on_finished_callbacks.clear()

        if thread is not None:
            _ANCHORED_BY_ID.pop(id(thread), None)
        _ANCHORED_ENTRIES.discard(self)

        for obj in objects:
            if isinstance(obj, GuiThreadBridge):
                try:
                    obj.run_finished_callback()
                except Exception:
                    logger.debug(
                        "GuiThreadBridge finished callback failed.",
                        exc_info=True,
                    )

        for on_finished in on_finished_callbacks:
            try:
                on_finished()
            except Exception:
                logger.debug(
                    "Anchored thread on_finished callback failed.", exc_info=True
                )

        for obj in objects:
            if isinstance(obj, GuiThreadBridge):
                obj.deactivate()
            if self._delete_later:
                _safe_delete_later(obj)

        if self._delete_later and thread is not None:
            _safe_delete_later(thread)
        _safe_delete_later(self)


_ANCHORED_ENTRIES: set[_ThreadAnchorCleanup] = set()
_ANCHORED_BY_ID: dict[int, _ThreadAnchorCleanup] = {}


def anchor_thread(
    thread: QtCore.QThread,
    *objects: Any,
    delete_later: bool = True,
    on_finished: Callable[[], None] | None = None,
) -> _ThreadAnchorCleanup:
    """Keep an unparented ``QThread`` and associated objects alive until ``finished``.

    Defers ``worker.deleteLater()`` and ``thread.deleteLater()`` strictly to
    ``thread.finished`` on the GUI thread, preventing premature deletion and
    ``QThread: Destroyed while thread is still running`` aborts.
    """
    filtered = tuple(obj for obj in objects if obj is not None and obj is not thread)
    existing = _ANCHORED_BY_ID.get(id(thread))
    if existing is not None and not existing._cleaned:
        existing.add_objects(filtered)
        existing.add_on_finished(on_finished)
        return existing

    entry = _ThreadAnchorCleanup(
        thread,
        filtered,
        delete_later=delete_later,
        on_finished=on_finished,
    )
    _ANCHORED_ENTRIES.add(entry)
    _ANCHORED_BY_ID[id(thread)] = entry
    thread.finished.connect(entry.cleanup, QtCore.Qt.QueuedConnection)
    return entry


def attach_worker_to_thread(
    worker: QtCore.QObject,
    *,
    owner: Any = None,
    stack_size: int = DEFAULT_WORKER_THREAD_STACK_SIZE,
    on_thread_finished: Callable[[], None] | None = None,
) -> tuple[QtCore.QThread, GuiThreadBridge]:
    """Create an unparented QThread, move ``worker`` to it, and anchor cleanup.

    Returns ``(thread, bridge)``. Connect worker signals through
    ``bridge.connect(...)``, connect ``worker`` completion to
    ``thread.quit`` (with ``QtCore.Qt.DirectConnection``), connect
    ``thread.started`` to the worker entry slot, then call ``thread.start()``.
    """
    thread = QtCore.QThread()
    configure_worker_thread_stack(thread, stack_size=stack_size)
    worker.moveToThread(thread)
    bridge = GuiThreadBridge(owner=owner)
    if on_thread_finished is not None:
        bridge.set_finished_callback(on_thread_finished)
    anchor_thread(thread, worker, bridge)
    return thread, bridge


def retire_thread(
    thread: QtCore.QThread | None,
    *objects: Any,
    bridge: GuiThreadBridge | None = None,
    wait_ms: int = 0,
    delete_later: bool = True,
    error_context: str = "Failed stopping worker thread",
) -> bool:
    """Cooperatively stop a background QThread without premature deletion.

    Returns ``True`` if the thread is no longer running after optional waiting,
    or ``False`` if it is still draining in the background (anchored until
    ``thread.finished``).
    """
    if bridge is not None:
        bridge.deactivate()

    if thread is None:
        if delete_later:
            for obj in objects:
                _safe_delete_later(obj)
            if bridge is not None:
                _safe_delete_later(bridge)
        return True

    all_objects = tuple(
        obj for obj in (*objects, bridge) if obj is not None and obj is not thread
    )

    is_running_fn = getattr(thread, "isRunning", None)
    try:
        is_running = bool(is_running_fn()) if callable(is_running_fn) else True
    except RuntimeError:
        logger.debug("%s", error_context, exc_info=True)
        return True

    if is_running:
        # Ensure real QThreads stay anchored until thread.finished even if
        # the caller drops its attributes before the thread exits.
        is_qt_thread = isinstance(thread, QtCore.QObject) and isinstance(
            thread, QtCore.QThread
        )
        if is_qt_thread:
            anchor_thread(thread, *all_objects, delete_later=delete_later)
        req_int = getattr(thread, "requestInterruption", None)
        if callable(req_int):
            try:
                req_int()
            except RuntimeError:
                logger.debug("%s", error_context, exc_info=True)
        quit_fn = getattr(thread, "quit", None)
        if callable(quit_fn):
            try:
                quit_fn()
            except RuntimeError:
                logger.debug("%s", error_context, exc_info=True)
        if wait_ms > 0 and QtCore.QThread.currentThread() != thread:
            wait_fn = getattr(thread, "wait", None)
            if callable(wait_fn):
                try:
                    wait_fn(int(wait_ms))
                except RuntimeError:
                    logger.debug("%s", error_context, exc_info=True)
                    return True
        try:
            still_running = bool(is_running_fn()) if callable(is_running_fn) else False
            if still_running:
                if not is_qt_thread and delete_later:
                    _safe_delete_later(thread)
                return False
        except RuntimeError:
            logger.debug("%s", error_context, exc_info=True)
            return True

    # Thread is not running: if it was anchored, let its queued finished cleanup
    # handle deletion if it ran, or clean up now if it never started.
    existing = _ANCHORED_BY_ID.get(id(thread))
    if existing is not None and not existing._cleaned:
        is_finished = getattr(thread, "isFinished", None)
        try:
            finished = bool(is_finished()) if callable(is_finished) else True
        except RuntimeError:
            finished = True
        if not finished:
            # Thread was never started — clean up immediately so anchor doesn't leak.
            existing.cleanup()
    else:
        if delete_later:
            for obj in all_objects:
                _safe_delete_later(obj)
            _safe_delete_later(thread)
    return True


class CallableTaskThread(QtCore.QThread):
    """Background ``QThread`` executing a zero-arg callable with ``succeeded``/``failed`` signals."""

    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(
        self,
        fn: Callable[[], Any],
        parent: QtCore.QObject | None = None,
        *,
        stack_size: int = DEFAULT_WORKER_THREAD_STACK_SIZE,
    ) -> None:
        super().__init__(parent)
        configure_worker_thread_stack(self, stack_size=stack_size)
        self._fn = fn

    def run(self) -> None:  # noqa: N802
        try:
            self.succeeded.emit(self._fn())
        except Exception as exc:
            self.failed.emit(str(exc))


class NamedTaskThread(QtCore.QThread):
    """Background ``QThread`` executing a named zero-arg task with ``finishedResult``/``failed`` signals."""

    finishedResult = QtCore.Signal(str, object)
    failed = QtCore.Signal(str, str)

    def __init__(
        self,
        task_name: str,
        fn: Callable[[], Any],
        parent: QtCore.QObject | None = None,
        *,
        log_errors: bool = False,
        error_log_prefix: str = "Background task",
        stack_size: int = DEFAULT_WORKER_THREAD_STACK_SIZE,
    ) -> None:
        super().__init__(parent)
        configure_worker_thread_stack(self, stack_size=stack_size)
        self._task_name = str(task_name)
        self._fn = fn
        self._log_errors = bool(log_errors)
        self._error_log_prefix = str(error_log_prefix)

    def run(self) -> None:  # noqa: N802
        try:
            result = self._fn()
        except Exception as exc:
            if self._log_errors:
                logger.error(
                    "%s '%s' failed: %s",
                    self._error_log_prefix,
                    self._task_name,
                    exc,
                    exc_info=True,
                )
            self.failed.emit(self._task_name, str(exc))
            return
        self.finishedResult.emit(self._task_name, result)


class StudioTaskThread(QtCore.QThread):
    """Background ``QThread`` for studio workflows with log, progress, and cancel support."""

    logLine = QtCore.Signal(str)
    progressChanged = QtCore.Signal(int, str)
    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(object)

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        cancel_event: threading.Event | None = None,
        parent: QtCore.QObject | None = None,
        stack_size: int = DEFAULT_WORKER_THREAD_STACK_SIZE,
    ) -> None:
        super().__init__(parent)
        configure_worker_thread_stack(self, stack_size=stack_size)
        self._fn = fn
        self._cancel_event = cancel_event or threading.Event()

    @property
    def cancel_event(self) -> threading.Event:
        return self._cancel_event

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:  # noqa: N802
        try:
            result = self._fn(
                log_callback=self.logLine.emit,
                progress_callback=self.progressChanged.emit,
                cancel_event=self._cancel_event,
            )
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(exc)


def retire_worker_thread(
    worker: QtCore.QThread | None,
    *,
    wait_ms: int = 1500,
    disconnect_pairs: Sequence[tuple[Any, Any]] = (),
    disconnect_signals: Sequence[str] = (),
    cancel: bool = True,
    delete_later: bool = True,
    error_context: str = "Failed stopping background worker thread",
) -> bool:
    """Disconnect signals, request cancellation, wait, and safely retire a QThread worker.

    If ``worker`` is still running after ``wait_ms``, it is detached from its
    Qt parent (``setParent(None)``) and anchored via :func:`anchor_thread`
    until ``worker.finished`` fires on the GUI thread.

    Returns ``True`` if the worker is no longer running (or ``None``), or
    ``False`` if it is still draining in the background.
    """
    if worker is None:
        return True

    for sig, slot in disconnect_pairs:
        if sig is not None:
            with contextlib.suppress(Exception):
                sig.disconnect(slot)

    for sig_name in disconnect_signals:
        sig = getattr(worker, sig_name, None)
        if sig is not None:
            with contextlib.suppress(Exception):
                sig.disconnect()

    is_running_fn = getattr(worker, "isRunning", None)
    try:
        is_running = bool(is_running_fn()) if callable(is_running_fn) else False
    except RuntimeError:
        logger.debug("%s", error_context, exc_info=True)
        return True

    if is_running:
        if cancel:
            for cancel_attr in ("request_cancel", "request_stop", "cancel"):
                cancel_fn = getattr(worker, cancel_attr, None)
                if callable(cancel_fn):
                    try:
                        cancel_fn()
                    except RuntimeError:
                        logger.debug("%s", error_context, exc_info=True)
                    break
        req_int = getattr(worker, "requestInterruption", None)
        if callable(req_int):
            try:
                req_int()
            except RuntimeError:
                logger.debug("%s", error_context, exc_info=True)

        if wait_ms > 0 and QtCore.QThread.currentThread() != worker:
            wait_fn = getattr(worker, "wait", None)
            if callable(wait_fn):
                try:
                    wait_fn(int(wait_ms))
                except RuntimeError:
                    logger.debug("%s", error_context, exc_info=True)
                    return True

        try:
            still_running = bool(is_running_fn()) if callable(is_running_fn) else False
        except RuntimeError:
            logger.debug("%s", error_context, exc_info=True)
            return True

        if still_running:
            set_parent = getattr(worker, "setParent", None)
            if callable(set_parent):
                with contextlib.suppress(RuntimeError):
                    set_parent(None)
            is_qt_thread = isinstance(worker, QtCore.QObject) and isinstance(
                worker, QtCore.QThread
            )
            if is_qt_thread:
                entry = anchor_thread(worker, delete_later=delete_later)
                try:
                    if callable(is_running_fn) and not is_running_fn():
                        entry.cleanup()
                        return True
                except RuntimeError:
                    entry.cleanup()
                    return True
            elif delete_later:
                _safe_delete_later(worker)
            return False

    existing = _ANCHORED_BY_ID.get(id(worker))
    if existing is not None and not existing._cleaned:
        is_finished = getattr(worker, "isFinished", None)
        try:
            finished = bool(is_finished()) if callable(is_finished) else True
        except RuntimeError:
            finished = True
        if not finished:
            existing.cleanup()
    elif delete_later:
        _safe_delete_later(worker)
    return True


def safe_single_shot(
    owner: Any,
    delay_ms: int,
    callback: Callable[[], None],
) -> None:
    """Schedule a single-shot Qt timer that skips execution if ``owner`` was destroyed."""
    if owner is None:
        return

    is_qobject = isinstance(owner, QtCore.QObject)
    destroyed = False

    def _on_destroyed(*_args: Any) -> None:
        nonlocal destroyed
        destroyed = True

    if is_qobject:
        try:
            owner.objectName()
            owner.destroyed.connect(_on_destroyed)
        except RuntimeError:
            return

    try:
        owner_ref: Any = weakref.ref(owner)
    except TypeError:
        owner_ref = None

    def _guarded() -> None:
        if destroyed:
            return
        target = owner_ref() if owner_ref is not None else owner
        if target is None:
            return
        if is_qobject:
            try:
                target.objectName()
            except RuntimeError:
                return
        callback()

    QtCore.QTimer.singleShot(max(0, int(delay_ms)), _guarded)


__all__ = [
    "CallableTaskThread",
    "DEFAULT_WORKER_THREAD_STACK_SIZE",
    "GuiThreadBridge",
    "NamedTaskThread",
    "StudioTaskThread",
    "anchor_thread",
    "attach_worker_to_thread",
    "configure_worker_thread_stack",
    "retire_thread",
    "retire_worker_thread",
    "safe_single_shot",
]
