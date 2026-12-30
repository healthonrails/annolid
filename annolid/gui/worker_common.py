"""General-purpose Qt worker threads and QObjects for Annolid GUI background tasks."""

from __future__ import annotations

import asyncio
import functools
import inspect
import os
from pathlib import Path
import sys
import threading
from typing import Optional

from qtpy import QtCore
from qtpy.QtCore import QObject, QThread, Signal

from annolid.utils.cancellation import ObservableStopEvent
from annolid.utils.logger import logger


def _resolve_extract_frames_from_video():
    import annolid.gui.workers as workers_mod

    return workers_mod.extract_frames_from_video


class PredictionWorker(QObject):
    stop_signal = Signal()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._stopped = False

    def is_stopped(self):
        return self._stopped

    def stop(self):
        self._stopped = True
        self.stop_signal.emit()


class FlexibleWorker(QtCore.QObject):
    """
    A flexible worker class that runs a given function in a separate thread.
    Provides signals to indicate the start, progress, return value, and completion of the task.
    """

    start_signal = QtCore.Signal()
    finished_signal = QtCore.Signal(object)
    result_signal = QtCore.Signal(object)
    stop_signal = QtCore.Signal()
    progress_signal = QtCore.Signal(int)
    preview_signal = QtCore.Signal(object)

    def __init__(self, task_function, *args, **kwargs):
        """
        Initialize the FlexibleWorker with the function to run and its arguments.

        :param task_function: The function to be executed.
        :param args: Positional arguments for the function.
        :param kwargs: Keyword arguments for the function.
        """
        super().__init__()
        self._task_function = task_function
        self._args = args
        self._kwargs = kwargs
        self._is_stopped = False
        self._running = False
        self._stop_pending_before_run = False
        self._stop_event = ObservableStopEvent()
        self._annotation_store_session_dir: Optional[Path] = None

        # Connect the stop signal to the stop method
        self.stop_signal.connect(self._stop)

    def set_annotation_store_session_dir(
        self, session_dir: Optional[str | Path]
    ) -> None:
        self._annotation_store_session_dir = Path(session_dir) if session_dir else None

    @property
    def stop_event(self) -> threading.Event:
        return self._stop_event

    def run(self):
        """
        Executes the task function with the provided arguments.
        Emits signals for result and completion when done.
        """
        result = None
        error = None
        self._running = True
        try:
            if self._stop_pending_before_run:
                self._stop_pending_before_run = False
                self._is_stopped = True
                self._stop_event.set()
                result = "Stopped"
            else:
                self._is_stopped = False
                self._stop_event.clear()
                kwargs = dict(self._kwargs)
                kwargs = self._inject_cancellation_kwargs(kwargs)
                session_dir = getattr(self, "_annotation_store_session_dir", None)
                if session_dir is not None:
                    from annolid.infrastructure import AnnotationStore

                    with AnnotationStore.write_session(session_dir):
                        result = self._task_function(*self._args, **kwargs)
                else:
                    result = self._task_function(*self._args, **kwargs)
        except Exception as exc:
            error = exc
        finally:
            self._running = False

        if error is not None:
            self._emit_if_alive(self.finished_signal, error)
            return
        self._emit_if_alive(self.result_signal, result)
        self._emit_if_alive(self.finished_signal, result)

    def _stop(self):
        """
        Stops the worker by setting the stop flag.
        """
        self._is_stopped = True
        if not self._running:
            self._stop_pending_before_run = True
        self._stop_event.set()
        self._request_stop_on_target()

    def is_stopped(self):
        """
        Check if the worker has been stopped.

        :return: True if the worker is stopped, otherwise False.
        """
        return self._is_stopped

    def request_stop(self):
        """Public helper to request a cooperative stop."""
        self._stop()

    def _iter_target_candidates(self):
        """Yield task callable, unwrapped partial functions, and bound owners."""
        seen: set[int] = set()
        curr = self._task_function
        while curr is not None and id(curr) not in seen:
            seen.add(id(curr))
            yield curr
            owner = getattr(curr, "__self__", None)
            if owner is not None and id(owner) not in seen:
                seen.add(id(owner))
                yield owner
            curr = curr.func if isinstance(curr, functools.partial) else None

    def allows_force_terminate(self) -> bool:
        """Return whether the target can be safely killed with QThread.terminate()."""
        for candidate in self._iter_target_candidates():
            value = getattr(candidate, "allow_force_thread_terminate", None)
            if value is not None:
                return bool(value)
            method = getattr(candidate, "allows_force_terminate", None)
            if callable(method):
                try:
                    return bool(method())
                except Exception:
                    logger.debug(
                        "FlexibleWorker target termination policy failed.",
                        exc_info=True,
                    )
        return True

    def _inject_cancellation_kwargs(self, kwargs: dict) -> dict:
        """Inject pred_worker/stop_event if the task function supports them."""
        try:
            sig = inspect.signature(self._task_function)
        except (TypeError, ValueError):
            return kwargs

        params = sig.parameters
        if "pred_worker" in params and "pred_worker" not in kwargs:
            kwargs["pred_worker"] = self
        if "stop_event" in params and "stop_event" not in kwargs:
            kwargs["stop_event"] = self._stop_event
        return kwargs

    def _request_stop_on_target(self) -> None:
        """If the task function exposes a stop API, invoke it."""
        for candidate in self._iter_target_candidates():
            request_stop = getattr(candidate, "request_stop", None)
            if callable(request_stop):
                try:
                    request_stop()
                except Exception:
                    logger.debug(
                        "FlexibleWorker target stop request failed.", exc_info=True
                    )
                return

    def report_progress(self, progress):
        """
        Reports the progress of the task.

        :param progress: An integer representing the progress percentage.
        """
        self._emit_if_alive(self.progress_signal, progress)

    def report_preview(self, payload):
        """Emit an intermediate preview/update payload to the GUI thread."""
        self._emit_if_alive(self.preview_signal, payload)

    def _emit_if_alive(self, signal, *args) -> bool:
        """Emit a signal if the QObject is still alive."""
        try:
            return self._safe_emit(signal, *args)
        except RuntimeError:
            logger.debug("FlexibleWorker signal emission failed (object deleted).")
            return False

    def _safe_emit(self, signal, *args) -> bool:
        """Emit a Qt signal defensively if the QObject is still alive."""
        try:
            signal.emit(*args)
            return True
        except RuntimeError:
            logger.debug("FlexibleWorker signal emission failed (object deleted).")
            return False


class FrameExtractorWorker(QThread):
    progress = Signal(int)
    finished = Signal(str)
    error = Signal(str)

    def __init__(
        self,
        videos,
        output_folder,
        num_frames=5,
        *,
        algo: str = "uniform",
        task: str = "general",
        feature_backend: str = "auto",
        extract_images: bool = True,
        selection_config: Optional[object] = None,
    ):
        super().__init__()
        self.videos = list(videos or [])
        self.output_folder = output_folder
        self.num_frames = int(num_frames)
        self.algo = str(algo or "uniform")
        self.task = str(task or "general")
        self.feature_backend = str(feature_backend or "auto")
        self.extract_images = bool(extract_images)
        self.selection_config = selection_config
        self.is_running = True

    def stop(self):
        self.is_running = False

    def run(self):
        finished_emitted = False
        try:
            if self.extract_images and self.output_folder:
                os.makedirs(self.output_folder, exist_ok=True)
            total = len(self.videos)
            use_smart = (
                self.selection_config is not None
                or self.algo != "uniform"
                or self.feature_backend != "auto"
                or not self.extract_images
            )
            for idx, video in enumerate(self.videos, 1):
                if not self.is_running:
                    break
                if use_smart:
                    from dataclasses import replace as _dc_replace

                    from annolid.services.frame_selection import (
                        FrameSelectionConfig,
                        select_frames_for_labeling,
                    )

                    per_video_out: Optional[str] = None
                    if self.extract_images and self.output_folder:
                        if total > 1:
                            vstem = Path(str(video)).stem.replace(" ", "_")
                            per_video_out = str(
                                Path(self.output_folder) / f"{vstem}_{self.algo}"
                            )
                        else:
                            per_video_out = str(self.output_folder)

                    if isinstance(self.selection_config, FrameSelectionConfig):
                        cfg = _dc_replace(
                            self.selection_config,
                            extract_images=self.extract_images,
                            output_dir=per_video_out,
                            annotation_dir=None,
                        )
                    else:
                        cfg = FrameSelectionConfig(
                            task=self.task,
                            algo=self.algo,
                            num_frames=self.num_frames,
                            feature_backend=self.feature_backend,
                            extract_images=self.extract_images,
                            output_dir=per_video_out,
                            exclude_labeled=False,
                            seed_from_labeled=False,
                        )
                    select_frames_for_labeling(
                        str(video),
                        config=cfg,
                        is_stopped=lambda: not self.is_running,
                    )
                else:
                    extract_fn = _resolve_extract_frames_from_video()
                    extract_fn(
                        str(video),
                        self.output_folder,
                        num_frames=self.num_frames,
                    )
                progress_value = int((idx / max(total, 1)) * 100)
                self.progress.emit(progress_value)
            self.finished.emit(str(self.output_folder or ""))
            finished_emitted = True
        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.is_running = False
            if not finished_emitted:
                self.finished.emit("")


class ProcessVideosWorker(QThread):
    progress = Signal(int)  # Signal to update progress
    finished = Signal(str)  # Signal when processing is complete
    error = Signal(str)  # Signal to handle errors

    def __init__(self, videos, agent, parent=None):
        super().__init__(parent)
        self.videos = videos
        self.agent = agent
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def stop(self) -> None:
        self.request_stop()

    def run(self):
        finished_emitted = False
        try:
            total_videos = len(self.videos)
            for idx, video_path in enumerate(self.videos, start=1):
                if self._stop_requested or self.isInterruptionRequested():
                    self.finished.emit("Processing cancelled.")
                    finished_emitted = True
                    return
                try:
                    # Define user prompt
                    user_prompt = "Describe the main activities in this video."

                    # Process video with the behavior-video service facade.
                    from annolid.services.inference import run_behavior_video_agent

                    response = run_behavior_video_agent(
                        video_path, user_prompt, self.agent
                    )

                    # Save response to a text file
                    response_file = Path(video_path).with_suffix(".txt")
                    with open(response_file, "w", encoding="utf-8") as f:
                        f.write(response)

                    # Emit progress
                    progress = int((idx / max(1, total_videos)) * 100)
                    self.progress.emit(progress)

                except Exception as e:
                    self.error.emit(f"Error processing {video_path}: {str(e)}")

            # Notify completion
            self.finished.emit("Processing complete.")
            finished_emitted = True
        except Exception as e:
            self.error.emit(str(e))
        finally:
            if not finished_emitted:
                self.finished.emit("")


class PerceptionProcessWorker(QtCore.QThread):
    """
    Background thread that runs the asynchronous PerceptionProcess inside its
    own event loop. Exposes a request_stop() helper so the GUI can trigger a
    graceful shutdown without blocking.
    """

    error = Signal(str)
    stopped = Signal()

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._perception = None
        self._shutdown_requested = threading.Event()
        self._state_lock = threading.Lock()

    def run(self):
        try:
            # macOS: avoid AVFoundation permission prompts from this worker thread.
            # Permission should be requested in the main app process.
            if sys.platform == "darwin":
                os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")
            if self._shutdown_requested.is_set():
                return
            loop = asyncio.new_event_loop()
            with self._state_lock:
                self._loop = loop
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._run_main())
        except Exception as exc:
            logger.error("Realtime perception worker error: %s", exc, exc_info=True)
            self.error.emit(str(exc))
        finally:
            try:
                asyncio.set_event_loop(None)
            except RuntimeError as exc:
                logger.debug("Failed clearing worker asyncio event loop: %s", exc)
            with self._state_lock:
                loop = self._loop
                self._loop = None
                self._perception = None
            if loop is not None and not loop.is_closed():
                loop.close()
            self.stopped.emit()

    async def _run_main(self):
        from annolid.realtime.perception import PerceptionProcess

        if self._shutdown_requested.is_set():
            return

        try:
            perception = PerceptionProcess(self.config)
        except Exception:
            with self._state_lock:
                self._perception = None
            raise

        with self._state_lock:
            self._perception = perception
            stop_now = self._shutdown_requested.is_set()

        if stop_now:
            perception.request_stop()
            try:
                await perception.shutdown()
            except Exception as exc:
                logger.error("Error during early perception shutdown: %s", exc)
            return

        try:
            await perception.run()
        finally:
            # Ensure resources are released even if run() exits unexpectedly.
            try:
                await perception.shutdown()
            except Exception as exc:
                logger.error("Error during perception shutdown: %s", exc, exc_info=True)

    def request_stop(self):
        """Signal the perception loop to terminate promptly (idempotent & race-safe)."""
        self._shutdown_requested.set()
        with self._state_lock:
            loop = self._loop
            perception = self._perception
        if perception is None:
            return
        if loop is not None and not loop.is_closed() and loop.is_running():
            try:
                loop.call_soon_threadsafe(perception.request_stop)
            except RuntimeError:
                perception.request_stop()
        else:
            perception.request_stop()


__all__ = [
    "FlexibleWorker",
    "FrameExtractorWorker",
    "PerceptionProcessWorker",
    "PredictionWorker",
    "ProcessVideosWorker",
]
