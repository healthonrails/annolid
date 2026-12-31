"""Background speech synthesis task and TTS snapshot helper for PdfViewerWidget."""

from __future__ import annotations

import json
import threading
from typing import TYPE_CHECKING, Callable, Dict, Generic, Optional, TypeVar

from qtpy import QtCore

from annolid.gui.widgets.pdf_viewer_bridge import _SpeakToken
from annolid.services.speech_highlighting import (
    analyze_audio_speech_segments,
    chunk_speech_text,
    is_speakable_text,
    normalize_speech_text,
)
from annolid.utils.audio_playback import play_audio_buffer
from annolid.utils.logger import logger
from annolid.utils.tts_settings import get_tts_settings_snapshot

if TYPE_CHECKING:  # pragma: no cover
    from annolid.gui.widgets.pdf_viewer_impl import PdfViewerWidget


_T = TypeVar("_T")


class _DaemonJob(Generic[_T]):
    """Single-shot daemon thread job that never blocks Python atexit or QThreadPool."""

    def __init__(
        self,
        fn: Callable[[], _T],
        *,
        name: str = "annolid-tts-synth",
    ) -> None:
        self._fn = fn
        self._done = threading.Event()
        self._result: Optional[_T] = None
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self._result = self._fn()
        except BaseException as exc:
            self._error = exc
        finally:
            self._done.set()

    def wait(
        self,
        cancelled: Callable[[], bool],
        *,
        poll_interval_s: float = 0.05,
    ) -> tuple[bool, Optional[_T]]:
        """Wait for completion while aborting promptly when ``cancelled()`` turns True."""
        while not self._done.wait(timeout=poll_interval_s):
            if cancelled():
                return False, None
        if cancelled():
            return False, None
        if self._error is not None:
            raise self._error
        return True, self._result


def build_tts_settings_snapshot() -> Dict[str, object]:
    """Load and merge persisted TTS settings with defaults."""
    return get_tts_settings_snapshot()


class _SpeakTextTask(QtCore.QRunnable):
    """Background task to convert text chunks to speech and synchronize highlights."""

    def __init__(
        self,
        widget: "PdfViewerWidget",
        text: str,
        tts_settings: Dict[str, object],
        chunks: Optional[list[str]] = None,
        token: Optional[_SpeakToken] = None,
        strip_fillers: bool = True,
    ) -> None:
        super().__init__()
        self.widget = widget
        self.text = text
        self.tts_settings = tts_settings
        self.chunks = chunks
        self.token = token
        self.strip_fillers = bool(strip_fillers)

    def run(self) -> None:  # pragma: no cover - involves audio
        session_id = int(getattr(self.token, "session_id", 0) or 0)
        try:
            text = normalize_speech_text(self.text, strip_fillers=self.strip_fillers)
            if not text or not is_speakable_text(text):
                return
            engine = (
                str(self.tts_settings.get("engine", "kokoro") or "kokoro")
                .strip()
                .lower()
            )
            max_chars = 600 if engine == "neutts" else 420
            if self.chunks:
                raw_chunks = [
                    normalize_speech_text(c, strip_fillers=self.strip_fillers)
                    for c in self.chunks
                ]
                indexed_chunks = [
                    (orig_idx, chunk)
                    for orig_idx, chunk in enumerate(raw_chunks)
                    if chunk and is_speakable_text(chunk)
                ]
            else:
                split = self._chunk_text(text, max_chars=max_chars)
                indexed_chunks = [
                    (orig_idx, chunk)
                    for orig_idx, chunk in enumerate(split)
                    if chunk and is_speakable_text(chunk)
                ]
            if not indexed_chunks:
                return

            def cancelled() -> bool:
                return bool(self.token is not None and self.token.cancelled)

            def notify_chunk(
                orig_index: int,
                duration_ms: int,
                speech_segments: list[tuple[int, int]],
            ) -> None:
                if cancelled():
                    return
                segments_json = (
                    json.dumps([[int(s), int(e)] for s, e in speech_segments])
                    if speech_segments
                    else "[]"
                )
                try:
                    QtCore.QMetaObject.invokeMethod(
                        self.widget,
                        "_on_speak_chunk_aligned",
                        QtCore.Qt.QueuedConnection,
                        QtCore.Q_ARG(int, session_id),
                        QtCore.Q_ARG(int, int(orig_index)),
                        QtCore.Q_ARG(int, int(duration_ms)),
                        QtCore.Q_ARG(str, segments_json),
                    )
                except RuntimeError:
                    pass

            def notify_error(message: str) -> None:
                if cancelled():
                    return
                try:
                    QtCore.QMetaObject.invokeMethod(
                        self.widget,
                        "_on_speak_error",
                        QtCore.Qt.QueuedConnection,
                        QtCore.Q_ARG(int, session_id),
                        QtCore.Q_ARG(str, str(message)),
                    )
                except RuntimeError:
                    pass

            try:
                from annolid.agents import tts_router

                synthesize_tts = tts_router.synthesize_tts
                get_last_tts_error = getattr(
                    tts_router, "get_last_tts_error", lambda: ""
                )

                def synthesize(
                    chunk: str,
                ) -> Optional[tuple[object, int, int, list[tuple[int, int]]]]:
                    if cancelled() or not is_speakable_text(chunk):
                        return None
                    audio_data = synthesize_tts(chunk, self.tts_settings)
                    if cancelled():
                        return None
                    if not audio_data:
                        detail = str(get_last_tts_error() or "").strip()
                        if detail:
                            raise RuntimeError(detail)
                        logger.debug(
                            "Skipping non-voiced TTS chunk (%d chars): %r",
                            len(chunk),
                            chunk[:60],
                        )
                        return None
                    samples, sample_rate = audio_data
                    duration_ms = 0
                    try:
                        duration_ms = int(
                            round((len(samples) / float(sample_rate)) * 1000)
                        )
                    except Exception:
                        duration_ms = 0
                    speech_segments: list[tuple[int, int]] = []
                    if duration_ms > 0:
                        try:
                            speech_segments = analyze_audio_speech_segments(
                                samples, int(sample_rate)
                            )
                        except Exception:
                            speech_segments = []
                    return (
                        samples,
                        int(sample_rate),
                        int(duration_ms),
                        speech_segments,
                    )

                # Use genuine daemon threads rather than ThreadPoolExecutor so
                # cancelled mid-flight TTS synthesis never stalls QThreadPool
                # teardown or Python's concurrent.futures atexit join().
                current_job = _DaemonJob(
                    lambda c=indexed_chunks[0][1]: synthesize(c),
                    name=f"annolid-pdf-tts-s{session_id}-c0",
                )
                for pos, (orig_idx, _chunk_text) in enumerate(indexed_chunks):
                    if cancelled():
                        return
                    completed, result = current_job.wait(cancelled)
                    if not completed or cancelled():
                        return
                    next_job: Optional[
                        _DaemonJob[
                            Optional[tuple[object, int, int, list[tuple[int, int]]]]
                        ]
                    ] = None
                    if pos + 1 < len(indexed_chunks) and not cancelled():
                        next_chunk_text = indexed_chunks[pos + 1][1]
                        next_job = _DaemonJob(
                            lambda c=next_chunk_text: synthesize(c),
                            name=f"annolid-pdf-tts-s{session_id}-c{pos + 1}",
                        )
                    if result is not None:
                        samples, sample_rate, duration_ms, speech_segments = result
                        notify_chunk(orig_idx, duration_ms, speech_segments)
                        if cancelled():
                            return
                        play_audio_buffer(samples, sample_rate, blocking=True)
                        if cancelled():
                            return
                    if next_job is None:
                        break
                    current_job = next_job
            except Exception as exc:
                if not cancelled():
                    logger.warning("PDF speech playback failed: %s", exc)
                    notify_error(str(exc))
                return
        finally:
            try:
                QtCore.QMetaObject.invokeMethod(
                    self.widget,
                    "_on_speak_finished_for_session",
                    QtCore.Qt.QueuedConnection,
                    QtCore.Q_ARG(int, session_id),
                )
            except RuntimeError:
                pass

    @staticmethod
    def _chunk_text(text: str, max_chars: int = 420) -> list[str]:
        return chunk_speech_text(text, max_chars=max_chars)


__all__ = ["_SpeakTextTask", "build_tts_settings_snapshot"]
