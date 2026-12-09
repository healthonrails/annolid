"""Text-to-speech playback and voice dictation mixin for CaptionWidget."""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from qtpy import QtCore
from qtpy.QtCore import QMetaObject, Qt

from annolid.gui.widgets.caption_tasks import ReadCaptionTask
from annolid.gui.widgets.caption_theme import build_caption_icon, caption_theme_tokens
from annolid.services.caption_service import sanitize_caption_text
from annolid.services.voice_service import chunk_text_for_speech
from annolid.utils.audio_playback import play_audio_buffer, stop_audio_playback
from annolid.utils.tts_settings import get_tts_settings_snapshot

logger = logging.getLogger(__name__)


def _resolve_caption_attr(name: str, default: Any) -> Any:
    caption_mod = sys.modules.get("annolid.gui.widgets.caption")
    if caption_mod is not None and hasattr(caption_mod, name):
        return getattr(caption_mod, name)
    return default


class CaptionVoiceTtsMixin:
    """Mixin handling caption TTS read-aloud and microphone voice dictation."""

    # ------------------------------------------------------------ TTS read aloud
    def _get_selected_text(self) -> str:
        cursor = self.text_edit.textCursor()
        if cursor is None or not cursor.hasSelection():
            return ""
        return cursor.selectedText().replace("\u2029", "\n").strip()

    def _text_to_read(self) -> Tuple[str, bool]:
        selected = self._get_selected_text()
        if selected:
            return selected, True
        return self.get_caption().strip(), False

    def _update_read_label_for_selection(
        self, has_selection: Optional[bool] = None
    ) -> None:
        if not hasattr(self, "read_label"):
            return
        if self._active_read_task is not None:
            self.read_label.setText("Stop")
            return
        if has_selection is None:
            cursor = self.text_edit.textCursor()
            has_selection = bool(cursor and cursor.hasSelection())
        self.read_label.setText("Read sel." if has_selection else "Read")

    def _reset_read_label(self) -> None:
        self._update_read_label_for_selection()

    def read_caption_async(self) -> None:
        """Read the caption aloud in chunks; clicking while reading stops playback."""
        if self._active_read_task is not None:
            self._active_read_task.request_cancel()
            stop_fn = _resolve_caption_attr("stop_audio_playback", stop_audio_playback)
            stop_fn()
            self.show_status("Stopping speech playback…", auto_clear_ms=1500)
            return

        text_to_read, from_selection = self._text_to_read()
        if not text_to_read:
            self.show_status("Caption is empty — nothing to read.", auto_clear_ms=2000)
            return

        self._tts_settings_snapshot = self._load_tts_settings_snapshot()
        self.read_label.setText("Stop")
        self.read_button.setIcon(
            build_caption_icon("media-playback-stop", color="#ffffff", size=16)
        )
        self.show_status(
            "Reading selection…" if from_selection else "Reading caption…",
            level="busy",
            busy=True,
        )
        read_task_cls = _resolve_caption_attr("ReadCaptionTask", ReadCaptionTask)
        task = read_task_cls(
            self,
            text=text_to_read,
            tts_settings=self._tts_settings_snapshot,
        )
        self._active_read_task = task
        self.thread_pool.start(task)

    @QtCore.Slot()
    def on_read_caption_finished(self) -> None:
        self._active_read_task = None
        self.read_button.setEnabled(True)
        self.read_button.setIcon(
            build_caption_icon("media-playback-start", color="#ffffff", size=16)
        )
        self._reset_read_label()
        if not self._has_active_operations():
            self.clear_status()

    @QtCore.Slot(str)
    def _on_read_caption_error(self, message: str) -> None:
        self.show_status(message, level="error", auto_clear_ms=5000)

    def read_caption(
        self,
        text_to_read: str,
        tts_settings: Optional[Dict[str, object]] = None,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """Synthesize and play provided text in sentence-aware chunks."""
        tts_settings = tts_settings or self._load_tts_settings_snapshot()
        text_to_read = (text_to_read or "").strip()
        error_msg = ""
        try:
            if not text_to_read:
                return
            from annolid.agents.tts_router import synthesize_tts

            chunk_fn = _resolve_caption_attr(
                "chunk_text_for_speech", chunk_text_for_speech
            )
            play_fn = _resolve_caption_attr("play_audio_buffer", play_audio_buffer)

            chunks = list(chunk_fn(text_to_read)) or [text_to_read]
            for chunk in chunks:
                if cancel_event is not None and cancel_event.is_set():
                    return
                audio_data = synthesize_tts(chunk, tts_settings)
                if not audio_data:
                    error_msg = "Text-to-speech synthesis failed."
                    break
                if cancel_event is not None and cancel_event.is_set():
                    return
                samples, sample_rate = audio_data
                played = play_fn(samples, sample_rate, blocking=True)
                if not played:
                    error_msg = "Audio playback skipped: no usable audio output device detected."
                    break
        except Exception as exc:
            logger.warning("Error reading caption via TTS: %s", exc)
            error_msg = f"Text-to-speech failed: {exc}"
        finally:
            if not self._closed:
                try:
                    self.readCaptionFinished.emit()
                    if error_msg:
                        QMetaObject.invokeMethod(
                            self,
                            "_on_read_caption_error",
                            Qt.QueuedConnection,
                            QtCore.Q_ARG(str, error_msg),
                        )
                except RuntimeError:
                    pass

    def _load_tts_settings_snapshot(self) -> Dict[str, object]:
        snapshot_fn = _resolve_caption_attr(
            "get_tts_settings_snapshot", get_tts_settings_snapshot
        )
        return snapshot_fn()

    # ------------------------------------------------------------ voice dictation
    def toggle_recording(self) -> None:
        """Toggle voice dictation state."""
        if self._is_transcribing and not self.is_recording:
            self.show_status(
                "Still transcribing previous recording…", auto_clear_ms=2000
            )
            return
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()

    def start_recording(self) -> None:
        """Start voice dictation in a background daemon thread."""
        with self._voice_lock:
            if self.is_recording or self._is_transcribing:
                return
            self.is_recording = True
            self._is_transcribing = True
            self._voice_target_image = self.image_path
            self._record_stop_event.clear()

        t = caption_theme_tokens(self._is_dark)
        self.record_button.setStyleSheet(
            f"""
            QPushButton {{
                border: none;
                background-color: {t["record_active"]};
                border-radius: 14px;
            }}
            """
        )
        self.record_button.setIcon(
            build_caption_icon("media-playback-stop", color="#ffffff", size=16)
        )
        self.record_label.setText("Stop")
        self.show_status(
            "Recording speech… Click Stop when finished.", level="busy", busy=True
        )
        threading.Thread(target=self.record_voice, daemon=True).start()

    def stop_recording(self) -> None:
        """Signal the voice recorder thread to stop and transcribe."""
        self.is_recording = False
        self._record_stop_event.set()
        self.record_label.setText("Transcribing…")
        self.show_status("Converting speech to text…", level="busy", busy=False)

    def _emit_voice_error(self, message: str) -> None:
        if self._closed:
            return
        try:
            QMetaObject.invokeMethod(
                self,
                "_on_voice_recording_error",
                Qt.QueuedConnection,
                QtCore.Q_ARG(str, message),
            )
        except RuntimeError:
            pass

    @staticmethod
    def _transcribe_wav_file(wav_path: str) -> str:
        """Transcribe a WAV file using Moonshine ONNX with optional Whisper fallback."""
        try:
            from annolid.agents.speech_recognition import transcribe_audio

            with open(wav_path, "rb") as fh:
                result = transcribe_audio(fh.read())
            if isinstance(result, (list, tuple)) and result:
                text = str(result[0] or "").strip()
                if text:
                    return text
            elif result:
                text = str(result).strip()
                if text:
                    return text
        except ImportError:
            pass

        try:
            import torch
            from transformers import pipeline

            device = 0 if torch.cuda.is_available() else -1
            asr = pipeline(
                "automatic-speech-recognition",
                model="openai/whisper-tiny",
                device=device,
            )
            out = asr(
                wav_path,
                return_timestamps=False,
                generate_kwargs={"task": "transcribe"},
            )
            if isinstance(out, dict):
                return str(out.get("text", "")).strip()
            return str(out or "").strip()
        except ImportError as exc:
            raise ImportError(
                "Local speech transcription requires 'useful-moonshine-onnx' "
                "or 'transformers' + 'torch'."
            ) from exc

    def _record_with_sounddevice(self) -> Optional[str]:
        """Fallback microphone recorder using sounddevice + soundfile + local ASR."""
        import numpy as np
        import sounddevice as sd
        import soundfile as sf

        sample_rate = 16000
        audio_chunks: List[Any] = []

        def _callback(indata, frames, stream_time, status) -> None:
            del frames, stream_time
            if not status:
                audio_chunks.append(indata.copy())

        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            callback=_callback,
        ):
            while self.is_recording and not self._record_stop_event.is_set():
                time.sleep(0.08)

        if not audio_chunks:
            return ""
        audio_data = np.concatenate(audio_chunks, axis=0).reshape(-1)
        if float(np.abs(audio_data).max(initial=0.0)) < 1e-4:
            return ""

        fd, tmp_wav = tempfile.mkstemp(prefix="annolid_caption_voice_", suffix=".wav")
        os.close(fd)
        try:
            sf.write(tmp_wav, audio_data, sample_rate)
            return self._transcribe_wav_file(tmp_wav)
        finally:
            try:
                if os.path.exists(tmp_wav):
                    os.remove(tmp_wav)
            except OSError:
                pass

    def record_voice(self) -> None:
        """Record voice input safely off the UI thread and emit transcribed text."""
        try:
            try:
                import speech_recognition as sr
            except ImportError:
                sr = None

            if sr is None:
                try:
                    text = self._record_with_sounddevice()
                except ImportError as exc:
                    msg = str(exc) or (
                        "Voice recording requires 'SpeechRecognition' + 'pyaudio' "
                        "or 'sounddevice' + 'soundfile'."
                    )
                    if "sounddevice" in msg or "soundfile" in msg or "No module" in msg:
                        msg = (
                            "Voice recording requires 'SpeechRecognition' + 'pyaudio' "
                            "or 'sounddevice' + 'soundfile'."
                        )
                    self._emit_voice_error(msg)
                    return
                except Exception as exc:
                    self._emit_voice_error(f"Voice recording failed: {exc}")
                    return

                if not text:
                    self._emit_voice_error("No speech was captured.")
                    return
                if not self._closed:
                    QMetaObject.invokeMethod(
                        self,
                        "_dispatch_voice_recording",
                        Qt.QueuedConnection,
                        QtCore.Q_ARG(str, text),
                    )
                return

            recognizer = sr.Recognizer()
            audio_chunks = []
            with sr.Microphone() as source:
                while self.is_recording and not self._record_stop_event.is_set():
                    try:
                        chunk = recognizer.listen(
                            source, timeout=0.8, phrase_time_limit=6.0
                        )
                        audio_chunks.append(chunk)
                    except sr.WaitTimeoutError:
                        continue

                if not audio_chunks:
                    self._emit_voice_error("No speech was captured.")
                    return

                complete_audio = sr.AudioData(
                    b"".join(chunk.get_raw_data() for chunk in audio_chunks),
                    source.SAMPLE_RATE,
                    source.SAMPLE_WIDTH,
                )

            try:
                from annolid.agents.speech_recognition import transcribe_audio

                transcribed = transcribe_audio(complete_audio.get_wav_data())
                text = (
                    str(transcribed[0])
                    if isinstance(transcribed, (list, tuple)) and transcribed
                    else str(transcribed or "")
                ).strip()
            except Exception:
                text = str(recognizer.recognize_google(complete_audio) or "").strip()

            if not text:
                self._emit_voice_error("Could not understand audio.")
                return

            if not self._closed:
                QMetaObject.invokeMethod(
                    self,
                    "_dispatch_voice_recording",
                    Qt.QueuedConnection,
                    QtCore.Q_ARG(str, text),
                )
        except Exception as exc:
            err_name = type(exc).__name__
            if err_name == "UnknownValueError":
                self._emit_voice_error("Could not understand audio.")
            elif err_name == "RequestError":
                self._emit_voice_error("Speech recognition service error.")
            else:
                logger.warning("Voice dictation failed: %s", exc)
                self._emit_voice_error(f"Voice dictation failed: {exc}")
        finally:
            with self._voice_lock:
                self.is_recording = False
                self._is_transcribing = False
                self._record_stop_event.set()

    @QtCore.Slot(str)
    def _dispatch_voice_recording(self, transcribed_text: str) -> None:
        """Emit public voiceRecordingFinished signal on the UI thread."""
        if (
            self._voice_target_image
            and self.image_path
            and self._voice_target_image != self.image_path
            and self._voice_target_image not in self._canvas_snapshot_paths
            and self.image_path not in self._canvas_snapshot_paths
        ):
            self.stop_recording_ui_reset()
            self.show_status(
                "Discarded voice dictation because the active image changed.",
                auto_clear_ms=3000,
            )
            return
        self.voiceRecordingFinished.emit(transcribed_text)

    @QtCore.Slot()
    def stop_recording_ui_reset(self) -> None:
        """Reset record button styling and label on the UI thread."""
        with self._voice_lock:
            self.is_recording = False
            self._is_transcribing = False
        t = caption_theme_tokens(self._is_dark)
        self.record_button.setStyleSheet(
            f"""
            QPushButton {{
                border: none;
                background-color: {t["record_bg"]};
                border-radius: 14px;
            }}
            QPushButton:hover {{
                background-color: {t["record_hover"]};
            }}
            """
        )
        self.record_button.setIcon(
            build_caption_icon("microphone", color="#ffffff", size=16)
        )
        self.record_label.setText("Record")

    @QtCore.Slot(str)
    def _on_voice_recording_error(self, message: str) -> None:
        self.stop_recording_ui_reset()
        self.show_status(message, level="error", auto_clear_ms=5000)

    @QtCore.Slot(str)
    def on_voice_recording_finished(self, transcribed_text: str) -> None:
        """Append transcribed voice text cleanly on the UI thread (Undo-able)."""
        self.stop_recording_ui_reset()
        addition = sanitize_caption_text(transcribed_text).strip()
        if not addition:
            self.clear_status()
            return
        existing = self.get_caption()
        if existing and not existing.endswith((" ", "\n")):
            combined = f"{existing} {addition}"
        else:
            combined = f"{existing}{addition}"
        self.set_view_mode("caption")
        self.set_caption(combined, mark_dirty=True)
        self.show_status(
            "Speech added to caption (Ctrl+Z to undo).", auto_clear_ms=3000
        )
