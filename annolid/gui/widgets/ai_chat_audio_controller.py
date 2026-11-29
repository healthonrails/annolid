from __future__ import annotations

import os
import tempfile
import threading
import time
from typing import Callable, Dict, Iterator

import numpy as np
from qtpy import QtCore
from qtpy.QtWidgets import QLabel, QPlainTextEdit, QPushButton

from annolid.services.voice_service import chunk_text_for_speech
from annolid.utils.tts_settings import get_tts_settings_snapshot


class _AudioUiBridge(QtCore.QObject):
    statusText = QtCore.Signal(str)
    talkButtonText = QtCore.Signal(str)
    promptText = QtCore.Signal(str)


class ChatAudioController:
    """Owns voice input (ASR) and speech output (TTS) for AI chat UI."""

    def __init__(
        self,
        *,
        status_label: QLabel,
        talk_button: QPushButton,
        prompt_text_edit: QPlainTextEdit,
        get_last_assistant_text: Callable[[], str],
    ) -> None:
        self._status_label = status_label
        self._talk_button = talk_button
        self._prompt_text_edit = prompt_text_edit
        self._get_last_assistant_text = get_last_assistant_text
        self._is_recording = False
        self._is_transcribing = False
        self._closed = False
        self._tts_lock = threading.Lock()
        self._tts_generation = 0
        self._asr_pipeline = None
        self._asr_lock = threading.Lock()
        bridge_parent = (
            status_label if isinstance(status_label, QtCore.QObject) else None
        )
        self._ui_bridge = _AudioUiBridge(bridge_parent)
        self._ui_bridge.statusText.connect(self._status_label.setText)
        self._ui_bridge.talkButtonText.connect(self._talk_button.setText)
        self._ui_bridge.promptText.connect(self._prompt_text_edit.setPlainText)

    def shutdown(self) -> None:
        """Stop active voice recording and suppress further UI bridge updates."""
        self._closed = True
        self._is_recording = False
        with self._tts_lock:
            self._tts_generation += 1

    @property
    def is_recording(self) -> bool:
        return self._is_recording

    def read_last_reply_async(self) -> None:
        text = self._get_last_assistant_text()
        if not text:
            self._set_status_text("No assistant reply to read.")
            return
        self.speak_text_async(text)

    def speak_text_async(self, text: str) -> None:
        if self._closed:
            return
        value = str(text or "").strip()
        if not value:
            self._set_status_text("No text to read.")
            return

        with self._tts_lock:
            self._tts_generation += 1
            generation = self._tts_generation

        def _run_tts() -> None:
            try:
                from annolid.utils.audio_playback import play_audio_buffer
                from annolid.agents.tts_router import synthesize_tts

                settings = self._tts_settings_snapshot()
                chunks = list(self._iter_tts_chunks(value))
                if not chunks:
                    raise RuntimeError("No text chunks generated.")

                any_played = False
                for idx, chunk in enumerate(chunks, start=1):
                    if self._closed or self._tts_generation != generation:
                        return
                    if len(chunks) > 1:
                        self._set_status_text(f"Reading chunk {idx}/{len(chunks)}…")
                    audio_data = synthesize_tts(chunk, settings)
                    if not audio_data:
                        raise RuntimeError("No audio generated.")
                    if self._closed or self._tts_generation != generation:
                        return
                    samples, sample_rate = audio_data
                    played = play_audio_buffer(samples, sample_rate, blocking=True)
                    if not played:
                        raise RuntimeError("No usable audio device found.")
                    any_played = True
                if not any_played:
                    raise RuntimeError("No audio was played.")
                if not self._closed and self._tts_generation == generation:
                    self._set_status_text("Reply read aloud.")
            except Exception as exc:
                if not self._closed and self._tts_generation == generation:
                    self._set_status_text(f"Read failed: {exc}")

        threading.Thread(target=_run_tts, daemon=True).start()

    @staticmethod
    def _iter_tts_chunks(
        text: str, max_chunk_chars: int = 700, fallback_chunk_chars: int = 300
    ) -> Iterator[str]:
        """Yield sentence-aware chunks suitable for robust TTS synthesis/playback."""
        return iter(
            chunk_text_for_speech(
                text,
                max_chunk_chars=max_chunk_chars,
                fallback_chunk_chars=fallback_chunk_chars,
            )
        )

    def toggle_recording(self) -> None:
        if self._closed:
            return
        if self._is_transcribing and not self._is_recording:
            self._set_status_text("Still processing previous speech…")
            return
        if not self._is_recording:
            self._is_recording = True
            self._set_talk_button_text("Stop")
            self._set_status_text("Listening…")
            threading.Thread(target=self._record_voice, daemon=True).start()
        else:
            self._is_recording = False
            self._set_status_text("Processing speech…")

    def _record_voice(self) -> None:
        try:
            import sounddevice as sd
            import soundfile as sf
        except ImportError:
            self._set_status_text(
                "Audio recording deps missing. Install: pip install sounddevice soundfile"
            )
            self._set_talk_button_text("Talk")
            self._is_recording = False
            return

        sample_rate = 16000
        channels = 1
        audio_chunks: list[np.ndarray] = []

        def _audio_callback(indata, frames, stream_time, status) -> None:
            del frames, stream_time
            if status:
                return
            audio_chunks.append(indata.copy())

        try:
            with sd.InputStream(
                samplerate=sample_rate,
                channels=channels,
                dtype="float32",
                callback=_audio_callback,
            ):
                while self._is_recording:
                    time.sleep(0.1)
        except Exception as exc:
            self._set_status_text(f"Mic capture failed: {exc}")
            self._set_talk_button_text("Talk")
            self._is_recording = False
            return

        final_text = ""
        if audio_chunks and not self._closed:
            audio_data = np.concatenate(audio_chunks, axis=0).reshape(-1)
            if np.abs(audio_data).max(initial=0.0) >= 1e-4:
                self._is_transcribing = True
                fd, audio_path = tempfile.mkstemp(prefix="annolid_talk_", suffix=".wav")
                os.close(fd)
                try:
                    sf.write(audio_path, audio_data, sample_rate)
                    final_text = self._transcribe_with_whisper_tiny(audio_path)
                except Exception as exc:
                    self._set_status_text(f"Transcription failed: {exc}")
                    self._set_talk_button_text("Talk")
                    self._is_recording = False
                    return
                finally:
                    self._is_transcribing = False
                    try:
                        if os.path.exists(audio_path):
                            os.remove(audio_path)
                    except OSError:
                        pass

        if final_text:
            self._set_prompt_text(final_text)
            self._set_status_text("Speech captured. Review and send.")
        else:
            self._set_status_text("No speech captured.")
        self._set_talk_button_text("Talk")
        self._is_recording = False

    def _get_asr_pipeline(self):
        with self._asr_lock:
            if self._asr_pipeline is not None:
                return self._asr_pipeline
            try:
                import torch
                from transformers import pipeline
            except ImportError as exc:
                raise RuntimeError(
                    "ASR deps missing. Install: pip install transformers torch"
                ) from exc
            device = 0 if torch.cuda.is_available() else -1
            self._asr_pipeline = pipeline(
                "automatic-speech-recognition",
                model="openai/whisper-tiny",
                device=device,
            )
            return self._asr_pipeline

    def _transcribe_with_whisper_tiny(self, audio_path: str) -> str:
        asr = self._get_asr_pipeline()
        result = asr(
            audio_path,
            return_timestamps=False,
            generate_kwargs={"task": "transcribe"},
        )
        if isinstance(result, dict):
            return str(result.get("text", "")).strip()
        return str(result).strip()

    @staticmethod
    def _tts_settings_snapshot() -> Dict[str, object]:
        return get_tts_settings_snapshot()

    def _set_status_text(self, text: str) -> None:
        if self._closed:
            return
        try:
            self._ui_bridge.statusText.emit(str(text or ""))
        except RuntimeError:
            self._closed = True

    def _set_talk_button_text(self, text: str) -> None:
        if self._closed:
            return
        try:
            self._ui_bridge.talkButtonText.emit(str(text or ""))
        except RuntimeError:
            self._closed = True

    def _set_prompt_text(self, text: str) -> None:
        if self._closed:
            return
        try:
            self._ui_bridge.promptText.emit(str(text or ""))
        except RuntimeError:
            self._closed = True
