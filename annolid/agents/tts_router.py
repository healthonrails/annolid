from __future__ import annotations

import threading
from typing import Dict, Optional, Tuple

import numpy as np

from annolid.utils.logger import logger

_LAST_TTS_ERROR_LOCAL = threading.local()


def _set_last_tts_error(message: str) -> None:
    _LAST_TTS_ERROR_LOCAL.message = str(message or "").strip()


def get_last_tts_error() -> str:
    """Return the most recent TTS synthesis error message on the current thread."""
    return str(getattr(_LAST_TTS_ERROR_LOCAL, "message", "") or "").strip()


def _adjust_audio_speed(
    samples: np.ndarray, speed: float, *, engine_label: str = "TTS"
) -> np.ndarray:
    if speed <= 0 or abs(speed - 1.0) < 1e-3:
        return samples
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return arr
    try:
        import librosa.effects

        if arr.ndim == 1:
            stretched = librosa.effects.time_stretch(arr, rate=float(speed))
        else:
            stretched = librosa.effects.time_stretch(arr.T, rate=float(speed)).T
        return np.asarray(stretched, dtype=np.float32)
    except ImportError:
        pass
    except Exception as exc:
        logger.warning(
            "Pitch-preserving %s speed adjustment via librosa failed; "
            "falling back to scipy resample: %s",
            engine_label,
            exc,
        )
    try:
        from scipy.signal import resample
    except Exception:
        return samples
    target_len = max(1, int(round(len(arr) / speed)))
    try:
        resampled = resample(arr, target_len)
    except Exception as exc:
        logger.warning("%s speed adjustment failed: %s", engine_label, exc)
        return samples
    return np.asarray(resampled, dtype=np.float32)


def _adjust_pocket_speed(samples: np.ndarray, speed: float) -> np.ndarray:
    return _adjust_audio_speed(samples, speed, engine_label="Pocket TTS")


def _synthesize_kokoro(
    text: str, settings: Dict[str, object]
) -> Optional[Tuple[np.ndarray, int]]:
    from annolid.agents.kokoro_tts import text_to_speech

    return text_to_speech(
        text,
        voice=str(settings.get("voice", "af_sarah")),
        speed=float(settings.get("speed", 1.0)),
        lang=str(settings.get("lang", "en-us")),
    )


_DEFAULT_POCKET_TTS_INSTALL_HINT = "pip install 'annolid[text_to_speech]'"


def _synthesize_pocket(
    text: str, settings: Dict[str, object]
) -> Optional[Tuple[np.ndarray, int]]:
    install_hint = _DEFAULT_POCKET_TTS_INSTALL_HINT
    try:
        from annolid.agents.pocket_tts import (
            DEFAULT_VOICE as POCKET_DEFAULT_VOICE,
            POCKET_TTS_INSTALL_HINT,
            text_to_speech,
        )

        install_hint = POCKET_TTS_INSTALL_HINT
    except Exception as exc:
        logger.warning(
            "Pocket TTS playback dependencies missing; install via '%s' (%s)",
            install_hint,
            exc,
        )
        return None

    voice = (
        str(settings.get("pocket_voice", POCKET_DEFAULT_VOICE)).strip()
        or POCKET_DEFAULT_VOICE
    )
    pocket_prompt = str(settings.get("pocket_prompt_path", "")).strip()
    voice_spec = pocket_prompt if pocket_prompt else voice
    audio = text_to_speech(text, voice_spec)
    if not audio:
        return None
    samples, sample_rate = audio
    try:
        speed = float(settings.get("pocket_speed", 1.0))
    except Exception:
        speed = 1.0
    samples = _adjust_pocket_speed(samples, speed)
    if samples.size == 0:
        return None
    return samples, sample_rate


def _synthesize_neutts(
    text: str, settings: Dict[str, object], *, auto_install: bool = True
) -> Optional[Tuple[np.ndarray, int]]:
    from annolid.agents.neutts_tts import (
        DEFAULT_CODEC_REPO,
        DEFAULT_DEVICE,
        DEFAULT_EMOTION,
        DEFAULT_MODEL,
        get_last_neutts_error,
        text_to_speech,
    )

    audio = text_to_speech(
        text,
        model=str(settings.get("neutts_model", DEFAULT_MODEL) or DEFAULT_MODEL),
        speaker=str(settings.get("neutts_speaker", "") or ""),
        emotion=str(settings.get("neutts_emotion", DEFAULT_EMOTION) or DEFAULT_EMOTION),
        ref_audio_path=str(settings.get("neutts_ref_audio_path", "") or ""),
        ref_text=str(settings.get("neutts_ref_text", "") or ""),
        codec_repo=str(
            settings.get("neutts_codec_repo", DEFAULT_CODEC_REPO) or DEFAULT_CODEC_REPO
        ),
        device=str(settings.get("neutts_device", DEFAULT_DEVICE) or DEFAULT_DEVICE),
        lang=str(settings.get("lang", "en-us") or "en-us"),
        auto_detect_language=bool(settings.get("neutts_auto_detect_language", True)),
        auto_install=auto_install,
    )
    if not audio:
        detail = get_last_neutts_error()
        if detail:
            _set_last_tts_error(detail)
        return None
    samples, sample_rate = audio
    try:
        speed = float(settings.get("neutts_speed", 1.0))
    except (TypeError, ValueError):
        speed = 1.0
    samples = _adjust_audio_speed(samples, speed, engine_label="NeuTTS")
    if samples.size == 0:
        return None
    return samples, sample_rate


def _synthesize_gtts(
    text: str, settings: Dict[str, object]
) -> Optional[Tuple[np.ndarray, int]]:
    try:
        from gtts import gTTS
        from pydub import AudioSegment
        from io import BytesIO
    except Exception as exc:
        logger.warning(f"gTTS playback dependencies missing: {exc}")
        return None

    lang = str(settings.get("lang", "en-us")).lower()
    gtts_lang = lang.split("-")[0] if lang else "en"
    try:
        tts = gTTS(text=text, lang=gtts_lang)
        buf = BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)
        audio = AudioSegment.from_file(buf, format="mp3")
        samples = np.array(audio.get_array_of_samples())
        if samples.size == 0:
            return None
        if audio.channels == 2:
            samples = samples.reshape((-1, 2))
        return samples, int(audio.frame_rate)
    except Exception as exc:
        logger.warning(f"gTTS synthesis failed: {exc}")
        return None


def synthesize_tts(
    text: str, tts_settings: Optional[Dict[str, object]] = None
) -> Optional[Tuple[np.ndarray, int]]:
    """
    Synthesise audio for ``text`` using the configured TTS engine.

    Supported engines: auto, kokoro, pocket, neutts, gtts.
    """
    _set_last_tts_error("")
    settings: Dict[str, object] = dict(tts_settings or {})
    engine = str(settings.get("engine", "auto") or "auto").strip().lower()
    text = (text or "").strip()
    if not text:
        return None

    if engine in {"", "auto"}:
        engines = ("kokoro", "pocket", "neutts", "gtts")
    else:
        engines = (engine,)

    for candidate in engines:
        try:
            if candidate == "kokoro":
                audio = _synthesize_kokoro(text, settings)
            elif candidate == "pocket":
                audio = _synthesize_pocket(text, settings)
            elif candidate == "neutts":
                audio = _synthesize_neutts(
                    text,
                    settings,
                    auto_install=(engine == "neutts"),
                )
            elif candidate == "gtts":
                audio = _synthesize_gtts(text, settings)
            else:
                msg = f"Unknown TTS engine '{candidate}'."
                _set_last_tts_error(msg)
                logger.warning(msg)
                return None
        except Exception as exc:
            _set_last_tts_error(str(exc))
            logger.warning(f"TTS engine '{candidate}' failed: {exc}")
            audio = None
        if audio:
            _set_last_tts_error("")
            return audio

    return None
