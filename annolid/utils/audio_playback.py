"""Utilities for safely playing audio within Annolid.

Most of the project only needs best-effort playback for previews or text to
speech.  On Linux deployments without ALSA output devices (e.g. servers,
containers, or WSL) attempting to open the default PortAudio backend crashes
with ``PaAlsaStreamComponent_BeginPolling``.  This module centralises the
allow/deny logic so the rest of the codebase can simply call
``play_audio_buffer`` and it will either play or log why it was skipped.
"""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from typing import Optional
import os
import sys

import numpy as np

from annolid.utils.logger import logger

try:
    import sounddevice as sd
except Exception as exc:  # pragma: no cover - handled gracefully
    sd = None
    _IMPORT_ERROR = str(exc)
else:
    _IMPORT_ERROR = ""

_AUDIO_AVAILABLE: Optional[bool] = None
_DISABLE_VALUES = {"1", "true", "yes", "on"}
_STREAM_LOCK = threading.RLock()
_CLOCK_LOCK = threading.Lock()
_ACTIVE_STREAM = None
_ACTIVE_DONE_EVENT: Optional[threading.Event] = None
_PLAYBACK_GENERATION: int = 0
_STREAM_STATE = {
    "active": False,
    "has_callback": False,
    "generation": 0,
    "sample_rate": 0,
    "total_frames": 0,
    "frames_played": 0,
    "start_wall_s": 0.0,
    "last_callback_wall_s": 0.0,
}


def reset_audio_availability_cache() -> None:
    """Clear the cached PortAudio device availability result."""
    global _AUDIO_AVAILABLE
    _AUDIO_AVAILABLE = None


def _audio_disabled_by_env() -> bool:
    env_value = os.getenv("ANNOLID_DISABLE_AUDIO", "").strip().lower()
    if env_value in _DISABLE_VALUES:
        logger.info(
            "Audio playback disabled because ANNOLID_DISABLE_AUDIO=%s", env_value
        )
        return True
    return False


def _linux_has_audio_device() -> bool:
    if not sys.platform.startswith("linux"):
        return True
    snd_path = Path("/dev/snd")
    if not snd_path.exists():
        logger.info(
            "Audio playback disabled: /dev/snd does not exist on this Linux system."
        )
        return False
    # Some cloud hosts provide /dev/snd but no usable output nodes.
    if not any(snd_path.iterdir()):
        logger.info(
            "Audio playback disabled: no ALSA character devices were found under /dev/snd."
        )
        return False
    return True


def audio_playback_available(*, refresh: bool = False) -> bool:
    """Returns True when sounddevice can play audio without crashing."""
    global _AUDIO_AVAILABLE
    if _audio_disabled_by_env():
        return False
    if _AUDIO_AVAILABLE is not None and not refresh:
        return _AUDIO_AVAILABLE

    if not _linux_has_audio_device():
        _AUDIO_AVAILABLE = False
        return False

    if sd is None:
        if _IMPORT_ERROR:
            logger.warning(
                "Audio playback disabled: sounddevice could not be imported (%s).",
                _IMPORT_ERROR,
            )
        _AUDIO_AVAILABLE = False
        return False

    try:
        devices = sd.query_devices()
    except Exception as exc:  # pragma: no cover
        logger.warning(
            "Audio playback disabled: sounddevice could not enumerate devices (%s).",
            exc,
        )
        _AUDIO_AVAILABLE = False
        return False

    _AUDIO_AVAILABLE = any(
        device.get("max_output_channels", 0) > 0 for device in devices
    )
    if not _AUDIO_AVAILABLE:
        logger.info(
            "Audio playback disabled: PortAudio found no usable output devices."
        )
    return _AUDIO_AVAILABLE


def _prepare_audio_array(samples) -> Optional[np.ndarray]:
    """Normalize arbitrary audio samples into safe C-contiguous float32."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return None
    if arr.ndim == 1:
        arr = np.ascontiguousarray(arr)
    elif arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            return None
        # Normalize librosa-style (channels, frames) to PortAudio (frames, channels).
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.T
        if arr.shape[1] == 1:
            arr = arr[:, 0]
        arr = np.ascontiguousarray(arr)
    else:
        arr = np.ascontiguousarray(arr.reshape(-1))
        if arr.size == 0:
            return None
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    peak = float(np.max(np.abs(arr)))
    if peak > 1.0:
        arr = np.clip(arr, -1.0, 1.0)
    return arr


def _audio_stream_errors() -> tuple[type[BaseException], ...]:
    base_errors: tuple[type[BaseException], ...] = (
        OSError,
        RuntimeError,
        AttributeError,
        ValueError,
        TypeError,
    )
    portaudio_err = getattr(sd, "PortAudioError", None) if sd is not None else None
    if (
        isinstance(portaudio_err, type)
        and issubclass(portaudio_err, BaseException)
        and portaudio_err not in (Exception, BaseException)
    ):
        return (portaudio_err, *base_errors)
    return base_errors


def _close_active_stream_locked() -> None:
    global _ACTIVE_STREAM, _ACTIVE_DONE_EVENT
    stream = _ACTIVE_STREAM
    _ACTIVE_STREAM = None
    done_event = _ACTIVE_DONE_EVENT
    _ACTIVE_DONE_EVENT = None
    with _CLOCK_LOCK:
        _STREAM_STATE["active"] = False
        _STREAM_STATE["has_callback"] = False
    if done_event is not None:
        done_event.set()
    if stream is not None:
        stream_errors = _audio_stream_errors()
        try:
            stream.stop()
        except stream_errors:
            logger.debug(
                "Failed to stop active audio stream during cleanup",
                exc_info=True,
            )
        try:
            stream.close()
        except stream_errors:
            logger.debug(
                "Failed to close active audio stream during cleanup",
                exc_info=True,
            )


def current_playback_generation() -> int:
    """Return the monotonic generation token of the latest started playback."""
    with _CLOCK_LOCK:
        return int(_STREAM_STATE["generation"])


def is_audio_playing(*, expected_generation: Optional[int] = None) -> bool:
    """Return True while a non-blocking audio stream is actively playing."""
    with _CLOCK_LOCK:
        if not _STREAM_STATE["active"]:
            return False
        if expected_generation is not None and int(_STREAM_STATE["generation"]) != int(
            expected_generation
        ):
            return False
        return True


def get_audio_playback_elapsed_sec(
    *,
    expected_generation: Optional[int] = None,
    now_s: Optional[float] = None,
) -> Optional[float]:
    """Return hardware-clocked elapsed playback seconds for the active stream.

    Interpolates smoothly between PortAudio callbacks and returns None when no
    callback-backed non-blocking audio stream is actively advancing.
    """
    with _CLOCK_LOCK:
        if not _STREAM_STATE["active"] or not _STREAM_STATE["has_callback"]:
            return None
        if expected_generation is not None and int(_STREAM_STATE["generation"]) != int(
            expected_generation
        ):
            return None
        sr = int(_STREAM_STATE["sample_rate"])
        if sr <= 0:
            return None
        total_frames = int(_STREAM_STATE["total_frames"])
        frames_played = int(_STREAM_STATE["frames_played"])
        start_wall_s = float(_STREAM_STATE["start_wall_s"])
        last_cb_wall_s = float(_STREAM_STATE["last_callback_wall_s"])

    now = float(time.perf_counter() if now_s is None else now_s)
    max_dur = float(total_frames) / float(sr) if total_frames > 0 else 0.0
    if frames_played > 0:
        since_cb = max(0.0, now - last_cb_wall_s)
        if since_cb > 0.5:
            # Audio callback stalled (e.g., driver suspended); fall back to wall clock.
            return None
        base_s = float(frames_played) / float(sr)
        elapsed = base_s + min(since_cb, 0.1)
    else:
        since_start = max(0.0, now - start_wall_s)
        if since_start > 0.25:
            return None
        elapsed = since_start
    if not math.isfinite(elapsed):
        return None
    if max_dur > 0.0:
        elapsed = min(elapsed, max_dur)
    return max(0.0, elapsed)


def _start_output_stream_locked(
    arr: np.ndarray, sample_rate: int
) -> Optional[tuple[object, threading.Event, int]]:
    global _ACTIVE_STREAM, _ACTIVE_DONE_EVENT, _PLAYBACK_GENERATION
    output_stream_cls = getattr(sd, "OutputStream", None)
    if output_stream_cls is None:
        return None

    channels = 1 if arr.ndim == 1 else int(arr.shape[1])
    total_frames = int(arr.shape[0])
    fade_samples = min(total_frames // 2, max(0, int(round(sample_rate * 0.004))))
    fade_in_ramp = (
        np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        if fade_samples > 1
        else None
    )
    fade_out_ramp = (
        np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
        if fade_samples > 1
        else None
    )
    fade_out_start = total_frames - fade_samples
    cursor = [0]
    _PLAYBACK_GENERATION += 1
    gen = _PLAYBACK_GENERATION
    done_event = threading.Event()
    callback_stop_cls = getattr(sd, "CallbackStop", StopIteration)

    def _callback(outdata, frames, _time_info, _status) -> None:
        pos = cursor[0]
        remaining = total_frames - pos
        if remaining <= 0:
            outdata.fill(0)
            raise callback_stop_cls()

        take = min(int(frames), remaining)
        chunk = arr[pos : pos + take]
        if channels == 1:
            outdata[:take, 0] = chunk
        else:
            outdata[:take, :channels] = chunk

        if fade_in_ramp is not None and pos < fade_samples:
            fade_end = min(take, fade_samples - pos)
            ramp_slice = fade_in_ramp[pos : pos + fade_end]
            if channels == 1:
                outdata[:fade_end, 0] *= ramp_slice
            else:
                outdata[:fade_end, :channels] *= ramp_slice[:, np.newaxis]

        if fade_out_ramp is not None and pos + take > fade_out_start:
            ov_start = max(pos, fade_out_start)
            ov_end = pos + take
            out_off = ov_start - pos
            out_end = ov_end - pos
            ramp_off = ov_start - fade_out_start
            ramp_slice = fade_out_ramp[ramp_off : ramp_off + (out_end - out_off)]
            if channels == 1:
                outdata[out_off:out_end, 0] *= ramp_slice
            else:
                outdata[out_off:out_end, :channels] *= ramp_slice[:, np.newaxis]

        if take < frames:
            outdata[take:].fill(0)

        cursor[0] = pos + take
        now = time.perf_counter()
        with _CLOCK_LOCK:
            if _STREAM_STATE["generation"] == gen:
                _STREAM_STATE["frames_played"] = cursor[0]
                _STREAM_STATE["last_callback_wall_s"] = now

        if take < frames:
            raise callback_stop_cls()

    def _finished_callback() -> None:
        with _CLOCK_LOCK:
            if _STREAM_STATE["generation"] == gen:
                _STREAM_STATE["active"] = False
        done_event.set()

    try:
        stream = output_stream_cls(
            samplerate=int(sample_rate),
            channels=channels,
            dtype="float32",
            callback=_callback,
            finished_callback=_finished_callback,
        )
        now = time.perf_counter()
        with _CLOCK_LOCK:
            _STREAM_STATE.update(
                {
                    "active": True,
                    "has_callback": True,
                    "generation": gen,
                    "sample_rate": int(sample_rate),
                    "total_frames": total_frames,
                    "frames_played": 0,
                    "start_wall_s": now,
                    "last_callback_wall_s": now,
                }
            )
        _ACTIVE_STREAM = stream
        _ACTIVE_DONE_EVENT = done_event
        stream.start()
        return stream, done_event, gen
    except Exception as exc:
        logger.debug(
            "OutputStream unavailable (%s); falling back to sounddevice.play.",
            exc,
        )
        _close_active_stream_locked()
        return None


def _default_output_device_params() -> tuple[Optional[int], Optional[int]]:
    """Best-effort query of default output device ``(samplerate, max_channels)``."""
    if sd is None:
        return None, None
    query_fn = getattr(sd, "query_devices", None)
    if not callable(query_fn):
        return None, None
    dev = None
    try:
        dev = query_fn(kind="output")
    except TypeError:
        try:
            devices = query_fn()
            if isinstance(devices, (list, tuple)):
                dev = next(
                    (
                        d
                        for d in devices
                        if isinstance(d, dict) and d.get("max_output_channels", 0) > 0
                    ),
                    None,
                )
        except Exception:
            dev = None
    except Exception:
        dev = None

    if not isinstance(dev, dict):
        return None, None

    dev_sr: Optional[int] = None
    raw_sr = dev.get("default_samplerate")
    if raw_sr is not None:
        try:
            parsed_sr = float(raw_sr)
            if math.isfinite(parsed_sr) and parsed_sr > 0.0:
                dev_sr = int(round(parsed_sr))
        except (TypeError, ValueError):
            dev_sr = None

    max_ch: Optional[int] = None
    raw_ch = dev.get("max_output_channels")
    if raw_ch is not None:
        try:
            parsed_ch = int(raw_ch)
            if parsed_ch > 0:
                max_ch = parsed_ch
        except (TypeError, ValueError):
            max_ch = None

    return dev_sr, max_ch


def _resample_playback_array(arr: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample 1D or 2D ``(frames, channels)`` float32 audio for device playback."""
    if dst_sr <= 0 or src_sr <= 0 or dst_sr == src_sr or arr.shape[0] == 0:
        return arr
    from annolid.core.media.audio import _resample_linear_float32

    target_len = max(1, int(round(arr.shape[0] * (float(dst_sr) / float(src_sr)))))
    if arr.ndim == 1:
        return np.ascontiguousarray(
            _resample_linear_float32(arr, target_len), dtype=np.float32
        )
    cols = [
        _resample_linear_float32(arr[:, ch], target_len)
        for ch in range(int(arr.shape[1]))
    ]
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)


def _adapt_audio_for_output_device(
    arr: np.ndarray,
    sample_rate: int,
    *,
    force_stereo_if_mono: bool = False,
) -> Optional[tuple[np.ndarray, int]]:
    """Adapt sample rate and channel layout to the active output device.

    Returns ``(adapted_array, adapted_sr)`` when at least one parameter changed,
    or ``None`` if no adaptation differs from ``(arr, sample_rate)``.
    """
    dev_sr, max_out_ch = _default_output_device_params()
    target_sr = int(dev_sr) if dev_sr and dev_sr > 0 else 48_000
    out = arr
    changed = False

    if target_sr != int(sample_rate):
        out = _resample_playback_array(out, int(sample_rate), target_sr)
        changed = True

    channels = 1 if out.ndim == 1 else int(out.shape[1])
    if max_out_ch is not None and channels > max_out_ch:
        if max_out_ch == 1:
            out = np.ascontiguousarray(
                np.mean(out, axis=1, dtype=np.float32), dtype=np.float32
            )
        else:
            out = np.ascontiguousarray(out[:, :max_out_ch], dtype=np.float32)
        changed = True
    elif (
        force_stereo_if_mono
        and channels == 1
        and (max_out_ch is None or max_out_ch >= 2)
    ):
        mono = out if out.ndim == 1 else out[:, 0]
        out = np.ascontiguousarray(np.column_stack((mono, mono)), dtype=np.float32)
        changed = True

    if not changed:
        return None
    return out, target_sr


def play_audio_buffer(samples, sample_rate: int, *, blocking: bool = False) -> bool:
    """
    Attempts to play ``samples`` using sounddevice.

    Returns True when playback started and False when audio was skipped because
    no device is available or an error occurred.
    """
    if samples is None or getattr(samples, "size", 0) == 0:
        return False
    if sample_rate is None or int(sample_rate) <= 0:
        logger.debug("Audio playback skipped: invalid sample rate %s", sample_rate)
        return False
    if not audio_playback_available():
        logger.info(
            "Skipping audio playback because no usable audio device was detected."
        )
        return False

    arr = _prepare_audio_array(samples)
    if arr is None:
        return False

    sr = int(sample_rate)
    started_stream: Optional[tuple[object, threading.Event, int]] = None
    fallback_cancel_event: Optional[threading.Event] = None
    with _STREAM_LOCK:
        _close_active_stream_locked()
        has_output_stream = getattr(sd, "OutputStream", None) is not None
        if has_output_stream:
            started_stream = _start_output_stream_locked(arr, sr)
            if started_stream is None:
                for force_stereo in (False, True):
                    adapted = _adapt_audio_for_output_device(
                        arr, sr, force_stereo_if_mono=force_stereo
                    )
                    if adapted is None:
                        continue
                    adapted_arr, adapted_sr = adapted
                    started_stream = _start_output_stream_locked(
                        adapted_arr, adapted_sr
                    )
                    if started_stream is not None:
                        logger.debug(
                            "Audio OutputStream started after adapting %dHz/%dch -> %dHz/%dch.",
                            sr,
                            1 if arr.ndim == 1 else int(arr.shape[1]),
                            adapted_sr,
                            1 if adapted_arr.ndim == 1 else int(adapted_arr.shape[1]),
                        )
                        break
        if started_stream is None:
            global _ACTIVE_DONE_EVENT
            fallback_cancel_event = threading.Event()
            _ACTIVE_DONE_EVENT = fallback_cancel_event

    if started_stream is not None:
        stream, done_event, gen = started_stream
        if blocking:
            # Wait OUTSIDE _STREAM_LOCK so stop_audio_playback() can abort
            # immediately from the GUI thread without deadlocking.
            while not done_event.wait(timeout=0.05):
                with _CLOCK_LOCK:
                    still_active = bool(
                        _STREAM_STATE["active"] and _STREAM_STATE["generation"] == gen
                    )
                if not still_active:
                    break
            with _STREAM_LOCK:
                if _ACTIVE_STREAM is stream:
                    _close_active_stream_locked()
        return True

    # Fallback path when OutputStream is unavailable. Run sd.play() OUTSIDE
    # _STREAM_LOCK so stop_audio_playback() can call sd.stop() immediately even
    # when blocking=True.
    def _try_sd_play(play_arr: np.ndarray, play_sr: int) -> bool:
        global _PLAYBACK_GENERATION
        if fallback_cancel_event is not None and fallback_cancel_event.is_set():
            return False
        if not blocking:
            with _STREAM_LOCK:
                if fallback_cancel_event is not None and fallback_cancel_event.is_set():
                    return False
                sd.play(play_arr, play_sr, blocking=False)
                _PLAYBACK_GENERATION += 1
                now = time.perf_counter()
                with _CLOCK_LOCK:
                    _STREAM_STATE.update(
                        {
                            "active": True,
                            "has_callback": False,
                            "generation": _PLAYBACK_GENERATION,
                            "sample_rate": play_sr,
                            "total_frames": int(play_arr.shape[0]),
                            "frames_played": 0,
                            "start_wall_s": now,
                            "last_callback_wall_s": now,
                        }
                    )
            return True

        with _CLOCK_LOCK:
            _PLAYBACK_GENERATION += 1
            gen = _PLAYBACK_GENERATION
            now = time.perf_counter()
            _STREAM_STATE.update(
                {
                    "active": True,
                    "has_callback": False,
                    "generation": gen,
                    "sample_rate": play_sr,
                    "total_frames": int(play_arr.shape[0]),
                    "frames_played": 0,
                    "start_wall_s": now,
                    "last_callback_wall_s": now,
                }
            )
        try:
            sd.play(play_arr, play_sr, blocking=True)
        finally:
            with _CLOCK_LOCK:
                if _STREAM_STATE["generation"] == gen:
                    _STREAM_STATE["active"] = False
        return True

    try:
        return _try_sd_play(arr, sr)
    except Exception as first_exc:  # pragma: no cover
        last_exc: Exception = first_exc
        for force_stereo in (False, True):
            adapted = _adapt_audio_for_output_device(
                arr, sr, force_stereo_if_mono=force_stereo
            )
            if adapted is None:
                continue
            try:
                return _try_sd_play(*adapted)
            except Exception as retry_exc:
                last_exc = retry_exc
        logger.warning("Audio playback failed and was skipped: %s", last_exc)
        return False


def stop_audio_playback() -> None:
    """Stops any active sounddevice playback, ignoring failures."""
    with _STREAM_LOCK:
        _close_active_stream_locked()
    if sd is None:
        return
    try:
        sd.stop()
    except _audio_stream_errors():  # pragma: no cover
        logger.debug(
            "Failed to stop sounddevice playback",
            exc_info=True,
        )
