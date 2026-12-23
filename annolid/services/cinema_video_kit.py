"""Reusable 1080p cinema compositing, clip caching & soundtrack kit for Annolid videos.

Extends :mod:`annolid.services.explainer_video_kit` with full-bleed cinema demo
building blocks used across showcase videos and sizzle reels:

1. **Sequential-optimized live video clip reader** (:class:`VideoClipReader` and
   :class:`CinemaAssetStore`) for compositing real 3D WebGL / MuJoCo / camera
   footage directly inside offscreen Qt ``QPainter`` scenes.
2. **Intersect-safe cinema QPainter primitives** (:func:`draw_cover_image`,
   :func:`draw_contain_image`, :func:`draw_vignette`, :func:`draw_glass_box`,
   :func:`draw_cinema_badge`, :func:`draw_cinema_lower_third`,
   :func:`draw_callout_chip`, :func:`draw_chapter_bar`,
   :func:`draw_wipe_comparison`, :func:`draw_audio_spectrum`).
3. **Original electronic-science soundtrack synthesis & sidechain voiceover
   ducking** (:func:`synthesize_studio_soundtrack`,
   :func:`mix_voiceover_with_ducked_music`) with pure-NumPy filter fallbacks so
   lean installs without ``scipy`` continue to work cleanly.
4. **Deadlock-free two-pass 1080p FFmpeg + EBU R128 loudnorm encoder**
   (:func:`encode_cinema_video_two_pass`) outputting 48 kHz stereo AAC and
   running :func:`annolid.services.tutorial_video_service.verify_tutorial_video`.

All heavy optional dependencies (``qtpy``, ``numpy``, ``cv2``, ``scipy``) are
imported lazily inside functions/methods to preserve lean ``annolid[gui]``
import boundaries.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Mapping, Sequence
import wave

from annolid.services.explainer_video_kit import (
    CANVAS_H,
    CANVAS_W,
    DARK_LECTURE_PALETTE,
    DEFAULT_FPS,
    ExplainerPalette,
    ExplainerPublishBundle,
    clamp01,
    ease_out,
    ensure_offscreen_qt_app,
    make_font,
    write_explainer_publish_bundle,
)
from annolid.services.tutorial_video_service import verify_tutorial_video
from annolid.utils.atomic_io import atomic_write_json

STUDIO_SAMPLE_RATE = 44100


# ---------------------------------------------------------------------------
# Pure-NumPy / optional-SciPy audio DSP & sidechain ducking
# ---------------------------------------------------------------------------
def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _mix_into(
    stereo: Any,
    sig: Any,
    start: int,
    gain_l: float,
    gain_r: float,
) -> None:
    if start >= stereo.shape[0] or start < 0 or sig.shape[0] <= 0:
        return
    end = min(stereo.shape[0], start + sig.shape[0])
    n = end - start
    if n <= 0:
        return
    if sig.ndim == 1:
        stereo[start:end, 0] += sig[:n] * gain_l
        stereo[start:end, 1] += sig[:n] * gain_r
    else:
        stereo[start:end, 0] += sig[:n, 0] * gain_l
        stereo[start:end, 1] += sig[:n, 1] * gain_r


def _fft_filter(
    x: Any, sr: int, *, lo_hz: float | None = None, hi_hz: float | None = None
) -> Any:
    """Zero-dependency frequency-domain filter fallback when ``scipy`` is absent."""
    import numpy as np

    n = x.shape[0]
    if n == 0:
        return x.copy()
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    spec = np.fft.rfft(x)
    mask = np.ones_like(freqs, dtype=np.float64)
    if lo_hz is not None and lo_hz > 0:
        mask *= 1.0 / np.sqrt(1.0 + (lo_hz / np.maximum(freqs, 1e-6)) ** 4)
    if hi_hz is not None and hi_hz > 0:
        mask *= 1.0 / np.sqrt(1.0 + (freqs / hi_hz) ** 4)
    return np.fft.irfft(spec * mask, n=n)


def _lowpass(
    x: Any, cutoff_hz: float, *, sr: int = STUDIO_SAMPLE_RATE, order: int = 3
) -> Any:
    try:
        from scipy import signal

        wn = float(min(0.99, max(0.001, cutoff_hz / (sr * 0.5))))
        sos = signal.butter(order, wn, btype="low", output="sos")
        return signal.sosfilt(sos, x)
    except ImportError:
        return _fft_filter(x, sr, hi_hz=cutoff_hz)


def _highpass(
    x: Any, cutoff_hz: float, *, sr: int = STUDIO_SAMPLE_RATE, order: int = 2
) -> Any:
    try:
        from scipy import signal

        wn = float(min(0.99, max(0.001, cutoff_hz / (sr * 0.5))))
        sos = signal.butter(order, wn, btype="high", output="sos")
        return signal.sosfilt(sos, x)
    except ImportError:
        return _fft_filter(x, sr, lo_hz=cutoff_hz)


def _bandpass(
    x: Any,
    lo_hz: float,
    hi_hz: float,
    *,
    sr: int = STUDIO_SAMPLE_RATE,
    order: int = 2,
) -> Any:
    try:
        from scipy import signal

        lo = float(min(0.98, max(0.001, lo_hz / (sr * 0.5))))
        hi = float(min(0.995, max(lo + 0.005, hi_hz / (sr * 0.5))))
        sos = signal.butter(order, [lo, hi], btype="band", output="sos")
        return signal.sosfilt(sos, x)
    except ImportError:
        return _fft_filter(x, sr, lo_hz=lo_hz, hi_hz=hi_hz)


def _synth_kick(
    accent: float = 1.0, punch: float = 1.0, sr: int = STUDIO_SAMPLE_RATE
) -> Any:
    import numpy as np

    n = int(0.28 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    freq = 46.0 + (108.0 * punch) * np.exp(-t / 0.020) + 36.0 * np.exp(-t / 0.005)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    body = np.sin(phase) * np.exp(-t / 0.095)
    sub = np.sin(2.0 * np.pi * 46.0 * t) * np.exp(-t / 0.125) * 0.30
    click = np.sin(2.0 * np.pi * 2400.0 * t) * np.exp(-t / 0.002) * 0.22 * punch
    att = np.minimum(1.0, t / 0.0012)
    return np.tanh((body + sub + click) * 1.35) * att * accent


def _synth_hat(
    rng: Any,
    *,
    decay_s: float = 0.045,
    gain: float = 0.25,
    sr: int = STUDIO_SAMPLE_RATE,
) -> Any:
    import numpy as np

    n = int(max(0.06, decay_s * 4.0) * sr)
    t = np.arange(n, dtype=np.float64) / sr
    hp = _highpass(rng.standard_normal(n), 6800.0, sr=sr, order=2)
    env = np.minimum(1.0, t / 0.001) * np.exp(-t / decay_s)
    return hp * env * gain


def _synth_clap(rng: Any, *, gain: float = 0.32, sr: int = STUDIO_SAMPLE_RATE) -> Any:
    import numpy as np

    n = int(0.22 * sr)
    noise = _bandpass(rng.standard_normal(n), 1150.0, 5200.0, sr=sr, order=2)
    env = np.zeros(n, dtype=np.float64)
    for ms in (0.0, 9.0, 18.0):
        s0 = int(ms * 0.001 * sr)
        rem = n - s0
        if rem > 0:
            tt = np.arange(rem, dtype=np.float64) / sr
            env[s0:] += np.exp(-tt / 0.032)
    return np.tanh(noise * env * 1.4) * gain


def _synth_warm_pad(
    midi_notes: tuple[int, ...],
    dur_s: float,
    *,
    brightness: float = 1.0,
    sr: int = STUDIO_SAMPLE_RATE,
) -> Any:
    import numpy as np

    n = int(dur_s * sr)
    t = np.arange(n, dtype=np.float64) / sr
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    for idx, m in enumerate(midi_notes):
        f0 = _midi_to_hz(m)
        det = 0.0028 * (1 if idx % 2 == 0 else -1)
        f_l = f0 * (1.0 + det)
        f_r = f0 * (1.0 - det)
        vib = 0.0018 * np.sin(2.0 * np.pi * (0.45 + 0.08 * idx) * t)
        ph_l = 2.0 * np.pi * np.cumsum(f_l * (1.0 + vib)) / sr
        ph_r = 2.0 * np.pi * np.cumsum(f_r * (1.0 - vib)) / sr
        left += (
            np.sin(ph_l) * 0.65
            + np.sin(2.0 * ph_l) * 0.22
            + np.sin(3.0 * ph_l) * (0.08 * brightness)
        )
        right += (
            np.sin(ph_r) * 0.65
            + np.sin(2.0 * ph_r) * 0.22
            + np.sin(3.0 * ph_r) * (0.08 * brightness)
        )
    norm = max(1.0, len(midi_notes) * 0.85)
    left = _lowpass(left / norm, 950.0 + 1350.0 * brightness, sr=sr, order=2)
    right = _lowpass(right / norm, 950.0 + 1350.0 * brightness, sr=sr, order=2)
    att = np.minimum(1.0, t / 0.45)
    rel = np.minimum(1.0, np.maximum(0.0, (dur_s - t) / 0.55))
    env = att * rel
    return np.column_stack([left * env, right * env])


def _synth_pluck(
    midi: int,
    *,
    dur_s: float = 0.34,
    cutoff: float = 2800.0,
    sr: int = STUDIO_SAMPLE_RATE,
) -> Any:
    import numpy as np

    n = int(dur_s * sr)
    t = np.arange(n, dtype=np.float64) / sr
    f = _midi_to_hz(midi)
    ph = 2.0 * np.pi * f * t
    sig = (
        np.sin(ph) * 0.68
        + np.sin(2.0 * ph) * 0.22 * np.exp(-t / 0.07)
        + np.sin(3.0 * ph) * 0.12 * np.exp(-t / 0.04)
    )
    sig = _lowpass(sig, cutoff, sr=sr, order=2)
    env = np.minimum(1.0, t / 0.004) * np.exp(-t / 0.14)
    return sig * env


def _synth_bass(midi: int, dur_s: float, *, sr: int = STUDIO_SAMPLE_RATE) -> Any:
    import numpy as np

    n = int(dur_s * sr)
    t = np.arange(n, dtype=np.float64) / sr
    f = _midi_to_hz(midi)
    ph = 2.0 * np.pi * f * t
    raw = np.sin(ph) * 0.72 + np.tanh(np.sin(ph) * 2.2) * 0.28 + np.sin(2.0 * ph) * 0.14
    sig = _lowpass(raw, 280.0, sr=sr, order=3)
    att = np.minimum(1.0, t / 0.015)
    rel = np.minimum(1.0, np.maximum(0.0, (dur_s - t) / 0.08))
    return sig * att * rel


def _add_stereo_delay(
    stereo: Any,
    delay_s: float,
    *,
    feedback: float = 0.28,
    wet: float = 0.22,
    sr: int = STUDIO_SAMPLE_RATE,
) -> Any:
    d_l = int(delay_s * sr)
    d_r = int(delay_s * 1.5 * sr)
    out = stereo.copy()
    if 0 < d_l < stereo.shape[0]:
        out[d_l:, 0] += stereo[:-d_l, 1] * wet
    if 0 < d_r < stereo.shape[0]:
        out[d_r:, 1] += stereo[:-d_r, 0] * wet
    d2 = int(delay_s * 2.0 * sr)
    if 0 < d2 < stereo.shape[0]:
        out[d2:, 0] += stereo[:-d2, 0] * (wet * feedback)
        out[d2:, 1] += stereo[:-d2, 1] * (wet * feedback)
    return out


def _atomic_write_wav_stereo(
    path: Path, stereo: Any, sr: int = STUDIO_SAMPLE_RATE
) -> Path:
    import numpy as np

    peak = float(np.max(np.abs(stereo))) if stereo.size else 1.0
    if peak > 0.96:
        stereo = stereo * (0.94 / peak)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.stem}_", suffix=".wav", dir=target.parent
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def _extract_audio_reactive(
    stereo: Any,
    *,
    bpm: float,
    fps: int = DEFAULT_FPS,
    sr: int = STUDIO_SAMPLE_RATE,
) -> dict[str, Any]:
    import numpy as np

    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    total_s = stereo.shape[0] / float(sr)
    n_frames = max(1, int(round(total_s * fps)))
    win = 2048
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    edges = np.geomspace(45.0, 12000.0, 17)
    beat_sec = 60.0 / max(1.0, bpm)
    hann = np.hanning(win)

    bands_list: list[list[float]] = []
    pulses: list[float] = []
    rms_list: list[float] = []

    for fi in range(n_frames):
        t = fi / float(fps)
        c = int(t * sr)
        s0 = max(0, c - win // 2)
        seg = mono[s0 : s0 + win]
        if seg.shape[0] < win:
            seg = np.pad(seg, (0, win - seg.shape[0]))
        spec = np.abs(np.fft.rfft(seg * hann)) / (win * 0.25)
        b_vals = []
        for bi in range(16):
            mask = (freqs >= edges[bi]) & (freqs < edges[bi + 1])
            v = float(np.mean(spec[mask])) if np.any(mask) else 0.0
            b_vals.append(round(min(1.0, v * 3.8), 4))
        bands_list.append(b_vals)
        beat_phase = (t % beat_sec) / beat_sec
        pulses.append(round(float(math.exp(-beat_phase * 5.2)), 4))
        rms_list.append(round(float(min(1.0, np.sqrt(np.mean(seg**2)) * 4.0)), 4))

    return {
        "fps": int(fps),
        "bpm": float(bpm),
        "duration_s": round(total_s, 4),
        "bands": bands_list,
        "beat_pulse": pulses,
        "rms": rms_list,
    }


def synthesize_studio_soundtrack(
    out_wav: str | Path,
    out_reactive_json: str | Path | None = None,
    *,
    duration_s: float,
    bpm: float = 118.0,
    energy: str = "documentary",
    seed: int = 20261214,
    fps: int = DEFAULT_FPS,
    sr: int = STUDIO_SAMPLE_RATE,
) -> dict[str, Any]:
    """Generate a stereo electronic-science studio soundtrack and FFT reactive metadata."""
    import numpy as np

    if duration_s <= 0:
        raise ValueError("duration_s must be positive.")
    rng = np.random.default_rng(seed)
    n_samples = int(math.ceil(duration_s * sr))
    stereo = np.zeros((n_samples, 2), dtype=np.float64)
    arp_bus = np.zeros((n_samples, 2), dtype=np.float64)

    beat_s = 60.0 / max(1.0, float(bpm))
    bar_s = 4.0 * beat_s
    num_bars = max(1, int(math.ceil(duration_s / bar_s)))

    chords = (
        (53, 56, 60, 63, 67),  # Fm9
        (49, 53, 56, 60, 63),  # DbMaj9
        (56, 60, 63, 67, 70),  # AbMaj9
        (51, 55, 58, 60, 65),  # Eb6/9
    )
    basses = (41, 37, 44, 39)
    arp_notes = (
        (60, 63, 67, 72, 67, 63, 65, 67),
        (56, 60, 63, 68, 63, 60, 61, 63),
        (60, 63, 67, 72, 70, 67, 63, 60),
        (58, 60, 65, 70, 67, 65, 60, 58),
    )

    is_sizzle = str(energy).strip().lower() == "sizzle"
    kick_base = _synth_kick(
        accent=0.72 if is_sizzle else 0.44,
        punch=1.10 if is_sizzle else 0.78,
        sr=sr,
    )
    clap_base = _synth_clap(rng, gain=0.34 if is_sizzle else 0.16, sr=sr)

    for bar in range(num_bars):
        ci = bar % len(chords)
        t_bar = bar * bar_s
        s_bar = int(t_bar * sr)
        u_song = bar / max(1, num_bars - 1)

        if is_sizzle:
            intensity = 0.65 if bar < 1 else (0.95 if bar < num_bars - 1 else 0.80)
        else:
            intensity = 0.55 if bar < 2 else (0.78 if bar < num_bars - 2 else 0.68)

        pad = _synth_warm_pad(
            chords[ci], bar_s + 0.35, brightness=0.55 + 0.45 * intensity, sr=sr
        )
        _mix_into(stereo, pad, s_bar, 0.25 * intensity, 0.25 * intensity)

        if bar >= (1 if is_sizzle else 2):
            bass = _synth_bass(basses[ci], beat_s * 1.85, sr=sr)
            _mix_into(stereo, bass, s_bar, 0.34 * intensity, 0.34 * intensity)
            _mix_into(
                stereo,
                bass,
                int((t_bar + 2.0 * beat_s) * sr),
                0.28 * intensity,
                0.28 * intensity,
            )

        seq = arp_notes[ci]
        for step in range(8):
            t_step = t_bar + step * (beat_s * 0.5)
            s_step = int(t_step * sr)
            if not is_sizzle and bar < 1 and step % 2 == 1:
                continue
            note = seq[step] + (12 if (is_sizzle and step in (3, 7)) else 0)
            cutoff = 1900.0 + 1800.0 * intensity + 600.0 * math.sin(u_song * math.pi)
            pl = _synth_pluck(note, dur_s=0.32, cutoff=cutoff, sr=sr)
            pan = 0.5 + 0.26 * math.sin(step * 1.15 + bar * 0.6)
            g = (0.20 if is_sizzle else 0.13) * (1.0 if step % 2 == 0 else 0.72)
            _mix_into(arp_bus, pl, s_step, g * (1.0 - pan * 0.4), g * (0.6 + pan * 0.4))

        if bar >= (1 if is_sizzle else 2) and bar < num_bars - 1:
            for beat in range(4):
                s_beat = int((t_bar + beat * beat_s) * sr)
                if is_sizzle or beat in (0, 2):
                    _mix_into(stereo, kick_base, s_beat, 0.52, 0.52)
                if beat in (1, 3):
                    _mix_into(stereo, clap_base, s_beat, 0.36, 0.36)
                s_off = int((t_bar + (beat + 0.5) * beat_s) * sr)
                hat = _synth_hat(
                    rng,
                    decay_s=0.042 if is_sizzle else 0.032,
                    gain=0.14 if is_sizzle else 0.07,
                    sr=sr,
                )
                _mix_into(stereo, hat, s_off, 0.72, 0.85)

    stereo += _add_stereo_delay(
        arp_bus, delay_s=beat_s * 0.75, feedback=0.30, wet=0.28, sr=sr
    )

    fi_n = min(n_samples, max(1, int(0.35 * sr)))
    fo_n = min(n_samples, max(1, int(1.25 * sr)))
    stereo[:fi_n] *= np.linspace(0.0, 1.0, fi_n)[:, None]
    stereo[-fo_n:] *= np.linspace(1.0, 0.0, fo_n)[:, None]
    stereo = np.tanh(stereo * 1.15) * 0.82

    _atomic_write_wav_stereo(Path(out_wav), stereo, sr=sr)
    reactive = _extract_audio_reactive(stereo, bpm=bpm, fps=fps, sr=sr)
    if out_reactive_json is not None:
        atomic_write_json(Path(out_reactive_json), reactive)
    return reactive


def _read_wav_as_float_stereo(path: Path) -> tuple[Any, int]:
    import numpy as np

    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV at {path}, got sampwidth={sw}")
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if ch == 1:
        stereo = np.column_stack([data, data])
    else:
        stereo = data.reshape(-1, ch)[:, :2]
    return stereo, sr


def _resample_stereo(stereo: Any, src_sr: int, dst_sr: int) -> Any:
    if src_sr == dst_sr or stereo.shape[0] == 0:
        return stereo
    try:
        from scipy import signal

        g = math.gcd(src_sr, dst_sr)
        return signal.resample_poly(stereo, dst_sr // g, src_sr // g, axis=0)
    except ImportError:
        import numpy as np

        n_out = max(1, int(round(stereo.shape[0] * dst_sr / float(src_sr))))
        x_old = np.linspace(0.0, 1.0, stereo.shape[0])
        x_new = np.linspace(0.0, 1.0, n_out)
        return np.column_stack(
            [
                np.interp(x_new, x_old, stereo[:, 0]),
                np.interp(x_new, x_old, stereo[:, 1]),
            ]
        )


def mix_voiceover_with_ducked_music(
    voice_wav: str | Path,
    music_wav: str | Path,
    out_wav: str | Path,
    *,
    music_idle_gain: float = 0.34,
    music_duck_gain: float = 0.11,
    voice_gain: float = 1.08,
    sr: int = STUDIO_SAMPLE_RATE,
) -> Path:
    """Sidechain-duck ``music_wav`` beneath ``voice_wav`` using a smoothed speech envelope."""
    import numpy as np

    vo, vo_sr = _read_wav_as_float_stereo(Path(voice_wav))
    mu, mu_sr = _read_wav_as_float_stereo(Path(music_wav))

    vo = _resample_stereo(vo, vo_sr, sr)
    mu = _resample_stereo(mu, mu_sr, sr)

    n = vo.shape[0]
    if mu.shape[0] < n:
        mu = np.vstack([mu, np.zeros((n - mu.shape[0], 2), dtype=np.float64)])
    else:
        mu = mu[:n]

    vo_mono = np.abs(0.5 * (vo[:, 0] + vo[:, 1]))
    win_att = max(1, int(0.08 * sr))
    win_rel = max(1, int(0.45 * sr))
    env_fast = np.convolve(vo_mono, np.ones(win_att) / win_att, mode="same")
    env_slow = np.convolve(env_fast, np.ones(win_rel) / win_rel, mode="same")
    speech_prob = np.clip((np.maximum(env_fast, env_slow) - 0.008) / 0.030, 0.0, 1.0)
    smooth_k = max(1, int(0.18 * sr))
    speech_prob = np.convolve(speech_prob, np.ones(smooth_k) / smooth_k, mode="same")

    gain_curve = music_idle_gain * (1.0 - speech_prob) + music_duck_gain * speech_prob
    mixed = np.tanh((vo * voice_gain + mu * gain_curve[:, None]) * 1.04) * 0.94
    return _atomic_write_wav_stereo(Path(out_wav), mixed, sr=sr)


# ---------------------------------------------------------------------------
# Sequential Video Clip Reader & Asset Store
# ---------------------------------------------------------------------------
class VideoClipReader:
    """Sequential-optimized video frame reader returning RGB ``QtGui.QImage`` frames."""

    def __init__(self, path: str | Path) -> None:
        import cv2

        self.path = Path(path)
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise FileNotFoundError(f"Could not open video clip: {self.path}")
        self.frame_count = max(1, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self._last_idx = -1
        self._last_qimg: Any = None

    def get_qimage(self, frame_idx: int) -> Any:
        import cv2
        import numpy as np
        from qtpy import QtGui

        idx = max(0, min(self.frame_count - 1, int(frame_idx)))
        if idx == self._last_idx and self._last_qimg is not None:
            return self._last_qimg
        if idx != self._last_idx + 1:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx - 1))
            ok, bgr = self._cap.read()
        if not ok or bgr is None:
            return self._last_qimg
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h, w, _ = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, w * 3, QtGui.QImage.Format_RGB888).copy()
        self._last_idx = idx
        self._last_qimg = qimg
        return qimg

    def get_at_frac(self, u: float) -> Any:
        idx = int(round(clamp01(u) * (self.frame_count - 1)))
        return self.get_qimage(idx)

    def get_at_time(
        self, t_sec: float, *, fps: float = float(DEFAULT_FPS), loop: bool = True
    ) -> Any:
        raw_idx = int(round(max(0.0, float(t_sec)) * float(fps)))
        idx = raw_idx % self.frame_count if loop else min(self.frame_count - 1, raw_idx)
        return self.get_qimage(idx)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> VideoClipReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class CinemaAssetStore:
    """Lazy cache for still ``QImage`` assets, :class:`VideoClipReader` clips, and reactive FFT."""

    def __init__(
        self,
        *,
        assets_dir: str | Path | None = None,
        clips_dir: str | Path | None = None,
        telemetry_path: str | Path | None = None,
    ) -> None:
        self.assets_dir = Path(assets_dir) if assets_dir is not None else None
        self.clips_dir = Path(clips_dir) if clips_dir is not None else None
        self._images: dict[str, Any] = {}
        self._clips: dict[str, VideoClipReader] = {}
        self.telemetry: dict[str, Any] = {}
        self.reactive: dict[str, Any] = {}
        if telemetry_path is not None:
            tel = Path(telemetry_path)
            if tel.exists():
                self.telemetry = json.loads(tel.read_text(encoding="utf-8"))

    def load_reactive(self, path: str | Path) -> dict[str, Any]:
        p = Path(path)
        if p.exists():
            self.reactive = json.loads(p.read_text(encoding="utf-8"))
        return self.reactive

    def img(self, rel_or_abs_path: str | Path) -> Any:
        from qtpy import QtGui

        key = str(rel_or_abs_path)
        if key not in self._images:
            p = Path(rel_or_abs_path)
            full = (
                p if p.is_absolute() or self.assets_dir is None else self.assets_dir / p
            )
            qimg = QtGui.QImage(str(full))
            if qimg.isNull():
                raise FileNotFoundError(f"Failed to load image asset: {full}")
            self._images[key] = qimg
        return self._images[key]

    def clip(self, name_or_path: str | Path) -> VideoClipReader:
        key = str(name_or_path)
        if key not in self._clips:
            p = Path(name_or_path)
            if p.is_absolute() or self.clips_dir is None:
                full = p
            else:
                full = self.clips_dir / (p.name if p.suffix else f"{name_or_path}.mp4")
            self._clips[key] = VideoClipReader(full)
        return self._clips[key]

    def task_frame_meta(self, task: str, frame_idx: int) -> dict[str, Any]:
        tinfo = (self.telemetry.get("tasks") or {}).get(task) or {}
        frames = tinfo.get("frames") or []
        if not frames:
            return {"behavior": "explore", "speed_cms": 0.0}
        idx = max(0, min(len(frames) - 1, int(frame_idx)))
        return frames[idx]

    def close(self) -> None:
        for reader in self._clips.values():
            reader.close()
        self._clips.clear()
        self._images.clear()


# ---------------------------------------------------------------------------
# Full-Bleed Cinema Qt / QPainter Primitives
# ---------------------------------------------------------------------------
def draw_cover_image(
    p: Any,
    qimg: Any,
    rect: Any,
    *,
    zoom: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    radius: float = 0.0,
    opacity: float = 1.0,
    border_hex: str | None = None,
    border_w: float = 2.0,
) -> None:
    """Draw ``qimg`` covering ``rect`` with aspect-preserved center crop & intersect-safe clip."""
    from qtpy import QtCore, QtGui

    if qimg is None or qimg.isNull() or opacity <= 0.001:
        return
    p.save()
    if opacity < 0.999:
        p.setOpacity(opacity)
    if radius > 0:
        path = QtGui.QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        p.setClipPath(path, QtCore.Qt.IntersectClip)
    else:
        p.setClipRect(rect, QtCore.Qt.IntersectClip)

    sw, sh = float(qimg.width()), float(qimg.height())
    tw, th = float(rect.width()), float(rect.height())
    target_ar = tw / max(1.0, th)
    src_ar = sw / max(1.0, sh)

    if src_ar > target_ar:
        crop_h = sh / max(1.0, zoom)
        crop_w = crop_h * target_ar
    else:
        crop_w = sw / max(1.0, zoom)
        crop_h = crop_w / target_ar

    cx = sw * 0.5 + pan_x * (sw - crop_w) * 0.5
    cy = sh * 0.5 + pan_y * (sh - crop_h) * 0.5
    x0 = max(0.0, min(sw - crop_w, cx - crop_w * 0.5))
    y0 = max(0.0, min(sh - crop_h, cy - crop_h * 0.5))
    p.drawImage(rect, qimg, QtCore.QRectF(x0, y0, crop_w, crop_h))
    p.restore()

    if border_hex:
        p.save()
        if opacity < 0.999:
            p.setOpacity(opacity)
        p.setPen(QtGui.QPen(QtGui.QColor(border_hex), border_w))
        p.setBrush(QtCore.Qt.NoBrush)
        if radius > 0:
            p.drawRoundedRect(rect, radius, radius)
        else:
            p.drawRect(rect)
        p.restore()


def draw_contain_image(
    p: Any,
    qimg: Any,
    rect: Any,
    *,
    bg_hex: str = "#0B1221",
    radius: float = 14.0,
    border_hex: str | None = "#2B3D5E",
    pad: float = 6.0,
    opacity: float = 1.0,
) -> None:
    """Draw ``qimg`` letterboxed inside ``rect`` with rounded backdrop and border."""
    from qtpy import QtCore, QtGui

    if qimg is None or qimg.isNull() or opacity <= 0.001:
        return
    p.save()
    p.setOpacity(opacity)
    path = QtGui.QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    p.fillPath(path, QtGui.QColor(bg_hex))
    inner = rect.adjusted(pad, pad, -pad, -pad)
    sw, sh = float(qimg.width()), float(qimg.height())
    scale = min(inner.width() / max(1.0, sw), inner.height() / max(1.0, sh))
    dw, dh = sw * scale, sh * scale
    dst = QtCore.QRectF(
        inner.x() + (inner.width() - dw) * 0.5,
        inner.y() + (inner.height() - dh) * 0.5,
        dw,
        dh,
    )
    p.setClipPath(path, QtCore.Qt.IntersectClip)
    p.drawImage(dst, qimg)
    p.restore()
    if border_hex:
        p.save()
        p.setOpacity(opacity)
        p.setPen(QtGui.QPen(QtGui.QColor(border_hex), 2.0))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawRoundedRect(rect, radius, radius)
        p.restore()


def draw_vignette(
    p: Any,
    *,
    top_h: float = 130.0,
    bot_h: float = 240.0,
    bot_alpha: int = 215,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
) -> None:
    """Paint top and bottom dark cinema gradient vignettes for legibility over bright 3D scenes."""
    from qtpy import QtCore, QtGui

    p.save()
    if top_h > 0:
        g_top = QtGui.QLinearGradient(0, 0, 0, top_h)
        g_top.setColorAt(0.0, QtGui.QColor(9, 14, 26, 200))
        g_top.setColorAt(1.0, QtGui.QColor(9, 14, 26, 0))
        p.fillRect(QtCore.QRectF(0, 0, canvas_w, top_h), g_top)
    if bot_h > 0:
        g_bot = QtGui.QLinearGradient(0, canvas_h - bot_h, 0, canvas_h)
        g_bot.setColorAt(0.0, QtGui.QColor(9, 14, 26, 0))
        g_bot.setColorAt(0.45, QtGui.QColor(9, 14, 26, int(bot_alpha * 0.65)))
        g_bot.setColorAt(1.0, QtGui.QColor(9, 14, 26, bot_alpha))
        p.fillRect(QtCore.QRectF(0, canvas_h - bot_h, canvas_w, bot_h), g_bot)
    p.restore()


def draw_glass_box(
    p: Any,
    rect: Any,
    *,
    accent_hex: str = "#38BDF8",
    bg_alpha: int = 212,
    radius: float = 14.0,
    opacity: float = 1.0,
) -> None:
    """Paint a translucent obsidian glass card with crisp accent stroke."""
    from qtpy import QtCore, QtGui

    p.save()
    p.setOpacity(opacity)
    path = QtGui.QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    p.fillPath(path, QtGui.QColor(11, 17, 30, bg_alpha))
    p.setBrush(QtCore.Qt.NoBrush)
    p.setPen(QtGui.QPen(QtGui.QColor(accent_hex), 1.6))
    p.drawPath(path)
    p.restore()


def draw_card_vignette(
    p: Any,
    rect: Any,
    *,
    radius: float = 18.0,
    strength: float = 0.42,
) -> None:
    """Paint an inset rounded top/bottom vignette over an embedded clip card."""
    from qtpy import QtCore, QtGui

    p.save()
    clip = QtGui.QPainterPath()
    clip.addRoundedRect(rect, radius, radius)
    p.setClipPath(clip, QtCore.Qt.IntersectClip)
    grad = QtGui.QLinearGradient(rect.x(), rect.y(), rect.x(), rect.bottom())
    grad.setColorAt(0.0, QtGui.QColor(6, 10, 20, int(110 * strength)))
    grad.setColorAt(0.32, QtGui.QColor(6, 10, 20, 0))
    grad.setColorAt(0.68, QtGui.QColor(6, 10, 20, 0))
    grad.setColorAt(1.0, QtGui.QColor(6, 10, 20, int(235 * strength)))
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(grad)
    p.drawRect(rect)
    p.restore()


def draw_progress_bar(
    p: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    frac: float,
    color: str,
    *,
    bg_alpha: int = 165,
    radius: float = 5.0,
) -> None:
    """Paint a crisp dark-track progress/telemetry bar filled to ``frac`` in [0, 1]."""
    from qtpy import QtCore, QtGui

    p.save()
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(QtGui.QColor(9, 15, 28, bg_alpha))
    p.drawRoundedRect(QtCore.QRectF(x, y, w, h), radius, radius)
    fw = max(0.0, min(w, w * clamp01(frac)))
    if fw > 1.0:
        p.setBrush(QtGui.QColor(color))
        p.drawRoundedRect(QtCore.QRectF(x, y, fw, h), radius, radius)
    p.restore()


def draw_fitted_text(
    p: Any,
    rect: Any,
    text: str,
    *,
    size: int = 24,
    min_size: int = 13,
    bold: bool = False,
    mono: bool = False,
    color: str = "#F8FAFC",
    align: int | None = None,
    alpha: float = 1.0,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    """Draw single-line text, shrinking point size down to ``min_size`` so it fits ``rect``."""
    from qtpy import QtCore, QtGui

    p.save()
    p.setOpacity(clamp01(alpha))
    fam = palette.font_mono if mono else palette.font_ui
    cur = int(size)
    while cur > int(min_size):
        f = make_font(fam, cur, bold=bold)
        fm = QtGui.QFontMetricsF(f)
        if fm.horizontalAdvance(text) <= rect.width() - 4.0:
            break
        cur -= 1
    p.setFont(make_font(fam, cur, bold=bold))
    p.setPen(QtGui.QColor(color))
    flags = (
        int(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        if align is None
        else int(align)
    )
    p.drawText(rect, flags, text)
    p.restore()


def synthesize_narrated_ducked_audio(
    scenes: Sequence[Any],
    out_dir: str | Path,
    *,
    audio_subdir: str = "audio",
    bpm: float = 114.0,
    energy: str = "documentary",
    seed: int = 20261215,
    music_idle_gain: float = 0.26,
    music_duck_gain: float = 0.08,
    voice_gain: float = 1.10,
    extra_pronunciations: Mapping[str, str] | None = None,
    normalize_acronyms: bool = True,
    add_chimes: bool = True,
    silent: bool = False,
    reuse_existing: bool = False,
    profile: str | None = None,
    engine: str | None = None,
    voice: str | None = None,
    prompt_path: str | None = None,
    speed: float | None = None,
    lang: str | None = None,
) -> dict[str, Any]:
    """Synthesize beat narration and mix it with a sidechain-ducked studio soundtrack."""
    from annolid.services.explainer_video_kit import synthesize_beat_narration

    base_dir = Path(out_dir)
    audio_dir = base_dir / audio_subdir
    audio_dir.mkdir(parents=True, exist_ok=True)
    music_wav = audio_dir / "documentary_music.wav"
    reactive_json = audio_dir / "documentary_reactive.json"
    raw_voice_backup = audio_dir / "voiceover_dry.wav"

    narration = synthesize_beat_narration(
        scenes,
        base_dir,
        reuse_existing=reuse_existing,
        silent=silent,
        profile=profile,
        engine=engine,
        voice=voice,
        prompt_path=prompt_path,
        speed=speed,
        lang=lang,
        normalize_acronyms=normalize_acronyms,
        extra_pronunciations=extra_pronunciations,
        add_chimes=add_chimes,
    )
    total_s = float(narration.timeline["total_duration_s"])
    shutil.copy2(narration.master_audio_path, raw_voice_backup)
    synthesize_studio_soundtrack(
        music_wav,
        reactive_json,
        duration_s=total_s + 0.5,
        bpm=bpm,
        energy=energy,
        seed=seed,
    )
    mix_voiceover_with_ducked_music(
        raw_voice_backup,
        music_wav,
        narration.master_audio_path,
        music_idle_gain=music_idle_gain,
        music_duck_gain=music_duck_gain,
        voice_gain=voice_gain,
    )
    return {
        "duration_s": total_s,
        "voice_description": narration.voice_description,
        "master_audio_path": str(narration.master_audio_path),
        "raw_voice_path": str(raw_voice_backup),
        "music_wav_path": str(music_wav),
        "reactive_json_path": str(reactive_json),
    }


def draw_cinema_badge(
    p: Any,
    x: float,
    y: float,
    text: str,
    *,
    accent_hex: str = "#38BDF8",
    bg_alpha: int = 215,
    font_size: int = 15,
    dot: bool = True,
    align_right: bool = False,
    opacity: float = 1.0,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> float:
    """Paint a translucent floating pill badge and return its rendered pixel width."""
    from qtpy import QtCore, QtGui

    if opacity <= 0.001:
        return 0.0
    p.save()
    p.setOpacity(opacity)
    font = make_font(palette.font_ui, font_size, bold=True)
    p.setFont(font)
    fm = QtGui.QFontMetricsF(font)
    tw = fm.horizontalAdvance(text)
    pad_l = 32.0 if dot else 18.0
    pad_r = 18.0
    w = tw + pad_l + pad_r
    h = max(34.0, fm.height() + 14.0)
    bx = x - w if align_right else x
    rect = QtCore.QRectF(bx, y, w, h)
    path = QtGui.QPainterPath()
    path.addRoundedRect(rect, h * 0.5, h * 0.5)
    p.fillPath(path, QtGui.QColor(11, 17, 30, bg_alpha))
    p.setBrush(QtCore.Qt.NoBrush)
    p.setPen(QtGui.QPen(QtGui.QColor(accent_hex), 1.6))
    p.drawPath(path)
    if dot:
        p.setBrush(QtGui.QColor(accent_hex))
        p.setPen(QtCore.Qt.NoPen)
        p.drawEllipse(QtCore.QPointF(bx + 17.0, y + h * 0.5), 4.5, 4.5)
    p.setPen(QtGui.QColor("#F8FAFC"))
    p.drawText(
        QtCore.QRectF(bx + pad_l - 2, y, tw + 6, h),
        QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
        text,
    )
    p.restore()
    return w


def draw_cinema_lower_third(
    p: Any,
    *,
    eyebrow: str,
    title: str,
    subtitle: str,
    accent_hex: str = "#38BDF8",
    prog: float = 1.0,
    x: float = 48.0,
    y: float = 898.0,
    max_w: float = 1120.0,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    """Paint an animated broadcast lower-third with accent bar, eyebrow, title, and subtitle."""
    from qtpy import QtCore, QtGui

    u = ease_out(clamp01(prog))
    if u <= 0.005:
        return
    slide = (1.0 - u) * 28.0
    p.save()
    p.setOpacity(u)
    p.fillRect(QtCore.QRectF(x, y + slide + 6, 5.0, 126.0), QtGui.QColor(accent_hex))
    p.setFont(make_font(palette.font_mono, 14, bold=True))
    p.setPen(QtGui.QColor(accent_hex))
    p.drawText(
        QtCore.QRectF(x + 20, y + slide + 2, max_w, 24),
        QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
        eyebrow,
    )
    p.setFont(make_font(palette.font_ui, 42, bold=True))
    p.setPen(QtGui.QColor(0, 0, 0, 165))
    p.drawText(
        QtCore.QRectF(x + 22, y + slide + 30, max_w, 58),
        QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
        title,
    )
    p.setPen(QtGui.QColor("#F8FAFC"))
    p.drawText(
        QtCore.QRectF(x + 20, y + slide + 28, max_w, 58),
        QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
        title,
    )
    p.setFont(make_font(palette.font_ui, 21, bold=False))
    p.setPen(QtGui.QColor("#CBD5E1"))
    p.drawText(
        QtCore.QRectF(x + 20, y + slide + 90, max_w, 42),
        QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
        subtitle,
    )
    p.restore()


def draw_callout_chip(
    p: Any,
    x: float,
    y: float,
    w: float,
    title: str,
    detail: str,
    *,
    accent_hex: str = "#38BDF8",
    prog: float = 1.0,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> float:
    """Paint an animated two-line glassmorphic callout chip and return its height."""
    from qtpy import QtCore, QtGui

    u = ease_out(clamp01(prog))
    h = 74.0
    if u <= 0.005:
        return h
    dx = (1.0 - u) * 24.0
    rect = QtCore.QRectF(x + dx, y, w, h)
    draw_glass_box(p, rect, accent_hex=accent_hex, bg_alpha=215, radius=12.0, opacity=u)
    p.save()
    p.setOpacity(u)
    p.fillRect(
        QtCore.QRectF(x + dx + 10, y + 14, 4.0, h - 28), QtGui.QColor(accent_hex)
    )
    p.setFont(make_font(palette.font_ui, 18, bold=True))
    p.setPen(QtGui.QColor("#F8FAFC"))
    p.drawText(
        QtCore.QRectF(x + dx + 24, y + 8, w - 34, 28),
        QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
        title,
    )
    p.setFont(make_font(palette.font_ui, 15, bold=False))
    p.setPen(QtGui.QColor("#CBD5E1"))
    p.drawText(
        QtCore.QRectF(x + dx + 24, y + 38, w - 34, 28),
        QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
        detail,
    )
    p.restore()
    return h


def draw_chapter_bar(
    p: Any,
    chapter_num: int,
    total_chapters: int,
    label: str,
    *,
    brand_label: str = "ANNOLID · 3D SHOWCASE",
    accent_hex: str = "#38BDF8",
    brand_accent_hex: str = "#34D399",
    canvas_w: int = CANVAS_W,
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    """Paint floating top-left chapter pill, top-right brand mark, and hairline progress bar."""
    from qtpy import QtCore, QtGui

    p.save()
    draw_cinema_badge(
        p,
        42.0,
        24.0,
        f"{chapter_num:02d} / {total_chapters:02d}  ·  {label.upper()}",
        accent_hex=accent_hex,
        bg_alpha=205,
        font_size=14,
        dot=True,
        palette=palette,
    )
    draw_cinema_badge(
        p,
        canvas_w - 42.0,
        24.0,
        brand_label,
        accent_hex=brand_accent_hex,
        bg_alpha=195,
        font_size=13,
        dot=False,
        align_right=True,
        palette=palette,
    )
    frac = clamp01(chapter_num / max(1, total_chapters))
    p.fillRect(QtCore.QRectF(0, 0, canvas_w, 4), QtGui.QColor(15, 23, 42, 160))
    p.fillRect(QtCore.QRectF(0, 0, canvas_w * frac, 4), QtGui.QColor(accent_hex))
    p.restore()


def draw_wipe_comparison(
    p: Any,
    left_img: Any,
    right_img: Any,
    rect: Any,
    wipe_x_frac: float,
    *,
    left_label: str = "LEFT",
    right_label: str = "RIGHT",
    radius: float = 16.0,
    divider_hex: str = "#38BDF8",
    left_accent_hex: str = "#FBBF24",
    right_accent_hex: str = "#38BDF8",
    palette: ExplainerPalette = DARK_LECTURE_PALETTE,
) -> None:
    """Render an interactive glowing vertical split wipe comparing two ``QImage`` frames."""
    from qtpy import QtCore, QtGui

    u = clamp01(wipe_x_frac)
    split_x = rect.x() + rect.width() * u

    p.save()
    clip_outer = QtGui.QPainterPath()
    clip_outer.addRoundedRect(rect, radius, radius)
    p.setClipPath(clip_outer)

    # Full right image underneath
    draw_cover_image(p, right_img, rect, zoom=1.02)

    # Clipped left image using intersect-safe clip
    p.save()
    p.setClipRect(
        QtCore.QRectF(rect.x(), rect.y(), max(1.0, split_x - rect.x()), rect.height()),
        QtCore.Qt.IntersectClip,
    )
    draw_cover_image(p, left_img, rect, zoom=1.02)
    p.restore()

    div_col = QtGui.QColor(divider_hex)
    for glow_w, alpha in ((16.0, 35), (8.0, 85), (3.0, 245)):
        c = QtGui.QColor(div_col)
        c.setAlpha(alpha)
        p.setPen(QtGui.QPen(c, glow_w))
        p.drawLine(
            QtCore.QPointF(split_x, rect.y()),
            QtCore.QPointF(split_x, rect.y() + rect.height()),
        )

    cy = rect.y() + rect.height() * 0.5
    p.setBrush(QtGui.QColor(11, 17, 30, 230))
    p.setPen(QtGui.QPen(div_col, 2.5))
    p.drawEllipse(QtCore.QPointF(split_x, cy), 18.0, 18.0)
    p.setFont(make_font(palette.font_ui, 13, bold=True))
    p.setPen(QtGui.QColor("#F8FAFC"))
    p.drawText(
        QtCore.QRectF(split_x - 18, cy - 12, 36, 24), QtCore.Qt.AlignCenter, "◀▶"
    )

    draw_cinema_badge(
        p,
        rect.x() + 18,
        rect.y() + 16,
        left_label,
        accent_hex=left_accent_hex,
        bg_alpha=215,
        font_size=13,
        palette=palette,
    )
    draw_cinema_badge(
        p,
        rect.x() + rect.width() - 18,
        rect.y() + 16,
        right_label,
        accent_hex=right_accent_hex,
        bg_alpha=215,
        font_size=13,
        align_right=True,
        palette=palette,
    )
    p.restore()

    p.save()
    p.setPen(QtGui.QPen(QtGui.QColor("#2B3D5E"), 2.0))
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawRoundedRect(rect, radius, radius)
    p.restore()


def draw_audio_spectrum(
    p: Any,
    t_global: float,
    *,
    reactive: Mapping[str, Any] | None = None,
    fps: int = DEFAULT_FPS,
    x: float = 1712.0,
    y: float = 1004.0,
    w: float = 166.0,
    h: float = 42.0,
) -> None:
    """Paint a compact 16-band audio-reactive equalizer accent."""
    from qtpy import QtCore, QtGui

    bands_all = (reactive or {}).get("bands") or []
    fi = int(round(max(0.0, float(t_global)) * float(fps)))
    if bands_all and fi < len(bands_all):
        vals = bands_all[fi]
    else:
        vals = [
            0.22 + 0.18 * abs(math.sin(t_global * 4.5 + i * 0.55)) for i in range(16)
        ]
    n = min(16, len(vals))
    if n <= 0:
        return
    bw = (w - (n - 1) * 3.0) / n
    p.save()
    for i in range(n):
        v = max(0.10, min(1.0, float(vals[i])))
        bh = v * h
        bx = x + i * (bw + 3.0)
        by = y + (h - bh)
        col = QtGui.QColor("#38BDF8" if i < 6 else ("#34D399" if i < 11 else "#A78BFA"))
        col.setAlpha(205)
        p.fillRect(QtCore.QRectF(bx, by, bw, bh), col)
    p.restore()


# ---------------------------------------------------------------------------
# Deadlock-Free Two-Pass Cinema Video Encoder (48 kHz AAC + Loudnorm)
# ---------------------------------------------------------------------------
def encode_cinema_video_two_pass(
    frame_renderer: Callable[[Any, int, float], None],
    *,
    out_mp4: str | Path,
    audio_wav: str | Path,
    duration_s: float,
    fps: int = DEFAULT_FPS,
    width: int = CANVAS_W,
    height: int = CANVAS_H,
    crf: int = 18,
    preset: str = "medium",
    target_lufs: float | None = -16.0,
    qa_dir: str | Path | None = None,
    qa_frame_indices: Sequence[int] = (),
    verify: bool = True,
    deep_verify: bool = False,
    overwrite: bool = True,
    write_receipt: bool = True,
) -> dict[str, Any]:
    """Render frames via ``frame_renderer(painter, frame_idx, t_sec)`` to 1080p H.264 + 48 kHz AAC."""
    import numpy as np
    from qtpy import QtGui

    ensure_offscreen_qt_app()
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found on PATH; cannot encode MP4.")

    out_path = Path(out_mp4).expanduser().resolve()
    if not overwrite and out_path.exists():
        raise FileExistsError(
            f"Output video already exists: {out_path}. Pass overwrite=True to replace."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_path.parent / f".{out_path.stem}.pass1.part.mp4"
    total_frames = max(1, int(round(duration_s * fps)))
    qa_set = set(int(i) for i in qa_frame_indices)
    qa_root = Path(qa_dir) if qa_dir is not None else None
    if qa_root is not None and qa_set:
        qa_root.mkdir(parents=True, exist_ok=True)

    cmd1 = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(int(fps)),
        "-i",
        "-",
        "-i",
        str(audio_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        str(preset),
        "-crf",
        str(int(crf)),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-b:a",
        "192k",
        "-shortest",
        str(tmp_mp4),
    ]

    pass1_ok = False
    proc = subprocess.Popen(cmd1, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fi in range(total_frames):
            t_sec = fi / float(fps)
            img = QtGui.QImage(width, height, QtGui.QImage.Format_RGB888)
            painter = QtGui.QPainter(img)
            try:
                painter.setRenderHints(
                    QtGui.QPainter.Antialiasing
                    | QtGui.QPainter.TextAntialiasing
                    | QtGui.QPainter.SmoothPixmapTransform
                )
                frame_renderer(painter, fi, t_sec)
            finally:
                painter.end()

            if qa_root is not None and fi in qa_set:
                img.save(str(qa_root / f"{out_path.stem}_f{fi:03d}.jpg"), "JPG", 92)

            bpl = img.bytesPerLine()
            arr = np.frombuffer(
                img.constBits(), dtype=np.uint8, count=height * bpl
            ).reshape((height, bpl))
            proc.stdin.write(arr[:, : width * 3].tobytes())
        try:
            proc.stdin.close()
        except OSError:
            pass
        rc = proc.wait(timeout=300)
        if rc != 0:
            raise RuntimeError(f"FFmpeg Pass 1 failed with exit code {rc}")
        pass1_ok = True
    finally:
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        if not pass1_ok:
            tmp_mp4.unlink(missing_ok=True)

    cmd2 = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "warning",
        "-i",
        str(tmp_mp4),
        "-c:v",
        "copy",
    ]
    if target_lufs is not None:
        cmd2.extend(
            [
                "-af",
                f"loudnorm=I={float(target_lufs):.1f}:TP=-1.5:LRA=11",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ]
        )
    else:
        cmd2.extend(["-c:a", "copy"])
    cmd2.extend(["-movflags", "+faststart", str(out_path)])

    try:
        subprocess.run(cmd2, check=True, timeout=300)
    finally:
        tmp_mp4.unlink(missing_ok=True)

    ver = (
        verify_tutorial_video(
            out_path,
            quality_profile="cinema" if deep_verify else None,
            deep_checks=deep_verify,
        )
        if verify
        else None
    )
    receipt_path: Path | None = None
    if write_receipt:
        from annolid.services.video_quality import (
            build_video_receipt,
            write_video_receipt,
        )

        receipt = build_video_receipt(
            workflow="cinema_video",
            intent=f"Render cinema video '{out_path.name}' ({width}x{height} @ {fps} fps)",
            base_dir=out_path.parent,
            inputs=[("audio_wav", audio_wav)],
            outputs=[("rendered_video", out_path)],
            operations=[
                {
                    "op": "encode_cinema_video_two_pass",
                    "width": int(width),
                    "height": int(height),
                    "fps": int(fps),
                    "crf": int(crf),
                    "preset": str(preset),
                    "target_lufs": target_lufs,
                }
            ],
            guardrails={
                "overwrite": bool(overwrite),
                "deep_verify": bool(deep_verify),
                "quality_profile": "cinema",
            },
            quality=ver.to_dict() if ver is not None else None,
        )
        receipt_path = write_video_receipt(
            receipt, out_path.parent / f"{out_path.stem}_receipt.json"
        )
    return {
        "video_path": str(out_path),
        "duration_s": round(duration_s, 3),
        "receipt_path": str(receipt_path) if receipt_path is not None else None,
        "verification": ver.to_dict() if ver is not None else None,
    }


def write_cinema_publish_bundle(
    *,
    out_dir: str | Path,
    title: str,
    output_filename: str,
    duration_s: float,
    chapters: Sequence[tuple[float, str]] = (),
    description_summary: str = "",
    key_takeaways: Sequence[str] = (),
    reproduce_commands: Sequence[str] = (),
    x_hashtags: Sequence[str] = (),
    x_post_text: str = "",
    voice_description: str = "Studio soundtrack / Annolid voiceover",
) -> ExplainerPublishBundle:
    """Write ``youtube_description.txt``, ``x_post.txt``, and ``README.txt`` for a cinema video."""
    scenes = [
        {
            "id": f"chapter_{idx + 1:02d}",
            "start_s": float(start_s),
            "chapter_title": str(ch_title),
        }
        for idx, (start_s, ch_title) in enumerate(chapters)
    ] or [{"id": "01_showcase", "start_s": 0.0, "chapter_title": title}]
    timeline = {
        "total_duration_s": max(0.0, float(duration_s)),
        "voice_description": voice_description,
        "scenes": scenes,
    }
    return write_explainer_publish_bundle(
        out_dir=Path(out_dir).expanduser().resolve(),
        title=title,
        timeline=timeline,
        output_filename=output_filename,
        description_summary=description_summary,
        key_takeaways=key_takeaways,
        reproduce_commands=reproduce_commands,
        x_hashtags=x_hashtags,
        x_post_text=x_post_text,
    )


__all__ = [
    "STUDIO_SAMPLE_RATE",
    "CinemaAssetStore",
    "VideoClipReader",
    "draw_audio_spectrum",
    "draw_callout_chip",
    "draw_card_vignette",
    "draw_chapter_bar",
    "draw_cinema_badge",
    "draw_cinema_lower_third",
    "draw_contain_image",
    "draw_cover_image",
    "draw_fitted_text",
    "draw_glass_box",
    "draw_progress_bar",
    "draw_vignette",
    "draw_wipe_comparison",
    "encode_cinema_video_two_pass",
    "mix_voiceover_with_ducked_music",
    "synthesize_narrated_ducked_audio",
    "synthesize_studio_soundtrack",
    "write_cinema_publish_bundle",
]
