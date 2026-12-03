"""GUI-free scientific audio analysis, spectrogram, event detection, and export service.

Pure NumPy + stdlib implementation so all audio analysis features work cleanly
in lean installs (`annolid[gui]`) and frozen desktop bundles without requiring
`matplotlib`, `scipy`, or `librosa`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from annolid.core.media.audio import (
    _resample_linear_float32,
    _to_mono_float32,
    write_audio_file_atomic,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

_EPS = 1e-12
_DB_FLOOR_SAFE = -120.0
_SUPPORTED_WINDOWS = ("hann", "hamming", "blackman", "rect")
_FILENAME_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


# ---------------------------------------------------------------------------
# Configuration & Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpectrogramConfig:
    """Parameters governing alias-free STFT spectrogram computation."""

    nfft: int = 1024
    window: str = "hann"
    fmin_hz: float = 0.0
    fmax_hz: Optional[float] = None
    db_floor: float = -90.0
    db_ceil: float = 0.0
    pre_emphasis: float = 0.0
    max_cols: int = 1600


@dataclass(frozen=True)
class SpectrogramResult:
    """Computed STFT magnitude spectrogram in calibrated dBFS."""

    power_db: np.ndarray  # shape (n_freqs, n_times), float32
    freqs_hz: np.ndarray  # shape (n_freqs,), float64
    times_s: np.ndarray  # shape (n_times,), float64
    sample_rate: float
    nfft: int
    hop_length: int
    fmin_hz: float
    fmax_hz: float
    db_min: float
    db_max: float


@dataclass(frozen=True)
class AcousticMetrics:
    """Time- and frequency-domain acoustic measurements for a clip or selection."""

    start_s: float
    end_s: float
    duration_s: float
    sample_rate: int
    rms_dbfs: float
    peak_dbfs: float
    crest_factor_db: float
    dc_offset: float
    clipping_ratio: float
    zero_crossing_rate_hz: float
    dominant_freq_hz: float
    spectral_centroid_hz: float
    spectral_bandwidth_hz: float
    spectral_rolloff_85_hz: float
    spectral_flatness: float
    f0_hz: Optional[float] = None
    snr_db: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_s": round(float(self.start_s), 6),
            "end_s": round(float(self.end_s), 6),
            "duration_s": round(float(self.duration_s), 6),
            "sample_rate": int(self.sample_rate),
            "rms_dbfs": round(float(self.rms_dbfs), 3),
            "peak_dbfs": round(float(self.peak_dbfs), 3),
            "crest_factor_db": round(float(self.crest_factor_db), 3),
            "dc_offset": round(float(self.dc_offset), 6),
            "clipping_ratio": round(float(self.clipping_ratio), 6),
            "zero_crossing_rate_hz": round(float(self.zero_crossing_rate_hz), 2),
            "dominant_freq_hz": round(float(self.dominant_freq_hz), 2),
            "spectral_centroid_hz": round(float(self.spectral_centroid_hz), 2),
            "spectral_bandwidth_hz": round(float(self.spectral_bandwidth_hz), 2),
            "spectral_rolloff_85_hz": round(float(self.spectral_rolloff_85_hz), 2),
            "spectral_flatness": round(float(self.spectral_flatness), 5),
            "f0_hz": round(float(self.f0_hz), 2) if self.f0_hz is not None else None,
            "snr_db": round(float(self.snr_db), 3) if self.snr_db is not None else None,
        }


@dataclass(frozen=True)
class AudioSegmentAnnotation:
    """Labeled acoustic segment or detected vocalization bout."""

    start_s: float
    end_s: float
    label: str = "segment"
    notes: str = ""
    source: str = "manual"
    fmin_hz: Optional[float] = None
    fmax_hz: Optional[float] = None
    metrics: Optional[AcousticMetrics] = None

    @property
    def duration_s(self) -> float:
        return max(0.0, float(self.end_s) - float(self.start_s))

    def to_dict(self, *, fps: Optional[float] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "start_s": round(float(self.start_s), 6),
            "end_s": round(float(self.end_s), 6),
            "duration_s": round(float(self.duration_s), 6),
            "label": str(self.label or "segment"),
            "notes": str(self.notes or ""),
            "source": str(self.source or "manual"),
            "fmin_hz": round(float(self.fmin_hz), 2)
            if self.fmin_hz is not None
            else None,
            "fmax_hz": round(float(self.fmax_hz), 2)
            if self.fmax_hz is not None
            else None,
        }
        if fps is not None and fps > 0:
            payload["start_frame"] = int(round(float(self.start_s) * float(fps)))
            payload["end_frame"] = int(round(float(self.end_s) * float(fps)))
        if self.metrics is not None:
            payload["metrics"] = self.metrics.to_dict()
        return payload


@dataclass(frozen=True)
class EventDetectionConfig:
    """Configuration for adaptive band-limited sound / vocalization bout detection."""

    min_freq_hz: float = 0.0
    max_freq_hz: Optional[float] = None
    threshold_db: float = 12.0
    hysteresis_db: float = 4.0
    min_duration_s: float = 0.025
    max_duration_s: Optional[float] = None
    merge_gap_s: float = 0.05
    frame_ms: float = 20.0
    hop_ms: float = 5.0
    max_events: int = 500
    default_label: str = "vocalization"


@dataclass(frozen=True)
class AudioAnalysisSummary:
    """Complete serializable audio analysis summary."""

    source_path: str
    sample_rate: int
    duration_s: float
    num_samples: int
    num_channels: int = 1
    overall_metrics: Optional[AcousticMetrics] = None
    segments: Tuple[AudioSegmentAnnotation, ...] = ()

    def to_dict(self, *, fps: Optional[float] = None) -> Dict[str, Any]:
        return {
            "source_path": str(self.source_path),
            "sample_rate": int(self.sample_rate),
            "duration_s": round(float(self.duration_s), 6),
            "num_samples": int(self.num_samples),
            "num_channels": int(self.num_channels),
            "overall_metrics": (
                self.overall_metrics.to_dict()
                if self.overall_metrics is not None
                else None
            ),
            "segment_count": len(self.segments),
            "segments": [seg.to_dict(fps=fps) for seg in self.segments],
        }


# ---------------------------------------------------------------------------
# Windowing, Envelope & Waveform Helpers
# ---------------------------------------------------------------------------


def _make_window(name: str, length: int) -> np.ndarray:
    length = max(1, int(length))
    key = str(name or "hann").strip().lower()
    if key == "hamming":
        return np.hamming(length).astype(np.float32)
    if key == "blackman":
        return np.blackman(length).astype(np.float32)
    if key in ("rect", "rectangular", "boxcar"):
        return np.ones(length, dtype=np.float32)
    return np.hanning(length).astype(np.float32)


def _clamp_time_slice(
    y: np.ndarray,
    sample_rate: float,
    start_s: float = 0.0,
    end_s: Optional[float] = None,
) -> Tuple[np.ndarray, float, float]:
    n = int(y.shape[0])
    if n == 0 or sample_rate <= 0.0:
        return np.empty(0, dtype=np.float32), 0.0, 0.0
    total_dur = float(n) / float(sample_rate)
    t0 = max(0.0, min(float(start_s), total_dur))
    t1 = total_dur if end_s is None else max(t0, min(float(end_s), total_dur))
    i0 = max(0, min(int(math.floor(t0 * sample_rate)), n))
    i1 = max(i0, min(int(math.ceil(t1 * sample_rate)), n))
    actual_start = float(i0) / float(sample_rate)
    actual_end = float(i1) / float(sample_rate)
    return y[i0:i1], actual_start, actual_end


def downsample_waveform_bins(
    samples: np.ndarray,
    sample_rate: float,
    *,
    start_s: float = 0.0,
    end_s: Optional[float] = None,
    max_bins: int = 1600,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute viewport-bounded ``(times_s, mins, maxs, rms)`` envelope bins."""
    y = _to_mono_float32(samples)
    seg, actual_start, _actual_end = _clamp_time_slice(y, sample_rate, start_s, end_s)
    n = int(seg.shape[0])
    if n == 0 or sample_rate <= 0.0:
        empty_t = np.empty(0, dtype=np.float64)
        empty_f = np.empty(0, dtype=np.float32)
        return empty_t, empty_f, empty_f, empty_f

    target_bins = max(1, int(max_bins))
    if n <= target_bins:
        t = actual_start + np.arange(n, dtype=np.float64) / float(sample_rate)
        abs_seg = np.abs(seg)
        return (
            t,
            seg.astype(np.float32, copy=False),
            seg.astype(np.float32, copy=False),
            abs_seg,
        )

    bin_size = max(1, int(math.ceil(float(n) / float(target_bins))))
    num_bins = n // bin_size
    trimmed = seg[: num_bins * bin_size].reshape(num_bins, bin_size)
    mins = np.min(trimmed, axis=1).astype(np.float32)
    maxs = np.max(trimmed, axis=1).astype(np.float32)
    rms = np.sqrt(np.mean(np.square(trimmed, dtype=np.float64), axis=1)).astype(
        np.float32
    )
    centers = actual_start + (np.arange(num_bins, dtype=np.float64) + 0.5) * (
        float(bin_size) / float(sample_rate)
    )

    rem = n - num_bins * bin_size
    if rem > 0:
        tail = seg[num_bins * bin_size :]
        tail_center = actual_start + (
            float(num_bins * bin_size) + 0.5 * float(rem)
        ) / float(sample_rate)
        centers = np.append(centers, tail_center)
        mins = np.append(mins, np.float32(np.min(tail)))
        maxs = np.append(maxs, np.float32(np.max(tail)))
        rms = np.append(
            rms,
            np.float32(math.sqrt(float(np.mean(np.square(tail, dtype=np.float64))))),
        )
    return centers, mins, maxs, rms


def downsample_waveform_envelope(
    y: np.ndarray,
    sample_rate: float,
    *,
    start_s: float = 0.0,
    end_s: Optional[float] = None,
    max_bins: int = 4000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Downsample waveforms via min/max envelope binning (peak-preserving)."""
    mono = _to_mono_float32(y)
    seg, actual_start, _ = _clamp_time_slice(mono, sample_rate, start_s, end_s)
    n = int(seg.shape[0])
    if n == 0 or sample_rate <= 0.0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32)
    if n <= max_bins * 2:
        return actual_start + np.arange(n, dtype=np.float64) / float(sample_rate), seg

    centers, mins, maxs, _rms = downsample_waveform_bins(
        seg, sample_rate, start_s=0.0, end_s=None, max_bins=max_bins
    )
    out_y = np.empty(centers.shape[0] * 2, dtype=np.float32)
    out_y[0::2] = mins
    out_y[1::2] = maxs
    out_t = np.repeat(actual_start + centers, 2)
    return out_t, out_y


# ---------------------------------------------------------------------------
# Alias-Free Spectrogram (Strided STFT)
# ---------------------------------------------------------------------------


def compute_spectrogram(
    samples: np.ndarray,
    sample_rate: float,
    *,
    config: Optional[SpectrogramConfig] = None,
    start_s: float = 0.0,
    end_s: Optional[float] = None,
) -> Optional[SpectrogramResult]:
    """Compute an alias-free, viewport-scoped STFT magnitude spectrogram in dBFS.

    Unlike naive sample decimation (which aliases high frequencies into baseband),
    long recordings are bounded by increasing STFT ``hop_length`` while keeping
    the native sample rate and FFT window intact.
    """
    cfg = config or SpectrogramConfig()
    sr = float(sample_rate)
    if sr <= 0.0:
        return None
    mono = _to_mono_float32(samples)
    seg, actual_start, _actual_end = _clamp_time_slice(mono, sr, start_s, end_s)
    n = int(seg.shape[0])
    min_nfft = 16
    if n < min_nfft:
        return None

    requested_nfft = max(min_nfft, int(cfg.nfft))
    if n < requested_nfft:
        nfft = max(min_nfft, 1 << (n.bit_length() - 1))
    else:
        nfft = requested_nfft

    if cfg.pre_emphasis > 0.0 and n > 1:
        coef = min(0.99, max(0.0, float(cfg.pre_emphasis)))
        seg = np.concatenate([seg[:1], seg[1:] - np.float32(coef) * seg[:-1]]).astype(
            np.float32, copy=False
        )

    max_cols = max(32, int(cfg.max_cols))
    default_hop = max(1, nfft // 4)
    if n <= nfft:
        hop = nfft
        frame_starts = np.asarray([0], dtype=np.intp)
    else:
        max_possible = 1 + (n - nfft) // default_hop
        if max_possible <= max_cols:
            hop = default_hop
            frame_starts = np.arange(0, n - nfft + 1, hop, dtype=np.intp)
        else:
            hop = max(1, int(math.ceil((n - nfft) / float(max(1, max_cols - 1)))))
            frame_starts = np.arange(0, n - nfft + 1, hop, dtype=np.intp)

    n_frames = int(frame_starts.shape[0])
    if n_frames == 0:
        return None

    win = _make_window(cfg.window, nfft)
    win_gain = max(float(np.sum(win)), _EPS)
    nyquist = 0.5 * sr
    freqs_all = np.fft.rfftfreq(nfft, d=1.0 / sr)

    fmin = max(0.0, min(float(cfg.fmin_hz), max(0.0, nyquist - 1.0)))
    fmax = (
        nyquist
        if cfg.fmax_hz is None
        else max(fmin + 1.0, min(float(cfg.fmax_hz), nyquist))
    )
    freq_mask = (freqs_all >= fmin) & (freqs_all <= fmax)
    if not np.any(freq_mask):
        freq_mask = np.ones(freqs_all.shape[0], dtype=bool)
    freqs_sel = freqs_all[freq_mask]
    n_freqs_sel = int(freqs_sel.shape[0])

    # Single-sided amplitude scaling: DC & Nyquist by 1/win_gain, interior by 2/win_gain.
    scale = np.full(freqs_all.shape[0], 2.0 / win_gain, dtype=np.float32)
    scale[0] = 1.0 / win_gain
    if nfft % 2 == 0 and scale.shape[0] > 1:
        scale[-1] = 1.0 / win_gain
    scale_sel = scale[freq_mask]

    power_db = np.empty((n_freqs_sel, n_frames), dtype=np.float32)
    batch_size = 256
    offsets = np.arange(nfft, dtype=np.intp)
    db_floor = float(cfg.db_floor)
    db_ceil = float(cfg.db_ceil)
    if db_ceil <= db_floor:
        db_ceil = db_floor + 60.0

    for b0 in range(0, n_frames, batch_size):
        b1 = min(n_frames, b0 + batch_size)
        starts_batch = frame_starts[b0:b1]
        idx = starts_batch[:, None] + offsets[None, :]
        frames = seg[idx] * win[None, :]
        spec = np.fft.rfft(frames, n=nfft, axis=1)
        mag = np.abs(spec[:, freq_mask]).astype(np.float32) * scale_sel[None, :]
        db = 20.0 * np.log10(np.maximum(mag, np.float32(1e-7)))
        power_db[:, b0:b1] = db.T

    times_s = actual_start + (frame_starts.astype(np.float64) + 0.5 * nfft) / sr
    return SpectrogramResult(
        power_db=power_db,
        freqs_hz=freqs_sel,
        times_s=times_s,
        sample_rate=sr,
        nfft=nfft,
        hop_length=hop,
        fmin_hz=float(freqs_sel[0]),
        fmax_hz=float(freqs_sel[-1]),
        db_min=db_floor,
        db_max=db_ceil,
    )


# ---------------------------------------------------------------------------
# Zero-Phase FFT Bandpass Filter & Playback Preparation
# ---------------------------------------------------------------------------


def _build_bandpass_mask(
    freqs: np.ndarray,
    nyquist: float,
    low_hz: Optional[float],
    high_hz: Optional[float],
    transition_hz: Optional[float] = None,
) -> np.ndarray:
    mask = np.ones(freqs.shape[0], dtype=np.float32)
    lo = float(low_hz) if low_hz is not None and low_hz > 0.0 else 0.0
    hi = float(high_hz) if high_hz is not None and high_hz < nyquist else nyquist
    if hi <= lo:
        return np.zeros(freqs.shape[0], dtype=np.float32)

    if lo > 0.0:
        tw = (
            float(transition_hz)
            if transition_hz is not None and transition_hz > 0
            else max(20.0, min(lo * 0.25, 0.05 * nyquist))
        )
        lo_stop = max(0.0, lo - tw)
        mask[freqs <= lo_stop] = 0.0
        trans = (freqs > lo_stop) & (freqs < lo)
        if np.any(trans):
            x = (freqs[trans] - lo_stop) / max(lo - lo_stop, _EPS)
            mask[trans] *= (0.5 - 0.5 * np.cos(math.pi * x)).astype(np.float32)

    if hi < nyquist:
        tw = (
            float(transition_hz)
            if transition_hz is not None and transition_hz > 0
            else max(20.0, min((nyquist - hi) * 0.25, 0.05 * nyquist))
        )
        hi_stop = min(nyquist, hi + tw)
        mask[freqs >= hi_stop] = 0.0
        trans = (freqs > hi) & (freqs < hi_stop)
        if np.any(trans):
            x = (freqs[trans] - hi) / max(hi_stop - hi, _EPS)
            mask[trans] *= (0.5 + 0.5 * np.cos(math.pi * x)).astype(np.float32)

    return mask


def bandpass_filter_fft(
    samples: np.ndarray,
    sample_rate: float,
    *,
    low_hz: Optional[float] = None,
    high_hz: Optional[float] = None,
    transition_hz: Optional[float] = None,
) -> np.ndarray:
    """Zero-phase raised-cosine FFT bandpass filter in pure NumPy."""
    y = _to_mono_float32(samples)
    sr = float(sample_rate)
    n = int(y.shape[0])
    if n < 8 or sr <= 0.0:
        return y.copy()
    nyquist = 0.5 * sr
    has_low = low_hz is not None and float(low_hz) > 0.0
    has_high = high_hz is not None and float(high_hz) < nyquist * 0.999
    if not has_low and not has_high:
        return y.copy()

    # Overlap-add for very long signals to keep memory bounded; reflect-padded
    # zero-padded FFT for linear convolution in both paths so signal boundaries
    # are neither wrapped circularly nor attenuated to zero.
    chunk_limit = 524_288
    if n <= chunk_limit:
        pad = min(n - 1, max(64, min(4096, n // 4)))
        y_pad = np.pad(y, (pad, pad), mode="reflect")
        nfft = 1 << (int(y_pad.shape[0]) + pad - 1).bit_length()
        freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
        mask = _build_bandpass_mask(freqs, nyquist, low_hz, high_hz, transition_hz)
        spec = np.fft.rfft(y_pad, n=nfft)
        out = np.fft.irfft(spec * mask, n=nfft).astype(np.float32)
        return out[pad : pad + n].copy()

    block = 65_536
    hop = block // 2
    nfft = block * 2
    win = np.hanning(block).astype(np.float32)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    mask = _build_bandpass_mask(freqs, nyquist, low_hz, high_hz, transition_hz)
    pad = min(hop, n - 1)
    y_pad = np.pad(y, (pad, pad), mode="reflect")
    n_pad = int(y_pad.shape[0])
    padded_len = n_pad + block
    out = np.zeros(padded_len, dtype=np.float32)
    norm = np.zeros(padded_len, dtype=np.float32)
    for start in range(0, n_pad, hop):
        end = min(n_pad, start + block)
        seg = np.zeros(block, dtype=np.float32)
        seg[: end - start] = y_pad[start:end]
        seg *= win
        filtered = np.fft.irfft(np.fft.rfft(seg, n=nfft) * mask, n=nfft)[:block].astype(
            np.float32
        )
        out[start : start + block] += filtered * win
        norm[start : start + block] += win * win
    seg_out = out[pad : pad + n]
    seg_norm = norm[pad : pad + n]
    valid = seg_norm > 1e-6
    result = np.zeros(n, dtype=np.float32)
    result[valid] = seg_out[valid] / seg_norm[valid]
    return result


def prepare_playback_samples(
    samples: np.ndarray,
    sample_rate: int,
    *,
    speed: float = 1.0,
    low_hz: Optional[float] = None,
    high_hz: Optional[float] = None,
    max_output_sr: int = 48_000,
    min_output_sr: int = 8_000,
    normalize: bool = False,
) -> Tuple[np.ndarray, int]:
    """Prepare audio samples for reliable hardware playback.

    Supports:
    - Bandpass filtering in the native frequency domain.
    - Speed adjustment & ultrasonic time-expansion (e.g., 0.1x on 250 kHz USV
      recordings shifts 50 kHz calls cleanly into 5 kHz audible playback at 25 kHz).
    - Automatic anti-aliased resampling when native SR exceeds hardware limits.
    """
    y = _to_mono_float32(samples)
    sr = int(sample_rate)
    if y.size == 0 or sr <= 0:
        return np.empty(0, dtype=np.float32), max(min_output_sr, sr or 48_000)

    spd = max(0.05, min(8.0, float(speed or 1.0)))
    if low_hz is not None or high_hz is not None:
        y = bandpass_filter_fft(y, float(sr), low_hz=low_hz, high_hz=high_hz)

    # Time-expansion / pitch-scaled sample rate before hardware clamping.
    eff_sr = float(sr) * spd
    if min_output_sr <= eff_sr <= max_output_sr and abs(eff_sr - round(eff_sr)) < 1e-3:
        out = y
        out_sr = int(round(eff_sr))
    else:
        target_sr = int(min(max_output_sr, max(min_output_sr, min(sr, max_output_sr))))
        # Anti-alias before downsampling if effective rate exceeds target hardware rate.
        already_antialiased = False
        if eff_sr > float(target_sr):
            # Cutoff in native frequency domain corresponding to 0.45 * target_sr at playback.
            native_cutoff = (0.45 * float(target_sr)) / spd
            if native_cutoff < 0.49 * float(sr):
                y = bandpass_filter_fft(
                    y, float(sr), low_hz=None, high_hz=native_cutoff
                )
                already_antialiased = True
        n_out = max(1, int(round((float(y.shape[0]) / float(sr) / spd) * target_sr)))
        out = _resample_linear_float32(y, n_out, anti_alias=not already_antialiased)
        out_sr = target_sr

    if normalize and out.size > 0:
        peak = float(np.max(np.abs(out)))
        if peak > 1e-6:
            out = (out * np.float32(0.891 / peak)).astype(np.float32)

    return out, int(out_sr)


# ---------------------------------------------------------------------------
# Acoustic Metrics & Pitch Estimation
# ---------------------------------------------------------------------------


def _estimate_f0_autocorr(
    seg: np.ndarray,
    sr: float,
    *,
    fmin_hz: float = 50.0,
    fmax_hz: float = 4000.0,
    min_periodicity: float = 0.35,
) -> Optional[float]:
    """Normalized autocorrelation F0 estimate on the most energetic analysis frame."""
    n = int(seg.shape[0])
    if n < 64 or sr <= 0.0:
        return None
    f_lo = max(30.0, float(fmin_hz))
    f_hi = min(0.4 * sr, max(f_lo + 10.0, float(fmax_hz)))
    max_lag = int(math.floor(sr / f_lo))
    min_lag = max(2, int(math.ceil(sr / f_hi)))
    if min_lag >= max_lag:
        return None

    # Pick a frame up to 2048–8192 samples (at least 2.5 * max_lag when possible).
    win_len = min(n, max(2048, min(16_384, max_lag * 3)))
    if win_len <= max_lag + 2:
        return None

    if n > win_len:
        # Select highest-energy window so leading/trailing silence doesn't corrupt F0.
        step = max(1, (n - win_len) // 8)
        best_start = 0
        best_energy = -1.0
        for s0 in range(0, n - win_len + 1, step):
            chunk = seg[s0 : s0 + win_len]
            energy = float(np.dot(chunk, chunk))
            if energy > best_energy:
                best_energy = energy
                best_start = s0
        frame = seg[best_start : best_start + win_len].astype(np.float64)
    else:
        frame = seg[:win_len].astype(np.float64)

    frame = frame - float(np.mean(frame))
    energy = float(np.dot(frame, frame))
    if energy <= 1e-10:
        return None

    nfft = 1 << ((2 * win_len - 1).bit_length())
    spec = np.fft.rfft(frame, n=nfft)
    acf = np.fft.irfft(spec * np.conj(spec), n=nfft)[: max_lag + 1]
    if acf[0] <= 1e-12:
        return None
    acf_norm = acf / acf[0]

    search = acf_norm[min_lag : max_lag + 1]
    if search.size == 0:
        return None
    peak_rel = int(np.argmax(search))
    peak_val = float(search[peak_rel])
    if peak_val < min_periodicity:
        return None

    lag = float(min_lag + peak_rel)
    # Parabolic interpolation around the correlation peak.
    if 0 < peak_rel < search.size - 1:
        y0, y1, y2 = (
            float(search[peak_rel - 1]),
            float(search[peak_rel]),
            float(search[peak_rel + 1]),
        )
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if abs(delta) <= 1.0:
                lag += delta
    if lag <= 0.0:
        return None
    return float(sr / lag)


def _compute_welch_power_spectrum(
    seg: np.ndarray,
    sr: float,
    *,
    nfft: int = 2048,
    max_frames: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Welch-averaged one-sided power spectrum using pure NumPy."""
    n = int(seg.shape[0])
    if n < 8:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if n < nfft:
        eff_nfft = max(16, 1 << (n.bit_length() - 1)) if n >= 16 else n
        win = np.hanning(n).astype(np.float64)
        padded = np.zeros(eff_nfft, dtype=np.float64)
        if n <= eff_nfft:
            padded[:n] = seg.astype(np.float64) * win
        else:
            padded[:] = seg[:eff_nfft].astype(np.float64) * np.hanning(eff_nfft)
        spec = np.fft.rfft(padded, n=eff_nfft)
        power = (np.abs(spec) ** 2).astype(np.float64)
        freqs = np.fft.rfftfreq(eff_nfft, d=1.0 / sr)
        return freqs, power

    hop = max(nfft // 2, int(math.ceil((n - nfft) / float(max(1, max_frames - 1)))))
    starts = np.arange(0, n - nfft + 1, hop, dtype=np.intp)
    win = np.hanning(nfft).astype(np.float64)
    offsets = np.arange(nfft, dtype=np.intp)
    power_acc = np.zeros(nfft // 2 + 1, dtype=np.float64)
    batch_size = 64
    for b0 in range(0, starts.shape[0], batch_size):
        b1 = min(starts.shape[0], b0 + batch_size)
        idx = starts[b0:b1, None] + offsets[None, :]
        frames = seg[idx].astype(np.float64) * win[None, :]
        spec = np.fft.rfft(frames, n=nfft, axis=1)
        power_acc += np.sum(np.abs(spec) ** 2, axis=0)
    power_acc /= float(max(1, starts.shape[0]))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    return freqs, power_acc


def compute_acoustic_metrics(
    samples: np.ndarray,
    sample_rate: int,
    *,
    start_s: float = 0.0,
    end_s: Optional[float] = None,
    fmin_hz: Optional[float] = None,
    fmax_hz: Optional[float] = None,
    noise_floor_db: Optional[float] = None,
) -> Optional[AcousticMetrics]:
    """Compute time- and frequency-domain acoustic metrics for a clip or selection."""
    sr = int(sample_rate)
    if sr <= 0:
        return None
    mono = _to_mono_float32(samples)
    seg, actual_start, actual_end = _clamp_time_slice(mono, float(sr), start_s, end_s)
    n = int(seg.shape[0])
    if n == 0:
        return None

    dur = float(n) / float(sr)
    seg64 = seg.astype(np.float64, copy=False)
    dc_offset = float(np.mean(seg64))
    abs_seg = np.abs(seg64)
    peak = float(np.max(abs_seg))
    rms = float(np.sqrt(np.mean(np.square(seg64))))
    peak_dbfs = 20.0 * math.log10(peak) if peak > 1e-6 else _DB_FLOOR_SAFE
    rms_dbfs = 20.0 * math.log10(rms) if rms > 1e-6 else _DB_FLOOR_SAFE
    crest_factor_db = max(0.0, peak_dbfs - rms_dbfs) if rms > 1e-6 else 0.0
    clipping_ratio = float(np.mean(abs_seg >= 0.999))

    if n > 1:
        centered = seg64 - dc_offset
        signs = np.signbit(centered)
        crossings = int(np.count_nonzero(signs[1:] != signs[:-1]))
        zcr_hz = float(crossings) / max(dur, _EPS)
    else:
        zcr_hz = 0.0

    # Spectral features
    nfft = 2048 if sr <= 64_000 else 4096
    freqs, power = _compute_welch_power_spectrum(
        seg - np.float32(dc_offset), float(sr), nfft=nfft
    )
    nyquist = 0.5 * float(sr)
    lo = max(0.0, float(fmin_hz)) if fmin_hz is not None else 0.0
    hi = min(nyquist, float(fmax_hz)) if fmax_hz is not None else nyquist
    if freqs.size > 0:
        mask = (freqs >= lo) & (freqs <= hi)
        if not np.any(mask):
            mask = np.ones(freqs.shape[0], dtype=bool)
        f_sub = freqs[mask]
        p_sub = power[mask]
    else:
        f_sub = freqs
        p_sub = power

    total_power = float(np.sum(p_sub)) if p_sub.size > 0 else 0.0
    if total_power > _EPS and f_sub.size > 0:
        peak_idx = int(np.argmax(p_sub))
        dom_freq = float(f_sub[peak_idx])
        if 0 < peak_idx < p_sub.size - 1:
            y0 = math.log(max(float(p_sub[peak_idx - 1]), _EPS))
            y1 = math.log(max(float(p_sub[peak_idx]), _EPS))
            y2 = math.log(max(float(p_sub[peak_idx + 1]), _EPS))
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom
                if abs(delta) <= 1.0:
                    df = float(f_sub[1] - f_sub[0]) if f_sub.size > 1 else 0.0
                    dom_freq = max(lo, min(hi, dom_freq + delta * df))
        weights = p_sub / total_power
        centroid = float(np.sum(f_sub * weights))
        bandwidth = float(
            math.sqrt(max(0.0, float(np.sum(((f_sub - centroid) ** 2) * weights))))
        )
        cdf = np.cumsum(weights)
        roll_idx = int(np.searchsorted(cdf, 0.85))
        roll_idx = min(roll_idx, f_sub.size - 1)
        rolloff_85 = float(f_sub[roll_idx])
        geom_mean = math.exp(float(np.mean(np.log(np.maximum(p_sub, _EPS)))))
        arith_mean = max(float(np.mean(p_sub)), _EPS)
        flatness = max(0.0, min(1.0, geom_mean / arith_mean))
    else:
        dom_freq = 0.0
        centroid = 0.0
        bandwidth = 0.0
        rolloff_85 = 0.0
        flatness = 0.0

    # F0 estimation in a sensible vocal/harmonic range
    f0_lo = max(50.0, lo) if lo > 0.0 else 50.0
    f0_hi = min(hi, min(4000.0, 0.4 * float(sr)))
    f0_hz = (
        _estimate_f0_autocorr(seg, float(sr), fmin_hz=f0_lo, fmax_hz=f0_hi)
        if f0_hi > f0_lo + 10.0
        else None
    )

    # SNR estimate
    snr_db: Optional[float] = None
    if noise_floor_db is not None and math.isfinite(float(noise_floor_db)):
        snr_db = float(rms_dbfs) - float(noise_floor_db)
    elif n >= max(256, int(0.1 * sr)):
        # Self-estimate noise floor from 15th percentile of 20 ms frames.
        win_s = max(64, int(round(0.02 * sr)))
        n_win = n // win_s
        if n_win >= 8:
            framed = seg64[: n_win * win_s].reshape(n_win, win_s)
            frame_rms = np.sqrt(np.mean(np.square(framed), axis=1))
            frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-6))
            est_floor = float(np.percentile(frame_db, 15))
            snr_db = max(0.0, float(rms_dbfs) - est_floor)

    return AcousticMetrics(
        start_s=actual_start,
        end_s=actual_end,
        duration_s=dur,
        sample_rate=sr,
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
        crest_factor_db=crest_factor_db,
        dc_offset=dc_offset,
        clipping_ratio=clipping_ratio,
        zero_crossing_rate_hz=zcr_hz,
        dominant_freq_hz=dom_freq,
        spectral_centroid_hz=centroid,
        spectral_bandwidth_hz=bandwidth,
        spectral_rolloff_85_hz=rolloff_85,
        spectral_flatness=flatness,
        f0_hz=f0_hz,
        snr_db=snr_db,
    )


# ---------------------------------------------------------------------------
# Adaptive Band-Limited Sound / Vocalization Event Detection
# ---------------------------------------------------------------------------


def detect_acoustic_events(
    samples: np.ndarray,
    sample_rate: int,
    *,
    config: Optional[EventDetectionConfig] = None,
) -> List[AudioSegmentAnnotation]:
    """Detect vocalizations or acoustic bouts above an adaptive band-limited noise floor."""
    cfg = config or EventDetectionConfig()
    sr = int(sample_rate)
    mono = _to_mono_float32(samples)
    n = int(mono.shape[0])
    if sr <= 0 or n < 32:
        return []

    frame_len = max(32, int(round((float(cfg.frame_ms) / 1000.0) * sr)))
    if frame_len > n:
        frame_len = n
    # Round FFT size to power of 2 >= frame_len for fast band-limited energy.
    nfft = 1 << (frame_len - 1).bit_length()
    hop_len = max(1, int(round((float(cfg.hop_ms) / 1000.0) * sr)))
    # Bound total analysis frames for very long recordings (~100k frames max).
    max_analysis_frames = 120_000
    if n > frame_len:
        min_hop_for_cap = int(math.ceil((n - frame_len) / float(max_analysis_frames)))
        hop_len = max(hop_len, min_hop_for_cap)

    starts = np.arange(0, max(1, n - frame_len + 1), hop_len, dtype=np.intp)
    n_frames = int(starts.shape[0])
    if n_frames == 0:
        return []

    nyquist = 0.5 * float(sr)
    fmin = max(0.0, min(float(cfg.min_freq_hz), nyquist))
    fmax = (
        nyquist
        if cfg.max_freq_hz is None
        else max(fmin + 1.0, min(float(cfg.max_freq_hz), nyquist))
    )
    use_band_fft = fmin > 0.0 or fmax < nyquist * 0.999

    frame_db = np.empty(n_frames, dtype=np.float32)
    offsets = np.arange(frame_len, dtype=np.intp)

    if use_band_fft:
        win = np.hanning(frame_len).astype(np.float32)
        win_norm = float(np.sum(win * win)) * float(nfft)
        freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sr))
        fmask = (freqs >= fmin) & (freqs <= fmax)
        if not np.any(fmask):
            return []
        # Parseval scaling for one-sided rFFT energy inside selected band.
        bin_weights = np.full(freqs.shape[0], 2.0, dtype=np.float64)
        bin_weights[0] = 1.0
        if nfft % 2 == 0 and bin_weights.shape[0] > 1:
            bin_weights[-1] = 1.0
        sel_weights = bin_weights[fmask]

        batch_size = 512
        for b0 in range(0, n_frames, batch_size):
            b1 = min(n_frames, b0 + batch_size)
            idx = starts[b0:b1, None] + offsets[None, :]
            frames = mono[idx] * win[None, :]
            spec = np.fft.rfft(frames, n=nfft, axis=1)
            band_power = np.abs(spec[:, fmask]).astype(np.float64) ** 2
            mean_sq = np.sum(band_power * sel_weights[None, :], axis=1) / max(
                win_norm, _EPS
            )
            rms = np.sqrt(np.maximum(mean_sq, 1e-12))
            frame_db[b0:b1] = (20.0 * np.log10(np.maximum(rms, 1e-6))).astype(
                np.float32
            )
    else:
        batch_size = 1024
        for b0 in range(0, n_frames, batch_size):
            b1 = min(n_frames, b0 + batch_size)
            idx = starts[b0:b1, None] + offsets[None, :]
            frames = mono[idx].astype(np.float64)
            rms = np.sqrt(np.mean(np.square(frames), axis=1))
            frame_db[b0:b1] = (20.0 * np.log10(np.maximum(rms, 1e-6))).astype(
                np.float32
            )

    # Robust noise floor estimation: lower-quartile median prevents dense bouts
    # from inflating the baseline.
    sorted_db = np.sort(frame_db.astype(np.float64))
    q_end = max(1, int(math.ceil(sorted_db.size * 0.40)))
    lower_slice = sorted_db[:q_end]
    noise_floor = float(np.median(lower_slice))
    mad = float(np.median(np.abs(lower_slice - noise_floor))) * 1.4826
    # Guard against digital-silence recordings where noise_floor == -120 dBFS
    # so a small floor jitter doesn't trigger noise bursts.
    effective_floor = max(noise_floor, _DB_FLOOR_SAFE + 1.0)
    enter_thresh = effective_floor + max(float(cfg.threshold_db), 2.5 * mad)
    exit_thresh = effective_floor + max(
        1.0, float(cfg.threshold_db) - max(0.0, float(cfg.hysteresis_db))
    )
    if exit_thresh > enter_thresh:
        exit_thresh = enter_thresh

    # Hysteresis segmentation
    raw_spans: List[Tuple[int, int]] = []
    active = False
    seg_start = 0
    for idx_f in range(n_frames):
        val = float(frame_db[idx_f])
        if not active:
            if val >= enter_thresh:
                active = True
                seg_start = idx_f
        else:
            if val < exit_thresh:
                raw_spans.append((seg_start, idx_f))
                active = False
    if active:
        raw_spans.append((seg_start, n_frames))

    if not raw_spans:
        return []

    total_dur = float(n) / float(sr)
    time_spans: List[Tuple[float, float]] = []
    for f0_i, f1_i in raw_spans:
        t0 = float(starts[f0_i]) / float(sr)
        last_frame_idx = min(n_frames - 1, max(f0_i, f1_i - 1))
        t1 = min(total_dur, float(starts[last_frame_idx] + frame_len) / float(sr))
        if t1 > t0:
            time_spans.append((t0, t1))

    # Merge nearby spans
    merge_gap = max(0.0, float(cfg.merge_gap_s))
    merged: List[Tuple[float, float]] = []
    for t0, t1 in time_spans:
        if merged and (t0 - merged[-1][1]) <= merge_gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], t1))
        else:
            merged.append((t0, t1))

    # Duration filter
    min_dur = max(0.001, float(cfg.min_duration_s))
    max_dur = float(cfg.max_duration_s) if cfg.max_duration_s is not None else None
    filtered = [
        (t0, t1)
        for (t0, t1) in merged
        if (t1 - t0) >= min_dur and (max_dur is None or (t1 - t0) <= max_dur)
    ]
    if not filtered:
        return []

    # Score & compute metrics
    label_base = str(cfg.default_label or "vocalization").strip() or "vocalization"
    band_lo = fmin if use_band_fft else None
    band_hi = fmax if use_band_fft else None

    events: List[AudioSegmentAnnotation] = []
    for t0, t1 in filtered:
        metrics = compute_acoustic_metrics(
            mono,
            sr,
            start_s=t0,
            end_s=t1,
            fmin_hz=band_lo,
            fmax_hz=band_hi,
            noise_floor_db=noise_floor,
        )
        events.append(
            AudioSegmentAnnotation(
                start_s=t0,
                end_s=t1,
                label=label_base,
                notes="",
                source="detected",
                fmin_hz=band_lo,
                fmax_hz=band_hi,
                metrics=metrics,
            )
        )

    max_events = max(1, int(cfg.max_events))
    if len(events) > max_events:
        events.sort(
            key=lambda ev: (
                ev.metrics.snr_db
                if ev.metrics and ev.metrics.snr_db is not None
                else -999.0
            ),
            reverse=True,
        )
        events = events[:max_events]
        events.sort(key=lambda ev: (ev.start_s, ev.end_s))

    return events


# ---------------------------------------------------------------------------
# Cross-Correlation Audio Synchronization
# ---------------------------------------------------------------------------


def estimate_audio_offset_sec(
    ref_samples: np.ndarray,
    ref_sr: int,
    target_samples: np.ndarray,
    target_sr: int,
    *,
    max_lag_s: float = 10.0,
    envelope_hz: float = 200.0,
) -> Tuple[float, float]:
    """Estimate time offset ``offset_s`` such that ``target(t + offset_s) ≈ ref(t)``.

    Uses normalized FFT cross-correlation on RMS amplitude envelopes so it works
    reliably across different microphone sample rates and acoustic environments.
    Returns ``(offset_s, normalized_correlation)``.
    """
    ref = _to_mono_float32(ref_samples)
    tgt = _to_mono_float32(target_samples)
    if ref.size < 32 or tgt.size < 32 or ref_sr <= 0 or target_sr <= 0:
        return 0.0, 0.0

    env_hz = max(20.0, min(1000.0, float(envelope_hz)))

    def _rms_envelope(sig: np.ndarray, sr: int) -> Optional[np.ndarray]:
        n_bins = int(math.floor(float(sig.shape[0]) * env_hz / float(sr)))
        if n_bins < 4:
            return None
        # Compute exact RMS energy per uniform 1/env_hz second bin so different
        # sample rates (e.g. 44.1 kHz vs 48 kHz) share an exact common time base.
        sq = np.square(sig.astype(np.float64))
        cs = np.empty(sq.size + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(sq, out=cs[1:])
        samples_per_bin = float(sr) / env_hz
        edges = np.floor(
            np.arange(n_bins + 1, dtype=np.float64) * samples_per_bin
        ).astype(np.intp)
        edges = np.clip(edges, 0, sq.size)
        starts = edges[:-1]
        ends = np.minimum(np.maximum(edges[1:], starts + 1), sq.size)
        counts = np.maximum(1, ends - starts)
        env = np.sqrt(np.maximum(0.0, (cs[ends] - cs[starts]) / counts))
        env -= float(np.mean(env))
        std = float(np.std(env))
        if not math.isfinite(std) or std <= 1e-9:
            return None
        env /= std
        return env

    e_ref = _rms_envelope(ref, int(ref_sr))
    e_tgt = _rms_envelope(tgt, int(target_sr))
    if e_ref is None or e_tgt is None or e_ref.size < 4 or e_tgt.size < 4:
        return 0.0, 0.0

    n_corr = e_ref.size + e_tgt.size - 1
    nfft = 1 << (n_corr - 1).bit_length()
    # Cross-correlation: C[k] = sum_n e_tgt[n + k] * e_ref[n]
    f_tgt = np.fft.rfft(e_tgt, n=nfft)
    f_ref = np.fft.rfft(e_ref, n=nfft)
    xcorr = np.fft.irfft(f_tgt * np.conj(f_ref), n=nfft)

    req_lag_bins = int(round(abs(float(max_lag_s)) * env_hz))
    if req_lag_bins <= 0:
        return 0.0, 0.0

    # Clamp negative and positive lags independently to their valid linear
    # cross-correlation support so lags % nfft never aliases across regions.
    neg_lag_bins = min(req_lag_bins, e_ref.size - 1)
    pos_lag_bins = min(req_lag_bins, e_tgt.size - 1)
    lags = np.arange(-neg_lag_bins, pos_lag_bins + 1, dtype=np.intp)
    indices = lags % nfft
    vals = xcorr[indices] / float(min(e_ref.size, e_tgt.size))
    best_i = int(np.argmax(vals))
    best_raw = float(vals[best_i])
    if not math.isfinite(best_raw) or best_raw <= 0.0:
        return 0.0, 0.0
    best_lag = float(lags[best_i])
    best_score = float(max(-1.0, min(1.0, best_raw)))
    return best_lag / env_hz, best_score


# ---------------------------------------------------------------------------
# Atomic Export & Import Helpers
# ---------------------------------------------------------------------------


def export_segments_csv(
    segments: Sequence[AudioSegmentAnnotation],
    path: str | Path,
    *,
    fps: Optional[float] = None,
) -> Path:
    """Export audio segments and acoustic metrics to a scientific CSV table atomically."""
    out_path = Path(path)
    buf = io.StringIO()
    headers = [
        "segment_index",
        "label",
        "start_s",
        "end_s",
        "duration_s",
    ]
    if fps is not None and fps > 0:
        headers.extend(["start_frame", "end_frame"])
    headers.extend(
        [
            "source",
            "rms_dbfs",
            "peak_dbfs",
            "snr_db",
            "dominant_freq_hz",
            "spectral_centroid_hz",
            "spectral_bandwidth_hz",
            "spectral_rolloff_85_hz",
            "spectral_flatness",
            "f0_hz",
            "zero_crossing_rate_hz",
            "notes",
        ]
    )
    writer = csv.DictWriter(buf, fieldnames=headers)
    writer.writeheader()
    for idx, seg in enumerate(segments, start=1):
        m = seg.metrics
        row: Dict[str, Any] = {
            "segment_index": idx,
            "label": seg.label,
            "start_s": f"{seg.start_s:.6f}",
            "end_s": f"{seg.end_s:.6f}",
            "duration_s": f"{seg.duration_s:.6f}",
            "source": seg.source,
            "rms_dbfs": f"{m.rms_dbfs:.3f}" if m is not None else "",
            "peak_dbfs": f"{m.peak_dbfs:.3f}" if m is not None else "",
            "snr_db": f"{m.snr_db:.3f}"
            if (m is not None and m.snr_db is not None)
            else "",
            "dominant_freq_hz": f"{m.dominant_freq_hz:.2f}" if m is not None else "",
            "spectral_centroid_hz": f"{m.spectral_centroid_hz:.2f}"
            if m is not None
            else "",
            "spectral_bandwidth_hz": f"{m.spectral_bandwidth_hz:.2f}"
            if m is not None
            else "",
            "spectral_rolloff_85_hz": f"{m.spectral_rolloff_85_hz:.2f}"
            if m is not None
            else "",
            "spectral_flatness": f"{m.spectral_flatness:.5f}" if m is not None else "",
            "f0_hz": f"{m.f0_hz:.2f}"
            if (m is not None and m.f0_hz is not None)
            else "",
            "zero_crossing_rate_hz": f"{m.zero_crossing_rate_hz:.2f}"
            if m is not None
            else "",
            "notes": seg.notes,
        }
        if fps is not None and fps > 0:
            row["start_frame"] = int(round(seg.start_s * float(fps)))
            row["end_frame"] = int(round(seg.end_s * float(fps)))
        writer.writerow(row)
    atomic_write_text(out_path, buf.getvalue())
    return out_path


def export_segments_audacity_labels(
    segments: Sequence[AudioSegmentAnnotation],
    path: str | Path,
) -> Path:
    """Export segments in standard Audacity tab-separated label track format."""
    out_path = Path(path)
    lines = []
    for seg in segments:
        clean_label = (
            str(seg.label or "segment").replace("\t", " ").replace("\n", " ").strip()
        )
        lines.append(f"{seg.start_s:.6f}\t{seg.end_s:.6f}\t{clean_label}")
    content = "\n".join(lines) + ("\n" if lines else "")
    atomic_write_text(out_path, content)
    return out_path


def import_segments_audacity_labels(
    path: str | Path,
    *,
    duration_s: Optional[float] = None,
) -> List[AudioSegmentAnnotation]:
    """Parse Audacity tab-separated label tracks (ignores `\\` frequency lines cleanly)."""
    src = Path(path)
    text = src.read_text(encoding="utf-8", errors="replace")
    segments: List[AudioSegmentAnnotation] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("\\") or line.startswith("#"):
            continue
        parts = raw_line.split("\t")
        if len(parts) < 2:
            parts = line.split()
        if len(parts) < 2:
            continue
        try:
            start = float(parts[0].strip())
            end = float(parts[1].strip())
        except ValueError:
            continue
        label = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else "segment"
        if end < start:
            start, end = end, start
        start = max(0.0, start)
        if duration_s is not None and duration_s > 0.0:
            start = min(start, float(duration_s))
            end = min(end, float(duration_s))
        if end <= start:
            end = min(float(duration_s), start + 0.001) if duration_s else start + 0.001
        if end > start:
            segments.append(
                AudioSegmentAnnotation(
                    start_s=start,
                    end_s=end,
                    label=label,
                    source="imported",
                )
            )
    segments.sort(key=lambda s: (s.start_s, s.end_s))
    return segments


def export_analysis_json(
    summary: AudioAnalysisSummary,
    path: str | Path,
    *,
    fps: Optional[float] = None,
) -> Path:
    """Export full audio analysis report and segments to JSON atomically."""
    out_path = Path(path)
    atomic_write_json(out_path, summary.to_dict(fps=fps), trailing_newline=True)
    return out_path


def import_segments_json(
    path: str | Path,
    *,
    duration_s: Optional[float] = None,
) -> List[AudioSegmentAnnotation]:
    """Load segments from an Annolid audio analysis JSON report or list of segment dicts."""
    src = Path(path)
    payload = json.loads(src.read_text(encoding="utf-8"))
    raw_items = payload.get("segments", []) if isinstance(payload, dict) else payload
    if not isinstance(raw_items, list):
        return []
    segments: List[AudioSegmentAnnotation] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        try:
            start = float(item["start_s"])
            end = float(item["end_s"])
        except (KeyError, TypeError, ValueError):
            continue
        if end < start:
            start, end = end, start
        start = max(0.0, start)
        if duration_s is not None and duration_s > 0.0:
            start = min(start, float(duration_s))
            end = min(end, float(duration_s))
        if end <= start:
            continue
        segments.append(
            AudioSegmentAnnotation(
                start_s=start,
                end_s=end,
                label=str(item.get("label") or "segment"),
                notes=str(item.get("notes") or ""),
                source=str(item.get("source") or "imported"),
                fmin_hz=(
                    float(item["fmin_hz"]) if item.get("fmin_hz") is not None else None
                ),
                fmax_hz=(
                    float(item["fmax_hz"]) if item.get("fmax_hz") is not None else None
                ),
            )
        )
    segments.sort(key=lambda s: (s.start_s, s.end_s))
    return segments


def _sanitize_clip_token(text: str, fallback: str = "segment") -> str:
    cleaned = _FILENAME_SAFE_RE.sub("_", str(text or "").strip()).strip("._-")
    return cleaned[:48] or fallback


def export_segment_clips(
    samples: np.ndarray,
    sample_rate: int,
    segments: Sequence[AudioSegmentAnnotation],
    output_dir: str | Path,
    *,
    prefix: str = "audio",
    extension: str = ".wav",
) -> List[Path]:
    """Batch-export each segment as an individual audio file atomically."""
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"Invalid sample rate: {sample_rate}")
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ext = str(extension or ".wav").strip().lower()
    if not ext.startswith("."):
        ext = f".{ext}"
    safe_prefix = _sanitize_clip_token(prefix, fallback="audio")
    mono = _to_mono_float32(samples)
    written: List[Path] = []
    for idx, seg in enumerate(segments, start=1):
        i0 = max(0, min(int(round(seg.start_s * sr)), mono.shape[0]))
        i1 = max(i0, min(int(round(seg.end_s * sr)), mono.shape[0]))
        clip = mono[i0:i1]
        if clip.size == 0:
            continue
        safe_label = _sanitize_clip_token(seg.label, fallback="segment")
        fname = (
            f"{safe_prefix}_{idx:03d}_{safe_label}_"
            f"{int(round(seg.start_s * 1000))}_{int(round(seg.end_s * 1000))}{ext}"
        )
        dest = out_root / fname
        write_audio_file_atomic(dest, clip, sr)
        written.append(dest)
    return written


def format_frequency(hz: Optional[float]) -> str:
    """Format frequency neatly in Hz or kHz."""
    if hz is None or not math.isfinite(float(hz)):
        return "—"
    val = float(hz)
    if abs(val) >= 1000.0:
        return f"{val / 1000.0:.2f} kHz"
    return f"{val:.1f} Hz"


def format_time_short(seconds: float) -> str:
    """Format timestamp compactly for rulers and segment lists."""
    sec = max(0.0, float(seconds))
    if sec >= 3600.0:
        h = int(sec // 3600)
        rem = sec - h * 3600
        m = int(rem // 60)
        s = rem - m * 60
        return f"{h:d}:{m:02d}:{s:05.2f}"
    if sec >= 60.0:
        m = int(sec // 60)
        s = sec - m * 60
        return f"{m:d}:{s:05.2f}"
    return f"{sec:.3f}s"
