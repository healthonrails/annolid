"""Unit tests for core audio I/O, playback safety, and GUI-free audio analysis DSP."""

from __future__ import annotations

import builtins
import csv
import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from annolid.core.media import audio as core_audio
from annolid.core.media.audio import AudioBuffer, write_audio_file_atomic
from annolid.services.audio_analysis import (
    AudioAnalysisSummary,
    AudioSegmentAnnotation,
    EventDetectionConfig,
    SpectrogramConfig,
    bandpass_filter_fft,
    compute_acoustic_metrics,
    compute_spectrogram,
    detect_acoustic_events,
    downsample_waveform_bins,
    downsample_waveform_envelope,
    estimate_audio_offset_sec,
    export_analysis_json,
    export_segment_clips,
    export_segments_audacity_labels,
    export_segments_csv,
    import_segments_audacity_labels,
    import_segments_json,
    prepare_playback_samples,
)
from annolid.utils import audio_playback


def _write_pcm_wav(
    path: Path,
    samples: np.ndarray,
    sample_rate: int,
    *,
    sampwidth: int = 2,
    channels: int = 1,
) -> None:
    arr = np.asarray(samples, dtype=np.float64)
    if channels > 1 and arr.ndim == 1:
        arr = np.stack([arr] * channels, axis=1)
    flat = arr.reshape(-1)
    if sampwidth == 1:
        raw = np.clip(np.round(flat * 127.0 + 128.0), 0, 255).astype(np.uint8).tobytes()
    elif sampwidth == 2:
        raw = np.clip(np.round(flat * 32767.0), -32768, 32767).astype("<i2").tobytes()
    elif sampwidth == 3:
        ints = np.clip(np.round(flat * 8388607.0), -8388608, 8388607).astype(np.int32)
        b0 = (ints & 0xFF).astype(np.uint8)
        b1 = ((ints >> 8) & 0xFF).astype(np.uint8)
        b2 = ((ints >> 16) & 0xFF).astype(np.uint8)
        raw = np.stack([b0, b1, b2], axis=1).tobytes()
    elif sampwidth == 4:
        raw = (
            np.clip(np.round(flat * 2147483647.0), -2147483648, 2147483647)
            .astype("<i4")
            .tobytes()
        )
    else:
        raise ValueError(f"Unsupported sampwidth: {sampwidth}")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)


def _write_float32_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    arr = np.asarray(samples, dtype="<f4").reshape(-1)
    data = arr.tobytes()
    fmt_chunk = struct.pack(
        "<4sIHHIIHH", b"fmt ", 16, 3, 1, sample_rate, sample_rate * 4, 4, 32
    )
    data_chunk = struct.pack("<4sI", b"data", len(data)) + data
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE")
    path.write_bytes(riff + fmt_chunk + data_chunk)


# ---------------------------------------------------------------------------
# 1. Core Audio I/O: native WAV (8/16/24/32-bit + float32 + 250 kHz USV), atomic write
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sampwidth", [1, 2, 3, 4])
def test_native_wav_reader_handles_pcm_bit_depths_without_optional_deps(
    tmp_path: Path, monkeypatch, sampwidth: int
) -> None:
    sr = 250_000  # Ultrasonic USV sample rate!
    t = np.arange(5000, dtype=np.float64) / sr
    tone = 0.6 * np.sin(2.0 * np.pi * 55_000.0 * t)
    wav_path = tmp_path / f"usv_{sampwidth * 8}bit.wav"
    _write_pcm_wav(wav_path, tone, sr, sampwidth=sampwidth, channels=2)

    orig_import = builtins.__import__

    def _block_audio_extras(name, *args, **kwargs):
        if name in ("librosa", "soundfile"):
            raise ImportError(f"blocked {name}")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_audio_extras)
    monkeypatch.setattr(core_audio, "_resolve_ffmpeg_binary", lambda: None)

    buf = AudioBuffer.from_file(str(wav_path), fps=30.0)
    assert buf.sample_rate == 250_000
    assert buf.native_sample_rate == 250_000
    assert buf.num_channels == 2
    assert buf.audio_data.shape == (5000,)
    assert np.allclose(buf.audio_data, tone, atol=0.02 if sampwidth == 1 else 1e-3)
    assert buf.time_to_frame_index(1.0) == 30
    assert buf.frame_for_sample_index(250_000) == 30


def test_native_wav_reader_handles_ieee_float32_wav(tmp_path: Path) -> None:
    sr = 48_000
    sig = np.linspace(-0.75, 0.75, 2400, dtype=np.float32)
    wav_path = tmp_path / "float32.wav"
    _write_float32_wav(wav_path, sig, sr)

    decoded = core_audio._load_audio_wav_native(str(wav_path))
    assert decoded is not None
    samples, out_sr, ch = decoded
    assert out_sr == sr
    assert ch == 1
    assert np.allclose(samples, sig, atol=1e-6)


def test_write_audio_file_atomic_normalizes_channel_layout(tmp_path: Path) -> None:
    sr = 16_000
    stereo_c_n = np.stack(
        [np.full(400, 0.25, dtype=np.float32), np.full(400, -0.25, dtype=np.float32)],
        axis=0,
    )
    out = tmp_path / "stereo_out.wav"
    write_audio_file_atomic(out, stereo_c_n, sr)
    assert out.exists()
    with wave.open(str(out), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getframerate() == sr
        assert wf.getnframes() == 400


def test_audio_playback_applies_tail_fade_out_and_normalizes_channels_first(
    monkeypatch,
) -> None:
    created = {}

    class _CallbackStop(Exception):
        pass

    class _FakeOutputStream:
        def __init__(self, *, samplerate, channels, dtype, callback, finished_callback):
            self.samplerate = samplerate
            self.channels = channels
            self.callback = callback
            self.finished_callback = finished_callback
            created["stream"] = self

        def start(self):
            pass

        def stop(self):
            pass

        def close(self):
            pass

    fake_sd = SimpleNamespace(
        OutputStream=_FakeOutputStream,
        CallbackStop=_CallbackStop,
        query_devices=lambda: [{"max_output_channels": 2}],
        stop=lambda: None,
    )
    monkeypatch.setattr(audio_playback, "_linux_has_audio_device", lambda: True)
    monkeypatch.setattr(audio_playback, "sd", fake_sd)
    audio_playback.reset_audio_availability_cache()

    # Pass (2, 1000) channels-first stereo array; must normalize to 2 channels, not 1000!
    stereo = np.full((2, 1000), 0.8, dtype=np.float32)
    assert audio_playback.play_audio_buffer(stereo, 1000, blocking=False) is True
    stream = created["stream"]
    assert stream.channels == 2

    out = np.empty((1000, 2), dtype=np.float32)
    stream.callback(out, 1000, None, None)
    # 4 ms fade-in at start AND 4 ms fade-out at end
    assert float(out[0, 0]) == pytest.approx(0.0, abs=1e-6)
    assert float(out[500, 0]) == pytest.approx(0.8, abs=1e-5)
    assert float(out[-1, 0]) == pytest.approx(0.0, abs=1e-6)
    audio_playback.stop_audio_playback()


# ---------------------------------------------------------------------------
# 2. Alias-Free Spectrogram & Waveform Envelopes
# ---------------------------------------------------------------------------


def test_compute_spectrogram_long_recording_has_no_aliasing() -> None:
    """Regression test: long recordings must use strided STFT hop, never sample decimation."""
    sr = 48_000
    duration_s = 15.0  # 720,000 samples (>5600 default columns)
    t = np.arange(int(sr * duration_s), dtype=np.float64) / sr
    # Pure 10 kHz tone: old sample-decimation dropped Nyquist below 5 kHz and aliased it!
    sig = (0.5 * np.sin(2.0 * np.pi * 10_000.0 * t)).astype(np.float32)

    spec = compute_spectrogram(
        sig, sr, config=SpectrogramConfig(nfft=512, max_cols=400)
    )
    assert spec is not None
    assert spec.power_db.shape[1] <= 405
    assert spec.fmax_hz == pytest.approx(24_000.0, abs=200.0)

    # Mean spectrum across time should peak right at 10,000 Hz!
    mean_db = np.mean(spec.power_db, axis=1)
    peak_freq = float(spec.freqs_hz[int(np.argmax(mean_db))])
    assert peak_freq == pytest.approx(10_000.0, abs=150.0)


def test_downsample_waveform_bins_respects_max_bins_and_preserves_peaks() -> None:
    sig = np.zeros(200_050, dtype=np.float32)
    sig[12_345] = 0.92
    sig[199_999] = -0.87  # peak in final tail sample must not be dropped

    t, mins, maxs, rms = downsample_waveform_bins(sig, 48_000.0, max_bins=500)
    assert t.shape[0] <= 500
    assert float(np.max(maxs)) == pytest.approx(0.92)
    assert float(np.min(mins)) == pytest.approx(-0.87)
    assert float(np.max(rms)) > 0.0

    env_t, env_y = downsample_waveform_envelope(sig, 48_000.0, max_bins=500)
    assert env_t.shape == env_y.shape
    assert env_y.shape[0] <= 1000
    assert float(np.max(env_y)) == pytest.approx(0.92)
    assert float(np.min(env_y)) == pytest.approx(-0.87)


# ---------------------------------------------------------------------------
# 3. Bandpass Filter, Playback Preparation & Acoustic Metrics
# ---------------------------------------------------------------------------


def test_bandpass_filter_fft_isolates_target_band() -> None:
    sr = 48_000
    t = np.arange(sr, dtype=np.float64) / sr
    low_rumble = 0.6 * np.sin(2.0 * np.pi * 150.0 * t)
    target_call = 0.4 * np.sin(2.0 * np.pi * 4000.0 * t)
    high_hiss = 0.6 * np.sin(2.0 * np.pi * 15_000.0 * t)
    mixed = (low_rumble + target_call + high_hiss).astype(np.float32)

    filtered = bandpass_filter_fft(mixed, sr, low_hz=2000.0, high_hz=6000.0)
    metrics = compute_acoustic_metrics(filtered, sr)
    assert metrics is not None
    assert metrics.dominant_freq_hz == pytest.approx(4000.0, abs=30.0)
    # RMS should match the 0.4-amp sine (~0.283 RMS) closely, not the full mixture (~0.65)
    rms = float(np.sqrt(np.mean(filtered.astype(np.float64) ** 2)))
    assert rms == pytest.approx(0.4 / math.sqrt(2.0), abs=0.03)


def test_prepare_playback_samples_usv_time_expansion_and_hardware_clamping() -> None:
    sr = 250_000
    t = np.arange(25_000, dtype=np.float64) / sr  # 0.1 s ultrasonic clip
    usv = (0.5 * np.sin(2.0 * np.pi * 50_000.0 * t)).astype(np.float32)

    # 0.1x time expansion: 250 kHz * 0.1 = 25 kHz playback rate (exact, audible at 5 kHz!)
    exp_audio, exp_sr = prepare_playback_samples(usv, sr, speed=0.1)
    assert exp_sr == 25_000
    assert exp_audio.shape[0] == usv.shape[0]
    exp_metrics = compute_acoustic_metrics(exp_audio, exp_sr)
    assert exp_metrics is not None
    assert exp_metrics.dominant_freq_hz == pytest.approx(5_000.0, abs=60.0)

    # 1.0x on 250 kHz clamps playback SR to <= 48 kHz safely for consumer audio hardware.
    clamped_audio, clamped_sr = prepare_playback_samples(
        usv, sr, speed=1.0, max_output_sr=48_000, normalize=True
    )
    assert clamped_sr == 48_000
    assert clamped_audio.shape[0] == pytest.approx(4_800, abs=5)


def test_compute_acoustic_metrics_tone_vs_noise() -> None:
    sr = 48_000
    t = np.arange(sr, dtype=np.float64) / sr
    tone = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    m_tone = compute_acoustic_metrics(tone, sr)
    assert m_tone is not None
    assert m_tone.dominant_freq_hz == pytest.approx(440.0, abs=5.0)
    assert m_tone.f0_hz is not None
    assert m_tone.f0_hz == pytest.approx(440.0, abs=5.0)
    assert m_tone.spectral_centroid_hz == pytest.approx(440.0, abs=25.0)
    assert m_tone.peak_dbfs == pytest.approx(20.0 * math.log10(0.5), abs=0.15)
    assert m_tone.rms_dbfs == pytest.approx(
        20.0 * math.log10(0.5 / math.sqrt(2.0)), abs=0.15
    )
    assert m_tone.spectral_flatness < 0.05
    assert m_tone.clipping_ratio == 0.0

    rng = np.random.default_rng(42)
    noise = (0.2 * rng.standard_normal(sr)).astype(np.float32)
    m_noise = compute_acoustic_metrics(noise, sr)
    assert m_noise is not None
    assert m_noise.spectral_flatness > 0.45


# ---------------------------------------------------------------------------
# 4. Event / Vocalization Detection & Cross-Correlation Offset
# ---------------------------------------------------------------------------


def test_detect_acoustic_events_finds_bandlimited_bouts_and_ignores_rumble() -> None:
    sr = 48_000
    dur = 3.0
    n = int(sr * dur)
    rng = np.random.default_rng(7)
    t = np.arange(n, dtype=np.float64) / sr

    # Low background noise + continuous strong 80 Hz cage rumble
    sig = 0.005 * rng.standard_normal(n) + 0.35 * np.sin(2.0 * np.pi * 80.0 * t)
    expected = [(0.40, 0.65), (1.30, 1.55), (2.20, 2.50)]
    for s0, s1 in expected:
        i0, i1 = int(s0 * sr), int(s1 * sr)
        sig[i0:i1] += 0.25 * np.sin(2.0 * np.pi * 4500.0 * t[i0:i1])

    events = detect_acoustic_events(
        sig.astype(np.float32),
        sr,
        config=EventDetectionConfig(
            min_freq_hz=2000.0,
            max_freq_hz=8000.0,
            threshold_db=12.0,
            min_duration_s=0.05,
            merge_gap_s=0.05,
            default_label="call",
        ),
    )
    assert len(events) == 3
    for ev, (exp_s0, exp_s1) in zip(events, expected):
        assert ev.label == "call"
        assert ev.source == "detected"
        assert ev.start_s == pytest.approx(exp_s0, abs=0.03)
        assert ev.end_s == pytest.approx(exp_s1, abs=0.03)
        assert ev.metrics is not None
        assert ev.metrics.dominant_freq_hz == pytest.approx(4500.0, abs=100.0)
        assert ev.metrics.snr_db is not None and ev.metrics.snr_db > 15.0


def test_detect_acoustic_events_ultrasonic_usv_band() -> None:
    sr = 250_000
    n = int(sr * 1.0)
    rng = np.random.default_rng(123)
    t = np.arange(n, dtype=np.float64) / sr
    sig = 0.004 * rng.standard_normal(n)
    i0, i1 = int(0.30 * sr), int(0.42 * sr)
    sig[i0:i1] += 0.25 * np.sin(2.0 * np.pi * 62_000.0 * t[i0:i1])

    events = detect_acoustic_events(
        sig.astype(np.float32),
        sr,
        config=EventDetectionConfig(
            min_freq_hz=20_000.0,
            max_freq_hz=120_000.0,
            threshold_db=12.0,
            min_duration_s=0.02,
            default_label="USV",
        ),
    )
    assert len(events) == 1
    assert events[0].label == "USV"
    assert events[0].metrics is not None
    assert events[0].metrics.dominant_freq_hz == pytest.approx(62_000.0, abs=300.0)


def test_estimate_audio_offset_sec_recovers_positive_and_negative_lag() -> None:
    sr_ref = 48_000
    sr_tgt = 16_000
    dur = 4.0
    t_ref = np.arange(int(sr_ref * dur), dtype=np.float64) / sr_ref
    t_tgt = np.arange(int(sr_tgt * dur), dtype=np.float64) / sr_tgt

    def _burst_train(t_arr: np.ndarray, shift_s: float) -> np.ndarray:
        out = np.zeros_like(t_arr)
        for center in (0.8, 1.5, 2.3):
            env = np.exp(-0.5 * ((t_arr - (center + shift_s)) / 0.02) ** 2)
            out += env * np.sin(2.0 * np.pi * 1000.0 * t_arr)
        return out.astype(np.float32)

    ref = _burst_train(t_ref, 0.0)
    # Target occurs 0.35s later -> target(t + 0.35) ≈ ref(t)
    tgt_pos = _burst_train(t_tgt, 0.35)
    off_pos, score_pos = estimate_audio_offset_sec(
        ref, sr_ref, tgt_pos, sr_tgt, max_lag_s=2.0
    )
    assert off_pos == pytest.approx(0.35, abs=0.02)
    assert score_pos > 0.7

    # Target occurs 0.25s earlier -> target(t - 0.25) ≈ ref(t)
    tgt_neg = _burst_train(t_tgt, -0.25)
    off_neg, score_neg = estimate_audio_offset_sec(
        ref, sr_ref, tgt_neg, sr_tgt, max_lag_s=2.0
    )
    assert off_neg == pytest.approx(-0.25, abs=0.02)
    assert score_neg > 0.7


# ---------------------------------------------------------------------------
# 5. Atomic Exports & Imports (CSV, Audacity, JSON, Batch WAV)
# ---------------------------------------------------------------------------


def test_segment_exports_and_imports_roundtrip_and_sanitize_filenames(
    tmp_path: Path,
) -> None:
    sr = 16_000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    samples = (0.4 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
    m1 = compute_acoustic_metrics(samples, sr, start_s=0.2, end_s=0.7)
    m2 = compute_acoustic_metrics(samples, sr, start_s=1.0, end_s=1.5)
    segs = [
        AudioSegmentAnnotation(
            start_s=0.2, end_s=0.7, label="../../evil/call", notes="n1", metrics=m1
        ),
        AudioSegmentAnnotation(
            start_s=1.0, end_s=1.5, label="squeak", source="detected", metrics=m2
        ),
    ]

    # CSV export with FPS frame columns
    csv_path = export_segments_csv(segs, tmp_path / "segs.csv", fps=30.0)
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["start_frame"] == "6"
    assert rows[0]["end_frame"] == "21"
    assert float(rows[0]["dominant_freq_hz"]) == pytest.approx(880.0, abs=15.0)

    # Audacity label track round-trip (plus ignoring spectral `\` line)
    aud_path = export_segments_audacity_labels(segs, tmp_path / "labels.txt")
    aud_path.write_text(
        aud_path.read_text(encoding="utf-8") + "\\\t20000.0\t60000.0\n",
        encoding="utf-8",
    )
    imported_aud = import_segments_audacity_labels(aud_path, duration_s=2.0)
    assert len(imported_aud) == 2
    assert imported_aud[1].label == "squeak"
    assert imported_aud[1].start_s == pytest.approx(1.0, abs=1e-4)

    # JSON export & import round-trip
    summary = AudioAnalysisSummary(
        source_path="clip.wav",
        sample_rate=sr,
        duration_s=2.0,
        num_samples=samples.shape[0],
        overall_metrics=m1,
        segments=tuple(segs),
    )
    json_path = export_analysis_json(summary, tmp_path / "report.json", fps=30.0)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["segment_count"] == 2
    imported_json = import_segments_json(json_path, duration_s=2.0)
    assert len(imported_json) == 2
    assert imported_json[0].notes == "n1"

    # Batch clip export sanitizes path traversal inside labels
    clips_dir = tmp_path / "clips"
    written = export_segment_clips(samples, sr, segs, clips_dir, prefix="trial")
    assert len(written) == 2
    for clip_file in written:
        assert clip_file.parent.resolve() == clips_dir.resolve()
        assert clip_file.exists()
        with wave.open(str(clip_file), "rb") as wf:
            assert wf.getframerate() == sr
            assert wf.getnframes() == 8000
