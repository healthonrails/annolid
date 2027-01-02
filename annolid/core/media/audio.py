from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from typing import List, Optional, Sequence, Tuple
import warnings
import wave

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_FFMPEG_AUDIO_TIMEOUT_SEC = 60.0
DEFAULT_FFPROBE_TIMEOUT_SEC = 5.0
_RESAMPLE_CHUNK_SAMPLES = 262_144
_IEEE_FLOAT_GUID = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_PCM_GUID = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"


class AudioLoadError(RuntimeError):
    pass


def _resolve_ffmpeg_binary() -> Optional[str]:
    """Resolve ffmpeg from FFMPEG_BINARY, PATH, or bundled imageio-ffmpeg."""
    env_bin = os.getenv("FFMPEG_BINARY", "").strip()
    if env_bin and env_bin not in {"auto-detect", "ffmpeg-imageio", "unset"}:
        if Path(env_bin).is_file():
            return env_bin
        found_env = shutil.which(env_bin)
        if found_env:
            return found_env

    found = shutil.which("ffmpeg")
    if found:
        return found

    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return str(exe)
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError):
        logger.debug("imageio_ffmpeg binary lookup failed", exc_info=True)

    try:
        from imageio.plugins.ffmpeg import get_exe  # type: ignore

        exe = get_exe()
        if exe and Path(exe).is_file():
            return str(exe)
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError):
        logger.debug("imageio ffmpeg plugin binary lookup failed", exc_info=True)

    return None


def _resolve_ffprobe_binary() -> Optional[str]:
    """Resolve ffprobe from PATH or adjacent to the resolved ffmpeg binary."""
    found = shutil.which("ffprobe")
    if found:
        return found
    ffmpeg = _resolve_ffmpeg_binary()
    if ffmpeg:
        ffmpeg_path = Path(ffmpeg)
        probe_name = (
            "ffprobe.exe" if ffmpeg_path.suffix.lower() == ".exe" else "ffprobe"
        )
        sibling = ffmpeg_path.with_name(probe_name)
        if sibling.is_file():
            return str(sibling)
    return None


def _probe_audio_stream_metadata(
    file_path: str,
    *,
    timeout: float = DEFAULT_FFPROBE_TIMEOUT_SEC,
) -> Tuple[Optional[int], Optional[int]]:
    """Best-effort ffprobe query returning ``(sample_rate, channels)``."""
    ffprobe = _resolve_ffprobe_binary()
    if not ffprobe:
        return None, None
    safe_path = str(Path(file_path).expanduser().resolve())
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=sample_rate,channels",
        "-of",
        "default=nw=1:nk=0",
        safe_path,
    ]
    run_kwargs: dict[str, object] = {
        "capture_output": True,
        "text": True,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        run_kwargs["creationflags"] = 0x08000000
    try:
        proc = subprocess.run(cmd, timeout=timeout, check=False, **run_kwargs)
    except (OSError, subprocess.SubprocessError):
        return None, None
    if proc.returncode != 0 or not proc.stdout:
        return None, None
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    sr: Optional[int] = None
    ch: Optional[int] = None
    positional_vals: List[int] = []
    for line in lines:
        if "=" in line:
            key, raw_val = line.split("=", 1)
            key_norm = key.strip().lower()
            try:
                parsed = int(float(raw_val.strip()))
            except ValueError:
                continue
            if parsed <= 0:
                continue
            if key_norm == "sample_rate":
                sr = parsed
            elif key_norm == "channels":
                ch = parsed
        else:
            try:
                parsed = int(float(line))
            except ValueError:
                continue
            if parsed > 0:
                positional_vals.append(parsed)
    if sr is None and len(positional_vals) >= 1:
        sr = positional_vals[0]
    if ch is None and len(positional_vals) >= 2:
        ch = positional_vals[1]
    return sr, ch


def _infer_channel_count(samples: np.ndarray) -> int:
    arr = np.asarray(samples)
    if arr.ndim != 2 or arr.size == 0:
        return 1
    if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
        return int(arr.shape[0])
    return int(arr.shape[1])


def _normalize_samples_for_write(samples: np.ndarray) -> Tuple[np.ndarray, int]:
    """Normalize 1D or 2D audio into finite float32 shaped ``(N,)`` or ``(N, C)``."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32), 1
    if arr.ndim == 2:
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.T
        channels = int(arr.shape[1])
        if channels == 1:
            arr = arr[:, 0]
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
        channels = 1
    else:
        channels = 1
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.ascontiguousarray(arr, dtype=np.float32), channels


def _load_audio_wav_native(
    file_path: str,
) -> Optional[Tuple[np.ndarray, int, int]]:
    """Decode uncompressed PCM (8/16/24/32-bit) or IEEE float WAV without external deps.

    Preserves the exact native sample rate (including ultrasonic 192–384 kHz files).
    Returns ``None`` if the file uses an unsupported/compressed WAV codec so callers
    can fall back to soundfile, librosa, or ffmpeg.
    """
    path = Path(file_path)
    if path.suffix.lower() != ".wav" or not path.is_file():
        return None

    try:
        file_size = path.stat().st_size
        with path.open("rb") as fh:
            header = fh.read(12)
            if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
                return None
            audio_format: Optional[int] = None
            channels = 0
            sample_rate = 0
            bits_per_sample = 0
            data_bytes: Optional[bytes] = None
            while True:
                chunk_hdr = fh.read(8)
                if len(chunk_hdr) < 8:
                    break
                chunk_id, chunk_size = struct.unpack("<4sI", chunk_hdr)
                remaining = max(0, file_size - fh.tell())
                if remaining <= 0:
                    break
                capped_size = min(int(chunk_size), remaining)
                if chunk_id == b"fmt ":
                    fmt_body = fh.read(capped_size)
                    if len(fmt_body) < 16:
                        return None
                    (
                        audio_format,
                        channels,
                        sample_rate,
                        _byte_rate,
                        _block_align,
                        bits_per_sample,
                    ) = struct.unpack("<HHIIHH", fmt_body[:16])
                    if audio_format == 0xFFFE and len(fmt_body) >= 40:
                        subformat = fmt_body[24:40]
                        if subformat == _PCM_GUID:
                            audio_format = 1
                        elif subformat == _IEEE_FLOAT_GUID:
                            audio_format = 3
                elif chunk_id == b"data":
                    data_bytes = fh.read(capped_size)
                else:
                    fh.seek(capped_size, os.SEEK_CUR)
                if chunk_size % 2 == 1 and fh.tell() < file_size:
                    fh.seek(1, os.SEEK_CUR)
    except OSError:
        return None

    if (
        audio_format not in (1, 3)
        or channels <= 0
        or sample_rate <= 0
        or not data_bytes
    ):
        return None

    bytes_per_sample = bits_per_sample // 8
    frame_stride = bytes_per_sample * channels
    if bytes_per_sample <= 0 or frame_stride <= 0:
        return None
    usable = (len(data_bytes) // frame_stride) * frame_stride
    if usable <= 0:
        return None
    view = memoryview(data_bytes)[:usable]

    if audio_format == 1:
        if bits_per_sample == 8:
            samples = (
                np.frombuffer(view, dtype=np.uint8).astype(np.float32)
                - np.float32(128.0)
            ) / np.float32(128.0)
        elif bits_per_sample == 16:
            samples = np.frombuffer(view, dtype="<i2").astype(np.float32) / np.float32(
                32768.0
            )
        elif bits_per_sample == 24:
            raw = np.frombuffer(view, dtype=np.uint8).reshape(-1, 3)
            vals = (
                raw[:, 0].astype(np.int32)
                | (raw[:, 1].astype(np.int32) << 8)
                | (raw[:, 2].astype(np.int32) << 16)
            )
            vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
            samples = vals.astype(np.float32) / np.float32(8388608.0)
        elif bits_per_sample == 32:
            samples = np.frombuffer(view, dtype="<i4").astype(np.float32) / np.float32(
                2147483648.0
            )
        else:
            return None
    elif audio_format == 3:
        if bits_per_sample == 32:
            samples = np.frombuffer(view, dtype="<f4").astype(np.float32, copy=True)
        elif bits_per_sample == 64:
            samples = np.frombuffer(view, dtype="<f8").astype(np.float32)
        else:
            return None
    else:
        return None

    if channels > 1:
        samples = samples.reshape(-1, channels)
        mono = _to_mono_float32(samples, channels=channels, channel_axis=1)
    else:
        mono = _to_mono_float32(samples, channels=1)
    return mono, int(sample_rate), int(channels)


def write_audio_file_atomic(
    save_path: str | Path, samples: np.ndarray, sample_rate: int
) -> None:
    """Atomically write mono/stereo float samples to WAV (stdlib) or FLAC/OGG (soundfile)."""
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"Invalid sample rate: {sample_rate}")
    arr, channels = _normalize_samples_for_write(samples)
    if arr.size == 0:
        raise ValueError("Cannot write empty audio buffer.")

    target = Path(save_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix.lower() or ".wav"

    existing_mode: Optional[int] = None
    try:
        if target.exists():
            existing_mode = target.stat().st_mode & 0o777
    except OSError:
        existing_mode = None

    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.stem}_", suffix=suffix
    )
    os.close(fd)
    try:
        sf = None
        if suffix != ".wav":
            try:
                import soundfile as sf  # type: ignore
            except Exception as exc:
                raise RuntimeError(
                    f"Saving '{suffix}' audio requires the optional 'soundfile' package."
                ) from exc

        if sf is not None:
            sf.write(tmp_name, arr, sr)
            try:
                with open(tmp_name, "rb+") as sync_fh:
                    os.fsync(sync_fh.fileno())
            except OSError:
                pass
        else:
            pcm16 = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
            with open(tmp_name, "wb") as fh:
                with wave.open(fh, "wb") as wf:
                    wf.setnchannels(channels)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(pcm16.tobytes())
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass

        if existing_mode is not None:
            try:
                os.chmod(tmp_name, existing_mode)
            except OSError:
                pass

        os.replace(tmp_name, str(target))
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _to_mono_float32(
    samples: np.ndarray,
    *,
    channels: Optional[int] = None,
    channel_axis: Optional[int] = None,
) -> np.ndarray:
    """Convert 1D or 2D multi-channel audio arrays into 1D float32 mono."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if arr.ndim == 2:
        if channel_axis is not None:
            axis = int(channel_axis)
            arr = np.mean(arr, axis=axis, dtype=np.float32)
        elif channels is not None and int(channels) > 0:
            ch = int(channels)
            if arr.shape[1] == ch and arr.shape[0] != ch:
                arr = np.mean(arr, axis=1, dtype=np.float32)
            elif arr.shape[0] == ch and arr.shape[1] != ch:
                arr = np.mean(arr, axis=0, dtype=np.float32)
            else:
                arr = np.mean(arr, axis=1, dtype=np.float32)
        elif arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            # Fallback heuristic for unknown 2D layout: (channels, N) vs (N, channels).
            arr = np.mean(arr, axis=0, dtype=np.float32)
        else:
            arr = np.mean(arr, axis=1, dtype=np.float32)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return arr


def _lowpass_antialias_float32(
    samples: np.ndarray,
    *,
    cutoff_norm: float,
    transition_norm: Optional[float] = None,
) -> np.ndarray:
    """Zero-phase raised-cosine FFT low-pass anti-aliasing filter (cutoff in cycles/sample)."""
    y = np.asarray(samples, dtype=np.float32)
    n = int(y.shape[0])
    hi = float(cutoff_norm)
    if n < 16 or hi <= 0.0 or hi >= 0.495:
        return y

    tw = (
        float(transition_norm)
        if transition_norm is not None and float(transition_norm) > 0.0
        else max(1e-4, min(0.5 - hi, 0.1 * hi))
    )
    hi_stop = min(0.5, hi + tw)

    def _build_lp_mask(freqs: np.ndarray) -> np.ndarray:
        mask = np.ones(freqs.shape[0], dtype=np.float32)
        mask[freqs >= hi_stop] = 0.0
        trans = (freqs > hi) & (freqs < hi_stop)
        if np.any(trans):
            x = (freqs[trans] - hi) / max(hi_stop - hi, 1e-12)
            mask[trans] = (0.5 + 0.5 * np.cos(math.pi * x)).astype(np.float32)
        return mask

    chunk_limit = 524_288
    if n <= chunk_limit:
        pad = min(n - 1, max(64, min(4096, n // 4)))
        y_pad = np.pad(y, (pad, pad), mode="reflect")
        nfft = 1 << (int(y_pad.shape[0]) + pad - 1).bit_length()
        freqs = np.fft.rfftfreq(nfft, d=1.0)
        mask = _build_lp_mask(freqs)
        filtered = np.fft.irfft(np.fft.rfft(y_pad, n=nfft) * mask, n=nfft).astype(
            np.float32
        )
        return filtered[pad : pad + n].copy()

    block = 65_536
    hop = block // 2
    nfft = block * 2
    win = np.hanning(block).astype(np.float32)
    freqs = np.fft.rfftfreq(nfft, d=1.0)
    mask = _build_lp_mask(freqs)
    pad = min(hop, n - 1)
    y_pad = np.pad(y, (pad, pad), mode="reflect")
    n_pad = int(y_pad.shape[0])
    out = np.zeros(n_pad + block, dtype=np.float32)
    norm = np.zeros(n_pad + block, dtype=np.float32)
    for start in range(0, n_pad, hop):
        end = min(n_pad, start + block)
        seg = np.zeros(block, dtype=np.float32)
        seg[: end - start] = y_pad[start:end]
        seg *= win
        filt = np.fft.irfft(np.fft.rfft(seg, n=nfft) * mask, n=nfft)[:block].astype(
            np.float32
        )
        out[start : start + block] += filt * win
        norm[start : start + block] += win * win
    seg_out = out[pad : pad + n]
    seg_norm = norm[pad : pad + n]
    valid = seg_norm > 1e-6
    result = np.zeros(n, dtype=np.float32)
    result[valid] = seg_out[valid] / seg_norm[valid]
    return result


def _resample_linear_float32(
    raw_seg: np.ndarray,
    n_out: int,
    *,
    anti_alias: bool = True,
) -> np.ndarray:
    """Chunked float32 linear resampling with automatic low-pass anti-aliasing on decimation."""
    n_src = int(raw_seg.shape[0])
    target = max(0, int(n_out))
    if n_src == 0 or target == 0:
        return np.empty(0, dtype=np.float32)
    if n_src == 1:
        return np.full(target, float(raw_seg[0]), dtype=np.float32)
    if target == 1:
        return np.asarray([raw_seg[0]], dtype=np.float32)

    src = np.asarray(raw_seg, dtype=np.float32)
    if anti_alias and target < n_src and n_src >= 16:
        ratio = float(target) / float(n_src)
        if ratio < 0.99:
            src = _lowpass_antialias_float32(
                src,
                cutoff_norm=0.45 * ratio,
                transition_norm=0.05 * ratio,
            )

    out = np.empty(target, dtype=np.float32)
    scale = float(n_src - 1) / float(target - 1)
    max_idx = n_src - 1
    for start in range(0, target, _RESAMPLE_CHUNK_SAMPLES):
        end = min(target, start + _RESAMPLE_CHUNK_SAMPLES)
        pos = np.arange(start, end, dtype=np.float64) * scale
        idx0 = np.floor(pos).astype(np.intp)
        idx1 = np.minimum(idx0 + 1, max_idx)
        frac = (pos - idx0).astype(np.float32)
        out[start:end] = src[idx0] * (np.float32(1.0) - frac) + src[idx1] * frac
    return out


def _load_audio_ffmpeg(
    file_path: str,
    *,
    sample_rate: int,
    channels: int = 1,
    timeout: Optional[float] = DEFAULT_FFMPEG_AUDIO_TIMEOUT_SEC,
) -> tuple[np.ndarray, int]:
    ffmpeg = _resolve_ffmpeg_binary()
    if not ffmpeg:
        raise AudioLoadError("ffmpeg was not found on PATH.")

    sr_int = int(sample_rate)
    if sr_int <= 0:
        raise AudioLoadError(f"Invalid target sample rate: {sample_rate}")
    safe_path = str(Path(file_path).expanduser().resolve())
    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        safe_path,
        "-vn",
        "-ac",
        str(int(channels)),
        "-ar",
        str(sr_int),
        "-f",
        "f32le",
        "pipe:1",
    ]
    popen_kwargs: dict[str, object] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = 0x08000000
    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    except OSError as exc:  # pragma: no cover
        raise AudioLoadError(f"Failed to spawn ffmpeg: {exc}") from exc

    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        proc.kill()
        out, err = proc.communicate()
        raise AudioLoadError("ffmpeg timed out while decoding audio.") from exc
    except BaseException:
        proc.kill()
        try:
            proc.communicate(timeout=1.0)
        except (OSError, subprocess.SubprocessError):
            pass
        raise

    if proc.returncode != 0:
        detail = (err or b"").decode("utf-8", errors="replace").strip()
        raise AudioLoadError(f"ffmpeg failed to decode audio: {detail}")

    usable_bytes = (len(out) // 4) * 4 if out else 0
    if usable_bytes <= 0:
        raise AudioLoadError("No audio samples were decoded from the file.")

    audio = np.frombuffer(memoryview(out)[:usable_bytes], dtype=np.float32).copy()
    if not np.isfinite(audio).all():
        audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    return audio, int(sample_rate)


@dataclass
class AudioBuffer:
    """Audio samples aligned to video frames (GUI-free).

    This class intentionally avoids playback concerns; playback is handled by
    `annolid.utils.audio_playback` and GUI widgets.
    """

    audio_data: np.ndarray
    sample_rate: int
    fps: float = 29.97
    playhead_sample: int = 0
    source_path: Optional[str] = None
    num_channels: int = 1
    native_sample_rate: Optional[int] = None

    @classmethod
    def from_file(
        cls,
        file_path: str,
        *,
        fps: float = 29.97,
        sample_rate: Optional[int] = None,
        ffmpeg_sample_rate: int = 48_000,
    ) -> "AudioBuffer":
        """Load audio from an audio/video file.

        Decode priority for non-video audio files:
        1. Zero-dependency native WAV reader (preserves ultrasonic sample rates).
        2. `soundfile` when installed (fast, preserves native sample rate for WAV/FLAC/OGG).
        3. `librosa` when installed.
        4. `ffmpeg` (with best-effort `ffprobe` native sample-rate preservation).

        Video containers decode directly through `ffmpeg`.
        """
        data: np.ndarray
        sr: int
        raw_fps = float(fps) if fps is not None else 29.97
        eff_fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 29.97
        suffix = Path(file_path).suffix.lower()

        # Video containers are best handled by ffmpeg to avoid librosa's
        # deprecated audioread fallback path.
        video_suffixes = {
            ".mp4",
            ".m4v",
            ".mov",
            ".avi",
            ".mkv",
            ".webm",
            ".wmv",
            ".flv",
            ".mpg",
            ".mpeg",
            ".ts",
            ".m2ts",
        }
        looks_like_video = suffix in video_suffixes

        def _finalize(
            raw_samples: np.ndarray,
            native_sr: int,
            channels: int,
            *,
            channel_axis: Optional[int] = None,
        ) -> "AudioBuffer":
            mono = _to_mono_float32(
                raw_samples, channels=channels, channel_axis=channel_axis
            )
            out_sr = int(native_sr)
            if (
                sample_rate is not None
                and int(sample_rate) > 0
                and int(sample_rate) != out_sr
            ):
                target_len = max(
                    1, int(round(mono.shape[0] * (float(sample_rate) / float(out_sr))))
                )
                mono = _resample_linear_float32(mono, target_len)
                out_sr = int(sample_rate)
            return cls(
                audio_data=mono,
                sample_rate=out_sr,
                fps=eff_fps,
                source_path=str(file_path),
                num_channels=max(1, int(channels)),
                native_sample_rate=int(native_sr),
            )

        if not looks_like_video:
            # 1. Zero-dependency native WAV reader (handles 8/16/24/32-bit PCM & IEEE float)
            if suffix == ".wav":
                wav_decoded = _load_audio_wav_native(file_path)
                if wav_decoded is not None:
                    wav_samples, wav_sr, wav_ch = wav_decoded
                    return _finalize(wav_samples, wav_sr, wav_ch)

            # 2. Fast soundfile path (FLAC/OGG/AIFF/non-standard WAV without librosa import)
            try:
                import soundfile as sf  # type: ignore
            except Exception:
                sf = None  # type: ignore
            if sf is not None:
                sf_errors: tuple[type[BaseException], ...] = (
                    OSError,
                    RuntimeError,
                    ValueError,
                    TypeError,
                    EOFError,
                )
                sf_err_cls = getattr(sf, "SoundFileError", None)
                if isinstance(sf_err_cls, type) and issubclass(sf_err_cls, Exception):
                    sf_errors = (*sf_errors, sf_err_cls)
                try:
                    sf_data, sf_sr = sf.read(
                        file_path, dtype="float32", always_2d=False
                    )
                    sf_arr = np.asarray(sf_data)
                    if sf_sr and int(sf_sr) > 0 and sf_arr.size > 0:
                        sf_ch = int(sf_arr.shape[1]) if sf_arr.ndim == 2 else 1
                        return _finalize(
                            sf_arr,
                            int(sf_sr),
                            sf_ch,
                            channel_axis=1 if sf_arr.ndim == 2 else None,
                        )
                except sf_errors:
                    logger.debug(
                        "soundfile decode failed for %s; trying next backend",
                        file_path,
                        exc_info=True,
                    )

            # 3. Librosa fallback (e.g. MP3/M4A if soundfile couldn't open)
            try:
                import librosa  # type: ignore
            except Exception:
                librosa = None  # type: ignore
            if librosa is not None:
                librosa_errors: list[type[BaseException]] = [
                    OSError,
                    RuntimeError,
                    ValueError,
                    TypeError,
                    ImportError,
                    EOFError,
                ]
                for candidate_err in (
                    getattr(librosa, "LibrosaError", None),
                    getattr(sf, "SoundFileError", None) if sf is not None else None,
                ):
                    if isinstance(candidate_err, type) and issubclass(
                        candidate_err, Exception
                    ):
                        librosa_errors.append(candidate_err)
                try:
                    import audioread.exceptions as audioread_exc  # type: ignore

                    for attr_name in ("DecodeError", "NoBackendError"):
                        err_cls = getattr(audioread_exc, attr_name, None)
                        if isinstance(err_cls, type) and issubclass(err_cls, Exception):
                            librosa_errors.append(err_cls)
                except ImportError:
                    pass
                try:
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            message=r".*librosa\.core\.audio\.__audioread_load.*",
                            category=FutureWarning,
                        )
                        data, sr = librosa.load(file_path, sr=None, mono=False)
                    lib_arr = np.asarray(data)
                    if sr and int(sr) > 0 and lib_arr.size > 0:
                        lib_ch = int(lib_arr.shape[0]) if lib_arr.ndim == 2 else 1
                        return _finalize(
                            lib_arr,
                            int(sr),
                            lib_ch,
                            channel_axis=0 if lib_arr.ndim == 2 else None,
                        )
                except tuple(librosa_errors):
                    logger.debug(
                        "librosa decode failed for %s; falling back to ffmpeg",
                        file_path,
                        exc_info=True,
                    )

        probed_sr, probed_ch = _probe_audio_stream_metadata(file_path)
        if sample_rate is None or int(sample_rate) <= 0:
            target_sr = (
                int(probed_sr)
                if probed_sr and probed_sr > 0
                else int(ffmpeg_sample_rate)
            )
        else:
            target_sr = int(sample_rate)

        data, sr = _load_audio_ffmpeg(file_path, sample_rate=target_sr, channels=1)
        return cls(
            audio_data=np.asarray(data, dtype=np.float32),
            sample_rate=int(sr),
            fps=eff_fps,
            source_path=str(file_path),
            num_channels=max(1, int(probed_ch or 1)),
            native_sample_rate=int(probed_sr or sr),
        )

    @property
    def duration_sec(self) -> float:
        if self.sample_rate <= 0 or self.audio_data.size == 0:
            return 0.0
        return float(self.audio_data.shape[0]) / float(self.sample_rate)

    def _valid_fps(self) -> Optional[float]:
        if self.fps is None:
            return None
        try:
            fps_val = float(self.fps)
        except (TypeError, ValueError):
            return None
        return fps_val if (math.isfinite(fps_val) and fps_val > 0.0) else None

    def frame_to_sample_index(self, frame_index: int) -> int:
        frame_index = max(int(frame_index), 0)
        fps_val = self._valid_fps()
        if self.sample_rate <= 0 or fps_val is None:
            return 0
        samples = int(round(frame_index / fps_val * self.sample_rate))
        return max(0, min(samples, int(self.audio_data.shape[0])))

    def time_to_frame_index(self, time_s: float) -> int:
        fps_val = self._valid_fps()
        if fps_val is None:
            return 0
        val = float(time_s)
        if not math.isfinite(val):
            return 0
        return max(0, int(round(max(0.0, val) * fps_val)))

    def frame_for_sample_index(self, sample_index: int) -> int:
        fps_val = self._valid_fps()
        if self.sample_rate <= 0 or fps_val is None:
            return 0
        sec = max(0, int(sample_index)) / float(self.sample_rate)
        return max(0, int(round(sec * fps_val)))

    def samples_for_frame(self, frame_index: int) -> np.ndarray:
        start = self.frame_to_sample_index(frame_index)
        fps_val = self._valid_fps()
        if self.sample_rate <= 0 or fps_val is None:
            return self.audio_data[:0]
        duration_sec = 1.0 / fps_val
        count = int(round(duration_sec * self.sample_rate))
        end = max(start, min(start + max(count, 0), int(self.audio_data.shape[0])))
        return self.audio_data[start:end]

    def set_playhead_frame(self, frame_index: int) -> None:
        self.playhead_sample = self.frame_to_sample_index(frame_index)

    def slice_from_playhead(self) -> np.ndarray:
        start = max(0, min(int(self.playhead_sample), int(self.audio_data.shape[0])))
        return self.audio_data[start:]

    def slice_seconds(self, start_sec: float, end_sec: float) -> np.ndarray:
        if self.sample_rate <= 0:
            return self.audio_data[:0]
        s_val = float(start_sec)
        e_val = float(end_sec)
        if not (math.isfinite(s_val) and math.isfinite(e_val)):
            return self.audio_data[:0]
        start = int(round(max(s_val, 0.0) * self.sample_rate))
        end = int(round(max(e_val, 0.0) * self.sample_rate))
        start = max(0, min(start, int(self.audio_data.shape[0])))
        end = max(start, min(end, int(self.audio_data.shape[0])))
        return self.audio_data[start:end]

    def seconds_for_frame(self, frame_index: int) -> Optional[float]:
        fps_val = self._valid_fps()
        if fps_val is None:
            return None
        return float(max(int(frame_index), 0)) / fps_val

    def frame_time_span(
        self, frame_index: int
    ) -> Tuple[Optional[float], Optional[float]]:
        fps_val = self._valid_fps()
        start = self.seconds_for_frame(frame_index)
        if start is None or fps_val is None:
            return None, None
        end = start + (1.0 / fps_val)
        return start, end

    def peak_dbfs(self) -> Optional[float]:
        """Compute full-buffer peak amplitude in dBFS."""
        if self.audio_data.size == 0:
            return None
        peak = float(np.max(np.abs(self.audio_data)))
        if peak <= 1e-6:
            return -120.0
        return 20.0 * math.log10(peak)

    def rms_dbfs(self) -> Optional[float]:
        """Compute full-buffer RMS level in dBFS."""
        if self.audio_data.size == 0:
            return None
        rms = float(np.sqrt(np.mean(np.square(self.audio_data, dtype=np.float64))))
        if rms <= 1e-6:
            return -120.0
        return 20.0 * math.log10(rms)

    def rms_dbfs_at_time(
        self, time_s: float, *, window_s: float = 0.05
    ) -> Optional[float]:
        """Compute instantaneous RMS level in dBFS around ``time_s``."""
        if self.sample_rate <= 0 or self.audio_data.size == 0:
            return None
        t_val = float(time_s)
        w_val = float(window_s)
        if not (math.isfinite(t_val) and math.isfinite(w_val)):
            return None
        total_dur = float(self.audio_data.shape[0]) / float(self.sample_rate)
        if t_val < 0.0 or t_val > total_dur:
            return None
        half = 0.5 * max(0.005, w_val)
        seg = self.slice_seconds(max(0.0, t_val - half), min(total_dur, t_val + half))
        if seg.size == 0:
            return None
        rms = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64))))
        if rms <= 1e-6:
            return -120.0
        return 20.0 * math.log10(rms)


@dataclass(frozen=True)
class AudioTrackMixSpec:
    """Configuration for a single camera/microphone track in a synchronized mix."""

    buffer: AudioBuffer
    offset_s: float = 0.0
    gain: float = 1.0
    muted: bool = False


def mix_synchronized_audio_buffers(
    tracks: Sequence[AudioTrackMixSpec],
    *,
    primary_start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
    target_sample_rate: int = 48_000,
    playback_speed: float = 1.0,
) -> Tuple[np.ndarray, int]:
    """Mix 1..N offset-aligned audio tracks into a single headroom-safe float32 buffer."""
    out_sr = max(8_000, int(target_sample_rate))
    raw_speed = float(playback_speed) if playback_speed is not None else 1.0
    if not math.isfinite(raw_speed) or raw_speed <= 0.0:
        raw_speed = 1.0
    speed = max(0.05, min(16.0, raw_speed))
    raw_dur = float(duration_sec) if duration_sec is not None else None
    max_out_samples = (
        max(0, int(round((raw_dur / speed) * out_sr)))
        if raw_dur is not None and math.isfinite(raw_dur) and raw_dur > 0.0
        else None
    )
    prim_start = float(primary_start_sec)
    if not math.isfinite(prim_start):
        prim_start = 0.0

    prepared: List[Tuple[int, np.ndarray]] = []
    total_len = 0

    for track in tracks:
        gain_val = float(track.gain)
        offset_val = float(track.offset_s)
        if (
            track.muted
            or not math.isfinite(gain_val)
            or gain_val <= 0.0
            or not math.isfinite(offset_val)
            or track.buffer is None
        ):
            continue
        buf = track.buffer
        src_sr = int(buf.sample_rate)
        if src_sr <= 0 or buf.audio_data.size == 0:
            continue

        cam_start_sec = prim_start + offset_val
        if cam_start_sec >= 0.0:
            s0 = int(round(cam_start_sec * src_sr))
            if s0 >= int(buf.audio_data.shape[0]):
                continue
            lead_out = 0
            raw_seg = _to_mono_float32(buf.audio_data[s0:])
        else:
            lead_out = int(round(((-cam_start_sec) / speed) * out_sr))
            if max_out_samples is not None and lead_out >= max_out_samples:
                continue
            raw_seg = _to_mono_float32(buf.audio_data)

        if max_out_samples is not None:
            rem_out = max(0, max_out_samples - lead_out)
            needed_src = int(math.ceil((rem_out / float(out_sr)) * speed * src_sr)) + 2
            raw_seg = raw_seg[:needed_src]

        n_src = int(raw_seg.shape[0])
        if n_src == 0:
            continue

        if src_sr == out_sr and abs(speed - 1.0) <= 1e-6:
            resampled = raw_seg
        else:
            n_out = max(1, int(round((n_src / float(src_sr) / speed) * out_sr)))
            resampled = _resample_linear_float32(raw_seg, n_out)

        if max_out_samples is not None:
            resampled = resampled[: max(0, max_out_samples - lead_out)]
        if resampled.size == 0:
            continue

        scaled = (
            resampled * np.float32(track.gain)
            if abs(float(track.gain) - 1.0) > 1e-6
            else resampled
        )
        end_idx = lead_out + int(scaled.shape[0])
        total_len = max(total_len, end_idx)
        prepared.append((lead_out, scaled))

    if not prepared or total_len <= 0:
        return np.empty(0, dtype=np.float32), out_sr

    mixed = np.zeros(total_len, dtype=np.float32)
    for lead_out, scaled in prepared:
        mixed[lead_out : lead_out + int(scaled.shape[0])] += scaled

    peak = float(np.max(np.abs(mixed)))
    if peak > 1.0:
        mixed = (mixed / np.float32(peak)).astype(np.float32)
    return mixed, out_sr
