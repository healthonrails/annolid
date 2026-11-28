from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import List, Optional, Sequence, Tuple
import warnings

import numpy as np

DEFAULT_FFMPEG_AUDIO_TIMEOUT_SEC = 60.0
_RESAMPLE_CHUNK_SAMPLES = 262_144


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
    except Exception:
        pass

    try:
        from imageio.plugins.ffmpeg import get_exe  # type: ignore

        exe = get_exe()
        if exe and Path(exe).is_file():
            return str(exe)
    except Exception:
        pass

    return None


def _to_mono_float32(samples: np.ndarray) -> np.ndarray:
    """Convert 1D or 2D multi-channel audio arrays into 1D float32 mono."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if arr.ndim == 2:
        # Handle both (N, channels) and librosa-style (channels, N).
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = np.mean(arr, axis=0, dtype=np.float32)
        else:
            arr = np.mean(arr, axis=1, dtype=np.float32)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return arr


def _resample_linear_float32(raw_seg: np.ndarray, n_out: int) -> np.ndarray:
    """Chunked float32 linear resampling avoiding huge float64 scratch arrays."""
    n_src = int(raw_seg.shape[0])
    target = max(0, int(n_out))
    if n_src == 0 or target == 0:
        return np.empty(0, dtype=np.float32)
    if n_src == 1:
        return np.full(target, float(raw_seg[0]), dtype=np.float32)
    if target == 1:
        return np.asarray([raw_seg[0]], dtype=np.float32)

    out = np.empty(target, dtype=np.float32)
    scale = float(n_src - 1) / float(target - 1)
    max_idx = n_src - 1
    for start in range(0, target, _RESAMPLE_CHUNK_SAMPLES):
        end = min(target, start + _RESAMPLE_CHUNK_SAMPLES)
        pos = np.arange(start, end, dtype=np.float64) * scale
        idx0 = np.floor(pos).astype(np.intp)
        idx1 = np.minimum(idx0 + 1, max_idx)
        frac = (pos - idx0).astype(np.float32)
        out[start:end] = raw_seg[idx0] * (np.float32(1.0) - frac) + raw_seg[idx1] * frac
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

    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        file_path,
        "-vn",
        "-ac",
        str(int(channels)),
        "-ar",
        str(int(sample_rate)),
        "-f",
        "f32le",
        "pipe:1",
    ]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as exc:  # pragma: no cover
        raise AudioLoadError(f"Failed to spawn ffmpeg: {exc}") from exc

    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        proc.kill()
        out, err = proc.communicate()
        raise AudioLoadError("ffmpeg timed out while decoding audio.") from exc

    if proc.returncode != 0:
        detail = (err or b"").decode("utf-8", errors="replace").strip()
        raise AudioLoadError(f"ffmpeg failed to decode audio: {detail}")

    usable_bytes = (len(out) // 4) * 4 if out else 0
    if usable_bytes <= 0:
        raise AudioLoadError("No audio samples were decoded from the file.")

    audio = np.frombuffer(memoryview(out)[:usable_bytes], dtype=np.float32)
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

        Prefers `librosa` when available, but falls back to decoding via `ffmpeg`
        (which is commonly available in Annolid environments) for video files or
        when librosa's backend cannot open the media.
        """
        data: np.ndarray
        sr: int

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
        looks_like_video = Path(file_path).suffix.lower() in video_suffixes

        try:
            import librosa  # type: ignore
        except Exception:
            librosa = None  # type: ignore

        if librosa is not None and not looks_like_video:
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=r".*librosa\.core\.audio\.__audioread_load.*",
                        category=FutureWarning,
                    )
                    data, sr = librosa.load(file_path, sr=sample_rate, mono=True)
                return cls(
                    audio_data=_to_mono_float32(np.asarray(data)),
                    sample_rate=int(sr),
                    fps=float(fps) if fps and fps > 0 else 29.97,
                )
            except Exception:
                # Fall back to ffmpeg below.
                pass

        target_sr = (
            int(sample_rate) if sample_rate is not None else int(ffmpeg_sample_rate)
        )
        data, sr = _load_audio_ffmpeg(file_path, sample_rate=target_sr, channels=1)
        return cls(
            audio_data=np.asarray(data),
            sample_rate=int(sr),
            fps=float(fps) if fps and fps > 0 else 29.97,
        )

    @property
    def duration_sec(self) -> float:
        if self.sample_rate <= 0 or self.audio_data.size == 0:
            return 0.0
        return float(self.audio_data.shape[0]) / float(self.sample_rate)

    def frame_to_sample_index(self, frame_index: int) -> int:
        frame_index = max(int(frame_index), 0)
        if self.sample_rate <= 0 or not self.fps or float(self.fps) <= 0.0:
            return 0
        samples = int(round(frame_index / float(self.fps) * self.sample_rate))
        return max(0, min(samples, int(self.audio_data.shape[0])))

    def samples_for_frame(self, frame_index: int) -> np.ndarray:
        start = self.frame_to_sample_index(frame_index)
        duration_sec = 1.0 / float(self.fps) if self.fps and self.fps > 0 else 0.0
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
        start = int(round(max(float(start_sec), 0.0) * self.sample_rate))
        end = int(round(max(float(end_sec), 0.0) * self.sample_rate))
        start = max(0, min(start, int(self.audio_data.shape[0])))
        end = max(start, min(end, int(self.audio_data.shape[0])))
        return self.audio_data[start:end]

    def seconds_for_frame(self, frame_index: int) -> Optional[float]:
        if not self.fps or self.fps <= 0:
            return None
        return float(max(int(frame_index), 0)) / float(self.fps)

    def frame_time_span(
        self, frame_index: int
    ) -> Tuple[Optional[float], Optional[float]]:
        start = self.seconds_for_frame(frame_index)
        if start is None or not self.fps or self.fps <= 0:
            return None, None
        end = start + (1.0 / float(self.fps))
        return start, end

    def rms_dbfs_at_time(
        self, time_s: float, *, window_s: float = 0.05
    ) -> Optional[float]:
        """Compute instantaneous RMS level in dBFS around ``time_s``."""
        if self.sample_rate <= 0 or self.audio_data.size == 0:
            return None
        total_dur = float(self.audio_data.shape[0]) / float(self.sample_rate)
        if time_s < 0.0 or time_s > total_dur:
            return None
        half = 0.5 * max(0.005, float(window_s))
        seg = self.slice_seconds(max(0.0, time_s - half), min(total_dur, time_s + half))
        if seg.size == 0:
            return None
        rms = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64))))
        if rms <= 1e-6:
            return -120.0
        return 20.0 * math.log10(min(1.0, rms))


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
    speed = max(0.05, min(16.0, float(playback_speed or 1.0)))
    max_out_samples = (
        max(0, int(round((float(duration_sec) / speed) * out_sr)))
        if duration_sec is not None and duration_sec > 0
        else None
    )

    prepared: List[Tuple[int, np.ndarray]] = []
    total_len = 0

    for track in tracks:
        if track.muted or track.gain <= 0.0 or track.buffer is None:
            continue
        buf = track.buffer
        src_sr = int(buf.sample_rate)
        if src_sr <= 0 or buf.audio_data.size == 0:
            continue

        cam_start_sec = float(primary_start_sec) + float(track.offset_s)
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
