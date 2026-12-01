"""GUI-free media helpers (video/audio)."""

from .audio import (
    AudioBuffer,
    AudioLoadError,
    AudioTrackMixSpec,
    mix_synchronized_audio_buffers,
    write_audio_file_atomic,
)
from .video import (
    CV2Video,
    PlaybackClock,
    compute_playback_interval_ms,
    get_keyframe_timestamps,
    get_video_fps,
)

__all__ = [
    "AudioBuffer",
    "AudioLoadError",
    "AudioTrackMixSpec",
    "CV2Video",
    "PlaybackClock",
    "compute_playback_interval_ms",
    "get_keyframe_timestamps",
    "get_video_fps",
    "mix_synchronized_audio_buffers",
    "write_audio_file_atomic",
]
