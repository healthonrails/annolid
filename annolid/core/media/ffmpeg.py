"""Shared FFmpeg executable discovery and subprocess termination utilities."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Optional

logger = logging.getLogger(__name__)

_SENTINEL_FFMPEG_VALUES = frozenset({"auto-detect", "ffmpeg-imageio", "unset"})


def resolve_ffmpeg_binary(
    *,
    env_var: str = "FFMPEG_BINARY",
    allow_imageio_fallback: bool = True,
) -> Optional[str]:
    """Locate an FFmpeg executable from env override, PATH, or ``imageio_ffmpeg``.

    Resolution order:
    1. ``env_var`` (default ``FFMPEG_BINARY``) unless unset or a sentinel value
       (``"auto-detect"``, ``"ffmpeg-imageio"``, ``"unset"``). Checked via
       ``shutil.which`` and direct existing file path.
    2. System ``ffmpeg`` via ``shutil.which("ffmpeg")`` (preferred over bundled
       helpers for NVENC/VideoToolbox/libx264 support).
    3. Bundled ``imageio_ffmpeg.get_ffmpeg_exe()`` when ``allow_imageio_fallback``
       is True.
    """
    env_bin = os.environ.get(env_var, "").strip()
    if env_bin and env_bin not in _SENTINEL_FFMPEG_VALUES:
        if Path(env_bin).is_file():
            return env_bin
        found = shutil.which(env_bin)
        if found:
            return found

    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    if allow_imageio_fallback:
        try:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
            if exe and Path(exe).is_file():
                return str(exe)
        except (ImportError, OSError, RuntimeError, TypeError, ValueError):
            logger.debug("imageio_ffmpeg fallback unavailable", exc_info=True)

    return None


def terminate_process_safely(proc: Any, *, timeout: float = 1.5) -> None:
    """Gracefully terminate a subprocess, escalating to ``kill()`` on timeout."""
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            pass
    except OSError:
        pass


__all__ = [
    "resolve_ffmpeg_binary",
    "terminate_process_safely",
]
