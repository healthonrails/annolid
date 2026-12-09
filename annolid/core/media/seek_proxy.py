from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from annolid.core.media.ffmpeg import (
    resolve_ffmpeg_binary,
    terminate_process_safely,
)
from annolid.core.media.video import inspect_mp4_keyframe_index
from annolid.utils.logger import logger

_DEFAULT_PROXY_GOP = 30
_MIN_SPARSE_GOP_FOR_PROXY = 300
_MIN_FRAMES_FOR_PROXY = 600
_MAX_VERIFIED_PROXY_GOP = 60
_DEFAULT_CACHE_MAX_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
_MIN_CACHE_MAX_BYTES = 256 * 1024 * 1024  # 256 MiB
_MIN_FREE_DISK_BYTES = 512 * 1024 * 1024  # 512 MiB
_STALE_TMP_AGE_SEC = 2 * 3600  # 2 hours
_POLL_INTERVAL_SEC = 0.15
_HW_ENCODER_STALL_TIMEOUT_SEC = 30.0
_SW_ENCODER_STALL_TIMEOUT_SEC = 90.0
_MAX_STDERR_BYTES = 64 * 1024
_MAX_FRAME_ALIGNMENT_MAD = 12.0
_STEM_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_TMP_PROXY_RE = re.compile(r"\.tmp\.\d+\.\d+\.mp4$")
_HARDWARE_ENCODERS = frozenset({"h264_nvenc", "h264_videotoolbox"})
_PASSTHROUGH_SYNC_ARGS_CACHE: dict[str, tuple[str, ...]] = {}
_PASSTHROUGH_SYNC_ARGS_LOCK = threading.Lock()


@dataclass(frozen=True)
class SeekProxyBuildResult:
    """Outcome of building or reusing a local seek-indexed video proxy."""

    proxy_path: Optional[Path]
    from_cache: bool
    encoder: Optional[str] = None
    elapsed_sec: float = 0.0
    cancelled: bool = False
    reason: Optional[str] = None


def is_seek_proxy_enabled() -> bool:
    """Return True unless disabled via ``ANNOLID_SPARSE_KEYFRAME_SEEK_PROXY``."""
    raw = os.environ.get("ANNOLID_SPARSE_KEYFRAME_SEEK_PROXY", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def is_seek_proxy_lossless_enabled() -> bool:
    """Return True when bit-exact lossless H.264 seek proxies are requested."""
    raw = os.environ.get("ANNOLID_SEEK_PROXY_LOSSLESS", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def should_build_seek_proxy(
    *,
    keyframe_stats: dict[str, object] | None,
    total_frames: int,
) -> bool:
    """Return True when a CFR video has sparse keyframes worth indexing."""
    if not is_seek_proxy_enabled():
        return False
    if int(total_frames or 0) < _MIN_FRAMES_FOR_PROXY:
        return False
    if not isinstance(keyframe_stats, dict):
        return False
    if not bool(keyframe_stats.get("is_cfr")):
        return False
    if not bool(keyframe_stats.get("is_sparse")):
        return False
    max_gop = keyframe_stats.get("max_gop")
    try:
        return max_gop is not None and int(max_gop) >= _MIN_SPARSE_GOP_FOR_PROXY
    except (TypeError, ValueError):
        return False


def resolve_seek_proxy_cache_dir() -> Path:
    """Return the local directory used for disposable seek-indexed video proxies."""
    override = os.environ.get("ANNOLID_SEEK_PROXY_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            return Path(local_app) / "annolid" / "seek_proxies"
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        return Path(xdg_cache).expanduser() / "annolid" / "seek_proxies"
    return Path.home() / ".cache" / "annolid" / "seek_proxies"


def _resolve_cache_max_bytes() -> int:
    raw = os.environ.get("ANNOLID_SEEK_PROXY_MAX_MB", "").strip()
    if not raw:
        return _DEFAULT_CACHE_MAX_BYTES
    try:
        mb = float(raw)
    except ValueError:
        return _DEFAULT_CACHE_MAX_BYTES
    if mb <= 0:
        return _DEFAULT_CACHE_MAX_BYTES
    return max(_MIN_CACHE_MAX_BYTES, int(mb * 1024 * 1024))


def _sanitize_stem(stem: str) -> str:
    cleaned = _STEM_SAFE_RE.sub("_", str(stem or "video")).strip("._-")
    if not cleaned:
        cleaned = "video"
    return cleaned[:48]


def seek_proxy_cache_path(
    video_path: str | Path,
    *,
    gop: int = _DEFAULT_PROXY_GOP,
    lossless: Optional[bool] = None,
    cache_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Compute the deterministic cache path keyed on resolved path, size, and mtime."""
    source = Path(video_path).expanduser()
    try:
        resolved = source.resolve()
        st = resolved.stat()
    except OSError:
        return None
    use_lossless = (
        is_seek_proxy_lossless_enabled() if lossless is None else bool(lossless)
    )
    quality_tag = "lossless" if use_lossless else "crf16"
    mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
    key_input = f"{resolved}|{int(st.st_size)}|{mtime_ns}|g{int(gop)}|{quality_tag}|v2"
    digest = hashlib.sha256(key_input.encode("utf-8")).hexdigest()[:24]
    target_dir = cache_dir if cache_dir is not None else resolve_seek_proxy_cache_dir()
    return target_dir / f"{_sanitize_stem(resolved.stem)}_{digest}.mp4"


def _frames_visually_aligned(
    source_frame: np.ndarray,
    proxy_frame: np.ndarray,
    *,
    max_mad: float = _MAX_FRAME_ALIGNMENT_MAD,
) -> bool:
    if source_frame is None or proxy_frame is None:
        return False
    if source_frame.shape != proxy_frame.shape:
        return False
    diff = np.abs(
        source_frame.astype(np.float32, copy=False)
        - proxy_frame.astype(np.float32, copy=False)
    )
    return float(np.mean(diff)) <= float(max_mad)


def verify_seek_proxy(
    proxy_path: str | Path,
    *,
    expected_frames: int,
    expected_width: Optional[int] = None,
    expected_height: Optional[int] = None,
    max_allowed_gop: int = _MAX_VERIFIED_PROXY_GOP,
    source_path: Optional[str | Path] = None,
) -> bool:
    """Verify a seek proxy matches source frame count/dimensions, tail, and alignment."""
    path = Path(proxy_path)
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
    except OSError:
        return False

    info = inspect_mp4_keyframe_index(path)
    if info is None or not info.is_cfr:
        return False
    if info.max_gop is None or int(info.max_gop) > int(max_allowed_gop):
        return False

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False
    proxy_head_frames: list[np.ndarray] = []
    try:
        frame_count = int(round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)))
        width = int(round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)))
        height = int(round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)))

        if int(expected_frames) > 0 and frame_count != int(expected_frames):
            return False
        if expected_width and width != int(expected_width):
            return False
        if expected_height and height != int(expected_height):
            return False

        # Verify leading frames decode cleanly.
        samples_to_read = min(2, max(1, frame_count))
        for _ in range(samples_to_read):
            ok, frame = cap.read()
            if not ok or frame is None:
                return False
            proxy_head_frames.append(frame)

        # Verify tail frame is seekable and readable (catches truncated writes).
        if frame_count >= 3:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
            ok_tail, tail_frame = cap.read()
            if not ok_tail or tail_frame is None:
                return False
    finally:
        cap.release()

    # When source_path is supplied (on fresh builds), compare frames 0..1 (<3ms)
    # to catch off-by-1 B-frame shifts or corrupt hardware-encoder output.
    if source_path is not None and proxy_head_frames:
        src_cap = cv2.VideoCapture(str(source_path))
        if not src_cap.isOpened():
            return False
        try:
            for proxy_frame in proxy_head_frames:
                ok_src, src_frame = src_cap.read()
                if not ok_src or src_frame is None:
                    return False
                if not _frames_visually_aligned(src_frame, proxy_frame):
                    return False
        finally:
            src_cap.release()

    return True


def _effective_max_allowed_gop(gop: int) -> int:
    resolved_gop = max(1, int(gop))
    if resolved_gop == _DEFAULT_PROXY_GOP:
        return _MAX_VERIFIED_PROXY_GOP
    return max(resolved_gop, resolved_gop * 2)


def resolve_cached_seek_proxy(
    video_path: str | Path,
    *,
    expected_frames: int,
    expected_width: Optional[int] = None,
    expected_height: Optional[int] = None,
    gop: int = _DEFAULT_PROXY_GOP,
    lossless: Optional[bool] = None,
    cache_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Return a verified cached seek proxy for ``video_path`` if already built."""
    if not is_seek_proxy_enabled():
        return None
    candidate = seek_proxy_cache_path(
        video_path,
        gop=gop,
        lossless=lossless,
        cache_dir=cache_dir,
    )
    if candidate is None or not candidate.is_file():
        return None
    if not verify_seek_proxy(
        candidate,
        expected_frames=expected_frames,
        expected_width=expected_width,
        expected_height=expected_height,
        max_allowed_gop=_effective_max_allowed_gop(gop),
    ):
        try:
            candidate.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    try:
        os.utime(candidate, None)
    except OSError:
        pass
    return candidate


def _prune_seek_proxy_cache(
    cache_dir: Path,
    *,
    keep_paths: set[Path] | None = None,
    max_bytes: Optional[int] = None,
    stale_tmp_age_sec: float = _STALE_TMP_AGE_SEC,
) -> None:
    """Evict least-recently-used cached proxies and sweep stale orphaned temp files."""
    budget = _resolve_cache_max_bytes() if max_bytes is None else max(0, int(max_bytes))
    keep = set(keep_paths or ())
    now_ts = time.time()
    try:
        entries: list[tuple[float, int, Path]] = []
        total_size = 0
        with os.scandir(cache_dir) as it:
            for entry in it:
                if not entry.name.endswith(".mp4"):
                    continue
                try:
                    if not entry.is_file():
                        continue
                    st = entry.stat()
                except OSError:
                    continue
                p = Path(entry.path)
                if _TMP_PROXY_RE.search(entry.name):
                    if (now_ts - float(st.st_mtime)) >= float(stale_tmp_age_sec):
                        try:
                            p.unlink(missing_ok=True)
                        except OSError:
                            pass
                    continue
                total_size += int(st.st_size)
                entries.append((float(st.st_mtime), int(st.st_size), p))
    except OSError:
        return

    if total_size <= budget:
        return
    entries.sort(key=lambda item: item[0])
    for _mtime, size, path in entries:
        if total_size <= budget:
            break
        if path in keep:
            continue
        try:
            path.unlink(missing_ok=True)
            total_size -= size
        except OSError:
            continue


def resolve_seek_proxy_ffmpeg_binary() -> Optional[str]:
    """Locate an FFmpeg executable (system first for NVENC/libx264, else imageio)."""
    return resolve_ffmpeg_binary()


def _resolve_passthrough_sync_args(ffmpeg_bin: str) -> tuple[str, ...]:
    """Return ``-fps_mode passthrough`` on FFmpeg 5.1+ or ``-vsync 0`` on FFmpeg 4.x."""
    key = str(ffmpeg_bin)
    with _PASSTHROUGH_SYNC_ARGS_LOCK:
        cached = _PASSTHROUGH_SYNC_ARGS_CACHE.get(key)
        if cached is not None:
            return cached

    args: tuple[str, ...] = ()
    popen_extra: dict[str, object] = {}
    if os.name == "nt":
        popen_extra["creationflags"] = 0x08000000
    try:
        # `-h long` is required: short `-h` omits both `-fps_mode` and `-vsync`
        # on modern FFmpeg builds (where FFmpeg 8.x removed `-vsync`).
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-h", "long"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5.0,
            check=False,
            **popen_extra,  # type: ignore[arg-type]
        )
    except (subprocess.TimeoutExpired, OSError):
        return ()
    except Exception:
        return ()

    help_text = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    if "-fps_mode" in help_text:
        args = ("-fps_mode", "passthrough")
    elif "-vsync" in help_text:
        args = ("-vsync", "0")

    if proc.returncode == 0 or args:
        with _PASSTHROUGH_SYNC_ARGS_LOCK:
            _PASSTHROUGH_SYNC_ARGS_CACHE[key] = args
    return args


def _proxy_encoder_candidates(
    gop: int,
    *,
    expected_width: Optional[int] = None,
    expected_height: Optional[int] = None,
    lossless: bool = False,
) -> list[tuple[str, list[str]]]:
    gop_str = str(max(1, int(gop)))
    has_odd_dims = bool(
        (expected_width is not None and int(expected_width) % 2 != 0)
        or (expected_height is not None and int(expected_height) % 2 != 0)
    )
    pix_fmt = "yuv444p" if has_odd_dims else "yuv420p"

    if lossless:
        return [
            (
                "libx264_lossless",
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "0",
                    "-g",
                    gop_str,
                    "-keyint_min",
                    gop_str,
                    "-sc_threshold",
                    "0",
                    "-bf",
                    "0",
                    "-pix_fmt",
                    pix_fmt,
                ],
            )
        ]

    if has_odd_dims:
        # 4:2:0 encoders reject odd dimensions; libx264 yuv444p preserves exact size.
        return [
            (
                "libx264",
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-tune",
                    "fastdecode",
                    "-crf",
                    "16",
                    "-g",
                    gop_str,
                    "-keyint_min",
                    gop_str,
                    "-sc_threshold",
                    "0",
                    "-bf",
                    "0",
                    "-pix_fmt",
                    "yuv444p",
                ],
            )
        ]

    candidates: list[tuple[str, list[str]]] = []
    if sys.platform == "darwin":
        candidates.append(
            (
                "h264_videotoolbox",
                [
                    "-c:v",
                    "h264_videotoolbox",
                    "-b:v",
                    "8M",
                    "-g",
                    gop_str,
                    "-bf",
                    "0",
                    "-pix_fmt",
                    "yuv420p",
                ],
            )
        )
    else:
        # On Linux/Windows workstations with NVIDIA GPUs, NVENC encodes at 2000+ fps
        # with minimal CPU impact; fails immediately when unavailable.
        candidates.append(
            (
                "h264_nvenc",
                [
                    "-c:v",
                    "h264_nvenc",
                    "-preset",
                    "p1",
                    "-rc",
                    "vbr",
                    "-cq",
                    "16",
                    "-g",
                    gop_str,
                    "-bf",
                    "0",
                    "-pix_fmt",
                    "yuv420p",
                ],
            )
        )
    candidates.extend(
        [
            (
                "libx264",
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-tune",
                    "fastdecode",
                    "-crf",
                    "16",
                    "-g",
                    gop_str,
                    "-keyint_min",
                    gop_str,
                    "-sc_threshold",
                    "0",
                    "-bf",
                    "0",
                    "-pix_fmt",
                    "yuv420p",
                ],
            ),
            (
                "mpeg4",
                [
                    "-c:v",
                    "mpeg4",
                    "-q:v",
                    "2",
                    "-g",
                    gop_str,
                    "-bf",
                    "0",
                    "-pix_fmt",
                    "yuv420p",
                ],
            ),
            (
                "libopenh264",
                [
                    "-c:v",
                    "libopenh264",
                    "-b:v",
                    "6M",
                    "-g",
                    gop_str,
                    "-pix_fmt",
                    "yuv420p",
                ],
            ),
        ]
    )
    return candidates


def _worker_thread_budget() -> int:
    """Leave CPU headroom for the Qt GUI thread and active frame decoder."""
    cpus = os.cpu_count() or 2
    if cpus <= 2:
        return 1
    return max(1, min(6, cpus - 2))


def _terminate_process_safely(proc: subprocess.Popen[str]) -> None:
    terminate_process_safely(proc, timeout=1.5)


def build_seek_proxy(
    video_path: str | Path,
    *,
    expected_frames: int,
    expected_width: Optional[int] = None,
    expected_height: Optional[int] = None,
    gop: int = _DEFAULT_PROXY_GOP,
    lossless: Optional[bool] = None,
    cache_dir: Optional[Path] = None,
    cancel_event: Optional[threading.Event] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    ffmpeg_binary: Optional[str] = None,
) -> SeekProxyBuildResult:
    """Build (or reuse) a verified seek-indexed local MP4 proxy off the UI thread.

    Never modifies ``video_path``. Writes atomically into the local proxy cache
    and verifies exact frame count, dimensions, keyframe spacing, tail frame,
    and frame-index alignment before publishing.
    """
    started_ts = time.perf_counter()
    use_lossless = (
        is_seek_proxy_lossless_enabled() if lossless is None else bool(lossless)
    )
    source = Path(video_path).expanduser()
    try:
        resolved_source = source.resolve()
        source_size = int(resolved_source.stat().st_size)
    except OSError as exc:
        return SeekProxyBuildResult(
            proxy_path=None,
            from_cache=False,
            reason=f"Source video inaccessible: {exc}",
        )

    target_dir = cache_dir if cache_dir is not None else resolve_seek_proxy_cache_dir()
    target_path = seek_proxy_cache_path(
        resolved_source,
        gop=gop,
        lossless=use_lossless,
        cache_dir=target_dir,
    )
    if target_path is None:
        return SeekProxyBuildResult(
            proxy_path=None,
            from_cache=False,
            reason="Could not compute seek-proxy cache path.",
        )

    existing = resolve_cached_seek_proxy(
        resolved_source,
        expected_frames=expected_frames,
        expected_width=expected_width,
        expected_height=expected_height,
        gop=gop,
        lossless=use_lossless,
        cache_dir=target_dir,
    )
    if existing is not None:
        return SeekProxyBuildResult(
            proxy_path=existing,
            from_cache=True,
            elapsed_sec=time.perf_counter() - started_ts,
        )

    if cancel_event is not None and cancel_event.is_set():
        return SeekProxyBuildResult(proxy_path=None, from_cache=False, cancelled=True)

    ffmpeg_bin = ffmpeg_binary or resolve_seek_proxy_ffmpeg_binary()
    if not ffmpeg_bin:
        return SeekProxyBuildResult(
            proxy_path=None,
            from_cache=False,
            reason="FFmpeg binary not available.",
        )

    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return SeekProxyBuildResult(
            proxy_path=None,
            from_cache=False,
            reason=f"Unable to create seek-proxy cache dir: {exc}",
        )

    _prune_seek_proxy_cache(target_dir, keep_paths={target_path})
    try:
        free_bytes = int(shutil.disk_usage(target_dir).free)
    except OSError:
        free_bytes = 0
    required_free = max(_MIN_FREE_DISK_BYTES, min(source_size * 2, 2 * 1024**3))
    if free_bytes < required_free:
        return SeekProxyBuildResult(
            proxy_path=None,
            from_cache=False,
            reason=(
                f"Insufficient free space in {target_dir} "
                f"({free_bytes // (1024 * 1024)} MiB available)."
            ),
        )

    sync_args = _resolve_passthrough_sync_args(ffmpeg_bin)
    thread_count = str(_worker_thread_budget())
    popen_extra: dict[str, object] = {}
    if os.name == "nt":
        popen_extra["creationflags"] = 0x08000000

    max_allowed_gop = _effective_max_allowed_gop(gop)

    def _drain_stderr(stream, chunks: list[str]) -> None:
        remaining = _MAX_STDERR_BYTES
        try:
            if stream is None:
                return
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                if remaining > 0:
                    chunks.append(chunk[:remaining])
                    remaining -= len(chunk)
        except (OSError, ValueError, AttributeError):
            logger.debug(
                "Stopped draining seek-proxy ffmpeg stderr stream",
                exc_info=True,
            )

    def _read_stdout_progress(stream, state: dict[str, float]) -> None:
        if stream is None:
            return
        last_reported = -1
        last_emit_ts = 0.0
        try:
            for raw_line in stream:
                state["last_ts"] = time.perf_counter()
                line = raw_line.strip()
                if not line.startswith("frame="):
                    continue
                try:
                    cur_frame = int(line.split("=", 1)[1].strip())
                except ValueError:
                    continue
                if (
                    progress_callback is not None
                    and cur_frame > last_reported
                    and (time.perf_counter() - last_emit_ts) >= 0.35
                ):
                    last_reported = cur_frame
                    last_emit_ts = time.perf_counter()
                    try:
                        progress_callback(cur_frame, int(expected_frames))
                    except (
                        RuntimeError,
                        TypeError,
                        ValueError,
                        OSError,
                        AttributeError,
                    ):
                        logger.debug(
                            "Seek-proxy progress callback failed",
                            exc_info=True,
                        )
        except (OSError, ValueError, AttributeError):
            logger.debug(
                "Stopped reading seek-proxy ffmpeg progress stream",
                exc_info=True,
            )

    last_error = "No working encoder profile found."
    for encoder_name, encoder_args in _proxy_encoder_candidates(
        gop,
        expected_width=expected_width,
        expected_height=expected_height,
        lossless=use_lossless,
    ):
        if cancel_event is not None and cancel_event.is_set():
            return SeekProxyBuildResult(
                proxy_path=None, from_cache=False, cancelled=True
            )

        tmp_path = target_dir / (
            f"{target_path.stem}.tmp.{os.getpid()}.{threading.get_ident()}.mp4"
        )
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-progress",
            "pipe:1",
            "-nostats",
            "-threads",
            thread_count,
            "-i",
            str(resolved_source),
            "-map",
            "0:v:0",
            *encoder_args,
            "-an",
            "-sn",
            "-dn",
            *sync_args,
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]

        proc: Optional[subprocess.Popen[str]] = None
        cancelled = False
        stalled = False
        published = False
        stall_timeout = (
            _HW_ENCODER_STALL_TIMEOUT_SEC
            if encoder_name in _HARDWARE_ENCODERS
            else _SW_ENCODER_STALL_TIMEOUT_SEC
        )
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                **popen_extra,  # type: ignore[arg-type]
            )

            stderr_chunks: list[str] = []
            activity_state = {"last_ts": time.perf_counter()}

            stderr_thread = threading.Thread(
                target=_drain_stderr,
                args=(proc.stderr, stderr_chunks),
                daemon=True,
            )
            stderr_thread.start()

            stdout_thread = threading.Thread(
                target=_read_stdout_progress,
                args=(proc.stdout, activity_state),
                daemon=True,
            )
            stdout_thread.start()

            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    _terminate_process_safely(proc)
                    break
                if (time.perf_counter() - activity_state["last_ts"]) >= stall_timeout:
                    stalled = True
                    _terminate_process_safely(proc)
                    break
                time.sleep(_POLL_INTERVAL_SEC)

            stdout_thread.join(timeout=1.0)
            stderr_thread.join(timeout=1.0)

            if cancelled:
                tmp_path.unlink(missing_ok=True)
                return SeekProxyBuildResult(
                    proxy_path=None,
                    from_cache=False,
                    cancelled=True,
                    elapsed_sec=time.perf_counter() - started_ts,
                )

            if stalled:
                last_error = f"{encoder_name} stalled for {int(stall_timeout)}s"
                logger.warning(
                    "Seek-proxy encoder '%s' stalled on '%s'; trying fallback encoder.",
                    encoder_name,
                    resolved_source.name,
                )
                tmp_path.unlink(missing_ok=True)
                continue

            if proc.returncode != 0:
                stderr_lines = [
                    line.strip()
                    for line in "".join(stderr_chunks).splitlines()
                    if line.strip()
                ]
                last_error = (
                    " | ".join(stderr_lines[-3:])
                    if stderr_lines
                    else f"{encoder_name} exited with code {proc.returncode}"
                )
                tmp_path.unlink(missing_ok=True)
                continue

            if not verify_seek_proxy(
                tmp_path,
                expected_frames=expected_frames,
                expected_width=expected_width,
                expected_height=expected_height,
                max_allowed_gop=max_allowed_gop,
                source_path=resolved_source,
            ):
                last_error = (
                    f"{encoder_name} output failed frame/alignment verification"
                )
                tmp_path.unlink(missing_ok=True)
                continue

            os.replace(tmp_path, target_path)
            published = True
            _prune_seek_proxy_cache(target_dir, keep_paths={target_path})
            return SeekProxyBuildResult(
                proxy_path=target_path,
                from_cache=False,
                encoder=encoder_name,
                elapsed_sec=time.perf_counter() - started_ts,
            )
        except OSError as exc:
            last_error = f"{encoder_name} launch failed: {exc}"
            continue
        finally:
            if proc is not None:
                if proc.poll() is None:
                    _terminate_process_safely(proc)
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except (OSError, ValueError):
                            logger.debug(
                                "Failed closing seek-proxy ffmpeg pipe stream",
                                exc_info=True,
                            )
            if not published:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    logger.debug(
        "Seek-proxy generation skipped for %s: %s", resolved_source.name, last_error
    )
    return SeekProxyBuildResult(
        proxy_path=None,
        from_cache=False,
        elapsed_sec=time.perf_counter() - started_ts,
        reason=last_error,
    )
