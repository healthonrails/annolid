"""Non-destructive per-video edited frame store, undo/redo history, and MP4 export."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from annolid.utils.atomic_io import atomic_save_pil_image, atomic_write_json

logger = logging.getLogger(__name__)

_MANIFEST_VERSION = 1
_MAX_HISTORY_PER_FRAME = 16

CancelCheck = Callable[[], bool]
ExportProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True)
class VideoFrameEditEntry:
    """Metadata describing the active edited image for one video frame."""

    frame_index: int
    image_path: Path
    prompt: str = ""
    mode: str = ""
    variant: str = "mobile"
    seed: Optional[int] = None
    updated_at: str = ""

    def to_manifest_dict(self, *, base_dir: Path) -> Dict[str, Any]:
        rel = self.image_path.resolve().relative_to(base_dir.resolve()).as_posix()
        return {
            "frame_index": int(self.frame_index),
            "image_relpath": rel,
            "prompt": str(self.prompt or ""),
            "mode": str(self.mode or ""),
            "variant": str(self.variant or "mobile"),
            "seed": (int(self.seed) if self.seed is not None else None),
            "updated_at": str(self.updated_at or ""),
        }


def _safe_child_path(base_dir: Path, rel_path: str) -> Path:
    """Resolve ``rel_path`` strictly inside ``base_dir`` (blocks traversal)."""
    cleaned = (rel_path or "").strip()
    if not cleaned or cleaned.startswith(("/", "\\")):
        raise ValueError(f"Unsafe relative path in frame edit manifest: {rel_path!r}")
    root = base_dir.resolve()
    candidate = (root / cleaned).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Frame edit path escapes storage directory: {rel_path!r}"
        ) from exc
    return candidate


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_edit_storage_dir(
    *,
    video_path: Optional[str | Path] = None,
    video_results_folder: Optional[str | Path] = None,
) -> Path:
    """Choose a non-destructive project-sidecar directory for edited video frames."""
    if video_results_folder:
        return Path(video_results_folder).expanduser().resolve() / "edited_frames"
    if video_path:
        vp = Path(video_path).expanduser().resolve()
        return vp.parent / f"{vp.stem}_edited_frames"
    return Path(tempfile.gettempdir()) / "annolid_edited_frames"


class VideoFrameEditStore:
    """Persistent, non-destructive per-frame image edit store with undo/redo.

    Edited frames are written atomically as PNG files alongside a ``manifest.json``
    inside ``storage_dir``. The source video file is never modified in place.
    """

    def __init__(
        self,
        storage_dir: str | Path,
        *,
        video_path: Optional[str | Path] = None,
        max_history_per_frame: int = _MAX_HISTORY_PER_FRAME,
    ) -> None:
        self.storage_dir = Path(storage_dir).expanduser().resolve()
        self.history_dir = self.storage_dir / "history"
        self.manifest_path = self.storage_dir / "manifest.json"
        self.video_path = (
            str(Path(video_path).expanduser().resolve()) if video_path else None
        )
        self._max_history = max(1, int(max_history_per_frame))
        self._lock = threading.RLock()
        self._entries: Dict[int, VideoFrameEditEntry] = {}
        self._undo_stacks: Dict[int, List[Optional[VideoFrameEditEntry]]] = {}
        self._redo_stacks: Dict[int, List[Optional[VideoFrameEditEntry]]] = {}
        self._revision_counter = 0
        self._load_manifest()

    def _next_history_path(self, frame_index: int) -> Path:
        self._revision_counter += 1
        return (
            self.history_dir
            / f"frame_{int(frame_index):09d}_rev_{self._revision_counter:06d}.png"
        )

    def _active_frame_path(self, frame_index: int) -> Path:
        return self.storage_dir / f"frame_{int(frame_index):09d}.png"

    def _load_manifest(self) -> None:
        if not self.manifest_path.is_file():
            return
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            logger.debug(
                "Could not parse video frame edit manifest at %s",
                self.manifest_path,
                exc_info=True,
            )
            return
        if not isinstance(raw, dict):
            return
        frames_list = raw.get("frames")
        if not isinstance(frames_list, list):
            return
        for item in frames_list:
            if not isinstance(item, dict):
                continue
            try:
                idx = int(item["frame_index"])
                if idx < 0:
                    continue
                img_path = _safe_child_path(
                    self.storage_dir, str(item.get("image_relpath") or "")
                )
            except (KeyError, TypeError, ValueError):
                continue
            if not img_path.is_file():
                continue
            raw_seed = item.get("seed")
            self._entries[idx] = VideoFrameEditEntry(
                frame_index=idx,
                image_path=img_path,
                prompt=str(item.get("prompt") or ""),
                mode=str(item.get("mode") or ""),
                variant=str(item.get("variant") or "mobile"),
                seed=(int(raw_seed) if raw_seed is not None else None),
                updated_at=str(item.get("updated_at") or ""),
            )

    def _save_manifest(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": _MANIFEST_VERSION,
            "video_path": self.video_path,
            "updated_at": _utc_now_iso(),
            "frames": [
                self._entries[idx].to_manifest_dict(base_dir=self.storage_dir)
                for idx in sorted(self._entries.keys())
                if self._entries[idx].image_path.is_file()
            ],
        }
        atomic_write_json(self.manifest_path, payload, indent=2)

    def _snapshot_entry_to_history(
        self, entry: VideoFrameEditEntry
    ) -> VideoFrameEditEntry:
        """Copy an active entry image into ``history/`` before overwriting it."""
        self.history_dir.mkdir(parents=True, exist_ok=True)
        hist_path = self._next_history_path(entry.frame_index)
        with Image.open(entry.image_path) as im:
            atomic_save_pil_image(im.convert("RGB"), hist_path)
        return VideoFrameEditEntry(
            frame_index=entry.frame_index,
            image_path=hist_path,
            prompt=entry.prompt,
            mode=entry.mode,
            variant=entry.variant,
            seed=entry.seed,
            updated_at=entry.updated_at,
        )

    def _restore_entry_as_active(
        self, frame_index: int, entry: Optional[VideoFrameEditEntry]
    ) -> Optional[VideoFrameEditEntry]:
        active_path = self._active_frame_path(frame_index)
        if entry is None:
            self._entries.pop(frame_index, None)
            try:
                active_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._save_manifest()
            return None

        self.storage_dir.mkdir(parents=True, exist_ok=True)
        if entry.image_path.resolve() != active_path.resolve():
            with Image.open(entry.image_path) as im:
                atomic_save_pil_image(im.convert("RGB"), active_path)
        restored = VideoFrameEditEntry(
            frame_index=frame_index,
            image_path=active_path,
            prompt=entry.prompt,
            mode=entry.mode,
            variant=entry.variant,
            seed=entry.seed,
            updated_at=entry.updated_at,
        )
        self._entries[frame_index] = restored
        self._save_manifest()
        return restored

    def apply_edit(
        self,
        frame_index: int,
        image: Image.Image,
        *,
        prompt: str = "",
        mode: str = "",
        variant: str = "mobile",
        seed: Optional[int] = None,
    ) -> VideoFrameEditEntry:
        """Persist a newly edited image for ``frame_index`` and record undo history."""
        idx = int(frame_index)
        if idx < 0:
            raise ValueError(f"frame_index must be >= 0, got {idx}")

        with self._lock:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
            prev = self._entries.get(idx)
            undo_stack = self._undo_stacks.setdefault(idx, [])
            if prev is not None and prev.image_path.is_file():
                undo_stack.append(self._snapshot_entry_to_history(prev))
            else:
                undo_stack.append(None)
            if len(undo_stack) > self._max_history:
                evicted = undo_stack.pop(0)
                self._remove_history_entry(evicted)
            self._clear_redo_stack(idx)

            active_path = self._active_frame_path(idx)
            atomic_save_pil_image(image.convert("RGB"), active_path)
            entry = VideoFrameEditEntry(
                frame_index=idx,
                image_path=active_path,
                prompt=str(prompt or ""),
                mode=str(mode or ""),
                variant=str(variant or "mobile"),
                seed=(int(seed) if seed is not None else None),
                updated_at=_utc_now_iso(),
            )
            self._entries[idx] = entry
            self._save_manifest()
            return entry

    def _remove_history_entry(self, entry: Optional[VideoFrameEditEntry]) -> None:
        if entry is None:
            return
        try:
            if entry.image_path.resolve().parent == self.history_dir.resolve():
                entry.image_path.unlink(missing_ok=True)
        except OSError:
            pass

    def _clear_redo_stack(self, frame_index: int) -> None:
        for item in self._redo_stacks.pop(frame_index, []):
            self._remove_history_entry(item)

    def can_undo(self, frame_index: int) -> bool:
        with self._lock:
            return bool(self._undo_stacks.get(int(frame_index)))

    def can_redo(self, frame_index: int) -> bool:
        with self._lock:
            return bool(self._redo_stacks.get(int(frame_index)))

    def undo(self, frame_index: int) -> Optional[VideoFrameEditEntry]:
        """Step ``frame_index`` back one edit (returns ``None`` when back to original)."""
        idx = int(frame_index)
        with self._lock:
            undo_stack = self._undo_stacks.get(idx)
            if not undo_stack:
                return self._entries.get(idx)
            prev_entry = undo_stack.pop()
            current = self._entries.get(idx)
            redo_stack = self._redo_stacks.setdefault(idx, [])
            if current is not None and current.image_path.is_file():
                redo_stack.append(self._snapshot_entry_to_history(current))
            else:
                redo_stack.append(None)
            restored = self._restore_entry_as_active(idx, prev_entry)
            self._remove_history_entry(prev_entry)
            return restored

    def redo(self, frame_index: int) -> Optional[VideoFrameEditEntry]:
        """Re-apply the last undone edit on ``frame_index``."""
        idx = int(frame_index)
        with self._lock:
            redo_stack = self._redo_stacks.get(idx)
            if not redo_stack:
                return self._entries.get(idx)
            next_entry = redo_stack.pop()
            current = self._entries.get(idx)
            undo_stack = self._undo_stacks.setdefault(idx, [])
            if current is not None and current.image_path.is_file():
                undo_stack.append(self._snapshot_entry_to_history(current))
            else:
                undo_stack.append(None)
            restored = self._restore_entry_as_active(idx, next_entry)
            self._remove_history_entry(next_entry)
            return restored

    def revert_frame(self, frame_index: int) -> bool:
        """Revert ``frame_index`` to the original unedited frame (undoable)."""
        idx = int(frame_index)
        with self._lock:
            current = self._entries.get(idx)
            if current is None:
                return False
            undo_stack = self._undo_stacks.setdefault(idx, [])
            if current.image_path.is_file():
                undo_stack.append(self._snapshot_entry_to_history(current))
            self._clear_redo_stack(idx)
            self._restore_entry_as_active(idx, None)
            return True

    def clear_all(self) -> int:
        """Remove all edited frames and history for this video."""
        with self._lock:
            count = len(self._entries)
            for idx in list(self._entries.keys()):
                self._restore_entry_as_active(idx, None)
            for stack in list(self._undo_stacks.values()) + list(
                self._redo_stacks.values()
            ):
                for item in stack:
                    self._remove_history_entry(item)
            self._undo_stacks.clear()
            self._redo_stacks.clear()
            return count

    def has_edit(self, frame_index: int) -> bool:
        with self._lock:
            entry = self._entries.get(int(frame_index))
            return entry is not None and entry.image_path.is_file()

    def get_edit(self, frame_index: int) -> Optional[VideoFrameEditEntry]:
        with self._lock:
            entry = self._entries.get(int(frame_index))
            if entry is not None and entry.image_path.is_file():
                return entry
            return None

    def get_edited_image(self, frame_index: int) -> Optional[Image.Image]:
        entry = self.get_edit(frame_index)
        if entry is None:
            return None
        with Image.open(entry.image_path) as im:
            return im.convert("RGB").copy()

    def list_edited_frames(self) -> List[VideoFrameEditEntry]:
        with self._lock:
            return [
                self._entries[idx]
                for idx in sorted(self._entries.keys())
                if self._entries[idx].image_path.is_file()
            ]


def _resolve_ffmpeg_executable() -> Optional[str]:
    """Locate an ``ffmpeg`` binary from PATH or bundled ``imageio-ffmpeg``."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).is_file():
            return str(bundled)
    except (ImportError, OSError, RuntimeError):
        logger.debug("imageio_ffmpeg unavailable for audio remux", exc_info=True)
    return None


def _remux_audio_from_source(
    video_only_path: Path,
    source_video_path: Path,
    remux_output_path: Path,
    *,
    timeout_s: float = 300.0,
) -> bool:
    """Copy (or transcode if needed) the source video's audio track onto ``video_only_path``.

    Returns ``True`` when an audio stream was successfully muxed into ``remux_output_path``,
    or ``False`` when the source has no audio track, ``ffmpeg`` is unavailable, or remuxing fails.
    """
    ffmpeg = _resolve_ffmpeg_executable()
    if not ffmpeg:
        return False

    suffix = remux_output_path.suffix.lower()
    container_flags = (
        ["-movflags", "+faststart"] if suffix in {".mp4", ".m4v", ".mov"} else []
    )
    fallback_audio = (
        ["-c:a", "pcm_s16le"] if suffix == ".avi" else ["-c:a", "aac", "-b:a", "192k"]
    )
    attempts = (["-c:a", "copy"], fallback_audio)

    for attempt_idx, audio_args in enumerate(attempts):
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(video_only_path),
            "-i",
            str(source_video_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            *audio_args,
            "-shortest",
            *container_flags,
            str(remux_output_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=max(5.0, float(timeout_s)),
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            logger.warning(
                "ffmpeg audio remux failed or timed out for %s",
                source_video_path,
                exc_info=True,
            )
            try:
                remux_output_path.unlink(missing_ok=True)
            except OSError:
                pass
            return False

        if (
            proc.returncode == 0
            and remux_output_path.is_file()
            and remux_output_path.stat().st_size > 0
        ):
            return True

        stderr_lower = (proc.stderr or "").lower()
        try:
            remux_output_path.unlink(missing_ok=True)
        except OSError:
            pass

        if (
            "matches no streams" in stderr_lower
            or "does not contain any stream" in stderr_lower
        ):
            return False

        if attempt_idx == 0:
            logger.debug(
                "Direct audio stream copy failed (%s); retrying with container-compatible transcode.",
                (proc.stderr or "").strip(),
            )
        else:
            logger.warning(
                "Could not preserve audio during edited video export (%s); falling back to video-only.",
                (proc.stderr or "").strip(),
            )

    return False


def export_edited_video(
    source_video_path: str | Path,
    output_video_path: str | Path,
    store: VideoFrameEditStore,
    *,
    preserve_audio: bool = True,
    ffmpeg_timeout_s: float = 300.0,
    cancel_check: Optional[CancelCheck] = None,
    progress_callback: Optional[ExportProgressCallback] = None,
) -> Dict[str, Any]:
    """Export a new video file with all edited frames from ``store`` substituted in place."""
    src_path = Path(source_video_path).expanduser().resolve()
    dst_path = Path(output_video_path).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Source video not found: {src_path}")
    if src_path == dst_path:
        raise ValueError(
            "Output video path must be different from the source video path to keep edits non-destructive."
        )

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source video: {src_path}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = dst_path.suffix or ".mp4"
    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dst_path.stem}_",
        suffix=suffix,
        dir=str(dst_path.parent),
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    remux_path: Optional[Path] = None

    writer: Optional[cv2.VideoWriter] = None
    edited_count = 0
    written_frames = 0
    width = 0
    height = 0
    fps = 30.0
    audio_preserved = False

    try:
        fps_raw = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = fps_raw if fps_raw > 0.0 else 30.0
        total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        edited_map = {
            entry.frame_index: entry.image_path for entry in store.list_edited_frames()
        }

        fourcc = cv2.VideoWriter_fourcc(
            *("mp4v" if suffix.lower() == ".mp4" else "XVID")
        )

        frame_idx = 0
        while True:
            if cancel_check is not None and cancel_check():
                raise InterruptedError("Edited video export cancelled.")
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break

            if writer is None:
                height, width = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
                writer = cv2.VideoWriter(str(tmp_path), fourcc, fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError(
                        f"Could not initialize video writer for {dst_path}"
                    )

            edit_path = edited_map.get(frame_idx)
            if edit_path is not None and edit_path.is_file():
                with Image.open(edit_path) as im:
                    rgb = im.convert("RGB")
                    if rgb.size != (width, height):
                        rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
                    frame_bgr = cv2.cvtColor(
                        np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR
                    )
                edited_count += 1

            writer.write(frame_bgr)
            written_frames += 1
            frame_idx += 1
            if progress_callback is not None:
                progress_callback(frame_idx, max(total_frames, frame_idx))

        if writer is not None:
            writer.release()
            writer = None
        cap.release()
        cap = None

        if written_frames == 0:
            raise RuntimeError(f"Source video contained no readable frames: {src_path}")

        final_candidate = tmp_path
        if preserve_audio:
            if cancel_check is not None and cancel_check():
                raise InterruptedError("Edited video export cancelled.")
            remux_fd, remux_name = tempfile.mkstemp(
                prefix=f".{dst_path.stem}_mux_",
                suffix=suffix,
                dir=str(dst_path.parent),
            )
            os.close(remux_fd)
            remux_path = Path(remux_name)
            try:
                remux_path.unlink(missing_ok=True)
            except OSError:
                pass
            if _remux_audio_from_source(
                tmp_path,
                src_path,
                remux_path,
                timeout_s=ffmpeg_timeout_s,
            ):
                audio_preserved = True
                final_candidate = remux_path

        os.replace(final_candidate, dst_path)
        if final_candidate != tmp_path:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return {
            "source_video": str(src_path),
            "output_video": str(dst_path),
            "total_frames": written_frames,
            "edited_frames_applied": edited_count,
            "audio_preserved": audio_preserved,
            "fps": fps,
            "width": width,
            "height": height,
        }
    except Exception:
        if writer is not None:
            writer.release()
        if cap is not None:
            cap.release()
        for leftover in (tmp_path, remux_path):
            if leftover is not None:
                try:
                    leftover.unlink(missing_ok=True)
                except OSError:
                    pass
        raise


__all__ = [
    "CancelCheck",
    "ExportProgressCallback",
    "VideoFrameEditEntry",
    "VideoFrameEditStore",
    "default_edit_storage_dir",
    "export_edited_video",
]
