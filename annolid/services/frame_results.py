"""Unified frame-result persistence and base video processor for AI models.

Provides:
- :class:`FrameResultStore`: dual-storage-safe, O(1)-lookup writer/reader backed
  by :class:`annolid.utils.annotation_store.AnnotationStore` (with optional
  per-frame ``.json`` mirroring when ``persist_json=True``) and non-destructive
  shape merging.
- :class:`FramePredictionOutput`: lightweight container for per-frame inference
  outputs (LabelMe shapes, optional caption, flags, and extra top-level fields).
- :class:`BaseVideoFrameProcessor`: reusable Cutie-compatible video loop
  handling OpenCV capture, inclusive ``end_frame`` normalization, cooperative
  cancellation, progress reporting, and batched ``AnnotationStore`` sessions so
  new frame-wise AI models only need to implement :meth:`infer_frame`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
from typing import Any, Callable, Mapping, Sequence

from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.cancellation import is_stop_requested
from annolid.utils.logger import logger

ProgressCallback = Callable[[int, int, str], None]
ShapePredicate = Callable[[Mapping[str, Any]], bool]

_RESERVED_LABELME_KEYS = frozenset(
    {
        "version",
        "flags",
        "shapes",
        "imagePath",
        "imageData",
        "imageHeight",
        "imageWidth",
        "frame",
    }
)


@dataclass
class FramePredictionOutput:
    """Normalized per-frame inference result returned by :class:`BaseVideoFrameProcessor`."""

    shapes: list[dict[str, Any]] = field(default_factory=list)
    caption: str | None = None
    flags: dict[str, Any] | None = None
    other_data: dict[str, Any] | None = None
    payload: Any = None
    skip_write: bool = False


def _sanitize_json_value(value: Any) -> Any:
    """Recursively convert NumPy scalars/arrays and nested containers into JSON-safe types."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    mod_name = getattr(type(value), "__module__", "")
    if mod_name.startswith("numpy"):
        if callable(getattr(value, "item", None)) and getattr(value, "ndim", 0) == 0:
            return value.item()
        if callable(getattr(value, "tolist", None)):
            return _sanitize_json_value(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return value


def _normalize_shape_for_storage(shape: Any) -> dict[str, Any]:
    """Ensure a shape entry (``Shape`` instance or dict) is JSON-serializable."""
    if not isinstance(shape, Mapping):
        from annolid.annotation.shape_io import serialize_shape

        return _sanitize_json_value(serialize_shape(shape))

    item = dict(shape)
    raw_mask = item.get("mask")
    if raw_mask is not None and not isinstance(raw_mask, str):
        from annolid.annotation.shape_io import _encode_shape_mask

        encoded = _encode_shape_mask(raw_mask)
        if encoded is not None:
            item["mask"] = encoded
        else:
            item.pop("mask", None)
    return _sanitize_json_value(item)


class FrameResultStore:
    """Dual-storage-safe reader/writer for per-frame AI predictions.

    Uses :meth:`AnnotationStore.get_frame_fast` (active write buffer + LRU cache
    + byte-offset index) instead of full-file scans so per-frame read-merge-write
    stays O(1) across long videos.
    """

    def __init__(
        self,
        results_folder: str | Path,
        *,
        persist_json: bool = False,
    ) -> None:
        from annolid.utils.annotation_store import AnnotationStore

        self.results_folder = Path(results_folder).expanduser()
        self.persist_json = bool(persist_json)
        self._store = AnnotationStore.for_frame_path(self.frame_json_path(0))
        self._dir_ready = False

    @property
    def store(self) -> Any:
        return self._store

    @property
    def store_path(self) -> Path:
        return self._store.store_path

    def frame_json_path(self, frame_idx: int) -> Path:
        idx = int(frame_idx)
        if idx < 0:
            raise ValueError(f"frame_idx must be non-negative, got {idx}")
        return self.results_folder / f"{self.results_folder.name}_{idx:09d}.json"

    def default_image_name(self, frame_idx: int) -> str:
        idx = int(frame_idx)
        if idx < 0:
            raise ValueError(f"frame_idx must be non-negative, got {idx}")
        return f"{self.results_folder.name}_{idx:09d}.png"

    def ensure_dir(self) -> None:
        if not self._dir_ready:
            self.results_folder.mkdir(parents=True, exist_ok=True)
            self._dir_ready = True

    def session(
        self,
        *,
        flush_every: int = 16,
        flush_interval_s: float = 0.5,
    ) -> AbstractContextManager[Any]:
        """Open a batched ``AnnotationStore.write_session`` for this folder."""
        from annolid.utils.annotation_store import AnnotationStore

        self.ensure_dir()
        return AnnotationStore.write_session(
            self.results_folder,
            flush_every=flush_every,
            flush_interval_s=flush_interval_s,
        )

    def read_frame(self, frame_idx: int) -> dict[str, Any] | None:
        """Read an existing frame record from ``AnnotationStore`` or per-frame ``.json``."""
        idx = int(frame_idx)
        if idx < 0:
            raise ValueError(f"frame_idx must be non-negative, got {idx}")
        frame_json = self.frame_json_path(idx)
        if frame_json.is_file():
            try:
                raw = json.loads(frame_json.read_text(encoding="utf-8"))
                if isinstance(raw, Mapping) and not (
                    isinstance(raw.get("annotation_store"), str) and "frame" in raw
                ):
                    return dict(raw)
            except Exception as exc:
                logger.warning(
                    "Failed reading per-frame JSON %s for merge: %s",
                    frame_json,
                    exc,
                )

        record = self._store.get_frame_fast(idx)
        if isinstance(record, Mapping):
            return dict(record)
        return None

    def write_frame(
        self,
        frame_idx: int,
        shapes: Sequence[Any],
        *,
        width: int,
        height: int,
        merge: bool = True,
        replace_predicate: ShapePredicate | None = None,
        caption: str | None = None,
        preserve_existing_caption: bool = True,
        flags: Mapping[str, Any] | None = None,
        other_data: Mapping[str, Any] | None = None,
        image_path: str | None = None,
        version: str = "5.0.1",
    ) -> dict[str, Any]:
        """Persist one frame's LabelMe payload to ``AnnotationStore`` (and optional JSON).

        When ``merge=True`` (the default), existing manual or tracked shapes on
        ``frame_idx`` are preserved; shapes matching ``replace_predicate`` are
        replaced by the new ``shapes`` so re-running the same model stays
        idempotent without destroying user annotations.
        """
        idx = int(frame_idx)
        if idx < 0:
            raise ValueError(f"frame_idx must be non-negative, got {idx}")
        self.ensure_dir()
        existing = self.read_frame(idx) if merge else None
        new_shapes = [_normalize_shape_for_storage(s) for s in shapes]

        if existing is not None:
            payload: dict[str, Any] = dict(existing)
            prior = list(payload.get("shapes") or [])
            if replace_predicate is not None:
                prior = [
                    s
                    for s in prior
                    if not (isinstance(s, Mapping) and replace_predicate(s))
                ]
            payload["shapes"] = prior + new_shapes
            if not payload.get("version"):
                payload["version"] = version
            if not payload.get("imagePath"):
                payload["imagePath"] = image_path or self.default_image_name(idx)
            if "imageData" not in payload:
                payload["imageData"] = None
            if not payload.get("imageWidth") and width:
                payload["imageWidth"] = int(width)
            if not payload.get("imageHeight") and height:
                payload["imageHeight"] = int(height)
            merged_flags = (
                dict(payload.get("flags"))
                if isinstance(payload.get("flags"), Mapping)
                else {}
            )
            if flags:
                merged_flags.update(dict(flags))
            payload["flags"] = merged_flags
        else:
            payload = {
                "version": version,
                "flags": dict(flags) if flags else {},
                "shapes": new_shapes,
                "imagePath": image_path or self.default_image_name(idx),
                "imageData": None,
                "imageHeight": int(height),
                "imageWidth": int(width),
            }

        if other_data:
            for key, value in other_data.items():
                if key not in _RESERVED_LABELME_KEYS:
                    payload[key] = value

        clean_caption = str(caption).strip() if caption else ""
        existing_caption = (
            str(existing.get("caption") or "").strip()
            if isinstance(existing, Mapping)
            else ""
        )
        if preserve_existing_caption and existing_caption:
            payload["caption"] = existing["caption"]
        elif clean_caption:
            payload["caption"] = clean_caption

        payload["frame"] = idx
        self._store.put_frame(idx, payload)
        if self.persist_json:
            atomic_write_json(self.frame_json_path(idx), payload, indent=2)
        return payload


class BaseVideoFrameProcessor(ABC):
    """Reusable base class for Cutie-compatible frame-wise video AI processors.

    Subclasses implement :meth:`infer_frame` (and optionally :meth:`on_start`,
    :meth:`on_frame_saved`, and :meth:`on_complete`) and automatically get:
    - OpenCV video reading (sequential for ``step == 1``, indexed seek otherwise)
    - Inclusive ``end_frame`` normalization (``-1`` means ``total_frames - 1``)
    - Cooperative stop checks across ``request_stop()``, ``stop_event``, and
      ``FlexibleWorker`` cancellation
    - Batched O(1) ``FrameResultStore`` persistence (non-destructive merge +
      optional per-frame JSON)
    - Standard progress reporting to ``pred_worker`` and ``progress_callback``
    """

    def __init__(
        self,
        video_path: str | Path,
        *,
        results_folder: str | Path | None = None,
        persist_json: bool = False,
        merge_existing: bool = True,
        replace_predicate: ShapePredicate | None = None,
        flush_every: int = 16,
        flush_interval_s: float = 0.5,
        progress_label: str = "Processing",
    ) -> None:
        self.video_path = Path(video_path).expanduser()
        self.results_folder = (
            Path(results_folder).expanduser()
            if results_folder is not None
            else self.video_path.with_suffix("")
        )
        # Alias expected by shared tracking/prediction session helpers.
        self.video_result_folder = self.results_folder
        self.persist_json = bool(persist_json)
        self.merge_existing = bool(merge_existing)
        self.replace_predicate = replace_predicate
        self.flush_every = max(1, int(flush_every))
        self.flush_interval_s = max(0.05, float(flush_interval_s))
        self.progress_label = str(progress_label or "Processing")

        self.result_store = FrameResultStore(
            self.results_folder,
            persist_json=self.persist_json,
        )
        self._pred_worker: Any = None
        self._stop_event = threading.Event()

        self.last_output_paths: dict[str, Path] = {}
        self.last_frames_processed: int = 0
        self.last_shapes_count: int = 0
        self.last_start_frame: int = 0
        self.last_end_frame: int = -1
        self.last_stopped: bool = False

    def set_pred_worker(self, pred_worker: Any) -> None:
        self._pred_worker = pred_worker

    def request_stop(self) -> None:
        self._stop_event.set()

    def should_stop(
        self,
        pred_worker: Any = None,
        stop_event: threading.Event | None = None,
    ) -> bool:
        if self._stop_event.is_set() or is_stop_requested(stop_event):
            return True
        worker = pred_worker if pred_worker is not None else self._pred_worker
        if worker is not None:
            is_stopped = getattr(worker, "is_stopped", None)
            if callable(is_stopped):
                try:
                    if bool(is_stopped()):
                        return True
                except (RuntimeError, AttributeError, TypeError):
                    logger.debug(
                        "Failed to query pred_worker.is_stopped() in BaseVideoFrameProcessor",
                        exc_info=True,
                    )
            worker_ev = getattr(worker, "stop_event", None)
            if is_stop_requested(worker_ev):
                return True
        return False

    # Keep private alias for subclasses/tests referencing _should_stop.
    _should_stop = should_stop

    @staticmethod
    def _report_progress(pred_worker: Any, pct: int) -> None:
        if pred_worker is None:
            return
        reporter = getattr(pred_worker, "report_progress", None)
        if callable(reporter):
            try:
                reporter(max(0, min(100, int(pct))))
            except (RuntimeError, AttributeError, TypeError, ValueError):
                logger.debug(
                    "Failed to report progress via pred_worker",
                    exc_info=True,
                )

    def on_start(
        self,
        *,
        start_frame: int,
        end_frame: int,
        step: int,
        fps: float,
        total_frames: int,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        """Optional hook called once before iterating frames (e.g. model warm-up)."""

    @abstractmethod
    def infer_frame(
        self,
        frame_rgb: Any,
        *,
        frame_index: int,
        timestamp_s: float,
        fps: float,
    ) -> FramePredictionOutput:
        """Run model inference on a single RGB ``(H, W, 3)`` uint8 frame."""

    def on_frame_saved(
        self,
        frame_index: int,
        output: FramePredictionOutput,
        saved_payload: dict[str, Any] | None,
    ) -> None:
        """Optional hook invoked after each processed frame is written."""

    def on_complete(
        self,
        *,
        processed_frames: int,
        total_shapes: int,
        start_frame: int,
        end_frame: int,
        step: int,
        fps: float,
        total_frames: int,
        stopped: bool,
    ) -> str | None:
        """Optional hook invoked after video capture finishes (including on stop)."""
        return None

    def empty_range_message(self) -> str:
        return "No frames selected."

    def process_video_frames(
        self,
        start_frame: int = 0,
        end_frame: int = -1,
        step: int = 1,
        *,
        pred_worker: Any = None,
        stop_event: threading.Event | None = None,
        progress_callback: ProgressCallback | None = None,
        **_extra: Any,
    ) -> str:
        """Process video frames in ``[start_frame, end_frame]`` (inclusive)."""
        import cv2

        self.last_stopped = False
        worker = pred_worker if pred_worker is not None else self._pred_worker
        if not self.video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        self.result_store.ensure_dir()

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video file: {self.video_path}")

        processed_frames = 0
        total_shapes = 0
        stopped = False
        total_frames = 0
        fps = 30.0
        step_val = max(1, int(step or 1))
        start_i = max(0, int(start_frame or 0))
        end_i = start_i

        try:
            from annolid.utils.video_probe import probe_capture_metadata

            meta = probe_capture_metadata(
                cap, self.video_path, default_fps=30.0, cv2_module=cv2
            )
            total_frames = meta.frame_count
            fps = meta.fps

            unbounded_stream = total_frames <= 0 and int(end_frame) < 0
            if total_frames > 0:
                end_i = (
                    total_frames - 1
                    if int(end_frame) < 0
                    else min(total_frames - 1, int(end_frame))
                )
            elif int(end_frame) >= 0:
                end_i = int(end_frame)
            else:
                end_i = -1

            if not unbounded_stream and end_i < start_i:
                self.last_frames_processed = 0
                self.last_shapes_count = 0
                self.last_start_frame = start_i
                self.last_end_frame = end_i
                return self.empty_range_message()

            targets: list[int] | None = (
                None if unbounded_stream else list(range(start_i, end_i + 1, step_val))
            )
            n_targets = len(targets) if targets is not None else 0
            planned_end = (
                targets[-1] if targets else (start_i if unbounded_stream else end_i)
            )
            self.last_start_frame = start_i
            self.last_end_frame = -1

            self.on_start(
                start_frame=start_i,
                end_frame=planned_end,
                step=step_val,
                fps=fps,
                total_frames=total_frames,
                progress_callback=progress_callback,
            )

            def _process_one_frame(
                fidx: int, frame_bgr: Any, pos: int, total_expected: int
            ) -> None:
                nonlocal processed_frames, total_shapes
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                height, width = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
                ts_s = float(fidx) / fps

                output = self.infer_frame(
                    frame_rgb,
                    frame_index=fidx,
                    timestamp_s=ts_s,
                    fps=fps,
                )
                if not isinstance(output, FramePredictionOutput):
                    output = FramePredictionOutput(
                        shapes=list(output or []),
                    )

                saved_payload: dict[str, Any] | None = None
                if not output.skip_write:
                    saved_payload = self.result_store.write_frame(
                        fidx,
                        output.shapes,
                        width=width,
                        height=height,
                        merge=self.merge_existing,
                        replace_predicate=self.replace_predicate,
                        caption=output.caption,
                        preserve_existing_caption=True,
                        flags=output.flags,
                        other_data=output.other_data,
                    )

                processed_frames += 1
                total_shapes += len(output.shapes)
                self.last_end_frame = max(self.last_end_frame, fidx)
                self.on_frame_saved(fidx, output, saved_payload)

                if total_expected > 0:
                    pct = int(round((pos / max(1, total_expected)) * 100.0))
                    self._report_progress(worker, pct)
                    if progress_callback is not None:
                        progress_callback(
                            pos,
                            total_expected,
                            f"{self.progress_label} frame {fidx} ({pos}/{total_expected})",
                        )
                elif progress_callback is not None:
                    progress_callback(
                        pos,
                        0,
                        f"{self.progress_label} frame {fidx} ({pos})",
                    )

            with self.result_store.session(
                flush_every=self.flush_every,
                flush_interval_s=self.flush_interval_s,
            ):
                if unbounded_stream:
                    # Unknown container frame count: stream forward until true EOF.
                    if start_i > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_i))
                    fidx = start_i
                    pos = 0
                    while True:
                        if self.should_stop(worker, stop_event):
                            stopped = True
                            break
                        ok, frame_bgr = cap.read()
                        if not ok or frame_bgr is None:
                            break
                        pos += 1
                        _process_one_frame(fidx, frame_bgr, pos, 0)
                        if step_val > 1:
                            eof_hit = False
                            for _ in range(step_val - 1):
                                if not cap.grab():
                                    eof_hit = True
                                    break
                            if eof_hit:
                                break
                        fidx += step_val
                    if processed_frames > 0:
                        self._report_progress(worker, 100)
                else:
                    assert targets is not None
                    sequential = step_val == 1
                    if sequential and start_i > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_i))
                    consecutive_unreadable = 0
                    max_consecutive_unreadable = 8
                    for pos, fidx in enumerate(targets, start=1):
                        if self.should_stop(worker, stop_event):
                            stopped = True
                            break
                        if not sequential:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, float(fidx))
                        ok, frame_bgr = cap.read()
                        if not ok or frame_bgr is None:
                            consecutive_unreadable += 1
                            if consecutive_unreadable >= max_consecutive_unreadable:
                                logger.warning(
                                    "Stopping early at frame %d in %s after %d consecutive unreadable frames (EOF).",
                                    fidx,
                                    self.video_path,
                                    consecutive_unreadable,
                                )
                                break
                            logger.warning(
                                "Skipping unreadable video frame %d in %s",
                                fidx,
                                self.video_path,
                            )
                            continue
                        consecutive_unreadable = 0
                        _process_one_frame(fidx, frame_bgr, pos, n_targets)
        finally:
            cap.release()

        self.last_frames_processed = processed_frames
        self.last_shapes_count = total_shapes
        self.last_stopped = stopped
        self.last_output_paths = {"store": self.result_store.store_path}

        custom_msg = self.on_complete(
            processed_frames=processed_frames,
            total_shapes=total_shapes,
            start_frame=start_i,
            end_frame=self.last_end_frame,
            step=step_val,
            fps=fps,
            total_frames=total_frames,
            stopped=stopped,
        )
        if stopped:
            return "Stopped"
        if custom_msg:
            return custom_msg
        return (
            f"Prediction completed: {processed_frames} frame(s), "
            f"{total_shapes} shape(s)."
        )


class BasePdfPageProcessor(ABC):
    """Reusable base class for Cutie-compatible multi-page PDF AI processors.

    Mirrors :class:`BaseVideoFrameProcessor` (including the
    ``process_video_frames`` alias and 0-based inclusive ``start_frame`` /
    ``end_frame`` indices) so PDF AI models plug into Annolid's background
    ``Pred`` pipeline, ``FrameResultStore``, and canvas page-stack scrubbing
    with zero boilerplate.

    PyMuPDF (``fitz``) is imported lazily inside :meth:`process_pdf_pages` so
    lean installs without ``annolid[pdf]`` are unaffected.
    """

    def __init__(
        self,
        pdf_path: str | Path,
        *,
        results_folder: str | Path | None = None,
        dpi: int = 200,
        persist_json: bool = False,
        merge_existing: bool = True,
        replace_predicate: ShapePredicate | None = None,
        flush_every: int = 16,
        flush_interval_s: float = 0.5,
        progress_label: str = "PDF page",
    ) -> None:
        self.pdf_path = Path(pdf_path).expanduser()
        self.video_path = self.pdf_path
        self.results_folder = (
            Path(results_folder).expanduser()
            if results_folder is not None
            else self.pdf_path.with_suffix("")
        )
        self.video_result_folder = self.results_folder
        self.dpi = max(72, min(600, int(dpi or 200)))
        self.persist_json = bool(persist_json)
        self.merge_existing = bool(merge_existing)
        self.replace_predicate = replace_predicate
        self.flush_every = max(1, int(flush_every))
        self.flush_interval_s = max(0.05, float(flush_interval_s))
        self.progress_label = str(progress_label or "PDF page")

        self.result_store = FrameResultStore(
            self.results_folder,
            persist_json=self.persist_json,
        )
        self._pred_worker: Any = None
        self._stop_event = threading.Event()

        self.last_output_paths: dict[str, Path] = {}
        self.last_frames_processed: int = 0
        self.last_shapes_count: int = 0
        self.last_start_frame: int = 0
        self.last_end_frame: int = -1
        self.last_stopped: bool = False

    def set_pred_worker(self, pred_worker: Any) -> None:
        self._pred_worker = pred_worker

    def request_stop(self) -> None:
        self._stop_event.set()

    def should_stop(
        self,
        pred_worker: Any = None,
        stop_event: threading.Event | None = None,
    ) -> bool:
        if self._stop_event.is_set() or is_stop_requested(stop_event):
            return True
        worker = pred_worker if pred_worker is not None else self._pred_worker
        if worker is not None:
            is_stopped = getattr(worker, "is_stopped", None)
            if callable(is_stopped):
                try:
                    if bool(is_stopped()):
                        return True
                except (RuntimeError, AttributeError, TypeError):
                    logger.debug(
                        "Failed to query pred_worker.is_stopped() in BasePdfPageProcessor",
                        exc_info=True,
                    )
            worker_ev = getattr(worker, "stop_event", None)
            if is_stop_requested(worker_ev):
                return True
        return False

    _should_stop = should_stop

    @staticmethod
    def _report_progress(pred_worker: Any, pct: int) -> None:
        BaseVideoFrameProcessor._report_progress(pred_worker, pct)

    @staticmethod
    def render_page_rgb(fitz_page: Any, *, dpi: int) -> Any:
        """Render a PyMuPDF page to a contiguous RGB uint8 NumPy array at ``dpi``."""
        from annolid.core.media.pdf_render import render_pdf_page_rgb

        return render_pdf_page_rgb(fitz_page, dpi=dpi)

    def on_start(
        self,
        *,
        start_frame: int,
        end_frame: int,
        step: int,
        total_pages: int,
        dpi: int,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        """Optional hook invoked once before iterating PDF pages."""

    @abstractmethod
    def infer_page(
        self,
        fitz_page: Any,
        *,
        page_index: int,
        page_number: int,
        total_pages: int,
        dpi: int,
        progress_callback: ProgressCallback | None = None,
    ) -> tuple[FramePredictionOutput, int, int]:
        """Run inference on 0-based ``page_index`` and return ``(output, width_px, height_px)``."""

    def on_page_saved(
        self,
        page_index: int,
        output: FramePredictionOutput,
        saved_payload: dict[str, Any] | None,
    ) -> None:
        """Optional hook invoked after each processed PDF page is persisted."""

    def on_complete(
        self,
        *,
        processed_pages: int,
        total_shapes: int,
        start_frame: int,
        end_frame: int,
        step: int,
        total_pages: int,
        dpi: int,
        stopped: bool,
    ) -> str | None:
        """Optional hook invoked after processing finishes (including on stop)."""
        return None

    def empty_range_message(self) -> str:
        return "No PDF pages selected."

    def process_pdf_pages(
        self,
        start_frame: int = 0,
        end_frame: int = -1,
        step: int = 1,
        *,
        pred_worker: Any = None,
        stop_event: threading.Event | None = None,
        progress_callback: ProgressCallback | None = None,
        **_extra: Any,
    ) -> str:
        """Process 0-based PDF pages in ``[start_frame, end_frame]`` (inclusive)."""
        self.last_stopped = False
        worker = pred_worker if pred_worker is not None else self._pred_worker
        if not self.pdf_path.is_file():
            raise FileNotFoundError(f"PDF file not found: {self.pdf_path}")

        from annolid.core.media.pdf_render import import_pymupdf

        try:
            pymupdf = import_pymupdf(
                required=True,
                error_message=(
                    "PyMuPDF (pymupdf) is required for PDF processing. "
                    'Install it with `pip install "annolid[pdf]"`.'
                ),
            )
        except ImportError as exc:
            raise RuntimeError(
                "PyMuPDF (pymupdf) is required for PDF processing. "
                'Install it with `pip install "annolid[pdf]"`.'
            ) from exc

        self.result_store.ensure_dir()
        processed_pages = 0
        total_shapes = 0
        stopped = False
        step_val = max(1, int(step or 1))
        start_i = max(0, int(start_frame or 0))
        end_i = start_i
        total_pages = 0

        with pymupdf.open(str(self.pdf_path)) as doc:
            if bool(getattr(doc, "needs_pass", False)):
                auth = getattr(doc, "authenticate", None)
                unlocked = bool(auth("")) if callable(auth) else False
                if not unlocked:
                    raise RuntimeError(
                        "PDF file is password-protected and cannot be processed "
                        f"without a password: {self.pdf_path}"
                    )
            total_pages = int(getattr(doc, "page_count", len(doc)))
            if total_pages <= 0:
                self.last_frames_processed = 0
                self.last_shapes_count = 0
                self.last_start_frame = 0
                self.last_end_frame = -1
                return self.empty_range_message()

            end_i = (
                total_pages - 1
                if int(end_frame) < 0
                else min(total_pages - 1, int(end_frame))
            )
            if end_i < start_i:
                self.last_frames_processed = 0
                self.last_shapes_count = 0
                self.last_start_frame = start_i
                self.last_end_frame = end_i
                return self.empty_range_message()

            targets = list(range(start_i, end_i + 1, step_val))
            n_targets = len(targets)
            planned_end = targets[-1] if targets else end_i
            self.last_start_frame = start_i
            self.last_end_frame = -1

            self.on_start(
                start_frame=start_i,
                end_frame=planned_end,
                step=step_val,
                total_pages=total_pages,
                dpi=self.dpi,
                progress_callback=progress_callback,
            )

            with self.result_store.session(
                flush_every=self.flush_every,
                flush_interval_s=self.flush_interval_s,
            ):
                for pos, page_idx in enumerate(targets, start=1):
                    if self.should_stop(worker, stop_event):
                        stopped = True
                        break
                    fitz_page = doc.load_page(page_idx)
                    page_num = page_idx + 1
                    output, width_px, height_px = self.infer_page(
                        fitz_page,
                        page_index=page_idx,
                        page_number=page_num,
                        total_pages=total_pages,
                        dpi=self.dpi,
                        progress_callback=progress_callback,
                    )
                    if not isinstance(output, FramePredictionOutput):
                        output = FramePredictionOutput(shapes=list(output or []))

                    saved_payload: dict[str, Any] | None = None
                    if not output.skip_write:
                        saved_payload = self.result_store.write_frame(
                            page_idx,
                            output.shapes,
                            width=int(width_px),
                            height=int(height_px),
                            merge=self.merge_existing,
                            replace_predicate=self.replace_predicate,
                            caption=output.caption,
                            preserve_existing_caption=True,
                            flags=output.flags,
                            other_data=output.other_data,
                        )

                    processed_pages += 1
                    total_shapes += len(output.shapes)
                    self.last_end_frame = max(self.last_end_frame, page_idx)
                    self.on_page_saved(page_idx, output, saved_payload)

                    pct = int(round((pos / max(1, n_targets)) * 100.0))
                    self._report_progress(worker, pct)
                    if progress_callback is not None:
                        progress_callback(
                            pos,
                            n_targets,
                            f"{self.progress_label} {page_num}/{total_pages} ({pos}/{n_targets})",
                        )

        self.last_frames_processed = processed_pages
        self.last_shapes_count = total_shapes
        self.last_stopped = stopped
        self.last_output_paths = {"store": self.result_store.store_path}

        custom_msg = self.on_complete(
            processed_pages=processed_pages,
            total_shapes=total_shapes,
            start_frame=start_i,
            end_frame=self.last_end_frame,
            step=step_val,
            total_pages=total_pages,
            dpi=self.dpi,
            stopped=stopped,
        )
        if stopped:
            return "Stopped"
        if custom_msg:
            return custom_msg
        return (
            f"PDF processing completed: {processed_pages} page(s), "
            f"{total_shapes} shape(s)."
        )

    # Alias so video-oriented PredictionModelAdapters invoke PDFs identically.
    process_video_frames = process_pdf_pages


__all__ = [
    "BasePdfPageProcessor",
    "BaseVideoFrameProcessor",
    "FramePredictionOutput",
    "FrameResultStore",
    "ProgressCallback",
    "ShapePredicate",
]
