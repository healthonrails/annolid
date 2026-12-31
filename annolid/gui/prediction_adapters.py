"""Pluggable GUI prediction adapter registry and helpers.

Decouples model-specific video/image prediction setup and completion behavior
from :class:`annolid.gui.mixins.prediction_execution_mixin.PredictionExecutionMixin`.

Adding a new frame-wise AI model with full AI-dropdown selection, background
``Pred`` execution, Cutie-style ``AnnotationStore`` saving/reloading, and
optional single-image inference requires only a single call to
:func:`register_video_frame_model` (or registering a custom
:class:`PredictionModelAdapter` via :func:`register_prediction_adapter`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import inspect
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from qtpy import QtCore, QtWidgets

from annolid.gui.models_registry import (
    ModelConfig,
    infer_model_family,
    register_ai_model,
    unregister_ai_model,
)
from annolid.utils.logger import logger

ProcessorFactory = Callable[["PredictionContext"], Any]
FrameInferFn = Callable[..., Any]
ImageInferFn = Callable[[Any, "PredictionContext"], Sequence[Mapping[str, Any]]]


@dataclass
class PredictionContext:
    """Normalized GUI state passed to prediction model adapters."""

    window: Any
    model_config: Optional[ModelConfig]
    model_identifier: str
    model_weight: str
    model_family: str
    text_prompt: str = ""
    video_file: Optional[str] = None
    pdf_file: Optional[str] = None
    video_results_folder: Optional[Path] = None
    frame_number: int = 0
    num_frames: int = 0
    step_size: int = 1
    forced_start_frame: Optional[int] = None
    forced_end_frame: Optional[int] = None
    persist_json: bool = False
    to_frame: int = 60

    def active_pdf_path(self) -> Optional[str]:
        """Return the active PDF path (canvas page-stack or open PDF viewer)."""
        if self.video_file and Path(self.video_file).suffix.lower() == ".pdf":
            return str(self.video_file)
        if self.pdf_file and Path(self.pdf_file).suffix.lower() == ".pdf":
            return str(self.pdf_file)
        return None

    def is_pdf_target(self) -> bool:
        """Return True when the current prediction target is a PDF document."""
        if self.video_file:
            return Path(self.video_file).suffix.lower() == ".pdf"
        return bool(self.pdf_file and Path(self.pdf_file).suffix.lower() == ".pdf")

    def ensure_results_folder(self) -> Path:
        """Resolve, create, and sync ``window.video_results_folder``."""
        if self.video_results_folder is not None:
            results_dir = Path(self.video_results_folder).expanduser()
        elif self.video_file:
            results_dir = Path(self.video_file).expanduser().with_suffix("")
        elif self.pdf_file:
            results_dir = Path(self.pdf_file).expanduser().with_suffix("")
        else:
            raise ValueError(
                "Cannot determine results folder without video_file or pdf_file."
            )
        results_dir.mkdir(parents=True, exist_ok=True)
        self.video_results_folder = results_dir
        try:
            self.window.video_results_folder = results_dir
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed setting window.video_results_folder to %s",
                results_dir,
                exc_info=True,
            )
        return results_dir

    def compute_frame_window(
        self,
        *,
        default_start_from_current: bool = True,
    ) -> tuple[int, int, int, int]:
        """Return ``(start_frame, end_frame, step, last_sampled)`` (inclusive)."""
        step = max(1, int(self.step_size or 1))
        if self.forced_start_frame is not None:
            start_frame = max(0, int(self.forced_start_frame))
        elif default_start_from_current:
            start_frame = max(0, int(self.frame_number or 0))
        else:
            start_frame = max(0, int(self.frame_number or 0) + 1)

        known_total = int(self.num_frames or 0)
        if known_total > 0:
            last_frame = known_total - 1
            if self.forced_end_frame is not None:
                end_frame = min(max(0, int(self.forced_end_frame)), last_frame)
            else:
                end_frame = last_frame
        elif self.forced_end_frame is not None:
            end_frame = max(0, int(self.forced_end_frame))
        else:
            # Unknown container frame count: pass -1 so processors stream to EOF.
            return start_frame, -1, step, -1

        if end_frame < start_frame:
            last_sampled = start_frame
        else:
            last_sampled = start_frame + ((end_frame - start_frame) // step) * step
        return start_frame, end_frame, step, last_sampled


@dataclass
class PredictionPlan:
    """Executable background worker plan returned by a :class:`PredictionModelAdapter`."""

    task_function: Callable[..., Any]
    task_kwargs: dict[str, Any] = field(default_factory=dict)
    processor: Any = None
    is_video: bool = True
    watch_start_frame: Optional[int] = None
    run_start_frame: Optional[int] = None
    target_end_frame: Optional[int] = None
    auto_continue_to_end: bool = False
    bind_pred_worker: bool = False
    use_annotation_store_session: bool = True
    connect_tracking_signals: bool = True
    clear_caches_on_finish: bool = True
    reload_canvas_on_finish: bool = True
    finalize_message: str = "Prediction worker finished."
    failure_message: str = "Prediction failed."


class PredictionModelAdapter(ABC):
    """Strategy interface connecting an AI model family to the GUI ``Pred`` flow."""

    name: str = ""
    priority: int = 100

    @abstractmethod
    def matches(self, ctx: PredictionContext) -> bool:
        """Return True when this adapter owns prediction for ``ctx``."""

    def requires_seed_shapes(self, ctx: PredictionContext) -> bool:
        if ctx.model_config is not None:
            return bool(getattr(ctx.model_config, "requires_seed_shapes", True))
        return True

    def supports_single_image(self, ctx: PredictionContext) -> bool:
        if ctx.model_config is not None:
            return bool(getattr(ctx.model_config, "supports_image", False))
        return False

    def supports_video(self, ctx: PredictionContext) -> bool:
        if ctx.model_config is not None:
            return bool(getattr(ctx.model_config, "supports_video", True))
        return True

    def ensure_ready(self, ctx: PredictionContext) -> bool:
        """Perform any optional runtime/capability check before starting the worker."""
        capability = (
            str(getattr(ctx.model_config, "capability_key", "") or "").strip()
            if ctx.model_config is not None
            else ""
        )
        if not capability:
            return True
        from annolid.gui.runtime_installer import ensure_gui_capability

        title = (
            ctx.model_config.display_name
            if ctx.model_config is not None
            else ctx.model_identifier
        )
        return bool(ensure_gui_capability(ctx.window, capability, feature_title=title))

    def build_video_plan(self, ctx: PredictionContext) -> Optional[PredictionPlan]:
        return None

    def build_image_plan(self, ctx: PredictionContext) -> Optional[PredictionPlan]:
        return None

    def on_completed(
        self,
        ctx: PredictionContext,
        plan: PredictionPlan,
        result: Any,
        *,
        stopped: bool,
    ) -> None:
        """Optional hook called on the UI thread after worker completion."""


class PredictionAdapterRegistry:
    """Thread-safe registry of :class:`PredictionModelAdapter` instances."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._entries: dict[str, tuple[int, int, PredictionModelAdapter]] = {}
        self._seq = 0

    def register(
        self,
        adapter: PredictionModelAdapter,
        *,
        replace: bool = False,
    ) -> PredictionModelAdapter:
        key = str(getattr(adapter, "name", "") or "").strip().lower()
        if not key:
            raise ValueError("PredictionModelAdapter.name must be non-empty.")
        with self._lock:
            if key in self._entries and not replace:
                raise ValueError(
                    f"Prediction adapter {adapter.name!r} is already registered."
                )
            self._seq += 1
            self._entries[key] = (int(adapter.priority), self._seq, adapter)
        return adapter

    def unregister(self, name: str) -> bool:
        key = str(name or "").strip().lower()
        if not key:
            return False
        with self._lock:
            return self._entries.pop(key, None) is not None

    def list_adapters(self) -> tuple[PredictionModelAdapter, ...]:
        with self._lock:
            ordered = sorted(
                self._entries.values(), key=lambda item: (item[0], item[1])
            )
            return tuple(item[2] for item in ordered)

    def resolve(self, ctx: PredictionContext) -> Optional[PredictionModelAdapter]:
        for adapter in self.list_adapters():
            try:
                if adapter.matches(ctx):
                    return adapter
            except Exception:
                logger.debug(
                    "Prediction adapter %r failed during matches().",
                    getattr(adapter, "name", adapter),
                    exc_info=True,
                )
        return None


def _apply_shape_dicts_to_canvas(
    window: Any,
    shape_dicts: Sequence[Any],
    *,
    replace_predicate: Optional[Callable[[Any], bool]] = None,
) -> int:
    """Materialize canonical LabelMe shape dicts onto ``window.canvas``."""
    from annolid.annotation.shape_io import deserialize_shape_record
    from annolid.gui.shape import Shape

    canvas = getattr(window, "canvas", None)
    if canvas is None:
        return 0

    normalized_records: list[dict[str, Any]] = []
    pre_built_shapes: list[Any] = []
    for raw in shape_dicts:
        if isinstance(raw, Shape):
            pre_built_shapes.append(raw)
            continue
        if not isinstance(raw, Mapping):
            continue
        try:
            rec = deserialize_shape_record(raw)
        except Exception as exc:
            logger.warning("Skipping invalid prediction shape record: %s", exc)
            continue
        if not rec.get("points"):
            continue
        normalized_records.append(rec)

    materializer = getattr(window, "_materialize_label_shapes", None)
    if callable(materializer) and normalized_records:
        new_shapes = list(materializer(normalized_records))
    else:
        new_shapes = []
        for rec in normalized_records:
            shp = Shape(
                label=str(rec.get("label") or "object"),
                shape_type=str(rec.get("shape_type") or "polygon"),
                flags=dict(rec.get("flags") or {}),
                group_id=rec.get("group_id"),
                description=str(rec.get("description") or ""),
                mask=rec.get("mask"),
                visible=bool(rec.get("visible", True)),
                locked=bool(rec.get("locked", False)),
            )
            raw_point_labels = list(rec.get("point_labels") or [])
            for idx, pt in enumerate(rec.get("points") or []):
                pt_label = raw_point_labels[idx] if idx < len(raw_point_labels) else 1
                shp.addPoint(
                    QtCore.QPointF(float(pt[0]), float(pt[1])),
                    label=pt_label,
                )
            if raw_point_labels:
                shp._has_explicit_point_labels = True
            if rec.get("shared_vertex_ids"):
                shp.shared_vertex_ids = list(rec["shared_vertex_ids"])
            if rec.get("shared_edge_ids"):
                shp.shared_edge_ids = list(rec["shared_edge_ids"])
            if rec.get("other_data"):
                shp.other_data = dict(rec["other_data"])
            if hasattr(shp, "close"):
                shp.close()
            new_shapes.append(shp)

    new_shapes.extend(pre_built_shapes)

    existing_shapes = list(getattr(canvas, "shapes", None) or [])
    preserved = [
        s.copy()
        for s in existing_shapes
        if not (replace_predicate is not None and replace_predicate(s))
    ]
    removed_existing = len(preserved) != len(existing_shapes)
    window.loadShapes(preserved + new_shapes, replace=True)
    if (new_shapes or removed_existing) and callable(getattr(window, "setDirty", None)):
        window.setDirty()
    return len(new_shapes)


def _extract_active_image_for_prediction(window: Any) -> tuple[Any, Optional[str]]:
    """Return ``(rgb_array_or_path, source_path)`` for the currently open image."""
    from annolid.utils.qt2cv import convert_qt_image_to_rgb_cv_image

    img_src = None
    qimg = getattr(window, "image", None)
    if qimg is not None and hasattr(qimg, "isNull") and not qimg.isNull():
        img_src = convert_qt_image_to_rgb_cv_image(qimg).copy()
    elif getattr(window, "filename", None):
        img_src = str(window.filename)
    source_path = str(getattr(window, "filename", "") or "") or None
    return img_src, source_path


class OcriaPredictionAdapter(PredictionModelAdapter):
    """Built-in prediction adapter for ``OCRia-nano-1`` (video + standalone image)."""

    name = "ocria_nano_ocr"
    priority = 50

    def matches(self, ctx: PredictionContext) -> bool:
        if ctx.model_family == "ocr":
            return True
        return (
            infer_model_family(
                ctx.model_identifier, ctx.model_weight, config=ctx.model_config
            )
            == "ocr"
        )

    def requires_seed_shapes(self, ctx: PredictionContext) -> bool:
        return False

    def supports_single_image(self, ctx: PredictionContext) -> bool:
        return True

    @staticmethod
    def extract_roi_from_canvas(
        window: Any,
        text_prompt: str = "",
    ) -> Optional[tuple[int, int, int, int]]:
        """Extract an optional OCR ROI from an ``ocr_roi`` canvas shape or prompt."""
        canvas = getattr(window, "canvas", None)
        shapes = getattr(canvas, "shapes", None) or []
        for shp in shapes:
            lbl = str(getattr(shp, "label", "") or "").strip().lower()
            if lbl not in {"ocr_roi", "ocr roi", "ocr-roi"}:
                continue
            pts = getattr(shp, "points", None) or []
            if len(pts) < 2:
                continue
            xs = [float(p.x()) for p in pts]
            ys = [float(p.y()) for p in pts]
            x1, y1 = max(0, int(round(min(xs)))), max(0, int(round(min(ys))))
            x2, y2 = int(round(max(xs))), int(round(max(ys)))
            if x2 > x1 and y2 > y1:
                return (x1, y1, x2, y2)
        raw = str(text_prompt or "").strip()
        if raw:
            from annolid.domain.ocr import parse_roi

            try:
                return parse_roi(raw)
            except ValueError:
                return None
        return None

    @staticmethod
    def ensure_ocr_runtime(window: Any) -> bool:
        from annolid.services.ocr_service import ocr_status

        info = ocr_status()
        ort_ok = bool(info["runtimes"]["onnxruntime"]["available"])
        lp_ok = bool(info["runtimes"]["liteparse"]["available"])
        if ort_ok or lp_ok:
            return True
        from annolid.gui.runtime_installer import ensure_gui_capability

        return bool(
            ensure_gui_capability(window, "ocr", feature_title="OCRia-nano-1 OCR")
        )

    @staticmethod
    def ensure_pdf_runtime(window: Any) -> bool:
        from annolid.core.media.pdf_render import is_pymupdf_available

        if is_pymupdf_available():
            return True
        from annolid.gui.runtime_installer import ensure_gui_capability

        return bool(
            ensure_gui_capability(window, "pdf", feature_title="OCRia-nano-1 PDF OCR")
        )

    def ensure_ready(self, ctx: PredictionContext) -> bool:
        # Delegate to window method when present so host overrides/monkeypatches work.
        hook = getattr(ctx.window, "_ensure_ocr_runtime_for_prediction", None)
        ocr_ok = bool(hook()) if callable(hook) else self.ensure_ocr_runtime(ctx.window)
        if not ocr_ok:
            return False
        if ctx.is_pdf_target():
            pdf_hook = getattr(ctx.window, "_ensure_pdf_runtime_for_prediction", None)
            if callable(pdf_hook):
                return bool(pdf_hook())
            return self.ensure_pdf_runtime(ctx.window)
        return True

    def _build_pdf_plan(
        self,
        ctx: PredictionContext,
        pdf_path: str,
        *,
        canvas_stack_open: bool,
    ) -> Optional[PredictionPlan]:
        from annolid.services.ocr_service import OcriaPdfProcessor

        results_dir = ctx.ensure_results_folder()
        scan = getattr(ctx.window, "_scan_prediction_folder", None)
        if callable(scan):
            try:
                scan(str(results_dir))
            except (RuntimeError, OSError, ValueError, TypeError, AttributeError):
                logger.debug(
                    "Failed scanning PDF OCR results folder %s",
                    results_dir,
                    exc_info=True,
                )

        if canvas_stack_open:
            start_frame, end_frame, step, last_sampled = ctx.compute_frame_window(
                default_start_from_current=True
            )
            if ctx.num_frames and start_frame >= ctx.num_frames:
                try:
                    ctx.window.frame_number = int(ctx.num_frames) - 1
                except (RuntimeError, ValueError, TypeError, AttributeError):
                    logger.debug(
                        "Failed updating window.frame_number after completed PDF scan",
                        exc_info=True,
                    )
                QtWidgets.QMessageBox.information(
                    ctx.window,
                    ctx.window.tr("Prediction Complete"),
                    ctx.window.tr(
                        "All pages already have predictions. Delete or prune later "
                        "predictions if you want to rerun from an earlier page."
                    ),
                )
                return None
            roi_hook = getattr(ctx.window, "_extract_ocr_roi_from_canvas", None)
            ocr_roi = (
                roi_hook(ctx.text_prompt)
                if callable(roi_hook)
                else self.extract_roi_from_canvas(ctx.window, ctx.text_prompt)
            )
        else:
            # Launched directly while a PDF is open in PdfViewerWidget: OCR all pages
            # at step=1 and only honor explicit text-prompt ROIs (not stale canvas boxes).
            start_frame = 0
            end_frame = -1
            step = 1
            last_sampled = -1
            ocr_roi = None
            raw_prompt = str(ctx.text_prompt or "").strip()
            if raw_prompt:
                from annolid.domain.ocr import parse_roi

                try:
                    ocr_roi = parse_roi(raw_prompt)
                except ValueError:
                    ocr_roi = None

        render_dpi = int(
            getattr(getattr(ctx.window, "video_loader", None), "dpi", 200) or 200
        )
        if ocr_roi is not None:
            logger.info("Using OCR ROI %s for PDF '%s'.", ocr_roi, pdf_path)

        processor = OcriaPdfProcessor(
            pdf_path=pdf_path,
            results_folder=results_dir,
            dpi=render_dpi,
            roi=ocr_roi,
            persist_json=ctx.persist_json,
            replace_existing_ocr=True,
        )
        return PredictionPlan(
            task_function=processor.process_pdf_pages,
            task_kwargs={
                "start_frame": int(start_frame),
                "end_frame": int(end_frame),
                "step": int(step),
                "pred_worker": None,
            },
            processor=processor,
            is_video=True,
            watch_start_frame=int(start_frame) if canvas_stack_open else None,
            run_start_frame=int(start_frame),
            target_end_frame=int(last_sampled) if last_sampled >= 0 else None,
            auto_continue_to_end=False,
            bind_pred_worker=True,
            use_annotation_store_session=True,
            clear_caches_on_finish=True,
            reload_canvas_on_finish=bool(canvas_stack_open),
            finalize_message="PDF OCR prediction worker finished.",
            failure_message="PDF OCR prediction failed.",
        )

    def build_video_plan(self, ctx: PredictionContext) -> Optional[PredictionPlan]:
        if ctx.is_pdf_target():
            pdf_path = ctx.active_pdf_path()
            if pdf_path:
                return self._build_pdf_plan(ctx, pdf_path, canvas_stack_open=True)

        from annolid.services.ocr_service import OcriaVideoProcessor

        results_dir = ctx.ensure_results_folder()
        scan = getattr(ctx.window, "_scan_prediction_folder", None)
        if callable(scan):
            try:
                scan(str(results_dir))
            except (RuntimeError, OSError, ValueError, TypeError, AttributeError):
                logger.debug(
                    "Failed scanning video OCR results folder %s",
                    results_dir,
                    exc_info=True,
                )

        start_frame, end_frame, step, last_sampled = ctx.compute_frame_window(
            default_start_from_current=True
        )
        if ctx.num_frames and start_frame >= ctx.num_frames:
            try:
                ctx.window.frame_number = int(ctx.num_frames) - 1
            except (RuntimeError, ValueError, TypeError, AttributeError):
                logger.debug(
                    "Failed updating window.frame_number after completed video OCR scan",
                    exc_info=True,
                )
            QtWidgets.QMessageBox.information(
                ctx.window,
                ctx.window.tr("Prediction Complete"),
                ctx.window.tr(
                    "All frames already have predictions. Delete or prune later "
                    "predictions if you want to rerun from an earlier frame."
                ),
            )
            return None

        roi_hook = getattr(ctx.window, "_extract_ocr_roi_from_canvas", None)
        ocr_roi = (
            roi_hook(ctx.text_prompt)
            if callable(roi_hook)
            else self.extract_roi_from_canvas(ctx.window, ctx.text_prompt)
        )
        if ocr_roi is not None:
            logger.info(
                "Using OCR ROI %s for video '%s'.",
                ocr_roi,
                ctx.video_file,
            )

        processor = OcriaVideoProcessor(
            video_path=str(ctx.video_file),
            results_folder=results_dir,
            roi=ocr_roi,
            persist_json=ctx.persist_json,
            replace_existing_ocr=True,
        )
        return PredictionPlan(
            task_function=processor.process_video_frames,
            task_kwargs={
                "start_frame": int(start_frame),
                "end_frame": int(end_frame),
                "step": int(step),
                "pred_worker": None,
            },
            processor=processor,
            is_video=True,
            watch_start_frame=int(start_frame),
            run_start_frame=int(start_frame),
            target_end_frame=int(last_sampled) if last_sampled >= 0 else None,
            auto_continue_to_end=False,
            bind_pred_worker=True,
            use_annotation_store_session=True,
            clear_caches_on_finish=True,
            reload_canvas_on_finish=True,
            finalize_message="OCR prediction worker finished.",
            failure_message="OCR prediction failed.",
        )

    def build_image_plan(self, ctx: PredictionContext) -> Optional[PredictionPlan]:
        # If a PDF is open in the integrated PDF viewer (and no video/stack is open),
        # OCR the full PDF and save Cutie-style per-page annotations.
        active_pdf = ctx.active_pdf_path()
        if active_pdf:
            return self._build_pdf_plan(ctx, active_pdf, canvas_stack_open=False)

        from annolid.domain.ocr import OCROptions
        from annolid.services.ocr_service import ocr_image

        img_src, source_path = _extract_active_image_for_prediction(ctx.window)
        if img_src is None:
            QtWidgets.QMessageBox.information(
                ctx.window,
                ctx.window.tr("No Active Image"),
                ctx.window.tr(
                    "Open an image, video, or PDF before running OCRia-nano-1."
                ),
            )
            return None

        roi_hook = getattr(ctx.window, "_extract_ocr_roi_from_canvas", None)
        roi = (
            roi_hook(ctx.text_prompt)
            if callable(roi_hook)
            else self.extract_roi_from_canvas(ctx.window, ctx.text_prompt)
        )
        opts = OCROptions(roi=roi, auto_download=True)
        return PredictionPlan(
            task_function=ocr_image,
            task_kwargs={
                "source": img_src,
                "options": opts,
                "source_type": "image",
                "source_path": source_path,
            },
            processor=None,
            is_video=False,
            use_annotation_store_session=False,
            connect_tracking_signals=False,
            clear_caches_on_finish=False,
            reload_canvas_on_finish=False,
            finalize_message="OCR image prediction finished.",
            failure_message="OCR prediction failed.",
        )

    def on_completed(
        self,
        ctx: PredictionContext,
        plan: PredictionPlan,
        result: Any,
        *,
        stopped: bool,
    ) -> None:
        window = ctx.window
        if not plan.is_video:
            if result is not None and not stopped:
                apply_fn = getattr(window, "_apply_ocr_page_to_canvas", None)
                if callable(apply_fn):
                    added = int(apply_fn(result))
                else:
                    from annolid.domain.ocr import lines_to_labelme_shapes

                    shape_dicts = lines_to_labelme_shapes(
                        getattr(result, "lines", None) or (),
                        label_mode="fixed",
                        label_prefix="ocr_text",
                        shape_type="polygon",
                    )
                    added = _apply_shape_dicts_to_canvas(
                        window,
                        shape_dicts,
                        replace_predicate=lambda s: (
                            bool((getattr(s, "flags", None) or {}).get("ocr"))
                            or bool(
                                (getattr(s, "other_data", None) or {}).get("ocr_model")
                            )
                        ),
                    )
                bar = window.statusBar() if hasattr(window, "statusBar") else None
                if bar is not None:
                    bar.showMessage(
                        window.tr("OCRia-nano-1 added %d text box(es).") % added,
                        5000,
                    )
            return

        if stopped:
            return
        proc = plan.processor or getattr(window, "video_processor", None)
        outputs = dict(getattr(proc, "last_output_paths", None) or {})
        frames_done = int(getattr(proc, "last_frames_processed", 0) or 0)
        lines_done = int(getattr(proc, "last_total_lines", 0) or 0)
        is_pdf_run = ctx.is_pdf_target()

        # When PDF OCR was launched while in PDF viewer mode, open the PDF as a
        # navigable canvas page stack so per-page OCR boxes load automatically.
        if is_pdf_run and not ctx.video_file:
            pdf_path = ctx.active_pdf_path()
            if pdf_path:
                pdf_mgr = getattr(window, "pdf_manager", None)
                close_pdf = getattr(pdf_mgr, "close_pdf", None)
                if callable(close_pdf):
                    try:
                        close_pdf()
                    except (RuntimeError, TypeError, AttributeError):
                        logger.debug(
                            "Failed closing PDF viewer before opening OCR page stack",
                            exc_info=True,
                        )
                open_video = getattr(window, "openVideo", None)
                if callable(open_video):
                    try:
                        open_video(
                            from_video_list=True,
                            video_path=pdf_path,
                            programmatic_call=True,
                        )
                        if ctx.frame_number > 0 and callable(
                            getattr(window, "_show_frame_on_canvas", None)
                        ):
                            window._show_frame_on_canvas(int(ctx.frame_number))
                    except Exception:
                        logger.debug(
                            "Failed opening OCR-annotated PDF on canvas.",
                            exc_info=True,
                        )

        if is_pdf_run:
            ocr_pages = int(getattr(proc, "last_ocr_pages", 0) or 0)
            digital_pages = int(getattr(proc, "last_digital_pages", 0) or 0)
            summary_lines = [
                (
                    f"Processed {frames_done} page(s) "
                    f"({ocr_pages} OCR, {digital_pages} digital), "
                    f"detected {lines_done} text line(s)."
                ),
                "Per-page OCR annotations are loaded automatically on the canvas.",
            ]
            output_specs = (
                ("Annotations", "store"),
                ("Markdown", "markdown"),
                ("OCR CSV", "csv"),
                ("OCR JSON", "json"),
            )
            status_msg = (
                f"PDF OCR complete: {frames_done} page(s), {lines_done} line(s)."
            )
        else:
            summary_lines = [
                f"Processed {frames_done} frame(s), detected {lines_done} text line(s).",
                "Per-frame OCR annotations are loaded automatically on the video canvas.",
            ]
            output_specs = (
                ("Annotations", "store"),
                ("OCR CSV", "csv"),
                ("Subtitles (SRT)", "srt"),
                ("Markdown", "markdown"),
            )
            status_msg = f"OCR complete: {frames_done} frame(s), {lines_done} line(s)."

        for label, key in output_specs:
            out_p = outputs.get(key)
            if out_p:
                summary_lines.append(f"{label}: {out_p}")
        bar = window.statusBar() if hasattr(window, "statusBar") else None
        if bar is not None:
            bar.showMessage(status_msg, 6000)
        QtWidgets.QMessageBox.information(
            window,
            window.tr("OCR Complete"),
            "\n".join(summary_lines),
        )


class VideoFrameProcessorAdapter(PredictionModelAdapter):
    """Generic adapter for any :class:`BaseVideoFrameProcessor` or per-frame callable.

    Enables third-party or new built-in AI models to integrate into Annolid's
    AI dropdown, background ``Pred`` runner, Cutie-style ``AnnotationStore``
    persistence, and canvas auto-reload with a single registration call.
    """

    def __init__(
        self,
        *,
        name: str,
        processor_factory: ProcessorFactory,
        identifiers: Iterable[str] = (),
        families: Iterable[str] = (),
        image_infer_fn: Optional[ImageInferFn] = None,
        requires_seed_shapes: bool = False,
        default_start_from_current: bool = True,
        capability_key: str = "",
        image_replace_predicate: Optional[Callable[[Any], bool]] = None,
        show_completion_dialog: bool = False,
        completion_title: str = "Prediction Complete",
        priority: int = 80,
    ) -> None:
        self.name = str(name).strip()
        self.priority = int(priority)
        self._processor_factory = processor_factory
        self._identifiers = frozenset(
            str(item).strip().lower() for item in identifiers if str(item).strip()
        )
        self._families = frozenset(
            str(item).strip().lower() for item in families if str(item).strip()
        )
        self._image_infer_fn = image_infer_fn
        self._requires_seed_shapes = bool(requires_seed_shapes)
        self._default_start_from_current = bool(default_start_from_current)
        self._capability_key = str(capability_key or "").strip()
        self._image_replace_predicate = image_replace_predicate
        self._show_completion_dialog = bool(show_completion_dialog)
        self._completion_title = str(completion_title or "Prediction Complete")

    def matches(self, ctx: PredictionContext) -> bool:
        ident = str(ctx.model_identifier or "").strip().lower()
        fam = str(ctx.model_family or "").strip().lower()
        if ident and ident in self._identifiers:
            return True
        if fam and fam in self._families:
            return True
        return False

    def requires_seed_shapes(self, ctx: PredictionContext) -> bool:
        if ctx.model_config is not None:
            return bool(ctx.model_config.requires_seed_shapes)
        return self._requires_seed_shapes

    def supports_single_image(self, ctx: PredictionContext) -> bool:
        return self._image_infer_fn is not None

    def ensure_ready(self, ctx: PredictionContext) -> bool:
        cap = self._capability_key or (
            str(getattr(ctx.model_config, "capability_key", "") or "").strip()
            if ctx.model_config is not None
            else ""
        )
        if not cap:
            return True
        from annolid.gui.runtime_installer import ensure_gui_capability

        title = (
            ctx.model_config.display_name if ctx.model_config is not None else self.name
        )
        return bool(ensure_gui_capability(ctx.window, cap, feature_title=title))

    def build_video_plan(self, ctx: PredictionContext) -> Optional[PredictionPlan]:
        results_dir = ctx.ensure_results_folder()
        scan = getattr(ctx.window, "_scan_prediction_folder", None)
        if callable(scan):
            try:
                scan(str(results_dir))
            except (RuntimeError, OSError, ValueError, TypeError, AttributeError):
                logger.debug(
                    "Failed scanning prediction results folder %s",
                    results_dir,
                    exc_info=True,
                )

        start_frame, end_frame, step, last_sampled = ctx.compute_frame_window(
            default_start_from_current=self._default_start_from_current
        )
        if ctx.num_frames and start_frame >= ctx.num_frames:
            QtWidgets.QMessageBox.information(
                ctx.window,
                ctx.window.tr("Prediction Complete"),
                ctx.window.tr(
                    "All frames already have predictions. Delete or prune later "
                    "predictions if you want to rerun from an earlier frame."
                ),
            )
            return None

        processor = self._processor_factory(ctx)
        if processor is None:
            return None

        return PredictionPlan(
            task_function=processor.process_video_frames,
            task_kwargs={
                "start_frame": int(start_frame),
                "end_frame": int(end_frame),
                "step": int(step),
                "pred_worker": None,
            },
            processor=processor,
            is_video=True,
            watch_start_frame=int(start_frame),
            run_start_frame=int(start_frame),
            target_end_frame=int(last_sampled) if last_sampled >= 0 else None,
            auto_continue_to_end=False,
            bind_pred_worker=hasattr(processor, "set_pred_worker"),
            use_annotation_store_session=True,
            clear_caches_on_finish=True,
            reload_canvas_on_finish=True,
            finalize_message=f"{self.name} prediction worker finished.",
            failure_message=f"{self.name} prediction failed.",
        )

    def build_image_plan(self, ctx: PredictionContext) -> Optional[PredictionPlan]:
        if self._image_infer_fn is None:
            return None
        img_src, _source_path = _extract_active_image_for_prediction(ctx.window)
        if img_src is None:
            QtWidgets.QMessageBox.information(
                ctx.window,
                ctx.window.tr("No Active Image"),
                ctx.window.tr("Open an image or video before running prediction."),
            )
            return None
        infer_fn = self._image_infer_fn

        def _invoke_image_infer(image: Any, stop_event: Any = None) -> Any:
            try:
                sig = inspect.signature(infer_fn)
                params = sig.parameters
                has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
                positional = [
                    p
                    for p in params.values()
                    if p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                ]
                has_var_pos = any(
                    p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values()
                )
            except (TypeError, ValueError):
                return infer_fn(image, ctx)

            kwargs: dict[str, Any] = {}
            if "stop_event" in params or has_var_kw:
                kwargs["stop_event"] = stop_event
            if "ctx" in params and len(positional) < 2:
                kwargs["ctx"] = ctx
                return infer_fn(image, **kwargs)
            if len(positional) >= 2 or has_var_pos:
                return infer_fn(image, ctx, **kwargs)
            return infer_fn(image, **kwargs)

        return PredictionPlan(
            task_function=_invoke_image_infer,
            task_kwargs={"image": img_src},
            processor=None,
            is_video=False,
            use_annotation_store_session=False,
            connect_tracking_signals=False,
            clear_caches_on_finish=False,
            reload_canvas_on_finish=False,
            finalize_message=f"{self.name} image prediction finished.",
            failure_message=f"{self.name} prediction failed.",
        )

    def on_completed(
        self,
        ctx: PredictionContext,
        plan: PredictionPlan,
        result: Any,
        *,
        stopped: bool,
    ) -> None:
        window = ctx.window
        if not plan.is_video:
            if result is not None and not stopped:
                shape_dicts = result.shapes if hasattr(result, "shapes") else result
                added = _apply_shape_dicts_to_canvas(
                    window,
                    shape_dicts,
                    replace_predicate=self._image_replace_predicate,
                )
                bar = window.statusBar() if hasattr(window, "statusBar") else None
                if bar is not None:
                    bar.showMessage(
                        f"{self.name} added {added} shape(s).",
                        5000,
                    )
            return

        if stopped:
            return
        proc = plan.processor
        frames_done = int(getattr(proc, "last_frames_processed", 0) or 0)
        shapes_done = int(getattr(proc, "last_shapes_count", 0) or 0)
        bar = window.statusBar() if hasattr(window, "statusBar") else None
        if bar is not None:
            bar.showMessage(
                f"{self.name} complete: {frames_done} frame(s), {shapes_done} shape(s).",
                6000,
            )
        if self._show_completion_dialog:
            QtWidgets.QMessageBox.information(
                window,
                window.tr(self._completion_title),
                f"Processed {frames_done} frame(s), generated {shapes_done} shape(s).",
            )


PREDICTION_ADAPTER_REGISTRY = PredictionAdapterRegistry()
PREDICTION_ADAPTER_REGISTRY.register(OcriaPredictionAdapter())


def register_prediction_adapter(
    adapter: PredictionModelAdapter,
    *,
    replace: bool = False,
) -> PredictionModelAdapter:
    """Register a custom :class:`PredictionModelAdapter` globally."""
    return PREDICTION_ADAPTER_REGISTRY.register(adapter, replace=replace)


def unregister_prediction_adapter(name: str) -> bool:
    """Remove a registered :class:`PredictionModelAdapter` by name."""
    return PREDICTION_ADAPTER_REGISTRY.unregister(name)


def resolve_prediction_adapter(
    ctx: PredictionContext,
) -> Optional[PredictionModelAdapter]:
    """Resolve the highest-priority prediction adapter matching ``ctx``."""
    return PREDICTION_ADAPTER_REGISTRY.resolve(ctx)


def register_video_frame_model(
    config: ModelConfig,
    processor_factory: ProcessorFactory,
    *,
    image_infer_fn: Optional[ImageInferFn] = None,
    replace: bool = False,
    prepend: bool = False,
    default_start_from_current: bool = True,
    image_replace_predicate: Optional[Callable[[Any], bool]] = None,
    show_completion_dialog: bool = False,
    completion_title: str = "Prediction Complete",
    priority: int = 80,
) -> tuple[ModelConfig, VideoFrameProcessorAdapter]:
    """Register both a ``ModelConfig`` and its video/image prediction adapter in one call."""
    if not str(config.family or "").strip():
        config = ModelConfig(
            display_name=config.display_name,
            identifier=config.identifier,
            weight_file=config.weight_file,
            family=str(config.identifier).strip().lower(),
            category=config.category or "Custom models",
            recommended=config.recommended,
            requires_seed_shapes=config.requires_seed_shapes,
            supports_video=config.supports_video,
            supports_image=bool(config.supports_image or image_infer_fn is not None),
            capability_key=config.capability_key,
            description=config.description,
            status_provider=config.status_provider,
        )
    register_ai_model(config, replace=replace, prepend=prepend)
    adapter = VideoFrameProcessorAdapter(
        name=config.identifier,
        processor_factory=processor_factory,
        identifiers=(config.identifier,),
        families=(config.family,) if config.family else (),
        image_infer_fn=image_infer_fn,
        requires_seed_shapes=config.requires_seed_shapes,
        default_start_from_current=default_start_from_current,
        capability_key=config.capability_key,
        image_replace_predicate=image_replace_predicate,
        show_completion_dialog=show_completion_dialog,
        completion_title=completion_title,
        priority=priority,
    )
    register_prediction_adapter(adapter, replace=replace)
    return config, adapter


def unregister_video_frame_model(identifier: str) -> bool:
    """Unregister a model previously registered via :func:`register_video_frame_model`."""
    removed_model = unregister_ai_model(identifier)
    removed_adapter = unregister_prediction_adapter(identifier)
    return bool(removed_model or removed_adapter)


__all__ = [
    "OcriaPredictionAdapter",
    "PREDICTION_ADAPTER_REGISTRY",
    "PredictionAdapterRegistry",
    "PredictionContext",
    "PredictionModelAdapter",
    "PredictionPlan",
    "VideoFrameProcessorAdapter",
    "register_prediction_adapter",
    "register_video_frame_model",
    "resolve_prediction_adapter",
    "unregister_prediction_adapter",
    "unregister_video_frame_model",
]
