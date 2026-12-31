"""CV2 video inference, annotated video rendering, and DINO-KpSeg video runner mixin."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from annolid.utils.logger import logger
from annolid.utils.video_probe import probe_capture_metadata
from annolid.yolo import is_exported_yolo_model, is_yoloe_model

__all__ = ["YoloVideoRunnerMixin"]


def _resolve_cv2_video_bounds(
    cap: Any,
    source: str,
    *,
    start_frame: int,
    end_frame: Optional[int],
    step: int,
    cv2_module: Any,
) -> tuple[int, int, Optional[int], int, int, float]:
    """Compute normalized ``(total_frames, start, end, step, total_steps, out_fps)`` for CV2 video inference."""
    meta = probe_capture_metadata(cap, source, default_fps=30.0, cv2_module=cv2_module)
    total_frames = meta.frame_count
    fps = meta.fps
    resolved_start = max(0, int(start_frame))
    resolved_end = None if (end_frame is None or int(end_frame) < 0) else int(end_frame)
    if total_frames > 0 and resolved_end is not None:
        resolved_end = min(resolved_end, total_frames - 1)
    if resolved_end is not None:
        max_frames = max(0, resolved_end - resolved_start + 1)
    elif total_frames > 0:
        max_frames = max(0, total_frames - resolved_start)
    else:
        max_frames = 0
    resolved_step = max(1, abs(int(step)))
    total_steps = (
        max(1, (max_frames + resolved_step - 1) // resolved_step) if max_frames else 0
    )
    out_fps = max(1.0, fps / float(resolved_step))
    return (
        total_frames,
        resolved_start,
        resolved_end,
        resolved_step,
        total_steps,
        out_fps,
    )


class _AnnotatedVideoSink:
    """Lazy atomic MP4 writer for optional annotated YOLO video output."""

    def __init__(
        self,
        owner: YoloVideoRunnerMixin,
        output_path: Optional[Path],
        *,
        out_fps: float,
        cv2_module: Any,
    ) -> None:
        self._owner = owner
        self.output_path = Path(output_path) if output_path is not None else None
        self._out_fps = float(out_fps)
        self._cv2 = cv2_module
        self.writer: Any = None
        self.tmp_video_path: Optional[Path] = None
        self._failed = False

    def write(self, frame_bgr: np.ndarray, result_obj: Any) -> None:
        if self.output_path is None or self._failed:
            return
        try:
            rendered = self._owner._render_annotated_frame(frame_bgr, result_obj)
            if self.writer is None:
                self.output_path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    dir=str(self.output_path.parent),
                    prefix=f".{self.output_path.stem}.",
                    suffix=self.output_path.suffix or ".mp4",
                    delete=False,
                ) as handle:
                    self.tmp_video_path = Path(handle.name)
                h, w = rendered.shape[:2]
                writer = self._cv2.VideoWriter(
                    str(self.tmp_video_path),
                    self._cv2.VideoWriter_fourcc(*"mp4v"),
                    self._out_fps,
                    (w, h),
                )
                if not writer.isOpened():
                    logger.warning(
                        "Unable to open annotated video writer at %s",
                        self.output_path,
                    )
                    writer.release()
                    self._failed = True
                    try:
                        self.tmp_video_path.unlink(missing_ok=True)
                    except OSError as exc:
                        logger.debug(
                            "Failed removing unopened temp video %s: %s",
                            self.tmp_video_path,
                            exc,
                        )
                    self.tmp_video_path = None
                    return
                self.writer = writer
            if self.writer is not None and self.writer.isOpened():
                self.writer.write(rendered)
        except Exception as exc:
            logger.debug("Failed to write annotated video frame: %s", exc)

    def finalize(self, *, completed_cleanly: bool, stopped: bool) -> None:
        self._owner._finalize_annotated_video(
            self.writer,
            self.tmp_video_path,
            self.output_path,
            completed_cleanly=completed_cleanly,
            stopped=stopped,
        )


class YoloVideoRunnerMixin:
    """Run frame-by-frame CV2 YOLO and DINO-KpSeg video inference with optional video output."""

    def _run_dino_kpseg_inference(
        self,
        source: str,
        *,
        output_directory: Path,
        pred_worker=None,
        stop_event=None,
        visual_prompts: dict = None,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        step: int = 1,
        skip_existing: bool = True,
        progress_callback=None,
    ) -> str:
        import cv2

        should_stop = self._make_stop_checker(
            pred_worker=pred_worker, stop_event=stop_event
        )

        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            return f"Error: unable to open {source}"

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        start_frame = max(0, int(start_frame))
        end_frame = (
            None if (end_frame is None or int(end_frame) < 0) else int(end_frame)
        )
        if total_frames > 0 and end_frame is not None:
            end_frame = min(end_frame, total_frames - 1)
        if end_frame is not None:
            max_frames = max(0, end_frame - start_frame + 1)
        elif total_frames > 0:
            max_frames = max(0, total_frames - start_frame)
        else:
            max_frames = 0
        step = max(1, abs(int(step)))
        total_steps = max(1, (max_frames + step - 1) // step) if max_frames else 0
        processed_steps = 0

        stopped = False
        try:
            if int(start_frame) > 0:
                if not self._seek_capture_to_frame(cap, int(start_frame)):
                    logger.warning(
                        "Could not seek DinoKPSEG capture to start_frame=%d (total_frames=%d); aborting to avoid misaligned frame indices.",
                        int(start_frame),
                        total_frames,
                    )
                    if total_frames > 0 and int(start_frame) < total_frames:
                        return (
                            f"Error: failed seeking to start frame {int(start_frame)}"
                        )
                    return f"Done#{self.frame_count}"
            frame_index = int(start_frame)
            while True:
                if should_stop():
                    stopped = True
                    break
                if end_frame is not None and frame_index > int(end_frame):
                    break
                if bool(skip_existing) and self._frame_is_already_processed(
                    output_directory, frame_index=int(frame_index)
                ):
                    ok = cap.grab()
                    if not ok:
                        break
                    self.frame_count += 1
                    processed_steps += 1
                    self._invoke_progress_callback(
                        progress_callback,
                        processed_steps,
                        total_steps,
                        context="skipped DinoKPSEG frame",
                    )
                    if int(step) > 1:
                        for _ in range(int(step) - 1):
                            frame_index += 1
                            if end_frame is not None and frame_index > int(end_frame):
                                break
                            if should_stop():
                                stopped = True
                                break
                            if not cap.grab():
                                break
                        if stopped:
                            break
                    frame_index += 1
                    continue
                ok, frame = cap.read()
                if not ok:
                    break
                frame_shape = (frame.shape[0], frame.shape[1], 3)
                bboxes = None
                instance_ids = None
                if visual_prompts is not None:
                    bboxes = visual_prompts.get("bboxes")
                    instance_ids = visual_prompts.get("instance_ids")
                prompt_shapes = self._load_prompt_shapes(
                    output_directory, frame_index=int(frame_index)
                )
                instance_masks = self._instance_masks_from_shapes(
                    prompt_shapes, frame_hw=(int(frame_shape[0]), int(frame_shape[1]))
                )
                annotations = self.extract_dino_kpseg_results(
                    frame,
                    bboxes=bboxes,
                    instance_masks=instance_masks,
                    instance_ids=instance_ids,
                )
                self.save_yolo_to_labelme(
                    annotations,
                    frame_shape,
                    output_directory,
                    frame_index=frame_index,
                )
                self.frame_count += 1
                processed_steps += 1
                self._invoke_progress_callback(
                    progress_callback,
                    processed_steps,
                    total_steps,
                    context="DinoKPSEG inference",
                )

                if int(step) > 1:
                    for _ in range(int(step) - 1):
                        frame_index += 1
                        if end_frame is not None and frame_index > int(end_frame):
                            break
                        if should_stop():
                            stopped = True
                            break
                        ok = cap.grab()
                        if not ok:
                            break
                    if stopped:
                        break
                frame_index += 1
        finally:
            cap.release()

        if stopped:
            return f"Stopped#{self.frame_count}"
        return f"Done#{self.frame_count}"

    @staticmethod
    def _render_annotated_frame(frame_bgr: np.ndarray, result_obj: Any) -> np.ndarray:
        import cv2

        rendered = (
            result_obj.plot()
            if result_obj is not None and hasattr(result_obj, "plot")
            else frame_bgr
        )
        if rendered is None:
            return frame_bgr
        if not isinstance(rendered, np.ndarray):
            # Ultralytics classification plot() can return a PIL.Image.
            return cv2.cvtColor(np.asarray(rendered.convert("RGB")), cv2.COLOR_RGB2BGR)
        return rendered

    @staticmethod
    def _finalize_annotated_video(
        writer: Any,
        tmp_video_path: Optional[Path],
        video_out_path: Optional[Path],
        *,
        completed_cleanly: bool,
        stopped: bool,
    ) -> None:
        if writer is not None:
            try:
                writer.release()
            except Exception as exc:
                logger.debug(
                    "Failed releasing annotated video writer: %s",
                    exc,
                    exc_info=True,
                )
        if tmp_video_path is None or video_out_path is None:
            return
        if completed_cleanly and not stopped and tmp_video_path.is_file():
            try:
                os.replace(tmp_video_path, video_out_path)
            except OSError:
                logger.warning(
                    "Failed atomically replacing annotated video %s; removing temp file %s",
                    video_out_path,
                    tmp_video_path,
                    exc_info=True,
                )
                try:
                    tmp_video_path.unlink(missing_ok=True)
                except OSError as exc:
                    logger.debug(
                        "Failed removing temporary annotated video %s: %s",
                        tmp_video_path,
                        exc,
                    )
        else:
            try:
                tmp_video_path.unlink(missing_ok=True)
            except OSError as exc:
                logger.debug(
                    "Failed removing temporary annotated video %s: %s",
                    tmp_video_path,
                    exc,
                )

    def _run_yolo_video_inference_cv2(
        self,
        source: str,
        *,
        output_directory: Path,
        pred_worker=None,
        stop_event=None,
        visual_prompts: dict = None,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        step: int = 1,
        skip_existing: bool = True,
        progress_callback=None,
        enable_tracking: bool = True,
        tracker: Optional[str] = None,
        save_pose_bbox: Optional[bool] = None,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        max_det: Optional[int] = None,
        device: Optional[str] = None,
        half: Optional[bool] = None,
        retina_masks: Optional[bool] = None,
        agnostic_nms: Optional[bool] = None,
        augment: Optional[bool] = None,
        classes: Optional[Sequence[int]] = None,
        kpt_conf: Optional[float] = None,
        batch_size: int = 1,
        save_video_path: Optional[Path] = None,
    ) -> str:
        import cv2

        started_mono = time.monotonic()
        should_stop = self._make_stop_checker(
            pred_worker=pred_worker, stop_event=stop_event
        )

        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            return f"Error: unable to open {source}"

        (
            total_frames,
            start_frame,
            end_frame,
            step,
            total_steps,
            out_fps,
        ) = _resolve_cv2_video_bounds(
            cap,
            str(source),
            start_frame=start_frame,
            end_frame=end_frame,
            step=step,
            cv2_module=cv2,
        )
        processed_steps = 0

        infer_kwargs = self._build_ultralytics_infer_kwargs(
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=max_det,
            device=device,
            half=half,
            retina_masks=retina_masks,
            agnostic_nms=agnostic_nms,
            augment=augment,
            classes=classes,
            stream=False,
        )

        # Cache visual prompt predictor class once instead of importing every frame.
        vp_predictor = None
        if visual_prompts is not None and is_yoloe_model(self.model_name):
            try:
                vp_predictor = self._load_yoloe_vp_predictor()
            except Exception as exc:
                logger.warning(
                    "YOLOE visual prompt predictor unavailable; falling back to plain predict(): %s",
                    exc,
                )
                visual_prompts = None

        exported_static = is_exported_yolo_model(getattr(self, "model_name", ""))
        use_batching = (
            int(batch_size or 1) > 1
            and not enable_tracking
            and not bool(getattr(self, "_is_coreml", False))
            and not exported_static
            and visual_prompts is None
        )
        effective_batch = max(1, int(batch_size or 1)) if use_batching else 1

        video_sink = _AnnotatedVideoSink(
            self,
            save_video_path,
            out_fps=out_fps,
            cv2_module=cv2,
        )

        processed_ok = 0
        skipped_frames = 0
        failed_frames = 0
        consecutive_failures = 0
        last_error: Optional[str] = None
        fatal_error: Optional[str] = None

        def _flush_batch(pending: List[Tuple[int, np.ndarray]]) -> None:
            nonlocal \
                processed_steps, \
                processed_ok, \
                failed_frames, \
                consecutive_failures, \
                last_error, \
                fatal_error
            if not pending:
                return
            batch_frames = [item[1] for item in pending]
            batch_results: List[object] = []
            batch_failed = False
            try:
                raw_results = self.model.predict(batch_frames, **infer_kwargs)
                if isinstance(raw_results, (list, tuple)):
                    batch_results = list(raw_results)
                else:
                    batch_results = list(raw_results or [])
            except Exception as exc:
                batch_failed = True
                last_error = str(exc)
                logger.error(
                    "Batched YOLO inference failed for frames %s..%s: %s",
                    pending[0][0],
                    pending[-1][0],
                    exc,
                    exc_info=True,
                )
                if isinstance(exc, (MemoryError, ValueError, TypeError)):
                    fatal_error = last_error
                batch_results = [None] * len(pending)

            for idx_in_batch, (f_idx, f_bgr) in enumerate(pending):
                frame_shape = (f_bgr.shape[0], f_bgr.shape[1], 3)
                res_obj = (
                    batch_results[idx_in_batch]
                    if idx_in_batch < len(batch_results)
                    else None
                )
                frame_failed = batch_failed or (res_obj is None)
                annotations = []
                cls_flags = None
                cls_other = None
                if not frame_failed and res_obj is not None:
                    try:
                        annotations = self.extract_yolo_results(
                            res_obj,
                            save_bbox=self._should_save_yolo_bbox(
                                res_obj, save_pose_bbox
                            ),
                            kpt_conf=kpt_conf,
                        )
                        cls_flags, cls_other = self._extract_classification_metadata(
                            res_obj
                        )
                    except Exception as exc:
                        frame_failed = True
                        last_error = str(exc)
                        logger.error(
                            "Failed extracting YOLO results at frame %s: %s",
                            f_idx,
                            exc,
                            exc_info=True,
                        )
                video_sink.write(f_bgr, res_obj)
                if not frame_failed:
                    save_kwargs: Dict[str, Any] = {"frame_index": f_idx}
                    if cls_flags is not None:
                        save_kwargs["flags"] = cls_flags
                    if cls_other is not None:
                        save_kwargs["other_data"] = cls_other
                    self.save_yolo_to_labelme(
                        annotations,
                        frame_shape,
                        output_directory,
                        **save_kwargs,
                    )
                    processed_ok += 1
                    consecutive_failures = 0
                else:
                    failed_frames += 1
                    consecutive_failures += 1
                self.frame_count += 1
                processed_steps += 1
                self._invoke_progress_callback(
                    progress_callback,
                    processed_steps,
                    total_steps,
                    context="batched YOLO inference",
                )
            pending.clear()
            if consecutive_failures >= 5 and processed_ok == 0 and last_error:
                fatal_error = last_error

        stopped = False
        pending_batch: List[Tuple[int, np.ndarray]] = []
        last_inferred_frame: Optional[int] = None
        completed_cleanly = False
        try:
            if int(start_frame) > 0:
                if not self._seek_capture_to_frame(cap, int(start_frame)):
                    logger.warning(
                        "Could not seek YOLO capture to start_frame=%d (total_frames=%d); aborting to avoid misaligned frame indices.",
                        int(start_frame),
                        total_frames,
                    )
                    if total_frames > 0 and int(start_frame) < total_frames:
                        fatal_error = (
                            f"Failed seeking video to start frame {int(start_frame)}"
                        )
                    else:
                        completed_cleanly = True
            frame_index = int(start_frame)
            while not completed_cleanly:
                if fatal_error is not None:
                    break
                if should_stop():
                    stopped = True
                    break
                if end_frame is not None and frame_index > int(end_frame):
                    break
                if bool(skip_existing) and self._frame_is_already_processed(
                    output_directory, frame_index=int(frame_index)
                ):
                    ok = cap.grab()
                    if not ok:
                        break
                    skipped_frames += 1
                    self.frame_count += 1
                    processed_steps += 1
                    self._invoke_progress_callback(
                        progress_callback,
                        processed_steps,
                        total_steps,
                        context="skipped YOLO frame",
                    )
                    if step > 1:
                        for _ in range(step - 1):
                            frame_index += 1
                            if end_frame is not None and frame_index > int(end_frame):
                                break
                            if should_stop():
                                stopped = True
                                break
                            if not cap.grab():
                                break
                        if stopped:
                            break
                    frame_index += 1
                    continue

                ok, frame = cap.read()
                if not ok:
                    break

                if use_batching:
                    pending_batch.append((int(frame_index), frame))
                    if len(pending_batch) >= effective_batch:
                        _flush_batch(pending_batch)
                else:
                    # Reset tracker across non-contiguous frame skips so Kalman filter
                    # velocity predictions do not jump across skipped gaps.
                    if (
                        enable_tracking
                        and last_inferred_frame is not None
                        and (int(frame_index) - int(last_inferred_frame)) > step
                    ):
                        self.reset_tracker(clear_callbacks=False)

                    frame_shape = (frame.shape[0], frame.shape[1], 3)
                    annotations = []
                    cls_flags = None
                    cls_other = None
                    res_obj = None
                    frame_failed = False
                    try:
                        results = self._run_ultralytics_call(
                            frame,
                            infer_kwargs=infer_kwargs,
                            enable_tracking=enable_tracking,
                            tracker=tracker,
                            visual_prompts=visual_prompts,
                            vp_predictor=vp_predictor,
                            persist_tracker=True,
                        )
                        if isinstance(results, (list, tuple)) and results:
                            res_obj = results[0]
                            annotations = self.extract_yolo_results(
                                res_obj,
                                save_bbox=self._should_save_yolo_bbox(
                                    res_obj, save_pose_bbox
                                ),
                                kpt_conf=kpt_conf,
                            )
                            cls_flags, cls_other = (
                                self._extract_classification_metadata(res_obj)
                            )
                    except Exception as exc:
                        frame_failed = True
                        last_error = str(exc)
                        logger.error(
                            "YOLO inference failed at frame %s: %s",
                            frame_index,
                            exc,
                            exc_info=True,
                        )
                        if isinstance(exc, (MemoryError, ValueError, TypeError)):
                            fatal_error = last_error
                        annotations = []

                    video_sink.write(frame, res_obj)
                    # Only mark the frame as processed when inference succeeded so
                    # skip_existing=True resumes retry failed frames instead of skipping them.
                    if not frame_failed:
                        save_kwargs = {"frame_index": frame_index}
                        if cls_flags is not None:
                            save_kwargs["flags"] = cls_flags
                        if cls_other is not None:
                            save_kwargs["other_data"] = cls_other
                        self.save_yolo_to_labelme(
                            annotations,
                            frame_shape,
                            output_directory,
                            **save_kwargs,
                        )
                        processed_ok += 1
                        consecutive_failures = 0
                        last_inferred_frame = int(frame_index)
                    else:
                        failed_frames += 1
                        consecutive_failures += 1
                        if consecutive_failures >= 5 and processed_ok == 0:
                            fatal_error = last_error
                    self.frame_count += 1
                    processed_steps += 1
                    self._invoke_progress_callback(
                        progress_callback,
                        processed_steps,
                        total_steps,
                        context="YOLO frame inference",
                    )

                if step > 1:
                    for _ in range(step - 1):
                        frame_index += 1
                        if end_frame is not None and frame_index > int(end_frame):
                            break
                        if should_stop():
                            stopped = True
                            break
                        ok = cap.grab()
                        if not ok:
                            break
                    if stopped:
                        break
                frame_index += 1

            if pending_batch and not stopped and fatal_error is None:
                _flush_batch(pending_batch)
            completed_cleanly = (fatal_error is None) and not (
                failed_frames > 0 and processed_ok == 0 and skipped_frames == 0
            )
        finally:
            cap.release()
            self.reset_tracker(clear_callbacks=True)
            video_sink.finalize(
                completed_cleanly=completed_cleanly,
                stopped=stopped,
            )

        elapsed = max(0.0, time.monotonic() - started_mono)
        self.last_run_summary = {
            "processed_frames": int(processed_ok),
            "skipped_frames": int(skipped_frames),
            "failed_frames": int(failed_frames),
            "total_detections": int(self.detection_count),
            "stopped": bool(stopped),
            "task": self._effective_yolo_task() or "detect",
            "elapsed_sec": elapsed,
            "last_error": last_error,
        }

        if fatal_error is not None or (
            failed_frames > 0 and processed_ok == 0 and skipped_frames == 0
        ):
            return f"Error: YOLO inference failed ({last_error or 'unknown error'})"
        if stopped:
            return f"Stopped#{self.frame_count}"
        return f"Done#{self.frame_count}"
