"""Batch Cutie video tracking worker thread."""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional

if TYPE_CHECKING:
    import torch
    import torch as _torch_typing

import cv2
from qtpy.QtCore import QThread, Signal

from annolid.gui.label_file import LabelFile
from annolid.gui.worker_common import PredictionWorker
from annolid.infrastructure.filesystem import (
    find_manual_labeled_json_files,
    get_frame_number_from_json,
)
from annolid.jobs.tracking_jobs import TrackingSegment
from annolid.services.tracking import (
    build_tracking_video_processor,
    create_cutie_engine,
    create_segmented_cutie_executor,
    has_tracking_completion_artifacts,
    run_tracking_video_frames,
)
from annolid.utils.devices import clear_device_cache
from annolid.utils.logger import logger


def _resolve_torch() -> Any:
    """Delegate to annolid.gui.workers._get_torch to honor facade monkeypatches."""
    import annolid.gui.workers as workers_mod

    return workers_mod._get_torch()


class TrackAllWorker(QThread):
    """Worker thread to process videos with Cutie tracking, ensuring one processor per video."""

    progress = Signal(int, str)  # Progress percentage and message
    finished = Signal(str)  # Completion message
    error = Signal(str)  # Error message

    # video_path, output_folder_path
    video_processing_started = Signal(str, str)
    # video_path (or output_folder_path)
    video_processing_finished = Signal(str)

    _SUPPORTED_VIDEO_SUFFIXES = frozenset(
        {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".m4v"}
    )

    def __init__(self, video_paths, config=None, parent=None):
        super().__init__(parent)
        self.logger = logging.getLogger(__name__)
        self._active_pred_worker: Optional[PredictionWorker] = None
        self.video_paths = self._validate_video_paths(video_paths)
        default_config = {
            "mem_every": 5,
            "epsilon_for_polygon": 2.0,
            "t_max_value": 5,
            "use_cpu_only": False,
            "auto_recovery_missing_instances": True,
            "save_video_with_color_mask": False,
            "compute_optical_flow": True,
            "optical_flow_backend": "farneback",  # farneback | farneback_torch | raft
            "has_occlusion": True,
        }
        self.config = {**default_config, **(config or {})}
        self.is_running = True

    def _validate_video_paths(self, video_paths):
        """Validate video paths and return a list of valid paths."""
        if not video_paths:
            raise ValueError("No video paths provided.")
        valid_paths = []
        for path in video_paths:
            path = Path(path)
            if path.is_file() and path.suffix.lower() in self._SUPPORTED_VIDEO_SUFFIXES:
                valid_paths.append(str(path))
            else:
                self.logger.warning(f"Invalid or non-existent video path: {path}")
        if not valid_paths:
            raise ValueError("No valid video files provided.")
        return valid_paths

    def _get_video_fps(self, video_path: Path) -> float:
        """Best-effort FPS lookup for a video file."""
        fps = 0.0
        cap = cv2.VideoCapture(str(video_path))
        try:
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        finally:
            cap.release()
        if fps <= 0.0:
            self.logger.warning(
                f"Unable to determine FPS for {video_path.name}; defaulting to 0.0."
            )
        return fps

    def _load_saved_segments(self, video_path: Path) -> List[TrackingSegment]:
        """Load persisted segments for a video if available."""
        sidecar_path = video_path.with_suffix(video_path.suffix + ".segments.json")
        if not sidecar_path.exists():
            return []

        try:
            with open(sidecar_path, "r", encoding="utf-8") as f:
                raw_segments = json.load(f)
        except Exception as exc:
            self.logger.error(
                f"Failed to read segments from {sidecar_path.name}: {exc}"
            )
            return []

        segments: List[TrackingSegment] = []
        fps_cache = None
        for entry in raw_segments or []:
            if not isinstance(entry, dict):
                continue
            entry = dict(entry)
            entry["video_path"] = str(video_path)
            if not entry.get("fps") or entry["fps"] <= 0:
                if fps_cache is None:
                    fps_cache = self._get_video_fps(video_path)
                entry["fps"] = fps_cache
            try:
                segments.append(TrackingSegment.from_dict(entry))
            except Exception as exc:
                self.logger.error(
                    f"Invalid segment entry in {sidecar_path.name}: {exc}"
                )
        return segments

    def select_device(self):
        """Select the appropriate device (CUDA, MPS, or CPU)."""
        torch_mod = _resolve_torch()
        if torch_mod is None:
            raise RuntimeError(
                "PyTorch is required for tracking. Install torch to enable this feature."
            )
        if bool((self.config or {}).get("use_cpu_only", False)):
            return torch_mod.device("cpu")
        if torch_mod.cuda.is_available():
            return torch_mod.device("cuda:0")
        elif (
            hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available()
        ):
            return torch_mod.device("mps")
        return torch_mod.device("cpu")

    def _process_segments_for_video(
        self,
        video_path: Path,
        segments: List[TrackingSegment],
        idx: int,
        total_videos: int,
        device: torch.device,
    ) -> bool:
        """Run tracking for pre-defined segments of a single video."""
        if not segments:
            return False

        video_name = video_path.stem
        output_folder = video_path.with_suffix("")
        output_folder.mkdir(exist_ok=True, parents=True)

        total_segments = len(segments)
        successful_segments = 0

        shared_cutie_engine = None
        cutie_engine_config_overrides = {
            "mem_every": self.config.get("mem_every", 5),
            "max_mem_frames": self.config.get("t_max_value", 5),
        }
        selected_weights = self.config.get("model_weights_path")
        if not selected_weights:
            try:
                from annolid.utils.body_part_shapes import (
                    folder_has_body_part_annotations,
                )

                if folder_has_body_part_annotations(output_folder):
                    selected_weights = "cutie-sam3-bodyparts.pth"
            except Exception as exc:
                logger.debug(
                    "Failed checking body-part annotations in %s: %s",
                    output_folder,
                    exc,
                )
        try:
            shared_cutie_engine = create_cutie_engine(
                cutie_config_overrides=cutie_engine_config_overrides,
                device=device,
                model_weights_path=selected_weights,
            )
        except Exception as exc:
            error_msg = f"Failed to initialize CutieEngine for {video_name}: {exc}"
            self.error.emit(error_msg)
            self.logger.error(error_msg, exc_info=True)
            return False

        for seg_idx, segment in enumerate(segments, start=1):
            if not self.is_running:
                self.logger.info(f"Segment processing interrupted for {video_name}.")
                break

            if not segment.is_annotation_valid():
                warning_msg = (
                    f"Skipping segment annotated at frame {segment.annotated_frame} "
                    f"for {video_name}: annotation JSON not found."
                )
                self.logger.warning(warning_msg)
                self.error.emit(warning_msg)
                continue

            progress_fraction = ((idx - 1) + (seg_idx / total_segments)) / max(
                total_videos, 1
            )
            progress_value = max(0, min(100, int(progress_fraction * 100)))
            status_msg = (
                f"Processing {video_name}: segment {seg_idx}/{total_segments} "
                f"({segment.segment_start_frame}-{segment.segment_end_frame})"
            )
            self.progress.emit(progress_value, status_msg)
            self.log_gpu_memory(video_name, f"Segment {seg_idx} - Before")

            segment_executor = None
            attempt_config = dict(self.config)
            if device.type == "cpu":
                attempt_config["use_cpu_only"] = True
                attempt_config["optical_flow_torch_device"] = "cpu"
            try:
                segment_executor = create_segmented_cutie_executor(
                    video_path_str=str(video_path),
                    segment_annotated_frame=segment.annotated_frame,
                    segment_start_frame=segment.segment_start_frame,
                    segment_end_frame=segment.segment_end_frame,
                    processing_config=attempt_config,
                    pred_worker=self,
                    device=device,
                    cutie_engine=shared_cutie_engine,
                )
                result_message = segment_executor.process_segment()
                if any(
                    keyword in result_message
                    for keyword in ["Error", "not found", "Failed"]
                ):
                    error_msg = (
                        f"Segment {seg_idx} for {video_name} failed: {result_message}"
                    )
                    self.error.emit(error_msg)
                    self.logger.error(error_msg)
                else:
                    successful_segments += 1
                    self.logger.info(
                        f"Segment {seg_idx} for {video_name} completed: {result_message}"
                    )
            except Exception as exc:
                error_msg = f"Unexpected exception while processing segment {seg_idx} for {video_name}: {exc}"
                self.error.emit(error_msg)
                self.logger.error(error_msg, exc_info=True)
            finally:
                if segment_executor is not None:
                    segment_executor.cleanup()
                self.log_gpu_memory(video_name, f"Segment {seg_idx} - After")

        if shared_cutie_engine is not None:
            try:
                shared_cutie_engine.cleanup()
            except Exception as exc:
                logger.debug("Failed cleaning up shared Cutie engine: %s", exc)

        if successful_segments > 0:
            if not self.is_running:
                self.progress.emit(
                    int(((idx - 1) / max(total_videos, 1)) * 100),
                    f"Stopped {video_name}.",
                )
                return False

            try:
                from annolid.annotation.labelme2csv import convert_json_to_csv

                convert_json_to_csv(str(output_folder))
            except Exception as exc:
                csv_error = f"CSV conversion failed for {video_name}: {exc}"
                self.error.emit(csv_error)
                self.logger.error(csv_error, exc_info=True)

        if total_segments > 0:
            completion_progress = min(100, int((idx / max(total_videos, 1)) * 100))
            if successful_segments == total_segments:
                completion_msg = (
                    f"Completed all {total_segments} segments for {video_name}."
                )
            else:
                completion_msg = f"Processed {successful_segments}/{total_segments} segments for {video_name}."
            self.progress.emit(completion_progress, completion_msg)

        return successful_segments == total_segments and successful_segments > 0

    def cleanup_processor(self, processor, device):
        """Clean up the processor and free device memory."""
        if processor is not None:
            if hasattr(processor, "cleanup"):
                try:
                    processor.cleanup()
                except Exception as exc:
                    logger.debug("Failed cleaning up inference processor: %s", exc)
            if processor.cutie_processor is not None:
                processor.cutie_processor = None
            del processor
        gc.collect()
        torch_mod = _resolve_torch()
        if torch_mod is None:
            return
        clear_device_cache(torch_module=torch_mod, device=device)

    def log_gpu_memory(self, video_name, stage):
        """Log device memory usage."""
        torch_mod = _resolve_torch()
        if torch_mod is None:
            self.logger.info(
                f"No PyTorch runtime available ({stage} - {video_name}): Running on CPU"
            )
            return
        if torch_mod.cuda.is_available():
            allocated = torch_mod.cuda.memory_allocated() / 1024**2
            reserved = torch_mod.cuda.memory_reserved() / 1024**2
            self.logger.info(
                f"GPU Memory (CUDA - {stage} - {video_name}): "
                f"Allocated: {allocated:.2f} MB, Reserved: {reserved:.2f} MB"
            )
        elif (
            hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available()
        ):
            allocated = torch_mod.mps.current_allocated_memory() / 1024**2
            self.logger.info(
                f"GPU Memory (MPS - {stage} - {video_name}): "
                f"Allocated: {allocated:.2f} MB"
            )
        else:
            self.logger.info(
                f"No GPU available ({stage} - {video_name}): Running on CPU"
            )

    def is_video_finished(self, video_path, total_frames):
        """Check if a video is already processed."""
        output_folder = Path(video_path).with_suffix("")
        return has_tracking_completion_artifacts(
            video_path=str(video_path),
            output_folder=str(output_folder),
            total_frames=int(total_frames),
        )

    def process_single_video(self, video_path, idx, total_videos):
        """Process a single video either via saved segments or whole-video tracking."""
        video_path = Path(video_path)
        video_path_str = str(video_path)
        video_name = video_path.stem
        output_folder = video_path.with_suffix("")
        output_folder.mkdir(exist_ok=True, parents=True)
        self.logger.info(f"Processing {video_name}: Output folder = {output_folder}")

        self.video_processing_started.emit(video_path_str, str(output_folder))

        candidate_devices = [self.select_device()]
        if candidate_devices[0].type == "cuda":
            torch_mod = _resolve_torch()
            if torch_mod is not None:
                candidate_devices.append(torch_mod.device("cpu"))

        result = False
        final_error = None

        for attempt_index, device in enumerate(candidate_devices):
            if attempt_index > 0:
                self.logger.info(
                    f"Retrying {video_name} on {device.type.upper()} after GPU failure."
                )
            try:
                result = self._process_single_video_attempt(
                    video_path=video_path,
                    idx=idx,
                    total_videos=total_videos,
                    device=device,
                    output_folder=output_folder,
                )
                final_error = None
                break
            except RuntimeError as exc:
                if (
                    device.type == "cuda"
                    and self._should_retry_on_cpu(exc)
                    and attempt_index + 1 < len(candidate_devices)
                ):
                    final_error = str(exc)
                    self.logger.error(
                        f"CUDA failure while processing {video_name}: {exc}",
                        exc_info=True,
                    )
                    progress_value = max(
                        0, int(((idx - 1) / max(total_videos, 1)) * 100)
                    )
                    self.progress.emit(
                        progress_value,
                        f"{video_name}: CUDA failure detected, retrying on CPU.",
                    )
                    continue

                final_error = str(exc)
                self.logger.error(f"Processing error: {exc}", exc_info=True)
                break
            except Exception as exc:
                final_error = str(exc)
                self.logger.error(f"Processing error: {exc}", exc_info=True)
                break

        if final_error and not result:
            self.error.emit(f"Failed to process {video_name}: {final_error}")

        self.video_processing_finished.emit(video_path_str)
        return result

    def _process_single_video_attempt(
        self,
        video_path: Path,
        idx: int,
        total_videos: int,
        device: "_torch_typing.device",
        output_folder: Path,
    ) -> bool:
        """Run the single-video pipeline on a specific device."""
        torch_mod = _resolve_torch()
        if torch_mod is None:
            raise RuntimeError(
                "PyTorch is required for tracking. Install torch to enable this feature."
            )

        video_name = video_path.stem
        self.logger.info(f"Using device: {device} for {video_name}")
        self.log_gpu_memory(video_name, f"Before ({device.type})")

        segments = self._load_saved_segments(video_path)
        processor = None

        try:
            if segments:
                return self._process_segments_for_video(
                    video_path,
                    segments,
                    idx,
                    total_videos,
                    device,
                )

            json_files = find_manual_labeled_json_files(str(output_folder))
            if not json_files:
                self.progress.emit(
                    int((idx / total_videos) * 100),
                    f"Skipping {video_name}: No JSON label file found.",
                )
                return False

            json_file = output_folder / sorted(json_files)[-1]
            try:
                labeled_frame_number = get_frame_number_from_json(str(json_file))
                label_file = LabelFile(str(json_file), is_video_frame=True)
                valid_shapes = [
                    shape
                    for shape in label_file.shapes
                    if shape.get("shape_type") == "polygon"
                    and len(shape.get("points", [])) >= 3
                ]
                if not valid_shapes:
                    self.progress.emit(
                        int((idx / total_videos) * 100),
                        f"Skipping {video_name}: JSON file {json_file.name} has no valid polygons (≥3 points).",
                    )
                    return False
            except Exception as exc:
                self.error.emit(f"Invalid JSON file for {video_name}: {str(exc)}")
                self.logger.error(
                    f"JSON error for {video_name}: {str(exc)}", exc_info=True
                )
                return False

            attempt_config = dict(self.config)
            if device.type == "cpu":
                attempt_config["use_cpu_only"] = True
                attempt_config["optical_flow_torch_device"] = "cpu"
            try:
                processor = build_tracking_video_processor(
                    video_path=str(video_path),
                    model_name="Cutie",
                    save_image_to_disk=False,
                    device=device,
                    results_folder=str(output_folder),
                    **attempt_config,
                )
                self.logger.info(
                    f"Initialized Cutie tracking processor for {video_name} with video_path: {video_path}"
                )
            except Exception as exc:
                self.error.emit(
                    f"Failed to initialize Cutie tracking processor for {video_name}: {exc}"
                )
                self.logger.error(
                    f"Initialization error for {video_name}: {exc}", exc_info=True
                )
                return False

            total_frames = processor.get_total_frames()
            if self.is_video_finished(str(video_path), total_frames):
                self.progress.emit(
                    int((idx / total_videos) * 100),
                    f"Skipping {video_name}: Video already processed.",
                )
                return False

            pred_worker = PredictionWorker()
            self._active_pred_worker = pred_worker
            if not self.is_running:
                pred_worker.stop()
            self.logger.info(
                f"Created new pred_worker for {video_name}: {id(pred_worker)}"
            )
            try:
                processor.video_path = str(video_path)
                processor.set_pred_worker(pred_worker)
            except Exception as exc:
                self.error.emit(
                    f"Failed to set pred_worker for {video_name}: {str(exc)}"
                )
                self.logger.error(f"pred_worker error: {str(exc)}", exc_info=True)
                return False

            try:
                processor.reset_cutie_processor(mem_every=self.config["mem_every"])
                self.logger.info(f"Reset Cutie processor for {video_name}")
            except AttributeError:
                self.logger.warning(
                    f"reset_cutie_processor not implemented for {video_name}"
                )
                processor.cutie_processor = None

            self.progress.emit(
                int((idx / total_videos) * 100),
                f"Processing {video_name}...",
            )
            start_frame = labeled_frame_number + 1
            end_frame = total_frames - 1
            self.logger.info(
                f"Processing {video_name} from frame {start_frame} to {end_frame}"
            )

            with torch_mod.no_grad():
                message = run_tracking_video_frames(
                    processor=processor,
                    start_frame=start_frame,
                    end_frame=end_frame,
                    config=self.config,
                )
            if "No valid polygon" in message or "No label file" in message:
                self.error.emit(f"Failed to process {video_name}: {message}")
                return False

            if not self.is_running:
                self.progress.emit(
                    int(((idx - 1) / max(total_videos, 1)) * 100),
                    f"Stopped {video_name}.",
                )
                return False

            try:
                from annolid.annotation.labelme2csv import convert_json_to_csv

                convert_json_to_csv(str(output_folder))
            except Exception as exc:
                self.error.emit(
                    f"Failed to convert JSON to CSV for {video_name}: {str(exc)}"
                )
                self.logger.error(f"CSV conversion error: {str(exc)}", exc_info=True)
                return False

            self.progress.emit(
                int((idx / total_videos) * 100),
                f"Completed tracking for {video_name}.",
            )
            return True

        finally:
            self._active_pred_worker = None
            self.cleanup_processor(processor, device)
            self.log_gpu_memory(video_name, f"After ({device.type})")

    @staticmethod
    def _should_retry_on_cpu(exc: RuntimeError) -> bool:
        """Determine if a CUDA failure warrants retrying on CPU."""
        message = str(exc).lower()
        keywords = (
            "cuda error",
            "cublas",
            "device-side assert",
            "out of memory",
        )
        return any(keyword in message for keyword in keywords)

    def run(self):
        """Process videos sequentially, ensuring one processor per video."""
        finished_emitted = False
        finish_message = ""
        if _resolve_torch() is None:
            msg = "Track All requires PyTorch. Install torch to enable tracking."
            self.error.emit(msg)
            self.logger.error(msg)
            self.finished.emit("Track All aborted (missing PyTorch).")
            self.is_running = False
            return

        try:
            total_videos = len(self.video_paths)
            processed_videos = 0

            for idx, video_path in enumerate(self.video_paths, start=1):
                if not self.is_running:
                    finish_message = "Track All stopped by user."
                    self.finished.emit(finish_message)
                    finished_emitted = True
                    return

                # Process each video independently
                if self.process_single_video(video_path, idx, total_videos):
                    processed_videos += 1

            finish_message = f"Track All completed. Processed {processed_videos}/{total_videos} videos."
            self.finished.emit(finish_message)
            finished_emitted = True
        except Exception as e:
            self.error.emit(f"Unexpected error: {str(e)}")
            self.logger.error(f"Unexpected error: {str(e)}", exc_info=True)
            finish_message = f"Track All failed: {str(e)}"
        finally:
            self.is_running = False
            if not finished_emitted:
                self.finished.emit(finish_message or "Track All finished.")

    def stop(self):
        """Stop the worker thread."""
        self.is_running = False
        pred_worker = self._active_pred_worker
        if pred_worker is not None:
            pred_worker.stop()

    def is_stopped(self) -> bool:
        """Interface for segmented executors to query stop state."""
        return not self.is_running


__all__ = ["TrackAllWorker"]
