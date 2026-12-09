from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np
import pandas as pd
import pycocotools.mask as mask_util

from annolid.postprocessing.glitter_behavior import (
    BehaviorAnalyzer,
    CompiledZone,
    DEFAULT_INTERACT_OBJECT_NAMES as DEFAULT_INTERACT_OBJECT_NAMES,
    _ACRONYM_BOUNDARY_RE as _ACRONYM_BOUNDARY_RE,
    _CAMEL_BOUNDARY_RE as _CAMEL_BOUNDARY_RE,
    _DEFAULT_INTERACT_OBJECT_NAMES,
    _DIGIT_LETTER_RE as _DIGIT_LETTER_RE,
    _LETTER_DIGIT_RE as _LETTER_DIGIT_RE,
    _analyze_tracked_subjects,
    _compile_zone_masks,
    _extend_unique,
    _has_label_token,
    _is_tracked_subject_label,
    _label_in_collection,
    _label_tokens as _label_tokens,
    _load_default_keypoint_names,
    _normalize_interaction_class,
    _normalize_label_names,
    _parse_rle_mask,
    _passes_score_threshold,
    _resolve_label_groups,
    _resolve_zone_info,
    _safe_float,
    _safe_int,
    _safe_label_str,
    _shape_to_flat_polygon as _shape_to_flat_polygon,
    _unwrap_scalar,
    analyze_tracked_subjects as analyze_tracked_subjects,
    compile_zone_masks as compile_zone_masks,
    extend_unique as extend_unique,
    has_label_token as has_label_token,
    is_tracked_subject_label as is_tracked_subject_label,
    label_in_collection as label_in_collection,
    label_tokens as label_tokens,
    load_default_keypoint_names as load_default_keypoint_names,
    normalize_interaction_class as normalize_interaction_class,
    normalize_label_names as normalize_label_names,
    parse_rle_mask as parse_rle_mask,
    passes_score_threshold as passes_score_threshold,
    resolve_label_groups as resolve_label_groups,
    resolve_zone_info as resolve_zone_info,
    safe_float as safe_float,
    safe_int as safe_int,
    safe_label_str as safe_label_str,
    shape_to_flat_polygon as shape_to_flat_polygon,
    unwrap_scalar as unwrap_scalar,
)
from annolid.postprocessing.glitter_nix import (
    GLITTER_FIRST_COLUMNS as GLITTER_FIRST_COLUMNS,
    GlitterExportResult,
    GlitterNixExporter,
    _GLITTER_FIRST_COLUMNS as _GLITTER_FIRST_COLUMNS,
    _atomic_write_dataframe_csv as _atomic_write_dataframe_csv,
    _parse_glitter_csv_columns as _parse_glitter_csv_columns,
    _sanitize_nix_channel_name,
    atomic_write_dataframe_csv as atomic_write_dataframe_csv,
    parse_glitter_csv_columns as parse_glitter_csv_columns,
    sanitize_nix_channel_name as sanitize_nix_channel_name,
    validate_nix_csv,
)
from annolid.postprocessing.quality_control import TracksResults
from annolid.utils import draw

logger = logging.getLogger(__name__)

DEFAULT_SCORE_THRESHOLD = 0.15
DEFAULT_OVERLAP_THRESHOLD = 0.00001
DEFAULT_FALLBACK_FPS = 30.0
_FFPROBE_TIMEOUT_SECONDS = 30
_FFMPEG_TIMEOUT_SECONDS = 600
_MAX_CONSECUTIVE_READ_FAILURES = 32


def _default_tracked_video_path(video_file: str | Path) -> Path:
    src = Path(video_file)
    return src.with_name(f"{src.stem}_tracked.mp4")


def _compute_frame_timestamp(
    cap: cv2.VideoCapture,
    frame_number: int,
    fps: float,
    last_timestamp: Optional[float],
) -> float:
    """Return a finite, strictly monotonic frame timestamp in seconds."""
    pos_msec = _safe_float(cap.get(cv2.CAP_PROP_POS_MSEC))
    ts = (pos_msec / 1000.0) if (pos_msec is not None and pos_msec >= 0.0) else None
    step = (
        1.0 / fps if (math.isfinite(fps) and fps > 0.0) else 1.0 / DEFAULT_FALLBACK_FPS
    )

    if frame_number == 0:
        return ts if ts is not None else 0.0

    if ts is not None and (last_timestamp is None or ts > last_timestamp):
        return ts

    fallback = frame_number * step
    if last_timestamp is not None and fallback <= last_timestamp:
        fallback = last_timestamp + step
    return fallback


class TrackingVisualizer:
    """Handles drawing bounding boxes, masks, and overlays uniformly."""

    def __init__(
        self,
        out_video_file: Optional[str | Path],
        target_fps: float,
        width: int,
        height: int,
    ):
        self.out_video_file = (
            str(out_video_file) if out_video_file is not None else None
        )
        self.video_writer: Optional[cv2.VideoWriter] = None
        if self.out_video_file is not None:
            fps_safe = (
                float(target_fps)
                if math.isfinite(float(target_fps)) and float(target_fps) > 0
                else DEFAULT_FALLBACK_FPS
            )
            self.video_writer = cv2.VideoWriter(
                self.out_video_file,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps_safe,
                (width, height),
            )
            if not self.video_writer.isOpened():
                self.video_writer.release()
                self.video_writer = None
                raise RuntimeError(
                    f"Unable to open video writer for output: {self.out_video_file}"
                )
        self.points = [deque(maxlen=30) for _ in range(1000)]

    def draw_compiled_zone_masks(
        self,
        frame: np.ndarray,
        compiled_zones: Sequence[CompiledZone],
    ) -> np.ndarray:
        for zone in compiled_zones:
            frame = draw.draw_binary_masks(frame, [zone.binary_mask], [zone.label])
        return frame

    def draw_zone_masks(self, frame, height, width, zones):
        compiled, right_zone_box = _compile_zone_masks(zones, height, width)
        frame = self.draw_compiled_zone_masks(frame, compiled)
        zone_masks = [(zone.label, zone.rle) for zone in compiled]
        return frame, zone_masks, right_zone_box

    def write_frame(self, frame: np.ndarray) -> None:
        if self.video_writer is not None:
            self.video_writer.write(frame)

    def release(self, *, destroy_windows: bool = False) -> None:
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        if destroy_windows:
            cv2.destroyAllWindows()


def _probe_sample_aspect_ratio(video_file):
    """Return the source sample aspect ratio as a ``num:den`` string."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None

    try:
        result = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=sample_aspect_ratio",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_file),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=_FFPROBE_TIMEOUT_SECONDS,
        )
    except Exception:
        logger.debug(
            "ffprobe failed while reading SAR for %s", video_file, exc_info=True
        )
        return None

    sar = result.stdout.strip()
    if not sar or sar == "N/A":
        return None
    return sar


def _parse_sample_aspect_ratio(sample_aspect_ratio):
    """Parse a SAR string like ``29:18`` and return integer tuple."""
    if not sample_aspect_ratio or sample_aspect_ratio in {"1:1", "N/A"}:
        return None
    try:
        sar_num, sar_den = sample_aspect_ratio.split(":", 1)
        sar_num = int(sar_num)
        sar_den = int(sar_den)
        if sar_num <= 0 or sar_den <= 0:
            return None
        return sar_num, sar_den
    except (AttributeError, TypeError, ValueError):
        return None


def _apply_sample_aspect_ratio_to_frame(frame, sample_aspect_ratio):
    """Resize frame for display using SAR and output square pixels."""
    parsed_sar = _parse_sample_aspect_ratio(sample_aspect_ratio)
    if parsed_sar is None:
        return frame

    sar_num, sar_den = parsed_sar
    height, width = frame.shape[:2]
    scaled_width = int(width * sar_num / sar_den)
    # Keep display width even and non-zero for stable rendering.
    scaled_width = max(2, (scaled_width // 2) * 2)
    if scaled_width == width:
        return frame

    return cv2.resize(frame, (scaled_width, height), interpolation=cv2.INTER_LINEAR)


def _finalize_tracked_video(temp_video_file, final_video_file, sample_aspect_ratio):
    """Write a square-pixel tracked video with the source display geometry."""
    temp_video_file = Path(temp_video_file)
    final_video_file = Path(final_video_file)
    final_video_file.parent.mkdir(parents=True, exist_ok=True)

    if not temp_video_file.exists():
        raise FileNotFoundError(f"Tracked video was not written: {temp_video_file}")

    if not sample_aspect_ratio or sample_aspect_ratio in {"1:1", "N/A"}:
        temp_video_file.replace(final_video_file)
        return final_video_file

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        temp_video_file.replace(final_video_file)
        return final_video_file

    parsed_sar = _parse_sample_aspect_ratio(sample_aspect_ratio)
    if parsed_sar is None:
        temp_video_file.replace(final_video_file)
        return final_video_file
    sar_num, sar_den = parsed_sar

    # Bake display aspect into actual pixels so playback stays correct
    # even in players that ignore non-square SAR metadata.
    sar_scale_expr = f"{sar_num}/{sar_den}"
    vf_filter = f"scale=trunc(iw*{sar_scale_expr}/2)*2:ih,setsar=1"

    with tempfile.NamedTemporaryFile(
        suffix=final_video_file.suffix or ".mp4",
        delete=False,
        dir=str(final_video_file.parent),
    ) as tmp_out:
        tmp_out_path = Path(tmp_out.name)

    try:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(temp_video_file),
                "-vf",
                vf_filter,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-an",
                str(tmp_out_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=_FFMPEG_TIMEOUT_SECONDS,
        )
        tmp_out_path.replace(final_video_file)
        temp_video_file.unlink(missing_ok=True)
    except Exception as exc:
        logger.warning(
            "ffmpeg SAR normalization failed for %s (%s); keeping raw OpenCV tracked video.",
            final_video_file,
            exc,
        )
        if tmp_out_path.exists():
            tmp_out_path.unlink(missing_ok=True)
        temp_video_file.replace(final_video_file)
    return final_video_file


def _iter_video_frames(
    cap: cv2.VideoCapture,
    num_frames: int,
):
    """Yield ``(frame_number, frame)`` pairs while keeping frame indices aligned."""
    if num_frames > 0:
        consecutive_failures = 0
        for frame_idx in range(num_frames):
            success, frame = cap.read()
            if success and frame is not None:
                consecutive_failures = 0
                yield frame_idx, frame
                continue
            consecutive_failures += 1
            if consecutive_failures >= _MAX_CONSECUTIVE_READ_FAILURES:
                logger.warning(
                    "Stopping video decode after %d consecutive unreadable frames at frame %d.",
                    consecutive_failures,
                    frame_idx,
                )
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx + 1)
    else:
        frame_idx = 0
        while cap.isOpened():
            success, frame = cap.read()
            if not success or frame is None:
                break
            yield frame_idx, frame
            frame_idx += 1


@dataclass
class _FrameExportContext:
    """Shared immutable/mutable state used while processing video frames."""

    width: int
    height: int
    score_threshold: float
    overlap_threshold: float
    overlay_mask: bool
    render_visuals: bool
    subject_animal_name: str
    left_interact_object: str
    right_interact_object: str
    animal_names: list[str]
    configured_animals: list[str]
    explicit_subjects: list[str]
    behaviors: list[str]
    zones_names: list[str]
    body_parts: set[str]
    pure_keypoints: set[str]
    primary_subject_label: Optional[str]
    multi_track_classes: set[str]
    primary_track_id_by_class: dict[str, int]
    keypoints_connection_rules: list[tuple[str, str, tuple[int, int, int]]]
    compiled_zones: list[CompiledZone]
    right_zone_box: Optional[list[float]]
    analyzer: BehaviorAnalyzer
    exporter: GlitterNixExporter
    visualizer: Optional[TrackingVisualizer]
    zone_y_origin: str = "top_left"
    swap_left_right: bool = True
    counters: dict[str, int] = field(
        default_factory=lambda: {
            "grooming": 0,
            "rearing": 0,
            "object_investigation": 0,
            "left_interact": 0,
            "right_interact": 0,
        }
    )


def _process_video_frame(
    frame: np.ndarray,
    frame_number: int,
    frame_timestamp: float,
    ctx: _FrameExportContext,
) -> np.ndarray:
    """Record NIX events/positions and draw overlays for a single video frame."""
    bbox_info = ctx.analyzer.get_bbox(frame_number)
    left_interact, right_interact = ctx.analyzer.left_right_interact(
        frame_number,
        ctx.subject_animal_name,
        ctx.left_interact_object,
        ctx.right_interact_object,
    )

    ctx.exporter.init_frame(frame_timestamp, frame_number)

    if ctx.render_visuals and ctx.visualizer is not None and ctx.compiled_zones:
        frame = ctx.visualizer.draw_compiled_zone_masks(frame, ctx.compiled_zones)

    parts_locations: dict[str, tuple[int, int, tuple[int, int, int]]] = {}
    best_pos_scores: dict[str, float] = {}

    def _record_best_position(channel: str, x: int, y: int, rank: float) -> None:
        prev = best_pos_scores.get(channel)
        if prev is None or rank > prev:
            best_pos_scores[channel] = rank
            ctx.exporter.record_position(frame_timestamp, channel, x, y)

    for bf in bbox_info:
        _frame_num = _safe_int(_unwrap_scalar(bf.get("frame_number")))
        if _frame_num is None:
            continue

        _class = _safe_label_str(_unwrap_scalar(bf.get("instance_name")))
        if _class is None:
            continue

        if "class_score" in bf:
            parsed_score = _safe_float(_unwrap_scalar(bf.get("class_score")))
            score = parsed_score if parsed_score is not None else float("nan")
        else:
            score = 1.0
        passes_score = _passes_score_threshold(score, ctx.score_threshold)
        rank_score = score if math.isfinite(score) else 1.0

        x1 = _safe_float(_unwrap_scalar(bf.get("x1")))
        y1 = _safe_float(_unwrap_scalar(bf.get("y1")))
        x2 = _safe_float(_unwrap_scalar(bf.get("x2")))
        y2 = _safe_float(_unwrap_scalar(bf.get("y2")))
        has_bbox = all(v is not None for v in (x1, y1, x2, y2))

        raw_cx = _safe_float(_unwrap_scalar(bf.get("cx")))
        raw_cy = _safe_float(_unwrap_scalar(bf.get("cy")))
        has_center = has_bbox or (raw_cx is not None and raw_cy is not None)

        tid_int = _safe_int(bf.get("tracking_id"))
        tracking_id: int | str = tid_int if tid_int is not None else ""

        parsed_mask = _parse_rle_mask(bf.get("segmentation"))
        bbox = [[x1, y1, x2, y2]] if has_bbox else None

        cx: Optional[int] = None
        cy: Optional[int] = None
        cy_glitter: Optional[int] = None
        if has_center:
            if raw_cx is not None:
                cx = int(raw_cx)
            else:
                assert x1 is not None and x2 is not None
                cx = int((x1 + x2) / 2.0)
            if raw_cy is not None:
                cy = int(raw_cy)
                cy_glitter = int(ctx.height - raw_cy)
            else:
                assert y1 is not None and y2 is not None
                cy = int((y1 + y2) / 2.0)
                cy_glitter = int(((ctx.height - y1) + (ctx.height - y2)) / 2.0)

        norm_class = _normalize_interaction_class(_class)
        is_subject_label = _is_tracked_subject_label(
            norm_class,
            explicit_subjects=ctx.explicit_subjects,
            behaviors=ctx.behaviors,
            zones_names=ctx.zones_names,
            pure_keypoints=ctx.pure_keypoints,
        )
        zone_subject_name = _class
        if (
            is_subject_label
            and norm_class.lower() in ctx.multi_track_classes
            and tid_int is not None
            and tid_int >= 0
        ):
            zone_subject_name = f"{_class}_{tid_int}"

        if (
            not _label_in_collection(_class, ctx.zones_names)
            and passes_score
            and _label_in_collection(_class, ctx.animal_names)
        ):
            if parsed_mask is not None:
                for zone in ctx.compiled_zones:
                    if ctx.analyzer.animal_in_zone(
                        parsed_mask, zone.rle, ctx.overlap_threshold
                    ):
                        event = f"{zone_subject_name}_in_{zone.label}"
                        ctx.exporter.record_event(frame_timestamp, f"event:{event}", 1)
                        if (
                            ctx.render_visuals
                            and ctx.visualizer is not None
                            and bbox is not None
                        ):
                            draw.draw_boxes(
                                frame,
                                bbox,
                                identities=[event],
                                draw_track=False,
                                points=ctx.visualizer.points,
                            )

                if ctx.render_visuals and ctx.overlay_mask:
                    try:
                        decoded_mask = mask_util.decode(parsed_mask)[:, :]
                        frame = draw.draw_binary_masks(
                            frame, [decoded_mask], [f"{_class}-{tracking_id}"]
                        )
                    except Exception:
                        logger.debug(
                            "Failed decoding binary mask for %s at frame %d",
                            _class,
                            frame_number,
                            exc_info=True,
                        )
            elif (
                is_subject_label
                and cx is not None
                and cy is not None
                and ctx.compiled_zones
            ):
                for zone in ctx.compiled_zones:
                    mask_h, mask_w = zone.binary_mask.shape[:2]
                    if (
                        0 <= cy < mask_h
                        and 0 <= cx < mask_w
                        and zone.binary_mask[cy, cx] > 0
                    ):
                        event = f"{zone_subject_name}_in_{zone.label}"
                        ctx.exporter.record_event(frame_timestamp, f"event:{event}", 1)
                        if (
                            ctx.render_visuals
                            and ctx.visualizer is not None
                            and bbox is not None
                        ):
                            draw.draw_boxes(
                                frame,
                                bbox,
                                identities=[event],
                                draw_track=False,
                                points=ctx.visualizer.points,
                            )

        _class = norm_class

        is_draw = True
        if (
            _class == "RightInteract"
            and ctx.right_zone_box is not None
            and x1 is not None
            and x1 < ctx.right_zone_box[0]
        ):
            is_draw = False

        if not has_center or _frame_num != frame_number:
            continue

        assert cx is not None and cy is not None and cy_glitter is not None
        _, color = draw.get_label_color(_class)

        is_keypoint_in_mask = ctx.analyzer.keypoint_in_body_mask(
            _frame_num, _class, ctx.subject_animal_name
        )
        if is_keypoint_in_mask:
            parts_locations[_class] = (cx, cy, color)

        class_lower = _class.lower()
        interaction_active = False
        is_explicit_subject = _label_in_collection(_class, ctx.explicit_subjects)

        def _record_subject_position(
            *,
            _class_name: str = _class,
            _class_lower: str = class_lower,
            _tid_int=tid_int,
            _cx: float = cx,
            _cy_glitter: float = cy_glitter,
            _rank_score: float = rank_score,
        ) -> None:
            if _class_lower in {"centroid", "animal_center"}:
                _record_best_position("animal_center", _cx, _cy_glitter, _rank_score)
                return
            if (
                _class_lower in ctx.multi_track_classes
                and _tid_int is not None
                and _tid_int >= 0
            ):
                pos_channel = _sanitize_nix_channel_name(f"{_class_name}_{_tid_int}")
                is_primary_track = (
                    ctx.primary_track_id_by_class.get(_class_lower) == _tid_int
                )
            else:
                pos_channel = _sanitize_nix_channel_name(_class_name)
                is_primary_track = True
            _record_best_position(pos_channel, _cx, _cy_glitter, _rank_score)
            if (
                ctx.primary_subject_label is not None
                and _class_lower == ctx.primary_subject_label.lower()
                and is_primary_track
            ):
                _record_best_position("animal_center", _cx, _cy_glitter, _rank_score)

        if passes_score:
            if is_explicit_subject:
                _record_subject_position()
            elif class_lower == "grooming":
                ctx.exporter.record_event(frame_timestamp, "event:Grooming", 1)
                _record_best_position("animal_", cx, cy_glitter, rank_score)
                ctx.counters["grooming"] += 1
            elif _has_label_token(_class, "rearing"):
                ctx.exporter.record_event(frame_timestamp, "event:Rearing", 1)
                _record_best_position("animal_", cx, cy_glitter, rank_score)
                ctx.counters["rearing"] += 1
            elif class_lower == "object_investigation":
                ctx.exporter.record_event(
                    frame_timestamp, "event:Object_investigation", 1
                )
                _record_best_position("animal_", cx, cy_glitter, rank_score)
                ctx.counters["object_investigation"] += 1
            elif _class == "LeftInteract" and left_interact > 0.0:
                interaction_active = True
                _record_best_position("interact_center", cx, cy_glitter, rank_score)
                if ctx.swap_left_right and cx > ctx.width / 2.0:
                    ctx.exporter.record_event(frame_timestamp, "event:RightInteract", 1)
                    ctx.counters["right_interact"] += 1
                    _class = "RightInteract"
                else:
                    ctx.exporter.record_event(frame_timestamp, "event:LeftInteract", 1)
                    ctx.counters["left_interact"] += 1
            elif is_draw and _class == "RightInteract" and right_interact > 0.0:
                interaction_active = True
                ctx.exporter.record_event(frame_timestamp, "event:RightInteract", 1)
                _record_best_position("interact_center", cx, cy_glitter, rank_score)
                ctx.counters["right_interact"] += 1
            elif _label_in_collection(_class, ctx.behaviors):
                if _class not in {"LeftInteract", "RightInteract"}:
                    ctx.exporter.record_event(frame_timestamp, f"event:{_class}", 1)
            elif _label_in_collection(_class, ctx.zones_names) or _has_label_token(
                _class, "zone"
            ):
                pass
            elif (
                _has_label_token(_class, "object")
                and class_lower != "object_investigation"
            ):
                if has_bbox:
                    assert (
                        x1 is not None
                        and y1 is not None
                        and x2 is not None
                        and y2 is not None
                    )
                    radius = int(min(abs(x2 - x1), abs(y2 - y1)) / 2.0)
                    zone_cy = cy if ctx.zone_y_origin == "top_left" else cy_glitter
                    ctx.exporter.update_zone_object(_class, cx, zone_cy, radius)
            elif class_lower in _DEFAULT_INTERACT_OBJECT_NAMES:
                pass
            elif class_lower == "nose" or _has_label_token(_class, "nose"):
                _record_best_position("animal_nose", cx, cy_glitter, rank_score)
                if class_lower not in {"nose", "animal_nose"}:
                    _record_best_position(
                        _sanitize_nix_channel_name(_class), cx, cy_glitter, rank_score
                    )
            elif _label_in_collection(_class, ctx.pure_keypoints):
                _record_best_position(
                    _sanitize_nix_channel_name(_class), cx, cy_glitter, rank_score
                )
            else:
                _record_subject_position()

        freezing = ctx.analyzer.is_freezing(_frame_num, _class)
        if freezing:
            ctx.exporter.record_event(frame_timestamp, "event:Freezing", 1)

        if not ctx.render_visuals or ctx.visualizer is None or bbox is None:
            continue

        if (
            is_draw
            and _label_in_collection(_class, ctx.behaviors)
            and passes_score
            and not _label_in_collection(_class, ctx.body_parts)
            and not _label_in_collection(_class, ctx.animal_names)
        ):
            draw_class_lower = _class.lower()
            if draw_class_lower == "grooming":
                label = f"{_class}: {ctx.counters['grooming']} times"
            elif draw_class_lower == "rearing":
                label = f"{_class}: {ctx.counters['rearing']} times"
            elif draw_class_lower == "object_investigation":
                label = f"{_class}: {ctx.counters['object_investigation']} times"
            elif _class == "LeftInteract":
                label = f"{_class}: {ctx.counters['left_interact']} times"
            elif _class == "RightInteract":
                label = f"{_class}: {ctx.counters['right_interact']} times"
            elif _has_label_token(_class, "rearing"):
                label = "rearing"
            else:
                if math.isfinite(score):
                    label = f"{_class}-{tracking_id}-{round(score * 100, 2)}%"
                else:
                    label = f"{_class}-{tracking_id}"

            if _class not in {"LeftInteract", "RightInteract"} or interaction_active:
                draw.draw_boxes(
                    frame,
                    bbox,
                    identities=[label],
                    draw_track=False,
                    points=ctx.visualizer.points,
                )
        elif passes_score:
            if (
                is_keypoint_in_mask
                or any(ch.isdigit() for ch in _class)
                or _label_in_collection(_class, ctx.configured_animals)
            ):
                if not _has_label_token(_class, "zone"):
                    cv2.circle(frame, (cx, cy), 6, color, -1)
                if _label_in_collection(
                    _class, ctx.animal_names
                ) and not _has_label_token(_class, "zone"):
                    mask_label = (
                        f"-{_class}{tracking_id if tracking_id != 0 else ''}"
                        if len(bbox_info) < 10
                        else f"-{_class.split('_')[-1]}"
                    )
                    cv2.putText(
                        frame,
                        mask_label,
                        (cx + 3, cy + 3),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        color,
                        2,
                    )

        if freezing:
            draw.draw_boxes(
                frame,
                bbox,
                identities=["freezing"],
                draw_track=False,
                points=ctx.visualizer.points,
            )

        if _label_in_collection(_class, ctx.behaviors) and not _label_in_collection(
            _class, ctx.body_parts
        ):
            cv2.rectangle(frame, (5, 35), (5 + 140, 35 + 35), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"{_class}",
                (15, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

        if _label_in_collection(_class, ctx.zones_names):
            draw.draw_boxes(
                frame,
                bbox,
                identities=[_class],
                draw_track=False,
                points=ctx.visualizer.points,
            )

    if ctx.render_visuals:
        draw.draw_keypoint_connections(
            frame, parts_locations, ctx.keypoints_connection_rules
        )
        cv2.putText(
            frame,
            f"Timestamp: {frame_timestamp:.3f}",
            (25, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

    return frame


def tracks2nix(
    video_file=None,
    tracking_results="tracking.csv",
    out_nix_csv_file="my_glitter_format.csv",
    zone_info="zone_info.json",
    overlay_mask=True,
    score_threshold=None,
    motion_threshold=None,
    deep=False,
    pretrained_model=None,
    subject_names=None,
    behavior_names=None,
    overlap_threshold=DEFAULT_OVERLAP_THRESHOLD,
    *,
    out_video_file=None,
    write_video: bool = True,
    show_window: bool = False,
    swap_left_right: bool = True,
    pixels_per_meter: float | int = 0,
    zone_y_origin: str = "top_left",
    device: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> GlitterExportResult:
    """Convert Annolid tracking results and video into Glitter2 NIX CSV and tracked video.

    Args:
        video_file: Source video file path.
        tracking_results: Tracking results CSV file path.
        out_nix_csv_file: Destination path for the Glitter2 NIX CSV.
        zone_info: Optional LabelMe zone JSON file path or polygon coordinate string.
        overlay_mask: Whether to overlay segmentation masks on the tracked video.
        score_threshold: Confidence threshold in [0.0, 1.0] (default 0.15).
        motion_threshold: Dense optical-flow motion threshold for freezing analysis.
        deep: Whether to run deep deformation optical flow when a model is available.
        pretrained_model: Optional pretrained motion model checkpoint path.
        subject_names: Comma-separated string or iterable of subject instance labels.
        behavior_names: Comma-separated string or iterable of behavior event labels.
        overlap_threshold: Mask IoU threshold for animal-in-zone detection.
        out_video_file: Optional destination path for the annotated video.
        write_video: When False, skip writing the annotated ``*_tracked.mp4`` video.
        show_window: When True, display a live OpenCV preview window (main thread only).
        swap_left_right: Whether to auto-swap ``Left``/``Right`` labels across ``width / 2``.
        progress_callback: Optional ``(done, total, message)`` callback.
        cancel_check: Optional callable returning True to abort cleanly.

    Returns:
        GlitterExportResult describing generated paths, frame counts, and warnings.
    """
    if not video_file:
        raise ValueError("video_file is required.")
    video_path = Path(video_file)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if not tracking_results:
        raise ValueError("tracking_results CSV path is required.")
    tracking_path = Path(tracking_results)
    if not tracking_path.is_file():
        raise FileNotFoundError(f"Tracking results CSV file not found: {tracking_path}")

    resolved_score_threshold = (
        DEFAULT_SCORE_THRESHOLD if score_threshold is None else float(score_threshold)
    )
    resolved_motion_threshold = (
        float(motion_threshold) if motion_threshold is not None else 0.0
    )
    resolved_overlap_threshold = float(overlap_threshold)
    resolved_zone_y_origin = str(zone_y_origin or "top_left").strip().lower()
    if resolved_zone_y_origin not in {"top_left", "bottom_left"}:
        raise ValueError(
            f"Invalid zone_y_origin {zone_y_origin!r}; expected 'top_left' or 'bottom_left'"
        )

    result = GlitterExportResult()
    logger.info(
        "Exporting Glitter2 NIX CSV (score_threshold=%.3f, motion_threshold=%.3f)",
        resolved_score_threshold,
        resolved_motion_threshold,
    )

    (
        keypoints_connection_rules,
        animal_names,
        behaviors,
        zones_names,
        body_parts,
    ) = _resolve_label_groups(subject_names, behavior_names)

    explicit_subjects = _normalize_label_names(subject_names)
    configured_animals = list(animal_names)
    default_subject_name = (
        configured_animals[0] if len(configured_animals) > 0 else "subject_vole"
    )
    subject_animal_name = (
        explicit_subjects[0] if len(explicit_subjects) > 0 else default_subject_name
    )
    left_interact_object = (
        explicit_subjects[1]
        if len(explicit_subjects) > 1
        else (configured_animals[1] if len(configured_animals) > 1 else "left_vole")
    )
    right_interact_object = (
        explicit_subjects[2]
        if len(explicit_subjects) > 2
        else (configured_animals[2] if len(configured_animals) > 2 else "right_vole")
    )

    df_motion = None
    if resolved_motion_threshold > 0.0:
        from annolid.postprocessing.freezing_analyzer import FreezingAnalyzer

        fa = FreezingAnalyzer(
            str(video_path),
            str(tracking_path),
            motion_threshold=resolved_motion_threshold,
        )
        use_deep = bool(deep) or (
            pretrained_model is not None and Path(pretrained_model).is_file()
        )
        df_motion = fa.run(
            deep=use_deep,
            pretrained_model=pretrained_model,
            show_window=show_window,
            device=device,
            write_video=write_video,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )
        result.motion_csv_path = fa.last_motion_csv_path
        result.warnings.extend(fa.warnings)
        if cancel_check is not None and cancel_check():
            result.cancelled = True
            return result

    df = pd.read_csv(tracking_path, encoding="utf-8-sig")
    df.columns = [str(col).strip() for col in df.columns]
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")

    zone_json_path, zone_polygon_str, zone_warning = _resolve_zone_info(zone_info)
    if zone_warning:
        logger.warning(zone_warning)
        result.warnings.append(zone_warning)

    zones: Optional[list[dict[str, Any]]] = None
    if zone_json_path is not None:
        try:
            zone_payload = json.loads(zone_json_path.read_text(encoding="utf-8"))
            raw_shapes = (
                zone_payload.get("shapes") if isinstance(zone_payload, dict) else None
            )
            if isinstance(raw_shapes, list):
                zones = raw_shapes
        except Exception as exc:
            warning = f"Failed to parse zone JSON {zone_json_path}: {exc}"
            logger.warning(warning)
            result.warnings.append(warning)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video file: {video_path}")

    visualizer: Optional[TrackingVisualizer] = None
    temp_out_video_path: Optional[Path] = None
    resolved_out_video_path: Optional[Path] = None
    source_sample_aspect_ratio: Optional[str] = None
    cancelled = False

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        target_fps = (
            raw_fps
            if math.isfinite(raw_fps) and raw_fps > 0.0
            else DEFAULT_FALLBACK_FPS
        )
        num_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        result.total_frames = num_frames

        if width <= 0 or height <= 0:
            raise RuntimeError(
                f"Invalid video dimensions ({width}x{height}) for {video_path}"
            )

        if swap_left_right and not df.empty and "instance_name" in df.columns:
            df = df.copy()
            df["instance_name"] = df.apply(
                lambda row: TracksResults.switch_left_right(row, width), axis=1
            )

        compiled_zones, right_zone_box = _compile_zone_masks(zones, height, width)
        if compiled_zones:
            zones_names = _extend_unique(
                zones_names, [zone.label for zone in compiled_zones]
            )

        if not df.empty and "instance_name" in df.columns:
            for raw_name in df["instance_name"].dropna().unique():
                inst_name = _safe_label_str(raw_name)
                if inst_name is None:
                    continue
                if (
                    not _label_in_collection(inst_name, animal_names)
                    and not _label_in_collection(inst_name, behaviors)
                    and not _label_in_collection(inst_name, zones_names)
                ):
                    animal_names = _extend_unique(animal_names, [inst_name])

        all_keypoint_names = set(body_parts) | _load_default_keypoint_names()
        non_keypoint_lowers = {name.lower() for name in configured_animals} | {
            name.lower() for name in explicit_subjects
        }
        pure_keypoints = {
            kp for kp in all_keypoint_names if kp.lower() not in non_keypoint_lowers
        }

        (
            primary_subject_label,
            multi_track_classes,
            primary_track_id_by_class,
        ) = _analyze_tracked_subjects(
            df,
            explicit_subjects=explicit_subjects,
            default_animal_names=configured_animals,
            behaviors=behaviors,
            zones_names=zones_names,
            pure_keypoints=pure_keypoints,
            score_threshold=resolved_score_threshold,
        )
        if (
            not explicit_subjects
            and primary_subject_label is not None
            and primary_subject_label.lower() != subject_animal_name.lower()
        ):
            observed_lowers = (
                {
                    lbl.lower()
                    for raw in df["instance_name"].dropna().unique()
                    if (lbl := _safe_label_str(raw)) is not None
                }
                if (not df.empty and "instance_name" in df.columns)
                else set()
            )
            if subject_animal_name.lower() not in observed_lowers:
                subject_animal_name = primary_subject_label

        analyzer = BehaviorAnalyzer(
            df,
            df_motion,
            subject_animal_name,
            left_interact_object,
            right_interact_object,
        )

        exporter_zone_arg: str | Path | None = (
            zone_polygon_str if zone_polygon_str is not None else zone_json_path
        )
        exporter = GlitterNixExporter(
            os.path.abspath(str(video_path)),
            width,
            height,
            exporter_zone_arg,
            df,
            pixels_per_meter=pixels_per_meter,
        )
        for zone in compiled_zones:
            exporter.add_zone_polygon(
                zone.label,
                zone.flat_points,
                height=height,
                zone_y_origin=resolved_zone_y_origin,
            )
        if compiled_zones or zone_polygon_str is not None:
            result.warnings.append(
                "Polygon zones were exported for Glitter2 CSV import; note that "
                "upstream Glitter2 (glitter2/storage/imports/csv.py) flips polygon X "
                "coordinates instead of Y when importing CSV polygons. Use Annolid's "
                "precomputed event:<subject>_in_<zone> columns or draw polygon zones "
                "directly in Glitter2 if using unpatched Glitter2."
            )

        render_visuals = bool(write_video or show_window)
        if write_video:
            resolved_out_video_path = (
                Path(out_video_file)
                if out_video_file is not None
                else _default_tracked_video_path(video_path)
            )
            resolved_out_video_path.parent.mkdir(parents=True, exist_ok=True)
            temp_out_video_path = resolved_out_video_path.with_name(
                f"{resolved_out_video_path.stem}_opencv_tmp{resolved_out_video_path.suffix or '.mp4'}"
            )
            source_sample_aspect_ratio = _probe_sample_aspect_ratio(str(video_path))
            visualizer = TrackingVisualizer(
                temp_out_video_path, target_fps, width, height
            )
        elif show_window:
            source_sample_aspect_ratio = _probe_sample_aspect_ratio(str(video_path))
            visualizer = TrackingVisualizer(None, target_fps, width, height)

        frame_ctx = _FrameExportContext(
            width=width,
            height=height,
            score_threshold=resolved_score_threshold,
            overlap_threshold=resolved_overlap_threshold,
            overlay_mask=bool(overlay_mask),
            render_visuals=render_visuals,
            subject_animal_name=subject_animal_name,
            left_interact_object=left_interact_object,
            right_interact_object=right_interact_object,
            animal_names=animal_names,
            configured_animals=configured_animals,
            explicit_subjects=explicit_subjects,
            behaviors=behaviors,
            zones_names=zones_names,
            body_parts=body_parts,
            pure_keypoints=pure_keypoints,
            primary_subject_label=primary_subject_label,
            multi_track_classes=multi_track_classes,
            primary_track_id_by_class=primary_track_id_by_class,
            keypoints_connection_rules=keypoints_connection_rules,
            compiled_zones=compiled_zones,
            right_zone_box=right_zone_box,
            analyzer=analyzer,
            exporter=exporter,
            visualizer=visualizer,
            zone_y_origin=resolved_zone_y_origin,
            swap_left_right=bool(swap_left_right),
        )
        last_timestamp: Optional[float] = None

        for frame_number, frame in _iter_video_frames(cap, num_frames):
            if cancel_check is not None and cancel_check():
                cancelled = True
                break

            frame_timestamp = _compute_frame_timestamp(
                cap, frame_number, target_fps, last_timestamp
            )
            last_timestamp = frame_timestamp

            frame = _process_video_frame(
                frame, frame_number, frame_timestamp, frame_ctx
            )

            if render_visuals:
                if show_window:
                    display_frame = _apply_sample_aspect_ratio_to_frame(
                        frame, source_sample_aspect_ratio
                    )
                    cv2.imshow("Frame", display_frame)
                if write_video and visualizer is not None:
                    visualizer.write_frame(frame)
                if show_window:
                    key = cv2.waitKey(1)
                    if key == 27:
                        break

            result.frames_processed += 1
            if progress_callback is not None:
                progress_callback(
                    result.frames_processed,
                    num_frames,
                    f"Exporting frame {result.frames_processed}/{num_frames or '?'}",
                )
    except Exception:
        if visualizer is not None:
            visualizer.release(destroy_windows=show_window)
            visualizer = None
        if temp_out_video_path is not None:
            temp_out_video_path.unlink(missing_ok=True)
        raise
    finally:
        if visualizer is not None:
            visualizer.release(destroy_windows=show_window)
        cap.release()

    if cancelled:
        if temp_out_video_path is not None:
            temp_out_video_path.unlink(missing_ok=True)
        result.cancelled = True
        return result

    if (
        write_video
        and temp_out_video_path is not None
        and resolved_out_video_path is not None
    ):
        result.tracked_video_path = _finalize_tracked_video(
            temp_out_video_path,
            resolved_out_video_path,
            source_sample_aspect_ratio,
        )

    result.nix_csv_path = exporter.export(out_nix_csv_file)
    return result


__all__ = [
    "BehaviorAnalyzer",
    "CompiledZone",
    "GlitterExportResult",
    "GlitterNixExporter",
    "TrackingVisualizer",
    "tracks2nix",
    "validate_nix_csv",
]
