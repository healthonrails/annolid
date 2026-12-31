"""Glue code that combines the bundled Video-Depth-Anything model with the Annolid UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import base64
import io
import json
import os
import tempfile

import cv2
import imageio
import numpy as np
import torch

from annolid.core.media.video import CV2Video
from annolid.three_d.geometry_io import (
    write_ply_point_cloud,
    write_point_cloud_csv,
)
from annolid.utils.logger import logger
from annolid.utils.annotation_store import AnnotationStore
from annolid.utils.safe_torch_load import safe_torch_load

from .download_weights import ensure_checkpoints
from .utils import save_video
from .utils.dc_utils import _colorize_depth_inferno_rgb
from .video_depth_anything import VideoDepthAnything as BatchVideoDepthAnything
from .video_depth_anything.video_depth_stream import (
    VideoDepthAnything as StreamingVideoDepthAnything,
)


def _get_colormap(name: str):
    """Return a Matplotlib colormap lazily without relying on deprecated ``cm.get_cmap``."""
    import matplotlib

    colormaps = getattr(matplotlib, "colormaps", None)
    if colormaps is not None and hasattr(colormaps, "get_cmap"):
        return colormaps.get_cmap(name)
    return matplotlib.cm.get_cmap(name)


def _depth_display_range(depth: np.ndarray) -> Tuple[float, float]:
    finite = np.asarray(depth, dtype=np.float32)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    lo = float(np.percentile(finite, 1.0))
    hi = float(np.percentile(finite, 99.0))
    if hi - lo < 1e-6:
        lo = float(finite.min())
        hi = float(finite.max())
        if hi - lo < 1e-6:
            hi = lo + 1e-6
    return lo, hi


def _colorize_depth_map(
    depth_map: np.ndarray, grayscale: bool
) -> Tuple[np.ndarray, float, float]:
    depth = np.asarray(depth_map, dtype=np.float32)
    d_min, d_max = _depth_display_range(depth)
    safe_depth = np.where(np.isfinite(depth), depth, d_min)
    depth_clipped = np.clip(safe_depth, d_min, d_max)
    normalized = (depth_clipped - d_min) / (d_max - d_min + 1e-9)
    indices = np.clip(np.round(normalized * 255.0), 0, 255).astype(np.uint8)
    if grayscale:
        return np.repeat(indices[..., None], 3, axis=2), d_min, d_max
    colored = _colorize_depth_inferno_rgb(indices)
    return colored, d_min, d_max


def _quantize_depth(depth: np.ndarray) -> Tuple[np.ndarray, float, float]:
    depth = np.asarray(depth, dtype=np.float32)
    finite = depth[np.isfinite(depth)]
    if finite.size == 0:
        return np.zeros(depth.shape, dtype=np.uint16), 0.0, 1.0
    d_min = float(finite.min())
    d_max = float(finite.max())
    if abs(d_max - d_min) < 1e-6:
        d_max = d_min + 1e-6
    safe_depth = np.where(np.isfinite(depth), depth, d_min)
    normalized = (safe_depth - d_min) / (d_max - d_min)
    quantized = np.clip(np.round(normalized * 65535.0), 0, 65535).astype(np.uint16)
    return quantized, d_min, d_max


def _append_depth_ndjson(output_dir: Path, record: Dict[str, object]) -> Path:
    ndjson_path = output_dir / "depth.ndjson"
    with ndjson_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record))
        fh.write("\n")
    return ndjson_path


def _frame_positions(total_frames: int, stride: int, max_len: int) -> List[int]:
    positions = list(range(0, total_frames, stride))
    if max_len > 0 and len(positions) > max_len:
        return positions[:max_len]
    return positions


def _prepare_frame_sequence(
    video_loader: CV2Video, max_len: int, target_fps: int
) -> Tuple[List[int], float]:
    orig_fps = video_loader.get_fps()
    if not orig_fps or orig_fps <= 0:
        orig_fps = float(target_fps if target_fps > 0 else 30.0)
    fps = orig_fps if target_fps < 0 else target_fps
    stride = max(int(round(orig_fps / fps)) if fps > 0 else 1, 1)
    total_frames = video_loader.total_frames()
    positions = _frame_positions(total_frames, stride, max_len)
    return positions, fps if fps > 0 else 30.0


def _load_frames(
    video_path: Path, max_len: int, target_fps: int, max_res: int
) -> Tuple[np.ndarray, float, List[int]]:
    generator, fps, positions = _iterate_frames(
        video_path, max_len, target_fps, max_res
    )
    frames = [frame for frame in generator]
    if not frames:
        return np.zeros((0, 0, 0, 0)), fps, []
    return np.stack(frames), fps, positions


def _iterate_frames(
    video_path: Path, max_len: int, target_fps: int, max_res: int
) -> Tuple[Iterator[np.ndarray], float, List[int]]:
    video_loader = CV2Video(str(video_path))
    positions, fps = _prepare_frame_sequence(video_loader, max_len, target_fps)

    def frame_generator():
        try:
            for idx in positions:
                frame = video_loader.load_frame(idx)
                if max_res > 0:
                    height, width = frame.shape[:2]
                    if max(height, width) > max_res:
                        scale = max_res / max(height, width)
                        frame = cv2.resize(
                            frame,
                            (max(int(width * scale), 1), max(int(height * scale), 1)),
                            interpolation=cv2.INTER_AREA,
                        )
                yield frame
        finally:
            video_loader.release()

    return frame_generator(), fps, positions


def _save_depth_frames(
    depths: np.ndarray, output_dir: Path, grayscale: bool
) -> List[str]:
    depth_frames_dir = output_dir / "depth_frames"
    depth_frames_dir.mkdir(parents=True, exist_ok=True)
    flattened = np.asarray(depths, dtype=np.float32).reshape(-1)
    finite = flattened[np.isfinite(flattened)]
    d_min = float(finite.min()) if finite.size else 0.0
    d_max = float(finite.max()) if finite.size else 1.0
    if abs(d_max - d_min) < 1e-6:
        d_max = d_min + 1e-6
    result_paths: List[str] = []
    for idx, depth in enumerate(depths):
        depth_arr = np.asarray(depth, dtype=np.float32)
        safe_depth = np.where(np.isfinite(depth_arr), depth_arr, d_min)
        normalized = np.clip((safe_depth - d_min) / (d_max - d_min + 1e-9), 0.0, 1.0)
        vis = np.clip(np.round(normalized * 255.0), 0, 255).astype(np.uint8)
        if grayscale:
            imageio.imwrite(str(depth_frames_dir / f"depth_{idx:05d}.png"), vis)
        else:
            colored = _colorize_depth_inferno_rgb(vis)
            imageio.imwrite(str(depth_frames_dir / f"depth_{idx:05d}.png"), colored)
        result_paths.append(str(depth_frames_dir / f"depth_{idx:05d}.png"))
    return result_paths


def _safe_int(value: Optional[object]) -> Optional[int]:
    from annolid.utils.coerce import safe_int as _coerce_safe_int

    return _coerce_safe_int(value, reject_bool=False)


def _tracking_frame_json_path(results_dir: Path, frame_index: int) -> Path:
    return results_dir / f"{results_dir.name}_{frame_index:09d}.json"


def _read_shapes_from_json(
    frame_path: Path,
) -> Tuple[Optional[List[Dict[str, object]]], Optional[int], Optional[int]]:
    if not frame_path.is_file():
        return None, None, None
    try:
        payload = json.loads(frame_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Unable to read tracking JSON %s: %s", frame_path, exc)
        return None, None, None
    shapes = payload.get("shapes") or []
    width = _safe_int(payload.get("imageWidth"))
    height = _safe_int(payload.get("imageHeight"))
    return shapes, width, height


def _load_shapes_for_frame(
    results_dir: Path, frame_index: int
) -> Tuple[List[Dict[str, object]], Optional[int], Optional[int]]:
    frame_path = _tracking_frame_json_path(results_dir, frame_index)
    shapes, width, height = _read_shapes_from_json(frame_path)
    if shapes is not None:
        return shapes, width, height
    try:
        store = AnnotationStore.for_frame_path(frame_path)
        record = store.get_frame(frame_index)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Unable to read annotation store for frame %d: %s", frame_index, exc
        )
        return [], None, None
    if not record:
        return [], None, None
    shapes = record.get("shapes") or []
    width = _safe_int(record.get("imageWidth"))
    height = _safe_int(record.get("imageHeight"))
    return shapes, width, height


def _scaled_polygon_from_shape(
    shape: Dict[str, object], scale_x: float, scale_y: float
) -> Optional[np.ndarray]:
    points = shape.get("points")
    if not points:
        return None
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return None
    shape_type = shape.get("shape_type")
    if shape_type == "rectangle" and arr.shape[0] >= 2:
        top_left, bottom_right = arr[0], arr[1]
        polygon = np.array(
            [
                [top_left[0], top_left[1]],
                [bottom_right[0], top_left[1]],
                [bottom_right[0], bottom_right[1]],
                [top_left[0], bottom_right[1]],
            ],
            dtype=np.float32,
        )
    else:
        if arr.shape[0] < 3:
            return None
        polygon = arr.copy()
    polygon[:, 0] *= scale_x
    polygon[:, 1] *= scale_y
    return np.round(polygon).astype(np.int32)


def _rasterize_shape_labels(
    shapes: List[Dict[str, object]],
    height: int,
    width: int,
    source_width: Optional[int],
    source_height: Optional[int],
) -> np.ndarray:
    num_pixels = height * width
    labels = np.full(num_pixels, "", dtype=object)
    if num_pixels == 0:
        return labels
    occupied = np.zeros((height, width), dtype=bool)
    scale_x = float(width) / float(source_width) if source_width else 1.0
    scale_y = float(height) / float(source_height) if source_height else 1.0
    for shape in shapes:
        label = shape.get("label")
        if not label:
            continue
        polygon = _scaled_polygon_from_shape(shape, scale_x, scale_y)
        if polygon is None or polygon.shape[0] < 3:
            continue
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [polygon], 1)
        mask_bool = mask.astype(bool)
        assign_mask = mask_bool & ~occupied
        if not assign_mask.any():
            continue
        assigned_indices = assign_mask.reshape(-1)
        labels[assigned_indices] = str(label)
        occupied |= assign_mask
    return labels


def _frame_region_labels(
    tracking_dir: Path,
    frame_index: int,
    height: int,
    width: int,
    cache: Dict[int, Optional[np.ndarray]],
) -> Optional[np.ndarray]:
    frame_key = int(frame_index)
    if frame_key in cache:
        return cache[frame_key]
    shapes, src_width, src_height = _load_shapes_for_frame(tracking_dir, frame_key)
    if not shapes:
        cache[frame_key] = None
        return None
    labels = _rasterize_shape_labels(shapes, height, width, src_width, src_height)
    cache[frame_key] = labels
    return labels


def _write_point_cloud_csv(
    path: Path,
    points: np.ndarray,
    intensity: np.ndarray,
    colors: Optional[np.ndarray] = None,
    region_labels: Optional[np.ndarray] = None,
) -> None:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    region_seq = None
    if region_labels is not None:
        region_arr = np.asarray(region_labels).reshape(-1)
        if region_arr.shape[0] != pts.shape[0]:
            logger.warning(
                "Region labels count %d differs from point count %d for %s",
                region_arr.shape[0],
                pts.shape[0],
                path,
            )
        else:
            region_seq = region_arr.tolist()
    write_point_cloud_csv(
        path,
        pts,
        intensity=intensity,
        colors=colors,
        region_labels=region_seq,
        drop_non_finite=True,
    )


def _create_depth_preview_overlay(
    depth_map: np.ndarray, grayscale: bool
) -> Tuple[np.ndarray, float, float]:
    visualization, d_min, d_max = _colorize_depth_map(depth_map, grayscale)
    return np.ascontiguousarray(visualization), d_min, d_max


def _depth_map_to_base64_png(depth: np.ndarray, height: int, width: int) -> str:
    image = depth.reshape((height, width))
    buffer = io.BytesIO()
    imageio.imwrite(buffer, image, format="png")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return encoded


def _build_depth_record(
    video_name: str,
    frame_index: int,
    depth_map: np.ndarray,
    image_height: int,
    image_width: int,
) -> Dict[str, object]:
    quantized, d_min, d_max = _quantize_depth(depth_map)
    depth_png = _depth_map_to_base64_png(quantized, image_height, image_width)
    return {
        "version": "Depth-Anything",
        "flags": {},
        "shapes": [],
        "imagePath": "",
        "imageHeight": int(image_height),
        "imageWidth": int(image_width),
        "otherData": {
            "depth_map": {
                "image_data": depth_png,
                "scale": {"min": d_min, "max": d_max},
                "dtype": "uint16",
            }
        },
        "frame_index": int(frame_index),
        "video_name": video_name,
    }


def _select_device() -> torch.device:
    from annolid.utils.devices import resolve_torch_device

    return resolve_torch_device(prefer_cuda_index=True, torch_module=torch)


def _load_model(
    encoder: str,
    metric: bool,
    checkpoint_path: Path,
    device: torch.device,
    streaming: bool = True,
) -> Union[BatchVideoDepthAnything, StreamingVideoDepthAnything]:
    model_configs = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
        "vitb": {
            "encoder": "vitb",
            "features": 128,
            "out_channels": [96, 192, 384, 768],
        },
        "vitl": {
            "encoder": "vitl",
            "features": 256,
            "out_channels": [256, 512, 1024, 1024],
        },
    }
    if encoder not in model_configs:
        raise ValueError(
            f"Unknown encoder {encoder!r}; expected one of {list(model_configs)}."
        )

    checkpoint_suffix = (
        "metric_video_depth_anything" if metric else "video_depth_anything"
    )
    expected_checkpoint = checkpoint_path / f"{checkpoint_suffix}_{encoder}.pth"
    if not expected_checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint {expected_checkpoint} not found. "
            "Download the Video-Depth-Anything weights and place them under annolid/depth/checkpoints."
        )

    cfg = model_configs[encoder]
    model_cls = StreamingVideoDepthAnything if streaming else BatchVideoDepthAnything
    model = model_cls(**cfg, metric=metric)
    state = safe_torch_load(expected_checkpoint, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    return model


def _write_depth_exr_frame(
    depth: np.ndarray,
    output_exr: Path,
    *,
    openexr_mod: Any,
    imath_mod: Any,
    exr_header: Any = None,
) -> Any:
    """Write one float32 Z-channel EXR frame and return the reusable header."""
    if exr_header is None:
        exr_header = openexr_mod.Header(depth.shape[1], depth.shape[0])
        exr_header["channels"] = {
            "Z": imath_mod.Channel(imath_mod.PixelType(imath_mod.PixelType.FLOAT))
        }
    exr_file = openexr_mod.OutputFile(str(output_exr), exr_header)
    try:
        exr_file.writePixels({"Z": depth.astype(np.float32).tobytes()})
    finally:
        exr_file.close()
    return exr_header


def _write_depth_point_cloud_frame(
    *,
    frame_rgb: np.ndarray,
    depth: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    ply_dir: Path,
    frame_seq_idx: int,
    frame_pos: int,
    save_point_clouds: bool,
    save_point_cloud_ply: bool,
    include_region_labels: bool,
    tracking_results_dir_path: Optional[Path],
    region_cache: Dict[int, Any],
) -> Tuple[Optional[str], Optional[str]]:
    """Back-project one depth map and emit optional CSV and/or PLY point clouds."""
    z = np.asarray(depth, dtype=np.float32)
    points = np.stack(
        (np.multiply(x_grid, z), np.multiply(y_grid, z), z),
        axis=-1,
    ).reshape(-1, 3)
    colors = np.asarray(frame_rgb).reshape(-1, 3)
    csv_out: Optional[str] = None
    ply_out: Optional[str] = None
    if save_point_clouds:
        csv_path = ply_dir / f"point_{frame_seq_idx:04d}.csv"
        region_labels = None
        if include_region_labels and tracking_results_dir_path is not None:
            region_labels = _frame_region_labels(
                tracking_results_dir_path,
                int(frame_pos),
                int(depth.shape[-2]),
                int(depth.shape[-1]),
                region_cache,
            )
        _write_point_cloud_csv(
            csv_path,
            points,
            z.reshape(-1, 1),
            colors=colors,
            region_labels=region_labels,
        )
        csv_out = str(csv_path)
    if save_point_cloud_ply:
        ply_path = ply_dir / f"point_{frame_seq_idx:04d}.ply"
        write_ply_point_cloud(
            ply_path,
            points,
            colors=colors,
            intensity=z.reshape(-1),
            binary=True,
            comment=f"Annolid depth point cloud frame {frame_seq_idx}",
        )
        ply_out = str(ply_path)
    return csv_out, ply_out


def run_video_depth_anything(
    input_video: str,
    output_dir: str,
    encoder: str = "vits",
    input_size: int = 518,
    max_res: int = 1280,
    max_len: int = -1,
    target_fps: int = -1,
    metric: bool = False,
    fp32: bool = False,
    grayscale: bool = False,
    save_npz: bool = False,
    save_exr: bool = False,
    focal_length_x: float = 470.4,
    focal_length_y: float = 470.4,
    checkpoint_root: Optional[str] = None,
    progress_callback: Optional[Callable[[int], None]] = None,
    preview_callback: Optional[Callable[[Dict[str, object]], None]] = None,
    streaming: bool = True,
    save_depth_video: bool = False,
    save_depth_frames: bool = False,
    save_point_clouds: bool = False,
    save_point_cloud_ply: bool = False,
    include_region_labels: bool = False,
) -> Dict[str, Optional[List[str]]]:
    """Run depth estimation on ``input_video`` and save the outputs."""

    input_path = Path(input_video).expanduser()
    if not input_path.is_file():
        raise FileNotFoundError(f"Video '{input_path}' does not exist.")

    output_dir_path = Path(output_dir).expanduser().resolve()
    output_dir_path.mkdir(parents=True, exist_ok=True)

    tracking_results_dir_path: Optional[Path] = None
    region_cache: Dict[int, Optional[np.ndarray]] = {}
    if include_region_labels:
        tracking_candidate = input_path.with_suffix("")
        if tracking_candidate.is_dir():
            tracking_results_dir_path = tracking_candidate

    base_name = input_path.stem
    depth_vis_path = output_dir_path / f"{base_name}_vis.mp4"
    checkpoint_base = (
        Path(checkpoint_root).expanduser().resolve()
        if checkpoint_root
        else Path(__file__).resolve().parent / "checkpoints"
    )
    checkpoint_base.mkdir(parents=True, exist_ok=True)
    model_key = f"{'metric_' if metric else ''}video_depth_anything_{encoder}"
    ensure_checkpoints([model_key], dest=checkpoint_base)

    if save_point_clouds or save_point_cloud_ply:
        fx = float(focal_length_x)
        fy = float(focal_length_y)
        if not np.isfinite(fx) or fx <= 0.0 or not np.isfinite(fy) or fy <= 0.0:
            raise ValueError(
                f"focal_length_x ({focal_length_x}) and focal_length_y ({focal_length_y}) "
                "must be finite positive numbers."
            )
    else:
        fx = float(focal_length_x)
        fy = float(focal_length_y)

    openexr_mod = None
    imath_mod = None
    if save_exr:
        try:
            import OpenEXR  # noqa: F401
            import Imath  # noqa: F401

            openexr_mod = OpenEXR
            imath_mod = Imath
        except ImportError as exc:
            raise RuntimeError("Saving EXR requires OpenEXR and Imath.") from exc

    device = _select_device()
    if device.type != "cuda" and not fp32:
        logger.info(
            "Video Depth Anything: forcing FP32 inference on %s device for stable depth values.",
            device.type,
        )
        fp32 = True
    model = _load_model(encoder, metric, checkpoint_base, device, streaming=streaming)
    infer_device = device.type

    ndjson_path = output_dir_path / "depth.ndjson"
    result: Dict[str, Optional[List[str]]] = {
        "output_dir": [str(output_dir_path)],
    }

    if streaming:
        frame_iter, actual_fps, frame_positions = _iterate_frames(
            input_path, max_len=max_len, target_fps=target_fps, max_res=max_res
        )
        total_positions = len(frame_positions)
        safe_fps = (
            float(actual_fps)
            if actual_fps and np.isfinite(float(actual_fps)) and float(actual_fps) > 0.0
            else 30.0
        )

        depths_for_npz: List[np.ndarray] = []
        depth_frame_paths: List[str] = []
        point_csv_paths: List[str] = []
        point_ply_paths: List[str] = []
        depth_frames_dir = output_dir_path / "depth_frames"
        if save_depth_frames:
            depth_frames_dir.mkdir(parents=True, exist_ok=True)
        depth_exr_dir = output_dir_path / f"{base_name}_depths_exr"
        if save_exr:
            depth_exr_dir.mkdir(parents=True, exist_ok=True)
        ply_dir = output_dir_path / "point_clouds"

        video_writer = None
        exr_header = None
        grid_shape: Optional[Tuple[int, int]] = None
        x_grid: Optional[np.ndarray] = None
        y_grid: Optional[np.ndarray] = None
        processed_frames = 0
        tmp_ndjson_path: Optional[Path] = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(output_dir_path),
                prefix=".depth.",
                suffix=".ndjson.tmp",
                delete=False,
            ) as ndjson_fh:
                tmp_ndjson_path = Path(ndjson_fh.name)
                for idx, frame in enumerate(frame_iter, start=1):
                    depth = model.infer_video_depth_one(
                        frame, input_size=input_size, device=infer_device, fp32=fp32
                    )
                    frame_pos = (
                        frame_positions[idx - 1]
                        if idx - 1 < len(frame_positions)
                        else idx - 1
                    )
                    processed_frames += 1

                    if save_npz:
                        depths_for_npz.append(depth)

                    vis_rgb: Optional[np.ndarray] = None
                    display_min = 0.0
                    display_max = 1.0
                    if preview_callback or save_depth_video or save_depth_frames:
                        vis_rgb, display_min, display_max = (
                            _create_depth_preview_overlay(depth, grayscale=grayscale)
                        )

                    if preview_callback and vis_rgb is not None:
                        preview_callback(
                            {
                                "frame_index": frame_pos,
                                "overlay": vis_rgb,
                                "depth_stats": {
                                    "min": float(np.nanmin(depth)),
                                    "max": float(np.nanmax(depth)),
                                    "mean": float(np.nanmean(depth)),
                                    "display_min": display_min,
                                    "display_max": display_max,
                                },
                            }
                        )

                    if save_depth_video and vis_rgb is not None:
                        if video_writer is None:
                            video_writer = imageio.get_writer(
                                str(depth_vis_path),
                                fps=safe_fps,
                                macro_block_size=1,
                                codec="libx264",
                                ffmpeg_params=["-crf", "18"],
                            )
                        video_writer.append_data(vis_rgb)

                    if save_depth_frames and vis_rgb is not None:
                        frame_out = depth_frames_dir / f"depth_{idx - 1:05d}.png"
                        to_write = vis_rgb[..., 0] if grayscale else vis_rgb
                        imageio.imwrite(str(frame_out), to_write)
                        depth_frame_paths.append(str(frame_out))

                    if save_exr and openexr_mod is not None and imath_mod is not None:
                        exr_header = _write_depth_exr_frame(
                            depth,
                            depth_exr_dir / f"frame_{idx - 1:05d}.exr",
                            openexr_mod=openexr_mod,
                            imath_mod=imath_mod,
                            exr_header=exr_header,
                        )

                    if save_point_clouds or save_point_cloud_ply:
                        height, width = int(depth.shape[-2]), int(depth.shape[-1])
                        if grid_shape != (height, width):
                            xg, yg = np.meshgrid(
                                np.arange(width, dtype=np.float32),
                                np.arange(height, dtype=np.float32),
                            )
                            x_grid = (xg - width / 2.0) / fx
                            y_grid = (yg - height / 2.0) / fy
                            grid_shape = (height, width)
                        assert x_grid is not None and y_grid is not None
                        csv_out, ply_out = _write_depth_point_cloud_frame(
                            frame_rgb=frame,
                            depth=depth,
                            x_grid=x_grid,
                            y_grid=y_grid,
                            ply_dir=ply_dir,
                            frame_seq_idx=idx - 1,
                            frame_pos=int(frame_pos),
                            save_point_clouds=save_point_clouds,
                            save_point_cloud_ply=save_point_cloud_ply,
                            include_region_labels=include_region_labels,
                            tracking_results_dir_path=tracking_results_dir_path,
                            region_cache=region_cache,
                        )
                        if csv_out is not None:
                            point_csv_paths.append(csv_out)
                        if ply_out is not None:
                            point_ply_paths.append(ply_out)

                    if progress_callback and total_positions:
                        progress_callback(min(int(idx / total_positions * 100), 100))

                    record = _build_depth_record(
                        input_path.name,
                        frame_pos,
                        depth,
                        frame.shape[0],
                        frame.shape[1],
                    )
                    ndjson_fh.write(json.dumps(record))
                    ndjson_fh.write("\n")

                if processed_frames == 0:
                    raise RuntimeError(
                        "No frames were processed for streaming inference."
                    )
                ndjson_fh.flush()
                try:
                    os.fsync(ndjson_fh.fileno())
                except OSError:
                    pass

            os.replace(tmp_ndjson_path, ndjson_path)
            tmp_ndjson_path = None
        finally:
            if video_writer is not None:
                video_writer.close()
            if tmp_ndjson_path is not None:
                tmp_ndjson_path.unlink(missing_ok=True)

        if progress_callback:
            progress_callback(100)

        if save_depth_video and depth_vis_path.exists():
            result["depth_visualization"] = [str(depth_vis_path)]
        if depth_frame_paths:
            result["depth_frames"] = depth_frame_paths
        if ndjson_path.exists():
            result["depth_ndjson"] = [str(ndjson_path)]
        if save_npz:
            depth_npz_path = output_dir_path / f"{base_name}_depths.npz"
            np.savez_compressed(depth_npz_path, depths=np.stack(depths_for_npz))
            result["npz"] = [str(depth_npz_path)]
        if save_exr:
            result["exr"] = [str(depth_exr_dir)]
        if point_csv_paths:
            result["point_cloud_csv"] = point_csv_paths
        if point_ply_paths:
            result["point_cloud_ply"] = point_ply_paths

        if fp32 and device.type == "cuda":
            from annolid.utils.devices import clear_device_cache

            clear_device_cache(torch_module=torch, device=device)
        return result

    frames, actual_fps, frame_indices = _load_frames(
        input_path, max_len=max_len, target_fps=target_fps, max_res=max_res
    )
    depths, fps = model.infer_video_depth(
        frames=frames,
        target_fps=actual_fps,
        input_size=input_size,
        device=infer_device,
        fp32=fp32,
        progress_callback=progress_callback,
    )
    tmp_ndjson_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(output_dir_path),
            prefix=".depth.",
            suffix=".ndjson.tmp",
            delete=False,
        ) as ndjson_fh:
            tmp_ndjson_path = Path(ndjson_fh.name)
            for frame_idx, depth_map, frame_img in zip(frame_indices, depths, frames):
                record = _build_depth_record(
                    input_path.name,
                    frame_idx,
                    depth_map,
                    frame_img.shape[0],
                    frame_img.shape[1],
                )
                ndjson_fh.write(json.dumps(record))
                ndjson_fh.write("\n")
            ndjson_fh.flush()
            try:
                os.fsync(ndjson_fh.fileno())
            except OSError:
                pass
        os.replace(tmp_ndjson_path, ndjson_path)
        tmp_ndjson_path = None
    finally:
        if tmp_ndjson_path is not None:
            tmp_ndjson_path.unlink(missing_ok=True)

    depth_vis_output: Optional[str] = None
    if save_depth_video:
        save_video(
            depths,
            str(depth_vis_path),
            fps=float(fps) if fps else 30.0,
            is_depths=True,
            grayscale=grayscale,
        )
        depth_vis_output = str(depth_vis_path)

    depth_frame_paths = []
    if save_depth_frames:
        depth_frame_paths = _save_depth_frames(depths, output_dir_path, grayscale)

    if depth_vis_output:
        result["depth_visualization"] = [depth_vis_output]
    if depth_frame_paths:
        result["depth_frames"] = depth_frame_paths
    if ndjson_path.exists():
        result["depth_ndjson"] = [str(ndjson_path)]

    if save_npz:
        depth_npz_path = output_dir_path / f"{base_name}_depths.npz"
        np.savez_compressed(depth_npz_path, depths=depths)
        result["npz"] = [str(depth_npz_path)]

    if save_exr and openexr_mod is not None and imath_mod is not None:
        depth_exr_dir = output_dir_path / f"{base_name}_depths_exr"
        depth_exr_dir.mkdir(exist_ok=True)
        header = None
        for idx, depth in enumerate(depths):
            header = _write_depth_exr_frame(
                depth,
                depth_exr_dir / f"frame_{idx:05d}.exr",
                openexr_mod=openexr_mod,
                imath_mod=imath_mod,
                exr_header=header,
            )
        result["exr"] = [str(depth_exr_dir)]

    if (
        (save_point_clouds or save_point_cloud_ply)
        and depths is not None
        and len(depths)
    ):
        width, height = depths[0].shape[-1], depths[0].shape[-2]
        x, y = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        x = (x - width / 2.0) / fx
        y = (y - height / 2.0) / fy
        point_csv_paths = []
        point_ply_paths = []
        ply_dir = output_dir_path / "point_clouds"
        for idx, (color_image, depth_map) in enumerate(zip(frames, depths)):
            frame_index = int(frame_indices[idx]) if idx < len(frame_indices) else idx
            csv_out, ply_out = _write_depth_point_cloud_frame(
                frame_rgb=color_image,
                depth=depth_map,
                x_grid=x,
                y_grid=y,
                ply_dir=ply_dir,
                frame_seq_idx=idx,
                frame_pos=frame_index,
                save_point_clouds=save_point_clouds,
                save_point_cloud_ply=save_point_cloud_ply,
                include_region_labels=include_region_labels,
                tracking_results_dir_path=tracking_results_dir_path,
                region_cache=region_cache,
            )
            if csv_out is not None:
                point_csv_paths.append(csv_out)
            if ply_out is not None:
                point_ply_paths.append(ply_out)
        if point_csv_paths:
            result["point_cloud_csv"] = point_csv_paths
        if point_ply_paths:
            result["point_cloud_ply"] = point_ply_paths

    if fp32 and device.type == "cuda":
        from annolid.utils.devices import clear_device_cache

        clear_device_cache(torch_module=torch, device=device)

    return result
