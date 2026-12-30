from __future__ import annotations

import logging
import math
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

import cv2
import numpy as np

from annolid.core.media.timing import FrameTimestamps, load_frame_timestamps_csv
from annolid.motion.optical_flow import (
    compute_mask_motion_index,
    compute_optical_flow_field,
    flow_polar_to_hsv_bgr,
    normalize_optical_flow_backend,
    to_grayscale,
)
from annolid.utils import draw
from annolid.utils.devices import clear_device_cache, resolve_torch_device

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


def _require_pandas():
    import pandas as pd

    return pd


def _require_mask_util():
    import pycocotools.mask as mask_util

    return mask_util


def _parse_rle_mask(raw_mask: Any) -> Optional[dict[str, Any]]:
    """Safely parse a COCO RLE segmentation mask from a CSV cell or dict."""
    from annolid.postprocessing.glitter_behavior import parse_rle_mask

    return parse_rle_mask(raw_mask)


def _safe_finite_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _derive_motion_csv_path(tracking_results_path: str | Path) -> Path:
    path = Path(tracking_results_path)
    return path.with_name(f"{path.stem}_motion.csv")


def _atomic_write_dataframe_csv(df: pd.DataFrame, output_path: str | Path) -> Path:
    from annolid.utils.atomic_io import atomic_write_dataframe_csv as _write_csv

    target = Path(output_path)
    _write_csv(target, df, index=False)
    return target


class FreezingAnalyzer:
    """Estimation of motion by optical flow and mask IOU across frames."""

    def __init__(
        self,
        video_file: str | Path,
        tracking_results: str | Path | None,
        iou_threshold: float = 0.9,
        motion_threshold: float = 0.12,
        target_instance: str = "Mouse",
        *,
        flow_backend: str = "farneback",
        flow_scale: float = 1.0,
        flow_max_dim: Optional[int] = None,
        timestamps: FrameTimestamps | Path | str | None = None,
        exclusion_mask: Optional[np.ndarray] = None,
        zone_file: Optional[Path | str] = None,
    ):
        self.video_file = str(video_file) if video_file is not None else ""
        iou_val = float(iou_threshold)
        self.iou_threshold = (
            float(np.clip(iou_val, 0.0, 1.0)) if math.isfinite(iou_val) else 0.9
        )
        motion_val = float(motion_threshold)
        self.motion_threshold = (
            max(0.0, motion_val) if math.isfinite(motion_val) else 0.12
        )
        self.target_instance = target_instance
        self.flow_backend = normalize_optical_flow_backend(flow_backend)
        scale_val = float(flow_scale)
        self.flow_scale = (
            min(1.0, scale_val)
            if (math.isfinite(scale_val) and scale_val > 0.0)
            else 1.0
        )
        self.flow_max_dim = (
            int(flow_max_dim)
            if (flow_max_dim is not None and int(flow_max_dim) > 0)
            else None
        )
        self._flow_fallback_state: dict[str, bool] = {}
        if isinstance(timestamps, FrameTimestamps):
            self.timestamps: Optional[FrameTimestamps] = timestamps
        elif timestamps is not None:
            self.timestamps = load_frame_timestamps_csv(timestamps)
        else:
            self.timestamps = None
        self.tracking_results_name = (
            str(tracking_results) if tracking_results is not None else None
        )
        self.motion_model = None
        self.last_motion_csv_path: Optional[Path] = None
        self.last_motion_video_path: Optional[Path] = None
        self.warnings: list[str] = []
        self._explicit_exclusion_mask: Optional[np.ndarray] = (
            np.asarray(exclusion_mask, dtype=bool)
            if exclusion_mask is not None
            else None
        )
        self._zone_file: Optional[Path] = (
            Path(zone_file).expanduser().resolve() if zone_file is not None else None
        )
        pd = _require_pandas()
        if tracking_results:
            self.tracking_results = pd.read_csv(tracking_results).drop(
                columns=["Unnamed: 0"], errors="ignore"
            )
        else:
            self.tracking_results = pd.DataFrame()

        self.motion_values: list[tuple[Any, Any, float, float, int]] = []

    def instances(self, frame_number: int) -> pd.DataFrame:
        pd = _require_pandas()
        df = self.tracking_results
        if df is None or df.empty or "frame_number" not in df.columns:
            return pd.DataFrame()
        return df[df.frame_number == frame_number]

    def _build_frame_groups(self) -> dict[int, pd.DataFrame]:
        pd = _require_pandas()
        df = self.tracking_results
        if df is None or df.empty or "frame_number" not in df.columns:
            return {}
        groups: dict[int, pd.DataFrame] = {}
        frame_nums = pd.to_numeric(df["frame_number"], errors="coerce")
        valid_mask = np.isfinite(frame_nums.to_numpy(dtype=np.float64))
        if not valid_mask.any():
            return {}
        valid_df = df.loc[valid_mask]
        has_inst = "instance_name" in valid_df.columns
        for frame_idx, group_df in valid_df.groupby(
            frame_nums.loc[valid_mask].astype(np.int64), sort=False
        ):
            if has_inst:
                group_df = group_df.dropna(subset=["instance_name"]).drop_duplicates(
                    subset=["instance_name"], keep="last"
                )
            groups[int(frame_idx)] = group_df
        return groups

    def _load_motion_model(
        self,
        vol_shape: tuple[int, int],
        pretrained_model: str | Path | None,
        *,
        device: Optional[str] = None,
    ):
        from annolid.motion import deformation

        model = deformation.build_model(
            vol_shape=vol_shape,
            pretrained_model=(
                str(pretrained_model) if pretrained_model is not None else None
            ),
            device=device,
        )
        if model is not None:
            model.eval()
        return model

    def motion(
        self,
        prev: np.ndarray,
        cur: np.ndarray,
        deep: bool = False,
        *,
        device: Optional[str] = None,
    ) -> np.ndarray:
        if self.motion_model is not None and deep:
            import torch

            try:
                model_device = next(self.motion_model.parameters()).device
            except StopIteration:
                model_device = resolve_torch_device(
                    device, fallback_to_auto=True, torch_module=torch
                )
            prev_c = to_grayscale(prev, dtype=np.float32)
            cur_c = to_grayscale(cur, dtype=np.float32)
            moving_image = torch.from_numpy(prev_c).unsqueeze(0).unsqueeze(0)
            fixed_image = torch.from_numpy(cur_c).unsqueeze(0).unsqueeze(0)

            def _infer_on(target_device: torch.device) -> torch.Tensor:
                with torch.inference_mode():
                    _warp, out_flow = self.motion_model(
                        moving_image.to(target_device),
                        fixed_image.to(target_device),
                    )
                return out_flow

            try:
                flow = _infer_on(model_device)
            except Exception as exc:
                if model_device.type == "cpu":
                    raise
                clear_device_cache(torch_module=torch, device=model_device)
                cpu_device = torch.device("cpu")
                warning = (
                    f"Deep motion model failed on {model_device} ({exc}); "
                    "retrying on CPU."
                )
                logger.warning(warning)
                if warning not in self.warnings:
                    self.warnings.append(warning)
                self.motion_model.to(cpu_device)
                flow = _infer_on(cpu_device)

            flow_np = flow.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
            if flow_np.shape[:2] != prev.shape[:2]:
                src_h, src_w = flow_np.shape[:2]
                dst_h, dst_w = prev.shape[:2]
                flow_np = cv2.resize(
                    flow_np,
                    (dst_w, dst_h),
                    interpolation=cv2.INTER_LINEAR,
                )
                if src_h > 0 and src_w > 0:
                    # SpatialTransformer deformation field is ordered (dy, dx).
                    flow_np[..., 0] *= float(dst_h) / float(src_h)
                    flow_np[..., 1] *= float(dst_w) / float(src_w)
            if not np.isfinite(flow_np).all():
                flow_np = np.nan_to_num(flow_np, nan=0.0, posinf=0.0, neginf=0.0)
            # Reorder SpatialTransformer (dy, dx) -> canonical optical-flow (dx, dy)
            # and preserve sub-pixel precision (default motion_threshold is 0.12 px).
            return np.ascontiguousarray(flow_np[..., [1, 0]], dtype=np.float32)

        return compute_optical_flow_field(
            prev,
            cur,
            scale=self.flow_scale,
            max_dim=self.flow_max_dim,
            backend=self.flow_backend,
            torch_device=device,
            farneback_pyr_scale=0.5,
            farneback_levels=3,
            farneback_winsize=15,
            farneback_iterations=3,
            farneback_poly_n=5,
            farneback_poly_sigma=1.2,
            _fallback_state=self._flow_fallback_state,
        )

    def _frame_from_video(self, video):
        while video.isOpened():
            success, frame = video.read()
            if success:
                yield frame
            else:
                break

    def get_video_writer(
        self,
        video_file: str | Path,
        target_fps: float,
        width: int,
        height: int,
        video_suffix: str = "results",
        *,
        output_path: Optional[str | Path] = None,
    ):
        video_name = (
            str(output_path)
            if output_path is not None
            else f"{os.path.splitext(str(video_file))[0]}_{video_suffix}.mp4"
        )
        if output_path is None:
            self.last_motion_video_path = Path(video_name)
        fps_safe = (
            float(target_fps)
            if math.isfinite(float(target_fps)) and float(target_fps) > 0
            else 30.0
        )
        video_writer = cv2.VideoWriter(
            video_name, cv2.VideoWriter_fourcc(*"mp4v"), fps_safe, (width, height)
        )
        return video_writer

    def instance_names(self):
        if (
            self.tracking_results is None
            or self.tracking_results.empty
            or "instance_name" not in self.tracking_results.columns
        ):
            return np.array([], dtype=object)
        return self.tracking_results.instance_name.dropna().unique()

    def mask_iou(self, row) -> float:
        mask_x = _parse_rle_mask(getattr(row, "segmentation_x", None))
        mask_y = _parse_rle_mask(getattr(row, "segmentation_y", None))
        if mask_x is None or mask_y is None:
            return 0.0
        try:
            mask_util = _require_mask_util()
            return float(mask_util.iou([mask_x], [mask_y], [False]).flatten()[0])
        except Exception:
            logger.debug("Failed computing mask IoU for motion row", exc_info=True)
            return 0.0

    def run(
        self,
        deep: bool = False,
        pretrained_model: str | Path | None = None,
        draw_grid: bool = False,
        show_window: bool = False,
        *,
        device: Optional[str] = None,
        write_video: bool = True,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> pd.DataFrame:
        pd = _require_pandas()
        self.motion_values = []
        self.last_motion_csv_path = None
        self.last_motion_video_path = None
        self.warnings = []
        self._flow_fallback_state = {}

        if not self.video_file or not Path(self.video_file).is_file():
            raise FileNotFoundError(f"Video file not found: {self.video_file}")

        video = cv2.VideoCapture(self.video_file)
        if not video.isOpened():
            video.release()
            raise RuntimeError(f"Unable to open video file: {self.video_file}")

        video_writer = None
        target_video_path: Optional[Path] = None
        tmp_video_path: Optional[Path] = None
        completed_cleanly = False
        cancelled = False
        try:
            width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
            raw_fps = float(video.get(cv2.CAP_PROP_FPS) or 0.0)
            frames_per_second = (
                raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else 30.0
            )
            total_frames = max(0, int(video.get(cv2.CAP_PROP_FRAME_COUNT) or 0))

            ret, frame1 = video.read()
            if not ret or frame1 is None:
                return (
                    self.tracking_results.copy()
                    if isinstance(self.tracking_results, pd.DataFrame)
                    else pd.DataFrame()
                )

            frame_groups = self._build_frame_groups()
            empty_frame_df = self.tracking_results.iloc[0:0]

            frame_number = 0
            prvs = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
            prvs = cv2.blur(prvs, (5, 5))
            prvs_instances = frame_groups.get(frame_number, empty_frame_df)

            active_exclusion_mask: Optional[np.ndarray] = None
            if self._explicit_exclusion_mask is not None or self._zone_file is not None:
                from annolid.postprocessing._video_frame_ops import (
                    resolve_exclusion_mask,
                )

                active_exclusion_mask = resolve_exclusion_mask(
                    prvs.shape[:2],
                    exclusion_mask=self._explicit_exclusion_mask,
                    zone_file=self._zone_file,
                )

            if active_exclusion_mask is not None:
                prvs = np.where(active_exclusion_mask, 0, prvs).astype(
                    prvs.dtype, copy=False
                )

            render_visuals = bool(write_video or show_window)

            should_load_deep = bool(deep) or pretrained_model is not None
            if should_load_deep:
                fallback_label = {
                    "farneback": "Farneback",
                    "dis": "DIS",
                    "raft": "RAFT",
                }.get(self.flow_backend, self.flow_backend)
                try:
                    self.motion_model = self._load_motion_model(
                        vol_shape=prvs.shape,
                        pretrained_model=pretrained_model,
                        device=device,
                    )
                except Exception as exc:
                    warning = (
                        f"Failed to load deep motion model ({pretrained_model}): {exc}; "
                        f"falling back to {fallback_label} optical flow."
                    )
                    logger.warning(warning)
                    self.warnings.append(warning)
                    self.motion_model = None
                if self.motion_model is None and not self.warnings:
                    warning = (
                        f"Deep motion model checkpoint not found ({pretrained_model}); "
                        f"falling back to {fallback_label} optical flow."
                    )
                    logger.warning(warning)
                    self.warnings.append(warning)
                deep = self.motion_model is not None
            else:
                self.motion_model = None

            if write_video:
                target_video_path = Path(
                    f"{os.path.splitext(str(self.video_file))[0]}_results.mp4"
                )
                target_video_path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    dir=str(target_video_path.parent),
                    prefix=f".{target_video_path.stem}.",
                    suffix=".mp4",
                    delete=False,
                ) as tmp_vid:
                    tmp_video_path = Path(tmp_vid.name)
                video_writer = self.get_video_writer(
                    self.video_file,
                    frames_per_second,
                    width,
                    height,
                    output_path=tmp_video_path,
                )
                if not video_writer.isOpened():
                    warning = (
                        f"Unable to open motion video writer at "
                        f"{target_video_path}; continuing without video export."
                    )
                    logger.warning(warning)
                    self.warnings.append(warning)
                    video_writer.release()
                    video_writer = None
                    try:
                        tmp_video_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    tmp_video_path = None
                    target_video_path = None
                    self.last_motion_video_path = None
                    render_visuals = bool(show_window)

            instance_status: dict[Any, int] = {
                inst: 0 for inst in self.instance_names()
            }

            while video.isOpened():
                if cancel_check is not None and cancel_check():
                    cancelled = True
                    break

                ret, frame2 = video.read()
                if not ret or frame2 is None:
                    break

                frame_number += 1
                current_instances = frame_groups.get(frame_number, empty_frame_df)

                if not prvs_instances.empty and not current_instances.empty:
                    df_prvs_cur = pd.merge(
                        prvs_instances,
                        current_instances,
                        how="inner",
                        on="instance_name",
                    )
                else:
                    df_prvs_cur = pd.DataFrame()

                next_gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
                next_gray = cv2.blur(next_gray, (5, 5))
                if active_exclusion_mask is not None:
                    next_gray = np.where(active_exclusion_mask, 0, next_gray).astype(
                        next_gray.dtype, copy=False
                    )

                if df_prvs_cur.empty and not render_visuals:
                    # Reset streak counters for absent instances so freezing state
                    # cannot leak across long tracking disappearances.
                    for inst_key in instance_status:
                        instance_status[inst_key] = 0
                    if progress_callback is not None:
                        progress_callback(
                            frame_number,
                            total_frames,
                            f"Estimating motion (frame {frame_number}/{total_frames or '?'})",
                        )
                    prvs = next_gray
                    frame1 = frame2
                    prvs_instances = current_instances
                    continue

                if not df_prvs_cur.empty:
                    df_prvs_cur["mask_iou"] = df_prvs_cur.apply(self.mask_iou, axis=1)

                # Feed unblurred color frames to RAFT (applying exclusion mask if set);
                # keep blurred grayscale for Farneback/DIS/deep deformation models.
                if not deep and self.flow_backend == "raft":
                    prev_flow_in = (
                        np.where(active_exclusion_mask[..., None], 0, frame1)
                        if active_exclusion_mask is not None
                        else frame1
                    )
                    next_flow_in = (
                        np.where(active_exclusion_mask[..., None], 0, frame2)
                        if active_exclusion_mask is not None
                        else frame2
                    )
                    flow = self.motion(prev_flow_in, next_flow_in, False, device=device)
                else:
                    flow = self.motion(prvs, next_gray, deep, device=device)
                mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                if active_exclusion_mask is not None:
                    mag = np.where(active_exclusion_mask, 0.0, mag)

                bgr = (
                    flow_polar_to_hsv_bgr(mag, ang, angle_in_degrees=False)
                    if render_visuals
                    else None
                )

                seen_instances: set[Any] = set()
                for _index, _row in df_prvs_cur.iterrows():
                    inst_name = _row.instance_name
                    seen_instances.add(inst_name)
                    instance_status.setdefault(inst_name, 0)
                    mask_motion = 0.0
                    # Forward flow (prvs -> next) is defined on frame1 (`_x`) coordinates.
                    parsed_mask = _parse_rle_mask(
                        getattr(_row, "segmentation_x", None)
                    ) or _parse_rle_mask(getattr(_row, "segmentation_y", None))
                    decoded_mask = None
                    if parsed_mask is not None:
                        try:
                            mask_util = _require_mask_util()
                            decoded_mask = mask_util.decode(parsed_mask)[:, :]
                            if active_exclusion_mask is not None:
                                if (
                                    decoded_mask.shape[:2]
                                    == active_exclusion_mask.shape[:2]
                                ):
                                    excl_for_mask = active_exclusion_mask
                                else:
                                    excl_for_mask = (
                                        cv2.resize(
                                            active_exclusion_mask.astype(np.uint8),
                                            (
                                                int(decoded_mask.shape[1]),
                                                int(decoded_mask.shape[0]),
                                            ),
                                            interpolation=cv2.INTER_NEAREST,
                                        )
                                        > 0
                                    )
                                effective_mask = np.where(
                                    excl_for_mask, 0, decoded_mask
                                )
                            else:
                                effective_mask = decoded_mask
                            mask_motion = compute_mask_motion_index(mag, effective_mask)
                        except Exception:
                            logger.debug(
                                "Failed decoding segmentation mask during motion estimation",
                                exc_info=True,
                            )
                            decoded_mask = None
                            mask_motion = 0.0

                    row_iou = _safe_finite_float(getattr(_row, "mask_iou", 0.0)) or 0.0
                    if (
                        row_iou >= self.iou_threshold
                        and mask_motion < self.motion_threshold
                    ):
                        # Cap hysteresis streak so exit latency stays bounded (~1-2 active frames)
                        # instead of growing proportionally to bout length.
                        instance_status[inst_name] = min(
                            6, instance_status[inst_name] + 1
                        )
                    else:
                        instance_status[inst_name] = max(
                            0, instance_status[inst_name] - 3
                        )

                    self.motion_values.append(
                        (
                            _row.frame_number_x,
                            inst_name,
                            mask_motion,
                            row_iou,
                            int(instance_status[inst_name] > 0),
                        )
                    )

                    if bgr is not None:
                        x1_val = _safe_finite_float(
                            getattr(_row, "x1_x", getattr(_row, "x1_y", None))
                        )
                        y1_val = _safe_finite_float(
                            getattr(_row, "y1_x", getattr(_row, "y1_y", None))
                        )
                        x2_val = _safe_finite_float(
                            getattr(_row, "x2_x", getattr(_row, "x2_y", None))
                        )
                        y2_val = _safe_finite_float(
                            getattr(_row, "y2_x", getattr(_row, "y2_y", None))
                        )
                        has_bbox = all(
                            v is not None for v in (x1_val, y1_val, x2_val, y2_val)
                        )

                        if decoded_mask is not None:
                            bgr = draw.draw_binary_masks(
                                bgr, [decoded_mask], [inst_name]
                            )
                            if has_bbox:
                                cx = int((x1_val + x2_val) / 2)
                                cy = int((y1_val + y2_val) / 2)
                                label = (
                                    inst_name.split("_")[-1]
                                    if isinstance(inst_name, str)
                                    else str(inst_name)
                                )
                                cv2.putText(
                                    bgr,
                                    label,
                                    (cx + 3, cy + 3),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.65,
                                    (255, 255, 255),
                                )

                        if has_bbox and (
                            inst_name == self.target_instance
                            or instance_status[inst_name] >= 5
                        ):
                            draw.draw_boxes(
                                bgr,
                                [[x1_val, y1_val, x2_val, y2_val]],
                                identities=[f"Motion: {mask_motion:.2f}"],
                                draw_track=False,
                            )

                for inst_key in list(instance_status.keys()):
                    if inst_key not in seen_instances:
                        instance_status[inst_key] = 0

                if render_visuals and bgr is not None:
                    dst = cv2.addWeighted(frame1, 1, bgr, 1, 0)
                    if not deep and draw_grid:
                        dst = draw.draw_flow(dst, flow)
                    if video_writer is not None:
                        video_writer.write(dst)
                    if show_window:
                        cv2.imshow("frame2", dst)
                        k = cv2.waitKey(30) & 0xFF
                        if k == 27:
                            cancelled = True
                            break

                if progress_callback is not None:
                    progress_callback(
                        frame_number,
                        total_frames,
                        f"Estimating motion (frame {frame_number}/{total_frames or '?'})",
                    )

                prvs = next_gray
                frame1 = frame2
                prvs_instances = current_instances
            completed_cleanly = not cancelled
        finally:
            video.release()
            if video_writer is not None:
                video_writer.release()
            if show_window:
                cv2.destroyAllWindows()
            if tmp_video_path is not None:
                if completed_cleanly and target_video_path is not None:
                    os.replace(tmp_video_path, target_video_path)
                    self.last_motion_video_path = target_video_path
                else:
                    try:
                        tmp_video_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    self.last_motion_video_path = None

        motion_columns = [
            "frame_number",
            "instance_name",
            "motion_index",
            "mask_iou",
            "freezing",
        ]
        if self.motion_values:
            df_motion = pd.DataFrame(self.motion_values, columns=motion_columns)
            df_motion = df_motion.drop_duplicates(
                subset=["frame_number", "instance_name"], keep="last"
            )
        else:
            df_motion = pd.DataFrame(
                {
                    "frame_number": pd.Series(dtype="int64"),
                    "instance_name": pd.Series(dtype="object"),
                    "motion_index": pd.Series(dtype="float64"),
                    "mask_iou": pd.Series(dtype="float64"),
                    "freezing": pd.Series(dtype="float64"),
                }
            )
        if (
            isinstance(self.tracking_results, pd.DataFrame)
            and not self.tracking_results.empty
            and {"frame_number", "instance_name"}.issubset(
                self.tracking_results.columns
            )
        ):
            base_tracking = self.tracking_results.drop(
                columns=["motion_index", "mask_iou", "freezing"],
                errors="ignore",
            )
            if df_motion.empty:
                df_res = base_tracking.copy()
                df_res["motion_index"] = np.nan
                df_res["mask_iou"] = np.nan
                df_res["freezing"] = np.nan
            else:
                df_res = pd.merge(
                    base_tracking,
                    df_motion,
                    how="left",
                    on=["frame_number", "instance_name"],
                )
        else:
            df_res = df_motion

        if (
            self.timestamps is not None
            and "frame_number" in df_res.columns
            and not df_res.empty
        ):
            f_nums = pd.to_numeric(df_res["frame_number"], errors="coerce")
            df_res["timestamp_s"] = [
                (
                    self.timestamps.time_for_frame(int(f))
                    if (pd.notna(f) and math.isfinite(float(f)))
                    else float("nan")
                )
                for f in f_nums
            ]

        if not cancelled and self.tracking_results_name:
            motion_csv_path = _derive_motion_csv_path(self.tracking_results_name)
            _atomic_write_dataframe_csv(df_res, motion_csv_path)
            self.last_motion_csv_path = motion_csv_path

        return df_res


def summarize_freezing_bouts(
    motion_df: pd.DataFrame,
    *,
    fps: float = 30.0,
    timestamps: FrameTimestamps | Path | str | None = None,
    min_bout_duration_s: float = 0.5,
) -> dict[str, Any]:
    """Summarize freezing bouts using exact per-frame hardware timestamps when provided."""
    pd = _require_pandas()
    if (
        motion_df is None
        or motion_df.empty
        or "freezing" not in motion_df.columns
        or "frame_number" not in motion_df.columns
    ):
        return {"instances": {}, "total_bouts": 0}
    ts_obj: Optional[FrameTimestamps] = None
    if isinstance(timestamps, FrameTimestamps):
        ts_obj = timestamps
    elif timestamps is not None:
        ts_obj = load_frame_timestamps_csv(timestamps)

    raw_fps = float(fps)
    fps_val = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 30.0
    min_dur_val = float(min_bout_duration_s)
    min_dur = max(0.0, min_dur_val) if math.isfinite(min_dur_val) else 0.5
    inst_col = "instance_name" if "instance_name" in motion_df.columns else None
    groups = (
        motion_df.groupby(inst_col, sort=True)
        if inst_col is not None
        else [("subject", motion_df)]
    )
    out_insts: dict[str, Any] = {}
    total_bouts = 0
    for inst_name, sub_df in groups:
        sub = sub_df.copy()
        f_num = pd.to_numeric(sub["frame_number"], errors="coerce")
        finite_f = np.isfinite(f_num.to_numpy(dtype=np.float64))
        sub = sub.loc[finite_f].copy()
        if sub.empty:
            continue
        sub["_frame_num"] = f_num.loc[finite_f].astype(np.int64)
        sub = (
            sub.sort_values("_frame_num", kind="mergesort")
            .drop_duplicates(subset=["_frame_num"], keep="last")
            .reset_index(drop=True)
        )
        frames = [int(f) for f in sub["_frame_num"].tolist()]
        frz = [
            bool(float(v) >= 0.5)
            for v in pd.to_numeric(sub["freezing"], errors="coerce")
            .fillna(0.0)
            .tolist()
        ]
        n = min(len(frames), len(frz))
        if n == 0:
            continue

        times: Optional[list[float]] = None
        if ts_obj is not None:
            cand_times = [ts_obj.time_for_frame(frames[i]) for i in range(n)]
            if all(math.isfinite(t) for t in cand_times):
                times = cand_times
        elif "timestamp_s" in sub.columns:
            ts_series = pd.to_numeric(sub["timestamp_s"], errors="coerce").to_numpy(
                dtype=np.float64
            )[:n]
            if (
                len(ts_series) == n
                and np.all(np.isfinite(ts_series))
                and (n <= 1 or bool(np.all(np.diff(ts_series) > 0.0)))
            ):
                times = [float(t) for t in ts_series]

        if times is None:
            times = [float(frames[i]) / fps_val for i in range(n)]
            default_dt = 1.0 / fps_val
        else:
            diffs = np.diff(times)
            pos_diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
            default_dt = (
                float(np.median(pos_diffs)) if pos_diffs.size > 0 else (1.0 / fps_val)
            )
            if not math.isfinite(default_dt) or default_dt <= 0.0:
                default_dt = 1.0 / fps_val

        bouts: list[dict[str, Any]] = []
        raw_total_dur = 0.0
        i = 0
        while i < n:
            if not frz[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and frz[j + 1] and (frames[j + 1] - frames[j]) <= 2:
                j += 1
            t_start = times[i]
            next_step_dt = (
                (times[j + 1] - times[j])
                if (
                    j + 1 < n
                    and (frames[j + 1] - frames[j]) == 1
                    and (times[j + 1] - times[j]) > 0.0
                )
                else default_dt
            )
            t_end = times[j] + next_step_dt
            dur = max(0.0, t_end - t_start)
            if dur >= min_dur:
                raw_total_dur += dur
                bouts.append(
                    {
                        "start_frame": frames[i],
                        "end_frame": frames[j],
                        "start_time_s": round(t_start, 4),
                        "end_time_s": round(t_end, 4),
                        "duration_s": round(dur, 4),
                    }
                )
            i = j + 1

        sess_dur = max(default_dt, (times[-1] - times[0]) + default_dt)
        freezing_pct = float(np.clip(100.0 * raw_total_dur / sess_dur, 0.0, 100.0))
        total_bouts += len(bouts)
        out_insts[str(inst_name)] = {
            "bout_count": len(bouts),
            "total_freezing_s": round(raw_total_dur, 4),
            "freezing_pct": round(freezing_pct, 2),
            "bouts": bouts,
        }
    return {"instances": out_insts, "total_bouts": total_bouts}
