from __future__ import annotations

import ast
import logging
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import pandas as pd
import pycocotools.mask as mask_util

from annolid.utils import draw

logger = logging.getLogger(__name__)


def _parse_rle_mask(raw_mask: Any) -> Optional[dict[str, Any]]:
    """Safely parse a COCO RLE segmentation mask from a CSV cell or dict."""
    if raw_mask is None:
        return None
    if isinstance(raw_mask, dict):
        if "counts" in raw_mask and "size" in raw_mask:
            return raw_mask
        return None
    if isinstance(raw_mask, (float, np.floating)):
        return None
    if isinstance(raw_mask, str):
        text = raw_mask.strip()
        if not text or text.lower() in {"none", "nan", "null"}:
            return None
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError, TypeError):
            return None
        if isinstance(parsed, dict) and "counts" in parsed and "size" in parsed:
            return parsed
    return None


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
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            df.to_csv(handle, index=False)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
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
    ):
        self.video_file = str(video_file) if video_file is not None else ""
        self.iou_threshold = float(iou_threshold)
        self.motion_threshold = float(motion_threshold)
        self.target_instance = target_instance
        self.tracking_results_name = (
            str(tracking_results) if tracking_results is not None else None
        )
        self.motion_model = None
        self.last_motion_csv_path: Optional[Path] = None
        self.last_motion_video_path: Optional[Path] = None
        self.warnings: list[str] = []
        if tracking_results:
            self.tracking_results = pd.read_csv(tracking_results).drop(
                columns=["Unnamed: 0"], errors="ignore"
            )
        else:
            self.tracking_results = pd.DataFrame()

        self.motion_values: list[tuple[Any, Any, float, float, int]] = []

    def instances(self, frame_number: int) -> pd.DataFrame:
        df = self.tracking_results
        if df is None or df.empty or "frame_number" not in df.columns:
            return pd.DataFrame()
        return df[df.frame_number == frame_number]

    def _build_frame_groups(self) -> dict[int, pd.DataFrame]:
        df = self.tracking_results
        if df is None or df.empty or "frame_number" not in df.columns:
            return {}
        groups: dict[int, pd.DataFrame] = {}
        frame_nums = pd.to_numeric(df["frame_number"], errors="coerce")
        valid_mask = frame_nums.notna()
        if not valid_mask.any():
            return {}
        valid_df = df.loc[valid_mask]
        for frame_idx, group_df in valid_df.groupby(
            frame_nums.loc[valid_mask].astype(int), sort=False
        ):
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

    def motion(self, prev: np.ndarray, cur: np.ndarray, deep: bool = False):
        if self.motion_model is not None and deep:
            import torch

            try:
                device = next(self.motion_model.parameters()).device
            except StopIteration:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            moving_image = torch.from_numpy(prev).unsqueeze(0).unsqueeze(0)
            input_fixed = torch.from_numpy(cur).unsqueeze(0).unsqueeze(0)
            input_moving = moving_image.to(device).float()
            input_fixed = input_fixed.to(device).float()
            with torch.inference_mode():
                _warp, flow = self.motion_model(input_moving, input_fixed)
            flow_np = flow.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
            if flow_np.shape[:2] != prev.shape[:2]:
                flow_np = cv2.resize(
                    flow_np,
                    (prev.shape[1], prev.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            return np.rint(flow_np)

        return cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)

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
    ):
        video_name = f"{os.path.splitext(str(video_file))[0]}_{video_suffix}.mp4"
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
        self.motion_values = []
        self.last_motion_csv_path = None
        self.last_motion_video_path = None
        self.warnings = []

        if not self.video_file or not Path(self.video_file).is_file():
            raise FileNotFoundError(f"Video file not found: {self.video_file}")

        video = cv2.VideoCapture(self.video_file)
        if not video.isOpened():
            video.release()
            raise RuntimeError(f"Unable to open video file: {self.video_file}")

        video_writer = None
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

            frame_number = max(0, int(video.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
            prvs = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
            prvs = cv2.blur(prvs, (5, 5))
            prvs_instances = frame_groups.get(frame_number, empty_frame_df)

            render_visuals = bool(write_video or show_window)
            hsv = np.zeros_like(frame1) if render_visuals else None
            if hsv is not None:
                hsv[..., 1] = 255

            should_load_deep = bool(deep) or pretrained_model is not None
            if should_load_deep:
                try:
                    self.motion_model = self._load_motion_model(
                        vol_shape=prvs.shape,
                        pretrained_model=pretrained_model,
                        device=device,
                    )
                except Exception as exc:
                    warning = (
                        f"Failed to load deep motion model ({pretrained_model}): {exc}; "
                        "falling back to Farneback optical flow."
                    )
                    logger.warning(warning)
                    self.warnings.append(warning)
                    self.motion_model = None
                if self.motion_model is None and not self.warnings:
                    warning = (
                        f"Deep motion model checkpoint not found ({pretrained_model}); "
                        "falling back to Farneback optical flow."
                    )
                    logger.warning(warning)
                    self.warnings.append(warning)
                deep = self.motion_model is not None
            else:
                self.motion_model = None

            if write_video:
                video_writer = self.get_video_writer(
                    self.video_file, frames_per_second, width, height
                )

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

                frame_number = max(0, int(video.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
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

                if not df_prvs_cur.empty:
                    df_prvs_cur["mask_iou"] = df_prvs_cur.apply(self.mask_iou, axis=1)

                next_gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
                next_gray = cv2.blur(next_gray, (5, 5))
                flow = self.motion(prvs, next_gray, deep)
                mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

                bgr = None
                if render_visuals and hsv is not None:
                    hsv[..., 0] = ang * 180 / np.pi / 2
                    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
                    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

                for _index, _row in df_prvs_cur.iterrows():
                    inst_name = _row.instance_name
                    instance_status.setdefault(inst_name, 0)
                    mask_motion = 0.0
                    parsed_mask = _parse_rle_mask(getattr(_row, "segmentation_y", None))
                    decoded_mask = None
                    if parsed_mask is not None:
                        try:
                            decoded_mask = mask_util.decode(parsed_mask)[:, :]
                            with np.errstate(divide="ignore", invalid="ignore"):
                                denom = float(np.sum(decoded_mask))
                                mask_motion = (
                                    float(np.sum(decoded_mask * mag) / denom)
                                    if denom > 0.0
                                    else 0.0
                                )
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
                        instance_status[inst_name] += 1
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
                        x1_y = _safe_finite_float(getattr(_row, "x1_y", None))
                        y1_y = _safe_finite_float(getattr(_row, "y1_y", None))
                        x2_y = _safe_finite_float(getattr(_row, "x2_y", None))
                        y2_y = _safe_finite_float(getattr(_row, "y2_y", None))
                        has_bbox = all(v is not None for v in (x1_y, y1_y, x2_y, y2_y))

                        if decoded_mask is not None:
                            bgr = draw.draw_binary_masks(
                                bgr, [decoded_mask], [inst_name]
                            )
                            if has_bbox:
                                cx = int((x1_y + x2_y) / 2)
                                cy = int((y1_y + y2_y) / 2)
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
                                [[x1_y, y1_y, x2_y, y2_y]],
                                identities=[f"Motion: {mask_motion:.2f}"],
                                draw_track=False,
                            )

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
        finally:
            video.release()
            if video_writer is not None:
                video_writer.release()
            if show_window:
                cv2.destroyAllWindows()
            if cancelled and self.last_motion_video_path is not None:
                try:
                    self.last_motion_video_path.unlink(missing_ok=True)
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
        df_motion = (
            pd.DataFrame(self.motion_values, columns=motion_columns)
            if self.motion_values
            else pd.DataFrame(columns=motion_columns)
        )
        if (
            isinstance(self.tracking_results, pd.DataFrame)
            and not self.tracking_results.empty
            and {"frame_number", "instance_name"}.issubset(
                self.tracking_results.columns
            )
        ):
            df_res = pd.merge(
                self.tracking_results,
                df_motion,
                how="left",
                on=["frame_number", "instance_name"],
            )
        else:
            df_res = df_motion

        if not cancelled and self.tracking_results_name:
            motion_csv_path = _derive_motion_csv_path(self.tracking_results_name)
            _atomic_write_dataframe_csv(df_res, motion_csv_path)
            self.last_motion_csv_path = motion_csv_path

        return df_res
