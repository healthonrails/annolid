from __future__ import annotations
import argparse
from collections.abc import Mapping
import numpy as np
import torch

from annolid.tracker.point_tracking_processor import BasePointTrackingProcessor
from annolid.utils.cancellation import (
    InferenceCancelledError,
    torch_cancellable_forward,
)
from annolid.utils.logger import logger
from typing import Optional, Callable, Any

"""
@article{karaev2023cotracker,
  title={CoTracker: It is Better to Track Together},
  author={Nikita Karaev and Ignacio Rocco and Benjamin Graham
  and Natalia Neverova and Andrea Vedaldi and Christian Rupprecht},
  journal={arXiv:2307.07635},
  year={2023}
}

@inproceedings{karaev24cotracker3,
  title     = {CoTracker3: Simpler and Better Point Tracking by Pseudo-Labelling Real Videos},
  author    = {Nikita Karaev and Iurii Makarov and Jianyuan Wang and Natalia Neverova and Andrea Vedaldi and Christian Rupprecht},
  booktitle = {Proc. {arXiv:2410.11831}},
  year      = {2024}
}
"""

_MODEL_CACHE: dict[tuple[str, str], torch.nn.Module] = {}


class CoTrackerProcessor(BasePointTrackingProcessor):
    """Thin wrapper around the official CoTracker model with Annolid hooks."""

    supports_online = True

    def __init__(
        self,
        video_path: str,
        json_path: Optional[str] = None,
        is_online: bool = True,
        should_stop: Optional[Callable[[], bool]] = None,
        model_name: Optional[str] = None,
        **kwargs: Any,
    ):
        super().__init__(
            video_path=video_path,
            json_path=json_path,
            is_online=is_online,
            should_stop=should_stop,
            model_name=model_name,
            **kwargs,
        )

    def load_model(self):
        model_name = "cotracker3_online" if self.is_online else "cotracker3_offline"
        return self._load_hub_model(model_name)

    def _load_hub_model(self, model_name: str):
        cache_key = (model_name, str(self.device))
        if cache_key in _MODEL_CACHE:
            logger.debug(
                "Reusing cached CoTracker model '%s' on %s", model_name, self.device
            )
            return _MODEL_CACHE[cache_key].to(self.device)

        try:
            cotracker = torch.hub.load(
                "facebookresearch/co-tracker:release_cotracker3", model_name
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load CoTracker model '{model_name}'."
            ) from exc

        cotracker = cotracker.to(self.device).eval()
        _MODEL_CACHE[cache_key] = cotracker
        logger.info("Loaded CoTracker model '%s' on %s", model_name, self.device)
        return cotracker

    @staticmethod
    def _mapping_value(output: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
        for key in keys:
            if key in output:
                return output[key]
        return None

    @classmethod
    def _normalize_model_output(
        cls,
        output: Any,
        *,
        online: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return Annolid's stable CoTracker output contract.

        CoTracker hub releases have returned either predictor-level
        ``(tracks, visibility)`` tuples or lower-level tuples with confidence
        and training metadata appended. Annolid only persists tracks and a
        boolean visibility mask, so auxiliary outputs are normalized here.
        """
        confidence = None
        if isinstance(output, Mapping):
            tracks = cls._mapping_value(output, ("tracks", "pred_tracks"))
            visibility = cls._mapping_value(
                output,
                ("visibility", "visibilities", "pred_visibility", "pred_visibilities"),
            )
            confidence = cls._mapping_value(
                output,
                ("confidence", "confidences", "pred_confidence", "pred_confidences"),
            )
        elif isinstance(output, (tuple, list)):
            if len(output) < 2:
                raise RuntimeError(
                    f"CoTracker returned {len(output)} values; expected at least tracks and visibility."
                )
            tracks, visibility = output[0], output[1]
            if len(output) > 2:
                logger.debug(
                    "CoTracker returned %d values; ignoring auxiliary outputs after tracks and visibility.",
                    len(output),
                )
                if torch.is_tensor(output[2]):
                    confidence = output[2]
        else:
            raise RuntimeError(
                f"Unsupported CoTracker output type: {type(output).__name__}"
            )

        if tracks is None and visibility is None:
            return None, None
        if tracks is None or visibility is None:
            raise RuntimeError(
                "CoTracker returned an incomplete output; both tracks and visibility are required."
            )
        if not torch.is_tensor(tracks) or not torch.is_tensor(visibility):
            raise RuntimeError(
                "CoTracker tracks and visibility outputs must be torch tensors."
            )

        return tracks, cls._normalize_visibility(
            visibility,
            confidence=confidence,
            online=online,
        )

    @staticmethod
    def _normalize_visibility(
        visibility: torch.Tensor,
        *,
        confidence: torch.Tensor | None = None,
        online: bool,
    ) -> torch.Tensor:
        if visibility.dtype == torch.bool:
            return visibility

        visibility_score = visibility
        threshold = 0.9
        if online and confidence is not None and confidence.shape == visibility.shape:
            visibility_score = visibility_score * confidence
            threshold = 0.6
        return visibility_score > threshold

    @staticmethod
    def _needs_backward_tracking(
        queries: torch.Tensor | None,
        *,
        grid_query_frame: int,
    ) -> bool:
        if queries is not None:
            return bool(torch.any(queries[..., 0] > 0).item())
        return grid_query_frame > 0

    def _call_cotracker_model(
        self,
        model: torch.nn.Module,
        video: torch.Tensor,
        *,
        online: bool,
        **kwargs: Any,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        stop_event = self._resolve_stop_event()
        try:
            with torch.inference_mode(), torch_cancellable_forward(model, stop_event):
                output = model(video, **kwargs)
        except InferenceCancelledError:
            raise
        except ValueError as exc:
            if kwargs.get("backward_tracking") and "too many values" in str(exc):
                retry_kwargs = dict(kwargs)
                retry_kwargs["backward_tracking"] = False
                logger.warning(
                    "CoTracker backward tracking failed because the upstream "
                    "model returned extra outputs; retrying forward-only tracking."
                )
                with (
                    torch.inference_mode(),
                    torch_cancellable_forward(model, stop_event),
                ):
                    output = model(video, **retry_kwargs)
            else:
                raise
        return self._normalize_model_output(output, online=online)

    @staticmethod
    def _record_tracked_positions(
        tracked_positions: dict[int, torch.Tensor],
        pred_tracks: torch.Tensor | None,
        chunk_start_frame: int,
        min_keep_frame: int | None = None,
    ) -> None:
        if pred_tracks is None or pred_tracks.ndim < 4:
            return
        num_frames = int(pred_tracks.shape[1])
        for local_idx in range(num_frames):
            tracked_positions[int(chunk_start_frame) + local_idx] = pred_tracks[
                0, local_idx
            ].detach()
        if min_keep_frame is not None:
            for frame_idx in [
                f for f in tracked_positions.keys() if f < int(min_keep_frame)
            ]:
                del tracked_positions[frame_idx]

    def _build_chunk_queries(
        self,
        chunk_start_frame: int,
        chunk_num_frames: int,
        tracked_positions: Optional[Mapping[int, torch.Tensor]] = None,
    ) -> Optional[torch.Tensor]:
        """Map global query frame indices into the local chunk frame range."""
        if self.queries is None or chunk_num_frames <= 0:
            return None

        q = self.queries.clone()
        is_batched = q.ndim == 3
        q_2d = q[0] if is_batched else q

        if tracked_positions and q_2d.shape[0] > 0:
            available_frames = sorted(int(f) for f in tracked_positions.keys())
            chunk_end_frame = int(chunk_start_frame) + int(chunk_num_frames) - 1
            for idx in range(int(q_2d.shape[0])):
                orig_t = float(q_2d[idx, 0].item())
                if orig_t >= float(chunk_start_frame):
                    continue
                anchor_frame: Optional[int] = None
                if int(chunk_start_frame) in tracked_positions:
                    anchor_frame = int(chunk_start_frame)
                else:
                    in_chunk = [
                        f
                        for f in available_frames
                        if int(chunk_start_frame) <= f <= chunk_end_frame
                    ]
                    if in_chunk:
                        anchor_frame = in_chunk[0]
                    else:
                        earlier = [
                            f for f in available_frames if f < int(chunk_start_frame)
                        ]
                        if earlier:
                            anchor_frame = earlier[-1]
                if anchor_frame is None:
                    continue
                pos_tensor = tracked_positions[anchor_frame]
                if pos_tensor.shape[0] <= idx:
                    continue
                xy = pos_tensor[idx]
                if bool(torch.all(torch.isfinite(xy)).item()):
                    q_2d[idx, 0] = float(max(anchor_frame, int(chunk_start_frame)))
                    q_2d[idx, 1] = xy[0].to(dtype=q_2d.dtype, device=q_2d.device)
                    q_2d[idx, 2] = xy[1].to(dtype=q_2d.dtype, device=q_2d.device)

        # CoTracker expects query timestamps in [0, T-1] for the provided chunk.
        q_2d[:, 0] = torch.clamp(
            q_2d[:, 0] - float(chunk_start_frame),
            min=0.0,
            max=float(chunk_num_frames - 1),
        )
        return q if is_batched else q_2d[None]

    def process_step(
        self,
        window_frames,
        is_first_step,
        grid_size,
        grid_query_frame,
        chunk_start_frame: int,
        tracked_positions: Optional[Mapping[int, torch.Tensor]] = None,
    ):
        model = self._ensure_model()
        window = window_frames[-model.step * 2 :]
        video_chunk = (
            torch.tensor(np.stack(window), device=self.device)
            .float()
            .permute(0, 3, 1, 2)[None]
        )

        kwargs = {
            "is_first_step": is_first_step,
            "grid_size": grid_size,
            "grid_query_frame": grid_query_frame,
        }
        queries = self._build_chunk_queries(
            chunk_start_frame=chunk_start_frame,
            chunk_num_frames=video_chunk.shape[1],
            tracked_positions=tracked_positions,
        )
        if queries is not None:
            kwargs["queries"] = queries

        return self._call_cotracker_model(
            model,
            video_chunk,
            online=True,
            **kwargs,
        )

    def _process_video_online(self, grid_size, grid_query_frame, need_visualize):
        """Process video using CoTracker online mode with incremental saving.

        Uses a hybrid approach:
        1. First window: Bidirectional processing to capture ALL early frames
        2. Remaining frames: Online mode with incremental saving

        This ensures complete coverage from start_frame onwards.
        """
        del need_visualize
        model = self._ensure_model()
        total_vid_frames = self.video_loader.total_frames()
        if self.end_frame is None or int(self.end_frame) < 0:
            actual_end = total_vid_frames - 1
        else:
            actual_end = min(int(self.end_frame), total_vid_frames - 1)
        if actual_end < int(self.start_frame):
            return f"Completed. Saved frames {self.start_frame}-{self.start_frame}"
        step_size = model.step
        min_window_size = step_size * 2

        logger.info(
            "CoTracker online: step=%d, min_window=%d, frames %d-%d",
            step_size,
            min_window_size,
            self.start_frame,
            actual_end,
        )

        # Phase 1: Process first window with bidirectional mode to get all early frames
        first_window_end = min(self.start_frame + min_window_size - 1, actual_end)

        try:
            pred_tracks, pred_visibility = self._process_initial_window_bidirectional(
                self.start_frame, first_window_end, grid_size, grid_query_frame
            )
        except InferenceCancelledError:
            self._stop_triggered = True
            return self._stop_message(self.start_frame)

        if pred_tracks is None:
            return self._stop_message(self.start_frame)

        # Save first window frames
        num_local_frames = int(pred_tracks.shape[1])
        tracked_positions: dict[int, torch.Tensor] = {}
        self._record_tracked_positions(
            tracked_positions,
            pred_tracks,
            self.start_frame,
            min_keep_frame=self.start_frame,
        )
        self.extract_frame_points(
            pred_tracks,
            pred_visibility,
            chunk_start_frame=self.start_frame,
            local_frame_indices=range(num_local_frames),
        )
        last_saved_frame = self.start_frame + num_local_frames - 1
        logger.info(
            "CoTracker: saved initial window frames %d-%d",
            self.start_frame,
            last_saved_frame,
        )

        if self._should_stop():
            self._stop_triggered = True
            return self._stop_message(last_saved_frame)
        if last_saved_frame >= actual_end:
            return f"Completed. Saved frames {self.start_frame}-{last_saved_frame}"

        # Phase 2: Continue with online mode for remaining frames
        window_frames = []
        is_first_step = True  # First step for online continuation
        frame_idx = last_saved_frame

        # Preload the last min_window_size frames into the window buffer
        for i in range(
            max(self.start_frame, last_saved_frame - min_window_size + 1),
            last_saved_frame + 1,
        ):
            frame = self.video_loader.load_frame(i)
            if frame is not None:
                window_frames.append(frame)

        for i in range(last_saved_frame + 1, actual_end + 1):
            if self._should_stop():
                self._stop_triggered = True
                logger.info("CoTracker stop requested at frame %s", i)
                break

            try:
                frame = self.video_loader.load_frame(i)
            except KeyError:
                frame = None
            if frame is None:
                logger.warning("Failed to load frame %s, stopping", i)
                break

            frame_idx = i
            window_frames.append(frame)

            # Process every step_size frames
            if (
                len(window_frames) >= min_window_size
                and (i - last_saved_frame) % step_size == 0
            ):
                try:
                    pred_tracks, pred_visibility = self.process_step(
                        window_frames,
                        is_first_step,
                        grid_size,
                        grid_query_frame,
                        chunk_start_frame=i - min_window_size + 1,
                        tracked_positions=tracked_positions,
                    )
                except InferenceCancelledError:
                    self._stop_triggered = True
                    logger.info("CoTracker cancelled mid-step at frame %s", i)
                    break

                if pred_tracks is not None:
                    num_local_frames = int(pred_tracks.shape[1])
                    chunk_start_frame = max(self.start_frame, i - num_local_frames + 1)
                    self._record_tracked_positions(
                        tracked_positions,
                        pred_tracks,
                        chunk_start_frame,
                        min_keep_frame=chunk_start_frame,
                    )
                    local_start = max(0, (last_saved_frame + 1) - chunk_start_frame)

                    if local_start < num_local_frames:
                        self.extract_frame_points(
                            pred_tracks,
                            pred_visibility,
                            chunk_start_frame=chunk_start_frame,
                            local_frame_indices=range(local_start, num_local_frames),
                        )
                        last_saved_frame = chunk_start_frame + num_local_frames - 1

                is_first_step = False

            # Maintain sliding window
            if len(window_frames) > min_window_size:
                window_frames = window_frames[-min_window_size:]

        # Final flush for remaining frames when not stopped
        if (
            not self._stop_triggered
            and not self._should_stop()
            and last_saved_frame < frame_idx
            and len(window_frames) > 0
        ):
            flush_chunk_start = frame_idx - min(len(window_frames), min_window_size) + 1
            try:
                pred_tracks, pred_visibility = self.process_step(
                    window_frames,
                    is_first_step,
                    grid_size,
                    grid_query_frame,
                    chunk_start_frame=flush_chunk_start,
                    tracked_positions=tracked_positions,
                )
                if is_first_step and pred_tracks is None and not self._should_stop():
                    # Online CoTracker returns (None, None) on is_first_step=True
                    # (buffer initialization); follow up with is_first_step=False
                    # and fall back to bidirectional window tracking if needed so
                    # < step_size trailing frames are never silently dropped.
                    pred_tracks, pred_visibility = self.process_step(
                        window_frames,
                        False,
                        grid_size,
                        grid_query_frame,
                        chunk_start_frame=flush_chunk_start,
                        tracked_positions=tracked_positions,
                    )
                if is_first_step and pred_tracks is None and not self._should_stop():
                    pred_tracks, pred_visibility = (
                        self._process_initial_window_bidirectional(
                            flush_chunk_start,
                            frame_idx,
                            grid_size,
                            grid_query_frame,
                            tracked_positions=tracked_positions,
                        )
                    )
            except InferenceCancelledError:
                self._stop_triggered = True
                pred_tracks = None
                pred_visibility = None
            if pred_tracks is not None:
                num_local_frames = int(pred_tracks.shape[1])
                chunk_start_frame = max(
                    self.start_frame, frame_idx - num_local_frames + 1
                )
                local_start = max(0, (last_saved_frame + 1) - chunk_start_frame)
                if local_start < num_local_frames:
                    self.extract_frame_points(
                        pred_tracks,
                        pred_visibility,
                        chunk_start_frame=chunk_start_frame,
                        local_frame_indices=range(local_start, num_local_frames),
                    )
                    last_saved_frame = chunk_start_frame + num_local_frames - 1

        if self._stop_triggered or self._should_stop():
            self._stop_triggered = True
            return self._stop_message(last_saved_frame)

        message = f"Completed. Saved frames {self.start_frame}-{last_saved_frame}"
        logger.info(message)
        return message

    def _process_initial_window_bidirectional(
        self,
        start_frame: int,
        end_frame: int,
        grid_size: int,
        grid_query_frame: int,
        tracked_positions: Optional[Mapping[int, torch.Tensor]] = None,
    ):
        """Process initial window with bidirectional tracking.

        Uses offline bidirectional model to ensure ALL frames in the window
        get valid tracks, including the earliest frames.
        """
        video = self.video_loader.get_frames_between(
            int(start_frame), int(end_frame) + 1
        )
        expected_frames = max(1, int(end_frame) - int(start_frame) + 1)
        if len(video) > expected_frames:
            video = video[:expected_frames]
        video_tensor = (
            torch.from_numpy(video).permute(0, 3, 1, 2)[None].float().to(self.device)
        )

        # Use the offline model for bidirectional processing
        try:
            offline_model = self._load_hub_model("cotracker3_offline")
        except InferenceCancelledError:
            raise
        except Exception:
            # Fall back to using online model with is_first_step=True (+ False if init-only)
            logger.warning(
                "Could not load offline model, using online model for initial window"
            )
            model = self._ensure_model()
            chunk_queries = self._build_chunk_queries(
                chunk_start_frame=start_frame,
                chunk_num_frames=video_tensor.shape[1],
                tracked_positions=tracked_positions,
            )
            tracks, vis = self._call_cotracker_model(
                model,
                video_tensor,
                online=True,
                is_first_step=True,
                grid_size=grid_size,
                grid_query_frame=grid_query_frame,
                queries=chunk_queries,
            )
            if tracks is None:
                tracks, vis = self._call_cotracker_model(
                    model,
                    video_tensor,
                    online=True,
                    is_first_step=False,
                    grid_size=grid_size,
                    grid_query_frame=grid_query_frame,
                    queries=chunk_queries,
                )
            return tracks, vis

        queries = self._build_chunk_queries(
            chunk_start_frame=start_frame,
            chunk_num_frames=video_tensor.shape[1],
            tracked_positions=tracked_positions,
        )
        kwargs = {
            "grid_size": grid_size,
            "grid_query_frame": grid_query_frame,
            "backward_tracking": self._needs_backward_tracking(
                queries,
                grid_query_frame=grid_query_frame,
            ),
            "segm_mask": getattr(self, "mask", None),
        }
        if queries is not None:
            kwargs["queries"] = queries

        pred_tracks, pred_visibility = self._call_cotracker_model(
            offline_model,
            video_tensor,
            online=False,
            **kwargs,
        )

        return pred_tracks, pred_visibility

    def _process_video_bidirectional(
        self, start_frame=0, end_frame=60, grid_size=10, grid_query_frame=0
    ):
        if self._should_stop():
            self._stop_triggered = True
            return None, None, None

        logger.info(
            "Running bidirectional CoTracker: grid_size=%s, query_frame=%s, mask=%s",
            grid_size,
            grid_query_frame,
            self.mask_label,
        )

        total_frames = (
            int(self.video_loader.total_frames())
            if hasattr(self.video_loader, "total_frames")
            else None
        )
        if end_frame is None or int(end_frame) < 0:
            resolved_end = (
                total_frames if total_frames is not None else int(start_frame) + 1
            )
        else:
            actual_end = (
                min(int(end_frame), total_frames - 1)
                if total_frames is not None and total_frames > 0
                else int(end_frame)
            )
            resolved_end = actual_end + 1
        video = self.video_loader.get_frames_between(int(start_frame), resolved_end)
        video = (
            torch.from_numpy(video).permute(0, 3, 1, 2)[None].float().to(self.device)
        )
        model = self._ensure_model()
        queries = self._build_chunk_queries(
            chunk_start_frame=start_frame,
            chunk_num_frames=video.shape[1],
        )
        try:
            pred_tracks, pred_visibility = self._call_cotracker_model(
                model,
                video,
                online=False,
                grid_size=grid_size,
                queries=queries,
                backward_tracking=self._needs_backward_tracking(
                    queries,
                    grid_query_frame=grid_query_frame,
                ),
                segm_mask=self.mask,
            )
        except InferenceCancelledError:
            self._stop_triggered = True
            return None, None, None
        return pred_tracks, pred_visibility, video


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video_path", default="./assets/apple.mp4", help="path to a video"
    )
    parser.add_argument(
        "--json_path", default=None, help="path to a JSON file containing annotations"
    )
    parser.add_argument("--grid_size", type=int, default=10, help="Regular grid size")
    parser.add_argument(
        "--grid_query_frame",
        type=int,
        default=0,
        help="Compute dense and grid tracks starting from this frame",
    )
    parser.add_argument("--start_frame", type=int, default=0, help="Regular grid size")
    parser.add_argument(
        "--end_frame",
        type=int,
        default=60,
        help="Compute dense and grid tracks starting from this frame",
    )
    args = parser.parse_args()

    tracker_processor = CoTrackerProcessor(
        args.video_path, args.json_path, is_online=False
    )
    tracker_processor.process_video_frames(
        args.start_frame, args.end_frame, args.grid_size, args.grid_query_frame
    )
