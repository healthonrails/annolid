"""
RAFT: Recurrent All Pairs Field Transforms for Optical Flow
ECCV 2020
Zachary Teed and Jia Deng
Modified from https://github.com/princeton-vl/RAFT/blob/master/demo.py

Note: For standard torchvision RAFT runs, prefer ``python -m annolid.motion.flow_runner --backend raft``.
This module remains for running legacy Princeton RAFT ``.pth`` checkpoints.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from annolid.motion import flow_viz
from annolid.utils.devices import resolve_device_str
from annolid.utils.logger import logger

if TYPE_CHECKING:
    import torch


def _get_video_frame_dataset_cls():
    from annolid.datasets.video_dataset import (
        VideoFrameDataset as _BaseVideoFrameDataset,
    )

    class VideoFrameDataset(_BaseVideoFrameDataset):
        """RGB frame-pair dataset for RAFT optical-flow inference.

        Delegates capture lifecycle, rewind, and frame iteration to
        :class:`annolid.datasets.video_dataset.VideoFrameDataset` with BGR-to-RGB
        conversion enabled.
        """

        def __init__(
            self,
            video_file: str | Path,
            root_dir: str | Path | None = None,
            transform: Callable[[np.ndarray], Any] | None = None,
            device: str | torch.device | None = None,
        ) -> None:
            super().__init__(
                video_file,
                root_dir=root_dir,
                transform=transform,
                device=device,
                convert_bgr_to_rgb=True,
            )

    return VideoFrameDataset


def __getattr__(name: str) -> Any:
    if name == "VideoFrameDataset":
        cls = _get_video_frame_dataset_cls()
        globals()["VideoFrameDataset"] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _render_flow_frame(img: torch.Tensor, flo: torch.Tensor) -> np.ndarray:
    img_np = np.clip(img[0].permute(1, 2, 0).detach().cpu().numpy(), 0, 255).astype(
        np.uint8
    )
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    flo_np = flo[0].permute(1, 2, 0).detach().cpu().numpy()

    # Map flow to BGR image matching OpenCV's imshow/VideoWriter color order.
    flo_bgr = flow_viz.flow_to_image(flo_np, convert_to_bgr=True)
    return np.concatenate([img_bgr, flo_bgr], axis=0)


def viz(img: torch.Tensor, flo: torch.Tensor) -> int:
    img_flo = _render_flow_frame(img, flo)
    cv2.imshow("Flow", img_flo)
    return cv2.waitKey(1) & 0xFF


def _unwrap_raft_state_dict(payload: Any) -> dict[str, Any]:
    from annolid.utils.safe_torch_load import unwrap_state_dict

    return unwrap_state_dict(payload, strip_module_prefix=True)


def _resolve_raft_checkpoint_path(model_arg: str) -> Path:
    """Resolve a RAFT checkpoint path against CWD and ``annolid/motion/``."""
    candidate = Path(model_arg).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    if not candidate.is_absolute():
        bundled = Path(__file__).resolve().parent / candidate
        if bundled.is_file():
            return bundled.resolve()
    return candidate


def _infer_is_small_from_state_dict(state_dict: dict[str, Any]) -> bool | None:
    """Infer whether a legacy Princeton RAFT state_dict is the small variant."""
    if not state_dict:
        return None
    if "update_block.mask.0.weight" in state_dict or any(
        k.startswith("update_block.gru.convz1.") for k in state_dict
    ):
        return False
    if any(k.startswith("update_block.gru.convz.") for k in state_dict):
        return True
    return None


def get_args_parser(add_help: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run legacy Princeton RAFT checkpoints on a video.",
        add_help=add_help,
    )
    parser.add_argument("--video_path", required=True, help="video path")
    parser.add_argument(
        "--model", default="weights/raft-things.pth", help="restore checkpoint"
    )
    parser.add_argument(
        "--path", default="/content/video", help="legacy dataset arg (unused)"
    )
    parser.add_argument("--small", action="store_true", help="use small model")
    parser.add_argument(
        "--mixed_precision", action="store_true", help="use mixed precision"
    )
    parser.add_argument(
        "--alternate_corr",
        action="store_true",
        default=False,
        help="use efficient correlation implementation",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional compute device override ('cuda', 'mps', 'cpu', or 'auto')",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=20,
        help="Number of RAFT recurrent refinement iterations (default 20)",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=None,
        help="Optional maximum number of frame pairs to process",
    )
    parser.add_argument(
        "--output_video",
        default=None,
        help="Optional output video path for stacked RGB + flow frames",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        default=False,
        help="Disable interactive cv2.imshow window (for headless/batch runs)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = get_args_parser()
    args = parser.parse_args(argv)

    import torch
    from torch.utils.data import DataLoader

    from annolid.motion.raft import RAFT
    from annolid.motion.utils import InputPadder
    from annolid.utils.safe_torch_load import safe_torch_load

    device = resolve_device_str(args.device, fallback_to_auto=True, torch_module=torch)
    video_path = Path(args.video_path).expanduser()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {args.video_path}")
    model_path = _resolve_raft_checkpoint_path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"RAFT checkpoint not found at '{args.model}'. "
            "Pass --model /path/to/raft-things.pth with a downloaded RAFT checkpoint."
        )

    iters = max(1, int(args.iters))
    max_frames = (
        int(args.max_frames)
        if (args.max_frames is not None and int(args.max_frames) >= 0)
        else None
    )
    show_display = not bool(args.no_display)

    raw_checkpoint = safe_torch_load(str(model_path), map_location=torch.device("cpu"))
    state_dict = _unwrap_raft_state_dict(raw_checkpoint)
    inferred_small = _infer_is_small_from_state_dict(state_dict)
    if inferred_small is not None and bool(args.small) != inferred_small:
        logger.info(
            "Auto-detected RAFT checkpoint architecture (small=%s) from %s.",
            inferred_small,
            model_path.name,
        )
        args.small = inferred_small

    model = RAFT(args)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    counter = 0
    window_opened = False
    dataset_cls = globals().get("VideoFrameDataset") or _get_video_frame_dataset_cls()
    try:
        with ExitStack() as stack:
            video_dataset = stack.enter_context(dataset_cls(args.video_path))
            loader = DataLoader(video_dataset, batch_size=1)
            writer = None
            fps_val = float(video_dataset.fps(video_dataset.cap) or 30.0)
            if fps_val <= 0.0:
                fps_val = 30.0

            with torch.inference_mode():
                for image1, image2 in loader:
                    if max_frames is not None and counter >= max_frames:
                        break
                    image1_raw = image1.permute(0, 3, 1, 2).float().to(device)
                    image2_raw = image2.permute(0, 3, 1, 2).float().to(device)
                    padder = InputPadder(image1_raw.shape, min_size=16)
                    image1_pad, image2_pad = padder.pad(image1_raw, image2_raw)
                    _flow_low, flow_up = model(
                        image1_pad, image2_pad, iters=iters, test_mode=True
                    )
                    flow_up = padder.unpad(flow_up)

                    rendered = (
                        _render_flow_frame(image1_raw, flow_up)
                        if (show_display or args.output_video)
                        else None
                    )
                    if args.output_video and rendered is not None:
                        if writer is None:
                            from annolid.postprocessing._video_frame_ops import (
                                atomic_video_writer,
                            )

                            out_h, out_w = rendered.shape[:2]
                            writer = stack.enter_context(
                                atomic_video_writer(
                                    args.output_video,
                                    fps=fps_val,
                                    frame_size_wh=(out_w, out_h),
                                )
                            )
                        writer.write(rendered)

                    if counter % 10 == 0:
                        mean_mag = float(
                            torch.linalg.vector_norm(flow_up, dim=1).mean().item()
                        )
                        logger.info(
                            "RAFT frame pair %d: flow shape=%s, mean_mag=%.3f",
                            counter,
                            tuple(flow_up.shape),
                            mean_mag,
                        )

                    if show_display and rendered is not None:
                        cv2.imshow("Flow", rendered)
                        window_opened = True
                        key = cv2.waitKey(1) & 0xFF
                        if key == 27:
                            break
                    counter += 1
    finally:
        if window_opened:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
