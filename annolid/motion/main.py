"""
RAFT: Recurrent All Pairs Field Transforms for Optical Flow
ECCV 2020
Zachary Teed and Jia Deng
Modified from https://github.com/princeton-vl/RAFT/blob/master/demo.py
"""

import argparse
import cv2
import numpy as np
import torch
from annolid.motion import flow_viz
from annolid.motion.raft import RAFT
from annolid.motion.utils import InputPadder
from annolid.utils.safe_torch_load import safe_torch_load
from torch.utils.data import DataLoader, IterableDataset


class VideoFrameDataset(IterableDataset):
    """Video Frame dataset."""

    def __init__(self, video_file, root_dir=None, transform=None):
        """
        Args:
            video_file (string): Path to the video file.
            root_dir (string): Directory with all the videos.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.video_file = video_file
        self.root_dir = root_dir
        self.transform = transform
        self.cap = cv2.VideoCapture(self.video_file)

    def __iter__(self):
        ret, old_frame = self.cap.read()
        if not ret or old_frame is None:
            return
        old_frame = cv2.cvtColor(old_frame, cv2.COLOR_BGR2RGB)
        while True:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if self.transform:
                x = self.transform(old_frame)
                y = self.transform(frame)
            else:
                x = old_frame
                y = frame
            old_frame = frame

            yield x, y

    def close(self):
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def viz(img, flo):
    img_np = np.clip(img[0].permute(1, 2, 0).detach().cpu().numpy(), 0, 255).astype(
        np.uint8
    )
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    flo_np = flo[0].permute(1, 2, 0).detach().cpu().numpy()

    # Map flow to BGR image matching OpenCV's imshow color order.
    flo_bgr = flow_viz.flow_to_image(flo_np, convert_to_bgr=True)
    img_flo = np.concatenate([img_bgr, flo_bgr], axis=0)
    cv2.imshow("Flow", img_flo)
    return cv2.waitKey(1) & 0xFF


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", required=True, help="video path")
    parser.add_argument(
        "--model", default="weights/raft-things.pth", help="restore checkpoint"
    )
    parser.add_argument(
        "--path", default="/content/video", help="dataset for evaluation"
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
    args = parser.parse_args()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    import os

    if not os.path.isfile(args.model):
        raise FileNotFoundError(
            f"RAFT checkpoint not found at '{args.model}'. "
            "Pass --model /path/to/raft-things.pth with a downloaded RAFT checkpoint."
        )

    model = torch.nn.DataParallel(RAFT(args))
    model.load_state_dict(safe_torch_load(args.model, map_location=torch.device("cpu")))

    model = model.module
    model.to(DEVICE)
    model.eval()
    video_dataset = VideoFrameDataset(args.video_path)

    loader = DataLoader(video_dataset, batch_size=1)
    counter = 0
    try:
        with torch.inference_mode():
            for image1, image2 in loader:
                image1_raw = image1.permute(0, 3, 1, 2).float().to(DEVICE)
                image2_raw = image2.permute(0, 3, 1, 2).float().to(DEVICE)
                padder = InputPadder(image1_raw.shape)
                image1_pad, image2_pad = padder.pad(image1_raw, image2_raw)
                _flow_low, flow_up = model(
                    image1_pad, image2_pad, iters=20, test_mode=True
                )
                flow_up = padder.unpad(flow_up)
                key = viz(image1_raw, flow_up)
                if counter % 10 == 0:
                    print(flow_up)
                if key == 27:
                    break
                counter += 1
    finally:
        video_dataset.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
