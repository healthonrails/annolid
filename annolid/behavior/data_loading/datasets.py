from .transforms import ResizeCenterCropNormalize
import os
import cv2
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, Dict, Callable, List, Optional
import logging
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

# Configuration (Consider moving these to a separate configuration file)
NUM_FRAMES = 30
CLIP_LEN = 1  # in seconds
FPS = 30


_VIDEO_EXTENSIONS = (".mpg", ".mpeg", ".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")


class BehaviorDataset(Dataset):
    def __init__(
        self,
        video_folder: str,
        num_frames: int = NUM_FRAMES,
        clip_len: float = CLIP_LEN,
        fps: int = FPS,
        transform: Optional[Callable] = None,
        video_ext: Optional[str] = None,
        split: str = "train",
        val_ratio: float = 0.2,
        random_seed: int = 42,
    ):
        """
        Initializes the dataset with optional training/validation split.

        Supports both paired ``<video>.<ext>`` + ``<video>.csv`` annotations
        (with ``Behavior`` and ``Trial time`` columns) and class-subfolder
        clip folders (``<video_folder>/<behavior_class>/*.mp4``).

        :param video_folder: Path to the folder containing video files.
        :param num_frames: Number of frames to extract per video.
        :param clip_len: Length of video clips in seconds.
        :param fps: Frames per second of the video.
        :param transform: Callable transformation to apply to frames.
        :param video_ext: Optional video file extension filter (e.g., ".mpg");
            ``None`` matches all supported video extensions.
        :param split: ``'train'``, ``'val'``, or ``'all'``.
        :param val_ratio: Ratio of data for validation.
        :param random_seed: Random seed for reproducibility.
        """
        self.video_folder = video_folder
        self.num_frames = num_frames
        self.clip_len = clip_len
        self.fps = fps
        self.video_ext = video_ext
        self.transform = transform or ResizeCenterCropNormalize()
        self.split = split
        self.val_ratio = val_ratio
        self.random_seed = random_seed

        self.video_files, self.all_annotations = self.load_annotations()
        if not self.video_files or not self.all_annotations:
            raise ValueError("No video/annotation files found. Check paths and data.")

        self.label_mapping = self.create_label_mapping()
        self.indices = self.create_split_indices(split, val_ratio, random_seed)

        if len(self.indices) == 0:
            raise ValueError("No samples after split. Check split ratio and data.")

    def create_split_indices(
        self, split: str, val_ratio: float, random_seed: int
    ) -> List[int]:
        """
        Splits dataset indices for training and validation using stratified sampling.
        """
        all_indices = np.arange(
            sum(len(annotations) for annotations in self.all_annotations.values())
        )
        split_norm = str(split or "train").strip().lower()
        if split_norm == "all" or float(val_ratio) <= 0.0:
            return all_indices.tolist()
        if len(all_indices) < 2:
            return all_indices.tolist() if split_norm == "train" else []

        labels = []
        for _video_file, annotations in self.all_annotations.items():
            for _, row in annotations.iterrows():
                behavior = row.get("Behavior", "unlabeled")
                labels.append(
                    self.label_mapping.get(behavior, self.label_mapping["unlabeled"])
                )

        video_keys = list(self.all_annotations.keys())
        if len(video_keys) >= 2:
            rng = np.random.default_rng(int(random_seed))
            shuffled_videos = list(video_keys)
            rng.shuffle(shuffled_videos)
            n_val_videos = max(
                1,
                min(
                    len(shuffled_videos) - 1,
                    int(round(len(shuffled_videos) * val_ratio)),
                ),
            )
            val_videos = set(shuffled_videos[:n_val_videos])
            train_indices_list: List[int] = []
            val_indices_list: List[int] = []
            offset = 0
            for vkey, annotations in self.all_annotations.items():
                n_rows = len(annotations)
                target = val_indices_list if vkey in val_videos else train_indices_list
                target.extend(range(offset, offset + n_rows))
                offset += n_rows
            return train_indices_list if split_norm == "train" else val_indices_list

        try:
            train_indices, val_indices = train_test_split(
                all_indices,
                test_size=val_ratio,
                stratify=labels,
                random_state=random_seed,
            )
        except ValueError:
            train_indices, val_indices = train_test_split(
                all_indices,
                test_size=val_ratio,
                random_state=random_seed,
            )

        return train_indices.tolist() if split_norm == "train" else val_indices.tolist()

    def get_num_classes(self) -> int:
        return len(self.label_mapping)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        """
        Fetches data for the given index within the split. Handles potential errors.
        """
        index = self.indices[idx]

        video_file, row_index, annotations = self.get_video_and_row_index(index)

        video_path = video_file  # Path is already complete
        behavior = annotations.iloc[row_index].get("Behavior", "unlabeled")
        label = self.label_mapping.get(behavior, self.label_mapping["unlabeled"])
        frames = self.load_video_frames(video_path, row_index, annotations)

        if frames is None:
            # Or handle differently
            raise ValueError(
                f"Failed to load frames for video {video_path} at row {row_index}"
            )

        processed_frames = []
        for frame_tensor in frames:
            if self.transform:
                processed_frames.append(self.transform(frame_tensor))
            else:
                processed_frames.append(frame_tensor)

        frames_tensor = torch.stack(processed_frames)

        return frames_tensor, label, video_path

    def fetch_data(self, index: int) -> Optional[Tuple[torch.Tensor, int, str]]:
        try:
            video_file, row_index, annotations = self.get_video_and_row_index(index)
            video_path = (
                video_file
                if os.path.exists(video_file)
                else os.path.join(self.video_folder, video_file)
            )

            # Default to "unlabeled" if "Behavior" column is missing
            behavior = (
                annotations.iloc[row_index]["Behavior"]
                if "Behavior" in annotations.columns
                else "unlabeled"
            )
            label = self.label_mapping.get(behavior, self.label_mapping["unlabeled"])

            frames = self.load_video_frames(video_path, row_index, annotations)

            if frames is None:
                return None

            processed_frames = []
            for frame_tensor in frames:
                if self.transform:
                    processed_frames.append(self.transform(frame_tensor))
                else:
                    processed_frames.append(frame_tensor)

            frames_tensor = torch.stack(processed_frames)

            return frames_tensor, label, video_path
        except Exception as e:
            logger.error(f"Error fetching item at index {index}: {e}")
            return None

    def _matches_video_ext(self, filename: str) -> bool:
        low = str(filename or "").lower()
        if self.video_ext:
            return low.endswith(str(self.video_ext).lower())
        return low.endswith(_VIDEO_EXTENSIONS)

    def load_annotations(self) -> Tuple[List[str], Dict[str, pd.DataFrame]]:
        video_files: List[str] = []
        all_annotations: Dict[str, pd.DataFrame] = {}

        # 1. Prefer paired <video>.<ext> + <video>.csv annotations when present.
        for root, dirs, files in os.walk(self.video_folder):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for file in sorted(files):
                if not self._matches_video_ext(file):
                    continue
                video_path = os.path.join(root, file)
                csv_path = os.path.splitext(video_path)[0] + ".csv"
                if not os.path.isfile(csv_path):
                    continue
                try:
                    df = pd.read_csv(csv_path)
                except (FileNotFoundError, pd.errors.ParserError, OSError):
                    logger.warning(f"Error parsing CSV for {video_path}. Skipping.")
                    continue
                if len(df) > 0:
                    video_files.append(video_path)
                    all_annotations[video_path] = df

        if all_annotations:
            return video_files, all_annotations

        # 2. Fallback: class-subfolder clip layout (<video_folder>/<class_name>/*.<ext>).
        if not os.path.isdir(self.video_folder):
            return video_files, all_annotations
        for entry in sorted(os.listdir(self.video_folder)):
            if entry.startswith("."):
                continue
            class_dir = os.path.join(self.video_folder, entry)
            if not os.path.isdir(class_dir):
                continue
            for root, dirs, files in os.walk(class_dir):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for file in sorted(files):
                    if not self._matches_video_ext(file):
                        continue
                    video_path = os.path.join(root, file)
                    video_files.append(video_path)
                    all_annotations[video_path] = pd.DataFrame(
                        [{"Behavior": entry, "Trial time": None}]
                    )

        return video_files, all_annotations

    def create_label_mapping(self) -> Dict[str, int]:
        behaviors = set()
        for annotations in self.all_annotations.values():
            if "Behavior" in annotations.columns:
                behaviors.update(annotations["Behavior"].dropna().unique())
        sorted_behaviors = sorted(behaviors, key=str)
        label_mapping = {behavior: i for i, behavior in enumerate(sorted_behaviors)}
        if "unlabeled" not in label_mapping:
            label_mapping["unlabeled"] = len(label_mapping)
        return label_mapping

    def load_video_frames(
        self, video_path: str, row_index: int, annotations: pd.DataFrame
    ) -> Optional[torch.Tensor]:
        cap = cv2.VideoCapture(video_path)
        try:
            if not cap.isOpened():
                logger.error(f"Could not open video: {video_path}")
                return None

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames <= 0:
                logger.error(f"Video has no readable frames: {video_path}")
                return None

            row = annotations.iloc[row_index]
            trial_time = (
                row.get("Trial time") if "Trial time" in annotations.columns else None
            )
            if trial_time is None or pd.isna(trial_time):
                start_frame = 0
                end_frame = total_frames
            else:
                start_frame = int(float(trial_time) * self.fps)
                clip_frames = max(1, int(self.clip_len * self.fps))
                start_frame = max(
                    0, min(start_frame, max(0, total_frames - clip_frames))
                )
                end_frame = min(total_frames, start_frame + clip_frames)

            frames = []
            frame_indices = torch.linspace(
                start_frame,
                max(start_frame, end_frame - 1),
                self.num_frames,
                dtype=torch.int,
            ).tolist()

            for i in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ret, frame = cap.read()
                if ret:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(
                        torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
                    )
                else:
                    logger.warning(f"Failed to read frame {i} from {video_path}")
                    return None
        finally:
            cap.release()

        if len(frames) != self.num_frames:
            logger.warning(
                f"Expected {self.num_frames} frames, but got {len(frames)} from {video_path}"
            )
            return None

        return torch.stack(frames)

    def get_video_and_row_index(self, index: int) -> Tuple[str, int, pd.DataFrame]:
        current_index = 0
        for video_file, annotations in self.all_annotations.items():
            if index < current_index + len(annotations):
                row_index = index - current_index
                return video_file, row_index, annotations
            current_index += len(annotations)

        raise IndexError(f"Index {index} out of range")
