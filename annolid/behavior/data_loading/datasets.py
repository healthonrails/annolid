from .transforms import ResizeCenterCropNormalize
import bisect
from collections import Counter, defaultdict
import math
import os
import re
import cv2
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, Dict, Callable, List, Optional
import logging

logger = logging.getLogger(__name__)

# Configuration (Consider moving these to a separate configuration file)
NUM_FRAMES = 30
CLIP_LEN = 1  # in seconds
FPS = 30


_VIDEO_EXTENSIONS = (".mpg", ".mpeg", ".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
_CLIP_TS_SUFFIX_RE = re.compile(
    r"_\d+(?:\.\d+)?(?:[eE][+-]?\d+)?-\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$"
)


def _parse_trial_time_seconds(raw_value: object) -> Optional[float]:
    if raw_value is None:
        return None
    if isinstance(raw_value, (float, np.floating)):
        val = float(raw_value)
        return val if math.isfinite(val) else None
    if isinstance(raw_value, (int, np.integer)) and not isinstance(raw_value, bool):
        return float(raw_value)
    text = str(raw_value).strip()
    if not text or text.lower() in {"nan", "none", "null", "na", "n/a"}:
        return None
    try:
        from annolid.behavior.events import parse_recording_seconds

        parsed = parse_recording_seconds(text)
        if parsed is not None and math.isfinite(float(parsed)):
            return float(parsed)
    except (ImportError, TypeError, ValueError):
        pass
    try:
        val = float(text)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _normalize_behavior_label(raw_value: object) -> str:
    if raw_value is None or pd.isna(raw_value):
        return "unlabeled"
    text = str(raw_value).strip()
    return text if text else "unlabeled"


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
        if int(num_frames) <= 0:
            raise ValueError(f"num_frames must be positive, got {num_frames!r}.")
        if not math.isfinite(float(clip_len)) or float(clip_len) <= 0.0:
            raise ValueError(f"clip_len must be finite and positive, got {clip_len!r}.")
        if not math.isfinite(float(fps)) or float(fps) <= 0.0:
            raise ValueError(f"fps must be finite and positive, got {fps!r}.")

        self.video_folder = video_folder
        self.num_frames = int(num_frames)
        self.clip_len = float(clip_len)
        self.fps = float(fps)
        self.video_ext = (
            f".{str(video_ext).strip().lstrip('.')}"
            if video_ext and str(video_ext).strip()
            else None
        )
        self.transform = transform or ResizeCenterCropNormalize()
        self.split = split
        self.val_ratio = val_ratio
        self.random_seed = random_seed

        self.video_files, self.all_annotations = self.load_annotations()
        if not self.video_files or not self.all_annotations:
            raise ValueError("No video/annotation files found. Check paths and data.")

        self.label_mapping = self.create_label_mapping()
        self._build_row_index_table()
        self.indices = self.create_split_indices(split, val_ratio, random_seed)

        if len(self.indices) == 0:
            raise ValueError("No samples after split. Check split ratio and data.")

    def _build_row_index_table(self) -> None:
        """Precompute cumulative row offsets for O(log V) sample lookups."""
        self._index_videos: List[str] = []
        self._index_frames: List[pd.DataFrame] = []
        self._cumulative_rows: List[int] = []
        total = 0
        for video_file, annotations in self.all_annotations.items():
            total += len(annotations)
            self._index_videos.append(video_file)
            self._index_frames.append(annotations)
            self._cumulative_rows.append(total)

    @staticmethod
    def _source_group_for_video(video_file: str, annotations: pd.DataFrame) -> str:
        from annolid.datasets._utils import sanitize_filename_component

        stem = os.path.splitext(os.path.basename(video_file))[0]
        stripped = _CLIP_TS_SUFFIX_RE.sub("", stem)
        if (
            stripped != stem
            and "Behavior" in annotations.columns
            and len(annotations) == 1
        ):
            raw_beh = str(annotations.iloc[0].get("Behavior") or "").strip()
            candidates = []
            if raw_beh:
                candidates.append(raw_beh.replace(" ", "_"))
                sanitized = sanitize_filename_component(raw_beh, fallback="")
                if sanitized and sanitized not in candidates:
                    candidates.append(sanitized)
            matched = False
            for cand in sorted(candidates, key=len, reverse=True):
                if stripped.endswith(f"_{cand}"):
                    stripped = stripped[: -(len(cand) + 1)]
                    matched = True
                    break
            if not matched and stripped.lower().endswith("_other"):
                stripped = stripped[:-6]
            return stripped or video_file
        return video_file

    def create_split_indices(
        self, split: str, val_ratio: float, random_seed: int
    ) -> List[int]:
        """Splits dataset indices for train/val using group-aware stratified sampling."""
        split_norm = str(split or "train").strip().lower()
        if split_norm not in {"train", "val", "all"}:
            raise ValueError(
                f"Unsupported split {split!r}; expected 'train', 'val', or 'all'."
            )
        val_r = float(val_ratio)
        if split_norm != "all" and (
            not math.isfinite(val_r) or val_r < 0.0 or val_r >= 1.0
        ):
            raise ValueError(
                f"val_ratio must be finite and in [0.0, 1.0), got {val_ratio!r}."
            )
        all_indices = np.arange(
            sum(len(annotations) for annotations in self.all_annotations.values())
        )
        if split_norm == "all":
            return all_indices.tolist()
        if val_r <= 0.0:
            return all_indices.tolist() if split_norm == "train" else []
        if len(all_indices) < 2:
            return all_indices.tolist() if split_norm == "train" else []

        group_sizes: Counter[str] = Counter()
        group_labels: Dict[str, Counter[str]] = defaultdict(Counter)
        group_row_ranges: List[Tuple[str, int, int]] = []
        offset = 0
        for vkey, annotations in self.all_annotations.items():
            n_rows = len(annotations)
            grp = self._source_group_for_video(vkey, annotations)
            group_sizes[grp] += n_rows
            if "Behavior" in annotations.columns:
                beh_list = [
                    _normalize_behavior_label(v)
                    for v in annotations["Behavior"].tolist()
                ]
                group_labels[grp].update(beh_list)
            else:
                group_labels[grp]["unlabeled"] += n_rows
            group_row_ranges.append((grp, offset, offset + n_rows))
            offset += n_rows

        if len(group_sizes) >= 2:
            from annolid.services.dataset_split import assign_groups_to_splits

            assignment = assign_groups_to_splits(
                group_sizes,
                group_label_counts=group_labels,
                val_ratio=val_r,
                test_ratio=0.0,
                seed=int(random_seed),
            )
            train_indices_list: List[int] = []
            val_indices_list: List[int] = []
            for grp, start_i, end_i in group_row_ranges:
                target = (
                    val_indices_list
                    if assignment.get(grp) == "val"
                    else train_indices_list
                )
                target.extend(range(start_i, end_i))
            return train_indices_list if split_norm == "train" else val_indices_list

        # Single source video fallback: contiguous temporal block split (prevents
        # temporally adjacent overlapping clips from leaking across train/val and
        # avoids hard optional scikit-learn dependency).
        logger.warning(
            "Only 1 source video group detected; using contiguous temporal train/val block split."
        )
        n_total = int(len(all_indices))
        n_val = max(1, min(n_total - 1, int(round(n_total * val_r))))
        only_df = next(iter(self.all_annotations.values()))
        if "Trial time" in only_df.columns:
            order = sorted(
                range(n_total),
                key=lambda i: (
                    _parse_trial_time_seconds(only_df.iloc[i].get("Trial time"))
                    is None,
                    _parse_trial_time_seconds(only_df.iloc[i].get("Trial time")) or 0.0,
                    i,
                ),
            )
        else:
            order = list(range(n_total))
        val_set = set(order[n_total - n_val :])
        train_out = [int(i) for i in order if i not in val_set]
        val_out = [int(i) for i in order if i in val_set]
        return train_out if split_norm == "train" else val_out

    def get_num_classes(self) -> int:
        return len(self.label_mapping)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        """Fetches data for the given index within the split."""
        index = self.indices[idx]
        video_file, row_index, annotations = self.get_video_and_row_index(index)
        video_path = video_file
        raw_beh = (
            annotations.iloc[row_index].get("Behavior", "unlabeled")
            if "Behavior" in annotations.columns
            else "unlabeled"
        )
        behavior = _normalize_behavior_label(raw_beh)
        label = self.label_mapping.get(behavior, self.label_mapping["unlabeled"])
        frames_tensor = self._decode_frames(
            video_path, row_index, annotations, transform=self.transform
        )
        if frames_tensor is None:
            raise ValueError(
                f"Failed to load frames for video {video_path} at row {row_index}"
            )
        return frames_tensor, label, video_path

    def fetch_data(self, index: int) -> Optional[Tuple[torch.Tensor, int, str]]:
        try:
            video_file, row_index, annotations = self.get_video_and_row_index(index)
            video_path = (
                video_file
                if os.path.exists(video_file)
                else os.path.join(self.video_folder, video_file)
            )
            raw_beh = (
                annotations.iloc[row_index]["Behavior"]
                if "Behavior" in annotations.columns
                else "unlabeled"
            )
            behavior = _normalize_behavior_label(raw_beh)
            label = self.label_mapping.get(behavior, self.label_mapping["unlabeled"])
            frames_tensor = self._decode_frames(
                video_path, row_index, annotations, transform=self.transform
            )
            if frames_tensor is None:
                return None
            return frames_tensor, label, video_path
        except Exception as e:
            logger.error(f"Error fetching item at index {index}: {e}")
            return None

    def _matches_video_ext(self, filename: str) -> bool:
        low = str(filename or "").lower()
        if self.video_ext:
            return low.endswith(self.video_ext.lower())
        return low.endswith(_VIDEO_EXTENSIONS)

    def load_annotations(self) -> Tuple[List[str], Dict[str, pd.DataFrame]]:
        video_files: List[str] = []
        all_annotations: Dict[str, pd.DataFrame] = {}
        seen_csv_paths: set[str] = set()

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
                csv_key = os.path.normcase(os.path.abspath(csv_path))
                if csv_key in seen_csv_paths:
                    continue
                try:
                    df = pd.read_csv(csv_path, encoding="utf-8-sig")
                except (
                    FileNotFoundError,
                    pd.errors.EmptyDataError,
                    pd.errors.ParserError,
                    UnicodeDecodeError,
                    OSError,
                ):
                    logger.warning(f"Error parsing CSV for {video_path}. Skipping.")
                    continue
                if len(df) > 0:
                    seen_csv_paths.add(csv_key)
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
        behaviors: set[str] = set()
        for annotations in self.all_annotations.values():
            if "Behavior" in annotations.columns:
                for raw_val in annotations["Behavior"].dropna().tolist():
                    norm = _normalize_behavior_label(raw_val)
                    if norm != "unlabeled":
                        behaviors.add(norm)
        sorted_behaviors = sorted(behaviors)
        label_mapping = {behavior: i for i, behavior in enumerate(sorted_behaviors)}
        if "unlabeled" not in label_mapping:
            label_mapping["unlabeled"] = len(label_mapping)
        return label_mapping

    def load_video_frames(
        self, video_path: str, row_index: int, annotations: pd.DataFrame
    ) -> Optional[torch.Tensor]:
        return self._decode_frames(video_path, row_index, annotations, transform=None)

    def _decode_frames(
        self,
        video_path: str,
        row_index: int,
        annotations: pd.DataFrame,
        *,
        transform: Optional[Callable] = None,
    ) -> Optional[torch.Tensor]:
        from annolid.utils.video_probe import open_video_capture, probe_capture_metadata

        with open_video_capture(
            video_path, raise_on_error=False, cv2_module=cv2
        ) as cap:
            if cap is None:
                logger.error(f"Could not open video: {video_path}")
                return None

            meta = probe_capture_metadata(cap, video_path, cv2_module=cv2)
            total_frames = int(meta.frame_count)
            if total_frames <= 0:
                logger.error(f"Video has no readable frames: {video_path}")
                return None

            eff_fps = float(meta.fps) if meta.fps > 0.0 else float(self.fps)
            row = annotations.iloc[row_index]
            raw_trial_time = (
                row.get("Trial time") if "Trial time" in annotations.columns else None
            )
            parsed_time = _parse_trial_time_seconds(raw_trial_time)
            if parsed_time is None:
                start_frame = 0
                end_frame = total_frames
            else:
                start_frame = max(0, int(round(parsed_time * eff_fps)))
                clip_frames = max(1, int(round(self.clip_len * eff_fps)))
                if start_frame >= total_frames:
                    start_frame = max(0, total_frames - 1)
                end_frame = min(total_frames, start_frame + clip_frames)

            frame_indices = (
                np.rint(
                    np.linspace(
                        float(start_frame),
                        float(max(start_frame, end_frame - 1)),
                        self.num_frames,
                    )
                )
                .astype(int)
                .tolist()
            )

            # Avoid repeated GOP seeks when reading consecutive or near-consecutive frames,
            # and apply optional frame transform inline to keep peak memory small.
            frames: List[torch.Tensor] = []
            next_pos: Optional[int] = 0
            last_idx: Optional[int] = None
            last_tensor: Optional[torch.Tensor] = None
            for i in frame_indices:
                if last_idx == i and last_tensor is not None:
                    frames.append(last_tensor.clone())
                    continue
                if next_pos is None or i < next_pos or (i - next_pos) > 8:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                else:
                    while next_pos < i:
                        if not cap.grab():
                            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                            break
                        next_pos += 1
                ret, frame = cap.read()
                if ret and frame is not None:
                    next_pos = i + 1
                    if frame.ndim == 2:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
                    elif frame.ndim == 3 and frame.shape[2] == 4:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
                    elif frame.ndim == 3 and frame.shape[2] == 1:
                        frame_rgb = cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2RGB)
                    else:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    tensor = (
                        torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0
                    )
                    if transform is not None:
                        tensor = transform(tensor)
                    last_idx = i
                    last_tensor = tensor
                    frames.append(tensor)
                elif last_tensor is not None and i >= max(0, total_frames - 4):
                    # Container CAP_PROP_FRAME_COUNT can over-report by 1-3 frames on VFR/MPG.
                    frames.append(last_tensor.clone())
                else:
                    logger.warning(f"Failed to read frame {i} from {video_path}")
                    return None

        if len(frames) != self.num_frames:
            logger.warning(
                f"Expected {self.num_frames} frames, but got {len(frames)} from {video_path}"
            )
            return None

        return torch.stack(frames)

    def get_video_and_row_index(self, index: int) -> Tuple[str, int, pd.DataFrame]:
        if index < 0:
            raise IndexError(f"Index {index} out of range")
        if not hasattr(self, "_cumulative_rows"):
            self._build_row_index_table()
        if not self._cumulative_rows or index >= self._cumulative_rows[-1]:
            raise IndexError(f"Index {index} out of range")
        vid_idx = bisect.bisect_right(self._cumulative_rows, index)
        prev_total = self._cumulative_rows[vid_idx - 1] if vid_idx > 0 else 0
        return (
            self._index_videos[vid_idx],
            index - prev_total,
            self._index_frames[vid_idx],
        )
