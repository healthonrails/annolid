"""Dataset-oriented domain types and import configs."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from annolid.datasets.labelme_collection import CollectedPair as CollectedPair


@dataclass
class FilePaths:
    base_folder: str = "behavior_videos"
    output_video_folder: str = "behavior_video_clips"
    train_jsonl_path: str = "train_video_annotations.jsonl"
    test_jsonl_path: str = "test_video_annotations.jsonl"


@dataclass
class ProcessingConfig:
    train_split_ratio: float = 0.97
    gap_duration: float = 5.0  # seconds


@dataclass
class Config:
    file_paths: FilePaths = field(default_factory=FilePaths)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)


@dataclass(frozen=True)
class DeepLabCutTrainingImportConfig:
    """Import DeepLabCut / Lightning Pose ``labeled-data/**/CollectedData_*.{csv,h5}`` into LabelMe JSON."""

    source_dir: Path
    labeled_data_root: Path = Path("labeled-data")
    instance_label: str = "mouse"
    overwrite: bool = False
    recursive: bool = True


_EXPORTS = {
    "CollectedPair": "annolid.datasets.labelme_collection",
}

_COMPAT_LAZY_EXPORTS = {
    # Kept lazy and excluded from __all__ so ``from annolid.domain.datasets import *``
    # stays lean-install safe without pulling optional PyTorch/OpenCV dependencies.
    "VideoFrameDataset": "annolid.datasets.video_dataset",
}

__all__ = [
    "CollectedPair",
    "Config",
    "DeepLabCutTrainingImportConfig",
    "FilePaths",
    "ProcessingConfig",
]


def __getattr__(name: str):
    module_name = _EXPORTS.get(name) or _COMPAT_LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name)
    return getattr(module, name)
