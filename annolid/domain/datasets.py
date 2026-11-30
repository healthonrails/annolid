"""Dataset-oriented domain types and import configs."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path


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
    "Config": "annolid.datasets.video_clips",
    "FilePaths": "annolid.datasets.video_clips",
    "ProcessingConfig": "annolid.datasets.video_clips",
    "VideoFrameDataset": "annolid.datasets.video_dataset",
}

__all__ = sorted([*_EXPORTS, "DeepLabCutTrainingImportConfig"])


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name)
    return getattr(module, name)
