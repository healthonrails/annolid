"""Factory helper for constructing a DeepSORT tracker from YAML configuration."""

from __future__ import annotations

from pathlib import Path

from annolid.tracker.deep_sort import DeepSort
from annolid.utils.config import get_config

__all__ = ["DEFAULT_DEEPSORT_CONFIG", "build_tracker"]

DEFAULT_DEEPSORT_CONFIG = (
    Path(__file__).resolve().parents[1] / "configs" / "deep_sort.yaml"
)


def _resolve_config_path(cfg_file: str | Path) -> Path:
    candidate = Path(cfg_file)
    if candidate.is_file():
        return candidate
    if (
        str(cfg_file) == "./configs/deep_sort.yaml"
        and DEFAULT_DEEPSORT_CONFIG.is_file()
    ):
        return DEFAULT_DEEPSORT_CONFIG
    return candidate


def build_tracker(
    cfg_file: str | Path = "./configs/deep_sort.yaml",
    use_cuda: bool | None = None,
) -> DeepSort:
    """Build a :class:`DeepSort` tracker from a YAML configuration file."""
    if use_cuda is None:
        from annolid.utils.devices import resolve_device_str

        use_cuda = resolve_device_str(allow_mps=False) == "cuda"
    cfg = get_config(str(_resolve_config_path(cfg_file)))
    return DeepSort(
        cfg.DEEPSORT.REID_CKPT,
        max_dist=cfg.DEEPSORT.MAX_DIST,
        min_confidence=cfg.DEEPSORT.MIN_CONFIDENCE,
        nms_max_overlap=cfg.DEEPSORT.NMS_MAX_OVERLAP,
        max_iou_distance=cfg.DEEPSORT.MAX_IOU_DISTANCE,
        max_age=cfg.DEEPSORT.MAX_AGE,
        n_init=cfg.DEEPSORT.N_INIT,
        nn_budget=cfg.DEEPSORT.NN_BUDGET,
        use_cuda=use_cuda,
    )
