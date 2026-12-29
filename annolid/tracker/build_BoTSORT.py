"""Factory helper for building a configured BoT-SORT tracker."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from annolid.tracker.bot_sort import BoTSORT
from annolid.utils.config import get_config

__all__ = ["DEFAULT_BOTSORT_CONFIG", "build_BoT_SORT_tracker"]

DEFAULT_BOTSORT_CONFIG = Path(__file__).resolve().parent / "configs" / "botsort.yaml"

_FALLBACK_DEFAULTS: dict[str, Any] = {
    "track_high_thresh": 0.33824964456239337,
    "track_low_thresh": 0.1,
    "new_track_thresh": 0.21144301345190655,
    "track_buffer": 60,
    "match_thresh": 0.22734550911325851,
    "proximity_thresh": 0.5945380911899254,
    "appearance_thresh": 0.4818211117541298,
    "cmc_method": "sparseOptFlow",
    "frame_rate": 30,
    "lambda_": 0.9896143462366406,
}


def build_BoT_SORT_tracker(
    cfg_file: str | Path | None = None,
    **overrides: Any,
) -> BoTSORT:
    """Return a configured :class:`BoTSORT` tracker instance.

    Loads hyperparameters from ``annolid/tracker/configs/botsort.yaml`` (or a
    caller-supplied YAML file) and applies any explicit keyword overrides.
    """
    params = dict(_FALLBACK_DEFAULTS)
    path = Path(cfg_file) if cfg_file is not None else DEFAULT_BOTSORT_CONFIG
    if path.is_file():
        loaded = get_config(str(path))
        section = loaded.get("botsort", loaded) if isinstance(loaded, dict) else {}
        if isinstance(section, dict):
            for key in params:
                if key in section:
                    params[key] = section[key]
    params.update(overrides)
    return BoTSORT(**params)
