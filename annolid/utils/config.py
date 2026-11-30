from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
from pathlib import Path
from typing import Any, Union

from easydict import EasyDict
import yaml


def get_config(config_file: Union[str, os.PathLike[str]]) -> EasyDict:
    cfg_path = Path(config_file).expanduser()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as cf:
        parsed_yaml = yaml.safe_load(cf)
    if parsed_yaml is None:
        return EasyDict({})
    if not isinstance(parsed_yaml, Mapping):
        raise ValueError(
            f"Expected YAML mapping in '{cfg_path}', got {type(parsed_yaml).__name__}"
        )
    return EasyDict(dict(parsed_yaml))


def merge_configs(config_list: Sequence[Mapping[str, Any]]) -> EasyDict:
    if not config_list:
        raise ValueError("config_list must contain at least one config mapping")
    merged_config: dict[str, Any] = {}
    for cl in config_list:
        if not isinstance(cl, Mapping):
            raise TypeError(f"Expected mapping in config_list, got {type(cl).__name__}")
        merged_config.update(cl)
    return EasyDict(merged_config)
