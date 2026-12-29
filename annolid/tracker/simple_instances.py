"""Lightweight drop-in replacement for ``detectron2.structures.Instances``.

Provides the subset of the D2 Instances API that Annolid's tracker and
inference code actually uses, without any detectron2 dependency and without
requiring PyTorch at import time.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["SimpleInstances"]


def _is_torch_tensor(value: Any) -> bool:
    """Detect a PyTorch tensor without eagerly importing ``torch``."""
    cls = type(value)
    return cls.__module__.split(".", 1)[0] == "torch" and hasattr(value, "detach")


@dataclass
class SimpleInstances:
    """Minimal container for per-image detection results.

    Attributes match the fields consumed by Annolid's ``_process_instances``
    and the bundled IOU tracker:

    * ``pred_boxes`` — ``Tensor[N, 4]`` or ``ndarray[N, 4]`` in ``(x1, y1, x2, y2)`` format
    * ``pred_classes`` — ``Tensor[N]`` or ``ndarray[N]`` integer class indices
    * ``scores`` — ``Tensor[N]`` or ``ndarray[N]`` confidence scores
    * ``pred_masks`` — ``Tensor[N, H, W]`` or ``ndarray[N, H, W]`` binary masks (optional)
    * ``ID`` — ``list[int | None]`` tracking IDs (optional)
    * ``ID_period`` — ``list[int | None]`` consecutive-frame count
    * ``lost_frame_count`` — ``list[int | None]``
    """

    image_size: tuple[int, int]  # (H, W)
    _fields: dict[str, Any] = field(default_factory=dict)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name == "image_size":
            raise AttributeError(name)
        try:
            return self._fields[name]
        except KeyError:
            raise AttributeError(
                f"'{type(self).__name__}' has no field '{name}'"
            ) from None

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("image_size", "_fields"):
            super().__setattr__(name, value)
        else:
            self._fields[name] = value

    def has(self, name: str) -> bool:
        return name in self._fields

    def set(self, name: str, value: Any) -> None:
        self._fields[name] = value

    def get(self, name: str) -> Any:
        return self._fields[name]

    def remove(self, name: str) -> None:
        del self._fields[name]

    def __len__(self) -> int:
        for v in self._fields.values():
            if _is_torch_tensor(v) or isinstance(v, (list, np.ndarray)):
                return len(v)
        return 0

    def __getitem__(self, item: Any) -> SimpleInstances:
        """Support indexing / boolean-mask selection like D2 Instances."""
        ret = SimpleInstances(image_size=self.image_size)
        for k, v in self._fields.items():
            if _is_torch_tensor(v) or isinstance(v, np.ndarray):
                ret._fields[k] = v[item]
            elif isinstance(v, list):
                if isinstance(item, slice):
                    ret._fields[k] = v[item]
                elif isinstance(item, int):
                    ret._fields[k] = [v[item]]
                else:
                    indices = (
                        item.tolist()
                        if (_is_torch_tensor(item) or isinstance(item, np.ndarray))
                        else item
                    )
                    ret._fields[k] = [v[i] for i in range(len(v)) if indices[i]]
            else:
                ret._fields[k] = v
        return ret

    @classmethod
    def cat(cls, instances_list: list[SimpleInstances]) -> SimpleInstances:
        """Concatenate a list of ``SimpleInstances`` along the instance axis."""
        if not instances_list:
            raise ValueError("instances_list must be non-empty.")
        image_size = instances_list[0].image_size
        ret = cls(image_size=image_size)

        all_keys: set[str] = set()
        for inst in instances_list:
            all_keys.update(inst._fields.keys())

        for key in all_keys:
            values = [inst._fields[key] for inst in instances_list if inst.has(key)]
            if not values:
                continue
            if all(_is_torch_tensor(v) for v in values):
                import torch

                ret._fields[key] = torch.cat(values, dim=0)
            elif all(isinstance(v, np.ndarray) for v in values):
                ret._fields[key] = np.concatenate(values, axis=0)
            elif all(isinstance(v, list) for v in values):
                merged: list[Any] = []
                for v in values:
                    merged.extend(v)
                ret._fields[key] = merged
            else:
                ret._fields[key] = values[0]

        return ret

    def to(self, device: Any) -> SimpleInstances:
        """Move all tensor fields to *device* (no-op for NumPy arrays and lists)."""
        ret = SimpleInstances(image_size=self.image_size)
        for k, v in self._fields.items():
            ret._fields[k] = v.to(device) if _is_torch_tensor(v) else v
        return ret

    def __deepcopy__(self, memo: dict[int, Any]) -> SimpleInstances:
        new = SimpleInstances(image_size=self.image_size)
        new._fields = copy.deepcopy(self._fields, memo)
        return new
