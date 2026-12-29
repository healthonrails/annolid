from __future__ import annotations

from typing import Tuple

from annolid.utils.devices import get_device, resolve_device_str


def _torch_module():
    try:
        import torch

        return torch
    except ImportError:
        return None


def parse_layers(value: str) -> Tuple[int, ...]:
    raw = str(value or "").strip()
    if not raw:
        return (-1,)
    items = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        items.append(int(token))
    return tuple(items) if items else (-1,)


def default_device() -> str:
    torch = _torch_module()
    if torch is None:
        return "cpu"
    return get_device(torch_module=torch)


def normalize_device(device: str | None) -> str:
    """Normalize CLI-style device strings into valid torch device strings.

    Supports common patterns:
      - "0" -> "cuda:0" (when CUDA is available)
      - "cuda0" -> "cuda:0"
      - "auto" / "best" / "" / None -> best available device
    """
    torch = _torch_module()
    if torch is None and (
        device is None
        or str(device).strip().lower() in ("", "auto", "best")
        or str(device).strip().isdigit()
    ):
        return "cpu"
    return resolve_device_str(
        device,
        allow_index_shorthand=True,
        torch_module=torch,
    )
