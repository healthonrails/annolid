"""Structural reparameterization and standalone ONNX export for FastPoseNet."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn

from annolid.pose.model import FastPoseConfig, FastPoseNet
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.safe_torch_load import safe_torch_load

__all__ = [
    "SINGLE_OUTPUT_NAMES",
    "MULTI_OUTPUT_NAMES",
    "export_fastpose_onnx",
    "onnx_metadata_path_for",
]

SINGLE_OUTPUT_NAMES: Tuple[str, ...] = (
    "hm_logits",
    "coords_dsnt",
    "simcc_x",
    "simcc_y",
    "vis_logits",
)

MULTI_OUTPUT_NAMES: Tuple[str, ...] = (
    "center_logits",
    "center_offsets",
    "center_kp_vis",
    "kp_logits",
    "kp_offsets",
)


def onnx_metadata_path_for(onnx_path: str | Path) -> Path:
    p = Path(onnx_path)
    return p.with_suffix(".fastpose.json")


class _FastPoseOnnxWrapper(nn.Module):
    """Wraps FastPoseNet dict outputs into deterministic tensor tuples for ONNX."""

    def __init__(self, model: FastPoseNet, output_names: Tuple[str, ...]) -> None:
        super().__init__()
        self.model = model
        self.output_names = output_names

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        out: Dict[str, torch.Tensor] = self.model(x)
        return tuple(out[name] for name in self.output_names)


def export_fastpose_onnx(
    checkpoint_path: str | Path,
    onnx_path: str | Path,
    *,
    opset: int = 17,
    dynamic_batch: bool = True,
) -> Path:
    """Fuse RepConv + Conv+BN blocks and export a standalone ONNX FastPose model."""
    ckpt_path = Path(checkpoint_path).expanduser().resolve()
    out_path = Path(onnx_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = safe_torch_load(ckpt_path, map_location="cpu")
    if (
        not isinstance(payload, dict)
        or "config" not in payload
        or "model_state" not in payload
    ):
        raise ValueError(f"Not a valid FastPose checkpoint: {ckpt_path}")

    cfg = FastPoseConfig.from_dict(payload["config"])
    model = FastPoseNet(cfg)
    model.load_state_dict(payload["model_state"])
    model.fuse_for_inference()

    output_names = SINGLE_OUTPUT_NAMES if cfg.mode == "single" else MULTI_OUTPUT_NAMES
    wrapper = _FastPoseOnnxWrapper(model, output_names).eval()

    h_in, w_in = cfg.input_size
    dummy = torch.zeros((1, cfg.in_channels, h_in, w_in), dtype=torch.float32)

    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {"image": {0: "batch"}}
        for name in output_names:
            dynamic_axes[name] = {0: "batch"}

    with torch.inference_mode():
        export_kwargs = dict(
            input_names=["image"],
            output_names=list(output_names),
            opset_version=int(opset),
            do_constant_folding=True,
            dynamic_axes=dynamic_axes,
        )
        try:
            torch.onnx.export(
                wrapper, dummy, str(out_path), dynamo=False, **export_kwargs
            )
        except TypeError:
            torch.onnx.export(wrapper, dummy, str(out_path), **export_kwargs)

    meta = {
        "format": "annolid_fastpose_onnx_v1",
        "config": cfg.to_dict(),
        "schema": payload.get("schema") or {},
        "output_names": list(output_names),
        "opset": int(opset),
    }
    atomic_write_json(onnx_metadata_path_for(out_path), meta, indent=2)
    return out_path
