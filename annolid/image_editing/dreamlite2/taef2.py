# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Loader for the Tiny AutoEncoder for Flux.2 (TAEF2) used by DreamLite2."""

from __future__ import annotations

import os
from typing import Any

import safetensors.torch as stt
import torch
import torch.nn as nn

from annolid.utils.safe_torch_load import safe_torch_load

from .taesd import TAESD


def _convert_diffusers_sd_to_taesd(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Remap Diffusers AutoencoderTiny state_dict keys to TAESD Sequential keys."""
    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        encdec, _layers, index, *suffix = k.split(".")
        offset = 1 if encdec == "decoder" else 0
        out[".".join([encdec, str(int(index) + offset), *suffix])] = v
    return out


class _DotDict(dict):
    """Lightweight dict supporting attribute access."""

    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class TAEF2Wrapper(nn.Module):
    """Diffusers-compatible wrapper around madebyollin's TAEF2."""

    def __init__(
        self,
        model_path: str | None = None,
        scaling_factor: float = 1.137,
        shift_factor: float = 0.0,
        latent_channels: int = 32,
    ) -> None:
        super().__init__()
        self.taesd = TAESD(
            encoder_path=None,
            decoder_path=None,
            latent_channels=latent_channels,
            arch_variant="flux_2",
        )
        if model_path is not None:
            self._load_weights(model_path)

        self.config = _DotDict(
            scaling_factor=float(scaling_factor),
            shift_factor=float(shift_factor),
            latent_channels=int(latent_channels),
        )

    def _load_weights(self, model_path: str) -> None:
        """Load TAEF2 weights from a directory, ``*.safetensors``, or ``*.pth`` file."""
        if os.path.isdir(model_path):
            encoder_path = os.path.join(model_path, "taef2_encoder.pth")
            decoder_path = os.path.join(model_path, "taef2_decoder.pth")
            if not os.path.exists(encoder_path):
                for fname in os.listdir(model_path):
                    fl = fname.lower()
                    if "encoder" in fl and fl.endswith(".pth"):
                        encoder_path = os.path.join(model_path, fname)
                    if "decoder" in fl and fl.endswith(".pth"):
                        decoder_path = os.path.join(model_path, fname)
            self.taesd.encoder.load_state_dict(
                safe_torch_load(encoder_path, map_location="cpu")
            )
            self.taesd.decoder.load_state_dict(
                safe_torch_load(decoder_path, map_location="cpu")
            )
            return

        if model_path.endswith(".safetensors"):
            self.taesd.load_state_dict(
                _convert_diffusers_sd_to_taesd(stt.load_file(model_path))
            )
            return

        if model_path.endswith(".pth"):
            self.taesd.load_state_dict(safe_torch_load(model_path, map_location="cpu"))
            return

        raise ValueError(
            f"TAEF2: unrecognized weight path {model_path!r}. "
            "Expected a directory containing taef2_encoder.pth + taef2_decoder.pth, "
            "a *.safetensors file, or a *.pth file."
        )

    @property
    def dtype(self) -> torch.dtype:
        return next(self.taesd.parameters()).dtype

    def encode(self, x: torch.Tensor) -> Any:
        """Encode pixel tensor in ``[-1, 1]`` -> latent ``[B, 32, H/8, W/8]``."""
        x_in = x.to(self.dtype).mul(0.5).add(0.5)
        latent = self.taesd.encoder(x_in).to(x.dtype)
        return _DotDict(latent=latent)

    def decode(self, z: torch.Tensor, return_dict: bool = True) -> Any:
        """Decode latent -> pixel tensor in ``[-1, 1]`` (clamped)."""
        out = (
            self.taesd.decoder(z.to(self.dtype)).mul(2).sub(1).clamp(-1, 1).to(z.dtype)
        )
        if return_dict:
            return _DotDict(sample=out)
        return (out,)


def load_taef2(
    model_path: str,
    scaling_factor: float = 1.137,
    shift_factor: float = 0.0,
    latent_channels: int = 32,
) -> TAEF2Wrapper:
    """Build a TAEF2 VAE adapter loaded from ``model_path``."""
    return TAEF2Wrapper(
        model_path=model_path,
        scaling_factor=scaling_factor,
        shift_factor=shift_factor,
        latent_channels=latent_channels,
    )
