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

"""Compatibility helpers for the DreamLite2 transformer model."""

from __future__ import annotations

from collections.abc import Callable
from types import MethodType
from typing import Any, TypeVar

from diffusers.models.normalization import RMSNorm as DiffusersRMSNorm
import torch

Forward = TypeVar("Forward", bound=Callable[..., Any])


def _device_aware_rms_norm_forward(
    rms_norm: DiffusersRMSNorm,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    if hidden_states.device.type != "cpu":
        return DiffusersRMSNorm.forward(rms_norm, hidden_states)

    input_dtype = hidden_states.dtype
    variance = hidden_states.float().pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + rms_norm.eps)

    if rms_norm.weight is not None:
        if rms_norm.weight.dtype in (torch.float16, torch.bfloat16):
            hidden_states = hidden_states.to(rms_norm.weight.dtype)
        hidden_states = hidden_states * rms_norm.weight
        if rms_norm.bias is not None:
            hidden_states = hidden_states + rms_norm.bias
    else:
        hidden_states = hidden_states.to(input_dtype)
    return hidden_states


class DeviceAwareRMSNorm(DiffusersRMSNorm):
    """Keep Diffusers accelerator RMSNorm while safely handling CPU tensors."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return _device_aware_rms_norm_forward(self, hidden_states)


def make_rms_norms_device_aware(module: torch.nn.Module) -> None:
    """Patch Diffusers-created RMSNorm children inside one model instance."""

    for child in module.modules():
        if isinstance(child, DiffusersRMSNorm) and not isinstance(
            child, DeviceAwareRMSNorm
        ):
            child.forward = MethodType(_device_aware_rms_norm_forward, child)


def apply_lora_scale(kwargs_name: str = "attention_kwargs"):
    """Inference-only no-op decorator preserving upstream forward signatures."""

    del kwargs_name

    def decorator(forward: Forward) -> Forward:
        return forward

    return decorator
