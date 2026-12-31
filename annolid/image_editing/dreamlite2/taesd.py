# Copyright (c) 2023 Ollin Boer Bohan
# Modifications Copyright (c) 2026 ByteDance Ltd. and/or its affiliates.
#
# SPDX-License-Identifier: MIT
#
# Derived from https://github.com/madebyollin/taesd
# Modified for DreamLite2 and hardened for Annolid safe checkpoint loading.

"""Tiny AutoEncoder for Stable Diffusion / Flux.2 (TAESD / TAEF2)."""

from __future__ import annotations

import torch
import torch.nn as nn

from annolid.utils.safe_torch_load import safe_torch_load


def conv(n_in: int, n_out: int, **kwargs) -> nn.Conv2d:
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)


class Clamp(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x / 3) * 3


class Block(nn.Module):
    def __init__(self, n_in: int, n_out: int, use_midblock_gn: bool = False) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            conv(n_in, n_out),
            nn.ReLU(),
            conv(n_out, n_out),
            nn.ReLU(),
            conv(n_out, n_out),
        )
        self.skip = (
            nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        )
        self.fuse = nn.ReLU()
        self.pool = None
        if use_midblock_gn:
            n_gn = n_in * 4
            self.pool = nn.Sequential(
                nn.Conv2d(n_in, n_gn, 1, bias=False),
                nn.GroupNorm(4, n_gn),
                nn.ReLU(inplace=True),
                nn.Conv2d(n_gn, n_in, 1, bias=False),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pool is not None:
            x = x + self.pool(x)
        return self.fuse(self.conv(x) + self.skip(x))


def Encoder(latent_channels: int = 4, use_midblock_gn: bool = False) -> nn.Sequential:
    mb_kw = {"use_midblock_gn": use_midblock_gn}
    return nn.Sequential(
        conv(3, 64),
        Block(64, 64),
        conv(64, 64, stride=2, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        conv(64, 64, stride=2, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        conv(64, 64, stride=2, bias=False),
        Block(64, 64, **mb_kw),
        Block(64, 64, **mb_kw),
        Block(64, 64, **mb_kw),
        conv(64, latent_channels),
    )


def Decoder(latent_channels: int = 4, use_midblock_gn: bool = False) -> nn.Sequential:
    mb_kw = {"use_midblock_gn": use_midblock_gn}
    return nn.Sequential(
        Clamp(),
        conv(latent_channels, 64),
        nn.ReLU(),
        Block(64, 64, **mb_kw),
        Block(64, 64, **mb_kw),
        Block(64, 64, **mb_kw),
        nn.Upsample(scale_factor=2),
        conv(64, 64, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        nn.Upsample(scale_factor=2),
        conv(64, 64, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        nn.Upsample(scale_factor=2),
        conv(64, 64, bias=False),
        Block(64, 64),
        conv(64, 3),
    )


def F32Encoder(latent_channels: int = 32) -> nn.Sequential:
    """Encoder variant with 32x spatial downscaling instead of 8x."""
    return nn.Sequential(
        conv(3, 32, stride=2),
        nn.ReLU(inplace=True),
        conv(32, 64, stride=2),
        nn.ReLU(inplace=True),
        Block(64, 64),
        conv(64, 64, stride=2, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        conv(64, 64, stride=2, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        conv(64, 64, stride=2, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        conv(64, latent_channels),
    )


def F32Decoder(latent_channels: int = 32) -> nn.Sequential:
    """Decoder variant with 32x spatial upscaling instead of 8x."""
    return nn.Sequential(
        Clamp(),
        conv(latent_channels, 256),
        nn.ReLU(),
        Block(256, 256),
        Block(256, 256),
        Block(256, 256),
        nn.Upsample(scale_factor=2),
        conv(256, 128, bias=False),
        Block(128, 128),
        Block(128, 128),
        Block(128, 128),
        nn.Upsample(scale_factor=2),
        conv(128, 64, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        nn.Upsample(scale_factor=2),
        conv(64, 64, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        nn.Upsample(scale_factor=2),
        conv(64, 64, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        nn.Upsample(scale_factor=2),
        conv(64, 64, bias=False),
        Block(64, 64),
        conv(64, 3),
    )


class TAESD(nn.Module):
    latent_magnitude = 3
    latent_shift = 0.5

    def __init__(
        self,
        encoder_path: str | None = "taesd_encoder.pth",
        decoder_path: str | None = "taesd_decoder.pth",
        latent_channels: int | None = None,
        arch_variant: str | None = None,
    ) -> None:
        super().__init__()
        if latent_channels is None:
            latent_channels, arch_variant = self.guess_latent_channels_and_arch(
                str(encoder_path)
            )
        self.encoder = Encoder(
            latent_channels, use_midblock_gn=(arch_variant in ["flux_2"])
        )
        self.decoder = Decoder(
            latent_channels, use_midblock_gn=(arch_variant in ["flux_2"])
        )
        if arch_variant == "f32":
            self.encoder = F32Encoder(latent_channels)
            self.decoder = F32Decoder(latent_channels)
        if encoder_path is not None:
            self.encoder.load_state_dict(
                safe_torch_load(encoder_path, map_location="cpu")
            )
        if decoder_path is not None:
            self.decoder.load_state_dict(
                safe_torch_load(decoder_path, map_location="cpu")
            )

    def guess_latent_channels(self, encoder_path: str) -> int:
        return self.guess_latent_channels_and_arch(encoder_path)[0]

    def guess_latent_channels_and_arch(
        self, encoder_path: str
    ) -> tuple[int, str | None]:
        if "taef1" in encoder_path:
            return 16, None
        if "taef2" in encoder_path:
            return 32, "flux_2"
        if "taesd3" in encoder_path:
            return 16, None
        if "taesana" in encoder_path:
            return 32, "f32"
        return 4, None

    @staticmethod
    def scale_latents(x: torch.Tensor) -> torch.Tensor:
        return x.div(2 * TAESD.latent_magnitude).add(TAESD.latent_shift).clamp(0, 1)

    @staticmethod
    def unscale_latents(x: torch.Tensor) -> torch.Tensor:
        return x.sub(TAESD.latent_shift).mul(2 * TAESD.latent_magnitude)
