"""Lightweight ResNet-style CNN for DeepSORT ReID appearance embeddings.

Module attribute names (``conv``, ``layer1``–``layer4``, ``avgpool``,
``classifier``) are preserved verbatim to stay checkpoint-compatible with
existing ``ckpt.t7`` ReID weights.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["BasicBlock", "Net", "make_layers"]


class BasicBlock(nn.Module):
    """Two-layer residual convolution block with optional spatial/channel projection."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        is_downsample: bool = False,
    ) -> None:
        super().__init__()
        self.is_downsample = bool(is_downsample)
        stride = 2 if self.is_downsample else 1
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)

        if self.is_downsample:
            self.downsample = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=2, bias=False),
                nn.BatchNorm2d(c_out),
            )
        elif c_in != c_out:
            self.downsample = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=1, bias=False),
                nn.BatchNorm2d(c_out),
            )
            self.is_downsample = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))
        if self.is_downsample:
            x = self.downsample(x)
        return F.relu(x.add(y), inplace=True)


def make_layers(
    c_in: int,
    c_out: int,
    repeat_times: int,
    is_downsample: bool = False,
) -> nn.Sequential:
    """Stack ``repeat_times`` residual blocks with downsampling on the first block."""
    blocks = [
        BasicBlock(c_in, c_out, is_downsample=is_downsample)
        if i == 0
        else BasicBlock(c_out, c_out)
        for i in range(repeat_times)
    ]
    return nn.Sequential(*blocks)


class Net(nn.Module):
    """Appearance ReID network producing 512-D L2-normalized embeddings (``reid=True``)."""

    def __init__(self, num_classes: int = 751, reid: bool = False) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, padding=1),
        )
        self.layer1 = make_layers(64, 64, 2, False)
        self.layer2 = make_layers(64, 128, 2, True)
        self.layer3 = make_layers(128, 256, 2, True)
        self.layer4 = make_layers(256, 512, 2, True)
        self.avgpool = nn.AvgPool2d((8, 4), 1)
        self.reid = bool(reid)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        if self.reid:
            norm = x.norm(p=2, dim=1, keepdim=True).clamp(min=1e-12)
            return x.div(norm)
        return self.classifier(x)
