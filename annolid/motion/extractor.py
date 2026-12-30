"""
RAFT: Recurrent All Pairs Field Transforms for Optical Flow
ECCV 2020
Zachary Teed and Jia Deng
https://github.com/princeton-vl/RAFT/blob/master/core/extractor.py
"""

import torch
import torch.nn as nn


def _make_norm_layer(
    norm_fn: str,
    num_channels: int,
    *,
    num_groups: int | None = None,
) -> nn.Module:
    if norm_fn == "group":
        groups = max(1, num_channels // 8) if num_groups is None else int(num_groups)
        return nn.GroupNorm(num_groups=groups, num_channels=num_channels)
    if norm_fn == "batch":
        return nn.BatchNorm2d(num_channels)
    if norm_fn == "instance":
        return nn.InstanceNorm2d(num_channels)
    if norm_fn == "none":
        return nn.Sequential()
    raise ValueError(f"Unsupported RAFT normalization mode: {norm_fn!r}")


class ResidualBlock(nn.Module):
    def __init__(self, in_planes, planes, norm_fn="group", stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, padding=1, stride=stride
        )
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)

        num_groups = planes // 8
        self.norm1 = _make_norm_layer(norm_fn, planes, num_groups=num_groups)
        self.norm2 = _make_norm_layer(norm_fn, planes, num_groups=num_groups)
        if stride != 1:
            self.norm3 = _make_norm_layer(norm_fn, planes, num_groups=num_groups)
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride),
                self.norm3,
            )
        else:
            self.downsample = None

    def forward(self, x):
        y = x
        y = self.relu(self.norm1(self.conv1(y)))
        y = self.relu(self.norm2(self.conv2(y)))

        if self.downsample is not None:
            x = self.downsample(x)

        return self.relu(x + y)


class BottleneckBlock(nn.Module):
    def __init__(self, in_planes, planes, norm_fn="group", stride=1):
        super().__init__()

        mid_planes = planes // 4
        self.conv1 = nn.Conv2d(in_planes, mid_planes, kernel_size=1, padding=0)
        self.conv2 = nn.Conv2d(
            mid_planes, mid_planes, kernel_size=3, padding=1, stride=stride
        )
        self.conv3 = nn.Conv2d(mid_planes, planes, kernel_size=1, padding=0)
        self.relu = nn.ReLU(inplace=True)

        num_groups = planes // 8
        self.norm1 = _make_norm_layer(norm_fn, mid_planes, num_groups=num_groups)
        self.norm2 = _make_norm_layer(norm_fn, mid_planes, num_groups=num_groups)
        self.norm3 = _make_norm_layer(norm_fn, planes, num_groups=num_groups)
        if stride != 1:
            self.norm4 = _make_norm_layer(norm_fn, planes, num_groups=num_groups)
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride),
                self.norm4,
            )
        else:
            self.downsample = None

    def forward(self, x):
        y = x
        y = self.relu(self.norm1(self.conv1(y)))
        y = self.relu(self.norm2(self.conv2(y)))
        y = self.relu(self.norm3(self.conv3(y)))

        if self.downsample is not None:
            x = self.downsample(x)

        return self.relu(x + y)


class _BaseRAFTFeatureEncoder(nn.Module):
    """Shared backbone scaffolding for RAFT `BasicEncoder` and `SmallEncoder`."""

    _block_cls: type[nn.Module]
    _stem_channels: int
    _stage_channels: tuple[int, int, int]

    def __init__(self, output_dim=128, norm_fn="batch", dropout=0.0):
        super().__init__()
        self.norm_fn = norm_fn

        stem_ch = self._stem_channels
        c1, c2, c3 = self._stage_channels
        self.norm1 = _make_norm_layer(self.norm_fn, stem_ch, num_groups=8)
        self.conv1 = nn.Conv2d(3, stem_ch, kernel_size=7, stride=2, padding=3)
        self.relu1 = nn.ReLU(inplace=True)

        self.in_planes = stem_ch
        self.layer1 = self._make_layer(c1, stride=1)
        self.layer2 = self._make_layer(c2, stride=2)
        self.layer3 = self._make_layer(c3, stride=2)

        # output convolution
        self.conv2 = nn.Conv2d(c3, output_dim, kernel_size=1)

        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0 else None
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _make_layer(self, dim, stride=1):
        layer1 = self._block_cls(self.in_planes, dim, self.norm_fn, stride=stride)
        layer2 = self._block_cls(dim, dim, self.norm_fn, stride=1)
        self.in_planes = dim
        return nn.Sequential(layer1, layer2)

    def forward(self, x):
        # if input is list, combine batch dimension
        is_list = isinstance(x, (tuple, list))
        split_sizes: list[int] = []
        if is_list:
            split_sizes = [int(t.shape[0]) for t in x]
            x = torch.cat(x, dim=0)

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu1(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.conv2(x)

        if self.training and self.dropout is not None:
            x = self.dropout(x)

        if is_list:
            x = torch.split(x, split_sizes, dim=0)

        return x


class BasicEncoder(_BaseRAFTFeatureEncoder):
    _block_cls = ResidualBlock
    _stem_channels = 64
    _stage_channels = (64, 96, 128)


class SmallEncoder(_BaseRAFTFeatureEncoder):
    _block_cls = BottleneckBlock
    _stem_channels = 32
    _stage_channels = (32, 64, 96)
