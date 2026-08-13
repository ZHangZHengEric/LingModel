"""Small reusable image-model blocks."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def valid_groups(channels: int, requested: int) -> int:
    groups = min(channels, requested)
    while channels % groups:
        groups -= 1
    return groups


class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(valid_groups(in_channels, groups), in_channels, eps=1e-6)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(valid_groups(out_channels, groups), out_channels, eps=1e-6)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(F.silu(self.norm1(x)))
        hidden = self.conv2(self.dropout(F.silu(self.norm2(hidden))))
        return self.skip(x) + hidden


class SpatialMixer(nn.Module):
    """Linear-complexity gated spatial mixer for large latent grids."""

    def __init__(self, channels: int, groups: int):
        super().__init__()
        self.norm = nn.GroupNorm(valid_groups(channels, groups), channels, eps=1e-6)
        self.in_proj = nn.Conv2d(channels, channels * 2, 1)
        self.spatial = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.out = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = self.in_proj(self.norm(x)).chunk(2, dim=1)
        hidden = self.spatial(value) * F.silu(gate)
        return x + self.out(hidden)


class DepthwiseResidualBlock(nn.Module):
    """Linear-in-pixel residual block for the one-step generator."""

    def __init__(self, channels: int, expansion: int = 2, dropout: float = 0.0):
        super().__init__()
        expanded = channels * expansion
        self.norm = nn.GroupNorm(valid_groups(channels, 32), channels, eps=1e-6)
        self.in_proj = nn.Conv2d(channels, expanded * 2, 1)
        self.depthwise = nn.Conv2d(expanded, expanded, 3, padding=1, groups=expanded)
        self.out_proj = nn.Conv2d(expanded, channels, 1)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = self.in_proj(self.norm(x)).chunk(2, dim=1)
        hidden = self.depthwise(value) * F.silu(gate)
        return x + self.out_proj(self.dropout(hidden))
