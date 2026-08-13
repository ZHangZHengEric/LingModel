"""Dependency-light reconstruction and generation metrics."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def psnr(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = F.mse_loss(prediction.float(), target.float())
    return 10.0 * torch.log10(prediction.new_tensor(4.0).float() / mse.clamp_min(1e-12))


def ssim(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Global RGB SSIM in [-1, 1] space, averaged over batch and channels."""
    x, y = prediction.float(), target.float()
    dims = (-2, -1)
    mu_x, mu_y = x.mean(dims), y.mean(dims)
    var_x = ((x - mu_x[..., None, None]) ** 2).mean(dims)
    var_y = ((y - mu_y[..., None, None]) ** 2).mean(dims)
    covariance = (
        (x - mu_x[..., None, None]) * (y - mu_y[..., None, None])
    ).mean(dims)
    c1, c2 = 0.01**2 * 4, 0.03**2 * 4
    score = ((2 * mu_x * mu_y + c1) * (2 * covariance + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (var_x + var_y + c2)
    )
    return score.mean()


class RunningMean:
    def __init__(self):
        self.total = 0.0
        self.count = 0

    def update(self, value: float, count: int = 1) -> None:
        self.total += value * count
        self.count += count

    @property
    def value(self) -> float:
        return self.total / max(1, self.count)
