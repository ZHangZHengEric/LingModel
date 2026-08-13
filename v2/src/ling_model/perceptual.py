"""Reconstruction / perceptual helpers for continuous codecs.

Pixel L1 + multi-scale + Sobel, plus optional VGG-based LPIPS when torchvision
is available. LPIPS raises the decode quality ceiling beyond pixel losses alone.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


def _sobel_xy(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """x: [B, C, H, W] in roughly [-1, 1]."""
    gray = x.mean(dim=1, keepdim=True)
    kx = gray.new_tensor([[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]).view(1, 1, 3, 3)
    ky = gray.new_tensor([[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    return gx, gy


class LingLPIPS(nn.Module):
    """VGG16 feature-distance LPIPS (Zhang et al. style, unit-normalized layers).

    Requires torchvision + ImageNet weights. If unavailable, ``forward`` returns 0
    and ``available`` is False so training still runs on L1/MS/grad only.
    """

    _IMAGENET_MEAN = (0.485, 0.456, 0.406)
    _IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(self) -> None:
        super().__init__()
        self.available = False
        self._slices: Optional[nn.ModuleList] = None
        self._tried = False
        self.register_buffer(
            "_mean", torch.tensor(self._IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "_std", torch.tensor(self._IMAGENET_STD).view(1, 3, 1, 1), persistent=False
        )

    def _ensure_loaded(self) -> bool:
        if self._tried:
            return self.available
        self._tried = True
        try:
            from torchvision.models import VGG16_Weights, vgg16
        except Exception:
            return False
        try:
            vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        except Exception:
            try:
                vgg = vgg16(weights="IMAGENET1K_V1").features  # type: ignore[arg-type]
            except Exception:
                return False
        cutpoints = [3, 8, 15, 22, 29]
        slices: list[nn.Sequential] = []
        prev = 0
        for cut in cutpoints:
            slices.append(nn.Sequential(*[vgg[i] for i in range(prev, cut + 1)]))
            prev = cut + 1
        self._slices = nn.ModuleList(slices)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        self.available = True
        return True

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        x = (x.clamp(-1, 1) + 1.0) * 0.5
        return (x - self._mean) / self._std

    def _features(self, x: torch.Tensor) -> list[torch.Tensor]:
        assert self._slices is not None
        h = self._preprocess(x)
        out: list[torch.Tensor] = []
        for layer in self._slices:
            h = layer(h)
            out.append(F.normalize(h, dim=1))
        return out

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self._ensure_loaded() or self._slices is None:
            return pred.new_zeros(())
        if next(self._slices.parameters()).device != pred.device:
            self.to(pred.device)
        if pred.shape[-2:] != target.shape[-2:]:
            target = F.interpolate(
                target, size=pred.shape[-2:], mode="bilinear", align_corners=False
            )
        if pred.shape[-1] < 32 or pred.shape[-2] < 32:
            size = (max(32, pred.shape[-2]), max(32, pred.shape[-1]))
            pred = F.interpolate(pred, size=size, mode="bilinear", align_corners=False)
            target = F.interpolate(target, size=size, mode="bilinear", align_corners=False)
        # Frozen VGG: grads still flow into ``pred`` (codec decoder).
        fp = self._features(pred)
        with torch.no_grad():
            ft = self._features(target)
        loss = pred.new_zeros(())
        for p, t in zip(fp, ft):
            loss = loss + (p - t).pow(2).mean()
        return loss / max(len(fp), 1)


def image_reconstruction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    perc_weight: float = 0.1,
    grad_weight: float = 0.05,
    lpips_weight: float = 0.0,
    lpips_fn: Optional[nn.Module] = None,
) -> Tuple[torch.Tensor, dict]:
    """Pixel + multi-scale + gradient + optional LPIPS. Returns (total, breakdown)."""
    l1 = F.l1_loss(pred, target)
    ms = pred.new_zeros(())
    for s in (2, 4):
        if pred.shape[-1] >= s and pred.shape[-2] >= s:
            ms = ms + F.l1_loss(F.avg_pool2d(pred, s), F.avg_pool2d(target, s))
    gx_p, gy_p = _sobel_xy(pred)
    gx_t, gy_t = _sobel_xy(target)
    grad = F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t)
    lpips_val = pred.new_zeros(())
    if lpips_weight and lpips_fn is not None:
        lpips_val = lpips_fn(pred, target)
    total = (
        l1
        + float(perc_weight) * ms
        + float(grad_weight) * grad
        + float(lpips_weight) * lpips_val
    )
    return total, {
        "l1": float(l1.detach()),
        "ms": float(ms.detach()),
        "grad": float(grad.detach()),
        "lpips": float(lpips_val.detach()) if torch.is_tensor(lpips_val) else float(lpips_val),
    }


def audio_reconstruction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    scales: Tuple[int, ...] = (2, 4, 8),
) -> torch.Tensor:
    """Multi-scale L1 on audio frames [B, T, D]."""
    loss = F.l1_loss(pred, target)
    x = pred.transpose(1, 2)  # [B, D, T]
    y = target.transpose(1, 2)
    for s in scales:
        if x.shape[-1] >= s:
            loss = loss + F.l1_loss(
                F.avg_pool1d(x, s, ceil_mode=True), F.avg_pool1d(y, s, ceil_mode=True)
            )
    return loss
