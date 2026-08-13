"""VAE reconstruction objectives."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class VGGPerceptualLoss(nn.Module):
    """Frozen ImageNet VGG feature loss; fails loudly if torchvision is unavailable."""

    def __init__(self):
        super().__init__()
        try:
            from torchvision.models import VGG16_Weights, vgg16
        except ImportError as error:
            raise RuntimeError(
                "vae.perceptual_weight > 0 requires `pip install -e '.[perceptual]'`"
            ) from error
        features = vgg16(weights=VGG16_Weights.DEFAULT).features
        cutoffs = (4, 9, 16, 23)
        start = 0
        blocks = []
        for stop in cutoffs:
            blocks.append(nn.Sequential(*features[start:stop]))
            start = stop
        self.blocks = nn.ModuleList(blocks).eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prediction = ((prediction.float() + 1.0) * 0.5 - self.mean) / self.std
        target = ((target.float() + 1.0) * 0.5 - self.mean) / self.std
        loss = prediction.new_zeros(())
        for block in self.blocks:
            prediction = block(prediction)
            target = block(target)
            loss = loss + F.l1_loss(prediction, target)
        return loss / len(self.blocks)


class PatchDiscriminator(nn.Module):
    """Spectral-normalized PatchGAN discriminator for VAE detail recovery."""

    def __init__(self, in_channels: int = 3, base_channels: int = 64, levels: int = 4):
        super().__init__()
        layers: list[nn.Module] = [
            nn.utils.spectral_norm(nn.Conv2d(in_channels, base_channels, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        current = base_channels
        for level in range(1, levels):
            target = min(base_channels * 2**level, 512)
            layers.extend(
                [
                    nn.utils.spectral_norm(nn.Conv2d(current, target, 4, 2, 1)),
                    nn.GroupNorm(min(32, target), target),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
            current = target
        layers.append(nn.utils.spectral_norm(nn.Conv2d(current, 1, 3, 1, 1)))
        self.network = nn.Sequential(*layers)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)

    def discriminator_loss(self, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
        return 0.5 * (
            F.relu(1.0 - self(real.float())).mean()
            + F.relu(1.0 + self(fake.detach().float())).mean()
        )

    def generator_loss(self, fake: torch.Tensor) -> torch.Tensor:
        return -self(fake.float()).mean()
