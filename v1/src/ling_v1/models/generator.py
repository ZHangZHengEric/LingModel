"""One-network-evaluation stochastic visual latent generator."""

from __future__ import annotations

import math

import torch
from torch import nn

from ..config import GeneratorConfig
from .blocks import DepthwiseResidualBlock


def sinusoidal_2d(height: int, width: int, channels: int, device, dtype) -> torch.Tensor:
    if channels % 4:
        raise ValueError("2D sinusoidal position channels must be divisible by 4")
    quarter = channels // 4
    frequencies = torch.exp(
        torch.arange(quarter, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / max(1, quarter - 1))
    )
    rows = torch.arange(height, device=device, dtype=torch.float32)[:, None] * frequencies[None]
    cols = torch.arange(width, device=device, dtype=torch.float32)[:, None] * frequencies[None]
    row = torch.cat([rows.sin(), rows.cos()], dim=-1)[:, None, :].expand(height, width, -1)
    col = torch.cat([cols.sin(), cols.cos()], dim=-1)[None, :, :].expand(height, width, -1)
    return torch.cat([row, col], dim=-1).permute(2, 0, 1).unsqueeze(0).to(dtype=dtype)


class OneStepVisualGenerator(nn.Module):
    """Maps all contextualized visual queries to a full VAE latent in one forward pass."""

    def __init__(self, config: GeneratorConfig, llm_hidden_size: int):
        super().__init__()
        if config.objective != "direct":
            raise ValueError(f"Unsupported one-step objective={config.objective!r}")
        self.config = config
        self.condition = nn.Linear(llm_hidden_size, config.hidden_size)
        self.noise = nn.Conv2d(config.noise_channels, config.hidden_size, 1)
        self.global_noise = nn.Linear(config.noise_channels, config.hidden_size)
        self.position = nn.Conv2d(config.hidden_size, config.hidden_size, 1)
        self.blocks = nn.Sequential(
            *(DepthwiseResidualBlock(config.hidden_size, 2, config.dropout) for _ in range(config.num_layers))
        )
        self.output = nn.Conv2d(config.hidden_size, config.latent_channels, 3, padding=1)

    def sample_noise(
        self,
        batch: int,
        height: int,
        width: int,
        *,
        device,
        dtype,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        patch = torch.randn(
            batch, self.config.noise_channels, height, width,
            device=device, dtype=dtype, generator=generator,
        )
        global_state = torch.randn(
            batch, self.config.noise_channels, device=device, dtype=dtype, generator=generator
        )
        return patch, global_state

    def forward(
        self,
        visual_states: torch.Tensor,
        grid_size: tuple[int, int],
        *,
        noise: tuple[torch.Tensor, torch.Tensor] | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        batch, tokens, _ = visual_states.shape
        height, width = grid_size
        if tokens != height * width:
            raise ValueError(f"Expected {height * width} visual states, got {tokens}")
        hidden = self.condition(visual_states).transpose(1, 2).reshape(
            batch, self.config.hidden_size, height, width
        )
        patch_noise, global_noise = noise or self.sample_noise(
            batch, height, width, device=hidden.device, dtype=hidden.dtype, generator=generator
        )
        position = sinusoidal_2d(
            height, width, self.config.hidden_size, hidden.device, hidden.dtype
        )
        hidden = hidden + self.noise(patch_noise) + self.global_noise(global_noise)[:, :, None, None]
        hidden = hidden + self.position(position)
        return self.output(self.blocks(hidden))
