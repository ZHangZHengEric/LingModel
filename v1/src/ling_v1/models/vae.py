"""Asymmetric continuous f8 VAE with a deliberately heavier decoder."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from ..config import VAEConfig
from .blocks import ResBlock, SpatialMixer, valid_groups


@dataclass
class DiagonalGaussianPosterior:
    mean: torch.Tensor
    logvar: torch.Tensor
    original_size: tuple[int, int] | None = None
    padded_size: tuple[int, int] | None = None

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        std = torch.exp(0.5 * self.logvar)
        noise = torch.randn(
            std.shape, generator=generator, device=std.device, dtype=std.dtype
        )
        return self.mean + std * noise

    def mode(self) -> torch.Tensor:
        return self.mean

    def kl(self) -> torch.Tensor:
        return 0.5 * torch.mean(
            torch.exp(self.logvar.float()) + self.mean.float().square() - 1.0 - self.logvar.float()
        )


class Encoder(nn.Module):
    def __init__(self, config: VAEConfig):
        super().__init__()
        channels = [config.base_channels * m for m in config.encoder_multipliers]
        self.input_conv = nn.Conv2d(config.in_channels, channels[0], 3, padding=1)
        self.gradient_checkpointing = config.use_gradient_checkpointing
        self.levels = nn.ModuleList()
        current = channels[0]
        for level, target in enumerate(channels):
            blocks = nn.ModuleList()
            for _ in range(config.encoder_blocks_per_level):
                blocks.append(ResBlock(current, target, config.norm_groups))
                current = target
            downsample = (
                nn.Conv2d(current, current, 3, stride=2, padding=1)
                if level < len(channels) - 1
                else nn.Identity()
            )
            self.levels.append(nn.ModuleDict({"blocks": blocks, "downsample": downsample}))
        self.mid = nn.Sequential(
            ResBlock(current, current, config.norm_groups),
            SpatialMixer(current, config.norm_groups),
            ResBlock(current, current, config.norm_groups),
        )
        self.out_norm = nn.GroupNorm(valid_groups(current, config.norm_groups), current, eps=1e-6)
        self.out_conv = nn.Conv2d(current, config.latent_channels * 2, 3, padding=1)

    def forward(self, x: torch.Tensor) -> DiagonalGaussianPosterior:
        hidden = self.input_conv(x)
        for level in self.levels:
            for block in level["blocks"]:
                hidden = self._run(block, hidden)
            hidden = level["downsample"](hidden)
        hidden = self._run(self.mid, hidden)
        mean, logvar = self.out_conv(F.silu(self.out_norm(hidden))).chunk(2, dim=1)
        return DiagonalGaussianPosterior(mean, logvar.clamp(-30.0, 20.0))

    def _run(self, module: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training:
            return checkpoint(module, hidden, use_reentrant=False)
        return module(hidden)


class Decoder(nn.Module):
    def __init__(self, config: VAEConfig):
        super().__init__()
        channels = [config.base_channels * m for m in config.decoder_multipliers]
        current = channels[0]
        self.input_conv = nn.Conv2d(config.latent_channels, current, 3, padding=1)
        self.gradient_checkpointing = config.use_gradient_checkpointing
        self.mid = nn.Sequential(
            ResBlock(current, current, config.norm_groups),
            SpatialMixer(current, config.norm_groups),
            ResBlock(current, current, config.norm_groups),
        )
        self.levels = nn.ModuleList()
        for level, target in enumerate(channels):
            blocks = nn.ModuleList()
            for _ in range(config.decoder_blocks_per_level):
                blocks.append(ResBlock(current, target, config.norm_groups))
                current = target
            upsample = (
                nn.Sequential(nn.Upsample(scale_factor=2.0, mode="nearest"), nn.Conv2d(current, current, 3, padding=1))
                if level < len(channels) - 1
                else nn.Identity()
            )
            self.levels.append(nn.ModuleDict({"blocks": blocks, "upsample": upsample}))
        self.out_norm = nn.GroupNorm(valid_groups(current, config.norm_groups), current, eps=1e-6)
        self.out_conv = nn.Conv2d(current, config.in_channels, 3, padding=1)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        hidden = self._run(self.mid, self.input_conv(latent))
        for level in self.levels:
            for block in level["blocks"]:
                hidden = self._run(block, hidden)
            hidden = level["upsample"](hidden)
        return torch.tanh(self.out_conv(F.silu(self.out_norm(hidden))))

    def _run(self, module: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training:
            return checkpoint(module, hidden, use_reentrant=False)
        return module(hidden)


@dataclass
class VAEOutput(ModelOutput):
    loss: torch.Tensor | None = None
    reconstruction: torch.Tensor | None = None
    latent: torch.Tensor | None = None
    posterior: DiagonalGaussianPosterior | None = None
    pixel_loss: torch.Tensor | None = None
    kl_loss: torch.Tensor | None = None


class AsymmetricAutoencoderKL(PreTrainedModel):
    """Continuous asymmetric VAE using standard Transformers save/load artifacts."""

    config_class = VAEConfig
    base_model_prefix = "vae"
    main_input_name = "pixel_values"
    supports_gradient_checkpointing = True

    def __init__(self, config: VAEConfig):
        super().__init__(config)
        config.validate()
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)
        self.post_init()

    def _init_weights(self, _module: nn.Module) -> None:
        # PyTorch modules already use their intended initializers.
        return

    def _set_gradient_checkpointing(self, enable: bool = True, **_kwargs) -> None:
        self.encoder.gradient_checkpointing = enable
        self.decoder.gradient_checkpointing = enable

    def encode(self, images: torch.Tensor) -> DiagonalGaussianPosterior:
        height, width = images.shape[-2:]
        ratio = self.config.compression_ratio
        pad_h, pad_w = (-height) % ratio, (-width) % ratio
        padded = F.pad(images, (0, pad_w, 0, pad_h), mode="replicate") if pad_h or pad_w else images
        posterior = self.encoder(padded)
        posterior.original_size = (height, width)
        posterior.padded_size = padded.shape[-2:]
        return posterior

    def decode(
        self, latent: torch.Tensor, output_size: tuple[int, int] | None = None
    ) -> torch.Tensor:
        decoded = self.decoder(latent)
        if output_size is not None:
            decoded = decoded[..., : output_size[0], : output_size[1]]
        return decoded

    def forward(
        self,
        pixel_values: torch.Tensor | None = None,
        *,
        target_images: torch.Tensor | None = None,
        sample_posterior: bool | None = None,
        generator: torch.Generator | None = None,
        **_kwargs,
    ) -> VAEOutput:
        images = pixel_values if pixel_values is not None else target_images
        if images is None:
            raise ValueError("pixel_values or target_images is required")
        posterior = self.encode(images)
        do_sample = self.config.sample_posterior if sample_posterior is None else sample_posterior
        latent = posterior.sample(generator) if do_sample else posterior.mode()
        reconstruction = self.decode(latent, posterior.original_size)
        pixel = F.l1_loss(reconstruction.float(), images.float())
        kl = posterior.kl()
        total = self.config.pixel_weight * pixel + self.config.kl_weight * kl
        return VAEOutput(
            loss=total,
            reconstruction=reconstruction,
            latent=latent,
            posterior=posterior,
            pixel_loss=pixel,
            kl_loss=kl,
        )

    def loss(self, output: VAEOutput, target: torch.Tensor) -> dict[str, torch.Tensor]:
        if output.reconstruction is None or output.posterior is None:
            raise ValueError("VAEOutput is missing reconstruction or posterior")
        pixel = F.l1_loss(output.reconstruction.float(), target.float())
        kl = output.posterior.kl()
        total = self.config.pixel_weight * pixel + self.config.kl_weight * kl
        return {"loss": total, "pixel_loss": pixel, "kl_loss": kl}

    @property
    def compression_ratio(self) -> int:
        return self.config.compression_ratio
