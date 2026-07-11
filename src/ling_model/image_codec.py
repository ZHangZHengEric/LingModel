"""Continuous (default) and optional discrete VQ codecs for image/audio.

Image path: conv patch-embed on native-resolution pixels (pad-only, no shrink)
plus residual grid blocks. Patch pixel size comes from ``image_patch_size``.
Geometry follows each image's H×W; ``max_side`` only sets a default token budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class CodecOutput:
    """Continuous latents are always present; codes only when VQ is enabled."""

    latents: torch.Tensor  # [B, N, D] continuous
    recon: Optional[torch.Tensor] = None
    codes: Optional[torch.LongTensor] = None  # [B, N, Q] if VQ
    quantized: Optional[torch.Tensor] = None  # VQ latents if used
    commitment_loss: Optional[torch.Tensor] = None

    @property
    def embedding(self) -> torch.Tensor:
        """Embedding fed to the backbone (continuous, or quantized if VQ)."""
        if self.quantized is not None:
            return self.quantized
        return self.latents


class VectorQuantizer(nn.Module):
    def __init__(self, dim: int, codebook_size: int, commitment_weight: float = 0.25) -> None:
        super().__init__()
        self.codebook = nn.Embedding(codebook_size, dim)
        self.codebook.weight.data.uniform_(-1.0 / codebook_size, 1.0 / codebook_size)
        self.commitment_weight = commitment_weight

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = x.reshape(-1, x.shape[-1])
        distances = (
            flat.pow(2).sum(1, keepdim=True)
            - 2 * flat @ self.codebook.weight.t()
            + self.codebook.weight.pow(2).sum(1)
        )
        indices = distances.argmin(dim=1)
        quantized = self.codebook(indices).view_as(x)
        commit = F.mse_loss(x.detach(), quantized) + self.commitment_weight * F.mse_loss(
            x, quantized.detach()
        )
        quantized = x + (quantized - x).detach()
        return quantized, indices.view(*x.shape[:-1]), commit


class ResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        dim: int,
        codebook_size: int,
        num_quantizers: int = 3,
        commitment_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [VectorQuantizer(dim, codebook_size, commitment_weight) for _ in range(num_quantizers)]
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = x
        quantized_sum = torch.zeros_like(x)
        codes: List[torch.Tensor] = []
        loss = x.new_zeros(())
        for layer in self.layers:
            quantized, indices, commit = layer(residual)
            residual = residual - quantized
            quantized_sum = quantized_sum + quantized
            codes.append(indices)
            loss = loss + commit
        stacked = torch.stack(codes, dim=-1)
        return quantized_sum, stacked, loss / max(len(self.layers), 1)

    def embed_codes(self, codes: torch.LongTensor) -> torch.Tensor:
        out = None
        for i, layer in enumerate(self.layers):
            q = layer.codebook(codes[..., i])
            out = q if out is None else out + q
        return out


class _ResBlock2d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(min(8, channels), channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(min(8, channels), channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class LingImageCodec(nn.Module):
    """Conv patch-embed codec: patchify native pixels (no global downsample).

    ``patch_size`` is the pixel edge of each patch. Encode accepts any H×W and
    only **pads** up to a multiple of ``patch_size``. ``max_side`` sets the
    default ``num_tokens`` budget for generation when H/W are not specified.
    """

    def __init__(
        self,
        codebook_size: int = 8192,
        num_quantizers: int = 3,
        latent_dim: int = 256,
        patch_size: int = 8,
        max_side: int = 0,
        use_vq: bool = False,
        num_res_blocks: int = 2,
        max_slots: int = 10000,
        # Legacy alias
        image_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if image_size is not None and max_side == 0:
            max_side = int(image_size)
        if patch_size <= 0:
            raise ValueError("patch_size must be positive")
        if max_side < 0:
            raise ValueError("max_side must be >= 0")
        if max_side > 0 and max_side % patch_size != 0:
            raise ValueError(f"max_side ({max_side}) must be divisible by patch_size ({patch_size})")
        self.patch_size = patch_size
        self.max_side = max_side
        self.max_slots = max(1, int(max_slots))
        self.image_size = max_side  # compat
        self.latent_dim = latent_dim
        self.num_quantizers = num_quantizers
        self.use_vq = use_vq
        if max_side > 0:
            grid = max(1, max_side // patch_size)
        else:
            import math

            grid = max(1, int(math.sqrt(self.max_slots)))
        self.num_tokens = min(grid * grid, self.max_slots)
        self.grid = grid
        self.grid_h = grid
        self.grid_w = grid

        self.patch_embed = nn.Conv2d(3, latent_dim, kernel_size=patch_size, stride=patch_size)
        self.enc_blocks = nn.Sequential(*[_ResBlock2d(latent_dim) for _ in range(num_res_blocks)])
        self.quantizer = (
            ResidualVectorQuantizer(latent_dim, codebook_size, num_quantizers) if use_vq else None
        )
        self.dec_blocks = nn.Sequential(*[_ResBlock2d(latent_dim) for _ in range(num_res_blocks)])
        self.patch_unembed = nn.ConvTranspose2d(
            latent_dim, 3, kernel_size=patch_size, stride=patch_size
        )

    def _prepare_images(self, images: torch.Tensor) -> torch.Tensor:
        """Pad H/W up to multiples of patch_size. Never downsample."""
        _, _, h, w = images.shape
        ph = self.patch_size
        th = ((h + ph - 1) // ph) * ph
        tw = ((w + ph - 1) // ph) * ph
        if th != h or tw != w:
            images = F.pad(images, (0, tw - w, 0, th - h), mode="replicate")
        return images

    def _to_tokens(self, feat: torch.Tensor) -> torch.Tensor:
        # [B, D, Gh, Gw] -> [B, Gh*Gw, D] (supports non-square)
        b, d, gh, gw = feat.shape
        self.grid_h = int(gh)
        self.grid_w = int(gw)
        self.grid = max(gh, gw)
        return feat.reshape(b, d, gh * gw).transpose(1, 2).contiguous()

    def _to_grid(
        self,
        tokens: torch.Tensor,
        grid_h: Optional[int] = None,
        grid_w: Optional[int] = None,
    ) -> torch.Tensor:
        # [B, N, D] -> [B, D, Gh, Gw]
        b, n, d = tokens.shape
        gh = grid_h if grid_h is not None else getattr(self, "grid_h", None)
        gw = grid_w if grid_w is not None else getattr(self, "grid_w", None)
        if gh is None or gw is None or gh * gw != n:
            g = int(round(n**0.5))
            if g * g != n:
                raise ValueError(
                    f"latent token count {n} is not a square grid and grid_h/grid_w unset "
                    f"(got grid_h={gh}, grid_w={gw})"
                )
            gh = gw = g
        self.grid_h, self.grid_w, self.grid = int(gh), int(gw), max(int(gh), int(gw))
        return tokens.transpose(1, 2).contiguous().view(b, d, gh, gw)

    def encode(self, images: torch.Tensor, decode: bool = True) -> CodecOutput:
        images = self._prepare_images(images)
        feat = self.enc_blocks(self.patch_embed(images))
        latents = self._to_tokens(feat)
        codes = None
        quantized = None
        commit = None
        decode_in = latents
        if self.quantizer is not None:
            quantized, codes, commit = self.quantizer(latents)
            decode_in = quantized
        recon = None
        if decode:
            recon = torch.tanh(
                self.patch_unembed(
                    self.dec_blocks(self._to_grid(decode_in, self.grid_h, self.grid_w))
                )
            )
        return CodecOutput(
            latents=latents,
            recon=recon,
            codes=codes,
            quantized=quantized,
            commitment_loss=commit,
        )

    def decode_latents(
        self,
        latents: torch.Tensor,
        height: Optional[int] = None,
        width: Optional[int] = None,
        grid_h: Optional[int] = None,
        grid_w: Optional[int] = None,
    ) -> torch.Tensor:
        """Decode continuous (or quantized) latents to pixels in [-1, 1]."""
        if height is not None and width is not None:
            grid_h = height // self.patch_size
            grid_w = width // self.patch_size
        recon = torch.tanh(
            self.patch_unembed(self.dec_blocks(self._to_grid(latents, grid_h, grid_w)))
        )
        if height is not None and width is not None:
            recon = recon[..., :height, :width]
        return recon

    def decode_codes(
        self, codes: torch.LongTensor, height: Optional[int] = None, width: Optional[int] = None
    ) -> torch.Tensor:
        if self.quantizer is None:
            raise RuntimeError("decode_codes requires use_vq=True")
        return self.decode_latents(self.quantizer.embed_codes(codes), height, width)

    def forward(self, images: torch.Tensor) -> CodecOutput:
        return self.encode(images, decode=True)


class LingAudioCodec(nn.Module):
    """Frame-level continuous codec with a slightly deeper residual MLP."""

    def __init__(
        self,
        codebook_size: int = 4096,
        num_quantizers: int = 2,
        latent_dim: int = 256,
        frame_dim: int = 80,
        use_vq: bool = False,
        hidden_mult: int = 2,
    ) -> None:
        super().__init__()
        self.frame_dim = frame_dim
        self.latent_dim = latent_dim
        self.num_quantizers = num_quantizers
        self.use_vq = use_vq
        hidden = latent_dim * hidden_mult
        self.encoder = nn.Sequential(
            nn.Linear(frame_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.quantizer = (
            ResidualVectorQuantizer(latent_dim, codebook_size, num_quantizers) if use_vq else None
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, frame_dim),
        )

    def encode(self, frames: torch.Tensor, decode: bool = True) -> CodecOutput:
        # frames: [B, T, D]
        latents = self.encoder(frames)
        codes = None
        quantized = None
        commit = None
        decode_in = latents
        if self.quantizer is not None:
            quantized, codes, commit = self.quantizer(latents)
            decode_in = quantized
        recon = self.decoder(decode_in) if decode else None
        return CodecOutput(
            latents=latents,
            recon=recon,
            codes=codes,
            quantized=quantized,
            commitment_loss=commit,
        )

    def decode_latents(self, latents: torch.Tensor, **_: object) -> torch.Tensor:
        return self.decoder(latents)

    def decode_codes(self, codes: torch.LongTensor, **_: object) -> torch.Tensor:
        if self.quantizer is None:
            raise RuntimeError("decode_codes requires use_vq=True")
        return self.decode_latents(self.quantizer.embed_codes(codes))

    def forward(self, frames: torch.Tensor) -> CodecOutput:
        return self.encode(frames, decode=True)
