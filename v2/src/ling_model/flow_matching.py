"""Conditional Rectified Flow with a lightweight spatial DiT velocity net.

Speed-first defaults: few DiT layers, optional CFG (off at cfg_scale=1.0).
"""

from __future__ import annotations

import math
from typing import Optional, Union

import torch
from torch import nn
from torch.nn import functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding for t in [0, 1]. t: [..., 1] or [...]."""
    if t.dim() == 0:
        t = t.view(1)
    t = t.float()
    if t.shape[-1] != 1:
        t = t.unsqueeze(-1)
    half = dim // 2
    freqs = torch.exp(
        -torch.log(torch.tensor(10000.0, device=t.device))
        * torch.arange(half, device=t.device).float()
        / max(half, 1)
    )
    args = t * freqs
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def _normalize_t(t: torch.Tensor, b: int, n: int) -> torch.Tensor:
    if t.dim() == 1:
        t = t[:, None, None].expand(b, n, 1)
    elif t.dim() == 2:
        t = t[:, :, None] if t.shape[-1] != 1 else t.unsqueeze(-1)
        if t.shape[1] == 1:
            t = t.expand(-1, n, -1)
    return t


class _AdaLN(nn.Module):
    def __init__(self, dim: int, cond_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.proj = nn.Sequential(nn.GELU(), nn.Linear(cond_dim, 2 * dim))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.proj(cond).chunk(2, dim=-1)
        return self.norm(x) * (1 + scale) + shift


class _DiTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.ada1 = _AdaLN(dim, dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ada2 = _AdaLN(dim, dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.ada1(x, cond)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ada2(x, cond))
        return x


class SpatialCondDiT(nn.Module):
    """Lightweight spatial DiT: patch tokens attend each other under text/backbone cond.

    Shapes: z_t / cond / v are [B, N, D_lat] / [B, N, H] / [B, N, D_lat].
    """

    def __init__(
        self,
        latent_dim: int,
        cond_dim: int,
        hidden_size: int = 256,
        time_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        grid_size: int = 0,
        cond_drop: float = 0.1,
        max_tokens: int = 256,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.time_dim = time_dim
        self.cond_drop = cond_drop
        self.grid_size = grid_size
        heads = max(1, num_heads)
        while hidden_size % heads != 0 and heads > 1:
            heads -= 1
        self.z_proj = nn.Linear(latent_dim, hidden_size, bias=False)
        self.cond_proj = nn.Linear(cond_dim, hidden_size, bias=False)
        self.t_proj = nn.Linear(time_dim, hidden_size, bias=False)
        self.pos_emb = nn.Embedding(max_tokens, hidden_size)
        if grid_size and grid_size > 0:
            self.row_emb = nn.Embedding(grid_size, hidden_size)
            self.col_emb = nn.Embedding(grid_size, hidden_size)
        else:
            self.row_emb = None
            self.col_emb = None
        self.blocks = nn.ModuleList(
            [_DiTBlock(hidden_size, heads) for _ in range(max(num_layers, 1))]
        )
        self.out_norm = nn.LayerNorm(hidden_size)
        self.out = nn.Linear(hidden_size, latent_dim)

    def _mod_cond(
        self,
        cond: torch.Tensor,
        t: torch.Tensor,
        force_drop: bool = False,
    ) -> torch.Tensor:
        # Per-token cond + time -> adaLN conditioner (same shape as hidden tokens).
        t = _normalize_t(t, cond.shape[0], cond.shape[1])
        t_emb = self.t_proj(timestep_embedding(t, self.time_dim))
        c = self.cond_proj(cond)
        if self.training and self.cond_drop > 0 and not force_drop:
            drop = torch.rand(cond.shape[0], 1, 1, device=cond.device) < self.cond_drop
            c = torch.where(drop, torch.zeros_like(c), c)
        if force_drop:
            c = torch.zeros_like(c)
        return c + t_emb

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        force_drop_cond: bool = False,
    ) -> torch.Tensor:
        b, n, _ = z_t.shape
        x = self.z_proj(z_t)
        idx = torch.arange(n, device=z_t.device) % self.pos_emb.num_embeddings
        x = x + self.pos_emb(idx)[None, :, :]
        if self.row_emb is not None and self.col_emb is not None and self.grid_size > 0:
            g = self.grid_size
            rows = (torch.arange(n, device=z_t.device) // g).clamp(0, g - 1)
            cols = (torch.arange(n, device=z_t.device) % g).clamp(0, g - 1)
            x = x + self.row_emb(rows)[None, :, :] + self.col_emb(cols)[None, :, :]
        mod = self._mod_cond(cond, t, force_drop=force_drop_cond)
        for blk in self.blocks:
            x = blk(x, mod)
        return self.out(self.out_norm(x))


# Backward-compatible name used across the codebase.
class CondVelocityNet(SpatialCondDiT):
    """Alias: spatial DiT is the default conditional velocity network."""

    def __init__(
        self,
        latent_dim: int,
        cond_dim: int,
        hidden_size: int = 256,
        time_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        grid_size: int = 0,
        cond_drop: float = 0.1,
        **kwargs,
    ) -> None:
        super().__init__(
            latent_dim=latent_dim,
            cond_dim=cond_dim,
            hidden_size=hidden_size,
            time_dim=time_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            grid_size=grid_size,
            cond_drop=cond_drop,
            **kwargs,
        )


def rectified_flow_sample(
    z1: torch.Tensor,
    t: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample (z_t, t, v_target, z0) for rectified-flow training."""
    z0 = torch.randn_like(z1)
    if t is None:
        t = torch.rand(z1.shape[0], z1.shape[1], 1, device=z1.device, dtype=z1.dtype)
    elif t.dim() == 1:
        t = t[:, None, None].expand(z1.shape[0], z1.shape[1], 1)
    z_t = (1.0 - t) * z0 + t * z1
    v = z1 - z0
    return z_t, t, v, z0


def flow_matching_loss(
    velocity_net: nn.Module,
    z1: torch.Tensor,
    cond: torch.Tensor,
    reduction: str = "sum",
) -> tuple[torch.Tensor, int]:
    """CFM / rectified-flow MSE; returns (loss, n_vectors)."""
    z_t, t, v, _ = rectified_flow_sample(z1)
    v_pred = velocity_net(z_t, t, cond)
    if reduction == "sum":
        loss = F.mse_loss(v_pred, v, reduction="sum")
    else:
        loss = F.mse_loss(v_pred, v, reduction="mean")
    n = int(z1.shape[0] * z1.shape[1])
    return loss, n


@torch.no_grad()
def euler_sample(
    velocity_net: nn.Module,
    cond: torch.Tensor,
    steps: int = 8,
    z0: Optional[torch.Tensor] = None,
    cfg_scale: float = 1.0,
) -> torch.Tensor:
    """Euler integrate dz/dt = v from t=0 to t=1. Optional CFG (cfg_scale>1)."""
    b, n, _ = cond.shape
    device = cond.device
    dtype = cond.dtype
    latent_dim = getattr(velocity_net, "latent_dim", cond.shape[-1])
    z = z0 if z0 is not None else torch.randn(b, n, latent_dim, device=device, dtype=dtype)
    dt = 1.0 / max(steps, 1)
    use_cfg = abs(float(cfg_scale) - 1.0) > 1e-6
    for i in range(steps):
        t_val = i / max(steps, 1)
        t = torch.full((b, n, 1), t_val, device=device, dtype=dtype)
        v_c = velocity_net(z, t, cond, force_drop_cond=False)
        if use_cfg:
            v_u = velocity_net(z, t, cond, force_drop_cond=True)
            v = v_u + float(cfg_scale) * (v_c - v_u)
        else:
            v = v_c
        z = z + dt * v
    return z
