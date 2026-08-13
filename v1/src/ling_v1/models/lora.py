"""Dependency-free LoRA injection for mature Hugging Face backbones."""

from __future__ import annotations

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        self.base.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(self.dropout(x))) * self.scaling


def inject_lora(
    module: nn.Module,
    *,
    targets: list[str],
    rank: int,
    alpha: float,
    dropout: float,
) -> list[str]:
    replaced: list[str] = []
    for full_name, child in list(module.named_modules()):
        if not isinstance(child, nn.Linear) or not any(full_name.endswith(name) for name in targets):
            continue
        parent_name, _, attribute = full_name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, attribute, LoRALinear(child, rank, alpha, dropout))
        replaced.append(full_name)
    if not replaced:
        raise ValueError(f"No Linear layers matched LoRA targets: {targets}")
    return replaced


def mark_only_lora_trainable(module: nn.Module) -> None:
    module.requires_grad_(False)
    for name, parameter in module.named_parameters():
        if ".lora_a." in name or ".lora_b." in name:
            parameter.requires_grad_(True)


def base_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    """Return an ordinary HF-compatible state dict with LoRA wrappers removed."""
    state: dict[str, torch.Tensor] = {}
    for name, value in module.state_dict().items():
        if ".lora_a." in name or ".lora_b." in name:
            continue
        state[name.replace(".base.weight", ".weight").replace(".base.bias", ".bias")] = value
    return state
