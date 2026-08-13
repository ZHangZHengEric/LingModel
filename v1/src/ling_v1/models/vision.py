"""Semantic image encoder adapters."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..config import VisionConfig


class ConvSemanticEncoder(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.patch = nn.Conv2d(3, config.hidden_size, config.patch_size, stride=config.patch_size)
        self.norm = nn.LayerNorm(config.hidden_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        hidden = self.patch(pixel_values)
        _, _, height, width = hidden.shape
        return self.norm(hidden.flatten(2).transpose(1, 2)), (height, width)


class HFSemanticEncoder(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        try:
            from transformers import AutoModel
        except ImportError as error:
            raise RuntimeError("transformers is required for vision.backend='hf'") from error
        loaded = AutoModel.from_pretrained(
            config.model_name, trust_remote_code=config.trust_remote_code
        )
        self.model = getattr(loaded, "vision_model", loaded)
        actual_hidden = int(getattr(self.model.config, "hidden_size", config.hidden_size))
        if actual_hidden != config.hidden_size:
            raise ValueError(
                f"Configured vision hidden_size={config.hidden_size}, but "
                f"{config.model_name} has {actual_hidden}"
            )
        self.image_size = (config.image_size, config.image_size)
        self.register_buffer(
            "image_mean", torch.tensor(config.image_mean)[None, :, None, None], persistent=False
        )
        self.register_buffer(
            "image_std", torch.tensor(config.image_std)[None, :, None, None], persistent=False
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        pixels = (pixel_values + 1.0) * 0.5
        pixels = F.interpolate(pixels, size=self.image_size, mode="bicubic", align_corners=False)
        pixels = (pixels - self.image_mean.to(pixels)) / self.image_std.to(pixels)
        output = self.model(pixel_values=pixels, return_dict=True)
        if getattr(output, "last_hidden_state", None) is not None:
            hidden = output.last_hidden_state
            tokens = hidden.shape[1]
            side = round(tokens**0.5)
            if side * side != tokens:
                # Some models prepend a CLS token.
                side = round((tokens - 1) ** 0.5)
                if side * side == tokens - 1:
                    hidden = hidden[:, 1:]
                else:
                    raise ValueError(f"Semantic token count {tokens} is not a 2D grid")
            return hidden, (side, side)
        if getattr(output, "pooler_output", None) is not None:
            return output.pooler_output[:, None, :], (1, 1)
        raise RuntimeError("Semantic vision model returned no token representation")

    def save_pretrained(self, directory) -> None:
        self.model.save_pretrained(directory)
        path = Path(directory)
        (path / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "size": {"height": self.image_size[0], "width": self.image_size[1]},
                    "image_mean": self.image_mean.flatten().tolist(),
                    "image_std": self.image_std.flatten().tolist(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


def load_semantic_encoder(config: VisionConfig) -> nn.Module:
    if config.backend == "conv" and not config.allow_random_init:
        raise ValueError("conv semantic encoder is randomly initialized and requires allow_random_init=true")
    model: nn.Module = ConvSemanticEncoder(config) if config.backend == "conv" else HFSemanticEncoder(config)
    if config.freeze:
        model.requires_grad_(False)
    return model
