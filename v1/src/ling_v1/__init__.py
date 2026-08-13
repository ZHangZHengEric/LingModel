"""LingModel V1 public API."""

from transformers import AutoConfig, AutoModel

from .config import LingV1Config, TrainConfig, VAEConfig
from .models.ling_model import LingV1ForConditionalGeneration
from .models.vae import AsymmetricAutoencoderKL

AutoConfig.register(LingV1Config.model_type, LingV1Config)
AutoConfig.register(VAEConfig.model_type, VAEConfig)
AutoModel.register(LingV1Config, LingV1ForConditionalGeneration)
AutoModel.register(VAEConfig, AsymmetricAutoencoderKL)

__all__ = [
    "AsymmetricAutoencoderKL",
    "LingV1Config",
    "LingV1ForConditionalGeneration",
    "TrainConfig",
    "VAEConfig",
]
__version__ = "0.1.0"
