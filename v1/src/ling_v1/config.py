"""Typed, versioned configuration for every V1 training stage."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, TypeVar

from transformers import PreTrainedConfig

T = TypeVar("T")


def _strict_dataclass(cls: type[T], raw: dict[str, Any]) -> T:
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {unknown}")
    kwargs: dict[str, Any] = {}
    for item in fields(cls):
        value = raw.get(item.name, item.default)
        if item.name in raw:
            kwargs[item.name] = value
    return cls(**kwargs)


class VAEConfig(PreTrainedConfig):
    """Hugging Face configuration for the standalone Stage-1 VAE."""

    model_type = "ling_v1_vae"

    def __init__(
        self,
        pretrained_path: str | None = None,
        in_channels: int = 3,
        latent_channels: int = 16,
        base_channels: int = 128,
        encoder_multipliers: list[int] | None = None,
        decoder_multipliers: list[int] | None = None,
        encoder_blocks_per_level: int = 2,
        decoder_blocks_per_level: int = 3,
        compression_ratio: int = 8,
        norm_groups: int = 32,
        kl_weight: float = 1.0e-6,
        pixel_weight: float = 1.0,
        perceptual_weight: float = 0.1,
        adversarial_weight: float = 0.0,
        adversarial_start_step: int = 0,
        sample_posterior: bool = True,
        use_gradient_checkpointing: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.pretrained_path = pretrained_path
        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.base_channels = base_channels
        self.encoder_multipliers = encoder_multipliers or [1, 2, 4, 4]
        self.decoder_multipliers = decoder_multipliers or [6, 4, 2, 1]
        self.encoder_blocks_per_level = encoder_blocks_per_level
        self.decoder_blocks_per_level = decoder_blocks_per_level
        self.compression_ratio = compression_ratio
        self.norm_groups = norm_groups
        self.kl_weight = kl_weight
        self.pixel_weight = pixel_weight
        self.perceptual_weight = perceptual_weight
        self.adversarial_weight = adversarial_weight
        self.adversarial_start_step = adversarial_start_step
        self.sample_posterior = sample_posterior
        self.use_gradient_checkpointing = use_gradient_checkpointing

    def validate(self) -> None:
        if self.compression_ratio != 2 ** (len(self.encoder_multipliers) - 1):
            raise ValueError("compression_ratio must match the number of encoder downsample levels")
        if len(self.decoder_multipliers) != len(self.encoder_multipliers):
            raise ValueError("encoder_multipliers and decoder_multipliers must have equal length")
        if self.latent_channels <= 0 or self.base_channels <= 0:
            raise ValueError("VAE channel counts must be positive")
        if self.adversarial_weight < 0:
            raise ValueError("adversarial_weight cannot be negative")
        if self.adversarial_start_step < 0:
            raise ValueError("adversarial_start_step cannot be negative")
        if self.encoder_blocks_per_level < 1 or self.decoder_blocks_per_level < 1:
            raise ValueError("VAE blocks per level must be positive")
        if min(self.encoder_multipliers + self.decoder_multipliers) < 1:
            raise ValueError("VAE channel multipliers must be positive")

    def architecture_dict(self) -> dict[str, Any]:
        """Return only Ling VAE fields when embedded in the full-model config."""
        return {
            name: getattr(self, name)
            for name in (
                "pretrained_path", "in_channels", "latent_channels", "base_channels",
                "encoder_multipliers", "decoder_multipliers", "encoder_blocks_per_level",
                "decoder_blocks_per_level", "compression_ratio", "norm_groups", "kl_weight",
                "pixel_weight", "perceptual_weight", "adversarial_weight",
                "adversarial_start_step", "sample_posterior", "use_gradient_checkpointing",
            )
        }


@dataclass
class VisionConfig:
    backend: Literal["hf", "conv"] = "hf"
    model_name: str = "google/siglip2-base-patch16-224"
    hidden_size: int = 768
    patch_size: int = 16
    freeze: bool = True
    trust_remote_code: bool = False
    allow_random_init: bool = False
    source_latent_merge: int = 2
    image_size: int = 224
    image_mean: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])
    image_std: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])


@dataclass
class BackboneConfig:
    backend: Literal["hf", "tiny"] = "hf"
    model_name: str = "Qwen/Qwen3-0.6B"
    hidden_size: int = 1024
    vocab_size: int = 151936
    max_sequence_length: int = 8192
    trust_remote_code: bool = False
    gradient_checkpointing: bool = True
    freeze: bool = False
    allow_random_init: bool = False
    attention_implementation: Literal["eager", "sdpa", "flash_attention_2"] = "sdpa"
    tuning_mode: Literal["lora", "full", "frozen"] = "lora"
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    lora_targets: list[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ]
    )


@dataclass
class GeneratorConfig:
    hidden_size: int = 1024
    latent_channels: int = 16
    num_layers: int = 8
    noise_channels: int = 32
    objective: Literal["direct"] = "direct"
    dropout: float = 0.0


@dataclass
class DataConfig:
    manifest: str = ""
    data_root: str = "."
    image_size: int = 512
    max_image_side: int = 1024
    max_image_pixels: int = 1024 * 1024
    bucket_step: int = 64
    num_workers: int = 4
    random_crop: bool = True
    random_flip: bool = True


@dataclass
class TrainConfig:
    stage: Literal["vae", "base", "sft"] = "vae"
    output_dir: str = "outputs/run"
    seed: int = 42
    max_steps: int = 100000
    batch_size: int = 4
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1.0e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_grad_norm: float = 1.0
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16"
    log_every: int = 10
    save_every: int = 1000
    resume_from: str | None = None
    init_from: str | None = None
    compile: bool = False
    find_unused_parameters: bool = False
    trainer_backend: Literal["transformers", "native"] = "transformers"
    deepspeed: str | None = None
    text_loss_weight: float = 1.0
    understanding_loss_weight: float = 1.0
    latent_loss_weight: float = 0.25
    generation_loss_weight: float = 1.0
    size_loss_weight: float = 0.05
    preservation_loss_weight: float = 0.0


class LingV1Config(PreTrainedConfig):
    """Transformers-compatible config while retaining strict nested V1 sections."""

    model_type = "ling_v1"

    def __init__(
        self,
        schema_version: int = 1,
        vae: VAEConfig | dict[str, Any] | None = None,
        vision: VisionConfig | dict[str, Any] | None = None,
        backbone: BackboneConfig | dict[str, Any] | None = None,
        generator: GeneratorConfig | dict[str, Any] | None = None,
        data: DataConfig | dict[str, Any] | None = None,
        train: TrainConfig | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.schema_version = schema_version
        self.vae = (
            vae if isinstance(vae, VAEConfig) else _strict_vae_config(vae or {})
        )
        self.vision = (
            vision if isinstance(vision, VisionConfig)
            else _strict_dataclass(VisionConfig, vision or {})
        )
        self.backbone = (
            backbone if isinstance(backbone, BackboneConfig)
            else _strict_dataclass(BackboneConfig, backbone or {})
        )
        self.generator = (
            generator if isinstance(generator, GeneratorConfig)
            else _strict_dataclass(GeneratorConfig, generator or {})
        )
        self.data = (
            data if isinstance(data, DataConfig) else _strict_dataclass(DataConfig, data or {})
        )
        self.train = (
            train if isinstance(train, TrainConfig) else _strict_dataclass(TrainConfig, train or {})
        )
        self.validate()

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError(f"Unsupported config schema_version={self.schema_version}")
        self.vae.validate()
        if self.generator.latent_channels != self.vae.latent_channels:
            raise ValueError("generator.latent_channels must equal vae.latent_channels")
        if self.backbone.hidden_size % 4:
            raise ValueError("backbone.hidden_size must be divisible by 4 for 2D position encoding")
        if self.data.image_size % self.vae.compression_ratio:
            raise ValueError("data.image_size must be divisible by the VAE compression ratio")
        if self.data.bucket_step % self.vae.compression_ratio:
            raise ValueError("data.bucket_step must be divisible by the VAE compression ratio")
        if self.data.max_image_pixels < self.data.bucket_step**2:
            raise ValueError("data.max_image_pixels must fit at least one image bucket")
        if self.train.batch_size < 1 or self.train.gradient_accumulation_steps < 1:
            raise ValueError("batch and accumulation sizes must be positive")
        if self.train.max_steps < 1 or self.train.save_every < 1 or self.train.log_every < 1:
            raise ValueError("training step intervals must be positive")
        if self.train.resume_from and self.train.init_from:
            raise ValueError("resume_from and init_from are mutually exclusive")
        if self.train.deepspeed and self.train.trainer_backend != "transformers":
            raise ValueError("DeepSpeed is supported through trainer_backend='transformers'")
        if self.backbone.tuning_mode == "lora" and self.backbone.lora_rank < 1:
            raise ValueError("LoRA tuning requires lora_rank >= 1")
        if self.generator.num_layers < 1 or self.generator.noise_channels < 1:
            raise ValueError("generator depth and noise_channels must be positive")
        if self.vision.source_latent_merge < 1:
            raise ValueError("vision.source_latent_merge must be positive")
        if len(self.vision.image_mean) != 3 or len(self.vision.image_std) != 3:
            raise ValueError("vision image_mean/image_std must have three RGB values")

    @classmethod
    def load(cls, path: str | Path) -> LingV1Config:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def apply_train_overrides(self, path: str | Path) -> None:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        current = asdict(self.train)
        current.update(raw)
        self.train = _strict_dataclass(TrainConfig, current)
        self.validate()

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result.update(
            schema_version=self.schema_version,
            vae=self.vae.architecture_dict(),
            vision=asdict(self.vision),
            backbone=asdict(self.backbone),
            generator=asdict(self.generator),
            data=asdict(self.data),
            train=asdict(self.train),
        )
        return result

    def to_diff_dict(self) -> dict[str, Any]:
        return self.to_dict()


def _strict_vae_config(raw: dict[str, Any]) -> VAEConfig:
    known = set(VAEConfig().architecture_dict())
    unknown = sorted(set(raw) - known - {"model_type", "transformers_version", "_name_or_path"})
    if unknown:
        raise ValueError(f"Unknown VAEConfig keys: {unknown}")
    return VAEConfig(**raw)


def count_parameters(module: Any) -> int:
    """Count parameters without assuming a specific torch module subclass."""
    return sum(parameter.numel() for parameter in module.parameters())
