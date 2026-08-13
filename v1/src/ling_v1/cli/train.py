from __future__ import annotations

import argparse

from ..config import LingV1Config
from ..training import Trainer


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Train a LingModel V1 stage")
    result.add_argument("--config", required=True)
    result.add_argument("--train-config", help="Optional partial TrainConfig JSON")
    result.add_argument("--stage", choices=["vae", "base", "sft"])
    result.add_argument("--manifest")
    result.add_argument("--data-root")
    result.add_argument("--output-dir")
    result.add_argument("--resume-from")
    result.add_argument("--init-from")
    result.add_argument("--vae-pretrained", help="Stage 1 VAE directory for Base/SFT")
    result.add_argument("--max-steps", type=int)
    result.add_argument("--deepspeed", help="Transformers DeepSpeed JSON config")
    result.add_argument("--trainer-backend", choices=["transformers", "native"])
    return result


def main() -> None:
    args = parser().parse_args()
    config = LingV1Config.load(args.config)
    if args.train_config:
        config.apply_train_overrides(args.train_config)
    if args.vae_pretrained:
        config.vae.pretrained_path = args.vae_pretrained
    for name, target in (
        ("stage", config.train), ("manifest", config.data), ("data_root", config.data),
        ("output_dir", config.train), ("resume_from", config.train), ("init_from", config.train),
        ("max_steps", config.train),
        ("deepspeed", config.train), ("trainer_backend", config.train),
    ):
        value = getattr(args, name)
        if value is not None:
            setattr(target, name, value)
    config.validate()
    Trainer(config).train()


if __name__ == "__main__":
    main()
