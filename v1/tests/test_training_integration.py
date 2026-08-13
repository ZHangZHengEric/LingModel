from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from ling_v1.config import LingV1Config
from ling_v1.training import Trainer

ROOT = Path(__file__).parents[1]


def test_adversarial_vae_training_and_checkpoint(tmp_path: Path):
    for index in range(2):
        Image.new("RGB", (32, 32), color=(index * 20, 50, 100)).save(tmp_path / f"{index}.png")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "\n".join(
            json.dumps({"id": str(index), "task": "reconstruction", "target_image": f"{index}.png"})
            for index in range(2)
        )
        + "\n"
    )
    config = LingV1Config.load(ROOT / "configs/model/tiny_test.json")
    config.vae.adversarial_weight = 0.05
    config.train.trainer_backend = "native"
    config.data.manifest = str(manifest)
    config.data.data_root = str(tmp_path)
    config.train.output_dir = str(tmp_path / "output")
    config.train.max_steps = 1
    config.train.save_every = 1
    Trainer(config).train()
    state = tmp_path / "output/checkpoint-00000001/training_state.pt"
    assert state.is_file()


def test_transformers_vae_training_writes_standard_checkpoint(tmp_path: Path):
    Image.new("RGB", (48, 32), color=(20, 50, 100)).save(tmp_path / "image.png")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"id": "image", "task": "reconstruction", "target_image": "image.png"})
        + "\n"
    )
    config = LingV1Config.load(ROOT / "configs/model/tiny_test.json")
    config.data.manifest = str(manifest)
    config.data.data_root = str(tmp_path)
    config.train.output_dir = str(tmp_path / "hf-output")
    config.train.batch_size = 1
    config.train.max_steps = 1
    config.train.save_every = 1
    trainer = Trainer(config)
    assert trainer.__class__.__name__ == "TransformersTrainer"
    trainer.train()
    assert (tmp_path / "hf-output/final-model/config.json").is_file()
    assert (tmp_path / "hf-output/final-model/model.safetensors").is_file()
    assert (tmp_path / "hf-output/checkpoint-1/trainer_state.json").is_file()
