from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from ling_v1.config import LingV1Config
from ling_v1.data.dataset import LingImageDataset, TaskBatchSampler
from ling_v1.data.manifest import ManifestRecord, validate_manifest
from ling_v1.models.backbone import ByteTokenizer

ROOT = Path(__file__).parents[1]


def test_all_model_configs_are_strict_and_valid():
    for path in sorted((ROOT / "configs" / "model").glob("*.json")):
        config = LingV1Config.load(path)
        assert config.schema_version == 1
        assert config.generator.latent_channels == config.vae.latent_channels


def test_unknown_config_key_fails():
    raw = json.loads((ROOT / "configs/model/tiny_test.json").read_text())
    raw["vae"]["typo"] = 1
    with pytest.raises(ValueError, match="Unknown VAEConfig keys"):
        LingV1Config.from_dict(raw)


def test_partial_train_config_override_is_strict(tmp_path: Path):
    config = LingV1Config.load(ROOT / "configs/model/tiny_test.json")
    override = tmp_path / "train.json"
    override.write_text(json.dumps({"stage": "sft", "learning_rate": 1e-5}))
    config.apply_train_overrides(override)
    assert config.train.stage == "sft"
    assert config.train.learning_rate == 1e-5
    override.write_text(json.dumps({"typo": 1}))
    with pytest.raises(ValueError, match="Unknown TrainConfig keys"):
        config.apply_train_overrides(override)


@pytest.mark.parametrize(
    ("task", "input_images", "target_image", "target_text"),
    [
        ("reconstruction", [], "target.png", None),
        ("text", [], None, "answer"),
        ("understanding", ["source.png"], None, "answer"),
        ("generation", [], "target.png", None),
        ("editing", ["source.png"], "target.png", None),
        ("completion", ["source.png"], "target.png", None),
        ("multi_reference", ["a.png", "b.png"], "target.png", None),
        ("interleaved", [], None, "answer"),
    ],
)
def test_all_tasks_share_one_schema(task, input_images, target_image, target_text):
    record = ManifestRecord.from_dict(
        {
            "schema_version": 1,
            "id": task,
            "task": task,
            "messages": [{"role": "user", "text": "instruction", "images": []}],
            "input_images": input_images,
            "target_image": target_image,
            "target_text": target_text,
        }
    )
    assert record.task == task


def test_forbidden_target_side_fields_fail():
    with pytest.raises(ValueError, match="Unknown record fields"):
        ManifestRecord.from_dict(
            {"id": "x", "task": "editing", "mask": "mask.png", "target_image": "x.png"}
        )


def test_record_cannot_have_two_assistant_target_modalities():
    with pytest.raises(ValueError, match="choose one assistant target"):
        ManifestRecord.from_dict(
            {
                "id": "ambiguous",
                "task": "interleaved",
                "target_image": "target.png",
                "target_text": "also text",
            }
        )


def test_manifest_validation_checks_unique_ids_and_files(tmp_path: Path):
    manifest = tmp_path / "data.jsonl"
    manifest.write_text(
        json.dumps({"id": "x", "task": "generation", "target_image": "missing.png"}) + "\n"
    )
    with pytest.raises(FileNotFoundError):
        validate_manifest(manifest, tmp_path)
    report = validate_manifest(manifest, tmp_path, verify_files=False)
    assert report["records"] == 1


def test_edit_source_and_target_augmentation_stay_aligned(tmp_path: Path):
    image = Image.new("RGB", (80, 48))
    image.save(tmp_path / "same.png")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "id": "edit",
                "task": "editing",
                "input_images": ["same.png"],
                "target_image": "same.png",
                "width": 64,
                "height": 32,
            }
        )
        + "\n"
    )
    dataset = LingImageDataset(
        manifest, tmp_path, "base", 32, bucket_step=16, random_flip=True
    )
    item = dataset[0]
    assert item["source_images"][0].shape == (3, 32, 64)
    assert item["source_images"][0].equal(item["target_image"])


def test_random_crop_does_not_require_random_flip(tmp_path: Path):
    image = Image.new("RGB", (80, 48))
    image.save(tmp_path / "wide.png")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"id": "crop", "task": "reconstruction", "target_image": "wide.png"})
        + "\n"
    )
    dataset = LingImageDataset(
        manifest,
        tmp_path,
        "vae",
        32,
        bucket_step=32,
        max_image_side=32,
        random_crop=True,
        random_flip=False,
    )
    assert dataset.random_crop is True
    assert dataset.random_flip is False
    assert dataset[0]["target_image"].shape[-2:] == (32, 32)


def test_interleaved_message_images_become_token_offsets(tmp_path: Path):
    Image.new("RGB", (32, 32)).save(tmp_path / "0.png")
    Image.new("RGB", (32, 32)).save(tmp_path / "1.png")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "id": "interleaved",
                "task": "interleaved",
                "messages": [
                    {"role": "user", "text": "first", "images": [0]},
                    {"role": "user", "text": "second", "images": [1]},
                ],
                "input_images": ["0.png", "1.png"],
                "target_text": "answer",
            }
        )
        + "\n"
    )
    item = LingImageDataset(
        manifest, tmp_path, "base", 32, tokenizer=ByteTokenizer(), random_flip=False
    )[0]
    assert [index for _, index in item["image_insertions"]] == [0, 1]
    assert item["image_insertions"][0][0] < item["image_insertions"][1][0]


def test_rare_task_is_padded_not_silently_dropped(tmp_path: Path):
    Image.new("RGB", (32, 32)).save(tmp_path / "one.png")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"id": "rare", "task": "generation", "target_image": "one.png"}) + "\n"
    )
    dataset = LingImageDataset(manifest, tmp_path, "base", 32, random_flip=False)
    rank_zero = list(
        TaskBatchSampler(dataset, 2, rank=0, world_size=2, drop_last=False)
    )
    rank_one = list(
        TaskBatchSampler(dataset, 2, rank=1, world_size=2, drop_last=False)
    )
    assert rank_zero == [[0, 0]]
    assert rank_one == [[0, 0]]

    sampler = TaskBatchSampler(dataset, 1, drop_last=False)
    full = list(sampler)
    sampler.set_start_batch(1)
    assert len(sampler) == len(full)
    assert list(sampler) == full[1:]


def test_missing_geometry_is_derived_from_image_aspect_ratio(tmp_path: Path):
    Image.new("RGB", (80, 48)).save(tmp_path / "wide.png")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"id": "wide", "task": "generation", "target_image": "wide.png"}) + "\n"
    )
    item = LingImageDataset(
        manifest, tmp_path, "base", 32, bucket_step=16, max_image_side=128, random_flip=False
    )[0]
    assert item["output_size"] == (48, 80)
    assert item["target_image"].shape == (3, 48, 80)


def test_large_and_small_images_share_pixel_budget_without_filtering(tmp_path: Path):
    Image.new("RGB", (16, 24)).save(tmp_path / "small.png")
    Image.new("RGB", (2000, 1000)).save(tmp_path / "large.png")
    manifest = tmp_path / "sizes.jsonl"
    manifest.write_text(
        "\n".join(
            json.dumps({"id": name, "task": "reconstruction", "target_image": f"{name}.png"})
            for name in ("small", "large")
        )
        + "\n"
    )
    dataset = LingImageDataset(
        manifest,
        tmp_path,
        "vae",
        32,
        bucket_step=8,
        max_image_side=4096,
        max_image_pixels=4096,
        random_flip=False,
    )
    assert len(dataset) == 2
    assert dataset[0]["target_image"].shape[-2:] == (24, 16)
    assert dataset[1]["target_image"].shape[-2] * dataset[1]["target_image"].shape[-1] <= 4096
