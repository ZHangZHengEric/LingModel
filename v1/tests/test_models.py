from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ling_v1.config import LingV1Config, count_parameters
from ling_v1.evaluation import psnr, ssim
from ling_v1.models.ling_model import LingV1ForConditionalGeneration
from ling_v1.models.lora import LoRALinear, inject_lora, mark_only_lora_trainable
from ling_v1.models.vae import AsymmetricAutoencoderKL
from ling_v1.training.losses import PatchDiscriminator

ROOT = Path(__file__).parents[1]


def tiny_config():
    return LingV1Config.load(ROOT / "configs/model/tiny_test.json")


def test_asymmetric_vae_shape_gradient_and_parameter_contract():
    config = tiny_config()
    model = AsymmetricAutoencoderKL(config.vae)
    images = torch.randn(2, 3, 32, 48)
    output = model(images)
    assert output.latent.shape == (2, 4, 8, 12)
    assert output.reconstruction.shape == images.shape
    assert count_parameters(model.encoder) < count_parameters(model.decoder)
    loss = model.loss(output, images)["loss"]
    loss.backward()
    assert model.encoder.input_conv.weight.grad is not None
    assert model.decoder.out_conv.weight.grad is not None


def test_vae_uses_transformers_pretrained_artifacts(tmp_path):
    from transformers import AutoModel

    model = AsymmetricAutoencoderKL(tiny_config().vae)
    model.save_pretrained(tmp_path)
    assert (tmp_path / "config.json").is_file()
    assert (tmp_path / "model.safetensors").is_file()
    restored = AsymmetricAutoencoderKL.from_pretrained(tmp_path)
    assert set(model.state_dict()) == set(restored.state_dict())
    assert isinstance(AutoModel.from_pretrained(tmp_path), AsymmetricAutoencoderKL)


def test_vae_pads_arbitrary_size_and_crops_reconstruction():
    model = AsymmetricAutoencoderKL(tiny_config().vae)
    images = torch.randn(1, 3, 31, 47)
    output = model(images, sample_posterior=False)
    assert output.latent.shape[-2:] == (8, 12)
    assert output.reconstruction.shape == images.shape


def test_generator_is_seed_reproducible_and_one_call():
    config = tiny_config()
    model = LingV1ForConditionalGeneration(config).eval()
    ids = torch.tensor([[1, 10, 2]])
    mask = torch.ones_like(ids)
    first = model.generate_image(
        input_ids=ids, attention_mask=mask, source_images=[[]], output_size=(32, 32), seed=7
    )
    second = model.generate_image(
        input_ids=ids, attention_mask=mask, source_images=[[]], output_size=(32, 32), seed=7
    )
    third = model.generate_image(
        input_ids=ids, attention_mask=mask, source_images=[[]], output_size=(32, 32), seed=8
    )
    assert torch.equal(first, second)
    assert not torch.equal(first, third)
    assert first.shape == (1, 3, 32, 32)


def test_full_generation_and_editing_backward_reach_llm_and_generator():
    config = tiny_config()
    config.train.stage = "base"
    model = LingV1ForConditionalGeneration(config)
    model.freeze_for_stage("base")
    ids = torch.tensor([[1, 20, 21, 2]])
    mask = torch.ones_like(ids)
    source = torch.randn(3, 32, 32)
    target = torch.randn(1, 3, 32, 32).clamp(-1, 1)
    output = model(
        input_ids=ids,
        attention_mask=mask,
        source_images=[[source]],
        target_images=target,
    )
    assert output.loss is not None
    output.loss.backward()
    assert model.backbone.embedding.weight.grad is not None
    assert model.visual_generator.output.weight.grad is not None
    assert model.understanding_projector[1].weight.grad is not None
    assert model.source_latent_projector[1].weight.grad is not None


def test_text_only_supervision_does_not_invoke_visual_generator():
    config = tiny_config()
    model = LingV1ForConditionalGeneration(config)
    ids = torch.tensor([[1, 20, 2]])
    labels = torch.tensor([[1, 30, 2]])
    mask = torch.ones_like(ids)
    output = model(
        input_ids=ids,
        attention_mask=mask,
        labels=labels,
        label_attention_mask=torch.ones_like(labels),
        source_images=[[]],
    )
    output.loss.backward()
    assert output.language_loss is not None
    assert model.backbone.embedding.weight.grad is not None
    assert model.visual_generator.output.weight.grad is None


def test_production_base_training_requires_pretrained_vae(tmp_path):
    from ling_v1.training.trainer import Trainer

    config = tiny_config()
    config.backbone.allow_random_init = False
    config.train.stage = "base"
    with pytest.raises(ValueError, match="vae.pretrained_path"):
        Trainer(config)


def test_lora_injection_freezes_base_and_updates_adapter():
    module = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4))
    names = inject_lora(module, targets=["0"], rank=2, alpha=4.0, dropout=0.0)
    mark_only_lora_trainable(module)
    assert names == ["0"]
    assert isinstance(module[0], LoRALinear)
    assert not module[0].base.weight.requires_grad
    assert module[0].lora_a.weight.requires_grad
    output = module(torch.randn(3, 8)).sum()
    output.backward()
    assert module[0].lora_b.weight.grad is not None


def test_reconstruction_metrics_have_correct_identity_limit():
    image = torch.rand(2, 3, 16, 16) * 2 - 1
    assert float(psnr(image, image)) > 100
    assert float(ssim(image, image)) == pytest.approx(1.0, abs=1e-6)


def test_patch_discriminator_has_separate_generator_and_discriminator_gradients():
    discriminator = PatchDiscriminator(base_channels=8, levels=2)
    real = torch.randn(2, 3, 32, 32)
    fake = torch.randn(2, 3, 32, 32, requires_grad=True)
    generator_loss = discriminator.generator_loss(fake)
    generator_loss.backward(retain_graph=True)
    assert fake.grad is not None
    fake.grad = None
    discriminator.zero_grad(set_to_none=True)
    disc_loss = discriminator.discriminator_loss(real, fake)
    disc_loss.backward()
    assert fake.grad is None
    assert any(parameter.grad is not None for parameter in discriminator.parameters())


def test_full_checkpoint_is_self_contained(tmp_path):
    config = tiny_config()
    model = LingV1ForConditionalGeneration(config)
    model.config.vae.pretrained_path = "/path/that/must/not/be/used"
    model.save_pretrained(tmp_path)
    saved = LingV1Config.load(tmp_path / "config.json")
    assert saved.vae.pretrained_path is None
    restored = LingV1ForConditionalGeneration.from_pretrained(tmp_path)
    assert set(model.state_dict()) == set(restored.state_dict())


def test_query_protocol_contains_one_row_token_per_latent_row():
    config = tiny_config()
    model = LingV1ForConditionalGeneration(config)
    reference = torch.zeros(1, 1, config.backbone.hidden_size)
    serialized = model._query_embeddings(1, 3, 5, reference)
    assert serialized.shape == (1, 18, config.backbone.hidden_size)
    hidden = torch.randn_like(serialized)
    selected = model._select_visual_states(hidden, 3, 5)
    assert selected.shape == (1, 15, config.backbone.hidden_size)


def test_unified_model_generates_text_with_and_without_image():
    config = tiny_config()
    model = LingV1ForConditionalGeneration(config).eval()
    ids = torch.tensor([[1, 20, 2]])
    mask = torch.ones_like(ids)
    text_only = model.generate_text(
        input_ids=ids, attention_mask=mask, source_images=[[]], max_new_tokens=3
    )
    with_image = model.generate_text(
        input_ids=ids,
        attention_mask=mask,
        source_images=[[torch.randn(3, 32, 32)]],
        max_new_tokens=3,
    )
    assert text_only.shape == (1, 3)
    assert with_image.shape == (1, 3)
