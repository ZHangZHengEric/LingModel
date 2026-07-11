from __future__ import annotations

import importlib.util
import json

import pytest

from ling_model.agent import build_agent_turn, decode_action, encode_action, parse_action_text
from ling_model.configuration_ling import LingConfig
from ling_model.data import (
    build_sft_labels,
    format_messages,
    normalize_record,
    pack_token_ids,
)


requires_torch_transformers = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None,
    reason="torch/transformers are not installed in this environment",
)


def _tiny_config(**overrides) -> LingConfig:
    base = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        recurrent_depth=1,
        block_size=8,
        num_segment_slots=2,
        retrieval_layer_interval=1,
        retrieval_top_k=2,
        retrieval_top_k_min=0,
        local_window_size=8,
        recurrent_memory_size=2,
        num_segment_buckets=16,
        num_retrieval_distance_buckets=8,
        num_memory_age_buckets=4,
        image_vocab_size=32,
        audio_vocab_size=24,
        vision_hidden_size=64,
        audio_hidden_size=64,
        video_hidden_size=64,
        max_image_tokens=256,
        max_image_slots=256,
        max_audio_tokens=8,
        max_video_frames=4,
        max_video_tokens_per_frame=4,
        retrieval_gate_threshold=0.0,
        enable_image_head=True,
        enable_audio_head=True,
        enable_video_head=False,
        use_online_image_codec=False,
        use_online_audio_codec=False,
        mm_latent_mode="continuous",
        use_vq=False,
        mm_gen_mode="flow",
        flow_steps=4,
        flow_num_layers=1,
        flow_hidden_size=64,
        flow_num_heads=4,
        flow_cfg_scale=1.0,
        max_image_side=32,
        image_patch_size=8,
        image_grid_bins=64,
    )
    base.update(overrides)
    return LingConfig(**base)


@requires_torch_transformers
def test_tiny_model_forward_pass() -> None:
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    config = _tiny_config()
    model = LingForCausalLM(config)
    input_ids = torch.randint(0, config.vocab_size, (2, 16))
    outputs = model(input_ids=input_ids, labels=input_ids)
    assert outputs.loss is not None
    assert outputs.logits.shape == (2, 16, config.vocab_size)
    # Default continuous+flow: velocity nets exist (no discrete logits).
    assert model.image_flow is not None
    assert model.audio_flow is not None
    assert outputs.video_logits is None
    assert getattr(model, "action_head", None) is None


@requires_torch_transformers
def test_stepwise_decode_matches_full_forward() -> None:
    """Train-time full forward must match token-by-token decode (no future leak)."""
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    torch.manual_seed(0)
    model = LingForCausalLM(_tiny_config(retrieval_layer_interval=1, local_window_size=64)).eval()
    ids = torch.randint(0, 128, (1, 16))

    def stepwise(m, x):
        m.model._runtime_cache = None
        out = m(input_ids=x[:, :1], use_cache=True)
        past = out.past_key_values
        logits = [out.logits]
        for t in range(1, x.shape[1]):
            out = m(
                input_ids=x[:, t : t + 1],
                past_key_values=past,
                attention_mask=torch.ones(1, t + 1),
                use_cache=True,
            )
            past = out.past_key_values
            logits.append(out.logits)
        return torch.cat(logits, dim=1)

    with torch.no_grad():
        full = model(input_ids=ids, use_cache=False).logits
        step = stepwise(model, ids)
    # Allow tiny float noise; must be near-identical after causal memory/retrieval fix.
    assert torch.allclose(full, step, atol=1e-4, rtol=1e-4), (
        f"maxabs={(full - step).abs().max().item()}"
    )


@requires_torch_transformers
def test_no_future_token_leakage() -> None:
    """Changing a future token must not change earlier-position logits."""
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    torch.manual_seed(1)
    model = LingForCausalLM(_tiny_config(retrieval_layer_interval=1, local_window_size=64)).eval()
    ids = torch.randint(0, 128, (1, 20))
    ids2 = ids.clone()
    ids2[0, -1] = (ids2[0, -1] + 7) % 128
    with torch.no_grad():
        a = model(input_ids=ids, use_cache=False).logits
        b = model(input_ids=ids2, use_cache=False).logits
    # Positions before the last token must be identical.
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5, rtol=1e-5)


@requires_torch_transformers
def test_prepare_inputs_keeps_image_features_on_prefill() -> None:
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    model = LingForCausalLM(_tiny_config())
    ids = torch.randint(0, 128, (1, 8))
    feats = torch.randn(1, 4, 64)
    mask = torch.zeros(1, 8, dtype=torch.bool)
    mask[0, 2:6] = True
    out = model.prepare_inputs_for_generation(
        ids, past_key_values=None, image_features=feats, image_token_mask=mask
    )
    assert "image_features" in out and out["image_features"] is feats
    # Decode step drops features.
    fake_past = ((torch.zeros(1, 2, 1, 16), torch.zeros(1, 2, 1, 16)),)
    out2 = model.prepare_inputs_for_generation(
        ids, past_key_values=fake_past, image_features=feats, image_token_mask=mask
    )
    assert "image_features" not in out2


def test_build_sft_labels_token_id_based() -> None:
    class Tok:
        def encode(self, text, add_special_tokens=False):
            table = {
                "<|user|>": [1],
                "<|assistant|>": [2],
                "<|end_turn|>": [3],
            }
            return table.get(text, [0])

    # user hello end assistant world end
    ids = [1, 10, 11, 3, 2, 20, 21, 3]
    labels = build_sft_labels(ids, Tok(), train_roles=["assistant"])
    assert labels == [-100, -100, -100, -100, -100, 20, 21, -100]


@requires_torch_transformers
def test_modality_head_losses() -> None:
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    config = _tiny_config(
        use_online_image_codec=True,
        use_online_audio_codec=True,
        max_image_side=16,
        image_patch_size=8,
        image_latent_dim=32,
        audio_latent_dim=32,
        audio_frame_dim=16,
        mm_latent_mode="continuous",
        mm_gen_mode="flow",
        flow_steps=4,
    )
    model = LingForCausalLM(config)
    batch, seq = 2, 16
    input_ids = torch.randint(0, config.vocab_size, (batch, seq))
    img_mask = torch.zeros(batch, seq, dtype=torch.bool)
    img_mask[:, 2:6] = True
    aud_mask = torch.zeros(batch, seq, dtype=torch.bool)
    aud_mask[:, 8:12] = True
    outputs = model(
        input_ids=input_ids,
        labels=input_ids,
        # Understand: codec recon on pixel/audio inject path
        pixel_values=torch.randn(batch, 3, 16, 16),
        image_token_mask=img_mask,
        audio_values=torch.randn(batch, 4, 16),
        audio_token_mask=aud_mask,
        # Gen: flow only on gen masks + gen media
        gen_pixel_values=torch.randn(batch, 3, 16, 16),
        image_gen_token_mask=img_mask.clone(),
        gen_audio_values=torch.randn(batch, 4, 16),
        gen_audio_lengths=torch.tensor([4, 4]),
        audio_gen_token_mask=aud_mask.clone(),
    )
    assert outputs.loss is not None
    assert torch.isfinite(outputs.loss)
    assert outputs.loss_breakdown is not None
    assert "loss_image_flow" in outputs.loss_breakdown
    assert "loss_audio_flow" in outputs.loss_breakdown
    assert "loss_codec" in outputs.loss_breakdown


@requires_torch_transformers
def test_token_block_retrieval_and_gates() -> None:
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    config = _tiny_config()
    model = LingForCausalLM(config)
    model.eval()
    input_ids = torch.randint(0, config.vocab_size, (1, 24))
    with torch.no_grad():
        outputs = model(input_ids=input_ids, use_cache=False)
    assert outputs.retrieval_gates is not None
    assert outputs.segment_slots.shape[1] == 3 * config.num_segment_slots


@requires_torch_transformers
def test_runtime_cache_grows_across_decode_steps() -> None:
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    config = _tiny_config()
    model = LingForCausalLM(config)
    model.eval()
    input_ids = torch.randint(0, config.vocab_size, (1, 8))
    with torch.no_grad():
        out1 = model(input_ids=input_ids, use_cache=True)
        assert out1.runtime_cache.past_length() == 8
        next_token = torch.argmax(out1.logits[:, -1:, :], dim=-1)
        out2 = model(
            input_ids=next_token,
            past_key_values=out1.past_key_values,
            use_cache=True,
            attention_mask=torch.ones(1, 9, dtype=torch.long),
        )
        assert out2.runtime_cache.past_length() == 9


@requires_torch_transformers
def test_vision_audio_video_injection() -> None:
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    config = _tiny_config(video_hidden_size=64, max_video_frames=4, max_video_tokens_per_frame=4)
    model = LingForCausalLM(config)
    input_ids = torch.randint(0, config.vocab_size, (1, 32))
    vision_features = torch.randn(1, 4, config.vision_hidden_size)
    audio_features = torch.randn(1, 3, config.audio_hidden_size)
    video_features = torch.randn(1, 2, 4, config.video_hidden_size)  # T=2,P=4
    vision_mask = torch.zeros(1, 32, dtype=torch.bool)
    audio_mask = torch.zeros(1, 32, dtype=torch.bool)
    video_mask = torch.zeros(1, 32, dtype=torch.bool)
    vision_mask[0, 2:6] = True
    audio_mask[0, 8:11] = True
    video_mask[0, 12:20] = True
    outputs = model(
        input_ids=input_ids,
        vision_features=vision_features,
        vision_token_mask=vision_mask,
        audio_features=audio_features,
        audio_token_mask=audio_mask,
        video_features=video_features,
        video_token_mask=video_mask,
    )
    assert outputs.logits.shape == (1, 32, config.vocab_size)


@requires_torch_transformers
def test_image_features_alias_reaches_vision_projector() -> None:
    """Dataset emits image_*; model must accept it (not only vision_*)."""
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    config = _tiny_config()
    model = LingForCausalLM(config)
    model.train()
    input_ids = torch.randint(0, config.vocab_size, (1, 16))
    labels = input_ids.clone()
    image_features = torch.randn(1, 4, config.vision_hidden_size)
    mask = torch.zeros(1, 16, dtype=torch.bool)
    mask[0, 2:6] = True
    out = model(
        input_ids=input_ids,
        labels=labels,
        image_features=image_features,
        image_token_mask=mask,
    )
    out.loss.backward()
    assert model.model.vision_projector.proj[0].weight.grad is not None


def test_resolve_under_root_no_double_join(tmp_path) -> None:
    from pathlib import Path
    from ling_model.dataset import resolve_under_root

    root = tmp_path / "mm_data"
    man = root / "manifests" / "train.jsonl"
    man.parent.mkdir(parents=True)
    man.write_text("{}\n", encoding="utf-8")
    # cwd-relative path that already includes root prefix
    rel = Path("mm_data") / "manifests" / "train.jsonl"
    # emulate calling from repo root with data_root=mm_data and path=mm_data/manifests/...
    # by using tmp_path as cwd-equivalent via absolute paths
    assert resolve_under_root(root, "manifests/train.jsonl") == man
    assert resolve_under_root(root, man) == man
    # path already rooted under root as relative string
    rooted = Path(*root.parts[-1:]) / "manifests" / "train.jsonl"
    # When path exists relative to cwd it should not double-join; create symlink-like layout
    # by chdir into tmp_path
    import os

    old = os.getcwd()
    try:
        os.chdir(tmp_path)
        resolved = resolve_under_root(Path("mm_data"), Path("mm_data/manifests/train.jsonl"))
        assert resolved.exists()
        assert "mm_data/mm_data" not in str(resolved)
        assert resolve_under_root(Path("mm_data"), "manifests/train.jsonl").exists()
    finally:
        os.chdir(old)


@requires_torch_transformers
def test_video_projector_positions() -> None:
    import torch
    from ling_model.modeling_ling import LingVideoProjector

    config = _tiny_config(video_hidden_size=64, max_video_tokens_per_frame=4)
    proj = LingVideoProjector(config)
    x = torch.randn(2, 2, 4, 64)
    y = proj(x)
    assert y.shape == (2, 8, config.hidden_size)


@requires_torch_transformers
def test_multimodal_dataset_loads_features(tmp_path) -> None:
    import torch
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import ByteLevel
    from ling_model.dataset import LingMultimodalDataset, multimodal_collate_fn

    root = tmp_path
    (root / "features/image").mkdir(parents=True)
    (root / "manifests").mkdir(parents=True)
    torch.save(torch.randn(4, 8), root / "features/image/a.pt")
    row = {
        "text": "<|user|>x<|end_turn|><|assistant|><|image_start|><|image_end|> ok<|end_turn|>",
        "image_feature": "features/image/a.pt",
        "modality": "image",
    }
    (root / "manifests/train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    special = ["<pad>", "<|user|>", "<|assistant|>", "<|end_turn|>", "<|image_start|>", "<|image_end|>"]
    tok = Tokenizer(BPE(unk_token="<pad>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.train_from_iterator([row["text"]], trainer=BpeTrainer(vocab_size=100, special_tokens=special))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>")
    ds = LingMultimodalDataset(
        [root / "manifests/train.jsonl"],
        tokenizer=fast,
        data_root=root,
        block_size=64,
    )
    item = ds[0]
    assert "image_features" in item
    assert sum(item["image_token_mask"]) == 4  # auto-expanded to feature length
    batch = multimodal_collate_fn([item, item], pad_token_id=0)
    assert batch["image_features"].ndim == 3


@requires_torch_transformers
def test_multi_image_markers_align(tmp_path) -> None:
    """Two <|image_start|> pairs must both expand and get mask slots."""
    import torch
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import ByteLevel
    from ling_model.dataset import LingMultimodalDataset

    root = tmp_path
    (root / "raw/image").mkdir(parents=True)
    (root / "manifests").mkdir(parents=True)
    torch.save(torch.randn(3, 16, 16), root / "raw/image/a.pt")
    torch.save(torch.randn(3, 16, 16), root / "raw/image/b.pt")
    row = {
        "text": (
            "<|user|>x<|end_turn|><|assistant|>"
            "<|image_start|><|image_end|> and <|image_start|><|image_end|> ok<|end_turn|>"
        ),
        "image_paths": ["raw/image/a.pt", "raw/image/b.pt"],
        "modality": "image",
    }
    (root / "manifests/train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    special = [
        "<pad>",
        "<|user|>",
        "<|assistant|>",
        "<|end_turn|>",
        "<|image_start|>",
        "<|image_end|>",
    ]
    tok = Tokenizer(BPE(unk_token="<pad>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.train_from_iterator([row["text"]], trainer=BpeTrainer(vocab_size=100, special_tokens=special))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>")
    ds = LingMultimodalDataset(
        [root / "manifests/train.jsonl"],
        tokenizer=fast,
        data_root=root,
        block_size=256,
        image_patch_size=8,
        max_image_slots=64,
    )
    item = ds[0]
    assert sum(item["image_token_mask"]) == 8  # 2 images * 4 slots
    assert "pixel_values_list" in item
    assert len(item["pixel_values_list"]) == 2


@requires_torch_transformers
def test_truncate_crops_pixel_values(tmp_path) -> None:
    """After block_size truncate, pixel_values should shrink with kept slots."""
    import torch
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import ByteLevel
    from ling_model.dataset import LingMultimodalDataset, _image_slot_count

    root = tmp_path
    (root / "raw/image").mkdir(parents=True)
    (root / "manifests").mkdir(parents=True)
    torch.save(torch.randn(3, 64, 64), root / "raw/image/a.pt")
    row = {
        "text": "<|user|>x<|end_turn|><|assistant|><|image_start|><|image_end|> ok<|end_turn|>",
        "image_path": "raw/image/a.pt",
        "modality": "image",
    }
    (root / "manifests/train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    special = ["<pad>", "<|user|>", "<|assistant|>", "<|end_turn|>", "<|image_start|>", "<|image_end|>"]
    tok = Tokenizer(BPE(unk_token="<pad>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.train_from_iterator([row["text"]], trainer=BpeTrainer(vocab_size=80, special_tokens=special))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>")
    full = LingMultimodalDataset(
        [root / "manifests/train.jsonl"],
        tokenizer=fast,
        data_root=root,
        block_size=512,
        image_patch_size=8,
        max_image_slots=1024,
    )[0]
    n_full = sum(full["image_token_mask"])
    assert n_full == _image_slot_count(64, 64, 8)
    tiny = LingMultimodalDataset(
        [root / "manifests/train.jsonl"],
        tokenizer=fast,
        data_root=root,
        block_size=24,
        image_patch_size=8,
        max_image_slots=1024,
    )[0]
    n_keep = sum(tiny.get("image_token_mask", [False]))
    assert n_keep < n_full
    if n_keep > 0:
        h = int(tiny["pixel_values"].shape[-2])
        assert h <= 64
        assert _image_slot_count(h, tiny["pixel_values"].shape[-1], 8) >= n_keep


@requires_torch_transformers
def test_understand_requires_markers(tmp_path) -> None:
    """image_path without <|image_start|> must not invent understand slots."""
    import torch
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import ByteLevel
    from ling_model.dataset import LingMultimodalDataset

    root = tmp_path
    (root / "raw/image").mkdir(parents=True)
    (root / "manifests").mkdir(parents=True)
    torch.save(torch.randn(3, 16, 16), root / "raw/image/a.pt")
    # Gen-only text + image_path (common misconfig): must NOT create understand mask.
    row = {
        "text": "<|user|>draw<|end_turn|><|assistant|><|image_gen_start|><|image_gen_end|><|end_turn|>",
        "image_path": "raw/image/a.pt",
        "image_gen_path": "raw/image/a.pt",
        "modality": "image",
    }
    (root / "manifests/train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    special = [
        "<pad>",
        "<|user|>",
        "<|assistant|>",
        "<|end_turn|>",
        "<|image_start|>",
        "<|image_end|>",
        "<|image_gen_start|>",
        "<|image_gen_end|>",
    ]
    tok = Tokenizer(BPE(unk_token="<pad>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.train_from_iterator([row["text"]], trainer=BpeTrainer(vocab_size=100, special_tokens=special))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>")
    ds = LingMultimodalDataset(
        [root / "manifests/train.jsonl"],
        tokenizer=fast,
        data_root=root,
        block_size=128,
        image_patch_size=8,
        max_image_slots=64,
        skip_discrete_codes=True,
    )
    item = ds[0]
    assert "gen_pixel_values" in item
    assert "image_gen_token_mask" in item
    assert "pixel_values" not in item
    assert "image_token_mask" not in item


@requires_torch_transformers
def test_scalar_grid_meta_expands_to_token_ids() -> None:
    import torch
    from ling_model.dataset import _to_float_features

    feats, gh, gw, _ = _to_float_features(
        {"features": torch.randn(6, 8), "grid_h": 2, "grid_w": 3}
    )
    assert feats.shape == (6, 8)
    assert gh.tolist() == [0, 0, 0, 1, 1, 1]
    assert gw.tolist() == [0, 1, 2, 0, 1, 2]


@requires_torch_transformers
def test_audio_length_zero_skips_encode() -> None:
    """Collate placeholders with length=0 must not be encoded as real audio."""
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    model = LingForCausalLM(
        _tiny_config(
            use_online_audio_codec=True,
            audio_latent_dim=32,
            audio_frame_dim=16,
            mm_latent_mode="continuous",
            mm_gen_mode="flow",
        )
    )
    # Batch: real 4-frame sample + zero-length placeholder
    audio = torch.randn(2, 4, 16)
    lengths = torch.tensor([4, 0])
    emb, _, _, _, _ = model.model._encode_audio_variable(audio, lengths)
    assert emb.shape[0] == 2
    # Placeholder row stays near-zero (1 dummy slot of zeros)
    assert float(emb[1].abs().sum()) == 0.0


@requires_torch_transformers
def test_auto_expand_gen_codes(tmp_path) -> None:
    import torch
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import ByteLevel
    from ling_model.dataset import LingMultimodalDataset

    root = tmp_path
    (root / "codes/image").mkdir(parents=True)
    (root / "manifests").mkdir(parents=True)
    torch.save(torch.arange(5), root / "codes/image/c.pt")
    row = {
        "text": "<|user|>draw<|end_turn|><|assistant|><|image_gen_start|><|image_gen_end|><|end_turn|>",
        "image_codes": "codes/image/c.pt",
        "modality": "image",
    }
    (root / "manifests/train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    special = [
        "<pad>",
        "<|user|>",
        "<|assistant|>",
        "<|end_turn|>",
        "<|image_gen_start|>",
        "<|image_gen_end|>",
    ]
    tok = Tokenizer(BPE(unk_token="<pad>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.train_from_iterator([row["text"]], trainer=BpeTrainer(vocab_size=80, special_tokens=special))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>")
    ds = LingMultimodalDataset(
        [root / "manifests/train.jsonl"],
        tokenizer=fast,
        data_root=root,
        block_size=64,
        skip_discrete_codes=False,
    )
    item = ds[0]
    labels = item["image_labels"]
    supervised = [x for x in labels if x != -100]
    assert supervised == [0, 1, 2, 3, 4]


@requires_torch_transformers
def test_kv_cache_generation_step() -> None:
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    config = _tiny_config(recurrent_depth=1)
    model = LingForCausalLM(config)
    model.eval()
    input_ids = torch.randint(0, config.vocab_size, (1, 8))
    with torch.no_grad():
        out1 = model(input_ids=input_ids, use_cache=True)
        next_token = torch.argmax(out1.logits[:, -1:, :], dim=-1)
        out2 = model(
            input_ids=next_token,
            past_key_values=out1.past_key_values,
            use_cache=True,
            attention_mask=torch.ones(1, 9, dtype=torch.long),
        )
    assert out2.logits.shape[:2] == (1, 1)


@requires_torch_transformers
def test_chunked_long_context_forward() -> None:
    import torch
    from ling_model.modeling_ling import LingForCausalLM
    from ling_model.long_context import chunked_forward

    config = _tiny_config(local_window_size=16)
    model = LingForCausalLM(config)
    model.eval()
    ids = torch.randint(0, config.vocab_size, (1, 40))
    result = chunked_forward(model, ids, chunk_size=16)
    assert result["runtime_cache"].past_length() == 40


@requires_torch_transformers
def test_image_and_audio_codec() -> None:
    import torch
    from ling_model.image_codec import LingAudioCodec, LingImageCodec

    image_codec = LingImageCodec(latent_dim=32, patch_size=8, max_side=16, use_vq=False)
    images = torch.randn(2, 3, 16, 16)
    iout = image_codec(images)
    assert iout.latents.shape[:2] == (2, 4)
    assert iout.codes is None
    assert image_codec.decode_latents(iout.latents).shape == images.shape

    # Non-aligned / non-square: pad only, keep aspect (40x56 -> 5x7 tokens).
    odd = torch.randn(1, 3, 18, 18)
    oout = image_codec(odd)
    assert oout.latents.shape[1] == 9  # ceil(18/8)^2 = 3^2
    assert oout.recon.shape[-2:] == (24, 24)
    rect = torch.randn(1, 3, 16, 24)
    rout = image_codec(rect)
    assert rout.latents.shape[1] == 6  # 2x3
    assert rout.recon.shape[-2:] == (16, 24)

    vq = LingImageCodec(
        codebook_size=64, num_quantizers=2, latent_dim=32, patch_size=8, max_side=16, use_vq=True
    )
    vout = vq(images)
    assert vq.decode_codes(vout.codes, 16, 16).shape == images.shape

    audio_codec = LingAudioCodec(latent_dim=32, frame_dim=16, use_vq=False)
    frames = torch.randn(2, 10, 16)
    aout = audio_codec(frames)
    assert audio_codec.decode_latents(aout.latents).shape == frames.shape


@requires_torch_transformers
def test_native_pixel_and_lpips() -> None:
    import tempfile
    from pathlib import Path

    import numpy as np
    import torch
    from PIL import Image

    from ling_model.dataset import load_image_tensor, multimodal_collate_fn
    from ling_model.perceptual import LingLPIPS, image_reconstruction_loss

    # 24x20 native -> pad to 24x24 with patch=8.
    arr = np.arange(24 * 20 * 3, dtype=np.uint8).reshape(24, 20, 3)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "t.png"
        Image.fromarray(arr).save(path)
        t = load_image_tensor(path, patch_size=8, max_side=0, max_slots=10000)
        assert t.shape == (3, 24, 24)
        # Original 24x20 region preserved (no downsample).
        expected = torch.from_numpy(arr.astype("float32") / 255.0 * 2 - 1).permute(2, 0, 1)
        assert torch.allclose(t[:, :20, :20], expected[:, :20, :20], atol=1e-5)

        a = load_image_tensor(path, patch_size=8, max_side=0, max_slots=10000)
        b_arr = np.zeros((16, 16, 3), dtype=np.uint8)
        b_arr[:] = 10
        path2 = Path(td) / "u.png"
        Image.fromarray(b_arr).save(path2)
        b = load_image_tensor(path2, patch_size=8, max_side=0, max_slots=10000)
        batch = multimodal_collate_fn(
            [
                {"input_ids": [1, 2], "labels": [1, 2], "attention_mask": [1, 1], "pixel_values": a},
                {"input_ids": [1, 2], "labels": [1, 2], "attention_mask": [1, 1], "pixel_values": b},
            ],
            pad_token_id=0,
        )
        assert batch["pixel_values"].shape[0] == 2
        assert batch["pixel_hw"].tolist() == [[24, 24], [16, 16]]

    pred = torch.randn(1, 3, 32, 32, requires_grad=True)
    tgt = torch.randn(1, 3, 32, 32)
    lpips = LingLPIPS()
    loss, parts = image_reconstruction_loss(
        pred, tgt, perc_weight=0.1, grad_weight=0.05, lpips_weight=0.1, lpips_fn=lpips
    )
    assert "lpips" in parts
    loss.backward()
    assert pred.grad is not None
    # With torchvision installed, LPIPS should be live (non-zero on random tensors).
    assert lpips.available is True
    assert parts["lpips"] > 0.0


@requires_torch_transformers
def test_max_slots_and_patch_tradeoff() -> None:
    import torch
    from ling_model.dataset import _crop_to_max_slots, _image_slot_count

    img = torch.randn(3, 512, 512)
    # patch=8 => 64*64=4096; patch=16 => 32*32=1024
    assert _image_slot_count(512, 512, 8) == 4096
    assert _image_slot_count(512, 512, 16) == 1024
    cropped = _crop_to_max_slots(img, patch_size=8, max_slots=1000)
    n = _image_slot_count(cropped.shape[-2], cropped.shape[-1], 8)
    assert n <= 1000


@requires_torch_transformers
def test_generate_image_and_audio_latents() -> None:
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    config = _tiny_config(
        max_image_tokens=4,
        max_audio_tokens=3,
        use_online_image_codec=True,
        use_online_audio_codec=True,
        max_image_side=16,
        image_patch_size=8,
        image_latent_dim=32,
        audio_latent_dim=32,
        audio_frame_dim=16,
        mm_latent_mode="continuous",
        mm_gen_mode="flow",
        flow_steps=4,
    )
    model = LingForCausalLM(config)
    model.eval()
    prompt = torch.randint(0, config.vocab_size, (1, 6))
    img_z = model.generate_image_latents(prompt, num_tokens=4)
    aud_z = model.generate_audio_latents(prompt, num_tokens=3)
    assert img_z.shape == (1, 4, 32)
    assert aud_z.shape == (1, 3, 32)


@requires_torch_transformers
def test_flow_matching_module() -> None:
    import torch
    from ling_model.flow_matching import CondVelocityNet, euler_sample, flow_matching_loss

    net = CondVelocityNet(
        latent_dim=8, cond_dim=16, hidden_size=32, num_layers=1, num_heads=4, grid_size=2
    )
    z1 = torch.randn(2, 4, 8)
    cond = torch.randn(2, 4, 16)
    loss, n = flow_matching_loss(net, z1, cond)
    assert torch.isfinite(loss) and n == 8
    z = euler_sample(net, cond, steps=4, cfg_scale=1.0)
    assert z.shape == z1.shape
    z_cfg = euler_sample(net, cond, steps=4, cfg_scale=1.5)
    assert z_cfg.shape == z1.shape


@requires_torch_transformers
def test_local_window_mask_blocks_far_tokens() -> None:
    import torch
    from ling_model.modeling_ling import LingModel

    config = _tiny_config(local_window_size=4)
    model = LingModel(config)
    mask = model._make_causal_mask((1, 8), torch.float32, torch.device("cpu"))
    assert mask[0, 0, 7, 0] < 0
    assert mask[0, 0, 7, 7] == 0


def test_pack_token_ids() -> None:
    packed = pack_token_ids([[1, 2, 3], [4, 5]], block_size=4, eos_token_id=9)
    assert all(len(x) == 4 for x in packed)


def test_normalize_and_format_messages() -> None:
    text = format_messages(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
    )
    assert "<|user|>hi<|end_turn|>" in text
    record = normalize_record({"prompt": "q", "completion": "a"}, stage="sft")
    assert record["train_mask_roles"] == ["assistant"]
    mm = normalize_record(
        {"text": "draw", "image_token_ids": [1, 2, 3], "audio_token_ids": [4, 5]},
        stage="pretrain",
    )
    assert mm["image_token_ids"] == [1, 2, 3]


def test_build_sft_labels_fallback() -> None:
    class DummyTok:
        def encode(self, text, add_special_tokens=False):
            # Unknown specials -> empty; keep all-ignore (do not train user text).
            return []

    assert build_sft_labels([1, 2, 3], DummyTok(), train_roles=["assistant"]) == [-100, -100, -100]


@requires_torch_transformers
def test_token_balanced_multimodal_loss() -> None:
    """Flow image loss must not dominate text CE under limited data."""
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    model = LingForCausalLM(
        _tiny_config(
            loss_balance_by_tokens=True,
            image_loss_weight=0.5,
            use_online_image_codec=True,
            max_image_side=16,
            image_patch_size=8,
            image_latent_dim=32,
            mm_latent_mode="continuous",
            mm_gen_mode="flow",
            flow_steps=4,
        )
    )
    ids = torch.randint(0, 128, (1, 32))
    labels = ids.clone()
    mask = torch.zeros(1, 32, dtype=torch.bool)
    mask[0, 10:14] = True
    out = model(
        input_ids=ids,
        labels=labels,
        gen_pixel_values=torch.randn(1, 3, 16, 16),
        image_gen_token_mask=mask,
    )
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.loss_breakdown is not None
    assert out.loss_breakdown["n_text"] > 0
    assert "loss_image_flow" in out.loss_breakdown
    # n_image_flow counts latent elements (slots * dim), not just slots.
    assert out.loss_breakdown["n_image_flow"] == 4 * 32
    text_only = model(input_ids=ids, labels=labels).loss
    assert float(out.loss) < float(text_only) * 5.0


@requires_torch_transformers
def test_understand_batch_has_codec_not_flow() -> None:
    """Understand-only samples must train codec recon, not generative flow."""
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    model = LingForCausalLM(
        _tiny_config(
            use_online_image_codec=True,
            max_image_side=16,
            image_patch_size=8,
            image_latent_dim=32,
            mm_latent_mode="continuous",
            mm_gen_mode="flow",
            flow_steps=4,
        )
    )
    ids = torch.randint(0, 128, (1, 16))
    mask = torch.zeros(1, 16, dtype=torch.bool)
    mask[0, 2:6] = True
    out = model(
        input_ids=ids,
        labels=ids,
        pixel_values=torch.randn(1, 3, 16, 16),
        image_token_mask=mask,
    )
    bd = out.loss_breakdown or {}
    assert "loss_codec" in bd
    assert "loss_image_flow" not in bd


@requires_torch_transformers
def test_image_grid_reaches_projector() -> None:
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    model = LingForCausalLM(_tiny_config()).train()
    ids = torch.randint(0, 128, (1, 16))
    feats = torch.randn(1, 4, 64)
    mask = torch.zeros(1, 16, dtype=torch.bool)
    mask[0, 2:6] = True
    gh = torch.tensor([[0, 0, 1, 1]])
    gw = torch.tensor([[0, 1, 0, 1]])
    out = model(
        input_ids=ids,
        labels=ids,
        image_features=feats,
        image_token_mask=mask,
        image_grid_h=gh,
        image_grid_w=gw,
    )
    out.loss.backward()
    assert model.model.vision_projector.row_emb.weight.grad is not None


@requires_torch_transformers
def test_online_image_codec_end_to_end_grads() -> None:
    """Pixels -> continuous codec + flow loss; codec/flow params must receive grads."""
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    config = _tiny_config(
        use_online_image_codec=True,
        max_image_side=16,
        image_patch_size=8,
        image_latent_dim=32,
        vision_hidden_size=64,
        mm_latent_mode="continuous",
        use_vq=False,
        mm_gen_mode="flow",
        flow_steps=4,
    )
    model = LingForCausalLM(config).train()
    ids = torch.randint(0, 128, (1, 12))
    labels = ids.clone()
    mask = torch.zeros(1, 12, dtype=torch.bool)
    mask[0, 2:6] = True
    pixels = torch.randn(1, 3, 16, 16)
    out = model(
        input_ids=ids,
        labels=labels,
        # Understand inject + codec
        pixel_values=pixels,
        image_token_mask=mask,
        # Gen flow target
        gen_pixel_values=pixels.clone(),
        image_gen_token_mask=mask.clone(),
    )
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.codec_loss is not None
    assert "loss_image_flow" in (out.loss_breakdown or {})
    out.loss.backward()
    assert model.model.image_codec.patch_embed.weight.grad is not None
    assert model.image_flow.z_proj.weight.grad is not None


@requires_torch_transformers
def test_collate_keeps_image_mask_for_online_pixels() -> None:
    """Online path has pixel_values without image_features; mask must still collate."""
    import torch
    from ling_model.dataset import multimodal_collate_fn

    item = {
        "input_ids": [1, 2, 3, 4, 5, 6],
        "labels": [1, 2, 3, 4, 5, 6],
        "attention_mask": [1, 1, 1, 1, 1, 1],
        "modality_ids": [0, 0, 1, 1, 0, 0],
        "role_ids": [0, 0, 0, 0, 0, 0],
        "pixel_values": torch.randn(3, 16, 16),
        "image_token_mask": [False, False, True, True, False, False],
    }
    batch = multimodal_collate_fn([item], pad_token_id=0)
    assert "pixel_values" in batch
    assert "image_token_mask" in batch
    assert batch["image_token_mask"].dtype == torch.bool
    assert int(batch["image_token_mask"].sum()) == 2


@requires_torch_transformers
def test_generate_image_uses_codec_decode() -> None:
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    config = _tiny_config(
        use_online_image_codec=True,
        max_image_side=16,
        image_patch_size=8,
        image_latent_dim=32,
        mm_latent_mode="continuous",
        use_vq=False,
        mm_gen_mode="flow",
        flow_steps=4,
    )
    model = LingForCausalLM(config).eval()
    prompt = torch.randint(0, 128, (1, 4))
    with torch.no_grad():
        img = model.generate_image(prompt, num_tokens=4)
    assert img.shape == (1, 3, 16, 16)


def test_agent_stays_in_text_stream() -> None:
    encoded = encode_action({"action": "click", "target": {"x": 0.25, "y": 0.5}}, coordinate_bins=100)
    decoded = decode_action(encoded["action_id"], coordinates=encoded["coordinates"], coordinate_bins=100)
    text = build_agent_turn("open settings", actions=[decoded])
    assert parse_action_text(text)["action"] == "click"
