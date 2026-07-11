from __future__ import annotations

import json
from pathlib import Path

from ling_model.configuration_ling import LingConfig
from ling_model.data import pack_token_ids


ROOT = Path(__file__).resolve().parents[1]


def test_model_configs_are_valid() -> None:
    config_paths = sorted((ROOT / "configs" / "model").glob("ling_*.json"))
    assert {path.name for path in config_paths} == {
        "ling_40m.json",
        "ling_63m.json",
        "ling_156m.json",
        "ling_1b.json",
        "ling_8b.json",
    }
    for path in config_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        config = LingConfig(**data)
        assert config.model_type == "ling"
        assert config.hidden_size % config.num_attention_heads == 0
        assert config.num_attention_heads % config.num_key_value_heads == 0
        head_dim = config.hidden_size // config.num_attention_heads
        # Prefer Tensor-Core-friendly head dims (8-aligned; we standardize on 64/128).
        assert head_dim in {64, 128}, f"{path.name}: head_dim={head_dim}"
        assert config.hidden_size % 64 == 0, f"{path.name}: hidden_size not 64-aligned"
        assert 32000 <= config.vocab_size <= 131072, f"{path.name}: vocab out of recommended range"
        assert config.vocab_size == 65536, f"{path.name}: project default vocab is 65536"
        assert config.flow_hidden_size > 0 and config.flow_hidden_size <= config.hidden_size
        assert config.flow_max_tokens > 0
        assert 2.0 <= config.intermediate_size / config.hidden_size <= 4.0
        assert config.block_size in {512, 1024}
        assert config.num_segment_slots > 0
        assert config.retrieval_top_k > 0
        assert config.retrieval_top_k >= config.retrieval_top_k_min
        assert config.enable_image_head is True
        assert config.enable_audio_head is True
        assert config.enable_video_head is False
        assert config.num_retrieval_distance_buckets > 0
        assert not hasattr(config, "enable_action_head") or "enable_action_head" not in data


def test_model_config_scale_order_meta() -> None:
    """Configs are scale *classes*; sizes need only be ordered, not exact integers."""
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    order = ["ling_40m.json", "ling_63m.json", "ling_156m.json", "ling_1b.json", "ling_8b.json"]
    totals = []
    for name in order:
        cfg = LingConfig.from_json_file(str(ROOT / "configs" / "model" / name))
        with torch.device("meta"):
            model = LingForCausalLM(cfg)
        totals.append(sum(p.numel() for p in model.parameters()))
    assert totals == sorted(totals)
    # Loose bands matching renamed files (V=65536).
    assert 35e6 <= totals[0] <= 45e6   # ~40M
    assert 55e6 <= totals[1] <= 70e6   # ~63M
    assert 140e6 <= totals[2] <= 170e6  # ~156M
    assert 0.9e9 <= totals[3] <= 1.3e9  # ~1.1B
    assert 6.5e9 <= totals[4] <= 9e9    # ~7.7B / ling_8b
    for name in order:
        cfg = LingConfig.from_json_file(str(ROOT / "configs" / "model" / name))
        assert cfg.vocab_size == 65536


def test_deepspeed_configs_cover_zero2_and_zero3() -> None:
    zero2 = json.loads((ROOT / "configs" / "deepspeed" / "zero2.json").read_text())
    zero3 = json.loads((ROOT / "configs" / "deepspeed" / "zero3.json").read_text())
    assert zero2["zero_optimization"]["stage"] == 2
    assert zero3["zero_optimization"]["stage"] == 3
    assert zero2["gradient_accumulation_steps"] == "auto"
    assert zero3["train_micro_batch_size_per_gpu"] == "auto"


def test_train_stage_configs_exist() -> None:
    stages = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in (ROOT / "configs" / "train").glob("*.json")
    }
    assert set(stages) == {"pretrain", "sft", "posttrain"}
    assert stages["pretrain"]["learning_rate"] > stages["sft"]["learning_rate"]
    assert stages["posttrain"]["learning_rate"] < stages["sft"]["learning_rate"]
    assert stages["pretrain"]["pack_documents"] is True
    assert stages["sft"]["pack_documents"] is False
    for stage in stages.values():
        assert "report_to" in stage
        assert "tensorboard" in stage["report_to"]


def test_train_monitor_helpers() -> None:
    import sys
    from types import SimpleNamespace

    sys.path.insert(0, str(ROOT / "scripts"))
    import train as train_mod  # noqa: E402

    assert train_mod._resolve_report_to(SimpleNamespace(report_to=None), {"report_to": ["wandb"]}) == [
        "wandb"
    ]
    assert train_mod._resolve_report_to(SimpleNamespace(report_to=["none"]), {}) == []
    assert train_mod._resolve_report_to(SimpleNamespace(report_to=None), {}) == ["tensorboard"]

    metrics = train_mod._loss_monitor_metrics(
        {"loss_text": 2.0, "loss_image_flow": 1.0, "n_text": 10.0, "n_image_flow": 5.0, "loss": 3.0}
    )
    assert metrics["train/loss_text"] == 2.0
    assert abs(metrics["train/ratio_loss_image_flow_over_text"] - 0.5) < 1e-6
    assert abs(metrics["train/share_mm_tokens"] - 1 / 3) < 1e-6


def test_pack_utility_used_by_pretrain() -> None:
    packed = pack_token_ids([[1, 2], [3]], block_size=4, eos_token_id=0)
    assert packed
    assert all(len(block) == 4 for block in packed)
