"""Backbone adapters: production Hugging Face LLM and an offline tiny test model."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from ..config import BackboneConfig
from .lora import inject_lora, mark_only_lora_trainable


class TinyCausalBackbone(nn.Module):
    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=config.hidden_size, vocab_size=config.vocab_size)
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_size,
            nhead=max(1, config.hidden_size // 32),
            dim_feedforward=config.hidden_size * 4,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embedding

    def forward(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = True,
        use_cache: bool = False,
        **_: Any,
    ):
        hidden = self.embedding(input_ids) if inputs_embeds is None else inputs_embeds
        length = hidden.shape[1]
        causal = torch.triu(
            torch.ones((length, length), device=hidden.device, dtype=torch.bool), diagonal=1
        )
        padding = attention_mask == 0 if attention_mask is not None else None
        hidden = self.norm(self.layers(hidden, mask=causal, src_key_padding_mask=padding))
        return SimpleNamespace(
            last_hidden_state=hidden,
            hidden_states=(hidden,) if output_hidden_states else None,
            logits=self.lm_head(hidden),
            past_key_values=None,
        )


def load_backbone(config: BackboneConfig) -> nn.Module:
    if config.backend == "tiny":
        if not config.allow_random_init:
            raise ValueError("tiny backbone is randomly initialized and requires allow_random_init=true")
        model: nn.Module = TinyCausalBackbone(config)
    else:
        try:
            from transformers import AutoModelForCausalLM
        except ImportError as error:
            raise RuntimeError("transformers is required for backbone.backend='hf'") from error
        model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            trust_remote_code=config.trust_remote_code,
            attn_implementation=config.attention_implementation,
        )
        actual = int(model.config.hidden_size)
        if actual != config.hidden_size:
            raise ValueError(
                f"Configured backbone hidden_size={config.hidden_size}, but {config.model_name} has {actual}"
            )
        actual_vocab = int(model.config.vocab_size)
        if actual_vocab != config.vocab_size:
            raise ValueError(
                f"Configured vocab_size={config.vocab_size}, but {config.model_name} has {actual_vocab}"
            )
        if bool(getattr(model.config, "is_encoder_decoder", False)):
            raise ValueError("V1 requires a decoder-only causal language model")
        supported_context = int(getattr(model.config, "max_position_embeddings", 0) or 0)
        if supported_context and config.max_sequence_length > supported_context:
            raise ValueError(
                f"Configured max_sequence_length={config.max_sequence_length} exceeds "
                f"{config.model_name} max_position_embeddings={supported_context}"
            )
        if config.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
    if config.freeze:
        model.requires_grad_(False)
    elif config.tuning_mode == "lora":
        inject_lora(
            model,
            targets=config.lora_targets,
            rank=config.lora_rank,
            alpha=config.lora_alpha,
            dropout=config.lora_dropout,
        )
        mark_only_lora_trainable(model)
    elif config.tuning_mode == "frozen":
        model.requires_grad_(False)
    return model


class ByteTokenizer:
    """Deterministic tokenizer for offline tests; production uses the LLM tokenizer."""

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    vocab_size = 256

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [3 + (byte % 253) for byte in text.encode("utf-8")]
        return ([self.bos_token_id] + ids + [self.eos_token_id]) if add_special_tokens else ids

    def decode(self, ids: list[int]) -> str:
        values = bytes((value - 3) % 253 for value in ids if value >= 3)
        return values.decode("utf-8", errors="replace")


def load_tokenizer(config: BackboneConfig):
    if config.backend == "tiny":
        return ByteTokenizer()
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise RuntimeError("transformers is required for backbone.backend='hf'") from error
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name, trust_remote_code=config.trust_remote_code, use_fast=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer
