"""Chunked long-context inference helpers.

Local attention stays O(window^2); retrieval uses the compact slot index + token
bank, so long sequences can be processed in chunks without materializing a full
seq x seq matrix for the entire context.
"""

from __future__ import annotations

from typing import List, Optional

import torch

from .cache import LingRuntimeCache
from .modeling_ling import LingForCausalLM


@torch.no_grad()
def chunked_forward(
    model: LingForCausalLM,
    input_ids: torch.LongTensor,
    chunk_size: Optional[int] = None,
    attention_mask: Optional[torch.Tensor] = None,
    modality_ids: Optional[torch.Tensor] = None,
    role_ids: Optional[torch.Tensor] = None,
) -> dict:
    """Run a long sequence in chunks, carrying KV + retrieval bank."""
    chunk_size = chunk_size or model.config.local_window_size or 2048
    batch, seq_len = input_ids.shape
    device = input_ids.device
    if attention_mask is None:
        attention_mask = torch.ones((batch, seq_len), dtype=torch.long, device=device)

    model.model._runtime_cache = LingRuntimeCache()
    past = None
    last_logits = None
    gates: List[torch.Tensor] = []
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        chunk = input_ids[:, start:end]
        # Full mask up to current end for HF-style caching.
        mask = attention_mask[:, :end]
        kwargs = {}
        if modality_ids is not None:
            kwargs["modality_ids"] = modality_ids[:, start:end]
        if role_ids is not None:
            kwargs["role_ids"] = role_ids[:, start:end]
        out = model(
            input_ids=chunk,
            attention_mask=mask,
            past_key_values=past,
            use_cache=True,
            **kwargs,
        )
        past = out.past_key_values
        last_logits = out.logits
        if out.retrieval_gates:
            gates.extend(list(out.retrieval_gates))
    return {
        "logits": last_logits,
        "past_key_values": past,
        "runtime_cache": getattr(model.model, "_runtime_cache", None),
        "retrieval_gates": gates,
    }


@torch.no_grad()
def needle_retrieval_score(
    model: LingForCausalLM,
    context_ids: torch.LongTensor,
    needle_token_id: int,
    ask_ids: torch.LongTensor,
    chunk_size: Optional[int] = None,
) -> float:
    """Simple long-context probe: hide a needle token early, ask at the end.

    Returns the probability assigned to `needle_token_id` at the final position.
    """
    seq = torch.cat([context_ids, ask_ids], dim=1)
    result = chunked_forward(model, seq, chunk_size=chunk_size)
    logits = result["logits"][:, -1, :]
    probs = torch.softmax(logits.float(), dim=-1)
    return float(probs[0, needle_token_id].item())
