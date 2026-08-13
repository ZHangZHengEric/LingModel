"""Evaluation helpers: perplexity, needle probe, generation smoke."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import torch
from torch.nn import functional as F


@torch.no_grad()
def sequence_nll(
    model,
    input_ids: torch.LongTensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> float:
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
    return float(outputs.loss.item())


@torch.no_grad()
def batch_perplexity(model, sequences: Sequence[torch.LongTensor]) -> float:
    losses = []
    for seq in sequences:
        if seq.dim() == 1:
            seq = seq.unsqueeze(0)
        losses.append(sequence_nll(model, seq))
    mean_nll = sum(losses) / max(len(losses), 1)
    return float(torch.exp(torch.tensor(mean_nll)).item())


def make_needle_example(
    vocab_size: int,
    context_len: int,
    needle_id: int,
    needle_pos: int,
    ask_len: int = 4,
    pad_id: int = 0,
    device: Optional[torch.device] = None,
) -> tuple[torch.LongTensor, torch.LongTensor]:
    """Build a synthetic needle-in-haystack example."""
    device = device or torch.device("cpu")
    ctx = torch.randint(1, max(2, vocab_size // 4), (1, context_len), device=device)
    ctx[0, needle_pos] = needle_id
    ask = torch.full((1, ask_len), pad_id, device=device, dtype=torch.long)
    ask[0, -1] = needle_id  # ask token pattern; eval checks next-token after ask[:-1]
    return ctx, ask


@torch.no_grad()
def generation_smoke(model, prompt_ids: torch.LongTensor, max_new_tokens: int = 8) -> List[int]:
    """Greedy decode without relying on HF Cache object quirks."""
    from .cache import LingRuntimeCache

    model.model._runtime_cache = LingRuntimeCache()
    ids = prompt_ids
    past = None
    for _ in range(max_new_tokens):
        if past is None:
            out = model(input_ids=ids, use_cache=True)
        else:
            out = model(
                input_ids=ids[:, -1:],
                past_key_values=past,
                attention_mask=torch.ones(
                    ids.shape[0], ids.shape[1], device=ids.device, dtype=torch.long
                ),
                use_cache=True,
            )
        past = out.past_key_values
        next_id = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=-1)
    return ids[0].tolist()
