"""Runtime cache for long-context decode and chunked inference.

Keeps retrieval indexes (slots) and an embedding-level token bank so generate()
can retrieve historical blocks without re-materializing full dense attention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass
class LingRuntimeCache:
    past_key_values: Optional[Tuple[Tuple[torch.Tensor, ...], ...]] = None
    segment_slots: Optional[torch.Tensor] = None  # [B, num_slots, H]
    slot_block_ids: Optional[torch.Tensor] = None  # [B, num_slots]
    token_bank: Optional[torch.Tensor] = None  # [B, L, H] embedding-level bank
    token_segment_ids: Optional[torch.Tensor] = None  # [B, L]
    token_mask: Optional[torch.Tensor] = None  # [B, L]
    recurrent_memory: Optional[torch.Tensor] = None  # [B, M, H]

    def past_length(self) -> int:
        if self.token_bank is None:
            return 0
        return int(self.token_bank.shape[1])

    def append_tokens(
        self,
        token_embeds: torch.Tensor,
        segment_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> "LingRuntimeCache":
        if self.token_bank is None:
            self.token_bank = token_embeds
            self.token_segment_ids = segment_ids
            self.token_mask = attention_mask
        else:
            self.token_bank = torch.cat([self.token_bank, token_embeds], dim=1)
            self.token_segment_ids = torch.cat([self.token_segment_ids, segment_ids], dim=1)
            self.token_mask = torch.cat([self.token_mask, attention_mask], dim=1)
        return self

    def with_slots(
        self,
        segment_slots: torch.Tensor,
        slot_block_ids: torch.Tensor,
        recurrent_memory: torch.Tensor,
    ) -> "LingRuntimeCache":
        self.segment_slots = segment_slots
        self.slot_block_ids = slot_block_ids
        self.recurrent_memory = recurrent_memory
        return self

    def reorder(self, beam_idx: torch.Tensor) -> "LingRuntimeCache":
        def _sel(x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if x is None:
                return None
            return x.index_select(0, beam_idx.to(x.device))

        past = None
        if self.past_key_values is not None:
            past = tuple(
                tuple(p.index_select(0, beam_idx.to(p.device)) for p in layer)
                for layer in self.past_key_values
            )
        return LingRuntimeCache(
            past_key_values=past,
            segment_slots=_sel(self.segment_slots),
            slot_block_ids=_sel(self.slot_block_ids),
            token_bank=_sel(self.token_bank),
            token_segment_ids=_sel(self.token_segment_ids),
            token_mask=_sel(self.token_mask),
            recurrent_memory=_sel(self.recurrent_memory),
        )
