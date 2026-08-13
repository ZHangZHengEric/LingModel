"""PyTorch/Transformers implementation of LingModel.

Research v0 aligned with docs/model-design.md:
- Recent local causal attention
- Segment slots as internal retrieval index
- Learned retrieval gate + token-block retrieval
- Streaming recurrent memory
- Hybrid position encoding
- Shared recurrent trunk
- Multi-head outputs (text / action / image / state / memory / coordinate)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast, ModelOutput

from .cache import LingRuntimeCache
from .configuration_ling import LingConfig
from .flow_matching import CondVelocityNet, euler_sample, flow_matching_loss
from .image_codec import LingAudioCodec, LingImageCodec
from .perceptual import LingLPIPS, audio_reconstruction_loss, image_reconstruction_loss


def _log_bucket(distance: torch.Tensor, num_buckets: int) -> torch.Tensor:
    """Map non-negative distances into log-spaced buckets in [0, num_buckets-1]."""
    distance = distance.clamp(min=0)
    max_exact = num_buckets // 2
    is_small = distance < max_exact
    # Avoid log(0); large distances compress into the upper half of buckets.
    large = (
        max_exact
        + (
            torch.log(distance.clamp(min=1).float() / max_exact)
            / math.log(max(2.0, float(num_buckets)))
            * (num_buckets - max_exact)
        ).long()
    )
    large = large.clamp(max=num_buckets - 1)
    return torch.where(is_small, distance.long(), large)


@dataclass
class LingModelOutput(ModelOutput):
    last_hidden_state: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.Tensor, ...], ...]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    segment_slots: Optional[torch.FloatTensor] = None
    slot_block_ids: Optional[torch.LongTensor] = None
    recurrent_memory: Optional[torch.FloatTensor] = None
    retrieval_gates: Optional[Tuple[torch.FloatTensor, ...]] = None
    runtime_cache: Optional[LingRuntimeCache] = None
    codec_loss: Optional[torch.FloatTensor] = None
    image_latents: Optional[torch.FloatTensor] = None
    audio_latents: Optional[torch.FloatTensor] = None
    image_recon: Optional[torch.FloatTensor] = None
    audio_recon: Optional[torch.FloatTensor] = None
    image_codes: Optional[torch.LongTensor] = None
    audio_codes: Optional[torch.LongTensor] = None


@dataclass
class LingCausalLMOutput(CausalLMOutputWithPast):
    image_logits: Optional[torch.FloatTensor] = None
    audio_logits: Optional[torch.FloatTensor] = None
    video_logits: Optional[torch.FloatTensor] = None
    image_latents_pred: Optional[torch.FloatTensor] = None
    audio_latents_pred: Optional[torch.FloatTensor] = None
    segment_slots: Optional[torch.FloatTensor] = None
    recurrent_memory: Optional[torch.FloatTensor] = None
    retrieval_gates: Optional[Tuple[torch.FloatTensor, ...]] = None
    runtime_cache: Optional[LingRuntimeCache] = None
    loss_breakdown: Optional[Dict[str, float]] = None
    codec_loss: Optional[torch.FloatTensor] = None
    reconstructed_images: Optional[torch.FloatTensor] = None


class LingRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        return self.weight * hidden_states


class LingRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [batch, seq]
        freqs = torch.einsum("bi,j->bij", position_ids.float(), self.inv_freq.to(position_ids.device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos()[:, None, :, :], emb.sin()[:, None, :, :]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, seq_len, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, seq_len, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, seq_len, head_dim)


class LingSegmentSlotter(nn.Module):
    """Learned summary tokens per token block (internal retrieval index)."""

    def __init__(self, config: LingConfig) -> None:
        super().__init__()
        self.block_size = config.block_size
        self.num_segment_slots = config.num_segment_slots
        self.slot_queries = nn.Parameter(
            torch.randn(config.num_segment_slots, config.hidden_size) * config.initializer_range
        )
        self.segment_pos_emb = nn.Embedding(config.num_segment_buckets, config.hidden_size)
        self.norm = LingRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        segment_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (slots [B, num_blocks * S, H], block_ids [B, num_blocks * S])."""
        batch, seq_len, hidden = hidden_states.shape
        block_size = self.block_size
        num_blocks = math.ceil(seq_len / block_size)
        padded_len = num_blocks * block_size
        if padded_len != seq_len:
            pad = hidden_states.new_zeros(batch, padded_len - seq_len, hidden)
            hidden_states = torch.cat([hidden_states, pad], dim=1)
            if attention_mask is not None:
                mask_pad = attention_mask.new_zeros(batch, padded_len - seq_len)
                attention_mask = torch.cat([attention_mask, mask_pad], dim=1)

        blocks = hidden_states.view(batch, num_blocks, block_size, hidden)
        queries = self.slot_queries[None, None, :, :].expand(batch, num_blocks, -1, -1)
        scores = torch.einsum("bnth,bnsh->bnst", blocks, queries)
        scores = scores / math.sqrt(hidden)
        if attention_mask is not None:
            block_mask = attention_mask.view(batch, num_blocks, block_size)[:, :, None, :]
            scores = scores.masked_fill(block_mask == 0, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1)
        slots = torch.einsum("bnst,bnth->bnsh", weights, blocks)

        if segment_ids is None:
            segment_ids = torch.arange(num_blocks, device=hidden_states.device)
            segment_ids = segment_ids.unsqueeze(0).expand(batch, -1)
        else:
            # Take first token's segment id per block.
            if segment_ids.shape[1] < padded_len:
                seg_pad = segment_ids.new_zeros(batch, padded_len - segment_ids.shape[1])
                segment_ids = torch.cat([segment_ids, seg_pad], dim=1)
            segment_ids = segment_ids.view(batch, num_blocks, block_size)[:, :, 0]

        seg_bucket = segment_ids.clamp(0, self.segment_pos_emb.num_embeddings - 1)
        slots = slots + self.segment_pos_emb(seg_bucket).unsqueeze(2)
        slots = self.norm(slots.reshape(batch, num_blocks * self.num_segment_slots, hidden))

        block_ids = (
            torch.arange(num_blocks, device=hidden_states.device)
            .view(1, num_blocks, 1)
            .expand(batch, num_blocks, self.num_segment_slots)
            .reshape(batch, num_blocks * self.num_segment_slots)
        )
        return slots, block_ids


class LingRecurrentMemory(nn.Module):
    """Streaming memory updated once per completed token block."""

    def __init__(self, config: LingConfig) -> None:
        super().__init__()
        self.memory_size = config.recurrent_memory_size
        self.hidden_size = config.hidden_size
        self.input_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.update_gate = nn.Linear(config.hidden_size * 2, config.hidden_size)
        self.candidate = nn.Linear(config.hidden_size * 2, config.hidden_size)
        self.age_emb = nn.Embedding(config.num_memory_age_buckets, config.hidden_size)
        self.norm = LingRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.register_buffer(
            "init_memory",
            torch.zeros(1, config.recurrent_memory_size, config.hidden_size),
            persistent=False,
        )

    def initial_state(self, batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.init_memory.expand(batch, -1, -1).to(device=device, dtype=dtype).clone()

    def forward(
        self,
        segment_slots: torch.Tensor,
        num_blocks: int,
        slots_per_block: int,
        prev_memory: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return final memory after processing ``num_blocks`` (legacy API)."""
        snapshots = self.causal_snapshots(
            segment_slots, num_blocks, slots_per_block, prev_memory=prev_memory
        )
        return snapshots[:, -1]

    def causal_snapshots(
        self,
        segment_slots: torch.Tensor,
        num_blocks: int,
        slots_per_block: int,
        prev_memory: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Memory available *before* each block (causal).

        Returns ``[B, num_blocks + 1, M, H]`` where index ``b`` is the memory
        state after completing blocks ``0..b-1`` (i.e. what tokens in block ``b``
        may read). Index ``num_blocks`` is the state after the last block.
        """
        batch = segment_slots.shape[0]
        device = segment_slots.device
        dtype = segment_slots.dtype
        memory = (
            prev_memory
            if prev_memory is not None
            else self.initial_state(batch, device, dtype)
        )
        snaps = [memory]
        if num_blocks <= 0:
            return torch.stack(snaps, dim=1)

        slots = segment_slots.view(batch, num_blocks, slots_per_block, self.hidden_size)
        for block_idx in range(num_blocks):
            block_summary = self.input_proj(slots[:, block_idx].mean(dim=1))  # [B, H]
            summary = block_summary[:, None, :].expand(-1, self.memory_size, -1)
            gate_in = torch.cat([memory, summary], dim=-1)
            gate = torch.sigmoid(self.update_gate(gate_in))
            cand = torch.tanh(self.candidate(gate_in))
            memory = gate * memory + (1.0 - gate) * cand
            age = torch.full(
                (batch, self.memory_size),
                fill_value=min(block_idx, self.age_emb.num_embeddings - 1),
                device=device,
                dtype=torch.long,
            )
            memory = self.norm(memory + self.age_emb(age))
            snaps.append(memory)
        return torch.stack(snaps, dim=1)


class LingAttention(nn.Module):
    def __init__(self, config: LingConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.rotary_emb = LingRotaryEmbedding(self.head_dim, config.rope_theta)
        self.dropout = nn.Dropout(config.attention_dropout)
        self.has_retrieval = (
            config.retrieval_layer_interval > 0
            and (layer_idx + 1) % config.retrieval_layer_interval == 0
        )
        if self.has_retrieval:
            # Adaptive retrieval bandwidth: gate + soft top-k budget.
            self.retrieval_gate = nn.Linear(self.hidden_size, 2)
            self.retrieval_query = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
            self.slot_key = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
            self.block_k = nn.Linear(
                self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
            )
            self.block_v = nn.Linear(
                self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
            )
            self.retrieval_o = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
            self.distance_bias = nn.Embedding(config.num_retrieval_distance_buckets, 1)

    def _shape(self, tensor: torch.Tensor, seq_len: int, heads: int) -> torch.Tensor:
        return tensor.view(tensor.shape[0], seq_len, heads, self.head_dim).transpose(1, 2)

    def _local_attention(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        batch, seq_len, _ = hidden_states.shape
        query_states = self._shape(self.q_proj(hidden_states), seq_len, self.num_heads)
        key_states = self._shape(self.k_proj(hidden_states), seq_len, self.num_key_value_heads)
        value_states = self._shape(self.v_proj(hidden_states), seq_len, self.num_key_value_heads)
        cos, sin = self.rotary_emb(position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)
        present = (key_states, value_states) if use_cache else None

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3))
        attn_weights = attn_weights / math.sqrt(self.head_dim)
        if attention_mask is not None:
            # attention_mask may be [B,1,Q,K]; align to actual key length.
            key_len = attn_weights.shape[-1]
            if attention_mask.shape[-1] != key_len:
                if attention_mask.shape[-1] > key_len:
                    attention_mask = attention_mask[..., -key_len:]
                else:
                    pad = attention_mask.new_zeros(
                        *attention_mask.shape[:-1], key_len - attention_mask.shape[-1]
                    )
                    attention_mask = torch.cat([pad, attention_mask], dim=-1)
            attn_weights = attn_weights + attention_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = self.dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.o_proj(attn_output), present

    def _token_block_retrieval(
        self,
        hidden_states: torch.Tensor,
        query_states: torch.Tensor,
        segment_slots: torch.Tensor,
        slot_block_ids: torch.Tensor,
        token_hidden_states: torch.Tensor,
        token_segment_ids: torch.Tensor,
        query_segment_ids: torch.Tensor,
        attention_mask_1d: Optional[torch.Tensor],
        query_absolute_positions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Score slots -> select top-k blocks -> attend raw tokens in those blocks.

        Causal: a query at absolute position ``t`` may only retrieve bank tokens
        with position ``<= t`` (and completed prior blocks preferentially via
        segment distance). This prevents full-sequence training from leaking
        future tokens into retrieval — a silent train/infer mismatch.
        """
        batch, seq_len, hidden_dim = hidden_states.shape
        block_size = self.config.block_size
        num_blocks = max(1, math.ceil(token_hidden_states.shape[1] / block_size))

        gate_logits = self.retrieval_gate(hidden_states)  # [B, T, 2]
        gate = torch.sigmoid(gate_logits[..., 0:1])
        k_min = self.config.retrieval_top_k_min
        k_max = self.config.retrieval_top_k
        bandwidth = k_min + torch.sigmoid(gate_logits[..., 1:2]) * max(0, k_max - k_min)
        # Per-token budget; use batch mean only to pick a shared integer k for topk.
        if attention_mask_1d is not None and attention_mask_1d.shape[-1] == seq_len:
            valid = attention_mask_1d.to(bandwidth.dtype).unsqueeze(-1)
            denom = valid.sum().clamp(min=1.0)
            mean_bw = (bandwidth * valid).sum() / denom
            mean_gate = (gate * valid).sum() / denom
        else:
            mean_bw = bandwidth.mean()
            mean_gate = gate.mean()
        effective_k = int(torch.clamp(mean_bw.round(), min=k_min, max=k_max).item())
        if effective_k <= 0 or mean_gate < self.config.retrieval_gate_threshold:
            return hidden_states.new_zeros(batch, seq_len, hidden_dim), gate

        q = self.retrieval_query(hidden_states)  # [B, T, H]
        slot_keys = self.slot_key(segment_slots)  # [B, S, H]
        slot_scores = torch.einsum("bth,bsh->bts", q, slot_keys) / math.sqrt(hidden_dim)

        # Drop slots from blocks that start after the query (future blocks).
        if query_absolute_positions is None:
            query_absolute_positions = (
                query_segment_ids.long() * block_size
            )  # block start approx
        # Max bank position each query may see.
        max_pos = query_absolute_positions.long()  # [B, T]
        max_block = (max_pos // block_size).clamp(min=0)  # inclusive current block

        block_scores = hidden_states.new_full(
            (batch, seq_len, num_blocks), torch.finfo(hidden_states.dtype).min
        )
        for b in range(num_blocks):
            mask = slot_block_ids == b  # [B, S]
            if not mask.any():
                continue
            masked = slot_scores.masked_fill(~mask[:, None, :], torch.finfo(slot_scores.dtype).min)
            scores_b = masked.max(dim=-1).values
            # Only retrieve *completed* past blocks. Current-block slots are pooled
            # non-causally over the full block, so allowing them leaks future tokens.
            not_past = max_block <= b
            scores_b = scores_b.masked_fill(not_past, torch.finfo(scores_b.dtype).min)
            block_scores[:, :, b] = scores_b

        top_k = min(effective_k, num_blocks)
        _, top_blocks = torch.topk(block_scores, top_k, dim=-1)  # [B, T, K]

        tok_len = token_hidden_states.shape[1]
        padded_len = num_blocks * block_size
        if padded_len != tok_len:
            pad = token_hidden_states.new_zeros(batch, padded_len - tok_len, hidden_dim)
            token_hidden_states = torch.cat([token_hidden_states, pad], dim=1)
            if attention_mask_1d is not None:
                mask_pad = attention_mask_1d.new_zeros(batch, padded_len - tok_len)
                attention_mask_1d = torch.cat([attention_mask_1d, mask_pad], dim=1)
            seg_pad = token_segment_ids.new_zeros(batch, padded_len - token_segment_ids.shape[1])
            token_segment_ids = torch.cat([token_segment_ids, seg_pad], dim=1)

        blocks = token_hidden_states.view(batch, num_blocks, block_size, hidden_dim)
        block_seg = token_segment_ids.view(batch, num_blocks, block_size)[:, :, 0]
        if attention_mask_1d is not None:
            block_token_mask = attention_mask_1d.view(batch, num_blocks, block_size)
        else:
            block_token_mask = None

        batch_idx = torch.arange(batch, device=hidden_states.device)[:, None, None]
        selected = blocks[batch_idx, top_blocks]
        selected = selected.reshape(batch, seq_len, top_k * block_size, hidden_dim)

        query_seg = query_segment_ids
        selected_seg = block_seg[batch_idx, top_blocks]  # [B, T, K]
        distance = (query_seg.unsqueeze(-1) - selected_seg).abs()
        dist_bucket = _log_bucket(distance, self.config.num_retrieval_distance_buckets)
        dist_bias = self.distance_bias(dist_bucket).squeeze(-1)  # [B, T, K]
        dist_bias = dist_bias.unsqueeze(-1).expand(-1, -1, -1, block_size)
        dist_bias = dist_bias.reshape(batch, seq_len, top_k * block_size)

        r_k = self._shape(
            self.block_k(selected.reshape(batch * seq_len, top_k * block_size, hidden_dim)),
            top_k * block_size,
            self.num_key_value_heads,
        ).view(batch, seq_len, self.num_key_value_heads, top_k * block_size, self.head_dim)
        r_v = self._shape(
            self.block_v(selected.reshape(batch * seq_len, top_k * block_size, hidden_dim)),
            top_k * block_size,
            self.num_key_value_heads,
        ).view(batch, seq_len, self.num_key_value_heads, top_k * block_size, self.head_dim)
        r_k = r_k.unsqueeze(3).expand(
            -1, -1, -1, self.num_key_value_groups, -1, -1
        ).reshape(batch, seq_len, self.num_heads, top_k * block_size, self.head_dim)
        r_v = r_v.unsqueeze(3).expand(
            -1, -1, -1, self.num_key_value_groups, -1, -1
        ).reshape(batch, seq_len, self.num_heads, top_k * block_size, self.head_dim)

        qh = query_states.transpose(1, 2)
        r_scores = torch.einsum("bthd,bthkd->bthk", qh, r_k) / math.sqrt(self.head_dim)
        r_scores = r_scores + dist_bias[:, :, None, :]

        # Causal + padding mask over selected bank tokens.
        selected_pos = (
            top_blocks.unsqueeze(-1) * block_size
            + torch.arange(block_size, device=hidden_states.device).view(1, 1, 1, -1)
        ).reshape(batch, seq_len, top_k * block_size)
        causal_ok = selected_pos <= max_pos.unsqueeze(-1)
        if block_token_mask is not None:
            sel_mask = block_token_mask[batch_idx, top_blocks]
            sel_mask = sel_mask.reshape(batch, seq_len, top_k * block_size).bool()
            causal_ok = causal_ok & sel_mask
        r_scores = r_scores.masked_fill(~causal_ok[:, :, None, :], torch.finfo(r_scores.dtype).min)

        r_probs = F.softmax(r_scores, dim=-1, dtype=torch.float32).to(qh.dtype)
        r_out = torch.einsum("bthk,bthkd->bthd", r_probs, r_v)
        r_out = r_out.reshape(batch, seq_len, self.num_heads * self.head_dim)
        r_out = self.retrieval_o(r_out)
        return gate * r_out, gate

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        segment_slots: Optional[torch.Tensor] = None,
        slot_block_ids: Optional[torch.Tensor] = None,
        token_segment_ids: Optional[torch.Tensor] = None,
        attention_mask_1d: Optional[torch.Tensor] = None,
        retrieval_token_bank: Optional[torch.Tensor] = None,
        retrieval_segment_ids: Optional[torch.Tensor] = None,
        retrieval_token_mask: Optional[torch.Tensor] = None,
        query_absolute_positions: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        batch, seq_len, _ = hidden_states.shape
        local_out, present = self._local_attention(
            hidden_states, attention_mask, position_ids, past_key_value, use_cache
        )

        retrieval_gate = None
        if (
            self.has_retrieval
            and segment_slots is not None
            and slot_block_ids is not None
            and token_segment_ids is not None
        ):
            query_states = self._shape(self.q_proj(hidden_states), seq_len, self.num_heads)
            cos, sin = self.rotary_emb(position_ids)
            key_dummy = query_states
            query_states, _ = apply_rotary_pos_emb(query_states, key_dummy, cos, sin)
            bank = retrieval_token_bank if retrieval_token_bank is not None else hidden_states
            bank_seg = (
                retrieval_segment_ids if retrieval_segment_ids is not None else token_segment_ids
            )
            bank_mask = (
                retrieval_token_mask if retrieval_token_mask is not None else attention_mask_1d
            )
            retrieved, retrieval_gate = self._token_block_retrieval(
                hidden_states=hidden_states,
                query_states=query_states,
                segment_slots=segment_slots,
                slot_block_ids=slot_block_ids,
                token_hidden_states=bank,
                token_segment_ids=bank_seg,
                query_segment_ids=token_segment_ids,
                attention_mask_1d=bank_mask,
                query_absolute_positions=query_absolute_positions,
            )
            local_out = local_out + retrieved
        return local_out, retrieval_gate, present


class LingMLP(nn.Module):
    def __init__(self, config: LingConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LingDecoderLayer(nn.Module):
    def __init__(self, config: LingConfig, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = LingRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = LingAttention(config, layer_idx)
        self.post_attention_layernorm = LingRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = LingMLP(config)
        self.dropout = nn.Dropout(config.hidden_dropout)
        self.memory_read = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.memory_gate = nn.Linear(config.hidden_size, 1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        segment_slots: Optional[torch.Tensor] = None,
        slot_block_ids: Optional[torch.Tensor] = None,
        token_segment_ids: Optional[torch.Tensor] = None,
        attention_mask_1d: Optional[torch.Tensor] = None,
        retrieval_token_bank: Optional[torch.Tensor] = None,
        retrieval_segment_ids: Optional[torch.Tensor] = None,
        retrieval_token_mask: Optional[torch.Tensor] = None,
        recurrent_memory: Optional[torch.Tensor] = None,
        query_absolute_positions: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[Tuple[torch.Tensor, torch.Tensor]],
    ]:
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        attn_output, retrieval_gate, present = self.self_attn(
            normed,
            attention_mask,
            position_ids,
            segment_slots=segment_slots,
            slot_block_ids=slot_block_ids,
            token_segment_ids=token_segment_ids,
            attention_mask_1d=attention_mask_1d,
            retrieval_token_bank=retrieval_token_bank,
            retrieval_segment_ids=retrieval_segment_ids,
            retrieval_token_mask=retrieval_token_mask,
            query_absolute_positions=query_absolute_positions,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        if recurrent_memory is not None:
            # recurrent_memory: [B, M, H] (shared) or [B, T, M, H] (per-token causal)
            if recurrent_memory.dim() == 4:
                # Per-token memory snapshot (causal).
                mem = self.memory_read(recurrent_memory)  # [B, T, M, H]
                scores = torch.einsum("bth,btmh->btm", normed, mem) / math.sqrt(normed.shape[-1])
                weights = F.softmax(scores, dim=-1)
                mem_out = torch.einsum("btm,btmh->bth", weights, mem)
            else:
                mem = self.memory_read(recurrent_memory)  # [B, M, H]
                scores = torch.einsum("bth,bmh->btm", normed, mem) / math.sqrt(normed.shape[-1])
                weights = F.softmax(scores, dim=-1)
                mem_out = torch.einsum("btm,bmh->bth", weights, mem)
            gate = torch.sigmoid(self.memory_gate(normed))
            attn_output = attn_output + gate * mem_out
        hidden_states = residual + self.dropout(attn_output)
        residual = hidden_states
        hidden_states = residual + self.dropout(self.mlp(self.post_attention_layernorm(hidden_states)))
        return hidden_states, retrieval_gate, present


class LingVisionProjector(nn.Module):
    """Projects precomputed vision patch features into the token stream."""

    def __init__(self, config: LingConfig) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(config.vision_hidden_size, config.hidden_size, bias=False),
            LingRMSNorm(config.hidden_size, config.rms_norm_eps),
            nn.Linear(config.hidden_size, config.hidden_size, bias=False),
        )
        bins = max(8, int(getattr(config, "image_grid_bins", 256)))
        self.grid_bins = bins
        self.row_emb = nn.Embedding(bins, config.hidden_size)
        self.col_emb = nn.Embedding(bins, config.hidden_size)

    def forward(
        self,
        vision_features: torch.Tensor,
        grid_h: Optional[torch.Tensor] = None,
        grid_w: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.proj(vision_features)
        batch, num_tokens, _ = x.shape
        lim = self.grid_bins - 1
        if grid_h is None or grid_w is None:
            side = int(math.ceil(math.sqrt(num_tokens)))
            rows = torch.arange(num_tokens, device=x.device) // max(side, 1)
            cols = torch.arange(num_tokens, device=x.device) % max(side, 1)
            rows = rows.clamp(0, lim).unsqueeze(0).expand(batch, -1)
            cols = cols.clamp(0, lim).unsqueeze(0).expand(batch, -1)
        else:
            rows = grid_h.clamp(0, lim)
            cols = grid_w.clamp(0, lim)
        return x + self.row_emb(rows) + self.col_emb(cols)


class LingAudioProjector(nn.Module):
    """Projects audio frame features into the token stream."""

    def __init__(self, config: LingConfig) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(config.audio_hidden_size, config.hidden_size, bias=False),
            LingRMSNorm(config.hidden_size, config.rms_norm_eps),
            nn.Linear(config.hidden_size, config.hidden_size, bias=False),
        )
        self.time_emb = nn.Embedding(512, config.hidden_size)

    def forward(
        self,
        audio_features: torch.Tensor,
        time_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # audio_features: [B, T, audio_hidden]
        x = self.proj(audio_features)
        if time_ids is None:
            t = torch.arange(x.shape[1], device=x.device).clamp(0, 511)
            t = t.unsqueeze(0).expand(x.shape[0], -1)
        else:
            t = time_ids.clamp(0, 511)
        return x + self.time_emb(t)


class LingVideoProjector(nn.Module):
    """Projects video tube/patch features with (time, row, col) position.

    Accepts either:
    - flat tokens [B, N, D] plus optional frame_ids/row_ids/col_ids
    - framed tokens [B, T, P, D] (T frames, P patches/frame)
    """

    def __init__(self, config: LingConfig) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(config.video_hidden_size, config.hidden_size, bias=False),
            LingRMSNorm(config.hidden_size, config.rms_norm_eps),
            nn.Linear(config.hidden_size, config.hidden_size, bias=False),
        )
        self.time_emb = nn.Embedding(256, config.hidden_size)
        bins = max(8, int(getattr(config, "image_grid_bins", 256)))
        self.grid_bins = bins
        self.row_emb = nn.Embedding(bins, config.hidden_size)
        self.col_emb = nn.Embedding(bins, config.hidden_size)
        self.max_frames = config.max_video_frames
        self.patches_per_frame = config.max_video_tokens_per_frame

    def forward(
        self,
        video_features: torch.Tensor,
        frame_ids: Optional[torch.Tensor] = None,
        grid_h: Optional[torch.Tensor] = None,
        grid_w: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if video_features.dim() == 4:
            # [B, T, P, D] -> [B, T*P, D]
            batch, frames, patches, dim = video_features.shape
            video_features = video_features.reshape(batch, frames * patches, dim)
            if frame_ids is None:
                frame_ids = (
                    torch.arange(frames, device=video_features.device)[:, None]
                    .expand(frames, patches)
                    .reshape(1, -1)
                    .expand(batch, -1)
                )
            if grid_h is None or grid_w is None:
                side = int(math.ceil(math.sqrt(patches)))
                local = torch.arange(patches, device=video_features.device)
                rows = (local // max(side, 1)).repeat(frames)
                cols = (local % max(side, 1)).repeat(frames)
                grid_h = rows.unsqueeze(0).expand(batch, -1)
                grid_w = cols.unsqueeze(0).expand(batch, -1)

        x = self.proj(video_features)
        batch, num_tokens, _ = x.shape
        if frame_ids is None:
            # Assume tokens are packed frame-major with patches_per_frame.
            ppf = max(1, min(self.patches_per_frame, num_tokens))
            frame_ids = torch.arange(num_tokens, device=x.device) // ppf
            frame_ids = frame_ids.unsqueeze(0).expand(batch, -1)
        if grid_h is None or grid_w is None:
            ppf = max(1, min(self.patches_per_frame, num_tokens))
            local = torch.arange(num_tokens, device=x.device) % ppf
            side = int(math.ceil(math.sqrt(ppf)))
            grid_h = (local // max(side, 1)).unsqueeze(0).expand(batch, -1)
            grid_w = (local % max(side, 1)).unsqueeze(0).expand(batch, -1)

        return (
            x
            + self.time_emb(frame_ids.clamp(0, 255))
            + self.row_emb(grid_h.clamp(0, self.grid_bins - 1))
            + self.col_emb(grid_w.clamp(0, self.grid_bins - 1))
        )


class LingPreTrainedModel(PreTrainedModel):
    config_class = LingConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["LingDecoderLayer"]

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


class LingModel(LingPreTrainedModel):
    def __init__(self, config: LingConfig) -> None:
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.role_emb = nn.Embedding(config.num_roles, config.hidden_size)
        self.modality_emb = nn.Embedding(config.num_modalities, config.hidden_size)
        self.segment_slotter = LingSegmentSlotter(config)
        self.recurrent_memory_module = LingRecurrentMemory(config)
        self.vision_projector = LingVisionProjector(config)
        self.audio_projector = LingAudioProjector(config)
        self.video_projector = LingVideoProjector(config)
        # Trainable end-to-end codecs (encode/decode affect quality).
        use_vq = bool(getattr(config, "use_vq", False))
        self.image_codec = (
            LingImageCodec(
                codebook_size=config.image_codebook_size,
                num_quantizers=config.image_num_quantizers,
                latent_dim=config.image_latent_dim,
                patch_size=config.image_patch_size,
                max_side=int(getattr(config, "max_image_side", 0) or 0),
                max_slots=int(getattr(config, "max_image_slots", 10000) or 10000),
                use_vq=use_vq,
            )
            if config.use_online_image_codec
            else None
        )
        self.audio_codec = (
            LingAudioCodec(
                codebook_size=config.audio_codebook_size,
                num_quantizers=config.audio_num_quantizers,
                latent_dim=config.audio_latent_dim,
                frame_dim=config.audio_frame_dim,
                use_vq=use_vq,
            )
            if config.use_online_audio_codec
            else None
        )
        # Map codec latents -> backbone hidden when online.
        self.image_latent_proj = (
            nn.Linear(config.image_latent_dim, config.hidden_size, bias=False)
            if config.use_online_image_codec
            else None
        )
        self.audio_latent_proj = (
            nn.Linear(config.audio_latent_dim, config.hidden_size, bias=False)
            if config.use_online_audio_codec
            else None
        )
        # VGG-LPIPS for codec recon (lazy weights; no-op if torchvision missing).
        self.lpips = (
            LingLPIPS()
            if config.use_online_image_codec and float(getattr(config, "codec_lpips_weight", 0.0)) > 0
            else None
        )
        self.layers = nn.ModuleList(
            [LingDecoderLayer(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = LingRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embed_tokens = value

    def _make_causal_mask(
        self,
        input_shape: Tuple[int, int],
        dtype: torch.dtype,
        device: torch.device,
        past_key_values_length: int = 0,
    ) -> torch.Tensor:
        batch, seq_len = input_shape
        total = seq_len + past_key_values_length
        q_idx = torch.arange(seq_len, device=device)[:, None] + past_key_values_length
        k_idx = torch.arange(total, device=device)[None, :]
        causal = k_idx <= q_idx
        mask = torch.zeros((seq_len, total), device=device, dtype=dtype)
        mask = mask.masked_fill(~causal, torch.finfo(dtype).min)
        if self.config.local_window_size > 0:
            too_far = (q_idx - k_idx) >= self.config.local_window_size
            mask = mask.masked_fill(too_far, torch.finfo(dtype).min)
        return mask[None, None, :, :].expand(batch, 1, seq_len, total)

    def _expand_mask(
        self,
        attention_mask: torch.Tensor,
        dtype: torch.dtype,
        query_length: int,
    ) -> torch.Tensor:
        batch, src_len = attention_mask.shape
        expanded = attention_mask[:, None, None, :].expand(batch, 1, query_length, src_len)
        inverted = 1.0 - expanded.to(dtype)
        return inverted.masked_fill(inverted.to(torch.bool), torch.finfo(dtype).min)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        segment_ids: Optional[torch.LongTensor] = None,
        role_ids: Optional[torch.LongTensor] = None,
        modality_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        vision_features: Optional[torch.FloatTensor] = None,
        vision_token_mask: Optional[torch.BoolTensor] = None,
        image_features: Optional[torch.FloatTensor] = None,
        image_token_mask: Optional[torch.BoolTensor] = None,
        audio_features: Optional[torch.FloatTensor] = None,
        audio_token_mask: Optional[torch.BoolTensor] = None,
        video_features: Optional[torch.FloatTensor] = None,
        video_token_mask: Optional[torch.BoolTensor] = None,
        video_frame_ids: Optional[torch.LongTensor] = None,
        image_grid_h: Optional[torch.LongTensor] = None,
        image_grid_w: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        pixel_hw: Optional[torch.LongTensor] = None,
        audio_values: Optional[torch.FloatTensor] = None,
        audio_lengths: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, ...], ...]] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        recurrent_memory: Optional[torch.Tensor] = None,
        runtime_cache: Optional[LingRuntimeCache] = None,
        **_: Any,
    ) -> Union[LingModelOutput, Tuple[torch.Tensor, ...]]:
        # Dataset/collate use image_*; accept both names.
        if vision_features is None:
            vision_features = image_features
        if vision_token_mask is None:
            vision_token_mask = image_token_mask

        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if runtime_cache is not None:
            if past_key_values is None:
                past_key_values = runtime_cache.past_key_values
            if recurrent_memory is None:
                recurrent_memory = runtime_cache.recurrent_memory

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Specify either input_ids or inputs_embeds, not both.")
        if input_ids is not None:
            batch, seq_len = input_ids.shape
            device = input_ids.device
            hidden_states = self.embed_tokens(input_ids)
        elif inputs_embeds is not None:
            batch, seq_len, _ = inputs_embeds.shape
            device = inputs_embeds.device
            hidden_states = inputs_embeds
        else:
            raise ValueError("You must provide input_ids or inputs_embeds.")

        past_key_values_length = 0
        if past_key_values is not None and len(past_key_values) > 0:
            first = past_key_values[0]
            # Support tuple cache ((k,v), ...) and HF Cache-like objects.
            if first is not None and isinstance(first, (tuple, list)) and len(first) > 0:
                past_key_values_length = int(first[0].shape[2])
            elif hasattr(past_key_values, "get_seq_length"):
                past_key_values_length = int(past_key_values.get_seq_length())

        if attention_mask is None:
            attention_mask = torch.ones(
                (batch, seq_len + past_key_values_length),
                dtype=torch.long,
                device=device,
            )

        if attention_mask.shape[1] == seq_len + past_key_values_length:
            full_mask_1d = attention_mask
            current_mask_1d = attention_mask[:, -seq_len:]
        elif attention_mask.shape[1] == seq_len:
            if past_key_values_length > 0:
                past_mask = attention_mask.new_ones((batch, past_key_values_length))
                full_mask_1d = torch.cat([past_mask, attention_mask], dim=-1)
            else:
                full_mask_1d = attention_mask
            current_mask_1d = attention_mask
        elif (
            past_key_values_length > 0
            and attention_mask.shape[1] == past_key_values_length
            and seq_len == 1
        ):
            # Some generate paths pass only the past mask; append current token.
            ones = attention_mask.new_ones((batch, 1))
            full_mask_1d = torch.cat([attention_mask, ones], dim=-1)
            current_mask_1d = ones
        else:
            # Best-effort rebuild rather than hard-fail during decode.
            full_mask_1d = attention_mask.new_ones((batch, seq_len + past_key_values_length))
            current_mask_1d = full_mask_1d[:, -seq_len:]


        if position_ids is None:
            position_ids = torch.arange(
                past_key_values_length,
                seq_len + past_key_values_length,
                device=device,
            ).unsqueeze(0).expand(batch, -1)

        if segment_ids is None:
            segment_ids = position_ids // self.config.block_size
        if role_ids is None:
            role_ids = torch.zeros((batch, seq_len), dtype=torch.long, device=device)
        if modality_ids is None:
            modality_ids = torch.zeros((batch, seq_len), dtype=torch.long, device=device)

        # Detach bank embeds so retrieval indexes history without backprop through bank.
        token_embeds = (
            hidden_states
            + self.role_emb(role_ids.clamp(0, self.config.num_roles - 1))
            + self.modality_emb(modality_ids.clamp(0, self.config.num_modalities - 1))
        )
        hidden_states = token_embeds

        codec_loss: Optional[torch.Tensor] = None
        image_latents: Optional[torch.Tensor] = None
        audio_latents: Optional[torch.Tensor] = None
        image_recon: Optional[torch.Tensor] = None
        audio_recon: Optional[torch.Tensor] = None
        image_codes: Optional[torch.Tensor] = None
        audio_codes: Optional[torch.Tensor] = None

        # Image understand: per-sample online codec OR offline features (mixed batches OK).
        if vision_token_mask is not None and vision_token_mask.any():
            hidden_states, image_latents, image_recon, image_codes, img_codec_term = (
                self._inject_image_understand(
                    hidden_states,
                    vision_token_mask,
                    pixel_values=pixel_values,
                    pixel_hw=pixel_hw,
                    vision_features=vision_features,
                    image_grid_h=image_grid_h,
                    image_grid_w=image_grid_w,
                )
            )
            if img_codec_term is not None:
                codec_loss = img_codec_term if codec_loss is None else codec_loss + img_codec_term

        # Audio understand: per-sample online codec OR offline features.
        if audio_token_mask is not None and audio_token_mask.any():
            hidden_states, audio_latents, audio_recon, audio_codes, aud_codec_term = (
                self._inject_audio_understand(
                    hidden_states,
                    audio_token_mask,
                    audio_values=audio_values,
                    audio_lengths=audio_lengths,
                    audio_features=audio_features,
                )
            )
            if aud_codec_term is not None:
                codec_loss = aud_codec_term if codec_loss is None else codec_loss + aud_codec_term

        if video_features is not None and video_token_mask is not None:
            projected = self.video_projector(video_features, frame_ids=video_frame_ids)
            hidden_states = self._inject_modality(
                hidden_states, projected, video_token_mask, "video"
            )

        local_position_ids = position_ids.remainder(self.config.block_size)

        # Maintain / extend retrieval bank across decode steps.
        if use_cache:
            if runtime_cache is None:
                if past_key_values is None:
                    self._runtime_cache = LingRuntimeCache()
                cache = getattr(self, "_runtime_cache", None) or LingRuntimeCache()
            else:
                cache = runtime_cache
            self._runtime_cache = cache
        else:
            cache = LingRuntimeCache()

        cache.append_tokens(
            token_embeds=hidden_states.detach(),
            segment_ids=segment_ids,
            attention_mask=current_mask_1d,
        )

        # Rebuild slots / memory over the full bank (cheap vs full attention).
        segment_slots, slot_block_ids = self.segment_slotter(
            cache.token_bank, cache.token_mask, segment_ids=cache.token_segment_ids
        )
        bank_len = cache.past_length()
        num_blocks = math.ceil(bank_len / self.config.block_size)
        # Causal memory: token at absolute position t reads memory after completed
        # prior blocks only (not the block that still contains future tokens).
        mem_snaps = self.recurrent_memory_module.causal_snapshots(
            segment_slots,
            num_blocks=num_blocks,
            slots_per_block=self.config.num_segment_slots,
            prev_memory=None,
        )  # [B, num_blocks+1, M, H]
        memory = mem_snaps[:, -1]
        # Per-query snapshot for current chunk tokens.
        query_block = (position_ids // self.config.block_size).clamp(max=max(num_blocks - 1, 0))
        # Tokens in block b may only see snaps[b] (memory before block b completes).
        # Gather: [B, T, M, H]
        b_idx = torch.arange(batch, device=device)[:, None]
        t_idx = torch.arange(seq_len, device=device)[None, :]
        # query_block is [B,T]; clamp into snap index range [0, num_blocks]
        snap_idx = query_block.clamp(0, mem_snaps.shape[1] - 1)
        causal_memory = mem_snaps[b_idx, snap_idx]  # [B, T, M, H]
        cache.with_slots(segment_slots, slot_block_ids, memory)

        causal_mask = self._make_causal_mask(
            (batch, seq_len),
            hidden_states.dtype,
            device=hidden_states.device,
            past_key_values_length=past_key_values_length,
        )
        expanded_mask = self._expand_mask(full_mask_1d, hidden_states.dtype, query_length=seq_len)
        attention_mask_4d = causal_mask + expanded_mask

        all_hidden_states = () if output_hidden_states else None
        retrieval_gates = []
        next_cache: list = [] if use_cache else None

        # recurrent_depth>1 without per-depth KV is not decode-safe; use depth=1
        # for cached paths. Training (no past) may still run multiple depths.
        effective_depth = self.config.recurrent_depth
        if past_key_values_length > 0 and effective_depth > 1:
            effective_depth = 1

        for depth in range(effective_depth):
            for layer_idx, layer in enumerate(self.layers):
                if output_hidden_states:
                    all_hidden_states += (hidden_states,)
                past = None
                if past_key_values is not None and depth == effective_depth - 1:
                    past = past_key_values[layer_idx]
                layer_use_cache = use_cache and depth == effective_depth - 1

                if self.gradient_checkpointing and self.training:
                    hidden_states, gate, present = self._gradient_checkpointing_func(
                        layer.__call__,
                        hidden_states,
                        attention_mask_4d,
                        local_position_ids,
                        segment_slots,
                        slot_block_ids,
                        segment_ids,
                        current_mask_1d,
                        cache.token_bank,
                        cache.token_segment_ids,
                        cache.token_mask,
                        causal_memory,
                        position_ids,
                        past,
                        layer_use_cache,
                    )
                else:
                    hidden_states, gate, present = layer(
                        hidden_states,
                        attention_mask_4d,
                        local_position_ids,
                        segment_slots=segment_slots,
                        slot_block_ids=slot_block_ids,
                        token_segment_ids=segment_ids,
                        attention_mask_1d=current_mask_1d,
                        retrieval_token_bank=cache.token_bank,
                        retrieval_segment_ids=cache.token_segment_ids,
                        retrieval_token_mask=cache.token_mask,
                        recurrent_memory=causal_memory,
                        query_absolute_positions=position_ids,
                        past_key_value=past,
                        use_cache=layer_use_cache,
                    )
                if gate is not None:
                    retrieval_gates.append(gate)
                if layer_use_cache and next_cache is not None:
                    next_cache.append(present)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if use_cache and next_cache is not None:
            cache.past_key_values = tuple(next_cache)

        if not return_dict:
            return (hidden_states,)
        return LingModelOutput(
            last_hidden_state=hidden_states,
            past_key_values=tuple(next_cache) if use_cache else None,
            hidden_states=all_hidden_states,
            segment_slots=segment_slots,
            slot_block_ids=slot_block_ids,
            recurrent_memory=memory,
            retrieval_gates=tuple(retrieval_gates) if retrieval_gates else None,
            runtime_cache=cache if use_cache else None,
            codec_loss=codec_loss,
            image_latents=image_latents,
            audio_latents=audio_latents,
            image_recon=image_recon,
            audio_recon=audio_recon,
            image_codes=image_codes,
            audio_codes=audio_codes,
        )

    def _encode_images_variable(
        self,
        pixel_values: torch.Tensor,
        pixel_hw: Optional[torch.Tensor] = None,
    ):
        """Per-sample encode so each image keeps its native H×W geometry."""
        assert self.image_codec is not None
        batch = pixel_values.shape[0]
        zs = []
        grids: List[Tuple[int, int]] = []
        recon_list = []
        codes = None
        commit: Optional[torch.Tensor] = None
        recon_term: Optional[torch.Tensor] = None
        for b in range(batch):
            if pixel_hw is not None:
                h = int(pixel_hw[b, 0].item())
                w = int(pixel_hw[b, 1].item())
                if h <= 0 or w <= 0:
                    zs.append(pixel_values.new_zeros(1, 1, self.config.image_latent_dim))
                    grids.append((0, 0))
                    continue
            img = self._slice_image(pixel_values, pixel_hw, b)
            out = self.image_codec(img)
            zs.append(out.embedding)
            grids.append((int(self.image_codec.grid_h), int(self.image_codec.grid_w)))
            if out.commitment_loss is not None:
                commit = (
                    out.commitment_loss if commit is None else commit + out.commitment_loss
                )
            if out.codes is not None:
                codes = out.codes
            if out.recon is not None:
                tgt = self.image_codec._prepare_images(img)
                if tgt.shape[-2:] != out.recon.shape[-2:]:
                    tgt = tgt[..., : out.recon.shape[-2], : out.recon.shape[-1]]
                term, _ = image_reconstruction_loss(
                    out.recon,
                    tgt,
                    perc_weight=float(getattr(self.config, "codec_perc_weight", 0.1)),
                    grad_weight=float(getattr(self.config, "codec_grad_weight", 0.05)),
                    lpips_weight=float(getattr(self.config, "codec_lpips_weight", 0.0)),
                    lpips_fn=self.lpips,
                )
                recon_term = term if recon_term is None else recon_term + term
                recon_list.append(out.recon)
        n_valid = sum(1 for g in grids if g[0] > 0 and g[1] > 0) or batch
        if commit is not None:
            commit = commit / n_valid
        if recon_term is not None:
            recon_term = recon_term / n_valid
        max_n = max(z.shape[1] for z in zs)
        dim = zs[0].shape[-1]
        emb = pixel_values.new_zeros(batch, max_n, dim)
        for b, z in enumerate(zs):
            emb[b, : z.shape[1]] = z[0]
        image_recon = None
        if recon_list:
            mh = max(r.shape[-2] for r in recon_list)
            mw = max(r.shape[-1] for r in recon_list)
            pads = [
                F.pad(r, (0, mw - r.shape[-1], 0, mh - r.shape[-2])) for r in recon_list
            ]
            image_recon = torch.cat(pads, dim=0)
        return emb, image_recon, codes, commit, grids, recon_term

    def _encode_audio_variable(
        self,
        audio_values: torch.Tensor,
        audio_lengths: Optional[torch.Tensor] = None,
    ):
        """Per-sample audio encode; ignore zero-padded frames in recon loss."""
        assert self.audio_codec is not None
        batch = audio_values.shape[0]
        zs = []
        recon_term: Optional[torch.Tensor] = None
        commit: Optional[torch.Tensor] = None
        codes = None
        audio_recon = None
        n_valid = 0
        for b in range(batch):
            n = int(audio_values.shape[1])
            if audio_lengths is not None:
                n = int(audio_lengths[b].item())
                if n <= 0:
                    zs.append(audio_values.new_zeros(1, 1, self.config.audio_latent_dim))
                    continue
                n = min(n, int(audio_values.shape[1]))
            if n <= 0:
                zs.append(audio_values.new_zeros(1, 1, self.config.audio_latent_dim))
                continue
            frames = audio_values[b : b + 1, :n]
            out = self.audio_codec(frames)
            zs.append(out.embedding)
            n_valid += 1
            if out.commitment_loss is not None:
                commit = (
                    out.commitment_loss if commit is None else commit + out.commitment_loss
                )
            if out.codes is not None:
                codes = out.codes
            if out.recon is not None:
                term = audio_reconstruction_loss(out.recon, frames)
                recon_term = term if recon_term is None else recon_term + term
        denom = max(n_valid, 1)
        if commit is not None:
            commit = commit / denom
        if recon_term is not None:
            recon_term = recon_term / denom
        max_n = max(z.shape[1] for z in zs)
        dim = zs[0].shape[-1]
        emb = audio_values.new_zeros(batch, max_n, dim)
        for b, z in enumerate(zs):
            emb[b, : z.shape[1]] = z[0]
        return emb, audio_recon, codes, commit, recon_term

    def _sample_has_pixels(
        self,
        pixel_values: Optional[torch.Tensor],
        pixel_hw: Optional[torch.Tensor],
        index: int,
        image_index: int = 0,
    ) -> bool:
        if pixel_values is None:
            return False
        if pixel_values.dim() == 5:
            if image_index >= int(pixel_values.shape[1]):
                return False
            if pixel_hw is not None and pixel_hw.dim() == 3:
                h = int(pixel_hw[index, image_index, 0].item())
                w = int(pixel_hw[index, image_index, 1].item())
                return h > 0 and w > 0
            return True
        if pixel_hw is not None:
            if pixel_hw.dim() == 2:
                h = int(pixel_hw[index, 0].item())
                w = int(pixel_hw[index, 1].item())
                return h > 0 and w > 0
        return True

    def _slice_image(
        self,
        pixel_values: torch.Tensor,
        pixel_hw: Optional[torch.Tensor],
        index: int,
        image_index: int = 0,
    ) -> torch.Tensor:
        if pixel_values.dim() == 5:
            img = pixel_values[index : index + 1, image_index]
            if pixel_hw is not None and pixel_hw.dim() == 3:
                h = int(pixel_hw[index, image_index, 0].item())
                w = int(pixel_hw[index, image_index, 1].item())
                if h > 0 and w > 0:
                    return img[:, :, :h, :w]
            return img
        if pixel_hw is not None and pixel_hw.dim() == 2:
            h = int(pixel_hw[index, 0].item())
            w = int(pixel_hw[index, 1].item())
            if h > 0 and w > 0:
                return pixel_values[index : index + 1, :, :h, :w]
        return pixel_values[index : index + 1]

    @staticmethod
    def _contiguous_true_runs(mask_1d: torch.Tensor) -> List[Tuple[int, int]]:
        """Return half-open [start, end) runs of True in a 1D bool mask."""
        idx = mask_1d.nonzero(as_tuple=False).view(-1).tolist()
        if not idx:
            return []
        runs: List[Tuple[int, int]] = []
        start = prev = idx[0]
        for x in idx[1:]:
            if x == prev + 1:
                prev = x
                continue
            runs.append((start, prev + 1))
            start = prev = x
        runs.append((start, prev + 1))
        return runs

    def _inject_image_understand(
        self,
        hidden_states: torch.Tensor,
        vision_token_mask: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_hw: Optional[torch.Tensor] = None,
        vision_features: Optional[torch.Tensor] = None,
        image_grid_h: Optional[torch.Tensor] = None,
        image_grid_w: Optional[torch.Tensor] = None,
    ):
        """Per-sample: online pixels -> codec, else offline vision_features."""
        batch = hidden_states.shape[0]
        device = hidden_states.device
        image_latents = None
        image_recon = None
        image_codes = None
        codec_term: Optional[torch.Tensor] = None
        n_codec = 0
        latent_rows = []
        recon_list = []

        for b in range(batch):
            idx = vision_token_mask[b].nonzero(as_tuple=False).squeeze(-1)
            n_mask = int(idx.numel())
            if n_mask == 0:
                latent_rows.append(None)
                continue

            multi = pixel_values is not None and pixel_values.dim() == 5
            use_codec = (
                self.image_codec is not None
                and self.image_latent_proj is not None
                and pixel_values is not None
                and (
                    multi
                    or self._sample_has_pixels(pixel_values, pixel_hw, b, 0)
                )
            )
            if use_codec:
                assert pixel_values is not None
                runs = self._contiguous_true_runs(vision_token_mask[b])
                if not runs:
                    latent_rows.append(None)
                    continue
                # Single-image legacy: one run (or flatten all slots into first image).
                n_images = int(pixel_values.shape[1]) if multi else 1
                projected_parts = []
                emb_parts = []
                for m, (rs, re) in enumerate(runs):
                    if m >= n_images:
                        break
                    if not self._sample_has_pixels(pixel_values, pixel_hw, b, m):
                        continue
                    img = self._slice_image(pixel_values, pixel_hw, b, m)
                    out = self.image_codec(img)
                    emb = out.embedding  # [1, N, D]
                    gh = int(self.image_codec.grid_h)
                    gw = int(self.image_codec.grid_w)
                    proj = self.image_latent_proj(emb)[0]
                    bins = int(getattr(self.vision_projector, "grid_bins", 256))
                    lim = bins - 1
                    n = proj.shape[0]
                    ar = torch.arange(n, device=device)
                    rows = (ar // max(gw, 1)).clamp(0, lim)
                    cols = (ar % max(gw, 1)).clamp(0, lim)
                    proj = (
                        proj
                        + self.vision_projector.row_emb(rows)
                        + self.vision_projector.col_emb(cols)
                    )
                    n_run = re - rs
                    n_use = min(n_run, n)
                    run_idx = torch.arange(rs, rs + n_use, device=device)
                    hidden_states[b, run_idx] = hidden_states[b, run_idx] + proj[:n_use]
                    projected_parts.append(proj[:n_use])
                    emb_parts.append(emb[0, :n_use])
                    n_codec += 1
                    if out.commitment_loss is not None:
                        codec_term = (
                            out.commitment_loss
                            if codec_term is None
                            else codec_term + out.commitment_loss
                        )
                    if out.codes is not None:
                        image_codes = out.codes
                    if out.recon is not None:
                        tgt = self.image_codec._prepare_images(img)
                        if tgt.shape[-2:] != out.recon.shape[-2:]:
                            tgt = tgt[..., : out.recon.shape[-2], : out.recon.shape[-1]]
                        term, _ = image_reconstruction_loss(
                            out.recon,
                            tgt,
                            perc_weight=float(getattr(self.config, "codec_perc_weight", 0.1)),
                            grad_weight=float(getattr(self.config, "codec_grad_weight", 0.05)),
                            lpips_weight=float(getattr(self.config, "codec_lpips_weight", 0.0)),
                            lpips_fn=self.lpips,
                        )
                        w = float(self.config.codec_recon_weight)
                        term = w * term
                        codec_term = term if codec_term is None else codec_term + term
                        recon_list.append(out.recon)
                if emb_parts:
                    latent_rows.append(torch.cat(emb_parts, dim=0))
                else:
                    latent_rows.append(None)
                continue

            if vision_features is None:
                raise ValueError(
                    f"image batch item {b} has token_mask but neither pixels nor vision_features"
                )
            feat = vision_features[b : b + 1]
            gh = image_grid_h[b : b + 1] if image_grid_h is not None else None
            gw = image_grid_w[b : b + 1] if image_grid_w is not None else None
            projected = self.vision_projector(feat, grid_h=gh, grid_w=gw)[0]
            n = int(projected.shape[0])
            if n_mask > n:
                raise ValueError(
                    f"image token_mask count ({n_mask}) > feature tokens ({n}) for batch item {b}"
                )
            hidden_states[b, idx] = hidden_states[b, idx] + projected[:n_mask]
            latent_rows.append(None)

        if n_codec > 0 and codec_term is not None:
            codec_term = codec_term / n_codec
        if any(r is not None for r in latent_rows):
            max_n = max(r.shape[0] for r in latent_rows if r is not None)
            dim = next(r.shape[-1] for r in latent_rows if r is not None)
            emb = hidden_states.new_zeros(batch, max_n, dim)
            for b, r in enumerate(latent_rows):
                if r is not None:
                    emb[b, : r.shape[0]] = r
            image_latents = emb
        if recon_list:
            mh = max(r.shape[-2] for r in recon_list)
            mw = max(r.shape[-1] for r in recon_list)
            pads = [
                F.pad(r, (0, mw - r.shape[-1], 0, mh - r.shape[-2])) for r in recon_list
            ]
            image_recon = torch.cat(pads, dim=0)
        return hidden_states, image_latents, image_recon, image_codes, codec_term

    def _inject_audio_understand(
        self,
        hidden_states: torch.Tensor,
        audio_token_mask: torch.Tensor,
        audio_values: Optional[torch.Tensor] = None,
        audio_lengths: Optional[torch.Tensor] = None,
        audio_features: Optional[torch.Tensor] = None,
    ):
        """Per-sample: online frames -> codec, else offline audio_features."""
        batch = hidden_states.shape[0]
        device = hidden_states.device
        audio_latents = None
        audio_recon = None
        audio_codes = None
        codec_term: Optional[torch.Tensor] = None
        n_codec = 0
        latent_rows = []

        for b in range(batch):
            idx = audio_token_mask[b].nonzero(as_tuple=False).squeeze(-1)
            n_mask = int(idx.numel())
            if n_mask == 0:
                latent_rows.append(None)
                continue

            length = 0
            if audio_values is not None:
                length = int(audio_values.shape[1])
                if audio_lengths is not None:
                    length = int(audio_lengths[b].item())
            use_codec = (
                audio_values is not None
                and length > 0
                and self.audio_codec is not None
                and self.audio_latent_proj is not None
            )
            if use_codec:
                assert audio_values is not None
                frames = audio_values[b : b + 1, :length]
                out = self.audio_codec(frames)
                emb = out.embedding
                projected = self.audio_latent_proj(emb)[0]
                t = torch.arange(projected.shape[0], device=device).clamp(0, 511)
                projected = projected + self.audio_projector.time_emb(t)
                n = int(projected.shape[0])
                if n_mask > n:
                    raise ValueError(
                        f"audio token_mask count ({n_mask}) > codec tokens ({n}) for batch item {b}"
                    )
                hidden_states[b, idx] = hidden_states[b, idx] + projected[:n_mask]
                latent_rows.append(emb[0])
                n_codec += 1
                if out.commitment_loss is not None:
                    codec_term = (
                        out.commitment_loss
                        if codec_term is None
                        else codec_term + out.commitment_loss
                    )
                if out.codes is not None:
                    audio_codes = out.codes
                if out.recon is not None:
                    term = audio_reconstruction_loss(out.recon, frames)
                    w = float(self.config.codec_recon_weight)
                    term = w * term
                    codec_term = term if codec_term is None else codec_term + term
                continue

            if audio_features is None:
                raise ValueError(
                    f"audio batch item {b} has token_mask but neither frames nor audio_features"
                )
            projected = self.audio_projector(audio_features[b : b + 1])[0]
            n = int(projected.shape[0])
            if n_mask > n:
                raise ValueError(
                    f"audio token_mask count ({n_mask}) > feature tokens ({n}) for batch item {b}"
                )
            hidden_states[b, idx] = hidden_states[b, idx] + projected[:n_mask]
            latent_rows.append(None)

        if n_codec > 0 and codec_term is not None:
            codec_term = codec_term / n_codec
        if any(r is not None for r in latent_rows):
            max_n = max(r.shape[0] for r in latent_rows if r is not None)
            dim = next(r.shape[-1] for r in latent_rows if r is not None)
            emb = hidden_states.new_zeros(batch, max_n, dim)
            for b, r in enumerate(latent_rows):
                if r is not None:
                    emb[b, : r.shape[0]] = r
            audio_latents = emb
        return hidden_states, audio_latents, audio_recon, audio_codes, codec_term

    def _inject_modality(
        self,
        hidden_states: torch.Tensor,
        projected: torch.Tensor,
        token_mask: torch.Tensor,
        name: str,
    ) -> torch.Tensor:
        """Add projected features onto masked token positions (per-sample).

        Collate pads features to the batch-max length, so ``projected.shape[1]``
        may exceed a sample's mask count; only the first ``n_mask`` features are used.
        """
        batch = hidden_states.shape[0]
        for b in range(batch):
            idx = token_mask[b].nonzero(as_tuple=False).squeeze(-1)
            n_mask = int(idx.numel())
            if n_mask == 0:
                continue
            n_feat = int(projected.shape[1])
            if n_mask > n_feat:
                raise ValueError(
                    f"{name} token_mask count ({n_mask}) > feature tokens ({n_feat}) "
                    f"for batch item {b}"
                )
            hidden_states[b, idx] = hidden_states[b, idx] + projected[b, :n_mask]
        return hidden_states


class LingForCausalLM(LingPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: LingConfig) -> None:
        super().__init__(config)
        self.model = LingModel(config)
        # Unified text stream head: natural language, agent actions, tool JSON, etc.
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        continuous = getattr(config, "mm_latent_mode", "continuous") == "continuous"
        gen_mode = getattr(config, "mm_gen_mode", "flow")
        flow_h = int(getattr(config, "flow_hidden_size", 0) or 0)
        if flow_h <= 0:
            # Cap relative to backbone so MM heads do not dominate small models /
            # explode on 1B+ when left at default 0.
            flow_h = min(1024, max(128, int(config.hidden_size) // 2))
        flow_max_tok = int(getattr(config, "flow_max_tokens", 4096) or 4096)

        self.image_flow = None
        self.audio_flow = None
        self.image_head = None
        self.audio_head = None

        if config.enable_image_head:
            if continuous and gen_mode == "flow":
                patch = max(int(getattr(config, "image_patch_size", 8)), 1)
                side = int(getattr(config, "max_image_side", 0) or 0)
                max_slots = int(getattr(config, "max_image_slots", 0) or config.max_image_tokens or 10000)
                if side <= 0:
                    # Derive a square side budget from slot cap.
                    side = patch * max(1, int(math.sqrt(max_slots)))
                grid = max(1, side // patch)
                # grid_size=0: 1D pos emb only — correct for non-square H×W grids.
                # Cap pos-table vs slot budget (slots still limit runtime tokens).
                self.image_flow = CondVelocityNet(
                    latent_dim=config.image_latent_dim,
                    cond_dim=config.hidden_size,
                    hidden_size=flow_h,
                    num_layers=int(getattr(config, "flow_num_layers", 2)),
                    num_heads=int(getattr(config, "flow_num_heads", 4)),
                    grid_size=0,
                    cond_drop=float(getattr(config, "flow_cond_drop", 0.1)),
                    max_tokens=max(256, min(max_slots, flow_max_tok)),
                )
            elif continuous:
                self.image_head = nn.Linear(config.hidden_size, config.image_latent_dim, bias=False)
            else:
                self.image_head = nn.Linear(config.hidden_size, config.image_vocab_size, bias=False)

        if config.enable_audio_head:
            if continuous and gen_mode == "flow":
                max_aud = int(getattr(config, "max_audio_tokens", 256) or 256)
                self.audio_flow = CondVelocityNet(
                    latent_dim=config.audio_latent_dim,
                    cond_dim=config.hidden_size,
                    hidden_size=flow_h,
                    num_layers=int(getattr(config, "flow_num_layers", 2)),
                    num_heads=int(getattr(config, "flow_num_heads", 4)),
                    grid_size=0,  # 1D frames: positional id emb only
                    cond_drop=float(getattr(config, "flow_cond_drop", 0.1)),
                    max_tokens=max(64, min(max_aud, flow_max_tok)),
                )
            elif continuous:
                self.audio_head = nn.Linear(config.hidden_size, config.audio_latent_dim, bias=False)
            else:
                self.audio_head = nn.Linear(config.hidden_size, config.audio_vocab_size, bias=False)

        self.video_head = (
            nn.Linear(config.hidden_size, config.video_vocab_size, bias=False)
            if config.enable_video_head
            else None
        )
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def _ce(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int = -100,
        reduction: str = "mean",
    ) -> torch.Tensor:
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=ignore_index,
            reduction=reduction,
        )

    @staticmethod
    def _supervised_token_count(labels: torch.Tensor, ignore_index: int = -100) -> int:
        return int((labels[:, 1:] != ignore_index).sum().item())

    @staticmethod
    def _regression_sum(pred: torch.Tensor, target: torch.Tensor, kind: str) -> torch.Tensor:
        if kind == "mse":
            return F.mse_loss(pred, target, reduction="sum")
        if kind == "cosine":
            return (1.0 - F.cosine_similarity(pred, target, dim=-1)).sum()
        return F.smooth_l1_loss(pred, target, reduction="sum")

    def _gather_slot_cond(
        self,
        hidden: torch.Tensor,
        token_mask: torch.Tensor,
        n_latents: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather per-slot conditions [B, N, H] aligned to latent length N."""
        b, _, h = hidden.shape
        device = hidden.device
        cond = hidden.new_zeros(b, n_latents, h)
        valid = torch.zeros(b, dtype=torch.bool, device=device)
        for i in range(b):
            idx = token_mask[i].nonzero(as_tuple=False).view(-1)
            if idx.numel() == 0:
                continue
            n = min(int(idx.numel()), n_latents)
            cond[i, :n] = hidden[i, idx[:n]]
            if n < n_latents:
                # Pad remaining slots with last valid condition.
                cond[i, n:] = hidden[i, idx[n - 1]].unsqueeze(0).expand(n_latents - n, -1)
            valid[i] = True
        return cond, valid

    def _continuous_slot_loss(
        self,
        pred_seq: torch.Tensor,
        target_latents: torch.Tensor,
        token_mask: torch.Tensor,
        kind: str,
    ) -> Tuple[torch.Tensor, int]:
        total = pred_seq.new_zeros(())
        n_tok = 0
        detach = bool(getattr(self.config, "detach_latent_targets", True))
        for b in range(pred_seq.size(0)):
            idx = token_mask[b].nonzero(as_tuple=False).view(-1)
            if idx.numel() == 0:
                continue
            n = min(int(idx.numel()), int(target_latents.size(1)))
            pred = pred_seq[b, idx[:n]]
            tgt = target_latents[b, :n]
            if detach:
                tgt = tgt.detach()
            total = total + self._regression_sum(pred, tgt, kind)
            # Count latent elements so mean matches per-dim MSE (not inflated by D).
            n_tok += n * int(pred.shape[-1])
        return total, n_tok

    def _flow_slot_loss(
        self,
        velocity_net: CondVelocityNet,
        hidden: torch.Tensor,
        target_latents: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, int]:
        """Flow-matching loss on masked slots only (no pad-slot leakage)."""
        detach = bool(getattr(self.config, "detach_latent_targets", True))
        total = hidden.new_zeros(())
        n_tok = 0
        batch = hidden.shape[0]
        for i in range(batch):
            idx = token_mask[i].nonzero(as_tuple=False).view(-1)
            if idx.numel() == 0:
                continue
            n = min(int(idx.numel()), int(target_latents.size(1)))
            if n <= 0:
                continue
            z1 = target_latents[i : i + 1, :n]
            if detach:
                z1 = z1.detach()
            cond = hidden[i : i + 1, idx[:n]]
            raw, _ = flow_matching_loss(velocity_net, z1, cond, reduction="sum")
            total = total + raw
            # Element count (N * D) so token-balanced mean is per-dim MSE ≈ CE scale.
            n_tok += n * int(z1.shape[-1])
        return total, n_tok

    def _encode_image_latents_only(
        self,
        pixel_values: torch.Tensor,
        pixel_hw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Per-sample encode without decode; pad latents to batch max N.

        Supports single ``[B,3,H,W]`` or multi ``[B,M,3,H,W]`` (concat M latents).
        Rows/images with ``hw=(0,0)`` stay zero and are ignored by mask-gated losses.
        """
        assert self.model.image_codec is not None
        batch = pixel_values.shape[0]
        multi = pixel_values.dim() == 5
        n_images = int(pixel_values.shape[1]) if multi else 1
        zs: List[Optional[torch.Tensor]] = []
        for b in range(batch):
            parts = []
            for m in range(n_images):
                if not self.model._sample_has_pixels(pixel_values, pixel_hw, b, m):
                    continue
                img = self.model._slice_image(pixel_values, pixel_hw, b, m)
                out = self.model.image_codec.encode(img, decode=False)
                parts.append(out.latents[0])
            if not parts:
                zs.append(None)
            else:
                zs.append(torch.cat(parts, dim=0).unsqueeze(0))
        if not any(z is not None for z in zs):
            return pixel_values.new_zeros(batch, 1, self.config.image_latent_dim)
        max_n = max(z.shape[1] for z in zs if z is not None)
        dim = next(z.shape[-1] for z in zs if z is not None)
        emb = pixel_values.new_zeros(batch, max_n, dim)
        for b, z in enumerate(zs):
            if z is not None:
                emb[b, : z.shape[1]] = z[0]
        return emb

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        image_labels: Optional[torch.LongTensor] = None,
        audio_labels: Optional[torch.LongTensor] = None,
        video_labels: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, ...], ...]] = None,
        use_cache: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs: Any,
    ) -> Union[LingCausalLMOutput, Tuple[torch.Tensor, ...]]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        # Accept image_grid_* aliases from collate.
        image_grid_h = kwargs.pop("image_grid_h", None)
        image_grid_w = kwargs.pop("image_grid_w", None)
        pixel_values = kwargs.pop("pixel_values", None)
        pixel_hw = kwargs.pop("pixel_hw", None)
        audio_values = kwargs.pop("audio_values", None)
        audio_lengths = kwargs.pop("audio_lengths", None)
        gen_pixel_values = kwargs.pop("gen_pixel_values", None)
        gen_pixel_hw = kwargs.pop("gen_pixel_hw", None)
        gen_audio_values = kwargs.pop("gen_audio_values", None)
        gen_audio_lengths = kwargs.pop("gen_audio_lengths", None)
        image_gen_token_mask = kwargs.pop("image_gen_token_mask", None)
        audio_gen_token_mask = kwargs.pop("audio_gen_token_mask", None)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            return_dict=True,
            image_grid_h=image_grid_h,
            image_grid_w=image_grid_w,
            pixel_values=pixel_values,
            pixel_hw=pixel_hw,
            audio_values=audio_values,
            audio_lengths=audio_lengths,
            **kwargs,
        )
        hidden = outputs.last_hidden_state
        logits = self.lm_head(hidden)
        continuous = getattr(self.config, "mm_latent_mode", "continuous") == "continuous"
        gen_mode = getattr(self.config, "mm_gen_mode", "flow")
        image_latents_pred = None
        audio_latents_pred = None
        if self.image_head is not None:
            image_latents_pred = self.image_head(hidden)
        if self.audio_head is not None:
            audio_latents_pred = self.audio_head(hidden)
        image_logits = image_latents_pred if not continuous else None
        audio_logits = audio_latents_pred if not continuous else None
        video_logits = self.video_head(hidden) if self.video_head is not None else None

        loss = None
        loss_breakdown: Dict[str, float] = {}
        terms: List[Tuple[str, torch.Tensor, float, int]] = []
        if labels is not None:
            terms.append(
                (
                    "text",
                    self._ce(logits, labels, reduction="sum"),
                    float(self.config.text_loss_weight),
                    self._supervised_token_count(labels),
                )
            )

        if continuous:
            # Flow/regression ONLY on gen slots + gen media. Understand uses codec recon.
            img_mask = image_gen_token_mask
            img_target_pixels = gen_pixel_values
            img_target_hw = gen_pixel_hw
            if (
                img_mask is not None
                and self.model.image_codec is not None
                and img_target_pixels is not None
                and (self.image_flow is not None or image_latents_pred is not None)
            ):
                with torch.set_grad_enabled(self.training):
                    tgt_z = self._encode_image_latents_only(img_target_pixels, img_target_hw)
                if gen_mode == "flow" and self.image_flow is not None:
                    raw, n = self._flow_slot_loss(self.image_flow, hidden, tgt_z, img_mask)
                    if n > 0:
                        terms.append(("image_flow", raw, float(self.config.image_loss_weight), n))
                elif image_latents_pred is not None:
                    kind = getattr(self.config, "image_latent_loss", "smooth_l1")
                    raw, n = self._continuous_slot_loss(
                        image_latents_pred, tgt_z, img_mask, kind
                    )
                    if n > 0:
                        terms.append(("image", raw, float(self.config.image_loss_weight), n))
                        pw = float(getattr(self.config, "image_pixel_loss_weight", 0.25))
                        if pw > 0:
                            # Per-sample decode vs native crop (variable H×W).
                            pix_sum = hidden.new_zeros(())
                            pix_n = 0
                            for b in range(image_latents_pred.size(0)):
                                idx = img_mask[b].nonzero(as_tuple=False).view(-1)
                                n_b = min(int(idx.numel()), int(tgt_z.size(1)))
                                if n_b <= 0:
                                    continue
                                z = image_latents_pred[b, idx[:n_b]].unsqueeze(0)
                                # Pad with target latents if mask shorter than full grid.
                                if n_b < tgt_z.size(1) and int(
                                    (tgt_z[b] != 0).any()
                                ):
                                    # Use only n_b tokens that form a square if possible.
                                    g = int(round(n_b**0.5))
                                    if g * g != n_b:
                                        continue
                                    z = z[:, : g * g]
                                recon = self.model.image_codec.decode_latents(z)
                                img = self.model._slice_image(
                                    img_target_pixels, img_target_hw, b
                                )
                                img = self.model.image_codec._prepare_images(img)
                                if img.shape[-2:] != recon.shape[-2:]:
                                    img = img[..., : recon.shape[-2], : recon.shape[-1]]
                                pix_sum = pix_sum + F.smooth_l1_loss(recon, img, reduction="sum")
                                pix_n += int(img.numel())
                            if pix_n > 0:
                                terms.append(
                                    (
                                        "image_pixel",
                                        pix_sum,
                                        pw * float(self.config.image_loss_weight),
                                        pix_n,
                                    )
                                )

            aud_mask = audio_gen_token_mask
            aud_target = gen_audio_values
            aud_len = gen_audio_lengths
            if (
                aud_mask is not None
                and self.model.audio_codec is not None
                and aud_target is not None
                and (self.audio_flow is not None or audio_latents_pred is not None)
            ):
                with torch.set_grad_enabled(self.training):
                    tgt_z, _, _, _, _ = self.model._encode_audio_variable(aud_target, aud_len)
                if gen_mode == "flow" and self.audio_flow is not None:
                    raw, n = self._flow_slot_loss(self.audio_flow, hidden, tgt_z, aud_mask)
                    if n > 0:
                        terms.append(("audio_flow", raw, float(self.config.audio_loss_weight), n))
                elif audio_latents_pred is not None:
                    kind = getattr(self.config, "audio_latent_loss", "smooth_l1")
                    raw, n = self._continuous_slot_loss(
                        audio_latents_pred, tgt_z, aud_mask, kind
                    )
                    if n > 0:
                        terms.append(("audio", raw, float(self.config.audio_loss_weight), n))
                        aw = float(getattr(self.config, "audio_frame_loss_weight", 0.25))
                        if aw > 0:
                            pred_z = []
                            valid_lens = []
                            for b in range(audio_latents_pred.size(0)):
                                idx = aud_mask[b].nonzero(as_tuple=False).view(-1)
                                n_b = min(int(idx.numel()), int(tgt_z.size(1)))
                                z = audio_latents_pred.new_zeros(tgt_z.size(1), tgt_z.size(2))
                                if n_b > 0:
                                    z[:n_b] = audio_latents_pred[b, idx[:n_b]]
                                if n_b < tgt_z.size(1):
                                    z[n_b:] = tgt_z[b, n_b:].detach()
                                pred_z.append(z)
                                if aud_len is not None:
                                    valid_lens.append(max(0, int(aud_len[b].item())))
                                else:
                                    valid_lens.append(n_b if n_b > 0 else 0)
                            recon = self.model.audio_codec.decode_latents(torch.stack(pred_z, dim=0))
                            fr = aud_target.new_zeros(())
                            fr_n = 0
                            for b, n_valid in enumerate(valid_lens):
                                if n_valid <= 0:
                                    continue
                                n_valid = min(n_valid, int(aud_target.shape[1]), int(recon.shape[1]))
                                fr = fr + F.smooth_l1_loss(
                                    recon[b, :n_valid], aud_target[b, :n_valid], reduction="sum"
                                )
                                fr_n += int(n_valid * aud_target.shape[-1])
                            if fr_n > 0:
                                terms.append(
                                    (
                                        "audio_frame",
                                        fr,
                                        aw * float(self.config.audio_loss_weight),
                                        fr_n,
                                    )
                                )
        else:
            if image_labels is not None and image_latents_pred is not None:
                terms.append(
                    (
                        "image",
                        self._ce(image_latents_pred, image_labels, reduction="sum"),
                        float(self.config.image_loss_weight),
                        self._supervised_token_count(image_labels),
                    )
                )
            if audio_labels is not None and audio_latents_pred is not None:
                terms.append(
                    (
                        "audio",
                        self._ce(audio_latents_pred, audio_labels, reduction="sum"),
                        float(self.config.audio_loss_weight),
                        self._supervised_token_count(audio_labels),
                    )
                )

        if video_labels is not None and video_logits is not None:
            terms.append(
                (
                    "video",
                    self._ce(video_logits, video_labels, reduction="sum"),
                    float(self.config.video_loss_weight),
                    self._supervised_token_count(video_labels),
                )
            )
        if terms:
            if self.config.loss_balance_by_tokens:
                num = None
                den = 0.0
                for name, raw_sum, w, n in terms:
                    n_eff = max(n, 1)
                    mean_n = raw_sum / n_eff
                    loss_breakdown[f"loss_{name}"] = float(mean_n.detach())
                    loss_breakdown[f"n_{name}"] = float(n)
                    term = w * raw_sum
                    num = term if num is None else num + term
                    den += w * n_eff
                loss = num / max(den, 1.0)
            else:
                parts = []
                for name, raw_sum, w, n in terms:
                    mean_n = raw_sum / max(n, 1)
                    parts.append(w * mean_n)
                    loss_breakdown[f"loss_{name}"] = float(mean_n.detach())
                    loss_breakdown[f"n_{name}"] = float(n)
                loss = sum(parts)
            loss_breakdown["loss"] = float(loss.detach())

        # Codec recon / commit (understand path encode-decode).
        if outputs.codec_loss is not None:
            c_w = float(self.config.codec_loss_weight)
            c_term = c_w * outputs.codec_loss
            loss = c_term if loss is None else loss + c_term
            loss_breakdown["loss_codec"] = float(outputs.codec_loss.detach())
            if loss is not None:
                loss_breakdown["loss"] = float(loss.detach())

        if not return_dict:
            output = (logits,)
            return ((loss,) + output) if loss is not None else output

        return LingCausalLMOutput(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=None,
            image_logits=image_logits,
            audio_logits=audio_logits,
            video_logits=video_logits,
            image_latents_pred=image_latents_pred if continuous else None,
            audio_latents_pred=audio_latents_pred if continuous else None,
            segment_slots=outputs.segment_slots,
            recurrent_memory=outputs.recurrent_memory,
            retrieval_gates=outputs.retrieval_gates,
            runtime_cache=outputs.runtime_cache,
            loss_breakdown=loss_breakdown or None,
            codec_loss=outputs.codec_loss,
            reconstructed_images=outputs.image_recon,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Optional[Tuple] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> dict:
        if past_key_values is not None:
            input_ids = input_ids[:, -1:]
        else:
            # New generation: drop stale retrieval bank.
            self.model._runtime_cache = LingRuntimeCache()

        position_ids = kwargs.get("position_ids")
        if attention_mask is not None and position_ids is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values is not None:
                position_ids = position_ids[:, -1].unsqueeze(-1)

        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache", True),
            "segment_ids": kwargs.get("segment_ids"),
            "role_ids": kwargs.get("role_ids"),
            "modality_ids": kwargs.get("modality_ids"),
            "recurrent_memory": kwargs.get("recurrent_memory"),
            "runtime_cache": kwargs.get("runtime_cache", getattr(self.model, "_runtime_cache", None)),
        }
        # Prefill only: multimodal features must reach the model. Decode steps
        # omit them (already absorbed into KV / retrieval bank).
        if past_key_values is None:
            for key in (
                "image_features",
                "image_token_mask",
                "vision_features",
                "vision_token_mask",
                "audio_features",
                "audio_token_mask",
                "video_features",
                "video_token_mask",
                "video_frame_ids",
                "pixel_values",
                "audio_values",
                "image_grid_h",
                "image_grid_w",
            ):
                if key in kwargs and kwargs[key] is not None:
                    model_inputs[key] = kwargs[key]
        return model_inputs

    def _reorder_cache(self, past_key_values, beam_idx):
        if getattr(self.model, "_runtime_cache", None) is not None:
            self.model._runtime_cache = self.model._runtime_cache.reorder(beam_idx)
        return tuple(
            tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer)
            for layer in past_key_values
        )

    @torch.no_grad()
    def generate_image_latents(
        self,
        prompt_ids: torch.LongTensor,
        num_tokens: Optional[int] = None,
        temperature: float = 1.0,
        flow_steps: Optional[int] = None,
    ) -> torch.Tensor:
        """Sample image latents via flow matching (default) or regression/discrete."""
        continuous = getattr(self.config, "mm_latent_mode", "continuous") == "continuous"
        gen_mode = getattr(self.config, "mm_gen_mode", "flow")
        n = num_tokens
        if n is None:
            if self.model.image_codec is not None:
                n = self.model.image_codec.num_tokens
            else:
                n = self.config.max_image_tokens
        if continuous and gen_mode == "flow":
            return self._generate_flow_latents(
                velocity_net=self.image_flow,
                prompt_ids=prompt_ids,
                num_tokens=n,
                modality_id=1,
                name="image_flow",
                flow_steps=flow_steps,
            )
        if continuous:
            return self._generate_continuous_latents(
                head=self.image_head,
                prompt_ids=prompt_ids,
                num_tokens=n,
                modality_id=1,
                name="image_head",
            )
        return self._generate_modality_latents(
            head=self.image_head,
            prompt_ids=prompt_ids,
            num_tokens=n,
            temperature=temperature,
            name="image_head",
            modality_id=1,
        )

    @torch.no_grad()
    def generate_image(
        self,
        prompt_ids: torch.LongTensor,
        num_tokens: Optional[int] = None,
        temperature: float = 1.0,
        flow_steps: Optional[int] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
    ) -> torch.Tensor:
        """Image generation: flow/regression latents -> codec.decode_latents -> pixels.

        ``height``/``width`` select output geometry (defaults: ``max_image_side`` square).
        Slot count is ``(H/patch)*(W/patch)`` unless ``num_tokens`` is set.
        """
        if self.model.image_codec is None:
            raise RuntimeError("image_codec is disabled; enable use_online_image_codec")
        patch = max(int(self.config.image_patch_size), 1)
        side = int(getattr(self.config, "max_image_side", 0) or 0)
        max_slots = int(getattr(self.config, "max_image_slots", 10000) or 10000)
        if height is None or width is None:
            if side > 0:
                default_side = side
            else:
                default_side = patch * max(1, int(math.sqrt(max_slots)))
            if height is None:
                height = default_side
            if width is None:
                width = default_side
        height = int(((height + patch - 1) // patch) * patch)
        width = int(((width + patch - 1) // patch) * patch)
        if num_tokens is None:
            num_tokens = (height // patch) * (width // patch)
        if num_tokens > max_slots:
            raise ValueError(
                f"requested image slots {num_tokens} exceed max_image_slots={max_slots}; "
                f"raise patch size or lower height/width"
            )
        continuous = getattr(self.config, "mm_latent_mode", "continuous") == "continuous"
        latents_or_codes = self.generate_image_latents(
            prompt_ids=prompt_ids,
            num_tokens=num_tokens,
            temperature=temperature,
            flow_steps=flow_steps,
        )
        if continuous:
            return self.model.image_codec.decode_latents(
                latents_or_codes, height=height, width=width
            )
        q = getattr(self.model.image_codec, "num_quantizers", 1) or 1
        full = latents_or_codes.new_zeros(
            latents_or_codes.shape[0], latents_or_codes.shape[1], q
        )
        full[..., 0] = latents_or_codes
        return self.model.image_codec.decode_codes(full, height=height, width=width)

    @torch.no_grad()
    def generate_audio_latents(
        self,
        prompt_ids: torch.LongTensor,
        num_tokens: Optional[int] = None,
        temperature: float = 1.0,
        flow_steps: Optional[int] = None,
    ) -> torch.Tensor:
        """Sample audio latents via flow matching (default) or regression/discrete."""
        continuous = getattr(self.config, "mm_latent_mode", "continuous") == "continuous"
        gen_mode = getattr(self.config, "mm_gen_mode", "flow")
        n = num_tokens or self.config.max_audio_tokens
        if continuous and gen_mode == "flow":
            return self._generate_flow_latents(
                velocity_net=self.audio_flow,
                prompt_ids=prompt_ids,
                num_tokens=n,
                modality_id=2,
                name="audio_flow",
                flow_steps=flow_steps,
            )
        if continuous:
            return self._generate_continuous_latents(
                head=self.audio_head,
                prompt_ids=prompt_ids,
                num_tokens=n,
                modality_id=2,
                name="audio_head",
            )
        return self._generate_modality_latents(
            head=self.audio_head,
            prompt_ids=prompt_ids,
            num_tokens=n,
            temperature=temperature,
            name="audio_head",
            modality_id=2,
        )

    @torch.no_grad()
    def _generate_flow_latents(
        self,
        velocity_net: Optional[CondVelocityNet],
        prompt_ids: torch.LongTensor,
        num_tokens: int,
        modality_id: int,
        name: str,
        flow_steps: Optional[int] = None,
    ) -> torch.Tensor:
        """Prefill prompt + gen slots, then Euler-sample latents conditioned on slot hiddens."""
        if velocity_net is None:
            raise RuntimeError(f"{name} is disabled; set mm_gen_mode=flow and enable head")
        self.model._runtime_cache = LingRuntimeCache()
        batch = prompt_ids.shape[0]
        device = prompt_ids.device
        pad_id = self.config.pad_token_id if self.config.pad_token_id is not None else 0
        gen_ids = torch.full((batch, num_tokens), pad_id, device=device, dtype=torch.long)
        full_ids = torch.cat([prompt_ids, gen_ids], dim=1)
        mod = torch.zeros_like(full_ids)
        mod[:, prompt_ids.shape[1] :] = modality_id
        out = self.model(input_ids=full_ids, modality_ids=mod, use_cache=False)
        cond = out.last_hidden_state[:, prompt_ids.shape[1] :, :]
        steps = int(flow_steps or getattr(self.config, "flow_steps", 8) or 8)
        cfg = float(getattr(self.config, "flow_cfg_scale", 1.0))
        return euler_sample(velocity_net, cond, steps=steps, cfg_scale=cfg)

    @torch.no_grad()
    def _generate_continuous_latents(
        self,
        head: Optional[nn.Module],
        prompt_ids: torch.LongTensor,
        num_tokens: int,
        modality_id: int,
        name: str,
    ) -> torch.Tensor:
        """AR continuous embedding generation; each step feeds projected latent embeds."""
        if head is None:
            raise RuntimeError(f"{name} is disabled")
        if self.model.image_latent_proj is None and modality_id == 1:
            raise RuntimeError("image_latent_proj required for continuous image gen")
        self.model._runtime_cache = LingRuntimeCache()
        batch = prompt_ids.shape[0]
        device = prompt_ids.device

        mod = torch.zeros_like(prompt_ids)
        out = self.model(input_ids=prompt_ids, modality_ids=mod, use_cache=True)
        past = out.past_key_values
        h = out.last_hidden_state[:, -1:, :]
        latents = []
        for step in range(num_tokens):
            z = head(h)[:, -1, :]  # [B, D]
            latents.append(z.unsqueeze(1))
            # Feed continuous embedding back (not a discrete id).
            if modality_id == 1:
                emb = self.model.image_latent_proj(z.unsqueeze(1))
                # 2D pos from raster order.
                gw = (
                    int(getattr(self.model.image_codec, "grid_w", 0) or 0)
                    if self.model.image_codec is not None
                    else 0
                )
                if gw <= 0:
                    gw = self.model.image_codec.grid if self.model.image_codec is not None else 1
                lim = int(getattr(self.model.vision_projector, "grid_bins", 256)) - 1
                row = torch.full((batch, 1), step // max(gw, 1), device=device, dtype=torch.long)
                col = torch.full((batch, 1), step % max(gw, 1), device=device, dtype=torch.long)
                emb = emb + self.model.vision_projector.row_emb(row.clamp(0, lim))
                emb = emb + self.model.vision_projector.col_emb(col.clamp(0, lim))
            else:
                emb = self.model.audio_latent_proj(z.unsqueeze(1))
                t = torch.full((batch, 1), step, device=device, dtype=torch.long).clamp(0, 511)
                emb = emb + self.model.audio_projector.time_emb(t)
            emb = emb + self.model.modality_emb(
                torch.full((batch, 1), modality_id, device=device, dtype=torch.long)
            )
            past_len = past[0][0].shape[2] if past is not None else prompt_ids.shape[1]
            attn = torch.ones((batch, past_len + 1), device=device, dtype=torch.long)
            out = self.model(
                inputs_embeds=emb,
                modality_ids=torch.full((batch, 1), modality_id, device=device, dtype=torch.long),
                past_key_values=past,
                attention_mask=attn,
                use_cache=True,
            )
            past = out.past_key_values
            h = out.last_hidden_state
        return torch.cat(latents, dim=1)

    @torch.no_grad()
    def _generate_modality_latents(
        self,
        head: Optional[nn.Module],
        prompt_ids: torch.LongTensor,
        num_tokens: int,
        temperature: float,
        name: str,
        modality_id: int,
    ) -> torch.LongTensor:
        """Autoregressive discrete-code generation (ablation / legacy)."""
        if head is None:
            raise RuntimeError(f"{name} is disabled")
        self.model._runtime_cache = LingRuntimeCache()
        batch = prompt_ids.shape[0]
        device = prompt_ids.device
        pad_id = self.config.pad_token_id if self.config.pad_token_id is not None else 0

        mod = torch.zeros_like(prompt_ids)
        out = self.model(input_ids=prompt_ids, modality_ids=mod, use_cache=True)
        past = out.past_key_values
        h = out.last_hidden_state[:, -1:, :]
        codes = []
        for _ in range(num_tokens):
            logits = head(h)[:, -1, :] / max(temperature, 1e-5)
            probs = F.softmax(logits.float(), dim=-1)
            token = torch.multinomial(probs, num_samples=1)
            codes.append(token)
            step_ids = torch.full((batch, 1), pad_id, device=device, dtype=torch.long)
            step_mod = torch.full((batch, 1), modality_id, device=device, dtype=torch.long)
            past_len = past[0][0].shape[2] if past is not None else prompt_ids.shape[1]
            attn = torch.ones((batch, past_len + 1), device=device, dtype=torch.long)
            out = self.model(
                input_ids=step_ids,
                modality_ids=step_mod,
                past_key_values=past,
                attention_mask=attn,
                use_cache=True,
            )
            past = out.past_key_values
            h = out.last_hidden_state
        return torch.cat(codes, dim=1)


try:
    from transformers import AutoConfig, AutoModelForCausalLM

    AutoConfig.register("ling", LingConfig)
    AutoModelForCausalLM.register(LingConfig, LingForCausalLM)
except Exception:
    pass
