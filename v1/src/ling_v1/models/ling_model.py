"""Unified LLM-centric image understanding and one-step generation model."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from ..config import LingV1Config
from .backbone import load_backbone
from .generator import OneStepVisualGenerator, sinusoidal_2d
from .lora import base_state_dict, mark_only_lora_trainable
from .vae import AsymmetricAutoencoderKL
from .vision import load_semantic_encoder


@dataclass
class LingV1Output(ModelOutput):
    loss: torch.Tensor | None = None
    language_loss: torch.Tensor | None = None
    latent_loss: torch.Tensor | None = None
    generation_loss: torch.Tensor | None = None
    size_loss: torch.Tensor | None = None
    preservation_loss: torch.Tensor | None = None
    predicted_latents: torch.Tensor | None = None
    reconstructed_images: torch.Tensor | None = None
    size_logits: tuple[torch.Tensor, torch.Tensor] | None = None


class LingV1ForConditionalGeneration(PreTrainedModel):
    """All semantic conditions enter the LLM; the generator reads only LLM states."""

    config_class = LingV1Config
    base_model_prefix = "ling_v1"
    main_input_name = "input_ids"
    _tied_weights_keys: ClassVar[dict[str, str]] = {
        "backbone.lm_head.weight": "backbone.embedding.weight"
    }
    _keys_to_ignore_on_load_missing: ClassVar[set[str]] = {r"backbone\.lm_head\.weight"}

    def __init__(self, config: LingV1Config):
        super().__init__(config)
        config.validate()
        self.vae = (
            AsymmetricAutoencoderKL.from_pretrained(config.vae.pretrained_path)
            if config.vae.pretrained_path
            else AsymmetricAutoencoderKL(config.vae)
        )
        if self.vae.config.latent_channels != config.vae.latent_channels:
            raise ValueError("Pretrained VAE latent_channels does not match the model config")
        if self.vae.config.compression_ratio != config.vae.compression_ratio:
            raise ValueError("Pretrained VAE compression_ratio does not match the model config")
        self.semantic_encoder = load_semantic_encoder(config.vision)
        self.backbone = load_backbone(config.backbone)
        hidden = config.backbone.hidden_size
        self.understanding_projector = nn.Sequential(
            nn.LayerNorm(config.vision.hidden_size),
            nn.Linear(config.vision.hidden_size, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.source_latent_projector = nn.Sequential(
            nn.LayerNorm(config.vae.latent_channels),
            nn.Linear(config.vae.latent_channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.visual_query = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        # Internal serializer tokens: input/semantic/latent/output boundaries.
        self.structure_tokens = nn.Embedding(9, hidden)
        self.source_position = nn.Linear(hidden, hidden)
        self.geometry_projector = nn.Sequential(nn.Linear(4, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.visual_position = nn.Linear(hidden, hidden)
        self.visual_generator = OneStepVisualGenerator(config.generator, hidden)
        self.latent_aux_head = nn.Linear(hidden, config.vae.latent_channels)
        # Predict height/width in VAE-grid units within the configured geometry range.
        geometry_side = config.data.max_image_side or round(config.data.max_image_pixels**0.5)
        self.geometry_side = max(config.vae.compression_ratio, geometry_side)
        self.size_bins = max(16, self.geometry_side // config.vae.compression_ratio)
        self.height_head = nn.Linear(hidden, self.size_bins)
        self.width_head = nn.Linear(hidden, self.size_bins)
        self.post_init()

    def _init_weights(self, _module: nn.Module) -> None:
        # Child modules already initialize themselves, including loaded HF backbones.
        return

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def freeze_for_stage(self, stage: str) -> None:
        self.requires_grad_(False)
        if stage == "vae":
            self.vae.requires_grad_(True)
            return
        if stage not in {"base", "sft"}:
            raise ValueError(f"Unknown stage={stage!r}")
        self.understanding_projector.requires_grad_(True)
        self.source_latent_projector.requires_grad_(True)
        self.visual_query.requires_grad_(True)
        self.structure_tokens.requires_grad_(True)
        self.source_position.requires_grad_(True)
        self.geometry_projector.requires_grad_(True)
        self.visual_position.requires_grad_(True)
        self.visual_generator.requires_grad_(True)
        self.latent_aux_head.requires_grad_(True)
        self.height_head.requires_grad_(True)
        self.width_head.requires_grad_(True)
        if not self.config.backbone.freeze:
            if self.config.backbone.tuning_mode == "full":
                self.backbone.requires_grad_(True)
            elif self.config.backbone.tuning_mode == "lora":
                mark_only_lora_trainable(self.backbone)
        if not self.config.vision.freeze:
            self.semantic_encoder.requires_grad_(True)

    def _text_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.backbone.get_input_embeddings()(input_ids)

    def _encode_source_batch(self, batch_image: torch.Tensor) -> torch.Tensor:
        batch_size = batch_image.shape[0]
        image_h, image_w = batch_image.shape[-2:]
        with torch.set_grad_enabled(any(p.requires_grad for p in self.semantic_encoder.parameters())):
            semantic, semantic_grid = self.semantic_encoder(batch_image)
        semantic = self.understanding_projector(semantic)
        semantic_h, semantic_w = semantic_grid
        semantic_position = sinusoidal_2d(
            semantic_h,
            semantic_w,
            self.config.backbone.hidden_size,
            semantic.device,
            semantic.dtype,
        ).flatten(2).transpose(1, 2)
        semantic = (semantic + self.source_position(semantic_position)).reshape(
            batch_size, semantic_h, semantic_w, -1
        )
        semantic_row = self.structure_tokens.weight[7][None, None, None, :].expand(
            batch_size, semantic_h, 1, -1
        )
        semantic = torch.cat([semantic_row, semantic], dim=2).reshape(
            batch_size, semantic_h * (semantic_w + 1), -1
        )
        with torch.set_grad_enabled(any(p.requires_grad for p in self.vae.encoder.parameters())):
            source = self.vae.encode(batch_image).mode()
        merge = self.config.vision.source_latent_merge
        if merge > 1:
            source = F.avg_pool2d(source, kernel_size=merge, stride=merge, ceil_mode=True)
        grid_h, grid_w = source.shape[-2:]
        source = source.flatten(2).transpose(1, 2)
        source = self.source_latent_projector(source)
        source_position = sinusoidal_2d(
            grid_h, grid_w, self.config.backbone.hidden_size, source.device, source.dtype
        ).flatten(2).transpose(1, 2)
        source = (source + self.source_position(source_position)).reshape(
            batch_size, grid_h, grid_w, -1
        )
        row_token = self.structure_tokens.weight[7][None, None, None, :].expand(
            batch_size, grid_h, 1, -1
        )
        source = torch.cat([row_token, source], dim=2).reshape(
            batch_size, grid_h * (grid_w + 1), -1
        )
        geometry = source.new_tensor(
            [[image_h / self.geometry_side, image_w / self.geometry_side,
              grid_h / self.size_bins, grid_w / self.size_bins]]
        ).expand(batch_size, -1)
        geometry = self.geometry_projector(geometry)[:, None, :]
        tokens = self.structure_tokens.weight
        blocks = [
            tokens[0][None, None, :].expand(batch_size, -1, -1), geometry,
            tokens[1][None, None, :].expand(batch_size, -1, -1), semantic,
            tokens[2][None, None, :].expand(batch_size, -1, -1),
            tokens[3][None, None, :].expand(batch_size, -1, -1), source,
            tokens[4][None, None, :].expand(batch_size, -1, -1),
            tokens[5][None, None, :].expand(batch_size, -1, -1),
        ]
        return torch.cat(blocks, dim=1)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.config.vision.freeze:
            self.semantic_encoder.eval()
        # Stage 2/3 freeze the validated VAE; Stage 1 trains it standalone.
        if not any(parameter.requires_grad for parameter in self.vae.parameters()):
            self.vae.eval()
        return self

    def _assemble_prefix(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        source_images: Sequence[Sequence[torch.Tensor]] | None,
        image_insertions: Sequence[Sequence[tuple[int, int]]] | None = None,
        labels: torch.Tensor | None = None,
        label_attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        text = self._text_embeddings(input_ids)
        sequences: list[torch.Tensor] = []
        lengths: list[int] = []
        pooled: list[torch.Tensor] = []
        language_labels: list[torch.Tensor] = []
        encoded_by_location: dict[tuple[int, int], torch.Tensor] = {}
        if source_images is not None:
            shape_groups: dict[tuple[int, ...], list[tuple[int, int, torch.Tensor]]] = {}
            for row, images in enumerate(source_images):
                for image_index, image in enumerate(images):
                    shape_groups.setdefault(tuple(image.shape), []).append(
                        (row, image_index, image.to(text))
                    )
            for group in shape_groups.values():
                encoded_group = self._encode_source_batch(
                    torch.stack([image for _, _, image in group])
                )
                for encoded, (row, image_index, _) in zip(encoded_group, group, strict=True):
                    encoded_by_location[(row, image_index)] = encoded
        for row in range(input_ids.shape[0]):
            text_length = int(attention_mask[row].sum().item())
            text_row = text[row, :text_length]
            parts: list[torch.Tensor] = []
            if source_images is not None:
                encoded_images = [
                    encoded_by_location[(row, image_index)]
                    for image_index, _ in enumerate(source_images[row])
                ]
            else:
                encoded_images = []
            insertions = list(image_insertions[row]) if image_insertions is not None else []
            if insertions:
                by_offset: dict[int, list[int]] = {}
                for offset, image_index in insertions:
                    if offset < 0 or offset > text_length:
                        raise ValueError(f"Image insertion offset {offset} exceeds text length")
                    if image_index >= len(encoded_images):
                        raise ValueError(f"Image insertion index {image_index} is unavailable")
                    by_offset.setdefault(offset, []).append(image_index)
                for offset in range(text_length + 1):
                    parts.extend(encoded_images[index] for index in by_offset.get(offset, []))
                    if offset < text_length:
                        parts.append(text_row[offset : offset + 1])
                used = {index for _, index in insertions}
                parts.extend(image for index, image in enumerate(encoded_images) if index not in used)
            else:
                parts = [text_row, *encoded_images]
            context_length = sum(part.shape[0] for part in parts)
            target_ids = None
            if labels is not None and label_attention_mask is not None:
                target_length = int(label_attention_mask[row].sum().item())
                if target_length:
                    target_ids = labels[row, :target_length].clamp_min(0)
                    parts.append(self._text_embeddings(target_ids))
            sequence = torch.cat(parts, dim=0)
            sequences.append(sequence)
            lengths.append(sequence.shape[0])
            pooled.append(sequence.mean(dim=0))
            row_labels = input_ids.new_full((sequence.shape[0],), -100)
            if target_ids is not None:
                row_labels[context_length:] = target_ids
            language_labels.append(row_labels)
        max_length = max(lengths)
        embeddings = text.new_zeros(len(sequences), max_length, text.shape[-1])
        mask = attention_mask.new_zeros(len(sequences), max_length)
        aligned_labels = input_ids.new_full((len(sequences), max_length), -100)
        for row, sequence in enumerate(sequences):
            embeddings[row, : sequence.shape[0]] = sequence
            mask[row, : sequence.shape[0]] = 1
            aligned_labels[row, : sequence.shape[0]] = language_labels[row]
        if max_length > self.config.backbone.max_sequence_length:
            raise ValueError(
                f"Serialized prefix length {max_length} exceeds "
                f"max_sequence_length={self.config.backbone.max_sequence_length}"
            )
        return embeddings, mask, torch.stack(pooled), aligned_labels

    def _query_embeddings(self, batch: int, grid_h: int, grid_w: int, reference: torch.Tensor) -> torch.Tensor:
        hidden = self.config.backbone.hidden_size
        position = sinusoidal_2d(grid_h, grid_w, hidden, reference.device, reference.dtype)
        position = position.flatten(2).transpose(1, 2)
        query = self.visual_query.expand(batch, grid_h * grid_w, -1)
        query = (query + self.visual_position(position).expand(batch, -1, -1)).reshape(
            batch, grid_h, grid_w, hidden
        )
        row_token = self.structure_tokens.weight[7][None, None, None, :].expand(
            batch, grid_h, 1, hidden
        )
        return torch.cat([row_token, query], dim=2).reshape(batch, grid_h * (grid_w + 1), hidden)

    @staticmethod
    def _select_visual_states(hidden: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        rows = hidden.reshape(hidden.shape[0], grid_h, grid_w + 1, hidden.shape[-1])
        return rows[:, :, 1:, :].reshape(hidden.shape[0], grid_h * grid_w, hidden.shape[-1])

    def predict_grid(self, pooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.height_head(pooled), self.width_head(pooled)

    def _contextualize(self, embeddings: torch.Tensor, mask: torch.Tensor):
        return self.backbone(
            inputs_embeds=embeddings,
            attention_mask=mask,
            output_hidden_states=True,
            use_cache=False,
        )

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        label_attention_mask: torch.Tensor | None = None,
        source_images: Sequence[Sequence[torch.Tensor]] | None = None,
        image_insertions: Sequence[Sequence[tuple[int, int]]] | None = None,
        target_images: torch.Tensor | None = None,
        output_size: tuple[int, int] | None = None,
        seed: int | None = None,
        decode_output: bool = True,
        **_kwargs,
    ) -> LingV1Output:
        # Target-side text is supervision, never an image-generator condition.
        prefix, prefix_mask, _pooled, language_labels = self._assemble_prefix(
            input_ids,
            attention_mask,
            source_images,
            image_insertions,
            None if target_images is not None else labels,
            None if target_images is not None else label_attention_mask,
        )
        has_image_target = target_images is not None or output_size is not None or (
            labels is None and source_images is not None
        )
        if not has_image_target:
            prefix_output = self._contextualize(prefix, prefix_mask)
            prefix_hidden = (
                prefix_output.hidden_states[-1]
                if prefix_output.hidden_states is not None
                else prefix_output.last_hidden_state
            )
            last_indices = prefix_mask.sum(dim=1).long().sub(1).clamp_min(0)
            contextual_pooled = prefix_hidden[
                torch.arange(prefix_hidden.shape[0], device=prefix_hidden.device), last_indices
            ]
            size_logits = self.predict_grid(contextual_pooled)
            logits = prefix_output.logits
            language_loss = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                language_labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            return LingV1Output(loss=language_loss, language_loss=language_loss, size_logits=size_logits)
        if target_images is not None:
            height, width = target_images.shape[-2:]
        elif output_size is not None:
            height, width = output_size
        elif source_images and source_images[0]:
            height, width = source_images[0][0].shape[-2:]
        else:
            # Unknown text-to-image size: predict the internal header first.
            prefix_output = self._contextualize(prefix, prefix_mask)
            prefix_hidden = (
                prefix_output.hidden_states[-1]
                if prefix_output.hidden_states is not None
                else prefix_output.last_hidden_state
            )
            last_indices = prefix_mask.sum(dim=1).long().sub(1).clamp_min(0)
            contextual_pooled = prefix_hidden[
                torch.arange(prefix_hidden.shape[0], device=prefix_hidden.device), last_indices
            ]
            size_logits = self.predict_grid(contextual_pooled)
            grid_h = int(size_logits[0].argmax(dim=-1)[0].item()) + 1
            grid_w = int(size_logits[1].argmax(dim=-1)[0].item()) + 1
            height, width = grid_h * self.vae.compression_ratio, grid_w * self.vae.compression_ratio
        grid_h = (height + self.vae.compression_ratio - 1) // self.vae.compression_ratio
        grid_w = (width + self.vae.compression_ratio - 1) // self.vae.compression_ratio
        queries = self._query_embeddings(prefix.shape[0], grid_h, grid_w, prefix)
        output_geometry = prefix.new_tensor(
            [[height / self.geometry_side, width / self.geometry_side,
              grid_h / self.size_bins, grid_w / self.size_bins]]
        ).expand(prefix.shape[0], -1)
        output_header = torch.stack(
            [self.structure_tokens.weight[6].expand(prefix.shape[0], -1),
             self.geometry_projector(output_geometry)], dim=1
        )
        output_end = self.structure_tokens.weight[8][None, None, :].expand(
            prefix.shape[0], 1, -1
        )
        embeddings = torch.cat([prefix, output_header, queries, output_end], dim=1)
        if embeddings.shape[1] > self.config.backbone.max_sequence_length:
            raise ValueError(
                f"Serialized sequence length {embeddings.shape[1]} exceeds "
                f"max_sequence_length={self.config.backbone.max_sequence_length}"
            )
        query_mask = prefix_mask.new_ones(
            prefix.shape[0], output_header.shape[1] + queries.shape[1] + output_end.shape[1]
        )
        full_mask = torch.cat([prefix_mask, query_mask], dim=1)
        full_language_labels = torch.cat(
            [language_labels, language_labels.new_full(query_mask.shape, -100)], dim=1
        )
        output = self._contextualize(embeddings, full_mask)
        hidden = output.hidden_states[-1] if output.hidden_states is not None else output.last_hidden_state
        last_prefix_indices = prefix_mask.sum(dim=1).long().sub(1).clamp_min(0)
        contextual_pooled = hidden[
            torch.arange(hidden.shape[0], device=hidden.device), last_prefix_indices
        ]
        size_logits = self.predict_grid(contextual_pooled)
        visual_states = self._select_visual_states(
            hidden[:, -(queries.shape[1] + 1) : -1], grid_h, grid_w
        )
        rng = None
        if seed is not None:
            rng = torch.Generator(device=visual_states.device).manual_seed(seed)
        predicted = self.visual_generator(visual_states, (grid_h, grid_w), generator=rng)
        need_preservation_decode = (
            target_images is not None
            and self.config.train.preservation_loss_weight > 0
            and source_images is not None
        )
        reconstructed = (
            self.vae.decode(predicted, (height, width))
            if decode_output or need_preservation_decode
            else None
        )
        result = LingV1Output(
            predicted_latents=predicted,
            reconstructed_images=reconstructed,
            size_logits=size_logits,
        )
        if (full_language_labels != -100).any():
            logits = output.logits
            result.language_loss = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                full_language_labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        if target_images is not None:
            with torch.no_grad():
                target_latents = self.vae.encode(target_images).mode()
            generation_loss = F.smooth_l1_loss(predicted.float(), target_latents.float())
            latent_aux = self.latent_aux_head(visual_states).transpose(1, 2).reshape_as(target_latents)
            latent_loss = F.smooth_l1_loss(latent_aux.float(), target_latents.float())
            height_target = torch.full(
                (prefix.shape[0],), grid_h - 1, device=prefix.device, dtype=torch.long
            ).clamp_max(self.size_bins - 1)
            width_target = torch.full_like(height_target, grid_w - 1).clamp_max(self.size_bins - 1)
            size_loss = F.cross_entropy(size_logits[0], height_target) + F.cross_entropy(size_logits[1], width_target)
            total = (
                self.config.train.generation_loss_weight * generation_loss
                + self.config.train.latent_loss_weight * latent_loss
                + self.config.train.size_loss_weight * size_loss
            )
            if (
                self.config.train.preservation_loss_weight > 0
                and source_images
                and all(len(images) == 1 for images in source_images)
                and all(image.shape == target_images[0].shape for images in source_images for image in images)
            ):
                source_batch = torch.stack([images[0] for images in source_images])
                if reconstructed is None:
                    raise RuntimeError("Preservation loss requires decoded output")
                preservation = F.l1_loss(reconstructed.float(), source_batch.float())
                total = total + self.config.train.preservation_loss_weight * preservation
                result.preservation_loss = preservation
            if result.language_loss is not None:
                total = total + self.config.train.text_loss_weight * result.language_loss
            result.loss = total
            result.generation_loss = generation_loss
            result.latent_loss = latent_loss
            result.size_loss = size_loss
        elif result.language_loss is not None:
            result.loss = result.language_loss
        return result

    @torch.inference_mode()
    def generate_image(self, **kwargs: Any) -> torch.Tensor:
        output = self.forward(**kwargs, decode_output=True).reconstructed_images
        if output is None:
            raise RuntimeError("Image decode was unexpectedly disabled")
        return output.clamp(-1.0, 1.0)

    @torch.inference_mode()
    def generate_text(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        source_images: Sequence[Sequence[torch.Tensor]] | None = None,
        image_insertions: Sequence[Sequence[tuple[int, int]]] | None = None,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        eos_token_id: int | None = None,
        seed: int | None = None,
    ) -> torch.Tensor:
        prefix, prefix_mask, _, _ = self._assemble_prefix(
            input_ids, attention_mask, source_images, image_insertions
        )
        if prefix.shape[1] + max_new_tokens > self.config.backbone.max_sequence_length:
            raise ValueError("Text generation would exceed backbone.max_sequence_length")
        generated: list[torch.Tensor] = []
        rng = torch.Generator(device=prefix.device).manual_seed(seed) if seed is not None else None
        if self.config.backbone.backend == "hf":
            output = self.backbone(
                inputs_embeds=prefix,
                attention_mask=prefix_mask,
                output_hidden_states=False,
                use_cache=True,
            )
            cache = output.past_key_values
            running_mask = prefix_mask
            for _ in range(max_new_tokens):
                logits = output.logits[:, -1]
                token = self._sample_token(logits, temperature, rng)
                generated.append(token)
                if eos_token_id is not None and bool((token == eos_token_id).all()):
                    break
                running_mask = torch.cat([running_mask, running_mask.new_ones(token.shape)], dim=1)
                output = self.backbone(
                    input_ids=token,
                    attention_mask=running_mask,
                    past_key_values=cache,
                    output_hidden_states=False,
                    use_cache=True,
                )
                cache = output.past_key_values
        else:
            running = prefix
            running_mask = prefix_mask
            for _ in range(max_new_tokens):
                output = self.backbone(
                    inputs_embeds=running,
                    attention_mask=running_mask,
                    output_hidden_states=False,
                    use_cache=False,
                )
                token = self._sample_token(output.logits[:, -1], temperature, rng)
                generated.append(token)
                if eos_token_id is not None and bool((token == eos_token_id).all()):
                    break
                running = torch.cat([running, self._text_embeddings(token)], dim=1)
                running_mask = torch.cat([running_mask, running_mask.new_ones(token.shape)], dim=1)
        return torch.cat(generated, dim=1) if generated else input_ids.new_empty(input_ids.shape[0], 0)

    @staticmethod
    def _sample_token(
        logits: torch.Tensor,
        temperature: float,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        if temperature <= 0:
            return logits.argmax(dim=-1, keepdim=True)
        probabilities = torch.softmax(logits.float() / temperature, dim=-1)
        return torch.multinomial(probabilities, 1, generator=generator)

    def save_pretrained(self, directory: str | Path, **kwargs) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        saved_config = copy.deepcopy(self.config)
        saved_config.vae.pretrained_path = None
        if saved_config.backbone.backend == "hf" and hasattr(self.backbone, "save_pretrained"):
            self.backbone.save_pretrained(
                path / "backbone", state_dict=base_state_dict(self.backbone)
            )
            saved_config.backbone.model_name = "backbone"
        if saved_config.vision.backend == "hf" and hasattr(self.semantic_encoder, "save_pretrained"):
            self.semantic_encoder.save_pretrained(path / "semantic_encoder")
            saved_config.vision.model_name = "semantic_encoder"
        original_config = self.config
        try:
            self.config = saved_config
            kwargs.setdefault("safe_serialization", True)
            super().save_pretrained(path, **kwargs)
        finally:
            self.config = original_config

    @classmethod
    def from_pretrained(cls, directory: str | Path, *model_args, **kwargs):
        path = Path(directory)
        kwargs.pop("map_location", None)  # CPU is Transformers' default loading target.
        config = LingV1Config.load(path / "config.json")
        if config.backbone.backend == "hf" and not Path(config.backbone.model_name).is_absolute():
            config.backbone.model_name = str(path / config.backbone.model_name)
        if config.vision.backend == "hf" and not Path(config.vision.model_name).is_absolute():
            config.vision.model_name = str(path / config.vision.model_name)
        return super().from_pretrained(path, *model_args, config=config, **kwargs)
