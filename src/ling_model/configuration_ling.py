"""Configuration for LingModel."""

from __future__ import annotations

from typing import Optional

try:
    from transformers import PretrainedConfig
except ImportError:  # Allows static tests before ML dependencies are installed.

    class PretrainedConfig:  # type: ignore[no-redef]
        model_type = ""

        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

        def to_dict(self):
            return dict(self.__dict__)

        @classmethod
        def from_json_file(cls, path: str):
            import json
            from pathlib import Path

            return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

        def save_pretrained(self, save_directory: str):
            import json
            from pathlib import Path

            path = Path(save_directory)
            path.mkdir(parents=True, exist_ok=True)
            (path / "config.json").write_text(
                json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )


class LingConfig(PretrainedConfig):
    """Configuration for the Ling decoder-only multimodal model.

    Output design (aligned with mainstream practice):
    - text / agent / structured control -> shared lm_head (unified text stream)
    - image generation -> continuous latent head (default) or discrete codes (ablation)
    - audio generation -> audio_head over discrete audio codes
    - video generation -> reserved (enable_video_head=False by default)
    """

    model_type = "ling"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 65536,
        hidden_size: int = 768,
        intermediate_size: int = 2048,
        num_hidden_layers: int = 8,
        num_attention_heads: int = 12,
        num_key_value_heads: int = 4,
        recurrent_depth: int = 1,
        max_position_embeddings: int = 32768,
        block_size: int = 1024,
        num_segment_slots: int = 4,
        retrieval_layer_interval: int = 3,
        retrieval_top_k: int = 8,
        retrieval_top_k_min: int = 0,
        retrieval_gate_threshold: float = 0.05,
        local_window_size: int = 4096,
        recurrent_memory_size: int = 4,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        attention_dropout: float = 0.0,
        hidden_dropout: float = 0.0,
        initializer_range: float = 0.02,
        tie_word_embeddings: bool = True,
        use_cache: bool = True,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        # Hybrid position / retrieval bias.
        num_segment_buckets: int = 256,
        num_retrieval_distance_buckets: int = 32,
        num_memory_age_buckets: int = 16,
        # Modality / role embeddings.
        num_modalities: int = 8,
        num_roles: int = 8,
        # Modality generation heads (text uses lm_head).
        image_vocab_size: int = 8192,
        audio_vocab_size: int = 4096,
        video_vocab_size: int = 8192,
        enable_image_head: bool = True,
        enable_audio_head: bool = True,
        enable_video_head: bool = False,
        # Understanding projectors (precomputed or codec features).
        vision_hidden_size: int = 768,
        audio_hidden_size: int = 768,
        video_hidden_size: int = 768,
        max_image_tokens: int = 10000,
        max_audio_tokens: int = 256,
        max_video_frames: int = 16,
        max_video_tokens_per_frame: int = 64,
        # Image codec defaults.
        image_codebook_size: int = 8192,
        image_num_quantizers: int = 3,
        image_latent_dim: int = 256,
        image_patch_size: int = 8,
        # Geometry follows each image's H×W.
        # max_image_slots: hard budget (user OK up to ~10k). Larger patch => fewer slots.
        # max_image_side: optional extra crop cap; 0 = disabled (prefer slot budget).
        max_image_slots: int = 10000,
        max_image_side: int = 0,
        image_grid_bins: int = 256,  # 2D row/col emb size (covers large grids)
        image_size: Optional[int] = None,
        # Audio codec defaults (frame-level residual VQ).
        audio_codebook_size: int = 4096,
        audio_num_quantizers: int = 2,
        audio_latent_dim: int = 256,
        audio_frame_dim: int = 80,
        # Multi-head loss weights (text is primary for limited-data training).
        text_loss_weight: float = 1.0,
        image_loss_weight: float = 0.5,
        audio_loss_weight: float = 0.5,
        video_loss_weight: float = 0.5,
        loss_balance_by_tokens: bool = True,
        # End-to-end codecs (trainable). Offline features are fallback only.
        use_online_image_codec: bool = True,
        use_online_audio_codec: bool = True,
        codec_loss_weight: float = 0.1,
        codec_recon_weight: float = 1.0,
        codec_perc_weight: float = 0.1,
        codec_grad_weight: float = 0.05,
        codec_lpips_weight: float = 0.1,  # 0 disables; needs torchvision for VGG LPIPS
        # Continuous latents (default). "discrete" keeps VQ + CE heads for ablation.
        mm_latent_mode: str = "continuous",
        use_vq: bool = False,
        detach_latent_targets: bool = True,
        image_latent_loss: str = "smooth_l1",  # mse | smooth_l1 | cosine
        audio_latent_loss: str = "smooth_l1",
        image_pixel_loss_weight: float = 0.25,
        audio_frame_loss_weight: float = 0.25,
        # Continuous generation: flow matching (default) | regression
        mm_gen_mode: str = "flow",
        flow_steps: int = 8,  # speed-first default
        flow_hidden_size: int = 0,  # 0 -> min(1024, max(128, hidden_size // 2))
        flow_max_tokens: int = 4096,  # pos-emb table size for flow (caps RAM vs max_image_slots)
        flow_num_layers: int = 2,
        flow_num_heads: int = 4,
        flow_cfg_scale: float = 1.0,  # 1.0 = off (fast); try 1.5~3 for quality
        flow_cond_drop: float = 0.1,
        **kwargs,
    ) -> None:
        # Drop legacy multi-head flags if present in old configs.
        for legacy in (
            "action_vocab_size",
            "state_vocab_size",
            "memory_vocab_size",
            "coordinate_bins",
            "enable_action_head",
            "enable_state_head",
            "enable_memory_head",
            "enable_coordinate_head",
            "image_load_mode",
            "image_crop",
        ):
            kwargs.pop(legacy, None)

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.recurrent_depth = recurrent_depth
        self.max_position_embeddings = max_position_embeddings
        self.block_size = block_size
        self.num_segment_slots = num_segment_slots
        self.retrieval_layer_interval = retrieval_layer_interval
        self.retrieval_top_k = retrieval_top_k
        self.retrieval_top_k_min = retrieval_top_k_min
        self.retrieval_gate_threshold = retrieval_gate_threshold
        self.local_window_size = local_window_size
        self.recurrent_memory_size = recurrent_memory_size
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.attention_dropout = attention_dropout
        self.hidden_dropout = hidden_dropout
        self.initializer_range = initializer_range
        self.use_cache = use_cache
        self.num_segment_buckets = num_segment_buckets
        self.num_retrieval_distance_buckets = num_retrieval_distance_buckets
        self.num_memory_age_buckets = num_memory_age_buckets
        self.num_modalities = num_modalities
        self.num_roles = num_roles
        self.image_vocab_size = image_vocab_size
        self.audio_vocab_size = audio_vocab_size
        self.video_vocab_size = video_vocab_size
        self.enable_image_head = enable_image_head
        self.enable_audio_head = enable_audio_head
        self.enable_video_head = enable_video_head
        self.vision_hidden_size = vision_hidden_size
        self.audio_hidden_size = audio_hidden_size
        self.video_hidden_size = video_hidden_size
        self.max_image_tokens = max_image_tokens
        self.max_audio_tokens = max_audio_tokens
        self.max_video_frames = max_video_frames
        self.max_video_tokens_per_frame = max_video_tokens_per_frame
        self.image_codebook_size = image_codebook_size
        self.image_num_quantizers = image_num_quantizers
        self.image_latent_dim = image_latent_dim
        self.image_patch_size = image_patch_size
        if image_size is not None and max_image_side == 0:
            max_image_side = int(image_size)
        self.max_image_slots = int(max_image_slots)
        self.max_image_side = int(max_image_side)
        self.image_grid_bins = int(image_grid_bins)
        # Keep tokens budget aligned with slots budget.
        if self.max_image_tokens < self.max_image_slots:
            self.max_image_tokens = self.max_image_slots
        # Compat alias for older call sites / tests.
        self.image_size = self.max_image_side if self.max_image_side > 0 else None
        self.audio_codebook_size = audio_codebook_size
        self.audio_num_quantizers = audio_num_quantizers
        self.audio_latent_dim = audio_latent_dim
        self.audio_frame_dim = audio_frame_dim
        self.text_loss_weight = text_loss_weight
        self.image_loss_weight = image_loss_weight
        self.audio_loss_weight = audio_loss_weight
        self.video_loss_weight = video_loss_weight
        self.loss_balance_by_tokens = loss_balance_by_tokens
        self.use_online_image_codec = use_online_image_codec
        self.use_online_audio_codec = use_online_audio_codec
        self.codec_loss_weight = codec_loss_weight
        self.codec_recon_weight = codec_recon_weight
        self.codec_perc_weight = codec_perc_weight
        self.codec_grad_weight = codec_grad_weight
        self.codec_lpips_weight = codec_lpips_weight
        self.mm_latent_mode = mm_latent_mode
        # Continuous mode forces no VQ unless explicitly overridden with discrete mode.
        if mm_latent_mode == "continuous" and not use_vq:
            self.use_vq = False
        else:
            self.use_vq = bool(use_vq) or mm_latent_mode == "discrete"
        self.detach_latent_targets = detach_latent_targets
        self.image_latent_loss = image_latent_loss
        self.audio_latent_loss = audio_latent_loss
        self.image_pixel_loss_weight = image_pixel_loss_weight
        self.audio_frame_loss_weight = audio_frame_loss_weight
        self.mm_gen_mode = mm_gen_mode
        self.flow_steps = flow_steps
        self.flow_hidden_size = flow_hidden_size
        self.flow_max_tokens = int(flow_max_tokens)
        self.flow_num_layers = flow_num_layers
        self.flow_num_heads = flow_num_heads
        self.flow_cfg_scale = flow_cfg_scale
        self.flow_cond_drop = flow_cond_drop
        self._validate()

    def _validate(self) -> None:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.num_segment_slots <= 0:
            raise ValueError("num_segment_slots must be positive")
        if self.recurrent_depth <= 0:
            raise ValueError("recurrent_depth must be positive")
        if self.retrieval_top_k_min < 0:
            raise ValueError("retrieval_top_k_min must be non-negative")
        if self.retrieval_top_k < self.retrieval_top_k_min:
            raise ValueError("retrieval_top_k must be >= retrieval_top_k_min")
        if self.image_patch_size <= 0:
            raise ValueError("image_patch_size must be positive")
        if self.max_image_slots <= 0:
            raise ValueError("max_image_slots must be positive")
        if self.max_image_side < 0:
            raise ValueError("max_image_side must be >= 0 (0 disables the side cap)")
        if self.max_image_side > 0 and self.max_image_side % self.image_patch_size != 0:
            raise ValueError("max_image_side must be divisible by image_patch_size when > 0")
        if self.image_grid_bins < 8:
            raise ValueError("image_grid_bins must be >= 8")
