"""LingModel package."""

from .configuration_ling import LingConfig
from .agent import (
    ACTION_TO_ID,
    ACTION_TYPES,
    build_agent_turn,
    decode_action,
    encode_action,
    parse_action_text,
    render_action_text,
)
from .data import (
    MODALITY_TO_ID,
    ROLE_TO_ID,
    build_sft_labels,
    collate_causal_batch,
    format_messages,
    iter_text_records,
    iter_training_records,
    pack_token_ids,
)

try:
    from .modeling_ling import LingForCausalLM, LingModel
    from .cache import LingRuntimeCache
    from .image_codec import LingAudioCodec, LingImageCodec
    from .flow_matching import CondVelocityNet, euler_sample, flow_matching_loss
    from .long_context import chunked_forward, needle_retrieval_score
    from .eval import batch_perplexity, generation_smoke, sequence_nll
    from .dataset import LingMultimodalDataset, multimodal_collate_fn
except ImportError:
    LingForCausalLM = None
    LingModel = None
    LingRuntimeCache = None
    LingImageCodec = None
    LingAudioCodec = None
    CondVelocityNet = None
    euler_sample = None
    flow_matching_loss = None
    chunked_forward = None
    needle_retrieval_score = None
    batch_perplexity = None
    generation_smoke = None
    sequence_nll = None
    LingMultimodalDataset = None
    multimodal_collate_fn = None

__all__ = [
    "LingConfig",
    "LingForCausalLM",
    "LingModel",
    "LingRuntimeCache",
    "LingImageCodec",
    "LingAudioCodec",
    "CondVelocityNet",
    "euler_sample",
    "flow_matching_loss",
    "LingMultimodalDataset",
    "multimodal_collate_fn",
    "ROLE_TO_ID",
    "MODALITY_TO_ID",
    "ACTION_TYPES",
    "ACTION_TO_ID",
    "iter_text_records",
    "iter_training_records",
    "format_messages",
    "pack_token_ids",
    "build_sft_labels",
    "collate_causal_batch",
    "encode_action",
    "decode_action",
    "render_action_text",
    "parse_action_text",
    "build_agent_turn",
    "chunked_forward",
    "needle_retrieval_score",
    "batch_perplexity",
    "generation_smoke",
    "sequence_nll",
]
