#!/usr/bin/env python
"""Print parameter counts and architecture summary for LingModel configs.

By default uses torch ``meta`` device (no real weight RAM). Pass ``--materialize``
only for small configs when you need a real module on CPU.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--materialize",
        action="store_true",
        help="Allocate real CPU weights (forbidden for 1b/10b unless --force)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow --materialize on large configs (may OOM)",
    )
    parser.add_argument("--breakdown", action="store_true", help="Print top module buckets")
    args = parser.parse_args()
    try:
        import torch
        from ling_model.configuration_ling import LingConfig
        from ling_model.modeling_ling import LingForCausalLM
    except ImportError as exc:
        raise SystemExit("Install torch and transformers to instantiate the model.") from exc

    config = LingConfig.from_json_file(args.config)
    stem = Path(args.config).stem.lower()
        large = any(x in stem for x in ("1b", "8b", "10b", "7b", "13b", "70b"))
    if args.materialize and large and not args.force:
        raise SystemExit(
            f"Refusing to materialize {stem}: use default meta count, or pass --force "
            "(likely to OOM)."
        )

    if args.materialize:
        model = LingForCausalLM(config)
    else:
        with torch.device("meta"):
            model = LingForCausalLM(config)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    retrieval_layers = sum(
        1
        for i in range(config.num_hidden_layers)
        if config.retrieval_layer_interval > 0
        and (i + 1) % config.retrieval_layer_interval == 0
    )
    print(f"total_parameters={total}")
    print(f"total_parameters_m={total / 1e6:.2f}")
    print(f"trainable_parameters={trainable}")
    print(f"device_mode={'cpu' if args.materialize else 'meta'}")
    print(f"hidden_size={config.hidden_size}")
    print(f"num_hidden_layers={config.num_hidden_layers}")
    print(f"intermediate_size={config.intermediate_size}")
    print(f"vocab_size={config.vocab_size}")
    print(f"image_latent_dim={config.image_latent_dim}")
    print(f"flow_hidden_size={config.flow_hidden_size}")
    print(f"flow_num_layers={config.flow_num_layers}")
    print(f"recurrent_depth={config.recurrent_depth}")
    print(f"effective_depth={config.num_hidden_layers * config.recurrent_depth}")
    print(f"block_size={config.block_size}")
    print(f"num_segment_slots={config.num_segment_slots}")
    print(f"retrieval_layers={retrieval_layers}")
    print(f"retrieval_top_k={config.retrieval_top_k}")
    print(f"local_window_size={config.local_window_size}")
    print(f"recurrent_memory_size={config.recurrent_memory_size}")
    print(f"image_head={config.enable_image_head}")
    print(f"audio_head={config.enable_audio_head}")
    print(f"video_head={config.enable_video_head}")

    if args.breakdown:
        buckets: dict[str, int] = defaultdict(int)
        for name, p in model.named_parameters():
            parts = name.split(".")
            if parts[0] == "model" and len(parts) > 1 and parts[1] == "layers":
                key = "backbone.layers"
            elif parts[0] == "model" and len(parts) > 1:
                key = f"backbone.{parts[1]}"
            else:
                key = parts[0]
            buckets[key] += p.numel()
        print("breakdown:")
        for key, n in sorted(buckets.items(), key=lambda kv: -kv[1]):
            print(f"  {key}={n} ({100.0 * n / total:.1f}%)")


if __name__ == "__main__":
    main()
