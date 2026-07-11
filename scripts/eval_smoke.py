#!/usr/bin/env python
"""Run needle / perplexity / generation smoke against a checkpoint or fresh config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="HF checkpoint dir")
    parser.add_argument("--config", default="configs/model/ling_40m.json")
    parser.add_argument("--context-len", type=int, default=256)
    parser.add_argument("--needle-pos", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--output", default="outputs/eval_summary.json")
    args = parser.parse_args()

    try:
        import torch
        from ling_model.configuration_ling import LingConfig
        from ling_model.modeling_ling import LingForCausalLM
        from ling_model.eval import batch_perplexity, generation_smoke, make_needle_example
        from ling_model.long_context import needle_retrieval_score
    except ImportError as exc:
        raise SystemExit(f"Missing dependency: {exc}") from exc

    if args.model:
        model = LingForCausalLM.from_pretrained(args.model)
        config = model.config
    else:
        config = LingConfig.from_json_file(args.config)
        config.retrieval_gate_threshold = 0.0
        model = LingForCausalLM(config)
    model.eval()

    ctx, ask = make_needle_example(
        vocab_size=config.vocab_size,
        context_len=args.context_len,
        needle_id=min(42, config.vocab_size - 1),
        needle_pos=args.needle_pos,
        device=torch.device("cpu"),
    )
    score = needle_retrieval_score(
        model, ctx, needle_id=min(42, config.vocab_size - 1), ask_ids=ask, chunk_size=args.chunk_size
    )
    seqs = [torch.randint(0, min(100, config.vocab_size), (64,)) for _ in range(2)]
    ppl = batch_perplexity(model, seqs)
    gen = generation_smoke(model, torch.randint(0, min(100, config.vocab_size), (1, 8)), max_new_tokens=4)
    summary = {
        "needle_prob": score,
        "perplexity": ppl,
        "generation_tail": gen[-4:],
        "context_len": args.context_len,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
