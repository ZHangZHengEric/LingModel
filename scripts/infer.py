#!/usr/bin/env python
"""Run a small LingModel generation test."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    try:
        import torch
        from transformers import AutoTokenizer
        from ling_model.modeling_ling import LingForCausalLM
    except ImportError as exc:
        raise SystemExit("Install torch and transformers to run inference.") from exc

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = LingForCausalLM.from_pretrained(args.model)
    model.eval()
    inputs = tokenizer(args.prompt, return_tensors="pt")
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
    print(tokenizer.decode(output_ids[0], skip_special_tokens=False))


if __name__ == "__main__":
    main()

