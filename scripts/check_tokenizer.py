#!/usr/bin/env python
"""Analyze an existing Ling tokenizer (fertility / digits / emoji / specials)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


PROBES = {
    "ascii": "Hello world.",
    "zh": "灵模型支持中文与代码混合。",
    "digits": "价格是￥1280，电话+86-13800138000，年份2026。",
    "code": 'def f(x):\n    return {"a": 11, "b": 111}\n',
    "emoji": "你好 😀🚀✨ 完成✅",
    "symbols": "a≠b ∧ c∈S；path=/usr/bin；url=https://x.ai?q=1",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--extra-text", action="append", default=[], help="extra probe strings")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    report = {"tokenizer": args.tokenizer, "vocab_size": len(tok), "probes": {}}

    for name, text in list(PROBES.items()) + [(f"extra_{i}", t) for i, t in enumerate(args.extra_text)]:
        ids = tok.encode(text, add_special_tokens=False)
        report["probes"][name] = {
            "text": text,
            "n_tokens": len(ids),
            "n_chars": len(text),
            "chars_per_token": round(len(text) / max(len(ids), 1), 3),
            "pieces": tok.convert_ids_to_tokens(ids)[:40],
        }

    for s in ("11", "111", "2026", "😀"):
        ids = tok.encode(s, add_special_tokens=False)
        report[f"encode_{s}"] = {
            "n_tokens": len(ids),
            "pieces": tok.convert_ids_to_tokens(ids),
        }

    print(json.dumps(report, indent=2, ensure_ascii=False))
    # Heuristic: individual-digit policy → "11" should be >=2 pieces
    n11 = report["encode_11"]["n_tokens"]
    if n11 == 1:
        print(
            "NOTE: '11' is a single token — vocab may be spending capacity on number merges. "
            "Retrain with --digit-mode individual if you want digit splitting."
        )
    else:
        print(f"OK: '11' → {n11} tokens (digit-friendly).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
