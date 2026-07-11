#!/usr/bin/env python
"""Train a text tokenizer for LingModel.

Design (efficient + multimodal-friendly):
- **ByteLevel BPE**: any Unicode (CJK / emoji / symbols) is UTF-8 bytes → no UNK.
- **NFC normalize**: stable composition for accents / CJK compatibility chars.
- **Digit split (default)**: ``123`` → ``1 2 3`` so vocab is not wasted on
  ``11`` / ``111`` / ``2024``-style number merges (LLaMA-style digit policy).
- Multimodal / Agent **special tokens** are reserved up-front and never merged away.

Emoji tip: do **not** add thousands of emoji as specials. ByteLevel already
covers them; frequent emoji become short multi-byte merges from corpus stats.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ling_model.data import iter_text_records


SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|tool|>",
    "<|observation|>",
    "<|end_turn|>",
    "<|tool_call|>",
    "<|end_tool_call|>",
    "<|tool_result|>",
    "<|image_start|>",
    "<|image_end|>",
    "<|image_gen_start|>",
    "<|image_latents|>",
    "<|image_gen_end|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_gen_start|>",
    "<|audio_gen_end|>",
    "<|video_start|>",
    "<|video_end|>",
    "<|video_gen_start|>",
    "<|video_gen_end|>",
    "<|screen_start|>",
    "<|screen_end|>",
    "<|memory_read|>",
    "<|memory_write|>",
    "<|state|>",
    "<|end_state|>",
    "<|task_done|>",
]

# Probe strings for post-train fertility / roundtrip checks.
_PROBE = {
    "ascii": "Hello world.",
    "zh": "灵模型支持中文与代码混合。",
    "digits": "价格是￥1280，电话+86-13800138000，年份2026。",
    "code": 'def f(x):\n    return {"a": 11, "b": 111}\n',
    "emoji": "你好 😀🚀✨ 完成✅",
    "symbols": "a≠b ∧ c∈S；path=/usr/bin；url=https://x.ai?q=1",
    "specials": "<|user|>hi<|end_turn|><|assistant|><|image_start|><|image_end|>ok",
}


def _build_pre_tokenizer(digit_mode: str):
    from tokenizers import pre_tokenizers

    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
    if digit_mode == "none":
        return byte_level
    individual = digit_mode == "individual"
    return pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=individual),
            byte_level,
        ]
    )


def _fertility(tokenizer, text: str) -> dict:
    ids = tokenizer.encode(text, add_special_tokens=False)
    n_chars = max(len(text), 1)
    return {
        "n_tokens": len(ids),
        "n_chars": len(text),
        "chars_per_token": round(len(text) / max(len(ids), 1), 3),
        "tokens_per_char": round(len(ids) / n_chars, 3),
    }


def _analyze(fast, output_dir: Path, digit_mode: str) -> dict:
    """Write a small quality report next to the tokenizer."""
    report: dict = {
        "digit_mode": digit_mode,
        "vocab_size": int(len(fast)),
        "special_tokens": SPECIAL_TOKENS,
        "probes": {},
    }
    # Digit policy check: "11" should be 2 tokens under individual mode.
    ids_11 = fast.encode("11", add_special_tokens=False)
    ids_123 = fast.encode("123", add_special_tokens=False)
    report["digit_policy"] = {
        "encode_11": ids_11,
        "encode_123": ids_123,
        "n_tokens_11": len(ids_11),
        "n_tokens_123": len(ids_123),
        "individual_ok": (digit_mode != "individual") or (len(ids_11) >= 2 and len(ids_123) >= 3),
    }
    for name, text in _PROBE.items():
        ids = fast.encode(text, add_special_tokens=False)
        decoded = fast.decode(ids, skip_special_tokens=False)
        # ByteLevel decode may differ on leading spaces; compare NFC roundtrip loosely.
        report["probes"][name] = {
            **_fertility(fast, text),
            "roundtrip_ok": decoded.replace(" ", "") == text.replace(" ", "")
            or decoded == text
            or text in decoded,
            "preview_ids": ids[:24],
        }
    # Specials must be single-token (or exact reserved ids).
    missing = [t for t in SPECIAL_TOKENS if t not in fast.get_vocab()]
    report["missing_specials"] = missing
    path = output_dir / "tokenizer_report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="jsonl / text files for training")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vocab-size", type=int, default=65536)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument(
        "--digit-mode",
        choices=("individual", "grouped", "none"),
        default="individual",
        help="individual=split each digit (recommended); grouped=keep number spans; none=pure BPE",
    )
    parser.add_argument(
        "--normalization",
        choices=("nfc", "nfkc", "none"),
        default="nfc",
        help="Unicode normalization before BPE (nfc recommended; nfkc more aggressive)",
    )
    args = parser.parse_args()

    try:
        from tokenizers import Tokenizer, decoders, normalizers
        from tokenizers.models import BPE
        from tokenizers.processors import TemplateProcessing
        from tokenizers.trainers import BpeTrainer
        from transformers import PreTrainedTokenizerFast
    except ImportError as exc:
        raise SystemExit("Install tokenizers and transformers to train a tokenizer.") from exc

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # unk_token kept for HF compat; ByteLevel BPE effectively has no UNK for UTF-8 text.
    tokenizer = Tokenizer(BPE(unk_token="<|pad|>", byte_fallback=True))
    if args.normalization == "nfc":
        tokenizer.normalizer = normalizers.NFC()
    elif args.normalization == "nfkc":
        tokenizer.normalizer = normalizers.NFKC()

    tokenizer.pre_tokenizer = _build_pre_tokenizer(args.digit_mode)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
        # Keep initial alphabet = all bytes so rare symbols/emoji never fall to UNK.
        initial_alphabet=[],  # ByteLevel trainer fills bytes automatically when using ByteLevel PT
    )
    # Explicitly seed byte alphabet for robustness across tokenizers versions.
    try:
        from tokenizers.pre_tokenizers import ByteLevel as _BL

        trainer.initial_alphabet = _BL.alphabet()
    except Exception:
        pass

    tokenizer.train_from_iterator(iter_text_records(args.input), trainer=trainer)
    tokenizer.post_processor = TemplateProcessing(
        single="<|bos|> $A <|eos|>",
        pair="<|bos|> $A <|eos|> $B <|eos|>",
        special_tokens=[
            ("<|bos|>", SPECIAL_TOKENS.index("<|bos|>")),
            ("<|eos|>", SPECIAL_TOKENS.index("<|eos|>")),
        ],
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<|bos|>",
        eos_token="<|eos|>",
        pad_token="<|pad|>",
        additional_special_tokens=SPECIAL_TOKENS[3:],
    )
    # Persist training knobs for reproducibility.
    fast.save_pretrained(output_dir)
    meta = {
        "digit_mode": args.digit_mode,
        "normalization": args.normalization,
        "vocab_size_target": args.vocab_size,
        "vocab_size_actual": len(fast),
        "min_frequency": args.min_frequency,
        "model": "BPE+ByteLevel",
        "special_tokens": SPECIAL_TOKENS,
    }
    (output_dir / "tokenizer_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    report = _analyze(fast, output_dir, args.digit_mode)
    print(f"saved tokenizer -> {output_dir}  vocab={len(fast)}")
    print(
        f"digit_mode={args.digit_mode}  "
        f"encode('11')→{report['digit_policy']['n_tokens_11']} toks  "
        f"encode('123')→{report['digit_policy']['n_tokens_123']} toks"
    )
    if report["missing_specials"]:
        print(f"WARNING missing specials: {report['missing_specials']}")
    if args.digit_mode == "individual" and not report["digit_policy"]["individual_ok"]:
        print("WARNING: digit individual policy did not split as expected; check pre_tokenizer")
    print(f"wrote {output_dir / 'tokenizer_report.json'}")


if __name__ == "__main__":
    main()
