#!/usr/bin/env python
"""Minimal end-to-end smoke: tiny tokenizer data -> 20M init -> few train steps -> eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/smoke-20m")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--block-size", type=int, default=64)
    args = parser.parse_args()

    try:
        import torch
        from transformers import PreTrainedTokenizerFast
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel
        from tokenizers.trainers import BpeTrainer
        from ling_model.configuration_ling import LingConfig
        from ling_model.modeling_ling import LingForCausalLM
        from ling_model.eval import batch_perplexity, generation_smoke
        from ling_model.long_context import needle_retrieval_score
        from ling_model.image_codec import LingAudioCodec, LingImageCodec
    except ImportError as exc:
        raise SystemExit(f"Missing dependency: {exc}") from exc

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data_path = out / "smoke.jsonl"
    texts = [
        "LingModel learns local attention and retrieval.",
        "Segment slots index token blocks for long context.",
        "Recurrent memory keeps streaming task state.",
        "<|user|>hello<|end_turn|><|assistant|>hi there<|end_turn|>",
        "The secret needle code is 42 and should be retrieved later.",
    ]
    with data_path.open("w", encoding="utf-8") as handle:
        for text in texts:
            handle.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

    # Tiny tokenizer
    tok_dir = out / "tokenizer"
    tok_dir.mkdir(exist_ok=True)
    tokenizer = Tokenizer(BPE(unk_token="<|pad|>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    trainer = BpeTrainer(
        vocab_size=256,
        special_tokens=["<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>", "<|end_turn|>"],
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<|bos|>",
        eos_token="<|eos|>",
        pad_token="<|pad|>",
    )
    fast.save_pretrained(tok_dir)

    config = LingConfig.from_json_file("configs/model/ling_40m.json")
    config.vocab_size = len(fast)
    config.block_size = 32
    config.local_window_size = 64
    config.retrieval_layer_interval = 2
    config.retrieval_top_k = 2
    config.retrieval_gate_threshold = 0.0
    config.max_image_tokens = 16
    config.max_audio_tokens = 8
    model = LingForCausalLM(config)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    encoded = [fast.encode(t, add_special_tokens=False)[: args.block_size] for t in texts]
    encoded = [e for e in encoded if len(e) >= 4]

    losses = []
    for step in range(args.steps):
        batch = encoded[step % len(encoded)]
        ids = torch.tensor([batch], dtype=torch.long)
        out_m = model(input_ids=ids, labels=ids)
        out_m.loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(float(out_m.loss.item()))
        print(f"step={step} loss={losses[-1]:.4f}")

    model.eval()
    ppl = batch_perplexity(model, [torch.tensor(e, dtype=torch.long) for e in encoded[:3]])
    prompt = torch.tensor([encoded[0][:8]], dtype=torch.long)
    gen = generation_smoke(model, prompt, max_new_tokens=4)

    needle_id = min(40, config.vocab_size - 1)
    ctx = torch.randint(1, min(50, config.vocab_size), (1, 96))
    ctx[0, 8] = needle_id
    ask = torch.zeros((1, 4), dtype=torch.long)
    score = needle_retrieval_score(model, ctx, needle_id, ask, chunk_size=32)

    codec = LingImageCodec(codebook_size=128, num_quantizers=2, latent_dim=64, patch_size=8, max_side=32)
    images = torch.randn(2, 3, 32, 32)
    codec_out = codec(images)
    recon_err = float(torch.mean((images - codec_out.recon) ** 2).item())
    audio_codec = LingAudioCodec(codebook_size=64, num_quantizers=2, latent_dim=32, frame_dim=16)
    audio_out = audio_codec(torch.randn(2, 12, 16))

    ckpt = out / "model"
    model.save_pretrained(ckpt)
    fast.save_pretrained(ckpt)
    summary = {
        "train_losses": losses,
        "perplexity": ppl,
        "generation_len": len(gen),
        "needle_prob": score,
        "codec_recon_mse": recon_err,
        "codec_codes_shape": list(codec_out.codes.shape),
        "audio_codes_shape": list(audio_out.codes.shape),
        "heads": ["lm_head", "image_head", "audio_head"],
    }
    (out / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
