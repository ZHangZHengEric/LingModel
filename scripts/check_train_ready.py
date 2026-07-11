#!/usr/bin/env python
"""Train-readiness check: dataflow + multi-step train + module gradients.

Exit 0 only if continuous+flow multimodal training is wired correctly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))

    import torch
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer

    from ling_model.configuration_ling import LingConfig
    from ling_model.modeling_ling import LingForCausalLM
    from ling_model.dataset import LingMultimodalDataset, multimodal_collate_fn

    data_root = root / "examples" / "mm_data"
    man = data_root / "manifests" / "train.jsonl"
    if not man.exists():
        print("FAIL: missing examples/mm_data; run scripts/prepare_mm_sample.py")
        return 1

    rows = [json.loads(l) for l in man.read_text().splitlines() if l.strip()]
    texts = [r.get("text", "hi") for r in rows if isinstance(r.get("text"), str)]
    tok = Tokenizer(BPE(unk_token="<|pad|>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    specials = [
        "<|pad|>",
        "<|bos|>",
        "<|eos|>",
        "<|user|>",
        "<|assistant|>",
        "<|end_turn|>",
        "<|image_start|>",
        "<|image_end|>",
        "<|audio_start|>",
        "<|audio_end|>",
        "<|video_start|>",
        "<|video_end|>",
        "<|image_gen_start|>",
        "<|image_gen_end|>",
        "<|audio_gen_start|>",
        "<|audio_gen_end|>",
    ]
    tok.train_from_iterator(texts + ["ling model train ready"], trainer=BpeTrainer(vocab_size=512, special_tokens=specials))
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<|bos|>", eos_token="<|eos|>", pad_token="<|pad|>"
    )

    cfg = LingConfig.from_json_file(str(root / "configs/model/ling_40m.json"))
    cfg.vocab_size = len(fast)
    for k, v in dict(
        block_size=256,
        local_window_size=256,
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        vision_hidden_size=64,
        audio_hidden_size=64,
        image_latent_dim=32,
        audio_latent_dim=32,
        flow_hidden_size=64,
        flow_num_layers=1,
        max_image_slots=1024,
        max_image_tokens=1024,
        max_image_side=0,
        image_patch_size=8,
        image_grid_bins=64,
        codec_lpips_weight=0.1,
        mm_latent_mode="continuous",
        mm_gen_mode="flow",
    ).items():
        setattr(cfg, k, v)

    model = LingForCausalLM(cfg).train()
    ds = LingMultimodalDataset(
        manifests=[man],
        tokenizer=fast,
        data_root=data_root,
        stage="pretrain",
        block_size=256,
        prefer_online_media=True,
        image_patch_size=8,
        max_image_slots=1024,
        skip_discrete_codes=True,
    )

    # Classify samples.
    kinds = {"text": 0, "image_understand": 0, "image_gen": 0, "audio": 0, "other": 0}
    for i in range(len(ds)):
        s = ds[i]
        if "gen_pixel_values" in s:
            kinds["image_gen"] += 1
        elif "pixel_values" in s:
            kinds["image_understand"] += 1
        elif "audio_values" in s or "gen_audio_values" in s:
            kinds["audio"] += 1
        elif "video_features" in s:
            kinds["other"] += 1
        else:
            kinds["text"] += 1
    print("sample_kinds", kinds)
    if kinds["image_understand"] < 1 or kinds["image_gen"] < 1:
        print("FAIL: need both understand and gen image samples with pixels")
        return 1
    if kinds["audio"] < 1:
        print("FAIL: need audio online samples")
        return 1

    # Build a mixed batch covering understand + gen image + gen audio.
    picks = []
    for i in range(len(ds)):
        s = ds[i]
        if "pixel_values" in s and "gen_pixel_values" not in s and not any(
            "pixel_values" in p and "gen_pixel_values" not in p for p in picks
        ):
            picks.append(s)
        if "gen_pixel_values" in s and not any("gen_pixel_values" in p for p in picks):
            picks.append(s)
        if "gen_audio_values" in s and not any("gen_audio_values" in p for p in picks):
            picks.append(s)
    while len(picks) < 2:
        picks.append(ds[0])
    batch = multimodal_collate_fn(picks[:3], pad_token_id=fast.pad_token_id)
    print("batch_keys", sorted(k for k in batch.keys()))

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    losses = []
    for step in range(5):
        opt.zero_grad(set_to_none=True)
        out = model(**batch)
        assert out.loss is not None and torch.isfinite(out.loss), out.loss
        out.loss.backward()
        # Gradient coverage for critical modules present in this batch.
        need = {
            "image_codec": model.model.image_codec,
            "image_flow": model.image_flow,
            "lm_head": model.lm_head,
        }
        if "gen_audio_values" in batch:
            need["audio_flow"] = model.audio_flow
        if "audio_values" in batch:
            need["audio_codec"] = model.model.audio_codec
        missing = []
        for name, mod in need.items():
            if mod is None:
                missing.append(f"{name}=None")
                continue
            ok = any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in mod.parameters())
            if not ok:
                missing.append(name)
        if missing and step == 0:
            print("grad_missing_on_step0", missing)
            if any(x in missing for x in ("image_flow", "image_codec", "lm_head")):
                print("FAIL: critical grads missing on mixed batch")
                return 1
        opt.step()
        losses.append(float(out.loss.detach()))
        print(f"step {step} loss={losses[-1]:.4f} bd={out.loss_breakdown}")

    # Understand-only: codec yes, flow no.
    und_s = next(ds[i] for i in range(len(ds)) if "pixel_values" in ds[i] and "gen_pixel_values" not in ds[i])
    b_und = multimodal_collate_fn([und_s], pad_token_id=fast.pad_token_id)
    out_und = model(**b_und)
    bd_und = out_und.loss_breakdown or {}
    print("understand_only_breakdown", bd_und)
    if "loss_codec" not in bd_und:
        print("FAIL: understand-only missing loss_codec")
        return 1
    if "loss_image_flow" in bd_und:
        print("FAIL: understand-only must not compute loss_image_flow")
        return 1

    # Gen image: flow + (optional) codec if also understand in batch.
    gen_s = next(ds[i] for i in range(len(ds)) if "gen_pixel_values" in ds[i])
    b_img = multimodal_collate_fn([gen_s, und_s], pad_token_id=fast.pad_token_id)
    opt.zero_grad(set_to_none=True)
    out_img = model(**b_img)
    out_img.loss.backward()
    bd = out_img.loss_breakdown or {}
    print("image_batch_breakdown", bd)
    if "loss_image_flow" not in bd:
        print("FAIL: gen+understand batch missing loss_image_flow")
        return 1
    if "loss_codec" not in bd:
        print("FAIL: gen+understand batch missing loss_codec")
        return 1
    if model.image_flow is not None:
        g = any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.image_flow.parameters())
        if not g:
            print("FAIL: image_flow has no grad on image batch")
            return 1
    if model.model.image_codec is not None:
        g = any(
            p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.model.image_codec.parameters()
        )
        if not g:
            print("FAIL: image_codec has no grad on image batch")
            return 1

    # Gen audio: audio_flow
    gen_a = next((ds[i] for i in range(len(ds)) if "gen_audio_values" in ds[i]), None)
    if gen_a is not None and model.audio_flow is not None:
        opt.zero_grad(set_to_none=True)
        out_a = model(**multimodal_collate_fn([gen_a], pad_token_id=fast.pad_token_id))
        out_a.loss.backward()
        bd_a = out_a.loss_breakdown or {}
        print("audio_gen_breakdown", bd_a)
        if "loss_audio_flow" not in bd_a:
            print("FAIL: gen audio missing loss_audio_flow")
            return 1
        g = any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.audio_flow.parameters())
        if not g:
            print("FAIL: audio_flow has no grad on gen audio")
            return 1

    # LPIPS path should be live when torchvision present.
    if float(getattr(cfg, "codec_lpips_weight", 0)) > 0 and model.model.lpips is not None:
        model.model.lpips._ensure_loaded()
        print("lpips_available", model.model.lpips.available)

    print("OK train-ready: understand≠flow, gen=flow, codec grads, loss scale sane")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
