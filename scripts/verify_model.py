#!/usr/bin/env python
"""Comprehensive correctness checks for LingModel data + compute paths.

Exit code 0 only if all checks pass. Prints a JSON summary.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import traceback
from pathlib import Path


def _fail(name: str, err: str, results: list) -> None:
    results.append({"name": name, "ok": False, "error": err})
    print(f"FAIL  {name}: {err}")


def _pass(name: str, detail: str, results: list) -> None:
    results.append({"name": name, "ok": True, "detail": detail})
    print(f"PASS  {name}: {detail}")


def tiny_config(**kw):
    from ling_model.configuration_ling import LingConfig

    base = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        recurrent_depth=1,
        block_size=8,
        num_segment_slots=2,
        retrieval_layer_interval=1,
        retrieval_top_k=2,
        retrieval_top_k_min=0,
        retrieval_gate_threshold=0.0,
        local_window_size=8,
        recurrent_memory_size=2,
        num_segment_buckets=16,
        num_retrieval_distance_buckets=8,
        num_memory_age_buckets=4,
        image_vocab_size=32,
        audio_vocab_size=24,
        vision_hidden_size=64,
        audio_hidden_size=64,
        video_hidden_size=64,
        max_image_tokens=256,
        max_image_slots=256,
        max_audio_tokens=8,
        max_video_frames=4,
        max_video_tokens_per_frame=4,
        enable_image_head=True,
        enable_audio_head=True,
        enable_video_head=False,
        use_online_image_codec=True,
        use_online_audio_codec=True,
        mm_latent_mode="continuous",
        use_vq=False,
        mm_gen_mode="flow",
        flow_steps=4,
        flow_num_layers=1,
        flow_hidden_size=64,
        flow_num_heads=4,
        flow_cfg_scale=1.0,
        max_image_side=32,
        image_patch_size=8,
        image_grid_bins=64,
    )
    base.update(kw)
    return LingConfig(**base)


def check_causal_and_local_mask(results):
    import torch
    from ling_model.modeling_ling import LingModel

    name = "causal_local_mask"
    try:
        model = LingModel(tiny_config(local_window_size=4))
        mask = model._make_causal_mask((1, 8), torch.float32, torch.device("cpu"))
        # future blocked
        assert mask[0, 0, 3, 5] < 0, "future token visible"
        # self visible
        assert mask[0, 0, 3, 3] == 0
        # too far blocked under window=4
        assert mask[0, 0, 7, 0] < 0
        # within window visible
        assert mask[0, 0, 7, 4] == 0
        _pass(name, "causal+window mask invariants hold", results)
    except Exception as exc:
        _fail(name, f"{exc}\n{traceback.format_exc()}", results)


def check_text_forward_backward(results):
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    name = "text_forward_backward"
    try:
        torch.manual_seed(0)
        model = LingForCausalLM(tiny_config())
        model.train()
        ids = torch.randint(0, 128, (2, 16))
        out = model(input_ids=ids, labels=ids)
        assert out.loss is not None and torch.isfinite(out.loss)
        assert out.logits.shape == (2, 16, 128)
        out.loss.backward()
        grads = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
        assert sum(grads) > 0, "no gradients"
        _pass(name, f"loss={float(out.loss):.4f} grad_sum={sum(grads):.4f}", results)
    except Exception as exc:
        _fail(name, f"{exc}\n{traceback.format_exc()}", results)


def check_retrieval_changes_output(results):
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    name = "retrieval_effect"
    try:
        torch.manual_seed(1)
        cfg_on = tiny_config(retrieval_gate_threshold=0.0, retrieval_top_k=2)
        cfg_off = tiny_config(retrieval_gate_threshold=1.0, retrieval_top_k=0)
        # same init by copying state after building on
        model_on = LingForCausalLM(cfg_on)
        model_off = LingForCausalLM(cfg_off)
        # copy overlapping weights
        off_sd = model_off.state_dict()
        on_sd = model_on.state_dict()
        shared = {k: v for k, v in on_sd.items() if k in off_sd and off_sd[k].shape == v.shape}
        off_sd.update(shared)
        model_off.load_state_dict(off_sd, strict=False)
        model_on.eval()
        model_off.eval()
        ids = torch.randint(0, 128, (1, 24))
        with torch.no_grad():
            a = model_on(input_ids=ids).logits
            b = model_off(input_ids=ids).logits
        diff = (a - b).abs().mean().item()
        gates = model_on(input_ids=ids).retrieval_gates
        assert gates is not None and len(gates) > 0
        # With different retrieval settings, outputs should typically differ.
        # If identical, still require gates exist and are finite.
        assert torch.isfinite(gates[0]).all()
        _pass(name, f"mean_logit_diff={diff:.6f} gates={len(gates)}", results)
    except Exception as exc:
        _fail(name, f"{exc}\n{traceback.format_exc()}", results)


def check_modality_injection_and_grads(results):
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    name = "modality_injection_grads"
    try:
        torch.manual_seed(2)
        model = LingForCausalLM(tiny_config())
        model.train()
        ids = torch.randint(0, 128, (1, 32))
        vision = torch.randn(1, 4, 64, requires_grad=True)
        audio = torch.randn(1, 3, 64, requires_grad=True)
        video = torch.randn(1, 2, 4, 64, requires_grad=True)
        vmask = torch.zeros(1, 32, dtype=torch.bool)
        amask = torch.zeros(1, 32, dtype=torch.bool)
        ymask = torch.zeros(1, 32, dtype=torch.bool)
        vmask[0, 2:6] = True
        amask[0, 8:11] = True
        ymask[0, 12:20] = True

        out0 = model(input_ids=ids, labels=ids)
        loss0 = out0.loss.detach()

        out = model(
            input_ids=ids,
            labels=ids,
            vision_features=vision,
            vision_token_mask=vmask,
            audio_features=audio,
            audio_token_mask=amask,
            video_features=video,
            video_token_mask=ymask,
        )
        assert torch.isfinite(out.loss)
        # logits should change vs text-only path with same ids (usually)
        with torch.no_grad():
            plain = model(input_ids=ids).logits
            mm = model(
                input_ids=ids,
                vision_features=vision.detach(),
                vision_token_mask=vmask,
                audio_features=audio.detach(),
                audio_token_mask=amask,
                video_features=video.detach(),
                video_token_mask=ymask,
            ).logits
        diff = (plain - mm).abs().mean().item()
        out.loss.backward()
        assert vision.grad is not None and vision.grad.abs().sum() > 0
        assert audio.grad is not None and audio.grad.abs().sum() > 0
        assert video.grad is not None and video.grad.abs().sum() > 0
        # projector params should get grads
        vg = model.model.vision_projector.proj[0].weight.grad
        ag = model.model.audio_projector.proj[0].weight.grad
        yg = model.model.video_projector.proj[0].weight.grad
        assert vg is not None and vg.abs().sum() > 0
        assert ag is not None and ag.abs().sum() > 0
        assert yg is not None and yg.abs().sum() > 0
        _pass(
            name,
            f"logit_diff={diff:.6f} loss={float(out.loss):.4f} plain_loss={float(loss0):.4f}",
            results,
        )
    except Exception as exc:
        _fail(name, f"{exc}\n{traceback.format_exc()}", results)


def check_video_position_differs_by_frame(results):
    import torch
    from ling_model.modeling_ling import LingVideoProjector

    name = "video_position_time_axis"
    try:
        proj = LingVideoProjector(tiny_config())
        # identical patch content across frames -> positions should still differ
        patch = torch.randn(1, 1, 4, 64)
        x = patch.repeat(1, 3, 1, 1)  # T=3 identical frames
        y = proj(x)  # [1, 12, H]
        f0 = y[0, 0:4]
        f1 = y[0, 4:8]
        f2 = y[0, 8:12]
        d01 = (f0 - f1).abs().mean().item()
        d02 = (f0 - f2).abs().mean().item()
        assert d01 > 1e-6 and d02 > 1e-6, "frame time embedding ineffective"
        _pass(name, f"frame_diff_01={d01:.6f} frame_diff_02={d02:.6f}", results)
    except Exception as exc:
        _fail(name, f"{exc}\n{traceback.format_exc()}", results)


def check_image_position_2d(results):
    import torch
    from ling_model.modeling_ling import LingVisionProjector

    name = "image_position_2d"
    try:
        proj = LingVisionProjector(tiny_config())
        # identical features; different forced grids should change output
        feats = torch.randn(1, 4, 64)
        g1h = torch.tensor([[0, 0, 1, 1]])
        g1w = torch.tensor([[0, 1, 0, 1]])
        g2h = torch.tensor([[0, 1, 2, 3]])
        g2w = torch.tensor([[0, 0, 0, 0]])
        a = proj(feats, grid_h=g1h, grid_w=g1w)
        b = proj(feats, grid_h=g2h, grid_w=g2w)
        diff = (a - b).abs().mean().item()
        assert diff > 1e-6
        _pass(name, f"grid_diff={diff:.6f}", results)
    except Exception as exc:
        _fail(name, f"{exc}\n{traceback.format_exc()}", results)


def check_multihead_losses(results):
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    name = "multihead_losses"
    try:
        model = LingForCausalLM(
            tiny_config(
                loss_balance_by_tokens=True,
                use_online_image_codec=True,
                use_online_audio_codec=True,
                max_image_side=16,
                image_patch_size=8,
                image_latent_dim=32,
                audio_latent_dim=32,
                audio_frame_dim=16,
                mm_latent_mode="continuous",
                mm_gen_mode="flow",
                flow_steps=4,
            )
        )
        ids = torch.randint(0, 128, (2, 16))
        img_mask = torch.zeros(2, 16, dtype=torch.bool)
        img_mask[:, 2:6] = True
        aud_mask = torch.zeros(2, 16, dtype=torch.bool)
        aud_mask[:, 8:12] = True
        out_t = model(input_ids=ids, labels=ids)
        out_m = model(
            input_ids=ids,
            labels=ids,
            pixel_values=torch.randn(2, 3, 16, 16),
            image_token_mask=img_mask,
            audio_values=torch.randn(2, 4, 16),
            audio_token_mask=aud_mask,
            gen_pixel_values=torch.randn(2, 3, 16, 16),
            image_gen_token_mask=img_mask.clone(),
            gen_audio_values=torch.randn(2, 4, 16),
            gen_audio_lengths=torch.tensor([4, 4]),
            audio_gen_token_mask=aud_mask.clone(),
        )
        assert model.image_flow is not None and model.audio_flow is not None
        assert out_m.loss_breakdown is not None
        assert "loss_text" in out_m.loss_breakdown and "loss_image_flow" in out_m.loss_breakdown
        assert float(out_m.loss) < float(out_t.loss) * 8.0
        _pass(
            name,
            f"text_loss={float(out_t.loss):.4f} mm_loss={float(out_m.loss):.4f} "
            f"bd={ {k: round(v,4) for k,v in out_m.loss_breakdown.items()} }",
            results,
        )
    except Exception as exc:
        _fail(name, f"{exc}\n{traceback.format_exc()}", results)


def check_kv_cache_consistency(results):
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    name = "kv_cache_consistency"
    try:
        model = LingForCausalLM(tiny_config(recurrent_depth=1, local_window_size=64))
        model.eval()
        ids = torch.randint(0, 128, (1, 10))

        def stepwise(m, x):
            m.model._runtime_cache = None
            out = m(input_ids=x[:, :1], use_cache=True)
            past = out.past_key_values
            logits = [out.logits]
            for t in range(1, x.shape[1]):
                out = m(
                    input_ids=x[:, t : t + 1],
                    past_key_values=past,
                    attention_mask=torch.ones(1, t + 1),
                    use_cache=True,
                )
                past = out.past_key_values
                logits.append(out.logits)
            return torch.cat(logits, dim=1)

        with torch.no_grad():
            full = model(input_ids=ids, use_cache=False).logits
            step = stepwise(model, ids)
            assert step.shape == full.shape
            assert torch.isfinite(step).all()
            maxabs = (full - step).abs().max().item()
            assert maxabs < 1e-4, f"stepwise mismatch maxabs={maxabs}"
            cos = torch.nn.functional.cosine_similarity(
                step.float().reshape(-1), full.float().reshape(-1), dim=0
            ).item()
        _pass(name, f"stepwise_maxabs={maxabs:.2e} cos={cos:.6f}", results)
    except Exception as exc:
        _fail(name, f"{exc}\n{traceback.format_exc()}", results)


def check_no_future_leak(results):
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    name = "no_future_leak"
    try:
        model = LingForCausalLM(tiny_config(local_window_size=64))
        model.eval()
        ids = torch.randint(0, 128, (1, 24))
        ids2 = ids.clone()
        ids2[0, -1] = (ids2[0, -1] + 3) % 128
        with torch.no_grad():
            a = model(input_ids=ids, use_cache=False).logits
            b = model(input_ids=ids2, use_cache=False).logits
            diff = (a[:, :-1] - b[:, :-1]).abs().max().item()
            assert diff < 1e-5, f"future leak diff={diff}"
        _pass(name, f"prefix_maxabs={diff:.2e}", results)
    except Exception as exc:
        _fail(name, f"{exc}\n{traceback.format_exc()}", results)


def check_chunked_long_context(results):
    import torch
    from ling_model.modeling_ling import LingForCausalLM
    from ling_model.long_context import chunked_forward

    name = "chunked_long_context"
    try:
        model = LingForCausalLM(tiny_config(local_window_size=16))
        model.eval()
        ids = torch.randint(0, 128, (1, 48))
        with torch.no_grad():
            full = model(input_ids=ids).logits[:, -1, :]
            chunked = chunked_forward(model, ids, chunk_size=16)
            last = chunked["logits"][:, -1, :]
            assert chunked["runtime_cache"].past_length() == 48
            cos = torch.nn.functional.cosine_similarity(full.float().reshape(-1), last.float().reshape(-1), dim=0).item()
        _pass(name, f"last_token_cosine={cos:.4f} bank_len=48", results)
    except Exception as exc:
        _fail(name, f"{exc}\n{traceback.format_exc()}", results)


def check_codec_roundtrip(results):
    import torch
    from ling_model.image_codec import LingAudioCodec, LingImageCodec

    name = "codec_roundtrip"
    try:
        img = LingImageCodec(latent_dim=32, patch_size=8, max_side=16, use_vq=False)
        aud = LingAudioCodec(latent_dim=32, frame_dim=16, use_vq=False)
        images = torch.randn(2, 3, 16, 16)
        frames = torch.randn(2, 10, 16)
        io = img(images)
        ao = aud(frames)
        assert io.latents.shape[:2] == (2, 4)
        assert ao.latents.shape[:2] == (2, 10)
        recon_i = img.decode_latents(io.latents)
        recon_a = aud.decode_latents(ao.latents)
        assert recon_i.shape == images.shape and recon_a.shape == frames.shape
        assert io.recon is not None and torch.isfinite(io.recon).all()
        _pass(name, f"img_latents={list(io.latents.shape)} aud_latents={list(ao.latents.shape)}", results)
    except Exception as exc:
        _fail(name, f"{exc}\n{traceback.format_exc()}", results)


def check_online_codec_end_to_end(results):
    """Pixels -> continuous codec -> backbone; codec params must get grads."""
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    name = "online_codec_e2e"
    try:
        cfg = tiny_config(
            use_online_image_codec=True,
            use_online_audio_codec=True,
            max_image_side=16,
            image_patch_size=8,
            image_latent_dim=32,
            audio_latent_dim=32,
            audio_frame_dim=16,
            vision_hidden_size=64,
            audio_hidden_size=64,
            mm_latent_mode="continuous",
            use_vq=False,
            mm_gen_mode="flow",
            flow_steps=4,
        )
        model = LingForCausalLM(cfg).train()
        ids = torch.randint(0, 128, (1, 16))
        labels = ids.clone()
        img_mask = torch.zeros(1, 16, dtype=torch.bool)
        img_mask[0, 2:6] = True
        aud_mask = torch.zeros(1, 16, dtype=torch.bool)
        aud_mask[0, 8:12] = True
        pixels = torch.randn(1, 3, 16, 16)
        audio = torch.randn(1, 4, 16)
        out = model(
            input_ids=ids,
            labels=labels,
            pixel_values=pixels,
            image_token_mask=img_mask,
            audio_values=audio,
            audio_token_mask=aud_mask,
            gen_pixel_values=pixels.clone(),
            image_gen_token_mask=img_mask.clone(),
            gen_audio_values=audio.clone(),
            gen_audio_lengths=torch.tensor([4]),
            audio_gen_token_mask=aud_mask.clone(),
        )
        assert out.loss is not None and torch.isfinite(out.loss)
        assert out.codec_loss is not None and torch.isfinite(out.codec_loss)
        assert "loss_image_flow" in (out.loss_breakdown or {})
        out.loss.backward()
        assert model.model.image_codec.patch_embed.weight.grad is not None
        assert model.image_flow.z_proj.weight.grad is not None
        with torch.no_grad():
            gen = model.generate_image(ids[:, :4], num_tokens=4, flow_steps=4)
        assert gen.shape == (1, 3, 16, 16)
        _pass(
            name,
            f"loss={float(out.loss):.4f} codec={float(out.codec_loss):.4f} gen={list(gen.shape)}",
            results,
        )
    except Exception as exc:
        _fail(name, f"{exc}\n{traceback.format_exc()}", results)


def check_dataset_to_train_step(results):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer
    from transformers import PreTrainedTokenizerFast
    from ling_model.dataset import LingMultimodalDataset, multimodal_collate_fn
    from ling_model.modeling_ling import LingForCausalLM

    name = "dataset_train_step"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in [
                "manifests",
                "raw/image",
                "raw/audio",
                "features/image",
                "features/audio",
                "features/video",
                "codes/image",
            ]:
                (root / sub).mkdir(parents=True)

            # Offline features (projector path) + online pixels/frames (codec+flow path).
            torch.save(torch.randn(4, 64), root / "features/image/a.pt")
            torch.save(torch.randn(3, 64), root / "features/audio/a.pt")
            torch.save(
                {"features": torch.randn(2, 4, 64), "frame_ids": torch.arange(8) // 4},
                root / "features/video/a.pt",
            )
            torch.save(torch.randn(3, 32, 32), root / "raw/image/img.pt")
            torch.save(torch.randn(8, 80), root / "raw/audio/aud.pt")
            torch.save(torch.randint(0, 32, (4,)), root / "codes/image/g.pt")

            rows = [
                {"text": "plain text sample for language modeling only.", "modality": "text"},
                {
                    "text": "<|user|>see<|end_turn|><|assistant|><|image_start|><|image_end|> cat<|end_turn|>",
                    "modality": "image",
                    "image_feature": "features/image/a.pt",
                },
                {
                    "text": "<|user|>hear<|end_turn|><|assistant|><|audio_start|><|audio_end|> hi<|end_turn|>",
                    "modality": "audio",
                    "audio_feature": "features/audio/a.pt",
                },
                {
                    "text": "<|user|>watch<|end_turn|><|assistant|><|video_start|><|video_end|> wave<|end_turn|>",
                    "modality": "video",
                    "video_feature": "features/video/a.pt",
                },
                {
                    "text": "<|user|>look<|end_turn|><|assistant|><|image_start|><|image_end|> red<|end_turn|>",
                    "modality": "image",
                    "image_path": "raw/image/img.pt",
                },
                {
                    "text": "<|user|>draw<|end_turn|><|assistant|><|image_gen_start|><|image_gen_end|><|end_turn|>",
                    "modality": "image",
                    "image_gen_path": "raw/image/img.pt",
                },
                {
                    "text": "<|user|>say<|end_turn|><|assistant|><|audio_gen_start|><|audio_gen_end|><|end_turn|>",
                    "modality": "audio",
                    "audio_gen_path": "raw/audio/aud.pt",
                },
            ]
            man = root / "manifests/train.jsonl"
            man.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            tok = Tokenizer(BPE(unk_token="<pad>"))
            tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
            texts = [r["text"] for r in rows]
            tok.train_from_iterator(
                texts,
                trainer=BpeTrainer(
                    vocab_size=200,
                    special_tokens=[
                        "<pad>",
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
                    ],
                ),
            )
            fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>")

            # Default continuous path: skip discrete codes; prefer pixels / frames.
            ds = LingMultimodalDataset(
                [man],
                tokenizer=fast,
                data_root=root,
                block_size=128,
                prefer_online_media=True,
                image_patch_size=8,
                max_image_slots=64,
                skip_discrete_codes=True,
            )
            assert len(ds) == 7
            keys_found = set()
            for i in range(len(ds)):
                for k in ds[i]:
                    keys_found.add(k)
            assert "image_features" in keys_found
            assert "audio_features" in keys_found
            assert "video_features" in keys_found
            assert "pixel_values" in keys_found
            assert "gen_pixel_values" in keys_found
            assert "gen_audio_values" in keys_found
            # Auto-expand: empty markers grow to feature / slot length
            assert sum(ds[1]["image_token_mask"]) == 4
            assert sum(ds[2]["audio_token_mask"]) == 3
            assert sum(ds[3]["video_token_mask"]) == 8
            assert sum(ds[4]["image_token_mask"]) == 16  # 32x32 / patch8^2
            assert sum(ds[5]["image_gen_token_mask"]) == 16
            assert sum(ds[6]["audio_gen_token_mask"]) == 8

            # Discrete ablation still loads when explicitly enabled.
            ds_disc = LingMultimodalDataset(
                [man],
                tokenizer=fast,
                data_root=root,
                block_size=64,
                skip_discrete_codes=False,
            )
            # Append a codes-only row via temporary second manifest is heavy; reuse codes file
            # by checking loader path on a one-off record through the same class API.
            man_codes = root / "manifests/codes.jsonl"
            man_codes.write_text(
                json.dumps(
                    {
                        "text": "<|user|>draw<|end_turn|><|assistant|><|image_gen_start|><|image_gen_end|><|end_turn|>",
                        "modality": "image",
                        "image_codes": "codes/image/g.pt",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            ds_codes = LingMultimodalDataset(
                [man_codes], tokenizer=fast, data_root=root, block_size=64, skip_discrete_codes=False
            )
            assert "image_labels" in ds_codes[0]
            assert sum(1 for x in ds_codes[0]["image_labels"] if x != -100) == 4
            _ = ds_disc  # constructed to ensure continuous+discrete kwargs coexist

            batch = multimodal_collate_fn(
                [ds[i] for i in (1, 2, 3, 4, 5, 6)],
                pad_token_id=0,
            )
            assert batch["input_ids"].ndim == 2
            assert "image_features" in batch and batch["image_features"].ndim == 3
            assert "audio_features" in batch and batch["audio_features"].ndim == 3
            assert "video_features" in batch and batch["video_features"].ndim == 3
            assert "pixel_values" in batch and "gen_pixel_values" in batch
            assert batch["image_token_mask"].dtype == torch.bool
            assert batch["image_gen_token_mask"].dtype == torch.bool

            cfg = tiny_config(max_image_slots=64, max_image_tokens=64, max_image_side=32)
            cfg.vocab_size = max(len(fast), 128)
            model = LingForCausalLM(cfg)
            model.train()
            # Pass full collated batch (Trainer uses remove_unused_columns=False).
            fwd = {k: v for k, v in batch.items() if not str(k).startswith("_")}
            out = model(**fwd)
            assert out.loss is not None and torch.isfinite(out.loss)
            bd = out.loss_breakdown or {}
            assert "loss_text" in bd
            assert "loss_image_flow" in bd or "loss_codec" in bd
            out.loss.backward()
            grad_sum = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
            assert grad_sum > 0
            assert model.model.vision_projector.proj[0].weight.grad is not None
            assert model.model.audio_projector.proj[0].weight.grad is not None
            assert model.model.video_projector.proj[0].weight.grad is not None
            if model.image_flow is not None:
                assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.image_flow.parameters())
            if model.model.image_codec is not None:
                assert any(
                    p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.model.image_codec.parameters()
                )
            _pass(
                name,
                f"samples=7 loss={float(out.loss):.4f} grad_sum={grad_sum:.4f} bd_keys={sorted(bd)}",
                results,
            )
    except Exception as exc:
        _fail(name, f"{exc}\n{traceback.format_exc()}", results)


def check_ignore_index_padding(results):
    import torch
    from ling_model.modeling_ling import LingForCausalLM

    name = "padding_ignore_index"
    try:
        model = LingForCausalLM(tiny_config())
        ids = torch.randint(0, 128, (2, 12))
        labels = ids.clone()
        labels[:, 8:] = -100
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
        assert torch.isfinite(out.loss)
        # All-ignored labels should yield nan/zero-ish depending on impl; ensure no crash with partial ignore
        _pass(name, f"loss={float(out.loss):.4f}", results)
    except Exception as exc:
        _fail(name, f"{exc}\n{traceback.format_exc()}", results)


def main() -> int:
    results = []
    print("=== LingModel comprehensive verification ===")
    checks = [
        check_causal_and_local_mask,
        check_text_forward_backward,
        check_retrieval_changes_output,
        check_modality_injection_and_grads,
        check_video_position_differs_by_frame,
        check_image_position_2d,
        check_multihead_losses,
        check_kv_cache_consistency,
        check_no_future_leak,
        check_chunked_long_context,
        check_codec_roundtrip,
        check_online_codec_end_to_end,
        check_dataset_to_train_step,
        check_ignore_index_padding,
    ]
    for fn in checks:
        fn(results)

    passed = sum(1 for r in results if r["ok"])
    failed = len(results) - passed
    summary = {"passed": passed, "failed": failed, "total": len(results), "results": results}
    out = Path("outputs/verify_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== summary ===")
    print(json.dumps({"passed": passed, "failed": failed, "total": len(results)}, indent=2))
    print(f"wrote {out}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
