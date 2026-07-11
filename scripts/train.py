#!/usr/bin/env python
"""Train LingModel — ready for multimodal mixture once data is prepared.

Efficient path:
  1) Put manifests under data/manifests/*.jsonl
  2) Precompute features/codes under data/features and data/codes
  3) Point --data-root / --train-files (or a mixture json) and run this script

Examples:
  PYTHONPATH=src python scripts/train.py \\
    --stage pretrain \\
    --model-config configs/model/ling_40m.json \\
    --tokenizer outputs/tokenizer-ling-v0 \\
    --data-root examples/mm_data \\
    --train-files manifests/train.jsonl \\
    --train-config configs/train/pretrain.json \\
    --output-dir outputs/ling-20m-mm \\
    --max-steps 20 --block-size 256
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional

from ling_model.configuration_ling import LingConfig
from ling_model.data import collate_causal_batch, iter_training_records, pack_token_ids, build_sft_labels
from ling_model.dataset import LingMultimodalDataset, MixtureSpec, multimodal_collate_fn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["pretrain", "sft", "posttrain"], required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-root", default=".", help="Root for relative feature/code paths")
    parser.add_argument(
        "--train-files",
        nargs="*",
        default=None,
        help="Manifest jsonl paths (relative to data-root unless absolute)",
    )
    parser.add_argument(
        "--mixture-config",
        default=None,
        help="JSON with {\"mixture\":[{\"path\":\"...\",\"weight\":1.0}, ...]}",
    )
    parser.add_argument("--eval-files", nargs="*", default=None)
    parser.add_argument("--train-config", default=None)
    parser.add_argument("--deepspeed", default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--pack-documents", action="store_true")
    parser.add_argument("--no-pack-documents", action="store_true")
    parser.add_argument("--text-only", action="store_true", help="Disable feature loading path")
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--dataloader-num-workers", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="HF Trainer checkpoint dir (or 'true' to auto-resume latest under output-dir)",
    )
    parser.add_argument(
        "--allow-empty-mm",
        action="store_true",
        help="Do not fail when continuous mode finds no pixel/audio in dataflow probe",
    )
    parser.add_argument(
        "--report-to",
        nargs="*",
        default=None,
        help="HF Trainer log backends: tensorboard wandb none (default: train-config or tensorboard)",
    )
    parser.add_argument("--run-name", default=None, help="Run name for W&B / TensorBoard")
    parser.add_argument("--wandb-project", default=None, help="W&B project (default: ling-model)")
    parser.add_argument("--wandb-entity", default=None, help="W&B entity/team (optional)")
    return parser.parse_args()


def _resolve_report_to(args, train_cfg: dict) -> List[str]:
    """CLI > train-config > tensorboard default. ``none`` disables all."""
    raw = args.report_to
    if raw is None:
        raw = train_cfg.get("report_to", ["tensorboard"])
    if isinstance(raw, str):
        raw = [raw]
    out: List[str] = []
    for x in raw:
        x = str(x).strip().lower()
        if not x or x in {"none", "null", "false", "off"}:
            continue
        out.append(x)
    return out


def _batch_monitor_metrics(inputs: Dict[str, Any]) -> Dict[str, float]:
    """Cheap per-step batch stats for dashboards (modality coverage)."""
    import torch

    m: Dict[str, float] = {}

    def _sum_mask(key: str, out_key: str) -> None:
        t = inputs.get(key)
        if t is None:
            m[out_key] = 0.0
            return
        if not torch.is_tensor(t):
            return
        m[out_key] = float(t.to(dtype=torch.float32).sum().item())

    _sum_mask("image_token_mask", "batch/n_image_slots")
    _sum_mask("image_gen_token_mask", "batch/n_image_gen_slots")
    _sum_mask("audio_token_mask", "batch/n_audio_slots")
    _sum_mask("audio_gen_token_mask", "batch/n_audio_gen_slots")
    _sum_mask("video_token_mask", "batch/n_video_slots")
    _sum_mask("attention_mask", "batch/n_tokens")

    m["batch/has_pixel"] = 1.0 if inputs.get("pixel_values") is not None else 0.0
    m["batch/has_gen_pixel"] = 1.0 if inputs.get("gen_pixel_values") is not None else 0.0
    m["batch/has_audio"] = 1.0 if inputs.get("audio_values") is not None else 0.0
    m["batch/has_gen_audio"] = 1.0 if inputs.get("gen_audio_values") is not None else 0.0
    m["batch/has_image_feat"] = 1.0 if inputs.get("image_features") is not None else 0.0
    m["batch/bsz"] = float(inputs["input_ids"].shape[0]) if "input_ids" in inputs else 0.0

    pv = inputs.get("pixel_values")
    if pv is not None and hasattr(pv, "dim"):
        m["batch/n_images"] = float(pv.shape[1]) if pv.dim() == 5 else (1.0 if pv.dim() == 4 else 0.0)
    gp = inputs.get("gen_pixel_values")
    if gp is not None and hasattr(gp, "dim"):
        m["batch/n_gen_images"] = float(gp.shape[1]) if gp.dim() == 5 else (1.0 if gp.dim() == 4 else 0.0)
    return m


def _loss_monitor_metrics(bd: Dict[str, float]) -> Dict[str, float]:
    """Expand loss_breakdown into dashboard-friendly metrics + health ratios."""
    out: Dict[str, float] = {}
    for k, v in bd.items():
        if k.startswith("loss_") or k.startswith("n_"):
            out[f"train/{k}"] = float(v)
    # Also keep flat names for HF progress bar / older scripts.
    for k, v in bd.items():
        if k.startswith("loss_") or k.startswith("n_"):
            out[k] = float(v)

    lt = bd.get("loss_text")
    if lt is not None and float(lt) > 0:
        for fk in ("loss_image_flow", "loss_audio_flow", "loss_codec", "loss_image", "loss_audio"):
            fv = bd.get(fk)
            if fv is None:
                continue
            out[f"train/ratio_{fk}_over_text"] = float(fv) / float(lt)
    # Token share among supervised heads.
    n_keys = [k for k in bd if k.startswith("n_") and k != "n_text"]
    n_text = float(bd.get("n_text", 0.0) or 0.0)
    n_mm = sum(float(bd[k]) for k in n_keys)
    n_all = n_text + n_mm
    if n_all > 0:
        out["train/share_text_tokens"] = n_text / n_all
        out["train/share_mm_tokens"] = n_mm / n_all
    return out


def load_json(path: Optional[str]) -> dict:
    if not path:
        return {}
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_text_only_dataset(files, tokenizer, stage, block_size, pack_documents, data_root: Path):
    from datasets import Dataset

    resolved = []
    for f in files:
        p = Path(f)
        if not p.is_absolute():
            p = data_root / p
        resolved.append(str(p))

    records = list(iter_training_records(resolved, stage=stage))
    if not records:
        raise SystemExit(f"No training records in: {resolved}")

    tokenized, meta = [], []
    for record in records:
        ids = tokenizer.encode(record["text"], add_special_tokens=False)
        if not ids:
            continue
        if len(ids) > block_size and not pack_documents:
            ids = ids[:block_size]
        tokenized.append(ids)
        meta.append(record)

    if pack_documents and stage == "pretrain":
        packed = pack_token_ids(tokenized, block_size=block_size, eos_token_id=tokenizer.eos_token_id)
        return Dataset.from_dict({"input_ids": packed, "labels": [list(x) for x in packed]})

    rows: Dict[str, List[Any]] = {"input_ids": [], "labels": []}
    for ids, record in zip(tokenized, meta):
        ids = ids[:block_size]
        labels = (
            build_sft_labels(ids, tokenizer, record.get("train_mask_roles"))
            if stage in {"sft", "posttrain"}
            else list(ids)
        )
        rows["input_ids"].append(ids)
        rows["labels"].append(labels)
    return Dataset.from_dict(rows)


def resolve_manifests(args, train_cfg: dict, data_root: Path) -> MixtureSpec:
    if args.mixture_config:
        return MixtureSpec.from_config(load_json(args.mixture_config), data_root)
    if "mixture" in train_cfg:
        return MixtureSpec.from_config(train_cfg, data_root)
    files = args.train_files or train_cfg.get("train_files")
    if not files:
        raise SystemExit("Provide --train-files or --mixture-config / train-config.mixture")
    return MixtureSpec(paths=[str(f) for f in files], weights=None)


def main() -> None:
    args = parse_args()
    try:
        from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed
        from ling_model.modeling_ling import LingForCausalLM
    except ImportError as exc:
        raise SystemExit(
            "Install torch, transformers, datasets, accelerate to train."
        ) from exc

    set_seed(args.seed)
    train_cfg = load_json(args.train_config)
    data_root = Path(args.data_root)
    block_size = args.block_size or int(train_cfg.get("block_size", 2048))
    pack_documents = train_cfg.get("pack_documents", args.stage == "pretrain")
    if args.pack_documents:
        pack_documents = True
    if args.no_pack_documents:
        pack_documents = False

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    # Prefer a dedicated pad token; never silently reuse EOS for multimodal slots.
    if tokenizer.pad_token is None:
        vocab = tokenizer.get_vocab()
        if "<|pad|>" in vocab:
            tokenizer.pad_token = "<|pad|>"
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    mixture = resolve_manifests(args, train_cfg, data_root)
    use_mm = not args.text_only

    # Required specials for SFT / multimodal markers — hard fail (silent text-only burns GPU).
    required = ["<|user|>", "<|assistant|>", "<|end_turn|>", "<|pad|>", "<|bos|>", "<|eos|>"]
    if use_mm:
        required += [
            "<|image_start|>",
            "<|image_end|>",
            "<|image_gen_start|>",
            "<|image_gen_end|>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<|audio_gen_start|>",
            "<|audio_gen_end|>",
            "<|video_start|>",
            "<|video_end|>",
        ]
    missing = [t for t in required if t not in tokenizer.get_vocab()]
    if missing:
        raise SystemExit(
            f"FATAL: tokenizer missing specials {missing}. "
            f"Retrain/fix tokenizer (see docs/tokenizer.md) before expensive runs."
        )
    split_specials = []
    for t in required:
        ids = tokenizer.encode(t, add_special_tokens=False)
        if len(ids) != 1:
            split_specials.append((t, ids))
    if split_specials:
        raise SystemExit(
            f"FATAL: specials must be single tokens, got multi-piece: {split_specials}"
        )

    if use_mm:
        # Match dataset geometry to the model that will actually train.
        if args.model_path:
            preview = LingConfig.from_pretrained(args.model_path)
        else:
            preview = LingConfig.from_json_file(args.model_config)
        patch = int(getattr(preview, "image_patch_size", 8))
        max_side = int(getattr(preview, "max_image_side", 0) or 0)
        max_slots = int(getattr(preview, "max_image_slots", 10000) or 10000)
        aud_dim = int(getattr(preview, "audio_frame_dim", 80))
        max_aud = int(getattr(preview, "max_audio_tokens", 256) or 256)
        continuous = str(getattr(preview, "mm_latent_mode", "continuous")) == "continuous"
        ds_kwargs = dict(
            tokenizer=tokenizer,
            data_root=data_root,
            stage=args.stage,
            block_size=block_size,
            seed=args.seed,
            max_samples=args.max_samples,
            prefer_online_media=True,
            image_patch_size=patch,
            max_image_side=max_side,
            max_image_slots=max_slots,
            audio_frame_dim=aud_dim,
            max_audio_frames=max_aud,
            skip_discrete_codes=continuous,
        )
        train_dataset = LingMultimodalDataset(
            manifests=mixture.paths,
            weights=mixture.weights,
            **ds_kwargs,
        )
        collator = partial(multimodal_collate_fn, pad_token_id=pad_id)
        # Startup dataflow probe: confirm continuous media actually loads.
        kinds = {"text": 0, "pixel": 0, "gen_pixel": 0, "audio": 0, "gen_audio": 0, "feat": 0}
        n_probe = min(len(train_dataset), 64)
        for i in range(n_probe):
            s = train_dataset[i]
            if "gen_pixel_values" in s:
                kinds["gen_pixel"] += 1
            elif "pixel_values" in s:
                kinds["pixel"] += 1
            elif "gen_audio_values" in s:
                kinds["gen_audio"] += 1
            elif "audio_values" in s:
                kinds["audio"] += 1
            elif any(k.endswith("_features") for k in s):
                kinds["feat"] += 1
            else:
                kinds["text"] += 1
        print(f"dataflow_probe n={n_probe} kinds={kinds} continuous={continuous}")
        mm_hits = kinds["pixel"] + kinds["gen_pixel"] + kinds["audio"] + kinds["gen_audio"]
        if continuous and mm_hits == 0 and not args.allow_empty_mm:
            raise SystemExit(
                "FATAL: continuous mode but dataflow probe found no pixel/audio samples. "
                "Check image_path / image_gen_path / audio_*_path (image_codes alone are skipped). "
                "Pass --allow-empty-mm only for text-only debugging."
            )
        if continuous and kinds["gen_pixel"] + kinds["gen_audio"] == 0:
            print(
                "WARNING: no gen samples in probe — loss_image_flow/audio_flow may stay zero; "
                "raise mixture gen weight."
            )
        train_sampler = None
        if mixture.weights is not None:
            import torch
            from torch.utils.data import WeightedRandomSampler

            w = torch.tensor(train_dataset.record_weights, dtype=torch.double)
            train_sampler = WeightedRandomSampler(w, num_samples=len(train_dataset), replacement=True)
    else:
        train_dataset = build_text_only_dataset(
            mixture.paths, tokenizer, args.stage, block_size, pack_documents, data_root
        )
        collator = partial(collate_causal_batch, pad_token_id=pad_id)
        train_sampler = None

    eval_dataset = None
    if args.eval_files:
        if use_mm:
            eval_dataset = LingMultimodalDataset(
                manifests=args.eval_files,
                **ds_kwargs,
            )
        else:
            eval_dataset = build_text_only_dataset(
                args.eval_files, tokenizer, args.stage, block_size, False, data_root
            )

    if args.model_path:
        model = LingForCausalLM.from_pretrained(args.model_path)
        n_emb = model.get_input_embeddings().num_embeddings
        if len(tokenizer) != n_emb:
            print(f"NOTE: resizing embeddings {n_emb} -> {len(tokenizer)} to match tokenizer")
            model.resize_token_embeddings(len(tokenizer))
    else:
        config = LingConfig.from_json_file(args.model_config)
        config.vocab_size = max(len(tokenizer), int(config.vocab_size))
        # Align architecture scales to the training sequence length so retrieval /
        # memory / segment slots actually activate under limited-data runs.
        if block_size < config.block_size:
            print(
                f"NOTE: shrinking model.block_size {config.block_size} -> {block_size} "
                f"to match train block_size (otherwise retrieval/memory stay inactive)."
            )
            config.block_size = block_size
        if config.local_window_size > max(block_size, config.block_size):
            # Keep window >= block so local attn covers at least one segment.
            config.local_window_size = max(block_size, config.block_size)
        model = LingForCausalLM(config)
        if len(tokenizer) > model.get_input_embeddings().num_embeddings:
            model.resize_token_embeddings(len(tokenizer))
    # Keep pad id consistent between tokenizer and model.
    if getattr(model.config, "pad_token_id", None) != pad_id:
        model.config.pad_token_id = pad_id
    if train_cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
    # Training does not need KV cache; avoid stale bank / extra memory.
    model.config.use_cache = False

    report_to = _resolve_report_to(args, train_cfg)
    run_name = (
        args.run_name
        or train_cfg.get("run_name")
        or f"ling-{args.stage}-{Path(args.model_config).stem}"
    )
    logging_dir = str(Path(args.output_dir) / "tb")
    if "wandb" in report_to:
        import os

        os.environ.setdefault(
            "WANDB_PROJECT",
            str(args.wandb_project or train_cfg.get("wandb_project") or "ling-model"),
        )
        if args.wandb_entity or train_cfg.get("wandb_entity"):
            os.environ.setdefault(
                "WANDB_ENTITY",
                str(args.wandb_entity or train_cfg.get("wandb_entity")),
            )
    if report_to:
        print(f"report_to={report_to} run_name={run_name} logging_dir={logging_dir}")
    else:
        print("report_to=[] (metrics only on stdout; pass --report-to tensorboard|wandb)")

    ta_kwargs = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate or float(train_cfg.get("learning_rate", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.1)),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.02)),
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        logging_steps=(
            1
            if args.max_steps is not None and int(args.max_steps) > 0 and int(args.max_steps) < 10
            else int(train_cfg.get("logging_steps", 10))
        ),
        save_steps=int(train_cfg.get("save_steps", 1000)),
        eval_steps=int(train_cfg.get("eval_steps", 1000)),
        bf16=bool(train_cfg.get("bf16", False)),
        fp16=bool(train_cfg.get("fp16", False)),
        deepspeed=args.deepspeed,
        report_to=report_to,
        run_name=run_name,
        logging_dir=logging_dir,
        remove_unused_columns=False,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=bool(train_cfg.get("dataloader_pin_memory", True)),
        save_total_limit=int(train_cfg.get("save_total_limit", 3)),
        eval_strategy="steps" if eval_dataset is not None else "no",
    )
    try:
        training_args = TrainingArguments(**ta_kwargs)
    except TypeError:
        ta_kwargs.pop("eval_strategy", None)
        ta_kwargs["evaluation_strategy"] = "steps" if eval_dataset is not None else "no"
        training_args = TrainingArguments(**ta_kwargs)

    def _decay_param_groups(model_, weight_decay: float):
        """Exclude bias / LayerNorm / LingRMSNorm from weight decay."""
        decay, no_decay = [], []
        for name, param in model_.named_parameters():
            if not param.requires_grad:
                continue
            if name.endswith(".bias") or "norm" in name.lower() or "layernorm" in name.lower():
                no_decay.append(param)
            else:
                decay.append(param)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    class _Trainer(Trainer):
        def _get_train_sampler(self, *a, **k):
            if train_sampler is not None:
                return train_sampler
            return super()._get_train_sampler(*a, **k)

        def create_optimizer(self):
            if self.optimizer is None:
                import torch

                opt_model = self.model
                lr = self.args.learning_rate
                wd = self.args.weight_decay
                self.optimizer = torch.optim.AdamW(
                    _decay_param_groups(opt_model, wd),
                    lr=lr,
                    betas=(self.args.adam_beta1, self.args.adam_beta2),
                    eps=self.args.adam_epsilon,
                )
            return self.optimizer

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            outputs = model(**inputs)
            loss = outputs.loss
            # Push custom metrics to stdout + report_to (TensorBoard / W&B).
            if self.state.global_step % max(self.args.logging_steps, 1) == 0:
                metrics: Dict[str, float] = {}
                metrics.update(_batch_monitor_metrics(inputs))
                bd = getattr(outputs, "loss_breakdown", None)
                if bd:
                    metrics.update(_loss_monitor_metrics(bd))
                    lt = bd.get("loss_text")
                    for fk in ("loss_image_flow", "loss_audio_flow"):
                        fv = bd.get(fk)
                        if lt is None or fv is None or float(lt) <= 0:
                            continue
                        ratio = float(fv) / float(lt)
                        if ratio > 10.0 or ratio < 0.05:
                            print(
                                f"WARNING loss_scale step={self.state.global_step}: "
                                f"{fk}/loss_text={ratio:.3f} "
                                f"(target ~0.05–10; tune image/audio_loss_weight or mixture gen weight)"
                            )
                if metrics:
                    self.log(metrics)
            return (loss, outputs) if return_outputs else loss

    trainer = _Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
    )
    resume = args.resume_from_checkpoint
    if resume is not None and str(resume).lower() in {"1", "true", "yes"}:
        resume = True
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    if hasattr(model, "config"):
        model.config.save_pretrained(args.output_dir)
    print(f"saved checkpoint to {args.output_dir}")
    print(
        f"train_block_size={block_size} model.block_size={model.config.block_size} "
        f"local_window={model.config.local_window_size} pad_id={pad_id}"
    )


if __name__ == "__main__":
    main()
