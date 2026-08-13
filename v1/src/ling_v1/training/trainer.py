"""Correct-by-construction training loop for VAE, Base, and SFT stages."""

from __future__ import annotations

import json
import math
import signal
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from transformers import Trainer as HFTrainer
from transformers import TrainingArguments

from ..config import LingV1Config
from ..data.dataset import LingImageDataset, TaskBatchSampler, collate_records
from ..models.backbone import load_tokenizer
from ..models.ling_model import LingV1ForConditionalGeneration
from ..models.vae import AsymmetricAutoencoderKL
from .checkpoint import load_checkpoint, save_checkpoint, unwrap_model
from .distributed import DistributedContext, move_batch, seed_everything
from .losses import PatchDiscriminator, VGGPerceptualLoss


class NativeTrainer:
    """Legacy loop retained for the optional two-optimizer GAN ablation."""
    def __init__(self, config: LingV1Config):
        self.config = config
        self.context = DistributedContext.initialize()
        seed_everything(config.train.seed, self.context.rank)
        self.output_dir = Path(config.train.output_dir)
        self.stop_requested = False
        for handled_signal in (signal.SIGTERM, signal.SIGINT):
            signal.signal(handled_signal, self._request_stop)
        if self.context.is_main:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            config.save(self.output_dir / "config.json")
        self.context.barrier()

        if config.train.stage == "vae":
            model: nn.Module = (
                AsymmetricAutoencoderKL.from_pretrained(config.train.init_from)
                if config.train.init_from
                else AsymmetricAutoencoderKL(config.vae)
            )
            tokenizer = None
            self.perceptual = (
                VGGPerceptualLoss().to(self.context.device)
                if config.vae.perceptual_weight > 0
                else None
            )
            self.discriminator = (
                PatchDiscriminator(config.vae.in_channels).to(self.context.device)
                if config.vae.adversarial_weight > 0
                else None
            )
        else:
            if not config.vae.pretrained_path and not config.backbone.allow_random_init:
                raise ValueError(
                    "Base/SFT requires vae.pretrained_path; refusing to freeze a random production VAE"
                )
            full = LingV1ForConditionalGeneration(config)
            full.freeze_for_stage(config.train.stage)
            model = full
            tokenizer = load_tokenizer(config.backbone)
            self.perceptual = None
            self.discriminator = None
        self.model = model.to(self.context.device)
        self.tokenizer = tokenizer
        if config.train.compile:
            self.model = torch.compile(self.model)

        trainable = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        if not trainable:
            raise ValueError(f"Stage {config.train.stage} has no trainable parameters")
        self.optimizer = torch.optim.AdamW(
            trainable,
            lr=config.train.learning_rate,
            weight_decay=config.train.weight_decay,
            betas=(0.9, 0.95),
        )
        self.discriminator_optimizer = (
            torch.optim.AdamW(self.discriminator.parameters(), lr=config.train.learning_rate, betas=(0.5, 0.9))
            if self.discriminator is not None
            else None
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, self._lr_factor)
        use_scaler = config.train.mixed_precision == "fp16" and self.context.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        self.dataset = LingImageDataset(
            config.data.manifest,
            config.data.data_root,
            config.train.stage,
            config.data.image_size,
            config.data.bucket_step,
            config.data.max_image_side,
            max_image_pixels=config.data.max_image_pixels,
            tokenizer=tokenizer,
            random_crop=config.data.random_crop,
            random_flip=config.data.random_flip,
            seed=config.train.seed,
            max_text_tokens=max(
                1,
                config.backbone.max_sequence_length
                - config.data.max_image_pixels // config.vae.compression_ratio**2
                - 512,
            ),
        )
        self.sampler = TaskBatchSampler(
            self.dataset,
            config.train.batch_size,
            rank=self.context.rank,
            world_size=self.context.world_size,
            seed=config.train.seed,
            drop_last=False,
        )
        if len(self.sampler) == 0:
            raise ValueError("Dataset is too small for one global batch; reduce batch_size")
        self.loader = DataLoader(
            self.dataset,
            batch_sampler=self.sampler,
            num_workers=config.data.num_workers,
            pin_memory=self.context.device.type == "cuda",
            persistent_workers=config.data.num_workers > 0,
            collate_fn=partial(collate_records, pad_token_id=getattr(tokenizer, "pad_token_id", 0)),
        )

        if self.context.world_size > 1:
            device_ids = [self.context.local_rank] if self.context.device.type == "cuda" else None
            self.model = DistributedDataParallel(
                self.model,
                device_ids=device_ids,
                output_device=self.context.local_rank if device_ids else None,
                find_unused_parameters=config.train.stage != "vae" or config.train.find_unused_parameters,
            )
            if self.discriminator is not None:
                self.discriminator = DistributedDataParallel(
                    self.discriminator,
                    device_ids=device_ids,
                    output_device=self.context.local_rank if device_ids else None,
                )
        self.step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        if config.train.init_from:
            state_path = Path(config.train.init_from)
            if state_path.is_dir():
                state_path = state_path / "model.pt"
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            missing, unexpected = unwrap_model(self.model).load_state_dict(state, strict=False)
            if unexpected:
                raise ValueError(
                    "init_from expects a full Ling V1 model, not a VAE checkpoint; "
                    f"unexpected keys: {unexpected[:20]}"
                )
            if self.context.is_main and missing:
                print(json.dumps({"init_missing_keys": missing[:20]}), flush=True)
        if config.train.resume_from:
            self.step, self.epoch, extra_state = load_checkpoint(
                config.train.resume_from,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
            )
            if self.discriminator is not None:
                unwrap_model(self.discriminator).load_state_dict(extra_state["discriminator"])
                self.discriminator_optimizer.load_state_dict(extra_state["discriminator_optimizer"])
            self.batch_in_epoch = int(extra_state.get("batch_in_epoch", 0))

    def _request_stop(self, _signum, _frame) -> None:
        self.stop_requested = True

    def _save(self, suffix: str) -> None:
        self.context.barrier()
        if self.context.is_main:
            save_checkpoint(
                self.output_dir / suffix,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                step=self.step,
                epoch=self.epoch,
                extra_state=(
                    {
                        "discriminator": unwrap_model(self.discriminator).state_dict(),
                        "discriminator_optimizer": self.discriminator_optimizer.state_dict(),
                        "batch_in_epoch": self.batch_in_epoch,
                    }
                    if self.discriminator is not None
                    else {"batch_in_epoch": self.batch_in_epoch}
                ),
            )
            unwrapped = unwrap_model(self.model)
            if hasattr(unwrapped, "save_pretrained"):
                unwrapped.save_pretrained(self.output_dir / "final-model")
                if self.config.train.stage != "vae" and hasattr(
                    self.tokenizer, "save_pretrained"
                ):
                    self.tokenizer.save_pretrained(self.output_dir / "final-model/tokenizer")
        self.context.barrier()

    def _lr_factor(self, step: int) -> float:
        warmup = self.config.train.warmup_steps
        if warmup and step < warmup:
            return max(1.0e-8, step / warmup)
        progress = (step - warmup) / max(1, self.config.train.max_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

    def _autocast(self):
        precision = self.config.train.mixed_precision
        if precision == "no" or self.context.device.type not in {"cuda", "cpu"}:
            return nullcontext()
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        if self.context.device.type == "cpu" and dtype == torch.float16:
            return nullcontext()
        return torch.autocast(self.context.device.type, dtype=dtype)

    def _vae_loss(self, batch) -> dict[str, torch.Tensor]:
        targets = batch["target_images"]
        output = self.model(targets)
        module = unwrap_model(self.model)
        losses = module.loss(output, targets)
        if self.perceptual is not None:
            perceptual = self.perceptual(output.reconstruction, targets)
            losses["perceptual_loss"] = perceptual
            losses["loss"] = losses["loss"] + self.config.vae.perceptual_weight * perceptual
        adversarial_active = (
            self.discriminator is not None
            and self.step >= self.config.vae.adversarial_start_step
        )
        if adversarial_active:
            for parameter in self.discriminator.parameters():
                parameter.requires_grad_(False)
            adversarial = -unwrap_model(self.discriminator)(output.reconstruction.float()).mean()
            for parameter in self.discriminator.parameters():
                parameter.requires_grad_(True)
            losses["adversarial_loss"] = adversarial
            losses["loss"] = losses["loss"] + self.config.vae.adversarial_weight * adversarial
            discriminator_logits = self.discriminator(
                torch.cat([targets.float(), output.reconstruction.detach().float()], dim=0)
            )
            real_logits, fake_logits = discriminator_logits.chunk(2, dim=0)
            losses["discriminator_loss"] = 0.5 * (
                torch.nn.functional.relu(1.0 - real_logits).mean()
                + torch.nn.functional.relu(1.0 + fake_logits).mean()
            )
        return losses

    def _multimodal_loss(self, batch) -> dict[str, torch.Tensor]:
        output = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch.get("labels"),
            label_attention_mask=batch.get("label_attention_mask"),
            source_images=batch["source_images"],
            image_insertions=batch["image_insertions"],
            target_images=batch["target_images"],
            decode_output=False,
        )
        if output.loss is None:
            raise RuntimeError("Model returned no supervised loss")
        loss = output.loss
        if output.language_loss is not None and output.generation_loss is None:
            weight = (
                self.config.train.understanding_loss_weight
                if all(task == "understanding" for task in batch["tasks"])
                else self.config.train.text_loss_weight
            )
            loss = loss * weight
        return {
            "loss": loss,
            "language_loss": output.language_loss,
            "latent_loss": output.latent_loss,
            "generation_loss": output.generation_loss,
            "size_loss": output.size_loss,
            "preservation_loss": output.preservation_loss,
        }

    def train(self) -> None:
        config = self.config.train
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        started = time.monotonic()
        accumulation = 0
        while self.step < config.max_steps:
            self.sampler.set_epoch(self.epoch)
            self.sampler.set_start_batch(self.batch_in_epoch)
            for raw_batch in self.loader:
                self.batch_in_epoch += 1
                batch = move_batch(raw_batch, self.context.device)
                sync_step = accumulation + 1 == config.gradient_accumulation_steps
                no_sync = (
                    self.model.no_sync()
                    if self.context.world_size > 1 and not sync_step
                    else nullcontext()
                )
                discriminator_no_sync = (
                    self.discriminator.no_sync()
                    if self.context.world_size > 1
                    and self.discriminator is not None
                    and not sync_step
                    else nullcontext()
                )
                with no_sync, discriminator_no_sync, self._autocast():
                    losses = self._vae_loss(batch) if config.stage == "vae" else self._multimodal_loss(batch)
                    loss = losses["loss"] / config.gradient_accumulation_steps
                self.scaler.scale(loss).backward()
                discriminator_active = "discriminator_loss" in losses
                if self.discriminator_optimizer is not None and discriminator_active:
                    discriminator_loss = losses["discriminator_loss"] / config.gradient_accumulation_steps
                    self.scaler.scale(discriminator_loss).backward()
                accumulation += 1
                if not sync_step:
                    continue
                self.scaler.unscale_(self.optimizer)
                if self.discriminator_optimizer is not None and discriminator_active:
                    self.scaler.unscale_(self.discriminator_optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad], config.max_grad_norm
                )
                if self.discriminator is not None and discriminator_active:
                    torch.nn.utils.clip_grad_norm_(
                        self.discriminator.parameters(), config.max_grad_norm
                    )
                self.scaler.step(self.optimizer)
                if self.discriminator_optimizer is not None and discriminator_active:
                    self.scaler.step(self.discriminator_optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                if self.discriminator_optimizer is not None and discriminator_active:
                    self.discriminator_optimizer.zero_grad(set_to_none=True)
                accumulation = 0
                self.step += 1
                if self.context.is_main and self.step % config.log_every == 0:
                    metrics = {
                        key: float(value.detach().float())
                        for key, value in losses.items()
                        if value is not None
                    }
                    metrics.update(
                        step=self.step,
                        epoch=self.epoch,
                        lr=self.scheduler.get_last_lr()[0],
                        elapsed_seconds=round(time.monotonic() - started, 2),
                    )
                    print(json.dumps(metrics, ensure_ascii=False), flush=True)
                should_stop = self.stop_requested
                if self.context.world_size > 1:
                    flag = torch.tensor(
                        int(should_stop), device=self.context.device, dtype=torch.int32
                    )
                    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
                    should_stop = bool(flag.item())
                if self.step % config.save_every == 0 or self.step >= config.max_steps or should_stop:
                    suffix = "checkpoint-interrupted" if should_stop else f"checkpoint-{self.step:08d}"
                    self._save(suffix)
                if self.step >= config.max_steps or should_stop:
                    self.context.close()
                    return
            self.epoch += 1
            self.batch_in_epoch = 0
            self.sampler.set_start_batch(0)


class TransformersTrainer(HFTrainer):
    """Primary V1 trainer using HF Trainer/Accelerate/DeepSpeed end to end."""

    def __init__(self, config: LingV1Config):
        self.runtime_config = config
        if config.vae.adversarial_weight > 0:
            raise ValueError(
                "Transformers training uses the no-GAN baseline. Set adversarial_weight=0, "
                "or explicitly choose train.trainer_backend='native' for the GAN ablation."
            )
        if config.train.stage == "vae":
            model: nn.Module = AsymmetricAutoencoderKL(config.vae)
            tokenizer = None
            self.perceptual = VGGPerceptualLoss() if config.vae.perceptual_weight > 0 else None
        else:
            if not config.vae.pretrained_path and not config.backbone.allow_random_init:
                raise ValueError(
                    "Base/SFT requires vae.pretrained_path; refusing to freeze a random production VAE"
                )
            model = (
                LingV1ForConditionalGeneration.from_pretrained(config.train.init_from)
                if config.train.init_from
                else LingV1ForConditionalGeneration(config)
            )
            model.config.train = config.train
            model.freeze_for_stage(config.train.stage)
            tokenizer = load_tokenizer(model.config.backbone)
            self.perceptual = None

        dataset = LingImageDataset(
            config.data.manifest,
            config.data.data_root,
            config.train.stage,
            config.data.image_size,
            config.data.bucket_step,
            config.data.max_image_side,
            max_image_pixels=config.data.max_image_pixels,
            tokenizer=tokenizer,
            random_crop=config.data.random_crop,
            random_flip=config.data.random_flip,
            seed=config.train.seed,
            max_text_tokens=max(
                1,
                config.backbone.max_sequence_length
                - config.data.max_image_pixels // config.vae.compression_ratio**2
                - 512,
            ),
        )
        precision = config.train.mixed_precision
        arguments = TrainingArguments(
            output_dir=config.train.output_dir,
            per_device_train_batch_size=config.train.batch_size,
            max_steps=config.train.max_steps,
            learning_rate=config.train.learning_rate,
            lr_scheduler_type="cosine",
            warmup_steps=config.train.warmup_steps,
            weight_decay=config.train.weight_decay,
            adam_beta1=0.9,
            adam_beta2=0.95,
            gradient_accumulation_steps=config.train.gradient_accumulation_steps,
            max_grad_norm=config.train.max_grad_norm,
            bf16=precision == "bf16",
            fp16=precision == "fp16",
            torch_compile=config.train.compile,
            logging_strategy="steps",
            logging_steps=config.train.log_every,
            save_strategy="steps",
            save_steps=config.train.save_every,
            save_total_limit=3,
            report_to="none",
            seed=config.train.seed,
            data_seed=config.train.seed,
            dataloader_num_workers=config.data.num_workers,
            dataloader_pin_memory=torch.cuda.is_available(),
            dataloader_persistent_workers=config.data.num_workers > 0,
            remove_unused_columns=False,
            ddp_find_unused_parameters=(
                config.train.find_unused_parameters or config.train.stage != "vae"
            ),
            deepspeed=config.train.deepspeed,
        )
        super().__init__(
            model=model,
            args=arguments,
            train_dataset=dataset,
            data_collator=partial(
                collate_records, pad_token_id=getattr(tokenizer, "pad_token_id", 0)
            ),
            processing_class=(tokenizer if hasattr(tokenizer, "save_pretrained") else None),
        )
        self.tokenizer = tokenizer

    def get_train_dataloader(self) -> DataLoader:
        """Group equal 2D buckets; Accelerate/DeepSpeed performs process sharding."""
        sampler = TaskBatchSampler(
            self.train_dataset,
            self._train_batch_size,
            rank=0,
            world_size=1,
            seed=self.runtime_config.train.seed,
            drop_last=False,
        )
        loader = DataLoader(
            self.train_dataset,
            batch_sampler=sampler,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            persistent_workers=self.args.dataloader_persistent_workers,
            collate_fn=self.data_collator,
        )
        return self.accelerator.prepare(loader)

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict,
        return_outputs: bool = False,
        num_items_in_batch=None,
    ):
        del num_items_in_batch
        if self.runtime_config.train.stage == "vae":
            target = inputs["target_images"]
            output = model(target_images=target)
            loss = output.loss
            if loss is None:
                raise RuntimeError("VAE returned no loss")
            if self.perceptual is not None:
                prediction = output.reconstruction
                if prediction is None:
                    raise RuntimeError("VAE returned no reconstruction")
                perceptual = self.perceptual.to(prediction.device)(prediction, target)
                loss = loss + self.runtime_config.vae.perceptual_weight * perceptual
                output.loss = loss
            return (loss, output) if return_outputs else loss

        output = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=inputs.get("labels"),
            label_attention_mask=inputs.get("label_attention_mask"),
            source_images=inputs["source_images"],
            image_insertions=inputs["image_insertions"],
            target_images=inputs["target_images"],
            decode_output=False,
        )
        if output.loss is None:
            raise RuntimeError("Model returned no supervised loss")
        loss = output.loss
        if output.language_loss is not None and output.generation_loss is None:
            weight = (
                self.runtime_config.train.understanding_loss_weight
                if all(task == "understanding" for task in inputs["tasks"])
                else self.runtime_config.train.text_loss_weight
            )
            loss = loss * weight
            output.loss = loss
        return (loss, output) if return_outputs else loss

    def train(self, *args, **kwargs):
        resume = self.runtime_config.train.resume_from
        result = super().train(*args, resume_from_checkpoint=resume, **kwargs)
        self.save_model(Path(self.args.output_dir) / "final-model")
        if self.tokenizer is not None and hasattr(self.tokenizer, "save_pretrained"):
            self.tokenizer.save_pretrained(Path(self.args.output_dir) / "final-model/tokenizer")
        return result


class Trainer:
    """Select Transformers by default; native exists only for GAN experiments."""

    def __new__(cls, config: LingV1Config):
        if config.train.trainer_backend == "native":
            return NativeTrainer(config)
        return TransformersTrainer(config)
