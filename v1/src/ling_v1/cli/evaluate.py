from __future__ import annotations

import argparse
import json
import time
from functools import partial

import torch
from torch.utils.data import DataLoader

from ..config import LingV1Config
from ..data.dataset import LingImageDataset, collate_records
from ..evaluation import RunningMean, psnr, ssim
from ..models.backbone import load_tokenizer
from ..models.ling_model import LingV1ForConditionalGeneration
from ..models.vae import AsymmetricAutoencoderKL


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate V1 reconstruction or full generation")
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--stage", choices=["vae", "model"], required=True)
    parser.add_argument("--max-batches", type=int, default=100)
    parser.add_argument(
        "--metrics",
        default="psnr,ssim,lpips,rfid",
        help="Comma-separated reconstruction metrics",
    )
    parser.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = LingV1Config.load(args.config)
    if args.stage == "vae":
        model = AsymmetricAutoencoderKL.from_pretrained(args.model).to(args.device).eval()
        tokenizer = None
        data_stage = "vae"
    else:
        model = LingV1ForConditionalGeneration.from_pretrained(args.model).to(args.device).eval()
        tokenizer = load_tokenizer(model.config.backbone)
        data_stage = "base"
    dataset = LingImageDataset(
        args.manifest,
        args.data_root,
        data_stage,
        config.data.image_size,
        config.data.bucket_step,
        config.data.max_image_side,
        max_image_pixels=config.data.max_image_pixels,
        split=args.split,
        tokenizer=tokenizer,
        random_crop=False,
        random_flip=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        collate_fn=partial(collate_records, pad_token_id=getattr(tokenizer, "pad_token_id", 0)),
    )
    requested = {name.strip().lower() for name in args.metrics.split(",") if name.strip()}
    unknown = requested - {"psnr", "ssim", "lpips", "rfid"}
    if unknown:
        raise ValueError(f"Unknown metrics: {sorted(unknown)}")
    metrics = {name: RunningMean() for name in ("psnr", "ssim", "latency_ms")}
    lpips_metric = None
    rfid_metric = None
    if requested & {"lpips", "rfid"}:
        try:
            from torchmetrics.image.fid import FrechetInceptionDistance
            from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        except ImportError as error:
            raise RuntimeError(
                "LPIPS/rFID evaluation requires `pip install -e '.[metrics]'`"
            ) from error
        if "lpips" in requested:
            lpips_metric = LearnedPerceptualImagePatchSimilarity(
                net_type="vgg", normalize=False
            ).to(args.device)
        if "rfid" in requested:
            rfid_metric = FrechetInceptionDistance(feature=2048, normalize=True).to(args.device)
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            if index >= args.max_batches:
                break
            target = batch["target_images"]
            if target is None:
                continue
            target = target.to(args.device)
            started = time.perf_counter()
            if args.stage == "vae":
                prediction = model(target, sample_posterior=False).reconstruction
            else:
                sources = [[image.to(args.device) for image in images] for images in batch["source_images"]]
                prediction = model.generate_image(
                    input_ids=batch["input_ids"].to(args.device),
                    attention_mask=batch["attention_mask"].to(args.device),
                    source_images=sources,
                    image_insertions=batch["image_insertions"],
                    output_size=tuple(batch["output_sizes"][0]),
                    seed=0,
                )
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            latency = (time.perf_counter() - started) * 1000
            metrics["psnr"].update(float(psnr(prediction, target)))
            metrics["ssim"].update(float(ssim(prediction, target)))
            metrics["latency_ms"].update(latency)
            if lpips_metric is not None:
                lpips_metric.update(prediction, target)
            if rfid_metric is not None:
                rfid_metric.update(((target + 1.0) * 0.5).clamp(0, 1), real=True)
                rfid_metric.update(((prediction + 1.0) * 0.5).clamp(0, 1), real=False)
    report = {
        name: metric.value
        for name, metric in metrics.items()
        if name == "latency_ms" or name in requested
    }
    if rfid_metric is not None:
        report["rfid"] = float(rfid_metric.compute())
    if lpips_metric is not None:
        report["lpips"] = float(lpips_metric.compute())
    report["samples"] = metrics["psnr"].count
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
