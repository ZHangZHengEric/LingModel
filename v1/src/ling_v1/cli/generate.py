from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from PIL import Image

from ..data.dataset import fit_image, load_rgb, pil_to_tensor
from ..models.backbone import load_tokenizer
from ..models.ling_model import LingV1ForConditionalGeneration


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    pixels = tensor.detach().float().cpu().clamp(-1, 1).add(1).mul(127.5).byte()
    array = pixels.permute(1, 2, 0).numpy()
    return Image.fromarray(array, mode="RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or edit one image with LingModel V1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--input-image", action="append", default=[])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = LingV1ForConditionalGeneration.from_pretrained(args.model, map_location="cpu")
    model.to(args.device).eval()
    tokenizer_path = Path(args.model) / "tokenizer"
    if tokenizer_path.is_dir() and model.config.backbone.backend == "hf":
        tokenizer_config = copy.copy(model.config.backbone)
        tokenizer_config.model_name = str(tokenizer_path)
        tokenizer = load_tokenizer(tokenizer_config)
    else:
        tokenizer = load_tokenizer(model.config.backbone)
    ids = tokenizer.encode(args.prompt, add_special_tokens=True)
    input_ids = torch.tensor([ids], dtype=torch.long, device=args.device)
    attention_mask = torch.ones_like(input_ids)
    sources = []
    for path in args.input_image:
        image = load_rgb(Path(path))
        if model.config.data.max_image_side > 0 and max(image.size) > model.config.data.max_image_side:
            parser.error(
                f"input image {path} exceeds max_image_side={model.config.data.max_image_side}"
            )
        # Editing inherits the original image size; batching currently requires one common size.
        height = image.height
        width = image.width
        sources.append(pil_to_tensor(fit_image(image, height, width, random_crop=False)).to(args.device))
    output = model.generate_image(
        input_ids=input_ids,
        attention_mask=attention_mask,
        source_images=[sources],
        seed=args.seed,
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_image(output[0]).save(destination)


if __name__ == "__main__":
    main()
