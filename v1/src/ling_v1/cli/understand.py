from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..data.dataset import fit_image, load_rgb, pil_to_tensor
from ..models.backbone import load_tokenizer
from ..models.ling_model import LingV1ForConditionalGeneration


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the unified V1 model about images")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--input-image", action="append", default=[])
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = LingV1ForConditionalGeneration.from_pretrained(args.model).to(args.device).eval()
    tokenizer_dir = Path(args.model) / "tokenizer"
    tokenizer_config = model.config.backbone
    if tokenizer_dir.is_dir() and tokenizer_config.backend == "hf":
        import copy

        tokenizer_config = copy.copy(tokenizer_config)
        tokenizer_config.model_name = str(tokenizer_dir)
    tokenizer = load_tokenizer(tokenizer_config)
    ids = tokenizer.encode(args.prompt, add_special_tokens=True)
    input_ids = torch.tensor([ids], dtype=torch.long, device=args.device)
    sources = []
    for path in args.input_image:
        image = load_rgb(Path(path))
        if model.config.data.max_image_side > 0 and max(image.size) > model.config.data.max_image_side:
            parser.error(
                f"input image {path} exceeds max_image_side={model.config.data.max_image_side}"
            )
        fitted = fit_image(image, image.height, image.width, random_crop=False)
        sources.append(pil_to_tensor(fitted).to(args.device))
    output = model.generate_text(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        source_images=[sources],
        image_insertions=None,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        eos_token_id=tokenizer.eos_token_id,
        seed=args.seed,
    )
    print(tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
