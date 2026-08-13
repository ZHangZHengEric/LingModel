#!/usr/bin/env python3
"""Create deterministic tiny images and a full-schema manifest for smoke tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def save_pattern(path: Path, seed: int, size: tuple[int, int]) -> None:
    rng = np.random.default_rng(seed)
    height, width = size
    y, x = np.mgrid[:height, :width]
    image = np.stack(
        [
            (x * 255 // max(1, width - 1)),
            (y * 255 // max(1, height - 1)),
            rng.integers(0, 256, size=(height, width)),
        ],
        axis=-1,
    ).astype(np.uint8)
    Image.fromarray(image).save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="examples/smoke")
    args = parser.parse_args()
    root = Path(args.output)
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    for index in range(8):
        save_pattern(images / f"{index}.png", index, (32, 32))
    records = [
        {"id": "r0", "task": "reconstruction", "target_image": "images/0.png"},
        {"id": "r1", "task": "reconstruction", "target_image": "images/1.png"},
        {"id": "t0", "task": "text", "messages": [{"role": "user", "text": "hello"}], "target_text": "world"},
        {"id": "t1", "task": "text", "messages": [{"role": "user", "text": "sky color"}], "target_text": "blue"},
        {"id": "u0", "task": "understanding", "messages": [{"role": "user", "text": "describe"}], "input_images": ["images/0.png"], "target_text": "gradient"},
        {"id": "u1", "task": "understanding", "messages": [{"role": "user", "text": "describe"}], "input_images": ["images/1.png"], "target_text": "gradient"},
        {"id": "g0", "task": "generation", "messages": [{"role": "user", "text": "a gradient"}], "target_image": "images/2.png", "width": 32, "height": 32},
        {"id": "g1", "task": "generation", "messages": [{"role": "user", "text": "color pattern"}], "target_image": "images/3.png", "width": 32, "height": 32},
        {"id": "e0", "task": "editing", "messages": [{"role": "user", "text": "make brighter"}], "input_images": ["images/2.png"], "target_image": "images/4.png", "width": 32, "height": 32},
        {"id": "e1", "task": "editing", "messages": [{"role": "user", "text": "change colors"}], "input_images": ["images/3.png"], "target_image": "images/5.png", "width": 32, "height": 32},
        {"id": "c0", "task": "completion", "messages": [{"role": "user", "text": "complete image"}], "input_images": ["images/4.png"], "target_image": "images/6.png", "width": 32, "height": 32},
        {"id": "c1", "task": "completion", "messages": [{"role": "user", "text": "complete image"}], "input_images": ["images/5.png"], "target_image": "images/7.png", "width": 32, "height": 32},
        {"id": "m0", "task": "multi_reference", "messages": [{"role": "user", "text": "combine"}], "input_images": ["images/0.png", "images/1.png"], "target_image": "images/6.png", "width": 32, "height": 32},
        {"id": "m1", "task": "multi_reference", "messages": [{"role": "user", "text": "combine"}], "input_images": ["images/2.png", "images/3.png"], "target_image": "images/7.png", "width": 32, "height": 32}
    ]
    with (root / "manifest.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            record.update(schema_version=1, split="train")
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
