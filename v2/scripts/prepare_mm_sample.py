#!/usr/bin/env python
"""Create a tiny multimodal dataset under the canonical layout (docs/data-layout.md).

Default path is end-to-end: raw images/audio frames + markers.
Offline features/codes remain as optional staged fallback.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="examples/mm_data")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=64)
    args = parser.parse_args()

    try:
        import torch
    except ImportError as exc:
        raise SystemExit("torch required") from exc

    root = Path(args.output)
    for sub in (
        "manifests",
        "raw/image",
        "raw/audio",
        "features/image",
        "features/audio",
        "features/video",
        "codes/image",
        "codes/audio",
    ):
        (root / sub).mkdir(parents=True, exist_ok=True)

    # Raw image (PNG) for online trainable codec.
    try:
        from PIL import Image
        import numpy as np

        arr = (np.random.rand(args.image_size, args.image_size, 3) * 255).astype("uint8")
        # Make a simple red square so content is non-trivial.
        arr[16:48, 16:48] = [220, 40, 40]
        Image.fromarray(arr).save(root / "raw/image/img001.png")
    except ImportError:
        # Fallback: save as .pt pixels if Pillow missing.
        torch.save(
            torch.rand(3, args.image_size, args.image_size) * 2 - 1,
            root / "raw/image/img001.pt",
        )

    # Raw audio frames (mel-like) for online audio codec.
    torch.save(
        {"frames": torch.randn(16, 80)},
        root / "raw/audio/aud001.pt",
    )

    # Offline fallback features/codes (optional path).
    torch.save(torch.randn(8, args.hidden), root / "features/image/img001.pt")
    torch.save(torch.randn(6, args.hidden), root / "features/audio/aud001.pt")
    torch.save(
        {"features": torch.randn(4, 4, args.hidden), "frame_ids": torch.arange(16) // 4},
        root / "features/video/vid001.pt",
    )
    torch.save(torch.randint(0, 32, (8,)), root / "codes/image/img_gen001.pt")
    torch.save(torch.randint(0, 24, (6,)), root / "codes/audio/aud_gen001.pt")

    rows_text = [
        {
            "id": "t1",
            "text": "LingModel unified text stream for language and agents.",
            "modality": "text",
        },
        {
            "id": "t2",
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi there"},
            ],
            "modality": "text",
        },
    ]
    rows_understand = [
        {
            "id": "i1",
            "text": (
                "<|user|>what is in the image<|end_turn|>"
                "<|assistant|><|image_start|><|image_end|> a red square<|end_turn|>"
            ),
            "modality": "image",
            "image_path": "raw/image/img001.png",
        },
        {
            "id": "i2",
            "text": (
                "<|user|>compare these<|end_turn|>"
                "<|assistant|><|image_start|><|image_end|> then "
                "<|image_start|><|image_end|> both red<|end_turn|>"
            ),
            "modality": "image",
            "image_paths": ["raw/image/img001.png", "raw/image/img001.png"],
        },
        {
            "id": "a1",
            "text": (
                "<|user|>transcribe this<|end_turn|>"
                "<|assistant|><|audio_start|><|audio_end|> hello world<|end_turn|>"
            ),
            "modality": "audio",
            "audio_path": "raw/audio/aud001.pt",
        },
    ]
    rows_gen = [
        {
            "id": "g1",
            "text": (
                "<|user|>draw a cat<|end_turn|>"
                "<|assistant|><|image_gen_start|><|image_gen_end|><|end_turn|>"
            ),
            "modality": "image",
            "image_gen_path": "raw/image/img001.png",
            "weight": 1.0,
        },
        {
            "id": "g2",
            "text": (
                "<|user|>say hi<|end_turn|>"
                "<|assistant|><|audio_gen_start|><|audio_gen_end|><|end_turn|>"
            ),
            "modality": "audio",
            "audio_gen_path": "raw/audio/aud001.pt",
            "weight": 1.0,
        },
    ]
    rows_other = [
        {
            "id": "v1",
            "text": (
                "<|user|>describe the clip<|end_turn|>"
                "<|assistant|><|video_start|><|video_end|> a person waving<|end_turn|>"
            ),
            "modality": "video",
            "video_feature": "features/video/vid001.pt",
        },
    ]

    def _write(name: str, rows: list) -> None:
        path = root / "manifests" / name
        path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    _write("text.jsonl", rows_text)
    _write("understand.jsonl", rows_understand)
    _write("gen.jsonl", rows_gen)
    _write("other.jsonl", rows_other)
    # Combined train.jsonl for tokenizer / simple scripts.
    all_rows = rows_text + rows_understand + rows_gen + rows_other
    _write("train.jsonl", all_rows)

    (root / "mixture.json").write_text(
        json.dumps(
            {
                "mixture": [
                    {"path": "manifests/text.jsonl", "weight": 1.0},
                    {"path": "manifests/understand.jsonl", "weight": 1.5},
                    {"path": "manifests/gen.jsonl", "weight": 2.5},
                    {"path": "manifests/other.jsonl", "weight": 1.0},
                ],
                "notes": "Upweight gen so flow losses appear often; tune vs loss_text scale.",
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote multimodal sample data under {root}")
    print("end-to-end: image_path/audio_path preferred; features/* is fallback")
    print("mixture upweights gen.jsonl (2.5); multi-image sample in understand.jsonl")
    print("see docs/data-layout.md for the canonical schema")


if __name__ == "__main__":
    main()
