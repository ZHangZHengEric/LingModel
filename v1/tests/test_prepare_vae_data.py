from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).parents[1]


def test_prepare_vae_data_filters_and_deduplicates(tmp_path: Path):
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (64, 64), color="red").save(images / "good.png")
    (images / "duplicate.png").write_bytes((images / "good.png").read_bytes())
    Image.new("RGB", (8, 8), color="blue").save(images / "small.png")
    (images / "broken.jpg").write_bytes(b"not an image")
    manifest = tmp_path / "vae.jsonl"

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/prepare_vae_data.py"),
            "--image-dir", str(images),
            "--data-root", str(tmp_path),
            "--output", str(manifest),
            "--min-side", "32",
            "--min-pixels", "1024",
            "--validation-ratio", "0",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    report = json.loads(completed.stdout)
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert report["records"] == 1
    assert report["skipped"] == {
        "corrupt": 1,
        "too_small": 1,
        "extreme_aspect": 0,
        "duplicate": 1,
    }
    assert records[0]["task"] == "reconstruction"
    assert records[0]["target_image"]["path"].startswith("images/")
