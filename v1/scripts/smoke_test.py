#!/usr/bin/env python3
"""Run a deterministic end-to-end V1 smoke test in a temporary directory."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path


def run(*args: str) -> None:
    subprocess.run(args, check=True)


def main() -> None:
    root = Path(__file__).parents[1]
    with tempfile.TemporaryDirectory(prefix="ling-v1-smoke-") as temporary:
        work = Path(temporary)
        data = work / "data"
        run(sys.executable, str(root / "scripts/create_smoke_data.py"), "--output", str(data))
        common = [
            "--config", str(root / "configs/model/tiny_test.json"),
            "--manifest", str(data / "manifest.jsonl"), "--data-root", str(data),
        ]
        vae, base, sft = work / "vae", work / "base", work / "sft"
        train = [sys.executable, "-m", "ling_v1.cli.train"]
        generate = [sys.executable, "-m", "ling_v1.cli.generate"]
        run(*train, *common, "--stage", "vae", "--output-dir", str(vae), "--max-steps", "2")
        run(*train, *common, "--stage", "base", "--output-dir", str(base),
            "--max-steps", "2", "--vae-pretrained", str(vae / "final-model"))
        run(*train, *common, "--stage", "sft", "--output-dir", str(sft),
            "--max-steps", "2", "--vae-pretrained", str(vae / "final-model"),
            "--init-from", str(base / "final-model"))
        run(*generate, "--model", str(sft / "final-model"), "--prompt", "edit",
            "--input-image", str(data / "images/0.png"), "--seed", "7",
            "--output", str(work / "result.png"))
        if not (work / "result.png").is_file():
            raise RuntimeError("Smoke inference produced no image")


if __name__ == "__main__":
    main()
