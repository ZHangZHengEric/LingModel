"""Build a deterministic, filtered Stage-1 manifest from image directories."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _split(digest: str, validation_ratio: float, test_ratio: float) -> str:
    value = int(digest[:16], 16) / float(16**16)
    if value < test_ratio:
        return "test"
    if value < test_ratio + validation_ratio:
        return "validation"
    return "train"


def _manifest_path(path: Path, data_root: Path) -> str:
    try:
        return path.resolve().relative_to(data_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Scan image folders and create a Stage-1 VAE JSONL manifest"
    )
    result.add_argument("--image-dir", action="append", required=True,
                        help="Image directory; repeat for multiple sources")
    result.add_argument("--data-root", required=True,
                        help="Root used to make manifest image paths relative")
    result.add_argument("--output", required=True)
    result.add_argument("--validation-ratio", type=float, default=0.01)
    result.add_argument("--test-ratio", type=float, default=0.0)
    result.add_argument("--min-side", type=int, default=1,
                        help="Optional quality filter; default keeps every positive image size")
    result.add_argument("--min-pixels", type=int, default=1,
                        help="Optional quality filter; default keeps every positive image size")
    result.add_argument("--max-aspect-ratio", type=float, default=0.0,
                        help="Optional filter; 0 keeps every aspect ratio")
    result.add_argument("--no-sha256-in-manifest", action="store_true")
    return result


def main() -> None:
    args = parser().parse_args()
    if not 0 <= args.validation_ratio < 1 or not 0 <= args.test_ratio < 1:
        raise ValueError("validation/test ratios must be in [0, 1)")
    if args.validation_ratio + args.test_ratio >= 1:
        raise ValueError("validation_ratio + test_ratio must be less than 1")
    if args.min_side < 1 or args.min_pixels < 1 or args.max_aspect_ratio < 0:
        raise ValueError("min filters must be positive and max_aspect_ratio cannot be negative")
    if 0 < args.max_aspect_ratio < 1:
        raise ValueError("max_aspect_ratio must be 0 (disabled) or >= 1")

    data_root = Path(args.data_root)
    candidates: set[Path] = set()
    for raw_directory in args.image_dir:
        directory = Path(raw_directory)
        if not directory.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {directory}")
        candidates.update(
            path for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

    records: list[dict[str, object]] = []
    seen_digests: set[str] = set()
    skipped = {"corrupt": 0, "too_small": 0, "extreme_aspect": 0, "duplicate": 0}
    split_counts = {"train": 0, "validation": 0, "test": 0}
    for path in sorted(candidates, key=lambda item: str(item.resolve())):
        try:
            with Image.open(path) as raw_image:
                image = ImageOps.exif_transpose(raw_image)
                width, height = image.size
                image.verify()
        except (OSError, ValueError, UnidentifiedImageError):
            skipped["corrupt"] += 1
            continue
        if min(width, height) < args.min_side or width * height < args.min_pixels:
            skipped["too_small"] += 1
            continue
        if args.max_aspect_ratio and max(width / height, height / width) > args.max_aspect_ratio:
            skipped["extreme_aspect"] += 1
            continue
        digest = _digest(path)
        if digest in seen_digests:
            skipped["duplicate"] += 1
            continue
        seen_digests.add(digest)
        split = _split(digest, args.validation_ratio, args.test_ratio)
        split_counts[split] += 1
        target: dict[str, object] = {
            "path": _manifest_path(path, data_root),
            "role": "reconstruction",
        }
        if not args.no_sha256_in_manifest:
            target["sha256"] = digest
        records.append(
            {
                "schema_version": 1,
                "id": f"vae-{digest[:24]}",
                "task": "reconstruction",
                "split": split,
                "target_image": target,
                "width": width,
                "height": height,
                "metadata": {"source": str(path.parent), "original_suffix": path.suffix.lower()},
            }
        )

    if not records:
        raise ValueError("No usable images remained after filtering")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(output), "records": len(records),
                      "splits": split_counts, "skipped": skipped}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
