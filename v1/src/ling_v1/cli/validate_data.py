from __future__ import annotations

import argparse
import json

from ..data import validate_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate LingModel V1 JSONL data")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--no-verify-files", action="store_true")
    args = parser.parse_args()
    report = validate_manifest(
        args.manifest, args.data_root, verify_files=not args.no_verify_files
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
