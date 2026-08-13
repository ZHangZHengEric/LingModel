#!/usr/bin/env python
"""Initialize a LingModel checkpoint from a JSON config."""

from __future__ import annotations

import argparse

from ling_model.configuration_ling import LingConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    try:
        from ling_model.modeling_ling import LingForCausalLM
    except ImportError as exc:
        raise SystemExit("Install torch and transformers to initialize model weights.") from exc

    config = LingConfig.from_json_file(args.config)
    model = LingForCausalLM(config)
    model.save_pretrained(args.output_dir)
    config.save_pretrained(args.output_dir)
    print(f"initialized LingModel at {args.output_dir}")


if __name__ == "__main__":
    main()

