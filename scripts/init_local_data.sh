#!/usr/bin/env bash
# Create ../ling-data next to the ling repo (sibling of Sage/ and ling/).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_ROOT="$(cd "$ROOT/.." && pwd)/ling-data"

mkdir -p \
  "$DATA_ROOT/tier0/manifests" \
  "$DATA_ROOT/tier0/raw/image" \
  "$DATA_ROOT/tier0/raw/audio" \
  "$DATA_ROOT/tier0/features/image" \
  "$DATA_ROOT/tier0/features/audio" \
  "$DATA_ROOT/tier0/codes/image" \
  "$DATA_ROOT/tier0/codes/audio" \
  "$DATA_ROOT/tier1/manifests" \
  "$DATA_ROOT/tokenizer" \
  "$DATA_ROOT/outputs"

if [[ ! -f "$DATA_ROOT/.env" ]]; then
  cp "$ROOT/configs/local/paths.example.env" "$DATA_ROOT/.env"
  echo "Created $DATA_ROOT/.env"
fi

if [[ ! -f "$DATA_ROOT/tier0/mixture.json" ]]; then
  cat >"$DATA_ROOT/tier0/mixture.json" <<'EOF'
{
  "mixture": [
    {"path": "manifests/text.jsonl", "weight": 0.55},
    {"path": "manifests/understand.jsonl", "weight": 0.25},
    {"path": "manifests/gen.jsonl", "weight": 0.20}
  ]
}
EOF
  echo "Created $DATA_ROOT/tier0/mixture.json"
fi

cat <<EOF

ling-data ready at: $DATA_ROOT
(sibling of ling repo at: $ROOT)

Suggested layout:
  $(dirname "$ROOT")/
    Sage/
    ling/          <- this repo
    ling-data/     <- downloads & outputs

Next: place datasets under tier0/ or tier1/, then train with:
  --data-root ../ling-data/tier0
  --output-dir ../ling-data/outputs/your-run

See docs/local-workspace.md
EOF
