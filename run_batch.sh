#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")" && pwd)"
cd "$project_dir"
make
mkdir -p artifacts/batch-metal

./build/reaction_diffusion --backend gpu --input-dir data/inputs \
  --min-inputs 20 --steps 300 --sample-every 100 --preset stripes \
  --output artifacts/batch-metal --verify \
  | tee artifacts/batch-metal/run.log
