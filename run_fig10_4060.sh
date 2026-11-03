#!/usr/bin/env bash
# Fig. 10-style delay sweep for the discovered RTX 4060 Laptop GPU setup.
# This is separate from run_fig10.sh, which retains the original artifact
# parameters and output paths.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export HAMMER_ROOT="$ROOT"
OUT_DIR="$ROOT/results/fig10_4060_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$ROOT/results"
mkdir "$OUT_DIR"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is required; run this script inside the CUDA/WSL environment." >&2
  exit 1
fi

nvidia-smi -q > "$OUT_DIR/gpu-info.txt"
printf 'Output directory: %s\n' "$OUT_DIR"

# Include the Fig. 10 multi-warp scaling series (one thread per warp), plus
# the multi-thread-per-warp configurations. Each uses one aggressor row per
# active worker, matching the original sweep's geometry.
CONFIG_RUNNER="$ROOT/data_scripts/fig10_4060/run_delay_4060_config.sh"
bash "$CONFIG_RUNNER" 8w_1t 8 1 "$OUT_DIR"
sleep 3
bash "$CONFIG_RUNNER" 12w_1t 12 1 "$OUT_DIR"
sleep 3
bash "$CONFIG_RUNNER" 16w_1t 16 1 "$OUT_DIR"
sleep 3
bash "$CONFIG_RUNNER" 24w_1t 24 1 "$OUT_DIR"
sleep 3
bash "$CONFIG_RUNNER" 12w_2t 12 2 "$OUT_DIR"
sleep 3
bash "$CONFIG_RUNNER" 8w_3t 8 3 "$OUT_DIR"
sleep 3
bash "$CONFIG_RUNNER" 6w_4t 6 4 "$OUT_DIR"

MPLBACKEND=Agg python3 "$ROOT/plot_scripts/plot_fig10_4060.py" "$OUT_DIR"
echo "Done. Raw data and plot are in: $OUT_DIR"
