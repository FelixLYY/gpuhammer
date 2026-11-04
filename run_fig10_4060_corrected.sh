#!/usr/bin/env bash
# Clock-corrected RTX 4060 delay sweep: same sweep and kernel as
# run_fig10_4060.sh, but cycles are converted to ns with the SM clock measured
# under this load (about 2.64 GHz with %globaltimer in sync_delay_precise)
# instead of the 1.89 GHz maximum boost clock the driver reports.
# Usage: run_fig10_4060_corrected.sh [CLOCK_GHZ=2.64]
# The runtime clock still varies (2.62-2.64 GHz seen), so values are good to ~1%.
set -euo pipefail

CLOCK_GHZ="${1:-2.64}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export HAMMER_ROOT="$ROOT"
export GPUHAMMER_CLOCK_HZ="$(python3 -c "print(int(float('$CLOCK_GHZ')*1e9))")"
OUT_DIR="$ROOT/results/fig10_4060_corrected_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$ROOT/results"
mkdir "$OUT_DIR"

command -v nvidia-smi >/dev/null 2>&1 || { echo "nvidia-smi required (run in CUDA/WSL)." >&2; exit 1; }
nvidia-smi -q > "$OUT_DIR/gpu-info.txt"
echo "$CLOCK_GHZ" > "$OUT_DIR/clock_ghz_used.txt"
printf 'Output directory: %s\nClock used: %s GHz\n' "$OUT_DIR" "$CLOCK_GHZ"

CONFIG_RUNNER="$ROOT/data_scripts/fig10_4060/run_delay_4060_config.sh"
for cfg in "8w_1t 8 1" "12w_1t 12 1" "16w_1t 16 1" "24w_1t 24 1" \
           "12w_2t 12 2" "8w_3t 8 3" "6w_4t 6 4"; do
  read -r LABEL W T <<< "$cfg"
  bash "$CONFIG_RUNNER" "$LABEL" "$W" "$T" "$OUT_DIR"
  sleep 3
done

MPLBACKEND=Agg python3 "$ROOT/plot_scripts/plot_fig10_4060.py" "$OUT_DIR" "$CLOCK_GHZ"
echo "Done. Raw data and plots are in: $OUT_DIR"
