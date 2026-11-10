#!/bin/bash
set -euo pipefail

export HAMMER_ROOT="${HAMMER_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"

# RTX 4060 Laptop GPU adaptation of run_fig5_6.sh (NUMA-effect-elimination
# histograms). See README.md for context. Differences from the original:
#   - 6 GiB allocation, 1 GiB default scan (fits the 4060's 8 GiB).
#   - Generates its own results/fig5_6_4060/CONF_SET_0.txt instead of
#     assuming results/row_sets/CONF_SET_0.txt exists.
#   - Saves pair and self latencies in the same classification scan.
#   - Figure 5b uses the classifier's baseline and self-timing tolerance;
#     Figure 6 marks the measured modal self-access latency.

if ! python3 -c 'import matplotlib.pyplot; import numpy'; then
    echo "[ERROR] python3 needs matplotlib and numpy. Activate your plotting environment before running this script." >&2
    exit 1
fi

mkdir -p "$HAMMER_ROOT/results/fig5_6_4060"

echo ""
echo "-------------------------------------------"
echo ""
echo "[INFO] Starting Experiments for Figure 5 and 6 (RTX 4060)"

cmake --build "$HAMMER_ROOT/src/out/build" --target conf_set
bash "$HAMMER_ROOT/data_scripts/fig5_6_4060/execute_fig5_6_4060.sh"

echo "[INFO] Generating Figure 5"
python3 "$HAMMER_ROOT/plot_scripts/plot_fig5a_4060.py"
python3 "$HAMMER_ROOT/plot_scripts/plot_fig5b_4060.py"

echo "[INFO] Generating Figure 6"
python3 "$HAMMER_ROOT/plot_scripts/plot_fig6_4060.py"

echo "[INFO] Done. Figure 5a, 5b, and 6 is stored in 'results/fig5_6_4060/' as 'fig*.pdf'"
