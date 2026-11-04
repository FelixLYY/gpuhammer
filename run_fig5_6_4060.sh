#!/bin/bash
# RTX 4060 Laptop GPU adaptation of run_fig5_6.sh (NUMA-effect-elimination
# histograms). See README.md for context. Differences from the original:
#   - 6 GiB allocation/scan range instead of 47 GiB (fits the 4060's 8 GiB).
#   - Generates its own results/fig5_6_4060/CONF_SET_0.txt instead of
#     assuming results/row_sets/CONF_SET_0.txt exists.
#   - plot_fig5b_4060.py and plot_fig6_4060.py auto-detect the self-access
#     reference latency from this card's own BASE_TIMING.txt instead of
#     reusing the A6000's hardcoded 320 ns constant.

mkdir -p $HAMMER_ROOT/results/fig5_6_4060

echo ""
echo "-------------------------------------------"
echo ""
echo "[INFO] Starting Experiments for Figure 5 and 6 (RTX 4060)"

bash $HAMMER_ROOT/data_scripts/fig5_6_4060/execute_fig5_6_4060.sh

echo "[INFO] Generating Figure 5"
python3 $HAMMER_ROOT/plot_scripts/plot_fig5a_4060.py
python3 $HAMMER_ROOT/plot_scripts/plot_fig5b_4060.py

echo "[INFO] Generating Figure 6"
python3 $HAMMER_ROOT/plot_scripts/plot_fig6_4060.py

echo "[INFO] Done. Figure 5a, 5b, and 6 is stored in 'results/fig5_6_4060/' as 'fig*.pdf'"
