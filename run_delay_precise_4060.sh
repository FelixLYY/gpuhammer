#!/usr/bin/env bash
# Precise per-round timing (globaltimer + clock64, repeated launches).
# Usage: run_delay_precise_4060.sh [WARPS=8] [THREADS=1] [REPEATS=5] [MAX_DELAY=65] [PERIOD=1]
# PERIOD=0 times the addition loop alone (no memory access) as a calibration.
set -euo pipefail
WARPS="${1:-8}"; THREADS="${2:-1}"; REPEATS="${3:-5}"
MAX_DELAY="${4:-65}"; PERIOD="${5:-1}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BIN="$ROOT/src/out/build/sync_delay_precise"
ROW_SET="$ROOT/results/row_sets/ROW_SET_0.txt"
OUT="${OUT_DIR:-$ROOT/results/delay_precise_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
CSV="$OUT/delay_${WARPS}w_${THREADS}t_p${PERIOD}.csv"
nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv > "$OUT/nvidia_smi_before.csv" || true
MEM_SIZE="${MEM_SIZE:-6442450944}"   # 6 GiB; override with MEM_SIZE=<bytes>
"$BIN" "$ROW_SET" "$((WARPS * THREADS - 1))" 256 10000 2000 "$MEM_SIZE" "$CSV" \
  "$WARPS" "$THREADS" "$PERIOD" 0 "$MAX_DELAY" 4072 "$REPEATS" > "$OUT/run.log" 2>&1
nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv > "$OUT/nvidia_smi_after.csv" || true
python3 "$ROOT/util/analyze_delay_precise.py" "$CSV" --plot "$OUT/delay_precise.png" | tee "$OUT/summary.txt"
echo "Results in $OUT"
