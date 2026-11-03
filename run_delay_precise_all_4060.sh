#!/usr/bin/env bash
# Precise delay sweep (globaltimer + clock64, repeated launches) for every
# warp x thread combination used in the 4060 Fig. 10 sweep, into ONE timestamped
# directory. Usage: run_delay_precise_all_4060.sh [REPEATS=5] [MAX_DELAY=65] [PERIOD=1]
set -euo pipefail
REPEATS="${1:-5}"; MAX_DELAY="${2:-65}"; PERIOD="${3:-1}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OUT_DIR="$ROOT/results/delay_precise_all_p${PERIOD}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT_DIR"

# warps threads_per_warp
CONFIGS=("8 1" "12 1" "16 1" "24 1" "12 2" "8 3" "6 4")
CSVS=()
for cfg in "${CONFIGS[@]}"; do
  read -r W T <<< "$cfg"
  echo "=== ${W} warps x ${T} threads ==="
  SUB="$OUT_DIR/${W}w_${T}t"
  OUT_DIR="$SUB" bash "$ROOT/run_delay_precise_4060.sh" "$W" "$T" "$REPEATS" "$MAX_DELAY" "$PERIOD" > "$OUT_DIR/${W}w_${T}t.out" 2>&1
  CSVS+=("$SUB/delay_${W}w_${T}t_p${PERIOD}.csv")
  tail -2 "$OUT_DIR/${W}w_${T}t.out"
done

python3 "$ROOT/util/analyze_delay_precise.py" "${CSVS[@]}" --plot "$OUT_DIR/delay_precise_all.png" \
  | tee "$OUT_DIR/summary_all.txt" | tail -3
echo "All results in $OUT_DIR"
