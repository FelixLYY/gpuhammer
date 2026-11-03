#!/usr/bin/env bash
# Repeat the two-bank interference control on fresh allocations (priority 1).
# NOT run by the assistant: each allocation is 5 GiB and takes ~11 minutes.
#
# Measures, per allocation (separate process => fresh cudaMalloc):
#   idle / samebank / diffbank / samerow cluster rates, probe-latency
#   distribution, bootstrap CIs over trials, and the row-group size histogram
#   (layout.txt "mapping" lines; credible rows are groups of exactly 8 offsets).
# Reproducibility = the same samebank >> diffbank ~ idle pattern in every
# allocation. Results are latency observations only, not evidence of
# REF/RFM, and access counts are requests, not DRAM activations.
#
# Usage: bash util/run_bank_control_repeats.sh [N_ALLOCATIONS=4] [TRIALS=10]
set -eo pipefail
cd "$(dirname "$0")/.."
N="${1:-4}"
TRIALS="${2:-10}"
BIN=src/out/build/interference_bank_control
SESSION="results/bank_control_repeats_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$SESSION"

cmake --build src/out/build --target interference_bank_control -j4

for i in $(seq 1 "$N"); do
  OUT="$SESSION/alloc${i}"
  echo "===== allocation $i/$N $(date) =====" | tee -a "$SESSION/session.log"
  printf 'clock snapshot: before alloc%d at %s\n' "$i" "$(date --iso-8601=seconds)" \
    | tee -a "$SESSION/session.log"
  nvidia-smi --query-gpu=clocks.sm,clocks.mem,pstate,temperature.gpu,power.draw \
    --format=csv >> "$SESSION/clocks_before_alloc${i}.csv"
  $BIN 5368709120 134217728 15 256 24 4194304 "$OUT" "$TRIALS" \
    2>&1 | tee "$SESSION/alloc${i}.log" || echo "allocation $i failed" | tee -a "$SESSION/session.log"
  printf 'clock snapshot: after alloc%d at %s\n' "$i" "$(date --iso-8601=seconds)" \
    | tee -a "$SESSION/session.log"
  nvidia-smi --query-gpu=clocks.sm,clocks.mem,pstate,temperature.gpu,power.draw \
    --format=csv >> "$SESSION/clocks_after_alloc${i}.csv"
  if [[ -d "$OUT/samples" ]]; then
    python3 util/analyze_bank_control.py "$OUT" | tee "$OUT/summary.txt"
    python3 util/analyze_bank_control_dist.py "$OUT" --plot | tee "$OUT/dist.txt"
  fi
done
python3 util/analyze_bank_control_repeats.py "$SESSION" \
  --expected-allocations "$N" --expected-trials "$TRIALS" \
  | tee "$SESSION/repeats.txt"
echo "done: $SESSION"
