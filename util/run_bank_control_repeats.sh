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
# Usage: bash util/run_bank_control_repeats.sh [N_ALLOCATIONS=4] [TRIALS=12] [NUM_AGG=24]
set -eo pipefail
cd "$(dirname "$0")/.."
N="${1:-4}"
TRIALS="${2:-12}"
NUM_AGG="${3:-24}"
if ! [[ "$N" =~ ^[1-9][0-9]*$ && "$TRIALS" =~ ^[1-9][0-9]*$ \
    && "$NUM_AGG" =~ ^[1-9][0-9]*$ ]]; then
  echo "N_ALLOCATIONS, TRIALS, and NUM_AGG must be positive integers" >&2
  exit 2
fi
BIN=src/out/build/interference_bank_control
if ! python3 -c 'import numpy; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; fig = plt.figure(); fig.canvas.draw(); plt.close(fig)'; then
  echo "analysis preflight failed; activate rmm_dev or install matplotlib and numpy in the Python environment used by this runner; no build or GPU allocations were started" >&2
  exit 1
fi
SESSION="results/bank_control_repeats_na${NUM_AGG}_$(date +%Y%m%d_%H%M%S)"
mkdir -p results
if ! mkdir "$SESSION"; then
  echo "refusing to reuse existing results directory: $SESSION" >&2
  exit 1
fi

if ! cmake --build src/out/build --target interference_bank_control -j4 \
    2>&1 | tee "$SESSION/build.log"; then
  echo "build failed; no GPU allocations were started" \
    | tee -a "$SESSION/session.log"
  exit 1
fi

echo "num_agg=$NUM_AGG" | tee -a "$SESSION/session.log"
if (( TRIALS % 4 != 0 )); then
  echo "WARNING: trials=$TRIALS leaves the four-sequence condition-order counterbalance incomplete; use a multiple of 4 for balanced blocks" \
    | tee -a "$SESSION/session.log"
fi
failed=0
for i in $(seq 1 "$N"); do
  OUT="$SESSION/alloc${i}"
  echo "===== allocation $i/$N $(date) =====" | tee -a "$SESSION/session.log"
  printf 'clock snapshot: before alloc%d at %s\n' "$i" "$(date --iso-8601=seconds)" \
    | tee -a "$SESSION/session.log"
  if ! nvidia-smi --query-gpu=clocks.sm,clocks.mem,pstate,temperature.gpu,power.draw \
      --format=csv >> "$SESSION/clocks_before_alloc${i}.csv"; then
    echo "allocation $i before-run clock snapshot failed" \
      | tee -a "$SESSION/session.log"
    failed=1
  fi
  $BIN 5368709120 134217728 15 256 24 4194304 "$OUT" "$TRIALS" \
    20000 8 "$NUM_AGG" \
    2>&1 | tee "$SESSION/alloc${i}.log" || {
      echo "allocation $i failed" | tee -a "$SESSION/session.log"
      failed=1
    }
  printf 'clock snapshot: after alloc%d at %s\n' "$i" "$(date --iso-8601=seconds)" \
    | tee -a "$SESSION/session.log"
  if ! nvidia-smi --query-gpu=clocks.sm,clocks.mem,pstate,temperature.gpu,power.draw \
      --format=csv >> "$SESSION/clocks_after_alloc${i}.csv"; then
    echo "allocation $i after-run clock snapshot failed" \
      | tee -a "$SESSION/session.log"
    failed=1
  fi
  shopt -s nullglob
  for condition in idle samebank diffbank samerow; do
    samples=( "$OUT/samples/${condition}_"*.csv )
    if (( ${#samples[@]} < TRIALS )); then
      echo "allocation $i has ${#samples[@]}/$TRIALS $condition trials" \
        | tee -a "$SESSION/session.log"
      failed=1
    fi
  done
  shopt -u nullglob
  if compgen -G "$OUT/samples/idle_*.csv" > /dev/null; then
    if ! python3 util/analyze_bank_control.py "$OUT" \
        | tee "$OUT/summary.txt"; then
      echo "allocation $i cluster analysis failed" | tee -a "$SESSION/session.log"
      failed=1
    fi
    if ! python3 util/analyze_bank_control_dist.py "$OUT" --plot \
        | tee "$OUT/dist.txt"; then
      echo "allocation $i distribution analysis failed" \
        | tee -a "$SESSION/session.log"
      failed=1
    fi
  else
    echo "allocation $i has no idle sample files; skipping analyses" \
      | tee -a "$SESSION/session.log"
    failed=1
  fi
done
if ! python3 util/analyze_bank_control_repeats.py "$SESSION" \
    --expected-allocations "$N" --expected-trials "$TRIALS" \
    --require-order-manifest \
    | tee "$SESSION/repeats.txt"; then
  echo "repeat summary analysis failed" | tee -a "$SESSION/session.log"
  failed=1
fi
echo "done: $SESSION"
if (( failed )); then
  echo "one or more allocations failed; see session.log and allocation logs" >&2
  exit 1
fi
