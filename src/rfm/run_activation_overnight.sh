#!/usr/bin/env bash
# Overnight driver for run_activation.py.
#
# 1. Builds the RFM binaries (flags from the Makefile) and smoke-tests
#    RFM_activation on the GPU, because that kernel has had little real use.
# 2. Cycles through a matrix of configurations until the time budget runs out.
#    Every configuration is a full run_activation.py run (sweep -> sub-bank rows
#    -> activation burst -> plots) in its own directory, so a failed or empty
#    configuration never stops the others.
# 3. Summarizes everything with summarize_overnight.py.
#
# The matrix varies the knobs that earlier runs suggested matter:
#   LOADS_LIST   secondary loads per sweep run
#   PAUSES       idle gap between sweep runs (ms); run_rfm.py leaves ~100-300 ms
#   TS_MODES     0 = default kernel, 1 = --log-timestamps (records SM IDs; uses a
#                different kernel variant, so compare both)
#   PRIMARIES    primary addresses (each run is a fresh allocation, so placement
#                differs between rounds; repeating rounds measures reproducibility)
#
# Usage (from src/rfm, CUDA environment active):
#   ./run_activation_overnight.sh
#   BUDGET_HOURS=10 PRIMARIES="1 0 7" SECONDARY_END=300 ./run_activation_overnight.sh
#   SKIP_BUILD=1 RESULT_DIR=/tmp/rfm_night ./run_activation_overnight.sh
#
# Rough cost: with 1,000,000 loads a sweep run takes ~0.2 s plus the pause, so
# (SECONDARY_END-SECONDARY_START+1) * SWEEP_REPEATS * ~0.3 s per configuration.
set -uo pipefail
cd "$(dirname "$0")"

BUDGET_HOURS="${BUDGET_HOURS:-8}"
PRIMARIES="${PRIMARIES:-1 0}"
LOADS_LIST="${LOADS_LIST:-100000 1000000}"
PAUSES="${PAUSES:-0 200}"
TS_MODES="${TS_MODES:-0 1}"
SECONDARY_START="${SECONDARY_START:-2}"
SECONDARY_END="${SECONDARY_END:-200}"
SWEEP_REPEATS="${SWEEP_REPEATS:-10}"
TIME_ELEMENTS="${TIME_ELEMENTS:-1000}"
MIN_SPIKES="${MIN_SPIKES:-10}"
ACTIVATION_REPEATS="${ACTIVATION_REPEATS:-20}"
CONFIG_TIMEOUT_MIN="${CONFIG_TIMEOUT_MIN:-120}"
MAX_ROUNDS="${MAX_ROUNDS:-0}"            # 0 = keep cycling until the budget ends
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
HOST_CXX="${HOST_CXX:-/usr/bin/g++}"
PYTHON="${PYTHON:-python3}"
SWEEP_EXECUTABLE="${SWEEP_EXECUTABLE:-$PWD/RFM_leakage_sweep}"
ACTIVATION_EXECUTABLE="${ACTIVATION_EXECUTABLE:-$PWD/RFM_activation}"
SKIP_BUILD="${SKIP_BUILD:-0}"
OUT="${RESULT_DIR:-$PWD/rfm_overnight_results/$(date +%Y%m%d_%H%M%S)}"

mkdir -p "$OUT"
echo "Started: $(date)  budget=${BUDGET_HOURS}h  output=$OUT"
echo "Matrix: primaries=[$PRIMARIES] loads=[$LOADS_LIST] pauses=[$PAUSES] ts=[$TS_MODES]" \
     "secondaries=${SECONDARY_START}-${SECONDARY_END} repeats=$SWEEP_REPEATS min_spikes=$MIN_SPIKES"

if ! "$PYTHON" -c "import matplotlib" 2>/dev/null; then
  echo "matplotlib is not available for $PYTHON; activate the right environment." >&2
  exit 1
fi

if [[ "$SKIP_BUILD" != "1" ]]; then
  echo "== Building"
  if ! make -B NVCC="$NVCC" HOST_CXX="$HOST_CXX" 2>&1 | tee "$OUT/build.log"; then
    echo "Build failed; see $OUT/build.log" >&2
    exit 1
  fi
fi

# RFM_activation has never been validated on real hardware by these scripts:
# fail fast here rather than discover it at hour 7. The rows are arbitrary; this
# only checks that the cooperative launch works and produces a CSV.
echo "== Smoke test"
if ! "$PYTHON" run_activation.py --subbank-rows 3,4,5,6 --activations 1,2,4 \
      --sweep-executable "$SWEEP_EXECUTABLE" --activation-executable "$ACTIVATION_EXECUTABLE" \
      --activation-repeats 2 --output-dir "$OUT/smoke" > "$OUT/smoke.log" 2>&1; then
  echo "Smoke test failed; see $OUT/smoke.log (and $OUT/smoke/activation_stderr.txt)" >&2
  tail -n 20 "$OUT/smoke.log" >&2
  exit 1
fi
echo "Smoke test passed"

deadline=$(( $(date +%s) + $(awk "BEGIN{printf \"%d\", $BUDGET_HOURS*3600}") ))
echo -e "config\texit_code\tstarted\tseconds" > "$OUT/configs.tsv"

round=0
configs_run=0
while :; do
  round=$(( round + 1 ))
  if (( MAX_ROUNDS > 0 && round > MAX_ROUNDS )); then break; fi
  for primary in $PRIMARIES; do
    for loads in $LOADS_LIST; do
      for pause in $PAUSES; do
        for ts in $TS_MODES; do
          now=$(date +%s)
          remaining=$(( deadline - now ))
          if (( remaining <= 60 )); then break 5; fi
          limit=$(( CONFIG_TIMEOUT_MIN * 60 ))
          (( remaining < limit )) && limit=$remaining

          name="r${round}_p${primary}_L${loads}_pause${pause}_ts${ts}"
          args=(--primary "$primary" --secondary-start "$SECONDARY_START"
                --secondary-end "$SECONDARY_END" --sweep-repeats "$SWEEP_REPEATS"
                --sweep-loads "$loads" --time-elements "$TIME_ELEMENTS"
                --sweep-executable "$SWEEP_EXECUTABLE"
                --activation-executable "$ACTIVATION_EXECUTABLE"
                --min-spikes "$MIN_SPIKES" --activation-repeats "$ACTIVATION_REPEATS"
                --output-dir "$OUT/$name")
          (( pause > 0 )) && args+=(--sweep-pause-ms "$pause")
          (( ts == 1 )) && args+=(--log-timestamps)

          echo "===== $name  $(date)  (remaining $(( remaining / 60 )) min)"
          # timeout signals the whole process group, so the sweep child stops too.
          timeout -k 30 "$limit" "$PYTHON" run_activation.py "${args[@]}" \
            > "$OUT/$name.log" 2>&1
          code=$?
          echo -e "$name\t$code\t$(date -d @"$now" +%H:%M:%S)\t$(( $(date +%s) - now ))" \
            >> "$OUT/configs.tsv"
          configs_run=$(( configs_run + 1 ))
          echo "  exit=$code (2 = no sub-bank rows found); log tail:"
          tail -n 3 "$OUT/$name.log" | sed 's/^/    /'
        done
      done
    done
  done
done

echo "== Finished $configs_run configuration(s) at $(date)"
"$PYTHON" summarize_overnight.py "$OUT" | tee "$OUT/overall_summary.txt"
echo "Results: $OUT"
