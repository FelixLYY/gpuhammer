#!/usr/bin/env bash
# Run one Fig. 10 delay sweep using the RTX 4060 Laptop GPU discovery setup.
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "Usage: $0 <label> <warps> <threads_per_warp> <output_dir>" >&2
  exit 2
fi

LABEL="$1"
WARPS="$2"
THREADS="$3"
OUT_DIR="$4"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN="$ROOT/src/out/build/sync_delay"
ROW_SET="$ROOT/results/row_sets/ROW_SET_0.txt"

# Use one aggressor row per active worker, as in the original Fig. 10 sweep.
# The 4060 row set has ample discovered rows for every configuration.
if ! [[ "$WARPS" =~ ^[0-9]+$ && "$THREADS" =~ ^[0-9]+$ ]] \
    || (( WARPS < 1 || THREADS < 1 )); then
  echo "warps and threads_per_warp must be positive integers" >&2
  exit 2
fi
NUM_AGG=$((WARPS * THREADS))

ADDR_STEP=256
MEM_SIZE="${MEM_SIZE:-6442450944}"   # 6 GiB; override with MEM_SIZE=<bytes>
NUM_ROWS=4072
ROW_ID=2000
ITERATIONS=10000
PERIOD=1
MIN_DELAY=0
# Include delay values 0 through 64 (MAX_DELAY is an exclusive bound).
MAX_DELAY=65

if [[ ! -x "$BIN" ]]; then
  echo "Missing executable: $BIN" >&2
  echo "Build it with: cmake --build src/out/build --target sync_delay -j4" >&2
  exit 1
fi
if [[ ! -f "$ROW_SET" ]]; then
  echo "Missing RTX 4060 row set: $ROW_SET" >&2
  exit 1
fi
ACTUAL_ROWS="$(awk 'END { print NR }' "$ROW_SET")"
if [[ "$ACTUAL_ROWS" -ne "$NUM_ROWS" ]]; then
  echo "Expected $NUM_ROWS rows in $ROW_SET, found $ACTUAL_ROWS" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
TIME_FILE="$OUT_DIR/delay_${LABEL}.txt"
LOG_FILE="$OUT_DIR/delay_${LABEL}.log"
if [[ -e "$TIME_FILE" || -e "$LOG_FILE" ]]; then
  echo "Refusing to overwrite existing output for $LABEL in $OUT_DIR" >&2
  exit 1
fi

echo "Config: $LABEL warps=$WARPS threads_per_warp=$THREADS"
echo "RTX 4060 setup: aggressor_rows=$NUM_AGG row_set_rows=$NUM_ROWS mem_size=$MEM_SIZE"
echo "Sweep: iterations=$ITERATIONS period=$PERIOD delay_adds=$MIN_DELAY..$((MAX_DELAY - 1))"

"$BIN" "$ROW_SET" "$((NUM_AGG - 1))" "$ADDR_STEP" "$ITERATIONS" "$ROW_ID" \
  "$MEM_SIZE" "$TIME_FILE" "$WARPS" "$THREADS" "$PERIOD" "$MIN_DELAY" \
  "$MAX_DELAY" "$NUM_ROWS" > "$LOG_FILE" 2>&1

echo "Completed $LABEL; data: $TIME_FILE; log: $LOG_FILE"
