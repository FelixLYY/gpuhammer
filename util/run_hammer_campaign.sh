#!/usr/bin/env bash
# Multi-hour hammering campaign driver for same_allocation_map.
#
# Each outer iteration holds ONE allocation for its whole
# discover -> scan -> group-rows -> hammer pass (see
# src/re_gddr/same_allocation_map.cu), so every bit-flip attempt hammers
# addresses discovered in that SAME process/allocation (no cross-process
# placement risk). Discovery+scanning is the expensive part (~20-25 min for
# a 128 MiB range); hammering is cheap in comparison, so SWEEP_COUNT controls
# how many distinct victim rows per bank are tested once that cost is paid,
# to make good use of a multi-hour time budget instead of re-discovering the
# same banks repeatedly with only one victim row tested each time.
set -eo pipefail
cd "$(dirname "$0")/.."
export HAMMER_ROOT="$PWD"

DURATION_HOURS="${DURATION_HOURS:-4}"
ALLOC_GIB="${ALLOC_GIB:-5}"
RANGE_MIB="${RANGE_MIB:-128}"
DISCOVERY_MIB="${DISCOVERY_MIB:-4}"
MAX_BANKS="${MAX_BANKS:-6}"
IT="${IT:-15}"
STEP="${STEP:-256}"
THRESHOLD="${THRESHOLD:-24}"
HAMMER_ITERATIONS="${HAMMER_ITERATIONS:-20000000}"
NUM_VICTIMS="${NUM_VICTIMS:-1}"
SWEEP_COUNT="${SWEEP_COUNT:-30}"
STOP_ON_FLIP="${STOP_ON_FLIP:-1}"
MIN_FREE_MIB="${MIN_FREE_MIB:-1024}"

OUT="${RESULT_DIR:-$PWD/results/hammer_campaign}"
mkdir -p "$OUT"

SIZE=$((ALLOC_GIB * 1073741824))
RANGE=$((RANGE_MIB * 1048576))
DISCOVERY=$((DISCOVERY_MIB * 1048576))
DEADLINE=$(( $(date +%s) + DURATION_HOURS * 3600 ))

echo "Started: $(date) alloc=${ALLOC_GIB}GiB range=${RANGE_MIB}MiB discovery=${DISCOVERY_MIB}MiB max_banks=$MAX_BANKS hammer_it=$HAMMER_ITERATIONS num_victims=$NUM_VICTIMS sweep_count=$SWEEP_COUNT stop_on_flip=$STOP_ON_FLIP duration_hours=$DURATION_HOURS"

if [[ ! -x src/out/build/same_allocation_map ]]; then
  echo "Missing src/out/build/same_allocation_map; build it first:" >&2
  echo "  cmake --build src/out/build --target same_allocation_map -j4" >&2
  exit 1
fi

i=0
while (( $(date +%s) < DEADLINE )); do
  i=$((i + 1))
  free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
  echo "===== iteration $i $(date) free_vram=${free_mib}MiB remaining=$((DEADLINE - $(date +%s)))s ====="
  if (( free_mib < ALLOC_GIB * 1024 + MIN_FREE_MIB )); then
    echo "Skipping iteration $i: only ${free_mib} MiB free, need ~$((ALLOC_GIB * 1024 + MIN_FREE_MIB)) MiB" | tee -a "$OUT/iter${i}.log"
    sleep 30
    continue
  fi
  run_dir="$OUT/iter${i}_$(date +%H%M%S)"
  src/out/build/same_allocation_map \
    "$SIZE" "$RANGE" "$IT" "$STEP" "$THRESHOLD" "$MAX_BANKS" "$DISCOVERY" "$run_dir" \
    "$HAMMER_ITERATIONS" "$NUM_VICTIMS" "$SWEEP_COUNT" "$STOP_ON_FLIP" \
    2>&1 | tee "$OUT/iter${i}.log" || echo "iteration $i failed (see log)"
done

echo "Deadline reached after $i iteration(s): $(date)"

python3 - "$OUT" "$i" <<'PY'
import re
import sys
from pathlib import Path

out = Path(sys.argv[1])
total_iters = int(sys.argv[2])

flip_re = re.compile(r"hammer reference=(\d+) attempt=(\d+) bitflips=yes")
swept_re = re.compile(r"hammer reference=(\d+) swept=(\d+) flips_found=(\d+)")
bank_re = re.compile(r"candidate bank \d+: reference=(\d+) partner=(\d+)")

flips = []
bank_appearances = {}
for i in range(1, total_iters + 1):
    log = out / f"iter{i}.log"
    if not log.exists():
        continue
    text = log.read_text()
    for ref, partner in bank_re.findall(text):
        bank_appearances.setdefault(ref, 0)
        bank_appearances[ref] += 1
    for ref, attempt in flip_re.findall(text):
        flips.append((i, ref, attempt))
    for ref, swept, found in swept_re.findall(text):
        if int(found) > 0:
            print(f"iter {i} reference={ref}: {found}/{swept} swept attempts had bit flips")

print(f"\nTotal iterations completed: {total_iters}")
print("Reference appearance count across iterations (placement stability check):")
for ref, count in sorted(bank_appearances.items(), key=lambda kv: -kv[1]):
    print(f"  ref {ref}: seen in {count}/{total_iters} iterations")

if flips:
    print(f"\n*** {len(flips)} BIT FLIP(S) FOUND ***")
    for i, ref, attempt in flips:
        print(f"  iteration {i}, reference={ref}, attempt={attempt} -- see {out}/iter{i}_*/hammer_{ref}.txt")
else:
    print("\nNo bit flips found across any iteration/reference/attempt.")
PY

echo "Finished: $(date)"
