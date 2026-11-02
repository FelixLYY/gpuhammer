#!/bin/bash
# Run the synchronization/delay test, adapted for the RTX 4060 Laptop GPU (8 GiB).
#
# Row-set file: results/row_sets/ROW_SET_0.txt
#   - Filtered from results/rows_per_bank_20261101_143211/rows_0.txt, keeping only
#     the 4072 fully-credible 8-member row groups (2048-byte rows, step=256).
#   - num_rows / mem_size / addr_step below MUST stay consistent with how this
#     row-set file was generated (5 GiB allocation, 1 GiB scan range, step=256).

# Variables
bank_id=0

num_agg=24          # Number of aggressors
num_warp=8          # Number of warps
num_thread=3        # Number of threads per warp
round=1             # No. of round per tREFI, each round hammers <num_agg> rows

min_delay=0         # Minimum delay to test
max_delay=2000      # Maximum delay to test (widened: 100 only spans ~53ns of busy-wait
                    # at ~1.89GHz, far shorter than any plausible GDDR6 tREFI of 1950-7800ns)

num_rows=4072       # Line count of ROW_SET_0.txt (full 8-member groups only)
rowid=2000          # Safe mid-file row to center victims/aggressors on
iterations=10000

# Memory Properties
addr_step=256             # Must match the <step> used to generate the row_set
mem_size=5368709120       # 5 GiB: same allocation size used by the rows_per_bank scan

# File paths
mkdir -p $HAMMER_ROOT/src/log/delay
rowset_file="$HAMMER_ROOT/results/row_sets/ROW_SET_${bank_id}.txt"
time_file="$HAMMER_ROOT/src/log/delay/${num_agg}agg_b${bank_id}_timing_delay.txt"
log_file="$HAMMER_ROOT/src/log/delay/${num_agg}agg_b${bank_id}_delay.log"

# Running the test
nvidia-smi -q > $log_file
echo "Start hammering ..."

$HAMMER_ROOT/src/out/build/sync_delay $rowset_file $((num_agg - 1)) $addr_step $iterations $rowid $mem_size $time_file $num_warp $num_thread $round $min_delay $max_delay $num_rows >> $log_file

echo "Hammering done. Timing data: $time_file"
