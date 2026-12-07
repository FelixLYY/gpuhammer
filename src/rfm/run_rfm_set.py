#!/usr/bin/env python3
"""Run the same-bank RFM set probe end to end and plot it.

1. same_allocation_map discovers banks and groups each bank's addresses into rows,
   all inside ONE live CUDA allocation (offsets from other processes are not
   comparable, which is why the probe lives inside that program).
2. For each bank, one row is the primary. N single-thread warps load N other rows
   of the same bank while the primary's load latency is traced (the
   RFM_leakage_sweep graph). N is swept, and the same N rows of a different bank
   are used as a control.
3. If the full set triggers, rows are removed chunk by chunk to find a minimal
   set that still triggers, i.e. how many simultaneous loads are needed.
4. plot_rfm_set.py draws the traces, the N curve and the reduction.
5. Optional (--idle-max / --idle-list): the reduced set is re-run with idle SM cycles
   after every secondary load, to find how much idle time per load makes the trigger
   disappear (primary latency against idle cycles).
6. Optional (--subbanks N): before step 2, a bank's rows are clustered into N candidate
   sub-banks (this GPU splits each bank's row buffer into several sub-banks, each with its
   own RFM activation counter), and steps 2-5 run once per cluster instead of once over the
   whole bank.
7. Optional (--hammer-verify): once a reduced set confirms, it is reused as the aggressor
   rows (one warp per row) and the primary row is hammered and checked for real bit flips
   with the project's existing verify_all_content verifier -- the N sweep/reduction above
   only shows a latency signature, not data corruption.
8. Optional (--extend): once a reduced set confirms, every OTHER eligible row in the bank
   is tested (by swapping it in for the reduced set's most essential member) to find rows
   that also share the primary's RFM/sub-bank group, beyond the --max-n rows originally
   sampled. If --hammer-verify is also set, hammering attacks this expanded row set.

Run from anywhere with the CUDA environment active (e.g. conda activate rmm_dev).
Build the mapper first:  cmake --build src/out/build --target same_allocation_map -j4
"""
import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from plot_rfm_set import process

ROOT = Path(__file__).resolve().parents[2]


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def non_negative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return number


def build_command(args, mapping: Path) -> list[str]:
    scan = args.scan_mib * 2**20
    return [
        str(args.executable), str(args.size_gib * 2**30), str(scan), "15", "256",
        str(args.latency_threshold), str(args.max_banks),
        str(min(args.discovery_mib * 2**20, scan)), str(mapping),
    ]


def build_environment(args) -> dict[str, str]:
    env = {
        "RFM_SET_MAX_N": args.max_n, "RFM_SET_SAMPLES": args.samples,
        "RFM_SET_REPEATS": args.repeats, "RFM_SET_MIN_SPIKES": args.min_spikes,
        "RFM_SET_SHIFT_PERCENT": args.shift_percent,
        "RFM_SET_REDUCE_SHIFT_PERCENT": (args.shift_percent if args.reduce_shift_percent is None
                                         else args.reduce_shift_percent),
        "RFM_SET_REDUCE": int(not args.no_reduce),
        "RFM_SET_CONTROL": int(not args.no_control), "RFM_SET_SEED": args.seed,
        "RFM_SET_PAUSE_MS": args.pause_ms, "RFM_SET_MAX_LOADS": args.max_loads,
        "RFM_SET_THRESHOLD": args.spike_threshold,
    }
    if args.n_list:
        env["RFM_SET_N_LIST"] = args.n_list
    if args.primary_row is not None:
        env["RFM_SET_PRIMARY_ROW"] = args.primary_row
    if args.subbanks:
        env["RFM_SET_SUBBANK_N"] = args.subbanks
        env["RFM_SET_SUBBANK_REPS"] = args.subbank_reps
        env["RFM_SET_SUBBANK_STAGE1_ACTS"] = args.subbank_stage1_acts
        env["RFM_SET_SUBBANK_WARMUP"] = args.subbank_warmup
        env["RFM_SET_SUBBANK_MAD_K"] = args.subbank_mad_k
        env["RFM_SET_SUBBANK_CONFIRM"] = args.subbank_confirm
        env["RFM_SET_SUBBANK_PAIRS"] = args.subbank_pairs
    if args.hammer_verify:
        env["RFM_SET_HAMMER_VERIFY"] = 1
        env["RFM_SET_HAMMER_ITERATIONS"] = args.hammer_iterations
        env["RFM_SET_HAMMER_REPEATS"] = args.hammer_repeats
        env["RFM_SET_HAMMER_VICTIM_RADIUS"] = args.hammer_victim_radius
        env["RFM_SET_HAMMER_STOP_ON_FLIP"] = int(args.hammer_stop_on_flip)
        env["RFM_SET_HAMMER_PERIOD"] = args.hammer_period
        if args.hammer_delay_list:
            env["RFM_SET_HAMMER_DELAY_LIST"] = args.hammer_delay_list
    if args.extend:
        env["RFM_SET_EXTEND"] = 1
        env["RFM_SET_EXTEND_REPEATS"] = args.extend_repeats
    if args.idle_list or args.idle_max:
        env["RFM_SET_IDLE_START"] = args.idle_start
        env["RFM_SET_IDLE_REFINE"] = args.idle_refine
        if args.idle_list:
            env["RFM_SET_IDLE_LIST"] = args.idle_list
        if args.idle_max:
            env["RFM_SET_IDLE_MAX"] = args.idle_max
    return {key: str(value) for key, value in env.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mapper = parser.add_argument_group("mapping (same_allocation_map)")
    mapper.add_argument("--size-gib", type=positive, default=2, help="allocation size")
    mapper.add_argument("--scan-mib", type=positive, default=32,
                        help="scanned range; more range = more rows per bank, slower mapping")
    mapper.add_argument("--discovery-mib", type=positive, default=2)
    mapper.add_argument("--max-banks", type=positive, default=2,
                        help="2 or more enables the other-bank control")
    mapper.add_argument("--latency-threshold", type=positive, default=24,
                        help="conflict threshold in ns for the mapper")
    probe = parser.add_argument_group("probe")
    probe.add_argument("--max-n", type=positive, default=16,
                       help="rows (warps) in the full set; also bounded by rows available")
    probe.add_argument("--n-list", default="",
                       help="comma-separated N to sweep (default 1,2,4,.. and --max-n)")
    probe.add_argument("--samples", type=positive, default=1000,
                       help="primary latency samples per trial")
    probe.add_argument("--repeats", type=positive, default=5,
                       help="trials per N and per reduction test (odd is best)")
    probe.add_argument("--spike-threshold", type=non_negative, default=0,
                       help="spike latency in cycles; 0 = max(1500, 3x baseline median)")
    probe.add_argument("--min-spikes", type=positive, default=10)
    probe.add_argument("--shift-percent", type=non_negative, default=300,
                       help="a trial also triggers if its median latency is at least this "
                            "percent of the baseline median, so 300 = 3x (0 disables); "
                            "used for the N sweep, the controls and the reduction")
    probe.add_argument("--reduce-shift-percent", type=non_negative, default=None,
                       help="optional override of --shift-percent for the reduction stage "
                            "only (reduction tests, confirmation, per-member retests, idle "
                            "sweep); default: the same as --shift-percent")
    probe.add_argument("--no-reduce", action="store_true", help="skip the reduction stage")
    probe.add_argument("--no-control", action="store_true", help="skip the other-bank control")
    probe.add_argument("--seed", type=non_negative, default=42)
    probe.add_argument("--primary-row", type=non_negative, default=None,
                       help="index among the eligible rows (default: middle)")
    probe.add_argument("--pause-ms", type=non_negative, default=0)
    probe.add_argument("--max-loads", type=positive, default=5000000)
    subbank = parser.add_argument_group(
        "sub-bank clustering (before the N sweep)",
        "Experiment::rows() only resolves addresses to a bank; this GPU's banks are each "
        "split into several sub-banks with their own RFM activation counter. When enabled, "
        "a bank's rows are first clustered into candidate sub-banks by pairwise RFM-trigger "
        "timing (same method as subbank_probe, run in this same live allocation), then the "
        "whole N sweep/reduce/idle-sweep procedure runs once per cluster instead of once "
        "over the whole (unseparated) bank.")
    subbank.add_argument("--subbanks", type=non_negative, default=0,
                         help="expected sub-banks per bank; 0 = clustering disabled "
                              "(default); a typical value for this GPU is 3")
    subbank.add_argument("--subbank-reps", type=positive, default=24,
                         help="representative rows sampled for clustering")
    subbank.add_argument("--subbank-stage1-acts", type=positive, default=4000000,
                         help="max activations per representative-pair test; clustering "
                              "time is O(subbank-reps^2) pairs of this cost, so lower it "
                              "for a quick run")
    subbank.add_argument("--subbank-warmup", type=non_negative, default=4000,
                         help="accesses ignored before spike detection")
    subbank.add_argument("--subbank-mad-k", type=positive, default=6,
                         help="spike threshold = median + this many MADs of calibration")
    subbank.add_argument("--subbank-confirm", type=non_negative, default=64,
                         help="accesses to continue after the first spike")
    subbank.add_argument("--subbank-pairs", type=non_negative, default=0,
                         help="0 = all representative pairs (default); N>0 = sample N "
                              "random pairs instead, to bound clustering time")
    extend = parser.add_argument_group(
        "extended same-RFM-group row discovery (after the reduction)",
        "The reduced set only came from a sample of up to --max-n rows. When enabled, "
        "every OTHER eligible row in the bank is tested by swapping it in for the reduced "
        "set's single most essential member and checking whether the resulting same-size "
        "set still triggers; rows that do are classified as sharing the primary's "
        "RFM/sub-bank group. This can be expensive: one test per remaining eligible row "
        "in the bank, which can be 100+ rows. If --hammer-verify is also set, hammering "
        "attacks this expanded row set instead of just the reduced set.")
    extend.add_argument("--extend", action="store_true",
                        help="run the extended row discovery once the reduced set confirms "
                             "(off by default)")
    extend.add_argument("--extend-repeats", type=non_negative, default=0,
                        help="repeats per candidate row; 0 = reuse --repeats (default)")
    hammer = parser.add_argument_group(
        "hammer + bit-flip verification of the reduced set",
        "The N sweep/reduction only shows a LATENCY signature. When enabled, once a "
        "reduced set confirms, it is reused as the AGGRESSOR rows (one warp per row, "
        "the same concurrency shape used to find it) and the primary row (plus optional "
        "index-adjacent neighbors) is hammered and checked with the project's existing "
        "bit-flip verifier (verify_all_content). This does NOT establish that the "
        "aggressor rows are physically adjacent to the primary in DRAM -- only that they "
        "are candidate same-bank rows with a latency signature; a flip is an interesting "
        "empirical result, a lack of one does not rule out RowHammer with different "
        "(truly adjacent) aggressors.")
    hammer.add_argument("--hammer-verify", action="store_true",
                        help="hammer+verify the reduced set once it confirms (off by default)")
    hammer.add_argument("--hammer-iterations", type=positive, default=46000,
                        help="hammer iterations (default: util/run_campaign.py's count)")
    hammer.add_argument("--hammer-repeats", type=positive, default=1,
                        help="times to repeat the whole write+hammer+verify shot")
    hammer.add_argument("--hammer-victim-radius", type=non_negative, default=1,
                        help="extra neighbor rows at index +-2, +-4, ... checked alongside "
                             "the primary row (0 = primary row only); reuses the same "
                             "unverified index-adjacency heuristic as hammer_bank()'s own "
                             "get_sequential_victims")
    hammer.add_argument("--hammer-stop-on-flip", action="store_true",
                        help="stop repeating once a flip is found")
    hammer.add_argument("--hammer-delay-list", default="",
                        help="comma-separated refresh-sync delay values to try, each for "
                             "--hammer-repeats shots (0 is always included); see Step 2's "
                             "sync_delay tooling for how to derive a value on this GPU")
    hammer.add_argument("--hammer-period", type=positive, default=1,
                        help="hammer rounds between delay insertions")
    idle = parser.add_argument_group(
        "idle sweep (after the reduction)",
        "Re-run the reduced set with idle SM cycles after every secondary load, to find how "
        "much idle time stops the trigger. Enabled by --idle-max or --idle-list.")
    idle.add_argument("--idle-max", type=non_negative, default=0,
                      help="largest idle cycles per secondary load (0 = idle sweep off); "
                           "tests 0, --idle-start, 2x, 4x, ... and this value (max 10000000)")
    idle.add_argument("--idle-start", type=positive, default=64,
                      help="first nonzero idle value of the doubling list")
    idle.add_argument("--idle-list", default="",
                      help="comma-separated idle cycle values instead of the doubling list "
                           "(0 is always added)")
    idle.add_argument("--idle-refine", type=non_negative, default=4,
                      help="bisection tests between the last triggering and the first "
                           "non-triggering idle value (0 = coarse sweep only)")
    parser.add_argument("--executable", type=Path,
                        default=ROOT / "src/out/build/same_allocation_map")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results" /
                        datetime.now().strftime("rfm_set_%Y%m%d_%H%M%S"))
    parser.add_argument("--all-repeats", action="store_true",
                        help="per-trial graphs for every repeat")
    parser.add_argument("--plot-only", type=Path, default=None, metavar="RESULT_DIR",
                        help="only plot an existing result directory (no GPU work)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the command and environment, do nothing")
    args = parser.parse_args()

    if args.plot_only:
        print(process(args.plot_only, args.all_repeats))
        return 0
    mapping = args.output_dir / "mapping"
    command = build_command(args, mapping)
    env = build_environment(args)
    print("Environment:", " ".join(f"{k}={v}" for k, v in env.items()))
    print("Command:    ", subprocess.list2cmdline(command))
    if args.dry_run:
        return 0
    if not args.executable.is_file():
        parser.error(f"{args.executable} not found; build it with: cmake --build "
                     "src/out/build --target same_allocation_map -j4")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "run.log").open("x", encoding="utf-8") as log:
        process_ = subprocess.Popen(command, env={**os.environ, **env}, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
        assert process_.stdout is not None
        for line in process_.stdout:
            log.write(line)
            log.flush()
            sys.stdout.write(line)
        code = process_.wait()
    if code:
        print(f"same_allocation_map exited with status {code}; see {args.output_dir / 'run.log'}",
              file=sys.stderr)
        return code
    print()
    if not any(mapping.glob("rfm_set_*/trials.csv")):
        print("No bank had at least 2 exact 8-member rows (the mapping was too noisy for "
              "this allocation); nothing was probed. See run.log.", file=sys.stderr)
        return 3
    print(process(mapping, args.all_repeats))
    print(f"\nResults: {mapping}\nGraphs:  {mapping / 'rfm_set_graphs'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
