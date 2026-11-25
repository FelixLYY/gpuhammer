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
        "RFM_SET_REDUCE": int(not args.no_reduce),
        "RFM_SET_CONTROL": int(not args.no_control), "RFM_SET_SEED": args.seed,
        "RFM_SET_PAUSE_MS": args.pause_ms, "RFM_SET_MAX_LOADS": args.max_loads,
        "RFM_SET_THRESHOLD": args.spike_threshold,
    }
    if args.n_list:
        env["RFM_SET_N_LIST"] = args.n_list
    if args.primary_row is not None:
        env["RFM_SET_PRIMARY_ROW"] = args.primary_row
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
    probe.add_argument("--shift-percent", type=non_negative, default=200,
                       help="a trial also triggers if its median latency is at least this "
                            "percent of the baseline median (0 disables)")
    probe.add_argument("--no-reduce", action="store_true", help="skip the reduction stage")
    probe.add_argument("--no-control", action="store_true", help="skip the other-bank control")
    probe.add_argument("--seed", type=non_negative, default=42)
    probe.add_argument("--primary-row", type=non_negative, default=None,
                       help="index among the eligible rows (default: middle)")
    probe.add_argument("--pause-ms", type=non_negative, default=0)
    probe.add_argument("--max-loads", type=positive, default=5000000)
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
    print(process(mapping, args.all_repeats))
    print(f"\nResults: {mapping}\nGraphs:  {mapping / 'rfm_set_graphs'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
