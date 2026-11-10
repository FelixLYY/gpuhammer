#!/usr/bin/env python3
"""Map rows and measure concurrent pairs in one live CUDA allocation."""
import argparse
import importlib
import subprocess
from datetime import datetime
from pathlib import Path

from analyze_concurrent_rows import analyze

ROOT = Path(__file__).resolve().parents[1]


def command(args, output):
    if not 1 <= args.scan_mib <= args.size_gib * 1024:
        raise ValueError("scan must be positive and fit the allocation")
    if not 2 <= args.rows <= 64 or not 2 <= args.samples <= 100000:
        raise ValueError("rows must be 2..64; samples 2..100000")
    if not 3 <= args.repeats <= 100:
        raise ValueError("repeats must be 3..100")
    if args.protocol not in ("rfm_leakage", "paired", "sustained"):
        raise ValueError("protocol must be rfm_leakage, paired, or sustained")
    if not 100 <= args.max_trial_us <= 100000:
        raise ValueError("max-trial-us must be 100..100000")
    cmd = [str(ROOT / "src/out/build/same_allocation_map"),
            str(args.size_gib * 2**30), str(args.scan_mib * 2**20),
            "15", "256", "24", "1", str(min(2, args.scan_mib) * 2**20),
            str(output), "0", "1", "1", "0", "5", "0", "0", "64",
            str(args.rows), str(args.samples), str(args.repeats)]
    if args.protocol == "rfm_leakage":
        cmd.append("1")
    elif args.protocol == "sustained":
        cmd.append(str(args.max_trial_us * 1000))
    return cmd


def check_plot_dependencies():
    for module in ("matplotlib", "numpy"):
        try:
            importlib.import_module(module)
        except ModuleNotFoundError as error:
            raise SystemExit(
                f"Plot dependency unavailable ({error.name}); activate rmm_dev "
                "or install matplotlib and numpy in this Python environment "
                "before starting GPU work"
            ) from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size-gib", type=int, default=6)
    parser.add_argument("--scan-mib", type=int, default=32)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--protocol", choices=("rfm_leakage", "paired", "sustained"), default="rfm_leakage",
                        help="rfm_leakage: RFM_Timing<<<2,1>>>; paired: barrier per pair; sustained: independent loops")
    parser.add_argument("--max-trial-us", type=int, default=10000,
                        help="sustained-mode deadline, not a requested wait (100..100000)")
    parser.add_argument("--run", action="store_true", help="explicitly execute GPU mapping and timing")
    args = parser.parse_args()
    output = ROOT / "results" / datetime.now().strftime("concurrent_rows_%Y%m%d_%H%M%S_%f")
    cmd = command(args, output / "mapping")
    print(f"Allocation: {args.size_gib} GiB; scan: {args.scan_mib} MiB.")
    print(f"Output: {output}")
    trials_per_repeat = args.rows * args.rows if args.protocol == "rfm_leakage" else args.rows * (args.rows + 1)
    print(f"Protocol: {args.protocol}; "
          f"{trials_per_repeat * args.repeats} trials.")
    print(subprocess.list2cmdline(cmd))
    if not args.run:
        print("Dry run only. Add --run to execute; no files or GPU work created.")
        return
    check_plot_dependencies()
    output.mkdir(parents=True, exist_ok=False)
    with (output / "run.log").open("x") as log:
        # The mapper requires its output directory to be empty.
        mapped = output / "mapping"
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    directories = sorted(mapped.glob("concurrent_*"))
    if not directories:
        raise RuntimeError("mapper produced no concurrent data; rebuild same_allocation_map")
    for directory in directories:
        analyze(directory)


if __name__ == "__main__":
    main()
