#!/usr/bin/env python3
"""Compare bank-control cluster rates across fresh-allocation output dirs.

Usage: analyze_bank_control_repeats.py <repeat-session-or-allocation-dir> [...]

Each alloc*/samples directory is analyzed independently. Its threshold is
derived only from that allocation's idle samples, using the same rule as
analyze_bank_control.py. The input CSVs are read-only and never rewritten.
"""
import argparse
import csv
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_bank_control import CONDS, STALL_NS, lats  # noqa: E402
from analyze_interference_clusters import analyze_trial, q  # noqa: E402


def summarize_allocation(path, stall_ns):
    samples = path / "samples"
    trials = {
        cond: sorted(samples.glob(f"{cond}_*.csv"))
        for cond in CONDS
    }
    idle = [x for trial in trials["idle"] for x in lats(trial)
            if x < stall_ns]
    if not idle:
        return None

    threshold = max(q(idle, 0.999), 2 * st.median(idle))
    rates = {}
    counts = {}
    for cond, files in trials.items():
        per_trial = []
        for trial in files:
            clusters, _, elapsed_ms = analyze_trial(trial, threshold, stall_ns)
            if elapsed_ms > 0:
                per_trial.append(len(clusters) / elapsed_ms)
        rates[cond] = st.median(per_trial) if per_trial else None
        counts[cond] = len(per_trial)
    return threshold, rates, counts


def fmt(value):
    return "missing" if value is None else f"{value:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dirs", type=Path, nargs="+")
    ap.add_argument("--expected-allocations", type=int, default=4)
    ap.add_argument("--expected-trials", type=int, default=10)
    ap.add_argument("--stall-ns", type=int, default=STALL_NS)
    args = ap.parse_args()
    if args.expected_allocations < 1 or args.expected_trials < 1:
        ap.error("--expected-allocations and --expected-trials must be positive")

    allocations = []
    for results_dir in args.results_dirs:
        if not results_dir.is_dir():
            ap.error(f"not a directory: {results_dir}")
        if (results_dir / "samples").is_dir():
            allocations.append(results_dir)
        else:
            allocations.extend(
                sorted(p for p in results_dir.glob("alloc*") if p.is_dir())
            )
    if not allocations:
        sys.exit("no allocation sample directories found")
    allocations = sorted({p.resolve() for p in allocations})

    labels = {
        allocation: f"{allocation.parent.name}/{allocation.name}"
        for allocation in allocations
    }
    for label in set(labels.values()):
        matches = [path for path, value in labels.items() if value == label]
        if len(matches) > 1:
            for path in matches:
                labels[path] = str(path)
    label_width = max(16, max(map(len, labels.values())))
    summaries = {}
    print(f"allocation_dirs={len(allocations)} "
          f"expected={args.expected_allocations}; "
          f"trials_per_condition>={args.expected_trials}")
    print("Rates are median per-trial clusters/ms; each allocation uses its "
          "own idle-only threshold.")
    print(f"{'allocation':{label_width}} {'threshold_ns':>12} "
          + " ".join(f"{cond:>10}" for cond in CONDS)
          + "  samebank>idle&diffbank")
    for allocation in allocations:
        summary = summarize_allocation(allocation, args.stall_ns)
        if summary is None:
            print(f"{labels[allocation]:{label_width}} {'missing':>12} "
                  + " ".join(f"{'missing':>10}" for _ in CONDS)
                  + "  not assessed (no idle data)")
            continue
        threshold, rates, counts = summary
        summaries[allocation] = (rates, counts)
        complete = all(
            rates[c] is not None and counts[c] >= args.expected_trials
            for c in ("idle", "samebank", "diffbank")
        )
        pattern = (
            rates["samebank"] > rates["idle"]
            and rates["samebank"] > rates["diffbank"]
        ) if complete else None
        assessment = (
            ("yes" if pattern else "no")
            if pattern is not None else "not assessed"
        )
        print(f"{labels[allocation]:{label_width}} {threshold:12.0f} "
              + " ".join(f"{fmt(rates[c]):>10}" for c in CONDS)
              + f"  {assessment}")
        missing = [c for c in CONDS if counts[c] == 0]
        if missing:
            print(f"  no usable trials: {', '.join(missing)}")
        short = [
            f"{cond}={counts[cond]}" for cond in CONDS
            if counts[cond] < args.expected_trials
        ]
        if short:
            print(f"  below expected trial count: {', '.join(short)}")

    print("\nAcross-allocation summary (median of allocation medians; "
          "allocation min-max)")
    for cond in CONDS:
        vals = [
            rates[cond] for rates, _ in summaries.values()
            if rates[cond] is not None
        ]
        if vals:
            print(f"{cond:9} n={len(vals)} median={st.median(vals):.3f} "
                  f"range=[{min(vals):.3f}, {max(vals):.3f}] clusters/ms")
        else:
            print(f"{cond:9} no complete allocation data")

    comparable = [
        rates for rates, counts in summaries.values()
        if rates["idle"] is not None and rates["samebank"] is not None
        and rates["diffbank"] is not None
        and all(
            counts[cond] >= args.expected_trials
            for cond in ("idle", "samebank", "diffbank")
        )
    ]
    pattern_count = sum(
        rates["samebank"] > rates["idle"]
        and rates["samebank"] > rates["diffbank"]
        for rates in comparable
    )
    print(f"\nsamebank > idle and diffbank: {pattern_count}/{len(comparable)} "
          "comparable allocations")
    complete_allocations = sum(
        all(
            rates[c] is not None and counts[c] >= args.expected_trials
            for c in CONDS
        )
        for rates, counts in summaries.values()
    )
    print(f"complete allocation summaries: {complete_allocations}/"
          f"{args.expected_allocations}")
    if (len(allocations) != args.expected_allocations
            or complete_allocations != args.expected_allocations):
        print("NOT A COMPLETE REPEAT SET: allocation directory count does not "
              "match --expected-allocations or an allocation has fewer than "
              "--expected-trials usable files in any condition.")
    print("Descriptive comparison only; allocations are the replication "
          "units. This does not identify a physical mechanism. Requested "
          "accesses are not exact DRAM activations.")


if __name__ == "__main__":
    main()
