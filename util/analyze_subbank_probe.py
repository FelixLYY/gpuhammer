#!/usr/bin/env python3
"""Analyze a subbank_probe output directory.

subbank_probe writes, for one DRAM bank's row-set:

  * stage1_pairs.csv - per representative-row-pair RFM trigger cost
    (n_trigger_acts = cumulative activations before the first RFM/REF stall;
     -1 means no stall within STAGE1_ACTS). Small n_trigger == same sub-bank.
  * subbanks.csv      - the resulting sub-bank cluster assignment per row.
  * stage2_concentrated_trace.csv / stage2_spread_trace.csv - per-access
    latency (ns) and cumulative activation count while hammering either one
    resolved sub-bank (concentrated) or one row per sub-bank (spread control).
  * summary.txt       - thresholds and onset activation counts.

This script reports:
  1. The sub-bank partition and how clean the N_trigger separation is
     (same-sub-bank vs cross-sub-bank trigger-cost distributions).
  2. For each stage-2 trace, the refresh-stall rate and the activation count
     at RFM onset, and the concentrated-vs-spread onset ratio - which should
     be ~1/num_subbanks if the sub-bank theory holds.
"""
import argparse
import csv
import statistics
from pathlib import Path


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def summarize_partition(run_dir):
    pairs = read_csv(run_dir / "stage1_pairs.csv")
    sb = read_csv(run_dir / "subbanks.csv")
    label = {int(r["rep_index"]): int(r["subbank_label"]) for r in sb}

    clusters = {}
    for rep, lab in label.items():
        clusters.setdefault(lab, []).append(rep)

    print("=== Stage 1: sub-bank partition ===")
    print(f"representatives: {len(label)}   clusters: {len(clusters)}")
    for lab in sorted(clusters):
        print(f"  sub-bank {lab}: {len(clusters[lab])} rows  reps={sorted(clusters[lab])}")

    same, cross = [], []
    for p in pairs:
        nt = int(p["n_trigger_acts"])
        if nt < 0:
            continue
        li, lj = label.get(int(p["rep_i"])), label.get(int(p["rep_j"]))
        (same if li == lj else cross).append(nt)

    print("\nN_trigger (activations to first RFM stall):")
    for name, vals in (("same sub-bank", same), ("cross sub-bank", cross)):
        if vals:
            print(f"  {name:14s} n={len(vals):4d}  "
                  f"median={statistics.median(vals):,.0f}  "
                  f"min={min(vals):,}  max={max(vals):,}")
        else:
            print(f"  {name:14s} (none)")
    if same and cross:
        ratio = statistics.median(cross) / max(statistics.median(same), 1)
        print(f"  cross/same median ratio = {ratio:.2f}  "
              f"(expect ~2 if sub-bank counters are independent)")
        if ratio < 1.3:
            print("  WARNING: weak separation - clustering may be unreliable; "
                  "raise STAGE1_ACTS or K_REPS, or re-check the bank.")
    return len(clusters)


def analyze_trace(path, num_subbanks):
    rows = read_csv(path)
    lat = [float(r["latency_ns"]) for r in rows]
    if len(lat) < 100:
        print(f"  {path.name}: too few samples")
        return None
    base = statistics.median(lat)
    dev = statistics.median([abs(x - base) for x in lat]) or 1.0
    thr = base + 6 * dev
    spikes = [(int(rows[i]["cumulative_acts"]), lat[i])
              for i in range(len(lat)) if lat[i] >= thr]
    onset = spikes[0][0] if spikes else None
    rate = 100.0 * len(spikes) / len(lat)
    print(f"  {path.name}: n={len(lat)} baseline={base:.0f}ns thr={thr:.0f}ns "
          f"stalls={len(spikes)} ({rate:.3f}%) "
          f"onset_acts={onset if onset is not None else 'none'}")
    return onset


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="subbank_probe output directory")
    ap.add_argument("--num-subbanks", type=int, default=3)
    args = ap.parse_args()
    run_dir = Path(args.run_dir)

    found = summarize_partition(run_dir)

    print("\n=== Stage 2: RFM onset traces ===")
    conc = analyze_trace(run_dir / "stage2_concentrated_trace.csv",
                         args.num_subbanks) \
        if (run_dir / "stage2_concentrated_trace.csv").is_file() else None
    spread = analyze_trace(run_dir / "stage2_spread_trace.csv",
                           args.num_subbanks) \
        if (run_dir / "stage2_spread_trace.csv").is_file() else None

    if conc and spread:
        print(f"\nconcentrated onset / spread onset = {conc / max(spread,1):.2f}")
        print(f"  (expect ~1/{args.num_subbanks} = {1/args.num_subbanks:.2f} if "
              "concentrating on one sub-bank trips RFM faster)")
    if found != args.num_subbanks:
        print(f"\nNOTE: found {found} clusters, expected {args.num_subbanks}. "
              "Tune K_REPS / STAGE1_ACTS, or verify the bank is a single bank.")


if __name__ == "__main__":
    main()
