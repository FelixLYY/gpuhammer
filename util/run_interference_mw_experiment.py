#!/usr/bin/env python3
"""
run_interference_mw_experiment.py

Drives the `interference_probe_mw` executable (dedicated probe warp +
N concurrent aggressor warps) and compares candidate refresh-related
interference windows across aggressor-warp counts, keeping burst size and
address pattern fixed.

Per aggressor-warp level w:
  1. baseline controls (burst_size=0, same geometry, detection off) ->
     per-level threshold (median + k*MAD, fallback 2*median)
  2. false-positive controls (burst_size=0, detection on)
  3. pressure trials (burst_size=B, detection on), interleaved across levels

Per-level controls are required because merely adding idle warps may change
probe latency. activation_count in the CSV is the number of aggressor
accesses ISSUED (as published by aggressor threads, lagging by at most one
burst per thread); it is NOT an exact DRAM ACT count.
Detections are "candidate refresh-related interference", not confirmed
REF/RFM.
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_interference_experiment import (  # noqa: E402
    CSV_COLUMNS, HAMMER_ROOT, derive_threshold, pooled_baseline_samples,
    query_nvidia_smi)

BINARY = f"{HAMMER_ROOT}/src/out/build/interference_probe_mw"


def parse_stdout(text):
    prefix = "(interference-probe-mw): "
    out = {}
    for line in text.splitlines():
        if line.startswith(prefix) and "=" in line:
            k, _, v = line[len(prefix):].partition("=")
            out[k] = v
    return out


def run_trial(args, trial_id, warps, burst, label, threshold_ns, samples_dir):
    samples_file = samples_dir / f"{trial_id}.csv"
    clock, temp, pstate = query_nvidia_smi()
    cmd = [BINARY, args.row_set_file, str(args.mem_size),
           str(args.agg_row_id), str(args.num_agg), str(args.probe_row_id),
           str(warps), str(args.threads_per_warp), str(burst),
           str(args.max_rounds), str(args.confirm_rounds),
           str(args.warmup_rounds), str(threshold_ns), str(args.step),
           str(args.probe_interval_ns), str(args.deadline_ms),
           str(samples_file), str(args.agg_mode), str(args.agg_shift),
           str(args.probe_jitter_ns)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"trial {trial_id} failed rc={proc.returncode}:\n{proc.stderr}",
              file=sys.stderr)
    f = parse_stdout(proc.stdout)
    return {
        "trial_id": trial_id,
        "activation_pressure": burst,
        "pressure_label": label,
        "elapsed_time_ns": f.get("W_eff_ns", "NA"),
        "activation_count": f.get("N_eff", "NA"),
        "baseline_latency_ns": "NA",
        "observed_latency_ns": f.get("observed_latency_ns", "NA"),
        "interference_detected": f.get("detected_round", "none") != "none",
        "gpu_clock_mhz": clock,
        "gpu_temperature_c": temp,
        "gpu_pstate": pstate,
        "rounds_completed": f.get("rounds_completed", "NA"),
        "threshold_ns": threshold_ns,
        "samples_file": str(samples_file),
        "mode": "multi_warp",
        "agg_warps": warps,
        "threads_per_warp": args.threads_per_warp,
        "termination": f.get("termination", "NA"),
        "agg_accesses_total": f.get("agg_accesses_total", "NA"),
    }, samples_file


def stats(vals):
    return {"median": statistics.median(vals) if vals else None,
            "min": min(vals) if vals else None,
            "max": max(vals) if vals else None}


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--row-set-file",
                    default=f"{HAMMER_ROOT}/results/row_sets/ROW_SET_0.txt")
    ap.add_argument("--mem-size", type=int, default=5368709120)
    ap.add_argument("--agg-row-id", type=int, default=500)
    ap.add_argument("--num-agg", type=int, default=2)
    ap.add_argument("--probe-row-id", type=int, default=3500)
    ap.add_argument("--step", type=int, default=256)
    ap.add_argument("--agg-warps-levels", type=int, nargs="+",
                    default=[1, 2, 4, 8])
    ap.add_argument("--threads-per-warp", type=int, default=3)
    ap.add_argument("--burst-size", type=int, default=16,
                    help="per-thread accesses between stop-flag checks; "
                         "fixed across all levels")
    ap.add_argument("--max-rounds", type=int, default=20000)
    ap.add_argument("--confirm-rounds", type=int, default=200)
    ap.add_argument("--warmup-rounds", type=int, default=2000)
    ap.add_argument("--probe-jitter-ns", type=int, default=0,
                    help="add a deterministic pseudo-random 0..J ns wait "
                         "before each probe (breaks aliasing of periodic "
                         "effects with the probe rate)")
    ap.add_argument("--probe-interval-ns", type=int, default=0,
                    help="optional idle gap between probes")
    ap.add_argument("--deadline-ms", type=int, default=5000)
    ap.add_argument("--k", type=float, default=4.0)
    ap.add_argument("--threshold-mode", choices=["robust", "mad"],
                    default="robust",
                    help="robust: max(quantile of pooled baseline, "
                         "min-ratio*median); mad: median + k*MAD")
    ap.add_argument("--quantile", type=float, default=0.999)
    ap.add_argument("--min-ratio", type=float, default=2.0)
    ap.add_argument("--agg-mode", type=int, choices=[0, 1, 2], default=0,
                    help="0: aggressors on num-agg distinct rows; 1: "
                         "traffic-matched same-row control; 2: same rows "
                         "shifted by --agg-shift bytes (candidate "
                         "different-bank control; bank is not verified)")
    ap.add_argument("--agg-shift", type=int, default=256)
    ap.add_argument("--rate-mode", action="store_true",
                    help="disable on-device early stop for pressure and FP "
                         "trials (all trials run the full max-rounds) so "
                         "event rates can be compared offline with "
                         "analyze_interference_clusters.py")
    ap.add_argument("--control-trials", type=int, default=5)
    ap.add_argument("--fp-trials", type=int, default=5)
    ap.add_argument("--trials-per-level", type=int, default=5)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir or
                   f"{HAMMER_ROOT}/results/interference_mw_"
                   f"{time.strftime('%Y%m%d_%H%M%S')}")
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    level = {}

    for w in args.agg_warps_levels:
        print(f"[Baseline] agg_warps={w}: {args.control_trials} controls")
        base_rows, files = [], []
        for i in range(args.control_trials):
            r, sf = run_trial(args, f"mw_baseline_w{w}_{i}", w, 0,
                              "mw_baseline", -1, samples_dir)
            base_rows.append(r)
            files.append(sf)
        pooled = sorted(pooled_baseline_samples(files))
        med, mad, thr = derive_threshold(pooled, args.k)
        if args.threshold_mode == "robust":
            # Above the common 1.1-1.6x noise cluster seen in controls.
            q = pooled[min(len(pooled) - 1,
                           int(args.quantile * len(pooled)))]
            thr = max(q, args.min_ratio * med)
        print(f"  median={med}ns MAD={mad}ns threshold={thr:.1f}ns")
        for r in base_rows:
            r["baseline_latency_ns"] = med
        rows += base_rows
        fp = 0
        for i in range(args.fp_trials):
            r, _ = run_trial(args, f"mw_control_w{w}_{i}", w, 0,
                             "mw_control",
                             -1 if args.rate_mode else thr, samples_dir)
            r["threshold_ns"] = thr
            r["baseline_latency_ns"] = med
            fp += bool(r["interference_detected"])
            rows.append(r)
        level[w] = {"median": med, "mad": mad, "thr": thr, "fp": fp}
        level[w]["run_thr"] = -1 if args.rate_mode else thr

    # interleave pressure trials across levels to spread thermal/clock drift
    for i in range(args.trials_per_level):
        for w in args.agg_warps_levels:
            r, _ = run_trial(args, f"mw_w{w}_{i}", w, args.burst_size,
                             f"mw_w{w}", level[w]["run_thr"], samples_dir)
            r["threshold_ns"] = level[w]["thr"]
            r["baseline_latency_ns"] = level[w]["median"]
            rows.append(r)
            print(f"  w={w} trial {i}: detected={r['interference_detected']} "
                  f"term={r['termination']}")

    with open(out_dir / "trials.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        wr.writeheader()
        wr.writerows(rows)

    summary = {"mode": "multi_warp", "num_trials": len(rows),
               "burst_size": args.burst_size,
               "threads_per_warp": args.threads_per_warp,
               "num_agg": args.num_agg,
               "agg_mode": {0: "distinct_rows", 1: "same_row_control",
                            2: "shifted_rows"}[args.agg_mode],
               "agg_shift": args.agg_shift,
               "note": "activation_count = aggressor accesses issued, not "
                       "exact ACTs; detections are candidates only",
               "levels": {}}
    for w in args.agg_warps_levels:
        mine = [r for r in rows if r["pressure_label"] == f"mw_w{w}"]
        det = [r for r in mine if r["interference_detected"]]
        term = {}
        for r in mine:
            term[r["termination"]] = term.get(r["termination"], 0) + 1
        summary["levels"][f"w{w}"] = {
            "agg_warps": w,
            "baseline_median_ns": level[w]["median"],
            "baseline_mad_ns": level[w]["mad"],
            "threshold_ns": level[w]["thr"],
            "false_positive_trials": f"{level[w]['fp']}/{args.fp_trials}",
            "false_positive_rate": (level[w]["fp"] / args.fp_trials
                                    if args.fp_trials else None),
            "trials_run": len(mine),
            "trials_detected": len(det),
            "termination_counts": term,
            "w_eff_ns": stats([int(r["elapsed_time_ns"]) for r in det]),
            "n_eff_accesses": stats([int(r["activation_count"])
                                     for r in det]),
        }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\nAll outputs in: {out_dir}")


if __name__ == "__main__":
    main()
