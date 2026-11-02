#!/usr/bin/env python3
"""
run_interference_experiment.py

Drives the `interference_probe` executable (src/re_gddr/interference_probe_main.cu)
through Stage A (baseline/control), Stage B (first-interference detection) and
Stage C (activation-pressure comparison) of the effective-hammering-window
experiment described in README.md's "Effective Interference Window
(REF/RFM) Experiment" section.

This script does NOT claim to identify whether a detected deviation is REF,
RFM, or some other cause (GPU clock change, scheduler noise, memory
controller queueing, etc). Every positive detection is reported only as
"candidate refresh-related interference". W_eff/N_eff are empirical,
workload-dependent measurements, not datasheet tREFI/RFM parameters.

Stages:
  A. Run `control_trials` repetitions with burst_size=0 (no aggressor
     pressure) and on-device detection DISABLED, to collect pooled baseline
     probe-latency samples. Derive a detection threshold from these samples
     (median + k * MAD, with a multiplicative fallback if MAD is too small
     relative to the median -- same approach as analyze_refresh_probe.py).
  B/C. Run `fp_trials` more burst_size=0 trials, this time WITH on-device
     detection enabled using the derived threshold, to measure the
     false-positive rate. Then run `trials_per_level` trials at each
     pressure level in --pressure-levels (burst sizes), with detection
     enabled, recording W_eff/N_eff per trial.

All trials use the identical row-set, allocation, address pattern and
timing method (interference_probe's single kernel) -- only burst_size
differs between stages/levels.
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

HAMMER_ROOT = os.environ.get("HAMMER_ROOT")
if not HAMMER_ROOT:
    sys.exit("HAMMER_ROOT environment variable must be set")

BINARY = f"{HAMMER_ROOT}/src/out/build/interference_probe"

CSV_COLUMNS = [
    "trial_id",
    "activation_pressure",
    "pressure_label",
    "elapsed_time_ns",
    "activation_count",
    "baseline_latency_ns",
    "observed_latency_ns",
    "interference_detected",
    "gpu_clock_mhz",
    "gpu_temperature_c",
    "gpu_pstate",
    "rounds_completed",
    "threshold_ns",
    "samples_file",
    "mode",
    "agg_warps",
    "threads_per_warp",
    "termination",
    "agg_accesses_total",
]


def query_nvidia_smi():
    """Snapshot GPU clock/temperature/pstate immediately before a trial.

    This is a single point-in-time snapshot taken right before the CUDA
    process launches -- it does NOT track how these values change DURING
    the (sub-second to few-second) trial itself. Treat it as the
    conditions the trial started under, not a continuous record.
    """
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.sm,temperature.gpu,pstate",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        clock_mhz, temp_c, pstate = [x.strip() for x in out.split(",")]
        return clock_mhz, temp_c, pstate
    except Exception as e:
        print(f"warning: nvidia-smi query failed: {e}", file=sys.stderr)
        return "NA", "NA", "NA"


def parse_stdout(stdout_text):
    """Parse the `(interference-probe): key=value` lines from stdout."""
    fields = {}
    prefix = "(interference-probe): "
    for line in stdout_text.splitlines():
        if not line.startswith(prefix):
            continue
        rest = line[len(prefix):]
        if "=" not in rest:
            continue
        key, _, value = rest.partition("=")
        fields[key] = value
    return fields


def run_trial(args, trial_id, burst_size, pressure_label, threshold_ns,
             samples_dir):
    samples_file = samples_dir / f"{trial_id}.csv"
    clock_mhz, temp_c, pstate = query_nvidia_smi()

    cmd = [
        BINARY,
        args.row_set_file,
        str(args.mem_size),
        str(args.agg_row_id),
        str(args.num_agg),
        str(args.probe_row_id),
        str(burst_size),
        str(args.max_rounds),
        str(args.confirm_rounds),
        str(args.warmup_rounds),
        str(threshold_ns),
        str(args.step),
        str(samples_file),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"trial {trial_id} failed (rc={proc.returncode}):\n{proc.stderr}",
              file=sys.stderr)

    fields = parse_stdout(proc.stdout)
    detected = fields.get("detected_round", "none") != "none"

    row = {
        "trial_id": trial_id,
        "activation_pressure": burst_size,
        "pressure_label": pressure_label,
        "elapsed_time_ns": fields.get("W_eff_ns", "NA"),
        "activation_count": fields.get("N_eff", "NA"),
        "baseline_latency_ns": "NA",  # filled in by caller once known
        "observed_latency_ns": fields.get("observed_latency_ns", "NA"),
        "interference_detected": detected,
        "gpu_clock_mhz": clock_mhz,
        "gpu_temperature_c": temp_c,
        "gpu_pstate": pstate,
        "rounds_completed": fields.get("rounds_completed", "NA"),
        "threshold_ns": threshold_ns,
        "samples_file": str(samples_file),
        "mode": "single_thread",
        "agg_warps": 0,
        "threads_per_warp": 1,
        "termination": "NA",
        "agg_accesses_total": "NA",
    }
    return row, samples_file


def pooled_baseline_samples(samples_files):
    pooled = []
    for f in samples_files:
        with open(f) as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                pooled.append(int(r["probe_latency_ns"]))
    return pooled


def derive_threshold(samples, k):
    med = statistics.median(samples)
    deviations = [abs(v - med) for v in samples]
    mad = statistics.median(deviations)
    if mad > 0.02 * med:
        threshold = med + k * mad
    else:
        # MAD too tight relative to baseline -- fall back to a
        # multiplicative threshold, same rationale as
        # analyze_refresh_probe.py.
        threshold = med * 2.0
    return med, mad, threshold


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--row-set-file",
                    default=f"{HAMMER_ROOT}/results/row_sets/ROW_SET_0.txt")
    ap.add_argument("--mem-size", type=int, default=5368709120,
                    help="bytes; must match the allocation the row-set file "
                         "was generated from")
    ap.add_argument("--agg-row-id", type=int, default=500,
                    help="row-set index to center aggressor rows on")
    ap.add_argument("--num-agg", type=int, default=2,
                    help="number of distinct aggressor rows to cycle "
                         "through during each hammer burst")
    ap.add_argument("--probe-row-id", type=int, default=3500,
                    help="row-set index of the dedicated probe row; should "
                         "be far from agg-row-id in index order")
    ap.add_argument("--step", type=int, default=256)
    ap.add_argument("--max-rounds", type=int, default=20000,
                    help="timeout cap on rounds per trial")
    ap.add_argument("--confirm-rounds", type=int, default=200,
                    help="extra rounds to keep sampling after detection")
    ap.add_argument("--warmup-rounds", type=int, default=2000)
    ap.add_argument("--k", type=float, default=4.0,
                    help="MAD multiplier for the detection threshold")
    ap.add_argument("--control-trials", type=int, default=5,
                    help="trials used ONLY to derive the baseline/threshold")
    ap.add_argument("--fp-trials", type=int, default=5,
                    help="separate control (burst_size=0) trials used to "
                         "measure the false-positive rate of the derived "
                         "threshold")
    ap.add_argument("--trials-per-level", type=int, default=5)
    ap.add_argument("--pressure-levels", type=int, nargs="+",
                    default=[1, 16, 64],
                    help="burst sizes for low/moderate/high pressure "
                         "(labelled in that order)")
    ap.add_argument("--out-dir", default=None,
                    help="output directory; default "
                         "results/interference_<timestamp>")
    args = ap.parse_args()

    if args.out_dir is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        args.out_dir = f"{HAMMER_ROOT}/results/interference_{ts}"
    out_dir = Path(args.out_dir)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    master_csv_path = out_dir / "trials.csv"
    all_rows = []

    # --- Stage A: baseline / threshold derivation ---
    print(f"[Stage A] running {args.control_trials} control trials "
          "(burst_size=0, detection disabled) to derive baseline threshold")
    baseline_samples_files = []
    for i in range(args.control_trials):
        trial_id = f"baseline_{i}"
        row, samples_file = run_trial(args, trial_id, burst_size=0,
                                      pressure_label="baseline",
                                      threshold_ns=-1,
                                      samples_dir=samples_dir)
        baseline_samples_files.append(samples_file)
        all_rows.append(row)

    pooled = pooled_baseline_samples(baseline_samples_files)
    med, mad, threshold_ns = derive_threshold(pooled, args.k)
    print(f"[Stage A] pooled {len(pooled)} baseline samples: "
          f"median={med}ns MAD={mad}ns -> threshold={threshold_ns:.1f}ns")
    for row in all_rows:
        row["baseline_latency_ns"] = med

    # --- Stage B: false-positive control trials (same burst_size=0, but
    # detection enabled with the derived threshold) ---
    print(f"[Stage B] running {args.fp_trials} control trials WITH "
          "detection enabled, to measure the false-positive rate")
    fp_detected = 0
    for i in range(args.fp_trials):
        trial_id = f"control_fp_{i}"
        row, _ = run_trial(args, trial_id, burst_size=0,
                           pressure_label="control",
                           threshold_ns=threshold_ns,
                           samples_dir=samples_dir)
        row["baseline_latency_ns"] = med
        all_rows.append(row)
        if row["interference_detected"]:
            fp_detected += 1
    false_positive_rate = fp_detected / args.fp_trials if args.fp_trials else float("nan")

    # --- Stage C: activation-pressure levels ---
    level_labels = ["low", "moderate", "high"]
    for idx, burst_size in enumerate(args.pressure_levels):
        label = level_labels[idx] if idx < len(level_labels) else f"level{idx}"
        print(f"[Stage C] running {args.trials_per_level} trials at "
              f"burst_size={burst_size} ({label} pressure)")
        for i in range(args.trials_per_level):
            trial_id = f"{label}_{burst_size}_{i}"
            row, _ = run_trial(args, trial_id, burst_size=burst_size,
                               pressure_label=label,
                               threshold_ns=threshold_ns,
                               samples_dir=samples_dir)
            row["baseline_latency_ns"] = med
            all_rows.append(row)

    # --- Write master CSV ---
    with open(master_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)
    print(f"wrote {len(all_rows)} trial rows to {master_csv_path}")

    # --- Summary ---
    def level_rows(label):
        return [r for r in all_rows if r["pressure_label"] == label
                and r["interference_detected"]]

    summary = {
        "mode": "single_thread",
        "num_trials": len(all_rows),
        "baseline_median_latency_ns": med,
        "baseline_mad_ns": mad,
        "detection_threshold_ns": threshold_ns,
        "false_positive_rate": false_positive_rate,
        "false_positive_trials": f"{fp_detected}/{args.fp_trials}",
        "levels": {},
    }
    for idx, burst_size in enumerate(args.pressure_levels):
        label = level_labels[idx] if idx < len(level_labels) else f"level{idx}"
        rows = level_rows(label)
        w_effs = [int(r["elapsed_time_ns"]) for r in rows
                 if r["elapsed_time_ns"] != "NA"]
        n_effs = [int(r["activation_count"]) for r in rows
                 if r["activation_count"] != "NA"]
        summary["levels"][label] = {
            "burst_size": burst_size,
            "trials_run": args.trials_per_level,
            "trials_detected": len(rows),
            "median_w_eff_ns": statistics.median(w_effs) if w_effs else None,
            "min_w_eff_ns": min(w_effs) if w_effs else None,
            "max_w_eff_ns": max(w_effs) if w_effs else None,
            "median_n_eff": statistics.median(n_effs) if n_effs else None,
            "min_n_eff": min(n_effs) if n_effs else None,
            "max_n_eff": max(n_effs) if n_effs else None,
        }

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote summary to {summary_path}")
    print(json.dumps(summary, indent=2))

    print(f"\nAll outputs in: {out_dir}")
    print("Run plot_interference.py on this directory to generate plots.")


if __name__ == "__main__":
    main()
