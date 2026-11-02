#!/usr/bin/env python3
"""
plot_interference.py

Generates the three plots requested for the effective-hammering-window
experiment, from the output directory produced by
run_interference_experiment.py:

  1. observed_latency_vs_time.png  - probe latency vs elapsed time, one
     representative trial per pressure level overlaid.
  2. w_eff_vs_pressure.png         - effective interference window (W_eff)
     vs activation pressure (burst size), one point per DETECTED trial,
     plus the median per level.
  3. activations_vs_time.png       - cumulative activation count vs elapsed
     time, same representative trials as plot 1.

Usage:
  MPLBACKEND=Agg python3 util/plot_interference.py <results_dir>
"""
import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def load_trials(results_dir):
    trials_csv = results_dir / "trials.csv"
    with open(trials_csv) as f:
        return list(csv.DictReader(f))


def load_samples(path):
    rounds, cum_activations, cum_elapsed, probe_latency = [], [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            rounds.append(int(row["round"]))
            cum_activations.append(int(row["cumulative_activation_count"]))
            cum_elapsed.append(int(row["cumulative_elapsed_ns"]))
            probe_latency.append(int(row["probe_latency_ns"]))
    return rounds, cum_activations, cum_elapsed, probe_latency


def representative_trial(trials, label):
    """Pick one trial per pressure_label: prefer a detected one, else the
    first available."""
    candidates = [t for t in trials if t["pressure_label"] == label]
    detected = [t for t in candidates if t["interference_detected"] == "True"]
    if detected:
        return detected[0]
    return candidates[0] if candidates else None


def plot_latency_and_activations(trials, results_dir, out_dir):
    labels_to_plot = ["baseline", "low", "moderate", "high"]

    fig1, ax1 = plt.subplots(figsize=(8, 5))
    fig2, ax2 = plt.subplots(figsize=(8, 5))

    for label in labels_to_plot:
        trial = representative_trial(trials, label)
        if trial is None:
            continue
        samples_file = Path(trial["samples_file"])
        if not samples_file.exists():
            continue
        _, cum_activations, cum_elapsed, probe_latency = load_samples(samples_file)
        elapsed_us = [t / 1000.0 for t in cum_elapsed]

        ax1.plot(elapsed_us, probe_latency, label=f"{label} (burst={trial['activation_pressure']})")
        ax2.plot(elapsed_us, cum_activations, label=f"{label} (burst={trial['activation_pressure']})")

    ax1.set_xlabel("Elapsed time (us)")
    ax1.set_ylabel("Observed probe latency (ns)")
    ax1.set_title("Observed latency vs elapsed time")
    ax1.legend()
    ax1.grid(True)
    fig1.tight_layout()
    fig1.savefig(out_dir / "observed_latency_vs_time.png")

    ax2.set_xlabel("Elapsed time (us)")
    ax2.set_ylabel("Cumulative activation count")
    ax2.set_title("Activation count vs elapsed time")
    ax2.legend()
    ax2.grid(True)
    fig2.tight_layout()
    fig2.savefig(out_dir / "activations_vs_time.png")

    print(f"saved {out_dir / 'observed_latency_vs_time.png'}")
    print(f"saved {out_dir / 'activations_vs_time.png'}")


def plot_w_eff_vs_pressure(trials, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))

    by_level = {}
    for t in trials:
        if t["pressure_label"] in ("baseline", "control"):
            continue
        if t["interference_detected"] != "True":
            continue
        if t["elapsed_time_ns"] == "NA":
            continue
        burst = int(t["activation_pressure"])
        by_level.setdefault(burst, []).append(int(t["elapsed_time_ns"]))

    if not by_level:
        print("no detected trials at any pressure level -- skipping "
              "w_eff_vs_pressure.png (this itself is a meaningful result: "
              "it means no candidate interference was detected at any "
              "tested pressure level)")
        return

    bursts_sorted = sorted(by_level.keys())
    for burst in bursts_sorted:
        values_us = [v / 1000.0 for v in by_level[burst]]
        ax.scatter([burst] * len(values_us), values_us, alpha=0.6, color="tab:blue")
    medians_us = [statistics.median(by_level[b]) / 1000.0 for b in bursts_sorted]
    ax.plot(bursts_sorted, medians_us, "r--", marker="o", label="median per level")

    ax.set_xlabel("Activation pressure (burst size)")
    ax.set_ylabel("W_eff: time to first candidate interference (us)")
    ax.set_title("Effective interference window vs activation pressure")
    ax.set_xscale("log")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(out_dir / "w_eff_vs_pressure.png")
    print(f"saved {out_dir / 'w_eff_vs_pressure.png'}")


def plot_multi_warp(trials, out_dir):
    mw = [t for t in trials if t.get("mode") == "multi_warp"]
    warps = sorted({int(t["agg_warps"]) for t in mw})

    fig1, ax1 = plt.subplots(figsize=(8, 5))
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    for w in warps:
        for label, style in ((f"mw_w{w}", "-"), ("mw_baseline", ":")):
            if label == "mw_baseline":
                cands = [t for t in mw if t["pressure_label"] == label
                         and int(t["agg_warps"]) == w]
                trial = cands[0] if cands else None
            else:
                trial = representative_trial(mw, label)
            if trial is None or not Path(trial["samples_file"]).exists():
                continue
            _, acc, el, lat = load_samples(Path(trial["samples_file"]))
            us = [x / 1000.0 for x in el]
            name = f"w={w} " + ("baseline" if style == ":" else "pressure")
            ax1.plot(us, lat, style, label=name, alpha=0.8)
            if style == "-":
                ax2.plot(us, acc, label=f"w={w}")
    ax1.set_yscale("log")
    ax1.set_xlabel("Elapsed time (us)")
    ax1.set_ylabel("Probe latency (ns)")
    ax1.set_title("Multi-warp: probe latency vs elapsed time")
    ax1.legend(fontsize=7)
    ax1.grid(True)
    fig1.tight_layout()
    fig1.savefig(out_dir / "mw_observed_latency_vs_time.png")
    ax2.set_xlabel("Elapsed time (us)")
    ax2.set_ylabel("Aggressor accesses issued (not exact ACTs)")
    ax2.set_title("Multi-warp: accesses issued vs elapsed time")
    ax2.legend()
    ax2.grid(True)
    fig2.tight_layout()
    fig2.savefig(out_dir / "mw_accesses_vs_time.png")

    fig3, ax3 = plt.subplots(figsize=(8, 5))
    meds = []
    for w in warps:
        vals = [int(t["elapsed_time_ns"]) / 1000.0 for t in mw
                if t["pressure_label"] == f"mw_w{w}"
                and t["interference_detected"] == "True"
                and t["elapsed_time_ns"] != "NA"]
        if vals:
            ax3.scatter([w] * len(vals), vals, alpha=0.6, color="tab:blue")
            meds.append((w, statistics.median(vals)))
    if meds:
        ax3.plot(*zip(*meds), "r--", marker="o", label="median")
        ax3.legend()
    else:
        ax3.text(0.5, 0.5, "no detections", ha="center",
                 transform=ax3.transAxes)
    ax3.set_xscale("log", base=2)
    ax3.set_xlabel("Aggressor warps")
    ax3.set_ylabel("W_eff (us), candidate interference")
    ax3.set_title("Multi-warp: W_eff vs aggressor warps")
    ax3.grid(True)
    fig3.tight_layout()
    fig3.savefig(out_dir / "w_eff_vs_agg_warps.png")
    print("saved multi-warp plots")


def main():
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <results_dir>", file=sys.stderr)
        sys.exit(1)

    results_dir = Path(sys.argv[1])
    trials = load_trials(results_dir)

    out_dir = results_dir
    # Old CSVs have no "mode" column: treat them as single-thread.
    single = [t for t in trials if t.get("mode", "single_thread") == "single_thread"]
    if single:
        plot_latency_and_activations(single, results_dir, out_dir)
        plot_w_eff_vs_pressure(single, out_dir)
    if any(t.get("mode") == "multi_warp" for t in trials):
        plot_multi_warp(trials, out_dir)

    summary_path = results_dir / "summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
        print("\n--- summary ---")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
