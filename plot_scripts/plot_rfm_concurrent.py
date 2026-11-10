#!/usr/bin/env python3
"""Visualize same_allocation_map RFM-mode traces (concurrent_*/samples.csv).

For each discovered bank (one concurrent_<ref> directory) this produces, in a
single figure:

  * left  - overlaid latency histograms for the probe (probe_only, stressor
            idle) vs the conflict probe (different_row, stressor hammering a
            different row in the SAME bank). A clean bank conflict shows up as
            a second, higher-latency hump in different_row that probe_only
            lacks. A genuine RFM refresh stall would instead appear as a
            separate population far to the right (thousands of cycles),
            clearly detached from the conflict hump.

  * right - load latency vs real elapsed time (start_ns) for one representative
            different_row job. A periodic RFM/REF stall would show up here as
            regularly spaced spikes well above the conflict band; ordinary
            bank-conflict jitter does not.

Input is a same_allocation_map output directory containing one or more
concurrent_<ref> subdirectories (each with samples.csv). Reads only the
columns it needs so multi-hundred-MB CSVs stay cheap.
"""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODE_STYLE = {
    "probe_only": ("probe_only (stressor idle)", "#4c72b0"),
    "different_row": ("different_row (same-bank hammer)", "#c44e52"),
}


def read_samples(csv_path):
    """Return {mode: [cycles]} and one representative different_row job as
    (start_ns[], cycles[]) chosen as the job with the most high-latency
    samples, so any periodic structure is easiest to see."""
    by_mode = defaultdict(list)
    # job key -> list of (start_ns, cycles)
    dr_jobs = defaultdict(list)
    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            mode = row["mode"]
            cyc = int(row["load_cycles"])
            by_mode[mode].append(cyc)
            if mode == "different_row":
                dr_jobs[(row["job"], row["repeat"])].append(
                    (int(row["start_ns"]), cyc)
                )
    best_key, best_hi = None, -1
    for key, pts in dr_jobs.items():
        med = statistics.median(c for _, c in pts)
        hi = sum(1 for _, c in pts if c > 1.5 * med)
        if hi > best_hi:
            best_hi, best_key = hi, key
    trace = sorted(dr_jobs[best_key]) if best_key else []
    return by_mode, trace, best_key


def plot_bank(ref, by_mode, trace, trace_key, out_path):
    fig, (ax_h, ax_t) = plt.subplots(1, 2, figsize=(13, 4.5))

    all_cyc = [c for v in by_mode.values() for c in v]
    if not all_cyc:
        plt.close(fig)
        return None
    hi = int(statistics.quantiles(all_cyc, n=1000)[-1])  # ~p99.9 for range
    bins = range(min(all_cyc), max(hi + 50, min(all_cyc) + 50), 10)

    base_med = (
        statistics.median(by_mode["probe_only"])
        if by_mode.get("probe_only")
        else None
    )
    for mode, (label, color) in MODE_STYLE.items():
        vals = by_mode.get(mode)
        if not vals:
            continue
        ax_h.hist(vals, bins=bins, density=True, histtype="stepfilled",
                  alpha=0.5, color=color, label=f"{label}  (n={len(vals)})")
        ax_h.axvline(statistics.median(vals), color=color, ls="--", lw=1)
    if base_med is not None:
        ax_h.axvline(base_med * 2, color="black", ls=":", lw=1.2,
                     label=f"2x baseline ({base_med*2:.0f})")
    ax_h.set_xlabel("load latency (SM clock cycles)")
    ax_h.set_ylabel("density")
    ax_h.set_title(f"bank ref={ref}: latency distribution by mode")
    ax_h.legend(fontsize=8)

    if trace:
        t0 = trace[0][0]
        xs = [(s - t0) / 1000.0 for s, _ in trace]  # us
        ys = [c for _, c in trace]
        ax_t.plot(xs, ys, lw=0.6, color="#c44e52")
        if base_med is not None:
            ax_t.axhline(base_med, color="#4c72b0", ls="--", lw=1,
                         label=f"probe_only median ({base_med:.0f})")
            ax_t.axhline(base_med * 2, color="black", ls=":", lw=1,
                         label="2x baseline (RFM would exceed this)")
        jk = f"job {trace_key[0]} rep {trace_key[1]}" if trace_key else ""
        ax_t.set_xlabel("elapsed time (us, from start_ns)")
        ax_t.set_ylabel("load latency (cycles)")
        ax_t.set_title(f"bank ref={ref}: different_row trace ({jk})")
        ax_t.legend(fontsize=8)
    else:
        ax_t.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)

    # Return a compact numeric summary for the console.
    dr = by_mode.get("different_row", [])
    summary = {
        "ref": ref,
        "base_med": base_med,
        "dr_med": statistics.median(dr) if dr else None,
        "dr_p999": (statistics.quantiles(dr, n=1000)[-1] if len(dr) >= 1000
                    else (max(dr) if dr else None)),
        "dr_max": max(dr) if dr else None,
        "spikes_2x": (sum(1 for c in dr if base_med and c > 2 * base_med)
                      if dr else 0),
        "dr_n": len(dr),
    }
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir",
                    help="same_allocation_map output dir (holds concurrent_* subdirs)")
    ap.add_argument("--out-dir", default=None,
                    help="where to write PNGs (default: <run_dir>/plots)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    concurrent_dirs = sorted(run_dir.glob("concurrent_*"))
    if not concurrent_dirs:
        ap.error(f"no concurrent_* subdirectories under {run_dir}")

    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'bank':>8} {'base_med':>9} {'dr_med':>7} {'dr_p99.9':>9} "
          f"{'dr_max':>8} {'spikes>2x':>12}")
    for d in concurrent_dirs:
        csv_path = d / "samples.csv"
        if not csv_path.is_file():
            continue
        ref = d.name.replace("concurrent_", "")
        by_mode, trace, trace_key = read_samples(csv_path)
        png = out_dir / f"rfm_bank_{ref}.png"
        s = plot_bank(ref, by_mode, trace, trace_key, png)
        if s is None:
            continue
        spk = (f"{s['spikes_2x']}/{s['dr_n']} "
               f"({100*s['spikes_2x']/s['dr_n']:.3f}%)" if s["dr_n"] else "-")
        print(f"{ref:>8} {str(s['base_med']):>9} {str(s['dr_med']):>7} "
              f"{s['dr_p999']:>9.0f} {s['dr_max']:>8} {spk:>12}")
        print(f"         -> {png}")

    print(f"\nPNGs written to: {out_dir}")
    print("Read: a detached right-side population (thousands of cycles) in the "
          "histogram, or regularly spaced spikes above 2x baseline in the "
          "trace, would indicate an RFM/REF stall. A single extra hump near "
          "the conflict band is just same-bank row conflict.")


if __name__ == "__main__":
    main()
