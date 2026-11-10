#!/usr/bin/env python3
"""Summarize sync_delay_precise CSVs: per-delay median/min/max time per round.

Usage: analyze_delay_precise.py <csv> [<csv> ...] [--plot out.png]
Reports ns/round from %globaltimer (true wall clock) next to the effective SM
clock (cycles/ns), and the slope of time per inserted addition.
"""
import sys
from collections import defaultdict
from statistics import median


def load(path, include_first=False):
    rows = defaultdict(list)
    with open(path) as f:
        for line in f:
            if line.startswith("#") or line.startswith("delay"):
                continue
            p = line.strip().split(",")
            if len(p) < 7:
                continue
            if int(p[1]) == 0 and not include_first:
                continue
            rows[int(p[0])].append((float(p[5]), float(p[4]), float(p[6])))
    return rows


def main():
    args = sys.argv[1:]
    include_first = "--include-first" in args
    if include_first:
        args.remove("--include-first")
    plot = None
    if "--plot" in args:
        i = args.index("--plot")
        plot = args[i + 1]
        del args[i:i + 2]
    if not args:
        raise SystemExit(__doc__)
    series = {}
    for path in args:
        rows = load(path, include_first)
        series[path] = rows
        ds = sorted(rows)
        print(f"\n{path}")
        print("delay  n  ns/round med [min-max]   cycles/round  eff_clock_GHz")
        for d in ds:
            ns = [r[0] for r in rows[d]]
            cy = [r[1] for r in rows[d]]
            ck = [r[2] for r in rows[d]]
            print(f"{d:5d} {len(ns):2d}  {median(ns):8.1f} [{min(ns):8.1f}-{max(ns):8.1f}]"
                  f"  {median(cy):10.1f}  {median(ck):6.3f}")
        if len(ds) > 1:
            m = [median(r[0] for r in rows[d]) for d in ds]
            print(f"slope (last-first)/(delta adds): "
                  f"{(m[-1] - m[0]) / (ds[-1] - ds[0]):.2f} ns per addition")
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for path, rows in series.items():
            ds = sorted(rows)
            med = [median(r[0] for r in rows[d]) for d in ds]
            lo = [min(r[0] for r in rows[d]) for d in ds]
            hi = [max(r[0] for r in rows[d]) for d in ds]
            ax.plot(ds, med, label=path.split("/")[-1])
            ax.fill_between(ds, lo, hi, alpha=0.25)
        ax.set_xlabel("Inserted dependent additions per round")
        ax.set_ylabel("Elapsed time per round (ns, %globaltimer)")
        ax.grid(alpha=0.35)
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot, dpi=160)
        print(f"saved {plot}")


if __name__ == "__main__":
    main()
