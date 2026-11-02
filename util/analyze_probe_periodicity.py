#!/usr/bin/env python3
"""
analyze_probe_periodicity.py <samples_csv_or_dir> [...] [--ratio 1.2]

Looks for repeating structure in probe latency of IDLE (burst_size=0) runs.
For each samples CSV it
  * marks probes with latency >= ratio * (median latency of that file),
  * reports the spike-to-spike gap distribution (consecutive over-threshold
    probes are merged into one event; host stalls are excluded),
  * computes a periodogram of the binned event train (bin = --bin-us) and
    reports the strongest peaks as period (us) with power/median.
Per-file periodograms are averaged so that a period present in every trial
stands out from per-trial noise.

Limitations (an observation, not proof of any mechanism): the probe samples
time unevenly (one probe per ~3-4 us round), so periods near or below the
round time can alias; a peak shows regularity in probe latency, not its
cause.
"""
import argparse
import csv
import statistics as st
import sys
from pathlib import Path

import numpy as np


def load(path):
    t, lat = [], []
    with open(path) as f:
        for r in csv.DictReader(f):
            t.append(int(r["probe_start_ns"]))
            lat.append(int(r["probe_latency_ns"]))
    return np.array(t, dtype=np.int64), np.array(lat, dtype=np.int64)


def events(t, lat, ratio, stall_ns):
    med = np.median(lat)
    hit = (lat >= ratio * med) & (lat < stall_ns)
    idx = np.nonzero(hit)[0]
    if idx.size == 0:
        return np.array([], dtype=np.int64)
    keep = np.concatenate(([True], np.diff(idx) > 1))
    return t[idx[keep]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--ratio", type=float, default=1.2)
    ap.add_argument("--stall-ns", type=int, default=100000)
    ap.add_argument("--bin-us", type=float, default=1.0)
    ap.add_argument("--min-period-us", type=float, default=5.0)
    ap.add_argument("--max-period-us", type=float, default=2000.0)
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args()

    files = []
    for p in a.inputs:
        p = Path(p)
        files += sorted(p.glob("*.csv")) if p.is_dir() else [p]
    if not files:
        sys.exit("no csv files")

    grid = np.linspace(1 / a.max_period_us, 1 / a.min_period_us, 4000)
    all_gaps, spectra, n_ev = [], [], []
    for f in files:
        t, lat = load(f)
        if len(t) < 100:
            continue
        ev = events(t, lat, a.ratio, a.stall_ns)
        n_ev.append(len(ev))
        dur = (t[-1] - t[0]) / 1e3
        if len(ev) >= 2:
            all_gaps += list(np.diff(ev) / 1e3)
        nb = int(dur // a.bin_us)
        if nb < 16 or len(ev) < 3:
            continue
        train = np.zeros(nb)
        b = ((ev - t[0]) / 1e3 // a.bin_us).astype(int)
        np.add.at(train, b[(b >= 0) & (b < nb)], 1)
        train -= train.mean()
        spec = np.abs(np.fft.rfft(train)) ** 2 / nb
        fr = np.fft.rfftfreq(nb, d=a.bin_us)
        spectra.append(np.interp(grid, fr, spec))

    print(f"files={len(n_ev)} events/file median={st.median(n_ev):.0f} "
          f"(>= {a.ratio}x file median, merged, stalls excluded)")
    if all_gaps:
        g = np.array(all_gaps)
        print("gap_us p10/p50/p90/p99 = "
              + "/".join(f"{np.percentile(g, p):.1f}" for p in (10, 50, 90, 99))
              + f"  (n={len(g)})")
        h, edges = np.histogram(g, bins=[0, 5, 10, 20, 40, 80, 160, 320,
                                         640, 1280, 1e12])
        print("gap histogram (us): " + ", ".join(
            f"[{edges[i]:.0f},{edges[i+1]:.0f})={h[i]}" for i in range(len(h))))
    if not spectra:
        print("too few events for a periodogram")
        return
    mean_spec = np.mean(spectra, axis=0)
    base = np.median(mean_spec)
    print(f"\nTop averaged periodogram peaks over {len(spectra)} files "
          f"(median power={base:.3g}):")
    shown = []
    for i in np.argsort(mean_spec)[::-1]:
        per = 1.0 / grid[i]
        if any(abs(per - s) / s < 0.05 for s in shown):
            continue
        shown.append(per)
        print(f"  period={per:8.1f} us  power/median={mean_spec[i]/base:7.1f}")
        if len(shown) >= a.top:
            break
    print("\nA genuine regularity should show a sharp peak (power/median "
          ">> 10) at the same period in most files; a flat spectrum means "
          "no detectable periodicity at this sensitivity.")


if __name__ == "__main__":
    main()
