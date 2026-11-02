#!/usr/bin/env python3
"""
analyze_probe_lombscargle.py <samples_csv_or_dir> [...] [--ratio 1.15]

Alias-free periodicity search for probe samples taken at IRREGULAR times
(run the probe with --probe-jitter-ns / the jitter argument). The binary
event indicator (probe latency >= ratio * file median, host stalls
excluded) is evaluated with a Lomb-Scargle periodogram over candidate
periods, averaged over files. Also reports a null: the same statistic with
event labels shuffled, so a peak is judged against chance.

A peak shows regular structure in probe latency at that period; it does
not identify the mechanism (refresh, DVFS, scheduler, ...).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.signal import lombscargle


def ls(t, y, w, chunk=200):
    return np.concatenate([lombscargle(t, y, w[i:i + chunk], normalize=True)
                           for i in range(0, len(w), chunk)])


def load(path):
    t, lat = [], []
    with open(path) as f:
        for r in csv.DictReader(f):
            t.append(int(r["probe_start_ns"]))
            lat.append(int(r["probe_latency_ns"]))
    return np.array(t, dtype=float) / 1e3, np.array(lat)  # t in us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--ratio", type=float, default=1.15)
    ap.add_argument("--stall-ns", type=int, default=100000)
    ap.add_argument("--min-period-us", type=float, default=0.5)
    ap.add_argument("--max-period-us", type=float, default=200.0)
    ap.add_argument("--n-freq", type=int, default=20000)
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args()

    files = []
    for p in a.inputs:
        p = Path(p)
        files += sorted(p.glob("*.csv")) if p.is_dir() else [p]
    periods = np.linspace(a.min_period_us, a.max_period_us, a.n_freq)
    w = 2 * np.pi / periods
    rng = np.random.default_rng(0)
    spec, null = [], []
    rates = []
    for f in files:
        t, lat = load(f)
        keep = lat < a.stall_ns
        t, lat = t[keep], lat[keep]
        if len(t) < 200:
            continue
        y = (lat >= a.ratio * np.median(lat)).astype(float)
        if y.sum() < 10:
            continue
        rates.append(y.mean())
        y0 = y - y.mean()
        spec.append(ls(t, y0, w))
        null.append(ls(t, rng.permutation(y0), w))
    if not spec:
        sys.exit("no usable files")
    S, N = np.mean(spec, axis=0), np.mean(null, axis=0)
    thr = np.percentile(N, 99.9)
    print(f"files={len(spec)} event fraction mean={np.mean(rates):.3f}; "
          f"shuffled-null 99.9th pct power={thr:.4g}")
    shown = []
    print("Top periods (averaged Lomb-Scargle power):")
    for i in np.argsort(S)[::-1]:
        if any(abs(periods[i] - s) / s < 0.03 for s in shown):
            continue
        shown.append(periods[i])
        print(f"  period={periods[i]:8.3f} us  power={S[i]:.4g}  "
              f"({S[i] / thr:.1f}x null 99.9th pct)")
        if len(shown) >= a.top:
            break


if __name__ == "__main__":
    main()
