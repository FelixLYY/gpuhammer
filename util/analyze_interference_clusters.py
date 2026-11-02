#!/usr/bin/env python3
"""
analyze_interference_clusters.py <results_dir> [--stall-ns 100000]

Offline analysis of samples/*.csv from run_interference_mw_experiment.py.
Instead of "time to first spike", it:
  * groups consecutive over-threshold probes into CLUSTERS,
  * reports host-scale STALLS (latency >= --stall-ns; likely OS/WSL2/
    scheduler, not attributed to DRAM) separately,
  * reports per-trial cluster rate per ms (control vs pressure, per warp
    count), then the inter-cluster gap distribution, the true cluster peak
    latency and the cluster length (probes) pooled over trials.
Most meaningful when trials ran the full max_rounds (--rate-mode).
Findings are "candidate interference" only; gap regularity is an
observation, not proof of any mechanism.
"""
import argparse
import csv
import statistics as st
from pathlib import Path


def analyze_trial(path, thr, stall_ns):
    """Return (clusters, n_stalls, duration_ms); a cluster is
    [start_ns, peak_latency_ns, n_probes]."""
    clusters = []
    stalls = 0
    cur = None
    dur = 0
    with open(path) as f:
        for x in csv.DictReader(f):
            lat = int(x["probe_latency_ns"])
            t = int(x["cumulative_elapsed_ns"])
            dur = t
            if lat >= stall_ns:
                stalls += 1
                cur = None
            elif lat >= thr:
                if cur is None:
                    cur = [t, lat, 1]
                    clusters.append(cur)
                else:
                    cur[1] = max(cur[1], lat)
                    cur[2] += 1
            else:
                cur = None
    return clusters, stalls, dur / 1e6


def q(vals, p):
    if not vals:
        return float("nan")
    v = sorted(vals)
    return v[min(len(v) - 1, int(p * len(v)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--stall-ns", type=int, default=100000)
    a = ap.parse_args()
    d = Path(a.results_dir)
    trials = list(csv.DictReader(open(d / "trials.csv")))

    thr = {}
    for t in trials:
        if t.get("mode") == "multi_warp" and float(t["threshold_ns"]) > 0:
            thr[int(t["agg_warps"])] = float(t["threshold_ns"])

    groups, gaps, peaks, sizes = {}, {}, {}, {}
    for t in trials:
        if t.get("mode") != "multi_warp":
            continue
        w = int(t["agg_warps"])
        g = "pressure" if t["pressure_label"] == f"mw_w{w}" else "control"
        p = Path(t["samples_file"])
        if not p.exists():
            p = d / "samples" / p.name
        if not p.exists() or w not in thr:
            continue
        cl, s, ms = analyze_trial(p, thr[w], a.stall_ns)
        if ms <= 0:
            continue
        key = (w, g)
        groups.setdefault(key, []).append((len(cl) / ms, s / ms, ms))
        for i, c in enumerate(cl):
            peaks.setdefault(key, []).append(c[1])
            sizes.setdefault(key, []).append(c[2])
            if i:
                gaps.setdefault(key, []).append(c[0] - cl[i - 1][0])

    print(f"{'w':>2} {'group':9} {'n':>3} {'ms/trial':>9} "
          f"{'clusters/ms med [p25-p75]':>28} {'stalls/ms mean':>15}")
    for key in sorted(groups):
        rows = groups[key]
        cr = [r[0] for r in rows]
        print(f"{key[0]:>2} {key[1]:9} {len(rows):>3} "
              f"{st.mean(r[2] for r in rows):9.1f} "
              f"{st.median(cr):9.3f} [{q(cr, .25):.3f}-{q(cr, .75):.3f}]"
              f"{'':6}{st.mean(r[1] for r in rows):15.4f}")

    print("\nCluster detail (pooled over trials; needs >= 5 clusters)")
    print(f"{'w':>2} {'group':9} {'clusters':>8} "
          f"{'gap_us p10/p50/p90':>22} {'gap p90/p10':>11} "
          f"{'peak_ns p50/p90/max':>22} {'probes/cluster p50/p90':>23}")
    for key in sorted(peaks):
        pk = peaks[key]
        if len(pk) < 5:
            continue
        gp = [x / 1e3 for x in gaps.get(key, [])]
        sz = sizes[key]
        spread = q(gp, .9) / q(gp, .1) if gp and q(gp, .1) > 0 else float("nan")
        print(f"{key[0]:>2} {key[1]:9} {len(pk):>8} "
              f"{q(gp, .1):7.1f}/{q(gp, .5):6.1f}/{q(gp, .9):6.1f} "
              f"{spread:11.1f} "
              f"{q(pk, .5):8.0f}/{q(pk, .9):6.0f}/{max(pk):6.0f} "
              f"{q(sz, .5):11.0f}/{q(sz, .9):.0f}")
    print("\nA pressure effect needs pressure cluster rates above the "
          "control distribution at the same w (non-overlapping p25-p75). "
          "A narrow gap spread (p90/p10 near 1) that does not change with "
          "w would be consistent with a periodic mechanism; a broad spread "
          "that shifts with load would be consistent with queueing. "
          "Compare against the same-row control (--agg-mode 1) run.")


if __name__ == "__main__":
    main()
