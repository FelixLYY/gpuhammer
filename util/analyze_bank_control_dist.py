#!/usr/bin/env python3
"""
analyze_bank_control_dist.py <interference_bank_control output dir> [--plot]

Latency-distribution view of the idle / samebank / diffbank / samerow
conditions, complementing analyze_bank_control.py (which only gives cluster
rates):

  * pooled probe-latency percentiles (p50/p90/p99/p99.9/max), median and MAD,
    with host-scale stalls (>= 100 us) counted separately and excluded;
  * latency histogram counts in fixed 50 ns bins (300..1500 ns);
  * per-trial latency percentiles, so pooling cannot hide trial variation;
  * per-trial cluster rate: median with a 95% bootstrap CI over trials, plus
    the pooled cluster size distribution (probes per cluster);
  * --plot writes ecdf.png (log-x ECDF per condition) next to the samples.

The threshold is the same one analyze_bank_control.py uses, computed from the
idle samples only: max(p99.9 of pooled idle latencies, 2 x idle median). It is
never tuned per condition. Bootstrap resamples whole trials, so the CI
reflects trial-to-trial variation within ONE allocation only; it says nothing
about variation between allocations. Observations about latency, not proof of
refresh/RFM; access counts are requests, not exact DRAM activations.
"""
import csv
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_interference_clusters import analyze_trial, q  # noqa: E402

STALL_NS = 100000
CONDS = ["idle", "samebank", "diffbank", "samerow"]
BINS = list(range(300, 1501, 50))


def lats(path):
    with open(path) as f:
        return [int(x["probe_latency_ns"]) for x in csv.DictReader(f)]


def boot_ci(vals, n=2000, seed=1):
    rng = random.Random(seed)
    meds = sorted(st.median(rng.choices(vals, k=len(vals))) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n) - 1]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    d = Path(args[0])
    s = d / "samples"
    per = {c: [(p, lats(p)) for p in sorted(s.glob(f"{c}_*.csv"))]
           for c in CONDS}
    pool_idle = [x for _, t in per["idle"] for x in t if x < STALL_NS]
    if not pool_idle:
        sys.exit("no idle samples")
    thr = max(q(pool_idle, 0.999), 2 * st.median(pool_idle))
    print(f"threshold_ns={thr:.0f} (from idle only)\n")

    print(f"{'cond':9} {'n':>8} {'p50':>5} {'p90':>5} {'p99':>5} {'p99.9':>6} "
          f"{'max':>6} {'MAD':>4} {'stalls':>6}")
    hist = {}
    for c in CONDS:
        allv = [x for _, t in per[c] for x in t]
        v = [x for x in allv if x < STALL_NS]
        if not v:
            continue
        med = st.median(v)
        mad = st.median(abs(x - med) for x in v)
        print(f"{c:9} {len(v):8d} {q(v, .5):5.0f} {q(v, .9):5.0f} "
              f"{q(v, .99):5.0f} {q(v, .999):6.0f} {max(v):6d} {mad:4.0f} "
              f"{len(allv) - len(v):6d}")
        h = [0] * (len(BINS) + 1)
        for x in v:
            h[0 if x < BINS[0] else min(len(BINS), (x - BINS[0]) // 50 + 1)] += 1
        hist[c] = h

    print("\nPer-trial latency percentiles (ns; host stalls excluded)")
    print(f"{'cond':9} {'trial':16} {'n':>7} {'p50':>5} {'p99':>5} "
          f"{'p99.9':>6} {'max':>6} {'stalls':>6}")
    for c in CONDS:
        for path, allv in per[c]:
            v = [x for x in allv if x < STALL_NS]
            if not v:
                continue
            print(f"{c:9} {path.stem:16} {len(v):7d} {q(v, .5):5.0f} "
                  f"{q(v, .99):5.0f} {q(v, .999):6.0f} {max(v):6d} "
                  f"{len(allv) - len(v):6d}")

    print("\nHistogram (fraction of probes; first bin = <300 ns, last = >=1500 ns)")
    print(f"{'bin_ns':>8} " + " ".join(f"{c:>9}" for c in hist))
    for i in range(len(BINS) + 1):
        label = f"<{BINS[0]}" if i == 0 else f"{BINS[i - 1]}+"
        print(f"{label:>8} " + " ".join(
            f"{hist[c][i] / sum(hist[c]):9.5f}" for c in hist))

    print("\nCluster rate per trial (clusters/ms): median [95% bootstrap CI "
          "over trials], pooled probes/cluster p50/p90")
    for c in CONDS:
        rates, sizes = [], []
        for p, _ in per[c]:
            cl, _, ms = analyze_trial(p, thr, STALL_NS)
            if ms > 0:
                rates.append(len(cl) / ms)
                sizes += [x[2] for x in cl]
        if not rates:
            continue
        lo, hi = boot_ci(rates)
        sz = f"{q(sizes, .5):.0f}/{q(sizes, .9):.0f}" if sizes else "n/a"
        print(f"{c:9} n={len(rates):2d} median={st.median(rates):8.3f} "
              f"[{lo:.3f}, {hi:.3f}]  clusters={len(sizes):6d}  probes/cluster {sz}")

    if "--plot" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for c in CONDS:
            v = sorted(x for _, t in per[c] for x in t if x < STALL_NS)
            if v:
                step = max(1, len(v) // 4000)
                ax.plot(v[::step], [i / len(v) for i in range(0, len(v), step)],
                        label=c)
        ax.axvline(thr, color="k", ls=":", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("probe latency (ns)")
        ax.set_ylabel("ECDF")
        ax.set_ylim(0.9, 1.0005)
        ax.legend()
        out = d / "ecdf.png"
        fig.savefig(out, dpi=130, bbox_inches="tight")
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
